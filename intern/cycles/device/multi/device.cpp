/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "device/multi/device.h"
#include "device/device.h"
#include "device/queue.h"

#include <atomic>
#include <cstdlib>
#include <functional>
#include <shared_mutex>
#include <span>

#include "bvh/multi.h"

#include "scene/geometry.h"

#include "util/list.h"
#include "util/map.h"
/* BEVEL: BV-OPTIX-ASYNC-BVH begin */
#include "util/progress.h"
/* BEVEL: BV-OPTIX-ASYNC-BVH end */
#include "util/types_image.h"

CCL_NAMESPACE_BEGIN

class MultiDevice : public Device {
 public:
  struct SubDevice {
    Stats stats;
    unique_ptr<Device> device;
    map<device_ptr, device_ptr> ptr_map;
    int peer_island_index = -1;
  };
  using Island = std::span<SubDevice *const>;

  list<SubDevice> devices;
  std::atomic<device_ptr> unique_key = 1;
  vector<vector<SubDevice *>> peer_islands;

  /* Different memory might be allocated/freed in different threads across
   * multiple devices, so the ptr_map needs to be mutex protected. */
  mutable std::shared_mutex ptr_map_mutex;

  device_ptr ptr_map_find(const SubDevice &sub, const device_ptr key) const
  {
    const std::shared_lock lock(ptr_map_mutex);
    auto it = sub.ptr_map.find(key);
    return (it != sub.ptr_map.end()) ? it->second : device_ptr(0);
  }

  bool ptr_map_contains(const SubDevice &sub, const device_ptr key) const
  {
    const std::shared_lock lock(ptr_map_mutex);
    return sub.ptr_map.contains(key);
  }

  void ptr_map_set(SubDevice &sub, const device_ptr key, const device_ptr ptr)
  {
    const std::unique_lock lock(ptr_map_mutex);
    sub.ptr_map[key] = ptr;
  }

  void ptr_map_erase(SubDevice &sub, const device_ptr key)
  {
    const std::unique_lock lock(ptr_map_mutex);
    sub.ptr_map.erase(key);
  }

  MultiDevice(const DeviceInfo &info_, Stats &stats, Profiler &profiler, bool headless)
      : Device(info_, stats, profiler, headless)
  {
    verify_hardware_raytracing();

    for (const DeviceInfo &subinfo : this->info.multi_devices) {
      /* Always add CPU devices at the back since GPU devices can change
       * host memory pointers, which CPU uses as device pointer. */
      SubDevice *sub;
      if (subinfo.type == DEVICE_CPU) {
        devices.emplace_back();
        sub = &devices.back();
      }
      else {
        devices.emplace_front();
        sub = &devices.front();
      }

      /* The pointer to 'sub->stats' will stay valid even after new devices
       * are added, since 'devices' is a linked list. */
      sub->device = Device::create(subinfo, sub->stats, profiler, headless);
    }

    /* Build a list of peer islands for the available render devices */
    for (SubDevice &sub : devices) {
      /* First ensure that every device is in at least once peer island */
      if (sub.peer_island_index < 0) {
        peer_islands.emplace_back();
        sub.peer_island_index = (int)peer_islands.size() - 1;
        peer_islands[sub.peer_island_index].push_back(&sub);
      }

      if (!info.has_peer_memory) {
        continue;
      }

      /* Second check peer access between devices and fill up the islands accordingly */
      for (SubDevice &peer_sub : devices) {
        if (peer_sub.peer_island_index < 0 &&
            peer_sub.device->info.type == sub.device->info.type &&
            peer_sub.device->check_peer_access(sub.device.get()))
        {
          peer_sub.peer_island_index = sub.peer_island_index;
          peer_islands[sub.peer_island_index].push_back(&peer_sub);
        }
      }
    }
  }

  void verify_hardware_raytracing()
  {
    /* Determine if we can use hardware ray-tracing. It is only supported if all selected
     * GPU devices support it. Both the backends and scene update code do not support mixed
     * BVH2 and hardware raytracing. The CPU device will ignore this setting. */
    bool have_disabled_hardware_rt = false;
    bool have_enabled_hardware_rt = false;

    for (const DeviceInfo &subinfo : info.multi_devices) {
      if (subinfo.type != DEVICE_CPU) {
        if (subinfo.use_hardware_raytracing) {
          have_enabled_hardware_rt = true;
        }
        else {
          have_disabled_hardware_rt = true;
        }
      }
    }

    info.use_hardware_raytracing = have_enabled_hardware_rt && !have_disabled_hardware_rt;

    for (DeviceInfo &subinfo : info.multi_devices) {
      if (subinfo.type != DEVICE_CPU) {
        subinfo.use_hardware_raytracing = info.use_hardware_raytracing;
      }
    }
  }

  const string &error_message() override
  {
    error_msg.clear();

    for (SubDevice &sub : devices) {
      error_msg += sub.device->error_message();
    }

    return error_msg;
  }

  BVHLayoutMask get_bvh_layout_mask(const uint64_t kernel_features) const override
  {
    BVHLayoutMask bvh_layout_mask = BVH_LAYOUT_ALL;
    BVHLayoutMask bvh_layout_mask_all = BVH_LAYOUT_NONE;
    for (const SubDevice &sub_device : devices) {
      BVHLayoutMask device_bvh_layout_mask = sub_device.device->get_bvh_layout_mask(
          kernel_features);
      bvh_layout_mask &= device_bvh_layout_mask;
      bvh_layout_mask_all |= device_bvh_layout_mask;
    }

    /* With multiple OptiX devices, every device needs its own acceleration structure */
    if (bvh_layout_mask == BVH_LAYOUT_OPTIX) {
      return BVH_LAYOUT_MULTI_OPTIX;
    }

    /* With multiple Metal devices, every device needs its own acceleration structure */
    if (bvh_layout_mask == BVH_LAYOUT_METAL) {
      return BVH_LAYOUT_MULTI_METAL;
    }

    if (bvh_layout_mask == BVH_LAYOUT_HIPRT) {
      return BVH_LAYOUT_MULTI_HIPRT;
    }

    /* With multiple oneAPI devices, every device needs its own acceleration structure */
    if (bvh_layout_mask == BVH_LAYOUT_EMBREEGPU) {
      return BVH_LAYOUT_MULTI_EMBREEGPU;
    }

    /* When devices do not share a common BVH layout, fall back to creating one for each */
    const BVHLayoutMask BVH_LAYOUT_OPTIX_EMBREE = (BVH_LAYOUT_OPTIX | BVH_LAYOUT_EMBREE);
    if ((bvh_layout_mask_all & BVH_LAYOUT_OPTIX_EMBREE) == BVH_LAYOUT_OPTIX_EMBREE) {
      return BVH_LAYOUT_MULTI_OPTIX_EMBREE;
    }
    const BVHLayoutMask BVH_LAYOUT_METAL_EMBREE = (BVH_LAYOUT_METAL | BVH_LAYOUT_EMBREE);
    if ((bvh_layout_mask_all & BVH_LAYOUT_METAL_EMBREE) == BVH_LAYOUT_METAL_EMBREE) {
      return BVH_LAYOUT_MULTI_METAL_EMBREE;
    }
    const BVHLayoutMask BVH_LAYOUT_EMBREEGPU_EMBREE = (BVH_LAYOUT_EMBREEGPU | BVH_LAYOUT_EMBREE);
    if ((bvh_layout_mask_all & BVH_LAYOUT_EMBREEGPU_EMBREE) == BVH_LAYOUT_EMBREEGPU_EMBREE) {
      return BVH_LAYOUT_MULTI_EMBREEGPU_EMBREE;
    }

    const BVHLayoutMask BVH_LAYOUT_HIPRT_EMBREE = (BVH_LAYOUT_HIPRT | BVH_LAYOUT_EMBREE);
    if ((bvh_layout_mask_all & BVH_LAYOUT_HIPRT_EMBREE) == BVH_LAYOUT_HIPRT_EMBREE) {
      return BVH_LAYOUT_MULTI_HIPRT_EMBREE;
    }

    return bvh_layout_mask;
  }

  bool load_kernels(const uint64_t kernel_features) override
  {
    for (SubDevice &sub : devices) {
      if (!sub.device->load_kernels(kernel_features)) {
        return false;
      }
    }

    return true;
  }

  bool load_osl_kernels() override
  {
    for (SubDevice &sub : devices) {
      if (!sub.device->load_osl_kernels()) {
        return false;
      }
    }

    return true;
  }

  /* BEVEL: Phase 5.1 begin */
  bool is_ready(string &status) const override
  {
    bool ready = true;
    for (const SubDevice &sub : devices) {
      string sub_status;
      if (!sub.device->is_ready(sub_status)) {
        ready = false;
        if (!sub_status.empty()) {
          status = sub_status;
        }
        break;
      }
      if (status.empty() && !sub_status.empty()) {
        status = sub_status;
      }
    }
    return ready;
  }
  /* BEVEL: Phase 5.1 end */

  void build_bvh(BVH *bvh, Progress &progress, bool refit) override
  {
    /* Try to build and share a single acceleration structure, if possible */
    if (bvh->params.bvh_layout == BVH_LAYOUT_BVH2 || bvh->params.bvh_layout == BVH_LAYOUT_EMBREE) {
      devices.back().device->build_bvh(bvh, progress, refit);
      return;
    }

    assert(bvh->params.bvh_layout == BVH_LAYOUT_MULTI_OPTIX ||
           bvh->params.bvh_layout == BVH_LAYOUT_MULTI_METAL ||
           bvh->params.bvh_layout == BVH_LAYOUT_MULTI_HIPRT ||
           bvh->params.bvh_layout == BVH_LAYOUT_MULTI_EMBREEGPU ||
           bvh->params.bvh_layout == BVH_LAYOUT_MULTI_OPTIX_EMBREE ||
           bvh->params.bvh_layout == BVH_LAYOUT_MULTI_METAL_EMBREE ||
           bvh->params.bvh_layout == BVH_LAYOUT_MULTI_HIPRT_EMBREE ||
           bvh->params.bvh_layout == BVH_LAYOUT_MULTI_EMBREEGPU_EMBREE);

    BVHMulti *const bvh_multi = static_cast<BVHMulti *>(bvh);
    bvh_multi->sub_bvhs.resize(devices.size());

    /* Temporarily move ownership of BVH on geometry to this vector, to swap
     * it for each sub device. Need to find a better way to handle this. */
    vector<unique_ptr<BVH>> geom_bvhs;
    geom_bvhs.reserve(bvh->geometry.size());
    for (Geometry *geom : bvh->geometry) {
      geom_bvhs.push_back(std::move(geom->bvh));
    }

    /* Broadcast acceleration structure build to all render devices */
    size_t i = 0;
    for (SubDevice &sub : devices) {
      /* Change geometry BVH pointers to the sub BVH */
      for (size_t k = 0; k < bvh->geometry.size(); ++k) {
        bvh->geometry[k]->bvh.release();  // NOLINT: was not actually the owner
        bvh->geometry[k]->bvh.reset(
            static_cast<BVHMulti *>(geom_bvhs[k].get())->sub_bvhs[i].get());
      }

      if (!bvh_multi->sub_bvhs[i]) {
        BVHParams params = bvh->params;
        if (bvh->params.bvh_layout == BVH_LAYOUT_MULTI_OPTIX) {
          params.bvh_layout = BVH_LAYOUT_OPTIX;
        }
        else if (bvh->params.bvh_layout == BVH_LAYOUT_MULTI_METAL) {
          params.bvh_layout = BVH_LAYOUT_METAL;
        }
        else if (bvh->params.bvh_layout == BVH_LAYOUT_MULTI_HIPRT) {
          params.bvh_layout = BVH_LAYOUT_HIPRT;
        }
        else if (bvh->params.bvh_layout == BVH_LAYOUT_MULTI_EMBREEGPU) {
          params.bvh_layout = BVH_LAYOUT_EMBREEGPU;
        }
        else if (bvh->params.bvh_layout == BVH_LAYOUT_MULTI_OPTIX_EMBREE) {
          params.bvh_layout = sub.device->info.type == DEVICE_OPTIX ? BVH_LAYOUT_OPTIX :
                                                                      BVH_LAYOUT_EMBREE;
        }
        else if (bvh->params.bvh_layout == BVH_LAYOUT_MULTI_METAL_EMBREE) {
          params.bvh_layout = sub.device->info.type == DEVICE_METAL ? BVH_LAYOUT_METAL :
                                                                      BVH_LAYOUT_EMBREE;
        }
        else if (bvh->params.bvh_layout == BVH_LAYOUT_MULTI_HIPRT_EMBREE) {
          params.bvh_layout = sub.device->info.type == DEVICE_HIP ? BVH_LAYOUT_HIPRT :
                                                                    BVH_LAYOUT_EMBREE;
        }
        else if (bvh->params.bvh_layout == BVH_LAYOUT_MULTI_EMBREEGPU_EMBREE) {
          params.bvh_layout = sub.device->info.type == DEVICE_ONEAPI ? BVH_LAYOUT_EMBREEGPU :
                                                                       BVH_LAYOUT_EMBREE;
        }
        /* Skip building a bottom level acceleration structure for non-instanced geometry on Embree
         * (since they are put into the top level directly, see bvh_embree.cpp) */
        if (!params.top_level && params.bvh_layout == BVH_LAYOUT_EMBREE &&
            !bvh->geometry[0]->is_instanced())
        {
          i++;
          continue;
        }

        bvh_multi->sub_bvhs[i] = BVH::create(
            params, bvh->geometry, bvh->objects, sub.device.get());
      }

      sub.device->build_bvh(bvh_multi->sub_bvhs[i].get(), progress, refit);
      i++;
    }

    /* Change BVH ownership back to Geometry. */
    for (size_t k = 0; k < bvh->geometry.size(); ++k) {
      bvh->geometry[k]->bvh.release();  // NOLINT: was not actually the owner
      bvh->geometry[k]->bvh = std::move(geom_bvhs[k]);
    }
  }

  /* BEVEL: BV-OPTIX-ASYNC-BVH begin */
  bool bevel_build_bvh_batch(const vector<BVH *> &bvhs,
                             const vector<bool> &refits,
                             Progress &progress) override
  {
    if (bvhs.size() <= 1 || bvhs.size() != refits.size()) {
      return false;
    }

    const BVHLayout layout = bvhs[0]->params.bvh_layout;
    if (layout != BVH_LAYOUT_MULTI_OPTIX && layout != BVH_LAYOUT_MULTI_OPTIX_EMBREE) {
      return false;
    }

    for (BVH *bvh : bvhs) {
      if (!bvh || bvh->params.top_level || bvh->params.bvh_layout != layout ||
          bvh->geometry.size() != 1)
      {
        return false;
      }
    }

    for (BVH *bvh : bvhs) {
      BVHMulti *const bvh_multi = static_cast<BVHMulti *>(bvh);
      bvh_multi->sub_bvhs.resize(devices.size());
    }

    size_t sub_idx = 0;
    for (SubDevice &sub : devices) {
      if (progress.get_cancel()) {
        break;
      }

      vector<BVH *> sub_bvhs;
      vector<bool> sub_refits;
      sub_bvhs.reserve(bvhs.size());
      sub_refits.reserve(bvhs.size());

      for (size_t k = 0; k < bvhs.size(); ++k) {
        BVH *bvh = bvhs[k];
        BVHMulti *const bvh_multi = static_cast<BVHMulti *>(bvh);

        if (!bvh_multi->sub_bvhs[sub_idx]) {
          BVHParams params = bvh->params;
          if (layout == BVH_LAYOUT_MULTI_OPTIX) {
            params.bvh_layout = BVH_LAYOUT_OPTIX;
          }
          else {
            params.bvh_layout = (sub.device->info.type == DEVICE_OPTIX) ? BVH_LAYOUT_OPTIX :
                                                                          BVH_LAYOUT_EMBREE;
          }

          /* Skip building a bottom level acceleration structure for non-instanced geometry on
           * Embree (since they are put into the top level directly, see bvh_embree.cpp). */
          if (!params.top_level && params.bvh_layout == BVH_LAYOUT_EMBREE &&
              !bvh->geometry[0]->is_instanced())
          {
            continue;
          }

          bvh_multi->sub_bvhs[sub_idx] = BVH::create(
              params, bvh->geometry, bvh->objects, sub.device.get());
        }

        if (bvh_multi->sub_bvhs[sub_idx]) {
          sub_bvhs.push_back(bvh_multi->sub_bvhs[sub_idx].get());
          sub_refits.push_back(refits[k]);
        }
      }

      if (!sub_bvhs.empty()) {
        if (!sub.device->bevel_build_bvh_batch(sub_bvhs, sub_refits, progress)) {
          for (size_t k = 0; k < sub_bvhs.size(); ++k) {
            if (progress.get_cancel()) {
              break;
            }
            sub.device->build_bvh(sub_bvhs[k], progress, sub_refits[k]);
          }
        }
      }

      sub_idx++;
    }

    return true;
  }
  /* BEVEL: BV-OPTIX-ASYNC-BVH end */

  OSLGlobals *get_cpu_osl_memory() override
  {
    /* Always return the OSL memory of the CPU device (this works since the constructor above
     * guarantees that CPU devices are always added to the back). */
    if (devices.size() > 1 && devices.back().device->info.type != DEVICE_CPU) {
      return nullptr;
    }
    return devices.back().device->get_cpu_osl_memory();
  }

  device_ptr mem_device_ptr(const device_memory &mem, Device *sub_device) override
  {
    if (mem.device == sub_device) {
      return mem.device_pointer;
    }

    device_ptr key = mem.device_pointer;
    if (key == 0) {
      return device_ptr(0);
    }

    for (SubDevice &sub : devices) {
      if (sub.device.get() == sub_device) {
        /* Memory may be owned by a peer device when distributing memory across devices. */
        SubDevice *owner_sub = find_matching_mem_device(key, sub);
        return ptr_map_find(*owner_sub, key);
      }
    }

    assert(!"MultiDevice::mem_device_ptr could not find sub_device");
    return device_ptr(0);
  }

  void set_image_cache_func(KernelImageLoadRequestedCPU image_load_requested_cpu,
                            KernelImageLoadRequestedGPU image_load_requested_gpu) override
  {
    for (SubDevice &sub : devices) {
      sub.device->set_image_cache_func(image_load_requested_cpu, image_load_requested_gpu);
    }
  }

  bool is_resident(device_ptr key, Device *sub_device) override
  {
    for (SubDevice &sub : devices) {
      if (sub.device.get() == sub_device) {
        return find_matching_mem_device(key, sub)->device.get() == sub_device;
      }
    }
    return false;
  }

  SubDevice *find_matching_mem_device(device_ptr key, SubDevice &sub)
  {
    assert(key != 0 && (sub.peer_island_index >= 0 || ptr_map_contains(sub, key)));

    /* Get the memory owner of this key (first try current device, then peer devices) */
    SubDevice *owner_sub = &sub;
    if (!ptr_map_contains(*owner_sub, key)) {
      for (SubDevice *island_sub : peer_islands[sub.peer_island_index]) {
        if (island_sub != owner_sub && ptr_map_contains(*island_sub, key)) {
          owner_sub = island_sub;
        }
      }
    }
    return owner_sub;
  }

  SubDevice *find_suitable_mem_device(device_ptr key, const Island island)
  {
    assert(!island.empty());

    /* Get the memory owner of this key or the device with the lowest memory usage when new */
    SubDevice *owner_sub = island.front();
    for (SubDevice *island_sub : island) {
      if (key ? ptr_map_contains(*island_sub, key) :
                (island_sub->device->stats.mem_used < owner_sub->device->stats.mem_used))
      {
        owner_sub = island_sub;
      }
    }
    return owner_sub;
  }

  device_ptr find_matching_mem(device_ptr key, SubDevice &sub)
  {
    return ptr_map_find(*find_matching_mem_device(key, sub), key);
  }

  /* Islands to allocate memory in, with one allocation per island. */
  vector<Island> mem_islands(const device_memory &mem) const
  {
    vector<Island> islands;
    for (const vector<SubDevice *> &peer_island : peer_islands) {
      if (!(mem.flags & MEM_FLAG_PER_DEVICE)) {
        islands.emplace_back(peer_island);
        continue;
      }

      for (SubDevice *const &sub : peer_island) {
        islands.emplace_back(&sub, 1);
      }
    }
    return islands;
  }

  void *host_alloc(const MemoryType type, const size_t size) override
  {
    for (SubDevice &sub : devices) {
      if (sub.device->info.type != DEVICE_CPU) {
        return sub.device->host_alloc(type, size);
      }
    }

    return Device::host_alloc(type, size);
  }

  void host_free(const MemoryType type, void *host_pointer, const size_t size) override
  {
    for (SubDevice &sub : devices) {
      if (sub.device->info.type != DEVICE_CPU) {
        sub.device->host_free(type, host_pointer, size);
        return;
      }
    }

    Device::host_free(type, host_pointer, size);
  }

  void mem_alloc(device_memory &mem) override
  {
    device_ptr key = unique_key++;

    assert(mem.type == MEM_READ_ONLY || mem.type == MEM_READ_WRITE || mem.type == MEM_DEVICE_ONLY);
    /* The remaining memory types can be distributed across devices */
    for (const Island island : mem_islands(mem)) {
      SubDevice *owner_sub = find_suitable_mem_device(key, island);
      mem.device = owner_sub->device.get();
      mem.device_pointer = 0;
      mem.device_size = 0;

      owner_sub->device->mem_alloc(mem);
      ptr_map_set(*owner_sub, key, mem.device_pointer);
    }

    mem.device = this;
    mem.device_pointer = key;
    stats.mem_alloc(mem.device_size);
  }

  void mem_copy_to(device_memory &mem) override
  {
    device_ptr existing_key = mem.device_pointer;
    device_ptr key = (existing_key) ? existing_key : unique_key++;
    size_t existing_size = mem.device_size;

    for (const Island island : mem_islands(mem)) {
      SubDevice *owner_sub = find_suitable_mem_device(existing_key, island);
      mem.device = owner_sub->device.get();
      mem.device_pointer = (existing_key) ? ptr_map_find(*owner_sub, existing_key) : 0;
      mem.device_size = existing_size;

      owner_sub->device->mem_copy_to(mem);
      ptr_map_set(*owner_sub, key, mem.device_pointer);

      if (mem.type == MEM_GLOBAL || mem.type == MEM_IMAGE_TEXTURE) {
        /* Need to create texture objects and update pointer in kernel globals on all devices */
        for (SubDevice *island_sub : island) {
          if (island_sub != owner_sub) {
            island_sub->device->mem_copy_to(mem);
          }
        }
      }
    }

    mem.device = this;
    mem.device_pointer = key;
    stats.mem_alloc(mem.device_size - existing_size);
  }

  /* BEVEL: Phase 3C Dirty-Tile Sub-Rect Upload begin */
  bool bevel_image_copy_to_subrect(device_image &mem,
                                   const size_t x_offset,
                                   const size_t y_offset,
                                   const size_t width,
                                   const size_t height) override
  {
    const device_ptr existing_key = mem.device_pointer;
    if (existing_key == 0) {
      return false;
    }

    Device *const orig_device = mem.device;
    bool all_ok = true;
    for (const Island island : mem_islands(mem)) {
      SubDevice *owner_sub = find_suitable_mem_device(existing_key, island);
      const device_ptr sub_ptr = ptr_map_find(*owner_sub, existing_key);
      if (sub_ptr == 0) {
        all_ok = false;
        break;
      }

      if (owner_sub->device->has_unified_image_memory_all()) {
        /* Host write is already visible to unified-memory sub-devices (e.g. CPU in GPU+CPU). */
        continue;
      }

      mem.device = owner_sub->device.get();
      mem.device_pointer = sub_ptr;
      if (!owner_sub->device->bevel_image_copy_to_subrect(
              mem, x_offset, y_offset, width, height))
      {
        all_ok = false;
        break;
      }
    }

    mem.device = orig_device;
    mem.device_pointer = existing_key;
    return all_ok;
  }
  /* BEVEL: Phase 3C Dirty-Tile Sub-Rect Upload end */

  void mem_move_to_host(device_memory &mem) override
  {
    assert(mem.type == MEM_GLOBAL || mem.type == MEM_IMAGE_TEXTURE);

    device_ptr existing_key = mem.device_pointer;
    device_ptr key = (existing_key) ? existing_key : unique_key++;
    size_t existing_size = mem.device_size;

    for (const Island island : mem_islands(mem)) {
      SubDevice *owner_sub = find_suitable_mem_device(existing_key, island);
      mem.device = owner_sub->device.get();
      mem.device_pointer = (existing_key) ? ptr_map_find(*owner_sub, existing_key) : 0;
      mem.device_size = existing_size;

      if (!owner_sub->device->is_shared(
              mem.shared_pointer, mem.device_pointer, owner_sub->device.get()))
      {
        owner_sub->device->mem_move_to_host(mem);
        ptr_map_set(*owner_sub, key, mem.device_pointer);

        /* Need to create texture objects and update pointer in kernel globals on all devices */
        for (SubDevice *island_sub : island) {
          if (island_sub != owner_sub) {
            island_sub->device->mem_move_to_host(mem);
          }
        }
      }
    }

    mem.device = this;
    mem.device_pointer = key;
    stats.mem_alloc(mem.device_size - existing_size);
  }

  bool is_shared(const void *shared_pointer, const device_ptr key, Device *sub_device) override
  {
    if (key == 0) {
      return false;
    }

    for (SubDevice &sub : devices) {
      if (sub.device.get() == sub_device) {
        /* Memory may be owned by a peer device when distributing memory across devices. */
        SubDevice *owner_sub = find_matching_mem_device(key, sub);
        const device_ptr ptr = ptr_map_find(*owner_sub, key);
        if (ptr == 0) {
          return false;
        }
        return owner_sub->device->is_shared(shared_pointer, ptr, owner_sub->device.get());
      }
    }

    assert(!"is_shared failed to find matching device");
    return false;
  }

  void mem_or_from_device(device_memory &mem) override
  {
    device_ptr key = mem.device_pointer;

    for (const Island island : mem_islands(mem)) {
      SubDevice *owner_sub = find_matching_mem_device(key, *island.front());
      mem.device = owner_sub->device.get();
      mem.device_pointer = ptr_map_find(*owner_sub, key);
      owner_sub->device->mem_or_from_device(mem);
    }

    mem.device = this;
    mem.device_pointer = key;
  }

  void mem_copy_from(
      device_memory &mem, const size_t y, size_t w, const size_t h, size_t elem) override
  {
    device_ptr key = mem.device_pointer;
    const size_t sub_h = h / devices.size();
    size_t i = 0;

    for (SubDevice &sub : devices) {
      size_t sy = y + i * sub_h;
      size_t sh = (i == (size_t)devices.size() - 1) ? h - sub_h * i : sub_h;

      SubDevice *owner_sub = find_matching_mem_device(key, sub);
      mem.device = owner_sub->device.get();
      mem.device_pointer = ptr_map_find(*owner_sub, key);

      owner_sub->device->mem_copy_from(mem, sy, w, sh, elem);
      i++;
    }

    mem.device = this;
    mem.device_pointer = key;
  }

  void mem_zero(device_memory &mem) override
  {
    device_ptr existing_key = mem.device_pointer;
    device_ptr key = (existing_key) ? existing_key : unique_key++;
    size_t existing_size = mem.device_size;

    for (const Island island : mem_islands(mem)) {
      SubDevice *owner_sub = find_suitable_mem_device(existing_key, island);
      mem.device = owner_sub->device.get();
      mem.device_pointer = (existing_key) ? ptr_map_find(*owner_sub, existing_key) : 0;
      mem.device_size = existing_size;

      owner_sub->device->mem_zero(mem);
      ptr_map_set(*owner_sub, key, mem.device_pointer);
    }

    mem.device = this;
    mem.device_pointer = key;
    stats.mem_alloc(mem.device_size - existing_size);
  }

  void mem_free(device_memory &mem) override
  {
    device_ptr key = mem.device_pointer;
    size_t existing_size = mem.device_size;

    /* Free memory that was allocated for all devices (see above) on each device */
    for (const Island island : mem_islands(mem)) {
      SubDevice *owner_sub = find_matching_mem_device(key, *island.front());
      mem.device = owner_sub->device.get();
      mem.device_pointer = ptr_map_find(*owner_sub, key);
      mem.device_size = existing_size;

      owner_sub->device->mem_free(mem);
      ptr_map_erase(*owner_sub, key);

      if (mem.type == MEM_IMAGE_TEXTURE) {
        /* Free texture objects on all devices */
        for (SubDevice *island_sub : island) {
          if (island_sub != owner_sub) {
            island_sub->device->mem_free(mem);
          }
        }
      }
    }

    mem.device = this;
    mem.device_pointer = 0;
    mem.device_size = 0;
    stats.mem_free(existing_size);
  }

  void const_copy_to(const char *name, void *host, const size_t size) override
  {
    for (SubDevice &sub : devices) {
      sub.device->const_copy_to(name, host, size);
    }
  }

  int device_number(Device *sub_device) override
  {
    int i = 0;

    for (SubDevice &sub : devices) {
      if (sub.device.get() == sub_device) {
        return i;
      }
      i++;
    }

    return -1;
  }

  void foreach_device(const std::function<void(Device *)> &callback) override
  {
    for (SubDevice &sub : devices) {
      sub.device->foreach_device(callback);
    }
  }

  bool has_unified_image_memory_all() const override
  {
    for (const SubDevice &sub : devices) {
      if (!sub.device->has_unified_image_memory_all()) {
        return false;
      }
    }
    return true;
  }

  /* BEVEL: BV-B9-1 begin */
  void bevel_flush_delayed_frees() override
  {
    for (SubDevice &sub : devices) {
      sub.device->bevel_flush_delayed_frees();
    }
  }

  /* Forwarded to every sub-device with the same (tightest-device) budget. A sub-device only
   * moves allocations it owns alone (`bevel_vram_reclaim_is_eligible`); memory reached through
   * this multi-device's keys is never moved, so in practice multi-device sessions do not reclaim.
   */
  size_t bevel_reclaim_host_memory(const BevelVramReclaimBudget &budget) override
  {
    size_t reclaimed = 0;
    for (SubDevice &sub : devices) {
      reclaimed += sub.device->bevel_reclaim_host_memory(budget);
    }
    return reclaimed;
  }
  /* BEVEL: BV-B9-1 end */

  /* BEVEL: Phase 3A begin */
  void set_bevel_shader_specialization(bool enabled) override
  {
    for (SubDevice &sub : devices) {
      sub.device->set_bevel_shader_specialization(enabled);
    }
  }

  void optimize_for_scene(Scene *scene) override
  {
    for (SubDevice &sub : devices) {
      sub.device->optimize_for_scene(scene);
    }
  }
  /* BEVEL: Phase 3A end */

  /* BEVEL: BV-SPEC-PREFETCH begin */
  void bevel_prefetch_spec_modules(Scene *scene) override
  {
    for (SubDevice &sub : devices) {
      sub.device->bevel_prefetch_spec_modules(scene);
    }
  }

  void bevel_cancel_spec_prefetch() override
  {
    for (SubDevice &sub : devices) {
      sub.device->bevel_cancel_spec_prefetch();
    }
  }
  /* BEVEL: BV-SPEC-PREFETCH end */

  /* BEVEL: BV-OPTIX-ASYNC-BVH begin */
  void set_bevel_async_bvh(bool enabled) override
  {
    for (SubDevice &sub : devices) {
      sub.device->set_bevel_async_bvh(enabled);
    }
  }
  /* BEVEL: BV-OPTIX-ASYNC-BVH end */
};

unique_ptr<Device> device_multi_create(const DeviceInfo &info,
                                       Stats &stats,
                                       Profiler &profiler,
                                       bool headless)
{
  return make_unique<MultiDevice>(info, stats, profiler, headless);
}

CCL_NAMESPACE_END
