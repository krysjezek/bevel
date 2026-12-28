/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include <cstdlib>
#include <functional>

#include "bvh/params.h"

#include "device/denoise.h"
#include "device/memory.h"

#include "util/profiling.h"
#include "util/stats.h"
#include "util/string.h"
#include "util/thread.h"
#include "util/types.h"
#include "util/types_image.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class BVH;
class DeviceQueue;
class GraphicsInteropDevice;
class Progress;
class CPUKernels;
class Scene;

struct OSLGlobals;
struct ThreadKernelGlobalsCPU;
/* BEVEL: BV-B9-1 begin */
struct BevelVramReclaimBudget;
/* BEVEL: BV-B9-1 end */
/* BEVEL: BV-B10-2 begin */
struct BevelCutoutBakeImage;
/* BEVEL: BV-B10-2 end */
/* BEVEL: BV-SMART-UPSCALE-GPU begin */
struct BevelSmartUpscaleLanczosParams;
struct BevelSmartUpscaleRcasParams;
/* BEVEL: BV-SMART-UPSCALE-GPU end */

/* Device Types */

enum DeviceType {
  DEVICE_NONE = 0,
  DEVICE_CPU,
  DEVICE_CUDA,
  DEVICE_MULTI,
  DEVICE_OPTIX,
  DEVICE_HIP,
  DEVICE_HIPRT,
  DEVICE_METAL,
  DEVICE_ONEAPI,
  DEVICE_DUMMY,
};

enum DeviceTypeMask {
  DEVICE_MASK_CPU = (1 << DEVICE_CPU),
  DEVICE_MASK_CUDA = (1 << DEVICE_CUDA),
  DEVICE_MASK_OPTIX = (1 << DEVICE_OPTIX),
  DEVICE_MASK_HIP = (1 << DEVICE_HIP),
  DEVICE_MASK_METAL = (1 << DEVICE_METAL),
  DEVICE_MASK_ONEAPI = (1 << DEVICE_ONEAPI),
  DEVICE_MASK_ALL = ~0
};

#define DEVICE_MASK(type) (DeviceTypeMask)(1 << type)

enum KernelOptimizationLevel {
  KERNEL_OPTIMIZATION_LEVEL_OFF = 0,
  KERNEL_OPTIMIZATION_LEVEL_INTERSECT = 1,
  KERNEL_OPTIMIZATION_LEVEL_FULL = 2,

  KERNEL_OPTIMIZATION_NUM_LEVELS
};

enum MetalRTSetting {
  METALRT_OFF = 0,
  METALRT_ON = 1,
  METALRT_AUTO = 2,

  METALRT_NUM_SETTINGS
};

class DeviceInfo {
 public:
  DeviceType type = DEVICE_CPU;
  string description;
  /* used for user preferences, should stay fixed with changing hardware config */
  string id = "CPU";
  int num = 0;
  bool display_device = false;          /* GPU is used as a display device. */
  /* BEVEL: BV-B1-4: true on Windows WDDM GPUs driving an active monitor (even when compute
   * preemption is supported so stock `display_device` stays false). Leaves Stock Cycles
   * completely untouched while letting Bevel cap its default path-state pool for desktop
   * responsiveness / WDDM TDR safety. */
  bool bevel_wddm_display_device = false;
  bool has_nanovdb = false;             /* Support NanoVDB volumes. */
  bool has_mnee_ = true;                /* Support MNEE. */
  bool has_osl = false;                 /* Support Open Shading Language. */
  bool has_guiding = false;             /* Support path guiding. */
  bool has_profiling = false;           /* Supports runtime collection of profiling info. */
  bool has_peer_memory = false;         /* GPU has P2P access to memory of another GPU. */
  bool has_gpu_queue = false;           /* Device supports GPU queue. */
  bool use_hardware_raytracing = false; /* Use hardware instructions to accelerate ray tracing. */
  bool use_metalrt_by_default = false;  /* Use MetalRT by default. */
  /* Indicate that device execution has been optimized by Blender or vendor developers.
   * For LTS versions, this helps communicate that newer versions may have better performance. */
  bool has_execution_optimization = true;
  /* True if device's driver is above the minimal Blender required version, false otherwise.
   * Needed for properly communicating this fact back to the user, who then can choose to upgrade
   * the driver or do nothing.
   *
   * Default value is chosen to be true intentionally - assume compliant unless proven otherwise,
   * especially since CPU devices do not have any minimal versions, as well as some GPU backends,
   * for example CUDA. */
  bool meets_driver_requirement = true;

  KernelOptimizationLevel kernel_optimization_level =
      KERNEL_OPTIMIZATION_LEVEL_FULL;         /* Optimization level applied to path tracing
                                               * kernels (Metal only). */
  DenoiserTypeMask denoisers = DENOISER_NONE; /* Supported denoiser types. */
  int cpu_threads = 0;
  vector<DeviceInfo> multi_devices;
  string error_msg;

  DeviceInfo() = default;

  bool operator==(const DeviceInfo &info) const
  {
    /* Multiple Devices with the same ID would be very bad. */
    assert(id != info.id ||
           (type == info.type && num == info.num && description == info.description));
    return id == info.id && use_hardware_raytracing == info.use_hardware_raytracing &&
           kernel_optimization_level == info.kernel_optimization_level;
  }
  bool operator!=(const DeviceInfo &info) const
  {
    return !(*this == info);
  }

  bool has_mnee() const
  {
    if (!has_mnee_) {
      return false;
    }

    /* Shadow caustics not supported on HIP without hardware ray-tracing, see #160089.
     * This is a more complex condition that can't be determined in device_hip_info,
     * so there is a helper for it here. */
    if (type == DEVICE_HIP && !use_hardware_raytracing) {
      return false;
    }
    for (const DeviceInfo &info : multi_devices) {
      if (info.type == DEVICE_HIP && !info.use_hardware_raytracing) {
        return false;
      }
    }
    return true;
  }
};

/* Device */

class Device {
  friend class device_sub_ptr;

 protected:
  Device(const DeviceInfo &info_, Stats &stats_, Profiler &profiler_, bool headless_)
      : info(info_), stats(stats_), profiler(profiler_), headless(headless_)
  {
  }

  string error_msg;
  KernelImageLoadRequestedGPU image_load_requested_gpu_;

  virtual device_ptr mem_alloc_sub_ptr(device_memory & /*mem*/, size_t /*offset*/, size_t /*size*/)
  {
    /* Only required for devices that implement denoising. */
    assert(false);
    return (device_ptr)0;
  }
  virtual void mem_free_sub_ptr(device_ptr /*ptr*/){};

 public:
  /* noexcept needed to silence TBB warning. */
  virtual ~Device() noexcept(false);

  /* info */
  DeviceInfo info;
  virtual const string &error_message()
  {
    return error_msg;
  }
  bool have_error()
  {
    return !error_message().empty();
  }
  virtual void set_error(const string &error);
  virtual BVHLayoutMask get_bvh_layout_mask(uint64_t kernel_features) const = 0;

  /* statistics */
  Stats &stats;
  Profiler &profiler;
  bool headless = true;

  /* constant memory */
  virtual void const_copy_to(const char *name, void *host, const size_t size) = 0;

  /* load/compile kernels, must be called before adding tasks */
  virtual bool load_kernels(const uint64_t /*kernel_features*/)
  {
    return true;
  }

  virtual bool load_osl_kernels()
  {
    return true;
  }

  /* Request cancellation of any long-running work. */
  virtual void cancel() {}

  /* Report status and return true if device is ready for rendering. */
  virtual bool is_ready(string & /*status*/) const
  {
    return true;
  }

  /* GPU device only functions.
   * These may not be used on CPU or multi-devices. */

  /* Create new queue for executing kernels in. */
  virtual unique_ptr<DeviceQueue> gpu_queue_create();

  /* CPU device only functions.
   * These may not be used on GPU or multi-devices. */

  /* Get CPU kernel functions for native instruction set. */
  static const CPUKernels &get_cpu_kernels();
  /* Acquire thread globals for CPU kernel execution. Creates them if needed,
   * and updates all data pointers from the device's kernel globals. */
  virtual vector<ThreadKernelGlobalsCPU> *acquire_cpu_kernel_thread_globals();
  /* Release thread globals, allowing them to be destroyed. */
  virtual void release_cpu_kernel_thread_globals();
  /* Get OpenShadingLanguage memory buffer. */
  virtual OSLGlobals *get_cpu_osl_memory();

  /* Image Cache. */
  virtual void set_image_cache_func(KernelImageLoadRequestedCPU /*image_load_requested_cpu*/,
                                    KernelImageLoadRequestedGPU image_load_requested_gpu)
  {
    image_load_requested_gpu_ = image_load_requested_gpu;
  }
  void image_load_requested_gpu(DeviceQueue &queue)
  {
    if (image_load_requested_gpu_) {
      image_load_requested_gpu_(queue);
    }
  }

  /* Acceleration structure building. */
  virtual void build_bvh(BVH *bvh, Progress &progress, bool refit);
  /* Used by Metal and OptiX. */
  virtual void release_bvh(BVH * /*bvh*/) {}

  /* BEVEL: BV-B9-1 begin */
  /* Free device memory whose release was delayed (OptiX BVH buffers freed after a rebuild).
   * No-op for devices without delayed frees. Called by Persistent Data VRAM hygiene. */
  virtual void bevel_flush_delayed_frees();
  /* Move scene data that spilled to mapped host memory back to device memory, within `budget`
   * (`device/bevel_vram_reclaim.h`). Returns the bytes moved back. 0 for devices without discrete
   * VRAM; only CUDA/OptiX implement it. Called between frames by host reclaim (Block 9 Part 1b),
   * when no kernel runs. */
  virtual size_t bevel_reclaim_host_memory(const BevelVramReclaimBudget &budget);
  /* BEVEL: BV-B9-1 end */

  /* BEVEL: BV-B10-2 begin */
  /* Fast Cut-Out Shadows: bake (and with `job.verify` verify) the texture-space block grid of one
   * image on this device (`device/bevel_cutout_bake.h`). False where the device cannot (no Bevel
   * kernel variant, image not on the device, or scratch refused for memory): the caller keeps that
   * image's blocks UNKNOWN. */
  virtual bool bevel_cutout_bake(BevelCutoutBakeImage & /*job*/)
  {
    return false;
  }
  /* BEVEL: BV-B10-2 end */

  /* BEVEL: BV-P1-2 begin */
  /* Enable asynchronous pinned staging of per-launch OptiX arguments (Bevel mode only; Stock
   * Cycles mode stays on the stock synchronous path and allocates no pinned staging buffer). */
  virtual void set_bevel_async_launch_params(bool /*enabled*/) {}
  /* BEVEL: BV-P1-2 end */

  /* BEVEL: BV-OPTIX-ASYNC-BVH begin */
  /* Enable two-phase multi-stream batched OptiX BLAS builds and viewport TLAS refit (Bevel mode
   * only; Stock Cycles mode stays on the stock per-BVH path and allocates no batch streams/slabs).
   */
  virtual void set_bevel_async_bvh(bool /*enabled*/) {}
  virtual bool bevel_build_bvh_batch(const vector<BVH *> & /*bvhs*/,
                                     const vector<bool> & /*refits*/,
                                     Progress & /*progress*/)
  {
    return false;
  }
  /* BEVEL: BV-OPTIX-ASYNC-BVH end */

  /* BEVEL: Phase 3A begin */
  /* Enable asynchronous NVRTC CUDA shader specialization (Bevel mode only; Stock Cycles mode
   * never loads NVRTC, never writes cache files, and never dispatches specialized modules). */
  virtual void set_bevel_shader_specialization(bool /*enabled*/) {}
  /* BEVEL: Phase 3A end */

  /* BEVEL: BV-SPEC-PREFETCH begin */
  /* Asynchronously warm-load cached `.bvcs` CUBINs and `CUmodule`s on a background thread during
   * scene sync so `optimize_for_scene()` can adopt them with near-zero main-thread stall. No-op
   * on non-CUDA devices and in Stock Cycles mode. */
  virtual void bevel_prefetch_spec_modules(Scene * /*scene*/) {}
  virtual void bevel_cancel_spec_prefetch() {}
  /* BEVEL: BV-SPEC-PREFETCH end */

  /* BEVEL: BV-P2B-1 begin */
  /* Allocate/free page-locked (pinned) host memory for `MEM_FLAG_HOST_PINNED` buffers (such as
   * wavefront queue counters). Returning `nullptr` falls back cleanly to regular `host_alloc()`.
   */
  virtual void *bevel_host_alloc_pinned(size_t size)
  {
    (void)size;
    return nullptr;
  }
  virtual void bevel_host_free_pinned(void *host_pointer, size_t size)
  {
    (void)host_pointer;
    (void)size;
  }
  /* BEVEL: BV-P2B-1 end */

  /* BEVEL: Phase 3C Dirty-Tile Sub-Rect Upload begin */
  virtual bool bevel_image_copy_to_subrect(device_image & /*mem*/,
                                           size_t /*x_offset*/,
                                           size_t /*y_offset*/,
                                           size_t /*width*/,
                                           size_t /*height*/)
  {
    return false;
  }
  /* BEVEL: Phase 3C Dirty-Tile Sub-Rect Upload end */

  /* BEVEL: Phase 5B begin */
  /* Monotonic epoch bumped whenever the device reloads or swaps its active kernel module. */
  virtual uint64_t bevel_const_copy_epoch() const
  {
    return 0;
  }
  /* Monotonic epoch bumped whenever the device reloads its active kernel module OR binds a new
   * `integrator_state` constant-memory struct, so PathTraceWorkGPU never skips re-binding the
   * main `integrator_state` after a module swap. */
  virtual uint64_t bevel_integrator_state_epoch() const
  {
    return 0;
  }
  /* BEVEL: Phase 5B end */

  /* BEVEL: BV-SMART-UPSCALE-GPU begin */
  /* GPU-resident Smart Upscale kernels (Anti-Ringed Lanczos-3 + AMD FidelityFX FSR 1.0 RCAS) and
   * raw device scratch helpers (allocated directly via `cuMemAlloc` without `generic_alloc`
   * host-mapping side effects). Base defaults return false / 0 so CPU, Metal, HIP, oneAPI, and
   * multi-devices stay transparently on the host TBB path. */
  virtual bool bevel_smart_upscale_gpu_supported() const
  {
    return false;
  }
  virtual bool bevel_smart_upscale_gpu_lanczos(const BevelSmartUpscaleLanczosParams & /*params*/)
  {
    return false;
  }
  virtual bool bevel_smart_upscale_gpu_rcas(const BevelSmartUpscaleRcasParams & /*params*/)
  {
    return false;
  }
  virtual bool bevel_device_buffer_copy_dtod(device_ptr /*dst*/,
                                             device_ptr /*src*/,
                                             size_t /*bytes*/)
  {
    return false;
  }
  virtual device_ptr bevel_device_scratch_alloc(size_t /*bytes*/)
  {
    return 0;
  }
  virtual void bevel_device_scratch_free(device_ptr /*ptr*/) {}
  /* BEVEL: BV-SMART-UPSCALE-GPU end */

  /* Inform of BVH limits, return true to force-rebuild all BVHs and kernels. */
  virtual bool set_bvh_limits(size_t /*instance_count*/, size_t /*max_prim_count*/)
  {
    return false;
  }

  /* multi device */
  virtual int device_number(Device * /*sub_device*/)
  {
    return 0;
  }

  /* Called after kernel texture setup, and prior to integrator state setup. */
  virtual void optimize_for_scene(Scene * /*scene*/) {}

  virtual bool is_resident(device_ptr /*key*/, Device *sub_device)
  {
    /* Memory is always resident if this is not a multi device, regardless of whether the pointer
     * is valid or not (since it may not have been allocated yet). */
    return sub_device == this;
  }

  /* Return the real device pointer for mem on the given sub_device. */
  virtual device_ptr mem_device_ptr(const device_memory &mem, Device *sub_device);

  virtual bool check_peer_access(Device * /*peer_device*/)
  {
    return false;
  }

  /* Return true if all devices have unified image memory, where a host write to an image
   * is immediately visible to the device. */
  virtual bool has_unified_image_memory_all() const
  {
    return false;
  }

  virtual bool is_shared(const void * /*shared_pointer*/,
                         const device_ptr /*device_pointer*/,
                         Device * /*sub_device*/)
  {
    return false;
  }

  /* Graphics resources interoperability.
   *
   * The interoperability comes here by the meaning that the device is capable of computing result
   * directly into a OpenGL, Vulkan or Metal buffer. */

  /* Check display is to be updated using graphics interoperability.
   * The interoperability can not be used is it is not supported by the device. But the device
   * might also force disable the interoperability if it detects that it will be slower than
   * copying pixels from the render buffer. */
  virtual bool should_use_graphics_interop(const GraphicsInteropDevice & /*interop_device*/,
                                           const bool /*log*/ = false)
  {
    return false;
  }

  /* Returns native buffer handle for device pointer. */
  virtual void *get_native_buffer(device_ptr /*ptr*/)
  {
    return nullptr;
  }

  /* BEVEL: BV-B1-4 begin */
  /* Bytes of this device's allocations that live in mapped host memory (textures moved to the
   * host, or allocations that did not fit). 0 for devices without host mapping. */
  virtual size_t bevel_host_mapped_bytes() const
  {
    return 0;
  }
  /* Device-wide free memory (all processes), when the back-end can tell (CUDA/OptiX through
   * NVML, Windows only). False otherwise; callers then use the per-process query. */
  virtual bool bevel_device_wide_free_memory(size_t & /*free*/) const
  {
    return false;
  }
  /* BEVEL: BV-B1-4 end */

  /* Guiding */

  /* Returns path guiding device handle. */
  virtual void *get_guiding_device() const;

  /* Read back a device_memory byte buffer from device and OR values into the host buffer.
   * The host buffer is not zeroed as part of this. */
  virtual void mem_or_from_device(device_memory &mem);

  /* Sub-devices */

  /* Run given callback for every individual device which will be handling rendering.
   * For the single device the callback is called for the device itself. For the multi-device the
   * callback is only called for the sub-devices. */
  virtual void foreach_device(const std::function<void(Device *)> &callback)
  {
    callback(this);
  }

  /* static */
  static unique_ptr<Device> create(const DeviceInfo &info,
                                   Stats &stats,
                                   Profiler &profiler,
                                   bool headless);

  static DeviceType type_from_string(const char *name);
  static string string_from_type(DeviceType type);
  static vector<DeviceType> available_types();
  static vector<DeviceInfo> available_devices(const uint device_type_mask = DEVICE_MASK_ALL);
  static DeviceInfo dummy_device(const string &error_msg = "");
  static string device_capabilities(const uint device_type_mask = DEVICE_MASK_ALL);
  static DeviceInfo get_multi_device(const vector<DeviceInfo> &subdevices,
                                     const int threads,
                                     bool background);

  /* Tag devices lists for update. */
  static void tag_update();

  static void free_memory();

 protected:
  /* Memory allocation, only accessed through device_memory. */
  friend class MultiDevice;
  friend class DeviceServer;
  friend class device_memory;

  virtual void *host_alloc(const MemoryType type, const size_t size);
  virtual void host_free(const MemoryType type, void *host_pointer, const size_t size);

  virtual void mem_alloc(device_memory &mem) = 0;
  virtual void mem_copy_to(device_memory &mem) = 0;
  virtual void mem_move_to_host(device_memory &mem) = 0;
  virtual void mem_copy_from(
      device_memory &mem, const size_t y, size_t w, const size_t h, size_t elem) = 0;
  virtual void mem_zero(device_memory &mem) = 0;
  virtual void mem_free(device_memory &mem) = 0;

 private:
  /* Indicted whether device types and devices lists were initialized. */
  static bool need_types_update, need_devices_update;
  static thread_mutex device_mutex;
  static vector<DeviceInfo> &cuda_devices();
  static vector<DeviceInfo> &optix_devices();
  static vector<DeviceInfo> &cpu_devices();
  static vector<DeviceInfo> &hip_devices();
  static vector<DeviceInfo> &metal_devices();
  static vector<DeviceInfo> &oneapi_devices();
  static uint devices_initialized_mask;
};

/* Device, which is GPU, with some common functionality for GPU back-ends. */
class GPUDevice : public Device {
 protected:
  GPUDevice(const DeviceInfo &info_, Stats &stats_, Profiler &profiler_, bool headless_)
      : Device(info_, stats_, profiler_, headless_),
        image_info(this, "image_info", MEM_GLOBAL, MEM_FLAG_NO_HOST_FALLBACK)
  {
  }

 public:
  ~GPUDevice() noexcept(false) override;

  /* For GPUs that can use bindless textures in some way or another. */
  device_vector<KernelImageInfo> image_info;
  thread_mutex image_info_mutex;
  thread_mutex image_info_resize_mutex;
  bool need_image_info = false;
  /* Returns true if the image info was copied to the device (meaning, some more
   * re-initialization might be needed). */
  virtual bool load_image_info(DeviceQueue *queue);

  /* BEVEL: BV-B1-4 begin */
  size_t bevel_host_mapped_bytes() const override
  {
    return map_host_used;
  }
  /* BEVEL: BV-B1-4 end */

 protected:
  /* Memory allocation, only accessed through device_memory. */
  friend class device_memory;

  bool can_map_host = false;
  size_t map_host_used = 0;
  size_t map_host_limit = 0;
  size_t device_image_headroom = 0;
  size_t device_working_headroom = 0;
  using texMemObject = unsigned long long;
  using arrayMemObject = uintptr_t;
  struct Mem {
    Mem() = default;

    texMemObject texobject = 0;
    arrayMemObject array = 0;
  };
  using MemMap = map<device_memory *, Mem>;
  MemMap device_mem_map;
  thread_mutex device_mem_map_mutex;

  virtual void init_host_memory(const size_t preferred_texture_headroom = 0,
                                const size_t preferred_working_headroom = 0);
  virtual void move_textures_to_host(const size_t size,
                                     const size_t headroom,
                                     const bool for_texture);

  /* Allocation, deallocation and copy functions, with corresponding
   * support of device/host allocations. */
  virtual GPUDevice::Mem *generic_alloc(device_memory &mem, const size_t pitch_padding = 0);
  virtual void generic_free(device_memory &mem);
  virtual void generic_copy_to(device_memory &mem);

  /* total - amount of device memory, free - amount of available device memory */
  virtual void get_device_memory_info(size_t &total, size_t &free) = 0;

  /* Device side memory. */
  virtual bool alloc_device(void *&device_pointer, const size_t size) = 0;
  virtual void free_device(void *device_pointer) = 0;

  /* Shared memory. */
  virtual bool shared_alloc(void *&shared_pointer, const size_t size) = 0;
  virtual void shared_free(void *shared_pointer, const size_t size) = 0;
  bool is_shared(const void *shared_pointer,
                 const device_ptr device_pointer,
                 Device *sub_device) override;
  /* This function should return device pointer corresponding to shared pointer, which
   * is host buffer, allocated in `shared_alloc`. */
  virtual void *shared_to_device_pointer(const void *shared_pointer) = 0;

  /* Memory copy. */
  virtual void copy_host_to_device(void *device_pointer,
                                   void *host_pointer,
                                   const size_t size) = 0;

  /* Update image info on the host, growing buffer if needed. */
  void image_info_update(uint image_info_id, const KernelImageInfo &info);
};

CCL_NAMESPACE_END
