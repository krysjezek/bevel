/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_CUDA

#  include "device/cuda/queue.h"

/* BEVEL: BV-PASS-FAST begin */
#  include <algorithm>
#  include <cstdlib>
#  include <cstring>
/* BEVEL: BV-PASS-FAST end */

#  include "device/cuda/device_impl.h"
#  include "device/cuda/graphics_interop.h"
#  include "device/cuda/kernel.h"

#  include "kernel/device/gpu/block_sizes.h"
#  include "util/debug.h"

CCL_NAMESPACE_BEGIN

/* CUDADeviceQueue */

CUDADeviceQueue::CUDADeviceQueue(CUDADevice *device)
    : DeviceQueue(device), cuda_device_(device), cuda_stream_(nullptr)
{
  const CUDAContextScope scope(cuda_device_);
  cuda_device_assert(cuda_device_, cuStreamCreate(&cuda_stream_, CU_STREAM_NON_BLOCKING));
}

CUDADeviceQueue::~CUDADeviceQueue()
{
  const CUDAContextScope scope(cuda_device_);
  /* BEVEL: BV-PASS-FAST begin */
  bevel_free_d2h_staging();
  /* BEVEL: BV-PASS-FAST end */
  cuStreamDestroy(cuda_stream_);
}

ConcurrentStatesParams CUDADeviceQueue::concurrent_states_params() const
{
  const int max_num_threads = cuda_device_->get_num_multiprocessors() *
                              cuda_device_->get_max_num_threads_per_multiprocessor();

  /* Only shrink to fit within available memory. Growing up to 10x does show
   * performance improvements, however it causes TDR timeouts, too much memory
   * usage when there are multiple Blender instances, etc. */
  ConcurrentStatesParams params;
  params.baseline = max(max_num_threads, 65536) * 16;
  params.min = params.baseline / 2;
  params.max = params.baseline;
  return params;
}

void CUDADeviceQueue::get_memory_info(size_t &total, size_t &free) const
{
  cuda_device_->get_device_memory_info(total, free);
}

int CUDADeviceQueue::num_sort_partitions(int max_num_paths, uint max_scene_shaders) const
{
  /* Sort partitioning becomes less effective when more shaders are in the wavefront. Also need to
   * ensure the amount of shared memory required is within the limit. */
  if (max_scene_shaders < min(300, cuda_device_->max_shared_mem_bytes / (int)sizeof(int))) {
    return max(max_num_paths / 65536, 1);
  }
  else {
    return 1;
  }
}

bool CUDADeviceQueue::supports_local_atomic_sort() const
{
  return DebugFlags().cuda.use_local_atomic_sort;
}

void CUDADeviceQueue::init_execution()
{
  /* Synchronize all textures and memory copies before executing task.
   * Use default stream (nullptr) since that's what we will synchronize
   * here to ensure all scene data is copied. */
  CUDAContextScope scope(cuda_device_);
  cuda_device_->load_image_info(nullptr);
  cuda_device_assert(cuda_device_, cuCtxSynchronize());

  /* BEVEL: Phase 3A begin */
  cuda_device_->adopt_pending_specialized_modules();
  /* BEVEL: Phase 3A end */
  /* BEVEL: BV-PASS-FAST begin */
  /* Allow pinned D2H staging to recover on the next render after a transient host-alloc failure. */
  bevel_d2h_staging_failed_ = false;
  /* BEVEL: BV-PASS-FAST end */

  debug_init_execution();
}

void CUDADeviceQueue::load_image_info()
{
  CUDAContextScope scope(cuda_device_);
  cuda_device_->load_image_info(this);
}

/* BEVEL: Phase 3A begin */
void CUDADeviceQueue::bevel_poll_specialized_kernels()
{
  cuda_device_->adopt_pending_specialized_modules();
}
/* BEVEL: Phase 3A end */

bool CUDADeviceQueue::enqueue(DeviceKernel kernel,
                              const int work_size,
                              const DeviceKernelArguments &args)
{
  if (cuda_device_->have_error()) {
    return false;
  }

  debug_enqueue_begin(kernel, work_size);

  const CUDAContextScope scope(cuda_device_);

  /* Update image info in case integrator memory alloc caused texture to move to host. */
  if (cuda_device_->load_image_info(nullptr)) {
    cuda_device_assert(cuda_device_, cuCtxSynchronize());
    if (cuda_device_->have_error()) {
      return false;
    }
  }

  /* Compute kernel launch parameters. */
  /* BEVEL: Phase 3A begin */
  const CUDADeviceKernel &cuda_kernel = cuda_device_->get_active_kernel(kernel);
  /* BEVEL: Phase 3A end */

  int num_threads_per_block = cuda_kernel.num_threads_per_block;
  int shared_mem_bytes = 0;

  switch (kernel) {
    case DEVICE_KERNEL_INTEGRATOR_QUEUED_PATHS_ARRAY:
    case DEVICE_KERNEL_INTEGRATOR_QUEUED_SHADOW_PATHS_ARRAY:
    case DEVICE_KERNEL_INTEGRATOR_ACTIVE_PATHS_ARRAY:
    case DEVICE_KERNEL_INTEGRATOR_TERMINATED_PATHS_ARRAY:
    case DEVICE_KERNEL_INTEGRATOR_SORTED_PATHS_ARRAY:
    case DEVICE_KERNEL_INTEGRATOR_COMPACT_PATHS_ARRAY:
    case DEVICE_KERNEL_INTEGRATOR_TERMINATED_SHADOW_PATHS_ARRAY:
    case DEVICE_KERNEL_INTEGRATOR_COMPACT_SHADOW_PATHS_ARRAY:
      /* See parall_active_index.h for why this amount of shared memory is needed. */
      shared_mem_bytes = (num_threads_per_block + 1) * sizeof(int);
      break;

    case DEVICE_KERNEL_INTEGRATOR_SORT_BUCKET_PASS:
    case DEVICE_KERNEL_INTEGRATOR_SORT_WRITE_PASS:
      num_threads_per_block = GPU_PARALLEL_SORT_BLOCK_SIZE;
      shared_mem_bytes = cuda_device_->scene_max_shaders_ * sizeof(int);
      break;

    default:
      break;
  }

  const int num_blocks = divide_up(work_size, num_threads_per_block);

  /* BEVEL: BV-SHADOW-DIRECT begin */
  /* The Bevel CUDA variant (`kernel_bevel_sm_XX`) compiles `kernel_gpu_integrator_intersect_shadow`
   * with a 3rd `render_buffer` argument while the stock cubin (`kernel_sm_XX`) takes 2 arguments.
   * Guard both directions so there is never a CUDA ABI mismatch when `bevel_variant_module_` is
   * active with `BV-SHADOW-DIRECT` disabled (2 args passed -> pad null 3rd arg) or if a stock
   * cubin ever receives >2 args. */
  void **kernel_params = const_cast<void **>(args.values);
  void *padded_params[5];
  device_ptr null_render_buffer = 0;
  if (kernel == DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW) {
    if (cuda_device_->bevel_variant_module_ && args.count == 2) {
      padded_params[0] = args.values[0];
      padded_params[1] = args.values[1];
      padded_params[2] = &null_render_buffer;
      kernel_params = padded_params;
    }
    else if (!cuda_device_->bevel_variant_module_ && args.count > 2) {
      padded_params[0] = args.values[0];
      padded_params[1] = args.values[1];
      kernel_params = padded_params;
    }
  }
  /* BEVEL: BV-SHADOW-DIRECT end */
  /* BEVEL: BV-WAVEFRONT-SLIM begin */
  /* The Bevel CUDA variant (`kernel_bevel_sm_XX`) compiles `integrator_compact_states` and
   * `integrator_compact_shadow_states` with an optional 5th `num_compact_paths` device pointer
   * while the stock cubin (`kernel_sm_XX`) takes 4 arguments. Pad a null 5th pointer when
   * `bevel_variant_module_` is active with 4 args, or truncate to 4 args on the stock module. */
  device_ptr null_num_compact_paths = 0;
  if (kernel == DEVICE_KERNEL_INTEGRATOR_COMPACT_STATES ||
      kernel == DEVICE_KERNEL_INTEGRATOR_COMPACT_SHADOW_STATES)
  {
    if (cuda_device_->bevel_variant_module_ && args.count == 4) {
      padded_params[0] = args.values[0];
      padded_params[1] = args.values[1];
      padded_params[2] = args.values[2];
      padded_params[3] = args.values[3];
      padded_params[4] = &null_num_compact_paths;
      kernel_params = padded_params;
    }
    else if (!cuda_device_->bevel_variant_module_ && args.count > 4) {
      padded_params[0] = args.values[0];
      padded_params[1] = args.values[1];
      padded_params[2] = args.values[2];
      padded_params[3] = args.values[3];
      kernel_params = padded_params;
    }
  }
  /* BEVEL: BV-WAVEFRONT-SLIM end */
  /* BEVEL: BV-PATH-POOL-SLIM begin */
  /* The Bevel CUDA variant (`kernel_bevel_sm_XX`) compiles `integrator_reset` with a 2nd
   * `num_shadow_states` argument while the stock cubin (`kernel_sm_XX`) takes 1 argument.
   * Guard both directions so 1-arg callers (e.g. COMPACT_ASYNC disabled under `kernel_bevel`)
   * and 2-arg callers never mismatch the loaded module ABI. */
  if (kernel == DEVICE_KERNEL_INTEGRATOR_RESET) {
    if (cuda_device_->bevel_variant_module_ && args.count == 1) {
      padded_params[0] = args.values[0];
      padded_params[1] = args.values[0];
      kernel_params = padded_params;
    }
    else if (!cuda_device_->bevel_variant_module_ && args.count > 1) {
      padded_params[0] = args.values[0];
      kernel_params = padded_params;
    }
  }
  /* BEVEL: BV-PATH-POOL-SLIM end */

  /* Launch kernel. */
  assert_success(cuLaunchKernel(cuda_kernel.function,
                                num_blocks,
                                1,
                                1,
                                num_threads_per_block,
                                1,
                                1,
                                shared_mem_bytes,
                                cuda_stream_,
                                kernel_params,
                                nullptr),
                 "enqueue");

  debug_enqueue_end();

  return !(cuda_device_->have_error());
}

bool CUDADeviceQueue::synchronize()
{
  if (cuda_device_->have_error()) {
    return false;
  }

  const CUDAContextScope scope(cuda_device_);
  assert_success(cuStreamSynchronize(cuda_stream_), "synchronize");

  debug_synchronize();

  return !(cuda_device_->have_error());
}

void CUDADeviceQueue::zero_to_device(device_memory &mem)
{
  assert(mem.type != MEM_IMAGE_TEXTURE);

  if (mem.memory_size() == 0) {
    return;
  }

  /* Allocate on demand. */
  if (mem.device_pointer == 0) {
    if (mem.type == MEM_GLOBAL) {
      cuda_device_->global_alloc(mem);
    }
    else {
      cuda_device_->mem_alloc(mem);
    }
  }

  /* Zero memory on device. */
  device_ptr d_ptr = mem.device->mem_device_ptr(mem, cuda_device_);
  assert(d_ptr != 0);

  const CUDAContextScope scope(cuda_device_);
  assert_success(cuMemsetD8Async((CUdeviceptr)d_ptr, 0, mem.memory_size(), cuda_stream_),
                 "zero_to_device");
}

void CUDADeviceQueue::copy_to_device(device_memory &mem)
{
  assert(mem.type != MEM_IMAGE_TEXTURE);

  if (mem.memory_size() == 0) {
    return;
  }

  /* Allocate on demand. */
  if (mem.device_pointer == 0) {
    if (mem.type == MEM_GLOBAL) {
      cuda_device_->global_alloc(mem);
    }
    else {
      cuda_device_->mem_alloc(mem);
    }
  }

  device_ptr d_ptr = mem.device->mem_device_ptr(mem, cuda_device_);
  assert(d_ptr != 0);
  assert(mem.host_pointer != nullptr);

  if (mem.is_shared(cuda_device_) && mem.host_pointer == mem.shared_pointer) {
    return;
  }

  /* Copy memory to device. */
  const CUDAContextScope scope(cuda_device_);
  assert_success(
      cuMemcpyHtoDAsync((CUdeviceptr)d_ptr, mem.host_pointer, mem.memory_size(), cuda_stream_),
      "copy_to_device");
}

void CUDADeviceQueue::copy_from_device(device_memory &mem)
{
  assert(mem.type != MEM_GLOBAL && mem.type != MEM_IMAGE_TEXTURE);

  if (mem.memory_size() == 0) {
    return;
  }

  assert(mem.device_pointer != 0);
  assert(mem.host_pointer != nullptr);

  if (mem.is_shared(cuda_device_) && mem.host_pointer == mem.shared_pointer) {
    return;
  }

  /* Copy memory from device. */
  const CUDAContextScope scope(cuda_device_);
  assert_success(
      cuMemcpyDtoHAsync(
          mem.host_pointer, (CUdeviceptr)mem.device_pointer, mem.memory_size(), cuda_stream_),
      "copy_from_device");
}

/* BEVEL: BV-PASS-FAST begin */
bool CUDADeviceQueue::bevel_ensure_d2h_staging()
{
  if (bevel_d2h_pinned_[0] != nullptr && bevel_d2h_pinned_[1] != nullptr &&
      bevel_d2h_events_[0] != nullptr && bevel_d2h_events_[1] != nullptr)
  {
    return true;
  }

  if (bevel_d2h_staging_failed_) {
    return false;
  }

  for (int i = 0; i < 2; ++i) {
    if (bevel_d2h_pinned_[i] == nullptr) {
      if (cuMemAllocHost(&bevel_d2h_pinned_[i], kBevelPinnedD2HChunkBytes) != CUDA_SUCCESS) {
        bevel_free_d2h_staging();
        bevel_d2h_staging_failed_ = true;
        return false;
      }
    }
    if (bevel_d2h_events_[i] == nullptr) {
      if (cuEventCreate(&bevel_d2h_events_[i], CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
        bevel_free_d2h_staging();
        bevel_d2h_staging_failed_ = true;
        return false;
      }
    }
  }

  return true;
}

void CUDADeviceQueue::bevel_free_d2h_staging()
{
  if (cuda_stream_ != nullptr &&
      (bevel_d2h_pinned_[0] != nullptr || bevel_d2h_pinned_[1] != nullptr))
  {
    cuStreamSynchronize(cuda_stream_);
  }
  for (int i = 0; i < 2; ++i) {
    if (bevel_d2h_events_[i] != nullptr) {
      cuEventDestroy(bevel_d2h_events_[i]);
      bevel_d2h_events_[i] = nullptr;
    }
    if (bevel_d2h_pinned_[i] != nullptr) {
      cuMemFreeHost(bevel_d2h_pinned_[i]);
      bevel_d2h_pinned_[i] = nullptr;
    }
  }
  bevel_d2h_staging_failed_ = false;
}

bool CUDADeviceQueue::bevel_copy_from_device_pinned(device_memory &mem)
{
  assert(mem.type != MEM_GLOBAL && mem.type != MEM_IMAGE_TEXTURE);

  static const bool env_disabled = []() {
    const char *val = getenv("BEVEL_DISABLE_PINNED_D2H");
    return val != nullptr && val[0] != '\0' && strcmp(val, "0") != 0;
  }();
  if (env_disabled || cuda_device_->have_error() || bevel_d2h_staging_failed_) {
    return false;
  }

  const size_t total_bytes = mem.memory_size();
  if (total_bytes < kBevelPinnedD2HMinBytes) {
    return false;
  }

  if (mem.device_pointer == 0 || mem.host_pointer == nullptr) {
    return false;
  }

  if (mem.is_shared(cuda_device_) && mem.host_pointer == mem.shared_pointer) {
    return false;
  }

  if (mem.bevel_is_host_pinned_allocated()) {
    return false;
  }

  const CUDAContextScope scope(cuda_device_);
  if (!bevel_ensure_d2h_staging()) {
    return false;
  }

  const CUdeviceptr d_base = static_cast<CUdeviceptr>(mem.device_pointer);
  uint8_t *h_base = static_cast<uint8_t *>(mem.host_pointer);

  size_t offset = 0;
  int slot = 0;
  int pending_slot = -1;
  size_t pending_offset = 0;
  size_t pending_bytes = 0;

  while (offset < total_bytes) {
    const size_t chunk_bytes = std::min(kBevelPinnedD2HChunkBytes, total_bytes - offset);

    const CUresult copy_res = cuMemcpyDtoHAsync(
        bevel_d2h_pinned_[slot], d_base + offset, chunk_bytes, cuda_stream_);
    if (copy_res != CUDA_SUCCESS) {
      assert_success(copy_res, "bevel_copy_from_device_pinned");
      return true;
    }

    const CUresult rec_res = cuEventRecord(bevel_d2h_events_[slot], cuda_stream_);
    if (rec_res != CUDA_SUCCESS) {
      assert_success(rec_res, "bevel_copy_from_device_pinned");
      return true;
    }

    if (pending_slot >= 0) {
      const CUresult sync_res = cuEventSynchronize(bevel_d2h_events_[pending_slot]);
      if (sync_res != CUDA_SUCCESS) {
        assert_success(sync_res, "bevel_copy_from_device_pinned");
        return true;
      }
      memcpy(h_base + pending_offset, bevel_d2h_pinned_[pending_slot], pending_bytes);
    }

    pending_slot = slot;
    pending_offset = offset;
    pending_bytes = chunk_bytes;
    offset += chunk_bytes;
    slot ^= 1;
  }

  if (pending_slot >= 0) {
    const CUresult sync_res = cuEventSynchronize(bevel_d2h_events_[pending_slot]);
    if (sync_res != CUDA_SUCCESS) {
      assert_success(sync_res, "bevel_copy_from_device_pinned");
      return true;
    }
    memcpy(h_base + pending_offset, bevel_d2h_pinned_[pending_slot], pending_bytes);
  }

  return true;
}
/* BEVEL: BV-PASS-FAST end */

void *CUDADeviceQueue::copy_from_device_synchronized(device_memory &mem, vector<uint8_t> &storage)
{
  if (mem.memory_size() == 0) {
    return nullptr;
  }

  storage.resize(mem.memory_size());

  device_ptr d_ptr = mem.device->mem_device_ptr(mem, cuda_device_);
  assert(d_ptr != 0);

  const CUDAContextScope scope(cuda_device_);
  assert_success(
      cuMemcpyDtoHAsync(storage.data(), (CUdeviceptr)d_ptr, mem.memory_size(), cuda_stream_),
      "copy_from_device_synchronized");

  synchronize();
  return storage.data();
}

void CUDADeviceQueue::assert_success(CUresult result, const char *operation)
{
  if (result != CUDA_SUCCESS) {
    const char *name = cuewErrorString(result);
    cuda_device_->set_error(string_printf(
        "%s in CUDA queue %s (%s)", name, operation, debug_active_kernels().c_str()));
  }
}

unique_ptr<DeviceGraphicsInterop> CUDADeviceQueue::graphics_interop_create()
{
  return make_unique<CUDADeviceGraphicsInterop>(this);
}

CCL_NAMESPACE_END

#endif /* WITH_CUDA */
