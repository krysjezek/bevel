/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#ifdef WITH_CUDA

#  include "device/memory.h"
#  include "device/queue.h"

#  include "device/cuda/util.h"

CCL_NAMESPACE_BEGIN

class CUDADevice;
class device_memory;

/* Base class for CUDA queues. */
class CUDADeviceQueue : public DeviceQueue {
 public:
  CUDADeviceQueue(CUDADevice *device);
  ~CUDADeviceQueue() override;

  int num_sort_partitions(int max_num_paths, uint max_scene_shaders) const override;
  bool supports_local_atomic_sort() const override;

  void init_execution() override;
  void load_image_info() override;

  /* BEVEL: Phase 3A begin */
  void bevel_poll_specialized_kernels() override;
  /* BEVEL: Phase 3A end */

  bool enqueue(DeviceKernel kernel,
               const int work_size,
               const DeviceKernelArguments &args) override;

  bool synchronize() override;

  void zero_to_device(device_memory &mem) override;
  void copy_to_device(device_memory &mem) override;
  void copy_from_device(device_memory &mem) override;
  /* BEVEL: BV-PASS-FAST begin */
  bool bevel_copy_from_device_pinned(device_memory &mem) override;
  /* BEVEL: BV-PASS-FAST end */
  void *copy_from_device_synchronized(device_memory &mem, vector<uint8_t> &storage) override;

  virtual CUstream stream()
  {
    return cuda_stream_;
  }

  unique_ptr<DeviceGraphicsInterop> graphics_interop_create() override;

 protected:
  CUDADevice *cuda_device_;
  CUstream cuda_stream_;

  /* BEVEL: BV-PASS-FAST begin */
  static constexpr size_t kBevelPinnedD2HChunkBytes = 8 * 1024 * 1024;
  static constexpr size_t kBevelPinnedD2HMinBytes = 1 * 1024 * 1024;
  void *bevel_d2h_pinned_[2] = {nullptr, nullptr};
  CUevent bevel_d2h_events_[2] = {nullptr, nullptr};
  bool bevel_d2h_staging_failed_ = false;

  bool bevel_ensure_d2h_staging();
  void bevel_free_d2h_staging();
  /* BEVEL: BV-PASS-FAST end */

  ConcurrentStatesParams concurrent_states_params() const override;
  void get_memory_info(size_t &total, size_t &free) const override;

  void assert_success(CUresult result, const char *operation);
};

CCL_NAMESPACE_END

#endif /* WITH_CUDA */
