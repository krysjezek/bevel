/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#ifdef WITH_OPTIX

#  include "device/cuda/queue.h"

CCL_NAMESPACE_BEGIN

class OptiXDevice;

/* Base class for CUDA queues. */
class OptiXDeviceQueue : public CUDADeviceQueue {
 public:
  OptiXDeviceQueue(OptiXDevice *device);
  /* BEVEL: BV-P1-2 begin */
  ~OptiXDeviceQueue() override;
  OptiXDeviceQueue(const OptiXDeviceQueue &) = delete;
  OptiXDeviceQueue &operator=(const OptiXDeviceQueue &) = delete;
  /* BEVEL: BV-P1-2 end */

  void init_execution() override;

  bool enqueue(DeviceKernel kernel,
               const int work_size,
               const DeviceKernelArguments &args) override;

  /* BEVEL: BV-P1-2 begin */
  bool synchronize() override;

 private:
  /* Pinned host ring buffer for staging per-launch OptiX kernel arguments so cuMemcpyHtoDAsync
   * stays asynchronous on cuda_stream_ without draining the stream on every enqueue. */
  struct LaunchParamsStagingSlot {
    device_ptr path_index_array;
    device_ptr render_buffer;
    device_ptr shader_eval_cache_miss;
    int32_t shader_eval_offset;
    int32_t num_tiles;
    int32_t max_tile_work_size;
  };

  static constexpr size_t kLaunchParamRingSize = 64;

  LaunchParamsStagingSlot *pinned_launch_params_ = nullptr;
  size_t pinned_launch_params_cursor_ = 0;
  bool pinned_launch_params_failed_ = false;
  /* BEVEL: BV-P1-2 end */
};

CCL_NAMESPACE_END

#endif /* WITH_OPTIX */
