/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_OPTIX

#  include "device/optix/queue.h"
#  include "device/optix/device_impl.h"

/* BEVEL: BV-P1-2 begin */
#  include <cstring>
/* BEVEL: BV-P1-2 end */

#  define __KERNEL_OPTIX__
#  include "kernel/device/optix/globals.h"
/* BEVEL: BV-OPTIX-HW-TRACE begin */
#  include "device/optix/bevel_optix_hw_trace.h"
/* BEVEL: BV-OPTIX-HW-TRACE end */

CCL_NAMESPACE_BEGIN

/* CUDADeviceQueue */

OptiXDeviceQueue::OptiXDeviceQueue(OptiXDevice *device) : CUDADeviceQueue(device)
{
  /* BEVEL: BV-P1-2 -- Pinned staging ring is allocated lazily on first Bevel-mode OptiX launch
   * so Stock Cycles mode allocates zero extra pinned host memory. */
}

/* BEVEL: BV-P1-2 begin */
OptiXDeviceQueue::~OptiXDeviceQueue()
{
  if (pinned_launch_params_ != nullptr) {
    const CUDAContextScope scope(cuda_device_);
    if (cuda_stream_ != nullptr && pinned_launch_params_cursor_ > 0) {
      cuStreamSynchronize(cuda_stream_);
    }
    cuMemFreeHost(pinned_launch_params_);
    pinned_launch_params_ = nullptr;
    pinned_launch_params_cursor_ = 0;
  }
}
/* BEVEL: BV-P1-2 end */

void OptiXDeviceQueue::init_execution()
{
  CUDADeviceQueue::init_execution();
  /* BEVEL: BV-P1-2 begin */
  pinned_launch_params_cursor_ = 0;
  /* BEVEL: BV-P1-2 end */
}

/* BEVEL: BV-P1-2 begin */
bool OptiXDeviceQueue::synchronize()
{
  const bool result = CUDADeviceQueue::synchronize();
  if (result) {
    pinned_launch_params_cursor_ = 0;
  }
  return result;
}
/* BEVEL: BV-P1-2 end */

static bool is_optix_specific_kernel(DeviceKernel kernel, bool osl_shading, bool osl_camera)
{
#  ifdef WITH_OSL
  /* OSL uses direct callables to execute, so shading needs to be done in OptiX if OSL is used. */
  if (osl_shading && device_kernel_has_shading(kernel)) {
    return true;
  }
  if (osl_camera && kernel == DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA) {
    return true;
  }
#  else
  (void)osl_shading;
  (void)osl_camera;
#  endif

  return device_kernel_has_intersection(kernel);
}

bool OptiXDeviceQueue::enqueue(DeviceKernel kernel,
                               const int work_size,
                               const DeviceKernelArguments &args)
{
  OptiXDevice *const optix_device = static_cast<OptiXDevice *>(cuda_device_);

#  ifdef WITH_OSL
  const OSLGlobals *og = static_cast<const OSLGlobals *>(optix_device->get_cpu_osl_memory());
  const bool osl_shading = og->use_shading;
  const bool osl_camera = og->use_camera;
#  else
  const bool osl_shading = false;
  const bool osl_camera = false;
#  endif

  if (!is_optix_specific_kernel(kernel, osl_shading, osl_camera)) {
    return CUDADeviceQueue::enqueue(kernel, work_size, args);
  }

  if (cuda_device_->have_error()) {
    return false;
  }

  debug_enqueue_begin(kernel, work_size);

  const CUDAContextScope scope(cuda_device_);

  const device_ptr sbt_data_ptr = optix_device->sbt_data.device_pointer;
  const device_ptr launch_params_ptr = optix_device->launch_params.device_pointer;

  /* BEVEL: BV-P1-2 begin */
  LaunchParamsStagingSlot *staging_slot = nullptr;
  if (optix_device->bevel_async_launch_params()) {
    if (pinned_launch_params_ == nullptr && !pinned_launch_params_failed_) {
      void *host_ptr = nullptr;
      if (cuMemAllocHost(&host_ptr, kLaunchParamRingSize * sizeof(LaunchParamsStagingSlot)) ==
          CUDA_SUCCESS)
      {
        pinned_launch_params_ = static_cast<LaunchParamsStagingSlot *>(host_ptr);
      }
      else {
        pinned_launch_params_failed_ = true;
      }
    }
    if (pinned_launch_params_ != nullptr) {
      if (pinned_launch_params_cursor_ >= kLaunchParamRingSize) {
        /* All pinned slots may still be in flight on cuda_stream_; drain before wrapping to 0. */
        cuda_device_assert(cuda_device_, cuStreamSynchronize(cuda_stream_));
        if (cuda_device_->have_error()) {
          return false;
        }
        pinned_launch_params_cursor_ = 0;
      }
      staging_slot = &pinned_launch_params_[pinned_launch_params_cursor_++];
    }
  }

  auto set_launch_param = [&](size_t offset, void *staging_dst, size_t size, int arg) {
    const void *src = args.values[arg];
    if (staging_dst != nullptr) {
      memcpy(staging_dst, src, size);
      src = staging_dst;
    }
    cuda_device_assert(
        cuda_device_,
        cuMemcpyHtoDAsync(launch_params_ptr + offset, src, size, cuda_stream_));
  };

  /* BEVEL: P15-B5a begin */
  /* Coalesce contiguous `path_index_array` (offset 0) + `render_buffer` (offset 8) into a single
   * 16-byte `cuMemcpyHtoDAsync` on `INTERSECT_CLOSEST`, Bevel `INTERSECT_SHADOW`, and shading
   * kernels. Keep `coalesced_ptrs` at `enqueue()` scope so fallback (no pinned staging) outlives
   * the `cuStreamSynchronize()` below. */
  static_assert(sizeof(device_ptr) == sizeof(KernelParamsOptiX::path_index_array),
                "device_ptr must match KernelParamsOptiX::path_index_array size");
  static_assert(sizeof(device_ptr) == sizeof(KernelParamsOptiX::render_buffer),
                "device_ptr must match KernelParamsOptiX::render_buffer size");
  static_assert(offsetof(KernelParamsOptiX, render_buffer) ==
                    offsetof(KernelParamsOptiX, path_index_array) + sizeof(device_ptr),
                "KernelParamsOptiX::path_index_array and render_buffer must be contiguous");
  static_assert(offsetof(LaunchParamsStagingSlot, render_buffer) ==
                    offsetof(LaunchParamsStagingSlot, path_index_array) + sizeof(device_ptr),
                "LaunchParamsStagingSlot::path_index_array and render_buffer must be contiguous");

  device_ptr coalesced_ptrs[2];
  int render_buffer_arg = -1;
  if (kernel == DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST || device_kernel_has_shading(kernel)) {
    render_buffer_arg = 1;
  }
  /* BEVEL: BV-SHADOW-DIRECT begin */
  else if (kernel == DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW &&
           optix_device->bevel_variant_pipeline_ && args.count >= 3)
  {
    render_buffer_arg = 2;
  }
  /* BEVEL: BV-SHADOW-DIRECT end */

  if (render_buffer_arg >= 0) {
    device_ptr *const dst = staging_slot ? &staging_slot->path_index_array : coalesced_ptrs;
    memcpy(&dst[0], args.values[0], sizeof(device_ptr));
    memcpy(&dst[1], args.values[render_buffer_arg], sizeof(device_ptr));
    cuda_device_assert(
        cuda_device_,
        cuMemcpyHtoDAsync(launch_params_ptr + offsetof(KernelParamsOptiX, path_index_array),
                          dst,
                          2 * sizeof(device_ptr),
                          cuda_stream_));
  }
  else {
    set_launch_param(offsetof(KernelParamsOptiX, path_index_array),
                     staging_slot ? &staging_slot->path_index_array : nullptr,
                     sizeof(device_ptr),
                     0);
  }
  /* BEVEL: P15-B5a end */
  if (kernel == DEVICE_KERNEL_SHADER_EVAL_DISPLACE ||
      kernel == DEVICE_KERNEL_SHADER_EVAL_BACKGROUND ||
      kernel == DEVICE_KERNEL_SHADER_EVAL_CURVE_SHADOW_TRANSPARENCY ||
      kernel == DEVICE_KERNEL_SHADER_EVAL_VOLUME_DENSITY)
  {
    set_launch_param(offsetof(KernelParamsOptiX, shader_eval_cache_miss),
                     staging_slot ? &staging_slot->shader_eval_cache_miss : nullptr,
                     sizeof(device_ptr),
                     2);
    set_launch_param(offsetof(KernelParamsOptiX, shader_eval_offset),
                     staging_slot ? &staging_slot->shader_eval_offset : nullptr,
                     sizeof(int32_t),
                     3);
  }

  if (kernel == DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA) {
    set_launch_param(offsetof(KernelParamsOptiX, num_tiles),
                     staging_slot ? &staging_slot->num_tiles : nullptr,
                     sizeof(int32_t),
                     1);
    set_launch_param(offsetof(KernelParamsOptiX, render_buffer),
                     staging_slot ? &staging_slot->render_buffer : nullptr,
                     sizeof(device_ptr),
                     2);
    set_launch_param(offsetof(KernelParamsOptiX, max_tile_work_size),
                     staging_slot ? &staging_slot->max_tile_work_size : nullptr,
                     sizeof(int32_t),
                     3);
  }

  if (staging_slot == nullptr) {
    /* Fallback if pinned staging allocation failed: wait until copies from caller's stack
     * variables complete before returning. */
    cuda_device_assert(cuda_device_, cuStreamSynchronize(cuda_stream_));
  }
  /* BEVEL: BV-P1-2 end */

  OptixPipeline pipeline = nullptr;
  OptixShaderBindingTable sbt_params = {};
  /* BEVEL: BV-OPTIX-HW-TRACE begin */
  bool use_subsurface_blas_sbt = false;
  /* BEVEL: BV-OPTIX-HW-TRACE end */

  switch (kernel) {
    case DEVICE_KERNEL_INTEGRATOR_SHADE_BACKGROUND:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_BACKGROUND * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_NEE:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_LIGHT_NEE * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_FORWARD:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_LIGHT_FORWARD * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_SURFACE * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE_RAYTRACE:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_SURFACE_RAYTRACE * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_INTERSECT_MNEE:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_INTERSECT_MNEE * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_VOLUME * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_VOLUME_RAY_MARCHING:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr +
                                PG_RGEN_SHADE_VOLUME_RAY_MARCHING * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_SHADOW * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_SHADE_DEDICATED_LIGHT:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_SHADE_DEDICATED_LIGHT * sizeof(SbtRecord);
      break;

    case DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST:
      pipeline = optix_device->pipelines[PIP_INTERSECT];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_INTERSECT_CLOSEST * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW:
      pipeline = optix_device->pipelines[PIP_INTERSECT];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_INTERSECT_SHADOW * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_INTERSECT_SUBSURFACE:
      /* BEVEL: BV-OPTIX-HW-TRACE begin */
      if (optix_device->bevel_subsurface_blas_pipeline_ != nullptr &&
          optix_device->bevel_subsurface_blas_sbt_.device_pointer != 0 &&
          (optix_device->bevel_optix_flags_ & BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED) != 0u &&
          (optix_device->bevel_optix_flags_ & BEVEL_OPTIX_FLAG_SUBSURFACE_SINGLE_GAS) != 0u &&
          optix_device->bevel_all_meshes_have_direct_blas_)
      {
        pipeline = optix_device->bevel_subsurface_blas_pipeline_;
        const device_ptr sub_sbt_ptr = optix_device->bevel_subsurface_blas_sbt_.device_pointer;
        sbt_params.raygenRecord = sub_sbt_ptr +
                                  OptiXDevice::BEVEL_SUB_SBT_RGEN_OFFSET * sizeof(SbtRecord);
        sbt_params.missRecordBase = sub_sbt_ptr +
                                    OptiXDevice::BEVEL_SUB_SBT_MISS_OFFSET * sizeof(SbtRecord);
        sbt_params.missRecordStrideInBytes = sizeof(SbtRecord);
        sbt_params.missRecordCount = 1;
        sbt_params.hitgroupRecordBase = sub_sbt_ptr +
                                        OptiXDevice::BEVEL_SUB_SBT_HIT_OFFSET * sizeof(SbtRecord);
        sbt_params.hitgroupRecordStrideInBytes = sizeof(SbtRecord);
        sbt_params.hitgroupRecordCount = OptiXDevice::BEVEL_SUB_SBT_HIT_COUNT;
        use_subsurface_blas_sbt = true;
      }
      else
      /* BEVEL: BV-OPTIX-HW-TRACE end */
      {
        pipeline = optix_device->pipelines[PIP_INTERSECT];
        sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_INTERSECT_SUBSURFACE * sizeof(SbtRecord);
      }
      break;
    case DEVICE_KERNEL_INTEGRATOR_INTERSECT_VOLUME_STACK:
      pipeline = optix_device->pipelines[PIP_INTERSECT];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_INTERSECT_VOLUME_STACK * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_INTEGRATOR_INTERSECT_DEDICATED_LIGHT:
      pipeline = optix_device->pipelines[PIP_INTERSECT];
      sbt_params.raygenRecord = sbt_data_ptr +
                                PG_RGEN_INTERSECT_DEDICATED_LIGHT * sizeof(SbtRecord);
      break;

    case DEVICE_KERNEL_SHADER_EVAL_DISPLACE:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_EVAL_DISPLACE * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_SHADER_EVAL_BACKGROUND:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_EVAL_BACKGROUND * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_SHADER_EVAL_CURVE_SHADOW_TRANSPARENCY:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr +
                                PG_RGEN_EVAL_CURVE_SHADOW_TRANSPARENCY * sizeof(SbtRecord);
      break;
    case DEVICE_KERNEL_SHADER_EVAL_VOLUME_DENSITY:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_EVAL_VOLUME_DENSITY * sizeof(SbtRecord);
      break;

    case DEVICE_KERNEL_INTEGRATOR_INIT_FROM_CAMERA:
      pipeline = optix_device->pipelines[PIP_SHADE];
      sbt_params.raygenRecord = sbt_data_ptr + PG_RGEN_INIT_FROM_CAMERA * sizeof(SbtRecord);
      break;

    default:
      LOG_ERROR << "Invalid kernel " << device_kernel_as_string(kernel)
                << " is attempted to be enqueued.";
      return false;
  }

  /* BEVEL: BV-OPTIX-HW-TRACE begin */
  if (!use_subsurface_blas_sbt) {
    sbt_params.missRecordBase = sbt_data_ptr + MISS_PROGRAM_GROUP_OFFSET * sizeof(SbtRecord);
    sbt_params.missRecordStrideInBytes = sizeof(SbtRecord);
    sbt_params.missRecordCount = NUM_MISS_PROGRAM_GROUPS;
    sbt_params.hitgroupRecordBase = sbt_data_ptr + HIT_PROGAM_GROUP_OFFSET * sizeof(SbtRecord);
    sbt_params.hitgroupRecordStrideInBytes = sizeof(SbtRecord);
    sbt_params.hitgroupRecordCount = NUM_HIT_PROGRAM_GROUPS;
    sbt_params.callablesRecordBase = sbt_data_ptr +
                                     CALLABLE_PROGRAM_GROUPS_BASE * sizeof(SbtRecord);
    sbt_params.callablesRecordCount = NUM_CALLABLE_PROGRAM_GROUPS;
    sbt_params.callablesRecordStrideInBytes = sizeof(SbtRecord);

#  ifdef WITH_OSL
    if (osl_shading || osl_camera) {
      sbt_params.callablesRecordCount += static_cast<unsigned int>(optix_device->osl_groups.size());
    }
#  endif
  }
  /* BEVEL: BV-OPTIX-HW-TRACE end */

  /* BEVEL: BV-B10-3 begin */
  /* The stock launch-parameter size unless the Bevel variant pipeline is loaded. */
  const size_t launch_params_size = optix_device->bevel_launch_params_size();
  /* BEVEL: BV-B10-3 end */

  /* Launch the ray generation program. */
  optix_device_assert(optix_device,
                      optixLaunch(pipeline,
                                  cuda_stream_,
                                  launch_params_ptr,
                                  launch_params_size,
                                  &sbt_params,
                                  work_size,
                                  1,
                                  1));

  debug_enqueue_end();

  return !(optix_device->have_error());
}

CCL_NAMESPACE_END

#endif /* WITH_OPTIX */
