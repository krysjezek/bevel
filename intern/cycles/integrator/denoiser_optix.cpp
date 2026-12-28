/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_OPTIX

#  include "integrator/denoiser_optix.h"
#  include "integrator/pass_accessor_gpu.h"

#  include "device/optix/device_impl.h"
#  include "device/optix/queue.h"

#  include <optix_denoiser_tiling.h>

CCL_NAMESPACE_BEGIN

OptiXDenoiser::OptiXDenoiser(Device *denoiser_device, const DenoiseParams &params)
    : DenoiserGPU(denoiser_device, params),
      state_(denoiser_device, "__denoiser_state", true),
      /* BEVEL: BV-OPTIX-UPSCALE2X begin */
      upscale_input_(denoiser_device, "__denoiser_upscale_input", true)
      /* BEVEL: BV-OPTIX-UPSCALE2X end */
{
}

OptiXDenoiser::~OptiXDenoiser()
{
  /* BEVEL: BV-OPTIX-UPSCALE2X begin */
  upscale_input_.free();
  /* BEVEL: BV-OPTIX-UPSCALE2X end */

  /* It is important that the OptixDenoiser handle is destroyed before the OptixDeviceContext
   * handle, which is guaranteed since the local denoising device owning the OptiX device context
   * is deleted as part of the Denoiser class destructor call after this. */
  if (optix_denoiser_ != nullptr) {
    optixDenoiserDestroy(optix_denoiser_);
  }
}

bool OptiXDenoiser::is_device_supported(const DeviceInfo &device)
{
  if (device.type == DEVICE_OPTIX) {
    return device.denoisers & DENOISER_OPTIX;
  }
  return false;
}

bool OptiXDenoiser::denoise_buffer(const BufferParams &buffer_params,
                                   const BufferParams &denoised_buffer_params,
                                   RenderBuffers *render_buffers,
                                   const int num_samples,
                                   const bool allow_inplace_modification,
                                   const float2 pixel_jitter)
{
  OptiXDevice *const optix_device = static_cast<OptiXDevice *>(denoiser_device_);
  const CUDAContextScope scope(optix_device);

  return DenoiserGPU::denoise_buffer(buffer_params,
                                     denoised_buffer_params,
                                     render_buffers,
                                     num_samples,
                                     allow_inplace_modification,
                                     pixel_jitter);
}

bool OptiXDenoiser::denoise_create_if_needed(DenoiseContext &context)
{
  const bool use_pass_albedo = (context.denoise_params.passes & DENOISER_PASS_ALBEDO) != 0;
  const bool use_pass_normal = (context.denoise_params.passes & DENOISER_PASS_NORMAL) != 0;
  const bool use_pass_motion = context.denoise_params.temporally_stable &&
                               context.guiding_params.pass_flow != PASS_UNUSED;
  /* BEVEL: BV-OPTIX-UPSCALE2X begin */
  const bool dimensions_upscaled_2x =
      (context.buffer_params.width > 0) && (context.buffer_params.height > 0) &&
      (context.denoised_buffer_params.width == context.buffer_params.width * 2) &&
      (context.denoised_buffer_params.height == context.buffer_params.height * 2);
  const bool use_upscale_model = (context.denoise_params.upscale_factor == 2.0f) &&
                                 dimensions_upscaled_2x;
  if (!use_upscale_model && upscale_input_.device_pointer != 0) {
    upscale_input_.free();
  }
  /* BEVEL: BV-OPTIX-UPSCALE2X end */

  const bool recreate_denoiser = (optix_denoiser_ == nullptr) ||
                                 (use_pass_albedo_ != use_pass_albedo) ||
                                 (use_pass_normal_ != use_pass_normal) ||
                                 (use_pass_motion_ != use_pass_motion) ||
                                 (use_upscale_model_ != use_upscale_model);
  if (!recreate_denoiser) {
    return true;
  }

  /* Destroy existing handle before creating new one. */
  if (optix_denoiser_) {
    optixDenoiserDestroy(optix_denoiser_);
  }

  /* Create OptiX denoiser handle on demand when it is first used. */
  OptixDenoiserModelKind model;
  if (use_pass_motion) {
    if (use_upscale_model) {
      model = OPTIX_DENOISER_MODEL_KIND_TEMPORAL_UPSCALE2X;
    }
    else {
      model = OPTIX_DENOISER_MODEL_KIND_TEMPORAL;
    }
  }
  else {
    if (use_upscale_model) {
      model = OPTIX_DENOISER_MODEL_KIND_UPSCALE2X;
    }
    else {
      model = OPTIX_DENOISER_MODEL_KIND_AOV;
    }
  }

  OptixDenoiserOptions denoiser_options = {};
  denoiser_options.guideAlbedo = use_pass_albedo;
  denoiser_options.guideNormal = use_pass_normal;
  denoiser_options.denoiseAlpha = OPTIX_DENOISER_ALPHA_MODE_COPY;

  const OptixResult result = optixDenoiserCreate(
      static_cast<OptiXDevice *>(denoiser_device_)->context,
      model,
      &denoiser_options,
      &optix_denoiser_);

  if (result != OPTIX_SUCCESS) {
    set_error("Failed to create OptiX denoiser");
    return false;
  }

  /* OptiX denoiser handle was created with the requested number of input passes. */
  use_pass_albedo_ = use_pass_albedo;
  use_pass_normal_ = use_pass_normal;
  use_pass_motion_ = use_pass_motion;
  use_upscale_model_ = use_upscale_model;

  /* OptiX denoiser has been created, but it needs configuration. */
  is_configured_ = false;

  return true;
}

bool OptiXDenoiser::denoise_configure_if_needed(DenoiseContext &context)
{
  /* Limit maximum tile size denoiser can be invoked with. */
  const int2 tile_size = make_int2(min(context.buffer_params.width, 4096),
                                   min(context.buffer_params.height, 4096));

  if (is_configured_ && (configured_size_.x == tile_size.x && configured_size_.y == tile_size.y)) {
    return true;
  }

  optix_device_assert(
      denoiser_device_,
      optixDenoiserComputeMemoryResources(optix_denoiser_, tile_size.x, tile_size.y, &sizes_));

  const bool tiled = tile_size.x < context.buffer_params.width ||
                     tile_size.y < context.buffer_params.height;

  /* Allocate denoiser state if tile size has changed since last setup. */
  state_.device = denoiser_device_;
  state_.alloc_to_device(sizes_.stateSizeInBytes + sizes_.withOverlapScratchSizeInBytes);

  /* Initialize denoiser state for the current tile size. */
  const OptixResult result = optixDenoiserSetup(
      optix_denoiser_,
      0, /* Work around bug in r495 drivers that causes artifacts when denoiser setup is called
          * on a stream that is not the default stream. */
      tile_size.x + (tiled ? sizes_.overlapWindowSizeInPixels * 2 : 0),
      tile_size.y + (tiled ? sizes_.overlapWindowSizeInPixels * 2 : 0),
      state_.device_pointer,
      sizes_.stateSizeInBytes,
      state_.device_pointer + sizes_.stateSizeInBytes,
      sizes_.withOverlapScratchSizeInBytes);
  if (result != OPTIX_SUCCESS) {
    set_error("Failed to set up OptiX denoiser");
    return false;
  }

  cuda_device_assert(denoiser_device_, cuCtxSynchronize());

  is_configured_ = true;
  configured_size_ = tile_size;

  return true;
}

/* BEVEL: BV-OPTIX-UPSCALE2X begin */
void OptiXDenoiser::denoise_color_read(const DenoiseContext &context, const DenoisePass &pass)
{
  if (!use_upscale_model_) {
    DenoiserGPU::denoise_color_read(context, pass);
    return;
  }

  const size_t num_floats = static_cast<size_t>(context.buffer_params.width) *
                            static_cast<size_t>(context.buffer_params.height) *
                            static_cast<size_t>(pass.num_components);
  if (upscale_input_.data_size != num_floats || upscale_input_.device_pointer == 0) {
    if (upscale_input_.device_pointer == 0) {
      upscale_input_.data_size = 0;
    }
    upscale_input_.device = denoiser_device_;
    upscale_input_.alloc_to_device(num_floats);
  }
  if (upscale_input_.device_pointer == 0) {
    return;
  }

  PassAccessor::PassAccessInfo pass_access_info;
  pass_access_info.type = pass.type;
  pass_access_info.mode = PassMode::NOISY;
  pass_access_info.offset = pass.noisy_offset;
  pass_access_info.use_approximate_shadow_catcher = false;
  pass_access_info.use_approximate_shadow_catcher_background = false;
  pass_access_info.show_active_pixels = false;

  const PassAccessorGPU pass_accessor(
      denoiser_queue_.get(), pass_access_info, 1.0f, context.num_samples);

  PassAccessor::Destination destination(pass_access_info.type, pass_access_info.mode);
  destination.d_pixels = upscale_input_.device_pointer;
  destination.num_components = pass.num_components;
  destination.pixel_offset = 0;
  destination.pixel_stride = pass.num_components;

  BufferParams buffer_params = context.buffer_params;
  buffer_params.window_x = 0;
  buffer_params.window_y = 0;
  buffer_params.window_width = buffer_params.width;
  buffer_params.window_height = buffer_params.height;

  pass_accessor.get_render_tile_pixels(context.render_buffers, buffer_params, destination);
}

bool OptiXDenoiser::denoise_filter_color_preprocess(const DenoiseContext &context,
                                                    const DenoisePass &pass)
{
  if (!use_upscale_model_) {
    return DenoiserGPU::denoise_filter_color_preprocess(context, pass);
  }

  if (upscale_input_.device_pointer == 0) {
    return false;
  }

  const int width = context.buffer_params.width;
  const int height = context.buffer_params.height;
  const int zero = 0;
  const int pass_stride = pass.num_components;

  if (!context.denoise_params.temporally_stable) {
    const int flip_work_size = width * (height / 2);
    if (flip_work_size > 0) {
      const DeviceKernelArguments flip_args(&upscale_input_.device_pointer,
                                            &zero,
                                            &zero,
                                            &width,
                                            &height,
                                            &zero,
                                            &width,
                                            &pass_stride,
                                            &zero,
                                            &pass.num_components);
      if (!denoiser_queue_->enqueue(
              DEVICE_KERNEL_FILTER_COLOR_FLIP_Y, flip_work_size, flip_args))
      {
        return false;
      }
    }
  }

  const int work_size = width * height;
  const DeviceKernelArguments args(&upscale_input_.device_pointer,
                                   &zero,
                                   &zero,
                                   &width,
                                   &height,
                                   &zero,
                                   &width,
                                   &pass_stride,
                                   &zero);

  return denoiser_queue_->enqueue(DEVICE_KERNEL_FILTER_COLOR_PREPROCESS, work_size, args);
}
/* BEVEL: BV-OPTIX-UPSCALE2X end */

bool OptiXDenoiser::denoise_run(const DenoiseContext &context, const DenoisePass &pass)
{
  /* Set up input and output layer information. */
  OptixImage2D color_layer = {0};
  OptixImage2D albedo_layer = {0};
  OptixImage2D normal_layer = {0};
  OptixImage2D flow_layer = {0};

  OptixImage2D output_layer = {0};
  OptixImage2D prev_output_layer = {0};

  /* Color pass and output pass. */
  {
    const int pass_denoised = pass.denoised_offset;
    const int64_t pass_stride_in_bytes = context.buffer_params.pass_stride * sizeof(float);

    /* BEVEL: BV-OPTIX-UPSCALE2X begin */
    if (use_upscale_model_) {
      if (upscale_input_.device_pointer == 0) {
        return false;
      }
      const int64_t input_pixel_stride_in_bytes = pass.num_components * sizeof(float);
      color_layer.data = upscale_input_.device_pointer;
      color_layer.width = context.buffer_params.width;
      color_layer.height = context.buffer_params.height;
      color_layer.rowStrideInBytes = input_pixel_stride_in_bytes * context.buffer_params.width;
      color_layer.pixelStrideInBytes = input_pixel_stride_in_bytes;
      color_layer.format = pass.num_components > 3 ? OPTIX_PIXEL_FORMAT_FLOAT4 :
                                                     OPTIX_PIXEL_FORMAT_FLOAT3;

      const int64_t out_pass_stride_in_bytes = context.denoised_buffer_params.pass_stride *
                                               sizeof(float);
      output_layer.data = context.render_buffers->buffer.device_pointer +
                          pass_denoised * sizeof(float);
      output_layer.width = context.denoised_buffer_params.width;
      output_layer.height = context.denoised_buffer_params.height;
      output_layer.pixelStrideInBytes = out_pass_stride_in_bytes;
      output_layer.rowStrideInBytes = out_pass_stride_in_bytes *
                                      context.denoised_buffer_params.stride;
      output_layer.format = color_layer.format;
    }
    else {
      color_layer.data = context.render_buffers->buffer.device_pointer +
                         pass_denoised * sizeof(float);
      color_layer.width = context.buffer_params.width;
      color_layer.height = context.buffer_params.height;
      color_layer.rowStrideInBytes = pass_stride_in_bytes * context.buffer_params.stride;
      color_layer.pixelStrideInBytes = pass_stride_in_bytes;
      color_layer.format = OPTIX_PIXEL_FORMAT_FLOAT3;

      output_layer = color_layer;
      output_layer.width = context.denoised_buffer_params.width;
      output_layer.height = context.denoised_buffer_params.height;
      output_layer.rowStrideInBytes = output_layer.pixelStrideInBytes *
                                      context.denoised_buffer_params.stride;
    }
    /* BEVEL: BV-OPTIX-UPSCALE2X end */
  }

  /* Previous output. */
  if (use_pass_motion_ && context.prev_output.offset != PASS_UNUSED) {
    const int64_t pass_stride_in_bytes = context.prev_output.pass_stride * sizeof(float);

    prev_output_layer.data = context.prev_output.device_pointer +
                             context.prev_output.offset * sizeof(float);
    prev_output_layer.width = context.denoised_buffer_params.width;
    prev_output_layer.height = context.denoised_buffer_params.height;
    prev_output_layer.rowStrideInBytes = pass_stride_in_bytes * context.prev_output.stride;
    prev_output_layer.pixelStrideInBytes = pass_stride_in_bytes;
    prev_output_layer.format = OPTIX_PIXEL_FORMAT_FLOAT3;
  }

  /* Optional albedo and color passes. */
  const device_ptr d_guiding_buffer = context.guiding_params.device_pointer;
  const int64_t pixel_stride_in_bytes = context.guiding_params.pass_stride * sizeof(float);
  const int64_t row_stride_in_bytes = context.guiding_params.stride * pixel_stride_in_bytes;

  if (use_pass_albedo_) {
    albedo_layer.data = d_guiding_buffer + context.guiding_params.pass_albedo * sizeof(float);
    albedo_layer.width = context.buffer_params.width;
    albedo_layer.height = context.buffer_params.height;
    albedo_layer.rowStrideInBytes = row_stride_in_bytes;
    albedo_layer.pixelStrideInBytes = pixel_stride_in_bytes;
    albedo_layer.format = OPTIX_PIXEL_FORMAT_FLOAT3;
  }

  if (use_pass_normal_) {
    normal_layer.data = d_guiding_buffer + context.guiding_params.pass_normal * sizeof(float);
    normal_layer.width = context.buffer_params.width;
    normal_layer.height = context.buffer_params.height;
    normal_layer.rowStrideInBytes = row_stride_in_bytes;
    normal_layer.pixelStrideInBytes = pixel_stride_in_bytes;
    normal_layer.format = OPTIX_PIXEL_FORMAT_FLOAT3;
  }

  if (use_pass_motion_) {
    flow_layer.data = d_guiding_buffer + context.guiding_params.pass_flow * sizeof(float);
    flow_layer.width = context.buffer_params.width;
    flow_layer.height = context.buffer_params.height;
    flow_layer.rowStrideInBytes = row_stride_in_bytes;
    flow_layer.pixelStrideInBytes = pixel_stride_in_bytes;
    flow_layer.format = OPTIX_PIXEL_FORMAT_FLOAT2;
  }

  OptixDenoiserGuideLayer guide_layers = {};
  guide_layers.albedo = albedo_layer;
  guide_layers.normal = normal_layer;
  guide_layers.flow = flow_layer;

  OptixDenoiserLayer image_layers = {};
  image_layers.input = color_layer;
  image_layers.previousOutput = prev_output_layer;
  image_layers.output = output_layer;

  /* Finally run denoising. */
  OptixDenoiserParams params = {}; /* All parameters are disabled/zero. */

  optix_device_assert(denoiser_device_,
                      optixUtilDenoiserInvokeTiled(
                          optix_denoiser_,
                          static_cast<OptiXDeviceQueue *>(denoiser_queue_.get())->stream(),
                          &params,
                          state_.device_pointer,
                          sizes_.stateSizeInBytes,
                          &guide_layers,
                          &image_layers,
                          1,
                          state_.device_pointer + sizes_.stateSizeInBytes,
                          sizes_.withOverlapScratchSizeInBytes,
                          sizes_.overlapWindowSizeInPixels,
                          configured_size_.x,
                          configured_size_.y));

  return !denoiser_device_->have_error();
}

CCL_NAMESPACE_END

#endif
