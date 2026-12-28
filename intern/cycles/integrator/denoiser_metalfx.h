/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-DN05 -- Apple MetalFX Temporal Viewport Denoiser (MTLFXTemporalDenoisedScaler). */

#pragma once

#ifdef WITH_METAL

#  include "integrator/bevel_metalfx_config.h"
#  include "integrator/denoiser_gpu.h"
#  include "util/unique_ptr.h"

#  ifdef __OBJC__
#    import <Metal/Metal.h>
#  endif

CCL_NAMESPACE_BEGIN

/* Implementation of GPU Denoiser using Apple MetalFX Temporal Denoised Scaler (macOS 26+).
 * Safe to include from both pure C++ (.cpp) and Objective-C++ (.mm) translation units. */
class MetalFXDenoiser : public DenoiserGPU {
 public:
  MetalFXDenoiser(Device *denoiser_device, const DenoiseParams &params);
  ~MetalFXDenoiser() override;

  static bool is_device_supported(const DeviceInfo &device);
#  ifdef __OBJC__
  static bool is_metal_device_supported(id<MTLDevice> device);
#  endif

  void bevel_set_temporal_camera(const BevelMetalFXCameraState &cam) override;

 private:
  bool denoise_create_if_needed(DenoiseContext &context) override;
  bool denoise_configure_if_needed(DenoiseContext &context) override;

  bool denoise_filter_color_preprocess(const DenoiseContext &context,
                                       const DenoisePass &pass) override;
  bool denoise_filter_color_postprocess(const DenoiseContext &context,
                                        const DenoisePass &pass) override;
  bool denoise_filter_guiding_preprocess(DenoiseContext &context) override;

  bool denoise_run(const DenoiseContext &context, const DenoisePass &pass) override;

  struct Impl;
  unique_ptr<Impl> impl_;

  BevelMetalFXCameraState camera_state_;
  BevelMetalFXMatrices camera_matrices_;
  bool camera_matrices_valid_ = false;
  BevelMetalFXHistoryKey prev_history_key_;

  int last_input_width_ = 0;
  int last_input_height_ = 0;
  int last_output_width_ = 0;
  int last_output_height_ = 0;
  float last_upscale_factor_ = 0.0f;
};

CCL_NAMESPACE_END

#endif /* WITH_METAL */
