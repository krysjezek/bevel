/* SPDX-FileCopyrightText: 2019-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/film/write.h"

#ifdef __BEVEL_PERCEPTUAL_AS__
/* BEVEL: BV-PERCEPTUAL-AS begin */
#  include "kernel/integrator/bevel_adaptive_sampling.h"
/* BEVEL: BV-PERCEPTUAL-AS end */
#endif

CCL_NAMESPACE_BEGIN

/* Check whether the pixel has converged and should not be sampled anymore. */

ccl_device_forceinline bool film_need_sample_pixel(KernelGlobals kg,
                                                   ConstIntegratorState state,
                                                   ccl_global float *render_buffer)
{
  if (kernel_data.film.pass_adaptive_aux_buffer == PASS_UNUSED) {
    return true;
  }

  ccl_global float *buffer = film_pass_pixel_render_buffer(kg, state, render_buffer);

  const uint aux_w_offset = kernel_data.film.pass_adaptive_aux_buffer + 3;
  return buffer[aux_w_offset] == 0.0f;
}

/* Determines whether to continue sampling a given pixel or if it has sufficiently converged. */

#ifdef __BEVEL_PERCEPTUAL_AS__
/* BEVEL: BV-PERCEPTUAL-AS begin */
ccl_device bool bevel_film_adaptive_sampling_convergence_check(KernelGlobals kg,
                                                               ccl_global float *render_buffer,
                                                               const int x,
                                                               const int y,
                                                               const int sx,
                                                               const int sy,
                                                               const int sw,
                                                               const int sh,
                                                               const float threshold,
                                                               const int reset,
                                                               const int offset,
                                                               const int stride)
{
  kernel_assert(kernel_data.film.pass_adaptive_aux_buffer != PASS_UNUSED);
  kernel_assert(kernel_data.film.pass_sample_count != PASS_UNUSED);

  BevelAdaptiveBufferDesc desc;
  desc.pass_stride = kernel_data.film.pass_stride;
  desc.pass_combined = kernel_data.film.pass_combined;
  desc.pass_adaptive_aux_buffer = kernel_data.film.pass_adaptive_aux_buffer;
  desc.pass_sample_count = kernel_data.film.pass_sample_count;
  desc.pass_denoising_albedo = kernel_data.film.pass_denoising_albedo;
  desc.pass_denoising_normal = kernel_data.film.pass_denoising_normal;
  desc.pass_denoising_roughness = kernel_data.film.pass_denoising_roughness;
  desc.denoising_pass_options_flag = kernel_data.film.denoising_pass_options_flag;
  desc.exposure = kernel_data.film.exposure;
  desc.rgb_to_y = make_float3(
      kernel_data.film.rgb_to_y.x, kernel_data.film.rgb_to_y.y, kernel_data.film.rgb_to_y.z);

  /* BEVEL: BV-DOF-ADAPTIVE begin */
  desc.pass_denoising_depth = kernel_data.film.pass_denoising_depth;
  desc.dof_focal_distance = kernel_data.cam.focaldistance;
  desc.dof_is_ortho = (kernel_data.cam.type == CAMERA_ORTHOGRAPHIC) ? 1 : 0;
  if (kernel_data.film.pass_denoising_depth != PASS_UNUSED && kernel_data.cam.aperturesize > 0.0f)
  {
    const ProjectionTransform rastertocamera = kernel_data.cam.rastertocamera;
    desc.dof_coc_scale = bevel_as_compute_dof_coc_scale(kernel_data.cam.type,
                                                        kernel_data.cam.aperturesize,
                                                        kernel_data.cam.focaldistance,
                                                        &rastertocamera);
  }
  /* BEVEL: BV-DOF-ADAPTIVE end */

  /* BEVEL: BV-VP-FOCUS-AS begin */
  if ((kernel_data.integrator.pad1 & BEVEL_INTEGRATOR_FLAG_VP_FOCUS_AS) != 0) {
    desc.vp_focus_as = 1;
    const int cam_w = (int)kernel_data.cam.width;
    const int cam_h = (int)kernel_data.cam.height;
    if (cam_w > 0 && cam_h > 0 && sx >= 0 && sy >= 0 && (sx + sw) <= cam_w && (sy + sh) <= cam_h) {
      desc.vp_focus_full_x = 0;
      desc.vp_focus_full_y = 0;
      desc.vp_focus_full_width = cam_w;
      desc.vp_focus_full_height = cam_h;
    }
    else {
      desc.vp_focus_full_x = sx;
      desc.vp_focus_full_y = sy;
      desc.vp_focus_full_width = sw;
      desc.vp_focus_full_height = sh;
    }
  }
  /* BEVEL: BV-VP-FOCUS-AS end */

  return bevel_as_convergence_check_buffer(
      desc, render_buffer, x, y, sx, sy, sw, sh, threshold, reset, offset, stride);
}
/* BEVEL: BV-PERCEPTUAL-AS end */
#endif

ccl_device bool film_adaptive_sampling_convergence_check(KernelGlobals kg,
                                                         ccl_global float *render_buffer,
                                                         const int x,
                                                         const int y,
                                                         const float threshold,
                                                         const int reset,
                                                         const int offset,
                                                         const int stride)
{
#if defined(__KERNEL_GPU__) && defined(__BEVEL_PERCEPTUAL_AS__)
  /* BEVEL: BV-PERCEPTUAL-AS begin */
  if ((kernel_data.kernel_features & KERNEL_FEATURE_BEVEL_PERCEPTUAL_AS) != 0ULL) {
    return bevel_film_adaptive_sampling_convergence_check(
        kg, render_buffer, x, y, x, y, 1, 1, threshold, reset, offset, stride);
  }
  /* BEVEL: BV-PERCEPTUAL-AS end */
#endif
  kernel_assert(kernel_data.film.pass_adaptive_aux_buffer != PASS_UNUSED);
  kernel_assert(kernel_data.film.pass_sample_count != PASS_UNUSED);

  const int render_pixel_index = offset + x + y * stride;
  ccl_global float *buffer = render_buffer +
                             (uint64_t)render_pixel_index * kernel_data.film.pass_stride;

  /* TODO(Stefan): Is this better in linear, sRGB or something else? */

  const float4 A = kernel_read_pass_float4(buffer + kernel_data.film.pass_adaptive_aux_buffer);
  if (!reset && A.w != 0.0f) {
    /* If the pixel was considered converged, its state will not change in this kernel. Early
     * output before doing any math.
     *
     * TODO(sergey): On a GPU it might be better to keep thread alive for better coherency? */
    return true;
  }

  const float4 I = kernel_read_pass_float4(buffer + kernel_data.film.pass_combined);

  const float sample = __float_as_uint(buffer[kernel_data.film.pass_sample_count]);
  const float intensity_scale = kernel_data.film.exposure / sample;

  /* The per pixel error as seen in section 2.1 of
   * "A hierarchical automatic stopping condition for Monte Carlo global illumination" */
  const float error_difference = (fabsf(I.x - A.x) + fabsf(I.y - A.y) + fabsf(I.z - A.z)) *
                                 intensity_scale;
  const float intensity = (I.x + I.y + I.z) * intensity_scale;

  /* Anything with R+G+B > 1 is highly exposed - even in sRGB it's a range that
   * some displays aren't even able to display without significant losses in
   * detalization. Everything with R+G+B > 3 is overexposed and should receive
   * even less samples. Filmic-like curves need maximum sampling rate at
   * intensity near 0.1-0.2, so threshold of 1 for R+G+B leaves an additional
   * fstop in case it is needed for compositing.
   */
  float error_normalize;
  if (intensity < 1.0f) {
    error_normalize = sqrtf(intensity);
  }
  else {
    error_normalize = intensity;
  }

  /* A small epsilon is added to the divisor to prevent division by zero. */
  const float error = error_difference / (0.0001f + error_normalize);
  const bool did_converge = (error < threshold);

  const uint aux_w_offset = kernel_data.film.pass_adaptive_aux_buffer + 3;
  buffer[aux_w_offset] = did_converge;

  return did_converge;
}

/* This is a simple box filter in two passes.
 * When a pixel demands more adaptive samples, let its neighboring pixels draw more samples too. */

ccl_device void film_adaptive_sampling_filter_x(KernelGlobals kg,
                                                ccl_global float *render_buffer,
                                                const int y,
                                                const int start_x,
                                                const int width,
                                                const int offset,
                                                const int stride)
{
  kernel_assert(kernel_data.film.pass_adaptive_aux_buffer != PASS_UNUSED);

  bool prev = false;
  for (int x = start_x; x < start_x + width; ++x) {
    int index = offset + x + y * stride;
    ccl_global float *buffer = render_buffer + (uint64_t)index * kernel_data.film.pass_stride;
    const uint aux_w_offset = kernel_data.film.pass_adaptive_aux_buffer + 3;

    if (buffer[aux_w_offset] == 0.0f) {
      if (x > start_x && !prev) {
        index = index - 1;
        buffer = render_buffer + (uint64_t)index * kernel_data.film.pass_stride;
        buffer[aux_w_offset] = 0.0f;
      }
      prev = true;
    }
    else {
      if (prev) {
        buffer[aux_w_offset] = 0.0f;
      }
      prev = false;
    }
  }
}

ccl_device void film_adaptive_sampling_filter_y(KernelGlobals kg,
                                                ccl_global float *render_buffer,
                                                const int x,
                                                const int start_y,
                                                const int height,
                                                const int offset,
                                                const int stride)
{
  kernel_assert(kernel_data.film.pass_adaptive_aux_buffer != PASS_UNUSED);

  bool prev = false;
  for (int y = start_y; y < start_y + height; ++y) {
    int index = offset + x + y * stride;
    ccl_global float *buffer = render_buffer + (uint64_t)index * kernel_data.film.pass_stride;
    const uint aux_w_offset = kernel_data.film.pass_adaptive_aux_buffer + 3;

    if (buffer[aux_w_offset] == 0.0f) {
      if (y > start_y && !prev) {
        index = index - stride;
        buffer = render_buffer + (uint64_t)index * kernel_data.film.pass_stride;
        buffer[aux_w_offset] = 0.0f;
      }
      prev = true;
    }
    else {
      if (prev) {
        buffer[aux_w_offset] = 0.0f;
      }
      prev = false;
    }
  }
}

CCL_NAMESPACE_END
