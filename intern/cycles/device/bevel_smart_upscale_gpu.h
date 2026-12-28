/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-SMART-UPSCALE-GPU -- Device-side parameter structs and env kill-switch for
 * GPU-resident Smart Upscale (Anti-Ringed Lanczos-3 + AMD FidelityFX FSR 1.0 RCAS) running
 * directly on CUDA/OptiX device memory with zero DtoH/HtoD roundtrips. */

#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "device/memory.h"
#include "util/types.h"

CCL_NAMESPACE_BEGIN

/* Returns true when `BEVEL_DISABLE_SMART_UPSCALE_GPU=1` is set in the environment, forcing the
 * host TBB fallback path (`bevel_upscale2x_sharpen.cpp`) for A/B debugging and verification. */
inline bool bevel_smart_upscale_gpu_disabled_by_env()
{
  const char *val = std::getenv("BEVEL_DISABLE_SMART_UPSCALE_GPU");
  return val != nullptr && std::strcmp(val, "1") == 0;
}

struct BevelSmartUpscaleLanczosParams {
  /* Source low-res (or full-res when `extract_only == true`) render buffer on device. */
  device_ptr low_render_buffer = 0;
  /* Optional tightly-packed RGBA output (`out_w * out_h * 4` floats; or `low_w * low_h * 4` when
   * `extract_only == true`). */
  device_ptr dst_rgba = 0;
  /* Optional destination full-res render buffer on device (used when `write_to_render_buffer`).
   * May alias `low_render_buffer`: the CUDA implementation detects aliasing and stages a compact
   * `low_w * low_h * 4` RGBA copy before writing into `out_render_buffer`. */
  device_ptr out_render_buffer = 0;

  int low_w = 0;
  int low_h = 0;
  int low_stride = 0;
  int low_pass_stride = 0;
  int64_t low_base_index = 0;
  int low_window_x = 0;
  int low_window_y = 0;
  int low_window_width = 0;
  int low_window_height = 0;
  int low_full_x = 0;
  int low_full_y = 0;
  int low_full_width = 0;
  int low_full_height = 0;
  int low_pass_combined = -1;
  int low_pass_sample_count = -1;
  int fallback_num_samples = 1;
  /* Explicit inverse scale used when `low_pass_sample_count < 0`. When `<= 0.0f`, defaults to
   * `1.0f / max(fallback_num_samples, 1)`. */
  float low_fallback_inv_scale = 0.0f;

  int out_w = 0;
  int out_h = 0;
  int out_stride = 0;
  int out_pass_stride = 0;
  int64_t out_base_index = 0;
  int out_window_x = 0;
  int out_window_y = 0;
  int out_window_width = 0;
  int out_window_height = 0;
  int out_full_x = 0;
  int out_full_y = 0;
  int out_full_width = 0;
  int out_full_height = 0;
  int out_pass_combined = -1;
  float out_sample_scale = 1.0f;

  bool write_to_render_buffer = false;
  bool anti_ring = true;
  /* When true (`use_transparent_background`), bound upscaled premultiplied RGB on semi-transparent
   * silhouette edges by local straight-color max * upscaled alpha. */
  bool premul_transparency = false;
  /* When true (OptiX 2x path), only extracts normalized RGBA from `low_render_buffer` into
   * `dst_rgba` without running Lanczos-3 resampling. */
  bool extract_only = false;
};

struct BevelSmartUpscaleRcasParams {
  device_ptr u2x_rgba = 0;
  device_ptr out_render_buffer = 0;
  int width = 0;
  int height = 0;
  int out_stride = 0;
  int out_pass_stride = 0;
  int64_t out_base_index = 0;
  int out_pass_combined = -1;
  float out_sample_scale = 1.0f;
  bool write_alpha = false;
  float exposure = 1.0f;
  float rcas_sharpness = 0.0f;
  bool rcas_denoise = true;
};

CCL_NAMESPACE_END
