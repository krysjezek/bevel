/* SPDX-FileCopyrightText: 2026 Bevel contributors
 * SPDX-FileCopyrightText: 2021 Advanced Micro Devices, Inc. All rights reserved.
 *
 * SPDX-License-Identifier: Apache-2.0 AND MIT */

#pragma once

/* BEVEL: BV-OPTIX-UPSCALE2X begin */
/* Host-side TBB Smart Upscale & sharpening for F12 upscaled renders:
 *   1. HDR-safe separable 6-tap Anti-Ringed Lanczos-3 RGBA upscaler.
 *   2. Pure HDR-safe AMD FidelityFX FSR 1.0 RCAS (MIT-licensed 5-tap Robust Contrast-Adaptive
 *      Sharpening) in an invertible Reinhard-sRGB perceptual domain with smooth highlight roll-off
 *      and FSR local noise-suppression attenuation. */

#include "util/types_base.h"

CCL_NAMESPACE_BEGIN

struct BevelUpscale2xSharpenParams {
  /* Film exposure factor mapping linear scene radiance into display-referred space for
   * perceptual RCAS tone-mapping. */
  float exposure = 1.0f;
  /* AMD FidelityFX FSR 1.0 RCAS sharpness in [0, 1] (0 = identity). */
  float rcas_sharpness = 0.32f;
  /* Enable FidelityFX FSR 1.0 RCAS local noise-suppression attenuation. */
  bool rcas_denoise = true;
};

/* Returns true when `BEVEL_DISABLE_UPSCALE2X_SHARPEN=1` is set in the environment. */
bool bevel_upscale2x_sharpen_disabled_by_env();

/* HDR-safe AMD FidelityFX FSR 1.0 RCAS in invertible Reinhard-sRGB perceptual domain.
 * - `src_rgb` and `dst_rgb` are interleaved linear HDR RGB (`width * height * 3`) and may alias.
 * - `sharpness` is in [0, 1] (0 = identity).
 * - `exposure` maps linear radiance into display-referred space (<=0 treated as 1.0).
 * - `denoise` enables FidelityFX FSR 1.0 RCAS local noise-suppression attenuation.
 * - `rcas_mask` is an optional per-pixel [0, 1] sharpness multiplier (`width * height`, may be
 *   nullptr). */
void bevel_upscale2x_apply_rcas_hdr(const float *src_rgb,
                                    float *dst_rgb,
                                    int width,
                                    int height,
                                    float sharpness,
                                    float exposure = 1.0f,
                                    bool denoise = true,
                                    const float *rcas_mask = nullptr);

/* In-place convenience overload for `bevel_upscale2x_apply_rcas_hdr`. */
inline void bevel_upscale2x_apply_rcas_hdr(float *rgb,
                                           const int width,
                                           const int height,
                                           const float sharpness,
                                           const float exposure = 1.0f,
                                           const bool denoise = true)
{
  bevel_upscale2x_apply_rcas_hdr(rgb, rgb, width, height, sharpness, exposure, denoise, nullptr);
}

/* Pure RCAS in-place sharpness upgrade on linear HDR interleaved RGB (`width * height * 3`).
 * `alpha` is an optional scalar unit opacity in `[0, 1]` (`width * height`, may be nullptr) used
 * to attenuate RCAS on semi-transparent film silhouette edges. */
void bevel_upscale2x_sharpen_rgb(float *rgb,
                                 int width,
                                 int height,
                                 const BevelUpscale2xSharpenParams &params,
                                 const float *alpha = nullptr);

/* BEVEL: BV-SMART-UPSCALE begin */
/* Returns clean RCAS sharpening presets for Smart Upscale modes:
 * - `is_oidn_host_upscale && upscale_factor < 1.75f`: QUALITY (1.5x / 67% OIDN, sharpness 0.32)
 * - `is_oidn_host_upscale && upscale_factor >= 1.75f`: PERFORMANCE (2.0x / 50% OIDN, sharpness
 *   0.28)
 * - `!is_oidn_host_upscale`: OPTIX_2X (sharpness 0.16) */
BevelUpscale2xSharpenParams bevel_smart_upscale_default_params(bool is_oidn_host_upscale,
                                                               float upscale_factor);

/* HDR-safe separable 6-tap Lanczos-3 RGBA upscaler with optional dual-stage 1D + 2D local
 * min/max anti-ringing in linear HDR (TBB parallelized).
 * - `src_rgba` (`src_w * src_h * 4`) and `dst_rgba` (`dst_w * dst_h * 4`) may alias or overlap.
 * - Channels 0..2 are linear HDR RGB (sanitized finite >= 0); channel 3 is alpha/transparency
 *   clamped to [0, 1].
 * - Optional `src_full_*` / `dst_full_*` specify render-border sub-region offsets and full-frame
 *   extents (0 defaults to full-frame `src_w/src_h` and `dst_w/dst_h`). */
void bevel_upscale_lanczos3_rgba_hdr(const float *src_rgba,
                                     int src_w,
                                     int src_h,
                                     float *dst_rgba,
                                     int dst_w,
                                     int dst_h,
                                     bool anti_ring = true,
                                     int src_full_x = 0,
                                     int src_full_y = 0,
                                     int src_full_w = 0,
                                     int src_full_h = 0,
                                     int dst_full_x = 0,
                                     int dst_full_y = 0,
                                     int dst_full_w = 0,
                                     int dst_full_h = 0,
                                     bool premul_transparency = false);
/* BEVEL: BV-SMART-UPSCALE end */

CCL_NAMESPACE_END
/* BEVEL: BV-OPTIX-UPSCALE2X end */
