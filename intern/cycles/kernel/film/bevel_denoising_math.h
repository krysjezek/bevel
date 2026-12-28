/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B2-1 -- first-hit bump normal denoise guide, pure math.
 *
 * Kept free of kernel state so it can be unit tested on the host. */

#pragma once

#include "kernel/types.h"

#include "util/math.h"

CCL_NAMESPACE_BEGIN

/* sin(4 deg): tilt between a closure normal and the unbumped shading normal at which the bump
 * gate is fully open. */
#define BEVEL_DENOISE_SIN_FULL_TILT 0.069756474f

/* Bump share at the first hit from which the bumped normal is captured for the whole sample. */
#define BEVEL_DENOISE_CAPTURE_SHARE 0.5f

/* How much a closure normal is bumped away from the reference (unbumped) normal, in [0, 1]:
 * exactly 0 when equal, linear in the sine of the tilt up to 1 at 4 degrees, 1 when the normals
 * are in opposite hemispheres, 0 for non-finite input. */
ccl_device_inline float bevel_denoise_bump_gate(const float3 closure_N, const float3 ref_N)
{
  if (!isfinite_safe(closure_N) || !isfinite_safe(ref_N)) {
    return 0.0f;
  }
  if (isequal(closure_N, ref_N)) {
    return 0.0f;
  }
  if (dot(closure_N, ref_N) < 0.0f) {
    return 1.0f;
  }
  const float sin_tilt = len(cross(closure_N, ref_N));
  return isfinite_safe(sin_tilt) ? saturatef(sin_tilt / BEVEL_DENOISE_SIN_FULL_TILT) : 0.0f;
}

/* Whether the first hit's bumped normal is captured for this sample (binary per sample, the pixel
 * average over samples gives the soft blend). */
ccl_device_inline bool bevel_denoise_capture_first_hit(const float bump_share)
{
  return bump_share >= BEVEL_DENOISE_CAPTURE_SHARE;
}

/* Whether the hit's shader may capture its bumped normal at all. Shaders that can be transparent
 * (alpha cut-outs, Transparent BSDF mixes) keep the stock guides: the stock writer passes the
 * transparent share through to the surface behind and defers smooth metal to what it reflects,
 * which keeps the wire-vs-hole contrast of a cut-out; a captured normal is nearly parallel to the
 * surface seen through the holes and erases it (perforated mirror-metal grille: +60 % detail
 * error).
 *
 * `SD_BEVEL_HAS_SURFACE_TRANSPARENT` (compiled shader flag) is set when the surface graph has a
 * transparent closure (Principled Alpha linked or < 1, Transparent BSDF, thin-wall glass, Ray
 * Portal), whatever the material's Transparent Shadows option, so it also holds on the alpha-1
 * hits of a cut-out. `SD_HAS_TRANSPARENT_SHADOW` adds shaders with a volume, which errs toward
 * stock. `SR_TRANSPARENT` (per hit, a transparent closure with weight) is a backstop. */
ccl_device_inline bool bevel_denoise_shader_allows_capture(const int shader_flag,
                                                           const int runtime_flag)
{
  return (shader_flag & (SD_BEVEL_HAS_SURFACE_TRANSPARENT | SD_HAS_TRANSPARENT_SHADOW)) == 0 &&
         (runtime_flag & SR_TRANSPARENT) == 0;
}

CCL_NAMESPACE_END
