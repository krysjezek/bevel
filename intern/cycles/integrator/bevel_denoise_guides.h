/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B2-1 -- which Bevel denoise guide changes apply to a render.
 *
 * Pure host logic, kept free of Blender and scene state so it can be unit tested. */

#pragma once

#include "device/denoise.h"

CCL_NAMESPACE_BEGIN

struct BevelDenoiseGuideInputs {
  /* Bevel mode (false = Stock Cycles mode). */
  bool bevel_mode = false;
  /* Final render (false = viewport). */
  bool background = false;
  /* Material / world preview render. */
  bool engine_preview = false;
  bool baking = false;
  /* Denoising is enabled for this render. */
  bool denoise_use = false;
  DenoiserType type = DENOISER_NONE;
  DenoiserPassMask passes = DENOISER_PASS_NONE;
  /* The `bevel_denoise_bump_normal` switch. */
  bool sw_bump_normal = false;
};

struct BevelDenoiseGuideFlags {
  /* Write the first-hit bumped normal into the denoising normal guide (film socket
   * `bevel_denoise_bump_normal`). */
  bool bump_normal = false;
};

/* Only OpenImageDenoise final renders in Bevel mode that use the normal guide; the viewport,
 * material previews, baking, other denoisers and Stock Cycles mode keep the stock guides. */
BevelDenoiseGuideFlags bevel_denoise_guide_flags(const BevelDenoiseGuideInputs &in);

CCL_NAMESPACE_END
