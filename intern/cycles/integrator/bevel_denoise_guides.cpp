/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B2-1 -- which Bevel denoise guide changes apply to a render. */

#include "integrator/bevel_denoise_guides.h"

CCL_NAMESPACE_BEGIN

BevelDenoiseGuideFlags bevel_denoise_guide_flags(const BevelDenoiseGuideInputs &in)
{
  BevelDenoiseGuideFlags flags;
  flags.bump_normal = in.bevel_mode && in.background && !in.engine_preview && !in.baking &&
                      in.denoise_use && in.type == DENOISER_OPENIMAGEDENOISE &&
                      (in.passes & DENOISER_PASS_NORMAL) != 0 && in.sw_bump_normal;
  return flags;
}

CCL_NAMESPACE_END
