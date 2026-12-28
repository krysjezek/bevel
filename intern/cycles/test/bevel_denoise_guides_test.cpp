/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B2-1 -- first-hit bump normal denoise guide. */

#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "integrator/bevel_denoise_guides.h"
#include "kernel/film/bevel_denoising_math.h"
#include "scene/film.h"
#include "test/bevel_test_util.h"

CCL_NAMESPACE_BEGIN

namespace {

float3 tilted_normal(const float degrees)
{
  const float a = degrees * float(M_PI) / 180.0f;
  return make_float3(sinf(a), 0.0f, cosf(a));
}

BevelDenoiseGuideInputs all_on_inputs()
{
  BevelDenoiseGuideInputs in;
  in.bevel_mode = true;
  in.background = true;
  in.engine_preview = false;
  in.baking = false;
  in.denoise_use = true;
  in.type = DENOISER_OPENIMAGEDENOISE;
  in.passes = DENOISER_PASS_ALBEDO | DENOISER_PASS_NORMAL;
  in.sw_bump_normal = true;
  return in;
}

}  // namespace

TEST(BumpGate, exact_zero_when_equal)
{
  const float3 n = make_float3(0.0f, 0.0f, 1.0f);
  EXPECT_EQ(bevel_denoise_bump_gate(n, n), 0.0f);
}

TEST(BumpGate, ramp)
{
  const float3 ref = make_float3(0.0f, 0.0f, 1.0f);
  EXPECT_NEAR(bevel_denoise_bump_gate(tilted_normal(2.0f), ref), 0.5003f, 1e-4f);
  /* Full tilt; within float rounding of sin(4 deg) the gate is saturated. */
  EXPECT_FLOAT_EQ(bevel_denoise_bump_gate(tilted_normal(4.0f), ref), 1.0f);
  EXPECT_EQ(bevel_denoise_bump_gate(tilted_normal(10.0f), ref), 1.0f);
  /* Opposite hemisphere. */
  EXPECT_EQ(bevel_denoise_bump_gate(make_float3(0.1f, 0.0f, -0.995f), ref), 1.0f);
  EXPECT_EQ(bevel_denoise_bump_gate(-ref, ref), 1.0f);
  /* Non-finite input. */
  const float nan = std::numeric_limits<float>::quiet_NaN();
  EXPECT_EQ(bevel_denoise_bump_gate(make_float3(nan, 0.0f, 1.0f), ref), 0.0f);
  EXPECT_EQ(bevel_denoise_bump_gate(ref, make_float3(0.0f, nan, 1.0f)), 0.0f);
}

TEST(BumpGate, capture_threshold)
{
  EXPECT_FALSE(bevel_denoise_capture_first_hit(0.4999f));
  EXPECT_TRUE(bevel_denoise_capture_first_hit(0.5f));
  EXPECT_TRUE(bevel_denoise_capture_first_hit(1.0f));
  EXPECT_FALSE(bevel_denoise_capture_first_hit(0.0f));
}

TEST(BumpGate, transparent_shader_never_captures)
{
  /* Opaque shader, with unrelated flags set. */
  EXPECT_TRUE(bevel_denoise_shader_allows_capture(0, 0));
  EXPECT_TRUE(bevel_denoise_shader_allows_capture(SD_HAS_BUMP_FROM_SURFACE | SD_MIS_FRONT,
                                                  SR_BSDF | SR_BSDF_HAS_EVAL));
  /* Alpha cut-out / Transparent BSDF mix (compiled flag, also on alpha-1 hits). */
  EXPECT_FALSE(bevel_denoise_shader_allows_capture(SD_HAS_TRANSPARENT_SHADOW, 0));
  EXPECT_FALSE(bevel_denoise_shader_allows_capture(SD_HAS_TRANSPARENT_SHADOW | SD_MIS_FRONT,
                                                   SR_BSDF));
  /* Per-hit transparent closure (Transparent Shadows off on the material). */
  EXPECT_FALSE(bevel_denoise_shader_allows_capture(0, SR_TRANSPARENT));
  EXPECT_FALSE(bevel_denoise_shader_allows_capture(0, SR_BSDF | SR_TRANSPARENT));
  /* Both. */
  EXPECT_FALSE(bevel_denoise_shader_allows_capture(SD_HAS_TRANSPARENT_SHADOW, SR_TRANSPARENT));
  /* Cut-out with Transparent Shadows off: no SD_HAS_TRANSPARENT_SHADOW, and an alpha-1 hit has no
   * SR_TRANSPARENT either; the compiled surface-transparency flag alone keeps the stock guides. */
  EXPECT_FALSE(bevel_denoise_shader_allows_capture(SD_BEVEL_HAS_SURFACE_TRANSPARENT, 0));
  EXPECT_FALSE(bevel_denoise_shader_allows_capture(
      SD_BEVEL_HAS_SURFACE_TRANSPARENT | SD_HAS_BUMP_FROM_SURFACE, SR_BSDF | SR_BSDF_HAS_EVAL));
  EXPECT_FALSE(bevel_denoise_shader_allows_capture(
      SD_BEVEL_HAS_SURFACE_TRANSPARENT | SD_HAS_TRANSPARENT_SHADOW, SR_TRANSPARENT));
}

TEST(GuideFlags, truth_table)
{
  EXPECT_TRUE(bevel_denoise_guide_flags(all_on_inputs()).bump_normal);

  {
    BevelDenoiseGuideInputs in = all_on_inputs();
    in.bevel_mode = false; /* Stock Cycles mode. */
    EXPECT_FALSE(bevel_denoise_guide_flags(in).bump_normal);
  }
  {
    BevelDenoiseGuideInputs in = all_on_inputs();
    in.background = false; /* Viewport. */
    EXPECT_FALSE(bevel_denoise_guide_flags(in).bump_normal);
  }
  {
    BevelDenoiseGuideInputs in = all_on_inputs();
    in.engine_preview = true;
    EXPECT_FALSE(bevel_denoise_guide_flags(in).bump_normal);
  }
  {
    BevelDenoiseGuideInputs in = all_on_inputs();
    in.baking = true;
    EXPECT_FALSE(bevel_denoise_guide_flags(in).bump_normal);
  }
  {
    BevelDenoiseGuideInputs in = all_on_inputs();
    in.denoise_use = false;
    EXPECT_FALSE(bevel_denoise_guide_flags(in).bump_normal);
  }
  {
    BevelDenoiseGuideInputs in = all_on_inputs();
    in.type = DENOISER_OPTIX;
    EXPECT_FALSE(bevel_denoise_guide_flags(in).bump_normal);
  }
  {
    BevelDenoiseGuideInputs in = all_on_inputs();
    in.passes = DENOISER_PASS_ALBEDO;
    EXPECT_FALSE(bevel_denoise_guide_flags(in).bump_normal);
  }
  {
    BevelDenoiseGuideInputs in = all_on_inputs();
    in.sw_bump_normal = false;
    EXPECT_FALSE(bevel_denoise_guide_flags(in).bump_normal);
  }
}

TEST(GuideFlags, film_socket_defaults_to_stock)
{
  EXPECT_FALSE(bevel_socket_default<bool>(Film::get_node_type(), "bevel_denoise_bump_normal"));
  Film film;
  EXPECT_FALSE(film.get_bevel_denoise_bump_normal());
}

CCL_NAMESPACE_END
