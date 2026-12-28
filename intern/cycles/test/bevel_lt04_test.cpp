/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include "integrator/bevel_pipe_hygiene.h"
#include "kernel/features.h"
#include "kernel/light/bevel_lt04.h"
#include "kernel/types.h"

CCL_NAMESPACE_BEGIN

TEST(bevel_lt04, StructLayoutAndFeatureBits)
{
  static_assert(sizeof(KernelBevelLightMult) == 32, "KernelBevelLightMult must be 32 bytes");
  static_assert(alignof(KernelBevelLightMult) == 16, "KernelBevelLightMult must be 16B aligned");
  static_assert(sizeof(KernelIntegrator) % 16 == 0, "KernelIntegrator must stay 16-byte aligned");

  EXPECT_EQ(BEVEL_LT04_WORLD_SLOT, 1);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_LT04, 1ULL << 54ULL);
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_LT04_SHADOW, 1ULL << 55ULL);
  EXPECT_NE(KERNEL_FEATURE_BEVEL_VARIANT_MASK & KERNEL_FEATURE_BEVEL_LT04, 0ULL);
  EXPECT_NE(KERNEL_FEATURE_BEVEL_VARIANT_MASK & KERNEL_FEATURE_BEVEL_LT04_SHADOW, 0ULL);
}

TEST(bevel_lt04, IdentityAndNeutralPredicates)
{
  const KernelBevelLightMult id = bevel_lt04_identity();
  EXPECT_FLOAT_EQ(id.camera, 1.0f);
  EXPECT_FLOAT_EQ(id.diffuse, 1.0f);
  EXPECT_FLOAT_EQ(id.glossy, 1.0f);
  EXPECT_FLOAT_EQ(id.transmission, 1.0f);
  EXPECT_FLOAT_EQ(id.volume, 1.0f);
  EXPECT_FLOAT_EQ(id.shadow_opacity, 1.0f);
  EXPECT_FLOAT_EQ(id.pad0, 0.0f);
  EXPECT_FLOAT_EQ(id.pad1, 0.0f);

  EXPECT_TRUE(bevel_lt04_is_neutral(id));
  EXPECT_FALSE(bevel_lt04_has_shadow_opacity(id));

  KernelBevelLightMult m = id;
  m.diffuse = 0.5f;
  EXPECT_FALSE(bevel_lt04_is_neutral(m));
  EXPECT_FALSE(bevel_lt04_has_shadow_opacity(m));

  m = id;
  m.shadow_opacity = 0.5f;
  EXPECT_FALSE(bevel_lt04_is_neutral(m));
  EXPECT_TRUE(bevel_lt04_has_shadow_opacity(m));
}

TEST(bevel_lt04, NEEPerLobeScalingAndIdentityFastPath)
{
  BsdfEval eval;
  eval.diffuse = make_float3(0.4f, 0.2f, 0.1f);
  eval.glossy = make_float3(0.3f, 0.5f, 0.2f);
  const float3 trans = make_float3(0.1f, 0.15f, 0.25f);
  eval.sum = eval.diffuse + eval.glossy + trans;

  /* Neutral identity leaves BsdfEval bit-exact. */
  BsdfEval eval_id = eval;
  bevel_lt04_scale_bsdf_eval_mult(&eval_id, bevel_lt04_identity());
  EXPECT_FLOAT_EQ(eval_id.diffuse.x, eval.diffuse.x);
  EXPECT_FLOAT_EQ(eval_id.diffuse.y, eval.diffuse.y);
  EXPECT_FLOAT_EQ(eval_id.diffuse.z, eval.diffuse.z);
  EXPECT_FLOAT_EQ(eval_id.glossy.x, eval.glossy.x);
  EXPECT_FLOAT_EQ(eval_id.glossy.y, eval.glossy.y);
  EXPECT_FLOAT_EQ(eval_id.glossy.z, eval.glossy.z);
  EXPECT_FLOAT_EQ(eval_id.sum.x, eval.sum.x);
  EXPECT_FLOAT_EQ(eval_id.sum.y, eval.sum.y);
  EXPECT_FLOAT_EQ(eval_id.sum.z, eval.sum.z);

  /* Non-neutral per-lobe scaling. */
  KernelBevelLightMult m = bevel_lt04_identity();
  m.diffuse = 0.0f;
  m.glossy = 2.0f;
  m.transmission = 0.5f;

  BsdfEval scaled = eval;
  bevel_lt04_scale_bsdf_eval_mult(&scaled, m);
  EXPECT_FLOAT_EQ(scaled.diffuse.x, 0.0f);
  EXPECT_FLOAT_EQ(scaled.diffuse.y, 0.0f);
  EXPECT_FLOAT_EQ(scaled.diffuse.z, 0.0f);
  EXPECT_NEAR(scaled.glossy.x, eval.glossy.x * 2.0f, 1e-6f);
  EXPECT_NEAR(scaled.glossy.y, eval.glossy.y * 2.0f, 1e-6f);
  EXPECT_NEAR(scaled.glossy.z, eval.glossy.z * 2.0f, 1e-6f);

  const float3 expected_sum = eval.glossy * 2.0f + trans * 0.5f;
  EXPECT_NEAR(scaled.sum.x, expected_sum.x, 1e-6f);
  EXPECT_NEAR(scaled.sum.y, expected_sum.y, 1e-6f);
  EXPECT_NEAR(scaled.sum.z, expected_sum.z, 1e-6f);
}

TEST(bevel_lt04, ForwardScaleMatchesNEEForExactMISInvariance)
{
  KernelBevelLightMult m = bevel_lt04_identity();
  m.camera = 0.25f;
  m.diffuse = 0.0f;
  m.glossy = 2.0f;
  m.transmission = 0.75f;
  m.volume = 1.5f;

  /* Camera & volume visibility. */
  const float3 s_cam = bevel_lt04_forward_scale_mult(
      m, PATH_RAY_VISIBILITY_CAMERA, 0U, 0, false, zero_spectrum(), zero_spectrum());
  EXPECT_FLOAT_EQ(s_cam.x, 0.25f);

  const float3 s_vol = bevel_lt04_forward_scale_mult(
      m, PATH_RAY_VISIBILITY_VOLUME_SCATTER, 0U, 1, false, zero_spectrum(), zero_spectrum());
  EXPECT_FLOAT_EQ(s_vol.x, 1.5f);

  /* Mixed Principled BSDF at bounce == 1: algebraic cancellation of (f_d + f_g + f_t). */
  const float3 f_d = make_float3(0.45f, 0.20f, 0.10f);
  const float3 f_g = make_float3(0.15f, 0.30f, 0.25f);
  const float3 f_t = make_float3(0.10f, 0.05f, 0.20f);
  const float3 f_sum = f_d + f_g + f_t;
  const float3 w_d = f_d / f_sum;
  const float3 w_g = f_g / f_sum;

  const float3 s_fwd = bevel_lt04_forward_scale_mult(
      m, PATH_RAY_VISIBILITY_DIFFUSE, PATH_RAY_SURFACE_PASS, 1, true, w_d, w_g);
  const float3 fwd_effective = f_sum * s_fwd;
  const float3 nee_effective = f_d * m.diffuse + f_g * m.glossy + f_t * m.transmission;

  EXPECT_NEAR(fwd_effective.x, nee_effective.x, 1e-6f);
  EXPECT_NEAR(fwd_effective.y, nee_effective.y, 1e-6f);
  EXPECT_NEAR(fwd_effective.z, nee_effective.z, 1e-6f);

  /* Shadow-only non-neutral light (diffuse/glossy/transmission == 1.0f) returns exact 1.0f. */
  KernelBevelLightMult shadow_only = bevel_lt04_identity();
  shadow_only.shadow_opacity = 0.5f;
  const float3 s_id = bevel_lt04_forward_scale_mult(shadow_only,
                                                    PATH_RAY_VISIBILITY_DIFFUSE,
                                                    PATH_RAY_SURFACE_PASS,
                                                    1,
                                                    true,
                                                    make_float3(0.7f, 0.7f, 0.7f),
                                                    make_float3(0.5f, 0.5f, 0.5f));
  EXPECT_FLOAT_EQ(s_id.x, 1.0f);
  EXPECT_FLOAT_EQ(s_id.y, 1.0f);
  EXPECT_FLOAT_EQ(s_id.z, 1.0f);

  /* Indirect bounce > 1 falls back cleanly to last-bounce path visibility. */
  const float3 s_ind_trans = bevel_lt04_forward_scale_mult(
      m,
      PATH_RAY_VISIBILITY_TRANSMIT | PATH_RAY_VISIBILITY_GLOSSY,
      PATH_RAY_SURFACE_PASS,
      2,
      true,
      w_d,
      w_g);
  EXPECT_FLOAT_EQ(s_ind_trans.x, 0.75f);

  const float3 s_ind_gloss = bevel_lt04_forward_scale_mult(
      m, PATH_RAY_VISIBILITY_GLOSSY, PATH_RAY_SURFACE_PASS, 2, true, w_d, w_g);
  EXPECT_FLOAT_EQ(s_ind_gloss.x, 2.0f);
}

TEST(bevel_lt04, ShadowOpacityExactLinearityOpaqueAndGlass)
{
  const float opacities[] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f};

  /* Opaque blocker (T = 0): exact linear attenuation (1 - o). */
  for (const float o : opacities) {
    const Spectrum eff = bevel_lt04_shadow_effective_transmittance(zero_spectrum(), o);
    const float expected = 1.0f - o;
    EXPECT_FLOAT_EQ(eff.x, expected);
    EXPECT_FLOAT_EQ(eff.y, expected);
    EXPECT_FLOAT_EQ(eff.z, expected);
  }

  /* Glass slab transmittance T_glass: exact linear blend mix(1, T_glass, o). */
  const Spectrum t_glass = make_float3(0.92f, 0.84f, 0.68f);
  const Spectrum eff_0 = bevel_lt04_shadow_effective_transmittance(t_glass, 0.0f);
  const Spectrum eff_half = bevel_lt04_shadow_effective_transmittance(t_glass, 0.5f);
  const Spectrum eff_1 = bevel_lt04_shadow_effective_transmittance(t_glass, 1.0f);

  EXPECT_FLOAT_EQ(eff_0.x, 1.0f);
  EXPECT_FLOAT_EQ(eff_0.y, 1.0f);
  EXPECT_FLOAT_EQ(eff_0.z, 1.0f);

  EXPECT_FLOAT_EQ(eff_1.x, t_glass.x);
  EXPECT_FLOAT_EQ(eff_1.y, t_glass.y);
  EXPECT_FLOAT_EQ(eff_1.z, t_glass.z);

  /* Midpoint linearity: rel_err == 0.0. */
  const Spectrum expected_half = 0.5f * (eff_0 + eff_1);
  EXPECT_FLOAT_EQ(eff_half.x, expected_half.x);
  EXPECT_FLOAT_EQ(eff_half.y, expected_half.y);
  EXPECT_FLOAT_EQ(eff_half.z, expected_half.z);

  /* Unoccluded ray (T = 1): unaffected for all shadow opacities. */
  for (const float o : opacities) {
    const Spectrum eff = bevel_lt04_shadow_effective_transmittance(one_spectrum(), o);
    EXPECT_FLOAT_EQ(eff.x, 1.0f);
    EXPECT_FLOAT_EQ(eff.y, 1.0f);
    EXPECT_FLOAT_EQ(eff.z, 1.0f);
  }
}

TEST(bevel_lt04, ShadowOpacitySingleResolveMultiBatchBakedAndOpaque)
{
  const Spectrum unshadowed = make_float3(2.4f, 1.5f, 0.8f);
  const float opacities[] = {0.0f, 0.25f, 0.5f, 0.75f, 1.0f};

  /* Simulate 3 shadow intersection batches combining baked hair/curve/glass transmittance,
   * multiple transparent sheets, and a volume segment. */
  const Spectrum t_baked_b1 = make_float3(0.70f, 0.65f, 0.60f);
  const Spectrum t_surf_b1[4] = {
      make_float3(0.85f, 0.90f, 0.80f),
      make_float3(0.92f, 0.84f, 0.68f),
      make_float3(0.75f, 0.75f, 0.75f),
      make_float3(0.88f, 0.82f, 0.78f),
  };
  const Spectrum t_baked_b2 = make_float3(0.80f, 0.85f, 0.90f);
  const Spectrum t_surf_b2[4] = {
      make_float3(0.90f, 0.70f, 0.60f),
      make_float3(0.95f, 0.95f, 0.95f),
      make_float3(0.60f, 0.80f, 0.90f),
      make_float3(0.85f, 0.85f, 0.85f),
  };
  const Spectrum t_surf_b3[2] = {
      make_float3(0.90f, 0.85f, 0.80f),
      make_float3(0.70f, 0.75f, 0.80f),
  };
  const Spectrum t_vol = make_float3(0.82f, 0.76f, 0.71f);

  Spectrum t_total = t_baked_b1 * t_baked_b2 * t_vol;
  for (const Spectrum &t : t_surf_b1) {
    t_total *= t;
  }
  for (const Spectrum &t : t_surf_b2) {
    t_total *= t;
  }
  for (const Spectrum &t : t_surf_b3) {
    t_total *= t;
  }

  /* Multi-batch raw accumulation + single resolve on final batch matches L * ((1 - o) + o * T). */
  for (const float o : opacities) {
    Spectrum raw_throughput = unshadowed;
    /* Batch 1: baked + 4 surface hits (saved unshadowed once before mutations). */
    const Spectrum saved_unshadowed = raw_throughput;
    raw_throughput *= t_baked_b1;
    for (const Spectrum &t : t_surf_b1) {
      raw_throughput *= t;
    }
    /* Batch 2: baked + 4 surface hits (saved_unshadowed preserved untouched). */
    raw_throughput *= t_baked_b2;
    for (const Spectrum &t : t_surf_b2) {
      raw_throughput *= t;
    }
    /* Batch 3 (final): 2 surface hits + volume, then single resolve. */
    for (const Spectrum &t : t_surf_b3) {
      raw_throughput *= t;
    }
    raw_throughput *= t_vol;

    const Spectrum resolved = bevel_lt04_resolve_shadow_throughput(
        saved_unshadowed, raw_throughput, o);
    const Spectrum expected = unshadowed * (make_spectrum(1.0f - o) + t_total * o);

    EXPECT_NEAR(resolved.x, expected.x, 1e-5f);
    EXPECT_NEAR(resolved.y, expected.y, 1e-5f);
    EXPECT_NEAR(resolved.z, expected.z, 1e-5f);
  }

  /* Opaque blocker in batch 2 after batch 1 baked + transparent hits:
   * must resolve to exact L * (1 - o), unaffected by batch 1 transmittance. */
  for (const float o : opacities) {
    Spectrum raw_throughput = unshadowed;
    const Spectrum saved_unshadowed = raw_throughput;
    raw_throughput *= t_baked_b1;
    for (const Spectrum &t : t_surf_b1) {
      raw_throughput *= t;
    }
    /* Batch 2 encounters an opaque blocker (T_total = 0). */
    const Spectrum resolved = bevel_lt04_resolve_shadow_throughput(
        saved_unshadowed, zero_spectrum(), o);
    const Spectrum expected = unshadowed * (1.0f - o);

    EXPECT_NEAR(resolved.x, expected.x, 1e-6f);
    EXPECT_NEAR(resolved.y, expected.y, 1e-6f);
    EXPECT_NEAR(resolved.z, expected.z, 1e-6f);
  }

  /* Unoccluded ray (raw_throughput == unshadowed) and out-of-range opacity clamping. */
  for (const float o : opacities) {
    const Spectrum resolved = bevel_lt04_resolve_shadow_throughput(unshadowed, unshadowed, o);
    EXPECT_NEAR(resolved.x, unshadowed.x, 1e-6f);
    EXPECT_NEAR(resolved.y, unshadowed.y, 1e-6f);
    EXPECT_NEAR(resolved.z, unshadowed.z, 1e-6f);
  }

  const Spectrum clamped_lo = bevel_lt04_resolve_shadow_throughput(
      unshadowed, zero_spectrum(), -0.5f);
  EXPECT_FLOAT_EQ(clamped_lo.x, unshadowed.x);
  EXPECT_FLOAT_EQ(clamped_lo.y, unshadowed.y);
  EXPECT_FLOAT_EQ(clamped_lo.z, unshadowed.z);

  const Spectrum clamped_hi = bevel_lt04_resolve_shadow_throughput(
      unshadowed, unshadowed * t_vol, 1.5f);
  EXPECT_FLOAT_EQ(clamped_hi.x, unshadowed.x * t_vol.x);
  EXPECT_FLOAT_EQ(clamped_hi.y, unshadowed.y * t_vol.y);
  EXPECT_FLOAT_EQ(clamped_hi.z, unshadowed.z * t_vol.z);
}

TEST(bevel_lt04, Slot1WorldIndexAndPipeHygieneNeverFreed)
{
  /* LIGHT_BACKGROUND maps directly to BEVEL_LT04_WORLD_SLOT (Slot 1) with zero KernelIntegrator
   * fields; LIGHT_TRIANGLE and PRIM_NONE map to Slot 0 (neutral). */
  LightSample ls = {};
  ls.type = LIGHT_BACKGROUND;
  ls.prim = PRIM_NONE;
  EXPECT_EQ(bevel_lt04_light_index_from_sample(nullptr, &ls), BEVEL_LT04_WORLD_SLOT);

  ls.type = LIGHT_TRIANGLE;
  ls.prim = 0;
  EXPECT_EQ(bevel_lt04_light_index_from_sample(nullptr, &ls), 0);

  ls.type = LIGHT_POINT;
  ls.prim = PRIM_NONE;
  EXPECT_EQ(bevel_lt04_light_index_from_sample(nullptr, &ls), 0);

  /* Persistent Data VRAM hygiene must never free `bevel_light_mults`. */
  const std::vector<const char *> never = bevel_pipe_transient_never_freed();
  bool found = false;
  for (const char *name : never) {
    if (name != nullptr && strcmp(name, "bevel_light_mults") == 0) {
      found = true;
      break;
    }
  }
  EXPECT_TRUE(found);
}

CCL_NAMESPACE_END
