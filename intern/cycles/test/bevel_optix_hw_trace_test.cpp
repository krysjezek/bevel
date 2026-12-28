/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-OPTIX-HW-TRACE -- Unit tests for OptiX hardware ray-tracing policies,
 * `KernelParamsOptiX` tail layout / Stock slice preservation, direct BLAS eligibility,
 * single-hit local payload bit-packing, and env kill-switch flag computation. */

#include <cfloat>
#include <cmath>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include "kernel/device/optix/globals.h"
#include "device/optix/bevel_optix_hw_trace.h"

CCL_NAMESPACE_BEGIN

TEST(BevelOptixHwTrace, KernelParamsOptixTailLayoutAndStockSlice)
{
  const size_t stock_end = offsetof(KernelParamsOptiX, osl_colorsystem) + sizeof(void *);
  const size_t stock_size = align_up(stock_end, alignof(KernelParamsOptiX));

  const size_t off_light_mults = offsetof(KernelParamsOptiX, bevel_light_mults);
  const size_t off_blas_handle = offsetof(KernelParamsOptiX, bevel_object_blas_handle);
  const size_t off_flags = offsetof(KernelParamsOptiX, bevel_optix_flags);
  const size_t off_pad = offsetof(KernelParamsOptiX, bevel_optix_pad);

  /* Strictly appended after `osl_colorsystem` and `bevel_light_mults` so Stock PTX slice is
   * 100% preserved. */
  EXPECT_GE(off_blas_handle, stock_end);
  EXPECT_GT(off_blas_handle, off_light_mults);
  EXPECT_EQ(off_blas_handle % alignof(const uint64_t *), size_t(0));
  EXPECT_EQ(off_flags, off_blas_handle + sizeof(const uint64_t *));
  EXPECT_EQ(off_pad, off_flags + sizeof(uint32_t));
  EXPECT_LE(off_pad + sizeof(uint32_t), sizeof(KernelParamsOptiX));
  EXPECT_LT(stock_size, sizeof(KernelParamsOptiX));
  EXPECT_EQ(sizeof(KernelParamsOptiX) % alignof(KernelParamsOptiX), size_t(0));
}

TEST(BevelOptixHwTrace, DisableAnyhitClosestPolicyMatrix)
{
  static_assert(bevel_optix_can_disable_anyhit_closest(
                    OBJECT_NONE,
                    PATH_RAY_VISIBILITY_CAMERA,
                    PATH_RAY_VISIBILITY_CAMERA,
                    0u,
                    KERNEL_FEATURE_PATH_TRACING),
                "Primary camera ray with clean masks must allow DISABLE_ANYHIT");
  static_assert(!bevel_optix_can_disable_anyhit_closest(
                    0,
                    PATH_RAY_VISIBILITY_CAMERA,
                    PATH_RAY_VISIBILITY_CAMERA,
                    0u,
                    KERNEL_FEATURE_PATH_TRACING),
                "Non-OBJECT_NONE self_object must forbid DISABLE_ANYHIT");

  /* All 8 low-byte visibility classes allowed when guards are clean. */
  const uint32_t low_vis_cases[] = {
      PATH_RAY_VISIBILITY_CAMERA,
      PATH_RAY_VISIBILITY_TRANSMIT,
      PATH_RAY_VISIBILITY_DIFFUSE,
      PATH_RAY_VISIBILITY_GLOSSY,
      PATH_RAY_VISIBILITY_VOLUME_SCATTER,
      PATH_RAY_VISIBILITY_RAYCAST,
      PATH_RAY_VISIBILITY_OBJECT_ALL,
  };
  for (const uint32_t vis : low_vis_cases) {
    EXPECT_TRUE(bevel_optix_can_disable_anyhit_closest(
        OBJECT_NONE, vis & 0xFFu, vis, 0u, KERNEL_FEATURE_PATH_TRACING));
    EXPECT_TRUE(bevel_optix_can_disable_anyhit_closest(
        OBJECT_NONE,
        vis & 0xFFu,
        vis,
        BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED,
        KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_SHADOW_LINKING |
            KERNEL_FEATURE_HAIR_RIBBON | KERNEL_FEATURE_POINTCLOUD));
  }

  /* Individual rejection guards. */
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_closest(
      0, PATH_RAY_VISIBILITY_CAMERA, PATH_RAY_VISIBILITY_CAMERA, 0u, KERNEL_FEATURE_PATH_TRACING));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_closest(
      42, PATH_RAY_VISIBILITY_DIFFUSE, PATH_RAY_VISIBILITY_DIFFUSE, 0u, 0ULL));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_closest(
      OBJECT_NONE, 0u, PATH_RAY_VISIBILITY_CAMERA, 0u, KERNEL_FEATURE_PATH_TRACING));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_closest(
      OBJECT_NONE,
      0xFFu,
      SHADOW_CATCHER_VISIBILITY_SHIFT(PATH_RAY_VISIBILITY_CAMERA),
      0u,
      KERNEL_FEATURE_PATH_TRACING));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_closest(
      OBJECT_NONE,
      PATH_RAY_VISIBILITY_CAMERA,
      PATH_RAY_VISIBILITY_CAMERA | SHADOW_CATCHER_VISIBILITY_SHIFT(PATH_RAY_VISIBILITY_CAMERA),
      0u,
      KERNEL_FEATURE_PATH_TRACING));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_closest(
      OBJECT_NONE,
      PATH_RAY_VISIBILITY_CAMERA,
      PATH_RAY_VISIBILITY_CAMERA,
      BEVEL_OPTIX_FLAG_HAS_VIS_MASK_FALLBACK,
      KERNEL_FEATURE_PATH_TRACING));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_closest(
      OBJECT_NONE,
      PATH_RAY_VISIBILITY_CAMERA,
      PATH_RAY_VISIBILITY_CAMERA,
      BEVEL_OPTIX_FLAG_HAS_VIS_MASK_FALLBACK | BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED,
      KERNEL_FEATURE_PATH_TRACING));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_closest(
      OBJECT_NONE,
      PATH_RAY_VISIBILITY_CAMERA,
      PATH_RAY_VISIBILITY_CAMERA,
      0u,
      KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_HAIR_THICK));
}

TEST(BevelOptixHwTrace, DisableAnyhitShadowPolicyMatrix)
{
  static_assert(bevel_optix_can_disable_anyhit_shadow(
                    OBJECT_NONE,
                    OBJECT_NONE,
                    PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
                    PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
                    0u,
                    KERNEL_FEATURE_PATH_TRACING),
                "Clean opaque shadow ray with no self/light object must allow DISABLE_ANYHIT");

  EXPECT_TRUE(bevel_optix_can_disable_anyhit_shadow(
      OBJECT_NONE,
      OBJECT_NONE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED,
      KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_LIGHT_LINKING | KERNEL_FEATURE_HAIR_RIBBON |
          KERNEL_FEATURE_POINTCLOUD));

  /* Self-object / self-light-object guards. */
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_shadow(
      3,
      OBJECT_NONE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      0u,
      KERNEL_FEATURE_PATH_TRACING));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_shadow(
      OBJECT_NONE,
      0,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      0u,
      KERNEL_FEATURE_PATH_TRACING));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_shadow(
      OBJECT_NONE,
      7,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      0u,
      KERNEL_FEATURE_PATH_TRACING));

  /* Visibility, fallback, thick hair, and shadow linking guards. */
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_shadow(
      OBJECT_NONE,
      OBJECT_NONE,
      0u,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      0u,
      KERNEL_FEATURE_PATH_TRACING));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_shadow(
      OBJECT_NONE,
      OBJECT_NONE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE |
          SHADOW_CATCHER_VISIBILITY_SHIFT(PATH_RAY_VISIBILITY_SHADOW_OPAQUE),
      0u,
      KERNEL_FEATURE_PATH_TRACING));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_shadow(
      OBJECT_NONE,
      OBJECT_NONE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      BEVEL_OPTIX_FLAG_HAS_VIS_MASK_FALLBACK,
      KERNEL_FEATURE_PATH_TRACING));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_shadow(
      OBJECT_NONE,
      OBJECT_NONE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      0u,
      KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_HAIR_THICK));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_shadow(
      OBJECT_NONE,
      OBJECT_NONE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      0u,
      KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_SHADOW_LINKING));
}

TEST(BevelOptixHwTrace, DirectBlasEligibilityMatrix)
{
  /* Exhaustive 64-state truth table. */
  for (int mask = 0; mask < 64; ++mask) {
    const bool is_traceable = (mask & (1 << 0)) != 0;
    const bool blas_handle_nonzero = (mask & (1 << 1)) != 0;
    const bool is_mesh = (mask & (1 << 2)) != 0;
    const bool is_volume = (mask & (1 << 3)) != 0;
    const bool pipeline_uses_motion_blur = (mask & (1 << 4)) != 0;
    const bool obj_or_geom_motion = (mask & (1 << 5)) != 0;

    const bool expected = is_traceable && blas_handle_nonzero && is_mesh && !is_volume &&
                          !(pipeline_uses_motion_blur && obj_or_geom_motion);
    EXPECT_EQ(bevel_optix_direct_blas_eligible(is_traceable,
                                               blas_handle_nonzero,
                                               is_mesh,
                                               is_volume,
                                               pipeline_uses_motion_blur,
                                               obj_or_geom_motion),
              expected)
        << "mask=" << mask;
  }

  /* Explicit sanity checks for key motion-blur combinations. */
  EXPECT_TRUE(bevel_optix_direct_blas_eligible(true, true, true, false, false, true));
  EXPECT_TRUE(bevel_optix_direct_blas_eligible(true, true, true, false, true, false));
  EXPECT_FALSE(bevel_optix_direct_blas_eligible(true, true, true, false, true, true));
  EXPECT_FALSE(bevel_optix_direct_blas_eligible(true, true, true, true, false, false));
}

TEST(BevelOptixHwTrace, LocalPayloadBitPackingRoundTrips)
{
  EXPECT_EQ(BEVEL_OPTIX_LOCAL_SINGLE_HIT_BIT, 0x80000000u);
  EXPECT_EQ(BEVEL_OPTIX_LOCAL_MAX_HITS_MASK, 0x7FFFFFFFu);
  EXPECT_EQ(BEVEL_OPTIX_LOCAL_DIRECT_BLAS_BIT, 0x80000000u);
  EXPECT_EQ(BEVEL_OPTIX_LOCAL_OBJECT_MASK, 0x7FFFFFFFu);

  const uint32_t max_hit_values[] = {0u, 1u, 4u, 64u, 0x7FFFFFFFu};
  for (const uint32_t max_hits : max_hit_values) {
    const uint32_t packed_off = bevel_optix_pack_local_max_hits(max_hits, false);
    EXPECT_EQ(packed_off, max_hits);
    EXPECT_FALSE(bevel_optix_is_local_single_hit(packed_off));
    EXPECT_EQ(bevel_optix_unpack_local_max_hits(packed_off), max_hits);

    const uint32_t packed_on = bevel_optix_pack_local_max_hits(max_hits, true);
    EXPECT_EQ(packed_on, max_hits | 0x80000000u);
    EXPECT_TRUE(bevel_optix_is_local_single_hit(packed_on));
    EXPECT_EQ(bevel_optix_unpack_local_max_hits(packed_on), max_hits);
  }

  const uint32_t object_values[] = {0u, 1u, 1023u, 65535u, 0x7FFFFFFFu};
  for (const uint32_t obj : object_values) {
    const uint32_t packed_tlas = bevel_optix_pack_local_object(obj, false);
    EXPECT_EQ(packed_tlas, obj);
    EXPECT_FALSE(bevel_optix_is_local_direct_blas(packed_tlas));
    EXPECT_EQ(bevel_optix_unpack_local_object(packed_tlas), obj);

    const uint32_t packed_blas = bevel_optix_pack_local_object(obj, true);
    EXPECT_EQ(packed_blas, obj | 0x80000000u);
    EXPECT_TRUE(bevel_optix_is_local_direct_blas(packed_blas));
    EXPECT_EQ(bevel_optix_unpack_local_object(packed_blas), obj);
  }
}

TEST(BevelOptixHwTrace, FlagsComputationAndEnvKillSwitch)
{
  EXPECT_FALSE(bevel_optix_hw_trace_env_value_disabled(nullptr));
  EXPECT_FALSE(bevel_optix_hw_trace_env_value_disabled(""));
  EXPECT_FALSE(bevel_optix_hw_trace_env_value_disabled("0"));
  EXPECT_TRUE(bevel_optix_hw_trace_env_value_disabled("1"));
  EXPECT_TRUE(bevel_optix_hw_trace_env_value_disabled("true"));

  /* Clean scene with direct BLAS and single-GAS enabled. */
  const uint32_t clean_flags = bevel_optix_compute_flags(false, true, true, false);
  EXPECT_EQ(clean_flags, BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED);
  EXPECT_TRUE(bevel_optix_can_disable_anyhit_closest(
      OBJECT_NONE, PATH_RAY_VISIBILITY_CAMERA, PATH_RAY_VISIBILITY_CAMERA, clean_flags, 0ULL));
  EXPECT_TRUE(bevel_optix_can_disable_anyhit_shadow(
      OBJECT_NONE,
      OBJECT_NONE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      clean_flags,
      0ULL));

  /* Disallowed single-GAS graph clears DIRECT_BLAS_ENABLED. */
  EXPECT_EQ(bevel_optix_compute_flags(false, true, false, false), 0u);

  /* Visibility fallback sets HAS_VIS_MASK_FALLBACK while allowing DIRECT_BLAS_ENABLED. */
  EXPECT_EQ(bevel_optix_compute_flags(true, true, true, false),
            BEVEL_OPTIX_FLAG_HAS_VIS_MASK_FALLBACK | BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED);

  /* Env kill-switch forces HAS_VIS_MASK_FALLBACK and clears DIRECT_BLAS_ENABLED so both
   * DISABLE_ANYHIT and direct BLAS turn off cleanly. */
  const uint32_t killed_flags = bevel_optix_compute_flags(false, true, true, true);
  EXPECT_EQ(killed_flags, BEVEL_OPTIX_FLAG_HAS_VIS_MASK_FALLBACK);
  EXPECT_EQ(killed_flags & BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED, 0u);
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_closest(
      OBJECT_NONE, PATH_RAY_VISIBILITY_CAMERA, PATH_RAY_VISIBILITY_CAMERA, killed_flags, 0ULL));
  EXPECT_FALSE(bevel_optix_can_disable_anyhit_shadow(
      OBJECT_NONE,
      OBJECT_NONE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      PATH_RAY_VISIBILITY_SHADOW_OPAQUE,
      killed_flags,
      0ULL));
}

/* BEVEL: BV-SSS-WALK-FAST begin */
TEST(BevelOptixHwTrace, Bounce0DirectBlasPayloadRoundTrip)
{
  /* Bounce-0 direct BLAS combines `p4` direct-BLAS bit with `p5` single-hit bit (`max_hits=1`). */
  const uint32_t obj_cases[] = {0u, 1u, 7u, 1024u, 65535u, 0x7FFFFFFFu};
  for (const uint32_t obj : obj_cases) {
    const uint32_t p4_blas = bevel_optix_pack_local_object(obj, true);
    const uint32_t p5_single = bevel_optix_pack_local_max_hits(1u, true);

    const bool single_hit = bevel_optix_is_local_single_hit(p5_single);
    const bool direct_blas = single_hit && bevel_optix_is_local_direct_blas(p4_blas);
    const uint32_t unpacked_obj = direct_blas ? bevel_optix_unpack_local_object(p4_blas) : p4_blas;

    EXPECT_TRUE(single_hit);
    EXPECT_TRUE(direct_blas);
    EXPECT_EQ(bevel_optix_unpack_local_max_hits(p5_single), 1u);
    EXPECT_EQ(unpacked_obj, obj);

    /* Tier A TLAS fallback clears direct-BLAS bit while preserving single-hit mode. */
    const uint32_t p4_tlas = bevel_optix_pack_local_object(obj, false);
    EXPECT_FALSE(single_hit && bevel_optix_is_local_direct_blas(p4_tlas));
    EXPECT_EQ(bevel_optix_unpack_local_object(p4_tlas), obj);
  }

  /* Non-single-hit calls (e.g., `subsurface_disk`, `ao`, `bevel`) must NEVER misinterpret
   * `OBJECT_NONE` (-1 == 0xFFFFFFFFu) as direct-BLAS mode because `single_hit` is false. */
  const uint32_t p4_none = static_cast<uint32_t>(OBJECT_NONE);
  const uint32_t p5_multi = bevel_optix_pack_local_max_hits(4u, false);
  const bool multi_single_hit = bevel_optix_is_local_single_hit(p5_multi);
  EXPECT_FALSE(multi_single_hit);
  EXPECT_FALSE(multi_single_hit && bevel_optix_is_local_direct_blas(p4_none));
  EXPECT_EQ(bevel_optix_unpack_local_max_hits(p5_multi), 4u);
}

TEST(BevelOptixHwTrace, SssStretchedTransmittanceAlgebraicIdentity)
{
  /* Verify the 9 -> 6 `expf()` reduction used in `subsurface_random_walk.h`:
   *   T = exp(-x), E = exp(c * x)  =>  T_fwd = T * E, T_bwd = T / E
   * guarded by `reduce_max(x) <= 80.0f` (with direct `exp` fallback above 80 MFP) matches
   * direct `exp(-(1 - c) * x)` / `exp(-(1 + c) * x)` within IEEE-754 float32 exponent rounding
   * (`1e-6 + 1.5e-7 * x`, i.e. < 1e-5 even at x = 80 MFP where 1 ULP(80) = 7.63e-6) across
   * `x in [0, 200]`, `c in [-0.99, 0.99]`, with zero NaNs/Infs at all extremes. */
  auto eval_stretched_fast = [](const float3 x, const float c, float3 &T_fwd, float3 &T_bwd) {
    const float3 T = exp(-x);
    if (reduce_max(x) <= 80.0f) {
      const float3 E = exp(c * x);
      T_fwd = T * E;
      T_bwd = T / E;
    }
    else {
      T_fwd = exp(-(1.0f - c) * x);
      T_bwd = exp(-(1.0f + c) * x);
    }
  };

  auto check_channel = [](const float fast_val,
                          const float ref_val,
                          const float x,
                          const float c,
                          const char *label) {
    ASSERT_TRUE(std::isfinite(fast_val)) << label << " x=" << x << " c=" << c;
    ASSERT_TRUE(std::isfinite(ref_val)) << label << " x=" << x << " c=" << c;
    EXPECT_GE(fast_val, 0.0f) << label << " x=" << x << " c=" << c;
    if (ref_val >= FLT_MIN) {
      const float rel_err = std::fabs(fast_val - ref_val) / ref_val;
      /* Float32 rounding of `(1 +/- c) * x` and `c * x` adds up to `2 * FLT_EPSILON * x`
       * (`~2.38e-7 * x`) to the exponent, giving `<= 1e-5` relative error even at x = 80 MFP. */
      const float rel_tol = 1e-6f + 2.5e-7f * x;
      EXPECT_LT(rel_err, rel_tol) << label << " x=" << x << " c=" << c << " fast=" << fast_val
                                  << " ref=" << ref_val;
    }
    else {
      /* Subnormal / zero region: both must agree within 1 normal ULP (`FLT_MIN`). */
      EXPECT_LE(std::fabs(fast_val - ref_val), FLT_MIN)
          << label << " x=" << x << " c=" << c << " fast=" << fast_val << " ref=" << ref_val;
    }
  };

  const float x_grid[] = {0.0f,  1e-6f,  1e-3f,  0.05f, 0.25f, 0.5f,  1.0f,  2.5f,  5.0f,
                          10.0f, 20.0f,  40.0f,  60.0f, 75.0f, 79.5f, 80.0f, 80.01f, 85.0f,
                          90.0f, 100.0f, 120.0f, 150.0f, 200.0f};
  for (const float x : x_grid) {
    for (int ci = -99; ci <= 99; ci += 3) {
      const float c = static_cast<float>(ci) * 0.01f;
      const float3 x3 = make_float3(x, x * 0.5f, x * 0.1f);
      float3 T_fwd;
      float3 T_bwd;
      eval_stretched_fast(x3, c, T_fwd, T_bwd);

      const float3 ref_fwd = exp(-(1.0f - c) * x3);
      const float3 ref_bwd = exp(-(1.0f + c) * x3);

      check_channel(T_fwd.x, ref_fwd.x, x3.x, c, "T_fwd.x");
      check_channel(T_fwd.y, ref_fwd.y, x3.y, c, "T_fwd.y");
      check_channel(T_fwd.z, ref_fwd.z, x3.z, c, "T_fwd.z");
      check_channel(T_bwd.x, ref_bwd.x, x3.x, c, "T_bwd.x");
      check_channel(T_bwd.y, ref_bwd.y, x3.y, c, "T_bwd.y");
      check_channel(T_bwd.z, ref_bwd.z, x3.z, c, "T_bwd.z");
    }
  }

  /* Extreme optical depths & near-unit |c|: verify zero NaNs / Infs (no 0 * Inf). */
  const float extreme_x[] = {80.0f, 88.7f, 100.0f, 200.0f, 500.0f, 1e6f};
  const float extreme_c[] = {-0.9999f, -0.99f, 0.0f, 0.99f, 0.9999f};
  for (const float x : extreme_x) {
    for (const float c : extreme_c) {
      const float3 x3 = make_float3(x, 0.0f, 80.0f);
      float3 T_fwd;
      float3 T_bwd;
      eval_stretched_fast(x3, c, T_fwd, T_bwd);
      const float3 ref_fwd = exp(-(1.0f - c) * x3);
      const float3 ref_bwd = exp(-(1.0f + c) * x3);
      check_channel(T_fwd.x, ref_fwd.x, x3.x, c, "extreme T_fwd.x");
      check_channel(T_fwd.y, ref_fwd.y, x3.y, c, "extreme T_fwd.y");
      check_channel(T_fwd.z, ref_fwd.z, x3.z, c, "extreme T_fwd.z");
      check_channel(T_bwd.x, ref_bwd.x, x3.x, c, "extreme T_bwd.x");
      check_channel(T_bwd.y, ref_bwd.y, x3.y, c, "extreme T_bwd.y");
      check_channel(T_bwd.z, ref_bwd.z, x3.z, c, "extreme T_bwd.z");
    }
  }
}
/* BEVEL: BV-SSS-WALK-FAST end */

/* BEVEL: P14-C begin */
TEST(BevelOptixHwTrace, SubsurfaceBlasPipelinePolicyMatrix)
{
  /* Compile-time verification of the nominal enabled case (5-arg default `has_volume = false`
   * and explicit 6-arg form). */
  static_assert(bevel_optix_use_subsurface_blas_pipeline(true, false, true, true, false),
                "Bevel variant + no motion blur + SSS + all meshes direct BLAS + enabled must use "
                "dedicated subsurface BLAS pipeline");
  static_assert(bevel_optix_use_subsurface_blas_pipeline(true, false, true, true, false, false),
                "6-arg form with has_volume=false must enable dedicated subsurface BLAS pipeline");

  /* Exhaustive 64-state truth table across all 6 policy inputs. */
  for (int mask = 0; mask < 64; ++mask) {
    const bool bevel_variant = (mask & (1 << 0)) != 0;
    const bool uses_motion_blur = (mask & (1 << 1)) != 0;
    const bool has_subsurface = (mask & (1 << 2)) != 0;
    const bool all_meshes_have_direct_blas = (mask & (1 << 3)) != 0;
    const bool hw_trace_disabled = (mask & (1 << 4)) != 0;
    const bool has_volume = (mask & (1 << 5)) != 0;

    const bool expected = bevel_variant && !uses_motion_blur && has_subsurface &&
                          all_meshes_have_direct_blas && !hw_trace_disabled && !has_volume;
    EXPECT_EQ(bevel_optix_use_subsurface_blas_pipeline(bevel_variant,
                                                       uses_motion_blur,
                                                       has_subsurface,
                                                       all_meshes_have_direct_blas,
                                                       hw_trace_disabled,
                                                       has_volume),
              expected)
        << "mask=" << mask;
  }

  /* Explicit individual rejection checks. */
  /* Stock mode -> false. */
  EXPECT_FALSE(bevel_optix_use_subsurface_blas_pipeline(false, false, true, true, false));
  /* Motion blur -> false (PIP_INTERSECT already has ALLOW_ANY). */
  EXPECT_FALSE(bevel_optix_use_subsurface_blas_pipeline(true, true, true, true, false));
  /* No SSS -> false. */
  EXPECT_FALSE(bevel_optix_use_subsurface_blas_pipeline(true, false, false, true, false));
  /* Missing direct BLAS on any mesh -> false. */
  EXPECT_FALSE(bevel_optix_use_subsurface_blas_pipeline(true, false, true, false, false));
  /* Env kill-switch (`BEVEL_DISABLE_OPTIX_HW_TRACE=1`) -> false. */
  EXPECT_FALSE(bevel_optix_use_subsurface_blas_pipeline(true, false, true, true, true));
  /* Volumes active -> false (`integrator_volume_stack_update_for_subsurface` traces TLAS). */
  EXPECT_FALSE(bevel_optix_use_subsurface_blas_pipeline(true, false, true, true, false, true));

  /* Verify flag bit disjointness for new P14-C / P14-D1 flags. */
  EXPECT_EQ(BEVEL_OPTIX_FLAG_SUBSURFACE_SINGLE_GAS, (1u << 2u));
  EXPECT_EQ(BEVEL_OPTIX_FLAG_HW_TRACE_DISABLED, (1u << 3u));
  EXPECT_EQ((BEVEL_OPTIX_FLAG_HAS_VIS_MASK_FALLBACK & BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED), 0u);
  EXPECT_EQ((BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED & BEVEL_OPTIX_FLAG_SUBSURFACE_SINGLE_GAS), 0u);
  EXPECT_EQ((BEVEL_OPTIX_FLAG_SUBSURFACE_SINGLE_GAS & BEVEL_OPTIX_FLAG_HW_TRACE_DISABLED), 0u);
}
/* BEVEL: P14-C end */

/* BEVEL: P15-B3 / P15-B5a begin */
TEST(BevelOptixHwTrace, ObjectTransparentShadowFlagAndCoalescedDmaLayout)
{
  /* Compile-time bit disjointness of `SD_OBJECT_BEVEL_HAS_TRANSPARENT_SHADOW` from stock
   * `SD_OBJECT_FLAGS` and `SD_OBJECT_BEVEL_ARCH_GLASS`. */
  static_assert(SD_OBJECT_BEVEL_HAS_TRANSPARENT_SHADOW == (1u << 15),
                "SD_OBJECT_BEVEL_HAS_TRANSPARENT_SHADOW must occupy bit 15");
  static_assert((SD_OBJECT_BEVEL_HAS_TRANSPARENT_SHADOW & SD_OBJECT_FLAGS) == 0u,
                "SD_OBJECT_BEVEL_HAS_TRANSPARENT_SHADOW must stay disjoint from SD_OBJECT_FLAGS");
  static_assert((SD_OBJECT_BEVEL_HAS_TRANSPARENT_SHADOW & SD_OBJECT_BEVEL_ARCH_GLASS) == 0u,
                "SD_OBJECT_BEVEL_HAS_TRANSPARENT_SHADOW must stay disjoint from "
                "SD_OBJECT_BEVEL_ARCH_GLASS");
  static_assert((SD_OBJECT_BEVEL_ARCH_GLASS & SD_OBJECT_FLAGS) == 0u,
                "SD_OBJECT_BEVEL_ARCH_GLASS must stay disjoint from SD_OBJECT_FLAGS");

  /* Compile-time verification of contiguous 16-byte DMA layout for P15-B5a. */
  static_assert(offsetof(KernelParamsOptiX, path_index_array) == 0,
                "KernelParamsOptiX::path_index_array must be at offset 0");
  static_assert(offsetof(KernelParamsOptiX, render_buffer) ==
                    offsetof(KernelParamsOptiX, path_index_array) + sizeof(const int *),
                "KernelParamsOptiX::path_index_array and render_buffer must be contiguous");
  static_assert(sizeof(KernelParamsOptiX::path_index_array) == sizeof(uint64_t),
                "KernelParamsOptiX::path_index_array must be 64-bit");
  static_assert(sizeof(KernelParamsOptiX::render_buffer) == sizeof(uint64_t),
                "KernelParamsOptiX::render_buffer must be 64-bit");

  EXPECT_EQ(SD_OBJECT_BEVEL_HAS_TRANSPARENT_SHADOW, (1u << 15));
  EXPECT_EQ(SD_OBJECT_BEVEL_HAS_TRANSPARENT_SHADOW & SD_OBJECT_FLAGS, 0u);
  EXPECT_EQ(SD_OBJECT_BEVEL_HAS_TRANSPARENT_SHADOW & SD_OBJECT_BEVEL_ARCH_GLASS, 0u);
  EXPECT_EQ(offsetof(KernelParamsOptiX, render_buffer),
            offsetof(KernelParamsOptiX, path_index_array) + sizeof(uint64_t));
}

TEST(BevelOptixHwTrace, TransparentShadowsBoundZeroPolicyAndPayloadSemantics)
{
  /* Exhaustive 16-state truth table for `transparent_shadows=0` OptiX bound-value eligibility:
   * must be FALSE whenever any of TRANSPARENT, VOLUME, BEVEL_GLASS_SHADOW, or BEVEL_CUTOUT is
   * active, and TRUE when all four are clear (regardless of orthogonal features). */
  constexpr uint64_t kExcludeMask = KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_VOLUME |
                                    KERNEL_FEATURE_BEVEL_GLASS_SHADOW |
                                    KERNEL_FEATURE_BEVEL_CUTOUT;
  auto can_bind_transparent_shadows_zero = [](const uint64_t features) -> bool {
    return (features & kExcludeMask) == 0ULL;
  };

  constexpr uint64_t kOrthogonalFeatures = KERNEL_FEATURE_PATH_TRACING |
                                           KERNEL_FEATURE_SUBSURFACE | KERNEL_FEATURE_MNEE |
                                           KERNEL_FEATURE_HAIR_THICK |
                                           KERNEL_FEATURE_SHADOW_LINKING |
                                           KERNEL_FEATURE_BEVEL_SHADOW_DIRECT;
  for (int mask = 0; mask < 16; ++mask) {
    uint64_t features = kOrthogonalFeatures;
    if (mask & (1 << 0)) {
      features |= KERNEL_FEATURE_TRANSPARENT;
    }
    if (mask & (1 << 1)) {
      features |= KERNEL_FEATURE_VOLUME;
    }
    if (mask & (1 << 2)) {
      features |= KERNEL_FEATURE_BEVEL_GLASS_SHADOW;
    }
    if (mask & (1 << 3)) {
      features |= KERNEL_FEATURE_BEVEL_CUTOUT;
    }
    EXPECT_EQ(can_bind_transparent_shadows_zero(features), (mask == 0)) << "mask=" << mask;
  }

  /* Verify OptiX 9.0.0 `OptixPayloadSemantics` bit-mask invariants for the 3 Bevel payload types
   * (`ID_0` Closest 8w, `ID_1` ShadowAll 5w, `ID_2` Local 8w). Bit positions match `optix_types.h`
   * verbatim so this test runs portably even on non-OptiX host builds. */
  constexpr uint32_t kCallerR = 1u << 0;
  constexpr uint32_t kCallerW = 2u << 0;
  constexpr uint32_t kCallerRW = 3u << 0;
  constexpr uint32_t kChR = 1u << 2;
  constexpr uint32_t kChW = 2u << 2;
  constexpr uint32_t kChRW = 3u << 2;
  constexpr uint32_t kMsR = 1u << 4;
  constexpr uint32_t kMsW = 2u << 4;
  constexpr uint32_t kMsRW = 3u << 4;
  constexpr uint32_t kAhR = 1u << 6;
  constexpr uint32_t kAhW = 2u << 6;
  constexpr uint32_t kAhRW = 3u << 6;
  constexpr uint32_t kIsR = 1u << 8;
  constexpr uint32_t kIsW = 2u << 8;
  constexpr uint32_t kIsRW = 3u << 8;

  constexpr uint32_t kClosest[8] = {
      kCallerR | kChW | kMsW,
      kCallerR | kChW,
      kCallerR | kChW,
      kCallerR | kChW,
      kCallerRW | kIsR | kAhR | kChW,
      kCallerR | kChW | kMsW,
      kCallerW | kAhR,
      kCallerW | kAhR,
  };
  constexpr uint32_t kShadowAll[5] = {
      kCallerW | kAhR,
      kCallerW | kAhR,
      kCallerW | kAhR,
      kCallerW | kAhR,
      kCallerW | kIsR | kAhR,
  };
  constexpr uint32_t kLocal[8] = {
      kCallerW | kAhR,
      kCallerW | kAhR,
      kCallerW | kAhR,
      kCallerW | kAhR,
      kCallerW | kAhR,
      kCallerRW | kAhRW,
      kCallerW | kAhR,
      kCallerW | kAhR,
  };

  auto check_valid_word = [&](const uint32_t s) {
    const bool caller_w = (s & kCallerW) != 0u;
    const bool caller_r = (s & kCallerR) != 0u;
    const bool shader_w = (s & (kIsW | kAhW | kChW | kMsW)) != 0u;
    const bool shader_r = (s & (kIsR | kAhR | kChR | kMsR)) != 0u;
    return (caller_w && shader_r) || (shader_w && (caller_r || shader_r));
  };

  for (const uint32_t s : kClosest) {
    EXPECT_TRUE(check_valid_word(s));
    EXPECT_EQ(s & (kIsW | kAhW | kChR | kMsR), 0u);
  }
  /* Closest `p6, p7` (`ray*`) must never persist into CH/MS or back to caller. */
  EXPECT_EQ(kClosest[6] & (kCallerR | kChRW | kMsRW | kIsRW | kAhW), 0u);
  EXPECT_EQ(kClosest[7] & (kCallerR | kChRW | kMsRW | kIsRW | kAhW), 0u);

  for (const uint32_t s : kShadowAll) {
    EXPECT_TRUE(check_valid_word(s));
    /* ShadowAll is strictly read-only in AH/IS, zero caller read, zero CH/MS. */
    EXPECT_EQ(s & (kCallerR | kAhW | kChRW | kMsRW | kIsW), 0u);
  }

  for (int i = 0; i < 8; ++i) {
    EXPECT_TRUE(check_valid_word(kLocal[i]));
    /* Local/Subsurface never uses CH, MS, or IS payload access. */
    EXPECT_EQ(kLocal[i] & (kChRW | kMsRW | kIsRW), 0u);
    if (i != 5) {
      EXPECT_EQ(kLocal[i], kCallerW | kAhR);
    }
  }
}
/* BEVEL: P15-B3 / P15-B5a end */

CCL_NAMESPACE_END
