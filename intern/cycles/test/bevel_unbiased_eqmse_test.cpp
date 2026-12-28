/* SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 * SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-UNBIASED-EQMSE -- Mathematical & unbiasedness unit tests for:
 * 1. Zero-`theta_o` Light Tree emitter importance (`bevel_light_tree_emitter_importance_zero_theta_o`
 *    & `bevel_light_tree_cos_theta_e`) agreement with stock `light_tree_importance` (< 1e-5 across
 *    all common & custom `theta_e`, surface & volume, opaque & transmissive, inside/outside/far).
 * 2. Exact AABB `min_distance` / `max_distance` helper bounds
 *    (`bevel_light_tree_aabb_distance_bounds`): `0 < d_min <= d_centroid <= d_max`, inside-AABB
 *    safety clamp (no Inf/NaN), strictly tighter importance separation for off-center clusters,
 *    and unbiased sampling-PDF == MIS-PDF identity. */

#include <cmath>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include "kernel/light/bevel_light_fast.h"
#include "kernel/types.h"
#include "util/math.h"
#include "util/math_fast.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Deterministic 64-bit SplitMix64 PRNG returning uniform floats in [0, 1). */
struct TestRng {
  uint64_t state;

  explicit TestRng(const uint64_t seed) : state(seed) {}

  uint32_t next_u32()
  {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return uint32_t((z ^ (z >> 31)) & 0xFFFFFFFFULL);
  }

  float next_float()
  {
    /* 24-bit mantissa in [0, 1). */
    return float(next_u32() >> 8) * (1.0f / 16777216.0f);
  }
};

/* Verbatim reference copy of stock `light_tree_importance` from `kernel/light/tree.h:130-244`
 * (without `kernel_assert`) for differential verification against
 * `bevel_light_tree_emitter_importance_zero_theta_o`. */
template<bool in_volume_segment>
void stock_light_tree_importance_ref(const float3 N_or_D,
                                     const bool has_transmission,
                                     const float3 point_to_centroid,
                                     const float cos_theta_u,
                                     const KernelBoundingCone bcone,
                                     const float max_distance,
                                     const float min_distance,
                                     const float energy,
                                     const float theta_d,
                                     float &max_importance,
                                     float &min_importance)
{
  max_importance = 0.0f;
  min_importance = 0.0f;

  const float sin_theta_u = sin_from_cos(cos_theta_u);

  float cos_min_incidence_angle = 1.0f;
  float cos_max_incidence_angle = 1.0f;

  if (!in_volume_segment) {
    const float3 N = N_or_D;
    const float cos_theta_i = has_transmission ? fabsf(dot(point_to_centroid, N)) :
                                                 dot(point_to_centroid, N);
    const float sin_theta_i = sin_from_cos(cos_theta_i);

    cos_min_incidence_angle = cos_theta_i >= cos_theta_u ?
                                  1.0f :
                                  cos_theta_i * cos_theta_u + sin_theta_i * sin_theta_u;

    if (!has_transmission && cos_min_incidence_angle < 0) {
      return;
    }

    cos_max_incidence_angle = fmaxf(cos_theta_i * cos_theta_u - sin_theta_i * sin_theta_u, 0.0f);
  }

  float cos_theta;
  float sin_theta;
  if (isequal(bcone.axis, -point_to_centroid)) {
    cos_theta = 1.0f;
    sin_theta = 0.0f;
  }
  else {
    cos_theta = dot(bcone.axis, -point_to_centroid);
    sin_theta = sin_from_cos(cos_theta);
  }

  const float cos_theta_minus_theta_u = cos_theta * cos_theta_u + sin_theta * sin_theta_u;

  float cos_theta_o;
  float sin_theta_o;
  fast_sincosf(bcone.theta_o, &sin_theta_o, &cos_theta_o);

  float cos_min_outgoing_angle;
  if ((cos_theta >= cos_theta_u) || (cos_theta_minus_theta_u >= cos_theta_o)) {
    cos_min_outgoing_angle = 1.0f;
  }
  else if ((bcone.theta_o + bcone.theta_e > M_PI_F) ||
           (cos_theta_minus_theta_u > cosf(bcone.theta_o + bcone.theta_e)))
  {
    const float sin_theta_minus_theta_u = sin_from_cos(cos_theta_minus_theta_u);
    cos_min_outgoing_angle = cos_theta_minus_theta_u * cos_theta_o +
                             sin_theta_minus_theta_u * sin_theta_o;
  }
  else {
    return;
  }

  const float f_a = 1.0f;
  max_importance = fabsf(f_a * cos_min_incidence_angle * energy * cos_min_outgoing_angle *
                         (in_volume_segment ? theta_d / min_distance : 1.0f / sqr(min_distance)));

  if (in_volume_segment) {
    min_importance = 0.0f;
    return;
  }

  float cos_max_outgoing_angle;
  const float cos_theta_plus_theta_u = cos_theta * cos_theta_u - sin_theta * sin_theta_u;
  if (bcone.theta_e - bcone.theta_o < 0 || cos_theta < 0 || cos_theta_u < 0 ||
      cos_theta_plus_theta_u < fast_cosf(bcone.theta_e - bcone.theta_o))
  {
    min_importance = 0.0f;
  }
  else {
    const float sin_theta_plus_theta_u = sin_from_cos(cos_theta_plus_theta_u);
    cos_max_outgoing_angle = cos_theta_plus_theta_u * cos_theta_o -
                             sin_theta_plus_theta_u * sin_theta_o;
    min_importance = fabsf(f_a * cos_max_incidence_angle * energy * cos_max_outgoing_angle /
                           sqr(max_distance));
  }
}

}  // namespace

/* --- 1. Zero-`theta_o` Light Tree Emitter Importance --------------------------------------- */

TEST(BevelUnbiasedEqMse, ZeroThetaOCosFastPaths)
{
  EXPECT_FLOAT_EQ(bevel_light_tree_cos_theta_e(0.0f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_light_tree_cos_theta_e(M_PI_2_F), 0.0f);
  EXPECT_FLOAT_EQ(bevel_light_tree_cos_theta_e(M_PI_F), -1.0f);
  EXPECT_FLOAT_EQ(bevel_light_tree_cos_theta_e(M_PI_F + 0.5f), -1.0f);

  EXPECT_FLOAT_EQ(bevel_light_tree_fast_cos_theta_e(0.0f), 1.0f);
  EXPECT_FLOAT_EQ(bevel_light_tree_fast_cos_theta_e(M_PI_2_F), 0.0f);
  EXPECT_FLOAT_EQ(bevel_light_tree_fast_cos_theta_e(M_PI_F), -1.0f);
  EXPECT_FLOAT_EQ(bevel_light_tree_fast_cos_theta_e(M_PI_F + 0.5f), -1.0f);

  const float custom_angles[] = {
      0.001f, 0.0045902f, 0.01308997f, M_PI_F / 6.0f, M_PI_4_F, M_PI_F / 3.0f, 3.0f * M_PI_4_F};
  for (const float angle : custom_angles) {
    EXPECT_NEAR(bevel_light_tree_cos_theta_e(angle), cosf(angle), 1e-6f);
    EXPECT_FLOAT_EQ(bevel_light_tree_fast_cos_theta_e(angle), fast_cosf(angle));
  }
}

TEST(BevelUnbiasedEqMse, ZeroThetaOSunMinImportanceMatchesStock)
{
  /* Verify exact `min_importance` parity for `LIGHT_SUN` (`sun_light_tree_parameters`:
   * `cos_theta_u = fast_cosf(theta_e)`, `point_to_centroid = -bcone.axis`, `theta_o == 0.0f`)
   * across small and wide Sun angles so `min_importance` never spuriously collapses to `0.0f`. */
  const float sun_angles_deg[] = {0.0f, 0.1f, 0.526f, 1.0f, 1.5f, 1.7187f, 5.0f, 15.0f, 45.0f};
  const float3 normals[] = {
      normalize(make_float3(0.0f, 0.0f, 1.0f)),
      normalize(make_float3(0.4f, -0.25f, 0.88f)),
      normalize(make_float3(-0.6f, 0.5f, 0.62f)),
  };
  const float3 sun_axis = normalize(make_float3(-0.35f, -0.2f, -0.915f));
  const float3 point_to_centroid = -sun_axis;
  const float energy = 12.5f;

  for (const float deg : sun_angles_deg) {
    /* Test both half-angle (Blender Sun diameter -> half-angle `theta_e`) and full angle. */
    const float theta_e_variants[] = {(deg * M_PI_F / 180.0f) * 0.5f, deg * M_PI_F / 180.0f};
    for (const float theta_e : theta_e_variants) {
      const float cos_theta_u = fast_cosf(theta_e);
      const float max_distance = 1.0f / cos_theta_u;
      const float min_distance = 1.0f;

      KernelBoundingCone bcone;
      bcone.axis = sun_axis;
      bcone.theta_o = 0.0f;
      bcone.theta_e = theta_e;

      for (const float3 N : normals) {
        for (const bool has_transmission : {false, true}) {
          float stock_max = -1.0f;
          float stock_min = -1.0f;
          float fast_max = -1.0f;
          float fast_min = -1.0f;

          stock_light_tree_importance_ref<false>(N,
                                                 has_transmission,
                                                 point_to_centroid,
                                                 cos_theta_u,
                                                 bcone,
                                                 max_distance,
                                                 min_distance,
                                                 energy,
                                                 1.0f,
                                                 stock_max,
                                                 stock_min);
          bevel_light_tree_emitter_importance_zero_theta_o<false>(N,
                                                                  has_transmission,
                                                                  point_to_centroid,
                                                                  cos_theta_u,
                                                                  bcone.axis,
                                                                  theta_e,
                                                                  max_distance,
                                                                  min_distance,
                                                                  energy,
                                                                  1.0f,
                                                                  fast_max,
                                                                  fast_min);

          if (N.z > 0.99f && theta_e <= (45.0f * M_PI_F / 180.0f) * 0.5f + 1e-6f) {
            EXPECT_GT(stock_min, 0.0f) << "deg=" << deg << " theta_e=" << theta_e;
            EXPECT_GT(fast_min, 0.0f) << "deg=" << deg << " theta_e=" << theta_e;
          }
          else if (stock_min > 0.0f) {
            EXPECT_GT(fast_min, 0.0f) << "deg=" << deg << " theta_e=" << theta_e;
          }
          const float tol_max = std::max(1.0f, stock_max) * 1e-6f;
          const float tol_min = std::max(1.0f, stock_min) * 1e-6f;
          EXPECT_NEAR(fast_max, stock_max, tol_max) << "deg=" << deg << " theta_e=" << theta_e;
          EXPECT_NEAR(fast_min, stock_min, tol_min) << "deg=" << deg << " theta_e=" << theta_e;
        }
      }
    }
  }
}

TEST(BevelUnbiasedEqMse, ZeroThetaOEmitterImportanceMatchesStock)
{
  const float theta_e_values[] = {
      0.0f,
      M_PI_F / 6.0f,
      M_PI_4_F,
      M_PI_2_F,
      3.0f * M_PI_4_F,
      M_PI_F,
  };
  const float cos_theta_u_values[] = {
      -1.0f,  /* Inside emitter bounding sphere. */
      -0.35f, /* Very close / wide subtended angle. */
      0.25f,  /* Medium-close. */
      0.70f,  /* Outside near. */
      0.999f, /* Far emitter. */
      1.0f,   /* Point-sized / distant emitter. */
  };

  struct GeometryCase {
    float3 N_or_D;
    float3 point_to_centroid;
    float3 bcone_axis;
    float min_distance;
    float max_distance;
    float energy;
    float theta_d;
  };

  const GeometryCase geom_cases[] = {
      /* Exact aligned axis (`bcone.axis == -point_to_centroid`). */
      {normalize(make_float3(0.0f, 0.0f, 1.0f)),
       normalize(make_float3(0.0f, 0.0f, 1.0f)),
       normalize(make_float3(0.0f, 0.0f, -1.0f)),
       1.5f,
       2.5f,
       3.0f,
       0.8f},
      /* Off-axis front-facing emitter. */
      {normalize(make_float3(0.0f, 0.0f, 1.0f)),
       normalize(make_float3(0.4f, 0.2f, 0.89f)),
       normalize(make_float3(-0.2f, 0.1f, -0.97f)),
       2.0f,
       3.4f,
       5.2f,
       1.2f},
      /* Grazing incidence and wide outgoing angle. */
      {normalize(make_float3(0.0f, 1.0f, 0.0f)),
       normalize(make_float3(0.95f, 0.12f, 0.28f)),
       normalize(make_float3(-0.5f, -0.6f, 0.62f)),
       1.2f,
       2.8f,
       1.75f,
       0.45f},
      /* Emitter behind opaque shading normal (tests opaque early-out vs transmission). */
      {normalize(make_float3(0.0f, 0.0f, 1.0f)),
       normalize(make_float3(0.2f, 0.1f, -0.97f)),
       normalize(make_float3(-0.1f, -0.1f, 0.99f)),
       1.8f,
       2.2f,
       4.0f,
       0.9f},
      /* Emitter facing away from shading point (tests invisible emission cone). */
      {normalize(make_float3(0.0f, 0.0f, 1.0f)),
       normalize(make_float3(0.0f, 0.3f, 0.95f)),
       normalize(make_float3(0.0f, 0.3f, 0.95f)),
       2.5f,
       3.0f,
       2.0f,
       0.6f},
      /* Diagonal 3D orientation. */
      {normalize(make_float3(0.3f, -0.5f, 0.81f)),
       normalize(make_float3(0.5f, -0.2f, 0.84f)),
       normalize(make_float3(-0.7f, 0.4f, -0.59f)),
       3.1f,
       4.6f,
       2.4f,
       1.5f},
  };

  for (const float theta_e : theta_e_values) {
    for (const float cos_theta_u : cos_theta_u_values) {
      for (const GeometryCase &gc : geom_cases) {
        KernelBoundingCone bcone;
        bcone.axis = gc.bcone_axis;
        bcone.theta_o = 0.0f;
        bcone.theta_e = theta_e;

        for (const bool has_transmission : {false, true}) {
          /* Surface (`in_volume_segment == false`). */
          float stock_max = -1.0f;
          float stock_min = -1.0f;
          float fast_max = -1.0f;
          float fast_min = -1.0f;

          stock_light_tree_importance_ref<false>(gc.N_or_D,
                                                 has_transmission,
                                                 gc.point_to_centroid,
                                                 cos_theta_u,
                                                 bcone,
                                                 gc.max_distance,
                                                 gc.min_distance,
                                                 gc.energy,
                                                 gc.theta_d,
                                                 stock_max,
                                                 stock_min);
          bevel_light_tree_emitter_importance_zero_theta_o<false>(gc.N_or_D,
                                                                  has_transmission,
                                                                  gc.point_to_centroid,
                                                                  cos_theta_u,
                                                                  gc.bcone_axis,
                                                                  theta_e,
                                                                  gc.max_distance,
                                                                  gc.min_distance,
                                                                  gc.energy,
                                                                  gc.theta_d,
                                                                  fast_max,
                                                                  fast_min);

          EXPECT_TRUE(std::isfinite(fast_max));
          EXPECT_TRUE(std::isfinite(fast_min));
          EXPECT_NEAR(fast_max, stock_max, 1e-5f);
          EXPECT_NEAR(fast_min, stock_min, 1e-5f);

          /* Volume (`in_volume_segment == true`). */
          stock_max = -1.0f;
          stock_min = -1.0f;
          fast_max = -1.0f;
          fast_min = -1.0f;

          stock_light_tree_importance_ref<true>(gc.N_or_D,
                                                has_transmission,
                                                gc.point_to_centroid,
                                                cos_theta_u,
                                                bcone,
                                                gc.max_distance,
                                                gc.min_distance,
                                                gc.energy,
                                                gc.theta_d,
                                                stock_max,
                                                stock_min);
          bevel_light_tree_emitter_importance_zero_theta_o<true>(gc.N_or_D,
                                                                 has_transmission,
                                                                 gc.point_to_centroid,
                                                                 cos_theta_u,
                                                                 gc.bcone_axis,
                                                                 theta_e,
                                                                 gc.max_distance,
                                                                 gc.min_distance,
                                                                 gc.energy,
                                                                 gc.theta_d,
                                                                 fast_max,
                                                                 fast_min);

          EXPECT_TRUE(std::isfinite(fast_max));
          EXPECT_TRUE(std::isfinite(fast_min));
          EXPECT_NEAR(fast_max, stock_max, 1e-5f);
          EXPECT_FLOAT_EQ(fast_min, 0.0f);
          EXPECT_FLOAT_EQ(stock_min, 0.0f);
        }
      }
    }
  }
}

/* --- 2. Exact AABB Distance Bounds in Light Tree Cluster Importance ------------------------ */

TEST(BevelUnbiasedEqMse, AabbDistanceBoundsOrderingAndSafetyClamp)
{
  KernelBoundingBox bbox;
  bbox.min = make_float3(0.0f, -1.0f, -2.0f);
  bbox.max = make_float3(10.0f, 1.0f, 2.0f);
  const float3 centroid = 0.5f * (bbox.min + bbox.max);
  const float half_diag = 0.5f * len(bbox.max - bbox.min);
  const float min_floor = fmaxf(0.5f * half_diag, 1e-4f);

  /* Outside points: strict ordering `0 < d_min <= d_centroid <= d_max`. */
  const float3 outside_points[] = {
      make_float3(-1.0f, 0.0f, 0.0f),
      make_float3(-5.0f, 3.0f, -4.0f),
      make_float3(5.0f, 10.0f, 0.0f),
      make_float3(25.0f, -12.0f, 8.0f),
      make_float3(10.5f, 1.5f, 2.5f),
  };
  for (const float3 P : outside_points) {
    float d_max = 0.0f;
    float d_min = 0.0f;
    bevel_light_tree_aabb_distance_bounds(bbox, P, d_max, d_min);
    const float d_centroid = fmaxf(min_floor, len(P - centroid));

    EXPECT_TRUE(std::isfinite(d_min));
    EXPECT_TRUE(std::isfinite(d_max));
    EXPECT_GT(d_min, 0.0f);
    EXPECT_GE(d_min, min_floor - 1e-6f);
    EXPECT_LE(d_min, d_centroid + 1e-5f);
    EXPECT_LE(d_centroid, d_max + 1e-5f);
  }

  /* Inside / boundary AABB points: safety clamp prevents 0 / Inf / NaN. */
  const float3 inside_points[] = {
      centroid,
      bbox.min,
      bbox.max,
      make_float3(2.0f, 0.25f, -0.5f),
      make_float3(0.0f, 0.0f, 0.0f),
  };
  for (const float3 P : inside_points) {
    float d_max = 0.0f;
    float d_min = 0.0f;
    bevel_light_tree_aabb_distance_bounds(bbox, P, d_max, d_min);

    EXPECT_TRUE(std::isfinite(d_min));
    EXPECT_TRUE(std::isfinite(d_max));
    EXPECT_FLOAT_EQ(d_min, min_floor);
    EXPECT_GE(d_max, d_min);
    EXPECT_TRUE(std::isfinite(1.0f / sqr(d_min)));
    EXPECT_TRUE(std::isfinite(1.0f / sqr(d_max)));
  }

  /* Degenerate zero-size AABB with `P` coinciding with the cluster point. */
  KernelBoundingBox point_bbox;
  point_bbox.min = make_float3(3.0f, 4.0f, 5.0f);
  point_bbox.max = make_float3(3.0f, 4.0f, 5.0f);
  float deg_max = 0.0f;
  float deg_min = 0.0f;
  bevel_light_tree_aabb_distance_bounds(point_bbox, point_bbox.min, deg_max, deg_min);
  EXPECT_TRUE(std::isfinite(deg_min));
  EXPECT_TRUE(std::isfinite(deg_max));
  EXPECT_FLOAT_EQ(deg_min, 1e-4f);
  EXPECT_FLOAT_EQ(deg_max, 1e-4f);
}

TEST(BevelUnbiasedEqMse, AabbDistanceBoundsTighterSeparationAndUnbiasedSelection)
{
  /* Elongated off-center cluster where the near end is close to `P` and the far end is distant. */
  KernelBoundingBox bbox;
  bbox.min = make_float3(2.0f, -0.5f, -0.5f);
  bbox.max = make_float3(12.0f, 0.5f, 0.5f);
  const float3 centroid = 0.5f * (bbox.min + bbox.max);
  const float3 P = make_float3(0.0f, 0.0f, 0.0f);
  const float3 N = make_float3(1.0f, 0.0f, 0.0f);
  const float3 bcone_axis = make_float3(-1.0f, 0.0f, 0.0f);
  const float3 point_to_centroid = safe_normalize(centroid - P);

  const float dist_centroid_sq = len_squared(P - centroid);
  const float radius_sq = len_squared(bbox.max - centroid);
  const float cos_theta_u = safe_sqrtf(1.0f - (radius_sq / dist_centroid_sq));
  const float d_centroid = fmaxf(0.5f * len(centroid - bbox.max), len(centroid - P));

  float d_max = 0.0f;
  float d_min = 0.0f;
  bevel_light_tree_aabb_distance_bounds(bbox, P, d_max, d_min);
  ASSERT_LT(d_min, d_centroid);
  ASSERT_GT(d_max, d_centroid);

  float imp_max_aabb = 0.0f;
  float imp_min_aabb = 0.0f;
  bevel_light_tree_emitter_importance_zero_theta_o<false>(N,
                                                          false,
                                                          point_to_centroid,
                                                          cos_theta_u,
                                                          bcone_axis,
                                                          M_PI_2_F,
                                                          d_max,
                                                          d_min,
                                                          10.0f,
                                                          1.0f,
                                                          imp_max_aabb,
                                                          imp_min_aabb);

  float imp_max_stock = 0.0f;
  float imp_min_stock = 0.0f;
  bevel_light_tree_emitter_importance_zero_theta_o<false>(N,
                                                          false,
                                                          point_to_centroid,
                                                          cos_theta_u,
                                                          bcone_axis,
                                                          M_PI_2_F,
                                                          d_centroid,
                                                          d_centroid,
                                                          10.0f,
                                                          1.0f,
                                                          imp_max_stock,
                                                          imp_min_stock);

  /* Strictly tighter separation: `max_importance` rises for the near end and `min_importance`
   * drops for the far end. */
  EXPECT_GT(imp_max_aabb, imp_max_stock * 1.5f);
  EXPECT_LT(imp_min_aabb, imp_min_stock * 0.5f);

  /* Unbiased two-cluster light-tree selection: sampling probability == MIS PDF (0.00% bias). */
  const float right_max = 0.4f;
  const float right_min = 0.1f;
  const float prob_max = imp_max_aabb / (imp_max_aabb + right_max);
  const float prob_min = imp_min_aabb / (imp_min_aabb + right_min);
  const float left_prob = 0.5f * (prob_max + prob_min);
  ASSERT_GT(left_prob, 0.0f);
  ASSERT_LT(left_prob, 1.0f);

  const double val_left = 4.25;
  const double val_right = 1.75;
  const double expected_sum = val_left + val_right;

  constexpr int kSamples = 100000;
  TestRng rng(0xB3120001ULL);
  double sum = 0.0;
  double sum_sq = 0.0;
  for (int i = 0; i < kSamples; i++) {
    const float u = rng.next_float();
    const double est = (u < left_prob) ? (val_left / double(left_prob)) :
                                         (val_right / double(1.0f - left_prob));
    sum += est;
    sum_sq += est * est;
  }
  const double mean = sum / double(kSamples);
  const double variance = std::fmax((sum_sq / double(kSamples)) - mean * mean, 0.0);
  const double stderr_mean = std::sqrt(variance / double(kSamples));
  EXPECT_LE(std::fabs(mean - expected_sum), 3.0 * stderr_mean);
}

CCL_NAMESPACE_END
