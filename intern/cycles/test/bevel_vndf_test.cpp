/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-P1-4 -- Bounded VNDF GGX sampling mathematical invariants:
 * 1. Conservative bound factor `k` clips zero valid upper-hemisphere reflection directions across
 *    isotropic, anisotropic, and >1 roughness sweeps.
 * 2. Exact PDF consistency (`bsdf_microfacet_ggx_sample` vs `bsdf_microfacet_ggx_eval`).
 * 3. Feature-flag gating (Stock CPU bit-identity) and closure isolation (Glass / Refraction /
 *    Beckmann unaffected).
 * 4. Monte Carlo white-furnace agreement with Heitz 2018 and reduced below-horizon rejection rate.
 * 5. Unbounded spherical-cap VNDF (`k = 1`) equivalence to Heitz 2018. */

#include <cmath>
#include <cstdint>

#include <gtest/gtest.h>

#include "util/math.h"
#include "util/profiling.h"
#include "util/types.h"

#include "kernel/device/cpu/compat.h"
#include "kernel/device/cpu/globals.h"
#include "kernel/types.h"

#include "kernel/closure/bsdf_microfacet.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Deterministic 64-bit SplitMix / PCG-style PRNG returning uniform floats in [0, 1). */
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

struct KernelGlobalsFixture {
  KernelGlobalsCPU base;
  Profiler profiler;
  ThreadKernelGlobalsCPU kg;

  explicit KernelGlobalsFixture(const uint64_t features) : kg(make_base(features), nullptr, profiler, 0)
  {
  }

  const ThreadKernelGlobalsCPU *ptr() const
  {
    return &kg;
  }

 private:
  KernelGlobalsCPU &make_base(const uint64_t features)
  {
    base.data.kernel_features = features;
    return base;
  }
};

MicrofacetBsdf make_ggx_reflection_bsdf(const float3 N,
                                        const float3 T,
                                        const float alpha_x,
                                        const float alpha_y)
{
  MicrofacetBsdf bsdf = {};
  bsdf.N = N;
  bsdf.T = T;
  bsdf.alpha_x = alpha_x;
  bsdf.alpha_y = alpha_y;
  bsdf.ior = 1.5f;
  bsdf.weight = one_spectrum();
  bsdf.sample_weight = 1.0f;
  bsdf_microfacet_ggx_setup(&bsdf);
  return bsdf;
}

float3 dir_from_cos_phi(const float cos_theta, const float phi)
{
  const float sin_theta = safe_sqrtf(1.0f - cos_theta * cos_theta);
  return make_float3(sin_theta * cosf(phi), sin_theta * sinf(phi), cos_theta);
}

}  // namespace

/* --- 1. Zero clipped valid reflection directions ------------------------------------------- */

TEST(BevelVndf, BoundFactorZeroClippedValidDirections)
{
  const float alphas[] = {0.02f, 0.1f, 0.3f, 0.6f, 1.0f, 1.5f};
  const float cos_nis[] = {0.02f, 0.1f, 0.3f, 0.7f, 0.99f};
  constexpr int kSamples = 10000;

  TestRng rng(0xB3F10001ULL);

  int total_valid_checked = 0;
  for (const float ax : alphas) {
    for (const float ay : alphas) {
      for (const float cos_ni : cos_nis) {
        /* Vary incoming azimuth across configs so anisotropic axes are tested both aligned
         * and oblique. */
        const float phi_i = M_2PI_F * rng.next_float();
        const float3 wi = dir_from_cos_phi(cos_ni, phi_i);
        const float3 wi_ = normalize(make_float3(ax * wi.x, ay * wi.y, wi.z));

        const float k = bevel_microfacet_ggx_bounded_k(cos_ni, ax, ay);
        ASSERT_GE(k, 0.0f);
        ASSERT_LE(k, 1.0f);
        if (min(ax, ay) >= 1.0f) {
          EXPECT_FLOAT_EQ(k, 0.0f);
        }

        const float z_min = -k * wi_.z;

        for (int s = 0; s < kSamples; s++) {
          /* Uniform upper-hemisphere microfacet normal H. */
          const float hz = rng.next_float();
          const float hphi = M_2PI_F * rng.next_float();
          const float hsin = safe_sqrtf(1.0f - hz * hz);
          const float3 H = make_float3(hsin * cosf(hphi), hsin * sinf(hphi), hz);

          const float cos_hi = dot(wi, H);
          if (cos_hi <= 1e-6f) {
            continue;
          }
          const float3 wo = 2.0f * cos_hi * H - wi;
          if (wo.z <= 0.0f) {
            continue;
          }

          /* Invert H = normalize(ax * H_.x, ay * H_.y, H_.z) -> h_ -> c = reflect(wi_, h_). */
          const float3 h_ = normalize(make_float3(H.x / ax, H.y / ay, H.z));
          const float3 c = 2.0f * dot(wi_, h_) * h_ - wi_;

          ASSERT_GE(c.z, z_min - 1e-5f)
              << "Clipped valid reflection normal! ax=" << ax << " ay=" << ay
              << " cos_ni=" << cos_ni << " k=" << k << " c.z=" << c.z << " z_min=" << z_min
              << " wo.z=" << wo.z;
          total_valid_checked++;
        }
      }
    }
  }
  EXPECT_GT(total_valid_checked, 100000);
}

/* --- 2. Exact sample_pdf vs eval_pdf consistency ------------------------------------------- */

TEST(BevelVndf, SampleAndEvalPdfConsistency)
{
  KernelGlobalsFixture kg_bounded(KERNEL_FEATURE_BEVEL_BOUNDED_VNDF);

  const float2 alpha_pairs[] = {
      make_float2(0.05f, 0.05f),
      make_float2(0.2f, 0.2f),
      make_float2(0.5f, 0.5f),
      make_float2(1.0f, 1.0f),
      make_float2(0.1f, 0.6f),
      make_float2(0.8f, 0.15f),
  };
  const float cos_nis[] = {0.05f, 0.25f, 0.6f, 0.95f};
  constexpr int kSamples = 10000;

  /* Tilted shading frame to exercise world <-> local tangent transforms. */
  const float3 N = normalize(make_float3(0.2f, -0.3f, 0.93f));
  const float3 T = normalize(make_float3(0.9f, 0.4f, 0.1f));
  float3 X, Y;
  make_orthonormals_tangent(N, T, &X, &Y);

  TestRng rng(0xB3F10002ULL);

  for (const float2 alpha : alpha_pairs) {
    MicrofacetBsdf bsdf = make_ggx_reflection_bsdf(N, T, alpha.x, alpha.y);
    for (const float cos_ni : cos_nis) {
      const float phi_i = M_2PI_F * rng.next_float();
      const float3 local_wi = dir_from_cos_phi(cos_ni, phi_i);
      const float3 wi = to_global(local_wi, X, Y, N);

      int accepted = 0;
      for (int s = 0; s < kSamples; s++) {
        const float3 rand = make_float3(rng.next_float(), rng.next_float(), rng.next_float());
        Spectrum sample_eval = zero_spectrum();
        float3 wo = zero_float3();
        float sample_pdf = 0.0f;
        float2 sampled_roughness = zero_float2();
        float eta = 0.0f;

        const int label = bsdf_microfacet_ggx_sample(kg_bounded.ptr(),
                                                     reinterpret_cast<const ShaderClosure *>(&bsdf),
                                                     N,
                                                     wi,
                                                     rand,
                                                     &sample_eval,
                                                     &wo,
                                                     &sample_pdf,
                                                     &sampled_roughness,
                                                     &eta);
        if (label == LABEL_NONE) {
          continue;
        }
        accepted++;

        float eval_pdf = 0.0f;
        const Spectrum eval_val = bsdf_microfacet_ggx_eval(
            kg_bounded.ptr(), reinterpret_cast<const ShaderClosure *>(&bsdf), wi, wo, &eval_pdf);

        ASSERT_GT(sample_pdf, 0.0f);
        ASSERT_GT(eval_pdf, 0.0f);
        const float rel_pdf = fabsf(sample_pdf - eval_pdf) / eval_pdf;
        ASSERT_LT(rel_pdf, 1e-3f) << "ax=" << alpha.x << " ay=" << alpha.y
                                  << " cos_ni=" << cos_ni << " sample_pdf=" << sample_pdf
                                  << " eval_pdf=" << eval_pdf;

        const float eval_avg = average(eval_val);
        const float sample_avg = average(sample_eval);
        if (eval_avg > 1e-7f) {
          const float rel_eval = fabsf(sample_avg - eval_avg) / eval_avg;
          ASSERT_LT(rel_eval, 1e-3f) << "ax=" << alpha.x << " ay=" << alpha.y
                                     << " cos_ni=" << cos_ni;
        }
      }
      EXPECT_GT(accepted, kSamples / 2)
          << "ax=" << alpha.x << " ay=" << alpha.y << " cos_ni=" << cos_ni;
    }
  }
}

/* --- 3. Feature gating & closure isolation ------------------------------------------------- */

TEST(BevelVndf, FeatureGatingAndClosureIsolation)
{
  KernelGlobalsFixture kg_stock(0ULL);
  KernelGlobalsFixture kg_bounded(KERNEL_FEATURE_BEVEL_BOUNDED_VNDF);

  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  const float3 T = make_float3(1.0f, 0.0f, 0.0f);
  const float3 wi = dir_from_cos_phi(0.35f, 0.7f);

  TestRng rng(0xB3F10003ULL);

  /* Stock feature bit OFF -> bit-identical to Heitz 2018 GGX VNDF. */
  {
    MicrofacetBsdf bsdf = make_ggx_reflection_bsdf(N, T, 0.45f, 0.75f);
    float3 X, Y;
    make_orthonormals_tangent(N, T, &X, &Y);
    const float3 local_I = make_float3(dot(X, wi), dot(Y, wi), dot(N, wi));

    for (int s = 0; s < 512; s++) {
      const float3 rand = make_float3(rng.next_float(), rng.next_float(), rng.next_float());
      Spectrum eval = zero_spectrum();
      float3 wo = zero_float3();
      float pdf = 0.0f;
      float2 rough = zero_float2();
      float eta = 0.0f;

      const int label = bsdf_microfacet_ggx_sample(kg_stock.ptr(),
                                                   reinterpret_cast<const ShaderClosure *>(&bsdf),
                                                   N,
                                                   wi,
                                                   rand,
                                                   &eval,
                                                   &wo,
                                                   &pdf,
                                                   &rough,
                                                   &eta);

      const float3 ref_local_H = microfacet_ggx_sample_vndf(
          local_I, bsdf.alpha_x, bsdf.alpha_y, make_float2(rand));
      const float3 ref_H = to_global(ref_local_H, X, Y, N);
      const float3 ref_wo = 2.0f * dot(ref_H, wi) * ref_H - wi;
      if (dot(N, ref_wo) < 0.0f) {
        EXPECT_EQ(label, LABEL_NONE);
      }
      else {
        ASSERT_NE(label, LABEL_NONE);
        EXPECT_FLOAT_EQ(wo.x, ref_wo.x);
        EXPECT_FLOAT_EQ(wo.y, ref_wo.y);
        EXPECT_FLOAT_EQ(wo.z, ref_wo.z);
      }
    }
  }

  /* Glass, Refraction, and Beckmann closures must be bit-identical with Bounded VNDF ON vs OFF. */
  auto check_unchanged = [&](MicrofacetBsdf bsdf, const bool is_beckmann) {
    for (int s = 0; s < 512; s++) {
      const float3 rand = make_float3(rng.next_float(), rng.next_float(), rng.next_float());
      Spectrum eval_a = zero_spectrum(), eval_b = zero_spectrum();
      float3 wo_a = zero_float3(), wo_b = zero_float3();
      float pdf_a = 0.0f, pdf_b = 0.0f;
      float2 r_a = zero_float2(), r_b = zero_float2();
      float eta_a = 0.0f, eta_b = 0.0f;

      const int label_a = is_beckmann ?
                              bsdf_microfacet_beckmann_sample(
                                  kg_stock.ptr(),
                                  reinterpret_cast<const ShaderClosure *>(&bsdf),
                                  N,
                                  wi,
                                  rand,
                                  &eval_a,
                                  &wo_a,
                                  &pdf_a,
                                  &r_a,
                                  &eta_a) :
                              bsdf_microfacet_ggx_sample(
                                  kg_stock.ptr(),
                                  reinterpret_cast<const ShaderClosure *>(&bsdf),
                                  N,
                                  wi,
                                  rand,
                                  &eval_a,
                                  &wo_a,
                                  &pdf_a,
                                  &r_a,
                                  &eta_a);
      const int label_b = is_beckmann ?
                              bsdf_microfacet_beckmann_sample(
                                  kg_bounded.ptr(),
                                  reinterpret_cast<const ShaderClosure *>(&bsdf),
                                  N,
                                  wi,
                                  rand,
                                  &eval_b,
                                  &wo_b,
                                  &pdf_b,
                                  &r_b,
                                  &eta_b) :
                              bsdf_microfacet_ggx_sample(
                                  kg_bounded.ptr(),
                                  reinterpret_cast<const ShaderClosure *>(&bsdf),
                                  N,
                                  wi,
                                  rand,
                                  &eval_b,
                                  &wo_b,
                                  &pdf_b,
                                  &r_b,
                                  &eta_b);

      ASSERT_EQ(label_a, label_b);
      if (label_a != LABEL_NONE) {
        EXPECT_FLOAT_EQ(wo_a.x, wo_b.x);
        EXPECT_FLOAT_EQ(wo_a.y, wo_b.y);
        EXPECT_FLOAT_EQ(wo_a.z, wo_b.z);
        EXPECT_FLOAT_EQ(pdf_a, pdf_b);
        EXPECT_FLOAT_EQ(average(eval_a), average(eval_b));

        float epdf_a = 0.0f, epdf_b = 0.0f;
        const Spectrum ev_a = is_beckmann ?
                                  bsdf_microfacet_beckmann_eval(
                                      kg_stock.ptr(),
                                      reinterpret_cast<const ShaderClosure *>(&bsdf),
                                      wi,
                                      wo_a,
                                      &epdf_a) :
                                  bsdf_microfacet_ggx_eval(
                                      kg_stock.ptr(),
                                      reinterpret_cast<const ShaderClosure *>(&bsdf),
                                      wi,
                                      wo_a,
                                      &epdf_a);
        const Spectrum ev_b = is_beckmann ?
                                  bsdf_microfacet_beckmann_eval(
                                      kg_bounded.ptr(),
                                      reinterpret_cast<const ShaderClosure *>(&bsdf),
                                      wi,
                                      wo_a,
                                      &epdf_b) :
                                  bsdf_microfacet_ggx_eval(
                                      kg_bounded.ptr(),
                                      reinterpret_cast<const ShaderClosure *>(&bsdf),
                                      wi,
                                      wo_a,
                                      &epdf_b);
        EXPECT_FLOAT_EQ(epdf_a, epdf_b);
        EXPECT_FLOAT_EQ(average(ev_a), average(ev_b));
      }
    }
  };

  {
    MicrofacetBsdf glass = {};
    glass.N = N;
    glass.T = T;
    glass.alpha_x = 0.5f;
    glass.alpha_y = 0.5f;
    glass.ior = 1.5f;
    glass.weight = one_spectrum();
    glass.sample_weight = 1.0f;
    bsdf_microfacet_ggx_glass_setup(&glass);
    check_unchanged(glass, false);
  }
  {
    MicrofacetBsdf refract = {};
    refract.N = N;
    refract.T = T;
    refract.alpha_x = 0.5f;
    refract.alpha_y = 0.5f;
    refract.ior = 1.5f;
    refract.weight = one_spectrum();
    refract.sample_weight = 1.0f;
    bsdf_microfacet_ggx_refraction_setup(&refract);
    check_unchanged(refract, false);
  }
  {
    MicrofacetBsdf beckmann = {};
    beckmann.N = N;
    beckmann.T = T;
    beckmann.alpha_x = 0.5f;
    beckmann.alpha_y = 0.5f;
    beckmann.ior = 1.5f;
    beckmann.weight = one_spectrum();
    beckmann.sample_weight = 1.0f;
    bsdf_microfacet_beckmann_setup(&beckmann);
    check_unchanged(beckmann, true);
  }
}

/* --- 4. White-furnace integral agreement & lower below-horizon rejection rate -------------- */

TEST(BevelVndf, WhiteFurnaceAndRejectionRate)
{
  KernelGlobalsFixture kg_stock(0ULL);
  KernelGlobalsFixture kg_bounded(KERNEL_FEATURE_BEVEL_BOUNDED_VNDF);

  const float2 alpha_pairs[] = {
      make_float2(0.1f, 0.1f),
      make_float2(0.35f, 0.35f),
      make_float2(0.7f, 0.7f),
      make_float2(1.0f, 1.0f),
      make_float2(0.15f, 0.75f),
      make_float2(0.8f, 0.2f),
  };
  const float cos_nis[] = {0.1f, 0.35f, 0.75f};
  constexpr int kSamples = 200000;

  const float3 N = make_float3(0.0f, 0.0f, 1.0f);
  const float3 T = make_float3(1.0f, 0.0f, 0.0f);

  TestRng rng(0xB3F10004ULL);

  for (const float2 alpha : alpha_pairs) {
    MicrofacetBsdf bsdf = make_ggx_reflection_bsdf(N, T, alpha.x, alpha.y);
    for (const float cos_ni : cos_nis) {
      const float3 wi = dir_from_cos_phi(cos_ni, 0.4f);

      double sum_heitz = 0.0;
      double sum_bounded = 0.0;
      int rej_heitz = 0;
      int rej_bounded = 0;

      for (int s = 0; s < kSamples; s++) {
        const float3 rand = make_float3(rng.next_float(), rng.next_float(), rng.next_float());

        Spectrum eval_h = zero_spectrum();
        float3 wo_h = zero_float3();
        float pdf_h = 0.0f;
        float2 rough_h = zero_float2();
        float eta_h = 0.0f;
        const int label_h = bsdf_microfacet_ggx_sample(
            kg_stock.ptr(),
            reinterpret_cast<const ShaderClosure *>(&bsdf),
            N,
            wi,
            rand,
            &eval_h,
            &wo_h,
            &pdf_h,
            &rough_h,
            &eta_h);
        if (label_h == LABEL_NONE) {
          rej_heitz++;
        }
        else {
          sum_heitz += double(average(eval_h)) / double(pdf_h);
        }

        Spectrum eval_b = zero_spectrum();
        float3 wo_b = zero_float3();
        float pdf_b = 0.0f;
        float2 rough_b = zero_float2();
        float eta_b = 0.0f;
        const int label_b = bsdf_microfacet_ggx_sample(
            kg_bounded.ptr(),
            reinterpret_cast<const ShaderClosure *>(&bsdf),
            N,
            wi,
            rand,
            &eval_b,
            &wo_b,
            &pdf_b,
            &rough_b,
            &eta_b);
        if (label_b == LABEL_NONE) {
          rej_bounded++;
        }
        else {
          sum_bounded += double(average(eval_b)) / double(pdf_b);
        }
      }

      const double furnace_heitz = sum_heitz / double(kSamples);
      const double furnace_bounded = sum_bounded / double(kSamples);
      const double rej_rate_heitz = double(rej_heitz) / double(kSamples);
      const double rej_rate_bounded = double(rej_bounded) / double(kSamples);

      EXPECT_NEAR(furnace_bounded, furnace_heitz, 0.003)
          << "ax=" << alpha.x << " ay=" << alpha.y << " cos_ni=" << cos_ni;

      /* Bounded VNDF must never reject more than Heitz (within Monte Carlo noise). */
      EXPECT_LE(rej_rate_bounded, rej_rate_heitz + 0.003)
          << "ax=" << alpha.x << " ay=" << alpha.y << " cos_ni=" << cos_ni;

      /* At alpha = 1.0, k = 0 -> exact upper-hemisphere bound -> zero below-horizon rejections. */
      if (alpha.x == 1.0f && alpha.y == 1.0f) {
        EXPECT_EQ(rej_bounded, 0) << "cos_ni=" << cos_ni;
        EXPECT_GT(rej_rate_heitz, 0.05) << "cos_ni=" << cos_ni;
        EXPECT_LT(rej_rate_bounded, 0.25 * rej_rate_heitz) << "cos_ni=" << cos_ni;
      }

      /* At rough grazing angles, bounded VNDF cuts below-horizon waste substantially. */
      if (alpha.x >= 0.7f && alpha.y >= 0.7f && cos_ni <= 0.15f) {
        EXPECT_LT(rej_rate_bounded, rej_rate_heitz * 0.4)
            << "ax=" << alpha.x << " ay=" << alpha.y << " cos_ni=" << cos_ni
            << " rej_bounded=" << rej_rate_bounded << " rej_heitz=" << rej_rate_heitz;
      }
    }
  }
}

/* --- 5. Unbounded spherical-cap VNDF (k = 1) matches Heitz 2018 ---------------------------- */

TEST(BevelVndf, UnboundedSphericalCapMatchesHeitz)
{
  const float2 alpha_pairs[] = {
      make_float2(0.15f, 0.15f),
      make_float2(0.6f, 0.6f),
      make_float2(0.2f, 0.8f),
  };
  const float cos_nis[] = {0.2f, 0.75f};
  constexpr int kSamples = 200000;

  TestRng rng(0xB3F10005ULL);

  for (const float2 alpha : alpha_pairs) {
    for (const float cos_ni : cos_nis) {
      const float3 wi = dir_from_cos_phi(cos_ni, 0.5f);
      const float lambda_i = bsdf_aniso_lambda<MicrofacetType::GGX>(alpha.x, alpha.y, wi);

      double hz_heitz = 0.0, hz_cap = 0.0;
      double woz_heitz = 0.0, woz_cap = 0.0;
      double furnace_heitz = 0.0, furnace_cap = 0.0;
      int rej_heitz = 0, rej_cap = 0;

      for (int s = 0; s < kSamples; s++) {
        const float2 r = make_float2(rng.next_float(), rng.next_float());

        const float3 H_h = microfacet_ggx_sample_vndf(wi, alpha.x, alpha.y, r);
        const float3 wo_h = 2.0f * dot(wi, H_h) * H_h - wi;
        hz_heitz += double(H_h.z);
        if (wo_h.z <= 0.0f) {
          rej_heitz++;
        }
        else {
          woz_heitz += double(wo_h.z);
          const float lambda_o = bsdf_aniso_lambda<MicrofacetType::GGX>(alpha.x, alpha.y, wo_h);
          furnace_heitz += double(1.0f + lambda_i) / double(1.0f + lambda_i + lambda_o);
        }

        const float3 H_c = bevel_microfacet_ggx_sample_vndf_bounded(
            wi, alpha.x, alpha.y, r, 1.0f);
        const float3 wo_c = 2.0f * dot(wi, H_c) * H_c - wi;
        hz_cap += double(H_c.z);
        if (wo_c.z <= 0.0f) {
          rej_cap++;
        }
        else {
          woz_cap += double(wo_c.z);
          const float lambda_o = bsdf_aniso_lambda<MicrofacetType::GGX>(alpha.x, alpha.y, wo_c);
          furnace_cap += double(1.0f + lambda_i) / double(1.0f + lambda_i + lambda_o);
        }
      }

      const double inv_n = 1.0 / double(kSamples);
      EXPECT_NEAR(hz_cap * inv_n, hz_heitz * inv_n, 0.003)
          << "ax=" << alpha.x << " ay=" << alpha.y << " cos_ni=" << cos_ni;
      EXPECT_NEAR(woz_cap * inv_n, woz_heitz * inv_n, 0.003)
          << "ax=" << alpha.x << " ay=" << alpha.y << " cos_ni=" << cos_ni;
      EXPECT_NEAR(furnace_cap * inv_n, furnace_heitz * inv_n, 0.003)
          << "ax=" << alpha.x << " ay=" << alpha.y << " cos_ni=" << cos_ni;
      EXPECT_NEAR(double(rej_cap) * inv_n, double(rej_heitz) * inv_n, 0.004)
          << "ax=" << alpha.x << " ay=" << alpha.y << " cos_ni=" << cos_ni;
    }
  }
}

CCL_NAMESPACE_END
