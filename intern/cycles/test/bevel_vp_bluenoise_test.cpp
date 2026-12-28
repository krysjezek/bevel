/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

/* Enable the Bevel CPU variant dispatch in `path_rng_pixel_init` so this host unit test
 * exercises both the Stock Morton2D fallback and the Bevel Hilbert2D path. */
#define __KERNEL_BEVEL_CPU_VARIANT__

#include "kernel/globals.h"

#include "kernel/features.h"
#include "kernel/sample/pattern.h"
#include "kernel/types.h"
#include "util/profiling.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Reference textbook iterative 16-bit 2D Hilbert curve (xy2d for N = 2^16). */
uint32_t reference_hilbert2d_16bit(uint32_t x, uint32_t y)
{
  x &= 0xFFFFu;
  y &= 0xFFFFu;
  uint32_t d = 0;
  for (int bit = 15; bit >= 0; --bit) {
    const uint32_t s = 1u << bit;
    const uint32_t rx = (x & s) != 0u ? 1u : 0u;
    const uint32_t ry = (y & s) != 0u ? 1u : 0u;
    d = (d << 2) | ((3u * rx) ^ ry);
    if (ry == 0u) {
      if (rx == 1u) {
        x = 0xFFFFu - x;
        y = 0xFFFFu - y;
      }
      std::swap(x, y);
    }
  }
  return d;
}

struct PatternKernelFixture {
  KernelGlobalsCPU base_kg;
  Profiler profiler;
  unique_ptr<ThreadKernelGlobalsCPU> tkg;

  PatternKernelFixture(const uint64_t kernel_features,
                       const SamplingPattern pattern,
                       const int seed,
                       const int pad1_flags = 0)
  {
    base_kg.data.kernel_features = kernel_features;
    base_kg.data.integrator.sampling_pattern = static_cast<int>(pattern);
    base_kg.data.integrator.seed = seed;
    base_kg.data.integrator.pad1 = pad1_flags;
    tkg = make_unique<ThreadKernelGlobalsCPU>(base_kg, nullptr, profiler, 0);
  }

  KernelGlobals kg() const
  {
    return tkg.get();
  }
};

}  // namespace

TEST(BevelVpBlueNoise, HilbertBijection64x64)
{
  constexpr uint32_t kDim = 64u;
  constexpr uint32_t kCount = kDim * kDim;
  std::vector<uint8_t> seen(kCount, 0u);

  for (uint32_t y = 0; y < kDim; ++y) {
    for (uint32_t x = 0; x < kDim; ++x) {
      const uint32_t h = bevel_hilbert2d(x, y);
      ASSERT_LT(h, kCount) << "x=" << x << " y=" << y;
      ASSERT_EQ(seen[h], 0u) << "Duplicate Hilbert index " << h << " at (" << x << ", " << y
                             << ")";
      seen[h] = 1u;
    }
  }

  for (uint32_t d = 0; d < kCount; ++d) {
    EXPECT_EQ(seen[d], 1u) << "Missing Hilbert index " << d;
  }
}

TEST(BevelVpBlueNoise, HilbertBijection256x256)
{
  constexpr uint32_t kDim = 256u;
  constexpr uint32_t kCount = kDim * kDim;
  std::vector<uint8_t> seen(kCount, 0u);

  for (uint32_t y = 0; y < kDim; ++y) {
    for (uint32_t x = 0; x < kDim; ++x) {
      const uint32_t h = bevel_hilbert2d(x, y);
      ASSERT_LT(h, kCount) << "x=" << x << " y=" << y;
      ASSERT_EQ(seen[h], 0u) << "Duplicate Hilbert index " << h << " at (" << x << ", " << y
                             << ")";
      seen[h] = 1u;
    }
  }

  for (uint32_t d = 0; d < kCount; ++d) {
    EXPECT_EQ(seen[d], 1u) << "Missing Hilbert index " << d;
  }
}

TEST(BevelVpBlueNoise, HilbertExactManhattanLocality)
{
  /* Check both 64x64 (d in [0, 4094]) and 256x256 (d in [0, 65534]) for exact unit steps. */
  for (const uint32_t dim : {64u, 256u}) {
    const uint32_t count = dim * dim;
    std::vector<int> inv_x(count, -1);
    std::vector<int> inv_y(count, -1);

    for (uint32_t y = 0; y < dim; ++y) {
      for (uint32_t x = 0; x < dim; ++x) {
        const uint32_t h = bevel_hilbert2d(x, y);
        ASSERT_LT(h, count);
        inv_x[h] = static_cast<int>(x);
        inv_y[h] = static_cast<int>(y);
      }
    }

    int max_step = 0;
    for (uint32_t d = 0; d + 1u < count; ++d) {
      const int dx = std::abs(inv_x[d + 1u] - inv_x[d]);
      const int dy = std::abs(inv_y[d + 1u] - inv_y[d]);
      const int manhattan = dx + dy;
      ASSERT_EQ(manhattan, 1) << "dim=" << dim << " d=" << d << " (" << inv_x[d] << ","
                              << inv_y[d] << ") -> (" << inv_x[d + 1u] << "," << inv_y[d + 1u]
                              << ")";
      if (manhattan > max_step) {
        max_step = manhattan;
      }
    }
    EXPECT_EQ(max_step, 1);
  }
}

TEST(BevelVpBlueNoise, HilbertEliminatesMortonJumps)
{
  constexpr uint32_t kDim = 64u;
  constexpr uint32_t kCount = kDim * kDim;
  std::vector<int> morton_x(kCount, -1);
  std::vector<int> morton_y(kCount, -1);
  std::vector<int> hilbert_x(kCount, -1);
  std::vector<int> hilbert_y(kCount, -1);

  for (uint32_t y = 0; y < kDim; ++y) {
    for (uint32_t x = 0; x < kDim; ++x) {
      const uint32_t m = morton2d(x, y);
      const uint32_t h = bevel_hilbert2d(x, y);
      ASSERT_LT(m, kCount);
      ASSERT_LT(h, kCount);
      morton_x[m] = static_cast<int>(x);
      morton_y[m] = static_cast<int>(y);
      hilbert_x[h] = static_cast<int>(x);
      hilbert_y[h] = static_cast<int>(y);
    }
  }

  int morton_max_step = 0;
  int hilbert_max_step = 0;
  for (uint32_t d = 0; d + 1u < kCount; ++d) {
    const int m_step = std::abs(morton_x[d + 1u] - morton_x[d]) +
                       std::abs(morton_y[d + 1u] - morton_y[d]);
    const int h_step = std::abs(hilbert_x[d + 1u] - hilbert_x[d]) +
                       std::abs(hilbert_y[d + 1u] - hilbert_y[d]);
    if (m_step > morton_max_step) {
      morton_max_step = m_step;
    }
    if (h_step > hilbert_max_step) {
      hilbert_max_step = h_step;
    }
  }

  /* Hilbert never jumps more than 1 pixel; Morton exhibits large diagonal/axis jumps (e.g. 64). */
  EXPECT_EQ(hilbert_max_step, 1);
  EXPECT_GT(morton_max_step, 32);
}

TEST(BevelVpBlueNoise, MatchesReferenceAndHandlesHighBitsSafely)
{
  /* Exhaustive agreement with iterative 16-bit xy2d on 64x64. */
  for (uint32_t y = 0; y < 64u; ++y) {
    for (uint32_t x = 0; x < 64u; ++x) {
      EXPECT_EQ(bevel_hilbert2d(x, y), reference_hilbert2d_16bit(x, y))
          << "x=" << x << " y=" << y;
    }
  }

  /* Full-HD, 4K, and 16-bit boundary coordinates. */
  const uint32_t coords[][2] = {
      {0u, 0u},
      {1u, 0u},
      {0u, 1u},
      {1u, 1u},
      {1919u, 1079u},
      {3839u, 2159u},
      {32767u, 32768u},
      {65535u, 0u},
      {0u, 65535u},
      {65535u, 65535u},
  };
  for (const auto &pt : coords) {
    const uint32_t x = pt[0];
    const uint32_t y = pt[1];
    const uint32_t h = bevel_hilbert2d(x, y);
    EXPECT_EQ(h, reference_hilbert2d_16bit(x, y)) << "x=" << x << " y=" << y;
    /* High bits above 16-bit wrap safely identically to (x & 0xFFFF, y & 0xFFFF). */
    EXPECT_EQ(bevel_hilbert2d(x | 0xABCD0000u, y | 0x12340000u), h);
  }
}

TEST(BevelVpBlueNoise, PathRngPixelInitStockBitIdentityAndBevelHilbert)
{
  constexpr int kSeed = 0x13579BDF;
  constexpr uint kSeedU = static_cast<uint>(kSeed);

  constexpr int kVpBlueNoiseFlag = (1 << 1);

  /* Stock Cycles (no Bevel variant bits set): bit-identical to Morton2D even if pad1 is set. */
  PatternKernelFixture stock_first(
      KERNEL_FEATURE_PATH_TRACING, SAMPLING_PATTERN_BLUE_NOISE_FIRST, kSeed, kVpBlueNoiseFlag);
  PatternKernelFixture stock_pure(
      KERNEL_FEATURE_PATH_TRACING, SAMPLING_PATTERN_BLUE_NOISE_PURE, kSeed, 0);

  /* Bevel F12 final render (`pad1 == 0`): preserves Morton2D RNG parity with Stock & legacy TU. */
  PatternKernelFixture bevel_f12_first(
      KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_LAUNCH_BOUNDS,
      SAMPLING_PATTERN_BLUE_NOISE_FIRST,
      kSeed,
      0);
  PatternKernelFixture bevel_f12_pure(
      KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_TURBO_TRANSPORT,
      SAMPLING_PATTERN_BLUE_NOISE_PURE,
      kSeed,
      0);

  /* Bevel interactive viewport (`BEVEL_INTEGRATOR_FLAG_VP_BLUENOISE` set in `pad1`): Hilbert2D. */
  PatternKernelFixture bevel_vp_first(
      KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_LAUNCH_BOUNDS,
      SAMPLING_PATTERN_BLUE_NOISE_FIRST,
      kSeed,
      kVpBlueNoiseFlag);
  PatternKernelFixture bevel_vp_pure(
      KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_TURBO_TRANSPORT,
      SAMPLING_PATTERN_BLUE_NOISE_PURE,
      kSeed,
      kVpBlueNoiseFlag);

  /* White-noise pattern stays identical regardless of Bevel feature bits or viewport flag. */
  PatternKernelFixture stock_tab(
      KERNEL_FEATURE_PATH_TRACING, SAMPLING_PATTERN_TABULATED_SOBOL, kSeed, 0);
  PatternKernelFixture bevel_tab(
      KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_LAUNCH_BOUNDS,
      SAMPLING_PATTERN_TABULATED_SOBOL,
      kSeed,
      kVpBlueNoiseFlag);

  int diff_count = 0;
  for (int y = 0; y < 32; ++y) {
    for (int x = 0; x < 32; ++x) {
      const uint expected_morton = nested_uniform_scramble_base4(morton2d(x, y), kSeedU);
      const uint expected_hilbert = nested_uniform_scramble_base4(
          bevel_hilbert2d(static_cast<uint32_t>(x), static_cast<uint32_t>(y)), kSeedU);

      EXPECT_EQ(path_rng_pixel_init(stock_first.kg(), 0, x, y), expected_morton);
      EXPECT_EQ(path_rng_pixel_init(stock_pure.kg(), 0, x, y), expected_morton);
      EXPECT_EQ(path_rng_pixel_init(bevel_f12_first.kg(), 0, x, y), expected_morton);
      EXPECT_EQ(path_rng_pixel_init(bevel_f12_pure.kg(), 0, x, y), expected_morton);

      EXPECT_EQ(path_rng_pixel_init(bevel_vp_first.kg(), 0, x, y), expected_hilbert);
      EXPECT_EQ(path_rng_pixel_init(bevel_vp_pure.kg(), 0, x, y), expected_hilbert);

      if (expected_hilbert != expected_morton) {
        ++diff_count;
      }

      const uint expected_white = hash_iqnt2d(x, y) ^ kSeedU;
      EXPECT_EQ(path_rng_pixel_init(stock_tab.kg(), 0, x, y), expected_white);
      EXPECT_EQ(path_rng_pixel_init(bevel_tab.kg(), 0, x, y), expected_white);
    }
  }

  /* Confirm Hilbert actually diverges from Morton across the tile. */
  EXPECT_GT(diff_count, 500);
}

CCL_NAMESPACE_END
