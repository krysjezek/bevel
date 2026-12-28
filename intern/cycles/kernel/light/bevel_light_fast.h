/* SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 * SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-LIGHT-FAST -- Portable, host-testable fast light sampling helpers:
 *   4A. 2-Part Monotone QMC-Preserving CDF Accelerator packed into the tail of
 *       `light_distribution[]` (signaled by
 *       `distribution[n].visibility_flag == BEVEL_LIGHT_DIST_GUIDE_MAGIC`):
 *         - Part 1: O(1) uniform analytic-light direct index for `rand >= tri_cdf_end` with
 *           1-step boundary verification (0 extra memory loads when `num_lights == 1`, 1-2 L1
 *           loads otherwise; 100% bit-identical to Stock binary search).
 *         - Part 2: Chen-Asau (1974) Monotone Guide Table (`M = 1024` for `>= 2048` emitters,
 *           else `256` -> <= 4.1 KB total vs 645 KB for Walker-Vose alias) narrowing triangle
 *           binary search from ~17 steps to ~6-7 steps inside 1-2 L2 cache lines while preserving
 *           100% of 1D Owen-Sobol QMC stratification and 100% bit-exactness vs Stock.
 *   4B. 0-VRAM Light Tree `bcone` precomputed trig packed into `KernelLightTreeNode::pad`
 *       (`pad[0]` validity/sign flags, `pad[3..10]` 8-byte-aligned 4x16-bit quantized
 *       `(cos(theta_o), sin(theta_o), cos(theta_o + theta_e), cos(theta_e - theta_o))`),
 *       leaving `bcone.theta_o` and `bcone.theta_e` 100% untouched. */

#pragma once

#include "kernel/types.h"
#include "util/math.h"
#include "util/math_fast.h"

#ifndef __KERNEL_GPU__
#  include <cmath>
#  include <cstddef>
#  include <cstdint>
#  include <cstring>
#  include <vector>
#endif

/* On GPU (`__KERNEL_BEVEL_VARIANT__` only) and the dedicated Bevel CPU megakernel
 * (`__KERNEL_BEVEL_CPU_VARIANT__`), inline helpers for zero call overhead.
 * On stock CPU, keep runtime-gated `bevel_*` dispatch helpers out-of-line (`ccl_never_inline`) so
 * stock functions retain verbatim codegen when Bevel features are off. */
#if defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_CPU_VARIANT__)
#  define bevel_light_fast_func ccl_device_forceinline
#  define bevel_light_fast_template_func ccl_device_forceinline
#else
#  define bevel_light_fast_func ccl_attr_maybe_unused static ccl_never_inline
#  define bevel_light_fast_template_func static ccl_never_inline
#endif

CCL_NAMESPACE_BEGIN

static_assert(sizeof(KernelLightDistribution) == 16, "KernelLightDistribution must be 16 bytes");
static_assert(sizeof(KernelLightTreeNode) == 80, "KernelLightTreeNode must be 80 bytes");
#ifndef __KERNEL_GPU__
static_assert(offsetof(KernelLightTreeNode, pad) == 69,
              "KernelLightTreeNode::pad must be at byte offset 69");
#endif

/* -------------------------------------------------------------------- */
/* 4A: 2-Part Monotone QMC-Preserving CDF Accelerator (Chen-Asau Guide) */
/* -------------------------------------------------------------------- */

/* Magic tag stored in `light_distribution[num_distribution].visibility_flag` and in the 16-byte
 * header slot `light_distribution[num_distribution + 1]` ('BVGD'). */
#define BEVEL_LIGHT_DIST_GUIDE_MAGIC 0x44475642
#define BEVEL_LIGHT_DIST_GUIDE_UNIFORM_LIGHTS_BIT 0x80000000u
#define BEVEL_LIGHT_DIST_GUIDE_BINS_MASK 0x7FFFFFFFu

/* Extract lane `0..3` as `uint32_t` from a packed 16-byte `KernelLightDistribution` guide slot. */
ccl_device_inline uint32_t bevel_light_dist_guide_lane(const KernelLightDistribution slot,
                                                       const int lane)
{
  switch (lane) {
    case 0:
      return __float_as_uint(slot.totarea);
    case 1:
      return uint32_t(slot.prim);
    case 2:
      return uint32_t(slot.visibility_flag);
    default:
      return uint32_t(slot.object_id);
  }
}

/* Unpack and validate the 16-byte Chen-Asau guide header at `light_distribution[n + 1]`. */
ccl_device_inline bool bevel_light_dist_guide_unpack_header(const KernelLightDistribution header,
                                                            const int n,
                                                            ccl_private int &num_triangles,
                                                            ccl_private int &num_lights,
                                                            ccl_private int &guide_bins,
                                                            ccl_private bool &uniform_lights)
{
  if (__float_as_uint(header.totarea) != uint32_t(BEVEL_LIGHT_DIST_GUIDE_MAGIC)) {
    return false;
  }
  num_triangles = header.prim;
  num_lights = header.visibility_flag;
  if (num_triangles < 0 || num_lights < 0 || num_triangles > n ||
      num_lights != (n - num_triangles))
  {
    return false;
  }
  const uint32_t bins_flags = uint32_t(header.object_id);
  uniform_lights = (bins_flags & BEVEL_LIGHT_DIST_GUIDE_UNIFORM_LIGHTS_BIT) != 0u;
  guide_bins = int(bins_flags & BEVEL_LIGHT_DIST_GUIDE_BINS_MASK);
  return true;
}

/* O(1) initial analytic-light index estimate in `[num_triangles, num_triangles + num_lights - 1]`
 * for `rand in [tri_cdf_end, 1.0f)`. Guaranteed within +-1 of the exact Stock binary-search index
 * whenever the host builder set `BEVEL_LIGHT_DIST_GUIDE_UNIFORM_LIGHTS_BIT`. */
ccl_device_inline int bevel_light_dist_uniform_light_estimate(const float rand,
                                                              const float tri_cdf_end,
                                                              const int num_triangles,
                                                              const int num_lights)
{
  const float inv_span = float(num_lights) / (1.0f - tri_cdf_end);
  int k = int((rand - tri_cdf_end) * inv_span);
  if (k < 0) {
    k = 0;
  }
  else if (k >= num_lights) {
    k = num_lights - 1;
  }
  return num_triangles + k;
}

/* Map `rand in [0.0f, cdf_max)` to Chen-Asau guide bin `0 .. guide_bins - 1`. */
ccl_device_inline int bevel_light_dist_guide_bin(const float rand,
                                                 const float cdf_max,
                                                 const int guide_bins)
{
  const float scale = float(guide_bins) / cdf_max;
  int bin = int(rand * scale);
  if (bin < 0) {
    bin = 0;
  }
  else if (bin >= guide_bins) {
    bin = guide_bins - 1;
  }
  return bin;
}

#ifndef __KERNEL_GPU__
/* Power-of-2 Chen-Asau guide bin count `M`: 1024 for >= 2048 guided emitters (~4 KB), else 256
 * (~1 KB), or 0 when no guided emitters exist. */
inline uint32_t bevel_light_dist_guide_bins(const size_t guide_n)
{
  if (guide_n == 0u) {
    return 0u;
  }
  return (guide_n >= 2048u) ? 1024u : 256u;
}

/* Number of 16-byte `KernelLightDistribution` tail slots required after `distribution[n]`:
 * 1 header slot + ceil((M + 1) / 4) packed uint32 guide slots. */
inline size_t bevel_light_dist_guide_tail_slots(const uint32_t guide_bins)
{
  if (guide_bins == 0u) {
    return 1u;
  }
  return 1u + size_t((guide_bins + 4u) >> 2u);
}

/* O(N + M) host builder for the 2-part QMC-preserving Chen-Asau CDF accelerator packed into
 * `tail[0 .. bevel_light_dist_guide_tail_slots(max_guide_bins) - 1]`.
 *
 * Tail layout at `&distribution[n + 1]`:
 *   - `tail[0]` (16-byte header = 4 x uint32):
 *       `totarea`         = `__uint_as_float(BEVEL_LIGHT_DIST_GUIDE_MAGIC)`
 *       `prim`            = `num_triangles`
 *       `visibility_flag` = `num_lights`
 *       `object_id`       = `guide_bins | (uniform_lights ? UNIFORM_LIGHTS_BIT : 0)`
 *   - `tail[1 ..]` (when `guide_bins > 0`):
 *       `(guide_bins + 1)` `uint32_t` indices packed 4 per 16-byte `KernelLightDistribution` slot,
 *       with `guide[0] = 0`, `guide[M] = guide_n`, and `guide[k]` equal to the largest index
 *       `i in [0, guide_n - 1]` satisfying `distribution[i].totarea <= (k / M) * cdf_max`.
 *
 * Returns `true` if the accelerator was written (caller should tag
 * `distribution[n].visibility_flag = BEVEL_LIGHT_DIST_GUIDE_MAGIC`), or `false` for degenerate
 * distributions (caller falls back identically to Stock binary search). */
inline bool bevel_light_dist_build_guide(const KernelLightDistribution *distribution,
                                         const int num_triangles,
                                         const int num_lights,
                                         const uint32_t max_guide_bins,
                                         KernelLightDistribution *tail)
{
  const size_t tail_slots = bevel_light_dist_guide_tail_slots(max_guide_bins);
  if (tail != nullptr) {
    std::memset(tail, 0, tail_slots * sizeof(KernelLightDistribution));
  }
  if (distribution == nullptr || tail == nullptr || num_triangles < 0 || num_lights < 0) {
    return false;
  }
  const int n = num_triangles + num_lights;
  if (n <= 0) {
    return false;
  }
  const float first_cdf = distribution[0].totarea;
  const float total_cdf = distribution[n].totarea;
  if (first_cdf != 0.0f || total_cdf != 1.0f) {
    return false;
  }

  /* Verify whether analytic lights `[num_triangles, n)` are strictly increasing and uniform
   * within a strict +-0.5-step margin so the device O(1) linear estimate plus 1-step boundary
   * refinement is guaranteed 100% bit-identical to Stock even under GPU fast-math. */
  const float tri_cdf_end = (num_triangles > 0) ? distribution[num_triangles].totarea : 0.0f;
  bool uniform_lights = (num_lights > 0) && std::isfinite(tri_cdf_end) &&
                        (tri_cdf_end >= 0.0f) && (tri_cdf_end < 1.0f);
  if (uniform_lights && num_lights > 1) {
    const float inv_span = float(num_lights) / (1.0f - tri_cdf_end);
    if (!std::isfinite(inv_span) || !(inv_span > 0.0f)) {
      uniform_lights = false;
    }
    else {
      for (int k = 0; k < num_lights; k++) {
        const float lo = distribution[num_triangles + k].totarea;
        const float hi = distribution[num_triangles + k + 1].totarea;
        if (!std::isfinite(lo) || !std::isfinite(hi) || !(hi > lo)) {
          uniform_lights = false;
          break;
        }
        const float est_lo = (lo - tri_cdf_end) * inv_span;
        const float est_hi = (hi - tri_cdf_end) * inv_span;
        if (!(est_lo >= float(k) - 0.5f && est_lo <= float(k) + 0.5f) ||
            !(est_hi >= float(k + 1) - 0.5f && est_hi <= float(k + 1) + 0.5f))
        {
          uniform_lights = false;
          break;
        }
      }
    }
  }

  /* When analytic lights are uniform, guide only `[0, num_triangles)` over `[0, tri_cdf_end)`;
   * otherwise cover the entire `[0, n)` CDF over `[0, 1)`. */
  const int guide_n = uniform_lights ? num_triangles : n;
  const float cdf_max = uniform_lights ? tri_cdf_end : 1.0f;
  uint32_t guide_bins = 0u;
  if (guide_n > 0 && cdf_max > 0.0f) {
    guide_bins = bevel_light_dist_guide_bins(size_t(guide_n));
    if (guide_bins > max_guide_bins) {
      guide_bins = max_guide_bins;
    }
  }

  const uint32_t bins_flags = (guide_bins & BEVEL_LIGHT_DIST_GUIDE_BINS_MASK) |
                              (uniform_lights ? BEVEL_LIGHT_DIST_GUIDE_UNIFORM_LIGHTS_BIT : 0u);
  tail[0].totarea = __uint_as_float(uint32_t(BEVEL_LIGHT_DIST_GUIDE_MAGIC));
  tail[0].prim = num_triangles;
  tail[0].visibility_flag = num_lights;
  tail[0].object_id = int(bins_flags);

  if (guide_bins > 0u) {
    auto store_guide = [&](const uint32_t k, const uint32_t val) {
      KernelLightDistribution &slot = tail[1u + (k >> 2u)];
      switch (k & 3u) {
        case 0u:
          slot.totarea = __uint_as_float(val);
          break;
        case 1u:
          slot.prim = int(val);
          break;
        case 2u:
          slot.visibility_flag = int(val);
          break;
        default:
          slot.object_id = int(val);
          break;
      }
    };

    store_guide(0u, 0u);
    int cur = 0;
    const double inv_m = 1.0 / double(guide_bins);
    const double d_cdf_max = double(cdf_max);
    for (uint32_t k = 1u; k < guide_bins; k++) {
      const float target = float((double(k) * inv_m) * d_cdf_max);
      while (cur + 1 < guide_n && distribution[cur + 1].totarea <= target) {
        cur++;
      }
      store_guide(k, uint32_t(cur));
    }
    store_guide(guide_bins, uint32_t(guide_n));
  }

  return true;
}

/* Host reference mirror of Stock `light_distribution_sample` for unit tests. */
inline int bevel_light_dist_stock_sample_array(const KernelLightDistribution *dist,
                                               const int n,
                                               const float rand)
{
  int first = 0;
  int len = n + 1;
  do {
    const int half_len = len >> 1;
    const int middle = first + half_len;
    if (rand < dist[middle].totarea) {
      len = half_len;
    }
    else {
      first = middle + 1;
      len = len - half_len - 1;
    }
  } while (len > 0);
  return clamp(first - 1, 0, n - 1);
}

/* Host mirror of `bevel_light_distribution_sample_guided` sharing the exact device helpers. */
inline int bevel_light_dist_guide_sample_array(const KernelLightDistribution *dist,
                                               const int n,
                                               const float rand)
{
  if (n <= 16 || dist[n].visibility_flag != BEVEL_LIGHT_DIST_GUIDE_MAGIC) {
    return bevel_light_dist_stock_sample_array(dist, n, rand);
  }
  if (rand < 0.0f) {
    return 0;
  }
  if (!(rand < 1.0f)) {
    return n - 1;
  }

  auto upper_bound_range = [&](int first, int len) -> int {
    while (len > 0) {
      const int half_len = len >> 1;
      const int middle = first + half_len;
      if (rand < dist[middle].totarea) {
        len = half_len;
      }
      else {
        first = middle + 1;
        len = len - half_len - 1;
      }
    }
    return first;
  };

  int num_triangles = 0;
  int num_lights = 0;
  int guide_bins = 0;
  bool uniform_lights = false;
  if (!bevel_light_dist_guide_unpack_header(
          dist[n + 1], n, num_triangles, num_lights, guide_bins, uniform_lights))
  {
    return bevel_light_dist_stock_sample_array(dist, n, rand);
  }

  float cdf_max = 1.0f;
  if (uniform_lights && num_lights > 0) {
    const float tri_cdf_end = (num_triangles > 0) ? dist[num_triangles].totarea : 0.0f;
    if (rand >= tri_cdf_end) {
      if (num_lights == 1) {
        return num_triangles;
      }
      int idx = bevel_light_dist_uniform_light_estimate(
          rand, tri_cdf_end, num_triangles, num_lights);
      if (idx > num_triangles && rand < dist[idx].totarea) {
        idx--;
      }
      else if (idx + 1 < n && rand >= dist[idx + 1].totarea) {
        idx++;
      }
      return idx;
    }
    cdf_max = tri_cdf_end;
  }

  const int guide_n = uniform_lights ? num_triangles : n;
  if (guide_bins <= 0 || guide_n <= 0 || !(cdf_max > 0.0f)) {
    return bevel_light_dist_stock_sample_array(dist, n, rand);
  }

  const int bin = bevel_light_dist_guide_bin(rand, cdf_max, guide_bins);
  const int base_slot = n + 2;
  const int slot_lo_idx = base_slot + (bin >> 2);
  const int lane_lo = bin & 3;
  const KernelLightDistribution slot_lo = dist[slot_lo_idx];
  const int lo = int(bevel_light_dist_guide_lane(slot_lo, lane_lo));
  const int hi_entry = (lane_lo < 3) ?
                           int(bevel_light_dist_guide_lane(slot_lo, lane_lo + 1)) :
                           int(bevel_light_dist_guide_lane(dist[slot_lo_idx + 1], 0));
  const int hi = (hi_entry + 1 < guide_n) ? (hi_entry + 1) : guide_n;

  int first = upper_bound_range(lo, hi - lo + 1);
  if (first == lo) {
    first = upper_bound_range(0, lo);
  }
  else if (first > hi) {
    first = upper_bound_range(hi + 1, guide_n - hi);
  }
  return clamp(first - 1, 0, n - 1);
}
#endif /* !__KERNEL_GPU__ */

/* -------------------------------------------------------------------- */
/* 4B: 0-VRAM Light Tree Bounding Cone Precomputed Trig                 */
/* -------------------------------------------------------------------- */

/* Flags stored in `KernelLightTreeNode::pad[0]`. */
#define BEVEL_BCONE_TRIG_VALID 0x01
#define BEVEL_BCONE_SUM_GT_PI 0x02
#define BEVEL_BCONE_DIFF_NEG 0x04

#ifndef __KERNEL_GPU__
/* Host-only packer: zeroes `knode.pad`, then packs 4x16-bit quantized trig values into
 * `knode.pad[3..10]` (offset 72, 8-byte aligned) and sets flags in `knode.pad[0]`.
 * Leaves `knode.bcone.theta_o` and `knode.bcone.theta_e` 100% untouched. */
inline void bevel_light_tree_pack_bcone_trig(KernelLightTreeNode &knode)
{
  std::memset(knode.pad, 0, sizeof(knode.pad));

  /* Skip packing `LIGHT_TREE_DISTANT` (at most one node per scene): leave `pad[0] == 0` so
   * distant clusters run exact stock `light_tree_node_importance` with zero 16-bit quantization
   * error on `cos_theta_u` / `sin_theta_u`. */
  if (knode.type == LIGHT_TREE_DISTANT) {
    return;
  }

  const float theta_o = knode.bcone.theta_o;
  const float theta_e = knode.bcone.theta_e;
  if (!std::isfinite(theta_o) || !std::isfinite(theta_e) || theta_o < 0.0f ||
      theta_o > M_PI_F + 1e-4f)
  {
    return;
  }

  const double d_o = double(theta_o);
  const double d_e = double(theta_e);
  const double cos_o = std::fmin(std::fmax(std::cos(d_o), -1.0), 1.0);
  const double sin_o = std::fmin(std::fmax(std::sin(d_o), 0.0), 1.0);
  const double cos_sum = std::fmin(std::fmax(std::cos(d_o + d_e), -1.0), 1.0);
  const double cos_diff = std::fmin(std::fmax(std::cos(d_e - d_o), -1.0), 1.0);

  const int16_t cos_o_q = static_cast<int16_t>(std::llround(cos_o * 32767.0));
  const uint16_t sin_o_q = static_cast<uint16_t>(std::llround(sin_o * 65535.0));
  /* Quantize `cos_sum` and `cos_diff` conservatively downward (`floor`) so unpacked
   * `cos_sum <= exact cos(theta_o + theta_e)` (visibility tests never falsely cull clusters) and
   * `cos_diff <= exact cos(theta_e - theta_o)` (`min_importance` cutoffs are never spuriously
   * zeroed, and `theta_o == 0` guarantees `cos_diff_q == cos_sum_q`). */
  const int16_t cos_sum_q = static_cast<int16_t>(
      std::fmin(std::fmax(std::floor(cos_sum * 32767.0), -32767.0), 32767.0));
  const int16_t cos_diff_q = static_cast<int16_t>(
      std::fmin(std::fmax(std::floor(cos_diff * 32767.0), -32767.0), 32767.0));

  uint16_t packed[4];
  packed[0] = static_cast<uint16_t>(cos_o_q);
  packed[1] = sin_o_q;
  packed[2] = static_cast<uint16_t>(cos_sum_q);
  packed[3] = static_cast<uint16_t>(cos_diff_q);
  std::memcpy(&knode.pad[3], packed, sizeof(packed));

  uint8_t flags = BEVEL_BCONE_TRIG_VALID;
  if (theta_o + theta_e > M_PI_F) {
    flags |= BEVEL_BCONE_SUM_GT_PI;
  }
  if (theta_e - theta_o < 0.0f) {
    flags |= BEVEL_BCONE_DIFF_NEG;
  }
  knode.pad[0] = flags;
}
#endif /* !__KERNEL_GPU__ */

/* Unpack 4x16-bit precomputed trig values from 8-byte aligned `knode->pad[3..10]` (offset 72)
 * and flag bits from `knode->pad[0]`. */
ccl_device_inline void bevel_light_tree_unpack_bcone_trig(
    const ccl_global KernelLightTreeNode *knode,
    ccl_private float &cos_theta_o,
    ccl_private float &sin_theta_o,
    ccl_private float &cos_sum,
    ccl_private float &cos_diff,
    ccl_private bool &sum_gt_pi,
    ccl_private bool &diff_neg)
{
  const uint8_t flags = knode->pad[0];
  sum_gt_pi = (flags & BEVEL_BCONE_SUM_GT_PI) != 0;
  diff_neg = (flags & BEVEL_BCONE_DIFF_NEG) != 0;

#if defined(__KERNEL_CUDA__)
  const uint64_t packed = *reinterpret_cast<const uint64_t *>(&knode->pad[3]);
#elif !defined(__KERNEL_GPU__)
  uint64_t packed = 0;
  std::memcpy(&packed, &knode->pad[3], sizeof(packed));
#else
  const uint64_t packed = (uint64_t(knode->pad[3])) | (uint64_t(knode->pad[4]) << 8u) |
                          (uint64_t(knode->pad[5]) << 16u) | (uint64_t(knode->pad[6]) << 24u) |
                          (uint64_t(knode->pad[7]) << 32u) | (uint64_t(knode->pad[8]) << 40u) |
                          (uint64_t(knode->pad[9]) << 48u) | (uint64_t(knode->pad[10]) << 56u);
#endif

  const int16_t cos_o_q = static_cast<int16_t>(static_cast<uint16_t>(packed & 0xFFFFULL));
  const uint16_t sin_o_q = static_cast<uint16_t>((packed >> 16u) & 0xFFFFULL);
  const int16_t cos_sum_q = static_cast<int16_t>(
      static_cast<uint16_t>((packed >> 32u) & 0xFFFFULL));
  const int16_t cos_diff_q = static_cast<int16_t>(
      static_cast<uint16_t>((packed >> 48u) & 0xFFFFULL));

  const float inv_i16 = 1.0f / 32767.0f;
  const float inv_u16 = 1.0f / 65535.0f;
  cos_theta_o = float(cos_o_q) * inv_i16;
  sin_theta_o = float(sin_o_q) * inv_u16;
  cos_sum = float(cos_sum_q) * inv_i16;
  cos_diff = float(cos_diff_q) * inv_i16;
}

/* -------------------------------------------------------------------- */
/* 4C: BV-UNBIASED-EQMSE -- Zero-Trig Emitter Importance & AABB Bounds  */
/* -------------------------------------------------------------------- */

/* Fast cosine of emission cone half-angle `theta_e`:
 *   - `M_PI_2_F` (emissive triangles & default 180-deg area lights): 0.0f (0 trig).
 *   - `>= M_PI_F` (omnidirectional / point lights): -1.0f (0 trig).
 *   - `0.0f` (zero-angle distant / sun lights): 1.0f (0 trig).
 *   - Otherwise (spotlights / spread-clamped area lights): exact `cosf(theta_e)` matching stock
 *     `light_tree_importance` so spotlight/spread boundaries cannot suffer culling bias. */
ccl_device_inline float bevel_light_tree_cos_theta_e(const float theta_e)
{
  if (theta_e == M_PI_2_F) {
    return 0.0f;
  }
  if (theta_e >= M_PI_F) {
    return -1.0f;
  }
  if (theta_e == 0.0f) {
    return 1.0f;
  }
  return cosf(theta_e);
}

/* Fast cosine of emission cone half-angle `theta_e` for the `min_importance` cutoff check,
 * matching stock `light_tree_importance` (`fast_cosf(theta_e)` in `tree.h`) bit-for-bit so
 * single-Sun emitters (`cos_theta_u = fast_cosf(theta_e)`) can never collapse `min_importance`
 * to `0.0f` when `fast_cosf(theta_e)` is 1 ULP below `cosf(theta_e)`. */
ccl_device_inline float bevel_light_tree_fast_cos_theta_e(const float theta_e)
{
  if (theta_e == M_PI_2_F) {
    return 0.0f;
  }
  if (theta_e >= M_PI_F) {
    return -1.0f;
  }
  if (theta_e == 0.0f) {
    return 1.0f;
  }
  return fast_cosf(theta_e);
}

/* Exact specialization of `light_tree_importance` for individual emitters with `bcone.theta_o ==
 * 0.0f` (triangles, area, point, spot, distant lights).
 * When `theta_o == 0.0f`: `cos_theta_o = 1.0f`, `sin_theta_o = 0.0f`, `theta_o + theta_e =
 * theta_e`, and `theta_e - theta_o = theta_e`. Eliminates `fast_sincosf(theta_o)`, full IEEE
 * `cosf(theta_o + theta_e)`, `fast_cosf(theta_e - theta_o)`, and both
 * `sin_from_cos(cos_theta_{minus,plus}_theta_u)` calls while preserving the exact importance
 * formula (0.00% bias). */
template<bool in_volume_segment>
ccl_device_inline void bevel_light_tree_emitter_importance_zero_theta_o(
    const float3 N_or_D,
    const bool has_transmission,
    const float3 point_to_centroid,
    const float cos_theta_u,
    const float3 bcone_axis,
    const float bcone_theta_e,
    const float max_distance,
    const float min_distance,
    const float energy,
    const float theta_d,
    ccl_private float &max_importance,
    ccl_private float &min_importance)
{
  max_importance = 0.0f;
  min_importance = 0.0f;

  const float sin_theta_u = sin_from_cos(cos_theta_u);

  /* cos(theta_i') in the paper, omitted for volume. */
  float cos_min_incidence_angle = 1.0f;
  float cos_max_incidence_angle = 1.0f;

  if (!in_volume_segment) {
    const float3 N = N_or_D;
    const float cos_theta_i = has_transmission ? fabsf(dot(point_to_centroid, N)) :
                                                 dot(point_to_centroid, N);
    const float sin_theta_i = sin_from_cos(cos_theta_i);

    /* cos_min_incidence_angle = cos(max{theta_i - theta_u, 0}) = cos(theta_i') in the paper */
    cos_min_incidence_angle = cos_theta_i >= cos_theta_u ?
                                  1.0f :
                                  cos_theta_i * cos_theta_u + sin_theta_i * sin_theta_u;

    if (!has_transmission && cos_min_incidence_angle < 0.0f) {
      return;
    }

    /* cos_max_incidence_angle = cos(min{theta_i + theta_u, pi}) */
    cos_max_incidence_angle = fmaxf(cos_theta_i * cos_theta_u - sin_theta_i * sin_theta_u, 0.0f);
  }

  float cos_theta;
  float sin_theta;
  if (isequal(bcone_axis, -point_to_centroid)) {
    cos_theta = 1.0f;
    sin_theta = 0.0f;
  }
  else {
    cos_theta = dot(bcone_axis, -point_to_centroid);
    sin_theta = sin_from_cos(cos_theta);
  }

  /* cos(theta - theta_u) */
  const float cos_theta_minus_theta_u = cos_theta * cos_theta_u + sin_theta * sin_theta_u;

  /* Minimum outgoing angle `cos(theta')` with `theta_o == 0.0f` (`cos_theta_o = 1, sin_theta_o =
   * 0`): `cos_theta_minus_theta_u * 1 + sin_theta_minus_theta_u * 0 = cos_theta_minus_theta_u`. */
  float cos_min_outgoing_angle;
  if ((cos_theta >= cos_theta_u) || (cos_theta_minus_theta_u >= 1.0f)) {
    cos_min_outgoing_angle = 1.0f;
  }
  else {
    const float cos_theta_e = bevel_light_tree_cos_theta_e(bcone_theta_e);
    if ((bcone_theta_e > M_PI_F) || (cos_theta_minus_theta_u > cos_theta_e)) {
      cos_min_outgoing_angle = cos_theta_minus_theta_u;
    }
    else {
      /* Emitter is invisible. */
      return;
    }
  }

  max_importance = fabsf(cos_min_incidence_angle * energy * cos_min_outgoing_angle *
                         (in_volume_segment ? theta_d / min_distance : 1.0f / sqr(min_distance)));

  if (in_volume_segment) {
    min_importance = 0.0f;
    return;
  }

  /* Maximum outgoing angle `cos(theta + theta_u)` with `theta_o == 0.0f` if `theta + theta_u <
   * theta_e`, 0 otherwise. Match stock `tree.h` (`fast_cosf(theta_e)`) for the cutoff check. */
  const float cos_theta_plus_theta_u = cos_theta * cos_theta_u - sin_theta * sin_theta_u;
  if (bcone_theta_e < 0.0f || cos_theta < 0.0f || cos_theta_u < 0.0f ||
      cos_theta_plus_theta_u < bevel_light_tree_fast_cos_theta_e(bcone_theta_e))
  {
    min_importance = 0.0f;
  }
  else {
    min_importance = fabsf(cos_max_incidence_angle * energy * cos_theta_plus_theta_u /
                           sqr(max_distance));
  }
}

/* Exact AABB min/max distance bounds from shading point `P` to cluster `bbox`.
 * Clamps `min_distance >= max(0.5 * half_diag, 1e-4)` and `max_distance >= min_distance` so
 * `1 / sqr(min_distance)` can never explode to Inf/NaN when `P` is inside or adjacent to a
 * large cluster. Used symmetrically by both `light_tree_sample` and `light_tree_pdf` (0.00%
 * bias). */
ccl_device_inline void bevel_light_tree_aabb_distance_bounds(const KernelBoundingBox bbox,
                                                             const float3 P,
                                                             ccl_private float &max_distance,
                                                             ccl_private float &min_distance)
{
  const float3 clamped = make_float3(clamp(P.x, bbox.min.x, bbox.max.x),
                                     clamp(P.y, bbox.min.y, bbox.max.y),
                                     clamp(P.z, bbox.min.z, bbox.max.z));
  const float d_min_raw = len(P - clamped);

  const float3 farthest = make_float3(
      fabsf(P.x - bbox.min.x) > fabsf(P.x - bbox.max.x) ? bbox.min.x : bbox.max.x,
      fabsf(P.y - bbox.min.y) > fabsf(P.y - bbox.max.y) ? bbox.min.y : bbox.max.y,
      fabsf(P.z - bbox.min.z) > fabsf(P.z - bbox.max.z) ? bbox.min.z : bbox.max.z);
  const float d_max_raw = len(P - farthest);

  const float half_diag = 0.5f * len(bbox.max - bbox.min);
  const float d_min = fmaxf(d_min_raw, fmaxf(0.5f * half_diag, 1e-4f));
  const float d_max = fmaxf(d_max_raw, d_min);

  min_distance = d_min;
  max_distance = d_max;
}

CCL_NAMESPACE_END
