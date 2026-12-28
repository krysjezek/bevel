/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"

#include "kernel/light/common.h"
#if !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__)
/* BEVEL: BV-LIGHT-FAST begin */
#  include "kernel/light/bevel_light_fast.h"
/* BEVEL: BV-LIGHT-FAST end */
#endif

CCL_NAMESPACE_BEGIN

/* Simple CDF based sampling over all lights in the scene, without taking into
 * account shading position or normal. */

#if !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__)
/* BEVEL: BV-LIGHT-FAST begin */
ccl_device_forceinline int bevel_light_dist_upper_bound(KernelGlobals kg,
                                                        const float rand,
                                                        int first,
                                                        int len)
{
  while (len > 0) {
    const int half_len = len >> 1;
    const int middle = first + half_len;

    if (rand < kernel_data_fetch(light_distribution, middle).totarea) {
      len = half_len;
    }
    else {
      first = middle + 1;
      len = len - half_len - 1;
    }
  }
  return first;
}

bevel_light_fast_func int bevel_light_distribution_sample_guided(KernelGlobals kg,
                                                                 const float rand,
                                                                 const int n)
{
  /* Out-of-range and NaN parity with Stock `light_distribution_sample`. */
  if (rand < 0.0f) {
    return 0;
  }
  if (!(rand < 1.0f)) {
    return n - 1;
  }

  const KernelLightDistribution header = kernel_data_fetch(light_distribution, n + 1);
  int num_triangles = 0;
  int num_lights = 0;
  int guide_bins = 0;
  bool uniform_lights = false;
  if (!bevel_light_dist_guide_unpack_header(
          header, n, num_triangles, num_lights, guide_bins, uniform_lights))
  {
    const int first = bevel_light_dist_upper_bound(kg, rand, 0, n + 1);
    return clamp(first - 1, 0, n - 1);
  }

  /* Part 1: O(1) uniform analytic lights (`[num_triangles, n)`). */
  float cdf_max = 1.0f;
  if (uniform_lights && num_lights > 0) {
    const float tri_cdf_end =
        (num_triangles > 0) ? kernel_data_fetch(light_distribution, num_triangles).totarea : 0.0f;
    if (rand >= tri_cdf_end) {
      if (num_lights == 1) {
        return num_triangles;
      }
      int idx = bevel_light_dist_uniform_light_estimate(
          rand, tri_cdf_end, num_triangles, num_lights);
      /* Single-step boundary refinement guarantees 100% bit-exact parity with Stock. */
      if (idx > num_triangles && rand < kernel_data_fetch(light_distribution, idx).totarea) {
        idx--;
      }
      else if (idx + 1 < n && rand >= kernel_data_fetch(light_distribution, idx + 1).totarea) {
        idx++;
      }
      return idx;
    }
    cdf_max = tri_cdf_end;
  }

  /* Part 2: Chen-Asau (1974) monotone guide table narrowed binary search over `[0, guide_n]`. */
  const int guide_n = uniform_lights ? num_triangles : n;
  if (guide_bins <= 0 || guide_n <= 0 || !(cdf_max > 0.0f)) {
    const int first = bevel_light_dist_upper_bound(kg, rand, 0, n + 1);
    return clamp(first - 1, 0, n - 1);
  }

  const int bin = bevel_light_dist_guide_bin(rand, cdf_max, guide_bins);
  const int base_slot = n + 2;
  const int slot_lo_idx = base_slot + (bin >> 2);
  const int lane_lo = bin & 3;
  const KernelLightDistribution slot_lo = kernel_data_fetch(light_distribution, slot_lo_idx);
  const int lo = int(bevel_light_dist_guide_lane(slot_lo, lane_lo));
  const int hi_entry = (lane_lo < 3) ?
                           int(bevel_light_dist_guide_lane(slot_lo, lane_lo + 1)) :
                           int(bevel_light_dist_guide_lane(
                               kernel_data_fetch(light_distribution, slot_lo_idx + 1), 0));
  const int hi = (hi_entry + 1 < guide_n) ? (hi_entry + 1) : guide_n;

  /* Self-verifying guided binary search: proves `A[first - 1] <= rand < A[first]` with zero
   * extra boundary loads on the fast path, falling back only at 1-ULP bin edges. */
  int first = bevel_light_dist_upper_bound(kg, rand, lo, hi - lo + 1);
  if (first == lo) {
    first = bevel_light_dist_upper_bound(kg, rand, 0, lo);
  }
  else if (first > hi) {
    first = bevel_light_dist_upper_bound(kg, rand, hi + 1, guide_n - hi);
  }
  return clamp(first - 1, 0, n - 1);
}
/* BEVEL: BV-LIGHT-FAST end */
#endif

ccl_device int light_distribution_sample(KernelGlobals kg, const float rand)
{
#if !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__)
  /* BEVEL: BV-LIGHT-FAST begin */
  const int n = kernel_data.integrator.num_distribution;
  if (n > 16 &&
      kernel_data_fetch(light_distribution, n).visibility_flag == BEVEL_LIGHT_DIST_GUIDE_MAGIC)
  {
    return bevel_light_distribution_sample_guided(kg, rand, n);
  }
  /* BEVEL: BV-LIGHT-FAST end */
#endif
  /* This is basically std::upper_bound as used by PBRT, to find a point light or
   * triangle to emit from, proportional to area. a good improvement would be to
   * also sample proportional to power, though it's not so well defined with
   * arbitrary shaders. */
  int first = 0;
  int len = kernel_data.integrator.num_distribution + 1;

  do {
    const int half_len = len >> 1;
    const int middle = first + half_len;

    if (rand < kernel_data_fetch(light_distribution, middle).totarea) {
      len = half_len;
    }
    else {
      first = middle + 1;
      len = len - half_len - 1;
    }
  } while (len > 0);

  /* Clamping should not be needed but float rounding errors seem to
   * make this fail on rare occasions. */
  const int index = clamp(first - 1, 0, kernel_data.integrator.num_distribution - 1);

  return index;
}

ccl_device bool light_distribution_sample(KernelGlobals kg,
                                          const float rand,
                                          ccl_private LightSample *ls)
{
  /* Sample light index from distribution. */
  ls->emitter_id = light_distribution_sample(kg, rand);
  ls->pdf_selection = kernel_data.integrator.distribution_pdf_lights;
  return true;
}

ccl_device_inline float light_distribution_pdf_lamp(KernelGlobals kg)
{
  return kernel_data.integrator.distribution_pdf_lights;
}

CCL_NAMESPACE_END
