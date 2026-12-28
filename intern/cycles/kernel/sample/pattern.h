/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/globals.h"

#include "kernel/sample/sobol_burley.h"
#include "kernel/sample/tabulated_sobol.h"

#include "util/hash.h"

CCL_NAMESPACE_BEGIN

/* Pseudo random numbers, uncomment this for debugging correlations. Only run
 * this single threaded on a CPU for repeatable results. */
// #define __DEBUG_CORRELATION__

/*
 * The `path_rng_*()` functions below use a shuffled scrambled Sobol
 * sequence to generate their samples.  Sobol samplers have a property
 * that is worth being aware of when choosing how to use the sample
 * dimensions:
 *
 * 1. In general, earlier sets of dimensions are better stratified.  So
 *    prefer e.g. x,y over y,z over z,w for the things that are most
 *    important to sample well.
 * 2. As a rule of thumb, dimensions that are closer to each other are
 *    better stratified than dimensions that are far.  So prefer e.g.
 *    x,y over x,z.
 */

ccl_device_forceinline uint3 blue_noise_indexing(KernelGlobals kg,
                                                 uint pixel_index,
                                                 const uint sample)
{
  if (kernel_data.integrator.sampling_pattern == SAMPLING_PATTERN_SOBOL_BURLEY) {
    /* One sequence per pixel, using the length mask optimization. */
    return make_uint3(sample, pixel_index, kernel_data.integrator.sobol_index_mask);
  }
  if (kernel_data.integrator.sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_PURE) {
    /* For blue-noise samples, we use a single sequence (seed 0) with each pixel receiving
     * a section of it.
     * The total length is expected to get very large (effectively pixel count times sample count),
     * so we don't use the length mask optimization here. */
    pixel_index *= kernel_data.integrator.blue_noise_sequence_length;
    return make_uint3(sample + pixel_index, 0, 0xffffffff);
  }
  if (kernel_data.integrator.sampling_pattern == SAMPLING_PATTERN_BLUE_NOISE_FIRST) {
    /* The "first" pattern uses a 1SPP blue-noise sequence for the first sample, and a separate
     * N-1 SPP sequence for the remaining pixels. The purpose of this is to get blue-noise
     * properties during viewport navigation, which will generally use 1 SPP.
     * Unfortunately using just the first sample of a full blue-noise sequence doesn't give
     * its benefits, so we combine the two as a tradeoff between quality at 1 SPP and full SPP. */
    if (sample == 0) {
      return make_uint3(pixel_index, 0x0cd0519f, 0xffffffff);
    }
    pixel_index *= kernel_data.integrator.blue_noise_sequence_length;
    return make_uint3((sample - 1) + pixel_index, 0, 0xffffffff);
  }
  kernel_assert(false);
  return make_uint3(0, 0, 0);
}

ccl_device_forceinline float path_rng_1D(KernelGlobals kg,
                                         const uint rng_pixel,
                                         const uint sample,
                                         const int dimension)
{
#ifdef __DEBUG_CORRELATION__
  return (float)drand48();
#endif

  if (kernel_data.integrator.sampling_pattern == SAMPLING_PATTERN_TABULATED_SOBOL) {
    return tabulated_sobol_sample_1D(kg, sample, rng_pixel, dimension);
  }

  const uint3 index = blue_noise_indexing(kg, rng_pixel, sample);
  return sobol_burley_sample_1D(index.x, dimension, index.y, index.z);
}

ccl_device_forceinline float2 path_rng_2D(KernelGlobals kg,
                                          const uint rng_pixel,
                                          const int sample,
                                          const int dimension)
{
#ifdef __DEBUG_CORRELATION__
  return make_float2((float)drand48(), (float)drand48());
#endif

  if (kernel_data.integrator.sampling_pattern == SAMPLING_PATTERN_TABULATED_SOBOL) {
    return tabulated_sobol_sample_2D(kg, sample, rng_pixel, dimension);
  }

  const uint3 index = blue_noise_indexing(kg, rng_pixel, sample);
  return sobol_burley_sample_2D(index.x, dimension, index.y, index.z);
}

ccl_device_forceinline float3 path_rng_3D(KernelGlobals kg,
                                          const uint rng_pixel,
                                          const int sample,
                                          const int dimension)
{
#ifdef __DEBUG_CORRELATION__
  return make_float3((float)drand48(), (float)drand48(), (float)drand48());
#endif

  if (kernel_data.integrator.sampling_pattern == SAMPLING_PATTERN_TABULATED_SOBOL) {
    return tabulated_sobol_sample_3D(kg, sample, rng_pixel, dimension);
  }

  const uint3 index = blue_noise_indexing(kg, rng_pixel, sample);
  return sobol_burley_sample_3D(index.x, dimension, index.y, index.z);
}

ccl_device_forceinline float4 path_rng_4D(KernelGlobals kg,
                                          const uint rng_pixel,
                                          const int sample,
                                          const int dimension)
{
#ifdef __DEBUG_CORRELATION__
  return make_float4((float)drand48(), (float)drand48(), (float)drand48(), (float)drand48());
#endif

  if (kernel_data.integrator.sampling_pattern == SAMPLING_PATTERN_TABULATED_SOBOL) {
    return tabulated_sobol_sample_4D(kg, sample, rng_pixel, dimension);
  }

  const uint3 index = blue_noise_indexing(kg, rng_pixel, sample);
  return sobol_burley_sample_4D(index.x, dimension, index.y, index.z);
}

/* BEVEL: BV-VP-BLUENOISE begin */
#if !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__)
/* Exact, branchless 16-bit 2D Hilbert curve index (Lam & Shapiro / parallel-prefix scan).
 * Maps (x, y) in [0, 65535]^2 bijectively to d in [0, 2^32 - 1] with exact Manhattan distance 1
 * between every consecutive pair (d, d + 1), eliminating Morton Z-order directional jumps in
 * Owen-scrambled base-4 blue-noise sampling.
 *
 * Force-inlined on GPU Bevel variant and the dedicated Bevel CPU megakernel
 * (`__KERNEL_BEVEL_CPU_VARIANT__`), and marked `ccl_never_inline` on Stock CPU TUs so Stock
 * `kernel.cpp` / `kernel_avx2.cpp` stay unperturbed. */
#  if defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_CPU_VARIANT__)
ccl_device_forceinline uint32_t bevel_hilbert2d(uint32_t x, uint32_t y)
#  else
ccl_attr_maybe_unused static ccl_never_inline uint32_t bevel_hilbert2d(uint32_t x, uint32_t y)
#  endif
{
  x &= 0xFFFFu;
  y &= 0xFFFFu;

  uint32_t a = x ^ y;
  uint32_t b = 0xFFFFu ^ a;
  uint32_t c = 0xFFFFu ^ (x | y);
  uint32_t d = x & (y ^ 0xFFFFu);

  uint32_t A = a | (b >> 1);
  uint32_t B = (a >> 1) ^ a;
  uint32_t C = ((c >> 1) ^ (b & (d >> 1))) ^ c;
  uint32_t D = ((a & (c >> 1)) ^ (d >> 1)) ^ d;

  a = A;
  b = B;
  c = C;
  d = D;
  A = ((a & (a >> 2)) ^ (b & (b >> 2)));
  B = ((a & (b >> 2)) ^ (b & ((a ^ b) >> 2)));
  C ^= ((a & (c >> 2)) ^ (b & (d >> 2)));
  D ^= ((b & (c >> 2)) ^ ((a ^ b) & (d >> 2)));

  a = A;
  b = B;
  c = C;
  d = D;
  A = ((a & (a >> 4)) ^ (b & (b >> 4)));
  B = ((a & (b >> 4)) ^ (b & ((a ^ b) >> 4)));
  C ^= ((a & (c >> 4)) ^ (b & (d >> 4)));
  D ^= ((b & (c >> 4)) ^ ((a ^ b) & (d >> 4)));

  a = A;
  b = B;
  c = C;
  d = D;
  C ^= ((a & (c >> 8)) ^ (b & (d >> 8)));
  D ^= ((b & (c >> 8)) ^ ((a ^ b) & (d >> 8)));

  /* Undo transformation prefix scan. */
  a = C ^ (C >> 1);
  b = D ^ (D >> 1);

  /* Recover index bits and interleave i1 (odd bits) with i0 (even bits). */
  const uint32_t i0 = x ^ y;
  const uint32_t i1 = b | (0xFFFFu ^ (i0 | a));
  return (expand_bits(i1) << 1U) | expand_bits(i0);
}
#endif /* !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__) */
/* BEVEL: BV-VP-BLUENOISE end */

ccl_device_inline uint path_rng_pixel_init(KernelGlobals kg,
                                           const int /*sample*/,
                                           const int x,
                                           const int y)
{
  const uint pattern = kernel_data.integrator.sampling_pattern;
  if (pattern == SAMPLING_PATTERN_TABULATED_SOBOL || pattern == SAMPLING_PATTERN_SOBOL_BURLEY) {

    /* The white-noise samplers use a random per-pixel hash to generate independent sequences. */
    return hash_iqnt2d(x, y) ^ kernel_data.integrator.seed;
  }

  /* The blue-noise samplers use a single sequence for all pixels, but offset the index within
   * the sequence for each pixel. We use a hierarchically shuffled 2D morton curve to determine
   * each pixel's offset along the sequence.
   *
   * Based on:
   * https://psychopath.io/post/2022_07_24_owen_scrambling_based_dithered_blue_noise_sampling.
   *
   * TODO(lukas): Use a precomputed Hilbert curve to avoid directionality bias in the noise
   * distribution. We can just precompute a small-ish tile and repeat it in morton code order.
   */
  /* BEVEL: BV-VP-BLUENOISE begin */
#if (defined(__KERNEL_GPU__) && defined(__KERNEL_BEVEL_VARIANT__)) || \
    defined(__KERNEL_BEVEL_CPU_VARIANT__)
  if ((kernel_data.kernel_features & KERNEL_FEATURE_BEVEL_VARIANT_MASK) != 0ULL &&
      (kernel_data.integrator.pad1 & (1 << 1)) != 0)
  {
    return nested_uniform_scramble_base4(bevel_hilbert2d((uint32_t)x, (uint32_t)y),
                                         kernel_data.integrator.seed);
  }
#endif
  /* BEVEL: BV-VP-BLUENOISE end */
  return nested_uniform_scramble_base4(morton2d(x, y), kernel_data.integrator.seed);
}

/**
 * Splits samples into two different classes, A and B, which can be
 * compared for variance estimation.
 */
ccl_device_inline bool sample_is_class_A(const int pattern, const int sample)
{
#if 0
  if (!(pattern == SAMPLING_PATTERN_TABULATED_SOBOL || pattern == SAMPLING_PATTERN_SOBOL_BURLEY)) {
    /* Fallback: assign samples randomly.
     * This is guaranteed to work "okay" for any sampler, but isn't good.
     * (NOTE: the seed constant is just a random number to guard against
     * possible interactions with other uses of the hash. There's nothing
     * special about it.)
     */
    return hash_hp_seeded_uint(sample, 0xa771f873) & 1;
  }
#else
  (void)pattern;
#endif

  /* This follows the approach from section 10.2.1 of "Progressive
   * Multi-Jittered Sample Sequences" by Christensen et al., but
   * implemented with efficient bit-fiddling.
   *
   * This approach also turns out to work equally well with Owen
   * scrambled and shuffled Sobol (see https://developer.blender.org/D15746#429471).
   */
  return popcount(uint(sample) & 0xaaaaaaaa) & 1;
}
CCL_NAMESPACE_END
