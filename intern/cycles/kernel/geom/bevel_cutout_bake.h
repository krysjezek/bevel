/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-2 -- Fast Cut-Out Shadows bake: texture-space conservative cut-out grids from
 * inclusive summed-area tables of exact-0 / exact-1 texels.
 *
 * Shared `ccl_device` math for the GPU bake kernels (`kernel/device/gpu/bevel_cutout_kernels.h`)
 * and the CPU device bake; host-testable. Uses only 32-bit integer and float arithmetic, `floorf`,
 * `min` / `max`: no `double`, atomics, recursion, 64-bit integers, function pointers, templates,
 * or `std::` (portable across CUDA, OptiX, HIP, Metal, oneAPI, and CPU).
 *
 * Grid layout: an image of size `w x h` is partitioned into `B x B` texel blocks (`B = 1 <<
 * block_shift`) of dimensions `bw = (w + B - 1) >> block_shift`, `bh = (h + B - 1) >>
 * block_shift`. Each block's padded footprint covers `[bx * B - pad, min((bx + 1) * B, w) - 1 +
 * pad]` along X (and analogously along Y), where `pad = filter_support + 1` accounts for both
 * interpolation filter support and +-1 texel floating-point rounding across block borders.
 * States are stored row-major (`by * bw + bx`), packed 16 per uint word (2 bits each). */

#pragma once

#include "util/math.h"
#include "util/types.h"
#include "util/types_image.h"

CCL_NAMESPACE_BEGIN

/* 2-bit conservative block states. */
#define BEVEL_CUTOUT_TRANSPARENT 0u
#define BEVEL_CUTOUT_OPAQUE 1u
#define BEVEL_CUTOUT_UNKNOWN 3u

/* Interpolation / extension ids matching `InterpolationType` / `ExtensionType`
 * (`util/types_image.h`). */
#define BEVEL_CUTOUT_INTERP_LINEAR 0
#define BEVEL_CUTOUT_INTERP_CLOSEST 1
#define BEVEL_CUTOUT_INTERP_CUBIC 2
#define BEVEL_CUTOUT_INTERP_SMART 3
#define BEVEL_CUTOUT_EXT_REPEAT 0
#define BEVEL_CUTOUT_EXT_EXTEND 1
#define BEVEL_CUTOUT_EXT_CLIP 2
#define BEVEL_CUTOUT_EXT_MIRROR 3

/* Largest |uv| * max(w, h) accepted: beyond 2^23 float32 UVs cannot resolve individual texels and
 * integer texel coordinates would risk overflow; such lookups stay UNKNOWN. */
#define BEVEL_CUTOUT_MAX_TEXEL_COORD 8388608.0f /* 2^23 */

/* Largest image accepted by the bake (w * h < 2^30): texel indices `y * w + x` fit in signed int
 * and summed counts across up to 4 overlapping SAT rectangles fit in uint. */
#define BEVEL_CUTOUT_MAX_TEXELS (1u << 30)

/* Tolerance for the verification OPAQUE check: filtered sums of exact 1.0 texels (bilinear or
 * bicubic weights) can round below 1.0 by a few ULPs, while staying well within stock's
 * CLOSURE_WEIGHT_CUTOFF (1e-5, `kernel/svm/types.h`), where stock drops the Transparent closure.
 * Checked via static_assert in `bevel_cutout_bake_image.h`. */
#define BEVEL_CUTOUT_OPAQUE_TOLERANCE 1e-6f

/* Whether an image of `data_type` has no alpha channel: Cycles' Image Texture node outputs
 * Alpha = 1 everywhere for 1-channel images, including outside CLIP bounds (`kernel/util/image.h`,
 * `kernel/device/gpu/image.h`). */
ccl_device_inline bool bevel_cutout_alpha_is_one(const uint data_type)
{
  return !(data_type == IMAGE_DATA_TYPE_FLOAT4 || data_type == IMAGE_DATA_TYPE_BYTE4 ||
           data_type == IMAGE_DATA_TYPE_HALF4 || data_type == IMAGE_DATA_TYPE_USHORT4);
}

/* Filter support radius in texels around a sample (Closest 0, Linear 1, Cubic / Smart 2). */
ccl_device_inline int bevel_cutout_filter_support(const int interpolation)
{
  return (interpolation == BEVEL_CUTOUT_INTERP_CLOSEST) ? 0 :
         (interpolation == BEVEL_CUTOUT_INTERP_LINEAR)  ? 1 :
                                                          2;
}

/* Conservative padding (in texels) around each block for the given interpolation mode: filter
 * support plus 1 texel for float rounding across block borders (Closest=1, Linear=2,
 * Cubic/Smart=3). */
ccl_device_inline int bevel_cutout_block_pad(const int interpolation)
{
  return bevel_cutout_filter_support(interpolation) + 1;
}

/* Grid dimension in blocks along one axis for image size `size` and block shift `block_shift`. */
ccl_device_inline int bevel_cutout_grid_dim(const int size, const int block_shift)
{
  return (size + (1 << block_shift) - 1) >> block_shift;
}

/* Number of packed uint words (16 2-bit states per word) for a `bw x bh` block grid. */
ccl_device_inline uint bevel_cutout_grid_words(const int bw, const int bh)
{
  return (uint(bw) * uint(bh) + 15u) / 16u;
}

/* Pack 2-bit `state` into lane `lane` (0..15) of a packed uint word. */
ccl_device_inline uint bevel_cutout_pack_state(const uint state, const uint lane)
{
  return (state & 3u) << (2u * (lane & 15u));
}

/* Unpack the 2-bit state of block `index` from a packed state array (16 per uint word). */
ccl_device_inline uint bevel_cutout_unpack_state(const ccl_global uint *words, const uint index)
{
  return (words[index >> 4] >> (2u * (index & 15u))) & 3u;
}

/* Inclusive summed-area table prefix sum along row `y` of a `w x h` uint array. */
ccl_device_inline void bevel_cutout_sat_row(ccl_global uint *sat, const int w, const int y)
{
  uint sum = 0;
  for (int x = 0; x < w; x++) {
    sum += sat[y * w + x];
    sat[y * w + x] = sum;
  }
}

/* Inclusive summed-area table prefix sum along column `x` of a `w x h` uint array. */
ccl_device_inline void bevel_cutout_sat_col(ccl_global uint *sat,
                                            const int w,
                                            const int h,
                                            const int x)
{
  uint sum = 0;
  for (int y = 0; y < h; y++) {
    sum += sat[y * w + x];
    sat[y * w + x] = sum;
  }
}

/* Sum over inclusive in-image rectangle `[x0..x1] x [y0..y1]` from inclusive SAT `sat`. */
ccl_device_inline uint bevel_cutout_sat_rect(const ccl_global uint *sat,
                                             const int w,
                                             const int x0,
                                             const int y0,
                                             const int x1,
                                             const int y1)
{
  const uint d = sat[y1 * w + x1];
  const uint b = (y0 > 0) ? sat[(y0 - 1) * w + x1] : 0u;
  const uint c = (x0 > 0) ? sat[y1 * w + (x0 - 1)] : 0u;
  const uint a = (x0 > 0 && y0 > 0) ? sat[(y0 - 1) * w + (x0 - 1)] : 0u;
  return d - b - c + a;
}

/* Map texel span `[lo, hi]` along one axis into up to 2 in-image spans `(span_lo[k]..span_hi[k])`;
 * returns the number of spans (0..2). REPEAT and MIRROR wrap (a span covering a full period covers
 * `[0, size - 1]`; MIRROR matches `wrap_mirror` in `kernel/util/image.h`), EXTEND clamps to one
 * span, and CLIP clips to 0 or 1 span and sets `*outside` when out-of-bounds texels participate.
 * Returned spans may overlap: callers count with multiplicity, which preserves "all zero" /
 * "all one" checks exactly. */
ccl_device_inline int bevel_cutout_wrap_span(const int lo,
                                             const int hi,
                                             const int size,
                                             const int extension,
                                             ccl_private int *span_lo,
                                             ccl_private int *span_hi,
                                             ccl_private bool *outside)
{
  *outside = false;
  if (extension == BEVEL_CUTOUT_EXT_CLIP) {
    *outside = (lo < 0 || hi >= size);
    const int l = max(lo, 0);
    const int h = min(hi, size - 1);
    if (l > h) {
      return 0;
    }
    span_lo[0] = l;
    span_hi[0] = h;
    return 1;
  }
  if (extension == BEVEL_CUTOUT_EXT_EXTEND) {
    span_lo[0] = min(max(lo, 0), size - 1);
    span_hi[0] = min(max(hi, 0), size - 1);
    return 1;
  }
  const int period = (extension == BEVEL_CUTOUT_EXT_MIRROR) ? 2 * size : size;
  if (hi - lo + 1 >= period) {
    span_lo[0] = 0;
    span_hi[0] = size - 1;
    return 1;
  }
  int a = lo % period;
  if (a < 0) {
    a += period;
  }
  const int b = a + (hi - lo);
  if (extension == BEVEL_CUTOUT_EXT_REPEAT) {
    if (b < size) {
      span_lo[0] = a;
      span_hi[0] = b;
      return 1;
    }
    span_lo[0] = a;
    span_hi[0] = size - 1;
    span_lo[1] = 0;
    span_hi[1] = b - size;
    return 2;
  }
  /* MIRROR, period 2 * size: cover the direct [0, size) and mirrored [size, 2 * size) halves. */
  int dlo = size;
  int dhi = -1;
  int mlo = size;
  int mhi = -1;
  int pos = a;
  while (pos <= b) {
    const int t = pos % period;
    const int seg_end = min(b, pos + (t < size ? size - 1 - t : period - 1 - t));
    const int len = seg_end - pos;
    if (t < size) {
      dlo = min(dlo, t);
      dhi = max(dhi, t + len);
    }
    else {
      mlo = min(mlo, 2 * size - 1 - (t + len));
      mhi = max(mhi, 2 * size - 1 - t);
    }
    pos = seg_end + 1;
  }
  int n = 0;
  if (dhi >= 0) {
    span_lo[n] = dlo;
    span_hi[n] = dhi;
    n++;
  }
  if (mhi >= 0) {
    span_lo[n] = mlo;
    span_hi[n] = mhi;
    n++;
  }
  return n;
}

/* Bake the conservative 2-bit state of block `(bx, by)` from the exact-0 and exact-1 SATs.
 * When `alpha_one` is true (1-channel image), every lookup inside and outside CLIP evaluates
 * alpha = 1, so `sat0` / `sat1` are not read and the block is uniform OPAQUE (TRANSPARENT when
 * `invert` is true). */
ccl_device_inline uint bevel_cutout_bake_block(const ccl_global uint *sat0,
                                               const ccl_global uint *sat1,
                                               const int w,
                                               const int h,
                                               const int interpolation,
                                               const int extension,
                                               const bool invert,
                                               const bool alpha_one,
                                               const int block_shift,
                                               const int bx,
                                               const int by)
{
  if (alpha_one) {
    return invert ? BEVEL_CUTOUT_TRANSPARENT : BEVEL_CUTOUT_OPAQUE;
  }
  if (w <= 0 || h <= 0 || sat0 == nullptr || sat1 == nullptr) {
    return BEVEL_CUTOUT_UNKNOWN;
  }
  const int b = 1 << block_shift;
  const int pad = bevel_cutout_block_pad(interpolation);
  const int x0 = bx * b - pad;
  const int x1 = min((bx + 1) * b, w) - 1 + pad;
  const int y0 = by * b - pad;
  const int y1 = min((by + 1) * b, h) - 1 + pad;
  int xl[2];
  int xh[2];
  int yl[2];
  int yh[2];
  bool xout = false;
  bool yout = false;
  const int nx = bevel_cutout_wrap_span(x0, x1, w, extension, xl, xh, &xout);
  const int ny = bevel_cutout_wrap_span(y0, y1, h, extension, yl, yh, &yout);
  uint total = 0;
  uint zeros = 0;
  uint ones = 0;
  for (int iy = 0; iy < ny; iy++) {
    for (int ix = 0; ix < nx; ix++) {
      total += uint(xh[ix] - xl[ix] + 1) * uint(yh[iy] - yl[iy] + 1);
      zeros += bevel_cutout_sat_rect(sat0, w, xl[ix], yl[iy], xh[ix], yh[iy]);
      ones += bevel_cutout_sat_rect(sat1, w, xl[ix], yl[iy], xh[ix], yh[iy]);
    }
  }
  const bool outside = xout || yout;
  /* For 4-channel images, CLIP outside texels have alpha = 0 (so they preserve all_zero and
   * disqualify all_one). */
  const bool all_zero = (zeros == total);
  const bool all_one = (ones == total) && total > 0 && !outside;
  uint state = all_zero ? BEVEL_CUTOUT_TRANSPARENT :
               all_one  ? BEVEL_CUTOUT_OPAQUE :
                          BEVEL_CUTOUT_UNKNOWN;
  if (invert && state != BEVEL_CUTOUT_UNKNOWN) {
    state = (state == BEVEL_CUTOUT_TRANSPARENT) ? BEVEL_CUTOUT_OPAQUE : BEVEL_CUTOUT_TRANSPARENT;
  }
  return state;
}

/* Bake one packed uint word covering up to 16 consecutive row-major blocks starting at
 * `word_index * 16`. Lanes past `bw * bh` are padded with `BEVEL_CUTOUT_UNKNOWN`. */
ccl_device_inline uint bevel_cutout_bake_grid_word(const ccl_global uint *sat0,
                                                   const ccl_global uint *sat1,
                                                   const int w,
                                                   const int h,
                                                   const int interpolation,
                                                   const int extension,
                                                   const bool invert,
                                                   const bool alpha_one,
                                                   const int block_shift,
                                                   const int bw,
                                                   const int bh,
                                                   const uint word_index)
{
  const uint count = uint(bw) * uint(bh);
  uint out = 0;
  for (uint k = 0; k < 16u; k++) {
    const uint idx = word_index * 16u + k;
    uint s = BEVEL_CUTOUT_UNKNOWN;
    if (idx < count) {
      const int bx = int(idx % uint(bw));
      const int by = int(idx / uint(bw));
      s = bevel_cutout_bake_block(
          sat0, sat1, w, h, interpolation, extension, invert, alpha_one, block_shift, bx, by);
    }
    out |= bevel_cutout_pack_state(s, k);
  }
  return out;
}

/* Deterministic sample UV inside block `(bx, by)` for device verification:
 * - sample_idx 0..3   : 4 corners inset by 1e-6 in local block coordinates
 * - sample_idx 4..7   : 4 edge midpoints inset by 1e-6
 * - sample_idx 8..23  : 4x4 stratified interior grid (hits every texel center when B = 4)
 * - sample_idx 24+    : integer-hashed interior points */
ccl_device_inline float2 bevel_cutout_verify_block_point(const int bx,
                                                         const int by,
                                                         const int w,
                                                         const int h,
                                                         const int block_shift,
                                                         const uint sample_idx)
{
  const int b = 1 << block_shift;
  const float u0 = float(bx * b) / float(w);
  const float u1 = float(min((bx + 1) * b, w)) / float(w);
  const float v0 = float(by * b) / float(h);
  const float v1 = float(min((by + 1) * b, h)) / float(h);
  const float eps = 1e-6f;
  float lu = 0.5f;
  float lv = 0.5f;
  if (sample_idx < 4u) {
    lu = ((sample_idx & 1u) != 0u) ? (1.0f - eps) : eps;
    lv = ((sample_idx & 2u) != 0u) ? (1.0f - eps) : eps;
  }
  else if (sample_idx < 8u) {
    const uint e = sample_idx - 4u;
    if (e < 2u) {
      lu = 0.5f;
      lv = (e == 0u) ? eps : (1.0f - eps);
    }
    else {
      lu = (e == 2u) ? eps : (1.0f - eps);
      lv = 0.5f;
    }
  }
  else if (sample_idx < 24u) {
    const uint g = sample_idx - 8u;
    lu = (float(g & 3u) + 0.5f) * 0.25f;
    lv = (float(g >> 2) + 0.5f) * 0.25f;
  }
  else {
    uint x = (uint(bx) * 0x9E3779B9u) ^ (uint(by) * 0x85EBCA6Bu) ^
             (sample_idx * 0x27D4EB2Fu + 0x165667B1u);
    x ^= x >> 16;
    x *= 0x7FEB352Du;
    x ^= x >> 15;
    x *= 0x846CA68Bu;
    x ^= x >> 16;
    const float r1 = (float(x & 0xFFFFu) + 0.5f) * (1.0f / 65536.0f);
    const float r2 = (float(x >> 16) + 0.5f) * (1.0f / 65536.0f);
    lu = eps + r1 * (1.0f - 2.0f * eps);
    lv = eps + r2 * (1.0f - 2.0f * eps);
  }
  return make_float2(u0 + lu * (u1 - u0), v0 + lv * (v1 - v0));
}

/* Whether shading-path alpha `alpha` is consistent with baked state `state` (`TRANSPARENT`: exact
 * zero end; `OPAQUE`: opaque end within `BEVEL_CUTOUT_OPAQUE_TOLERANCE`; `invert` swaps ends;
 * `UNKNOWN` is always consistent). */
ccl_device_inline bool bevel_cutout_alpha_consistent(const uint state,
                                                     const bool invert,
                                                     const float alpha)
{
  if (state == BEVEL_CUTOUT_UNKNOWN) {
    return true;
  }
  const bool want_zero = (state == BEVEL_CUTOUT_TRANSPARENT) != invert;
  return want_zero ? (alpha == 0.0f) : (alpha >= 1.0f - BEVEL_CUTOUT_OPAQUE_TOLERANCE);
}

CCL_NAMESPACE_END
