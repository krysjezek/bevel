/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "scene/bevel_mip_pyramid.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

#include "util/color.h"
#include "util/half.h"
#include "util/image.h"
#include "util/math_base.h"
#include "util/tbb.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr float kBevelHalfMax = 65504.0f;

struct SrgbToLinearLut {
  float table[256];

  SrgbToLinearLut()
  {
    for (int i = 0; i < 256; i++) {
      table[i] = color_srgb_to_linear(float(i) * (1.0f / 255.0f));
    }
  }
};

struct LinearToSrgbLut {
  uint8_t table[65536];

  LinearToSrgbLut()
  {
    for (int i = 0; i < 65536; i++) {
      const float lin = float(i) * (1.0f / 65535.0f);
      table[i] = util_image_cast_from_float<uint8_t>(color_linear_to_srgb(lin));
    }
  }
};

const float *get_srgb_u8_to_linear_lut()
{
  static const SrgbToLinearLut lut;
  return lut.table;
}

const uint8_t *get_linear_to_srgb_u8_lut()
{
  static const LinearToSrgbLut lut;
  return lut.table;
}

inline uint8_t encode_linear_to_srgb_u8(const float v, const uint8_t *lut)
{
  if (!(v > 0.0f)) {
    return 0;
  }
  if (v >= 1.0f) {
    return 255;
  }
  const int idx = int(v * 65535.0f + 0.5f);
  return lut[idx];
}

inline bool data_type_info(const ImageDataType data_type, int &r_channels, size_t &r_pixel_bytes)
{
  switch (data_type) {
    case IMAGE_DATA_TYPE_BYTE:
      r_channels = 1;
      r_pixel_bytes = sizeof(uint8_t);
      return true;
    case IMAGE_DATA_TYPE_BYTE4:
      r_channels = 4;
      r_pixel_bytes = sizeof(uint8_t) * 4;
      return true;
    case IMAGE_DATA_TYPE_HALF:
      r_channels = 1;
      r_pixel_bytes = sizeof(half);
      return true;
    case IMAGE_DATA_TYPE_HALF4:
      r_channels = 4;
      r_pixel_bytes = sizeof(half) * 4;
      return true;
    case IMAGE_DATA_TYPE_FLOAT:
      r_channels = 1;
      r_pixel_bytes = sizeof(float);
      return true;
    case IMAGE_DATA_TYPE_FLOAT4:
      r_channels = 4;
      r_pixel_bytes = sizeof(float) * 4;
      return true;
    default:
      return false;
  }
}

/* Exact 1D polyphase box filter taps for `src_n -> dst_n` where `dst_n = max(1, src_n / 2)`.
 * - `src_n == 1`: 1 tap (weight 1.0).
 * - `src_n == 2 * dst_n` (even): 2 taps at `[2*i, 2*i + 1]` with weights `[0.5, 0.5]`.
 * - `src_n == 2 * dst_n + 1` (odd >= 3): 3 taps at `[2*i, 2*i + 1, 2*i + 2]` with exact
 *   area-coverage weights `[(dst_n - i)/src_n, dst_n/src_n, (i + 1)/src_n]`.
 * Every source pixel receives equal total weight `dst_n / src_n`, preserving total energy. */
struct AxisTaps {
  int base;
  int count;
  float w[3];
};

inline AxisTaps compute_axis_taps(const int i, const int src_n, const int dst_n)
{
  if (src_n == 1) {
    return {0, 1, {1.0f, 0.0f, 0.0f}};
  }
  if (src_n == 2 * dst_n) {
    return {2 * i, 2, {0.5f, 0.5f, 0.0f}};
  }
  const float inv_src = 1.0f / float(src_n);
  return {2 * i, 3, {float(dst_n - i) * inv_src, float(dst_n) * inv_src, float(i + 1) * inv_src}};
}

template<typename Func>
inline void parallel_for_rows(const int num_rows, const int row_width, const Func &func)
{
  const int64_t total_pixels = int64_t(num_rows) * int64_t(row_width);
  if (total_pixels >= 16384 && num_rows >= 4) {
    const int grain = std::max(1, 16384 / std::max(1, row_width));
    parallel_for(blocked_range<int>(0, num_rows, grain), [&](const blocked_range<int> &r) {
      for (int y = r.begin(); y < r.end(); y++) {
        func(y);
      }
    });
  }
  else {
    for (int y = 0; y < num_rows; y++) {
      func(y);
    }
  }
}

template<int C>
inline void decode_srgb_u8_pixel(const uint8_t *px,
                                 const float *srgb_to_lin,
                                 const bool unassociate_alpha,
                                 float out[C])
{
  if constexpr (C == 1) {
    out[0] = srgb_to_lin[px[0]];
  }
  else {
    const uint8_t a_u8 = px[3];
    const float a = float(a_u8) * (1.0f / 255.0f);
    if (unassociate_alpha && a_u8 > 0 && a_u8 < 255) {
      const float inv_a = 1.0f / a;
      out[0] = color_srgb_to_linear(float(px[0]) * (1.0f / 255.0f) * inv_a) * a;
      out[1] = color_srgb_to_linear(float(px[1]) * (1.0f / 255.0f) * inv_a) * a;
      out[2] = color_srgb_to_linear(float(px[2]) * (1.0f / 255.0f) * inv_a) * a;
    }
    else {
      out[0] = srgb_to_lin[px[0]];
      out[1] = srgb_to_lin[px[1]];
      out[2] = srgb_to_lin[px[2]];
    }
    out[3] = a;
  }
}

template<int C>
void downsample_byte_linear(const uint8_t *src,
                            const int src_w,
                            const int src_h,
                            uint8_t *dst,
                            const int dst_w,
                            const int dst_h)
{
  const size_t src_row_elems = size_t(src_w) * C;
  const size_t dst_row_elems = size_t(dst_w) * C;

  if (src_w == 2 * dst_w && src_h == 2 * dst_h) {
    /* Fast exact integer 2x2 box filter for even dimensions. */
    parallel_for_rows(dst_h, dst_w, [&](const int y) {
      const uint8_t *row0 = src + size_t(2 * y) * src_row_elems;
      const uint8_t *row1 = row0 + src_row_elems;
      uint8_t *out = dst + size_t(y) * dst_row_elems;
      for (int x = 0; x < dst_w; x++) {
        const uint8_t *p00 = row0 + size_t(2 * x) * C;
        const uint8_t *p01 = p00 + C;
        const uint8_t *p10 = row1 + size_t(2 * x) * C;
        const uint8_t *p11 = p10 + C;
        uint8_t *d = out + size_t(x) * C;
        for (int c = 0; c < C; c++) {
          d[c] = uint8_t(
              (uint32_t(p00[c]) + uint32_t(p01[c]) + uint32_t(p10[c]) + uint32_t(p11[c]) + 2u) >>
              2);
        }
      }
    });
  }
  else {
    /* Area-weighted polyphase box filter for odd or 1-texel dimensions. */
    parallel_for_rows(dst_h, dst_w, [&](const int y) {
      const AxisTaps ty = compute_axis_taps(y, src_h, dst_h);
      uint8_t *out = dst + size_t(y) * dst_row_elems;
      for (int x = 0; x < dst_w; x++) {
        const AxisTaps tx = compute_axis_taps(x, src_w, dst_w);
        float sum[C] = {};
        for (int ky = 0; ky < ty.count; ky++) {
          const uint8_t *src_row = src + size_t(ty.base + ky) * src_row_elems;
          const float wy = ty.w[ky];
          for (int kx = 0; kx < tx.count; kx++) {
            const float w = wy * tx.w[kx];
            const uint8_t *p = src_row + size_t(tx.base + kx) * C;
            for (int c = 0; c < C; c++) {
              sum[c] += w * float(p[c]);
            }
          }
        }
        uint8_t *d = out + size_t(x) * C;
        for (int c = 0; c < C; c++) {
          d[c] = uint8_t(clamp(int(sum[c] + 0.5f), 0, 255));
        }
      }
    });
  }
}

template<int C>
void downsample_srgb_mip0_to_float(const uint8_t *src_u8,
                                   const int src_w,
                                   const int src_h,
                                   float *dst_f,
                                   const int dst_w,
                                   const int dst_h,
                                   const bool unassociate_alpha)
{
  const float *srgb_to_lin = get_srgb_u8_to_linear_lut();
  const size_t src_row_elems = size_t(src_w) * C;
  const size_t dst_row_elems = size_t(dst_w) * C;

  if (src_w == 2 * dst_w && src_h == 2 * dst_h) {
    parallel_for_rows(dst_h, dst_w, [&](const int y) {
      const uint8_t *row0 = src_u8 + size_t(2 * y) * src_row_elems;
      const uint8_t *row1 = row0 + src_row_elems;
      float *out = dst_f + size_t(y) * dst_row_elems;
      for (int x = 0; x < dst_w; x++) {
        float p00[C], p01[C], p10[C], p11[C];
        decode_srgb_u8_pixel<C>(row0 + size_t(2 * x) * C, srgb_to_lin, unassociate_alpha, p00);
        decode_srgb_u8_pixel<C>(row0 + size_t(2 * x + 1) * C, srgb_to_lin, unassociate_alpha, p01);
        decode_srgb_u8_pixel<C>(row1 + size_t(2 * x) * C, srgb_to_lin, unassociate_alpha, p10);
        decode_srgb_u8_pixel<C>(row1 + size_t(2 * x + 1) * C, srgb_to_lin, unassociate_alpha, p11);
        float *d = out + size_t(x) * C;
        for (int c = 0; c < C; c++) {
          d[c] = 0.25f * (p00[c] + p01[c] + p10[c] + p11[c]);
        }
      }
    });
  }
  else {
    parallel_for_rows(dst_h, dst_w, [&](const int y) {
      const AxisTaps ty = compute_axis_taps(y, src_h, dst_h);
      float *out = dst_f + size_t(y) * dst_row_elems;
      for (int x = 0; x < dst_w; x++) {
        const AxisTaps tx = compute_axis_taps(x, src_w, dst_w);
        float sum[C] = {};
        for (int ky = 0; ky < ty.count; ky++) {
          const uint8_t *src_row = src_u8 + size_t(ty.base + ky) * src_row_elems;
          const float wy = ty.w[ky];
          for (int kx = 0; kx < tx.count; kx++) {
            const float w = wy * tx.w[kx];
            float p[C];
            decode_srgb_u8_pixel<C>(
                src_row + size_t(tx.base + kx) * C, srgb_to_lin, unassociate_alpha, p);
            for (int c = 0; c < C; c++) {
              sum[c] += w * p[c];
            }
          }
        }
        float *d = out + size_t(x) * C;
        for (int c = 0; c < C; c++) {
          d[c] = sum[c];
        }
      }
    });
  }
}

template<int C>
void downsample_half_mip0_to_float(const half *src_h,
                                   const int src_w,
                                   const int src_h_dim,
                                   float *dst_f,
                                   const int dst_w,
                                   const int dst_h)
{
  const size_t src_row_elems = size_t(src_w) * C;
  const size_t dst_row_elems = size_t(dst_w) * C;

  if (src_w == 2 * dst_w && src_h_dim == 2 * dst_h) {
    parallel_for_rows(dst_h, dst_w, [&](const int y) {
      const half *row0 = src_h + size_t(2 * y) * src_row_elems;
      const half *row1 = row0 + src_row_elems;
      float *out = dst_f + size_t(y) * dst_row_elems;
      for (int x = 0; x < dst_w; x++) {
        const half *p00 = row0 + size_t(2 * x) * C;
        const half *p01 = p00 + C;
        const half *p10 = row1 + size_t(2 * x) * C;
        const half *p11 = p10 + C;
        float *d = out + size_t(x) * C;
        for (int c = 0; c < C; c++) {
          d[c] = 0.25f * (half_to_float_image(p00[c]) + half_to_float_image(p01[c]) +
                          half_to_float_image(p10[c]) + half_to_float_image(p11[c]));
        }
      }
    });
  }
  else {
    parallel_for_rows(dst_h, dst_w, [&](const int y) {
      const AxisTaps ty = compute_axis_taps(y, src_h_dim, dst_h);
      float *out = dst_f + size_t(y) * dst_row_elems;
      for (int x = 0; x < dst_w; x++) {
        const AxisTaps tx = compute_axis_taps(x, src_w, dst_w);
        float sum[C] = {};
        for (int ky = 0; ky < ty.count; ky++) {
          const half *src_row = src_h + size_t(ty.base + ky) * src_row_elems;
          const float wy = ty.w[ky];
          for (int kx = 0; kx < tx.count; kx++) {
            const float w = wy * tx.w[kx];
            const half *p = src_row + size_t(tx.base + kx) * C;
            for (int c = 0; c < C; c++) {
              sum[c] += w * half_to_float_image(p[c]);
            }
          }
        }
        float *d = out + size_t(x) * C;
        for (int c = 0; c < C; c++) {
          d[c] = sum[c];
        }
      }
    });
  }
}

template<int C>
void downsample_float(const float *src,
                      const int src_w,
                      const int src_h,
                      float *dst,
                      const int dst_w,
                      const int dst_h)
{
  const size_t src_row_elems = size_t(src_w) * C;
  const size_t dst_row_elems = size_t(dst_w) * C;

  if (src_w == 2 * dst_w && src_h == 2 * dst_h) {
    parallel_for_rows(dst_h, dst_w, [&](const int y) {
      const float *row0 = src + size_t(2 * y) * src_row_elems;
      const float *row1 = row0 + src_row_elems;
      float *out = dst + size_t(y) * dst_row_elems;
      for (int x = 0; x < dst_w; x++) {
        const float *p00 = row0 + size_t(2 * x) * C;
        const float *p01 = p00 + C;
        const float *p10 = row1 + size_t(2 * x) * C;
        const float *p11 = p10 + C;
        float *d = out + size_t(x) * C;
        for (int c = 0; c < C; c++) {
          d[c] = 0.25f * (p00[c] + p01[c] + p10[c] + p11[c]);
        }
      }
    });
  }
  else {
    parallel_for_rows(dst_h, dst_w, [&](const int y) {
      const AxisTaps ty = compute_axis_taps(y, src_h, dst_h);
      float *out = dst + size_t(y) * dst_row_elems;
      for (int x = 0; x < dst_w; x++) {
        const AxisTaps tx = compute_axis_taps(x, src_w, dst_w);
        float sum[C] = {};
        for (int ky = 0; ky < ty.count; ky++) {
          const float *src_row = src + size_t(ty.base + ky) * src_row_elems;
          const float wy = ty.w[ky];
          for (int kx = 0; kx < tx.count; kx++) {
            const float w = wy * tx.w[kx];
            const float *p = src_row + size_t(tx.base + kx) * C;
            for (int c = 0; c < C; c++) {
              sum[c] += w * p[c];
            }
          }
        }
        float *d = out + size_t(x) * C;
        for (int c = 0; c < C; c++) {
          d[c] = sum[c];
        }
      }
    });
  }
}

template<int C>
void encode_float_to_srgb_u8(const float *src_f,
                             const int w,
                             const int h,
                             const bool unassociate_alpha,
                             uint8_t *dst_u8)
{
  const uint8_t *lin_to_srgb = get_linear_to_srgb_u8_lut();
  const size_t row_elems = size_t(w) * C;

  parallel_for_rows(h, w, [&](const int y) {
    const float *in_row = src_f + size_t(y) * row_elems;
    uint8_t *out_row = dst_u8 + size_t(y) * row_elems;
    for (int x = 0; x < w; x++) {
      const float *lin = in_row + size_t(x) * C;
      uint8_t *out = out_row + size_t(x) * C;
      if constexpr (C == 1) {
        out[0] = encode_linear_to_srgb_u8(lin[0], lin_to_srgb);
      }
      else {
        const float a = lin[3];
        if (unassociate_alpha && a > 0.0f && a < 1.0f) {
          const float inv_a = 1.0f / a;
          out[0] = util_image_cast_from_float<uint8_t>(color_linear_to_srgb(lin[0] * inv_a) * a);
          out[1] = util_image_cast_from_float<uint8_t>(color_linear_to_srgb(lin[1] * inv_a) * a);
          out[2] = util_image_cast_from_float<uint8_t>(color_linear_to_srgb(lin[2] * inv_a) * a);
          out[3] = util_image_cast_from_float<uint8_t>(a);
        }
        else {
          out[0] = encode_linear_to_srgb_u8(lin[0], lin_to_srgb);
          out[1] = encode_linear_to_srgb_u8(lin[1], lin_to_srgb);
          out[2] = encode_linear_to_srgb_u8(lin[2], lin_to_srgb);
          out[3] = util_image_cast_from_float<uint8_t>(a);
        }
      }
    }
  });
}

template<int C>
void encode_float_to_half(const float *src_f, const int w, const int h, half *dst_h)
{
  const size_t row_elems = size_t(w) * C;
  parallel_for_rows(h, w, [&](const int y) {
    const float *in_row = src_f + size_t(y) * row_elems;
    half *out_row = dst_h + size_t(y) * row_elems;
    for (size_t i = 0; i < row_elems; i++) {
      out_row[i] = float_to_half_image(clamp(in_row[i], -kBevelHalfMax, kBevelHalfMax));
    }
  });
}

inline float sanitize_finite(const float v)
{
  return std::isfinite(v) ? v : 0.0f;
}

template<int C> float4 average_float_buffer(const float *pixels, const size_t num_pixels)
{
  double sum[C] = {};
  for (size_t i = 0; i < num_pixels; i++) {
    const float *p = pixels + i * C;
    for (int c = 0; c < C; c++) {
      sum[c] += double(p[c]);
    }
  }
  const double inv = (num_pixels > 0) ? (1.0 / double(num_pixels)) : 0.0;
  if constexpr (C == 1) {
    const float v = sanitize_finite(float(sum[0] * inv));
    return make_float4(v, v, v, 1.0f);
  }
  else {
    return make_float4(sanitize_finite(float(sum[0] * inv)),
                       sanitize_finite(float(sum[1] * inv)),
                       sanitize_finite(float(sum[2] * inv)),
                       sanitize_finite(float(sum[3] * inv)));
  }
}

template<int C>
float4 average_u8_buffer(const uint8_t *pixels,
                         const size_t num_pixels,
                         const bool is_srgb,
                         const bool unassociate_alpha)
{
  double sum[C] = {};
  if (is_srgb) {
    const float *srgb_to_lin = get_srgb_u8_to_linear_lut();
    for (size_t i = 0; i < num_pixels; i++) {
      float p[C];
      decode_srgb_u8_pixel<C>(pixels + i * C, srgb_to_lin, unassociate_alpha, p);
      for (int c = 0; c < C; c++) {
        sum[c] += double(p[c]);
      }
    }
    const double inv = (num_pixels > 0) ? (1.0 / double(num_pixels)) : 0.0;
    if constexpr (C == 1) {
      const float v = sanitize_finite(float(sum[0] * inv));
      return make_float4(v, v, v, 1.0f);
    }
    else {
      return make_float4(sanitize_finite(float(sum[0] * inv)),
                         sanitize_finite(float(sum[1] * inv)),
                         sanitize_finite(float(sum[2] * inv)),
                         sanitize_finite(float(sum[3] * inv)));
    }
  }
  else {
    for (size_t i = 0; i < num_pixels; i++) {
      const uint8_t *p = pixels + i * C;
      for (int c = 0; c < C; c++) {
        sum[c] += double(p[c]);
      }
    }
    const double inv = (num_pixels > 0) ? (1.0 / (255.0 * double(num_pixels))) : 0.0;
    if constexpr (C == 1) {
      const float v = sanitize_finite(float(sum[0] * inv));
      return make_float4(v, v, v, 1.0f);
    }
    else {
      return make_float4(sanitize_finite(float(sum[0] * inv)),
                         sanitize_finite(float(sum[1] * inv)),
                         sanitize_finite(float(sum[2] * inv)),
                         sanitize_finite(float(sum[3] * inv)));
    }
  }
}

template<int C> float4 average_half_buffer(const half *pixels, const size_t num_pixels)
{
  double sum[C] = {};
  for (size_t i = 0; i < num_pixels; i++) {
    const half *p = pixels + i * C;
    for (int c = 0; c < C; c++) {
      sum[c] += double(half_to_float_image(p[c]));
    }
  }
  const double inv = (num_pixels > 0) ? (1.0 / double(num_pixels)) : 0.0;
  if constexpr (C == 1) {
    const float v = sanitize_finite(float(sum[0] * inv));
    return make_float4(v, v, v, 1.0f);
  }
  else {
    return make_float4(sanitize_finite(float(sum[0] * inv)),
                       sanitize_finite(float(sum[1] * inv)),
                       sanitize_finite(float(sum[2] * inv)),
                       sanitize_finite(float(sum[3] * inv)));
  }
}

/* Resolve an out-of-bounds 1D texel coordinate according to Cycles ExtensionType.
 * Returns -1 for EXTENSION_CLIP when out of bounds (caller fills zeros). */
inline int wrap_coord(const int c, const int size, const ExtensionType extension)
{
  if (c >= 0 && c < size) {
    return c;
  }
  switch (extension) {
    case EXTENSION_REPEAT: {
      const int m = c % size;
      return (m < 0) ? (m + size) : m;
    }
    case EXTENSION_EXTEND:
      return (c < 0) ? 0 : (size - 1);
    case EXTENSION_MIRROR: {
      const int period = size * 2;
      int m = c % period;
      if (m < 0) {
        m += period;
      }
      return (m < size) ? m : (period - 1 - m);
    }
    case EXTENSION_CLIP:
    default:
      return -1;
  }
}

template<int C>
float4 build_byte_linear_levels(vector<BevelMipPyramid::MipLevel> &levels,
                                const int min_miplevel)
{
  const int num_levels = int(levels.size());
  for (int lvl = 1; lvl < num_levels; lvl++) {
    levels[lvl].pixels.resize(size_t(levels[lvl].width) * size_t(levels[lvl].height) * C);
    downsample_byte_linear<C>(levels[lvl - 1].pixels.data(),
                              levels[lvl - 1].width,
                              levels[lvl - 1].height,
                              levels[lvl].pixels.data(),
                              levels[lvl].width,
                              levels[lvl].height);
    if (lvl - 1 < min_miplevel) {
      levels[lvl - 1].pixels.free_memory();
    }
  }
  const BevelMipPyramid::MipLevel &coarsest = levels.back();
  return average_u8_buffer<C>(
      coarsest.pixels.data(), size_t(coarsest.width) * size_t(coarsest.height), false, false);
}

template<int C>
float4 build_byte_srgb_levels(vector<BevelMipPyramid::MipLevel> &levels,
                              const bool unassociate_alpha,
                              const int min_miplevel)
{
  const int num_levels = int(levels.size());
  if (num_levels == 1) {
    const BevelMipPyramid::MipLevel &coarsest = levels[0];
    return average_u8_buffer<C>(coarsest.pixels.data(),
                                size_t(coarsest.width) * size_t(coarsest.height),
                                true,
                                unassociate_alpha);
  }

  /* Decode mip 0 on-the-fly directly into mip 1 linear float buffer (saves 75% peak RAM),
   * then keep the linear float chain across all subsequent mips to avoid double-quantization. */
  vector<float> lin_prev(size_t(levels[1].width) * size_t(levels[1].height) * C);
  vector<float> lin_curr;

  downsample_srgb_mip0_to_float<C>(levels[0].pixels.data(),
                                   levels[0].width,
                                   levels[0].height,
                                   lin_prev.data(),
                                   levels[1].width,
                                   levels[1].height,
                                   unassociate_alpha);
  if (0 < min_miplevel) {
    levels[0].pixels.free_memory();
  }
  if (1 >= min_miplevel) {
    levels[1].pixels.resize(size_t(levels[1].width) * size_t(levels[1].height) * C);
    encode_float_to_srgb_u8<C>(lin_prev.data(),
                               levels[1].width,
                               levels[1].height,
                               unassociate_alpha,
                               levels[1].pixels.data());
  }

  for (int lvl = 2; lvl < num_levels; lvl++) {
    lin_curr.resize(size_t(levels[lvl].width) * size_t(levels[lvl].height) * C);
    downsample_float<C>(lin_prev.data(),
                        levels[lvl - 1].width,
                        levels[lvl - 1].height,
                        lin_curr.data(),
                        levels[lvl].width,
                        levels[lvl].height);
    if (lvl >= min_miplevel) {
      levels[lvl].pixels.resize(size_t(levels[lvl].width) * size_t(levels[lvl].height) * C);
      encode_float_to_srgb_u8<C>(lin_curr.data(),
                                 levels[lvl].width,
                                 levels[lvl].height,
                                 unassociate_alpha,
                                 levels[lvl].pixels.data());
    }
    lin_prev.swap(lin_curr);
    if (lvl == 2) {
      /* Release the large mip-1 float allocation immediately rather than retaining its capacity. */
      lin_curr.free_memory();
    }
  }

  const BevelMipPyramid::MipLevel &coarsest = levels.back();
  return average_float_buffer<C>(lin_prev.data(),
                                 size_t(coarsest.width) * size_t(coarsest.height));
}

template<int C>
float4 build_half_levels(vector<BevelMipPyramid::MipLevel> &levels, const int min_miplevel)
{
  const int num_levels = int(levels.size());
  if (num_levels == 1) {
    const BevelMipPyramid::MipLevel &coarsest = levels[0];
    return average_half_buffer<C>(reinterpret_cast<const half *>(coarsest.pixels.data()),
                                  size_t(coarsest.width) * size_t(coarsest.height));
  }

  vector<float> lin_prev(size_t(levels[1].width) * size_t(levels[1].height) * C);
  vector<float> lin_curr;

  downsample_half_mip0_to_float<C>(reinterpret_cast<const half *>(levels[0].pixels.data()),
                                   levels[0].width,
                                   levels[0].height,
                                   lin_prev.data(),
                                   levels[1].width,
                                   levels[1].height);
  if (0 < min_miplevel) {
    levels[0].pixels.free_memory();
  }
  if (1 >= min_miplevel) {
    levels[1].pixels.resize(size_t(levels[1].width) * size_t(levels[1].height) * C * sizeof(half));
    encode_float_to_half<C>(lin_prev.data(),
                            levels[1].width,
                            levels[1].height,
                            reinterpret_cast<half *>(levels[1].pixels.data()));
  }

  for (int lvl = 2; lvl < num_levels; lvl++) {
    lin_curr.resize(size_t(levels[lvl].width) * size_t(levels[lvl].height) * C);
    downsample_float<C>(lin_prev.data(),
                        levels[lvl - 1].width,
                        levels[lvl - 1].height,
                        lin_curr.data(),
                        levels[lvl].width,
                        levels[lvl].height);
    if (lvl >= min_miplevel) {
      levels[lvl].pixels.resize(
          size_t(levels[lvl].width) * size_t(levels[lvl].height) * C * sizeof(half));
      encode_float_to_half<C>(lin_curr.data(),
                              levels[lvl].width,
                              levels[lvl].height,
                              reinterpret_cast<half *>(levels[lvl].pixels.data()));
    }
    lin_prev.swap(lin_curr);
    if (lvl == 2) {
      lin_curr.free_memory();
    }
  }

  const BevelMipPyramid::MipLevel &coarsest = levels.back();
  return average_float_buffer<C>(lin_prev.data(),
                                 size_t(coarsest.width) * size_t(coarsest.height));
}

template<int C>
float4 build_float_levels(vector<BevelMipPyramid::MipLevel> &levels, const int min_miplevel)
{
  const int num_levels = int(levels.size());
  for (int lvl = 1; lvl < num_levels; lvl++) {
    levels[lvl].pixels.resize(
        size_t(levels[lvl].width) * size_t(levels[lvl].height) * C * sizeof(float));
    downsample_float<C>(reinterpret_cast<const float *>(levels[lvl - 1].pixels.data()),
                        levels[lvl - 1].width,
                        levels[lvl - 1].height,
                        reinterpret_cast<float *>(levels[lvl].pixels.data()),
                        levels[lvl].width,
                        levels[lvl].height);
    if (lvl - 1 < min_miplevel) {
      levels[lvl - 1].pixels.free_memory();
    }
  }
  const BevelMipPyramid::MipLevel &coarsest = levels.back();
  return average_float_buffer<C>(reinterpret_cast<const float *>(coarsest.pixels.data()),
                                 size_t(coarsest.width) * size_t(coarsest.height));
}

}  // namespace

void BevelMipPyramid::clear()
{
  for (MipLevel &lvl : levels_) {
    lvl.pixels.free_memory();
  }
  levels_.free_memory();
  data_type_ = IMAGE_DATA_NUM_TYPES;
  pixel_bytes_ = 0;
  tile_size_ = 0;
  min_miplevel_ = 0;
  average_color_ = zero_float4();
  memory_bytes_ = 0;
}

bool BevelMipPyramid::build_from_top_down_mip0(const int width,
                                               const int height,
                                               const ImageDataType data_type,
                                               const size_t px_bytes,
                                               const bool is_srgb,
                                               const bool unassociate_alpha,
                                               const int tile_size,
                                               const int min_miplevel)
{
  /* Compute mip level dimensions matching ImageCache::load_image_tiled():
   * stop at the first level where mip_w <= tile_size && mip_h <= tile_size. */
  vector<std::pair<int, int>> dims;
  int mw = width;
  int mh = height;
  for (;;) {
    dims.emplace_back(mw, mh);
    if (mw <= tile_size && mh <= tile_size) {
      break;
    }
    mw = std::max(1, mw >> 1);
    mh = std::max(1, mh >> 1);
  }

  const int num_levels = int(dims.size());
  const int clamped_min_level = clamp(min_miplevel, 0, num_levels - 1);

  /* Preserve already-populated `levels_[0].pixels` while resizing `levels_` to `num_levels`. */
  vector<uint8_t> mip0_pixels = std::move(levels_[0].pixels);
  levels_.resize(num_levels);
  for (int lvl = 0; lvl < num_levels; lvl++) {
    levels_[lvl].width = dims[lvl].first;
    levels_[lvl].height = dims[lvl].second;
  }
  levels_[0].pixels = std::move(mip0_pixels);

  /* Build mips 1..N-1 (allocating lazily and freeing levels < clamped_min_level immediately) and
   * compute scene-linear average_color from the coarsest mip level. */
  switch (data_type) {
    case IMAGE_DATA_TYPE_BYTE:
      average_color_ = is_srgb ?
                           build_byte_srgb_levels<1>(levels_, unassociate_alpha, clamped_min_level) :
                           build_byte_linear_levels<1>(levels_, clamped_min_level);
      break;
    case IMAGE_DATA_TYPE_BYTE4:
      average_color_ = is_srgb ?
                           build_byte_srgb_levels<4>(levels_, unassociate_alpha, clamped_min_level) :
                           build_byte_linear_levels<4>(levels_, clamped_min_level);
      break;
    case IMAGE_DATA_TYPE_HALF:
      average_color_ = build_half_levels<1>(levels_, clamped_min_level);
      break;
    case IMAGE_DATA_TYPE_HALF4:
      average_color_ = build_half_levels<4>(levels_, clamped_min_level);
      break;
    case IMAGE_DATA_TYPE_FLOAT:
      average_color_ = build_float_levels<1>(levels_, clamped_min_level);
      break;
    case IMAGE_DATA_TYPE_FLOAT4:
      average_color_ = build_float_levels<4>(levels_, clamped_min_level);
      break;
    default:
      clear();
      return false;
  }

  data_type_ = data_type;
  pixel_bytes_ = px_bytes;
  tile_size_ = tile_size;
  min_miplevel_ = clamped_min_level;

  size_t total_bytes = 0;
  for (const MipLevel &lvl : levels_) {
    total_bytes += lvl.pixels.size();
  }
  memory_bytes_ = total_bytes;

  return true;
}

bool BevelMipPyramid::build_from_bottom_up(const uint8_t *src_bottom_up,
                                           const int width,
                                           const int height,
                                           const ImageDataType data_type,
                                           const bool is_srgb,
                                           const bool unassociate_alpha,
                                           const int tile_size,
                                           const int min_miplevel)
{
  clear();

  int channels = 0;
  size_t px_bytes = 0;
  if (src_bottom_up == nullptr || width <= 0 || height <= 0 || tile_size <= 0 ||
      !is_power_of_two(size_t(tile_size)) || !data_type_info(data_type, channels, px_bytes))
  {
    return false;
  }

  /* Ingest bottom-up mip 0 with Y-flip into top-down orientation matching .tx / tile_map. */
  const size_t row_bytes = size_t(width) * px_bytes;
  levels_.resize(1);
  levels_[0].width = width;
  levels_[0].height = height;
  levels_[0].pixels.resize(size_t(height) * row_bytes);

  uint8_t *mip0_dst = levels_[0].pixels.data();
  parallel_for_rows(height, width, [&](const int y) {
    const uint8_t *src_row = src_bottom_up + size_t(height - 1 - y) * row_bytes;
    uint8_t *dst_row = mip0_dst + size_t(y) * row_bytes;
    memcpy(dst_row, src_row, row_bytes);
  });

  return build_from_top_down_mip0(
      width, height, data_type, px_bytes, is_srgb, unassociate_alpha, tile_size, min_miplevel);
}

bool BevelMipPyramid::build_from_bottom_up(vector<uint8_t> &&src_bottom_up,
                                           const int width,
                                           const int height,
                                           const ImageDataType data_type,
                                           const bool is_srgb,
                                           const bool unassociate_alpha,
                                           const int tile_size,
                                           const int min_miplevel)
{
  clear();

  int channels = 0;
  size_t px_bytes = 0;
  if (width <= 0 || height <= 0 || tile_size <= 0 || !is_power_of_two(size_t(tile_size)) ||
      !data_type_info(data_type, channels, px_bytes))
  {
    return false;
  }

  const size_t row_bytes = size_t(width) * px_bytes;
  const size_t expected_bytes = size_t(height) * row_bytes;
  if (src_bottom_up.size() != expected_bytes) {
    return false;
  }

  /* Zero-copy transfer of mip 0 buffer + parallel in-place Y-flip with O(1) stack scratch. */
  levels_.resize(1);
  levels_[0].width = width;
  levels_[0].height = height;
  levels_[0].pixels = std::move(src_bottom_up);

  const int half_h = height / 2;
  uint8_t *mip0 = levels_[0].pixels.data();
  parallel_for_rows(half_h, width, [&](const int y) {
    uint8_t *row_top = mip0 + size_t(y) * row_bytes;
    uint8_t *row_bot = mip0 + size_t(height - 1 - y) * row_bytes;
    uint8_t tmp[4096];
    size_t off = 0;
    while (off < row_bytes) {
      const size_t chunk = std::min(sizeof(tmp), row_bytes - off);
      memcpy(tmp, row_top + off, chunk);
      memcpy(row_top + off, row_bot + off, chunk);
      memcpy(row_bot + off, tmp, chunk);
      off += chunk;
    }
  });

  return build_from_top_down_mip0(
      width, height, data_type, px_bytes, is_srgb, unassociate_alpha, tile_size, min_miplevel);
}

bool BevelMipPyramid::read_tile(const int miplevel,
                                const int x,
                                const int y,
                                const int w,
                                const int h,
                                const int64_t x_stride,
                                const int64_t y_stride,
                                const int padding,
                                const ExtensionType extension,
                                uint8_t *dst_pixels) const
{
  if (dst_pixels == nullptr || miplevel < 0 || miplevel >= int(levels_.size()) || w <= 0 ||
      h <= 0 || padding < 0)
  {
    return false;
  }

  const MipLevel &lvl = levels_[miplevel];
  if (lvl.pixels.empty() || x < 0 || y < 0 || x + w > lvl.width || y + h > lvl.height) {
    return false;
  }

  const int64_t px_bytes = int64_t(pixel_bytes_);
  if (px_bytes <= 0 || x_stride < px_bytes) {
    return false;
  }

  const int out_w = w + 2 * padding;
  const int out_h = h + 2 * padding;
  const int64_t src_row_bytes = int64_t(lvl.width) * px_bytes;
  const uint8_t *src_base = lvl.pixels.data();
  const bool packed_x = (x_stride == px_bytes);
  const bool interior_x = (x - padding >= 0) && (x + w + padding <= lvl.width);

  for (int dy = 0; dy < out_h; dy++) {
    uint8_t *dst_row = dst_pixels + int64_t(dy) * y_stride;
    const int sy = wrap_coord(y + dy - padding, lvl.height, extension);

    if (sy < 0) {
      /* EXTENSION_CLIP out-of-bounds row. */
      if (packed_x) {
        memset(dst_row, 0, size_t(out_w) * size_t(px_bytes));
      }
      else {
        for (int dx = 0; dx < out_w; dx++) {
          memset(dst_row + int64_t(dx) * x_stride, 0, size_t(px_bytes));
        }
      }
      continue;
    }

    const uint8_t *src_row = src_base + int64_t(sy) * src_row_bytes;

    if (packed_x && interior_x) {
      /* Interior fast-path: entire padded row is contiguous in src_row. */
      memcpy(dst_row,
             src_row + int64_t(x - padding) * px_bytes,
             size_t(out_w) * size_t(px_bytes));
    }
    else if (packed_x) {
      /* Left padding. */
      for (int dx = 0; dx < padding; dx++) {
        const int sx = wrap_coord(x + dx - padding, lvl.width, extension);
        uint8_t *dst_px = dst_row + int64_t(dx) * px_bytes;
        if (sx < 0) {
          memset(dst_px, 0, size_t(px_bytes));
        }
        else {
          memcpy(dst_px, src_row + int64_t(sx) * px_bytes, size_t(px_bytes));
        }
      }

      /* Center span [padding, padding + w) is always in-bounds and contiguous. */
      memcpy(dst_row + int64_t(padding) * px_bytes,
             src_row + int64_t(x) * px_bytes,
             size_t(w) * size_t(px_bytes));

      /* Right padding. */
      for (int dx = padding + w; dx < out_w; dx++) {
        const int sx = wrap_coord(x + dx - padding, lvl.width, extension);
        uint8_t *dst_px = dst_row + int64_t(dx) * px_bytes;
        if (sx < 0) {
          memset(dst_px, 0, size_t(px_bytes));
        }
        else {
          memcpy(dst_px, src_row + int64_t(sx) * px_bytes, size_t(px_bytes));
        }
      }
    }
    else {
      /* General non-contiguous x_stride fallback. */
      for (int dx = 0; dx < out_w; dx++) {
        const int sx = wrap_coord(x + dx - padding, lvl.width, extension);
        uint8_t *dst_px = dst_row + int64_t(dx) * x_stride;
        if (sx < 0) {
          memset(dst_px, 0, size_t(px_bytes));
        }
        else {
          memcpy(dst_px, src_row + int64_t(sx) * px_bytes, size_t(px_bytes));
        }
      }
    }
  }

  return true;
}

CCL_NAMESPACE_END
