/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-2 -- Fast Cut-Out Shadows texture-space bake helpers: inclusive SATs, conservative
 * block states, packed grid words, and verification sampling. Compiled on the host and checked
 * directly against Cycles' CPU `ImageInterpolator`. */

#include <cmath>
#include <set>

#include <gtest/gtest.h>

#include "util/half.h"
#include "util/math.h"
#include "util/types.h"

/* Cycles' own CPU image lookup (`ImageInterpolator`) so brute-force tests compare against the
 * exact shading interpolation rather than a separate re-implementation. */
#include "kernel/device/cpu/compat.h"
#include "kernel/device/cpu/globals.h"
#include "kernel/types.h"
#include "kernel/util/image.h"

#include "kernel/geom/bevel_cutout_bake.h"

#include "device/bevel_cutout_bake.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Inclusive SATs of a w x h alpha image (exact 0 / exact 1 texel classes). */
struct Sats {
  int w = 0;
  int h = 0;
  vector<uint> zero;
  vector<uint> one;
};

Sats make_sats(const vector<float> &alpha, const int w, const int h)
{
  Sats s;
  s.w = w;
  s.h = h;
  s.zero.resize(size_t(w) * size_t(h));
  s.one.resize(size_t(w) * size_t(h));
  for (size_t i = 0; i < alpha.size(); i++) {
    s.zero[i] = (alpha[i] == 0.0f) ? 1u : 0u;
    s.one[i] = (alpha[i] == 1.0f) ? 1u : 0u;
  }
  for (int y = 0; y < h; y++) {
    bevel_cutout_sat_row(s.zero.data(), w, y);
    bevel_cutout_sat_row(s.one.data(), w, y);
  }
  for (int x = 0; x < w; x++) {
    bevel_cutout_sat_col(s.zero.data(), w, h, x);
    bevel_cutout_sat_col(s.one.data(), w, h, x);
  }
  return s;
}

/* Host test image supporting all 8 Cycles image data types (4-channel and 1-channel). */
struct BevelTestImage {
  int w = 0;
  int h = 0;
  ImageDataType type = IMAGE_DATA_TYPE_FLOAT4;
  vector<float4> f4;
  vector<uchar4> b4;
  vector<ushort4> u4;
  vector<half4> h4;
  vector<float> f1;
  vector<uchar> b1;
  vector<uint16_t> u1;
  vector<half> h1;
  /* Quantised alpha stored in the image (1.0f for 1-channel images). */
  vector<float> stored;

  const void *data() const
  {
    switch (type) {
      case IMAGE_DATA_TYPE_BYTE4:
        return b4.data();
      case IMAGE_DATA_TYPE_USHORT4:
        return u4.data();
      case IMAGE_DATA_TYPE_HALF4:
        return h4.data();
      case IMAGE_DATA_TYPE_FLOAT:
        return f1.data();
      case IMAGE_DATA_TYPE_BYTE:
        return b1.data();
      case IMAGE_DATA_TYPE_USHORT:
        return u1.data();
      case IMAGE_DATA_TYPE_HALF:
        return h1.data();
      default:
        return f4.data();
    }
  }
};

BevelTestImage make_test_image(const vector<float> &a,
                               const int w,
                               const int h,
                               const ImageDataType type)
{
  BevelTestImage k;
  k.w = w;
  k.h = h;
  k.type = type;
  k.stored.resize(a.size());
  for (size_t i = 0; i < a.size(); i++) {
    const float v = a[i];
    switch (type) {
      case IMAGE_DATA_TYPE_BYTE4: {
        const uchar q = uchar(std::lround(v * 255.0f));
        k.b4.push_back(make_uchar4(q, q, q, q));
        k.stored[i] = float(q) * (1.0f / 255.0f);
        break;
      }
      case IMAGE_DATA_TYPE_USHORT4: {
        const ushort q = ushort(std::lround(v * 65535.0f));
        ushort4 u;
        u.x = u.y = u.z = u.w = q;
        k.u4.push_back(u);
        k.stored[i] = float(q) * (1.0f / 65535.0f);
        break;
      }
      case IMAGE_DATA_TYPE_HALF4: {
        const half q = float_to_half_image(v);
        half4 hv;
        hv.x = hv.y = hv.z = hv.w = q;
        k.h4.push_back(hv);
        k.stored[i] = half_to_float_image(q);
        break;
      }
      case IMAGE_DATA_TYPE_FLOAT:
        k.f1.push_back(v);
        break;
      case IMAGE_DATA_TYPE_BYTE:
        k.b1.push_back(uchar(std::lround(v * 255.0f)));
        break;
      case IMAGE_DATA_TYPE_USHORT:
        k.u1.push_back(uint16_t(std::lround(v * 65535.0f)));
        break;
      case IMAGE_DATA_TYPE_HALF:
        k.h1.push_back(float_to_half_image(v));
        break;
      default:
        k.f4.push_back(make_float4(v, v, v, v));
        k.stored[i] = v;
        break;
    }
    if (bevel_cutout_alpha_is_one(type)) {
      k.stored[i] = 1.0f;
    }
  }
  return k;
}

float kernel_alpha(const BevelTestImage &k, const int interp, const int ext, const float2 uv)
{
  KernelImageInfo info;
  info.data = (uint64_t)k.data();
  info.data_type = k.type;
  info.width = k.w;
  info.height = k.h;
  info.interpolation = InterpolationType(interp);
  info.extension = ExtensionType(ext);
  const float x = uv.x * info.width;
  const float y = uv.y * info.height;
  switch (k.type) {
    case IMAGE_DATA_TYPE_BYTE4:
      return ImageInterpolator<uchar4>::interp(info, x, y).w;
    case IMAGE_DATA_TYPE_USHORT4:
      return ImageInterpolator<ushort4>::interp(info, x, y).w;
    case IMAGE_DATA_TYPE_HALF4:
      return ImageInterpolator<half4>::interp(info, x, y).w;
    case IMAGE_DATA_TYPE_FLOAT4:
      return ImageInterpolator<float4>::interp(info, x, y).w;
    case IMAGE_DATA_TYPE_FLOAT:
      (void)ImageInterpolator<float, float>::interp(info, x, y);
      return 1.0f;
    case IMAGE_DATA_TYPE_BYTE:
      (void)ImageInterpolator<uchar, float>::interp(info, x, y);
      return 1.0f;
    case IMAGE_DATA_TYPE_USHORT:
      (void)ImageInterpolator<uint16_t, float>::interp(info, x, y);
      return 1.0f;
    case IMAGE_DATA_TYPE_HALF:
      (void)ImageInterpolator<half, float>::interp(info, x, y);
      return 1.0f;
    default:
      return -1.0f;
  }
}

/* Brute-force texel alpha with Cycles' exact wrapping rules. */
float brute_texel_alpha(const vector<float> &stored,
                        const int w,
                        const int h,
                        const int ext,
                        const bool alpha_one,
                        const int tx,
                        const int ty)
{
  if (alpha_one) {
    return 1.0f;
  }
  using I = ImageInterpolator<float, float>;
  int x = tx;
  int y = ty;
  if (ext == BEVEL_CUTOUT_EXT_CLIP) {
    if (x < 0 || x >= w || y < 0 || y >= h) {
      return 0.0f;
    }
  }
  else if (ext == BEVEL_CUTOUT_EXT_REPEAT) {
    x = I::wrap_periodic(x, w);
    y = I::wrap_periodic(y, h);
  }
  else if (ext == BEVEL_CUTOUT_EXT_EXTEND) {
    x = I::wrap_clamp(x, w);
    y = I::wrap_clamp(y, h);
  }
  else {
    x = I::wrap_mirror(x, w);
    y = I::wrap_mirror(y, h);
  }
  return stored[size_t(y) * size_t(w) + size_t(x)];
}

/* Synthetic alpha masks covering all edge cases. */
enum MaskKind {
  MASK_SOLID_ZERO = 0,
  MASK_SOLID_ONE,
  MASK_CHECKERBOARD,
  MASK_THIN_SLIT_H,
  MASK_THIN_SLIT_V,
  MASK_GRADIENT_EDGE,
  MASK_BORDER_ALPHA,
  MASK_COUNT,
};

vector<float> make_mask(const MaskKind kind, const int w, const int h)
{
  vector<float> a(size_t(w) * size_t(h), 0.0f);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      const size_t idx = size_t(y) * size_t(w) + size_t(x);
      switch (kind) {
        case MASK_SOLID_ZERO:
          a[idx] = 0.0f;
          break;
        case MASK_SOLID_ONE:
          a[idx] = 1.0f;
          break;
        case MASK_CHECKERBOARD:
          a[idx] = ((x + y) & 1) ? 1.0f : 0.0f;
          break;
        case MASK_THIN_SLIT_H:
          /* 1px transparent slit across an otherwise solid opaque image. */
          a[idx] = (y == h / 2) ? 0.0f : 1.0f;
          break;
        case MASK_THIN_SLIT_V:
          /* 1px opaque slit across an otherwise transparent image. */
          a[idx] = (x == w / 2) ? 1.0f : 0.0f;
          break;
        case MASK_GRADIENT_EDGE: {
          const float fx = (float(x) + 0.5f) / float(w);
          a[idx] = (fx < 0.35f) ? 0.0f : (fx > 0.65f ? 1.0f : (fx - 0.35f) / 0.30f);
          break;
        }
        case MASK_BORDER_ALPHA: {
          const float fx = (float(x) + 0.5f) / float(w);
          const float fy = (float(y) + 0.5f) / float(h);
          const float dc = sqrtf(fx * fx + fy * fy);
          const float dm = sqrtf((fx - 0.55f) * (fx - 0.55f) + (fy - 0.6f) * (fy - 0.6f));
          float v = (dc < 0.35f) ? 1.0f : (dc < 0.45f ? (0.45f - dc) / 0.1f : 0.0f);
          v = (fx > 0.85f) ? 1.0f : v;
          v = (dm < 0.12f) ? 1.0f : (dm < 0.2f ? std::max(v, (0.2f - dm) / 0.08f) : v);
          a[idx] = v;
          break;
        }
        case MASK_COUNT:
          break;
      }
    }
  }
  return a;
}

}  // namespace

/* --- Filter support, padding, grid layout, and packing ------------------------------------ */

TEST(BevelCutoutBake, FilterSupportAndPad)
{
  EXPECT_EQ(bevel_cutout_filter_support(BEVEL_CUTOUT_INTERP_CLOSEST), 0);
  EXPECT_EQ(bevel_cutout_filter_support(BEVEL_CUTOUT_INTERP_LINEAR), 1);
  EXPECT_EQ(bevel_cutout_filter_support(BEVEL_CUTOUT_INTERP_CUBIC), 2);
  EXPECT_EQ(bevel_cutout_filter_support(BEVEL_CUTOUT_INTERP_SMART), 2);

  EXPECT_EQ(bevel_cutout_block_pad(BEVEL_CUTOUT_INTERP_CLOSEST), 1);
  EXPECT_EQ(bevel_cutout_block_pad(BEVEL_CUTOUT_INTERP_LINEAR), 2);
  EXPECT_EQ(bevel_cutout_block_pad(BEVEL_CUTOUT_INTERP_CUBIC), 3);
  EXPECT_EQ(bevel_cutout_block_pad(BEVEL_CUTOUT_INTERP_SMART), 3);
}

TEST(BevelCutoutBake, GridDimAndPackRoundTrip)
{
  EXPECT_EQ(bevel_cutout_grid_dim(1, 1), 1);
  EXPECT_EQ(bevel_cutout_grid_dim(1, 2), 1);
  EXPECT_EQ(bevel_cutout_grid_dim(1, 3), 1);
  EXPECT_EQ(bevel_cutout_grid_dim(13, 1), 7);
  EXPECT_EQ(bevel_cutout_grid_dim(13, 2), 4);
  EXPECT_EQ(bevel_cutout_grid_dim(13, 3), 2);
  EXPECT_EQ(bevel_cutout_grid_dim(19, 2), 5);
  EXPECT_EQ(bevel_cutout_grid_dim(65, 3), 9);
  EXPECT_EQ(bevel_cutout_grid_dim(33, 2), 9);

  EXPECT_EQ(bevel_cutout_grid_words(1, 1), 1u);
  EXPECT_EQ(bevel_cutout_grid_words(4, 4), 1u);
  EXPECT_EQ(bevel_cutout_grid_words(5, 4), 2u);
  EXPECT_EQ(bevel_cutout_grid_words(9, 9), 6u);

  const uint states[16] = {
      BEVEL_CUTOUT_TRANSPARENT,
      BEVEL_CUTOUT_OPAQUE,
      BEVEL_CUTOUT_UNKNOWN,
      BEVEL_CUTOUT_TRANSPARENT,
      BEVEL_CUTOUT_OPAQUE,
      BEVEL_CUTOUT_OPAQUE,
      BEVEL_CUTOUT_UNKNOWN,
      BEVEL_CUTOUT_TRANSPARENT,
      BEVEL_CUTOUT_UNKNOWN,
      BEVEL_CUTOUT_OPAQUE,
      BEVEL_CUTOUT_TRANSPARENT,
      BEVEL_CUTOUT_UNKNOWN,
      BEVEL_CUTOUT_OPAQUE,
      BEVEL_CUTOUT_TRANSPARENT,
      BEVEL_CUTOUT_OPAQUE,
      BEVEL_CUTOUT_UNKNOWN,
  };
  uint words[2] = {0u, 0u};
  for (uint i = 0; i < 16u; i++) {
    words[0] |= bevel_cutout_pack_state(states[i], i);
    words[1] |= bevel_cutout_pack_state(states[15u - i], i);
  }
  for (uint i = 0; i < 16u; i++) {
    EXPECT_EQ(bevel_cutout_unpack_state(words, i), states[i]);
    EXPECT_EQ(bevel_cutout_unpack_state(words, 16u + i), states[15u - i]);
  }
}

/* --- SAT prefix sums and wrap spans ------------------------------------------------------- */

TEST(BevelCutoutBake, SatPrefixSumAndRectExact)
{
  const int sizes[][2] = {{1, 1}, {13, 19}, {65, 33}};
  for (const auto &wh : sizes) {
    const int w = wh[0];
    const int h = wh[1];
    const vector<float> mask = make_mask(MASK_BORDER_ALPHA, w, h);
    const Sats s = make_sats(mask, w, h);
    for (int y0 = 0; y0 < h; y0 += std::max(1, h / 4)) {
      for (int y1 = y0; y1 < h; y1 += std::max(1, h / 4)) {
        for (int x0 = 0; x0 < w; x0 += std::max(1, w / 4)) {
          for (int x1 = x0; x1 < w; x1 += std::max(1, w / 4)) {
            uint z = 0;
            uint o = 0;
            for (int y = y0; y <= y1; y++) {
              for (int x = x0; x <= x1; x++) {
                const float v = mask[size_t(y) * size_t(w) + size_t(x)];
                z += (v == 0.0f) ? 1u : 0u;
                o += (v == 1.0f) ? 1u : 0u;
              }
            }
            EXPECT_EQ(bevel_cutout_sat_rect(s.zero.data(), w, x0, y0, x1, y1), z);
            EXPECT_EQ(bevel_cutout_sat_rect(s.one.data(), w, x0, y0, x1, y1), o);
          }
        }
      }
    }
  }
}

TEST(BevelCutoutBake, WrapSpanCoversKernelWrapAllSizes)
{
  using I = ImageInterpolator<float, float>;
  for (int size = 1; size <= 13; size++) {
    for (int lo = -32; lo <= 32; lo++) {
      for (int len = 0; len < 26; len++) {
        const int hi = lo + len;
        for (int ext : {BEVEL_CUTOUT_EXT_REPEAT,
                        BEVEL_CUTOUT_EXT_EXTEND,
                        BEVEL_CUTOUT_EXT_CLIP,
                        BEVEL_CUTOUT_EXT_MIRROR})
        {
          int sl[2];
          int sh[2];
          bool outside = false;
          const int n = bevel_cutout_wrap_span(lo, hi, size, ext, sl, sh, &outside);
          bool any_outside = false;
          for (int t = lo; t <= hi; t++) {
            int x = t;
            if (ext == BEVEL_CUTOUT_EXT_REPEAT) {
              x = I::wrap_periodic(t, size);
            }
            else if (ext == BEVEL_CUTOUT_EXT_EXTEND) {
              x = I::wrap_clamp(t, size);
            }
            else if (ext == BEVEL_CUTOUT_EXT_MIRROR) {
              x = I::wrap_mirror(t, size);
            }
            else if (t < 0 || t >= size) {
              any_outside = true;
              continue;
            }
            bool covered = false;
            for (int k = 0; k < n; k++) {
              ASSERT_GE(sl[k], 0);
              ASSERT_LT(sh[k], size);
              covered |= (x >= sl[k] && x <= sh[k]);
            }
            ASSERT_TRUE(covered) << "size=" << size << " ext=" << ext << " span=[" << lo << ","
                                 << hi << "] t=" << t << " -> " << x;
          }
          if (ext == BEVEL_CUTOUT_EXT_CLIP) {
            ASSERT_EQ(outside, any_outside) << "size=" << size << " span=[" << lo << "," << hi << "]";
          }
          else {
            EXPECT_FALSE(outside);
          }
        }
      }
    }
  }
}

/* --- Comprehensive brute-force exactness across all modes, shifts, and odd sizes ---------- */

TEST(BevelCutoutBake, BruteForceBlockExactnessAllModes)
{
  const int sizes[][2] = {{1, 1}, {13, 19}, {65, 33}};
  const ImageDataType types[] = {IMAGE_DATA_TYPE_FLOAT4, IMAGE_DATA_TYPE_BYTE4, IMAGE_DATA_TYPE_BYTE};

  size_t total_blocks_checked = 0;
  size_t total_known_blocks = 0;
  size_t total_kernel_samples = 0;
  size_t false_known_footprint = 0;
  size_t false_known_kernel = 0;

  for (const auto &wh : sizes) {
    const int w = wh[0];
    const int h = wh[1];
    for (int mk = 0; mk < MASK_COUNT; mk++) {
      const vector<float> raw = make_mask(MaskKind(mk), w, h);
      for (const ImageDataType type : types) {
        const BevelTestImage img = make_test_image(raw, w, h, type);
        const bool alpha_one = bevel_cutout_alpha_is_one(type);
        const Sats s = make_sats(img.stored, w, h);

        for (const int interp : {BEVEL_CUTOUT_INTERP_CLOSEST,
                                 BEVEL_CUTOUT_INTERP_LINEAR,
                                 BEVEL_CUTOUT_INTERP_CUBIC,
                                 BEVEL_CUTOUT_INTERP_SMART})
        {
          const int pad = bevel_cutout_block_pad(interp);
          for (const int ext : {BEVEL_CUTOUT_EXT_REPEAT,
                                BEVEL_CUTOUT_EXT_EXTEND,
                                BEVEL_CUTOUT_EXT_CLIP,
                                BEVEL_CUTOUT_EXT_MIRROR})
          {
            for (const bool invert : {false, true}) {
              for (const int shift : {1, 2, 3}) {
                const int b = 1 << shift;
                const int bw = bevel_cutout_grid_dim(w, shift);
                const int bh = bevel_cutout_grid_dim(h, shift);
                const uint num_words = bevel_cutout_grid_words(bw, bh);

                vector<uint> words(num_words);
                for (uint wi = 0; wi < num_words; wi++) {
                  words[wi] = bevel_cutout_bake_grid_word(alpha_one ? nullptr : s.zero.data(),
                                                          alpha_one ? nullptr : s.one.data(),
                                                          w,
                                                          h,
                                                          interp,
                                                          ext,
                                                          invert,
                                                          alpha_one,
                                                          shift,
                                                          bw,
                                                          bh,
                                                          wi);
                }

                /* Out-of-bounds lanes in the tail word must be padded with UNKNOWN. */
                const uint block_count = uint(bw) * uint(bh);
                for (uint idx = block_count; idx < num_words * 16u; idx++) {
                  EXPECT_EQ(bevel_cutout_unpack_state(words.data(), idx), BEVEL_CUTOUT_UNKNOWN);
                }

                uint64_t expected_known = 0;
                for (int by = 0; by < bh; by++) {
                  for (int bx = 0; bx < bw; bx++) {
                    total_blocks_checked++;
                    const uint block_idx = uint(by) * uint(bw) + uint(bx);
                    const uint baked = bevel_cutout_bake_block(alpha_one ? nullptr : s.zero.data(),
                                                               alpha_one ? nullptr : s.one.data(),
                                                               w,
                                                               h,
                                                               interp,
                                                               ext,
                                                               invert,
                                                               alpha_one,
                                                               shift,
                                                               bx,
                                                               by);
                    ASSERT_EQ(bevel_cutout_unpack_state(words.data(), block_idx), baked);

                    /* Brute-force over every single texel in the expanded filter footprint. */
                    const int x0 = bx * b - pad;
                    const int x1 = std::min((bx + 1) * b, w) - 1 + pad;
                    const int y0 = by * b - pad;
                    const int y1 = std::min((by + 1) * b, h) - 1 + pad;
                    bool all_zero = true;
                    bool all_one = true;
                    for (int ty = y0; ty <= y1; ty++) {
                      for (int tx = x0; tx <= x1; tx++) {
                        const float a = brute_texel_alpha(img.stored, w, h, ext, alpha_one, tx, ty);
                        all_zero &= (a == 0.0f);
                        all_one &= (a == 1.0f);
                      }
                    }
                    uint ref_state = all_zero ? BEVEL_CUTOUT_TRANSPARENT :
                                     all_one  ? BEVEL_CUTOUT_OPAQUE :
                                                BEVEL_CUTOUT_UNKNOWN;
                    if (invert && ref_state != BEVEL_CUTOUT_UNKNOWN) {
                      ref_state = (ref_state == BEVEL_CUTOUT_TRANSPARENT) ?
                                      BEVEL_CUTOUT_OPAQUE :
                                      BEVEL_CUTOUT_TRANSPARENT;
                    }
                    if (baked != ref_state) {
                      false_known_footprint++;
                    }
                    ASSERT_EQ(baked, ref_state)
                        << "w=" << w << " h=" << h << " mask=" << mk << " type=" << int(type)
                        << " interp=" << interp << " ext=" << ext << " inv=" << invert
                        << " shift=" << shift << " block=(" << bx << "," << by << ")";

                    if (baked == BEVEL_CUTOUT_UNKNOWN) {
                      continue;
                    }
                    expected_known++;
                    total_known_blocks++;

                    /* Verify against Cycles' real ImageInterpolator at every verify sample point. */
                    for (uint sp = 0; sp < 32u; sp++) {
                      const float2 uv = bevel_cutout_verify_block_point(bx, by, w, h, shift, sp);
                      const float a = kernel_alpha(img, interp, ext, uv);
                      total_kernel_samples++;
                      if (!bevel_cutout_alpha_consistent(baked, invert, a)) {
                        false_known_kernel++;
                      }
                    }
                  }
                }
                EXPECT_EQ(bevel_cutout_count_known_blocks(words, bw, bh), expected_known);
              }
            }
          }
        }
      }
    }
  }

  EXPECT_GT(total_blocks_checked, 10000u);
  EXPECT_GT(total_known_blocks, 5000u);
  EXPECT_GT(total_kernel_samples, 100000u);
  EXPECT_EQ(false_known_footprint, 0u);
  EXPECT_EQ(false_known_kernel, 0u);
}

TEST(BevelCutoutBake, OneChannelTypesAndClipOutside)
{
  EXPECT_TRUE(bevel_cutout_alpha_is_one(IMAGE_DATA_TYPE_BYTE));
  EXPECT_TRUE(bevel_cutout_alpha_is_one(IMAGE_DATA_TYPE_HALF));
  EXPECT_TRUE(bevel_cutout_alpha_is_one(IMAGE_DATA_TYPE_USHORT));
  EXPECT_TRUE(bevel_cutout_alpha_is_one(IMAGE_DATA_TYPE_FLOAT));
  EXPECT_FALSE(bevel_cutout_alpha_is_one(IMAGE_DATA_TYPE_BYTE4));
  EXPECT_FALSE(bevel_cutout_alpha_is_one(IMAGE_DATA_TYPE_HALF4));
  EXPECT_FALSE(bevel_cutout_alpha_is_one(IMAGE_DATA_TYPE_USHORT4));
  EXPECT_FALSE(bevel_cutout_alpha_is_one(IMAGE_DATA_TYPE_FLOAT4));

  /* 1-channel image: even under CLIP on a 1x1 image with null SATs, alpha is always 1. */
  const BevelTestImage img = make_test_image(vector<float>(64, 0.25f), 8, 8, IMAGE_DATA_TYPE_HALF);
  for (const bool invert : {false, true}) {
    const uint want = invert ? BEVEL_CUTOUT_TRANSPARENT : BEVEL_CUTOUT_OPAQUE;
    EXPECT_EQ(bevel_cutout_bake_block(
                  nullptr, nullptr, 8, 8, BEVEL_CUTOUT_INTERP_CUBIC, BEVEL_CUTOUT_EXT_CLIP, invert, true, 2, 0, 0),
              want);
    EXPECT_EQ(kernel_alpha(img, BEVEL_CUTOUT_INTERP_CUBIC, BEVEL_CUTOUT_EXT_CLIP, make_float2(1.5f, -0.5f)),
              1.0f);
  }
}

TEST(BevelCutoutBake, InvalidInputsReturnUnknown)
{
  const Sats s = make_sats(vector<float>(16, 1.0f), 4, 4);
  EXPECT_EQ(bevel_cutout_bake_block(
                nullptr, s.one.data(), 4, 4, BEVEL_CUTOUT_INTERP_LINEAR, BEVEL_CUTOUT_EXT_REPEAT, false, false, 2, 0, 0),
            BEVEL_CUTOUT_UNKNOWN);
  EXPECT_EQ(bevel_cutout_bake_block(
                s.zero.data(), nullptr, 4, 4, BEVEL_CUTOUT_INTERP_LINEAR, BEVEL_CUTOUT_EXT_REPEAT, false, false, 2, 0, 0),
            BEVEL_CUTOUT_UNKNOWN);
  EXPECT_EQ(bevel_cutout_bake_block(
                s.zero.data(), s.one.data(), 0, 4, BEVEL_CUTOUT_INTERP_LINEAR, BEVEL_CUTOUT_EXT_REPEAT, false, false, 2, 0, 0),
            BEVEL_CUTOUT_UNKNOWN);
  EXPECT_EQ(bevel_cutout_bake_block(
                s.zero.data(), s.one.data(), 4, -1, BEVEL_CUTOUT_INTERP_LINEAR, BEVEL_CUTOUT_EXT_REPEAT, false, false, 2, 0, 0),
            BEVEL_CUTOUT_UNKNOWN);
  EXPECT_EQ(bevel_cutout_count_known_blocks(vector<uint>(), 0, 4), 0u);
}

TEST(BevelCutoutBake, VerifyBlockPointBoundsAndTexelCenters)
{
  const int sizes[][2] = {{1, 1}, {13, 19}, {65, 33}};
  for (const auto &wh : sizes) {
    const int w = wh[0];
    const int h = wh[1];
    for (const int shift : {1, 2, 3}) {
      const int b = 1 << shift;
      const int bw = bevel_cutout_grid_dim(w, shift);
      const int bh = bevel_cutout_grid_dim(h, shift);
      for (int by = 0; by < bh; by++) {
        for (int bx = 0; bx < bw; bx++) {
          const float u0 = float(bx * b) / float(w);
          const float u1 = float(std::min((bx + 1) * b, w)) / float(w);
          const float v0 = float(by * b) / float(h);
          const float v1 = float(std::min((by + 1) * b, h)) / float(h);
          for (uint sp = 0; sp < 40u; sp++) {
            const float2 uv = bevel_cutout_verify_block_point(bx, by, w, h, shift, sp);
            EXPECT_GE(uv.x, u0);
            EXPECT_LE(uv.x, u1);
            EXPECT_GE(uv.y, v0);
            EXPECT_LE(uv.y, v1);
            EXPECT_GE(uv.x, 0.0f);
            EXPECT_LE(uv.x, 1.0f);
            EXPECT_GE(uv.y, 0.0f);
            EXPECT_LE(uv.y, 1.0f);
            /* Deterministic across calls. */
            const float2 uv2 = bevel_cutout_verify_block_point(bx, by, w, h, shift, sp);
            EXPECT_EQ(uv.x, uv2.x);
            EXPECT_EQ(uv.y, uv2.y);
          }
        }
      }
    }
  }

  /* For B=4 on a full interior block, sample_idx 8..23 hit all 16 texel centers. */
  std::set<std::pair<int, int>> hit_texels;
  for (uint sp = 8u; sp < 24u; sp++) {
    const float2 uv = bevel_cutout_verify_block_point(1, 2, 16, 16, 2, sp);
    const int tx = int(floorf(uv.x * 16.0f));
    const int ty = int(floorf(uv.y * 16.0f));
    EXPECT_GE(tx, 4);
    EXPECT_LT(tx, 8);
    EXPECT_GE(ty, 8);
    EXPECT_LT(ty, 12);
    hit_texels.insert({tx, ty});
  }
  EXPECT_EQ(hit_texels.size(), 16u);
}

TEST(BevelCutoutBake, AlphaConsistentAndScratchBytes)
{
  EXPECT_TRUE(bevel_cutout_alpha_consistent(BEVEL_CUTOUT_TRANSPARENT, false, 0.0f));
  EXPECT_FALSE(bevel_cutout_alpha_consistent(BEVEL_CUTOUT_TRANSPARENT, false, 1e-9f));
  EXPECT_TRUE(bevel_cutout_alpha_consistent(BEVEL_CUTOUT_TRANSPARENT, true, 1.0f));
  EXPECT_TRUE(bevel_cutout_alpha_consistent(BEVEL_CUTOUT_OPAQUE, false, 1.0f - 2e-7f));
  EXPECT_FALSE(bevel_cutout_alpha_consistent(BEVEL_CUTOUT_OPAQUE, false, 0.999f));
  EXPECT_TRUE(bevel_cutout_alpha_consistent(BEVEL_CUTOUT_OPAQUE, true, 0.0f));
  EXPECT_TRUE(bevel_cutout_alpha_consistent(BEVEL_CUTOUT_UNKNOWN, false, 0.5f));
  EXPECT_TRUE(bevel_cutout_alpha_consistent(BEVEL_CUTOUT_UNKNOWN, true, 0.5f));

  const size_t texels = 512u * 512u;
  const int bw = bevel_cutout_grid_dim(512, 2);
  const int bh = bevel_cutout_grid_dim(512, 2);
  const size_t grid_bytes = size_t(bevel_cutout_grid_words(bw, bh)) * sizeof(uint);
  EXPECT_EQ(bevel_cutout_bake_scratch_bytes(texels, bw, bh, true, false), grid_bytes);
  EXPECT_EQ(bevel_cutout_bake_scratch_bytes(texels, bw, bh, true, true), 3u * grid_bytes);
  EXPECT_EQ(bevel_cutout_bake_scratch_bytes(texels, bw, bh, false, false),
            2u * texels * sizeof(uint) + grid_bytes);
  EXPECT_EQ(bevel_cutout_bake_scratch_bytes(texels, bw, bh, false, true),
            2u * texels * sizeof(uint) + 3u * grid_bytes);
}

CCL_NAMESPACE_END
