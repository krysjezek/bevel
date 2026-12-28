/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: Phase 3C -- Unit tests for `BevelMipPyramid` (`scene/bevel_mip_pyramid.h`). */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "scene/bevel_mip_pyramid.h"

#include "util/color.h"
#include "util/guarded_allocator.h"
#include "util/half.h"
#include "util/types_image.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Encode unique (x, y) coordinates into an RGBA8 pixel for Y-flip / border verification. */
void encode_xy_rgba8(const int x, const int y, uint8_t out[4])
{
  out[0] = uint8_t(x & 0xFF);
  out[1] = uint8_t(y & 0xFF);
  out[2] = uint8_t(((x >> 8) & 0x0F) | (((y >> 8) & 0x0F) << 4));
  out[3] = 255;
}

/* Reference implementation of `OIIOImageLoader::load_pixels_tile()` padding layout
 * (see `intern/cycles/scene/image_oiio.cpp:232-445`) operating on a top-down mip image.
 * Used to verify byte-for-byte parity for all 4 ExtensionTypes on corner, edge, and interior tiles. */
void reference_oiio_tile_layout(const uint8_t *top_down_mip,
                                const int mip_w,
                                const int mip_h,
                                const int px_bytes,
                                const int x,
                                const int y,
                                const int w,
                                const int h,
                                const int64_t x_stride,
                                const int64_t y_stride,
                                const int padding,
                                const ExtensionType extension,
                                uint8_t *dst)
{
  auto copy_src = [&](const int sx, const int sy, const int dx, const int dy) {
    memcpy(dst + int64_t(dx) * x_stride + int64_t(dy) * y_stride,
           top_down_mip + (int64_t(sy) * mip_w + sx) * px_bytes,
           size_t(px_bytes));
  };
  auto zero_dst = [&](const int dx, const int dy) {
    memset(dst + int64_t(dx) * x_stride + int64_t(dy) * y_stride, 0, size_t(px_bytes));
  };

  /* 1. Center tile written at `dst + padding * x_stride + padding * y_stride`. */
  for (int j = 0; j < h; j++) {
    for (int i = 0; i < w; i++) {
      copy_src(x + i, y + j, padding + i, padding + j);
    }
  }

  /* 2. All 8 border strips around the center tile. */
  const int out_w = w + 2 * padding;
  const int out_h = h + 2 * padding;
  for (int dy = 0; dy < out_h; dy++) {
    for (int dx = 0; dx < out_w; dx++) {
      if (dx >= padding && dx < padding + w && dy >= padding && dy < padding + h) {
        continue;
      }
      int sx = x + dx - padding;
      int sy = y + dy - padding;

      auto resolve = [&](int c, int size) -> int {
        if (c >= 0 && c < size) {
          return c;
        }
        switch (extension) {
          case EXTENSION_REPEAT: {
            const int m = c % size;
            return (m < 0) ? (m + size) : m;
          }
          case EXTENSION_EXTEND:
            return std::clamp(c, 0, size - 1);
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
      };

      sx = resolve(sx, mip_w);
      sy = resolve(sy, mip_h);
      if (sx < 0 || sy < 0) {
        zero_dst(dx, dy);
      }
      else {
        copy_src(sx, sy, dx, dy);
      }
    }
  }
}

}  // namespace

/* 1. Exact Y-flip parity: `uv = (u, v)` under `kernel_image_tile_map`'s `(1 - v) * H`
 *    reads the exact bottom-up ImBuf pixel `(src_x, src_y)` across every tile. */
TEST(BevelMipPyramid, YFlipParityWithKernelImageTileMap)
{
  const int W = 130;
  const int H = 100;
  const int tile_size = 64;
  const int padding = KERNEL_IMAGE_TEX_PADDING;

  std::vector<uint8_t> bottom_up(size_t(W) * H * 4);
  for (int src_y = 0; src_y < H; src_y++) {
    for (int src_x = 0; src_x < W; src_x++) {
      encode_xy_rgba8(src_x, src_y, &bottom_up[(size_t(src_y) * W + src_x) * 4]);
    }
  }

  BevelMipPyramid pyramid;
  ASSERT_TRUE(pyramid.build_from_bottom_up(
      bottom_up.data(), W, H, IMAGE_DATA_TYPE_BYTE4, false, false, tile_size));
  ASSERT_FALSE(pyramid.empty());
  EXPECT_EQ(pyramid.width(), W);
  EXPECT_EQ(pyramid.height(), H);

  /* Read every tile of mip 0 and verify `kernel_image_tile_map` coordinate mapping:
   *   u = (src_x + 0.5) / W, v = (src_y + 0.5) / H
   *   xy.x = u * W, xy.y = (1 - v) * H
   *   tile_x = int(xy.x) >> shift, tile_y = int(xy.y) >> shift
   *   local_x = int(xy.x) - tile_x * tile_size + padding
   *   local_y = int(xy.y) - tile_y * tile_size + padding */
  const int padded_stride_px = tile_size + 2 * padding;
  std::vector<uint8_t> tile_buf(size_t(padded_stride_px) * padded_stride_px * 4);

  for (int ty = 0; ty < H; ty += tile_size) {
    for (int tx = 0; tx < W; tx += tile_size) {
      const int tw = std::min(tile_size, W - tx);
      const int th = std::min(tile_size, H - ty);
      std::fill(tile_buf.begin(), tile_buf.end(), uint8_t(0xCD));

      ASSERT_TRUE(pyramid.read_tile(0,
                                    tx,
                                    ty,
                                    tw,
                                    th,
                                    4,
                                    int64_t(padded_stride_px) * 4,
                                    padding,
                                    EXTENSION_REPEAT,
                                    tile_buf.data()));

      for (int ly = 0; ly < th; ly++) {
        for (int lx = 0; lx < tw; lx++) {
          const int top_down_x = tx + lx;
          const int top_down_y = ty + ly;
          /* Invert `kernel_image_tile_map`: `xy.y = (1 - v) * H` -> `src_y = H - 1 - top_down_y`. */
          const int expected_src_x = top_down_x;
          const int expected_src_y = H - 1 - top_down_y;
          const float u = (float(expected_src_x) + 0.5f) / float(W);
          const float v = (float(expected_src_y) + 0.5f) / float(H);
          const int mapped_x = std::clamp(int(u * float(W)), 0, W - 1);
          const int mapped_y = std::clamp(int((1.0f - v) * float(H)), 0, H - 1);
          ASSERT_EQ(mapped_x, top_down_x);
          ASSERT_EQ(mapped_y, top_down_y);

          const uint8_t *got = &tile_buf[(size_t(padding + ly) * padded_stride_px + (padding + lx)) * 4];
          uint8_t expected[4];
          encode_xy_rgba8(expected_src_x, expected_src_y, expected);
          EXPECT_EQ(got[0], expected[0]);
          EXPECT_EQ(got[1], expected[1]);
          EXPECT_EQ(got[2], expected[2]);
          EXPECT_EQ(got[3], expected[3]);
        }
      }
    }
  }
}

/* 2. Mip level dimensions, level count, and memory accounting for power-of-2 and odd/NPOT images. */
TEST(BevelMipPyramid, MipDimensionsPowerOfTwoAndOddNonPowerOfTwo)
{
  struct Case {
    int w;
    int h;
    int tile_size;
    std::vector<std::pair<int, int>> expected_levels;
  };

  const std::vector<Case> cases = {
      {512, 512, 64, {{512, 512}, {256, 256}, {128, 128}, {64, 64}}},
      {1024, 512, 64, {{1024, 512}, {512, 256}, {256, 128}, {128, 64}, {64, 32}}},
      {333, 217, 64, {{333, 217}, {166, 108}, {83, 54}, {41, 27}}},
      {1000, 750, 64, {{1000, 750}, {500, 375}, {250, 187}, {125, 93}, {62, 46}}},
      {32, 48, 64, {{32, 48}}},
      {257, 1, 64, {{257, 1}, {128, 1}, {64, 1}}},
  };

  for (const Case &c : cases) {
    std::vector<uint8_t> src(size_t(c.w) * c.h, uint8_t(120));
    BevelMipPyramid pyramid;
    ASSERT_TRUE(pyramid.build_from_bottom_up(
        src.data(), c.w, c.h, IMAGE_DATA_TYPE_BYTE, false, false, c.tile_size));

    ASSERT_EQ(pyramid.num_levels(), int(c.expected_levels.size()))
        << "size=" << c.w << "x" << c.h;
    EXPECT_EQ(pyramid.tile_size(), c.tile_size);

    size_t expected_bytes = 0;
    for (int lvl = 0; lvl < pyramid.num_levels(); lvl++) {
      EXPECT_EQ(pyramid.level(lvl).width, c.expected_levels[lvl].first)
          << "size=" << c.w << "x" << c.h << " lvl=" << lvl;
      EXPECT_EQ(pyramid.level(lvl).height, c.expected_levels[lvl].second)
          << "size=" << c.w << "x" << c.h << " lvl=" << lvl;
      expected_bytes += size_t(c.expected_levels[lvl].first) * size_t(c.expected_levels[lvl].second);
    }
    EXPECT_EQ(pyramid.memory_bytes(), expected_bytes);
  }
}

/* Odd-dimension energy conservation: polyphase box filter preserves image mean across mip chain. */
TEST(BevelMipPyramid, OddDimensionEnergyConservation)
{
  const int W = 333;
  const int H = 217;
  std::vector<float> src(size_t(W) * H);
  double exact_sum = 0.0;
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      const float val = 0.25f + 0.75f * float(x) / float(W - 1) + 0.5f * float(y) / float(H - 1);
      src[size_t(y) * W + x] = val;
      exact_sum += double(val);
    }
  }
  const float exact_mean = float(exact_sum / double(W * H));

  BevelMipPyramid pyramid;
  ASSERT_TRUE(pyramid.build_from_bottom_up(reinterpret_cast<const uint8_t *>(src.data()),
                                           W,
                                           H,
                                           IMAGE_DATA_TYPE_FLOAT,
                                           false,
                                           false,
                                           64));
  const float4 avg = pyramid.average_color();
  EXPECT_NEAR(avg.x, exact_mean, 1e-4f);
  EXPECT_NEAR(avg.y, exact_mean, 1e-4f);
  EXPECT_NEAR(avg.z, exact_mean, 1e-4f);
  EXPECT_FLOAT_EQ(avg.w, 1.0f);
}

/* 3. sRGB linear box filter energy accuracy:
 *    A 0 / 255 sRGB checkerboard has linear energy 0.5 -> sRGB ~188 (NOT naive 128). */
TEST(BevelMipPyramid, SrgbLinearBoxFilterEnergyAccuracy)
{
  const int W = 128;
  const int H = 128;

  /* 3a. BYTE4 sRGB checkerboard. */
  {
    std::vector<uint8_t> src(size_t(W) * H * 4);
    for (int y = 0; y < H; y++) {
      for (int x = 0; x < W; x++) {
        const uint8_t v = ((x + y) & 1) ? 255 : 0;
        uint8_t *p = &src[(size_t(y) * W + x) * 4];
        p[0] = v;
        p[1] = v;
        p[2] = v;
        p[3] = 255;
      }
    }

    BevelMipPyramid srgb_pyr;
    ASSERT_TRUE(srgb_pyr.build_from_bottom_up(
        src.data(), W, H, IMAGE_DATA_TYPE_BYTE4, true, true, 64));
    ASSERT_EQ(srgb_pyr.num_levels(), 2);

    const uint8_t expected_srgb = uint8_t(color_linear_to_srgb(0.5f) * 255.0f + 0.5f);
    EXPECT_EQ(expected_srgb, 188);

    const uint8_t *mip1 = srgb_pyr.level(1).pixels.data();
    for (int i = 0; i < 64 * 64; i++) {
      EXPECT_NEAR(int(mip1[i * 4 + 0]), int(expected_srgb), 1);
      EXPECT_NEAR(int(mip1[i * 4 + 1]), int(expected_srgb), 1);
      EXPECT_NEAR(int(mip1[i * 4 + 2]), int(expected_srgb), 1);
      EXPECT_EQ(mip1[i * 4 + 3], 255);
    }

    /* Scene-linear average_color must be 0.5, NOT ~0.215. */
    const float4 avg = srgb_pyr.average_color();
    EXPECT_NEAR(avg.x, 0.5f, 1e-3f);
    EXPECT_NEAR(avg.y, 0.5f, 1e-3f);
    EXPECT_NEAR(avg.z, 0.5f, 1e-3f);
    EXPECT_NEAR(avg.w, 1.0f, 1e-3f);

    /* Contrast with non-sRGB (linear/data) BYTE4: averages to 128 in uint8. */
    BevelMipPyramid data_pyr;
    ASSERT_TRUE(data_pyr.build_from_bottom_up(
        src.data(), W, H, IMAGE_DATA_TYPE_BYTE4, false, false, 64));
    const uint8_t *data_mip1 = data_pyr.level(1).pixels.data();
    EXPECT_EQ(data_mip1[0], 128);
    EXPECT_EQ(data_mip1[1], 128);
    EXPECT_EQ(data_mip1[2], 128);
    EXPECT_EQ(data_mip1[3], 255);
  }

  /* 3b. 1-channel BYTE sRGB checkerboard (BV-P1-1 compacted grayscale sRGB). */
  {
    std::vector<uint8_t> src(size_t(W) * H);
    for (int y = 0; y < H; y++) {
      for (int x = 0; x < W; x++) {
        src[size_t(y) * W + x] = ((x + y) & 1) ? 255 : 0;
      }
    }

    BevelMipPyramid gray_srgb;
    ASSERT_TRUE(gray_srgb.build_from_bottom_up(
        src.data(), W, H, IMAGE_DATA_TYPE_BYTE, true, false, 64));
    ASSERT_EQ(gray_srgb.num_levels(), 2);
    EXPECT_NEAR(int(gray_srgb.level(1).pixels[0]), 188, 1);

    const float4 avg = gray_srgb.average_color();
    EXPECT_NEAR(avg.x, 0.5f, 1e-3f);
    EXPECT_NEAR(avg.y, 0.5f, 1e-3f);
    EXPECT_NEAR(avg.z, 0.5f, 1e-3f);
    EXPECT_FLOAT_EQ(avg.w, 1.0f);
  }

  /* 3c. Semi-transparent associated-alpha sRGB BYTE4 with `unassociate_alpha = true`. */
  {
    /* Straight sRGB white (1.0) at 50% alpha -> associated sRGB byte = (128, 128, 128, 128).
     * Unassociating divides by a (~0.502), converts ~1.0 sRGB -> 1.0 linear, re-multiplies by a
     * -> linear associated value ~0.502 (whereas naive sRGB-to-linear of 0.502 would give ~0.216). */
    std::vector<uint8_t> src(size_t(W) * H * 4);
    for (int i = 0; i < W * H; i++) {
      src[i * 4 + 0] = 128;
      src[i * 4 + 1] = 128;
      src[i * 4 + 2] = 128;
      src[i * 4 + 3] = 128;
    }

    BevelMipPyramid premul_srgb;
    ASSERT_TRUE(premul_srgb.build_from_bottom_up(
        src.data(), W, H, IMAGE_DATA_TYPE_BYTE4, true, true, 64));
    const float expected_a = 128.0f / 255.0f;
    const float4 avg = premul_srgb.average_color();
    EXPECT_NEAR(avg.x, expected_a, 1e-2f);
    EXPECT_NEAR(avg.w, expected_a, 1e-3f);
    EXPECT_NEAR(int(premul_srgb.level(1).pixels[0]), 128, 1);
    EXPECT_EQ(premul_srgb.level(1).pixels[3], 128);
  }
}

/* 4. All 6 Cycles 2D ImageDataTypes round-trip, downsampling, HALF clamp, and average_color. */
TEST(BevelMipPyramid, AllSixImageDataTypesRoundTripAndAverageColor)
{
  const int W = 128;
  const int H = 128;
  const int tile_size = 64;

  /* 4a. IMAGE_DATA_TYPE_BYTE (1-ch BV-P1-1). */
  {
    std::vector<uint8_t> src(size_t(W) * H, uint8_t(204));
    BevelMipPyramid p;
    ASSERT_TRUE(p.build_from_bottom_up(src.data(), W, H, IMAGE_DATA_TYPE_BYTE, false, false, tile_size));
    EXPECT_EQ(p.pixel_bytes(), 1u);
    std::vector<uint8_t> tile(68 * 68);
    ASSERT_TRUE(p.read_tile(1, 0, 0, 64, 64, 1, 68, 2, EXTENSION_EXTEND, tile.data()));
    EXPECT_EQ(tile[2 * 68 + 2], 204);
    const float4 avg = p.average_color();
    EXPECT_NEAR(avg.x, 204.0f / 255.0f, 1e-4f);
    EXPECT_NEAR(avg.y, 204.0f / 255.0f, 1e-4f);
    EXPECT_NEAR(avg.z, 204.0f / 255.0f, 1e-4f);
    EXPECT_FLOAT_EQ(avg.w, 1.0f);
  }

  /* 4b. IMAGE_DATA_TYPE_BYTE4. */
  {
    std::vector<uint8_t> src(size_t(W) * H * 4);
    for (int i = 0; i < W * H; i++) {
      src[i * 4 + 0] = 51;
      src[i * 4 + 1] = 102;
      src[i * 4 + 2] = 153;
      src[i * 4 + 3] = 204;
    }
    BevelMipPyramid p;
    ASSERT_TRUE(p.build_from_bottom_up(src.data(), W, H, IMAGE_DATA_TYPE_BYTE4, false, false, tile_size));
    EXPECT_EQ(p.pixel_bytes(), 4u);
    std::vector<uint8_t> tile(68 * 68 * 4);
    ASSERT_TRUE(p.read_tile(0, 0, 0, 64, 64, 4, 68 * 4, 2, EXTENSION_EXTEND, tile.data()));
    const uint8_t *c = &tile[(2 * 68 + 2) * 4];
    EXPECT_EQ(c[0], 51);
    EXPECT_EQ(c[1], 102);
    EXPECT_EQ(c[2], 153);
    EXPECT_EQ(c[3], 204);
    const float4 avg = p.average_color();
    EXPECT_NEAR(avg.x, 51.0f / 255.0f, 1e-4f);
    EXPECT_NEAR(avg.y, 102.0f / 255.0f, 1e-4f);
    EXPECT_NEAR(avg.z, 153.0f / 255.0f, 1e-4f);
    EXPECT_NEAR(avg.w, 204.0f / 255.0f, 1e-4f);
  }

  /* 4c. IMAGE_DATA_TYPE_HALF. */
  {
    std::vector<half> src(size_t(W) * H, float_to_half_image(2.5f));
    BevelMipPyramid p;
    ASSERT_TRUE(p.build_from_bottom_up(reinterpret_cast<const uint8_t *>(src.data()),
                                       W,
                                       H,
                                       IMAGE_DATA_TYPE_HALF,
                                       false,
                                       false,
                                       tile_size));
    EXPECT_EQ(p.pixel_bytes(), sizeof(half));
    std::vector<half> tile(68 * 68);
    ASSERT_TRUE(p.read_tile(1,
                            0,
                            0,
                            64,
                            64,
                            sizeof(half),
                            68 * sizeof(half),
                            2,
                            EXTENSION_EXTEND,
                            reinterpret_cast<uint8_t *>(tile.data())));
    EXPECT_NEAR(half_to_float_image(tile[2 * 68 + 2]), 2.5f, 1e-3f);
    const float4 avg = p.average_color();
    EXPECT_NEAR(avg.x, 2.5f, 1e-3f);
    EXPECT_NEAR(avg.y, 2.5f, 1e-3f);
    EXPECT_NEAR(avg.z, 2.5f, 1e-3f);
    EXPECT_FLOAT_EQ(avg.w, 1.0f);
  }

  /* 4d. IMAGE_DATA_TYPE_HALF4 (including large HDR values clamped safely within HALF_MAX). */
  {
    std::vector<half4> src(size_t(W) * H);
    const half4 hdr = {float_to_half_image(65504.0f),
                       float_to_half_image(-12.25f),
                       float_to_half_image(0.75f),
                       float_to_half_image(1.0f)};
    std::fill(src.begin(), src.end(), hdr);
    BevelMipPyramid p;
    ASSERT_TRUE(p.build_from_bottom_up(reinterpret_cast<const uint8_t *>(src.data()),
                                       W,
                                       H,
                                       IMAGE_DATA_TYPE_HALF4,
                                       false,
                                       false,
                                       tile_size));
    EXPECT_EQ(p.pixel_bytes(), sizeof(half4));
    std::vector<half4> tile(68 * 68);
    ASSERT_TRUE(p.read_tile(1,
                            0,
                            0,
                            64,
                            64,
                            sizeof(half4),
                            68 * sizeof(half4),
                            2,
                            EXTENSION_EXTEND,
                            reinterpret_cast<uint8_t *>(tile.data())));
    const half4 got = tile[2 * 68 + 2];
    EXPECT_TRUE(half_is_finite(got.x));
    EXPECT_NEAR(half_to_float_image(got.x), 65504.0f, 32.0f);
    EXPECT_NEAR(half_to_float_image(got.y), -12.25f, 1e-2f);
    EXPECT_NEAR(half_to_float_image(got.z), 0.75f, 1e-3f);
    EXPECT_NEAR(half_to_float_image(got.w), 1.0f, 1e-3f);
    const float4 avg = p.average_color();
    EXPECT_NEAR(avg.x, 65504.0f, 32.0f);
    EXPECT_NEAR(avg.y, -12.25f, 1e-2f);
    EXPECT_NEAR(avg.z, 0.75f, 1e-3f);
    EXPECT_NEAR(avg.w, 1.0f, 1e-3f);
  }

  /* 4e. IMAGE_DATA_TYPE_FLOAT. */
  {
    std::vector<float> src(size_t(W) * H, 3.25f);
    BevelMipPyramid p;
    ASSERT_TRUE(p.build_from_bottom_up(reinterpret_cast<const uint8_t *>(src.data()),
                                       W,
                                       H,
                                       IMAGE_DATA_TYPE_FLOAT,
                                       false,
                                       false,
                                       tile_size));
    EXPECT_EQ(p.pixel_bytes(), sizeof(float));
    std::vector<float> tile(68 * 68);
    ASSERT_TRUE(p.read_tile(1,
                            0,
                            0,
                            64,
                            64,
                            sizeof(float),
                            68 * sizeof(float),
                            2,
                            EXTENSION_EXTEND,
                            reinterpret_cast<uint8_t *>(tile.data())));
    EXPECT_FLOAT_EQ(tile[2 * 68 + 2], 3.25f);
    const float4 avg = p.average_color();
    EXPECT_FLOAT_EQ(avg.x, 3.25f);
    EXPECT_FLOAT_EQ(avg.y, 3.25f);
    EXPECT_FLOAT_EQ(avg.z, 3.25f);
    EXPECT_FLOAT_EQ(avg.w, 1.0f);
  }

  /* 4f. IMAGE_DATA_TYPE_FLOAT4. */
  {
    std::vector<float4> src(size_t(W) * H, make_float4(1.25f, 2.5f, 3.75f, 0.5f));
    BevelMipPyramid p;
    ASSERT_TRUE(p.build_from_bottom_up(reinterpret_cast<const uint8_t *>(src.data()),
                                       W,
                                       H,
                                       IMAGE_DATA_TYPE_FLOAT4,
                                       false,
                                       false,
                                       tile_size));
    EXPECT_EQ(p.pixel_bytes(), sizeof(float) * 4);
    std::vector<float4> tile(68 * 68);
    ASSERT_TRUE(p.read_tile(1,
                            0,
                            0,
                            64,
                            64,
                            sizeof(float) * 4,
                            68 * sizeof(float) * 4,
                            2,
                            EXTENSION_EXTEND,
                            reinterpret_cast<uint8_t *>(tile.data())));
    const float4 got = tile[2 * 68 + 2];
    EXPECT_FLOAT_EQ(got.x, 1.25f);
    EXPECT_FLOAT_EQ(got.y, 2.5f);
    EXPECT_FLOAT_EQ(got.z, 3.75f);
    EXPECT_FLOAT_EQ(got.w, 0.5f);
    const float4 avg = p.average_color();
    EXPECT_FLOAT_EQ(avg.x, 1.25f);
    EXPECT_FLOAT_EQ(avg.y, 2.5f);
    EXPECT_FLOAT_EQ(avg.z, 3.75f);
    EXPECT_FLOAT_EQ(avg.w, 0.5f);
  }

  /* 4g. Invalid inputs and unsupported types cleanly return false. */
  {
    BevelMipPyramid p;
    uint8_t dummy[16] = {};
    EXPECT_FALSE(p.build_from_bottom_up(nullptr, 64, 64, IMAGE_DATA_TYPE_BYTE4, false, false, 64));
    EXPECT_FALSE(p.build_from_bottom_up(dummy, 0, 64, IMAGE_DATA_TYPE_BYTE4, false, false, 64));
    EXPECT_FALSE(p.build_from_bottom_up(dummy, 64, 64, IMAGE_DATA_TYPE_BYTE4, false, false, 48));
    EXPECT_FALSE(p.build_from_bottom_up(dummy, 64, 64, IMAGE_DATA_TYPE_USHORT4, false, false, 64));
    EXPECT_FALSE(p.build_from_bottom_up(dummy, 64, 64, IMAGE_DATA_TYPE_NANOVDB_FLOAT, false, false, 64));
    EXPECT_TRUE(p.empty());
  }
}

/* 5. `read_tile` padded border wrap exactness for all 4 ExtensionTypes + exact OIIO layout parity,
 *    including partial edge tiles, atlas row stride, non-packed x_stride, and concurrent reads. */
TEST(BevelMipPyramid, ReadTileBorderExtensionsAndOIIOLayoutParity)
{
  /* 130x130 image with tile_size = 64 produces 3x3 tiles:
   *   - corner (0, 0), full 64x64
   *   - interior (64, 64), full 64x64 (hits interior bulk memcpy fast-path!)
   *   - right/bottom partial edge tiles (128, 0), (0, 128), (128, 128) with w=2 or h=2. */
  const int W = 130;
  const int H = 130;
  const int tile_size = 64;
  const int padding = KERNEL_IMAGE_TEX_PADDING;
  const int px_bytes = 4;

  std::vector<uint8_t> bottom_up(size_t(W) * H * px_bytes);
  for (int y = 0; y < H; y++) {
    for (int x = 0; x < W; x++) {
      encode_xy_rgba8(x, y, &bottom_up[(size_t(y) * W + x) * px_bytes]);
    }
  }

  BevelMipPyramid pyramid;
  ASSERT_TRUE(pyramid.build_from_bottom_up(
      bottom_up.data(), W, H, IMAGE_DATA_TYPE_BYTE4, false, false, tile_size));

  const uint8_t *mip0 = pyramid.level(0).pixels.data();
  const ExtensionType extensions[] = {
      EXTENSION_REPEAT, EXTENSION_EXTEND, EXTENSION_MIRROR, EXTENSION_CLIP};

  /* Simulate an ImageCache pooled tile atlas row (4 slots wide -> y_stride > tile_size_padded). */
  const int atlas_slots = 4;
  const int tile_padded = tile_size + 2 * padding;
  const int atlas_w = atlas_slots * tile_padded;
  const int64_t x_stride = px_bytes;
  const int64_t y_stride = int64_t(atlas_w) * px_bytes;
  const int slot_index = 2;

  std::vector<uint8_t> got_atlas(size_t(atlas_w) * tile_padded * px_bytes);
  std::vector<uint8_t> ref_atlas(size_t(atlas_w) * tile_padded * px_bytes);

  for (const ExtensionType ext : extensions) {
    for (int ty = 0; ty < H; ty += tile_size) {
      for (int tx = 0; tx < W; tx += tile_size) {
        const int tw = std::min(tile_size, W - tx);
        const int th = std::min(tile_size, H - ty);

        std::fill(got_atlas.begin(), got_atlas.end(), uint8_t(0xAA));
        std::fill(ref_atlas.begin(), ref_atlas.end(), uint8_t(0xAA));

        const int64_t slot_byte_offset = int64_t(slot_index) * tile_padded * px_bytes;
        uint8_t *got_ptr = got_atlas.data() + slot_byte_offset;
        uint8_t *ref_ptr = ref_atlas.data() + slot_byte_offset;

        ASSERT_TRUE(pyramid.read_tile(
            0, tx, ty, tw, th, x_stride, y_stride, padding, ext, got_ptr))
            << "ext=" << ext << " tile=(" << tx << "," << ty << ")";

        reference_oiio_tile_layout(
            mip0, W, H, px_bytes, tx, ty, tw, th, x_stride, y_stride, padding, ext, ref_ptr);

        /* Entire atlas buffer must match byte-for-byte (also verifies no overwrite outside
         * the written `(tw + 2*padding) x (th + 2*padding)` rectangle!). */
        EXPECT_EQ(got_atlas, ref_atlas)
            << "ext=" << ext << " tile=(" << tx << "," << ty << ") size=" << tw << "x" << th;
      }
    }
  }

  /* Verify non-contiguous x_stride fallback matches reference verbatim as well. */
  {
    const int tw = 16;
    const int th = 16;
    const int64_t custom_x_stride = 8;
    const int64_t custom_y_stride = int64_t(tw + 2 * padding) * custom_x_stride;
    std::vector<uint8_t> got(size_t(th + 2 * padding) * size_t(custom_y_stride), uint8_t(0x5A));
    std::vector<uint8_t> ref(got.size(), uint8_t(0x5A));

    ASSERT_TRUE(pyramid.read_tile(
        0, 0, 0, tw, th, custom_x_stride, custom_y_stride, padding, EXTENSION_MIRROR, got.data()));
    reference_oiio_tile_layout(mip0,
                               W,
                               H,
                               px_bytes,
                               0,
                               0,
                               tw,
                               th,
                               custom_x_stride,
                               custom_y_stride,
                               padding,
                               EXTENSION_MIRROR,
                               ref.data());
    EXPECT_EQ(got, ref);
  }

  /* Verify bounds rejection on invalid arguments. */
  {
    std::vector<uint8_t> tmp(68 * 68 * 4);
    EXPECT_FALSE(pyramid.read_tile(-1, 0, 0, 64, 64, 4, 68 * 4, 2, EXTENSION_REPEAT, tmp.data()));
    EXPECT_FALSE(pyramid.read_tile(
        pyramid.num_levels(), 0, 0, 64, 64, 4, 68 * 4, 2, EXTENSION_REPEAT, tmp.data()));
    EXPECT_FALSE(pyramid.read_tile(0, 0, 0, 64, 64, 4, 68 * 4, 2, EXTENSION_REPEAT, nullptr));
    EXPECT_FALSE(pyramid.read_tile(0, 128, 0, 4, 64, 4, 68 * 4, 2, EXTENSION_REPEAT, tmp.data()));
    EXPECT_FALSE(pyramid.read_tile(0, 0, 0, 64, 64, 2, 68 * 4, 2, EXTENSION_REPEAT, tmp.data()));
  }

  /* Verify lock-free concurrent thread safety on `read_tile`. */
  {
    std::vector<uint8_t> expected(size_t(tile_padded) * tile_padded * px_bytes);
    ASSERT_TRUE(pyramid.read_tile(
        0, 64, 64, 64, 64, px_bytes, int64_t(tile_padded) * px_bytes, padding, EXTENSION_REPEAT, expected.data()));

    std::vector<std::thread> threads;
    std::atomic<int> failures{0};
    for (int t = 0; t < 4; t++) {
      threads.emplace_back([&]() {
        std::vector<uint8_t> local(expected.size());
        for (int iter = 0; iter < 32; iter++) {
          if (!pyramid.read_tile(0,
                                 64,
                                 64,
                                 64,
                                 64,
                                 px_bytes,
                                 int64_t(tile_padded) * px_bytes,
                                 padding,
                                 EXTENSION_REPEAT,
                                 local.data()) ||
              local != expected)
          {
            failures.fetch_add(1, std::memory_order_relaxed);
          }
        }
      });
    }
    for (std::thread &th : threads) {
      th.join();
    }
    EXPECT_EQ(failures.load(), 0);
  }
}

/* 6. Zero-copy move overload (`build_from_bottom_up(vector<uint8_t> &&, ...)`) steals mip 0
 *    with zero duplicate allocation, bounded peak guarded memory, and bit-exact parity across
 *    all 6 ImageDataTypes, sRGB/linear, even and odd dimensions. */
TEST(BevelMipPyramid, ZeroCopyMoveInPlaceYFlipBitExactAndBoundedPeak)
{
  struct Case {
    int w;
    int h;
    ImageDataType type;
    bool is_srgb;
    bool unassoc;
    size_t px_bytes;
  };

  const std::vector<Case> cases = {
      {256, 256, IMAGE_DATA_TYPE_BYTE, false, false, 1},
      {333, 217, IMAGE_DATA_TYPE_BYTE, true, false, 1},
      {256, 256, IMAGE_DATA_TYPE_BYTE4, false, false, 4},
      {333, 217, IMAGE_DATA_TYPE_BYTE4, true, true, 4},
      {130, 129, IMAGE_DATA_TYPE_HALF, false, false, sizeof(half)},
      {130, 129, IMAGE_DATA_TYPE_HALF4, false, false, sizeof(half4)},
      {131, 99, IMAGE_DATA_TYPE_FLOAT, false, false, sizeof(float)},
      {131, 99, IMAGE_DATA_TYPE_FLOAT4, false, false, sizeof(float4)},
  };

  for (const Case &c : cases) {
    const size_t num_pixels = size_t(c.w) * size_t(c.h);
    const size_t num_bytes = num_pixels * c.px_bytes;
    vector<uint8_t> src_ref(num_bytes);

    /* Fill deterministic varied pattern across rows & columns (valid floats/halfs/bytes). */
    if (c.type == IMAGE_DATA_TYPE_BYTE || c.type == IMAGE_DATA_TYPE_BYTE4) {
      for (size_t i = 0; i < num_bytes; i++) {
        src_ref[i] = uint8_t((i * 37u + (i >> 5) * 13u + 17u) & 0xFFu);
      }
    }
    else if (c.type == IMAGE_DATA_TYPE_HALF || c.type == IMAGE_DATA_TYPE_HALF4) {
      const size_t num_halfs = num_bytes / sizeof(half);
      half *dst_h = reinterpret_cast<half *>(src_ref.data());
      for (size_t i = 0; i < num_halfs; i++) {
        dst_h[i] = float_to_half_image(float((i * 29u) % 1000u) * 0.005f);
      }
    }
    else {
      const size_t num_floats = num_bytes / sizeof(float);
      float *dst_f = reinterpret_cast<float *>(src_ref.data());
      for (size_t i = 0; i < num_floats; i++) {
        dst_f[i] = float((i * 41u) % 1000u) * 0.004f;
      }
    }

    BevelMipPyramid ref_pyr;
    ASSERT_TRUE(ref_pyr.build_from_bottom_up(
        src_ref.data(), c.w, c.h, c.type, c.is_srgb, c.unassoc, 64));

    vector<uint8_t> movable = src_ref;
    const uint8_t *orig_ptr = movable.data();

    BevelMipPyramid move_pyr;
    ASSERT_TRUE(move_pyr.build_from_bottom_up(
        std::move(movable), c.w, c.h, c.type, c.is_srgb, c.unassoc, 64));

    /* Zero-copy proof: level 0 stole `movable`'s exact heap buffer without reallocating. */
    EXPECT_EQ(move_pyr.level(0).pixels.data(), orig_ptr)
        << "size=" << c.w << "x" << c.h << " type=" << int(c.type);
    EXPECT_EQ(move_pyr.num_levels(), ref_pyr.num_levels());
    EXPECT_EQ(move_pyr.memory_bytes(), ref_pyr.memory_bytes());
    EXPECT_FLOAT_EQ(move_pyr.average_color().x, ref_pyr.average_color().x);
    EXPECT_FLOAT_EQ(move_pyr.average_color().y, ref_pyr.average_color().y);
    EXPECT_FLOAT_EQ(move_pyr.average_color().z, ref_pyr.average_color().z);
    EXPECT_FLOAT_EQ(move_pyr.average_color().w, ref_pyr.average_color().w);

    for (int lvl = 0; lvl < ref_pyr.num_levels(); lvl++) {
      ASSERT_EQ(move_pyr.level(lvl).pixels.size(), ref_pyr.level(lvl).pixels.size());
      EXPECT_EQ(memcmp(move_pyr.level(lvl).pixels.data(),
                       ref_pyr.level(lvl).pixels.data(),
                       ref_pyr.level(lvl).pixels.size()),
                0)
          << "size=" << c.w << "x" << c.h << " type=" << int(c.type) << " lvl=" << lvl;
    }
  }

  /* Verify size-mismatch rejection on move overload. */
  {
    vector<uint8_t> bad_buf(100);
    BevelMipPyramid p;
    EXPECT_FALSE(p.build_from_bottom_up(
        std::move(bad_buf), 64, 64, IMAGE_DATA_TYPE_BYTE4, false, false, 64));
    EXPECT_TRUE(p.empty());
  }

  /* Bounded guarded-allocator peak memory check on a 1024x1024 FLOAT4 (16 MiB mip 0) build:
   * Zero-copy build needs only mip 0 + mips 1..N-1 (~1.333x = 21.33 MiB), whereas a copying build
   * would spike to >= 2.333x (~37.33 MiB). */
  {
    const int W = 1024;
    const int H = 1024;
    const size_t mip0_bytes = size_t(W) * size_t(H) * sizeof(float4);
    const size_t mem_before = util_guarded_get_mem_used();
    const size_t peak_before = util_guarded_get_mem_peak();

    vector<uint8_t> big_buf(mip0_bytes);
    const uint8_t *orig_ptr = big_buf.data();
    float *f = reinterpret_cast<float *>(big_buf.data());
    std::fill_n(f, size_t(W) * size_t(H) * 4, 0.5f);

    BevelMipPyramid pyr;
    ASSERT_TRUE(pyr.build_from_bottom_up(
        std::move(big_buf), W, H, IMAGE_DATA_TYPE_FLOAT4, false, false, 64));
    EXPECT_EQ(pyr.level(0).pixels.data(), orig_ptr);

    const size_t mem_after = util_guarded_get_mem_used();
    const size_t mem_peak = util_guarded_get_mem_peak();
    /* Exact resident delta must equal pyramid memory (mip 0 + mips 1..N-1 = ~1.333x). */
    EXPECT_GE(mem_after, mem_before);
    EXPECT_LE(mem_after - mem_before, pyr.memory_bytes() + 65536u);
    /* Peak must stay strictly below 2.0x mip0_bytes above `mem_before` (no duplicate mip 0
     * allocation!), respecting any higher high-water mark from earlier tests in the same process. */
    EXPECT_LE(mem_peak, std::max(peak_before, mem_before + mip0_bytes * 2u - 1u));
    if (peak_before < mem_before + mip0_bytes) {
      EXPECT_LT(mem_peak, mem_before + mip0_bytes * 2u);
    }
  }
}

/* 7. `min_miplevel > 0` frees unused top levels immediately while preserving bit-exact parity
 *    for all resident mip levels (`>= min_miplevel`) and `average_color()`. */
TEST(BevelMipPyramid, MinMiplevelDiscardsUnusedTopLevelsBitExact)
{
  const int W = 512;
  const int H = 512;
  const int tile_size = 64;
  const int min_miplevel = 2; /* Keep 128x128 (lvl 2) and 64x64 (lvl 3); drop 512 and 256. */

  vector<uint8_t> src(size_t(W) * size_t(H) * 4);
  for (size_t i = 0; i < src.size(); i++) {
    src[i] = uint8_t((i * 53u + 7u) & 0xFFu);
  }

  BevelMipPyramid full_pyr;
  ASSERT_TRUE(full_pyr.build_from_bottom_up(
      src.data(), W, H, IMAGE_DATA_TYPE_BYTE4, true, true, tile_size, 0));

  vector<uint8_t> movable = src;
  BevelMipPyramid trimmed_pyr;
  ASSERT_TRUE(trimmed_pyr.build_from_bottom_up(
      std::move(movable), W, H, IMAGE_DATA_TYPE_BYTE4, true, true, tile_size, min_miplevel));

  ASSERT_EQ(trimmed_pyr.num_levels(), full_pyr.num_levels());
  EXPECT_EQ(trimmed_pyr.min_miplevel(), min_miplevel);
  EXPECT_EQ(trimmed_pyr.width(), W);
  EXPECT_EQ(trimmed_pyr.height(), H);
  EXPECT_FLOAT_EQ(trimmed_pyr.average_color().x, full_pyr.average_color().x);
  EXPECT_FLOAT_EQ(trimmed_pyr.average_color().y, full_pyr.average_color().y);
  EXPECT_FLOAT_EQ(trimmed_pyr.average_color().z, full_pyr.average_color().z);
  EXPECT_FLOAT_EQ(trimmed_pyr.average_color().w, full_pyr.average_color().w);

  size_t expected_trimmed_bytes = 0;
  for (int lvl = 0; lvl < full_pyr.num_levels(); lvl++) {
    if (lvl < min_miplevel) {
      EXPECT_TRUE(trimmed_pyr.level(lvl).pixels.empty()) << "lvl=" << lvl;
      std::vector<uint8_t> tile(68 * 68 * 4);
      EXPECT_FALSE(trimmed_pyr.read_tile(
          lvl, 0, 0, 64, 64, 4, 68 * 4, 2, EXTENSION_REPEAT, tile.data()));
    }
    else {
      ASSERT_EQ(trimmed_pyr.level(lvl).pixels.size(), full_pyr.level(lvl).pixels.size());
      EXPECT_EQ(memcmp(trimmed_pyr.level(lvl).pixels.data(),
                       full_pyr.level(lvl).pixels.data(),
                       full_pyr.level(lvl).pixels.size()),
                0)
          << "lvl=" << lvl;
      expected_trimmed_bytes += full_pyr.level(lvl).pixels.size();

      std::vector<uint8_t> got_tile(68 * 68 * 4);
      std::vector<uint8_t> ref_tile(68 * 68 * 4);
      ASSERT_TRUE(trimmed_pyr.read_tile(
          lvl, 0, 0, 64, 64, 4, 68 * 4, 2, EXTENSION_REPEAT, got_tile.data()));
      ASSERT_TRUE(full_pyr.read_tile(
          lvl, 0, 0, 64, 64, 4, 68 * 4, 2, EXTENSION_REPEAT, ref_tile.data()));
      EXPECT_EQ(got_tile, ref_tile) << "lvl=" << lvl;
    }
  }
  EXPECT_EQ(trimmed_pyr.memory_bytes(), expected_trimmed_bytes);
  EXPECT_LT(trimmed_pyr.memory_bytes(), full_pyr.memory_bytes() / 10u);
}

CCL_NAMESPACE_END
