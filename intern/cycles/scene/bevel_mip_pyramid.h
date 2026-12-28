/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: Phase 3C -- In-memory mipmap pyramid for packed/generated image tile streaming.
 *
 * Stores top-down mip levels (matching Cycles tiled .tx files and `kernel_image_tile_map()`)
 * generated from a conformed bottom-up pixel buffer (`BlenderImageLoader::load_pixels()`).
 * After `build_from_bottom_up()` returns, `levels_` is immutable and `read_tile()` is
 * completely thread-safe and lock-free. */

#pragma once

#include <cstddef>
#include <cstdint>

#include "util/math_float4.h"
#include "util/types_float4.h"
#include "util/types_image.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class BevelMipPyramid {
 public:
  struct MipLevel {
    int width = 0;
    int height = 0;
    vector<uint8_t> pixels;
  };

  BevelMipPyramid() = default;
  ~BevelMipPyramid() = default;

  /* Ingest a conformed bottom-up pixel buffer (row 0 = v = 0, matching Blender ImBuf),
   * Y-flip into top-down mip 0 (row 0 = v = 1, matching .tx files and `kernel_image_tile_map`),
   * and build mip levels 1..N-1 stopping at the first level where
   * `mip_w <= tile_size && mip_h <= tile_size` (matching `ImageCache::load_image_tiled`).
   *
   * Supports all 6 Cycles 2D storage types:
   *   IMAGE_DATA_TYPE_BYTE, IMAGE_DATA_TYPE_BYTE4,
   *   IMAGE_DATA_TYPE_HALF, IMAGE_DATA_TYPE_HALF4,
   *   IMAGE_DATA_TYPE_FLOAT, IMAGE_DATA_TYPE_FLOAT4.
   *
   * `is_srgb` enables linear-light downsampling for BYTE/BYTE4 sRGB images with LUT decode/encode.
   * `unassociate_alpha` unassociates premultiplied alpha around sRGB<->linear conversion
   * (matching `util/image_maketx.cpp`, set to `!metadata.is_channel_packed`).
   *
   * Computes `average_color()` in scene-linear space from the coarsest mip level. */
  bool build_from_bottom_up(const uint8_t *src_bottom_up,
                            int width,
                            int height,
                            ImageDataType data_type,
                            bool is_srgb,
                            bool unassociate_alpha,
                            int tile_size = 64,
                            int min_miplevel = 0);

  /* Zero-copy overload: takes ownership of a conformed bottom-up pixel buffer (`size == width *
   * height * pixel_bytes`), Y-flips it in-place into top-down mip 0 with zero duplicate mip 0
   * allocation, and builds mips 1..N-1. When `min_miplevel > 0` (e.g. Simplify texture_limit),
   * top levels `< min_miplevel` are freed immediately after downsampling so unused full-res
   * levels are not kept resident in host RAM. */
  bool build_from_bottom_up(vector<uint8_t> &&src_bottom_up,
                            int width,
                            int height,
                            ImageDataType data_type,
                            bool is_srgb,
                            bool unassociate_alpha,
                            int tile_size = 64,
                            int min_miplevel = 0);

  /* Thread-safe, lock-free tile read from immutable `levels_[miplevel]`.
   * Matches `OIIOImageLoader::load_pixels_tile()` pointer & stride layout verbatim:
   *   - `dst_pixels` points to destination pixel (0, 0) of the padded tile buffer,
   *     corresponding to source texel `(x - padding, y - padding)` in `levels_[miplevel]`.
   *   - Center tile pixels `[0, w) x [0, h)` are written at
   *     `(padding + ix) * x_stride + (padding + iy) * y_stride`.
   *   - Total written destination rectangle is `(w + 2 * padding) x (h + 2 * padding)`.
   *   - Out-of-bounds border texels follow `extension` (REPEAT, EXTEND, MIRROR, CLIP). */
  bool read_tile(int miplevel,
                 int x,
                 int y,
                 int w,
                 int h,
                 int64_t x_stride,
                 int64_t y_stride,
                 int padding,
                 ExtensionType extension,
                 uint8_t *dst_pixels) const;

  void clear();

  bool empty() const
  {
    return levels_.empty();
  }
  int num_levels() const
  {
    return int(levels_.size());
  }
  int tile_size() const
  {
    return tile_size_;
  }
  int min_miplevel() const
  {
    return min_miplevel_;
  }
  int width() const
  {
    return levels_.empty() ? 0 : levels_[0].width;
  }
  int height() const
  {
    return levels_.empty() ? 0 : levels_[0].height;
  }
  ImageDataType data_type() const
  {
    return data_type_;
  }
  size_t pixel_bytes() const
  {
    return pixel_bytes_;
  }
  float4 average_color() const
  {
    return average_color_;
  }
  size_t memory_bytes() const
  {
    return memory_bytes_;
  }

  const MipLevel &level(const int miplevel) const
  {
    return levels_[miplevel];
  }

 private:
  bool build_from_top_down_mip0(int width,
                                int height,
                                ImageDataType data_type,
                                size_t px_bytes,
                                bool is_srgb,
                                bool unassociate_alpha,
                                int tile_size,
                                int min_miplevel);

  vector<MipLevel> levels_;
  ImageDataType data_type_ = IMAGE_DATA_NUM_TYPES;
  size_t pixel_bytes_ = 0;
  int tile_size_ = 0;
  int min_miplevel_ = 0;
  float4 average_color_ = zero_float4();
  size_t memory_bytes_ = 0;
};

CCL_NAMESPACE_END
