/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "DNA_image_types.h"

#include "scene/bevel_mip_pyramid.h" /* BEVEL: Phase 3C */
#include "scene/image_loader.h"
#include "scene/image_vdb.h"

#include "util/types.h"
#include "util/unique_ptr.h" /* BEVEL: Phase 3C */

struct Image;
struct ImageUser;

CCL_NAMESPACE_BEGIN

class BlenderImageLoader : public ImageLoader {
 public:
  BlenderImageLoader(blender::Image *b_image,
                     blender::ImageUser *b_iuser,
                     const int frame,
                     const int tile_number,
                     const bool is_preview_render);
  ~BlenderImageLoader() override; /* BEVEL: Phase 3C */

  bool load_metadata(ImageMetaData &metadata,
                     const ImageLoaderParams &params,
                     Progress &progress) override;
  bool load_pixels(const ImageMetaData &metadata, void *pixels) override;
  /* BEVEL: Phase 3C begin */
  bool load_pixels_tile(const ImageMetaData &metadata,
                        const int miplevel,
                        const int64_t x,
                        const int64_t y,
                        const int64_t w,
                        const int64_t h,
                        const int64_t x_stride,
                        const int64_t y_stride,
                        const int64_t padding,
                        const ExtensionType extension,
                        uint8_t *pixels) override;
  void cleanup() override;

  /* True for 2D still packed/generated/dirty images (excludes movies, sequences, viewers, UDIMs). */
  bool bevel_supports_packed_streaming() const override;

  /* Materialize an immutable top-down mip pyramid in host RAM from the conformed Blender image
   * pixels so `load_pixels_tile()` can stream tiles on demand. */
  bool bevel_materialize_mip_pyramid(const ImageMetaData &metadata,
                                     float4 &out_average_color,
                                     int tile_size = 64,
                                     int min_miplevel = 0) override;
  bool bevel_materialize_mip_pyramid(const ImageMetaData &metadata,
                                     int tile_size = 64,
                                     int min_miplevel = 0);

  bool bevel_has_mip_pyramid() const override;

  /* Explicitly release the host mip pyramid (e.g., on auto-evict park or destroy). */
  void bevel_free_mip_pyramid() override;

  bool bevel_is_packed_tiled() const
  {
    return bevel_packed_tiled_;
  }
  const BevelMipPyramid *bevel_mip_pyramid() const
  {
    return bevel_mip_pyramid_.get();
  }
  size_t bevel_mip_pyramid_memory_bytes() const;
  float4 bevel_mip_pyramid_average_color() const;
  int bevel_mip_pyramid_tile_size() const;
  /* BEVEL: Phase 3C end */
  string name() const override;
  bool equals(const ImageLoader &other) const override;

  int get_tile_number() const override;

  blender::Image *b_image;
  blender::ImageUser b_iuser;
  bool free_cache;
  uint64_t cached_update_count;
  /* BEVEL: BV-B9-2 begin */
  /* Set by an auto-evict park: the next `load_pixels` recomputes `free_cache` from Blender's
   * buffers as they are then, so a buffer loaded since (unsaved paint) is never freed. */
  bool bevel_reload_after_park = false;
  /* BEVEL: BV-B9-2 end */
  /* BEVEL: Phase 3C begin */
  unique_ptr<BevelMipPyramid> bevel_mip_pyramid_;
  bool bevel_packed_tiled_ = false;
  /* BEVEL: Phase 3C end */
};

CCL_NAMESPACE_END
