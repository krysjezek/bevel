/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <algorithm>
#include <climits> /* BEVEL: Phase 3C */

#include "DNA_image_types.h"

#include "IMB_imbuf_types.hh"

#include "BKE_image.hh"
#include "BKE_main.hh"              /* BEVEL: BV-B9-2 */
#include "BLI_listbase_iterator.hh" /* BEVEL: BV-B9-2 */

#include "blender/image.h"
#include "blender/session.h"

#include "scene/bevel_image_dedupe.h" /* BEVEL: BV-SYNC-OVERLAP */

#include "util/colorspace.h"    /* BEVEL: BV-P1-1 */
#include "util/half.h"
#include "util/log.h"           /* BEVEL: BV-B9-2 */
#include "util/set.h"           /* BEVEL: BV-B9-2 */
#include "util/types_float4.h"

CCL_NAMESPACE_BEGIN

/* Packed Images */

BlenderImageLoader::BlenderImageLoader(blender::Image *b_image,
                                       blender::ImageUser *b_iuser,
                                       const int frame,
                                       const int tile_number,
                                       const bool is_preview_render)
    : b_image(b_image),
      b_iuser(*b_iuser),
      /* Don't free cache for preview render to avoid race condition from #93560, to be fixed
       * properly later as we are close to release. */
      free_cache(!is_preview_render && !BKE_image_has_loaded_ibuf(b_image)),
      cached_update_count(b_image->runtime->update_count)
{
  this->b_iuser.framenr = frame;
  if (b_image->source != blender::IMA_SRC_TILED) {
    /* Image sequences currently not supported by this image loader. */
    assert(b_image->source != blender::IMA_SRC_SEQUENCE);
  }
  else {
    /* Set UDIM tile, each can have different resolution. */
    this->b_iuser.tile = tile_number;
  }
}

/* BEVEL: Phase 3C begin */
BlenderImageLoader::~BlenderImageLoader()
{
  bevel_free_mip_pyramid();
}
/* BEVEL: Phase 3C end */

bool BlenderImageLoader::load_metadata(ImageMetaData &metadata,
                                       const ImageLoaderParams &params,
                                       Progress & /*progress*/)
{
  bool is_float = false;
  bool is_data = false;
  /* BEVEL: BV-P1-1 begin */
  bool bevel_gray_opaque = false;
  /* BEVEL: BV-P1-1 end */

  {
    void *lock;
    blender::ImBuf *ibuf = BKE_image_acquire_ibuf(b_image, &b_iuser, &lock);
    if (ibuf) {
      is_float = ibuf->float_data() != nullptr;
      is_data = ibuf->colorspace_is_data();
      metadata.width = ibuf->x;
      metadata.height = ibuf->y;
      metadata.channels = (is_float) ? ibuf->channels : 4;
      metadata.is_unassociated_alpha = !is_float;

      /* BEVEL: BV-P1-1 begin */
      /* In Bevel mode, detect 8-bit packed/builtin images whose pixels are all strictly grayscale
       * and opaque (R == G == B && A == 255) so they can be uploaded as 1-channel BYTE (4x smaller
       * VRAM, bit-identical sampling). Skip EXTENSION_CLIP because clip borders return alpha = 0
       * on BYTE4 vs alpha = 1 on 1-channel BYTE. */
      if (params.bevel_compact_grayscale && !is_float && ibuf->byte_data() && ibuf->x > 0 &&
          ibuf->y > 0 && params.extension != EXTENSION_CLIP)
      {
        const uint8_t *bytes = ibuf->byte_data();
        const size_t num_pixels = size_t(ibuf->x) * size_t(ibuf->y);
        /* BEVEL: BV-SYNC-OVERLAP: SSE2 vectorized opaque-grayscale scan. */
        bevel_gray_opaque = bevel_rgba8_is_opaque_grayscale(bytes, num_pixels);
      }
      /* BEVEL: BV-P1-1 end */
    }
    else {
      metadata.width = 0;
      metadata.height = 0;
      metadata.channels = 0;
    }
    BKE_image_release_ibuf(b_image, ibuf, lock);
  }

  if (is_float) {
    if (metadata.channels == 1) {
      metadata.type = IMAGE_DATA_TYPE_FLOAT;
    }
    else {
      metadata.channels = 4;
      metadata.type = IMAGE_DATA_TYPE_FLOAT4;
    }

    /* Float images are already converted on the Blender side,
     * no need to do anything in Cycles. */
    metadata.colorspace = (is_data) ? u_colorspace_data : u_colorspace_scene_linear;
  }
  else {
    /* In some cases (e.g. #94135), the colorspace setting in Blender gets updated as part of the
     * metadata queries in this function, so update the colorspace setting here. */
    metadata.colorspace = (is_data) ? u_colorspace_data :
                                      ustring(b_image->colorspace_settings.name);
    metadata.type = IMAGE_DATA_TYPE_BYTE4;

    /* BEVEL: BV-P1-1 begin */
    /* Only collapse to 1-channel BYTE when the resolved colorspace stays 8-bit without a 3-channel
     * OCIO transform in `ImageMetaData::finalize()` / `conform_pixels()` (Non-Color, scene linear,
     * or scene-linear sRGB), keeping non-sRGB/ACEScg/DisplayP3 spaces untouched. */
    if (bevel_gray_opaque) {
      const ustring known_colorspace =
          is_data ? u_colorspace_data :
                    ColorSpaceManager::detect_known_colorspace(
                        metadata.colorspace,
                        metadata.colorspace_file_hint.c_str(),
                        metadata.colorspace_file_format,
                        false);
      if (known_colorspace == u_colorspace_data ||
          known_colorspace == u_colorspace_scene_linear ||
          known_colorspace == u_colorspace_scene_linear_srgb)
      {
        metadata.channels = 1;
        metadata.type = IMAGE_DATA_TYPE_BYTE;
        metadata.is_unassociated_alpha = false;
      }
    }
    /* BEVEL: BV-P1-1 end */
  }

  return true;
}

static void load_float_pixels(const blender::ImBuf *ibuf,
                              const ImageMetaData &metadata,
                              float *out_pixels)
{
  const size_t num_pixels = ((size_t)metadata.width) * metadata.height;
  const int out_channels = metadata.channels;
  const int in_channels = ibuf->channels;
  const float *in_pixels = ibuf->float_data();

  if (in_pixels && out_channels == in_channels) {
    /* Straight copy pixel data. */
    memcpy(out_pixels, in_pixels, num_pixels * out_channels * sizeof(float));
  }
  else if (in_pixels && out_channels == 4) {
    /* Fill channels to 4. */
    float *out_pixel = out_pixels;
    const float *in_pixel = in_pixels;
    for (size_t i = 0; i < num_pixels; i++) {
      out_pixel[0] = in_pixel[0];
      out_pixel[1] = (in_channels >= 2) ? in_pixel[1] : 0.0f;
      out_pixel[2] = (in_channels >= 3) ? in_pixel[2] : 0.0f;
      out_pixel[3] = (in_channels >= 4) ? in_pixel[3] : 1.0f;
      out_pixel += out_channels;
      in_pixel += in_channels;
    }
  }
  else {
    /* Missing or invalid pixel data. */
    if (out_channels == 1) {
      std::fill(out_pixels, out_pixels + num_pixels, 0.0f);
    }
    else {
      std::fill((float4 *)out_pixels,
                (float4 *)out_pixels + num_pixels,
                make_float4(1.0f, 0.0f, 1.0f, 1.0f));
    }
  }
}

static void load_half_pixels(const blender::ImBuf *ibuf,
                             const ImageMetaData &metadata,
                             half *out_pixels)
{
  /* Half float. Blender does not have a half type, but in some cases
   * we up-sample byte to half to avoid precision loss for colorspace
   * conversion. */
  const size_t num_pixels = ((size_t)metadata.width) * metadata.height;
  const int out_channels = metadata.channels;
  const int in_channels = 4; /* BEVEL: BV-P1-1 */
  const uchar *in_pixels = ibuf->byte_data();

  if (in_pixels) {
    /* Convert uchar to half. */
    const uchar *in_pixel = in_pixels;
    half *out_pixel = out_pixels;
    /* BEVEL: BV-P1-1 begin */
    for (size_t i = 0; i < num_pixels; i++, in_pixel += in_channels, out_pixel += out_channels) {
      for (int c = 0; c < out_channels; c++) {
        out_pixel[c] = float_to_half_image(
            util_image_cast_to_float((c < in_channels) ? in_pixel[c] : uchar(255)));
      }
    }
    /* BEVEL: BV-P1-1 end */
  }
  else {
    /* Missing or invalid pixel data. */
    if (out_channels == 1) {
      std::fill(out_pixels, out_pixels + num_pixels, float_to_half_image(0.0f));
    }
    else {
      std::fill((half4 *)out_pixels,
                (half4 *)out_pixels + num_pixels,
                float4_to_half4_display(make_float4(1.0f, 0.0f, 1.0f, 1.0f)));
    }
  }
}

static void load_byte_pixels(const blender::ImBuf *ibuf,
                             const ImageMetaData &metadata,
                             uchar *out_pixels)
{
  const size_t num_pixels = ((size_t)metadata.width) * metadata.height;
  const int out_channels = metadata.channels;
  const int in_channels = 4;
  const uchar *in_pixels = ibuf->byte_data();

  if (in_pixels) {
    /* BEVEL: BV-P1-1 begin */
    if (out_channels == in_channels) {
      /* Straight copy pixel data. */
      memcpy(out_pixels, in_pixels, num_pixels * in_channels * sizeof(unsigned char));
    }
    else if (out_channels == 1) {
      /* Extract single channel (R == G == B for compacted grayscale images).
       * BEVEL: BV-SYNC-OVERLAP: SSE2 vectorized 16-pixel RGBA8 -> R8 pack. */
      bevel_rgba8_extract_red_channel(in_pixels, out_pixels, num_pixels);
    }
    else {
      const uchar *in_pixel = in_pixels;
      uchar *out_pixel = out_pixels;
      for (size_t i = 0; i < num_pixels; i++, in_pixel += in_channels, out_pixel += out_channels) {
        for (int c = 0; c < out_channels; c++) {
          out_pixel[c] = (c < in_channels) ? in_pixel[c] : uchar(255);
        }
      }
    }
    /* BEVEL: BV-P1-1 end */
  }
  else {
    /* Missing or invalid pixel data. */
    if (out_channels == 1) {
      std::fill(out_pixels, out_pixels + num_pixels, uchar(0));
    }
    else {
      std::fill(
          (uchar4 *)out_pixels, (uchar4 *)out_pixels + num_pixels, make_uchar4(255, 0, 255, 255));
    }
  }
}

bool BlenderImageLoader::load_pixels(const ImageMetaData &metadata, void *out_pixels)
{
  /* BEVEL: BV-B9-2 begin */
  /* First load after an auto-evict park (never a preview render). Here, not in `load_metadata`:
   * the reload keeps the metadata and skips it. Free Blender's buffers afterwards only if none is
   * loaded now, as decided at construction; a buffer loaded since may hold unsaved paint. */
  if (bevel_reload_after_park) {
    free_cache = !BKE_image_has_loaded_ibuf(b_image);
    bevel_reload_after_park = false;
  }
  /* BEVEL: BV-B9-2 end */
  void *lock;
  blender::ImBuf *ibuf = BKE_image_acquire_ibuf(b_image, &b_iuser, &lock);

  /* Image changed since we requested metadata, assume we'll get a signal to reload it later. */
  const bool mismatch = (ibuf == nullptr || ibuf->x != metadata.width ||
                         ibuf->y != metadata.height);

  if (!mismatch) {
    if (metadata.type == IMAGE_DATA_TYPE_FLOAT || metadata.type == IMAGE_DATA_TYPE_FLOAT4) {
      load_float_pixels(ibuf, metadata, (float *)out_pixels);
    }
    else if (metadata.type == IMAGE_DATA_TYPE_HALF || metadata.type == IMAGE_DATA_TYPE_HALF4) {
      load_half_pixels(ibuf, metadata, (half *)out_pixels);
    }
    else {
      load_byte_pixels(ibuf, metadata, (uchar *)out_pixels);
    }
  }

  BKE_image_release_ibuf(b_image, ibuf, lock);

  /* Free image buffers to save memory during render. */
  if (free_cache) {
    BKE_image_free_buffers_ex(b_image, true);
  }

  if (!mismatch) {
    metadata.conform_pixels(out_pixels);
  }

  return !mismatch;
}

/* BEVEL: Phase 3C begin */
bool BlenderImageLoader::bevel_supports_packed_streaming() const
{
  if (b_image == nullptr) {
    return false;
  }
  const blender::eImageSource source = blender::eImageSource(b_image->source);
  if (source != blender::IMA_SRC_FILE && source != blender::IMA_SRC_GENERATED) {
    return false;
  }
  const blender::eImageType type = blender::eImageType(b_image->type);
  if (type != blender::IMA_TYPE_IMAGE && type != blender::IMA_TYPE_UV_TEST) {
    return false;
  }
  return source == blender::IMA_SRC_GENERATED || BKE_image_has_packedfile(b_image) ||
         BKE_image_is_dirty(b_image);
}

bool BlenderImageLoader::bevel_materialize_mip_pyramid(const ImageMetaData &metadata,
                                                       float4 &out_average_color,
                                                       const int tile_size,
                                                       const int min_miplevel)
{
  bevel_free_mip_pyramid();
  out_average_color = zero_float4();

  if (!bevel_supports_packed_streaming()) {
    return false;
  }

  if (metadata.width <= 0 || metadata.height <= 0 || metadata.width > INT_MAX ||
      metadata.height > INT_MAX || tile_size < KERNEL_IMAGE_TEX_PADDING * 4 ||
      !is_power_of_two(size_t(tile_size)))
  {
    return false;
  }

  /* Match ImageMetaData::detect_tiles(): do not tile images smaller than one tile. */
  if (metadata.width < tile_size && metadata.height < tile_size) {
    return false;
  }

  switch (metadata.type) {
    case IMAGE_DATA_TYPE_BYTE:
    case IMAGE_DATA_TYPE_BYTE4:
    case IMAGE_DATA_TYPE_HALF:
    case IMAGE_DATA_TYPE_HALF4:
    case IMAGE_DATA_TYPE_FLOAT:
    case IMAGE_DATA_TYPE_FLOAT4:
      break;
    default:
      return false;
  }

  const size_t pixel_bytes = metadata.pixel_memory_size();
  if (pixel_bytes == 0) {
    return false;
  }

  const size_t num_bytes = size_t(metadata.width) * size_t(metadata.height) * pixel_bytes;
  vector<uint8_t> mip0_buf(num_bytes);

  /* Reuse BlenderImageLoader::load_pixels() verbatim: acquires ImBuf, extracts 1-ch grayscale
   * when BV-P1-1 compacted it, releases ImBuf, frees Blender's cache if `free_cache` is set,
   * and runs `metadata.conform_pixels()` exactly once. */
  if (!load_pixels(metadata, mip0_buf.data())) {
    return false;
  }

  /* Transfer `mip0_buf` into the pyramid zero-copy (in-place Y-flip, no duplicate mip 0 buffer). */
  unique_ptr<BevelMipPyramid> pyramid = make_unique<BevelMipPyramid>();
  if (!pyramid->build_from_bottom_up(std::move(mip0_buf),
                                     int(metadata.width),
                                     int(metadata.height),
                                     metadata.type,
                                     metadata.is_compressible_as_srgb,
                                     !metadata.is_channel_packed,
                                     tile_size,
                                     min_miplevel))
  {
    return false;
  }

  out_average_color = pyramid->average_color();
  bevel_mip_pyramid_ = std::move(pyramid);
  bevel_packed_tiled_ = true;
  return true;
}

bool BlenderImageLoader::bevel_materialize_mip_pyramid(const ImageMetaData &metadata,
                                                       const int tile_size,
                                                       const int min_miplevel)
{
  float4 ignored_average_color = zero_float4();
  return bevel_materialize_mip_pyramid(metadata, ignored_average_color, tile_size, min_miplevel);
}

bool BlenderImageLoader::bevel_has_mip_pyramid() const
{
  return bevel_packed_tiled_ && bevel_mip_pyramid_ != nullptr && !bevel_mip_pyramid_->empty();
}

bool BlenderImageLoader::load_pixels_tile(const ImageMetaData & /*metadata*/,
                                          const int miplevel,
                                          const int64_t x,
                                          const int64_t y,
                                          const int64_t w,
                                          const int64_t h,
                                          const int64_t x_stride,
                                          const int64_t y_stride,
                                          const int64_t padding,
                                          const ExtensionType extension,
                                          uint8_t *pixels)
{
  if (!bevel_packed_tiled_ || !bevel_mip_pyramid_) {
    return false;
  }
  return bevel_mip_pyramid_->read_tile(miplevel,
                                       int(x),
                                       int(y),
                                       int(w),
                                       int(h),
                                       x_stride,
                                       y_stride,
                                       int(padding),
                                       extension,
                                       pixels);
}

void BlenderImageLoader::cleanup()
{
  /* Intentionally keep `bevel_mip_pyramid_` alive across `cleanup()` so tiles can be streamed
   * on demand during rendering and Persistent Data frames. Use `bevel_free_mip_pyramid()` for
   * explicit park/destroy cleanup. */
}

void BlenderImageLoader::bevel_free_mip_pyramid()
{
  bevel_packed_tiled_ = false;
  if (bevel_mip_pyramid_) {
    bevel_mip_pyramid_->clear();
    bevel_mip_pyramid_.reset();
  }
}

size_t BlenderImageLoader::bevel_mip_pyramid_memory_bytes() const
{
  return bevel_mip_pyramid_ ? bevel_mip_pyramid_->memory_bytes() : 0;
}

float4 BlenderImageLoader::bevel_mip_pyramid_average_color() const
{
  return bevel_mip_pyramid_ ? bevel_mip_pyramid_->average_color() : zero_float4();
}

int BlenderImageLoader::bevel_mip_pyramid_tile_size() const
{
  return bevel_mip_pyramid_ ? bevel_mip_pyramid_->tile_size() : 0;
}
/* BEVEL: Phase 3C end */

string BlenderImageLoader::name() const
{
  return b_image->id.name + 2;
}

bool BlenderImageLoader::equals(const ImageLoader &other) const
{
  const BlenderImageLoader &other_loader = (const BlenderImageLoader &)other;
  return b_image == other_loader.b_image && b_iuser.framenr == other_loader.b_iuser.framenr &&
         b_iuser.tile == other_loader.b_iuser.tile &&
         cached_update_count == other_loader.cached_update_count;
}

int BlenderImageLoader::get_tile_number() const
{
  return b_iuser.tile;
}

void BlenderSession::builtin_images_load()
{
  /* Force builtin images to be loaded along with Blender data sync. This
   * is needed because we may be reading from depsgraph evaluated data which
   * can be freed by Blender before Cycles reads it.
   *
   * TODO: the assumption that no further access to builtin image data will
   * happen is really weak, and likely to break in the future. We should find
   * a better solution to hand over the data directly to the image manager
   * instead of through callbacks whose timing is difficult to control. */
  ImageManager *manager = session->scene->image_manager.get();
  Device *device = session->device.get();
  /* BEVEL: BV-B9-2 begin */
  /* After an auto-evict park: a parked Blender-loader image whose Blender image is no longer in
   * Main (deleted, purged, re-read by undo) must never be loaded. Nothing is built
   * while nothing is parked (Stock mode and switches off allocate nothing). */
  if (manager->bevel_any_parked()) {
    std::unordered_set<const blender::Image *> live;
    bool live_built = false;
    manager->bevel_mark_dead_parked([&](const ImageLoader &loader) {
      const BlenderImageLoader *blender_loader = dynamic_cast<const BlenderImageLoader *>(&loader);
      if (blender_loader == nullptr) {
        return true;
      }
      if (!live_built) {
        for (blender::Image &b_image : b_data->images) {
          live.insert(&b_image);
        }
        live_built = true;
      }
      return live.count(blender_loader->b_image) != 0;
    });
  }
  /* BEVEL: BV-B9-2 end */
  manager->device_load_builtin(device, session->scene.get(), session->progress);
}

CCL_NAMESPACE_END
