/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <cmath>

#include "integrator/path_trace_tile.h"
#include "integrator/pass_accessor_cpu.h"
#include "integrator/path_trace.h"

#include "scene/pass.h"
#include "session/buffers.h"

#include "util/math_base.h"
#include "util/tbb.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

PathTraceTile::PathTraceTile(PathTrace &path_trace)
    : OutputDriver::Tile(path_trace.get_render_tile_offset(),
                         path_trace.get_render_tile_size(),
                         path_trace.get_render_size(),
                         path_trace.get_render_tile_params().layer,
                         path_trace.get_render_tile_params().view),
      path_trace_(path_trace),
      copied_from_device_(false)
{
}

bool PathTraceTile::get_pass_pixels(const string_view pass_name,
                                    const int num_channels,
                                    float *pixels) const
{
  /* NOTE: The code relies on a fact that session is fully update and no scene/buffer modification
   * is happening while this function runs. */

  if (!copied_from_device_) {
    /* Copy from device on demand. */
    path_trace_.copy_render_tile_from_device();
    copied_from_device_ = true;
  }

  const BufferParams &buffer_params = path_trace_.get_render_tile_params();

  const BufferPass *pass = buffer_params.find_pass(pass_name);
  if (pass == nullptr) {
    return false;
  }

  const bool has_denoised_result = path_trace_.has_denoised_result() ||
                                   is_volume_guiding_pass(pass->type);
  if (pass->mode == PassMode::DENOISED && !has_denoised_result) {
    pass = buffer_params.find_pass(pass->type);
    if (pass == nullptr) {
      /* Happens when denoised result pass is requested but is never written by the kernel. */
      return false;
    }
  }

  pass = buffer_params.get_actual_display_pass(pass);
  if (pass == nullptr) {
    /* Happens when interactive session changes display pass but render
     * buffer does not contain it yet. */
    return false;
  }

  const float exposure = buffer_params.exposure;
  const int num_samples = path_trace_.get_num_render_tile_samples();

  PassAccessor::PassAccessInfo pass_access_info(*pass);
  pass_access_info.use_approximate_shadow_catcher = buffer_params.use_approximate_shadow_catcher;
  pass_access_info.use_approximate_shadow_catcher_background =
      pass_access_info.use_approximate_shadow_catcher && !buffer_params.use_transparent_background;
  /* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE begin */
  if (pass->mode == PassMode::DENOISED && path_trace_.bevel_has_upscaled_result()) {
    /* Avoid using sample count or noisy background passes to filter an upscaled denoised pass,
     * since non-denoised passes live at the lower input resolution. */
    pass_access_info.use_sample_count = false;
    pass_access_info.use_approximate_shadow_catcher_background = false;
  }

  const BufferParams &low_params = path_trace_.get_effective_big_tile_params();
  if (pass->mode == PassMode::NOISY && pixels != nullptr && num_channels > 0 &&
      low_params.window_width > 0 && low_params.window_height > 0 &&
      buffer_params.window_width > 0 && buffer_params.window_height > 0 &&
      (low_params.window_width != buffer_params.window_width ||
       low_params.window_height != buffer_params.window_height))
  {
    /* Non-denoised passes (Noisy Image, Depth, Mist, Cryptomatte, Diffuse, Normal, etc.) were
     * traced at `low_params` resolution. Read them at `low_params` stride and upscale cleanly to
     * full-res `pixels` so no AOV reads wrong strides or corrupts output. */
    const int src_w = low_params.window_width;
    const int src_h = low_params.window_height;
    const int dst_w = buffer_params.window_width;
    const int dst_h = buffer_params.window_height;
    const size_t src_buf_pixels = max(size_t(src_w) * size_t(src_h),
                                      size_t(low_params.width) * size_t(low_params.height));
    vector<float> low_pixels(src_buf_pixels * size_t(num_channels), 0.0f);

    const PassAccessorCPU pass_accessor(pass_access_info, exposure, num_samples);
    const PassAccessor::Destination low_destination(low_pixels.data(), num_channels);
    if (!path_trace_.bevel_get_effective_render_tile_pixels(pass_accessor, low_destination)) {
      return false;
    }

    const bool is_motion_pass = (pass->type == PASS_MOTION);
    const bool is_backward_motion_pass = (pass->type == PASS_DENOISING_BACKWARD_MOTION);
    const bool use_nearest = (pass->type == PASS_CRYPTOMATTE || pass->type == PASS_OBJECT_ID ||
                              pass->type == PASS_MATERIAL_ID || pass->type == PASS_DEPTH ||
                              pass->type == PASS_DENOISING_DEPTH || is_motion_pass ||
                              is_backward_motion_pass);
    const int low_full_w = (low_params.full_width > 0) ? low_params.full_width : src_w;
    const int low_full_h = (low_params.full_height > 0) ? low_params.full_height : src_h;
    const int full_w = (buffer_params.full_width > 0) ? buffer_params.full_width : dst_w;
    const int full_h = (buffer_params.full_height > 0) ? buffer_params.full_height : dst_h;
    const int low_origin_x = low_params.full_x + low_params.window_x;
    const int low_origin_y = low_params.full_y + low_params.window_y;
    const int full_origin_x = buffer_params.full_x + buffer_params.window_x;
    const int full_origin_y = buffer_params.full_y + buffer_params.window_y;
    const float scale_x = float(low_full_w) / float(full_w);
    const float scale_y = float(low_full_h) / float(full_h);
    const float inv_scale_x = float(full_w) / float(low_full_w);
    const float inv_scale_y = float(full_h) / float(low_full_h);
    float chan_scale[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    if (is_motion_pass) {
      /* PASS_MOTION encodes (prev_dx, prev_dy, next_dx, next_dy) in rendered raster pixels:
       * rescale X components (0, 2) by full_w / low_full_w and Y components (1, 3) by
       * full_h / low_full_h so output motion vectors match full resolution. */
      chan_scale[0] = inv_scale_x;
      chan_scale[1] = inv_scale_y;
      chan_scale[2] = inv_scale_x;
      chan_scale[3] = inv_scale_y;
    }
    else if (is_backward_motion_pass) {
      /* PASS_DENOISING_BACKWARD_MOTION encodes (prev_dx, prev_dy, linear_depth_delta). */
      chan_scale[0] = inv_scale_x;
      chan_scale[1] = inv_scale_y;
    }

    parallel_for(0, dst_h, [&](const int y) {
      const float sy = (float(full_origin_y + y) + 0.5f) * scale_y - float(low_origin_y) - 0.5f;
      float *dst_row = pixels + (int64_t(y) * dst_w) * num_channels;

      if (use_nearest) {
        const int iy = clamp(int(std::floor(sy + 0.5f)), 0, src_h - 1);
        const float *src_row = low_pixels.data() + (int64_t(iy) * src_w) * num_channels;
        for (int x = 0; x < dst_w; ++x) {
          const float sx = (float(full_origin_x + x) + 0.5f) * scale_x - float(low_origin_x) -
                           0.5f;
          const int ix = clamp(int(std::floor(sx + 0.5f)), 0, src_w - 1);
          const float *src_px = src_row + int64_t(ix) * num_channels;
          float *dst_px = dst_row + int64_t(x) * num_channels;
          for (int c = 0; c < num_channels; ++c) {
            const float s = (c < 4) ? chan_scale[c] : 1.0f;
            dst_px[c] = src_px[c] * s;
          }
        }
      }
      else {
        const float sy_c = clamp(sy, 0.0f, float(src_h - 1));
        const int y0 = clamp(int(std::floor(sy_c)), 0, src_h - 1);
        const int y1 = min(y0 + 1, src_h - 1);
        const float ty = sy_c - float(y0);
        const float wy0 = 1.0f - ty;
        const float wy1 = ty;
        const float *src_row0 = low_pixels.data() + (int64_t(y0) * src_w) * num_channels;
        const float *src_row1 = low_pixels.data() + (int64_t(y1) * src_w) * num_channels;
        for (int x = 0; x < dst_w; ++x) {
          const float sx = (float(full_origin_x + x) + 0.5f) * scale_x - float(low_origin_x) -
                           0.5f;
          const float sx_c = clamp(sx, 0.0f, float(src_w - 1));
          const int x0 = clamp(int(std::floor(sx_c)), 0, src_w - 1);
          const int x1 = min(x0 + 1, src_w - 1);
          const float tx = sx_c - float(x0);
          const float wx0 = 1.0f - tx;
          const float wx1 = tx;

          const float *p00 = src_row0 + int64_t(x0) * num_channels;
          const float *p10 = src_row0 + int64_t(x1) * num_channels;
          const float *p01 = src_row1 + int64_t(x0) * num_channels;
          const float *p11 = src_row1 + int64_t(x1) * num_channels;
          float *dst_px = dst_row + int64_t(x) * num_channels;
          for (int c = 0; c < num_channels; ++c) {
            const float top = wx0 * p00[c] + wx1 * p10[c];
            const float bot = wx0 * p01[c] + wx1 * p11[c];
            dst_px[c] = wy0 * top + wy1 * bot;
          }
        }
      }
    });

    return true;
  }
  /* BEVEL: BV-OPTIX-UPSCALE2X / BV-SMART-UPSCALE end */

  const PassAccessorCPU pass_accessor(pass_access_info, exposure, num_samples);
  const PassAccessor::Destination destination(pixels, num_channels);

  return path_trace_.get_render_tile_pixels(pass_accessor, destination);
}

/* BEVEL: BV-PASS-FAST begin */
void PathTraceTile::get_passes_pixels(std::span<PassRequest> requests) const
{
  if (requests.empty()) {
    return;
  }

  if (!copied_from_device_) {
    /* Copy from device on demand once for all requested passes. */
    path_trace_.copy_render_tile_from_device();
    copied_from_device_ = true;
  }

  const BufferParams &buffer_params = path_trace_.get_render_tile_params();
  const BufferParams &low_params = path_trace_.get_effective_big_tile_params();
  const bool has_upscaled = path_trace_.bevel_has_upscaled_result();
  const bool has_low_res_mismatch =
      (low_params.window_width > 0 && low_params.window_height > 0 &&
       buffer_params.window_width > 0 && buffer_params.window_height > 0 &&
       (low_params.window_width != buffer_params.window_width ||
        low_params.window_height != buffer_params.window_height));
  const bool has_overscan = (buffer_params.window_width != buffer_params.width ||
                             buffer_params.window_height != buffer_params.height);

  const float exposure = buffer_params.exposure;
  const int num_samples = path_trace_.get_num_render_tile_samples();

  vector<PathTrace::BevelPassBatchItem> batch_items;
  batch_items.reserve(requests.size());
  vector<size_t> batch_request_indices;
  batch_request_indices.reserve(requests.size());

  for (size_t i = 0; i < requests.size(); ++i) {
    PassRequest &req = requests[i];
    req.ok = false;

    const BufferPass *pass = buffer_params.find_pass(req.pass_name);
    if (pass == nullptr) {
      continue;
    }

    const bool has_denoised_result = path_trace_.has_denoised_result() ||
                                     is_volume_guiding_pass(pass->type);
    if (pass->mode == PassMode::DENOISED && !has_denoised_result) {
      pass = buffer_params.find_pass(pass->type);
      if (pass == nullptr) {
        continue;
      }
    }

    pass = buffer_params.get_actual_display_pass(pass);
    if (pass == nullptr) {
      continue;
    }

    /* Fall back cleanly to `get_pass_pixels()` for BV-SMART-UPSCALE low-res NOISY upscaling or
     * overscan tiles. */
    const bool needs_low_res_upscale =
        (pass->mode == PassMode::NOISY && req.pixels != nullptr && req.num_channels > 0 &&
         has_low_res_mismatch);
    if (needs_low_res_upscale || has_overscan || req.pixels == nullptr || req.num_channels <= 0) {
      req.ok = get_pass_pixels(req.pass_name, req.num_channels, req.pixels);
      continue;
    }

    PassAccessor::PassAccessInfo pass_access_info(*pass);
    pass_access_info.use_approximate_shadow_catcher = buffer_params.use_approximate_shadow_catcher;
    pass_access_info.use_approximate_shadow_catcher_background =
        pass_access_info.use_approximate_shadow_catcher &&
        !buffer_params.use_transparent_background;
    if (pass->mode == PassMode::DENOISED && has_upscaled) {
      pass_access_info.use_sample_count = false;
      pass_access_info.use_approximate_shadow_catcher_background = false;
    }

    PathTrace::BevelPassBatchItem item;
    item.pass_access_info = pass_access_info;
    item.exposure = exposure;
    item.num_samples = num_samples;
    item.destination = PassAccessor::Destination(req.pixels, req.num_channels);
    batch_items.push_back(item);
    batch_request_indices.push_back(i);
  }

  if (batch_items.empty()) {
    return;
  }

  vector<uint8_t> batch_ok(batch_items.size(), 0);
  path_trace_.bevel_get_render_tile_passes(
      std::span<const PathTrace::BevelPassBatchItem>(batch_items.data(), batch_items.size()),
      std::span<uint8_t>(batch_ok.data(), batch_ok.size()));
  for (size_t j = 0; j < batch_request_indices.size(); ++j) {
    requests[batch_request_indices[j]].ok = (batch_ok[j] != 0);
  }
}
/* BEVEL: BV-PASS-FAST end */

bool PathTraceTile::set_pass_pixels(const string_view pass_name,
                                    const int num_channels,
                                    const float *pixels) const
{
  /* NOTE: The code relies on a fact that session is fully update and no scene/buffer modification
   * is happening while this function runs. */

  const BufferParams &buffer_params = path_trace_.get_render_tile_params();
  const BufferPass *pass = buffer_params.find_pass(pass_name);
  if (!pass) {
    return false;
  }
  if (pass->offset == PASS_UNUSED) {
    /* Happens when attempting to set pixels of a pass with compositing when baking. */
    return false;
  }

  const float exposure = buffer_params.exposure;
  const int num_samples = 1;

  const PassAccessor::PassAccessInfo pass_access_info(*pass);
  PassAccessorCPU pass_accessor(pass_access_info, exposure, num_samples);
  const PassAccessor::Source source(pixels, num_channels);

  return path_trace_.set_render_tile_pixels(pass_accessor, source);
}

CCL_NAMESPACE_END
