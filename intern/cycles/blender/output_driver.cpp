/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "blender/output_driver.h"

/* BEVEL: BV-PASS-FAST begin */
#include <algorithm>
/* BEVEL: BV-PASS-FAST end */

#include "BLI_listbase.hh"
#include "IMB_imbuf_types.hh"
#include "RE_engine.h"

CCL_NAMESPACE_BEGIN

BlenderOutputDriver::BlenderOutputDriver(blender::RenderEngine &b_engine) : b_engine_(b_engine) {}

BlenderOutputDriver::~BlenderOutputDriver() = default;

bool BlenderOutputDriver::read_render_tile(const Tile &tile)
{
  /* Get render result. */
  blender::RenderResult *b_rr = RE_engine_begin_result(&b_engine_,
                                                       tile.offset.x,
                                                       tile.offset.y,
                                                       tile.size.x,
                                                       tile.size.y,
                                                       tile.layer.c_str(),
                                                       tile.view.c_str());

  /* Can happen if the intersected rectangle gives 0 width or height. */
  if (b_rr == nullptr) {
    return false;
  }

  /* layer will be missing if it was disabled in the UI */
  if (b_rr->layers.is_empty()) {
    return false;
  }

  blender::RenderLayer *b_rlay = b_rr->layers.first();

  /* Copy each pass.
   * TODO:copy only the required ones for better performance? */
  for (blender::RenderPass &b_pass : b_rlay->passes) {
    if (b_pass.ibuf && b_pass.ibuf->float_data()) {
      const float *rect = b_pass.ibuf->float_data();
      tile.set_pass_pixels(b_pass.name, b_pass.channels, rect);
    }
    else {
      blender::Array<float> rect(int64_t(b_pass.channels) * b_pass.rectx * b_pass.recty, 0.0f);
      tile.set_pass_pixels(b_pass.name, b_pass.channels, rect.data());
    }
  }

  RE_engine_end_result(&b_engine_, b_rr, false, false, false);

  return true;
}

bool BlenderOutputDriver::update_render_tile(const Tile &tile)
{
  /* Use final write for preview renders, otherwise render result wouldn't be updated
   * quickly on Blender side. For all other cases we use the display driver. */
  if (b_engine_.flag & blender::RE_ENGINE_PREVIEW) {
    write_render_tile(tile);
    return true;
  }

  /* Don't highlight full-frame tile. */
  if (!(tile.size == tile.full_size)) {
    RE_engine_tile_highlight_clear_all(&b_engine_);
    RE_engine_tile_highlight_set(
        &b_engine_, tile.offset.x, tile.offset.y, tile.size.x, tile.size.y, true);
  }

  return false;
}

void BlenderOutputDriver::write_render_tile(const Tile &tile)
{
  RE_engine_tile_highlight_clear_all(&b_engine_);

  /* Get render result. */
  blender::RenderResult *b_rr = RE_engine_begin_result(&b_engine_,
                                                       tile.offset.x,
                                                       tile.offset.y,
                                                       tile.size.x,
                                                       tile.size.y,
                                                       tile.layer.c_str(),
                                                       tile.view.c_str());

  /* Can happen if the intersected rectangle gives 0 width or height. */
  if (b_rr == nullptr) {
    return;
  }

  /* Layer will be missing if it was disabled in the UI. */
  if (b_rr->layers.is_empty()) {
    return;
  }

  blender::RenderLayer *b_rlay = b_rr->layers.first();

  /* BEVEL: BV-PASS-FAST begin */
  /* Zero-copy direct write into `b_pass.ibuf->float_data_for_write()` for all passes whose buffer
   * dimensions match `tile.size`, extracted in a single batched L2-tiled sweep across the render
   * buffer. Passes with mismatched dimensions fall back cleanly to a lazily allocated temp buffer.
   */
  vector<Tile::PassRequest> direct_requests;
  vector<blender::RenderPass *> direct_passes;
  vector<blender::RenderPass *> fallback_passes;

  for (blender::RenderPass &b_pass : b_rlay->passes) {
    if (b_pass.ibuf == nullptr || b_pass.ibuf->float_data() == nullptr || b_pass.channels <= 0 ||
        b_pass.rectx <= 0 || b_pass.recty <= 0)
    {
      continue;
    }

    if (b_pass.rectx == tile.size.x && b_pass.recty == tile.size.y) {
      float *rect = b_pass.ibuf->float_data_for_write();
      if (rect == nullptr) {
        continue;
      }
      Tile::PassRequest req;
      req.pass_name = b_pass.name;
      req.num_channels = b_pass.channels;
      req.pixels = rect;
      req.ok = false;
      direct_requests.push_back(req);
      direct_passes.push_back(&b_pass);
    }
    else {
      fallback_passes.push_back(&b_pass);
    }
  }

  if (!direct_requests.empty()) {
    tile.get_passes_pixels(
        std::span<Tile::PassRequest>(direct_requests.data(), direct_requests.size()));
    for (size_t i = 0; i < direct_requests.size(); ++i) {
      if (!direct_requests[i].ok) {
        const blender::RenderPass *b_pass = direct_passes[i];
        const size_t size_in_bytes = sizeof(float) * static_cast<size_t>(b_pass->rectx) *
                                     static_cast<size_t>(b_pass->recty) *
                                     static_cast<size_t>(b_pass->channels);
        memset(direct_requests[i].pixels, 0, size_in_bytes);
      }
    }
  }

  if (!fallback_passes.empty()) {
    vector<float> pixels(static_cast<size_t>(tile.size.x) * tile.size.y * 4);
    for (blender::RenderPass *b_pass : fallback_passes) {
      if (!tile.get_pass_pixels(b_pass->name, b_pass->channels, pixels.data())) {
        memset(pixels.data(), 0, pixels.size() * sizeof(float));
      }
      if (b_pass->ibuf && b_pass->ibuf->float_data()) {
        float *rect = b_pass->ibuf->float_data_for_write();
        const size_t size_in_bytes = sizeof(float) * static_cast<size_t>(b_pass->rectx) *
                                     static_cast<size_t>(b_pass->recty) *
                                     static_cast<size_t>(b_pass->channels);
        const size_t copy_bytes = std::min(size_in_bytes, pixels.size() * sizeof(float));
        memcpy(rect, pixels.data(), copy_bytes);
        if (size_in_bytes > copy_bytes) {
          memset(reinterpret_cast<uint8_t *>(rect) + copy_bytes, 0, size_in_bytes - copy_bytes);
        }
      }
    }
  }
  /* BEVEL: BV-PASS-FAST end */

  RE_engine_end_result(&b_engine_, b_rr, false, false, true);
}

CCL_NAMESPACE_END
