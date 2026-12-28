/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-2 -- Fast Cut-Out Shadows bake on the render device.
 * The scene hands each device one full (non-tiled) image at a time: its kernel image texture id
 * (and optional `image_info_id`), `invert`, `block_shift`, and `verify` flag. The device reads
 * texels through its own image path, builds inclusive summed-area tables of exact-0 and exact-1
 * texels (skipped when `alpha_one` is true), bakes the conservative 2-bit block grid, and when
 * asked verifies known blocks against its own shading image lookup.
 * CPU devices run the shared `ccl_device` math over TBB (`device/cpu/bevel_cutout_bake.cpp`),
 * while CUDA and OptiX devices run the Bevel-variant CUDA bake kernels
 * (`device/cuda/bevel_cutout_bake.cpp`). */

#pragma once

#include "kernel/geom/bevel_cutout_bake.h"

#include "util/string.h"
#include "util/types.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

struct BevelCutoutBakeImage {
  /* Kernel image texture id (`ImageHandle::kernel_id()`). */
  int image_texture_id = -1;
  /* Optional `KernelImageTexture::image_info_id`. When set (`!= ~0u`), devices validate the slot
   * against `image_info` and populate `width`, `height`, `interpolation`, `extension`, and
   * `alpha_one` authoritatively from device `KernelImageInfo`. */
  uint image_info_id = ~0u;
  int width = 0;
  int height = 0;
  int interpolation = 0;
  int extension = 0;
  bool invert = false;
  bool alpha_one = false;
  /* When true, classify and verify using ImageTexture.Color luminance (black = 0, white = 1)
   * instead of the `.Alpha` channel; forces `alpha_one = false`. */
  bool use_color_luma = false;
  int block_shift = 2; /* 2 => 4x4 texel blocks */
  bool verify = false;
  /* Maximum scratch bytes the device may allocate for this bake (SATs + grid output + optional
   * verify counters). When the required scratch exceeds this cap, or exceeds free device VRAM
   * minus working headroom, the device allocates nothing, sets `refused_memory = true`, and
   * returns false (no device error is set). */
  size_t scratch_bytes_cap = 0;

  /* Outputs: */
  vector<uint> words; /* `bevel_cutout_grid_words(bw, bh)` packed 2-bit state words */
  uint64_t violations = 0;
  uint64_t checked = 0;
  uint64_t known_blocks = 0;
  uint64_t total_blocks = 0;
  size_t scratch_bytes = 0;
  bool refused_memory = false;
  string device;
};

/* Peak bake scratch in bytes for an image of `texels` texels and a `bw x bh` block grid.
 * Images without an alpha channel (`alpha_one`) allocate no summed-area tables. */
inline size_t bevel_cutout_bake_scratch_bytes(const size_t texels,
                                              const int bw,
                                              const int bh,
                                              const bool alpha_one,
                                              const bool verify)
{
  const size_t sat_bytes = alpha_one ? 0 : 2 * texels * sizeof(uint);
  const size_t num_words = size_t(bevel_cutout_grid_words(bw, bh));
  const size_t grid_bytes = num_words * sizeof(uint) * (verify ? 3 : 1);
  return sat_bytes + grid_bytes;
}

/* Count blocks in `words` with a known (TRANSPARENT or OPAQUE) state out of `bw * bh` blocks. */
inline uint64_t bevel_cutout_count_known_blocks(const vector<uint> &words,
                                                const int bw,
                                                const int bh)
{
  if (bw <= 0 || bh <= 0) {
    return 0;
  }
  const uint64_t total = uint64_t(bw) * uint64_t(bh);
  uint64_t known = 0;
  for (uint64_t w_idx = 0; w_idx < words.size() && w_idx * 16u < total; w_idx++) {
    uint word = words[w_idx];
    const uint64_t limit = (total - w_idx * 16u < 16u) ? (total - w_idx * 16u) : 16u;
    for (uint64_t k = 0; k < limit; k++) {
      if ((word & 3u) != BEVEL_CUTOUT_UNKNOWN) {
        known++;
      }
      word >>= 2;
    }
  }
  return known;
}

CCL_NAMESPACE_END
