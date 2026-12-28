/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-2 -- Fast Cut-Out Shadows bake on CPU devices: runs the shared `ccl_device`
 * texel-class, SAT, block-grid bake, and optional verification functions over TBB, reading the
 * image through the CPU kernel's own image lookup path. */

#include "device/cpu/device_impl.h"

#include "device/bevel_cutout_bake.h"

#include "kernel/device/cpu/compat.h"
#include "kernel/device/cpu/globals.h"
#include "kernel/image.h"
#include "kernel/types.h"

#include "kernel/geom/bevel_cutout_bake_image.h"

#include "util/log.h"
#include "util/tbb.h"

CCL_NAMESPACE_BEGIN

bool CPUDevice::bevel_cutout_bake(BevelCutoutBakeImage &job)
{
  job.words.clear();
  job.violations = 0;
  job.checked = 0;
  job.known_blocks = 0;
  job.total_blocks = 0;
  job.scratch_bytes = 0;
  job.refused_memory = false;

  if (job.block_shift < 0 || job.block_shift > 15 || job.image_texture_id < 0 ||
      job.image_texture_id >= kernel_globals.image_textures.width || !image_info)
  {
    return false;
  }

  const KernelImageTexture &tex = kernel_globals.image_textures.data[job.image_texture_id];
  if (tex.tile_descriptor_offset != KERNEL_TILE_LOAD_NONE) {
    return false;
  }
  const uint info_id = (job.image_info_id != ~0u) ? job.image_info_id : tex.image_info_id;
  if ((job.image_info_id != ~0u && tex.image_info_id != job.image_info_id) ||
      info_id >= image_info->size())
  {
    return false;
  }
  const KernelImageInfo &iinfo = (*image_info)[info_id];
  if (!iinfo.data || iinfo.width == 0 || iinfo.height == 0 || is_nanovdb_type(iinfo.data_type)) {
    return false;
  }

  job.width = int(iinfo.width);
  job.height = int(iinfo.height);
  job.interpolation = int(iinfo.interpolation);
  job.extension = int(iinfo.extension);
  job.alpha_one = job.use_color_luma ? false : bevel_cutout_alpha_is_one(iinfo.data_type);
  job.device = info.description;

  const int w = job.width;
  const int h = job.height;
  const int bw = bevel_cutout_grid_dim(w, job.block_shift);
  const int bh = bevel_cutout_grid_dim(h, job.block_shift);
  if (bw <= 0 || bh <= 0 || bw > 0xFFFF || bh > 0xFFFF) {
    return false;
  }

  const size_t texels = size_t(w) * size_t(h);
  job.scratch_bytes = bevel_cutout_bake_scratch_bytes(texels, bw, bh, job.alpha_one, job.verify);
  if (texels >= size_t(BEVEL_CUTOUT_MAX_TEXELS) || job.scratch_bytes > job.scratch_bytes_cap) {
    LOG_INFO << "Bevel cut-out bake: " << info.description << " skips image "
             << job.image_texture_id << " (" << w << "x" << h << "): scratch "
             << (job.scratch_bytes >> 20) << " MiB, cap " << (job.scratch_bytes_cap >> 20)
             << " MiB; its blocks stay unknown";
    job.refused_memory = true;
    return false;
  }

  /* Read-only use of the kernel globals: only the image arrays are fetched. */
  vector<ThreadKernelGlobalsCPU> *thread_globals = acquire_cpu_kernel_thread_globals();
  if (thread_globals == nullptr || thread_globals->empty()) {
    return false;
  }
  KernelGlobals kg = &(*thread_globals)[0];

  /* Images without an alpha channel need no summed-area tables (`bevel_cutout_bake_block`
   * returns uniform OPAQUE / TRANSPARENT without reading `sat0` / `sat1`). */
  vector<uint> sat0;
  vector<uint> sat1;
  if (!job.alpha_one) {
    sat0.resize(texels);
    sat1.resize(texels);
    parallel_for(blocked_range<size_t>(0, size_t(h)), [&](const blocked_range<size_t> &rows) {
      for (size_t y = rows.begin(); y != rows.end(); y++) {
        for (int x = 0; x < w; x++) {
          bevel_cutout_texel_class(kg,
                                   job.image_texture_id,
                                   w,
                                   int(y) * w + x,
                                   job.use_color_luma,
                                   sat0.data(),
                                   sat1.data());
        }
      }
    });
    parallel_for(blocked_range<size_t>(0, size_t(h)), [&](const blocked_range<size_t> &rows) {
      for (size_t y = rows.begin(); y != rows.end(); y++) {
        bevel_cutout_sat_row(sat0.data(), w, int(y));
        bevel_cutout_sat_row(sat1.data(), w, int(y));
      }
    });
    parallel_for(blocked_range<size_t>(0, size_t(w)), [&](const blocked_range<size_t> &cols) {
      for (size_t x = cols.begin(); x != cols.end(); x++) {
        bevel_cutout_sat_col(sat0.data(), w, h, int(x));
        bevel_cutout_sat_col(sat1.data(), w, h, int(x));
      }
    });
  }

  const uint *sat0_ptr = job.alpha_one ? nullptr : sat0.data();
  const uint *sat1_ptr = job.alpha_one ? nullptr : sat1.data();
  const uint num_words = bevel_cutout_grid_words(bw, bh);
  job.words.assign(num_words, 0u);

  parallel_for(blocked_range<uint>(0, num_words), [&](const blocked_range<uint> &r) {
    for (uint wi = r.begin(); wi != r.end(); wi++) {
      job.words[wi] = bevel_cutout_bake_grid_word(sat0_ptr,
                                                  sat1_ptr,
                                                  w,
                                                  h,
                                                  job.interpolation,
                                                  job.extension,
                                                  job.invert,
                                                  job.alpha_one,
                                                  job.block_shift,
                                                  bw,
                                                  bh,
                                                  wi);
    }
  });

  job.total_blocks = uint64_t(bw) * uint64_t(bh);
  job.known_blocks = bevel_cutout_count_known_blocks(job.words, bw, bh);

  if (job.verify && num_words > 0) {
    vector<uint> violations(num_words, 0u);
    vector<uint> checked(num_words, 0u);
    parallel_for(blocked_range<uint>(0, num_words), [&](const blocked_range<uint> &r) {
      for (uint wi = r.begin(); wi != r.end(); wi++) {
        uint n = 0;
        violations[wi] = bevel_cutout_verify_grid_word(kg,
                                                       job.image_texture_id,
                                                       job.invert,
                                                       job.use_color_luma,
                                                       w,
                                                       h,
                                                       job.block_shift,
                                                       bw,
                                                       bh,
                                                       wi,
                                                       job.words[wi],
                                                       &n);
        checked[wi] = n;
      }
    });
    for (uint wi = 0; wi < num_words; wi++) {
      job.violations += violations[wi];
      job.checked += checked[wi];
    }
  }

  release_cpu_kernel_thread_globals();
  return true;
}

CCL_NAMESPACE_END
