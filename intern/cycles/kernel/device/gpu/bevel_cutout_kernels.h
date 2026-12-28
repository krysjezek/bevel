/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-2 -- Fast Cut-Out Shadows GPU bake kernels (texture-space conservative grid).
 * Included at the end of `kernel/device/gpu/kernel.h` under `__BEVEL_CUTOUT__`, so these kernels
 * exist only in the Bevel kernel variant (`kernel_bevel_sm_XX`); the device launches them by name,
 * never through `DeviceKernel`. One thread per texel, row, column, or packed word of 16 blocks;
 * no atomics. */

#pragma once

#include "kernel/geom/bevel_cutout_bake_image.h"

ccl_gpu_kernel(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS)
    ccl_gpu_kernel_signature(bevel_cutout_texel_class,
                             const int image_texture_id,
                             const int w,
                             const int h,
                             const int use_color_luma,
                             ccl_global uint *zero,
                             ccl_global uint *one)
{
  /* The host keeps w * h below BEVEL_CUTOUT_MAX_TEXELS (2^30), so the index fits in signed int. */
  const int i = int(ccl_gpu_global_id_x());
  if (i < w * h) {
    bevel_cutout_texel_class(nullptr, image_texture_id, w, i, use_color_luma != 0, zero, one);
  }
}
ccl_gpu_kernel_postfix

ccl_gpu_kernel(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS) ccl_gpu_kernel_signature(
    bevel_cutout_sat_rows, ccl_global uint *sat0, ccl_global uint *sat1, const int w, const int h)
{
  const int y = int(ccl_gpu_global_id_x());
  if (y < h) {
    bevel_cutout_sat_row(sat0, w, y);
    bevel_cutout_sat_row(sat1, w, y);
  }
}
ccl_gpu_kernel_postfix

ccl_gpu_kernel(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS) ccl_gpu_kernel_signature(
    bevel_cutout_sat_cols, ccl_global uint *sat0, ccl_global uint *sat1, const int w, const int h)
{
  const int x = int(ccl_gpu_global_id_x());
  if (x < w) {
    bevel_cutout_sat_col(sat0, w, h, x);
    bevel_cutout_sat_col(sat1, w, h, x);
  }
}
ccl_gpu_kernel_postfix

ccl_gpu_kernel(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS)
    ccl_gpu_kernel_signature(bevel_cutout_bake_grid,
                             const int w,
                             const int h,
                             const int interpolation,
                             const int extension,
                             const int invert,
                             const int alpha_one,
                             const int block_shift,
                             const int bw,
                             const int bh,
                             const ccl_global uint *sat0,
                             const ccl_global uint *sat1,
                             ccl_global uint *words)
{
  const uint num_words = bevel_cutout_grid_words(bw, bh);
  const uint i = ccl_gpu_global_id_x();
  if (i < num_words) {
    words[i] = bevel_cutout_bake_grid_word(sat0,
                                           sat1,
                                           w,
                                           h,
                                           interpolation,
                                           extension,
                                           invert != 0,
                                           alpha_one != 0,
                                           block_shift,
                                           bw,
                                           bh,
                                           i);
  }
}
ccl_gpu_kernel_postfix

ccl_gpu_kernel(GPU_KERNEL_BLOCK_NUM_THREADS, GPU_KERNEL_MAX_REGISTERS)
    ccl_gpu_kernel_signature(bevel_cutout_verify_grid,
                             const int image_texture_id,
                             const int w,
                             const int h,
                             const int invert,
                             const int use_color_luma,
                             const int block_shift,
                             const int bw,
                             const int bh,
                             const ccl_global uint *words,
                             ccl_global uint *violations,
                             ccl_global uint *checked)
{
  const uint num_words = bevel_cutout_grid_words(bw, bh);
  const uint i = ccl_gpu_global_id_x();
  if (i < num_words) {
    uint n = 0;
    violations[i] = bevel_cutout_verify_grid_word(nullptr,
                                                  image_texture_id,
                                                  invert != 0,
                                                  use_color_luma != 0,
                                                  w,
                                                  h,
                                                  block_shift,
                                                  bw,
                                                  bh,
                                                  i,
                                                  words[i],
                                                  &n);
    checked[i] = n;
  }
}
ccl_gpu_kernel_postfix
