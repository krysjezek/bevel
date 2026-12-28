/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-2 -- Fast Cut-Out Shadows bake: device image reads and verification through the
 * backend's own image lookup path. Included by the GPU bake kernels and by the CPU bake after the
 * backend's image header (`kernel/device/gpu/image.h` on GPUs, `kernel/image.h` on the CPU).
 * Only full (non-tiled) images reach these functions; the host rejects tiled / mipmapped images
 * before baking. */

#pragma once

#include "kernel/geom/bevel_cutout_bake.h"

CCL_NAMESPACE_BEGIN

/* An OPAQUE state may accept a filtered shading alpha just below 1.0 only where stock is also
 * exactly opaque (stock drops Transparent closures below `CLOSURE_WEIGHT_CUTOFF`). */
static_assert(BEVEL_CUTOUT_OPAQUE_TOLERANCE < CLOSURE_WEIGHT_CUTOFF,
              "the OPAQUE verify tolerance must stay below CLOSURE_WEIGHT_CUTOFF");

/* Alpha of texel `(x, y)` of image texture `image_texture_id` as shading reads it:
 * - When `use_color_luma == false`: `.w` for 4-channel images, `1.0f` for 1-channel images.
 * - When `use_color_luma == true`: reads `.Color` (using `<float>` on GPU for 1-channel textures)
 *   and returns `0.0f` for exact black `(0, 0, 0)`, `1.0f` for all-channels-opaque `(>=1, >=1, >=1)`
 *   with `0 <= a <= 1` (invariant to RGB working-space luminance weights, sRGB decode, and alpha
 *   unassociation), or `0.5f` otherwise (forces UNKNOWN). */
ccl_device float bevel_cutout_texel_alpha(KernelGlobals kg,
                                          const int image_texture_id,
                                          const int x,
                                          const int y,
                                          const bool use_color_luma = false)
{
  const ccl_global KernelImageTexture &tex = kernel_data_fetch(image_textures, image_texture_id);
  const ccl_global KernelImageInfo &info = kernel_data_fetch(image_info, tex.image_info_id);
  const uint type = info.data_type;
  const bool one_channel = bevel_cutout_alpha_is_one(type);
  if (!use_color_luma && one_channel) {
    return 1.0f;
  }
#ifdef __KERNEL_GPU__
  /* Unclamped float/half GPU textures with linear/cubic hardware filtering can bleed HDR neighbor
   * values across sub-texel filter coordinates (e.g. non-power-of-two dimensions) when read via
   * `tex2D`, which could turn a semi-transparent texel (`0 < alpha < 1`) into exact `1.0f`
   * (`BEVEL_CUTOUT_OPAQUE`). Conservatively report `0.5f` (`UNKNOWN`) so float/half linear
   * textures never produce biased opaque/transparent fast-exit blocks. */
  const bool is_unclamped_float = (type == IMAGE_DATA_TYPE_FLOAT ||
                                   type == IMAGE_DATA_TYPE_FLOAT4 ||
                                   type == IMAGE_DATA_TYPE_HALF ||
                                   type == IMAGE_DATA_TYPE_HALF4);
  if (is_unclamped_float && info.interpolation != INTERPOLATION_CLOSEST) {
    return 0.5f;
  }
  /* Read at texel center to obtain the stored texel value regardless of filter mode. */
  const ccl_gpu_image_object_2D t = (ccl_gpu_image_object_2D)info.data;
  const float u = (float(x) + 0.5f) * info.inv_width;
  const float v = (float(y) + 0.5f) * info.inv_height;
  float4 c;
  if (one_channel) {
    const float f = ccl_gpu_image_object_read_2D<float>(t, u, v);
    c = make_float4(f, f, f, 1.0f);
  }
  else {
    c = ccl_gpu_image_object_read_2D<float4>(t, u, v);
  }
#else
  const int w = info.width;
  const int h = info.height;
  float4 c;
  switch (type) {
    case IMAGE_DATA_TYPE_BYTE4:
      c = ImageInterpolator<uchar4>::read((const ccl_global uchar4 *)info.data, x, y, w, h);
      break;
    case IMAGE_DATA_TYPE_HALF4:
      c = ImageInterpolator<half4>::read((const ccl_global half4 *)info.data, x, y, w, h);
      break;
    case IMAGE_DATA_TYPE_USHORT4:
      c = ImageInterpolator<ushort4>::read((const ccl_global ushort4 *)info.data, x, y, w, h);
      break;
    case IMAGE_DATA_TYPE_FLOAT4:
      c = ImageInterpolator<float4>::read((const ccl_global float4 *)info.data, x, y, w, h);
      break;
    case IMAGE_DATA_TYPE_BYTE: {
      const float f = ImageInterpolator<uchar, float>::read(
          (const ccl_global uchar *)info.data, x, y, w, h);
      c = make_float4(f, f, f, 1.0f);
      break;
    }
    case IMAGE_DATA_TYPE_HALF: {
      const float f = ImageInterpolator<half, float>::read(
          (const ccl_global half *)info.data, x, y, w, h);
      c = make_float4(f, f, f, 1.0f);
      break;
    }
    case IMAGE_DATA_TYPE_USHORT: {
      const float f = ImageInterpolator<uint16_t, float>::read(
          (const ccl_global uint16_t *)info.data, x, y, w, h);
      c = make_float4(f, f, f, 1.0f);
      break;
    }
    default: {
      const float f = ImageInterpolator<float, float>::read(
          (const ccl_global float *)info.data, x, y, w, h);
      c = make_float4(f, f, f, 1.0f);
      break;
    }
  }
#endif
  if (!use_color_luma) {
    return c.w;
  }
  if (c.x == 0.0f && c.y == 0.0f && c.z == 0.0f) {
    return 0.0f;
  }
  if (c.x >= 1.0f && c.y >= 1.0f && c.z >= 1.0f && c.w >= 0.0f && c.w <= 1.0f) {
    return 1.0f;
  }
  return 0.5f;
}

/* Classify row-major texel `i`: 1 in `zero` when alpha == 0.0f, 1 in `one` when alpha == 1.0f. */
ccl_device_inline void bevel_cutout_texel_class(KernelGlobals kg,
                                                const int image_texture_id,
                                                const int w,
                                                const int i,
                                                const bool use_color_luma,
                                                ccl_global uint *zero,
                                                ccl_global uint *one)
{
  const float a = bevel_cutout_texel_alpha(kg, image_texture_id, i % w, i / w, use_color_luma);
  zero[i] = (a == 0.0f) ? 1u : 0u;
  one[i] = (a == 1.0f) ? 1u : 0u;
}

/* Image node Alpha (or Color luminance bounds when `use_color_luma` is true) at `uv` via the
 * device's real image lookup (filter + extension). */
ccl_device float bevel_cutout_shading_alpha(KernelGlobals kg,
                                            const int image_texture_id,
                                            const float2 uv,
                                            const bool use_color_luma = false)
{
  const dual2 tex_co(uv);
  const float4 c = kernel_image_interp(kg, nullptr, image_texture_id, tex_co, zero_float4());
  if (!use_color_luma) {
    return c.w;
  }
  if (c.x == 0.0f && c.y == 0.0f && c.z == 0.0f) {
    return 0.0f;
  }
  const float cmin = min(c.x, min(c.y, c.z));
  if (cmin >= 1.0f - BEVEL_CUTOUT_OPAQUE_TOLERANCE && c.w >= 0.0f &&
      c.w <= 1.0f + BEVEL_CUTOUT_OPAQUE_TOLERANCE)
  {
    return saturatef(cmin);
  }
  return 0.5f;
}

/* Device verification of one packed grid word: tests `BEVEL_CUTOUT_VERIFY_POINTS` deterministic
 * samples (corners, edge midpoints, 4x4 stratified interior, hashed interior) for each known
 * block in `word`. Returns the number of inconsistent samples and adds total checked samples to
 * `*checked`. */
#define BEVEL_CUTOUT_VERIFY_POINTS 32u
ccl_device uint bevel_cutout_verify_grid_word(KernelGlobals kg,
                                              const int image_texture_id,
                                              const bool invert,
                                              const bool use_color_luma,
                                              const int w,
                                              const int h,
                                              const int block_shift,
                                              const int bw,
                                              const int bh,
                                              const uint word_index,
                                              const uint word,
                                              ccl_private uint *checked)
{
  const uint count = uint(bw) * uint(bh);
  uint violations = 0;
  for (uint k = 0; k < 16u; k++) {
    const uint idx = word_index * 16u + k;
    const uint state = (word >> (2u * k)) & 3u;
    if (idx >= count || state == BEVEL_CUTOUT_UNKNOWN) {
      continue;
    }
    const int bx = int(idx % uint(bw));
    const int by = int(idx / uint(bw));
    for (uint s = 0; s < BEVEL_CUTOUT_VERIFY_POINTS; s++) {
      const float2 uv = bevel_cutout_verify_block_point(bx, by, w, h, block_shift, s);
      const float alpha = bevel_cutout_shading_alpha(kg, image_texture_id, uv, use_color_luma);
      violations += bevel_cutout_alpha_consistent(state, invert, alpha) ? 0u : 1u;
    }
    *checked += BEVEL_CUTOUT_VERIFY_POINTS;
  }
  return violations;
}

CCL_NAMESPACE_END
