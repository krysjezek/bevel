/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-DN05 -- Cross-platform host configuration, camera matrix conversion, dimension
 * validation, and temporal history reset rules for Apple MetalFX Temporal Viewport Denoiser. */

#include "integrator/bevel_metalfx_config.h"

#include <cmath>
#include <cstring>

CCL_NAMESPACE_BEGIN

namespace {

inline bool is_finite_float4(const float4 &v)
{
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && std::isfinite(v.w);
}

inline bool is_finite_transform(const Transform &t)
{
  return is_finite_float4(t.x) && is_finite_float4(t.y) && is_finite_float4(t.z);
}

inline bool is_finite_projection(const ProjectionTransform &p)
{
  return is_finite_float4(p.x) && is_finite_float4(p.y) && is_finite_float4(p.z) &&
         is_finite_float4(p.w);
}

inline bool is_finite_mat16(const float m[16])
{
  for (int i = 0; i < 16; ++i) {
    if (!std::isfinite(m[i])) {
      return false;
    }
  }
  return true;
}

inline void store_rows_column_major(const float4 &r0,
                                    const float4 &r1,
                                    const float4 &r2,
                                    const float4 &r3,
                                    float out[16])
{
  /* Column 0 */
  out[0] = r0.x;
  out[1] = r1.x;
  out[2] = r2.x;
  out[3] = r3.x;

  /* Column 1 */
  out[4] = r0.y;
  out[5] = r1.y;
  out[6] = r2.y;
  out[7] = r3.y;

  /* Column 2 */
  out[8] = r0.z;
  out[9] = r1.z;
  out[10] = r2.z;
  out[11] = r3.z;

  /* Column 3 */
  out[12] = r0.w;
  out[13] = r1.w;
  out[14] = r2.w;
  out[15] = r3.w;
}

}  // namespace

bool bevel_metalfx_supports_camera(const CameraType type)
{
  return type == CAMERA_PERSPECTIVE || type == CAMERA_ORTHOGRAPHIC;
}

bool bevel_metalfx_compute_camera_matrices(const BevelMetalFXCameraState &cam,
                                           BevelMetalFXMatrices &out)
{
  std::memset(&out, 0, sizeof(out));

  if (!bevel_metalfx_supports_camera(cam.type)) {
    return false;
  }

  if (!std::isfinite(cam.nearclip) || !std::isfinite(cam.farclip)) {
    return false;
  }

  if (cam.farclip <= cam.nearclip) {
    return false;
  }

  if (cam.type == CAMERA_PERSPECTIVE && cam.nearclip <= 0.0f) {
    return false;
  }

  if (!is_finite_transform(cam.worldtocam) || !is_finite_projection(cam.camtondc)) {
    return false;
  }

  /* 1. worldToView: 4x4 affine extension of Cycles worldtocam (row-major -> column-major). */
  const float4 wv_r3 = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
  store_rows_column_major(cam.worldtocam.x, cam.worldtocam.y, cam.worldtocam.z, wv_r3,
                          out.world_to_view);

  /* 2. viewToClip: Cycles camtondc maps view space -> Cycles NDC [0,1] x [0,1] x z.
   *    Convert X and Y to Metal clip space [-1, 1] via X_clip = 2*X - W, Y_clip = 2*Y - W,
   *    and construct exact Metal Z in [0, 1] (nearclip -> 0, farclip -> 1). */
  const float4 vc_r0 = 2.0f * cam.camtondc.x - cam.camtondc.w;
  const float4 vc_r1 = 2.0f * cam.camtondc.y - cam.camtondc.w;
  const float4 vc_r3 = cam.camtondc.w;

  const double inv_range = 1.0 / (double(cam.farclip) - double(cam.nearclip));
  if (!std::isfinite(inv_range)) {
    return false;
  }

  float4 vc_r2 = zero_float4();
  if (cam.type == CAMERA_PERSPECTIVE) {
    const float w_z = vc_r3.z;
    if (std::fabs(w_z) <= 1e-12f) {
      return false;
    }
    const float z_scale = float(double(cam.farclip) * inv_range) * w_z;
    const float z_bias = float(-double(cam.farclip) * double(cam.nearclip) * inv_range) * w_z;
    vc_r2 = make_float4(0.0f, 0.0f, z_scale, z_bias);
  }
  else {
    /* CAMERA_ORTHOGRAPHIC */
    const float w_w = vc_r3.w;
    if (std::fabs(w_w) <= 1e-12f) {
      return false;
    }
    const float z_scale = float(inv_range) * w_w;
    const float z_bias = float(-double(cam.nearclip) * inv_range) * w_w;
    vc_r2 = make_float4(0.0f, 0.0f, z_scale, z_bias);
  }

  store_rows_column_major(vc_r0, vc_r1, vc_r2, vc_r3, out.view_to_clip);

  return is_finite_mat16(out.world_to_view) && is_finite_mat16(out.view_to_clip);
}

bool bevel_metalfx_extract_camera_pose(const Transform &worldtocam,
                                       float out_pos[3],
                                       float out_dir[3])
{
  if (!is_finite_transform(worldtocam)) {
    return false;
  }

  const Transform camtoworld = transform_inverse(worldtocam);
  if (!is_finite_transform(camtoworld)) {
    return false;
  }

  const float3 pos = transform_get_translation(&camtoworld);
  const float3 raw_dir = transform_get_column(&camtoworld, 2);
  const float dir_len_sq = dot(raw_dir, raw_dir);
  if (!(dir_len_sq > 1e-12f) || !std::isfinite(dir_len_sq)) {
    return false;
  }

  const float3 dir = raw_dir / std::sqrt(dir_len_sq);
  out_pos[0] = pos.x;
  out_pos[1] = pos.y;
  out_pos[2] = pos.z;
  out_dir[0] = dir.x;
  out_dir[1] = dir.y;
  out_dir[2] = dir.z;
  return true;
}

bool bevel_metalfx_validate_dimensions(const int in_w,
                                       const int in_h,
                                       const int out_w,
                                       const int out_h,
                                       const float upscale_factor)
{
  if (!std::isfinite(upscale_factor)) {
    return false;
  }
  return in_w >= BEVEL_METALFX_MIN_DIMENSION && in_h >= BEVEL_METALFX_MIN_DIMENSION &&
         out_w >= BEVEL_METALFX_MIN_DIMENSION && out_h >= BEVEL_METALFX_MIN_DIMENSION &&
         upscale_factor >= BEVEL_METALFX_MIN_UPSCALE_FACTOR &&
         upscale_factor <= BEVEL_METALFX_MAX_UPSCALE_FACTOR;
}

bool bevel_metalfx_should_reset_history(const BevelMetalFXHistoryKey &prev,
                                        const BevelMetalFXHistoryKey &curr,
                                        const int num_samples)
{
  if (!prev.valid || !curr.valid) {
    return true;
  }

  /* Interactive temporal denoisers always render 1 spp per frame (`num_samples == 1`); only reset
   * when no valid sample was rendered (`num_samples <= 0`). */
  if (num_samples <= 0) {
    return true;
  }

  if (prev.input_width != curr.input_width || prev.input_height != curr.input_height ||
      prev.output_width != curr.output_width || prev.output_height != curr.output_height)
  {
    return true;
  }

  if (!std::isfinite(prev.upscale_factor) || !std::isfinite(curr.upscale_factor) ||
      std::fabs(prev.upscale_factor - curr.upscale_factor) > 1e-4f)
  {
    return true;
  }

  if (prev.camera_type != curr.camera_type) {
    return true;
  }

  if (prev.reset_generation != curr.reset_generation) {
    return true;
  }

  /* Check for non-finite camera pose or large teleport/rotation discontinuity. */
  float dist_sq = 0.0f;
  float prev_dir_sq = 0.0f;
  float curr_dir_sq = 0.0f;
  float dir_dot = 0.0f;
  for (int i = 0; i < 3; ++i) {
    if (!std::isfinite(prev.cam_pos[i]) || !std::isfinite(curr.cam_pos[i]) ||
        !std::isfinite(prev.cam_dir[i]) || !std::isfinite(curr.cam_dir[i]))
    {
      return true;
    }
    const float dp = curr.cam_pos[i] - prev.cam_pos[i];
    dist_sq += dp * dp;
    prev_dir_sq += prev.cam_dir[i] * prev.cam_dir[i];
    curr_dir_sq += curr.cam_dir[i] * curr.cam_dir[i];
    dir_dot += prev.cam_dir[i] * curr.cam_dir[i];
  }

  const float max_dist_sq =
      BEVEL_METALFX_HISTORY_RESET_MAX_DIST * BEVEL_METALFX_HISTORY_RESET_MAX_DIST;
  if (dist_sq > max_dist_sq) {
    return true;
  }

  if (!(prev_dir_sq > 1e-12f) || !(curr_dir_sq > 1e-12f)) {
    return true;
  }

  const float cos_angle = dir_dot / std::sqrt(prev_dir_sq * curr_dir_sq);
  if (!std::isfinite(cos_angle) || cos_angle < BEVEL_METALFX_HISTORY_RESET_MIN_COS_ANGLE) {
    return true;
  }

  return false;
}

int bevel_metalfx_required_passes()
{
  return DENOISER_PASS_ALBEDO | DENOISER_PASS_SPECULAR_ALBEDO | DENOISER_PASS_NORMAL |
         DENOISER_PASS_ROUGHNESS | DENOISER_PASS_DEPTH | DENOISER_PASS_BACKWARD_MOTION;
}

void bevel_metalfx_upscale_from_quality(const int upscale_quality_enum,
                                        DenoiserQuality &out_quality,
                                        float &out_factor)
{
  /* Matches Cycles DenoiserUpscaleQuality enum:
   * 0 = NONE, 1 = QUALITY, 2 = BALANCED, 3 = PERFORMANCE, 4 = ULTRA_PERFORMANCE. */
  switch (upscale_quality_enum) {
    case 0:
      out_quality = DENOISER_QUALITY_HIGH;
      out_factor = 1.0f;
      break;
    case 1:
      out_quality = DENOISER_QUALITY_HIGH;
      out_factor = 1.5f;
      break;
    default:
    case 2:
      out_quality = DENOISER_QUALITY_BALANCED;
      out_factor = 1.0f / 0.58f;
      break;
    case 3:
      out_quality = DENOISER_QUALITY_FAST;
      out_factor = 2.0f;
      break;
    case 4:
      out_quality = DENOISER_QUALITY_FAST;
      out_factor = 3.0f;
      break;
  }

  if (out_factor < BEVEL_METALFX_MIN_UPSCALE_FACTOR) {
    out_factor = BEVEL_METALFX_MIN_UPSCALE_FACTOR;
  }
  else if (out_factor > BEVEL_METALFX_MAX_UPSCALE_FACTOR) {
    out_factor = BEVEL_METALFX_MAX_UPSCALE_FACTOR;
  }
}

bool bevel_metalfx_is_compiled()
{
#ifdef WITH_METAL
  return true;
#else
  return false;
#endif
}

CCL_NAMESPACE_END
