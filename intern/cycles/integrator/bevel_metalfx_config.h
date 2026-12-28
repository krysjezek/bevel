/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-DN05 -- Cross-platform host configuration, camera matrix conversion, dimension
 * validation, and temporal history reset rules for Apple MetalFX Temporal Viewport Denoiser. */

#pragma once

#include <cstdint>

#include "device/denoise.h"
#include "kernel/types.h"
#include "util/projection.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

/* Thresholds for automatic MetalFX temporal history reset on discontinuous camera jumps. */
inline constexpr float BEVEL_METALFX_HISTORY_RESET_MAX_DIST = 10.0f;
inline constexpr float BEVEL_METALFX_HISTORY_RESET_MIN_COS_ANGLE = 0.5f;

/* Minimum input/output dimension and upscale factor range supported by MetalFX temporal scaler. */
inline constexpr int BEVEL_METALFX_MIN_DIMENSION = 32;
inline constexpr float BEVEL_METALFX_MIN_UPSCALE_FACTOR = 1.0f;
inline constexpr float BEVEL_METALFX_MAX_UPSCALE_FACTOR = 3.0f;

/* Snapshot of Cycles camera state passed to MetalFXDenoiser per viewport frame. */
struct BevelMetalFXCameraState {
  Transform worldtocam = transform_identity();
  ProjectionTransform camtondc = projection_identity();
  CameraType type = CAMERA_PERSPECTIVE;
  float nearclip = 0.1f;
  float farclip = 100.0f;
  int full_width = 0;
  int full_height = 0;
  uint64_t reset_generation = 0;
};

/* Column-major 4x4 camera matrices matching Metal / simd_float4x4 conventions
 * (Metal NDC: x,y in [-1, 1], z in [0, 1] with near -> 0 and far -> 1). */
struct BevelMetalFXMatrices {
  float world_to_view[16] = {};
  float view_to_clip[16] = {};
};

/* State key tracked across frames to decide whether MetalFX temporal history must be reset. */
struct BevelMetalFXHistoryKey {
  int input_width = 0;
  int input_height = 0;
  int output_width = 0;
  int output_height = 0;
  float upscale_factor = 1.0f;
  CameraType camera_type = CAMERA_PERSPECTIVE;
  uint64_t reset_generation = 0;
  float cam_pos[3] = {0.0f, 0.0f, 0.0f};
  float cam_dir[3] = {0.0f, 0.0f, 1.0f};
  bool valid = false;
};

/* Returns true iff the given Cycles CameraType can be represented by MetalFX view/clip matrices. */
bool bevel_metalfx_supports_camera(CameraType type);

/* Computes finite column-major Metal worldToView and viewToClip matrices from Cycles camera state.
 * Returns false for unsupported camera types (panorama/custom), degenerate clip planes
 * (farclip <= nearclip, or nearclip <= 0 for perspective), or non-finite inputs. */
bool bevel_metalfx_compute_camera_matrices(const BevelMetalFXCameraState &cam,
                                           BevelMetalFXMatrices &out);

/* Extracts world-space camera origin and unit forward (+Z camera axis) direction from worldtocam.
 * Returns false if worldtocam is non-finite or degenerate. */
bool bevel_metalfx_extract_camera_pose(const Transform &worldtocam,
                                       float out_pos[3],
                                       float out_dir[3]);

/* Validates input/output dimensions (>= 32) and upscale factor ([1.0, 3.0]). */
bool bevel_metalfx_validate_dimensions(int in_w,
                                       int in_h,
                                       int out_w,
                                       int out_h,
                                       float upscale_factor);

/* Decides whether MetalFX temporal history must be reset between prev and curr frames. */
bool bevel_metalfx_should_reset_history(const BevelMetalFXHistoryKey &prev,
                                        const BevelMetalFXHistoryKey &curr,
                                        int num_samples);

/* Returns the bitmask of Cycles DenoiserPass flags required by MetalFX Temporal Denoiser. */
int bevel_metalfx_required_passes();

/* Maps Blender preview_denoising_upscale_quality enum (0..4) to Cycles DenoiserQuality and
 * clamped MetalFX upscale factor in [1.0, 3.0]. */
void bevel_metalfx_upscale_from_quality(int upscale_quality_enum,
                                        DenoiserQuality &out_quality,
                                        float &out_factor);

/* Returns true iff this build was compiled with Apple Metal support (WITH_METAL). */
bool bevel_metalfx_is_compiled();

CCL_NAMESPACE_END
