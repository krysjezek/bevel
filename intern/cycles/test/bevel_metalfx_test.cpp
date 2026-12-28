/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/* BEVEL: BV-DN05 -- Cross-platform unit tests for Apple MetalFX Temporal Viewport Denoiser:
 * enum & string round-trip, perspective/orthographic Metal NDC matrix math, dimension/upscale
 * validation, quality mapping, required passes, temporal history reset state machine, and
 * cross-platform Windows/non-Metal fallback safety. */

#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <string>

#include "device/denoise.h"
#include "device/device.h"
#include "device/dummy/device.h"
#include "integrator/bevel_metalfx_config.h"
#include "integrator/denoiser.h"
#include "session/display_driver.h"
#include "util/boundbox.h"
#include "util/math.h"
#include "util/profiling.h"
#include "util/stats.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Multiply column-major 4x4 matrix m by column vector v = (vx, vy, vz, vw). */
float4 mul_col_major(const float m[16], const float4 v)
{
  return make_float4(m[0] * v.x + m[4] * v.y + m[8] * v.z + m[12] * v.w,
                     m[1] * v.x + m[5] * v.y + m[9] * v.z + m[13] * v.w,
                     m[2] * v.x + m[6] * v.y + m[10] * v.z + m[14] * v.w,
                     m[3] * v.x + m[7] * v.y + m[11] * v.z + m[15] * v.w);
}

float3 project_to_ndc(const float view_to_clip[16], const float3 p_view)
{
  const float4 clip = mul_col_major(view_to_clip, make_float4(p_view.x, p_view.y, p_view.z, 1.0f));
  return make_float3(clip.x / clip.w, clip.y / clip.w, clip.z / clip.w);
}

BevelMetalFXHistoryKey make_valid_key()
{
  BevelMetalFXHistoryKey k;
  k.input_width = 640;
  k.input_height = 360;
  k.output_width = 1280;
  k.output_height = 720;
  k.upscale_factor = 2.0f;
  k.camera_type = CAMERA_PERSPECTIVE;
  k.reset_generation = 1;
  k.cam_pos[0] = 0.0f;
  k.cam_pos[1] = -5.0f;
  k.cam_pos[2] = 2.0f;
  k.cam_dir[0] = 0.0f;
  k.cam_dir[1] = 1.0f;
  k.cam_dir[2] = 0.0f;
  k.valid = true;
  return k;
}

}  // namespace

TEST(bevel_metalfx, enum_and_string_roundtrip)
{
  EXPECT_EQ(int(DENOISER_METALFX), 16);
  EXPECT_LT(int(DENOISER_METALFX), int(DENOISER_NUM));
  EXPECT_NE(DENOISER_ALL & DENOISER_METALFX, 0);
  EXPECT_STREQ(denoiserTypeToHumanReadable(DENOISER_METALFX), "MetalFX");

  const NodeEnum *type_enum = DenoiseParams::get_type_enum();
  ASSERT_NE(type_enum, nullptr);
  EXPECT_TRUE(type_enum->exists(ustring("metalfx")));
  EXPECT_TRUE(type_enum->exists(DENOISER_METALFX));
  EXPECT_EQ((*type_enum)["metalfx"], int(DENOISER_METALFX));
  EXPECT_EQ((*type_enum)[DENOISER_METALFX], ustring("metalfx"));

  /* Verify compiled flag matches preprocessor macro. */
#ifdef WITH_METAL
  EXPECT_TRUE(bevel_metalfx_is_compiled());
#else
  EXPECT_FALSE(bevel_metalfx_is_compiled());
#endif
}

TEST(bevel_metalfx, camera_matrices_perspective_and_orthographic)
{
  EXPECT_TRUE(bevel_metalfx_supports_camera(CAMERA_PERSPECTIVE));
  EXPECT_TRUE(bevel_metalfx_supports_camera(CAMERA_ORTHOGRAPHIC));
  EXPECT_FALSE(bevel_metalfx_supports_camera(CAMERA_PANORAMA));
  EXPECT_FALSE(bevel_metalfx_supports_camera(CAMERA_CUSTOM));

  /* 1. Perspective camera with non-trivial pose and aspect ratio. */
  {
    const float fov = M_PI_2_F; /* 90 deg -> tan(fov/2) = 1.0 */
    const float nearclip = 0.25f;
    const float farclip = 250.0f;
    const float aspect = 16.0f / 9.0f;

    BoundBox2D viewplane;
    viewplane.left = -aspect;
    viewplane.right = aspect;
    viewplane.bottom = -1.0f;
    viewplane.top = 1.0f;

    const Transform camtoworld = transform_translate(3.0f, -4.0f, 1.5f) *
                                 transform_rotate(0.4f, make_float3(0.0f, 1.0f, 0.0f));

    BevelMetalFXCameraState cam;
    cam.type = CAMERA_PERSPECTIVE;
    cam.worldtocam = transform_inverse(camtoworld);
    cam.camtondc = transform_from_viewplane(viewplane) *
                   projection_perspective(fov, nearclip, farclip);
    cam.nearclip = nearclip;
    cam.farclip = farclip;
    cam.full_width = 1920;
    cam.full_height = 1080;

    BevelMetalFXMatrices mat;
    ASSERT_TRUE(bevel_metalfx_compute_camera_matrices(cam, mat));

    for (int i = 0; i < 16; ++i) {
      EXPECT_TRUE(std::isfinite(mat.world_to_view[i]));
      EXPECT_TRUE(std::isfinite(mat.view_to_clip[i]));
    }

    /* World camera origin must map to view origin (0, 0, 0, 1). */
    const float3 cam_origin = transform_get_translation(&camtoworld);
    const float4 v_origin = mul_col_major(
        mat.world_to_view, make_float4(cam_origin.x, cam_origin.y, cam_origin.z, 1.0f));
    EXPECT_NEAR(v_origin.x, 0.0f, 1e-4f);
    EXPECT_NEAR(v_origin.y, 0.0f, 1e-4f);
    EXPECT_NEAR(v_origin.z, 0.0f, 1e-4f);
    EXPECT_NEAR(v_origin.w, 1.0f, 1e-5f);

    /* Metal NDC z must map near -> 0.0, far -> 1.0, mid -> (0, 1). */
    const float3 ndc_near = project_to_ndc(mat.view_to_clip, make_float3(0.0f, 0.0f, nearclip));
    const float3 ndc_far = project_to_ndc(mat.view_to_clip, make_float3(0.0f, 0.0f, farclip));
    const float3 ndc_mid = project_to_ndc(mat.view_to_clip, make_float3(0.0f, 0.0f, 10.0f));

    EXPECT_NEAR(ndc_near.x, 0.0f, 1e-5f);
    EXPECT_NEAR(ndc_near.y, 0.0f, 1e-5f);
    EXPECT_NEAR(ndc_near.z, 0.0f, 1e-5f);

    EXPECT_NEAR(ndc_far.x, 0.0f, 1e-5f);
    EXPECT_NEAR(ndc_far.y, 0.0f, 1e-5f);
    EXPECT_NEAR(ndc_far.z, 1.0f, 1e-5f);

    EXPECT_GT(ndc_mid.z, 0.0f);
    EXPECT_LT(ndc_mid.z, 1.0f);

    /* Frustum right/top edge at z = 1.0 must map to (+1, +1) in Metal NDC. */
    const float3 ndc_tr = project_to_ndc(mat.view_to_clip, make_float3(aspect, 1.0f, 1.0f));
    const float3 ndc_bl = project_to_ndc(mat.view_to_clip, make_float3(-aspect, -1.0f, 1.0f));
    EXPECT_NEAR(ndc_tr.x, 1.0f, 1e-4f);
    EXPECT_NEAR(ndc_tr.y, 1.0f, 1e-4f);
    EXPECT_NEAR(ndc_bl.x, -1.0f, 1e-4f);
    EXPECT_NEAR(ndc_bl.y, -1.0f, 1e-4f);
  }

  /* 2. Orthographic camera (including Cycles negative nearclip = -farclip / 2). */
  {
    const float nearclip = -50.0f;
    const float farclip = 100.0f;

    BoundBox2D viewplane;
    viewplane.left = -4.0f;
    viewplane.right = 4.0f;
    viewplane.bottom = -2.0f;
    viewplane.top = 2.0f;

    BevelMetalFXCameraState cam;
    cam.type = CAMERA_ORTHOGRAPHIC;
    cam.worldtocam = transform_identity();
    cam.camtondc = transform_from_viewplane(viewplane) *
                   projection_orthographic(nearclip, farclip);
    cam.nearclip = nearclip;
    cam.farclip = farclip;

    BevelMetalFXMatrices mat;
    ASSERT_TRUE(bevel_metalfx_compute_camera_matrices(cam, mat));

    const float3 ndc_near = project_to_ndc(mat.view_to_clip, make_float3(0.0f, 0.0f, nearclip));
    const float3 ndc_far = project_to_ndc(mat.view_to_clip, make_float3(0.0f, 0.0f, farclip));
    const float3 ndc_mid = project_to_ndc(
        mat.view_to_clip, make_float3(0.0f, 0.0f, 0.5f * (nearclip + farclip)));
    const float3 ndc_tr = project_to_ndc(mat.view_to_clip, make_float3(4.0f, 2.0f, nearclip));
    const float3 ndc_bl = project_to_ndc(mat.view_to_clip, make_float3(-4.0f, -2.0f, farclip));

    EXPECT_NEAR(ndc_near.z, 0.0f, 1e-5f);
    EXPECT_NEAR(ndc_far.z, 1.0f, 1e-5f);
    EXPECT_NEAR(ndc_mid.z, 0.5f, 1e-5f);
    EXPECT_NEAR(ndc_tr.x, 1.0f, 1e-5f);
    EXPECT_NEAR(ndc_tr.y, 1.0f, 1e-5f);
    EXPECT_NEAR(ndc_bl.x, -1.0f, 1e-5f);
    EXPECT_NEAR(ndc_bl.y, -1.0f, 1e-5f);
  }

  /* 3. Unsupported cameras & degenerate clip planes must return false. */
  {
    BevelMetalFXCameraState cam;
    BevelMetalFXMatrices mat;

    cam.type = CAMERA_PANORAMA;
    EXPECT_FALSE(bevel_metalfx_compute_camera_matrices(cam, mat));

    cam.type = CAMERA_CUSTOM;
    EXPECT_FALSE(bevel_metalfx_compute_camera_matrices(cam, mat));

    cam.type = CAMERA_PERSPECTIVE;
    cam.camtondc = projection_perspective(M_PI_2_F, 0.1f, 100.0f);
    cam.nearclip = 10.0f;
    cam.farclip = 10.0f;
    EXPECT_FALSE(bevel_metalfx_compute_camera_matrices(cam, mat));

    cam.nearclip = 20.0f;
    cam.farclip = 10.0f;
    EXPECT_FALSE(bevel_metalfx_compute_camera_matrices(cam, mat));

    cam.nearclip = -1.0f;
    cam.farclip = 100.0f;
    EXPECT_FALSE(bevel_metalfx_compute_camera_matrices(cam, mat));

    cam.nearclip = std::numeric_limits<float>::quiet_NaN();
    cam.farclip = 100.0f;
    EXPECT_FALSE(bevel_metalfx_compute_camera_matrices(cam, mat));
  }
}

TEST(bevel_metalfx, dimensions_quality_and_required_passes)
{
  /* Dimension and upscale factor validation. */
  EXPECT_TRUE(bevel_metalfx_validate_dimensions(32, 32, 32, 32, 1.0f));
  EXPECT_TRUE(bevel_metalfx_validate_dimensions(640, 360, 1280, 720, 2.0f));
  EXPECT_TRUE(bevel_metalfx_validate_dimensions(640, 360, 1920, 1080, 3.0f));

  EXPECT_FALSE(bevel_metalfx_validate_dimensions(31, 32, 64, 64, 1.0f));
  EXPECT_FALSE(bevel_metalfx_validate_dimensions(32, 31, 64, 64, 1.0f));
  EXPECT_FALSE(bevel_metalfx_validate_dimensions(32, 32, 31, 64, 1.0f));
  EXPECT_FALSE(bevel_metalfx_validate_dimensions(32, 32, 64, 31, 1.0f));
  EXPECT_FALSE(bevel_metalfx_validate_dimensions(640, 360, 1280, 720, 0.99f));
  EXPECT_FALSE(bevel_metalfx_validate_dimensions(640, 360, 1280, 720, 3.01f));
  EXPECT_FALSE(bevel_metalfx_validate_dimensions(
      640, 360, 1280, 720, std::numeric_limits<float>::quiet_NaN()));

  /* Upscale quality enum mapping (0..4 + invalid fallback). */
  DenoiserQuality q = DENOISER_QUALITY_HIGH;
  float factor = 0.0f;

  bevel_metalfx_upscale_from_quality(0, q, factor);
  EXPECT_EQ(q, DENOISER_QUALITY_HIGH);
  EXPECT_FLOAT_EQ(factor, 1.0f);

  bevel_metalfx_upscale_from_quality(1, q, factor);
  EXPECT_EQ(q, DENOISER_QUALITY_HIGH);
  EXPECT_FLOAT_EQ(factor, 1.5f);

  bevel_metalfx_upscale_from_quality(2, q, factor);
  EXPECT_EQ(q, DENOISER_QUALITY_BALANCED);
  EXPECT_NEAR(factor, 1.7241379f, 1e-4f);

  bevel_metalfx_upscale_from_quality(3, q, factor);
  EXPECT_EQ(q, DENOISER_QUALITY_FAST);
  EXPECT_FLOAT_EQ(factor, 2.0f);

  bevel_metalfx_upscale_from_quality(4, q, factor);
  EXPECT_EQ(q, DENOISER_QUALITY_FAST);
  EXPECT_FLOAT_EQ(factor, 3.0f);

  bevel_metalfx_upscale_from_quality(99, q, factor);
  EXPECT_EQ(q, DENOISER_QUALITY_BALANCED);
  EXPECT_GE(factor, 1.0f);
  EXPECT_LE(factor, 3.0f);

  /* Required guiding passes bitmask. */
  const int passes = bevel_metalfx_required_passes();
  EXPECT_NE(passes & DENOISER_PASS_ALBEDO, 0);
  EXPECT_NE(passes & DENOISER_PASS_SPECULAR_ALBEDO, 0);
  EXPECT_NE(passes & DENOISER_PASS_NORMAL, 0);
  EXPECT_NE(passes & DENOISER_PASS_ROUGHNESS, 0);
  EXPECT_NE(passes & DENOISER_PASS_DEPTH, 0);
  EXPECT_NE(passes & DENOISER_PASS_BACKWARD_MOTION, 0);
  EXPECT_EQ(passes & DENOISER_PASS_SPECULAR_MOTION, 0);
}

TEST(bevel_metalfx, history_reset_state_machine)
{
  const BevelMetalFXHistoryKey base = make_valid_key();

  /* Steady camera with sub-pixel jitter at sample >= 2 keeps history. */
  EXPECT_FALSE(bevel_metalfx_should_reset_history(base, base, 2));
  EXPECT_FALSE(bevel_metalfx_should_reset_history(base, base, 16));

  /* Small smooth camera pan/orbit keeps history. */
  {
    BevelMetalFXHistoryKey smooth = base;
    smooth.cam_pos[0] += 0.1f;
    smooth.cam_dir[0] = 0.05f;
    smooth.cam_dir[1] = 0.99875f;
    EXPECT_FALSE(bevel_metalfx_should_reset_history(base, smooth, 4));
  }

  /* First frame (!prev.valid) or num_samples <= 0 forces reset; interactive 1-spp retains history.
   */
  {
    BevelMetalFXHistoryKey invalid_prev = base;
    invalid_prev.valid = false;
    EXPECT_TRUE(bevel_metalfx_should_reset_history(invalid_prev, base, 4));
    EXPECT_TRUE(bevel_metalfx_should_reset_history(invalid_prev, base, 1));
    EXPECT_FALSE(bevel_metalfx_should_reset_history(base, base, 1));
    EXPECT_TRUE(bevel_metalfx_should_reset_history(base, base, 0));
  }

  /* Input or output resize forces reset. */
  {
    BevelMetalFXHistoryKey resized = base;
    resized.output_width = 1920;
    EXPECT_TRUE(bevel_metalfx_should_reset_history(base, resized, 4));

    BevelMetalFXHistoryKey resized_in = base;
    resized_in.input_height = 480;
    EXPECT_TRUE(bevel_metalfx_should_reset_history(base, resized_in, 4));
  }

  /* Upscale factor change forces reset. */
  {
    BevelMetalFXHistoryKey changed_scale = base;
    changed_scale.upscale_factor = 1.5f;
    EXPECT_TRUE(bevel_metalfx_should_reset_history(base, changed_scale, 4));
  }

  /* Camera type change forces reset. */
  {
    BevelMetalFXHistoryKey ortho = base;
    ortho.camera_type = CAMERA_ORTHOGRAPHIC;
    EXPECT_TRUE(bevel_metalfx_should_reset_history(base, ortho, 4));
  }

  /* Reset generation change forces reset. */
  {
    BevelMetalFXHistoryKey bumped = base;
    bumped.reset_generation = base.reset_generation + 1;
    EXPECT_TRUE(bevel_metalfx_should_reset_history(base, bumped, 4));
  }

  /* Large camera teleport forces reset. */
  {
    BevelMetalFXHistoryKey teleport = base;
    teleport.cam_pos[0] += 50.0f;
    EXPECT_TRUE(bevel_metalfx_should_reset_history(base, teleport, 4));
  }

  /* Large camera orientation jump (90 deg) forces reset. */
  {
    BevelMetalFXHistoryKey flipped = base;
    flipped.cam_dir[0] = 1.0f;
    flipped.cam_dir[1] = 0.0f;
    flipped.cam_dir[2] = 0.0f;
    EXPECT_TRUE(bevel_metalfx_should_reset_history(base, flipped, 4));
  }
}

TEST(bevel_metalfx, interactive_1spp_history_retention_regression)
{
  const BevelMetalFXHistoryKey prev = make_valid_key();

  /* Steady 1-spp interactive frame preserves temporal history. */
  EXPECT_FALSE(bevel_metalfx_should_reset_history(prev, prev, 1));

  /* Smooth camera orbit (same reset_generation, small translation & rotation) preserves history. */
  {
    BevelMetalFXHistoryKey orbit = prev;
    orbit.cam_pos[0] += 0.25f;
    orbit.cam_pos[2] -= 0.10f;
    orbit.cam_dir[0] = 0.08f;
    orbit.cam_dir[1] = std::sqrt(1.0f - 0.08f * 0.08f);
    orbit.cam_dir[2] = 0.0f;
    EXPECT_FALSE(bevel_metalfx_should_reset_history(prev, orbit, 1));
  }

  /* Scene/shader edit bumps reset_generation and forces reset even at 1 spp. */
  {
    BevelMetalFXHistoryKey scene_edit = prev;
    scene_edit.reset_generation = prev.reset_generation + 1;
    EXPECT_TRUE(bevel_metalfx_should_reset_history(prev, scene_edit, 1));
  }

  /* Camera teleport or large orientation snap still resets history at 1 spp. */
  {
    BevelMetalFXHistoryKey teleport = prev;
    teleport.cam_pos[0] += BEVEL_METALFX_HISTORY_RESET_MAX_DIST + 5.0f;
    EXPECT_TRUE(bevel_metalfx_should_reset_history(prev, teleport, 1));

    BevelMetalFXHistoryKey snap_rot = prev;
    snap_rot.cam_dir[0] = 1.0f;
    snap_rot.cam_dir[1] = 0.0f;
    snap_rot.cam_dir[2] = 0.0f;
    EXPECT_TRUE(bevel_metalfx_should_reset_history(prev, snap_rot, 1));
  }
}

TEST(bevel_metalfx, cross_platform_fallback_safety)
{
  Stats stats;
  Profiler profiler;

  DeviceInfo cpu_info;
  cpu_info.type = DEVICE_CPU;
  cpu_info.id = "CPU";
  cpu_info.description = "Mock CPU";
  cpu_info.denoisers = DENOISER_OPENIMAGEDENOISE;

  DeviceInfo cuda_info;
  cuda_info.type = DEVICE_CUDA;
  cuda_info.id = "CUDA_0";
  cuda_info.description = "Mock CUDA GPU";
  cuda_info.denoisers = DENOISER_OPENIMAGEDENOISE | DENOISER_OPTIX;

  EXPECT_FALSE(Denoiser::is_device_supported(DENOISER_METALFX, cpu_info));
  EXPECT_FALSE(Denoiser::is_device_supported(DENOISER_METALFX, cuda_info));

  unique_ptr<Device> cpu_dev = device_dummy_create(cpu_info, stats, profiler, true);
  unique_ptr<Device> cuda_dev = device_dummy_create(cuda_info, stats, profiler, true);
  GraphicsInteropDevice interop;
  Device *single_device = nullptr;

  /* Requesting DENOISER_METALFX on CPU falls back cleanly to CPU OIDN with 1.0x upscale. */
  {
    DenoiseParams params;
    params.use = true;
    params.type = DENOISER_METALFX;
    params.upscale_factor = 2.0f;

    EXPECT_FALSE(use_metalfx_denoiser(cpu_dev.get(), params));

    const DenoiseParams effective = get_effective_denoise_params(
        cpu_dev.get(), cpu_dev.get(), params, interop, single_device);
    EXPECT_EQ(effective.type, DENOISER_OPENIMAGEDENOISE);
    EXPECT_FALSE(effective.use_gpu);
    EXPECT_FLOAT_EQ(effective.upscale_factor, 1.0f);
  }

  /* Requesting DENOISER_METALFX on non-Metal GPU also falls back cleanly to CPU OIDN 1.0x. */
  {
    DenoiseParams params;
    params.use = true;
    params.type = DENOISER_METALFX;
    params.upscale_factor = 3.0f;

    EXPECT_FALSE(use_metalfx_denoiser(cuda_dev.get(), params));

    const DenoiseParams effective = get_effective_denoise_params(
        cuda_dev.get(), cpu_dev.get(), params, interop, single_device);
    EXPECT_EQ(effective.type, DENOISER_OPENIMAGEDENOISE);
    EXPECT_FALSE(effective.use_gpu);
    EXPECT_FLOAT_EQ(effective.upscale_factor, 1.0f);
  }

#ifndef WITH_METAL
  /* Even if a mock Metal DeviceInfo sets DENOISER_METALFX on Windows/Linux, it stays unsupported
   * and falls back cleanly to OIDN 1.0x. */
  {
    DeviceInfo metal_info;
    metal_info.type = DEVICE_METAL;
    metal_info.id = "METAL_0";
    metal_info.description = "Mock Metal GPU";
    metal_info.denoisers = DENOISER_METALFX | DENOISER_OPENIMAGEDENOISE;

    EXPECT_FALSE(Denoiser::is_device_supported(DENOISER_METALFX, metal_info));

    unique_ptr<Device> metal_dev = device_dummy_create(metal_info, stats, profiler, true);
    DenoiseParams params;
    params.use = true;
    params.type = DENOISER_METALFX;
    params.upscale_factor = 2.0f;

    const DenoiseParams effective = get_effective_denoise_params(
        metal_dev.get(), cpu_dev.get(), params, interop, single_device);
    EXPECT_EQ(effective.type, DENOISER_OPENIMAGEDENOISE);
    EXPECT_FALSE(effective.use_gpu);
    EXPECT_FLOAT_EQ(effective.upscale_factor, 1.0f);
  }
#endif
}

CCL_NAMESPACE_END
