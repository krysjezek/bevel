/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <gtest/gtest.h>

#include <cmath>

#include "device/device.h"
#include "kernel/types.h"
#include "scene/bevel_displacement.h"
#include "scene/camera.h"
#include "scene/integrator.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "subd/bevel_split_parallel.h"
#include "subd/dice.h"
#include "subd/patch.h"
#include "subd/split.h"
#include "util/colorspace.h"
#include "util/math_float3.h"
#include "util/profiling.h"
#include "util/stats.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

TEST(bevel_disp, ShaderEligibilityAndLegacySafety)
{
  EXPECT_FALSE(bevel_disp_shader_wants_true_disp(nullptr, true));
  EXPECT_FALSE(bevel_disp_mesh_wants_auto_subd(nullptr, true));

  Shader shader;
  shader.has_displacement = true;
  shader.set_displacement_method(DISPLACE_BUMP);
  shader.set_bevel_disp_one_switch(false);
  shader.set_bevel_disp_linked(false);

  /* Legacy Bump-only material MUST NEVER auto-subdivide when linked == false. */
  EXPECT_FALSE(bevel_disp_shader_wants_true_disp(&shader, true));
  shader.set_bevel_disp_one_switch(true);
  EXPECT_FALSE(bevel_disp_shader_wants_true_disp(&shader, true));
  EXPECT_FALSE(bevel_disp_shader_has_true_displacement(&shader, true));

  /* Explicit opt-in of BOTH one_switch and linked promotes Bump-only material. */
  shader.set_bevel_disp_linked(true);
  EXPECT_TRUE(bevel_disp_shader_wants_true_disp(&shader, true));
  EXPECT_TRUE(bevel_disp_shader_has_true_displacement(&shader, true));
  /* Disabled in Stock mode (`bevel_enabled == false`). */
  EXPECT_FALSE(bevel_disp_shader_wants_true_disp(&shader, false));
  EXPECT_FALSE(bevel_disp_shader_has_true_displacement(&shader, false));

  /* Explicit DISPLACE_BOTH / DISPLACE_TRUE material activates with one_switch alone. */
  shader.set_displacement_method(DISPLACE_BOTH);
  shader.set_bevel_disp_linked(false);
  shader.set_bevel_disp_one_switch(true);
  EXPECT_TRUE(bevel_disp_shader_wants_true_disp(&shader, true));
  EXPECT_FALSE(bevel_disp_shader_wants_true_disp(&shader, false));

  /* Opt-in: DISPLACE_BOTH with both flags false stays off. */
  shader.set_bevel_disp_one_switch(false);
  EXPECT_FALSE(bevel_disp_shader_wants_true_disp(&shader, true));

  /* Linked flag on DISPLACE_TRUE activates auto-subd when bevel_enabled. */
  shader.set_displacement_method(DISPLACE_TRUE);
  shader.set_bevel_disp_linked(true);
  EXPECT_TRUE(bevel_disp_shader_wants_true_disp(&shader, true));
}

TEST(bevel_disp, LodBucketingDistanceFloorAndBehindCameraCull)
{
  BevelDispCameraPose cam;
  cam.origin = make_float3(0.0f, 0.0f, 0.0f);
  cam.forward = make_float3(0.0f, 0.0f, 1.0f);
  vector<BevelDispCameraPose> cams = {cam};

  /* Near-camera distance floor: instance at dist = 0.05 with diag = 4.0 -> floor = 1.0. */
  BevelDispInstanceBounds near_inst;
  near_inst.world_center = make_float3(0.0f, 0.0f, 0.05f);
  near_inst.world_bbox_diag = 4.0f;
  const BevelDispLodBucket near_lod = bevel_disp_select_lod_bucket({near_inst}, cams);
  EXPECT_GE(near_lod.effective_distance, 0.25f * near_inst.world_bbox_diag - 1e-5f);
  EXPECT_EQ(near_lod.bucket_index, 0);
  EXPECT_FALSE(near_lod.all_behind_camera);
  EXPECT_FLOAT_EQ(near_lod.dicing_rate_scale, 1.0f);

  /* Logarithmic bucketing across increasing distances, capped at K <= 4 (indices 0..3). */
  int prev_bucket = -1;
  for (const float dist : {1.0f, 5.0f, 20.0f, 100.0f, 10000.0f}) {
    BevelDispInstanceBounds inst;
    inst.world_center = make_float3(0.0f, 0.0f, dist);
    inst.world_bbox_diag = 4.0f; /* floor_dist = 1.0 */
    const BevelDispLodBucket lod = bevel_disp_select_lod_bucket({inst}, cams);
    EXPECT_GE(lod.bucket_index, 0);
    EXPECT_LT(lod.bucket_index, BEVEL_DISP_MAX_LOD_BUCKETS);
    EXPECT_GE(lod.bucket_index, prev_bucket);
    prev_bucket = lod.bucket_index;
  }
  EXPECT_EQ(prev_bucket, BEVEL_DISP_MAX_LOD_BUCKETS - 1);

  /* Behind-camera culling: close instance behind camera is ignored when another is in front. */
  BevelDispInstanceBounds behind_close;
  behind_close.world_center = make_float3(0.0f, 0.0f, -3.0f);
  behind_close.world_bbox_diag = 1.0f;

  BevelDispInstanceBounds front_far;
  front_far.world_center = make_float3(0.0f, 0.0f, 20.0f);
  front_far.world_bbox_diag = 4.0f;

  const BevelDispLodBucket mixed_lod = bevel_disp_select_lod_bucket({behind_close, front_far},
                                                                    cams);
  EXPECT_FALSE(mixed_lod.all_behind_camera);
  EXPECT_NEAR(mixed_lod.effective_distance, 20.0f, 1e-4f);
  EXPECT_GE(mixed_lod.bucket_index, 2);

  /* All instances behind camera: fallback keeps valid distance and marks all_behind_camera. */
  const BevelDispLodBucket all_behind_lod = bevel_disp_select_lod_bucket({behind_close}, cams);
  EXPECT_TRUE(all_behind_lod.all_behind_camera);
  EXPECT_GT(all_behind_lod.dicing_rate_scale, 1.0f);
}

TEST(bevel_disp, ShotFreezeHashStabilityAcrossCameraOrbit)
{
  BevelDispCameraPose cam_a;
  cam_a.origin = make_float3(5.0f, 0.0f, 2.0f);
  cam_a.forward = safe_normalize(make_float3(-5.0f, 0.0f, -2.0f));

  BevelDispCameraPose cam_b;
  cam_b.origin = make_float3(-3.5f, 3.5f, 2.0f);
  cam_b.forward = safe_normalize(make_float3(3.5f, -3.5f, -2.0f));

  const float3 bb_min = make_float3(-1.0f, -1.0f, -1.0f);
  const float3 bb_max = make_float3(1.0f, 1.0f, 1.0f);

  const uint64_t h_frozen_a = bevel_disp_shot_freeze_hash(
      256, 200, bb_min, bb_max, 1.0f, 10, 1.0f, true, &cam_a);
  const uint64_t h_frozen_b = bevel_disp_shot_freeze_hash(
      256, 200, bb_min, bb_max, 1.0f, 10, 1.0f, true, &cam_b);
  EXPECT_EQ(h_frozen_a, h_frozen_b);

  /* Unfrozen hash changes when camera orbits. */
  const uint64_t h_unfrozen_a = bevel_disp_shot_freeze_hash(
      256, 200, bb_min, bb_max, 1.0f, 10, 1.0f, false, &cam_a);
  const uint64_t h_unfrozen_b = bevel_disp_shot_freeze_hash(
      256, 200, bb_min, bb_max, 1.0f, 10, 1.0f, false, &cam_b);
  EXPECT_NE(h_unfrozen_a, h_unfrozen_b);

  /* Geometry or dicing parameter change invalidates frozen hash. */
  const uint64_t h_frozen_finer = bevel_disp_shot_freeze_hash(
      256, 200, bb_min, bb_max, 0.5f, 10, 1.0f, true, &cam_a);
  EXPECT_NE(h_frozen_a, h_frozen_finer);
}

TEST(bevel_disp, VramBudgetCoarsening)
{
  BevelDispBudgetInput in;
  in.num_base_faces = 10000;
  in.avg_edge_length = 1.0f;
  in.dicing_rate = 0.01f; /* 100 segs/edge -> 200M tris -> ~25 GB without budget! */
  in.max_level = 10;
  in.bytes_per_displaced_tri = 128;

  const size_t budget_bytes = 64ULL * 1024ULL * 1024ULL; /* 64 MB */
  const BevelDispBudgetResult clamped = bevel_disp_enforce_vram_budget(in, budget_bytes);
  EXPECT_TRUE(clamped.was_clamped);
  EXPECT_GT(clamped.adjusted_dicing_rate, in.dicing_rate);
  EXPECT_LT(clamped.adjusted_max_level, in.max_level);
  EXPECT_LE(clamped.estimated_bytes, budget_bytes);

  /* Small mesh well within budget is NOT clamped. */
  BevelDispBudgetInput small_in;
  small_in.num_base_faces = 16;
  small_in.avg_edge_length = 1.0f;
  small_in.dicing_rate = 0.25f;
  small_in.max_level = 8;
  small_in.bytes_per_displaced_tri = 128;
  const BevelDispBudgetResult unclamped = bevel_disp_enforce_vram_budget(small_in, budget_bytes);
  EXPECT_FALSE(unclamped.was_clamped);
  EXPECT_FLOAT_EQ(unclamped.adjusted_dicing_rate, small_in.dicing_rate);
  EXPECT_EQ(unclamped.adjusted_max_level, small_in.max_level);
}

TEST(bevel_disp, VramBudgetNeverInvertsNearFarLod)
{
  /* Regression test for Exp 2 empirical bug:
   * 1 near hero mesh at 3.6m + 8 far meshes at 30m under a 1024 MB scene budget.
   * Must NOT over-coarsen when total realistic memory fits within 1024 MB, and under ANY
   * budget (including tight budgets that force clamping), the near hero mesh must NEVER receive
   * a coarser dicing_rate than a far mesh with the same base material dicing_rate. */
  BevelDispCameraPose cam;
  cam.origin = make_float3(0.0f, 0.0f, 0.0f);
  cam.forward = make_float3(0.0f, 0.0f, 1.0f);
  cam.pixel_angular_size = 0.0004f; /* ~40 deg FOV @ 1920 px */
  const vector<BevelDispCameraPose> cams = {cam};

  const float mesh_diag = 3.8f; /* ~2.2m boulder -> floor_dist = 0.95m */
  const float avg_world_edge = 0.45f;
  const float base_dicing_rate = 1.0f;
  const int base_max_level = 10;

  BevelDispInstanceBounds near_inst;
  near_inst.world_center = make_float3(0.0f, 0.0f, 3.6f);
  near_inst.world_bbox_diag = mesh_diag;
  const BevelDispLodBucket near_lod = bevel_disp_select_lod_bucket({near_inst}, cams);

  BevelDispInstanceBounds far_inst;
  far_inst.world_center = make_float3(0.0f, 0.0f, 30.0f);
  far_inst.world_bbox_diag = mesh_diag;
  const BevelDispLodBucket far_lod = bevel_disp_select_lod_bucket({far_inst}, cams);
  EXPECT_LE(near_lod.dicing_rate_scale, far_lod.dicing_rate_scale);

  vector<BevelDispBudgetInput> scene_inputs;
  scene_inputs.reserve(9);

  /* Index 0: Near hero boulder at 3.6m. */
  {
    BevelDispBudgetInput hero;
    hero.num_base_faces = 96;
    hero.avg_edge_length = avg_world_edge / (near_lod.effective_distance * cam.pixel_angular_size);
    hero.dicing_rate = base_dicing_rate * near_lod.dicing_rate_scale;
    hero.max_level = clamp(base_max_level - near_lod.max_level_offset, 1, 12);
    hero.bytes_per_displaced_tri = 64;
    hero.visibility_factor = 0.40f;
    hero.screen_projected_area_px2 = 250000.0f; /* ~500x500 px on 1920x1080 */
    scene_inputs.push_back(hero);
  }

  /* Indices 1..8: 8 far cliffs at 30m. */
  for (int i = 0; i < 8; ++i) {
    BevelDispBudgetInput far_mesh;
    far_mesh.num_base_faces = 96;
    far_mesh.avg_edge_length = avg_world_edge /
                               (far_lod.effective_distance * cam.pixel_angular_size);
    far_mesh.dicing_rate = base_dicing_rate * far_lod.dicing_rate_scale;
    far_mesh.max_level = clamp(base_max_level - far_lod.max_level_offset, 1, 12);
    far_mesh.bytes_per_displaced_tri = 64;
    far_mesh.visibility_factor = 0.40f;
    far_mesh.screen_projected_area_px2 = 16000.0f; /* ~126x126 px at 30m */
    scene_inputs.push_back(far_mesh);
  }

  /* Case 1: 1024 MB budget -> total realistic memory fits well inside budget (no clamping!). */
  const size_t budget_1024mb = 1024ULL * 1024ULL * 1024ULL;
  const BevelDispSceneBudgetResult res_1024 = bevel_disp_enforce_scene_vram_budget(
      scene_inputs, budget_1024mb);
  ASSERT_EQ(res_1024.per_mesh.size(), 9u);
  EXPECT_FALSE(res_1024.was_clamped);
  EXPECT_FLOAT_EQ(res_1024.global_dicing_scale, 1.0f);
  EXPECT_LE(res_1024.total_estimated_bytes, budget_1024mb);
  EXPECT_FLOAT_EQ(res_1024.per_mesh[0].adjusted_dicing_rate, scene_inputs[0].dicing_rate);
  for (size_t i = 1; i < res_1024.per_mesh.size(); ++i) {
    EXPECT_LE(res_1024.per_mesh[0].adjusted_dicing_rate,
              res_1024.per_mesh[i].adjusted_dicing_rate);
    EXPECT_GE(res_1024.per_mesh[0].adjusted_max_level, res_1024.per_mesh[i].adjusted_max_level);
  }

  /* Case 2: Tight 32 MB budget -> forces global coarsening via ONE uniform scale factor,
   * strictly preserving near <= far dicing_rate monotonicity (zero LOD inversion!). */
  const size_t budget_32mb = 32ULL * 1024ULL * 1024ULL;
  const BevelDispSceneBudgetResult res_32 = bevel_disp_enforce_scene_vram_budget(
      scene_inputs, budget_32mb);
  ASSERT_EQ(res_32.per_mesh.size(), 9u);
  EXPECT_TRUE(res_32.was_clamped);
  EXPECT_GT(res_32.global_dicing_scale, 1.0f);
  EXPECT_LE(res_32.total_estimated_bytes, budget_32mb);
  for (size_t i = 1; i < res_32.per_mesh.size(); ++i) {
    EXPECT_LE(res_32.per_mesh[0].adjusted_dicing_rate, res_32.per_mesh[i].adjusted_dicing_rate);
    EXPECT_GE(res_32.per_mesh[0].adjusted_max_level, res_32.per_mesh[i].adjusted_max_level);
    EXPECT_NEAR(res_32.per_mesh[i].adjusted_dicing_rate / scene_inputs[i].dicing_rate,
                res_32.global_dicing_scale,
                1e-4f);
  }
}

TEST(bevel_disp, ParallelWeldNormalsAndOffsetsDeterminism)
{
  /* Exercise the parallel welding path (>= 4096 vertices) across 2048 split UV seam pairs. */
  constexpr size_t kNumQuadsPerSide = 2048;
  constexpr size_t kVertsPerPair = 4; /* 2 quads meeting along X=0 with duplicated seam verts. */
  const size_t num_verts = kNumQuadsPerSide * 2 * kVertsPerPair; /* 16384 verts */
  const size_t num_tris = kNumQuadsPerSide * 4;                  /* 8192 tris */

  vector<packed_float3> verts(num_verts);
  vector<int> tris(num_tris * 3);

  for (size_t q = 0; q < kNumQuadsPerSide; ++q) {
    const float y0 = static_cast<float>(q);
    const float y1 = static_cast<float>(q) + 0.8f;
    const size_t vb = q * 8;
    const size_t tb = q * 4;

    /* Left quad (sloped down to -Z at X=-1) */
    verts[vb + 0] = packed_float3(make_float3(-1.0f, y0, -0.5f));
    verts[vb + 1] = packed_float3(make_float3(0.0f, y0, 0.0f)); /* seam A bottom */
    verts[vb + 2] = packed_float3(make_float3(0.0f, y1, 0.0f)); /* seam A top */
    verts[vb + 3] = packed_float3(make_float3(-1.0f, y1, -0.5f));

    /* Right quad (sloped down to -Z at X=+1, split UV seam duplicates at X=0) */
    verts[vb + 4] = packed_float3(make_float3(0.0f, y0, 0.0f)); /* seam B bottom */
    verts[vb + 5] = packed_float3(make_float3(1.0f, y0, -0.5f));
    verts[vb + 6] = packed_float3(make_float3(1.0f, y1, -0.5f));
    verts[vb + 7] = packed_float3(make_float3(0.0f, y1, 0.0f)); /* seam B top */

    tris[(tb + 0) * 3 + 0] = static_cast<int>(vb + 0);
    tris[(tb + 0) * 3 + 1] = static_cast<int>(vb + 1);
    tris[(tb + 0) * 3 + 2] = static_cast<int>(vb + 2);
    tris[(tb + 1) * 3 + 0] = static_cast<int>(vb + 0);
    tris[(tb + 1) * 3 + 1] = static_cast<int>(vb + 2);
    tris[(tb + 1) * 3 + 2] = static_cast<int>(vb + 3);

    tris[(tb + 2) * 3 + 0] = static_cast<int>(vb + 4);
    tris[(tb + 2) * 3 + 1] = static_cast<int>(vb + 5);
    tris[(tb + 2) * 3 + 2] = static_cast<int>(vb + 6);
    tris[(tb + 3) * 3 + 0] = static_cast<int>(vb + 4);
    tris[(tb + 3) * 3 + 1] = static_cast<int>(vb + 6);
    tris[(tb + 3) * 3 + 2] = static_cast<int>(vb + 7);
  }

  vector<float3> weld_N_a, weld_N_b;
  vector<int> groups_a, groups_b;
  EXPECT_TRUE(bevel_disp_compute_weld_normals(
      verts.data(), num_verts, tris.data(), num_tris, weld_N_a, &groups_a, 1e-5f));
  EXPECT_TRUE(bevel_disp_compute_weld_normals(
      verts.data(), num_verts, tris.data(), num_tris, weld_N_b, &groups_b, 1e-5f));

  ASSERT_EQ(groups_a.size(), num_verts);
  ASSERT_EQ(groups_b.size(), num_verts);

  vector<bool> displaced(num_verts, true);
  vector<float3> offsets_a(num_verts, zero_float3());
  for (size_t q = 0; q < kNumQuadsPerSide; ++q) {
    const size_t vb = q * 8;
    const float phase = 0.001f * static_cast<float>(q);
    offsets_a[vb + 1] = make_float3(-0.1f, 0.0f, 0.4f + phase);
    offsets_a[vb + 4] = make_float3(0.1f, 0.0f, 0.2f + phase);
    offsets_a[vb + 2] = make_float3(-0.05f, 0.0f, 0.3f + phase);
    offsets_a[vb + 7] = make_float3(0.05f, 0.0f, 0.3f + phase);
  }
  vector<float3> offsets_b = offsets_a;

  bevel_disp_weld_offsets(groups_a, displaced, offsets_a);
  bevel_disp_weld_offsets(groups_b, displaced, offsets_b);

  for (size_t q = 0; q < kNumQuadsPerSide; ++q) {
    const size_t vb = q * 8;
    EXPECT_EQ(groups_a[vb + 1], groups_a[vb + 4]);
    EXPECT_EQ(groups_a[vb + 2], groups_a[vb + 7]);
    EXPECT_NEAR(weld_N_a[vb + 1].z, 1.0f, 1e-5f);
    EXPECT_NEAR(len(weld_N_a[vb + 1] - weld_N_a[vb + 4]), 0.0f, 1e-6f);
    EXPECT_NEAR(len(offsets_a[vb + 1] - offsets_a[vb + 4]), 0.0f, 1e-6f);
    EXPECT_NEAR(offsets_a[vb + 1].x, 0.0f, 1e-6f);
    EXPECT_NEAR(offsets_a[vb + 1].z, 0.3f + 0.001f * static_cast<float>(q), 1e-5f);
  }

  for (size_t v = 0; v < num_verts; ++v) {
    EXPECT_EQ(groups_a[v], groups_b[v]);
    EXPECT_FLOAT_EQ(weld_N_a[v].x, weld_N_b[v].x);
    EXPECT_FLOAT_EQ(weld_N_a[v].y, weld_N_b[v].y);
    EXPECT_FLOAT_EQ(weld_N_a[v].z, weld_N_b[v].z);
    EXPECT_FLOAT_EQ(offsets_a[v].x, offsets_b[v].x);
    EXPECT_FLOAT_EQ(offsets_a[v].y, offsets_b[v].y);
    EXPECT_FLOAT_EQ(offsets_a[v].z, offsets_b[v].z);
  }
}

TEST(bevel_disp, WeldNormalContinuityAcrossSplitUvSeam)
{
  /* Two angled quads meeting at X=0 along a split UV seam (duplicate vertices at (0,0,0) and
   * (0,1,0): v1/v4 share (0,0,0), v2/v7 share (0,1,0)). */
  const packed_float3 verts[8] = {
      packed_float3(make_float3(-1.0f, 0.0f, -0.5f)), /* 0 */
      packed_float3(make_float3(0.0f, 0.0f, 0.0f)),   /* 1 (seam bottom A) */
      packed_float3(make_float3(0.0f, 1.0f, 0.0f)),   /* 2 (seam top A) */
      packed_float3(make_float3(-1.0f, 1.0f, -0.5f)), /* 3 */
      packed_float3(make_float3(0.0f, 0.0f, 0.0f)),   /* 4 (seam bottom B) */
      packed_float3(make_float3(1.0f, 0.0f, -0.5f)),  /* 5 */
      packed_float3(make_float3(1.0f, 1.0f, -0.5f)),  /* 6 */
      packed_float3(make_float3(0.0f, 1.0f, 0.0f)),   /* 7 (seam top B) */
  };
  const int tris[12] = {
      0, 1, 2, 0, 2, 3, /* Left quad */
      4, 5, 6, 4, 6, 7, /* Right quad */
  };

  vector<float3> weld_N;
  vector<int> weld_groups;
  const bool has_seams = bevel_disp_compute_weld_normals(
      verts, 8, tris, 4, weld_N, &weld_groups, 1e-5f);
  EXPECT_TRUE(has_seams);
  EXPECT_EQ(weld_groups[1], weld_groups[4]);
  EXPECT_EQ(weld_groups[2], weld_groups[7]);

  /* Weld normals across split seam must be identical and point along +Z. */
  EXPECT_NEAR(len(weld_N[1] - weld_N[4]), 0.0f, 1e-6f);
  EXPECT_NEAR(len(weld_N[2] - weld_N[7]), 0.0f, 1e-6f);
  EXPECT_NEAR(weld_N[1].z, 1.0f, 1e-5f);
  EXPECT_NEAR(weld_N[2].z, 1.0f, 1e-5f);

  /* Differing displacement offsets on either side of the UV seam weld to identical displacement. */
  vector<bool> displaced(8, true);
  vector<float3> offsets(8, zero_float3());
  offsets[1] = make_float3(-0.1f, 0.0f, 0.4f);
  offsets[4] = make_float3(0.1f, 0.0f, 0.2f);
  offsets[2] = make_float3(-0.05f, 0.0f, 0.3f);
  offsets[7] = make_float3(0.05f, 0.0f, 0.3f);

  bevel_disp_weld_offsets(weld_groups, displaced, offsets);
  EXPECT_NEAR(len(offsets[1] - offsets[4]), 0.0f, 1e-6f);
  EXPECT_NEAR(len(offsets[2] - offsets[7]), 0.0f, 1e-6f);
  EXPECT_NEAR(offsets[1].x, 0.0f, 1e-6f);
  EXPECT_NEAR(offsets[1].z, 0.3f, 1e-6f);
}

TEST(bevel_disp, ParallelDiagSplitDeterminism)
{
  BevelDispSplitConfig cfg;
  EXPECT_TRUE(bevel_split_should_parallelize(128, cfg));
  EXPECT_FALSE(bevel_split_should_parallelize(8, cfg));
  cfg.parallel_enabled = false;
  EXPECT_FALSE(bevel_split_should_parallelize(128, cfg));

  /* Curvature weight keeps flat detail at 1.0 when preserve_flat_detail is true. */
  const float3 n_up = make_float3(0.0f, 0.0f, 1.0f);
  EXPECT_FLOAT_EQ(
      bevel_split_compute_curvature_weight(n_up, n_up, n_up, n_up, &n_up, true), 1.0f);
  EXPECT_LT(
      bevel_split_compute_curvature_weight(n_up, n_up, n_up, n_up, &n_up, false), 1.0f);

  /* Build a 10x10 (100-quad) subd mesh and verify parallel DiagSplit matches sequential
   * subpatch count, triangle count, vertex count, and deterministic face ordering. */
  constexpr int N = 10;
  Mesh mesh;
  mesh.set_subdivision_type(Mesh::SUBDIVISION_LINEAR);
  mesh.resize_mesh((N + 1) * (N + 1), 0);
  mesh.resize_subd_faces(N * N, N * N * 4);

  Attribute *subd_P = mesh.subd_attributes.add(ATTR_STD_POSITION);
  packed_float3 *p_data = subd_P->data_for_write<packed_float3>();
  for (int y = 0; y <= N; ++y) {
    for (int x = 0; x <= N; ++x) {
      p_data[y * (N + 1) + x] = packed_float3(make_float3(float(x), float(y), 0.0f));
    }
  }

  vector<LinearQuadPatch> patches(N * N);
  for (int y = 0; y < N; ++y) {
    for (int x = 0; x < N; ++x) {
      const int f = y * N + x;
      const int v0 = y * (N + 1) + x;
      const int v1 = y * (N + 1) + (x + 1);
      const int v2 = (y + 1) * (N + 1) + (x + 1);
      const int v3 = (y + 1) * (N + 1) + x;
      mesh.get_subd_start_corner()[f] = f * 4;
      mesh.get_subd_num_corners()[f] = 4;
      mesh.get_subd_shader()[f] = 0;
      mesh.get_subd_smooth()[f] = true;
      mesh.get_subd_ptex_offset()[f] = f;
      mesh.get_subd_face_corners()[f * 4 + 0] = v0;
      mesh.get_subd_face_corners()[f * 4 + 1] = v1;
      mesh.get_subd_face_corners()[f * 4 + 2] = v2;
      mesh.get_subd_face_corners()[f * 4 + 3] = v3;

      LinearQuadPatch &p = patches[f];
      p.patch_index = f;
      p.from_ngon = false;
      p.shader = 0;
      p.smooth = true;
      p.hull[0] = float3(p_data[v0]);
      p.hull[1] = float3(p_data[v1]);
      p.hull[2] = float3(p_data[v3]);
      p.hull[3] = float3(p_data[v2]);
    }
  }
  mesh.set_num_subd_faces(N * N);

  SubdParams params(&mesh);
  params.dicing_rate = 0.25f;
  params.max_level = 6;
  params.camera = nullptr;

  DiagSplit seq_split(params);
  seq_split.split_patches(patches.data(), sizeof(LinearQuadPatch));

  DiagSplit par_split(params);
  BevelDispSplitConfig par_cfg;
  par_cfg.parallel_enabled = true;
  par_split.set_bevel_config(par_cfg);
  par_split.split_patches(patches.data(), sizeof(LinearQuadPatch));

  EXPECT_EQ(par_split.get_num_subpatches(), seq_split.get_num_subpatches());
  EXPECT_EQ(par_split.get_num_triangles(), seq_split.get_num_triangles());
  EXPECT_EQ(par_split.get_num_verts(), seq_split.get_num_verts());

  /* Deterministic non-decreasing face_index ordering across all emitted subpatches. */
  int prev_face = -1;
  for (size_t i = 0; i < par_split.get_num_subpatches(); ++i) {
    const int face_idx = par_split.get_subpatch(i).face_index;
    EXPECT_GE(face_idx, prev_face);
    EXPECT_EQ(face_idx, seq_split.get_subpatch(i).face_index);
    prev_face = face_idx;
  }
}

TEST(bevel_disp, Weld27CellBoundaryAndNormalAgreementGate)
{
  /* 1. Two coplanar quads whose UV-seam vertices straddle a spatial quantization cell boundary
   *    (x = 9.9e-6 vs x = 10.1e-6 with weld_eps = 1e-5 -> distance 2e-7 <= weld_eps):
   *    27-cell neighborhood probe must weld them with zero crack. */
  {
    const packed_float3 verts[8] = {
        packed_float3(make_float3(-1.0f, 0.0f, 0.0f)),
        packed_float3(make_float3(0.99e-5f, 0.0f, 0.0f)),
        packed_float3(make_float3(0.99e-5f, 1.0f, 0.0f)),
        packed_float3(make_float3(-1.0f, 1.0f, 0.0f)),
        packed_float3(make_float3(1.01e-5f, 0.0f, 0.0f)),
        packed_float3(make_float3(1.0f, 0.0f, 0.0f)),
        packed_float3(make_float3(1.0f, 1.0f, 0.0f)),
        packed_float3(make_float3(1.01e-5f, 1.0f, 0.0f)),
    };
    const int tris[12] = {0, 1, 2, 0, 2, 3, 4, 5, 6, 4, 6, 7};
    vector<float3> weld_N;
    vector<int> weld_groups;
    EXPECT_TRUE(bevel_disp_compute_weld_normals(verts, 8, tris, 4, weld_N, &weld_groups, 1e-5f));
    EXPECT_EQ(weld_groups[1], weld_groups[4]);
    EXPECT_EQ(weld_groups[2], weld_groups[7]);
  }

  /* 2. Double-sided zero-thickness sheet (opposing normals +Z and -Z, dot == -1):
   *    normal-agreement gate MUST keep front and back vertices in separate weld groups. */
  {
    const packed_float3 verts[8] = {
        packed_float3(make_float3(0.0f, 0.0f, 0.0f)),
        packed_float3(make_float3(1.0f, 0.0f, 0.0f)),
        packed_float3(make_float3(1.0f, 1.0f, 0.0f)),
        packed_float3(make_float3(0.0f, 1.0f, 0.0f)),
        packed_float3(make_float3(0.0f, 0.0f, 0.0f)),
        packed_float3(make_float3(1.0f, 0.0f, 0.0f)),
        packed_float3(make_float3(1.0f, 1.0f, 0.0f)),
        packed_float3(make_float3(0.0f, 1.0f, 0.0f)),
    };
    const int tris[12] = {
        0, 1, 2, 0, 2, 3, /* Front (+Z) */
        4, 6, 5, 4, 7, 6, /* Back (-Z) */
    };
    vector<float3> weld_N;
    vector<int> weld_groups;
    EXPECT_FALSE(bevel_disp_compute_weld_normals(verts, 8, tris, 4, weld_N, &weld_groups, 1e-5f));
    for (int i = 0; i < 4; ++i) {
      EXPECT_NE(weld_groups[i], weld_groups[i + 4]);
      EXPECT_NEAR(weld_N[i].z, 1.0f, 1e-5f);
      EXPECT_NEAR(weld_N[i + 4].z, -1.0f, 1e-5f);
    }
  }

  /* 3. 90-degree Edge Split crease (+Z face meeting +X face, dot == 0):
   *    normal-agreement gate MUST NOT weld across the hard 90-degree crease. */
  {
    const packed_float3 verts[8] = {
        packed_float3(make_float3(0.0f, 0.0f, 1.0f)),
        packed_float3(make_float3(1.0f, 0.0f, 1.0f)), /* crease A */
        packed_float3(make_float3(1.0f, 1.0f, 1.0f)), /* crease B */
        packed_float3(make_float3(0.0f, 1.0f, 1.0f)),
        packed_float3(make_float3(1.0f, 0.0f, 1.0f)), /* crease A' */
        packed_float3(make_float3(1.0f, 0.0f, 0.0f)),
        packed_float3(make_float3(1.0f, 1.0f, 0.0f)),
        packed_float3(make_float3(1.0f, 1.0f, 1.0f)), /* crease B' */
    };
    const int tris[12] = {
        0, 1, 2, 0, 2, 3, /* +Z face */
        4, 5, 6, 4, 6, 7, /* +X face */
    };
    vector<float3> weld_N;
    vector<int> weld_groups;
    EXPECT_FALSE(bevel_disp_compute_weld_normals(verts, 8, tris, 4, weld_N, &weld_groups, 1e-5f));
    EXPECT_NE(weld_groups[1], weld_groups[4]);
    EXPECT_NE(weld_groups[2], weld_groups[7]);
  }

  /* 4. Per-shader `Shader::bevel_disp_active` member (replaces leaking global set). */
  Shader sh;
  EXPECT_FALSE(bevel_disp_is_shader_active(&sh));
  bevel_disp_set_shader_active(&sh, true);
  EXPECT_TRUE(bevel_disp_is_shader_active(&sh));
  EXPECT_TRUE(sh.bevel_disp_active);
  bevel_disp_set_shader_active(&sh, false);
  EXPECT_FALSE(bevel_disp_is_shader_active(&sh));
  EXPECT_FALSE(sh.bevel_disp_active);
}

TEST(bevel_disp, NonOptedInStockDisplacedMeshNotAutoSubd)
{
  /* A pre-existing Blender mesh with stock DISPLACE_TRUE or DISPLACE_BOTH that did NOT opt into
   * Bevel adaptive displacement (`one_switch == false && linked == false`) still reports true
   * displacement for stock evaluation, but `bevel_disp_mesh_wants_auto_subd` stays false so Bevel
   * seam welding and grazing normal biasing leave ordinary displaced meshes stock-identical. */
  for (const DisplacementMethod method : {DISPLACE_TRUE, DISPLACE_BOTH}) {
    Shader sh;
    sh.has_displacement = true;
    sh.set_displacement_method(method);
    sh.set_bevel_disp_one_switch(false);
    sh.set_bevel_disp_linked(false);

    Mesh mesh;
    array<Node *> used_shaders;
    used_shaders.push_back_slow(&sh);
    mesh.set_used_shaders(used_shaders);

    EXPECT_TRUE(bevel_disp_geometry_has_true_displacement(&mesh, true));
    EXPECT_FALSE(bevel_disp_mesh_wants_auto_subd(&mesh, true));

    /* Explicitly opting into Bevel one-switch activates Bevel displacement helpers. */
    sh.set_bevel_disp_one_switch(true);
    EXPECT_TRUE(bevel_disp_mesh_wants_auto_subd(&mesh, true));
    EXPECT_FALSE(bevel_disp_mesh_wants_auto_subd(&mesh, false));
  }
}

TEST(bevel_disp, ShotFreezeCacheIsolationAndToggleOffClear)
{
  bevel_disp_clear_shot_freeze_cache();
  ColorSpaceManager::init_fallback_config();
  Stats stats;
  Profiler profiler;
  DeviceInfo info;
  unique_ptr<Device> dev(Device::create(info, stats, profiler, true));
  SceneParams scene_params;
  scene_params.background = true;
  unique_ptr<Scene> scene = make_unique<Scene>(scene_params, dev.get());
  scene->name = "ShotFreezeTestScene";
  scene->integrator->set_bevel_enabled(true);
  scene->integrator->set_bevel_disp_shot_freeze(true);

  auto configure_quad_subd_mesh = [](Mesh *mesh, const char *name) {
    mesh->name = ustring(name);
    mesh->set_subdivision_type(Mesh::SUBDIVISION_LINEAR);
    mesh->set_subd_adaptive_space(Mesh::SUBDIVISION_ADAPTIVE_SPACE_PIXEL);
    mesh->set_subd_dicing_rate(1.0f);
    mesh->set_subd_max_level(10);
    mesh->resize_mesh(4, 0);
    mesh->resize_subd_faces(1, 4);
    Attribute *subd_P = mesh->subd_attributes.add(ATTR_STD_POSITION);
    packed_float3 *p = subd_P->data_for_write<packed_float3>();
    p[0] = packed_float3(make_float3(-1.0f, -1.0f, 0.0f));
    p[1] = packed_float3(make_float3(1.0f, -1.0f, 0.0f));
    p[2] = packed_float3(make_float3(1.0f, 1.0f, 0.0f));
    p[3] = packed_float3(make_float3(-1.0f, 1.0f, 0.0f));
    mesh->get_subd_start_corner()[0] = 0;
    mesh->get_subd_num_corners()[0] = 4;
    mesh->get_subd_shader()[0] = 0;
    mesh->get_subd_smooth()[0] = true;
    mesh->get_subd_ptex_offset()[0] = 0;
    mesh->get_subd_face_corners()[0] = 0;
    mesh->get_subd_face_corners()[1] = 1;
    mesh->get_subd_face_corners()[2] = 2;
    mesh->get_subd_face_corners()[3] = 3;
    mesh->set_num_subd_faces(1);
  };

  Mesh *mesh_a = scene->create_node<Mesh>();
  configure_quad_subd_mesh(mesh_a, "HeroGround");
  Object *obj_a = scene->create_node<Object>();
  obj_a->set_geometry(mesh_a);
  obj_a->set_tfm(transform_identity());

  Mesh *mesh_b = scene->create_node<Mesh>();
  configure_quad_subd_mesh(mesh_b, "DistantGround");
  Object *obj_b = scene->create_node<Object>();
  obj_b->set_geometry(mesh_b);
  obj_b->set_tfm(transform_identity());

  Camera cam;
  cam.set_camera_type(CAMERA_PERSPECTIVE);
  cam.set_fov(M_PI_4_F);
  cam.set_full_width(1920);
  cam.set_full_height(1080);
  cam.set_matrix(transform_translate(make_float3(0.0f, 0.0f, -5.0f)));
  cam.cameratoworld = cam.get_matrix();

  /* 1. Freeze HeroGround at 5m. */
  SubdParams params_5m(mesh_a);
  params_5m.dicing_rate = 1.0f;
  params_5m.max_level = 10;
  params_5m.camera = &cam;
  BevelDispSplitConfig split_cfg;
  bevel_disp_prepare_subd_params(mesh_a, scene.get(), &cam, 0, params_5m, split_cfg);
  const float frozen_rate_5m = params_5m.dicing_rate;
  EXPECT_EQ(params_5m.camera, nullptr);

  /* 2. Move camera far away (40m): HeroGround MUST reuse its frozen 5m object-space dicing rate.
   */
  cam.set_matrix(transform_translate(make_float3(0.0f, 0.0f, -40.0f)));
  cam.cameratoworld = cam.get_matrix();
  SubdParams params_40m_cached(mesh_a);
  params_40m_cached.dicing_rate = 1.0f;
  params_40m_cached.max_level = 10;
  params_40m_cached.camera = &cam;
  bevel_disp_prepare_subd_params(mesh_a, scene.get(), &cam, 0, params_40m_cached, split_cfg);
  EXPECT_FLOAT_EQ(params_40m_cached.dicing_rate, frozen_rate_5m);

  /* 3. Identical-bbox mesh with a different name ("DistantGround") MUST NOT collide with
   *    "HeroGround"'s cached 5m entry and freezes at the coarser 40m distance. */
  SubdParams params_b_40m(mesh_b);
  params_b_40m.dicing_rate = 1.0f;
  params_b_40m.max_level = 10;
  params_b_40m.camera = &cam;
  bevel_disp_prepare_subd_params(mesh_b, scene.get(), &cam, 0, params_b_40m, split_cfg);
  EXPECT_GT(params_b_40m.dicing_rate, frozen_rate_5m * 2.0f);

  /* 4. Toggling shot-freeze OFF clears the cache so re-enabling at 40m re-freezes cleanly. */
  scene->integrator->set_bevel_disp_shot_freeze(false);
  scene->integrator->tag_update(scene.get(), 0);
  scene->integrator->clear_modified();
  scene->integrator->set_bevel_disp_shot_freeze(true);
  scene->integrator->tag_update(scene.get(), 0);

  SubdParams params_40m_fresh(mesh_a);
  params_40m_fresh.dicing_rate = 1.0f;
  params_40m_fresh.max_level = 10;
  params_40m_fresh.camera = &cam;
  bevel_disp_prepare_subd_params(mesh_a, scene.get(), &cam, 0, params_40m_fresh, split_cfg);
  EXPECT_GT(params_40m_fresh.dicing_rate, frozen_rate_5m * 2.0f);

  bevel_disp_clear_shot_freeze_cache();
}

CCL_NAMESPACE_END
