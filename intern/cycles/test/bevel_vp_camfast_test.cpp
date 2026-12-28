/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-VP-CAMFAST -- Unit tests for:
 * 1. Camera-only `Scene::device_update()` fast path (`bevel_can_use_camera_only_device_update()`,
 *    `bevel_try_camera_only_device_update()`, `bevel_get_camera_only_updates()`), including all
 *    safety guards, `dicing_camera` viewport-orbit handling, adaptive-subdivision bailout, and
 *    volumetric `is_inside_volume` camera-flag updates.
 * 2. 60 Hz budgeted viewport navigation divider in `RenderScheduler`, preserving pre-measurement
 *    BV-VP-1 targets (`1/24` GPU denoiser, `1/30` non-denoised, `1/12` CPU denoiser) and Stock
 *    Cycles behavior (`1/12` / `1/30`). */

#include <gtest/gtest.h>

#include "device/device.h"

#include "integrator/denoiser.h"
#include "integrator/render_scheduler.h"

#include "scene/shader.h"
#include "scene/background.h"
#include "scene/bake.h"
#include "scene/camera.h"
#include "scene/film.h"
#include "scene/geometry.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/particles.h"
#include "scene/procedural.h"
#include "scene/scene.h"
#include "scene/scene_attributes.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "session/buffers.h"
#include "session/session.h"
#include "session/tile.h"

#include "util/colorspace.h"
#include "util/math.h"
#include "util/profiling.h"
#include "util/progress.h"
#include "util/stats.h"
#include "util/thread.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

namespace {

/* --- Part 1 Fixture: Scene Camera-Only Fast Path ------------------------------------------ */

class BevelVpCamFastSceneTest : public testing::Test {
 protected:
  Stats stats;
  Profiler profiler;
  DeviceInfo device_info;
  unique_ptr<Device> device_cpu;
  SceneParams scene_params;
  unique_ptr<Scene> scene;
  Progress progress;

  void SetUp() override
  {
    ColorSpaceManager::init_fallback_config();
    scene_params.background = false;
    device_cpu = Device::create(device_info, stats, profiler, true);
    scene = make_unique<Scene>(scene_params, device_cpu.get());
    scene->integrator->set_bevel_enabled(true);
    scene->camera->set_screen_size(64, 64);
    scene->camera->set_full_width(64);
    scene->camera->set_full_height(64);
    scene->camera->compute_auto_viewplane();
    scene->camera->set_matrix(transform_translate(make_float3(0.0f, 0.0f, -5.0f)));
  }

  void TearDown() override
  {
    scene.reset();
    device_cpu.reset();
  }

  void do_device_update()
  {
    const thread_scoped_lock scene_lock(scene->mutex);
    scene->device_update(device_cpu.get(), progress);
  }

  Mesh *add_box_mesh(const float half_extent, Shader *shader)
  {
    Mesh *mesh = scene->create_node<Mesh>();
    array<Node *> used_shaders;
    used_shaders.push_back_slow(shader);
    mesh->set_used_shaders(used_shaders);

    mesh->resize_mesh(8, 12);
    packed_float3 *v = mesh->get_position_for_write();
    const float h = half_extent;
    v[0] = make_float3(-h, -h, -h);
    v[1] = make_float3(h, -h, -h);
    v[2] = make_float3(h, h, -h);
    v[3] = make_float3(-h, h, -h);
    v[4] = make_float3(-h, -h, h);
    v[5] = make_float3(h, -h, h);
    v[6] = make_float3(h, h, h);
    v[7] = make_float3(-h, h, h);

    static const int kBoxTris[12][3] = {
        {0, 2, 1},
        {0, 3, 2},
        {4, 5, 6},
        {4, 6, 7},
        {0, 1, 5},
        {0, 5, 4},
        {2, 3, 7},
        {2, 7, 6},
        {0, 4, 7},
        {0, 7, 3},
        {1, 2, 6},
        {1, 6, 5},
    };

    int *tris = mesh->get_triangles().data();
    int *tri_shader = mesh->get_shader().data();
    bool *tri_smooth = mesh->get_smooth().data();
    for (int i = 0; i < 12; ++i) {
      tris[i * 3 + 0] = kBoxTris[i][0];
      tris[i * 3 + 1] = kBoxTris[i][1];
      tris[i * 3 + 2] = kBoxTris[i][2];
      tri_shader[i] = 0;
      tri_smooth[i] = false;
    }

    Object *obj = scene->create_node<Object>();
    obj->set_geometry(mesh);
    obj->set_tfm(transform_identity());
    return mesh;
  }

  void orbit_camera(const float3 &pos, const bool copy_to_dicing_camera = true)
  {
    scene->camera->set_matrix(transform_translate(pos));
    if (copy_to_dicing_camera) {
      /* Mirrors `BlenderSync::sync_view()`: unconditionally copies `*dicing_camera = *camera`,
       * leaving `dicing_camera->is_modified() == true` on every viewport orbit tick. */
      *scene->dicing_camera = *scene->camera;
    }
  }
};

/* --- Part 2 Helpers: 60 Hz Budgeted Nav Divider ------------------------------------------- */

BufferParams make_vp_buffer_params(const int width = 1920, const int height = 1080)
{
  BufferParams params;
  params.width = width;
  params.height = height;
  params.window_width = width;
  params.window_height = height;
  params.full_width = width;
  params.full_height = height;
  return params;
}

class InspectableNavScheduler : public RenderScheduler {
 public:
  using RenderScheduler::RenderScheduler;

  double nav_update_interval() const
  {
    return guess_viewport_navigation_update_interval_in_seconds();
  }

  int start_resolution_divider() const
  {
    return start_resolution_divider_;
  }
};

struct NavFixture {
  TileManager tile_manager;
  SessionParams session_params;
  BufferParams buffer_params;

  explicit NavFixture(const bool use_resolution_divider = true,
                      const int pixel_size = 1,
                      const bool background = false,
                      const bool headless = false)
      : buffer_params(make_vp_buffer_params())
  {
    session_params.background = background;
    session_params.headless = headless;
    session_params.use_resolution_divider = use_resolution_divider;
    session_params.pixel_size = pixel_size;
    tile_manager.reset_scheduling(buffer_params,
                                  make_int2(buffer_params.width, buffer_params.height));
    tile_manager.next();
  }
};

/* Runs one navigation + full-res Sample-0 measurement cycle WITHOUT calling `reset()` yet so
 * callers can inspect `nav_update_interval()` directly against `first_render_time_`, then
 * optionally calls `reset()` to verify the resulting `start_resolution_divider_`. */
void report_first_full_res_frame(InspectableNavScheduler &scheduler,
                                 const int pixel_size,
                                 const double frame_time_at_pixel_size,
                                 const double denoise_time_at_pixel_size = 0.0)
{
  RenderWork w = scheduler.get_render_work();
  if (w.denoised_resolution_divider > float(pixel_size)) {
    const double scale = double(pixel_size * pixel_size) /
                         double(w.denoised_resolution_divider * w.denoised_resolution_divider);
    scheduler.report_path_trace_time(w, frame_time_at_pixel_size * scale, false);
    w = scheduler.get_render_work();
  }
  EXPECT_EQ(w.denoised_resolution_divider, float(pixel_size));
  scheduler.report_work_begin(w);
  scheduler.report_path_trace_time(
      w, frame_time_at_pixel_size * w.path_trace.num_samples, false);
  if (denoise_time_at_pixel_size > 0.0) {
    scheduler.report_denoise_time(w, denoise_time_at_pixel_size);
  }
}

}  // namespace

/* ==========================================================================================
 * Part 1: Camera-Only `Scene::device_update()` Fast Path Tests
 * ========================================================================================== */

TEST_F(BevelVpCamFastSceneTest, CameraOnlyMoveUsesFastPathAndIgnoresDicingCameraModified)
{
  add_box_mesh(1.0f, scene->default_surface);

  /* Initial sync before kernels are loaded must take the full path. */
  EXPECT_FALSE(scene->bevel_can_use_camera_only_device_update());
  do_device_update();
  EXPECT_EQ(scene->bevel_get_camera_only_updates(), 0ULL);

  /* Nothing modified -> predicate is false. */
  EXPECT_FALSE(scene->bevel_can_use_camera_only_device_update());

  /* Orbit camera (and unconditionally mirror into `dicing_camera`, just like `sync_view()`). */
  orbit_camera(make_float3(1.5f, -2.0f, -6.0f), /*copy_to_dicing_camera=*/true);
  EXPECT_TRUE(scene->dicing_camera->is_modified());
  EXPECT_TRUE(scene->bevel_can_use_camera_only_device_update());

  do_device_update();
  EXPECT_EQ(scene->bevel_get_camera_only_updates(), 1ULL);
  EXPECT_FALSE(scene->camera->is_modified());
  EXPECT_FALSE(scene->camera->need_device_update);
  EXPECT_FALSE(scene->camera->need_flags_update);
  EXPECT_NEAR(scene->dscene.data.cam.cameratoworld.x.w, 1.5f, 1e-5f);
  EXPECT_NEAR(scene->dscene.data.cam.cameratoworld.y.w, -2.0f, 1e-5f);
  EXPECT_NEAR(scene->dscene.data.cam.cameratoworld.z.w, -6.0f, 1e-5f);

  /* Second orbit tick (translation + FOV change) also hits the fast path cleanly. */
  scene->camera->set_fov(M_PI_2_F * 0.75f);
  orbit_camera(make_float3(-3.0f, 4.0f, -7.0f), /*copy_to_dicing_camera=*/true);
  EXPECT_TRUE(scene->bevel_can_use_camera_only_device_update());

  do_device_update();
  EXPECT_EQ(scene->bevel_get_camera_only_updates(), 2ULL);
  EXPECT_NEAR(scene->dscene.data.cam.cameratoworld.x.w, -3.0f, 1e-5f);
  EXPECT_NEAR(scene->dscene.data.cam.cameratoworld.y.w, 4.0f, 1e-5f);
  EXPECT_NEAR(scene->dscene.data.cam.cameratoworld.z.w, -7.0f, 1e-5f);
  /* `dicing_camera->is_modified()` stays set so a future subd enablement still updates it. */
  EXPECT_TRUE(scene->dicing_camera->is_modified());
}

TEST_F(BevelVpCamFastSceneTest, StockModeNeverUsesFastPath)
{
  scene->integrator->set_bevel_enabled(false);
  add_box_mesh(1.0f, scene->default_surface);
  do_device_update();
  EXPECT_EQ(scene->bevel_get_camera_only_updates(), 0ULL);

  orbit_camera(make_float3(2.0f, 1.0f, -4.0f));
  EXPECT_FALSE(scene->bevel_can_use_camera_only_device_update());

  do_device_update();
  EXPECT_EQ(scene->bevel_get_camera_only_updates(), 0ULL);
  EXPECT_NEAR(scene->dscene.data.cam.cameratoworld.x.w, 2.0f, 1e-5f);
}

TEST_F(BevelVpCamFastSceneTest, BailsWhenAnyManagerOrSceneNodeNeedsUpdate)
{
  add_box_mesh(1.0f, scene->default_surface);
  do_device_update();
  ASSERT_EQ(scene->bevel_get_camera_only_updates(), 0ULL);

  auto verify_bails_and_recovers = [&](const char *label, auto &&tag_dirty) {
    orbit_camera(make_float3(1.0f, 0.0f, -5.0f));
    tag_dirty();
    EXPECT_FALSE(scene->bevel_can_use_camera_only_device_update()) << "Should bail for: " << label;
    const uint64_t before = scene->bevel_get_camera_only_updates();
    do_device_update();
    EXPECT_EQ(scene->bevel_get_camera_only_updates(), before)
        << "Full device_update expected for: " << label;

    /* Next camera-only tick after the full update must re-enable the fast path. */
    orbit_camera(make_float3(2.0f, 0.0f, -5.0f));
    EXPECT_TRUE(scene->bevel_can_use_camera_only_device_update())
        << "Fast path should recover after: " << label;
    do_device_update();
    EXPECT_EQ(scene->bevel_get_camera_only_updates(), before + 1ULL)
        << "Fast path counter should increment after: " << label;
  };

  verify_bails_and_recovers("geometry_manager", [&]() {
    scene->geometry_manager->tag_update(scene.get(), GeometryManager::GEOMETRY_MODIFIED);
  });
  verify_bails_and_recovers("shader_manager", [&]() {
    scene->shader_manager->tag_update(scene.get(), ShaderManager::SHADER_MODIFIED);
  });
  verify_bails_and_recovers("light_manager", [&]() {
    scene->light_manager->tag_update(scene.get(), LightManager::LIGHT_MODIFIED);
  });
  verify_bails_and_recovers("object_manager", [&]() {
    scene->object_manager->tag_update(scene.get(), ObjectManager::OBJECT_MODIFIED);
  });
  verify_bails_and_recovers("background", [&]() { scene->background->tag_modified(); });
  verify_bails_and_recovers("film", [&]() { scene->film->tag_modified(); });
  verify_bails_and_recovers("integrator", [&]() { scene->integrator->tag_modified(); });
  verify_bails_and_recovers("scene_attribute", [&]() { scene->scene_attribute->tag_modified(); });
  verify_bails_and_recovers("particle_system_manager",
                            [&]() { scene->particle_system_manager->tag_update(scene.get()); });
  verify_bails_and_recovers("procedural_manager", [&]() { scene->procedural_manager->tag_update(); });
  verify_bails_and_recovers("bake_manager", [&]() { scene->bake_manager->tag_update(); });
}

TEST_F(BevelVpCamFastSceneTest, BailsOnCameraTypeMotionCustomAndMotionBlur)
{
  add_box_mesh(1.0f, scene->default_surface);
  do_device_update();

  /* 1. `camera_type_is_modified()` must bail to full update. */
  scene->camera->set_camera_type(CAMERA_ORTHOGRAPHIC);
  EXPECT_TRUE(scene->camera->camera_type_is_modified());
  EXPECT_FALSE(scene->bevel_can_use_camera_only_device_update());
  do_device_update();
  EXPECT_EQ(scene->bevel_get_camera_only_updates(), 0ULL);

  /* Subsequent orthographic camera move (type unchanged) uses the fast path. */
  orbit_camera(make_float3(0.5f, 0.5f, -5.0f));
  EXPECT_TRUE(scene->bevel_can_use_camera_only_device_update());
  do_device_update();
  EXPECT_EQ(scene->bevel_get_camera_only_updates(), 1ULL);

  /* 2. `motion_is_modified()` must bail. */
  array<Transform> cam_motion;
  cam_motion.push_back_slow(transform_translate(make_float3(0.0f, 0.0f, -5.0f)));
  cam_motion.push_back_slow(transform_translate(make_float3(1.0f, 0.0f, -5.0f)));
  scene->camera->set_motion(cam_motion);
  EXPECT_TRUE(scene->camera->motion_is_modified());
  EXPECT_FALSE(scene->bevel_can_use_camera_only_device_update());
  do_device_update();
  EXPECT_EQ(scene->bevel_get_camera_only_updates(), 1ULL);

  /* Clear camera motion back to empty and sync. */
  array<Transform> empty_motion;
  scene->camera->set_motion(empty_motion);
  do_device_update();
  EXPECT_EQ(scene->bevel_get_camera_only_updates(), 1ULL);

  /* 3. `CAMERA_CUSTOM` must ALWAYS bail even after `camera_type_is_modified()` is cleared. */
  scene->camera->set_camera_type(CAMERA_CUSTOM);
  do_device_update();
  EXPECT_FALSE(scene->camera->camera_type_is_modified());
  orbit_camera(make_float3(2.0f, 0.0f, -5.0f));
  EXPECT_FALSE(scene->bevel_can_use_camera_only_device_update());

  /* Restore perspective camera. */
  scene->camera->set_camera_type(CAMERA_PERSPECTIVE);
  do_device_update();

  /* 4. `MOTION_BLUR` must ALWAYS bail even when `integrator->is_modified()` is cleared. */
  scene->integrator->set_motion_blur(true);
  do_device_update();
  EXPECT_EQ(scene->need_motion(), Scene::MOTION_BLUR);
  orbit_camera(make_float3(3.0f, 0.0f, -5.0f));
  EXPECT_FALSE(scene->bevel_can_use_camera_only_device_update());
}

TEST_F(BevelVpCamFastSceneTest, BailsWhenAnyMeshUsesAdaptiveSubdivision)
{
  Mesh *mesh = add_box_mesh(1.0f, scene->default_surface);
  do_device_update();
  ASSERT_EQ(scene->bevel_get_camera_only_updates(), 0ULL);

  /* Baseline `SUBDIVISION_NONE` allows the fast path. */
  orbit_camera(make_float3(0.5f, 0.0f, -5.0f));
  EXPECT_TRUE(scene->bevel_can_use_camera_only_device_update());

  /* `SUBDIVISION_CATMULL_CLARK` must bail even with `dicing_camera` clean or modified. */
  mesh->set_subdivision_type(Mesh::SUBDIVISION_CATMULL_CLARK);
  EXPECT_FALSE(scene->bevel_can_use_camera_only_device_update());

  /* `SUBDIVISION_LINEAR` must also bail. */
  mesh->set_subdivision_type(Mesh::SUBDIVISION_LINEAR);
  EXPECT_FALSE(scene->bevel_can_use_camera_only_device_update());

  /* Returning to `SUBDIVISION_NONE` re-enables the fast path. */
  mesh->set_subdivision_type(Mesh::SUBDIVISION_NONE);
  EXPECT_TRUE(scene->bevel_can_use_camera_only_device_update());
}

TEST_F(BevelVpCamFastSceneTest, VolumeSceneUpdatesIsInsideVolumeFlagOnFastPath)
{
  Shader *vol_shader = scene->create_node<Shader>();
  auto vol_graph = make_unique<ShaderGraph>();
  ScatterVolumeNode *vol_node = vol_graph->create_node<ScatterVolumeNode>();
  vol_node->set_density(0.5f);
  vol_graph->connect(vol_node->output("Volume"), vol_graph->output()->input("Volume"));
  vol_shader->set_graph(std::move(vol_graph));

  add_box_mesh(2.0f, vol_shader);
  /* Start outside the [-2, 2]^3 volume box. */
  scene->camera->set_matrix(transform_translate(make_float3(0.0f, 0.0f, -10.0f)));
  do_device_update();
  ASSERT_TRUE(scene->has_volume());
  EXPECT_EQ(scene->dscene.data.cam.is_inside_volume, 0);
  EXPECT_EQ(scene->bevel_get_camera_only_updates(), 0ULL);

  /* Move camera inside [-2, 2]^3 via camera-only fast path -> `is_inside_volume` becomes 1. */
  orbit_camera(make_float3(0.0f, 0.0f, 0.0f));
  ASSERT_TRUE(scene->bevel_can_use_camera_only_device_update());
  do_device_update();
  EXPECT_EQ(scene->bevel_get_camera_only_updates(), 1ULL);
  EXPECT_EQ(scene->dscene.data.cam.is_inside_volume, 1);

  /* Move camera back outside via camera-only fast path -> `is_inside_volume` becomes 0. */
  orbit_camera(make_float3(0.0f, 0.0f, -12.0f));
  ASSERT_TRUE(scene->bevel_can_use_camera_only_device_update());
  do_device_update();
  EXPECT_EQ(scene->bevel_get_camera_only_updates(), 2ULL);
  EXPECT_EQ(scene->dscene.data.cam.is_inside_volume, 0);
}

/* ==========================================================================================
 * Part 2: 60 Hz Budgeted Navigation Divider Tests (`RenderScheduler`)
 * ========================================================================================== */

TEST(bevel_vp_camfast_scheduler, pre_measurement_retains_exact_bv_vp_1_targets)
{
  NavFixture fx(/*use_resolution_divider=*/true);
  InspectableNavScheduler stock(fx.tile_manager, fx.session_params);
  InspectableNavScheduler bevel(fx.tile_manager, fx.session_params);
  bevel.set_bevel_mode(true);

  DenoiseParams gpu_oidn;
  gpu_oidn.use = true;
  gpu_oidn.type = DENOISER_OPENIMAGEDENOISE;
  gpu_oidn.use_gpu = true;
  gpu_oidn.start_sample = 1;
  stock.set_denoiser_params(gpu_oidn);
  bevel.set_denoiser_params(gpu_oidn);
  EXPECT_DOUBLE_EQ(stock.nav_update_interval(), 1.0 / 12.0);
  EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 24.0);

  DenoiseParams optix;
  optix.use = true;
  optix.type = DENOISER_OPTIX;
  optix.use_gpu = false;
  optix.start_sample = 1;
  stock.set_denoiser_params(optix);
  bevel.set_denoiser_params(optix);
  EXPECT_DOUBLE_EQ(stock.nav_update_interval(), 1.0 / 12.0);
  EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 24.0);

  DenoiseParams cpu_oidn;
  cpu_oidn.use = true;
  cpu_oidn.type = DENOISER_OPENIMAGEDENOISE;
  cpu_oidn.use_gpu = false;
  cpu_oidn.start_sample = 1;
  stock.set_denoiser_params(cpu_oidn);
  bevel.set_denoiser_params(cpu_oidn);
  EXPECT_DOUBLE_EQ(stock.nav_update_interval(), 1.0 / 12.0);
  EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 12.0);

  DenoiseParams off;
  off.use = false;
  stock.set_denoiser_params(off);
  bevel.set_denoiser_params(off);
  EXPECT_DOUBLE_EQ(stock.nav_update_interval(), 1.0 / 30.0);
  EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 30.0);
}

TEST(bevel_vp_camfast_scheduler, fast_measured_frame_upgrades_smoothly_to_60hz)
{
  /* 1. Non-denoised Bevel viewport:
   *    - 12 ms frame -> candidate_60hz == 1 <= 2 -> upgrades to 1/60 s at crisp divider 1.
   *    - 35 ms frame -> candidate_60hz == 2 <= 2 -> upgrades to 1/60 s at crisp divider 2. */
  {
    NavFixture fx(/*use_resolution_divider=*/true, /*pixel_size=*/1);
    InspectableNavScheduler bevel(fx.tile_manager, fx.session_params);
    bevel.set_bevel_mode(true);
    bevel.set_sample_params(64, false, 0, 64);
    bevel.reset(fx.buffer_params);

    report_first_full_res_frame(bevel, 1, 0.012);
    EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 60.0);
    bevel.reset(fx.buffer_params);
    EXPECT_EQ(bevel.start_resolution_divider(), 1);

    report_first_full_res_frame(bevel, 1, 0.035);
    EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 60.0);
    bevel.reset(fx.buffer_params);
    EXPECT_EQ(bevel.start_resolution_divider(), 2);
  }

  /* 2. GPU-denoised (GPU OIDN and OptiX) Bevel viewport:
   *    - 12 ms total frame (8 ms trace + 4 ms denoise) -> candidate_60hz == 1 <= pixel_size ->
   *      upgrades to 1/60 s at crisp full resolution (divider 1). */
  for (const DenoiserType dtype : {DENOISER_OPENIMAGEDENOISE, DENOISER_OPTIX}) {
    NavFixture fx(/*use_resolution_divider=*/true, /*pixel_size=*/1);
    InspectableNavScheduler bevel(fx.tile_manager, fx.session_params);
    bevel.set_bevel_mode(true);
    DenoiseParams denoise;
    denoise.use = true;
    denoise.type = dtype;
    denoise.use_gpu = (dtype == DENOISER_OPENIMAGEDENOISE);
    denoise.start_sample = 1;
    bevel.set_denoiser_params(denoise);
    bevel.set_sample_params(64, false, 0, 64);
    bevel.reset(fx.buffer_params);

    report_first_full_res_frame(bevel, 1, 0.008, 0.004);
    EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 60.0);
    bevel.reset(fx.buffer_params);
    EXPECT_EQ(bevel.start_resolution_divider(), 1);
  }

  /* 3. CPU OIDN never upgrades to 60 Hz even on a fast 5 ms frame. */
  {
    NavFixture fx(/*use_resolution_divider=*/true, /*pixel_size=*/1);
    InspectableNavScheduler bevel(fx.tile_manager, fx.session_params);
    bevel.set_bevel_mode(true);
    DenoiseParams cpu_oidn;
    cpu_oidn.use = true;
    cpu_oidn.type = DENOISER_OPENIMAGEDENOISE;
    cpu_oidn.use_gpu = false;
    cpu_oidn.start_sample = 1;
    bevel.set_denoiser_params(cpu_oidn);
    bevel.set_sample_params(64, false, 0, 64);
    bevel.reset(fx.buffer_params);

    report_first_full_res_frame(bevel, 1, 0.005);
    EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 12.0);
  }
}

TEST(bevel_vp_camfast_scheduler, heavy_measured_frame_retains_24hz_or_30hz_never_blocky)
{
  /* Non-denoised heavy scene (80 ms -> candidate_60hz == 4 > 2): retains 30 Hz. */
  {
    NavFixture fx(/*use_resolution_divider=*/true, /*pixel_size=*/1);
    InspectableNavScheduler bevel(fx.tile_manager, fx.session_params);
    bevel.set_bevel_mode(true);
    bevel.set_sample_params(64, false, 0, 64);
    bevel.reset(fx.buffer_params);

    report_first_full_res_frame(bevel, 1, 0.080);
    EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 30.0);
  }

  /* GPU-denoised medium/heavy scenes (55 ms and 150 ms): retain 24 Hz (never forces a 24 Hz
   * full-res 55 ms scene down to half-res 2x just to chase 60 Hz). */
  {
    NavFixture fx(/*use_resolution_divider=*/true, /*pixel_size=*/1);
    InspectableNavScheduler bevel(fx.tile_manager, fx.session_params);
    bevel.set_bevel_mode(true);
    DenoiseParams gpu_oidn;
    gpu_oidn.use = true;
    gpu_oidn.type = DENOISER_OPENIMAGEDENOISE;
    gpu_oidn.use_gpu = true;
    gpu_oidn.start_sample = 1;
    bevel.set_denoiser_params(gpu_oidn);
    bevel.set_sample_params(64, false, 0, 64);
    bevel.reset(fx.buffer_params);

    report_first_full_res_frame(bevel, 1, 0.055);
    EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 24.0);
    bevel.reset(fx.buffer_params);
    EXPECT_EQ(bevel.start_resolution_divider(), 1);

    report_first_full_res_frame(bevel, 1, 0.150);
    EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 24.0);
  }
}

TEST(bevel_vp_camfast_scheduler, stock_and_offline_modes_remain_untouched)
{
  /* Stock mode with fast 5 ms frame keeps exact upstream 1/12 (GPU OIDN) and 1/30 (no denoiser).
   */
  {
    NavFixture fx(/*use_resolution_divider=*/true, /*pixel_size=*/1);
    InspectableNavScheduler stock(fx.tile_manager, fx.session_params);
    EXPECT_FALSE(stock.is_bevel_mode());

    DenoiseParams gpu_oidn;
    gpu_oidn.use = true;
    gpu_oidn.type = DENOISER_OPENIMAGEDENOISE;
    gpu_oidn.use_gpu = true;
    gpu_oidn.start_sample = 1;
    stock.set_denoiser_params(gpu_oidn);
    stock.set_sample_params(64, false, 0, 64);
    stock.reset(fx.buffer_params);

    report_first_full_res_frame(stock, 1, 0.005);
    EXPECT_DOUBLE_EQ(stock.nav_update_interval(), 1.0 / 12.0);

    DenoiseParams off;
    off.use = false;
    stock.set_denoiser_params(off);
    EXPECT_DOUBLE_EQ(stock.nav_update_interval(), 1.0 / 30.0);
  }

  /* Background and headless Bevel modes never upgrade to 60 Hz. */
  for (const bool is_bg : {true, false}) {
    NavFixture fx(/*use_resolution_divider=*/false,
                  /*pixel_size=*/1,
                  /*background=*/is_bg,
                  /*headless=*/!is_bg);
    InspectableNavScheduler bevel(fx.tile_manager, fx.session_params);
    bevel.set_bevel_mode(true);
    bevel.set_sample_params(64, false, 0, 64);
    bevel.reset(fx.buffer_params);

    report_first_full_res_frame(bevel, 1, 0.005);
    EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 30.0);
  }
}

TEST(bevel_vp_camfast_scheduler, hidpi_pixel_size_2_scales_60hz_budget_correctly)
{
  NavFixture fx(/*use_resolution_divider=*/true, /*pixel_size=*/2);
  InspectableNavScheduler bevel(fx.tile_manager, fx.session_params);
  bevel.set_bevel_mode(true);
  bevel.set_sample_params(64, false, 0, 64);
  bevel.reset(fx.buffer_params);

  /* Fast frame (15 ms at pixel_size=2 -> 60 ms at divider=1 -> candidate_60hz == 2 <= 2*2):
   * upgrades cleanly to 1/60 s at native HiDPI divider 2. */
  report_first_full_res_frame(bevel, 2, 0.015);
  EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 60.0);
  bevel.reset(fx.buffer_params);
  EXPECT_EQ(bevel.start_resolution_divider(), 2);

  /* Heavy frame (40 ms at pixel_size=2 -> 160 ms at divider=1 -> candidate_60hz == 5 > 2*2):
   * retains 1/30 s. */
  report_first_full_res_frame(bevel, 2, 0.040);
  EXPECT_DOUBLE_EQ(bevel.nav_update_interval(), 1.0 / 30.0);
}

CCL_NAMESPACE_END
