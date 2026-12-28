/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-LIGHT-RAY-FAST -- 3-bucket light packing, <= 2-emitter Light-Tree auto-bypass, and
 * interior static-triangle ray-offset fast-out unit tests. */

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>

#include "device/device.h"

#include "kernel/features.h"
#include "kernel/light/bevel_light_fast.h"
#include "kernel/light/bevel_lt04.h"
#include "kernel/types.h"

#include "scene/background.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/light_tree.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "util/colorspace.h"
#include "util/progress.h"
#include "util/stats.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Pure C++ mirror of the `integrate_surface_ray_offset` fast-out predicate in
 * `intern/cycles/kernel/integrator/shade_surface.h` (guarded under `__KERNEL_BEVEL_VARIANT__`).
 * `ccl_never_inline` prevents MSVC `/fp:fast` from constant-folding `quiet_NaN() > 1e-3f`. */
ccl_never_inline bool bevel_surface_ray_offset_can_fast_out(const int sd_type,
                                                  const float3 sd_P,
                                                  const float3 ray_P,
                                                  const float sd_u,
                                                  const float sd_v,
                                                  const float3 sd_Ng,
                                                  const float3 ray_D)
{
  return (sd_type == PRIMITIVE_TRIANGLE) && isequal(ray_P, sd_P) && (sd_u > 1e-3f) &&
         (sd_v > 1e-3f) && ((1.0f - sd_u - sd_v) > 1e-3f) && (fabsf(dot(sd_Ng, ray_D)) > 0.05f);
}

class BevelLightRayFastTest : public testing::Test {
 protected:
  Stats stats;
  Profiler profiler;
  DeviceInfo device_info;
  unique_ptr<Device> device_cpu;
  SceneParams scene_params;
  unique_ptr<Scene> scene;

  void SetUp() override
  {
    ColorSpaceManager::init_fallback_config();
    device_cpu = Device::create(device_info, stats, profiler, true);
    scene = make_unique<Scene>(scene_params, device_cpu.get());
    scene->default_light->id = 0;
    scene->default_light->emission_estimate = one_float3();
    scene->default_surface->id = 1;
    scene->default_background->id = 2;
    scene->integrator->set_bevel_enabled(true);
    scene->integrator->set_use_light_tree(true);
  }

  void TearDown() override
  {
    scene.reset();
    device_cpu.reset();
  }

  template<typename LightT>
  Object *add_light_object(LightT **out_light = nullptr, const bool enabled = true)
  {
    LightT *light = scene->create_node<LightT>();
    light->set_strength(one_float3());
    light->set_is_enabled(enabled);
    Object *obj = scene->create_node<Object>();
    obj->set_geometry(light);
    obj->set_tfm(transform_identity());
    obj->index = static_cast<int>(scene->objects.size() - 1);
    if (out_light != nullptr) {
      *out_light = light;
    }
    return obj;
  }

  Object *add_emissive_mesh(const size_t num_emissive_tris,
                            const size_t num_non_emissive_tris = 0,
                            const size_t num_subd_faces = 0)
  {
    Shader *emissive_shader = scene->create_node<Shader>();
    emissive_shader->id = 10;
    emissive_shader->emission_estimate = make_float3(5.0f, 5.0f, 5.0f);
    emissive_shader->emission_sampling = EMISSION_SAMPLING_FRONT_BACK;

    Shader *diffuse_shader = scene->create_node<Shader>();
    diffuse_shader->id = 11;
    diffuse_shader->emission_estimate = zero_float3();
    diffuse_shader->emission_sampling = EMISSION_SAMPLING_NONE;

    Mesh *mesh = scene->create_node<Mesh>();
    array<Node *> used_shaders(2);
    used_shaders[0] = emissive_shader;
    used_shaders[1] = diffuse_shader;
    mesh->set_used_shaders(used_shaders);

    const size_t total_tris = num_emissive_tris + num_non_emissive_tris;
    mesh->resize_mesh(int(total_tris * 3), int(total_tris));
    packed_float3 *verts = mesh->get_position_for_write();
    int *tris = mesh->get_triangles().data();
    int *tri_shaders = mesh->get_shader().data();

    for (size_t i = 0; i < total_tris; i++) {
      const float x = float(i);
      verts[i * 3 + 0] = make_float3(x, 0.0f, 0.0f);
      verts[i * 3 + 1] = make_float3(x + 0.5f, 0.0f, 0.0f);
      verts[i * 3 + 2] = make_float3(x, 0.5f, 0.0f);
      tris[i * 3 + 0] = int(i * 3 + 0);
      tris[i * 3 + 1] = int(i * 3 + 1);
      tris[i * 3 + 2] = int(i * 3 + 2);
      tri_shaders[i] = (i < num_emissive_tris) ? 0 : 1;
    }

    mesh->set_num_subd_faces(num_subd_faces);
    mesh->prim_offset = 0;
    mesh->compute_bounds();

    Object *obj = scene->create_node<Object>();
    obj->set_geometry(mesh);
    obj->set_tfm(transform_identity());
    obj->index = static_cast<int>(scene->objects.size() - 1);
    obj->compute_bounds(false);
    return obj;
  }
};

}  // namespace

/* --- 3-Bucket Light Packing & 3-Site Index Sync ------------------------------------------- */

TEST_F(BevelLightRayFastTest, ThreeBucketPackingVsStockOrder)
{
  /* Interleaved input order: Area0, Sun0, Point0, Bg0, Portal0, DisabledSun, Spot0, Sun1, Area1. */
  AreaLight *area0 = nullptr;
  SunLight *sun0 = nullptr;
  PointLight *point0 = nullptr;
  BackgroundLight *bg0 = nullptr;
  AreaLight *portal0 = nullptr;
  SunLight *sun_disabled = nullptr;
  SpotLight *spot0 = nullptr;
  SunLight *sun1 = nullptr;
  AreaLight *area1 = nullptr;

  Object *obj_area0 = add_light_object(&area0, true);
  Object *obj_sun0 = add_light_object(&sun0, true);
  Object *obj_point0 = add_light_object(&point0, true);
  Object *obj_bg0 = add_light_object(&bg0, true);
  add_light_object(&portal0, true);
  portal0->set_is_portal(true);
  add_light_object(&sun_disabled, false);
  Object *obj_spot0 = add_light_object(&spot0, true);
  Object *obj_sun1 = add_light_object(&sun1, true);
  Object *obj_area1 = add_light_object(&area1, true);

  /* Stock mode (`packed_three_bucket == false`): exact upstream `scene->objects` order,
   * excluding portals and disabled lights. */
  const vector<LightManager::BevelPackedLightEntry> stock =
      LightManager::bevel_build_packed_light_order(scene.get(), false);
  ASSERT_EQ(stock.size(), 7u);
  EXPECT_EQ(stock[0].object, obj_area0);
  EXPECT_EQ(stock[1].object, obj_sun0);
  EXPECT_EQ(stock[2].object, obj_point0);
  EXPECT_EQ(stock[3].object, obj_bg0);
  EXPECT_EQ(stock[4].object, obj_spot0);
  EXPECT_EQ(stock[5].object, obj_sun1);
  EXPECT_EQ(stock[6].object, obj_area1);
  for (int i = 0; i < 7; i++) {
    EXPECT_EQ(stock[i].light_index, i);
  }

  /* Bevel mode (`packed_three_bucket == true`): [SUN][BACKGROUND][LOCAL], preserving relative
   * order within each bucket. */
  const vector<LightManager::BevelPackedLightEntry> packed =
      LightManager::bevel_build_packed_light_order(scene.get(), true);
  ASSERT_EQ(packed.size(), 7u);
  /* Bucket 0: SUN [0..2) */
  EXPECT_EQ(packed[0].object, obj_sun0);
  EXPECT_EQ(packed[0].light->get_light_type(), LIGHT_SUN);
  EXPECT_EQ(packed[1].object, obj_sun1);
  EXPECT_EQ(packed[1].light->get_light_type(), LIGHT_SUN);
  /* Bucket 1: BACKGROUND [2..3) */
  EXPECT_EQ(packed[2].object, obj_bg0);
  EXPECT_EQ(packed[2].light->get_light_type(), LIGHT_BACKGROUND);
  /* Bucket 2: LOCAL [3..7) */
  EXPECT_EQ(packed[3].object, obj_area0);
  EXPECT_EQ(packed[3].light->get_light_type(), LIGHT_AREA);
  EXPECT_EQ(packed[4].object, obj_point0);
  EXPECT_EQ(packed[4].light->get_light_type(), LIGHT_POINT);
  EXPECT_EQ(packed[5].object, obj_spot0);
  EXPECT_EQ(packed[5].light->get_light_type(), LIGHT_SPOT);
  EXPECT_EQ(packed[6].object, obj_area1);
  EXPECT_EQ(packed[6].light->get_light_type(), LIGHT_AREA);

  for (int i = 0; i < 7; i++) {
    EXPECT_EQ(packed[i].light_index, i);
  }
}

TEST_F(BevelLightRayFastTest, ThreeSiteSyncDistributionLightTreeAndLT04Slots)
{
  /* Interleaved local + sun + portal lights with non-neutral BV-LT04 multipliers & shadow opacity
   * plus a uniform (disabled-MIS) background light with non-neutral World multiplier. */
  AreaLight *area0 = nullptr;
  SunLight *sun0 = nullptr;
  PointLight *point0 = nullptr;
  SunLight *sun1 = nullptr;
  SpotLight *spot0 = nullptr;
  AreaLight *portal0 = nullptr;
  BackgroundLight *bg_uniform = nullptr;

  Object *obj_area0 = add_light_object(&area0, true);
  area0->set_bevel_diffuse_mult(0.25f);
  area0->set_bevel_shadow_opacity(0.6f);

  Object *obj_sun0 = add_light_object(&sun0, true);
  sun0->set_angle(0.02f);
  sun0->set_bevel_glossy_mult(1.75f);

  Object *obj_point0 = add_light_object(&point0, true);
  /* Neutral point light: must keep pad == 0. */

  Object *obj_sun1 = add_light_object(&sun1, true);
  sun1->set_bevel_diffuse_mult(2.5f);
  sun1->set_bevel_shadow_opacity(0.4f);

  Object *obj_spot0 = add_light_object(&spot0, true);
  spot0->set_bevel_transmission_mult(0.5f);

  add_light_object(&portal0, true);
  portal0->set_is_portal(true);

  add_light_object(&bg_uniform, false);
  bg_uniform->set_use_mis(false);
  bg_uniform->set_bevel_camera_mult(0.35f);
  /* Remove portal so uniform world stays disabled in test_enabled_lights and skips GPU shader eval
   * while still populating World Slot 1. */
  portal0->set_is_portal(false);
  portal0->set_strength(zero_float3());

  Progress progress;

  /* Pass A: Bevel mode with Light Tree bypassed (`KERNEL_FEATURE_LIGHT_TREE` cleared) -> verifies
   * `dscene->lights[]`, `dscene->light_distribution[]`, and `dscene->bevel_light_mults[]` sync. */
  scene->dscene.data.kernel_features = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_LT04 |
                                       KERNEL_FEATURE_BEVEL_LT04_SHADOW;
  scene->light_manager->tag_update(scene.get(), LightManager::UPDATE_ALL);
  scene->light_manager->device_update(device_cpu.get(), &scene->dscene, scene.get(), progress);

  const KernelIntegrator &ki = scene->dscene.data.integrator;
  EXPECT_FALSE(ki.use_light_tree);
  EXPECT_EQ(ki.num_lights, 5);
  EXPECT_EQ(ki.num_distant_lights, 2);
  EXPECT_EQ(ki.num_background_lights, 0);
  EXPECT_EQ(ki.num_distant_lights - ki.num_background_lights, 2);
  EXPECT_EQ(ki.portal_offset, 5);

  ASSERT_EQ(scene->dscene.lights.size(), 5u);
  const KernelLight *klights = scene->dscene.lights.data();
  /* Bucket 0: [0..2) = Sun0, Sun1 */
  EXPECT_EQ(klights[0].type, LIGHT_SUN);
  EXPECT_EQ(klights[0].object_id, obj_sun0->index);
  EXPECT_EQ(klights[1].type, LIGHT_SUN);
  EXPECT_EQ(klights[1].object_id, obj_sun1->index);
  /* Bucket 2: [2..5) = Area0, Point0, Spot0 */
  EXPECT_EQ(klights[2].type, LIGHT_AREA);
  EXPECT_EQ(klights[2].object_id, obj_area0->index);
  EXPECT_EQ(klights[3].type, LIGHT_POINT);
  EXPECT_EQ(klights[3].object_id, obj_point0->index);
  EXPECT_EQ(klights[4].type, LIGHT_SPOT);
  EXPECT_EQ(klights[4].object_id, obj_spot0->index);

  /* Verify BV-LT04 slot bindings stayed 1:1 synced to packed light indices. */
  const KernelBevelLightMult *kmults = scene->dscene.bevel_light_mults.data();
  ASSERT_GE(scene->dscene.bevel_light_mults.size(), 6u);
  /* Slot 1 = disabled uniform background world multiplier. */
  EXPECT_FLOAT_EQ(kmults[BEVEL_LT04_WORLD_SLOT].camera, 0.35f);
  /* Sun0 at packed index 0. */
  ASSERT_GT(klights[0].pad, BEVEL_LT04_WORLD_SLOT);
  EXPECT_FLOAT_EQ(kmults[klights[0].pad].glossy, 1.75f);
  /* Sun1 at packed index 1. */
  ASSERT_GT(klights[1].pad, BEVEL_LT04_WORLD_SLOT);
  EXPECT_FLOAT_EQ(kmults[klights[1].pad].diffuse, 2.5f);
  EXPECT_FLOAT_EQ(kmults[klights[1].pad].shadow_opacity, 0.4f);
  /* Area0 at packed index 2. */
  ASSERT_GT(klights[2].pad, BEVEL_LT04_WORLD_SLOT);
  EXPECT_FLOAT_EQ(kmults[klights[2].pad].diffuse, 0.25f);
  EXPECT_FLOAT_EQ(kmults[klights[2].pad].shadow_opacity, 0.6f);
  /* Neutral Point0 at packed index 3 keeps pad == 0. */
  EXPECT_EQ(klights[3].pad, 0);
  /* Spot0 at packed index 4. */
  ASSERT_GT(klights[4].pad, BEVEL_LT04_WORLD_SLOT);
  EXPECT_FLOAT_EQ(kmults[klights[4].pad].transmission, 0.5f);

  /* Verify Site 2 (`light_distribution`) indices match `dscene->lights[]` 1:1. */
  ASSERT_EQ(scene->dscene.light_distribution.size(), 6u);
  const KernelLightDistribution *dist = scene->dscene.light_distribution.data();
  for (int i = 0; i < 5; i++) {
    const int packed_idx = ~dist[i].prim;
    ASSERT_GE(packed_idx, 0);
    ASSERT_LT(packed_idx, 5);
    EXPECT_EQ(dist[i].object_id, klights[packed_idx].object_id);
  }

  /* Pass B: Bevel mode with Light Tree active (`KERNEL_FEATURE_LIGHT_TREE` set) -> verifies
   * Site 3 (`LightTree` -> `light_tree_emitters`) indices match `dscene->lights[]` 1:1. */
  scene->dscene.data.kernel_features = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_LIGHT_TREE |
                                       KERNEL_FEATURE_BEVEL_LT04 |
                                       KERNEL_FEATURE_BEVEL_LT04_SHADOW;
  scene->light_manager->tag_update(scene.get(), LightManager::UPDATE_ALL);
  scene->light_manager->device_update(device_cpu.get(), &scene->dscene, scene.get(), progress);

  EXPECT_TRUE(scene->dscene.data.integrator.use_light_tree);
  ASSERT_EQ(scene->dscene.light_tree_emitters.size(), 5u);
  const KernelLightTreeEmitter *kemitters = scene->dscene.light_tree_emitters.data();
  const KernelLight *klights_lt = scene->dscene.lights.data();
  std::unordered_map<int, int> seen_packed_indices;
  for (int i = 0; i < 5; i++) {
    ASSERT_LT(kemitters[i].light.id, 0);
    const int packed_idx = ~kemitters[i].light.id;
    ASSERT_GE(packed_idx, 0);
    ASSERT_LT(packed_idx, 5);
    EXPECT_EQ(kemitters[i].object_id, klights_lt[packed_idx].object_id);
    seen_packed_indices[packed_idx]++;
  }
  EXPECT_EQ(seen_packed_indices.size(), 5u);
}

TEST_F(BevelLightRayFastTest, PortalBucketAtNumLightsOffset)
{
  AreaLight *area0 = nullptr;
  AreaLight *portal0 = nullptr;
  SunLight *sun0 = nullptr;

  Object *obj_area0 = add_light_object(&area0, true);
  Object *obj_portal0 = add_light_object(&portal0, true);
  portal0->set_is_portal(true);
  Object *obj_sun0 = add_light_object(&sun0, true);

  Progress progress;
  scene->dscene.data.kernel_features = KERNEL_FEATURE_PATH_TRACING;
  scene->light_manager->tag_update(scene.get(), LightManager::UPDATE_ALL);
  scene->light_manager->device_update(device_cpu.get(), &scene->dscene, scene.get(), progress);

  const KernelIntegrator &ki = scene->dscene.data.integrator;
  EXPECT_EQ(ki.num_lights, 2);
  EXPECT_EQ(ki.num_distant_lights, 1);
  EXPECT_EQ(ki.num_background_lights, 0);
  EXPECT_EQ(ki.num_portals, 1);
  EXPECT_EQ(ki.portal_offset, 2);

  ASSERT_EQ(scene->dscene.lights.size(), 3u);
  const KernelLight *klights = scene->dscene.lights.data();
  /* Bucket 0: Sun */
  EXPECT_EQ(klights[0].type, LIGHT_SUN);
  EXPECT_EQ(klights[0].object_id, obj_sun0->index);
  /* Bucket 2: Local Area */
  EXPECT_EQ(klights[1].type, LIGHT_AREA);
  EXPECT_EQ(klights[1].object_id, obj_area0->index);
  /* Bucket 3: Portal at portal_offset == num_lights */
  EXPECT_EQ(klights[2].object_id, obj_portal0->index);
}

/* --- <= 2-Emitter Light-Tree Auto-Bypass -------------------------------------------------- */

TEST_F(BevelLightRayFastTest, LightTreeBypassCountAndVetoes)
{
  const uint64_t no_ll = KERNEL_FEATURE_PATH_TRACING;
  const uint64_t with_ll = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_LIGHT_LINKING;

  /* 0 emitters: bypass in Bevel mode, keep in Stock mode. */
  EXPECT_FALSE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));
  scene->integrator->set_bevel_enabled(false);
  EXPECT_TRUE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));
  scene->integrator->set_bevel_enabled(true);

  /* 1 light: bypass in Bevel mode; vetoed by Light Linking and by Stock mode. */
  AreaLight *area0 = nullptr;
  add_light_object(&area0, true);
  EXPECT_FALSE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));
  EXPECT_TRUE(LightManager::bevel_should_use_light_tree(scene.get(), with_ll));
  scene->integrator->set_bevel_enabled(false);
  EXPECT_TRUE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));
  scene->integrator->set_bevel_enabled(true);

  /* 2 lights: still bypasses (<= 2). */
  SunLight *sun0 = nullptr;
  add_light_object(&sun0, true);
  EXPECT_FALSE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));

  /* Adding a disabled light, zero-strength light, and uniform BackgroundLight keeps count == 2. */
  PointLight *disabled_pt = nullptr;
  add_light_object(&disabled_pt, false);
  PointLight *zero_pt = nullptr;
  add_light_object(&zero_pt, true);
  zero_pt->set_strength(zero_float3());
  BackgroundLight *bg = nullptr;
  add_light_object(&bg, true);
  bg->set_use_mis(true);
  scene->background->get_shader(scene.get())->has_surface_spatial_varying = false;
  EXPECT_FALSE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));

  /* Spatially varying HDRI background makes active emitters == 3 -> keep Light Tree! */
  scene->background->get_shader(scene.get())->has_surface_spatial_varying = true;
  EXPECT_TRUE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));
  scene->background->get_shader(scene.get())->has_surface_spatial_varying = false;
  EXPECT_FALSE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));

  /* Portal forces background light active -> 3 active emitters -> keep Light Tree! */
  AreaLight *portal = nullptr;
  add_light_object(&portal, false);
  portal->set_is_portal(true);
  EXPECT_TRUE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));
  portal->set_is_portal(false);
  portal->set_strength(zero_float3());
  EXPECT_FALSE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));

  /* 3rd enabled light -> keep Light Tree! */
  SpotLight *spot0 = nullptr;
  add_light_object(&spot0, true);
  EXPECT_TRUE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));

  /* User explicitly disabled Light Tree -> always returns false. */
  scene->integrator->set_use_light_tree(false);
  EXPECT_FALSE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));
  EXPECT_FALSE(LightManager::bevel_should_use_light_tree(scene.get(), with_ll));
}

TEST_F(BevelLightRayFastTest, LightTreeBypassRespectsEmissiveMeshes)
{
  const uint64_t no_ll = KERNEL_FEATURE_PATH_TRACING;

  /* 2 emissive triangles + 20 non-emissive triangles: total active emitters == 2 -> bypass. */
  add_emissive_mesh(2, 20);
  EXPECT_FALSE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));

  /* Adding 1 more light pushes total active emitters to 3 -> keep Light Tree. */
  PointLight *pt = nullptr;
  add_light_object(&pt, true);
  EXPECT_TRUE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));

  /* Disabling that light returns to 2 emitters -> bypass again. */
  pt->set_is_enabled(false);
  EXPECT_FALSE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));

  /* Another emissive mesh with 1 triangle pushes total to 3 -> keep Light Tree. */
  add_emissive_mesh(1, 0);
  EXPECT_TRUE(LightManager::bevel_should_use_light_tree(scene.get(), no_ll));
}

TEST_F(BevelLightRayFastTest, LightTreeBypassKeepsSubdividedEmissiveMesh)
{
  /* Un-tessellated subdivided emissive mesh conservatively keeps Light Tree enabled. */
  add_emissive_mesh(0, 0, 1);
  EXPECT_TRUE(LightManager::bevel_should_use_light_tree(scene.get(), KERNEL_FEATURE_PATH_TRACING));
}

TEST_F(BevelLightRayFastTest, LightTreeBypassRespectsEmissiveMeshesAfterDeviceUpdatePre)
{
  /* Fresh emissive mesh shader before `device_update_post()` has default
   * `emission_sampling == EMISSION_SAMPLING_NONE`. Calling `ShaderManager::device_update_pre()`
   * (as `Scene::device_update()` does before `update_kernel_features()`) MUST estimate emission
   * so `bevel_should_use_light_tree()` counts the emissive triangles and keeps the Light Tree. */
  Shader *emissive = scene->create_node<Shader>();
  unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
  PrincipledBsdfNode *bsdf = graph->create_node<PrincipledBsdfNode>();
  bsdf->set_emission_color(make_float3(1.0f, 0.9f, 0.75f));
  bsdf->set_emission_strength(18.0f);
  graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
  emissive->set_graph(std::move(graph));
  emissive->tag_update(scene.get());
  ASSERT_EQ(emissive->emission_sampling, EMISSION_SAMPLING_NONE);

  Mesh *mesh = scene->create_node<Mesh>();
  array<Node *> used(1);
  used[0] = emissive;
  mesh->set_used_shaders(used);
  mesh->resize_mesh(12, 4);
  packed_float3 *verts = mesh->get_position_for_write();
  int *tris = mesh->get_triangles().data();
  int *tri_shaders = mesh->get_shader().data();
  for (int i = 0; i < 4; ++i) {
    const float x = float(i);
    verts[i * 3 + 0] = make_float3(x, 0.0f, 0.0f);
    verts[i * 3 + 1] = make_float3(x + 0.5f, 0.0f, 0.0f);
    verts[i * 3 + 2] = make_float3(x, 0.5f, 0.0f);
    tris[i * 3 + 0] = i * 3 + 0;
    tris[i * 3 + 1] = i * 3 + 1;
    tris[i * 3 + 2] = i * 3 + 2;
    tri_shaders[i] = 0;
  }
  mesh->prim_offset = 0;
  mesh->compute_bounds();

  Object *obj = scene->create_node<Object>();
  obj->set_geometry(mesh);
  obj->set_tfm(transform_identity());
  obj->index = static_cast<int>(scene->objects.size() - 1);
  obj->compute_bounds(false);

  Progress progress;
  scene->shader_manager->device_update_pre(scene->device, &scene->dscene, scene.get(), progress);
  EXPECT_NE(emissive->emission_sampling, EMISSION_SAMPLING_NONE);
  EXPECT_TRUE(LightManager::bevel_should_use_light_tree(scene.get(), KERNEL_FEATURE_PATH_TRACING));
}

/* --- integrate_surface_ray_offset Fast-Out Boundary Cases --------------------------------- */

TEST(BevelSurfaceRayOffsetFastOut, InteriorNonGrazingStaticTriangle)
{
  const float3 P = make_float3(1.25f, -0.5f, 3.0f);
  const float3 Ng = make_float3(0.0f, 0.0f, 1.0f);

  /* Reflection and transmission interior rays well above thresholds -> fast-out OK. */
  EXPECT_TRUE(bevel_surface_ray_offset_can_fast_out(
      PRIMITIVE_TRIANGLE, P, P, 0.25f, 0.25f, Ng, normalize(make_float3(0.2f, 0.1f, 0.9f))));
  EXPECT_TRUE(bevel_surface_ray_offset_can_fast_out(
      PRIMITIVE_TRIANGLE, P, P, 0.25f, 0.25f, Ng, normalize(make_float3(0.2f, 0.1f, -0.9f))));
  /* Just inside both barycentric (> 1e-3) and grazing (> 0.05) margins. */
  EXPECT_TRUE(bevel_surface_ray_offset_can_fast_out(
      PRIMITIVE_TRIANGLE, P, P, 1.1e-3f, 1.1e-3f, Ng, make_float3(0.0f, 0.998f, 0.051f)));
  EXPECT_TRUE(bevel_surface_ray_offset_can_fast_out(
      PRIMITIVE_TRIANGLE, P, P, 0.499f, 0.499f, Ng, make_float3(0.0f, 0.998f, -0.051f)));
}

TEST(BevelSurfaceRayOffsetFastOut, RejectsEdgesGrazingShiftedAndNonStaticTriangles)
{
  const float3 P = make_float3(1.25f, -0.5f, 3.0f);
  const float3 Ng = make_float3(0.0f, 0.0f, 1.0f);
  const float3 D_ok = make_float3(0.0f, 0.0f, 1.0f);

  /* Barycentric boundary / edge / vertex rejections (u, v, or 1 - u - v <= 1e-3). */
  EXPECT_FALSE(
      bevel_surface_ray_offset_can_fast_out(PRIMITIVE_TRIANGLE, P, P, 1e-3f, 0.4f, Ng, D_ok));
  EXPECT_FALSE(
      bevel_surface_ray_offset_can_fast_out(PRIMITIVE_TRIANGLE, P, P, 0.0f, 0.4f, Ng, D_ok));
  EXPECT_FALSE(
      bevel_surface_ray_offset_can_fast_out(PRIMITIVE_TRIANGLE, P, P, 0.4f, 1e-3f, Ng, D_ok));
  EXPECT_FALSE(
      bevel_surface_ray_offset_can_fast_out(PRIMITIVE_TRIANGLE, P, P, 0.5f, 0.499f, Ng, D_ok));
  EXPECT_FALSE(
      bevel_surface_ray_offset_can_fast_out(PRIMITIVE_TRIANGLE, P, P, 0.5f, 0.4995f, Ng, D_ok));

  /* Grazing angle rejections (|dot(Ng, D)| <= 0.05). */
  EXPECT_FALSE(bevel_surface_ray_offset_can_fast_out(
      PRIMITIVE_TRIANGLE, P, P, 0.3f, 0.3f, Ng, make_float3(0.0f, 1.0f, 0.05f)));
  EXPECT_FALSE(bevel_surface_ray_offset_can_fast_out(
      PRIMITIVE_TRIANGLE, P, P, 0.3f, 0.3f, Ng, make_float3(0.0f, 1.0f, -0.05f)));
  EXPECT_FALSE(bevel_surface_ray_offset_can_fast_out(
      PRIMITIVE_TRIANGLE, P, P, 0.3f, 0.3f, Ng, make_float3(1.0f, 0.0f, 0.0f)));

  /* Shifted ray origin (shadow terminator offset or ray portal offset): must NOT fast-out. */
  const float3 P_shifted = P + make_float3(0.0f, 0.0f, 1e-5f);
  EXPECT_FALSE(bevel_surface_ray_offset_can_fast_out(
      PRIMITIVE_TRIANGLE, P, P_shifted, 0.3f, 0.3f, Ng, D_ok));

  /* Motion triangles and non-triangle primitives: must NOT fast-out. */
  EXPECT_FALSE(bevel_surface_ray_offset_can_fast_out(
      PRIMITIVE_MOTION_TRIANGLE, P, P, 0.3f, 0.3f, Ng, D_ok));
  EXPECT_FALSE(bevel_surface_ray_offset_can_fast_out(
      PRIMITIVE_CURVE_THICK, P, P, 0.3f, 0.3f, Ng, D_ok));
  EXPECT_FALSE(bevel_surface_ray_offset_can_fast_out(
      PRIMITIVE_CURVE_RIBBON, P, P, 0.3f, 0.3f, Ng, D_ok));
  EXPECT_FALSE(
      bevel_surface_ray_offset_can_fast_out(PRIMITIVE_POINT, P, P, 0.3f, 0.3f, Ng, D_ok));
  EXPECT_FALSE(bevel_surface_ray_offset_can_fast_out(PRIMITIVE_LAMP, P, P, 0.3f, 0.3f, Ng, D_ok));

  /* NaN safety: any NaN input must safely fall through to exact self-intersection test. */
  const float nan_val = std::numeric_limits<float>::quiet_NaN();
  EXPECT_FALSE(
      bevel_surface_ray_offset_can_fast_out(PRIMITIVE_TRIANGLE, P, P, nan_val, 0.3f, Ng, D_ok));
  EXPECT_FALSE(
      bevel_surface_ray_offset_can_fast_out(PRIMITIVE_TRIANGLE, P, P, 0.3f, nan_val, Ng, D_ok));
  EXPECT_FALSE(bevel_surface_ray_offset_can_fast_out(
      PRIMITIVE_TRIANGLE, P, P, 0.3f, 0.3f, Ng, make_float3(0.0f, 0.0f, nan_val)));
  EXPECT_FALSE(bevel_surface_ray_offset_can_fast_out(
      PRIMITIVE_TRIANGLE, P, make_float3(nan_val, P.y, P.z), 0.3f, 0.3f, Ng, D_ok));
}

/* --- BV-LIGHT-FAST: Chen-Asau Monotone Guided CDF & Light Tree bcone Trig Pack ------------ */

namespace {

/* Exact 1D Van der Corput base-2 radical inverse (Sobol dimension 0) in [0, 1). */
float bevel_van_der_corput_base2(uint32_t bits)
{
  bits = (bits << 16u) | (bits >> 16u);
  bits = ((bits & 0x55555555u) << 1u) | ((bits & 0xAAAAAAAAu) >> 1u);
  bits = ((bits & 0x33333333u) << 2u) | ((bits & 0xCCCCCCCCu) >> 2u);
  bits = ((bits & 0x0F0F0F0Fu) << 4u) | ((bits & 0xF0F0F0F0u) >> 4u);
  bits = ((bits & 0x00FF00FFu) << 8u) | ((bits & 0xFF00FF00u) >> 8u);
  return float(bits) * 2.3283064365386963e-10f; /* / 2^32 */
}

/* Build a normalized `KernelLightDistribution` buffer + Chen-Asau `'BVGD'` tail mirroring
 * `LightManager::device_update_distribution`. If `custom_light_weights` is non-empty, analytic
 * lights use those weights instead of uniform `lightarea` (to test the non-uniform fallback). */
std::vector<KernelLightDistribution> bevel_build_test_guided_dist(
    const std::vector<float> &tri_areas,
    const int num_lights,
    const std::vector<float> &custom_light_weights = {})
{
  const int num_triangles = int(tri_areas.size());
  const int n = num_triangles + num_lights;
  const uint32_t max_bins = bevel_light_dist_guide_bins(size_t(n));
  const size_t tail_slots = bevel_light_dist_guide_tail_slots(max_bins);

  std::vector<KernelLightDistribution> dist(size_t(n) + 1u + tail_slots);
  std::memset(dist.data(), 0, dist.size() * sizeof(KernelLightDistribution));

  float totarea = 0.0f;
  int offset = 0;
  for (int i = 0; i < num_triangles; i++) {
    dist[size_t(offset)].totarea = totarea;
    dist[size_t(offset)].prim = i;
    dist[size_t(offset)].object_id = 0;
    dist[size_t(offset)].visibility_flag = 0;
    totarea += tri_areas[size_t(i)];
    offset++;
  }

  if (num_lights > 0) {
    const float uniform_area = (totarea > 0.0f) ? (totarea / float(num_lights)) : 1.0f;
    for (int k = 0; k < num_lights; k++) {
      dist[size_t(offset)].totarea = totarea;
      dist[size_t(offset)].prim = ~k;
      dist[size_t(offset)].object_id = 1;
      dist[size_t(offset)].visibility_flag = 0;
      const float w = (k < int(custom_light_weights.size())) ? custom_light_weights[size_t(k)] :
                                                               uniform_area;
      totarea += w;
      offset++;
    }
  }

  dist[size_t(n)].totarea = totarea;
  dist[size_t(n)].prim = 0;
  dist[size_t(n)].object_id = OBJECT_NONE;
  dist[size_t(n)].visibility_flag = 0;

  if (totarea > 0.0f) {
    for (int i = 0; i < n; i++) {
      dist[size_t(i)].totarea /= totarea;
    }
    dist[size_t(n)].totarea = 1.0f;
    if (bevel_light_dist_build_guide(
            dist.data(), num_triangles, num_lights, max_bins, &dist[size_t(n + 1)]))
    {
      dist[size_t(n)].visibility_flag = BEVEL_LIGHT_DIST_GUIDE_MAGIC;
    }
  }

  return dist;
}

void bevel_verify_bit_exact_sweep(const std::vector<KernelLightDistribution> &dist,
                                  const int num_triangles,
                                  const int num_lights,
                                  const int num_grid_samples)
{
  const int n = num_triangles + num_lights;
  ASSERT_EQ(dist[size_t(n)].visibility_flag, BEVEL_LIGHT_DIST_GUIDE_MAGIC);

  int hdr_tris = -1;
  int hdr_lights = -1;
  int hdr_bins = -1;
  bool hdr_uniform = false;
  ASSERT_TRUE(bevel_light_dist_guide_unpack_header(
      dist[size_t(n + 1)], n, hdr_tris, hdr_lights, hdr_bins, hdr_uniform));
  EXPECT_EQ(hdr_tris, num_triangles);
  EXPECT_EQ(hdr_lights, num_lights);

  auto check_sample = [&](const float r) {
    const int stock_idx = bevel_light_dist_stock_sample_array(dist.data(), n, r);
    const int bevel_idx = bevel_light_dist_guide_sample_array(dist.data(), n, r);
    ASSERT_GE(bevel_idx, 0);
    ASSERT_LT(bevel_idx, n);
    ASSERT_EQ(bevel_idx, stock_idx) << "Mismatch at rand=" << r << " (n=" << n << ")";
  };

  /* 1. Special boundary & non-finite floats (subnormals, 0, 0.5 edges, 1 - ulp, 1, Inf, NaN). */
  const float special_rands[] = {
      -std::numeric_limits<float>::infinity(),
      -2.0f,
      -1.0f,
      -std::numeric_limits<float>::min(),
      -std::numeric_limits<float>::denorm_min(),
      -0.0f,
      0.0f,
      std::numeric_limits<float>::denorm_min(),
      std::nextafter(0.0f, 1.0f),
      std::numeric_limits<float>::min(),
      1e-7f,
      std::nextafter(0.5f, 0.0f),
      0.5f,
      std::nextafter(0.5f, 1.0f),
      std::nextafter(1.0f, 0.0f),
      1.0f,
      std::nextafter(1.0f, 2.0f),
      2.0f,
      std::numeric_limits<float>::infinity(),
      std::numeric_limits<float>::quiet_NaN(),
  };
  for (const float r : special_rands) {
    check_sample(r);
  }

  /* 2. Exact guide bin boundaries +- 1 ULP. */
  const float tri_cdf_end = (num_triangles > 0) ? dist[size_t(num_triangles)].totarea : 0.0f;
  const float cdf_max = hdr_uniform ? tri_cdf_end : 1.0f;
  if (hdr_bins > 0 && cdf_max > 0.0f) {
    for (int k = 0; k <= hdr_bins; k++) {
      const float edge = float((double(k) / double(hdr_bins)) * double(cdf_max));
      check_sample(std::nextafter(edge, -1.0f));
      check_sample(edge);
      check_sample(std::nextafter(edge, 2.0f));
    }
  }

  /* 3. Exact analytic-light CDF boundaries +- 1 ULP. */
  for (int k = 0; k <= num_lights; k++) {
    const float edge = dist[size_t(num_triangles + k)].totarea;
    check_sample(std::nextafter(edge, -1.0f));
    check_sample(edge);
    check_sample(std::nextafter(edge, 2.0f));
  }

  /* 4. High-density uniform + Van der Corput sweep (100,000+ samples). */
  for (int s = 0; s < num_grid_samples; s++) {
    check_sample((float(s) + 0.5f) / float(num_grid_samples));
    check_sample(bevel_van_der_corput_base2(uint32_t(s)));
  }
}

}  // namespace

TEST(BevelLightFast, GuidedCdfBitExactnessSweep)
{
  /* 1. Classroom-like mixed scene: 80,648 varied-area mesh tris + 10 analytic lights. */
  {
    const int num_tris = 80648;
    const int num_lights = 10;
    std::vector<float> tri_areas(size_t(num_tris), 0.0f);
    for (int i = 0; i < num_tris; i++) {
      if ((i % 19) == 0) {
        tri_areas[size_t(i)] = 0.0f; /* interleaved zero-area triangle */
      }
      else {
        tri_areas[size_t(i)] = 1e-4f + 0.05f * float((i * 131 + 17) % 997);
      }
    }
    const std::vector<KernelLightDistribution> dist = bevel_build_test_guided_dist(tri_areas,
                                                                                   num_lights);
    bevel_verify_bit_exact_sweep(dist, num_tris, num_lights, 50000);
  }

  /* 2. Triangle-only scene: 5,003 varied-area + zero-area triangles, 0 lights. */
  {
    const int num_tris = 5003;
    std::vector<float> tri_areas(size_t(num_tris), 0.0f);
    for (int i = 0; i < num_tris; i++) {
      tri_areas[size_t(i)] = ((i % 7) == 0) ? 0.0f : (0.1f + float((i * 37) % 1009));
    }
    const std::vector<KernelLightDistribution> dist = bevel_build_test_guided_dist(tri_areas, 0);
    bevel_verify_bit_exact_sweep(dist, num_tris, 0, 10000);
  }

  /* 3. Light-only scene: 0 triangles + 50 uniform analytic lights (pure O(1) path). */
  {
    const std::vector<float> no_tris;
    const std::vector<KernelLightDistribution> dist = bevel_build_test_guided_dist(no_tris, 50);
    int hdr_tris = -1, hdr_lights = -1, hdr_bins = -1;
    bool hdr_uniform = false;
    ASSERT_TRUE(bevel_light_dist_guide_unpack_header(
        dist[51], 50, hdr_tris, hdr_lights, hdr_bins, hdr_uniform));
    EXPECT_TRUE(hdr_uniform);
    EXPECT_EQ(hdr_bins, 0);
    bevel_verify_bit_exact_sweep(dist, 0, 50, 10000);
  }

  /* 4. Heavily skewed + huge dominant triangle + leading/trailing zero-area tris + 1 light. */
  {
    const int num_tris = 600;
    std::vector<float> tri_areas(size_t(num_tris), 0.0f);
    /* Leading zero-area plateau [0..9], huge dominant triangle at 10, tiny triangles, trailing
     * zero-area plateau [590..599]. */
    tri_areas[10] = 5000.0f;
    for (int i = 11; i < 590; i++) {
      tri_areas[size_t(i)] = std::pow(10.0f, -3.0f + 5.0f * (float(i - 11) / 579.0f));
    }
    const std::vector<KernelLightDistribution> dist = bevel_build_test_guided_dist(tri_areas, 1);
    bevel_verify_bit_exact_sweep(dist, num_tris, 1, 10000);
  }

  /* 5. Non-uniform analytic lights fallback: `uniform_lights == false`, guide covers `[0, n)`. */
  {
    const int num_tris = 40;
    const int num_lights = 10;
    std::vector<float> tri_areas(size_t(num_tris), 1.0f);
    std::vector<float> non_uniform_lights(size_t(num_lights), 1.0f);
    non_uniform_lights[0] = 100.0f;
    non_uniform_lights[9] = 0.01f;
    const std::vector<KernelLightDistribution> dist = bevel_build_test_guided_dist(
        tri_areas, num_lights, non_uniform_lights);
    int hdr_tris = -1, hdr_lights = -1, hdr_bins = -1;
    bool hdr_uniform = true;
    ASSERT_TRUE(bevel_light_dist_guide_unpack_header(
        dist[size_t(num_tris + num_lights + 1)],
        num_tris + num_lights,
        hdr_tris,
        hdr_lights,
        hdr_bins,
        hdr_uniform));
    EXPECT_FALSE(hdr_uniform);
    EXPECT_EQ(hdr_bins, 256);
    bevel_verify_bit_exact_sweep(dist, num_tris, num_lights, 10000);
  }
}

TEST(BevelLightFast, GuidedCdfPreserves1DQmcStratification)
{
  /* Classroom-like distribution: 80,648 dim mesh triangles on [0, 0.5) + 10 bright analytic
   * lights on [0.5, 1.0). A 1D Van der Corput (Sobol dim-0) sequence of N = 2^16 samples must
   * preserve exact O(1/N) stratum counts (zero Binomial noise degradation). */
  const int num_tris = 80648;
  const int num_lights = 10;
  const int n = num_tris + num_lights;
  std::vector<float> tri_areas(size_t(num_tris), 1.0f);
  const std::vector<KernelLightDistribution> dist = bevel_build_test_guided_dist(tri_areas,
                                                                                 num_lights);
  ASSERT_EQ(dist[size_t(n)].visibility_flag, BEVEL_LIGHT_DIST_GUIDE_MAGIC);

  constexpr int kSamples = 65536;
  constexpr int kTriStrata = 32;
  int tri_hits = 0;
  int light_hits = 0;
  std::vector<int> per_light_hits(size_t(num_lights), 0);
  std::vector<int> tri_strata_hits(size_t(kTriStrata), 0);

  for (int s = 0; s < kSamples; s++) {
    const float u = bevel_van_der_corput_base2(uint32_t(s));
    const int idx = bevel_light_dist_guide_sample_array(dist.data(), n, u);
    ASSERT_EQ(idx, bevel_light_dist_stock_sample_array(dist.data(), n, u));

    if (idx < num_tris) {
      tri_hits++;
      /* Check 1D CDF stratum preservation across the 80,648-triangle half [0, 0.5). */
      const float mid_cdf = 0.5f * (dist[size_t(idx)].totarea + dist[size_t(idx + 1)].totarea);
      const int stratum = clamp(int((mid_cdf * 2.0f) * float(kTriStrata)), 0, kTriStrata - 1);
      tri_strata_hits[size_t(stratum)]++;
    }
    else {
      light_hits++;
      per_light_hits[size_t(idx - num_tris)]++;
    }
  }

  /* Exact 50/50 split between mesh triangles and analytic lights (<= 1 sample for float32 ULP at
   * 0.5, vs Binomial std dev ~128 samples when stratification is destroyed). */
  EXPECT_EQ(tri_hits + light_hits, kSamples);
  EXPECT_LE(std::abs(tri_hits - kSamples / 2), 1);
  EXPECT_LE(std::abs(light_hits - kSamples / 2), 1);

  /* Every analytic light receives ~3276.8 hits within O(1/N) (discrepancy <= 2 samples vs ~+-57
   * std dev for Walker-Vose alias!). */
  const double expected_per_light = double(kSamples / 2) / double(num_lights);
  for (int k = 0; k < num_lights; k++) {
    EXPECT_LE(std::fabs(double(per_light_hits[size_t(k)]) - expected_per_light), 2.0);
  }

  /* Monotone inverse CDF: sorted inputs produce non-decreasing emitter indices. */
  int prev_idx = 0;
  for (int s = 0; s < 4096; s++) {
    const float u = float(s) / 4096.0f;
    const int idx = bevel_light_dist_guide_sample_array(dist.data(), n, u);
    EXPECT_GE(idx, prev_idx);
    prev_idx = idx;
  }

  /* Every 1/32 stratum of the triangle half [0, 0.5) stays within O(1/N) of exact 1024 hits. */
  for (int st = 0; st < kTriStrata; st++) {
    EXPECT_NEAR(double(tri_strata_hits[size_t(st)]), double((kSamples / 2) / kTriStrata), 2.0);
  }
}

TEST(BevelLightFast, GuidedCdfMemoryFootprintAndDegenerateFallback)
{
  /* 1. Classroom-scale 80,658 emitters: guide tail <= 8 KB (> 99% smaller than 645 KB alias). */
  const size_t n_classroom = 80658u;
  const uint32_t bins_large = bevel_light_dist_guide_bins(n_classroom);
  const size_t tail_slots_large = bevel_light_dist_guide_tail_slots(bins_large);
  const size_t tail_bytes_large = tail_slots_large * sizeof(KernelLightDistribution);
  EXPECT_EQ(bins_large, 1024u);
  EXPECT_EQ(tail_slots_large, 258u);
  EXPECT_EQ(tail_bytes_large, 4128u);
  EXPECT_LE(tail_bytes_large, 8192u);
  const size_t old_alias_bytes = ((n_classroom + 1u) / 2u) * sizeof(KernelLightDistribution);
  EXPECT_LT(double(tail_bytes_large) / double(old_alias_bytes), 0.01);

  /* 2. Small emitter count (< 2048): 256 bins = 66 slots = 1,056 bytes. */
  EXPECT_EQ(bevel_light_dist_guide_bins(27u), 256u);
  EXPECT_EQ(bevel_light_dist_guide_tail_slots(256u), 66u);

  /* 3. Degenerate all-zero distribution returns false and cleanly falls back to Stock. */
  const int n_degen = 25;
  const uint32_t max_bins = bevel_light_dist_guide_bins(size_t(n_degen));
  std::vector<KernelLightDistribution> degen(size_t(n_degen) + 1u +
                                             bevel_light_dist_guide_tail_slots(max_bins));
  std::memset(degen.data(), 0, degen.size() * sizeof(KernelLightDistribution));
  EXPECT_FALSE(
      bevel_light_dist_build_guide(degen.data(), n_degen, 0, max_bins, &degen[size_t(n_degen + 1)]));
  EXPECT_EQ(degen[size_t(n_degen)].visibility_flag, 0);
  EXPECT_EQ(bevel_light_dist_guide_sample_array(degen.data(), n_degen, 0.5f),
            bevel_light_dist_stock_sample_array(degen.data(), n_degen, 0.5f));

  /* 4. Corrupted header magic falls back cleanly to Stock without out-of-bounds reads. */
  std::vector<float> tri_areas(32, 1.0f);
  std::vector<KernelLightDistribution> bad_hdr = bevel_build_test_guided_dist(tri_areas, 4);
  bad_hdr[37].totarea = 0.0f; /* clobber 'BVGD' magic in header slot */
  for (const float r : {0.0f, 0.25f, 0.5f, 0.75f, 0.9999f}) {
    EXPECT_EQ(bevel_light_dist_guide_sample_array(bad_hdr.data(), 36, r),
              bevel_light_dist_stock_sample_array(bad_hdr.data(), 36, r));
  }
}

TEST(BevelLightFast, LightTreeBconeTrigPackUnpackAccuracyAndLayout)
{
  EXPECT_EQ(sizeof(KernelLightTreeNode), 80u);
  EXPECT_EQ(offsetof(KernelLightTreeNode, pad), 69u);

  constexpr int kSteps = 64;
  float max_err_cos_o = 0.0f;
  float max_err_sin_o = 0.0f;
  float max_err_cos_sum = 0.0f;
  float max_err_cos_diff = 0.0f;

  for (int io = 0; io <= kSteps; io++) {
    const float theta_o = M_PI_F * (float(io) / float(kSteps));
    for (int ie = 0; ie <= kSteps; ie++) {
      const float theta_e = M_PI_F * (float(ie) / float(kSteps));

      KernelLightTreeNode knode;
      std::memset(&knode, 0xA5, sizeof(knode));
      knode.type = LIGHT_TREE_INNER;
      knode.bcone.theta_o = theta_o;
      knode.bcone.theta_e = theta_e;

      bevel_light_tree_pack_bcone_trig(knode);

      /* Original bcone angles MUST remain 100% untouched. */
      EXPECT_FLOAT_EQ(knode.bcone.theta_o, theta_o);
      EXPECT_FLOAT_EQ(knode.bcone.theta_e, theta_e);
      EXPECT_NE(knode.pad[0] & BEVEL_BCONE_TRIG_VALID, 0);
      const bool away_from_pi = std::fabs((double(theta_o) + double(theta_e)) - double(M_PI_F)) >
                                1e-5;
      if (away_from_pi) {
        EXPECT_EQ((knode.pad[0] & BEVEL_BCONE_SUM_GT_PI) != 0,
                  (double(theta_o) + double(theta_e) > double(M_PI_F)));
      }
      EXPECT_EQ((knode.pad[0] & BEVEL_BCONE_DIFF_NEG) != 0, (theta_e - theta_o < 0.0f));
      EXPECT_EQ(knode.pad[1], 0u);
      EXPECT_EQ(knode.pad[2], 0u);

      float cos_o = 0.0f;
      float sin_o = 0.0f;
      float cos_sum = 0.0f;
      float cos_diff = 0.0f;
      bool sum_gt_pi = false;
      bool diff_neg = false;
      bevel_light_tree_unpack_bcone_trig(
          &knode, cos_o, sin_o, cos_sum, cos_diff, sum_gt_pi, diff_neg);

      EXPECT_EQ(sum_gt_pi, (knode.pad[0] & BEVEL_BCONE_SUM_GT_PI) != 0);
      if (away_from_pi) {
        EXPECT_EQ(sum_gt_pi, double(theta_o) + double(theta_e) > double(M_PI_F));
      }
      EXPECT_EQ(diff_neg, theta_e - theta_o < 0.0f);

      max_err_cos_o = std::max(max_err_cos_o, std::fabs(cos_o - std::cos(theta_o)));
      max_err_sin_o = std::max(max_err_sin_o, std::fabs(sin_o - std::sin(theta_o)));
      const double exact_cos_sum = std::fmin(
          std::fmax(std::cos(double(theta_o) + double(theta_e)), -1.0), 1.0);
      const double exact_cos_diff = std::fmin(
          std::fmax(std::cos(double(theta_e) - double(theta_o)), -1.0), 1.0);
      /* P1-C2 & Sun-cutoff safety: quantized `cos_sum` and `cos_diff` must both be conservatively
       * <= exact cosine so visibility tests never falsely cull clusters and `min_importance`
       * cutoffs are never spuriously zeroed. */
      EXPECT_LE(double(cos_sum), exact_cos_sum + 1e-7);
      EXPECT_LE(double(cos_diff), exact_cos_diff + 1e-7);
      max_err_cos_sum = std::max(max_err_cos_sum, std::fabs(cos_sum - float(exact_cos_sum)));
      max_err_cos_diff = std::max(max_err_cos_diff, std::fabs(cos_diff - float(exact_cos_diff)));
    }
  }

  EXPECT_LE(max_err_cos_o, 2e-5f);
  EXPECT_LE(max_err_sin_o, 2e-5f);
  EXPECT_LE(max_err_cos_sum, 3.1e-5f);
  EXPECT_LE(max_err_cos_diff, 3.1e-5f);

  /* Distant nodes (`LIGHT_TREE_DISTANT`) stay unpacked (`pad[0] == 0`) so distant clusters run
   * exact stock importance without 16-bit trig quantization; non-distant `theta_o == 0` nodes
   * satisfy `cos_sum == cos_diff <= exact cos(theta_e)` across small Sun angles. */
  const float sun_angles_deg[] = {0.1f, 0.526f, 1.0f, 1.5f, 5.0f, 45.0f};
  for (const float deg : sun_angles_deg) {
    const float theta_e = (deg * M_PI_F / 180.0f) * 0.5f;

    KernelLightTreeNode distant_node;
    std::memset(&distant_node, 0xA5, sizeof(distant_node));
    distant_node.type = LIGHT_TREE_DISTANT;
    distant_node.bcone.theta_o = 0.0f;
    distant_node.bcone.theta_e = theta_e;
    bevel_light_tree_pack_bcone_trig(distant_node);
    for (int b = 0; b < 11; b++) {
      EXPECT_EQ(distant_node.pad[b], 0u);
    }

    KernelLightTreeNode local_node;
    std::memset(&local_node, 0xA5, sizeof(local_node));
    local_node.type = LIGHT_TREE_LEAF;
    local_node.bcone.theta_o = 0.0f;
    local_node.bcone.theta_e = theta_e;
    bevel_light_tree_pack_bcone_trig(local_node);
    EXPECT_NE(local_node.pad[0] & BEVEL_BCONE_TRIG_VALID, 0);

    float cos_o = 0.0f;
    float sin_o = 0.0f;
    float cos_sum = 0.0f;
    float cos_diff = 0.0f;
    bool sum_gt_pi = false;
    bool diff_neg = false;
    bevel_light_tree_unpack_bcone_trig(
        &local_node, cos_o, sin_o, cos_sum, cos_diff, sum_gt_pi, diff_neg);
    EXPECT_FLOAT_EQ(cos_sum, cos_diff);
    EXPECT_LE(double(cos_diff), std::cos(double(theta_e)) + 1e-7);
  }

  /* P1-C2: spotlight / spread-limited `bevel_light_tree_cos_theta_e` uses exact `cosf`, while
   * `bevel_light_tree_fast_cos_theta_e` matches stock `fast_cosf` for `min_importance`. */
  for (int i = 1; i < 64; ++i) {
    const float te = (float(i) / 64.0f) * M_PI_F;
    if (te == M_PI_2_F) {
      continue;
    }
    EXPECT_FLOAT_EQ(bevel_light_tree_cos_theta_e(te), std::cos(te));
    EXPECT_FLOAT_EQ(bevel_light_tree_fast_cos_theta_e(te), fast_cosf(te));
  }
}

TEST_F(BevelLightRayFastTest, SceneLightDistributionGuideAndTreePadStockVsBevel)
{
  /* 24 emissive triangles + 3 lights = 27 emitters (> 16 threshold for Chen-Asau guide table). */
  add_emissive_mesh(24, 0);
  AreaLight *area0 = nullptr;
  PointLight *point0 = nullptr;
  SpotLight *spot0 = nullptr;
  add_light_object(&area0, true);
  add_light_object(&point0, true);
  add_light_object(&spot0, true);

  Progress progress;

  /* 1. Bevel mode, Light Tree OFF -> Chen-Asau guide table appended and 'BVGD' magic set. */
  scene->integrator->set_bevel_enabled(true);
  scene->integrator->set_use_light_tree(false);
  scene->dscene.data.kernel_features = KERNEL_FEATURE_PATH_TRACING;
  scene->light_manager->tag_update(scene.get(), LightManager::UPDATE_ALL);
  scene->light_manager->device_update(device_cpu.get(), &scene->dscene, scene.get(), progress);

  const int n = scene->dscene.data.integrator.num_distribution;
  ASSERT_EQ(n, 27);
  const uint32_t expected_bins = bevel_light_dist_guide_bins(size_t(n));
  const size_t expected_tail_slots = bevel_light_dist_guide_tail_slots(expected_bins);
  ASSERT_EQ(scene->dscene.light_distribution.size(), size_t(n + 1) + expected_tail_slots);
  const KernelLightDistribution *dist = scene->dscene.light_distribution.data();
  EXPECT_EQ(dist[n].visibility_flag, BEVEL_LIGHT_DIST_GUIDE_MAGIC);

  int hdr_tris = -1;
  int hdr_lights = -1;
  int hdr_bins = -1;
  bool hdr_uniform = false;
  ASSERT_TRUE(bevel_light_dist_guide_unpack_header(
      dist[n + 1], n, hdr_tris, hdr_lights, hdr_bins, hdr_uniform));
  EXPECT_EQ(hdr_tris, 24);
  EXPECT_EQ(hdr_lights, 3);
  EXPECT_EQ(hdr_bins, int(expected_bins));
  EXPECT_TRUE(hdr_uniform);

  /* Bit-exactness parity between guided sampler and Stock binary search on live Scene buffer. */
  for (int s = 0; s < 10000; s++) {
    const float r = (float(s) + 0.5f) / 10000.0f;
    EXPECT_EQ(bevel_light_dist_guide_sample_array(dist, n, r),
              bevel_light_dist_stock_sample_array(dist, n, r));
  }
  for (const float r :
       {0.0f, std::nextafter(0.5f, 0.0f), 0.5f, std::nextafter(1.0f, 0.0f), 1.0f})
  {
    EXPECT_EQ(bevel_light_dist_guide_sample_array(dist, n, r),
              bevel_light_dist_stock_sample_array(dist, n, r));
  }

  /* 2. Stock mode, Light Tree OFF -> exact stock size (n + 1) and visibility_flag == 0. */
  scene->integrator->set_bevel_enabled(false);
  scene->light_manager->tag_update(scene.get(), LightManager::UPDATE_ALL);
  scene->light_manager->device_update(device_cpu.get(), &scene->dscene, scene.get(), progress);

  ASSERT_EQ(scene->dscene.light_distribution.size(), size_t(n + 1));
  EXPECT_EQ(scene->dscene.light_distribution.data()[n].visibility_flag, 0);

  /* 3. Bevel mode, Light Tree ON -> non-distant tree nodes have valid packed trig in pad[0..10],
   * while `LIGHT_TREE_DISTANT` stays unpacked (`pad[0] == 0`). */
  scene->integrator->set_bevel_enabled(true);
  scene->integrator->set_use_light_tree(true);
  scene->dscene.data.kernel_features = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_LIGHT_TREE;
  scene->light_manager->tag_update(scene.get(), LightManager::UPDATE_ALL);
  scene->light_manager->device_update(device_cpu.get(), &scene->dscene, scene.get(), progress);

  ASSERT_GT(scene->dscene.light_tree_nodes.size(), 0u);
  for (size_t i = 0; i < scene->dscene.light_tree_nodes.size(); i++) {
    const KernelLightTreeNode &knode = scene->dscene.light_tree_nodes.data()[i];
    if (knode.type == LIGHT_TREE_DISTANT) {
      for (int b = 0; b < 11; b++) {
        EXPECT_EQ(knode.pad[b], 0u);
      }
      continue;
    }
    EXPECT_NE(knode.pad[0] & BEVEL_BCONE_TRIG_VALID, 0);
    float cos_o, sin_o, cos_sum, cos_diff;
    bool sum_gt_pi, diff_neg;
    bevel_light_tree_unpack_bcone_trig(
        &knode, cos_o, sin_o, cos_sum, cos_diff, sum_gt_pi, diff_neg);
    EXPECT_LE(std::fabs(cos_o - std::cos(knode.bcone.theta_o)), 2e-5f);
    EXPECT_LE(std::fabs(sin_o - std::sin(knode.bcone.theta_o)), 2e-5f);
  }

  /* 4. Stock mode, Light Tree ON -> every node pad[0..10] is strictly zero. */
  scene->integrator->set_bevel_enabled(false);
  scene->light_manager->tag_update(scene.get(), LightManager::UPDATE_ALL);
  scene->light_manager->device_update(device_cpu.get(), &scene->dscene, scene.get(), progress);

  ASSERT_GT(scene->dscene.light_tree_nodes.size(), 0u);
  for (size_t i = 0; i < scene->dscene.light_tree_nodes.size(); i++) {
    const KernelLightTreeNode &knode = scene->dscene.light_tree_nodes.data()[i];
    for (int b = 0; b < 11; b++) {
      EXPECT_EQ(knode.pad[b], 0u);
    }
  }

  /* 5. Bevel mode, Light Tree ON with distant Sun lights -> `LIGHT_TREE_DISTANT` node stays
   * unpacked (`pad[0] == 0`) while non-distant nodes keep packed bcone trig. */
  SunLight *sun0 = nullptr;
  SunLight *sun1 = nullptr;
  add_light_object(&sun0, true);
  add_light_object(&sun1, true);
  sun0->set_angle(0.526f * M_PI_F / 180.0f);
  sun1->set_angle(0.526f * M_PI_F / 180.0f);
  scene->integrator->set_bevel_enabled(true);
  scene->integrator->set_use_light_tree(true);
  scene->dscene.data.kernel_features = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_LIGHT_TREE;
  scene->light_manager->tag_update(scene.get(), LightManager::UPDATE_ALL);
  scene->light_manager->device_update(device_cpu.get(), &scene->dscene, scene.get(), progress);

  int distant_nodes = 0;
  for (size_t i = 0; i < scene->dscene.light_tree_nodes.size(); i++) {
    const KernelLightTreeNode &knode = scene->dscene.light_tree_nodes.data()[i];
    if (knode.type == LIGHT_TREE_DISTANT) {
      distant_nodes++;
      for (int b = 0; b < 11; b++) {
        EXPECT_EQ(knode.pad[b], 0u);
      }
    }
    else {
      EXPECT_NE(knode.pad[0] & BEVEL_BCONE_TRIG_VALID, 0);
    }
  }
  EXPECT_EQ(distant_nodes, 1);
}

CCL_NAMESPACE_END
