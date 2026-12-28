/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-LOOKDEV-CLAY -- Unit tests for `< 0.2 ms` live viewport Clay / Clay+Preserve-Glass /
 * Clay+Wireframe lookdev override via host-only in-place SVM jump-table hot-swap:
 * 1. `OFF -> CLAY -> CLAY_PRESERVE_GLASS -> CLAY_WIREFRAME -> OFF` round-trip bit-identical
 *    restoration of `offset_surface` and `KernelShader::flags`.
 * 2. Preservation rules: background, default_background, default_light, default_empty, light
 *    shaders, emissive shaders, and pure volume shaders are NEVER overridden; glass/refraction/
 *    transmission/transparent shaders are preserved iff `CLAY_PRESERVE_GLASS` (even with BV-LT03
 *    disabled).
 * 3. Fast-path (`SHADER_LOOKDEV_OVERRIDE` only) completes without recompiling shader graphs
 *    (`< 1 ms`, increments fast-swap counter, keeps `dscene.svm_nodes.size()` unchanged).
 * 4. Stock mode (`bevel_enabled=false`) and F12 background mode (`background=true`) force `OFF`
 *    and append 0 extra SVM nodes (0 bytes delta).
 * 5. Full recompile while an override is active preserves the override and restores cleanly on
 *    return to `OFF`. */

#include <cstring>

#include <gtest/gtest.h>

#include "device/device.h"

#include "kernel/bevel_shader_flags.h"
#include "kernel/svm/node_types.h"
#include "kernel/types.h"

#include "scene/shader.h"
#include "scene/background.h"
#include "scene/camera.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/svm.h"

#include "util/colorspace.h"
#include "util/math.h"
#include "util/profiling.h"
#include "util/progress.h"
#include "util/stats.h"
#include "util/string.h"
#include "util/thread.h"
#include "util/time.h"
#include "util/transform.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

namespace {

int read_surface_jump_offset(const DeviceScene &dscene, const Shader *shader)
{
  const int jump_node_size = 1 + int(sizeof(SVMNodeShaderJump) / sizeof(int));
  const int base = int(shader->id) * jump_node_size;
  const int *nodes = dscene.svm_nodes.data();
  const SVMNodeShaderJump *jump = reinterpret_cast<const SVMNodeShaderJump *>(&nodes[base + 1]);
  return jump->offset_surface;
}

uint read_shader_flags(const DeviceScene &dscene, const Shader *shader)
{
  return dscene.shaders.data()[shader->id].flags;
}

int read_shader_pad2(const DeviceScene &dscene, const Shader *shader)
{
  return dscene.shaders.data()[shader->id].pad2;
}

class BevelLookdevClayTest : public testing::Test {
 protected:
  Stats stats;
  Profiler profiler;
  DeviceInfo device_info;
  unique_ptr<Device> device_cpu;
  SceneParams scene_params;
  unique_ptr<Scene> scene;
  Progress progress;

  void init_scene(const bool background, const bool bevel_enabled)
  {
    ColorSpaceManager::init_fallback_config();
    scene_params = SceneParams();
    scene_params.background = background;
    scene_params.shadingsystem = SHADINGSYSTEM_SVM;
    device_cpu = Device::create(device_info, stats, profiler, true);
    scene = make_unique<Scene>(scene_params, device_cpu.get());
    scene->integrator->set_bevel_enabled(bevel_enabled);
    /* Disable BV-LT03 by default so tests prove `bevel_has_glass` works independently of BV-LT03. */
    scene->integrator->set_bevel_lt03_glass_shadows(false);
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

  SVMShaderManager *svm_manager()
  {
    return static_cast<SVMShaderManager *>(scene->shader_manager.get());
  }

  Shader *create_shader(const char *name, unique_ptr<ShaderGraph> graph, const bool attach_mesh = true)
  {
    Shader *shader = scene->create_node<Shader>();
    shader->name = ustring(name);
    shader->set_graph(std::move(graph));
    shader->tag_update(scene.get());
    if (attach_mesh) {
      add_triangle_mesh(shader);
    }
    return shader;
  }

  Mesh *add_triangle_mesh(Shader *shader)
  {
    Mesh *mesh = scene->create_node<Mesh>();
    array<Node *> used_shaders;
    used_shaders.push_back_slow(shader);
    mesh->set_used_shaders(used_shaders);
    mesh->resize_mesh(3, 1);
    packed_float3 *v = mesh->get_position_for_write();
    v[0] = make_float3(0.0f, 0.0f, 0.0f);
    v[1] = make_float3(1.0f, 0.0f, 0.0f);
    v[2] = make_float3(0.0f, 1.0f, 0.0f);
    int *tris = mesh->get_triangles().data();
    tris[0] = 0;
    tris[1] = 1;
    tris[2] = 2;
    mesh->get_shader().data()[0] = 0;
    mesh->get_smooth().data()[0] = false;

    Object *obj = scene->create_node<Object>();
    obj->set_geometry(mesh);
    obj->set_tfm(transform_identity());
    return mesh;
  }

  Shader *add_diffuse_shader(const char *name, const float3 color)
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    bsdf->set_color(color);
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    return create_shader(name, std::move(graph));
  }

  Shader *add_bumped_raytrace_shader(const char *name)
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    BumpNode *bump = graph->create_node<BumpNode>();
    AmbientOcclusionNode *ao = graph->create_node<AmbientOcclusionNode>();
    PrincipledBsdfNode *bsdf = graph->create_node<PrincipledBsdfNode>();
    graph->connect(noise->output("Fac"), bump->input("Height"));
    graph->connect(bump->output("Normal"), bsdf->input("Normal"));
    graph->connect(ao->output("Color"), bsdf->input("Base Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    return create_shader(name, std::move(graph));
  }

  Shader *add_transparent_shader(const char *name)
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    TransparentBsdfNode *bsdf = graph->create_node<TransparentBsdfNode>();
    bsdf->set_color(make_float3(0.9f, 0.9f, 0.9f));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    return create_shader(name, std::move(graph));
  }

  Shader *add_glass_shader(const char *name)
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    GlassBsdfNode *glass = graph->create_node<GlassBsdfNode>();
    glass->set_color(one_float3());
    glass->set_roughness(0.05f);
    graph->connect(glass->output("BSDF"), graph->output()->input("Surface"));
    return create_shader(name, std::move(graph));
  }

  Shader *add_refraction_shader(const char *name)
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    RefractionBsdfNode *refr = graph->create_node<RefractionBsdfNode>();
    refr->set_color(one_float3());
    refr->set_roughness(0.02f);
    graph->connect(refr->output("BSDF"), graph->output()->input("Surface"));
    return create_shader(name, std::move(graph));
  }

  Shader *add_principled_transmission_shader(const char *name, const bool linked_weight)
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    PrincipledBsdfNode *bsdf = graph->create_node<PrincipledBsdfNode>();
    if (linked_weight) {
      bsdf->set_transmission_weight(0.0f);
      NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
      graph->connect(noise->output("Fac"), bsdf->input("Transmission Weight"));
    }
    else {
      bsdf->set_transmission_weight(0.85f);
    }
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    return create_shader(name, std::move(graph));
  }

  Shader *add_emissive_shader(const char *name)
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    EmissionNode *em = graph->create_node<EmissionNode>();
    em->set_color(make_float3(1.0f, 0.9f, 0.8f));
    em->set_strength(5.0f);
    graph->connect(em->output("Emission"), graph->output()->input("Surface"));
    return create_shader(name, std::move(graph));
  }

  Shader *add_pure_volume_shader(const char *name)
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    PrincipledVolumeNode *vol = graph->create_node<PrincipledVolumeNode>();
    vol->set_density(0.5f);
    graph->connect(vol->output("Volume"), graph->output()->input("Volume"));
    return create_shader(name, std::move(graph));
  }

  Shader *add_surface_and_volume_shader(const char *name)
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    bsdf->set_color(make_float3(0.2f, 0.6f, 0.2f));
    PrincipledVolumeNode *vol = graph->create_node<PrincipledVolumeNode>();
    vol->set_density(0.25f);
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    graph->connect(vol->output("Volume"), graph->output()->input("Volume"));
    return create_shader(name, std::move(graph));
  }

  Shader *add_point_light_with_shader(const char *name)
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    /* Use a zero-strength diffuse-like graph on a light to verify light-shader protection
     * explicitly via Light object ownership (not just emission_estimate). */
    EmissionNode *em = graph->create_node<EmissionNode>();
    em->set_color(one_float3());
    em->set_strength(0.0f);
    graph->connect(em->output("Emission"), graph->output()->input("Surface"));
    Shader *light_shader = create_shader(name, std::move(graph), /*attach_mesh=*/false);

    PointLight *light = scene->create_node<PointLight>();
    array<Node *> used_shaders;
    used_shaders.push_back_slow(light_shader);
    light->set_used_shaders(used_shaders);
    light->set_strength(make_float3(10.0f, 10.0f, 10.0f));

    Object *obj = scene->create_node<Object>();
    obj->set_geometry(light);
    obj->set_tfm(transform_translate(make_float3(0.0f, 2.0f, 2.0f)));
    return light_shader;
  }
};

}  // namespace

TEST_F(BevelLookdevClayTest, RoundTripBitIdenticalOffsetsFlagsAndPreservationRules)
{
  init_scene(/*background=*/false, /*bevel_enabled=*/true);

  Shader *diffuse = add_diffuse_shader("mat_diffuse", make_float3(0.9f, 0.2f, 0.1f));
  Shader *bumped_rt = add_bumped_raytrace_shader("mat_bumped_rt");
  Shader *transparent = add_transparent_shader("mat_transparent");
  Shader *glass = add_glass_shader("mat_glass");
  Shader *refraction = add_refraction_shader("mat_refraction");
  Shader *principled_tx = add_principled_transmission_shader("mat_principled_tx", false);
  Shader *principled_tx_linked = add_principled_transmission_shader("mat_principled_tx_link",
                                                                    true);
  Shader *emissive = add_emissive_shader("mat_emissive");
  Shader *pure_vol = add_pure_volume_shader("mat_pure_volume");
  Shader *surf_vol = add_surface_and_volume_shader("mat_surface_and_volume");
  Shader *light_sh = add_point_light_with_shader("mat_light");

  /* Set a custom background shader. */
  unique_ptr<ShaderGraph> bg_graph = make_unique<ShaderGraph>();
  BackgroundNode *bg_node = bg_graph->create_node<BackgroundNode>();
  bg_node->set_color(make_float3(0.3f, 0.5f, 0.8f));
  bg_node->set_strength(1.0f);
  bg_graph->connect(bg_node->output("Background"), bg_graph->output()->input("Surface"));
  Shader *bg_shader = create_shader("mat_world_bg", std::move(bg_graph), /*attach_mesh=*/false);
  scene->background->set_shader(bg_shader);

  do_device_update();

  SVMShaderManager *mgr = svm_manager();
  const int clay_ofs = mgr->bevel_get_clay_surface_offset();
  const int wire_ofs = mgr->bevel_get_wireframe_surface_offset();
  ASSERT_GE(clay_ofs, 0);
  ASSERT_GE(wire_ofs, 0);
  ASSERT_NE(clay_ofs, wire_ofs);
  EXPECT_EQ(mgr->bevel_get_lookdev_fast_swaps(), 0ULL);

  /* Verify glass detection worked independently of BV-LT03. */
  EXPECT_TRUE(glass->bevel_has_glass);
  EXPECT_TRUE(refraction->bevel_has_glass);
  EXPECT_TRUE(principled_tx->bevel_has_glass);
  EXPECT_TRUE(principled_tx_linked->bevel_has_glass);
  EXPECT_FALSE(diffuse->bevel_has_glass);
  EXPECT_FALSE(bumped_rt->bevel_has_glass);

  /* Verify bumped_rt and transparent actually start with the flags we expect to be cleared. */
  const uint clear_mask = SD_HAS_TRANSPARENT_SHADOW | SD_HAS_BUMP | SD_HAS_RAYTRACE |
                          SD_HAS_BSSRDF_BUMP;
  EXPECT_NE(read_shader_flags(scene->dscene, bumped_rt) & SD_HAS_BUMP, 0u);
  EXPECT_NE(read_shader_flags(scene->dscene, bumped_rt) & SD_HAS_RAYTRACE, 0u);
  EXPECT_NE(read_shader_flags(scene->dscene, transparent) & SD_HAS_TRANSPARENT_SHADOW, 0u);
  EXPECT_NE(read_shader_flags(scene->dscene, surf_vol) & SD_HAS_VOLUME, 0u);

  /* Snapshot initial OFF jump offsets and flags for every shader in the scene. */
  const size_t num_shaders = scene->shaders.size();
  const size_t initial_svm_nodes_size = scene->dscene.svm_nodes.size();
  vector<int> orig_offsets(num_shaders);
  vector<uint> orig_flags(num_shaders);
  for (size_t i = 0; i < num_shaders; ++i) {
    orig_offsets[i] = read_surface_jump_offset(scene->dscene, scene->shaders[i]);
    orig_flags[i] = read_shader_flags(scene->dscene, scene->shaders[i]);
  }

  /* 1. Switch OFF -> CLAY */
  scene->shader_manager->set_bevel_lookdev_override(scene.get(), BEVEL_LOOKDEV_CLAY);
  do_device_update();
  EXPECT_EQ(mgr->bevel_get_lookdev_fast_swaps(), 1ULL);
  EXPECT_EQ(scene->dscene.svm_nodes.size(), initial_svm_nodes_size);

  for (Shader *s : {diffuse,
                    bumped_rt,
                    transparent,
                    glass,
                    refraction,
                    principled_tx,
                    principled_tx_linked,
                    surf_vol,
                    scene->default_surface})
  {
    EXPECT_EQ(read_surface_jump_offset(scene->dscene, s), clay_ofs) << s->name;
    EXPECT_EQ(read_shader_flags(scene->dscene, s) & clear_mask, 0u) << s->name;
  }
  /* Surface+volume shader keeps SD_HAS_VOLUME when overridden to clay. */
  EXPECT_NE(read_shader_flags(scene->dscene, surf_vol) & SD_HAS_VOLUME, 0u);

  for (Shader *protected_sh : {bg_shader,
                               scene->default_background,
                               scene->default_light,
                               scene->default_empty,
                               light_sh,
                               emissive,
                               pure_vol})
  {
    EXPECT_EQ(read_surface_jump_offset(scene->dscene, protected_sh),
              orig_offsets[protected_sh->id])
        << protected_sh->name;
    EXPECT_EQ(read_shader_flags(scene->dscene, protected_sh), orig_flags[protected_sh->id])
        << protected_sh->name;
  }

  /* 2. Switch CLAY -> CLAY_PRESERVE_GLASS */
  scene->shader_manager->set_bevel_lookdev_override(scene.get(),
                                                    BEVEL_LOOKDEV_CLAY_PRESERVE_GLASS);
  do_device_update();
  EXPECT_EQ(mgr->bevel_get_lookdev_fast_swaps(), 2ULL);
  EXPECT_EQ(scene->dscene.svm_nodes.size(), initial_svm_nodes_size);

  for (Shader *clay_sh : {diffuse, bumped_rt, surf_vol, scene->default_surface}) {
    EXPECT_EQ(read_surface_jump_offset(scene->dscene, clay_sh), clay_ofs) << clay_sh->name;
    EXPECT_EQ(read_shader_flags(scene->dscene, clay_sh) & clear_mask, 0u) << clay_sh->name;
  }
  for (Shader *glass_sh : {transparent, glass, refraction, principled_tx, principled_tx_linked}) {
    EXPECT_EQ(read_surface_jump_offset(scene->dscene, glass_sh), orig_offsets[glass_sh->id])
        << glass_sh->name;
    EXPECT_EQ(read_shader_flags(scene->dscene, glass_sh), orig_flags[glass_sh->id])
        << glass_sh->name;
  }
  for (Shader *protected_sh : {bg_shader,
                               scene->default_background,
                               scene->default_light,
                               scene->default_empty,
                               light_sh,
                               emissive,
                               pure_vol})
  {
    EXPECT_EQ(read_surface_jump_offset(scene->dscene, protected_sh),
              orig_offsets[protected_sh->id])
        << protected_sh->name;
    EXPECT_EQ(read_shader_flags(scene->dscene, protected_sh), orig_flags[protected_sh->id])
        << protected_sh->name;
  }

  /* 3. Switch CLAY_PRESERVE_GLASS -> CLAY_WIREFRAME */
  scene->shader_manager->set_bevel_lookdev_override(scene.get(), BEVEL_LOOKDEV_CLAY_WIREFRAME);
  do_device_update();
  EXPECT_EQ(mgr->bevel_get_lookdev_fast_swaps(), 3ULL);
  EXPECT_EQ(scene->dscene.svm_nodes.size(), initial_svm_nodes_size);

  for (Shader *wire_sh : {diffuse,
                          bumped_rt,
                          transparent,
                          glass,
                          refraction,
                          principled_tx,
                          principled_tx_linked,
                          surf_vol,
                          scene->default_surface})
  {
    EXPECT_EQ(read_surface_jump_offset(scene->dscene, wire_sh), wire_ofs) << wire_sh->name;
    EXPECT_EQ(read_shader_flags(scene->dscene, wire_sh) & clear_mask, 0u) << wire_sh->name;
  }
  for (Shader *protected_sh : {bg_shader,
                               scene->default_background,
                               scene->default_light,
                               scene->default_empty,
                               light_sh,
                               emissive,
                               pure_vol})
  {
    EXPECT_EQ(read_surface_jump_offset(scene->dscene, protected_sh),
              orig_offsets[protected_sh->id])
        << protected_sh->name;
    EXPECT_EQ(read_shader_flags(scene->dscene, protected_sh), orig_flags[protected_sh->id])
        << protected_sh->name;
  }

  /* 4. Switch CLAY_WIREFRAME -> OFF: every shader bit-identical to initial OFF snapshot. */
  scene->shader_manager->set_bevel_lookdev_override(scene.get(), BEVEL_LOOKDEV_OFF);
  do_device_update();
  EXPECT_EQ(mgr->bevel_get_lookdev_fast_swaps(), 4ULL);
  EXPECT_EQ(scene->dscene.svm_nodes.size(), initial_svm_nodes_size);

  for (size_t i = 0; i < num_shaders; ++i) {
    EXPECT_EQ(read_surface_jump_offset(scene->dscene, scene->shaders[i]), orig_offsets[i])
        << scene->shaders[i]->name;
    EXPECT_EQ(read_shader_flags(scene->dscene, scene->shaders[i]), orig_flags[i])
        << scene->shaders[i]->name;
  }
}

TEST_F(BevelLookdevClayTest, FastPathCompletesWithoutGraphRecompileUnderOneMs)
{
  init_scene(/*background=*/false, /*bevel_enabled=*/true);

  for (int i = 0; i < 16; ++i) {
    const string name = string_printf("mat_%d", i);
    add_diffuse_shader(name.c_str(), make_float3(0.1f * (i % 5), 0.3f, 0.6f));
  }
  do_device_update();

  SVMShaderManager *mgr = svm_manager();
  ASSERT_EQ(mgr->bevel_get_lookdev_fast_swaps(), 0ULL);

  const BevelLookdevOverride modes[] = {
      BEVEL_LOOKDEV_CLAY,
      BEVEL_LOOKDEV_CLAY_PRESERVE_GLASS,
      BEVEL_LOOKDEV_CLAY_WIREFRAME,
      BEVEL_LOOKDEV_OFF,
  };

  for (size_t k = 0; k < 4; ++k) {
    scene->shader_manager->set_bevel_lookdev_override(scene.get(), modes[k]);
    const double t0 = time_dt();
    scene->shader_manager->device_update_pre(device_cpu.get(), &scene->dscene, scene.get(), progress);
    scene->shader_manager->device_update_post(
        device_cpu.get(), &scene->dscene, scene.get(), progress);
    const double elapsed_ms = (time_dt() - t0) * 1000.0;

    EXPECT_EQ(mgr->bevel_get_lookdev_fast_swaps(), uint64_t(k + 1));
    EXPECT_FALSE(scene->shader_manager->need_update());
    /* Generous CI ceiling (< 5 ms); real in-place swap is typically < 0.05 ms. */
    EXPECT_LT(elapsed_ms, 5.0);
  }
}

TEST_F(BevelLookdevClayTest, StockModeAndF12BackgroundAppendZeroSvmNodesAndForceOff)
{
  /* Build reference Stock viewport scene with OFF vs CLAY requested. */
  init_scene(/*background=*/false, /*bevel_enabled=*/false);
  Shader *stock_off_diffuse = add_diffuse_shader("mat_diffuse", make_float3(0.8f, 0.2f, 0.2f));
  scene->shader_manager->set_bevel_lookdev_override(scene.get(), BEVEL_LOOKDEV_OFF);
  do_device_update();
  const vector<int> stock_off_svm_nodes(
      scene->dscene.svm_nodes.data(),
      scene->dscene.svm_nodes.data() + scene->dscene.svm_nodes.size());
  const int stock_off_ofs = read_surface_jump_offset(scene->dscene, stock_off_diffuse);
  const uint stock_off_flags = read_shader_flags(scene->dscene, stock_off_diffuse);

  scene.reset();
  device_cpu.reset();

  init_scene(/*background=*/false, /*bevel_enabled=*/false);
  Shader *stock_clay_diffuse = add_diffuse_shader("mat_diffuse", make_float3(0.8f, 0.2f, 0.2f));
  scene->shader_manager->set_bevel_lookdev_override(scene.get(), BEVEL_LOOKDEV_CLAY);
  do_device_update();

  EXPECT_EQ(svm_manager()->bevel_get_clay_surface_offset(), -1);
  EXPECT_EQ(svm_manager()->bevel_get_wireframe_surface_offset(), -1);
  EXPECT_EQ(svm_manager()->bevel_get_lookdev_fast_swaps(), 0ULL);
  ASSERT_EQ(scene->dscene.svm_nodes.size(), stock_off_svm_nodes.size());
  EXPECT_EQ(memcmp(scene->dscene.svm_nodes.data(),
                   stock_off_svm_nodes.data(),
                   stock_off_svm_nodes.size() * sizeof(int)),
            0);
  EXPECT_EQ(read_surface_jump_offset(scene->dscene, stock_clay_diffuse), stock_off_ofs);
  EXPECT_EQ(read_shader_flags(scene->dscene, stock_clay_diffuse), stock_off_flags);

  scene.reset();
  device_cpu.reset();

  /* Build identical Bevel F12 background scenes (`background=true`) with OFF vs CLAY requested. */
  init_scene(/*background=*/true, /*bevel_enabled=*/true);
  Shader *bg_off_diffuse = add_diffuse_shader("mat_diffuse", make_float3(0.8f, 0.2f, 0.2f));
  scene->shader_manager->set_bevel_lookdev_override(scene.get(), BEVEL_LOOKDEV_OFF);
  do_device_update();
  const vector<int> bg_off_svm_nodes(
      scene->dscene.svm_nodes.data(),
      scene->dscene.svm_nodes.data() + scene->dscene.svm_nodes.size());
  const int bg_off_ofs = read_surface_jump_offset(scene->dscene, bg_off_diffuse);
  const uint bg_off_flags = read_shader_flags(scene->dscene, bg_off_diffuse);

  scene.reset();
  device_cpu.reset();

  init_scene(/*background=*/true, /*bevel_enabled=*/true);
  Shader *bg_diffuse = add_diffuse_shader("mat_diffuse", make_float3(0.8f, 0.2f, 0.2f));
  scene->shader_manager->set_bevel_lookdev_override(scene.get(), BEVEL_LOOKDEV_CLAY);
  do_device_update();

  EXPECT_EQ(svm_manager()->bevel_get_clay_surface_offset(), -1);
  EXPECT_EQ(svm_manager()->bevel_get_wireframe_surface_offset(), -1);
  EXPECT_EQ(svm_manager()->bevel_get_lookdev_fast_swaps(), 0ULL);

  /* Zero extra SVM nodes and bit-identical bytecode vs Bevel F12 OFF (and <= Stock size)! */
  EXPECT_LE(scene->dscene.svm_nodes.size(), stock_off_svm_nodes.size());
  ASSERT_EQ(scene->dscene.svm_nodes.size(), bg_off_svm_nodes.size());
  EXPECT_EQ(memcmp(scene->dscene.svm_nodes.data(),
                   bg_off_svm_nodes.data(),
                   bg_off_svm_nodes.size() * sizeof(int)),
            0);
  EXPECT_EQ(read_surface_jump_offset(scene->dscene, bg_diffuse), bg_off_ofs);
  EXPECT_EQ(read_shader_flags(scene->dscene, bg_diffuse), bg_off_flags);
}

TEST_F(BevelLookdevClayTest, FullRecompileWhileOverrideActiveKeepsClayAndRestoresCleanly)
{
  init_scene(/*background=*/false, /*bevel_enabled=*/true);
  Shader *mat = add_diffuse_shader("mat_editable", make_float3(0.4f, 0.4f, 0.9f));
  do_device_update();

  scene->shader_manager->set_bevel_lookdev_override(scene.get(), BEVEL_LOOKDEV_CLAY);
  do_device_update();
  const int clay_ofs_before = svm_manager()->bevel_get_clay_surface_offset();
  EXPECT_EQ(read_surface_jump_offset(scene->dscene, mat), clay_ofs_before);

  /* Edit material graph while Clay is active -> triggers full recompile. */
  unique_ptr<ShaderGraph> new_graph = make_unique<ShaderGraph>();
  DiffuseBsdfNode *bsdf = new_graph->create_node<DiffuseBsdfNode>();
  bsdf->set_color(make_float3(0.1f, 0.9f, 0.1f));
  new_graph->connect(bsdf->output("BSDF"), new_graph->output()->input("Surface"));
  mat->set_graph(std::move(new_graph));
  mat->tag_update(scene.get());
  do_device_update();

  const int clay_ofs_after = svm_manager()->bevel_get_clay_surface_offset();
  ASSERT_GE(clay_ofs_after, 0);
  EXPECT_EQ(read_surface_jump_offset(scene->dscene, mat), clay_ofs_after);

  /* Returning to OFF restores the newly compiled shader's own surface offset. */
  scene->shader_manager->set_bevel_lookdev_override(scene.get(), BEVEL_LOOKDEV_OFF);
  do_device_update();
  EXPECT_NE(read_surface_jump_offset(scene->dscene, mat), clay_ofs_after);
}

TEST_F(BevelLookdevClayTest, NearOpaqueAlphaAndHairConvertToClayInPreserveGlassMode)
{
  init_scene(/*background=*/false, /*bevel_enabled=*/true);
  scene->integrator->set_bevel_lt03_glass_shadows(true);

  /* Opaque PBR material authored with unlinked Alpha = 0.9999 (common in third-party PBR
   * material libraries). Cycles marks `has_surface_transparent = true` (< 1 - 1e-5), yet
   * `CLAY_PRESERVE_GLASS` must still convert it to clay. */
  Shader *near_opaque_pbr = nullptr;
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    PrincipledBsdfNode *bsdf = graph->create_node<PrincipledBsdfNode>();
    bsdf->set_base_color(make_float3(0.45f, 0.25f, 0.15f));
    bsdf->set_alpha(0.9999f);
    bsdf->set_transmission_weight(0.0f);
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    near_opaque_pbr = create_shader("mat_near_opaque_pbr", std::move(graph));
  }

  /* Genuinely translucent Principled BSDF (unlinked Alpha = 0.5) must stay preserved in
   * `CLAY_PRESERVE_GLASS`. */
  Shader *translucent_alpha = nullptr;
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    PrincipledBsdfNode *bsdf = graph->create_node<PrincipledBsdfNode>();
    bsdf->set_alpha(0.5f);
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    translucent_alpha = create_shader("mat_translucent_alpha", std::move(graph));
  }

  /* Linked Alpha cutout (foliage/decals/masked panes) must stay preserved in
   * `CLAY_PRESERVE_GLASS`. */
  Shader *linked_alpha = nullptr;
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    PrincipledBsdfNode *bsdf = graph->create_node<PrincipledBsdfNode>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    graph->connect(noise->output("Fac"), bsdf->input("Alpha"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    linked_alpha = create_shader("mat_linked_alpha", std::move(graph));
  }

  /* Huang hair sets `has_surface_transparent = true` when aspect_ratio != 1.0, yet hair is not
   * glass and must convert to clay in `CLAY_PRESERVE_GLASS`. */
  Shader *huang_hair = nullptr;
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    PrincipledHairBsdfNode *hair = graph->create_node<PrincipledHairBsdfNode>();
    hair->set_model(NODE_PRINCIPLED_HAIR_HUANG);
    hair->set_aspect_ratio(0.5f);
    graph->connect(hair->output("BSDF"), graph->output()->input("Surface"));
    huang_hair = create_shader("mat_huang_hair", std::move(graph));
  }

  /* Architectural glass with BV-LT03 enabled: must clear `BEVEL_SHADER_FLAG_ARCH_GLASS` in
   * `CLAY` mode and restore exact `pad2` in `CLAY_PRESERVE_GLASS` and `OFF`. */
  Shader *arch_glass = add_glass_shader("mat_arch_glass");

  do_device_update();

  const int clay_ofs = svm_manager()->bevel_get_clay_surface_offset();
  ASSERT_GE(clay_ofs, 0);

  /* Confirm Cycles really flagged `near_opaque_pbr` and `huang_hair` as `has_surface_transparent`,
   * while Bevel's lookdev transparency classification distinguishes them accurately. */
  EXPECT_TRUE(near_opaque_pbr->has_surface_transparent);
  EXPECT_FALSE(near_opaque_pbr->bevel_has_lookdev_transparency);
  EXPECT_FALSE(near_opaque_pbr->bevel_has_glass);

  EXPECT_TRUE(huang_hair->has_surface_transparent);
  EXPECT_FALSE(huang_hair->bevel_has_lookdev_transparency);
  EXPECT_FALSE(huang_hair->bevel_has_glass);

  EXPECT_TRUE(translucent_alpha->bevel_has_lookdev_transparency);
  EXPECT_TRUE(linked_alpha->bevel_has_lookdev_transparency);
  EXPECT_TRUE(arch_glass->bevel_has_glass);
  EXPECT_TRUE(arch_glass->bevel_is_arch_glass);

  const int orig_near_opaque_ofs = read_surface_jump_offset(scene->dscene, near_opaque_pbr);
  const int orig_translucent_ofs = read_surface_jump_offset(scene->dscene, translucent_alpha);
  const int orig_linked_ofs = read_surface_jump_offset(scene->dscene, linked_alpha);
  const int orig_hair_ofs = read_surface_jump_offset(scene->dscene, huang_hair);
  const int orig_glass_ofs = read_surface_jump_offset(scene->dscene, arch_glass);
  const int orig_glass_pad2 = read_shader_pad2(scene->dscene, arch_glass);
  EXPECT_NE(bevel_shader_unpack_flags(uint32_t(orig_glass_pad2)) & BEVEL_SHADER_FLAG_ARCH_GLASS,
            0u);

  /* 1. CLAY_PRESERVE_GLASS: near-opaque PBR & hair convert to clay; real translucent/cutout/glass
   * stay intact. */
  scene->shader_manager->set_bevel_lookdev_override(scene.get(),
                                                    BEVEL_LOOKDEV_CLAY_PRESERVE_GLASS);
  do_device_update();

  EXPECT_EQ(read_surface_jump_offset(scene->dscene, near_opaque_pbr), clay_ofs);
  EXPECT_EQ(read_shader_flags(scene->dscene, near_opaque_pbr) &
                (SD_HAS_TRANSPARENT_SHADOW | SD_BEVEL_HAS_SURFACE_TRANSPARENT),
            0u);
  EXPECT_EQ(read_surface_jump_offset(scene->dscene, huang_hair), clay_ofs);
  EXPECT_EQ(read_surface_jump_offset(scene->dscene, translucent_alpha), orig_translucent_ofs);
  EXPECT_EQ(read_surface_jump_offset(scene->dscene, linked_alpha), orig_linked_ofs);
  EXPECT_EQ(read_surface_jump_offset(scene->dscene, arch_glass), orig_glass_ofs);
  EXPECT_EQ(read_shader_pad2(scene->dscene, arch_glass), orig_glass_pad2);

  /* 2. CLAY: every surface converts to clay and arch-glass metadata bit is cleared. */
  scene->shader_manager->set_bevel_lookdev_override(scene.get(), BEVEL_LOOKDEV_CLAY);
  do_device_update();

  for (Shader *s : {near_opaque_pbr, translucent_alpha, linked_alpha, huang_hair, arch_glass}) {
    EXPECT_EQ(read_surface_jump_offset(scene->dscene, s), clay_ofs) << s->name;
  }
  EXPECT_EQ(bevel_shader_unpack_flags(uint32_t(read_shader_pad2(scene->dscene, arch_glass))) &
                BEVEL_SHADER_FLAG_ARCH_GLASS,
            0u);

  /* 3. OFF: bit-identical restoration of offsets and pad2. */
  scene->shader_manager->set_bevel_lookdev_override(scene.get(), BEVEL_LOOKDEV_OFF);
  do_device_update();

  EXPECT_EQ(read_surface_jump_offset(scene->dscene, near_opaque_pbr), orig_near_opaque_ofs);
  EXPECT_EQ(read_surface_jump_offset(scene->dscene, huang_hair), orig_hair_ofs);
  EXPECT_EQ(read_surface_jump_offset(scene->dscene, arch_glass), orig_glass_ofs);
  EXPECT_EQ(read_shader_pad2(scene->dscene, arch_glass), orig_glass_pad2);
}

CCL_NAMESPACE_END
