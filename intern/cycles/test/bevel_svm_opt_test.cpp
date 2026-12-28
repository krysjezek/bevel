/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-SVM-OPT -- Unit tests for dead-node folding, attribute pruning, exact matte
 * Principled BSDF lowering, and tight active-lobe closure counting:
 * 1. `BumpNode::constant_fold()`: Strength <= 0 or Distance == 0 folds away under Bevel SVM
 *    (bypassing to Geometry::Normal or linked Normal), preserves linked Strength, and stays
 *    untouched in Stock Cycles (`bevel_enabled == false`).
 * 2. `NormalMapNode::constant_fold()` & `attributes()`: Strength <= 0 or flat tangent
 *    `(0.5, 0.5, 1.0)` with `TANGENT` + `BASE_DISPLACED` folds away and skips UV/tangent
 *    attributes under Bevel SVM; `BASE_ORIGINAL`, `OBJECT`, and `WORLD` are never folded for flat
 *    color; Stock Cycles stays untouched.
 * 3. `PrincipledBsdfNode::simplify_settings()`: disconnects `Coat Normal` when `Coat Weight <= 0`
 *    (exact) under Bevel SVM, preserving nonzero sub-cutoff `1e-6` (Sheen mix safety), linked
 *    Coat Weight, and Stock Cycles.
 * 4. `PrincipledBsdfNode::attributes()`: skips `ATTR_STD_GENERATED` when `Anisotropic == 0` under
 *    Bevel SVM, keeping it when `Anisotropic > 0`, linked, or in Stock Cycles.
 * 5. `PrincipledBsdfNode::compile(SVMCompiler &)`: lowers exact matte Principled to
 *    `CLOSURE_BSDF_DIFFUSE_ID` (without recording `CLOSURE_BSDF_PRINCIPLED_ID` or Principled
 *    lobes), refuses every non-matte lobe/parameter, and stays untouched in Stock Cycles.
 * 6. `bevel_count_surface_closures()`: tight Principled closure counts `1` (Matte), `2` (Metal),
 *    `3` (Dielectric PBR), `5` (Skin), and `12` (all lobes active). */

#include <cstdlib>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "device/device.h"

#include "kernel/svm/node_types.h"
#include "kernel/svm/types.h"
#include "kernel/types.h"

#include "scene/attribute.h"
#include "scene/bake.h"
#include "scene/camera.h"
#include "scene/film.h"
#include "scene/integrator.h"
#include "scene/pass.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/svm.h"

#include "util/color.h"
#include "util/colorspace.h"
#include "util/math.h"
#include "util/profiling.h"
#include "util/progress.h"
#include "util/stats.h"
#include "util/string.h"
#include "util/thread.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

namespace {

/* BEVEL: BV-SVM-OPT-P2 begin */
class ScopedEnvVar {
 public:
  ScopedEnvVar(const char *name, const std::string &value) : name_(name)
  {
    const char *prev = std::getenv(name);
    if (prev != nullptr) {
      had_prev_ = true;
      prev_value_ = prev;
    }
    set_env(name_.c_str(), value.c_str());
  }

  ~ScopedEnvVar()
  {
    if (had_prev_) {
      set_env(name_.c_str(), prev_value_.c_str());
    }
    else {
      unset_env(name_.c_str());
    }
  }

  ScopedEnvVar(const ScopedEnvVar &) = delete;
  ScopedEnvVar &operator=(const ScopedEnvVar &) = delete;

 private:
  static void set_env(const char *name, const char *value)
  {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
  }

  static void unset_env(const char *name)
  {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
  }

  std::string name_;
  bool had_prev_ = false;
  std::string prev_value_;
};
/* BEVEL: BV-SVM-OPT-P2 end */

template<typename T> bool graph_has_node_type(const ShaderGraph *graph)
{
  const NodeType *target_type = T::get_node_type();
  for (const ShaderNode *node : graph->nodes) {
    if (node->type == target_type) {
      return true;
    }
  }
  return false;
}

class BevelSvmOptTest : public testing::Test {
 protected:
  Stats stats;
  Profiler profiler;
  DeviceInfo device_info;
  unique_ptr<Device> device_cpu;
  SceneParams scene_params;
  unique_ptr<Scene> scene;
  Progress progress;

  void init_scene(const bool bevel_enabled)
  {
    /* Destroy existing Scene before replacing Device so ~Scene never touches a freed Device. */
    scene.reset();
    device_cpu.reset();

    ColorSpaceManager::init_fallback_config();
    scene_params = SceneParams();
    scene_params.background = true;
    scene_params.shadingsystem = SHADINGSYSTEM_SVM;
    device_cpu = Device::create(device_info, stats, profiler, true);
    scene = make_unique<Scene>(scene_params, device_cpu.get());
    scene->integrator->set_bevel_enabled(bevel_enabled);
    scene->camera->set_screen_size(32, 32);
    scene->camera->set_full_width(32);
    scene->camera->set_full_height(32);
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

  /* Replace `default_surface` graph so `device_update()` compiles ONLY our test surface shader
   * (plus default light/background/empty/gsplat which emit 0 BSDF closures). */
  void compile_single_surface_graph(unique_ptr<ShaderGraph> graph)
  {
    scene->default_surface->set_graph(std::move(graph));
    scene->default_surface->tag_update(scene.get());
    do_device_update();
  }

  /* BEVEL: BV-SVM-OPT-P2 begin */
  /* Recompile shaders via `ShaderManager` under a temporary `DeviceInfo` override (restored
   * immediately afterward) to verify backend-gated lowering rules safely on CPU. */
  void compile_single_surface_graph_with_device_info(unique_ptr<ShaderGraph> graph,
                                                     const DeviceInfo &override_info)
  {
    const DeviceInfo saved_info = device_cpu->info;
    device_cpu->info = override_info;
    scene->default_surface->set_graph(std::move(graph));
    scene->default_surface->tag_update(scene.get());
    {
      const thread_scoped_lock scene_lock(scene->mutex);
      scene->shader_manager->device_update_pre(
          device_cpu.get(), &scene->dscene, scene.get(), progress);
      scene->shader_manager->device_update_post(
          device_cpu.get(), &scene->dscene, scene.get(), progress);
    }
    device_cpu->info = saved_info;
  }
  /* BEVEL: BV-SVM-OPT-P2 end */
};

/* --- 1. BumpNode::constant_fold() ---------------------------------------------------------- */

TEST_F(BevelSvmOptTest, BumpNodeFoldingZeroStrengthAndDistance)
{
  /* Bevel ON: Strength == 0 folds BumpNode away to Geometry::Normal when Normal is unlinked. */
  init_scene(true);
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    BumpNode *bump = graph->create_node<BumpNode>();
    bump->set_strength(0.0f);
    bump->set_distance(0.25f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(noise->output("Fac"), bump->input("Height"));
    graph->connect(bump->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<BumpNode>(graph.get()));
    ASSERT_NE(bsdf->input("Normal")->link, nullptr);
    EXPECT_EQ(bsdf->input("Normal")->link->parent->special_type, SHADER_SPECIAL_TYPE_GEOMETRY);
  }

  /* Bevel ON: Distance == 0 with linked Normal bypasses directly to the linked Normal output. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    GeometryNode *geom = graph->create_node<GeometryNode>();
    BumpNode *bump = graph->create_node<BumpNode>();
    bump->set_strength(1.0f);
    bump->set_distance(0.0f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(noise->output("Fac"), bump->input("Height"));
    graph->connect(geom->output("True Normal"), bump->input("Normal"));
    graph->connect(bump->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<BumpNode>(graph.get()));
    ASSERT_NE(bsdf->input("Normal")->link, nullptr);
    EXPECT_EQ(bsdf->input("Normal")->link->parent->special_type, SHADER_SPECIAL_TYPE_GEOMETRY);
    EXPECT_EQ(bsdf->input("Normal")->link->name(), ustring("True Normal"));
  }

  /* Bevel ON: Linked Strength must NEVER be folded even if default strength == 0. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise_h = graph->create_node<NoiseTextureNode>();
    NoiseTextureNode *noise_s = graph->create_node<NoiseTextureNode>();
    BumpNode *bump = graph->create_node<BumpNode>();
    bump->set_strength(0.0f);
    bump->set_distance(0.1f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(noise_h->output("Fac"), bump->input("Height"));
    graph->connect(noise_s->output("Fac"), bump->input("Strength"));
    graph->connect(bump->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<BumpNode>(graph.get()));
  }

  /* Stock mode (`bevel_enabled == false`): Strength == 0 and Distance == 0 remain untouched. */
  init_scene(false);
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    BumpNode *bump = graph->create_node<BumpNode>();
    bump->set_strength(0.0f);
    bump->set_distance(0.0f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(noise->output("Fac"), bump->input("Height"));
    graph->connect(bump->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<BumpNode>(graph.get()));
  }
}

/* --- 2. NormalMapNode::constant_fold() & attributes() -------------------------------------- */

TEST_F(BevelSvmOptTest, NormalMapNodeFoldingAndAttributePruning)
{
  /* Bevel ON: Strength == 0 folds away AND skips UV/tangent attribute requests. */
  init_scene(true);
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    NormalMapNode *nmap = graph->create_node<NormalMapNode>();
    nmap->set_space(NODE_NORMAL_MAP_TANGENT);
    nmap->set_base(NODE_NORMAL_MAP_BASE_DISPLACED);
    nmap->set_strength(0.0f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(noise->output("Color"), nmap->input("Color"));
    graph->connect(nmap->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    Shader *shader = scene->create_node<Shader>();
    shader->set_graph(std::move(graph));
    shader->tag_update(scene.get());

    EXPECT_TRUE(shader->bevel_svm_opt_active);
    EXPECT_FALSE(shader->attributes.find(ATTR_STD_UV));
    EXPECT_FALSE(shader->attributes.find(ATTR_STD_UV_TANGENT));
    EXPECT_FALSE(shader->attributes.find(ATTR_STD_UV_TANGENT_SIGN));

    shader->graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<NormalMapNode>(shader->graph.get()));
  }

  /* Bevel ON: Flat tangent `(0.5, 0.5, 1.0)` + `TANGENT` + `BASE_DISPLACED` folds & skips attrs.
   */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NormalMapNode *nmap = graph->create_node<NormalMapNode>();
    nmap->set_space(NODE_NORMAL_MAP_TANGENT);
    nmap->set_base(NODE_NORMAL_MAP_BASE_DISPLACED);
    nmap->set_strength(1.0f);
    nmap->set_color(make_float3(0.5f, 0.5f, 1.0f));
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(nmap->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    Shader *shader = scene->create_node<Shader>();
    shader->set_graph(std::move(graph));
    shader->tag_update(scene.get());

    EXPECT_FALSE(shader->attributes.find(ATTR_STD_UV));
    EXPECT_FALSE(shader->attributes.find(ATTR_STD_UV_TANGENT));
    EXPECT_FALSE(shader->attributes.find(ATTR_STD_UV_TANGENT_SIGN));

    shader->graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<NormalMapNode>(shader->graph.get()));
  }

  /* Bevel ON: Flat `(0.5, 0.5, 1.0)` with `BASE_ORIGINAL` MUST NOT fold (undisplaced normal). */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NormalMapNode *nmap = graph->create_node<NormalMapNode>();
    nmap->set_space(NODE_NORMAL_MAP_TANGENT);
    nmap->set_base(NODE_NORMAL_MAP_BASE_ORIGINAL);
    nmap->set_strength(1.0f);
    nmap->set_color(make_float3(0.5f, 0.5f, 1.0f));
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(nmap->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    Shader *shader = scene->create_node<Shader>();
    shader->set_graph(std::move(graph));
    shader->tag_update(scene.get());

    EXPECT_TRUE(shader->attributes.find(ATTR_STD_UV));
    EXPECT_TRUE(shader->attributes.find(ATTR_STD_UV_TANGENT_UNDISPLACED));
    EXPECT_TRUE(shader->attributes.find(ATTR_STD_NORMAL_UNDISPLACED));

    shader->graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<NormalMapNode>(shader->graph.get()));
  }

  /* Bevel ON: Flat `(0.5, 0.5, 1.0)` in `OBJECT` or `WORLD` space MUST NOT fold. */
  for (const NodeNormalMapSpace space : {NODE_NORMAL_MAP_OBJECT, NODE_NORMAL_MAP_WORLD}) {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NormalMapNode *nmap = graph->create_node<NormalMapNode>();
    nmap->set_space(space);
    nmap->set_base(NODE_NORMAL_MAP_BASE_DISPLACED);
    nmap->set_strength(1.0f);
    nmap->set_color(make_float3(0.5f, 0.5f, 1.0f));
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(nmap->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<NormalMapNode>(graph.get()));
  }

  /* Bevel ON: Flat `(0.5, 0.5, 1.0)` or zero-strength NormalMap MUST NOT fold or skip tangent
   * attributes when Material Output Displacement is linked (Bump-from-Displacement overwrites
   * `sd->N`, whereas Stock `svm_node_normal_map` reads the unbumped triangle normal). */
  for (const float test_strength : {0.0f, 1.0f}) {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NormalMapNode *nmap = graph->create_node<NormalMapNode>();
    nmap->set_space(NODE_NORMAL_MAP_TANGENT);
    nmap->set_base(NODE_NORMAL_MAP_BASE_DISPLACED);
    nmap->set_strength(test_strength);
    nmap->set_color(make_float3(0.5f, 0.5f, 1.0f));
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    DisplacementNode *disp = graph->create_node<DisplacementNode>();

    graph->connect(nmap->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    graph->connect(noise->output("Fac"), disp->input("Height"));
    graph->connect(disp->output("Displacement"), graph->output()->input("Displacement"));

    Shader *shader = scene->create_node<Shader>();
    shader->set_graph(std::move(graph));
    shader->tag_update(scene.get());

    EXPECT_TRUE(shader->attributes.find(ATTR_STD_UV));
    EXPECT_TRUE(shader->attributes.find(ATTR_STD_UV_TANGENT));
    EXPECT_TRUE(shader->attributes.find(ATTR_STD_UV_TANGENT_SIGN));

    shader->graph->finalize(scene.get(), true, false);
    EXPECT_TRUE(graph_has_node_type<NormalMapNode>(shader->graph.get()));
  }

  /* Stock mode (`bevel_enabled == false`): neither folds nor skips tangent attributes. */
  init_scene(false);
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NormalMapNode *nmap = graph->create_node<NormalMapNode>();
    nmap->set_space(NODE_NORMAL_MAP_TANGENT);
    nmap->set_base(NODE_NORMAL_MAP_BASE_DISPLACED);
    nmap->set_strength(0.0f);
    nmap->set_color(make_float3(0.5f, 0.5f, 1.0f));
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(nmap->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    Shader *shader = scene->create_node<Shader>();
    shader->set_graph(std::move(graph));
    shader->tag_update(scene.get());

    EXPECT_FALSE(shader->bevel_svm_opt_active);
    EXPECT_TRUE(shader->attributes.find(ATTR_STD_UV));
    EXPECT_TRUE(shader->attributes.find(ATTR_STD_UV_TANGENT));
    EXPECT_TRUE(shader->attributes.find(ATTR_STD_UV_TANGENT_SIGN));

    shader->graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<NormalMapNode>(shader->graph.get()));
  }
}

/* --- 3. PrincipledBsdfNode Coat Normal Disconnect & ATTR_STD_GENERATED Skip ---------------- */

TEST_F(BevelSvmOptTest, PrincipledCoatNormalDisconnectAndGeneratedAttrSkip)
{
  /* Bevel ON: Coat Weight == 0 disconnects Coat Normal; Aniso == 0 skips ATTR_STD_GENERATED. */
  init_scene(true);
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    GeometryNode *geom = graph->create_node<GeometryNode>();
    PrincipledBsdfNode *p = graph->create_node<PrincipledBsdfNode>();
    p->set_coat_weight(0.0f);
    p->set_anisotropic(0.0f);

    graph->connect(geom->output("True Normal"), p->input("Coat Normal"));
    graph->connect(p->output("BSDF"), graph->output()->input("Surface"));

    Shader *shader = scene->create_node<Shader>();
    shader->set_graph(std::move(graph));
    shader->tag_update(scene.get());

    EXPECT_FALSE(shader->attributes.find(ATTR_STD_GENERATED));

    shader->graph->finalize(scene.get(), false, false);
    EXPECT_EQ(p->input("Coat Normal")->link, nullptr);
  }

  /* Bevel ON: Exact `<= 0.0f` guard keeps Coat Normal when Coat Weight == 1e-6f (Sheen safety). */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    GeometryNode *geom = graph->create_node<GeometryNode>();
    PrincipledBsdfNode *p = graph->create_node<PrincipledBsdfNode>();
    p->set_coat_weight(1e-6f);
    p->set_anisotropic(0.5f);

    graph->connect(geom->output("True Normal"), p->input("Coat Normal"));
    graph->connect(p->output("BSDF"), graph->output()->input("Surface"));

    Shader *shader = scene->create_node<Shader>();
    shader->set_graph(std::move(graph));
    shader->tag_update(scene.get());

    EXPECT_TRUE(shader->attributes.find(ATTR_STD_GENERATED));

    shader->graph->finalize(scene.get(), false, false);
    EXPECT_NE(p->input("Coat Normal")->link, nullptr);
  }

  /* Stock mode (`bevel_enabled == false`): keeps Coat Normal and requests ATTR_STD_GENERATED. */
  init_scene(false);
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    GeometryNode *geom = graph->create_node<GeometryNode>();
    PrincipledBsdfNode *p = graph->create_node<PrincipledBsdfNode>();
    p->set_coat_weight(0.0f);
    p->set_anisotropic(0.0f);

    graph->connect(geom->output("True Normal"), p->input("Coat Normal"));
    graph->connect(p->output("BSDF"), graph->output()->input("Surface"));

    Shader *shader = scene->create_node<Shader>();
    shader->set_graph(std::move(graph));
    shader->tag_update(scene.get());

    EXPECT_TRUE(shader->attributes.find(ATTR_STD_GENERATED));

    shader->graph->finalize(scene.get(), false, false);
    EXPECT_NE(p->input("Coat Normal")->link, nullptr);
  }
}

/* --- 4. Exact Matte Lowering in PrincipledBsdfNode::compile(SVMCompiler &) ----------------- */

TEST_F(BevelSvmOptTest, PrincipledExactMatteLoweringAndRefusalCases)
{
  const uint64_t diffuse_bit = 1ULL << uint64_t(CLOSURE_BSDF_DIFFUSE_ID);
  const uint64_t principled_bit = 1ULL << uint64_t(CLOSURE_BSDF_PRINCIPLED_ID);
  const uint64_t simple_bit = 1ULL << uint64_t(CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID);

  auto make_matte_graph = [](const bool via_ior_one, const bool link_base_color) {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    PrincipledBsdfNode *p = graph->create_node<PrincipledBsdfNode>();
    p->set_base_color(make_float3(0.6f, 0.4f, 0.2f));
    p->set_alpha(1.0f);
    p->set_sheen_weight(0.0f);
    p->set_coat_weight(0.0f);
    p->set_emission_strength(0.0f);
    p->set_metallic(0.0f);
    p->set_transmission_weight(0.0f);
    p->set_subsurface_weight(0.0f);
    p->set_thin_film_thickness(0.0f);
    p->set_diffuse_roughness(0.0f);
    if (via_ior_one) {
      p->set_ior(1.0f);
      p->set_specular_ior_level(0.5f);
    }
    else {
      p->set_ior(1.5f);
      p->set_specular_ior_level(0.0f);
    }
    if (link_base_color) {
      NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
      graph->connect(noise->output("Color"), p->input("Base Color"));
    }
    graph->connect(p->output("BSDF"), graph->output()->input("Surface"));
    return graph;
  };

  /* Bevel ON: Specular IOR Level == 0 (unlinked Base Color) lowers to DIFFUSE, 0 Principled bits.
   */
  init_scene(true);
  compile_single_surface_graph(make_matte_graph(false, false));
  EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & diffuse_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & principled_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & simple_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_principled_lobe_mask(), 0U);

  /* Bevel ON: Specular IOR Level == 0 (linked Base Color) also lowers cleanly to DIFFUSE. */
  compile_single_surface_graph(make_matte_graph(false, true));
  EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & diffuse_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & principled_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & simple_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_principled_lobe_mask(), 0U);

  /* Bevel ON: IOR == 1.0 with unlinked Specular IOR Level also lowers cleanly to DIFFUSE. */
  compile_single_surface_graph(make_matte_graph(true, false));
  EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & diffuse_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & principled_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & simple_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_principled_lobe_mask(), 0U);

  /* Refusal cases: every non-matte lobe MUST refuse DIFFUSE; dielectric specular & partial
   * metallic lower to CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID while complex lobes keep full
   * CLOSURE_BSDF_PRINCIPLED_ID. */
  struct MatteRefusalCase {
    const char *name;
    ClosureType expected_closure;
    std::function<void(ShaderGraph *, PrincipledBsdfNode *)> mutate;
  };
  const std::vector<MatteRefusalCase> refusal_cases = {
      {"alpha",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_alpha(0.75f); }},
      {"sheen",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_sheen_weight(0.25f); }},
      {"coat",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_coat_weight(0.25f); }},
      {"emission",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) {
         p->set_emission_color(make_float3(1.0f, 1.0f, 1.0f));
         p->set_emission_strength(1.0f);
       }},
      {"metallic",
       CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_metallic(0.25f); }},
      {"transmission",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_transmission_weight(0.25f); }},
      {"subsurface",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_subsurface_weight(0.25f); }},
      {"specular",
       CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_specular_ior_level(0.5f); }},
      {"thin_film",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_thin_film_thickness(200.0f); }},
      {"diffuse_roughness",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_diffuse_roughness(0.3f); }},
      {"linked_specular_ior_level",
       CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID,
       [](ShaderGraph *g, PrincipledBsdfNode *p) {
         p->set_ior(1.0f);
         NoiseTextureNode *n = g->create_node<NoiseTextureNode>();
         g->connect(n->output("Fac"), p->input("Specular IOR Level"));
       }},
  };

  for (const MatteRefusalCase &entry : refusal_cases) {
    SCOPED_TRACE(entry.name);
    unique_ptr<ShaderGraph> graph = make_matte_graph(false, false);
    PrincipledBsdfNode *p = static_cast<PrincipledBsdfNode *>(
        graph->output()->input("Surface")->link->parent);
    entry.mutate(graph.get(), p);
    compile_single_surface_graph(std::move(graph));
    const uint64_t mask = scene->shader_manager->bevel_get_used_closure_mask();
    EXPECT_EQ(mask & diffuse_bit, 0ULL);
    EXPECT_NE(mask & (1ULL << uint64_t(entry.expected_closure)), 0ULL);
    if (entry.expected_closure == CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID) {
      EXPECT_EQ(mask & principled_bit, 0ULL);
    }
    else {
      EXPECT_EQ(mask & simple_bit, 0ULL);
    }
  }

  /* Stock mode (`bevel_enabled == false`): matte Principled MUST NOT lower to DIFFUSE. */
  init_scene(false);
  compile_single_surface_graph(make_matte_graph(false, false));
  EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & principled_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & diffuse_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & simple_bit, 0ULL);
}

/* --- 5. Tight Active-Lobe Closure Count in bevel_count_surface_closures() ------------------ */

TEST_F(BevelSvmOptTest, TightPrincipledSurfaceClosureCounts)
{
  init_scene(true);

  auto count_for = [&](const std::function<void(PrincipledBsdfNode *)> &configure) -> int {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    PrincipledBsdfNode *p = graph->create_node<PrincipledBsdfNode>();
    configure(p);
    graph->connect(p->output("BSDF"), graph->output()->input("Surface"));
    compile_single_surface_graph(std::move(graph));
    return scene->shader_manager->bevel_get_max_surface_closures();
  };

  /* Matte (Specular IOR Level == 0, Thin Film == 0): Diffuse (1) -> 1. */
  EXPECT_EQ(count_for([](PrincipledBsdfNode *p) {
              p->set_specular_ior_level(0.0f);
              p->set_thin_film_thickness(0.0f);
            }),
            1);

  /* Pure Metal (Metallic == 1.0): Metallic (2), downstream Tx/Spec/SSS/Diffuse skipped -> 2. */
  EXPECT_EQ(count_for([](PrincipledBsdfNode *p) { p->set_metallic(1.0f); }), 2);

  /* Default Dielectric PBR: Specular (2) + Diffuse (1) -> 3. */
  EXPECT_EQ(count_for([](PrincipledBsdfNode *) {}), 3);

  /* Skin (Subsurface Weight == 0.5): Specular (2) + SSS (2) + Diffuse (1) -> 5. */
  EXPECT_EQ(count_for([](PrincipledBsdfNode *p) { p->set_subsurface_weight(0.5f); }), 5);

  /* Worst-case all lobes active: Alpha(1) + Sheen(1) + Coat(1) + Metal(2) + Tx(2) + Spec(2) +
   * SSS(2) + Diffuse(1) -> 12. */
  EXPECT_EQ(count_for([](PrincipledBsdfNode *p) {
              p->set_alpha(0.5f);
              p->set_sheen_weight(0.5f);
              p->set_coat_weight(0.5f);
              p->set_metallic(0.5f);
              p->set_transmission_weight(0.5f);
              p->set_specular_ior_level(0.5f);
              p->set_subsurface_weight(0.5f);
            }),
            12);
}

/* --- 6. Pure-Metal F82 Conductor Lowering (BV-SVM-OPT-P2) ---------------------------------- */

TEST_F(BevelSvmOptTest, PrincipledPureMetalF82LoweringAndRefusalCases)
{
  const uint64_t f82_bit = 1ULL << uint64_t(CLOSURE_BSDF_F82_CONDUCTOR);
  const uint64_t principled_bit = 1ULL << uint64_t(CLOSURE_BSDF_PRINCIPLED_ID);
  const uint64_t simple_bit = 1ULL << uint64_t(CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID);

  auto make_pure_metal_graph = [](const ClosureType dist, const bool link_inputs) {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    PrincipledBsdfNode *p = graph->create_node<PrincipledBsdfNode>();
    p->set_distribution(dist);
    p->set_base_color(make_float3(0.95f, 0.78f, 0.35f));
    p->set_specular_tint(make_float3(1.0f, 0.92f, 0.8f));
    p->set_roughness(0.2f);
    p->set_metallic(1.0f);
    if (link_inputs) {
      NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
      GeometryNode *geom = graph->create_node<GeometryNode>();
      graph->connect(noise->output("Color"), p->input("Base Color"));
      graph->connect(noise->output("Color"), p->input("Specular Tint"));
      graph->connect(noise->output("Fac"), p->input("Roughness"));
      graph->connect(geom->output("True Normal"), p->input("Normal"));
    }
    graph->connect(p->output("BSDF"), graph->output()->input("Surface"));
    return graph;
  };

  init_scene(true);

  /* Multi-GGX pure metal (unlinked and linked inputs) lowers to CLOSURE_BSDF_F82_CONDUCTOR
   * without recording CLOSURE_BSDF_PRINCIPLED_ID or any Principled lobes. */
  for (const bool link_inputs : {false, true}) {
    for (const ClosureType dist :
         {CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID, CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID})
    {
      compile_single_surface_graph(make_pure_metal_graph(dist, link_inputs));
      const uint64_t mask = scene->shader_manager->bevel_get_used_closure_mask();
      EXPECT_NE(mask & f82_bit, 0ULL);
      EXPECT_EQ(mask & principled_bit, 0ULL);
      EXPECT_EQ(mask & simple_bit, 0ULL);
      EXPECT_EQ(scene->shader_manager->bevel_get_used_principled_lobe_mask(), 0U);
    }
  }

  /* Pure metal ignores dead downstream lobes (transmission / SSS / diffuse roughness / thin wall)
   * because weight *= (1 - metallic) == 0. */
  {
    unique_ptr<ShaderGraph> graph = make_pure_metal_graph(
        CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID, false);
    PrincipledBsdfNode *p = static_cast<PrincipledBsdfNode *>(
        graph->output()->input("Surface")->link->parent);
    p->set_transmission_weight(0.5f);
    p->set_subsurface_weight(0.5f);
    p->set_diffuse_roughness(0.5f);
    p->set_thin_wall(1);
    compile_single_surface_graph(std::move(graph));
    const uint64_t mask = scene->shader_manager->bevel_get_used_closure_mask();
    EXPECT_NE(mask & f82_bit, 0ULL);
    EXPECT_EQ(mask & principled_bit, 0ULL);
    EXPECT_EQ(mask & simple_bit, 0ULL);
  }

  /* Pure-metal refusal cases: top layers / aniso / thin-film keep full PRINCIPLED; partial or
   * linked metallic drops to PRINCIPLED_SIMPLE instead of F82_CONDUCTOR. */
  struct MetalRefusalCase {
    const char *name;
    ClosureType expected_closure;
    std::function<void(ShaderGraph *, PrincipledBsdfNode *)> mutate;
  };
  const std::vector<MetalRefusalCase> refusal_cases = {
      {"alpha",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_alpha(0.5f); }},
      {"sheen",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_sheen_weight(0.25f); }},
      {"coat",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_coat_weight(0.25f); }},
      {"emission",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) {
         p->set_emission_color(make_float3(1.0f, 1.0f, 1.0f));
         p->set_emission_strength(1.0f);
       }},
      {"anisotropic",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_anisotropic(0.5f); }},
      {"thin_film",
       CLOSURE_BSDF_PRINCIPLED_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_thin_film_thickness(300.0f); }},
      {"partial_metallic",
       CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID,
       [](ShaderGraph *, PrincipledBsdfNode *p) { p->set_metallic(0.8f); }},
      {"linked_metallic",
       CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID,
       [](ShaderGraph *g, PrincipledBsdfNode *p) {
         NoiseTextureNode *n = g->create_node<NoiseTextureNode>();
         g->connect(n->output("Fac"), p->input("Metallic"));
       }},
  };

  for (const MetalRefusalCase &entry : refusal_cases) {
    SCOPED_TRACE(entry.name);
    unique_ptr<ShaderGraph> graph = make_pure_metal_graph(
        CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID, false);
    PrincipledBsdfNode *p = static_cast<PrincipledBsdfNode *>(
        graph->output()->input("Surface")->link->parent);
    entry.mutate(graph.get(), p);
    compile_single_surface_graph(std::move(graph));
    const uint64_t mask = scene->shader_manager->bevel_get_used_closure_mask();
    EXPECT_EQ(mask & f82_bit, 0ULL);
    EXPECT_NE(mask & (1ULL << uint64_t(entry.expected_closure)), 0ULL);
  }

  /* Stock mode (`bevel_enabled == false`): pure metal MUST NOT lower to F82_CONDUCTOR. */
  init_scene(false);
  compile_single_surface_graph(
      make_pure_metal_graph(CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID, false));
  EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & principled_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & f82_bit, 0ULL);
}

/* --- 7. Compact 48 B CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID Lowering (BV-SVM-OPT-P2) ------------ */

TEST_F(BevelSvmOptTest, PrincipledSimpleLoweringRefusalAndDeviceGating)
{
  static_assert(sizeof(SVMNodePrincipledSimpleBsdfData) == 48);

  const uint64_t simple_bit = 1ULL << uint64_t(CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID);
  const uint64_t principled_bit = 1ULL << uint64_t(CLOSURE_BSDF_PRINCIPLED_ID);

  auto make_dielectric_pbr_graph = []() {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    PrincipledBsdfNode *p = graph->create_node<PrincipledBsdfNode>();
    p->set_base_color(make_float3(0.4f, 0.5f, 0.6f));
    p->set_roughness(0.35f);
    p->set_ior(1.5f);
    p->set_specular_ior_level(0.5f);
    graph->connect(p->output("BSDF"), graph->output()->input("Surface"));
    return graph;
  };

  init_scene(true);

  /* 1. Default Dielectric PBR lowers to CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID with 0 lobes. */
  compile_single_surface_graph(make_dielectric_pbr_graph());
  EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & simple_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & principled_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_principled_lobe_mask(), 0U);

  /* 2. Partial metallic (0.5) lowers to CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID with METALLIC lobe. */
  {
    unique_ptr<ShaderGraph> graph = make_dielectric_pbr_graph();
    PrincipledBsdfNode *p = static_cast<PrincipledBsdfNode *>(
        graph->output()->input("Surface")->link->parent);
    p->set_metallic(0.5f);
    compile_single_surface_graph(std::move(graph));
    EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & simple_bit, 0ULL);
    EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & principled_bit, 0ULL);
    EXPECT_EQ(scene->shader_manager->bevel_get_used_principled_lobe_mask(),
              BEVEL_PRINCIPLED_LOBE_METALLIC);
  }

  /* 3. Textured (linked) metallic lowers to CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID with METALLIC lobe.
   */
  {
    unique_ptr<ShaderGraph> graph = make_dielectric_pbr_graph();
    PrincipledBsdfNode *p = static_cast<PrincipledBsdfNode *>(
        graph->output()->input("Surface")->link->parent);
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    graph->connect(noise->output("Fac"), p->input("Metallic"));
    compile_single_surface_graph(std::move(graph));
    EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & simple_bit, 0ULL);
    EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & principled_bit, 0ULL);
    EXPECT_EQ(scene->shader_manager->bevel_get_used_principled_lobe_mask(),
              BEVEL_PRINCIPLED_LOBE_METALLIC);
  }

  /* 4. Refusal cases: every excluded lobe/flag MUST emit full CLOSURE_BSDF_PRINCIPLED_ID. */
  const std::vector<std::pair<const char *, std::function<void(PrincipledBsdfNode *)>>>
      refusal_cases = {
          {"alpha", [](PrincipledBsdfNode *p) { p->set_alpha(0.8f); }},
          {"sheen", [](PrincipledBsdfNode *p) { p->set_sheen_weight(0.2f); }},
          {"coat", [](PrincipledBsdfNode *p) { p->set_coat_weight(0.2f); }},
          {"emission",
           [](PrincipledBsdfNode *p) {
             p->set_emission_color(make_float3(1.0f, 0.5f, 0.25f));
             p->set_emission_strength(2.0f);
           }},
          {"transmission", [](PrincipledBsdfNode *p) { p->set_transmission_weight(0.2f); }},
          {"subsurface", [](PrincipledBsdfNode *p) { p->set_subsurface_weight(0.2f); }},
          {"anisotropic", [](PrincipledBsdfNode *p) { p->set_anisotropic(0.5f); }},
          {"thin_film", [](PrincipledBsdfNode *p) { p->set_thin_film_thickness(250.0f); }},
          {"thin_wall", [](PrincipledBsdfNode *p) { p->set_thin_wall(1); }},
          {"oren_nayar", [](PrincipledBsdfNode *p) { p->set_diffuse_roughness(0.4f); }},
      };

  for (const auto &entry : refusal_cases) {
    SCOPED_TRACE(entry.first);
    unique_ptr<ShaderGraph> graph = make_dielectric_pbr_graph();
    PrincipledBsdfNode *p = static_cast<PrincipledBsdfNode *>(
        graph->output()->input("Surface")->link->parent);
    entry.second(p);
    compile_single_surface_graph(std::move(graph));
    const uint64_t mask = scene->shader_manager->bevel_get_used_closure_mask();
    EXPECT_NE(mask & principled_bit, 0ULL);
    EXPECT_EQ(mask & simple_bit, 0ULL);
  }

  /* 5. Env kill-switch `BEVEL_DISABLE_PRINCIPLED_SIMPLE=1` forces full PRINCIPLED. */
  {
    ScopedEnvVar disable_simple("BEVEL_DISABLE_PRINCIPLED_SIMPLE", "1");
    compile_single_surface_graph(make_dielectric_pbr_graph());
    const uint64_t mask = scene->shader_manager->bevel_get_used_closure_mask();
    EXPECT_NE(mask & principled_bit, 0ULL);
    EXPECT_EQ(mask & simple_bit, 0ULL);
  }

  /* 6. Device gating: accepted on CPU/CUDA/OptiX and MULTI of those; refused on HIP/Metal/oneAPI
   *    and any MULTI containing an unsupported backend. */
  for (const DeviceType supported_type : {DEVICE_CPU, DEVICE_CUDA, DEVICE_OPTIX}) {
    DeviceInfo info;
    info.type = supported_type;
    compile_single_surface_graph_with_device_info(make_dielectric_pbr_graph(), info);
    const uint64_t mask = scene->shader_manager->bevel_get_used_closure_mask();
    EXPECT_NE(mask & simple_bit, 0ULL);
    EXPECT_EQ(mask & principled_bit, 0ULL);
  }
  {
    DeviceInfo multi_ok;
    multi_ok.type = DEVICE_MULTI;
    DeviceInfo sub_cpu;
    sub_cpu.type = DEVICE_CPU;
    DeviceInfo sub_cuda;
    sub_cuda.type = DEVICE_CUDA;
    DeviceInfo sub_optix;
    sub_optix.type = DEVICE_OPTIX;
    multi_ok.multi_devices = {sub_cpu, sub_cuda, sub_optix};
    compile_single_surface_graph_with_device_info(make_dielectric_pbr_graph(), multi_ok);
    const uint64_t mask = scene->shader_manager->bevel_get_used_closure_mask();
    EXPECT_NE(mask & simple_bit, 0ULL);
    EXPECT_EQ(mask & principled_bit, 0ULL);
  }
  for (const DeviceType unsupported_type : {DEVICE_HIP, DEVICE_HIPRT, DEVICE_METAL, DEVICE_ONEAPI})
  {
    DeviceInfo info;
    info.type = unsupported_type;
    compile_single_surface_graph_with_device_info(make_dielectric_pbr_graph(), info);
    const uint64_t mask = scene->shader_manager->bevel_get_used_closure_mask();
    EXPECT_NE(mask & principled_bit, 0ULL);
    EXPECT_EQ(mask & simple_bit, 0ULL);
  }
  {
    DeviceInfo multi_mixed;
    multi_mixed.type = DEVICE_MULTI;
    DeviceInfo sub_cpu;
    sub_cpu.type = DEVICE_CPU;
    DeviceInfo sub_hip;
    sub_hip.type = DEVICE_HIP;
    multi_mixed.multi_devices = {sub_cpu, sub_hip};
    compile_single_surface_graph_with_device_info(make_dielectric_pbr_graph(), multi_mixed);
    const uint64_t mask = scene->shader_manager->bevel_get_used_closure_mask();
    EXPECT_NE(mask & principled_bit, 0ULL);
    EXPECT_EQ(mask & simple_bit, 0ULL);
  }

  /* 7. Stock mode (`bevel_enabled == false`): never emits CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID. */
  init_scene(false);
  compile_single_surface_graph(make_dielectric_pbr_graph());
  EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & principled_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & simple_bit, 0ULL);
}

/* --- 8. Constant Folds: HSV, MapRange, VectorMapRange, RGBRamp (BV-SVM-OPT-P2) ------------- */

TEST_F(BevelSvmOptTest, HsvConstantFoldAndStockGuard)
{
  init_scene(true);

  /* 1. Fac <= 0 bypasses linked Color. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    HSVNode *hsv = graph->create_node<HSVNode>();
    hsv->set_fac(0.0f);
    hsv->set_hue(0.25f);
    hsv->set_saturation(2.0f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(noise->output("Color"), hsv->input("Color"));
    graph->connect(hsv->output("Color"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<HSVNode>(graph.get()));
    ASSERT_NE(bsdf->input("Color")->link, nullptr);
    EXPECT_EQ(bsdf->input("Color")->link->parent, noise);
  }

  /* 2. Identity Hue == 0.5, Sat == 1.0, Val == 1.0 bypasses linked Color. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    HSVNode *hsv = graph->create_node<HSVNode>();
    hsv->set_fac(1.0f);
    hsv->set_hue(0.5f);
    hsv->set_saturation(1.0f);
    hsv->set_value(1.0f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(noise->output("Color"), hsv->input("Color"));
    graph->connect(hsv->output("Color"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<HSVNode>(graph.get()));
    ASSERT_NE(bsdf->input("Color")->link, nullptr);
    EXPECT_EQ(bsdf->input("Color")->link->parent, noise);
  }

  /* 3. All inputs constant -> exact fold matching `kernel/svm/hsv.h`. */
  {
    const float3 in_col = make_float3(0.8f, 0.3f, 0.2f);
    const float hue = 0.75f;
    const float sat = 1.2f;
    const float val = 0.6f;
    const float fac = 0.8f;

    float3 expected = rgb_to_hsv(in_col);
    expected.x = fractf(expected.x + hue + 0.5f);
    expected.y = saturatef(expected.y * sat);
    expected.z *= val;
    expected = hsv_to_rgb(expected);
    expected = max(fac * expected + (1.0f - fac) * in_col, zero_float3());

    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    HSVNode *hsv = graph->create_node<HSVNode>();
    hsv->set_color(in_col);
    hsv->set_hue(hue);
    hsv->set_saturation(sat);
    hsv->set_value(val);
    hsv->set_fac(fac);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(hsv->output("Color"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<HSVNode>(graph.get()));
    EXPECT_EQ(bsdf->input("Color")->link, nullptr);
    EXPECT_NEAR(bsdf->get_color().x, expected.x, 1e-6f);
    EXPECT_NEAR(bsdf->get_color().y, expected.y, 1e-6f);
    EXPECT_NEAR(bsdf->get_color().z, expected.z, 1e-6f);
  }

  /* 4. Stock mode (`bevel_enabled == false`): HSVNode stays untouched. */
  init_scene(false);
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    HSVNode *hsv = graph->create_node<HSVNode>();
    hsv->set_color(make_float3(0.5f, 0.4f, 0.3f));
    hsv->set_fac(0.0f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(hsv->output("Color"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<HSVNode>(graph.get()));
  }
}

TEST_F(BevelSvmOptTest, MapRangeAndVectorMapRangeConstantFolds)
{
  init_scene(true);

  /* 1. MapRange: all-constant linear, stepped, smoothstep, smootherstep, and degenerate -> 0.0f.
   */
  struct ScalarCase {
    NodeMapRangeType type;
    float value, from_min, from_max, to_min, to_max, steps;
    bool clamp;
    float expected;
  };
  const std::vector<ScalarCase> scalar_cases = {
      {NODE_MAP_RANGE_LINEAR, 0.5f, 0.0f, 1.0f, 2.0f, 4.0f, 4.0f, false, 3.0f},
      {NODE_MAP_RANGE_LINEAR, 2.0f, 0.0f, 1.0f, 0.0f, 0.5f, 4.0f, true, 0.5f},
      {NODE_MAP_RANGE_STEPPED, 0.45f, 0.0f, 1.0f, 0.0f, 1.0f, 4.0f, false, 0.5f},
      {NODE_MAP_RANGE_SMOOTHSTEP, 0.5f, 0.0f, 1.0f, 1.0f, 3.0f, 4.0f, false, 2.0f},
      {NODE_MAP_RANGE_SMOOTHERSTEP, 0.5f, 1.0f, 0.0f, 0.0f, 2.0f, 4.0f, false, 1.0f},
      {NODE_MAP_RANGE_LINEAR, 0.5f, 2.0f, 2.0f, 5.0f, 10.0f, 4.0f, false, 0.0f},
  };

  for (const ScalarCase &c : scalar_cases) {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    MapRangeNode *mr = graph->create_node<MapRangeNode>();
    mr->set_range_type(c.type);
    mr->set_value(c.value);
    mr->set_from_min(c.from_min);
    mr->set_from_max(c.from_max);
    mr->set_to_min(c.to_min);
    mr->set_to_max(c.to_max);
    mr->set_steps(c.steps);
    mr->set_clamp(c.clamp);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(mr->output("Result"), bsdf->input("Roughness"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<MapRangeNode>(graph.get()));
    EXPECT_EQ(bsdf->input("Roughness")->link, nullptr);
    EXPECT_NEAR(bsdf->get_roughness(), c.expected, 1e-5f);
  }

  /* 2. MapRange: degenerate `from_min == from_max` with linked Value folds to 0.0f. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    MapRangeNode *mr = graph->create_node<MapRangeNode>();
    mr->set_from_min(1.0f);
    mr->set_from_max(1.0f);
    mr->set_to_min(0.5f);
    mr->set_to_max(1.0f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(noise->output("Fac"), mr->input("Value"));
    graph->connect(mr->output("Result"), bsdf->input("Roughness"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<MapRangeNode>(graph.get()));
    EXPECT_EQ(bsdf->input("Roughness")->link, nullptr);
    EXPECT_FLOAT_EQ(bsdf->get_roughness(), 0.0f);
  }

  /* 3. MapRange: identity linear without clamp bypasses linked Value; with clamp stays. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    MapRangeNode *mr = graph->create_node<MapRangeNode>();
    mr->set_range_type(NODE_MAP_RANGE_LINEAR);
    mr->set_from_min(0.0f);
    mr->set_from_max(1.0f);
    mr->set_to_min(0.0f);
    mr->set_to_max(1.0f);
    mr->set_clamp(false);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(noise->output("Fac"), mr->input("Value"));
    graph->connect(mr->output("Result"), bsdf->input("Roughness"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<MapRangeNode>(graph.get()));
    ASSERT_NE(bsdf->input("Roughness")->link, nullptr);
    EXPECT_EQ(bsdf->input("Roughness")->link->parent, noise);
  }
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    MapRangeNode *mr = graph->create_node<MapRangeNode>();
    mr->set_range_type(NODE_MAP_RANGE_LINEAR);
    mr->set_from_min(0.0f);
    mr->set_from_max(1.0f);
    mr->set_to_min(0.0f);
    mr->set_to_max(1.0f);
    mr->set_clamp(true);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(noise->output("Fac"), mr->input("Value"));
    graph->connect(mr->output("Result"), bsdf->input("Roughness"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<MapRangeNode>(graph.get()));
  }

  /* 4. VectorMapRange: all-constant linear (including clamp and degenerate x -> to_min.x) and
   *    identity bypass. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    VectorMapRangeNode *vmr = graph->create_node<VectorMapRangeNode>();
    vmr->set_range_type(NODE_MAP_RANGE_LINEAR);
    vmr->set_use_clamp(true);
    vmr->set_vector(make_float3(0.5f, 2.0f, -1.0f));
    vmr->set_from_min(make_float3(1.0f, 0.0f, 0.0f));
    vmr->set_from_max(make_float3(1.0f, 1.0f, 1.0f));
    vmr->set_to_min(make_float3(0.25f, 0.0f, 0.8f));
    vmr->set_to_max(make_float3(0.75f, 0.5f, 0.2f));
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(vmr->output("Vector"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<VectorMapRangeNode>(graph.get()));
    EXPECT_EQ(bsdf->input("Color")->link, nullptr);
    /* x: degenerate from_min==from_max -> factor=0 -> to_min.x=0.25.
     * y: factor=2 -> result=1.0 -> clamped to [0.0, 0.5] = 0.5.
     * z: factor=-1 -> result=1.4 -> clamped to [0.2, 0.8] = 0.8. */
    EXPECT_NEAR(bsdf->get_color().x, 0.25f, 1e-6f);
    EXPECT_NEAR(bsdf->get_color().y, 0.5f, 1e-6f);
    EXPECT_NEAR(bsdf->get_color().z, 0.8f, 1e-6f);
  }
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    VectorMapRangeNode *vmr = graph->create_node<VectorMapRangeNode>();
    vmr->set_range_type(NODE_MAP_RANGE_LINEAR);
    vmr->set_use_clamp(false);
    vmr->set_from_min(make_float3(0.0f, -1.0f, 2.0f));
    vmr->set_from_max(make_float3(1.0f, 1.0f, 4.0f));
    vmr->set_to_min(make_float3(0.0f, -1.0f, 2.0f));
    vmr->set_to_max(make_float3(1.0f, 1.0f, 4.0f));
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(noise->output("Color"), vmr->input("Vector"));
    graph->connect(vmr->output("Vector"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<VectorMapRangeNode>(graph.get()));
    ASSERT_NE(bsdf->input("Color")->link, nullptr);
    EXPECT_EQ(bsdf->input("Color")->link->parent, noise);
  }
  /* VectorMapRange: degenerate component refuses identity bypass. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    VectorMapRangeNode *vmr = graph->create_node<VectorMapRangeNode>();
    vmr->set_range_type(NODE_MAP_RANGE_LINEAR);
    vmr->set_use_clamp(false);
    vmr->set_from_min(make_float3(0.0f, 1.0f, 0.0f));
    vmr->set_from_max(make_float3(1.0f, 1.0f, 1.0f));
    vmr->set_to_min(make_float3(0.0f, 1.0f, 0.0f));
    vmr->set_to_max(make_float3(1.0f, 1.0f, 1.0f));
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(noise->output("Color"), vmr->input("Vector"));
    graph->connect(vmr->output("Vector"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<VectorMapRangeNode>(graph.get()));
  }

  /* 5. Stock mode (`bevel_enabled == false`): neither MapRange nor VectorMapRange folds. */
  init_scene(false);
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    MapRangeNode *mr = graph->create_node<MapRangeNode>();
    VectorMapRangeNode *vmr = graph->create_node<VectorMapRangeNode>();
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(mr->output("Result"), bsdf->input("Roughness"));
    graph->connect(vmr->output("Vector"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<MapRangeNode>(graph.get()));
    EXPECT_TRUE(graph_has_node_type<VectorMapRangeNode>(graph.get()));
  }
}

TEST_F(BevelSvmOptTest, RgbRampConstantTableFoldWithLinkedFac)
{
  init_scene(true);

  /* 1. Linked Fac with uniform ramp & ramp_alpha folds both Color and Alpha away. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    RGBRampNode *ramp = graph->create_node<RGBRampNode>();
    array<packed_float3> colors;
    colors.push_back_slow(make_float3(0.2f, 0.4f, 0.6f));
    colors.push_back_slow(make_float3(0.2f, 0.4f, 0.6f));
    colors.push_back_slow(make_float3(0.2f, 0.4f, 0.6f));
    array<float> alphas;
    alphas.push_back_slow(0.75f);
    alphas.push_back_slow(0.75f);
    alphas.push_back_slow(0.75f);
    ramp->set_ramp(colors);
    ramp->set_ramp_alpha(alphas);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(noise->output("Fac"), ramp->input("Fac"));
    graph->connect(ramp->output("Color"), bsdf->input("Color"));
    graph->connect(ramp->output("Alpha"), bsdf->input("Roughness"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<RGBRampNode>(graph.get()));
    EXPECT_EQ(bsdf->input("Color")->link, nullptr);
    EXPECT_EQ(bsdf->input("Roughness")->link, nullptr);
    EXPECT_NEAR(bsdf->get_color().x, 0.2f, 1e-6f);
    EXPECT_NEAR(bsdf->get_color().y, 0.4f, 1e-6f);
    EXPECT_NEAR(bsdf->get_color().z, 0.6f, 1e-6f);
    EXPECT_NEAR(bsdf->get_roughness(), 0.75f, 1e-6f);
  }

  /* 2. Linked Fac with varying Color but uniform Alpha: Alpha folds to constant, Color stays. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    RGBRampNode *ramp = graph->create_node<RGBRampNode>();
    array<packed_float3> colors;
    colors.push_back_slow(make_float3(0.1f, 0.1f, 0.1f));
    colors.push_back_slow(make_float3(0.9f, 0.9f, 0.9f));
    array<float> alphas;
    alphas.push_back_slow(1.0f);
    alphas.push_back_slow(1.0f);
    ramp->set_ramp(colors);
    ramp->set_ramp_alpha(alphas);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(noise->output("Fac"), ramp->input("Fac"));
    graph->connect(ramp->output("Color"), bsdf->input("Color"));
    graph->connect(ramp->output("Alpha"), bsdf->input("Roughness"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<RGBRampNode>(graph.get()));
    EXPECT_NE(bsdf->input("Color")->link, nullptr);
    EXPECT_EQ(bsdf->input("Roughness")->link, nullptr);
    EXPECT_FLOAT_EQ(bsdf->get_roughness(), 1.0f);
  }

  /* 3. Stock mode (`bevel_enabled == false`): linked Fac uniform ramp stays untouched. */
  init_scene(false);
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    RGBRampNode *ramp = graph->create_node<RGBRampNode>();
    array<packed_float3> colors;
    colors.push_back_slow(make_float3(0.5f, 0.5f, 0.5f));
    colors.push_back_slow(make_float3(0.5f, 0.5f, 0.5f));
    array<float> alphas;
    alphas.push_back_slow(1.0f);
    alphas.push_back_slow(1.0f);
    ramp->set_ramp(colors);
    ramp->set_ramp_alpha(alphas);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(noise->output("Fac"), ramp->input("Fac"));
    graph->connect(ramp->output("Color"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<RGBRampNode>(graph.get()));
  }
}

/* --- 9. BV-INDIRECT-DETAIL-BYPASS: Indirect Detail Bypass (Path A / B / C, AOV, Gating) ---- */

struct SvmInstInfo {
  int offset;
  ShaderNodeType type;
  int size;
};

int svm_inst_size_for_test(const int *svm, const int offset)
{
  const ShaderNodeType type = ShaderNodeType(svm[offset]);
  switch (type) {
    case NODE_END:
    case NODE_AOV_START:
      return 1;
    case NODE_NONE:
      return 1 + int(sizeof(SVMNodeBevelIndirectDetailSkip) / sizeof(int));
    case NODE_SHADER_JUMP:
      return 1 + int(sizeof(SVMNodeShaderJump) / sizeof(int));
    case NODE_ENTER_BUMP_EVAL:
      return 1 + int(sizeof(SVMNodeEnterBumpEval) / sizeof(int));
    case NODE_LEAVE_BUMP_EVAL:
      return 1 + int(sizeof(SVMNodeLeaveBumpEval) / sizeof(int));
    case NODE_SET_BUMP:
      return 1 + int(sizeof(SVMNodeSetBump) / sizeof(int));
    case NODE_CLOSURE_SET_NORMAL:
      return 1 + int(sizeof(SVMNodeClosureSetNormal) / sizeof(int));
    case NODE_NORMAL_MAP:
      return 1 + int(sizeof(SVMNodeNormalMap) / sizeof(int));
    case NODE_TEX_NOISE:
      return 1 + int(sizeof(SVMNodeTexNoise) / sizeof(int));
    case NODE_TEX_COORD:
    case NODE_TEX_COORD_DERIVATIVE: {
      const auto *n = reinterpret_cast<const SVMNodeTexCoord *>(&svm[offset + 1]);
      int sz = 1 + int(sizeof(SVMNodeTexCoord) / sizeof(int));
      if (n->texco_type == NODE_TEXCO_OBJECT_WITH_TRANSFORM) {
        sz += int(sizeof(PackedTransform) / sizeof(int));
      }
      return sz;
    }
    case NODE_GEOMETRY:
    case NODE_GEOMETRY_DERIVATIVE:
      return 1 + int(sizeof(SVMNodeGeometry) / sizeof(int));
    case NODE_ATTR:
    case NODE_ATTR_DERIVATIVE:
      return 1 + int(sizeof(SVMNodeAttr) / sizeof(int));
    case NODE_VALUE_F:
    case NODE_VALUE_F_DERIVATIVE:
      return 1 + int(sizeof(SVMNodeValueF) / sizeof(int));
    case NODE_VALUE_V:
    case NODE_VALUE_V_DERIVATIVE:
      return 1 + int(sizeof(SVMNodeValueV) / sizeof(int));
    case NODE_CONVERT:
    case NODE_CONVERT_DERIVATIVE:
      return 1 + int(sizeof(SVMNodeConvert) / sizeof(int));
    case NODE_VECTOR_MATH:
    case NODE_VECTOR_MATH_DERIVATIVE:
      return 1 + int(sizeof(SVMNodeVectorMath) / sizeof(int));
    case NODE_MATH:
      return 1 + int(sizeof(SVMNodeMath) / sizeof(int));
    case NODE_DISPLACEMENT:
      return 1 + int(sizeof(SVMNodeDisplacement) / sizeof(int));
    case NODE_SET_DISPLACEMENT:
      return 1 + int(sizeof(SVMNodeSetDisplacement) / sizeof(int));
    case NODE_CLOSURE_SET_WEIGHT:
      return 1 + int(sizeof(SVMNodeClosureSetWeight) / sizeof(int));
    case NODE_CLOSURE_WEIGHT:
      return 1 + int(sizeof(SVMNodeClosureWeight) / sizeof(int));
    case NODE_AOV_VALUE:
      return 1 + int(sizeof(SVMNodeAOVValue) / sizeof(int));
    case NODE_AOV_COLOR:
      return 1 + int(sizeof(SVMNodeAOVColor) / sizeof(int));
    case NODE_MAPPING:
    case NODE_MAPPING_DERIVATIVE:
      return 1 + int(sizeof(SVMNodeMapping) / sizeof(int));
    case NODE_CLOSURE_BSDF: {
      const auto *hdr = reinterpret_cast<const SVMNodeClosureBsdf *>(&svm[offset + 1]);
      int sz = 1 + int(sizeof(SVMNodeClosureBsdf) / sizeof(int));
      switch (hdr->closure_type) {
        case CLOSURE_BSDF_DIFFUSE_ID:
          sz += int(sizeof(SVMNodeDiffuseBsdfData) / sizeof(int));
          break;
        case CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID:
          sz += int(sizeof(SVMNodePrincipledSimpleBsdfData) / sizeof(int));
          break;
        case CLOSURE_BSDF_PRINCIPLED_ID:
          sz += int(sizeof(SVMNodePrincipledBsdfData) / sizeof(int));
          break;
        default:
          ADD_FAILURE() << "Unexpected BSDF closure_type in SVM walker: " << int(hdr->closure_type);
          return -1;
      }
      return sz;
    }
    default:
      ADD_FAILURE() << "Unexpected SVM node opcode in walker: " << int(type);
      return -1;
  }
}

std::vector<SvmInstInfo> decode_surface_svm(const DeviceScene &dscene, const Shader *shader)
{
  std::vector<SvmInstInfo> insts;
  const int jump_node_size = 1 + int(sizeof(SVMNodeShaderJump) / sizeof(int));
  const int *svm = dscene.svm_nodes.data();
  const int total = int(dscene.svm_nodes.size());
  const int base = int(shader->id) * jump_node_size;
  if (base + jump_node_size > total) {
    ADD_FAILURE() << "Shader jump entry out of bounds";
    return insts;
  }
  const auto *jump = reinterpret_cast<const SVMNodeShaderJump *>(&svm[base + 1]);
  int offset = jump->offset_surface;
  const int limit = jump->offset_volume;
  while (offset < limit && offset < total) {
    const int sz = svm_inst_size_for_test(svm, offset);
    if (sz <= 0) {
      break;
    }
    const ShaderNodeType op = ShaderNodeType(svm[offset]);
    insts.push_back(SvmInstInfo{offset, op, sz});
    offset += sz;
    if (op == NODE_END) {
      break;
    }
  }
  return insts;
}

TEST_F(BevelSvmOptTest, IndirectDetailBypassPathADisplacementBump)
{
  static_assert(sizeof(SVMNodeBevelIndirectDetailSkip) == 8);
  ScopedEnvVar enable_bypass("BEVEL_ENABLE_INDIRECT_DETAIL_BYPASS", "1");

  for (const DisplacementMethod method : {DISPLACE_BUMP, DISPLACE_BOTH}) {
    SCOPED_TRACE(method == DISPLACE_BUMP ? "DISPLACE_BUMP" : "DISPLACE_BOTH");
    init_scene(true);

    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    DisplacementNode *disp = graph->create_node<DisplacementNode>();
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    bsdf->set_color(make_float3(0.5f, 0.5f, 0.5f));

    graph->connect(noise->output("Fac"), disp->input("Height"));
    graph->connect(disp->output("Displacement"), graph->output()->input("Displacement"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    scene->default_surface->set_displacement_method(method);
    compile_single_surface_graph(std::move(graph));

    ASSERT_TRUE(scene->default_surface->has_bump_from_displacement);
    const std::vector<SvmInstInfo> insts = decode_surface_svm(scene->dscene,
                                                              scene->default_surface);
    ASSERT_FALSE(insts.empty());

    /* First instruction of surface stream (displacement-bump prefix) MUST be NODE_NONE. */
    EXPECT_EQ(insts[0].type, NODE_NONE);
    const auto *skip = reinterpret_cast<const SVMNodeBevelIndirectDetailSkip *>(
        &scene->dscene.svm_nodes.data()[insts[0].offset + 1]);
    EXPECT_EQ(skip->normal_in_offset, SVM_STACK_INVALID);
    EXPECT_EQ(skip->out_offset, SVM_STACK_INVALID);
    EXPECT_GT(skip->jump_offset, 0);

    const int skip_body_begin = insts[0].offset + insts[0].size;
    const int skip_target = skip_body_begin + skip->jump_offset;

    bool landed_on_valid_inst = false;
    bool saw_bsdf_after_target = false;
    bool saw_bump_inside = false;
    bool saw_set_normal_inside = false;
    bool saw_enter_inside = false;
    bool saw_leave_inside = false;
    int node_none_count = 0;

    for (const SvmInstInfo &inst : insts) {
      if (inst.type == NODE_NONE) {
        ++node_none_count;
      }
      if (inst.offset == skip_target) {
        landed_on_valid_inst = true;
      }
      const bool inside = (inst.offset >= skip_body_begin && inst.offset < skip_target);
      if (inside) {
        if (inst.type == NODE_SET_BUMP) {
          saw_bump_inside = true;
        }
        if (inst.type == NODE_CLOSURE_SET_NORMAL) {
          saw_set_normal_inside = true;
        }
        if (inst.type == NODE_ENTER_BUMP_EVAL) {
          saw_enter_inside = true;
        }
        if (inst.type == NODE_LEAVE_BUMP_EVAL) {
          saw_leave_inside = true;
        }
      }
      else if (inst.offset >= skip_target) {
        EXPECT_NE(inst.type, NODE_SET_BUMP);
        EXPECT_NE(inst.type, NODE_CLOSURE_SET_NORMAL);
        EXPECT_NE(inst.type, NODE_ENTER_BUMP_EVAL);
        EXPECT_NE(inst.type, NODE_LEAVE_BUMP_EVAL);
        if (inst.type == NODE_CLOSURE_BSDF) {
          saw_bsdf_after_target = true;
        }
      }
    }

    EXPECT_EQ(node_none_count, 1);
    EXPECT_TRUE(landed_on_valid_inst);
    EXPECT_TRUE(saw_bump_inside);
    EXPECT_TRUE(saw_set_normal_inside);
    EXPECT_TRUE(saw_bsdf_after_target);
    if (method == DISPLACE_BOTH) {
      EXPECT_TRUE(saw_enter_inside);
      EXPECT_TRUE(saw_leave_inside);
    }
  }
}

TEST_F(BevelSvmOptTest, IndirectDetailBypassPathBBumpExclusiveAndShared)
{
  ScopedEnvVar enable_bypass("BEVEL_ENABLE_INDIRECT_DETAIL_BYPASS", "1");
  init_scene(true);

  /* 1. Exclusive 3x BumpNode clones: all 3 NoiseTextures + BumpNode stay INSIDE the jump. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    BumpNode *bump = graph->create_node<BumpNode>();
    bump->set_strength(0.8f);
    bump->set_distance(0.1f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(noise->output("Fac"), bump->input("Height"));
    graph->connect(bump->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    compile_single_surface_graph(std::move(graph));
    const std::vector<SvmInstInfo> insts = decode_surface_svm(scene->dscene,
                                                              scene->default_surface);
    int none_idx = -1;
    int none_count = 0;
    for (int i = 0; i < int(insts.size()); ++i) {
      if (insts[i].type == NODE_NONE) {
        none_idx = i;
        ++none_count;
      }
    }
    ASSERT_EQ(none_count, 1);

    const auto *skip = reinterpret_cast<const SVMNodeBevelIndirectDetailSkip *>(
        &scene->dscene.svm_nodes.data()[insts[none_idx].offset + 1]);
    EXPECT_NE(skip->out_offset, SVM_STACK_INVALID);
    EXPECT_GT(skip->jump_offset, 0);

    const int body_begin = insts[none_idx].offset + insts[none_idx].size;
    const int target = body_begin + skip->jump_offset;
    int noise_inside = 0;
    int noise_outside = 0;
    int bump_inside = 0;
    bool landed = false;

    for (const SvmInstInfo &inst : insts) {
      if (inst.offset == target) {
        landed = true;
      }
      const bool inside = (inst.offset >= body_begin && inst.offset < target);
      if (inst.type == NODE_TEX_NOISE) {
        if (inside) {
          ++noise_inside;
        }
        else {
          ++noise_outside;
        }
      }
      if (inst.type == NODE_SET_BUMP && inside) {
        ++bump_inside;
      }
    }
    EXPECT_TRUE(landed);
    EXPECT_EQ(noise_inside, 3);
    EXPECT_EQ(noise_outside, 0);
    EXPECT_EQ(bump_inside, 1);
  }

  /* 2. Shared NoiseTexture feeding both Bump.Height and Principled.Base Color:
   *    center NoiseTexture MUST stay OUTSIDE the jump while dx/dy clones + Bump stay INSIDE. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    BumpNode *bump = graph->create_node<BumpNode>();
    bump->set_strength(0.8f);
    bump->set_distance(0.1f);
    PrincipledBsdfNode *p = graph->create_node<PrincipledBsdfNode>();

    graph->connect(noise->output("Color"), p->input("Base Color"));
    graph->connect(noise->output("Fac"), bump->input("Height"));
    graph->connect(bump->output("Normal"), p->input("Normal"));
    graph->connect(p->output("BSDF"), graph->output()->input("Surface"));

    compile_single_surface_graph(std::move(graph));
    const std::vector<SvmInstInfo> insts = decode_surface_svm(scene->dscene,
                                                              scene->default_surface);
    int none_idx = -1;
    int none_count = 0;
    for (int i = 0; i < int(insts.size()); ++i) {
      if (insts[i].type == NODE_NONE) {
        none_idx = i;
        ++none_count;
      }
    }
    ASSERT_EQ(none_count, 1);

    const auto *skip = reinterpret_cast<const SVMNodeBevelIndirectDetailSkip *>(
        &scene->dscene.svm_nodes.data()[insts[none_idx].offset + 1]);
    EXPECT_NE(skip->out_offset, SVM_STACK_INVALID);
    const int body_begin = insts[none_idx].offset + insts[none_idx].size;
    const int target = body_begin + skip->jump_offset;

    int noise_before_jump = 0;
    int noise_inside_jump = 0;
    int bump_inside_jump = 0;
    bool landed = false;

    for (const SvmInstInfo &inst : insts) {
      if (inst.offset == target) {
        landed = true;
      }
      if (inst.type == NODE_TEX_NOISE) {
        if (inst.offset < insts[none_idx].offset) {
          ++noise_before_jump;
        }
        else if (inst.offset >= body_begin && inst.offset < target) {
          ++noise_inside_jump;
        }
      }
      if (inst.type == NODE_SET_BUMP && inst.offset >= body_begin && inst.offset < target) {
        ++bump_inside_jump;
      }
    }
    EXPECT_TRUE(landed);
    EXPECT_EQ(noise_before_jump, 1);
    EXPECT_EQ(noise_inside_jump, 2);
    EXPECT_EQ(bump_inside_jump, 1);
  }
}

TEST_F(BevelSvmOptTest, IndirectDetailBypassPathCNormalMapAndBumpChaining)
{
  ScopedEnvVar enable_bypass("BEVEL_ENABLE_INDIRECT_DETAIL_BYPASS", "1");
  init_scene(true);

  /* 1. Tangent-space NormalMapNode is wrapped along with its exclusive Color texture. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    NormalMapNode *nmap = graph->create_node<NormalMapNode>();
    nmap->set_space(NODE_NORMAL_MAP_TANGENT);
    nmap->set_strength(1.0f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(noise->output("Color"), nmap->input("Color"));
    graph->connect(nmap->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    compile_single_surface_graph(std::move(graph));
    const std::vector<SvmInstInfo> insts = decode_surface_svm(scene->dscene,
                                                              scene->default_surface);
    int none_idx = -1;
    int none_count = 0;
    for (int i = 0; i < int(insts.size()); ++i) {
      if (insts[i].type == NODE_NONE) {
        none_idx = i;
        ++none_count;
      }
    }
    ASSERT_EQ(none_count, 1);

    const auto *skip = reinterpret_cast<const SVMNodeBevelIndirectDetailSkip *>(
        &scene->dscene.svm_nodes.data()[insts[none_idx].offset + 1]);
    EXPECT_EQ(skip->normal_in_offset, SVM_STACK_INVALID);
    EXPECT_NE(skip->out_offset, SVM_STACK_INVALID);
    const int body_begin = insts[none_idx].offset + insts[none_idx].size;
    const int target = body_begin + skip->jump_offset;

    bool landed = false;
    int noise_inside = 0;
    int nmap_inside = 0;
    for (const SvmInstInfo &inst : insts) {
      if (inst.offset == target) {
        landed = true;
      }
      if (inst.offset >= body_begin && inst.offset < target) {
        if (inst.type == NODE_TEX_NOISE) {
          ++noise_inside;
        }
        if (inst.type == NODE_NORMAL_MAP) {
          ++nmap_inside;
        }
      }
    }
    EXPECT_TRUE(landed);
    EXPECT_EQ(noise_inside, 1);
    EXPECT_EQ(nmap_inside, 1);
  }

  /* 2. Object-space NormalMapNode MUST NOT be wrapped. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    NormalMapNode *nmap = graph->create_node<NormalMapNode>();
    nmap->set_space(NODE_NORMAL_MAP_OBJECT);
    nmap->set_strength(1.0f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(noise->output("Color"), nmap->input("Color"));
    graph->connect(nmap->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    compile_single_surface_graph(std::move(graph));
    const std::vector<SvmInstInfo> insts = decode_surface_svm(scene->dscene,
                                                              scene->default_surface);
    int none_count = 0;
    int nmap_count = 0;
    for (const SvmInstInfo &inst : insts) {
      if (inst.type == NODE_NONE) {
        ++none_count;
      }
      if (inst.type == NODE_NORMAL_MAP) {
        ++nmap_count;
      }
    }
    EXPECT_EQ(none_count, 0);
    EXPECT_EQ(nmap_count, 1);
  }

  /* 3. Exclusive tangent-space NormalMapNode chained into BumpNode.Normal merges into a single
   *    jump with `normal_in_offset == SVM_STACK_INVALID` (fallback `sd->N`). */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *nmap_noise = graph->create_node<NoiseTextureNode>();
    NormalMapNode *nmap = graph->create_node<NormalMapNode>();
    nmap->set_space(NODE_NORMAL_MAP_TANGENT);
    nmap->set_strength(1.0f);
    NoiseTextureNode *bump_noise = graph->create_node<NoiseTextureNode>();
    bump_noise->set_scale(7.0f);
    BumpNode *bump = graph->create_node<BumpNode>();
    bump->set_strength(0.75f);
    bump->set_distance(0.1f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(nmap_noise->output("Color"), nmap->input("Color"));
    graph->connect(nmap->output("Normal"), bump->input("Normal"));
    graph->connect(bump_noise->output("Fac"), bump->input("Height"));
    graph->connect(bump->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    compile_single_surface_graph(std::move(graph));
    const std::vector<SvmInstInfo> insts = decode_surface_svm(scene->dscene,
                                                              scene->default_surface);
    int none_idx = -1;
    int none_count = 0;
    for (int i = 0; i < int(insts.size()); ++i) {
      if (insts[i].type == NODE_NONE) {
        none_idx = i;
        ++none_count;
      }
    }
    ASSERT_EQ(none_count, 1);

    const auto *skip = reinterpret_cast<const SVMNodeBevelIndirectDetailSkip *>(
        &scene->dscene.svm_nodes.data()[insts[none_idx].offset + 1]);
    EXPECT_EQ(skip->normal_in_offset, SVM_STACK_INVALID);
    EXPECT_NE(skip->out_offset, SVM_STACK_INVALID);

    const int body_begin = insts[none_idx].offset + insts[none_idx].size;
    const int target = body_begin + skip->jump_offset;
    int noise_inside = 0;
    int nmap_inside = 0;
    int bump_inside = 0;
    for (const SvmInstInfo &inst : insts) {
      if (inst.offset >= body_begin && inst.offset < target) {
        if (inst.type == NODE_TEX_NOISE) {
          ++noise_inside;
        }
        if (inst.type == NODE_NORMAL_MAP) {
          ++nmap_inside;
        }
        if (inst.type == NODE_SET_BUMP) {
          ++bump_inside;
        }
      }
    }
    EXPECT_EQ(noise_inside, 4);
    EXPECT_EQ(nmap_inside, 1);
    EXPECT_EQ(bump_inside, 1);
  }
}

TEST_F(BevelSvmOptTest, IndirectDetailBypassAovSafety)
{
  /* 1. NoiseTexture feeding both Bump.Height and OutputAOV("height_aov"):
   *    center NoiseTexture MUST stay OUTSIDE the jump, dx/dy clones stay INSIDE. */
  ScopedEnvVar enable_bypass("BEVEL_ENABLE_INDIRECT_DETAIL_BYPASS", "1");
  init_scene(true);
  {
    Pass *pass = scene->create_node<Pass>();
    pass->set_type(PASS_AOV_VALUE);
    pass->set_name(ustring("height_aov"));

    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    BumpNode *bump = graph->create_node<BumpNode>();
    bump->set_strength(0.8f);
    bump->set_distance(0.1f);
    OutputAOVNode *aov = graph->create_node<OutputAOVNode>();
    aov->set_name(ustring("height_aov"));
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(noise->output("Fac"), bump->input("Height"));
    graph->connect(noise->output("Fac"), aov->input("Value"));
    graph->connect(bump->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    compile_single_surface_graph(std::move(graph));
    const std::vector<SvmInstInfo> insts = decode_surface_svm(scene->dscene,
                                                              scene->default_surface);
    int none_idx = -1;
    int none_count = 0;
    int aov_value_count = 0;
    for (int i = 0; i < int(insts.size()); ++i) {
      if (insts[i].type == NODE_NONE) {
        none_idx = i;
        ++none_count;
      }
      if (insts[i].type == NODE_AOV_VALUE) {
        ++aov_value_count;
      }
    }
    ASSERT_EQ(aov_value_count, 1);
    ASSERT_EQ(none_count, 1);

    const auto *skip = reinterpret_cast<const SVMNodeBevelIndirectDetailSkip *>(
        &scene->dscene.svm_nodes.data()[insts[none_idx].offset + 1]);
    const int body_begin = insts[none_idx].offset + insts[none_idx].size;
    const int target = body_begin + skip->jump_offset;

    int noise_outside = 0;
    int noise_inside = 0;
    for (const SvmInstInfo &inst : insts) {
      const bool inside = (inst.offset >= body_begin && inst.offset < target);
      if (inst.type == NODE_TEX_NOISE) {
        if (inside) {
          ++noise_inside;
        }
        else {
          ++noise_outside;
        }
      }
      if (inst.type == NODE_AOV_START || inst.type == NODE_AOV_VALUE) {
        EXPECT_FALSE(inside);
      }
    }
    EXPECT_EQ(noise_outside, 1);
    EXPECT_EQ(noise_inside, 2);
  }

  /* 2. BumpNode.Normal directly feeding OutputAOV("bump_n"): BumpNode is in `aov_nodes`,
   *    so 0 NODE_NONE nodes are emitted. */
  init_scene(true);
  {
    Pass *pass = scene->create_node<Pass>();
    pass->set_type(PASS_AOV_COLOR);
    pass->set_name(ustring("bump_n"));

    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    BumpNode *bump = graph->create_node<BumpNode>();
    bump->set_strength(0.8f);
    bump->set_distance(0.1f);
    OutputAOVNode *aov = graph->create_node<OutputAOVNode>();
    aov->set_name(ustring("bump_n"));
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(noise->output("Fac"), bump->input("Height"));
    graph->connect(bump->output("Normal"), aov->input("Color"));
    graph->connect(bump->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    compile_single_surface_graph(std::move(graph));
    const std::vector<SvmInstInfo> insts = decode_surface_svm(scene->dscene,
                                                              scene->default_surface);
    int none_count = 0;
    int aov_color_count = 0;
    for (const SvmInstInfo &inst : insts) {
      if (inst.type == NODE_NONE) {
        ++none_count;
      }
      if (inst.type == NODE_AOV_COLOR) {
        ++aov_color_count;
      }
    }
    EXPECT_EQ(aov_color_count, 1);
    EXPECT_EQ(none_count, 0);
  }
}

TEST_F(BevelSvmOptTest, IndirectDetailBypassEnvKillSwitchStockAndDeviceGating)
{
  auto make_bump_and_disp_graph = []() {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    NoiseTextureNode *noise_b = graph->create_node<NoiseTextureNode>();
    BumpNode *bump = graph->create_node<BumpNode>();
    bump->set_strength(0.8f);
    bump->set_distance(0.1f);
    NoiseTextureNode *noise_d = graph->create_node<NoiseTextureNode>();
    noise_d->set_scale(3.0f);
    DisplacementNode *disp = graph->create_node<DisplacementNode>();
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(noise_b->output("Fac"), bump->input("Height"));
    graph->connect(bump->output("Normal"), bsdf->input("Normal"));
    graph->connect(noise_d->output("Fac"), disp->input("Height"));
    graph->connect(disp->output("Displacement"), graph->output()->input("Displacement"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    return graph;
  };

  auto count_node_none = [&]() -> int {
    const std::vector<SvmInstInfo> insts = decode_surface_svm(scene->dscene,
                                                              scene->default_surface);
    int count = 0;
    for (const SvmInstInfo &inst : insts) {
      if (inst.type == NODE_NONE) {
        ++count;
      }
    }
    return count;
  };

  /* 1. Bevel ON, default-OFF (env unset): emits 0 NODE_NONE nodes. */
  init_scene(true);
  {
    ScopedEnvVar clear_bypass("BEVEL_ENABLE_INDIRECT_DETAIL_BYPASS", "");
    EXPECT_FALSE(bevel_indirect_detail_bypass_enabled(scene.get()));
    compile_single_surface_graph(make_bump_and_disp_graph());
    EXPECT_EQ(count_node_none(), 0);
  }

  /* 2. Opt-in `BEVEL_ENABLE_INDIRECT_DETAIL_BYPASS=1`: emits both Path A (displacement-bump) and
   *    Path B (surface BumpNode) skips. */
  ScopedEnvVar enable_bypass("BEVEL_ENABLE_INDIRECT_DETAIL_BYPASS", "1");
  EXPECT_TRUE(bevel_indirect_detail_bypass_enabled(scene.get()));
  compile_single_surface_graph(make_bump_and_disp_graph());
  EXPECT_EQ(count_node_none(), 2);

  /* 3. Device gating (with opt-in enabled): accepted on CPU/CUDA/OptiX and MULTI of those;
   *    refused on HIP/Metal/oneAPI and any MULTI containing an unsupported backend. */
  for (const DeviceType supported_type : {DEVICE_CPU, DEVICE_CUDA, DEVICE_OPTIX}) {
    DeviceInfo info;
    info.type = supported_type;
    compile_single_surface_graph_with_device_info(make_bump_and_disp_graph(), info);
    EXPECT_EQ(count_node_none(), 2);
  }
  {
    DeviceInfo multi_ok;
    multi_ok.type = DEVICE_MULTI;
    DeviceInfo sub_cpu;
    sub_cpu.type = DEVICE_CPU;
    DeviceInfo sub_cuda;
    sub_cuda.type = DEVICE_CUDA;
    DeviceInfo sub_optix;
    sub_optix.type = DEVICE_OPTIX;
    multi_ok.multi_devices = {sub_cpu, sub_cuda, sub_optix};
    compile_single_surface_graph_with_device_info(make_bump_and_disp_graph(), multi_ok);
    EXPECT_EQ(count_node_none(), 2);
  }
  for (const DeviceType unsupported_type : {DEVICE_HIP, DEVICE_HIPRT, DEVICE_METAL, DEVICE_ONEAPI})
  {
    DeviceInfo info;
    info.type = unsupported_type;
    compile_single_surface_graph_with_device_info(make_bump_and_disp_graph(), info);
    EXPECT_EQ(count_node_none(), 0);
  }
  {
    DeviceInfo multi_mixed;
    multi_mixed.type = DEVICE_MULTI;
    DeviceInfo sub_cpu;
    sub_cpu.type = DEVICE_CPU;
    DeviceInfo sub_hip;
    sub_hip.type = DEVICE_HIP;
    multi_mixed.multi_devices = {sub_cpu, sub_hip};
    compile_single_surface_graph_with_device_info(make_bump_and_disp_graph(), multi_mixed);
    EXPECT_EQ(count_node_none(), 0);
  }

  /* 4. Stock mode (`bevel_enabled == false`): stays false and emits 0 NODE_NONE nodes even when
   *    `BEVEL_ENABLE_INDIRECT_DETAIL_BYPASS=1` is set, and never sets svm_usage. */
  init_scene(false);
  EXPECT_FALSE(bevel_indirect_detail_bypass_enabled(scene.get()));
  compile_single_surface_graph(make_bump_and_disp_graph());
  EXPECT_EQ(count_node_none(), 0);
  EXPECT_EQ(scene->dscene.data.svm_usage.NODE_NONE, 0);
}

TEST_F(BevelSvmOptTest, BakingDisablesBevelOnlyPrincipledSimpleAndRoundEdges)
{
  const uint64_t principled_bit = 1ULL << uint64_t(CLOSURE_BSDF_PRINCIPLED_ID);
  const uint64_t simple_bit = 1ULL << uint64_t(CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID);

  auto make_simple_pbr_graph = []() {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    PrincipledBsdfNode *p = graph->create_node<PrincipledBsdfNode>();
    p->set_base_color(make_float3(0.76f, 0.36f, 0.24f));
    p->set_roughness(0.45f);
    graph->connect(p->output("BSDF"), graph->output()->input("Surface"));
    return graph;
  };

  /* Normal Bevel render lowers simple dielectric PBR to CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID. */
  init_scene(true);
  compile_single_surface_graph(make_simple_pbr_graph());
  EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & simple_bit, 0ULL);

  /* During baking, GPU uses stock kernels without Bevel-only closure IDs: MUST emit stock
   * CLOSURE_BSDF_PRINCIPLED_ID (never CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID). */
  init_scene(true);
  scene->bake_manager->set_baking(scene.get(), true);
  compile_single_surface_graph(make_simple_pbr_graph());
  const uint64_t bake_mask = scene->shader_manager->bevel_get_used_closure_mask();
  EXPECT_EQ(bake_mask & simple_bit, 0ULL);
  EXPECT_NE(bake_mask & principled_bit, 0ULL);
}

TEST_F(BevelSvmOptTest, NonNegativeClampingPreservedForLinkedPrincipledAndHsv)
{
  const uint64_t diffuse_bit = 1ULL << uint64_t(CLOSURE_BSDF_DIFFUSE_ID);

  /* 1. Linked potentially-negative Attribute -> Principled Base Color MUST NOT lower to
   *    CLOSURE_BSDF_DIFFUSE_ID (which skips stock `max(base_color, 0)` clamping). */
  init_scene(true);
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    AttributeNode *attr = graph->create_node<AttributeNode>();
    attr->set_attribute(ustring("signed_color"));
    PrincipledBsdfNode *p = graph->create_node<PrincipledBsdfNode>();
    p->set_specular_ior_level(0.0f);
    p->set_diffuse_roughness(0.0f);
    graph->connect(attr->output("Color"), p->input("Base Color"));
    graph->connect(p->output("BSDF"), graph->output()->input("Surface"));

    compile_single_surface_graph(std::move(graph));
    EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & diffuse_bit, 0ULL);
  }

  /* 2. Linked potentially-negative Attribute -> HSVNode (Fac == 0 and identity) MUST NOT bypass
   *    `HSVNode`, preserving stock `svm_node_hsv`'s `max(c, 0.0f)` clamp. */
  init_scene(true);
  for (const bool test_identity : {false, true}) {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    AttributeNode *attr = graph->create_node<AttributeNode>();
    attr->set_attribute(ustring("signed_color"));
    HSVNode *hsv = graph->create_node<HSVNode>();
    if (test_identity) {
      hsv->set_fac(1.0f);
      hsv->set_hue(0.5f);
      hsv->set_saturation(1.0f);
      hsv->set_value(1.0f);
    }
    else {
      hsv->set_fac(0.0f);
    }
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(attr->output("Color"), hsv->input("Color"));
    graph->connect(hsv->output("Color"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<HSVNode>(graph.get()));
  }
}

TEST_F(BevelSvmOptTest, BevelNodeSameObjectOnlyAndDeviceSupportFallback)
{
  auto make_bevel_graph = [](const bool same_object_only) {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    BevelNode *bevel = graph->create_node<BevelNode>();
    bevel->set_bevel_ray_free(true);
    bevel->set_bevel_same_object_only(same_object_only);
    bevel->set_radius(0.05f);
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();
    graph->connect(bevel->output("Normal"), bsdf->input("Normal"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    return graph;
  };

  /* 1. Supported device + `same_object_only == true` emits `NODE_BEVEL_ROUND_EDGES`. */
  init_scene(true);
  scene->integrator->set_bevel_mat08_round_edges(true);
  compile_single_surface_graph(make_bevel_graph(true));
  EXPECT_NE(scene->dscene.data.svm_usage.NODE_BEVEL_ROUND_EDGES, 0);
  EXPECT_EQ(scene->dscene.data.svm_usage.NODE_BEVEL, 0);

  /* 2. Unchecking `Same Object Only` falls back to raytraced `NODE_BEVEL`. */
  init_scene(true);
  scene->integrator->set_bevel_mat08_round_edges(true);
  compile_single_surface_graph(make_bevel_graph(false));
  EXPECT_EQ(scene->dscene.data.svm_usage.NODE_BEVEL_ROUND_EDGES, 0);
  EXPECT_NE(scene->dscene.data.svm_usage.NODE_BEVEL, 0);

  /* 3. Unsupported GPU backend (e.g. HIP) falls back to raytraced `NODE_BEVEL`. */
  init_scene(true);
  scene->integrator->set_bevel_mat08_round_edges(true);
  DeviceInfo hip_info;
  hip_info.type = DEVICE_HIP;
  compile_single_surface_graph_with_device_info(make_bevel_graph(true), hip_info);
  EXPECT_EQ(scene->dscene.data.svm_usage.NODE_BEVEL_ROUND_EDGES, 0);
  EXPECT_NE(scene->dscene.data.svm_usage.NODE_BEVEL, 0);
}

TEST_F(BevelSvmOptTest, CustomOslCameraDisablesBevelOnlyPrincipledSimpleAndRoundEdges)
{
  const uint64_t principled_bit = 1ULL << uint64_t(CLOSURE_BSDF_PRINCIPLED_ID);
  const uint64_t simple_bit = 1ULL << uint64_t(CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID);

  auto make_pbr_with_bevel_graph = []() {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    BevelNode *bevel = graph->create_node<BevelNode>();
    bevel->set_bevel_ray_free(true);
    bevel->set_bevel_same_object_only(true);
    bevel->set_radius(0.05f);
    PrincipledBsdfNode *p = graph->create_node<PrincipledBsdfNode>();
    p->set_base_color(make_float3(0.76f, 0.36f, 0.24f));
    p->set_roughness(0.45f);
    graph->connect(bevel->output("Normal"), p->input("Normal"));
    graph->connect(p->output("BSDF"), graph->output()->input("Surface"));
    return graph;
  };

  /* 1. Perspective camera in Bevel mode emits both Bevel-only SVM ops. */
  init_scene(true);
  scene->integrator->set_bevel_mat08_round_edges(true);
  compile_single_surface_graph(make_pbr_with_bevel_graph());
  EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & simple_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & principled_bit, 0ULL);
  EXPECT_NE(scene->dscene.data.svm_usage.NODE_BEVEL_ROUND_EDGES, 0);
  EXPECT_EQ(scene->dscene.data.svm_usage.NODE_BEVEL, 0);

  /* 2. Switching camera type to CAMERA_CUSTOM automatically recompiles shaders via Scene::
   *    device_update() and drops Bevel-only ops so stock OptiX OSL-camera pipelines never fail. */
  memset(&scene->dscene.data.svm_usage, 0, sizeof(scene->dscene.data.svm_usage));
  scene->camera->set_camera_type(CAMERA_CUSTOM);
  do_device_update();
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & simple_bit, 0ULL);
  EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & principled_bit, 0ULL);
  EXPECT_EQ(scene->dscene.data.svm_usage.NODE_BEVEL_ROUND_EDGES, 0);
  EXPECT_NE(scene->dscene.data.svm_usage.NODE_BEVEL, 0);

  /* 3. Switching back to CAMERA_PERSPECTIVE restores both Bevel-only ops. */
  memset(&scene->dscene.data.svm_usage, 0, sizeof(scene->dscene.data.svm_usage));
  scene->camera->set_camera_type(CAMERA_PERSPECTIVE);
  do_device_update();
  EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & simple_bit, 0ULL);
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & principled_bit, 0ULL);
  EXPECT_NE(scene->dscene.data.svm_usage.NODE_BEVEL_ROUND_EDGES, 0);
  EXPECT_EQ(scene->dscene.data.svm_usage.NODE_BEVEL, 0);

  /* 4. Non-empty OSL camera script name also disables Bevel-only ops. */
  memset(&scene->dscene.data.svm_usage, 0, sizeof(scene->dscene.data.svm_usage));
  scene->camera->script_name = "custom_cam.osl";
  compile_single_surface_graph(make_pbr_with_bevel_graph());
  EXPECT_EQ(scene->shader_manager->bevel_get_used_closure_mask() & simple_bit, 0ULL);
  EXPECT_NE(scene->shader_manager->bevel_get_used_closure_mask() & principled_bit, 0ULL);
  EXPECT_EQ(scene->dscene.data.svm_usage.NODE_BEVEL_ROUND_EDGES, 0);
  EXPECT_NE(scene->dscene.data.svm_usage.NODE_BEVEL, 0);
}

}  // namespace

CCL_NAMESPACE_END
