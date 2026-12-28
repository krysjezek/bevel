/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: Phase 15 (`P15-B2` + `P15-B4` + `P15-B5b`) -- Unit tests for:
 * 1. `BV-SHADOW-DIRECT` volume-guiding unlock & empty-vs-non-empty shadow volume stack gating
 *    (`kernel/integrator/bevel_shadow_direct.h`).
 * 2. `BV-BG-DIRECT` volume-guiding unlock (`kernel/integrator/bevel_bg_direct.h`).
 * 3. `P15-B4` host C++ layout compatibility of `KernelParamsCUDA` / `KernelParamsOptiX`.
 * 4. `P15-B5b` lossless `MappingNode` identity / zero-vector constant folding and constant-param
 *    affine lowering (`NODE_MAPPING` -> `NODE_TEXTURE_MAPPING`) gated on Bevel SVM mode. */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include "device/device.h"

#include "kernel/features.h"
#include "kernel/integrator/bevel_bg_direct.h"
#include "kernel/integrator/bevel_shadow_direct.h"
#include "kernel/svm/mapping_util.h"
#include "kernel/svm/node_types.h"
#include "kernel/svm/types.h"
#include "kernel/types.h"

#include "kernel/device/cuda/globals.h"
#undef kernel_data
#undef kernel_data_fetch
#undef kernel_data_write
#undef kernel_data_array
#undef kernel_integrator_state
#define KernelGlobalsGPU KernelGlobalsOptiXShadowDirectTest_
#define KernelGlobals KernelGlobalsOptiXShadowDirectTestPtr_
#include "kernel/device/optix/globals.h"
#undef KernelGlobalsGPU
#undef KernelGlobals

#include "scene/camera.h"
#include "scene/integrator.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/svm.h"

#include "util/colorspace.h"
#include "util/math.h"
#include "util/profiling.h"
#include "util/progress.h"
#include "util/stats.h"
#include "util/thread.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

namespace {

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

bool svm_mask_has_node(const ShaderManager *sm, const ShaderNodeType node_type)
{
  const int slot = ShaderManager::BEVEL_SPEC_SLOT_SURFACE;
  const uint32_t idx = uint32_t(node_type);
  if (idx < 64U) {
    return (sm->bevel_get_slot_svm_mask_lo(slot) & (1ULL << idx)) != 0ULL;
  }
  if (idx < 128U) {
    return (sm->bevel_get_slot_svm_mask_hi(slot) & (1ULL << (idx - 64U))) != 0ULL;
  }
  return false;
}

class BevelMappingOptTest : public testing::Test {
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

  void compile_single_surface_graph(unique_ptr<ShaderGraph> graph)
  {
    scene->default_surface->set_graph(std::move(graph));
    scene->default_surface->tag_update(scene.get());
    const thread_scoped_lock scene_lock(scene->mutex);
    scene->device_update(device_cpu.get(), progress);
  }
};

}  // namespace

/* --- 1. P15-B2: BV-SHADOW-DIRECT volume-guiding & volume-stack policy matrix --------------- */

TEST(BevelShadowDirect, VolumeGuidingAndStackGatingPolicyMatrix)
{
  const uint64_t kEnabled = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_SHADOW_DIRECT;
  const uint64_t kEnabledVol = kEnabled | KERNEL_FEATURE_VOLUME;

  /* Baseline opaque & volume scenes with empty shadow volume stack qualify! */
  EXPECT_TRUE(bevel_shadow_direct_eligible(
      kEnabled, /*has_rb=*/true, /*has_sc=*/false, /*path_flag=*/0U, /*vol_empty=*/true));
  EXPECT_TRUE(bevel_shadow_direct_eligible(
      kEnabledVol, true, false, /*path_flag=*/0U, /*vol_empty=*/true));

  /* Volume scattering guiding path flags (`PATH_RAY_VOLUME_PRIMARY_TRANSMIT`) still qualify
   * whenever the shadow volume stack is empty because `bevel_shadow_direct_write_and_terminate`
   * calls `film_write_volume_scattering_guiding_pass` directly. */
  EXPECT_TRUE(bevel_shadow_direct_eligible(
      kEnabledVol, true, false, PATH_RAY_VOLUME_PRIMARY_TRANSMIT, /*vol_empty=*/true));

  /* Non-empty shadow volume stack MUST fall back to `SHADE_SHADOW` for volume marching. */
  EXPECT_FALSE(bevel_shadow_direct_eligible(
      kEnabledVol, true, false, /*path_flag=*/0U, /*vol_empty=*/false));
  EXPECT_FALSE(bevel_shadow_direct_eligible(
      kEnabledVol, true, false, PATH_RAY_VOLUME_PRIMARY_TRANSMIT, /*vol_empty=*/false));

  /* Missing feature bit or null render buffer MUST disable bypass. */
  EXPECT_FALSE(bevel_shadow_direct_eligible(
      KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_VOLUME, true, false, 0U, true));
  EXPECT_FALSE(bevel_shadow_direct_eligible(kEnabledVol, /*has_rb=*/false, false, 0U, true));

  /* Disallowed scene-level features and shadow catcher MUST fall back. */
  EXPECT_FALSE(
      bevel_shadow_direct_eligible(kEnabledVol | KERNEL_FEATURE_SHADOW_CATCHER, true, false, 0U, true));
  EXPECT_FALSE(
      bevel_shadow_direct_eligible(kEnabledVol | KERNEL_FEATURE_LIGHT_PASSES, true, false, 0U, true));
  EXPECT_FALSE(
      bevel_shadow_direct_eligible(kEnabledVol | KERNEL_FEATURE_AO, true, false, 0U, true));
  EXPECT_FALSE(bevel_shadow_direct_eligible(
      kEnabledVol | KERNEL_FEATURE_BEVEL_LT04_SHADOW, true, false, 0U, true));
  EXPECT_FALSE(
      bevel_shadow_direct_eligible(kEnabledVol, true, /*has_sc=*/true, 0U, true));

  /* AO and shadow-catcher path flags MUST fall back. */
  EXPECT_FALSE(
      bevel_shadow_direct_eligible(kEnabledVol, true, false, PATH_RAY_SHADOW_FOR_AO, true));
  EXPECT_FALSE(
      bevel_shadow_direct_eligible(kEnabledVol, true, false, PATH_RAY_SHADOW_CATCHER_HIT, true));
  EXPECT_FALSE(
      bevel_shadow_direct_eligible(kEnabledVol, true, false, PATH_RAY_SHADOW_CATCHER_PASS, true));
}

/* --- 2. P15-B2: BV-BG-DIRECT volume-guiding unlock policy matrix --------------------------- */

TEST(BevelShadowDirect, BgDirectVolumeGuidingUnlockPolicyMatrix)
{
  const uint64_t kEnabledVol = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_SHADOW_DIRECT |
                               KERNEL_FEATURE_VOLUME;

  /* Volume scene with constant background and volume guiding flags now qualifies! */
  EXPECT_TRUE(bevel_bg_direct_eligible_with_volume_guiding(
      kEnabledVol,
      /*has_render_buffer=*/true,
      /*num_distant_lights=*/1,
      /*num_background_lights=*/1,
      /*has_shadow_catcher=*/false,
      /*ao_bounce=*/false,
      /*pass_flag=*/0,
      /*cryptomatte_passes=*/0,
      /*denoising_pass_flag=*/0,
      /*light_pass_flag=*/PASSMASK(COMBINED),
      /*path_flag=*/PATH_RAY_MIS_SKIP | PATH_RAY_VOLUME_PRIMARY_TRANSMIT,
      /*path_visibility=*/PATH_RAY_VISIBILITY_VOLUME_SCATTER,
      /*mnee_cull_light_connection=*/false,
      /*bg_transparent=*/false,
      /*bg_constant_emission=*/true,
      /*bg_use_mis=*/true));

  /* Transparent background ray with `PATH_RAY_VOLUME_PRIMARY_TRANSMIT` also qualifies when
   * Background pass is not requested. */
  EXPECT_TRUE(bevel_bg_direct_eligible_with_volume_guiding(
      kEnabledVol,
      true,
      1,
      1,
      false,
      false,
      0,
      0,
      0,
      PASSMASK(COMBINED),
      PATH_RAY_TRANSPARENT_BACKGROUND | PATH_RAY_VOLUME_PRIMARY_TRANSMIT,
      PATH_RAY_VISIBILITY_CAMERA,
      false,
      /*bg_transparent=*/true,
      /*bg_constant_emission=*/false,
      /*bg_use_mis=*/true));

  /* Safety guards remain enforced on volume scenes (sun lights, light passes, shadow catcher). */
  EXPECT_FALSE(bevel_bg_direct_eligible_with_volume_guiding(
      kEnabledVol,
      true,
      /*num_distant_lights=*/2,
      /*num_background_lights=*/1,
      false,
      false,
      0,
      0,
      0,
      PASSMASK(COMBINED),
      PATH_RAY_MIS_SKIP,
      PATH_RAY_VISIBILITY_CAMERA,
      false,
      false,
      true,
      true));
  EXPECT_FALSE(bevel_bg_direct_eligible_with_volume_guiding(
      kEnabledVol | KERNEL_FEATURE_LIGHT_PASSES,
      true,
      1,
      1,
      false,
      false,
      0,
      0,
      0,
      PASSMASK(COMBINED),
      PATH_RAY_MIS_SKIP,
      PATH_RAY_VISIBILITY_CAMERA,
      false,
      false,
      true,
      true));
}

/* --- 3. P15-B4: KernelParamsCUDA / KernelParamsOptiX host ABI invariants ------------------- */

TEST(BevelShadowDirect, KernelParamsHostLayoutCompatibility)
{
  /* Host C++ compiles cleanly without `__restrict__` and preserves standard pointer sizes. */
  static_assert(sizeof(KernelParamsCUDA::bvh_nodes) == sizeof(const float4 *));
  static_assert(sizeof(KernelParamsCUDA::tri_verts) == sizeof(const packed_float3 *));
  static_assert(sizeof(KernelParamsCUDA::svm_nodes) == sizeof(const uint *));
  static_assert(sizeof(KernelParamsCUDA::bevel_cutout_shader) == sizeof(const uint4 *));
  static_assert(sizeof(KernelParamsOptiX::tri_verts) == sizeof(const packed_float3 *));
  static_assert(sizeof(KernelParamsOptiX::svm_nodes) == sizeof(const uint *));
  static_assert(sizeof(KernelParamsOptiX::bevel_object_blas_handle) == sizeof(const uint64_t *));

  EXPECT_EQ(sizeof(KernelParamsCUDA::bvh_nodes), sizeof(void *));
  EXPECT_EQ(sizeof(KernelParamsOptiX::bvh_nodes), sizeof(void *));
}

/* --- 4. P15-B5b: MappingNode identity folding & affine NODE_TEXTURE_MAPPING lowering ------- */

TEST_F(BevelMappingOptTest, IdentityAndZeroVectorFolding)
{
  /* Bevel ON: exact identity POINT, TEXTURE, and VECTOR fold away and bypass linked Vector. */
  init_scene(true);
  for (const NodeMappingType mtype :
       {NODE_MAPPING_TYPE_POINT, NODE_MAPPING_TYPE_TEXTURE, NODE_MAPPING_TYPE_VECTOR})
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    TextureCoordinateNode *texcoord = graph->create_node<TextureCoordinateNode>();
    MappingNode *mapping = graph->create_node<MappingNode>();
    mapping->set_mapping_type(mtype);
    mapping->set_location(zero_float3());
    mapping->set_rotation(zero_float3());
    mapping->set_scale(one_float3());
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(texcoord->output("UV"), mapping->input("Vector"));
    graph->connect(mapping->output("Vector"), noise->input("Vector"));
    graph->connect(noise->output("Color"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<MappingNode>(graph.get())) << "mtype=" << int(mtype);
    ASSERT_NE(noise->input("Vector")->link, nullptr);
    EXPECT_EQ(noise->input("Vector")->link->parent, texcoord);
  }

  /* Bevel ON: identity NORMAL MUST NOT fold because NODE_MAPPING_TYPE_NORMAL normalizes input. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    TextureCoordinateNode *texcoord = graph->create_node<TextureCoordinateNode>();
    MappingNode *mapping = graph->create_node<MappingNode>();
    mapping->set_mapping_type(NODE_MAPPING_TYPE_NORMAL);
    mapping->set_location(zero_float3());
    mapping->set_rotation(zero_float3());
    mapping->set_scale(one_float3());
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(texcoord->output("UV"), mapping->input("Vector"));
    graph->connect(mapping->output("Vector"), noise->input("Vector"));
    graph->connect(noise->output("Color"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<MappingNode>(graph.get()));
  }

  /* Bevel ON: unlinked zero Vector with linked Rotation/Scale folds POINT -> Location. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    TextureCoordinateNode *texcoord = graph->create_node<TextureCoordinateNode>();
    MappingNode *mapping = graph->create_node<MappingNode>();
    mapping->set_mapping_type(NODE_MAPPING_TYPE_POINT);
    mapping->set_vector(zero_float3());
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(texcoord->output("UV"), mapping->input("Location"));
    graph->connect(texcoord->output("Generated"), mapping->input("Rotation"));
    graph->connect(mapping->output("Vector"), noise->input("Vector"));
    graph->connect(noise->output("Color"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_FALSE(graph_has_node_type<MappingNode>(graph.get()));
    ASSERT_NE(noise->input("Vector")->link, nullptr);
    EXPECT_EQ(noise->input("Vector")->link->name(), ustring("UV"));
  }

  /* Stock mode (`bevel_enabled == false`): unlinked zero Vector with linked Rotation stays
   * untouched so Stock Cycles remains 100% bit-identical. */
  init_scene(false);
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    TextureCoordinateNode *texcoord = graph->create_node<TextureCoordinateNode>();
    MappingNode *mapping = graph->create_node<MappingNode>();
    mapping->set_mapping_type(NODE_MAPPING_TYPE_POINT);
    mapping->set_vector(zero_float3());
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(texcoord->output("UV"), mapping->input("Location"));
    graph->connect(texcoord->output("Generated"), mapping->input("Rotation"));
    graph->connect(mapping->output("Vector"), noise->input("Vector"));
    graph->connect(noise->output("Color"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    graph->finalize(scene.get(), false, false);
    EXPECT_TRUE(graph_has_node_type<MappingNode>(graph.get()));
  }
}

TEST_F(BevelMappingOptTest, ConstantParamAffineLoweringAndStockIdentity)
{
  auto make_mapping_graph = [](const NodeMappingType mtype, const bool link_scale) {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();
    TextureCoordinateNode *texcoord = graph->create_node<TextureCoordinateNode>();
    MappingNode *mapping = graph->create_node<MappingNode>();
    mapping->set_mapping_type(mtype);
    mapping->set_location(make_float3(0.25f, -0.5f, 1.0f));
    mapping->set_rotation(make_float3(0.1f, 0.2f, 0.3f));
    mapping->set_scale(make_float3(2.0f, 3.0f, 0.5f));
    if (link_scale) {
      graph->connect(texcoord->output("Generated"), mapping->input("Scale"));
    }
    NoiseTextureNode *noise = graph->create_node<NoiseTextureNode>();
    DiffuseBsdfNode *bsdf = graph->create_node<DiffuseBsdfNode>();

    graph->connect(texcoord->output("UV"), mapping->input("Vector"));
    graph->connect(mapping->output("Vector"), noise->input("Vector"));
    graph->connect(noise->output("Color"), bsdf->input("Color"));
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));
    return graph;
  };

  /* Bevel ON: constant-param POINT / TEXTURE / VECTOR lower to NODE_TEXTURE_MAPPING without
   * emitting NODE_MAPPING. */
  init_scene(true);
  for (const NodeMappingType mtype :
       {NODE_MAPPING_TYPE_POINT, NODE_MAPPING_TYPE_TEXTURE, NODE_MAPPING_TYPE_VECTOR})
  {
    compile_single_surface_graph(make_mapping_graph(mtype, /*link_scale=*/false));
    EXPECT_TRUE(svm_mask_has_node(scene->shader_manager.get(), NODE_TEXTURE_MAPPING))
        << "mtype=" << int(mtype);
    EXPECT_FALSE(svm_mask_has_node(scene->shader_manager.get(), NODE_MAPPING))
        << "mtype=" << int(mtype);
  }

  /* Bevel ON: NORMAL and linked transform parameters MUST stay NODE_MAPPING. */
  compile_single_surface_graph(make_mapping_graph(NODE_MAPPING_TYPE_NORMAL, false));
  EXPECT_TRUE(svm_mask_has_node(scene->shader_manager.get(), NODE_MAPPING));

  compile_single_surface_graph(make_mapping_graph(NODE_MAPPING_TYPE_POINT, /*link_scale=*/true));
  EXPECT_TRUE(svm_mask_has_node(scene->shader_manager.get(), NODE_MAPPING));

  /* Stock mode (`bevel_enabled == false`): non-identity MappingNode MUST stay NODE_MAPPING. */
  init_scene(false);
  compile_single_surface_graph(make_mapping_graph(NODE_MAPPING_TYPE_POINT, false));
  EXPECT_TRUE(svm_mask_has_node(scene->shader_manager.get(), NODE_MAPPING));
  EXPECT_FALSE(svm_mask_has_node(scene->shader_manager.get(), NODE_TEXTURE_MAPPING));
}

CCL_NAMESPACE_END
