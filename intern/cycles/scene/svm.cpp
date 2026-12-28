/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <functional>

#include "device/device.h"

#include "scene/background.h"
#include "scene/bake.h"
#include "scene/camera.h"
/* BEVEL: BV-DISP begin */
#include "scene/bevel_displacement.h"
/* BEVEL: BV-DISP end */
/* BEVEL: BV-LOOKDEV-CLAY begin */
#include "scene/integrator.h"
/* BEVEL: BV-LOOKDEV-CLAY end */
#include "scene/light.h"
#include "scene/mesh.h"
/* BEVEL: BV-LOOKDEV-CLAY begin */
#include "scene/object.h"
/* BEVEL: BV-LOOKDEV-CLAY end */
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/stats.h"
#include "scene/svm.h"

/* BEVEL: BV-LOOKDEV-CLAY begin */
#include "kernel/bevel_shader_flags.h"
/* BEVEL: BV-LOOKDEV-CLAY end */
#include "kernel/svm/node_types.h"

#include "util/log.h"
#include "util/map.h"
#include "util/math_float3.h"
#include "util/progress.h"
#include "util/queue.h"
/* BEVEL: BV-LOOKDEV-CLAY begin */
#include "util/set.h"
/* BEVEL: BV-LOOKDEV-CLAY end */
#include "util/task.h"

CCL_NAMESPACE_BEGIN

/* BEVEL: BV-INDIRECT-DETAIL-BYPASS begin */
static inline bool bevel_device_type_supports_indirect_detail_bypass(const DeviceType type)
{
  return type == DEVICE_CPU || type == DEVICE_CUDA || type == DEVICE_OPTIX;
}

static inline bool bevel_device_supports_indirect_detail_bypass(const Device *dev)
{
  if (dev == nullptr) {
    return true;
  }
  if (bevel_device_type_supports_indirect_detail_bypass(dev->info.type)) {
    return true;
  }
  if (dev->info.type == DEVICE_MULTI) {
    if (dev->info.multi_devices.empty()) {
      return false;
    }
    for (const DeviceInfo &sub : dev->info.multi_devices) {
      if (!bevel_device_type_supports_indirect_detail_bypass(sub.type)) {
        return false;
      }
    }
    return true;
  }
  return false;
}

bool bevel_indirect_detail_bypass_enabled(const Scene *scene)
{
  if (scene == nullptr || scene->integrator == nullptr ||
      !scene->integrator->get_bevel_enabled() || scene->shader_manager == nullptr ||
      scene->shader_manager->use_osl() ||
      (scene->camera != nullptr &&
       (scene->camera->get_camera_type() == CAMERA_CUSTOM || !scene->camera->script_name.empty())) ||
      (scene->bake_manager != nullptr && scene->bake_manager->get_baking()))
  {
    return false;
  }
  const char *enable_env = std::getenv("BEVEL_ENABLE_INDIRECT_DETAIL_BYPASS");
  if (enable_env == nullptr || std::strcmp(enable_env, "1") != 0) {
    return false;
  }
  return bevel_device_supports_indirect_detail_bypass(scene->device);
}
/* BEVEL: BV-INDIRECT-DETAIL-BYPASS end */

/* Shader Manager */

SVMShaderManager::SVMShaderManager() = default;

SVMShaderManager::~SVMShaderManager() = default;

/* BEVEL: BV-SVM-OPT begin */
/* Tight worst-case upper bound on the number of `ShaderClosure` slots a single `PrincipledBsdfNode`
 * can allocate at runtime (`kernel/svm/closure.h`).
 * Worst-case all-lobes-active = 12, Dielectric PBR = 3, Metal = 2, Matte = 1, Skin = 5.
 * Never undercounts: linked inputs are conservatively treated as active and non-full. */
static int bevel_count_principled_closures(PrincipledBsdfNode *p)
{
  if (p == nullptr) {
    return 12;
  }

  auto has_nonzero = [p](const char *name) -> bool {
    ShaderInput *in = p->input(name);
    if (in == nullptr || in->link != nullptr) {
      return true;
    }
    return p->get_float(in->socket_type) >= CLOSURE_WEIGHT_CUTOFF;
  };

  int c = 0;

  /* Transparency (Alpha < 1 or linked): 1 slot (`bsdf_transparent_setup`). */
  ShaderInput *alpha_in = p->input("Alpha");
  if (alpha_in == nullptr || alpha_in->link != nullptr || p->get_alpha() < 1.0f) {
    c += 1;
  }

  /* Sheen: 1 slot (`bsdf_sheen_setup`). */
  if (has_nonzero("Sheen Weight")) {
    c += 1;
  }

  /* Coat: 1 slot (`bsdf_coat_setup`). */
  if (has_nonzero("Coat Weight")) {
    c += 1;
  }

  /* Metallic: 2 slots (`MicrofacetBsdf` + `FresnelF82Tint`). */
  ShaderInput *metallic_in = p->input("Metallic");
  const bool full_metal = (metallic_in != nullptr && metallic_in->link == nullptr &&
                           p->get_metallic() >= 1.0f);
  if (has_nonzero("Metallic")) {
    c += 2;
  }

  /* Transmission (only reachable when `!full_metal`): 2 slots (`MicrofacetBsdf` + `Fresnel` or
   * thin-glass reflection + transmission). */
  ShaderInput *tx_in = p->input("Transmission Weight");
  const bool full_tx = (tx_in != nullptr && tx_in->link == nullptr &&
                        p->get_transmission_weight() >= 1.0f);
  if (!full_metal && has_nonzero("Transmission Weight")) {
    c += 2;
  }

  /* Specular / Subsurface / Diffuse (only reachable when `!full_metal && !full_tx`). */
  if (!full_metal && !full_tx) {
    ShaderInput *spec_in = p->input("Specular IOR Level");
    ShaderInput *ior_in = p->input("IOR");
    ShaderInput *tf_in = p->input("Thin Film Thickness");
    const bool no_spec =
        ((spec_in != nullptr && spec_in->link == nullptr &&
          p->get_specular_ior_level() <= 0.0f) ||
         (ior_in != nullptr && ior_in->link == nullptr && p->get_ior() == 1.0f &&
          spec_in != nullptr && spec_in->link == nullptr)) &&
        (tf_in != nullptr && tf_in->link == nullptr &&
         p->get_thin_film_thickness() <= THINFILM_THICKNESS_CUTOFF);
    if (!no_spec) {
      c += 2;
    }

    ShaderInput *sss_in = p->input("Subsurface Weight");
    const bool full_sss = (sss_in != nullptr && sss_in->link == nullptr &&
                           p->get_subsurface_weight() >= 1.0f);
    if (has_nonzero("Subsurface Weight")) {
      c += 2;
    }

    if (!full_sss) {
      c += 1;
    }
  }

  return max(c, 1);
}
/* BEVEL: BV-SVM-OPT end */

/* BEVEL: Phase 7B begin */
static int bevel_count_surface_closures_node(ShaderNode *node,
                                             unordered_map<const ShaderNode *, int> &memo,
                                             unordered_set<const ShaderNode *> &visiting)
{
  if (node == nullptr) {
    return 0;
  }
  const auto memo_it = memo.find(node);
  if (memo_it != memo.end()) {
    return memo_it->second;
  }
  if (!visiting.insert(node).second) {
    return 0;
  }

  int count = 0;
  const ClosureType closure_type = node->get_closure_type();
  if (closure_type != CLOSURE_NONE_ID) {
    if (!CLOSURE_IS_VOLUME(closure_type)) {
      if (CLOSURE_IS_BSSRDF(closure_type) || closure_type == CLOSURE_BSDF_DIFFUSE_RAMP_ID ||
          closure_type == CLOSURE_BSDF_PHONG_RAMP_ID)
      {
        count = 3;
      }
      else if (CLOSURE_IS_BSDF_MULTISCATTER(closure_type)) {
        count = 2;
      }
      else if (CLOSURE_IS_PRINCIPLED(closure_type)) {
        /* BEVEL: BV-SVM-OPT begin */
        count = bevel_count_principled_closures(static_cast<PrincipledBsdfNode *>(node));
        /* BEVEL: BV-SVM-OPT end */
      }
      else if (closure_type == CLOSURE_BSDF_PHYSICAL_CONDUCTOR ||
               closure_type == CLOSURE_BSDF_F82_CONDUCTOR ||
               closure_type == CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID ||
               closure_type == CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID ||
               closure_type == CLOSURE_BSDF_HAIR_CHIANG_ID ||
               closure_type == CLOSURE_BSDF_HAIR_HUANG_ID)
      {
        count = 2;
      }
      else {
        count = 1;
      }
    }
  }
  else {
    /* Recursively sum `AddClosureNode` / `MixClosureNode` (and any other closure-combining node)
     * branches without deduplicating DAG-shared subgraphs. */
    for (ShaderInput *in : node->inputs) {
      if (in->type() == SocketType::CLOSURE && in->link != nullptr &&
          in->link->parent != nullptr)
      {
        count = min(
            MAX_CLOSURE,
            count + bevel_count_surface_closures_node(in->link->parent, memo, visiting));
      }
    }
  }

  visiting.erase(node);
  memo.emplace(node, count);
  return count;
}

/* Count worst-case surface closure slots reachable from the Surface output WITHOUT counting
 * CLOSURE_IS_VOLUME nodes (avoiding `ShaderGraph::get_num_closures()`'s `MAX_VOLUME_STACK_SIZE`
 * inflation on surface shaders). Recursively sums `AddClosureNode` / `MixClosureNode` branches
 * with memoization so DAG-shared closure subgraphs are NOT undercounted.
 * Non-static linkage allows direct regression testing in `bevel_cuda_spec_test.cpp`. */
int bevel_count_surface_closures(Shader *shader)
{
  if (shader == nullptr || !shader->reference_count() || !shader->has_surface ||
      shader->graph == nullptr)
  {
    return 0;
  }

  ShaderNode *output = shader->graph->output();
  if (output == nullptr) {
    return 0;
  }
  ShaderInput *surface_in = output->input("Surface");
  if (surface_in == nullptr || surface_in->link == nullptr ||
      surface_in->link->parent == nullptr)
  {
    return 0;
  }

  unordered_map<const ShaderNode *, int> memo;
  unordered_set<const ShaderNode *> visiting;
  return bevel_count_surface_closures_node(surface_in->link->parent, memo, visiting);
}

static bool bevel_shader_has_surface_emission(const Shader *shader)
{
  if (shader == nullptr || shader->graph == nullptr) {
    return false;
  }
  for (ShaderNode *node : shader->graph->nodes) {
    if (node != nullptr && node->has_surface_emission()) {
      return true;
    }
  }
  return false;
}
/* BEVEL: Phase 7B end */

/* BEVEL: BV-LOOKDEV-CLAY begin */
static bool bevel_viewport_lookdev_allowed(const Scene *scene)
{
  return scene != nullptr && scene->integrator != nullptr &&
         scene->integrator->get_bevel_enabled() && !scene->params.background;
}

static void bevel_compile_single_lookdev_surface(Scene *scene,
                                                 Progress &progress,
                                                 unique_ptr<ShaderGraph> graph,
                                                 const char *name,
                                                 array<int> &out_surface_nodes,
                                                 BevelShaderSpecStats *out_spec_stats)
{
  out_surface_nodes.clear();
  if (!graph) {
    return;
  }
  graph->finalize(scene, false, false);

  Shader temp_shader;
  temp_shader.name = ustring(name);
  temp_shader.set_graph(std::move(graph));
  temp_shader.has_surface = true;
  temp_shader.has_volume = false;
  temp_shader.has_displacement = false;
  temp_shader.has_bump_from_displacement = false;
  temp_shader.reference();

  array<int> full_nodes;
  SVMCompiler compiler(scene, progress);
  compiler.background = false;
  /* BEVEL: Phase 7B begin */
  compiler.bevel_set_spec_stats(out_spec_stats);
  /* BEVEL: Phase 7B end */
  compiler.compile(&temp_shader, full_nodes, 0, nullptr);
  /* BEVEL: Phase 7B begin */
  if (out_spec_stats != nullptr) {
    out_spec_stats->max_surface_closures = max(out_spec_stats->max_surface_closures,
                                               bevel_count_surface_closures(&temp_shader));
  }
  /* BEVEL: Phase 7B end */

  temp_shader.dereference();

  const int jump_node_size = 1 + int(sizeof(SVMNodeShaderJump) / sizeof(int));
  if (full_nodes.size() <= jump_node_size) {
    return;
  }
  const SVMNodeShaderJump *jump = reinterpret_cast<const SVMNodeShaderJump *>(&full_nodes[1]);
  const int surf_begin = jump->offset_surface;
  const int surf_end = jump->offset_volume;
  if (surf_begin < jump_node_size || surf_end <= surf_begin || surf_end > int(full_nodes.size()))
  {
    return;
  }
  const int surf_len = surf_end - surf_begin;
  out_surface_nodes.resize(surf_len);
  std::copy_n(&full_nodes[surf_begin], surf_len, out_surface_nodes.data());
}

void SVMShaderManager::bevel_reset_lookdev_cache()
{
  bevel_clay_surface_offset_ = -1;
  bevel_wireframe_surface_offset_ = -1;
  bevel_orig_surface_offsets_.clear();
  bevel_orig_shader_flags_.clear();
  bevel_orig_shader_pad2_.clear();
}

bool SVMShaderManager::bevel_can_fast_swap_lookdev(const Scene *scene,
                                                   const DeviceScene *dscene) const
{
  if (!bevel_viewport_lookdev_allowed(scene) || dscene == nullptr) {
    return false;
  }
  const size_t num_shaders = scene->shaders.size();
  if (num_shaders == 0 || bevel_clay_surface_offset_ < 0 || bevel_wireframe_surface_offset_ < 0) {
    return false;
  }
  if (bevel_orig_surface_offsets_.size() != num_shaders ||
      bevel_orig_shader_flags_.size() != num_shaders ||
      bevel_orig_shader_pad2_.size() != num_shaders)
  {
    return false;
  }
  if (dscene->shaders.size() != num_shaders) {
    return false;
  }
  const int jump_node_size = 1 + int(sizeof(SVMNodeShaderJump) / sizeof(int));
  if (dscene->svm_nodes.size() < num_shaders * size_t(jump_node_size)) {
    return false;
  }
  if (size_t(bevel_clay_surface_offset_) >= dscene->svm_nodes.size() ||
      size_t(bevel_wireframe_surface_offset_) >= dscene->svm_nodes.size())
  {
    return false;
  }
  return true;
}

void SVMShaderManager::bevel_compile_lookdev_tail_programs(Scene *scene,
                                                           Progress &progress,
                                                           array<int> &out_clay_nodes,
                                                           array<int> &out_wireframe_nodes,
                                                           BevelShaderSpecStats *out_spec_stats)
{
  /* Tail program 1: Neutral matte clay (Diffuse BSDF color=(0.55, 0.55, 0.55), roughness=0.35). */
  {
    unique_ptr<ShaderGraph> clay_graph = make_unique<ShaderGraph>();
    DiffuseBsdfNode *diffuse = clay_graph->create_node<DiffuseBsdfNode>();
    diffuse->set_color(make_float3(0.55f, 0.55f, 0.55f));
    diffuse->set_roughness(0.35f);
    clay_graph->connect(diffuse->output("BSDF"), clay_graph->output()->input("Surface"));
    bevel_compile_single_lookdev_surface(scene,
                                         progress,
                                         std::move(clay_graph),
                                         "bevel_lookdev_clay",
                                         out_clay_nodes,
                                         out_spec_stats);
  }

  /* Tail program 2: Clay + crisp 1.5 px wireframe edges (Wireframe -> MixColor -> Diffuse BSDF). */
  {
    unique_ptr<ShaderGraph> wire_graph = make_unique<ShaderGraph>();
    WireframeNode *wire = wire_graph->create_node<WireframeNode>();
    wire->set_size(1.5f);
    wire->set_use_pixel_size(true);
    MixColorNode *mix = wire_graph->create_node<MixColorNode>();
    mix->set_blend_type(NODE_MIX_BLEND);
    mix->set_use_clamp(true);
    mix->set_a(make_float3(0.55f, 0.55f, 0.55f));
    mix->set_b(make_float3(0.08f, 0.08f, 0.08f));
    DiffuseBsdfNode *diffuse = wire_graph->create_node<DiffuseBsdfNode>();
    diffuse->set_roughness(0.35f);
    wire_graph->connect(wire->output("Fac"), mix->input("Factor"));
    wire_graph->connect(mix->output("Result"), diffuse->input("Color"));
    wire_graph->connect(diffuse->output("BSDF"), wire_graph->output()->input("Surface"));
    bevel_compile_single_lookdev_surface(scene,
                                         progress,
                                         std::move(wire_graph),
                                         "bevel_lookdev_wireframe",
                                         out_wireframe_nodes,
                                         out_spec_stats);
  }

  /* Ensure CUDA NVRTC specialization keeps both Diffuse and Oren-Nayar (roughness = 0.35 > 0). */
  bevel_record_closure_type(CLOSURE_BSDF_DIFFUSE_ID);
  bevel_record_closure_type(CLOSURE_BSDF_OREN_NAYAR_ID);
}

void SVMShaderManager::bevel_apply_lookdev_override_in_place(Scene *scene, DeviceScene *dscene)
{
  const size_t num_shaders = scene->shaders.size();
  if (num_shaders == 0 || bevel_orig_surface_offsets_.size() != num_shaders ||
      bevel_orig_shader_flags_.size() != num_shaders ||
      bevel_orig_shader_pad2_.size() != num_shaders || dscene->shaders.size() != num_shaders)
  {
    return;
  }

  const BevelLookdevOverride effective_mode =
      bevel_viewport_lookdev_allowed(scene) ? bevel_lookdev_override_ : BEVEL_LOOKDEV_OFF;

  const int jump_node_size = 1 + int(sizeof(SVMNodeShaderJump) / sizeof(int));
  if (dscene->svm_nodes.size() < num_shaders * size_t(jump_node_size)) {
    return;
  }

  int *svm_nodes = dscene->svm_nodes.data();
  KernelShader *kshaders = dscene->shaders.data();

  unordered_set<const Shader *> light_shaders;
  const Shader *bg_shader = nullptr;
  if (effective_mode != BEVEL_LOOKDEV_OFF) {
    if (scene->background != nullptr) {
      bg_shader = scene->background->get_shader(scene);
    }
    for (const Geometry *geom : scene->geometry) {
      if (geom != nullptr && geom->is_light()) {
        const Light *light = static_cast<const Light *>(geom);
        if (const Shader *ls = light->get_shader()) {
          light_shaders.insert(ls);
        }
        for (const Node *node : geom->get_used_shaders()) {
          if (node != nullptr) {
            light_shaders.insert(static_cast<const Shader *>(node));
          }
        }
      }
    }
    for (const Object *obj : scene->objects) {
      if (obj != nullptr && obj->get_geometry() != nullptr && obj->get_geometry()->is_light()) {
        const Light *light = static_cast<const Light *>(obj->get_geometry());
        if (const Shader *ls = light->get_shader()) {
          light_shaders.insert(ls);
        }
      }
    }
  }

  const int target_offset = (effective_mode == BEVEL_LOOKDEV_CLAY_WIREFRAME) ?
                                bevel_wireframe_surface_offset_ :
                                bevel_clay_surface_offset_;
  const uint clear_flags_mask = SD_HAS_TRANSPARENT_SHADOW | SD_BEVEL_HAS_SURFACE_TRANSPARENT |
                                SD_HAS_BUMP | SD_HAS_RAYTRACE | SD_HAS_BSSRDF_BUMP;
  const uint16_t clear_bevel_flags_mask = static_cast<uint16_t>(
      BEVEL_SHADER_FLAG_ARCH_GLASS | BEVEL_SHADER_FLAG_ROUGH_GLASS |
      BEVEL_SHADER_FLAG_ROUND_EDGES);

  bool has_transparent_shadow = false;
  for (size_t i = 0; i < num_shaders; ++i) {
    const Shader *shader = scene->shaders[i];
    const int base = int(shader->id) * jump_node_size;
    SVMNodeShaderJump *jump = reinterpret_cast<SVMNodeShaderJump *>(&svm_nodes[base + 1]);

    bool should_override = false;
    if (effective_mode != BEVEL_LOOKDEV_OFF && target_offset >= 0 && shader != nullptr) {
      const bool is_protected =
          (shader == bg_shader) || (shader == scene->default_background) ||
          (shader == scene->default_light) || (shader == scene->default_empty) ||
          (shader == scene->default_gsplat) || light_shaders.contains(shader) ||
          !is_zero(shader->emission_estimate) ||
          (shader->emission_sampling != EMISSION_SAMPLING_NONE) ||
          (shader->has_volume_connected && !shader->has_surface) || !shader->has_surface;

      const bool is_preserved_glass =
          (effective_mode == BEVEL_LOOKDEV_CLAY_PRESERVE_GLASS) &&
          (shader->bevel_has_lookdev_transparency || shader->bevel_has_glass ||
           shader->bevel_is_arch_glass || shader->bevel_has_rough_glass);

      should_override = !is_protected && !is_preserved_glass;
    }

    if (should_override) {
      jump->offset_surface = target_offset;
      kshaders[i].flags = bevel_orig_shader_flags_[i] & ~clear_flags_mask;
      const uint32_t orig_meta = static_cast<uint32_t>(bevel_orig_shader_pad2_[i]);
      const uint16_t masked_bevel_flags = static_cast<uint16_t>(
          bevel_shader_unpack_flags(orig_meta) & ~clear_bevel_flags_mask);
      kshaders[i].pad2 = static_cast<int>(
          bevel_shader_pack_meta(masked_bevel_flags, bevel_shader_unpack_priority(orig_meta)));
    }
    else {
      jump->offset_surface = bevel_orig_surface_offsets_[i];
      kshaders[i].flags = bevel_orig_shader_flags_[i];
      kshaders[i].pad2 = bevel_orig_shader_pad2_[i];
    }

    has_transparent_shadow |= (kshaders[i].flags & SD_HAS_TRANSPARENT_SHADOW) != 0;
  }

  dscene->data.integrator.transparent_shadows = has_transparent_shadow;
}
/* BEVEL: BV-LOOKDEV-CLAY end */

void SVMShaderManager::device_update_shader(Scene *scene,
                                            Shader *shader,
                                            Progress &progress,
                                            array<int> *svm_nodes,
                                            BevelShaderSpecStats *spec_stats)
{
  if (progress.get_cancel()) {
    return;
  }
  assert(shader->graph);

  SVMCompiler::Summary summary;
  SVMCompiler compiler(scene, progress);
  compiler.background = (shader == scene->background->get_shader(scene));
  /* BEVEL: Phase 7B begin */
  compiler.bevel_set_spec_stats(spec_stats);
  /* BEVEL: Phase 7B end */
  compiler.compile(shader, *svm_nodes, 0, &summary);
  /* BEVEL: Phase 7B begin */
  if (spec_stats != nullptr) {
    spec_stats->max_surface_closures = bevel_count_surface_closures(shader);
  }
  /* BEVEL: Phase 7B end */

  LOG_DEBUG << "Compilation summary:\n"
            << "Shader name: " << shader->name << "\n"
            << summary.full_report();
}

void SVMShaderManager::device_update_specific(Device *device,
                                              DeviceScene *dscene,
                                              Scene *scene,
                                              Progress &progress)
{
  if (!need_update()) {
    return;
  }

  /* BEVEL: BV-LOOKDEV-CLAY begin */
  /* Fast-path (`< 0.2 ms`): only the lookdev override enum changed in Bevel viewport mode and
   * the jump-table + clay/wireframe tail programs are already compiled. Patch in-place and
   * tag only `dscene->svm_nodes` & `dscene->shaders` modified for minimal HtoD upload. */
  if (update_flags == SHADER_LOOKDEV_OVERRIDE && bevel_can_fast_swap_lookdev(scene, dscene)) {
    const double fast_start = time_dt();
    bevel_apply_lookdev_override_in_place(scene, dscene);
    dscene->svm_nodes.tag_modified();
    dscene->shaders.tag_modified();
    ++bevel_lookdev_fast_swaps_;
    update_flags = UPDATE_NONE;
    LOG_INFO << "Bevel Lookdev Clay fast-swap applied (mode=" << int(bevel_lookdev_override_)
             << ", " << scene->shaders.size() << " shaders) in "
             << (time_dt() - fast_start) * 1000.0 << " ms.";
    return;
  }
  /* BEVEL: BV-LOOKDEV-CLAY end */

  const scoped_callback_timer timer([scene](double time) {
    if (scene->update_stats) {
      scene->update_stats->svm.times.add_entry({"device_update", time});
    }
  });

  const int num_shaders = scene->shaders.size();

  LOG_INFO << "Total " << num_shaders << " shaders.";

  const double start_time = time_dt();

  /* test if we need to update */
  device_free(device, dscene, scene);

  /* BEVEL: Phase 5A begin */
  bevel_reset_spec_masks();
  /* BEVEL: Phase 5A end */

  /* Build all shaders. */
  TaskPool task_pool;
  vector<array<int>> shader_svm_nodes(num_shaders);
  /* BEVEL: Phase 7B begin */
  vector<BevelShaderSpecStats> shader_spec_stats(num_shaders);
  /* BEVEL: Phase 7B end */
  for (int i = 0; i < num_shaders; i++) {
    task_pool.push([this, scene, &progress, &shader_svm_nodes, &shader_spec_stats, i] {
      device_update_shader(
          scene, scene->shaders[i], progress, &shader_svm_nodes[i], &shader_spec_stats[i]);
    });
  }
  task_pool.wait_work();

  if (progress.get_cancel()) {
    return;
  }

  /* BEVEL: BV-LOOKDEV-CLAY begin */
  /* In Bevel viewport mode only, compile two tiny constant tail programs (Clay + Wireframe)
   * BEFORE marking spec masks recorded so NVRTC specialization retains Diffuse/Oren-Nayar and
   * `NODE_WIREFRAME`/`NODE_MIX_COLOR`. Stock mode and F12 background renders append 0 nodes. */
  array<int> bevel_clay_tail_nodes;
  array<int> bevel_wireframe_tail_nodes;
  /* BEVEL: Phase 7B begin */
  BevelShaderSpecStats lookdev_spec_stats;
  /* BEVEL: Phase 7B end */
  const bool bevel_append_lookdev_tails = bevel_viewport_lookdev_allowed(scene);
  if (bevel_append_lookdev_tails) {
    bevel_compile_lookdev_tail_programs(
        scene, progress, bevel_clay_tail_nodes, bevel_wireframe_tail_nodes, &lookdev_spec_stats);
  }
  /* BEVEL: BV-LOOKDEV-CLAY end */

  /* BEVEL: Phase 7B begin */
  /* Deterministic single-threaded reduction of per-shader SVM masks, peak stacks, and surface
   * closure counts into the 4 CUDA specialization slots (SHADOW, SURFACE, LIGHT_BG, VOLUME). */
  {
    unordered_set<const Shader *> light_shaders;
    const Shader *bg_shader = (scene->background != nullptr) ?
                                  scene->background->get_shader(scene) :
                                  nullptr;
    for (const Geometry *geom : scene->geometry) {
      if (geom != nullptr && geom->is_light()) {
        const Light *light = static_cast<const Light *>(geom);
        if (const Shader *ls = light->get_shader()) {
          light_shaders.insert(ls);
        }
        for (const Node *node : geom->get_used_shaders()) {
          if (node != nullptr) {
            light_shaders.insert(static_cast<const Shader *>(node));
          }
        }
      }
    }
    for (const Object *obj : scene->objects) {
      if (obj != nullptr && obj->get_geometry() != nullptr && obj->get_geometry()->is_light()) {
        const Light *light = static_cast<const Light *>(obj->get_geometry());
        if (const Shader *ls = light->get_shader()) {
          light_shaders.insert(ls);
        }
      }
    }

    const uint64_t forced_lo = (1ULL << uint64_t(NODE_END)) | (1ULL << uint64_t(NODE_SHADER_JUMP));
    uint64_t slot_lo[BEVEL_SPEC_NUM_SLOTS] = {forced_lo, forced_lo, forced_lo, forced_lo};
    uint64_t slot_hi[BEVEL_SPEC_NUM_SLOTS] = {0ULL, 0ULL, 0ULL, 0ULL};
    int slot_peak_stack[BEVEL_SPEC_NUM_SLOTS] = {0, 0, 0, 0};
    int max_surface_closures = 0;

    for (int i = 0; i < num_shaders; i++) {
      const Shader *shader = scene->shaders[i];
      if (shader == nullptr) {
        continue;
      }
      const bool is_bg_or_default_light = (shader == bg_shader) ||
                                          (shader == scene->default_background) ||
                                          (shader == scene->default_light);
      if (!shader->reference_count() && !is_bg_or_default_light) {
        continue;
      }

      const BevelShaderSpecStats &st = shader_spec_stats[i];

      /* SLOT_SURFACE: all referenced surface (+ bump) shaders. */
      slot_lo[BEVEL_SPEC_SLOT_SURFACE] |= st.surface_svm_lo;
      slot_hi[BEVEL_SPEC_SLOT_SURFACE] |= st.surface_svm_hi;
      slot_peak_stack[BEVEL_SPEC_SLOT_SURFACE] = max(slot_peak_stack[BEVEL_SPEC_SLOT_SURFACE],
                                                     st.peak_stack_surface);
      max_surface_closures = max(max_surface_closures, st.max_surface_closures);

      /* SLOT_SHADOW: transparent-shadow surface shaders (and volume shaders with a surface
       * shell, which evaluate surface in `integrate_transparent_surface_shadow`) + volume
       * shaders. */
      const bool has_shadow_surface =
          ((shader->has_surface_transparent || shader->bevel_is_arch_glass) &&
           shader->get_use_transparent_shadow()) ||
          (shader->has_volume && shader->has_surface);
      if (has_shadow_surface) {
        slot_lo[BEVEL_SPEC_SLOT_SHADOW] |= st.surface_svm_lo;
        slot_hi[BEVEL_SPEC_SLOT_SHADOW] |= st.surface_svm_hi;
        slot_peak_stack[BEVEL_SPEC_SLOT_SHADOW] = max(slot_peak_stack[BEVEL_SPEC_SLOT_SHADOW],
                                                      st.peak_stack_surface);
      }
      if (shader->has_volume) {
        slot_lo[BEVEL_SPEC_SLOT_SHADOW] |= st.volume_svm_lo;
        slot_hi[BEVEL_SPEC_SLOT_SHADOW] |= st.volume_svm_hi;
        slot_peak_stack[BEVEL_SPEC_SLOT_SHADOW] = max(slot_peak_stack[BEVEL_SPEC_SLOT_SHADOW],
                                                      st.peak_stack_volume);
      }

      /* SLOT_LIGHT_BG: background, default background/light, all light shaders, and all
       * emissive mesh shaders. */
      const bool is_light_or_emissive = is_bg_or_default_light || light_shaders.contains(shader) ||
                                        bevel_shader_has_surface_emission(shader) ||
                                        !is_zero(shader->emission_estimate) ||
                                        (shader->emission_sampling != EMISSION_SAMPLING_NONE) ||
                                        st.used_emission_node;
      if (is_light_or_emissive) {
        slot_lo[BEVEL_SPEC_SLOT_LIGHT_BG] |= st.surface_svm_lo;
        slot_hi[BEVEL_SPEC_SLOT_LIGHT_BG] |= st.surface_svm_hi;
        slot_peak_stack[BEVEL_SPEC_SLOT_LIGHT_BG] = max(slot_peak_stack[BEVEL_SPEC_SLOT_LIGHT_BG],
                                                        st.peak_stack_surface);
      }

      /* SLOT_VOLUME: all volume shaders. */
      if (shader->has_volume) {
        slot_lo[BEVEL_SPEC_SLOT_VOLUME] |= st.volume_svm_lo;
        slot_hi[BEVEL_SPEC_SLOT_VOLUME] |= st.volume_svm_hi;
        slot_peak_stack[BEVEL_SPEC_SLOT_VOLUME] = max(slot_peak_stack[BEVEL_SPEC_SLOT_VOLUME],
                                                      st.peak_stack_volume);
      }
    }

    /* Fold lookdev clay/wireframe tail SVM nodes & peak stack into SLOT_SURFACE when compiled. */
    if (bevel_append_lookdev_tails) {
      slot_lo[BEVEL_SPEC_SLOT_SURFACE] |= lookdev_spec_stats.surface_svm_lo;
      slot_hi[BEVEL_SPEC_SLOT_SURFACE] |= lookdev_spec_stats.surface_svm_hi;
      slot_peak_stack[BEVEL_SPEC_SLOT_SURFACE] = max(slot_peak_stack[BEVEL_SPEC_SLOT_SURFACE],
                                                     lookdev_spec_stats.peak_stack_surface);
      max_surface_closures = max(max_surface_closures, lookdev_spec_stats.max_surface_closures);
    }

    for (int s = 0; s < BEVEL_SPEC_NUM_SLOTS; ++s) {
      bevel_set_slot_spec_data(s, slot_lo[s], slot_hi[s], slot_peak_stack[s]);
    }
    bevel_set_max_surface_closures(max_surface_closures);
  }
  /* BEVEL: Phase 7B end */

  /* BEVEL: Phase 5A begin */
  bevel_mark_spec_masks_recorded();
  /* BEVEL: Phase 5A end */

  /* The global node list contains a jump table (one jump node per shader)
   * followed by the nodes of all shaders. */
  const int jump_node_size = 1 + sizeof(SVMNodeShaderJump) / sizeof(int);
  int svm_nodes_size = num_shaders * jump_node_size;
  for (int i = 0; i < num_shaders; i++) {
    /* Since we're not copying the local jump node, the size ends up lower. */
    svm_nodes_size += shader_svm_nodes[i].size() - jump_node_size;
  }
  /* BEVEL: BV-LOOKDEV-CLAY begin */
  const bool include_lookdev_tails = bevel_append_lookdev_tails &&
                                     !bevel_clay_tail_nodes.empty() &&
                                     !bevel_wireframe_tail_nodes.empty();
  if (include_lookdev_tails) {
    svm_nodes_size += int(bevel_clay_tail_nodes.size() + bevel_wireframe_tail_nodes.size());
    bevel_orig_surface_offsets_.resize(num_shaders);
  }
  /* BEVEL: BV-LOOKDEV-CLAY end */

  int *svm_nodes = dscene->svm_nodes.alloc(svm_nodes_size);

  int node_offset = num_shaders * jump_node_size;
  for (int i = 0; i < num_shaders; i++) {
    Shader *shader = scene->shaders[i];

    shader->clear_modified();
    if (shader->emission_sampling != EMISSION_SAMPLING_NONE) {
      scene->light_manager->tag_update(scene, LightManager::SHADER_COMPILED);
    }

    /* Update the global jump table.
     * Each compiled shader starts with a jump node that has offsets local
     * to the shader, so copy those and add the offset into the global node list. */
    const int base = shader->id * jump_node_size;
    const int orig_surface_offset = shader_svm_nodes[i][1] - jump_node_size + node_offset;
    svm_nodes[base + 0] = NODE_SHADER_JUMP;
    *reinterpret_cast<SVMNodeShaderJump *>(&svm_nodes[base + 1]) = SVMNodeShaderJump{
        .offset_surface = orig_surface_offset,
        .offset_volume = shader_svm_nodes[i][2] - jump_node_size + node_offset,
        .offset_displacement = shader_svm_nodes[i][3] - jump_node_size + node_offset};
    /* BEVEL: BV-LOOKDEV-CLAY begin */
    if (include_lookdev_tails) {
      bevel_orig_surface_offsets_[i] = orig_surface_offset;
    }
    /* BEVEL: BV-LOOKDEV-CLAY end */
    node_offset += shader_svm_nodes[i].size() - jump_node_size;
  }

  /* Copy the nodes of each shader into the correct location. */
  int *dst = svm_nodes + num_shaders * jump_node_size;
  for (int i = 0; i < num_shaders; i++) {
    const int shader_size = shader_svm_nodes[i].size() - jump_node_size;

    std::copy_n(&shader_svm_nodes[i][jump_node_size], shader_size, dst);
    dst += shader_size;
  }

  /* BEVEL: BV-LOOKDEV-CLAY begin */
  if (include_lookdev_tails) {
    bevel_clay_surface_offset_ = int(dst - svm_nodes);
    std::copy_n(bevel_clay_tail_nodes.data(), bevel_clay_tail_nodes.size(), dst);
    dst += bevel_clay_tail_nodes.size();

    bevel_wireframe_surface_offset_ = int(dst - svm_nodes);
    std::copy_n(bevel_wireframe_tail_nodes.data(), bevel_wireframe_tail_nodes.size(), dst);
    dst += bevel_wireframe_tail_nodes.size();
  }
  /* BEVEL: BV-LOOKDEV-CLAY end */

  if (progress.get_cancel()) {
    return;
  }

  device_update_common(device, dscene, scene, progress);

  /* BEVEL: BV-LOOKDEV-CLAY begin */
  if (include_lookdev_tails && dscene->shaders.size() == size_t(num_shaders)) {
    bevel_orig_shader_flags_.resize(num_shaders);
    bevel_orig_shader_pad2_.resize(num_shaders);
    const KernelShader *kshader = dscene->shaders.data();
    for (int i = 0; i < num_shaders; i++) {
      bevel_orig_shader_flags_[i] = kshader[i].flags;
      bevel_orig_shader_pad2_[i] = kshader[i].pad2;
    }
    if (bevel_lookdev_override_ != BEVEL_LOOKDEV_OFF) {
      bevel_apply_lookdev_override_in_place(scene, dscene);
    }
  }
  else {
    bevel_reset_lookdev_cache();
  }
  /* BEVEL: BV-LOOKDEV-CLAY end */

  update_flags = UPDATE_NONE;

  LOG_INFO << "Shader manager updated " << num_shaders << " shaders in " << time_dt() - start_time
           << " seconds.";
}

void SVMShaderManager::device_free(Device *device, DeviceScene *dscene, Scene *scene)
{
  device_free_common(device, dscene, scene);

  dscene->svm_nodes.free();

  /* BEVEL: BV-LOOKDEV-CLAY begin */
  bevel_reset_lookdev_cache();
  /* BEVEL: BV-LOOKDEV-CLAY end */
}

/* Graph Compiler */

SVMCompiler::SVMCompiler(Scene *scene, Progress &progress) : scene(scene), progress(progress)
{
  max_stack_use = 0;
  current_type = SHADER_TYPE_SURFACE;
  current_shader = nullptr;
  current_graph = nullptr;
  background = false;
  mix_weight_offset = SVM_STACK_INVALID;
  bump_state_offset = SVM_STACK_INVALID;
  compile_failed = false;
  /* BEVEL: Phase 7B begin */
  bevel_stats_ = nullptr;
  /* BEVEL: Phase 7B end */

  /* This struct has one entry for every node, in order of ShaderNodeType definition. */
  svm_node_types_used = (std::atomic_int *)&scene->dscene.data.svm_usage;
}

int SVMCompiler::stack_size(SocketType::Type type)
{
  int size = 0;

  switch (type) {
    case SocketType::FLOAT:
    case SocketType::INT:
      size = 1;
      break;
    case SocketType::COLOR:
    case SocketType::VECTOR:
    case SocketType::NORMAL:
    case SocketType::POINT:
      size = 3;
      break;
    case SocketType::CLOSURE:
      size = 0;
      break;
    default:
      assert(0);
      break;
  }

  return size;
}

int SVMCompiler::stack_size(const ShaderIO *io)
{
  const SocketType::Type type = io->type();
  const bool derivative = io->parent->need_derivatives();

  return derivative ? stack_size(type) * 3 : stack_size(type);
}

SVMStackOffset SVMCompiler::stack_find_offset(const int size)
{
  int offset = -1;

  /* find free space in stack & mark as used */
  for (int i = 0, num_unused = 0; i < SVM_STACK_SIZE; i++) {
    if (active_stack.users[i]) {
      num_unused = 0;
    }
    else {
      num_unused++;
    }

    if (num_unused == size) {
      offset = i + 1 - size;
      max_stack_use = max(i + 1, max_stack_use);
      /* BEVEL: Phase 7B begin */
      if (bevel_stats_ != nullptr) {
        if (current_type == SHADER_TYPE_SURFACE || current_type == SHADER_TYPE_BUMP) {
          bevel_stats_->peak_stack_surface = max(i + 1, bevel_stats_->peak_stack_surface);
        }
        else if (current_type == SHADER_TYPE_VOLUME) {
          bevel_stats_->peak_stack_volume = max(i + 1, bevel_stats_->peak_stack_volume);
        }
      }
      /* BEVEL: Phase 7B end */

      while (i >= offset) {
        active_stack.users[i--] = 1;
      }

      return offset;
    }
  }

  if (!compile_failed) {
    compile_failed = true;
    LOG_ERROR << "Shader graph: out of SVM stack space, shader \"" << current_shader->name
              << "\" too big.";
  }

  return 0;
}

SVMStackOffset SVMCompiler::stack_find_offset(const ShaderIO *io)
{
  return stack_find_offset(stack_size(io));
}

void SVMCompiler::stack_clear_offset(const ShaderIO *io, const SVMStackOffset offset)
{
  const int size = stack_size(io);

  for (int i = 0; i < size; i++) {
    active_stack.users[offset + i]--;
  }
}

SVMStackOffset SVMCompiler::stack_assign(ShaderInput *input)
{
  /* stack offset assign? */
  if (input->stack_offset == SVM_STACK_INVALID) {
    if (input->link) {
      /* linked to output -> use output offset */
      assert(input->link->stack_offset != SVM_STACK_INVALID);
      input->stack_offset = input->link->stack_offset;
    }
    else {
      ShaderNode *node = input->parent;

      /* not linked to output -> add nodes to load default value */
      input->stack_offset = stack_find_offset(input);

      if (input->type() == SocketType::FLOAT) {
        add_value_node(node, node->get_float(input->socket_type), input->stack_offset);
      }
      else if (input->type() == SocketType::INT) {
        add_value_node(
            node, __int_as_float(node->get_int(input->socket_type)), input->stack_offset);
      }
      else if (input->type() == SocketType::VECTOR || input->type() == SocketType::NORMAL ||
               input->type() == SocketType::POINT || input->type() == SocketType::COLOR)
      {
        add_value_node(node, node->get_float3(input->socket_type), input->stack_offset);
      }
      else { /* should not get called for closure */
        assert(0);
      }
    }
  }

  return input->stack_offset;
}

SVMStackOffset SVMCompiler::stack_assign(ShaderOutput *output)
{
  /* if no stack offset assigned yet, find one */
  if (output->stack_offset == SVM_STACK_INVALID) {
    output->stack_offset = stack_find_offset(output);
  }

  return output->stack_offset;
}

SVMInputInt SVMCompiler::input_int(const char *name)
{
  ShaderInput *input = current_node->input(name);
  SVMInputInt result = {input->parent->get_int(input->socket_type), SVM_STACK_INVALID};
  if (input->link) {
    result.offset = stack_assign(input);
  }
  return result;
}

SVMInputFloat SVMCompiler::input_float(const char *name)
{
  ShaderInput *input = current_node->input(name);
  if (input->link) {
    return SVMInputFloat{SVM_INPUT_STACK_OFFSET_MASK | uint(stack_assign(input))};
  }
  float default_value = input->parent->get_float(input->socket_type);
  /* Filter out NaN that would collide with SVM_INPUT_STACK_OFFSET_MASK. */
  if (!isfinite_safe(default_value)) {
    default_value = 0.0f;
  }
  return SVMInputFloat{__float_as_uint(default_value)};
}

SVMInputFloat3 SVMCompiler::input_float3(const char *name)
{
  ShaderInput *input = current_node->input(name);
  if (input->link) {
    return SVMInputFloat3{
        SVMInputFloat{SVM_INPUT_STACK_OFFSET_MASK | uint(stack_assign(input))}, {0}, {0}};
  }
  float3 default_value = input->parent->get_float3(input->socket_type);
  /* Filter out NaN that would collide with SVM_INPUT_STACK_OFFSET_MASK. */
  if (!isfinite_safe(default_value)) {
    default_value = zero_float3();
  }
  return SVMInputFloat3{
      {__float_as_uint(default_value.x)},
      {__float_as_uint(default_value.y)},
      {__float_as_uint(default_value.z)},
  };
}

SVMInputFloat3 SVMCompiler::input_float3_from_offset(const SVMStackOffset offset)
{
  return SVMInputFloat3{SVMInputFloat{SVM_INPUT_STACK_OFFSET_MASK | uint(offset)}, {0}, {0}};
}

SVMStackOffset SVMCompiler::input_link(const char *name)
{
  /* This is for sockets like normal which always expect a link. For the constant_folded_in we have
   * to write the value to the stack with another load and return a linked svm offset, as these
   * never store the default value in the SVMNode. */
  ShaderInput *input = current_node->input(name);
  /* Ensure input link is pushed to SVM before the node itself. */
  assert(!(current_node->added_to_svm && input->constant_folded_in && input->link == nullptr &&
           input->stack_offset == SVM_STACK_INVALID));
  return (input->link || input->constant_folded_in) ? stack_assign(input) : SVM_STACK_INVALID;
}

SVMStackOffset SVMCompiler::output(const char *name)
{
  ShaderOutput *shader_output = current_node->output(name);
  return output(shader_output);
}

SVMStackOffset SVMCompiler::output(ShaderOutput *shader_output)
{
  return (!shader_output->links.empty()) ? stack_assign(shader_output) : SVM_STACK_INVALID;
}

void SVMCompiler::stack_link(ShaderInput *input, ShaderOutput *output)
{
  if (output->stack_offset == SVM_STACK_INVALID) {
    assert(input->link);
    assert(stack_size(output->type()) == stack_size(input->link->type()));

    output->stack_offset = input->link->stack_offset;
    const int size = stack_size(output);

    for (int i = 0; i < size; i++) {
      active_stack.users[output->stack_offset + i]++;
    }
  }
}

bool SVMCompiler::is_sole_user(const ShaderNode *node,
                               const ShaderOutput *output,
                               const ShaderNodeSet &done)
{
  /* Check if the node is the only remaining user of the output, meaning the
   * output's stack space can be freed once the node is compiled. */

  /* optimization we should add: verify if in->parent is actually used */
  for (const ShaderInput *in : output->links) {
    if (in->parent != node && !done.contains(in->parent)) {
      return false;
    }
  }
  return true;
}

void SVMCompiler::stack_clear_users(ShaderNode *node, ShaderNodeSet &done)
{
  /* Possible minor optimization: If all nodes read all inputs before writing outputs,
   * the input stack space could be reused for the output and cache locality would be
   * improved. This was tried at some point but disabled, it would need careful validation
   * of stack assignment code and every SVM node implementation. It's not obvious if it's
   * worth it. */

  for (ShaderInput *input : node->inputs) {
    ShaderOutput *output = input->link;

    if (output && output->stack_offset != SVM_STACK_INVALID && is_sole_user(node, output, done)) {
      stack_clear_offset(output, output->stack_offset);
      output->stack_offset = SVM_STACK_INVALID;

      for (ShaderInput *in : output->links) {
        in->stack_offset = SVM_STACK_INVALID;
      }
    }
  }
}

void SVMCompiler::stack_clear_temporary(ShaderNode *node)
{
  for (ShaderInput *input : node->inputs) {
    if (!input->link && input->stack_offset != SVM_STACK_INVALID) {
      stack_clear_offset(input, input->stack_offset);
      input->stack_offset = SVM_STACK_INVALID;
    }
  }
}

void SVMCompiler::add_node(ShaderNodeType type)
{
  svm_node_types_used[type] = true;
  /* BEVEL: Phase 7B begin */
  bevel_record_svm_node(type);
  /* BEVEL: Phase 7B end */
  current_svm_nodes.push_back_slow(type);
}

/* BEVEL: Phase 5A + 7B begin */
void SVMCompiler::bevel_record_closure(const ClosureType type)
{
  if (scene != nullptr && scene->shader_manager != nullptr) {
    scene->shader_manager->bevel_record_closure_type(type);
  }
}

void SVMCompiler::bevel_record_principled_lobes(const uint32_t lobes)
{
  if (bevel_stats_ != nullptr && (lobes & BEVEL_PRINCIPLED_LOBE_EMISSION) != 0U) {
    bevel_stats_->used_emission_node = true;
  }
  if (scene != nullptr && scene->shader_manager != nullptr) {
    scene->shader_manager->bevel_record_principled_lobes(lobes);
  }
}
/* BEVEL: Phase 5A + 7B end */

static ShaderNodeType svm_node_type_with_derivatives(ShaderNodeType type)
{
  switch (type) {
#define SHADER_NODE_TYPE_DERIVATIVE(name) \
  case name: \
    return name##_DERIVATIVE;
#include "kernel/svm/node_types_template.h"

    default:
      break;
  }

  return type;
}

ShaderNodeType SVMCompiler::node_type(const ShaderNode *shader_node,
                                      const ShaderNodeType type,
                                      const bool use_derivatives)
{
  if ((use_derivatives || (shader_node && shader_node->need_derivatives())) &&
      current_type != SHADER_TYPE_VOLUME)
  {
    return svm_node_type_with_derivatives(type);
  }
  return type;
}

void SVMCompiler::add_node_data_float4(const float4 &f)
{
  current_svm_nodes.push_back_slow(__float_as_int(f.x));
  current_svm_nodes.push_back_slow(__float_as_int(f.y));
  current_svm_nodes.push_back_slow(__float_as_int(f.z));
  current_svm_nodes.push_back_slow(__float_as_int(f.w));
}

void SVMCompiler::add_node_data_float(const float f)
{
  current_svm_nodes.push_back_slow(__float_as_int(f));
}

void SVMCompiler::add_value_node(ShaderNode *shader_node,
                                 const float value,
                                 const int stack_offset)
{
  add_node(shader_node,
           NODE_VALUE_F,
           SVMNodeValueF{
               .value = value,
               .out_offset = (SVMStackOffset)stack_offset,
           });
}

void SVMCompiler::add_value_node(ShaderNode *shader_node,
                                 const float3 &value,
                                 const int stack_offset)
{
  add_node(shader_node,
           NODE_VALUE_V,
           SVMNodeValueV{
               .out_offset = (SVMStackOffset)stack_offset,
               .value = value,
           });
}

void SVMCompiler::stack_zero_incomplete_derivatives(const ShaderNode *node)
{
  /* No derivatives in volumes yet. */
  if (current_type == SHADER_TYPE_VOLUME) {
    return;
  }
  /* Does this node need derivatives but it doesn't have a derivative variation? */
  const bool incomplete_derivatives = node->need_derivatives() &&
                                      svm_node_type_with_derivatives(node->shader_node_type()) ==
                                          node->shader_node_type();
  if (!incomplete_derivatives) {
    return;
  }

  /* Zero derivatives. Note we can not use add_value_node since it will
   * automatically write derivatives. */
  for (const ShaderOutput *output : node->outputs) {
    if (output->stack_offset == SVM_STACK_INVALID) {
      continue;
    }
    const int base_size = stack_size(output->type());
    if (base_size == 3) {
      add_value_node(nullptr, zero_float3(), output->stack_offset + 3);
      add_value_node(nullptr, zero_float3(), output->stack_offset + 6);
    }
    else if (base_size == 1) {
      add_value_node(nullptr, 0.0f, output->stack_offset + 1);
      add_value_node(nullptr, 0.0f, output->stack_offset + 2);
    }
  }
}

uint SVMCompiler::attribute(ustring name)
{
  return scene->shader_manager->get_attribute_id(name);
}

uint SVMCompiler::attribute(AttributeStandard std)
{
  return scene->shader_manager->get_attribute_id(std);
}

uint SVMCompiler::attribute_standard(ustring name)
{
  const AttributeStandard std = Attribute::name_standard(name);
  return (std) ? attribute(std) : attribute(name);
}

void SVMCompiler::find_dependencies(ShaderNodeSet &dependencies,
                                    const ShaderNodeSet &done,
                                    ShaderInput *input,
                                    ShaderNode *skip_node)
{
  ShaderNode *node = (input->link) ? input->link->parent : nullptr;
  if (node != nullptr && !done.contains(node) && node != skip_node && !dependencies.contains(node))
  {
    for (ShaderInput *in : node->inputs) {
      find_dependencies(dependencies, done, in, skip_node);
    }
    dependencies.insert(node);
  }
}

void SVMCompiler::generate_node(ShaderNode *node, ShaderNodeSet &done)
{
  current_node = node;
  node->compile(*this);
  current_node = nullptr;
  stack_zero_incomplete_derivatives(node);
  stack_clear_users(node, done);
  stack_clear_temporary(node);

  if (current_type == SHADER_TYPE_SURFACE) {
    if (node->has_spatial_varying()) {
      current_shader->has_surface_spatial_varying = true;
    }
    if (node->get_feature() & KERNEL_FEATURE_NODE_RAYTRACE) {
      current_shader->has_surface_raytrace = true;
    }
  }
  else if (current_type == SHADER_TYPE_VOLUME) {
    if (node->has_spatial_varying()) {
      current_shader->has_volume_spatial_varying = true;
    }
    if (node->has_attribute_dependency()) {
      current_shader->has_volume_attribute_dependency = true;
    }
  }
}

int SVMCompiler::stack_node_output_size(const ShaderNode *node)
{
  /* Compute stack size that will be allocated by this node. */
  int size = 0;
  for (const ShaderOutput *output : node->outputs) {
    if (!output->links.empty() && output->stack_offset == SVM_STACK_INVALID) {
      size += stack_size(output);
    }
  }
  return size;
}

void SVMCompiler::generate_svm_nodes(const ShaderNodeSet &nodes, CompilerState *state)
{
  ShaderNodeSet &done = state->nodes_done;
  vector<bool> &done_flag = state->nodes_done_flag;

  /* Schedule the nodes to reduce peak SVM stack usage with a Sethi-Ullman style
   * heuristic. This is optimal for trees, but only a heuristic for DAGs where
   * it's an NP-hard problem.
   *
   * Nodes whose sub-graphs need the most stack are generated first, which helps
   * complete tightly related sub-graphs before handling other parts of the graph.
   *
   * See "Generalizations of the Sethi-Ullman algorithm for register allocation"
   * by Appel and Supowit for details. We use different terminology as some of it
   * conflicts with our own.
   *
   * The Sethi-Ullman number is the peak SVM stack size needed to evaluate a node
   * and "producer" nodes feeding into it, including the node output stack size.
   *
   * It was proven that evaluating producer nodes by descending order of this number
   * minus the output stack size is optimal for trees. For a graph, we approximate
   * this by only counting the output stack size for a producer node with multiple
   * consumers. */

  /* Producer nodes feeding into #node that have not been scheduled yet. */
  auto get_producers = [&](const ShaderNode *node, vector<ShaderNode *> &producers) {
    producers.clear();
    for (const ShaderInput *input : node->inputs) {
      if (input->link) {
        ShaderNode *producer = input->link->parent;
        if (!done_flag[producer->id] &&
            std::find(producers.begin(), producers.end(), producer) == producers.end())
        {
          producers.push_back(producer);
        }
      }
    }
  };

  /* Number of unique unscheduled consumer nodes for each producer node. */
  unordered_map<const ShaderNode *, int> num_consumers;
  vector<ShaderNode *> consumers;
  for (ShaderNode *node : nodes) {
    if (done_flag[node->id]) {
      continue;
    }
    consumers.clear();
    for (const ShaderOutput *output : node->outputs) {
      for (const ShaderInput *in : output->links) {
        ShaderNode *consumer = in->parent;
        if (!done_flag[consumer->id] && nodes.contains(consumer) &&
            std::find(consumers.begin(), consumers.end(), consumer) == consumers.end())
        {
          consumers.push_back(consumer);
        }
      }
    }
    num_consumers[node] = consumers.size();
  }

  /* Sethi-Ullman number for each node. */
  unordered_map<const ShaderNode *, int> sethi_ullman_number;

  /* Current Sethi-Ullman number for graph scheduling, only counting the output
   * size when there are multiple consumers. */
  auto current_sethi_ullman_number = [&](ShaderNode *node) -> int {
    return (num_consumers[node] > 1) ? stack_node_output_size(node) : sethi_ullman_number[node];
  };

  /* Order producers by Sethi-Ullman number. Node ID is the tie breaker. */
  auto node_order_key = [&](ShaderNode *node) -> int {
    return current_sethi_ullman_number(node) - stack_node_output_size(node);
  };
  auto node_order_compare = [&](ShaderNode *a, ShaderNode *b) {
    return node_order_key(a) > node_order_key(b) ||
           (node_order_key(a) == node_order_key(b) && a->id < b->id);
  };

  /* Compute Sethi-Ullman number recursively. */
  std::function<int(ShaderNode *)> compute_sethi_ullman_number = [&](ShaderNode *node) -> int {
    const auto it = sethi_ullman_number.find(node);
    if (it != sethi_ullman_number.end()) {
      return it->second;
    }

    vector<ShaderNode *> producers;
    get_producers(node, producers);
    for (ShaderNode *producer : producers) {
      compute_sethi_ullman_number(producer);
    }
    std::sort(producers.begin(), producers.end(), node_order_compare);

    /* Sum output and peak stack usage of producers. */
    int output_size = 0;
    int peak_size = 0;
    for (ShaderNode *producer : producers) {
      peak_size = max(peak_size, output_size + current_sethi_ullman_number(producer));
      output_size += stack_node_output_size(producer);
    }
    peak_size = max(peak_size, output_size + stack_node_output_size(node));
    sethi_ullman_number[node] = peak_size;

    return peak_size;
  };

  /* Gather all sink nodes (that have no unscheduled consumers) and sort by
   * Sethi-Ullman number. */
  vector<ShaderNode *> sinks;
  for (ShaderNode *node : nodes) {
    if (done_flag[node->id]) {
      continue;
    }
    compute_sethi_ullman_number(node);
    bool is_sink = true;
    for (const ShaderOutput *output : node->outputs) {
      for (const ShaderInput *in : output->links) {
        if (!done_flag[in->parent->id] && nodes.contains(in->parent)) {
          is_sink = false;
          break;
        }
      }
      if (!is_sink) {
        break;
      }
    }
    if (is_sink) {
      sinks.push_back(node);
    }
  }
  std::sort(sinks.begin(), sinks.end(), node_order_compare);

  /* BEVEL: BV-INDIRECT-DETAIL-BYPASS begin */
  const bool indirect_detail_bypass = (current_type == SHADER_TYPE_SURFACE) && !background &&
                                      bevel_indirect_detail_bypass_enabled(scene);
  unordered_set<ShaderNode *> wrapped_detail_nodes;
  int detail_wrap_depth = 0;

  auto is_tangent_normal_map = [](const ShaderNode *n) -> bool {
    return n != nullptr && n->type == NormalMapNode::get_node_type() &&
           static_cast<const NormalMapNode *>(n)->get_space() == NODE_NORMAL_MAP_TANGENT;
  };

  auto is_wrappable_detail_node = [&](const ShaderNode *n) -> bool {
    if (n == nullptr || wrapped_detail_nodes.contains(const_cast<ShaderNode *>(n)) ||
        state->aov_nodes.contains(const_cast<ShaderNode *>(n)) || n->need_derivatives())
    {
      return false;
    }
    const bool is_bump = (n->special_type == SHADER_SPECIAL_TYPE_BUMP);
    const bool is_nmap = is_tangent_normal_map(n);
    if (!is_bump && !is_nmap) {
      return false;
    }
    const ShaderOutput *norm_out = const_cast<ShaderNode *>(n)->output("Normal");
    if (norm_out == nullptr || norm_out->links.empty()) {
      return false;
    }
    if (is_bump) {
      const ShaderInput *norm_in = const_cast<ShaderNode *>(n)->input("Normal");
      if (norm_in != nullptr && norm_in->link == nullptr && norm_in->constant_folded_in) {
        return false;
      }
    }
    return true;
  };

  auto is_eligible_for_excl = [&](ShaderNode *u, ShaderNode *detail_node) -> bool {
    if (u == nullptr || u == detail_node) {
      return false;
    }
    if (u->id < 0 || u->id >= int(done_flag.size()) || done_flag[u->id]) {
      return false;
    }
    if (!nodes.contains(u) || state->aov_nodes.contains(u)) {
      return false;
    }
    if (u == current_graph->output() || u->special_type == SHADER_SPECIAL_TYPE_CLOSURE ||
        u->special_type == SHADER_SPECIAL_TYPE_COMBINE_CLOSURE ||
        u->special_type == SHADER_SPECIAL_TYPE_OUTPUT ||
        u->special_type == SHADER_SPECIAL_TYPE_OUTPUT_AOV)
    {
      return false;
    }
    return true;
  };
  /* BEVEL: BV-INDIRECT-DETAIL-BYPASS end */

  /* Generate nodes recursively from sink nodes. */
  std::function<void(ShaderNode *)> generate = [&](ShaderNode *node) {
    if (done_flag[node->id]) {
      return;
    }

    /* BEVEL: BV-INDIRECT-DETAIL-BYPASS begin */
    if (indirect_detail_bypass && detail_wrap_depth == 0 && is_wrappable_detail_node(node)) {
      wrapped_detail_nodes.insert(node);

      /* 1. Seed exclusive unscheduled ancestors from detail inputs. */
      unordered_set<ShaderNode *> excl;
      vector<ShaderNode *> worklist;
      auto seed_input = [&](const char *input_name, const bool require_tangent_nmap) {
        ShaderInput *in = node->input(input_name);
        if (in == nullptr || in->link == nullptr) {
          return;
        }
        ShaderNode *p = in->link->parent;
        if (require_tangent_nmap && !is_tangent_normal_map(p)) {
          return;
        }
        if (is_eligible_for_excl(p, node) && excl.insert(p).second) {
          worklist.push_back(p);
        }
      };

      if (node->special_type == SHADER_SPECIAL_TYPE_BUMP) {
        seed_input("SampleCenter", false);
        seed_input("SampleX", false);
        seed_input("SampleY", false);
        seed_input("Distance", false);
        seed_input("Strength", false);
        seed_input("Normal", true);
      }
      else {
        seed_input("Color", false);
        seed_input("Strength", false);
      }

      while (!worklist.empty()) {
        ShaderNode *u = worklist.back();
        worklist.pop_back();
        for (const ShaderInput *in : u->inputs) {
          if (in->link != nullptr) {
            ShaderNode *p = in->link->parent;
            if (is_eligible_for_excl(p, node) && excl.insert(p).second) {
              worklist.push_back(p);
            }
          }
        }
      }

      /* 2. Fixed-point pruning: remove any node with a consumer outside `excl U {node}`. */
      bool changed = true;
      while (changed) {
        changed = false;
        vector<ShaderNode *> to_remove;
        for (ShaderNode *u : excl) {
          bool has_external_consumer = false;
          for (const ShaderOutput *out : u->outputs) {
            for (const ShaderInput *in : out->links) {
              ShaderNode *consumer = in->parent;
              const bool consumer_done = (consumer->id >= 0 &&
                                          consumer->id < int(done_flag.size()) &&
                                          done_flag[consumer->id]);
              if (consumer != node && !excl.contains(consumer) && !consumer_done) {
                has_external_consumer = true;
                break;
              }
            }
            if (has_external_consumer) {
              break;
            }
          }
          if (has_external_consumer) {
            to_remove.push_back(u);
          }
        }
        if (!to_remove.empty()) {
          for (ShaderNode *u : to_remove) {
            excl.erase(u);
          }
          changed = true;
        }
      }

      /* 3. Compile all non-`excl` external producers of `excl U {node}` BEFORE the jump. */
      vector<ShaderNode *> ext_producers;
      auto collect_ext_producers = [&](ShaderNode *u) {
        for (const ShaderInput *in : u->inputs) {
          if (in->link != nullptr) {
            ShaderNode *p = in->link->parent;
            if (!done_flag[p->id] && !excl.contains(p) &&
                std::find(ext_producers.begin(), ext_producers.end(), p) == ext_producers.end())
            {
              ext_producers.push_back(p);
            }
          }
        }
      };
      collect_ext_producers(node);
      for (ShaderNode *u : excl) {
        collect_ext_producers(u);
      }
      std::sort(ext_producers.begin(), ext_producers.end(), node_order_compare);
      for (ShaderNode *p : ext_producers) {
        generate(p);
      }

      /* 4. Determine fallback normal stack offset (must be live before the jump if external). */
      SVMStackOffset normal_in_offset = SVM_STACK_INVALID;
      bool can_emit_skip = true;
      if (node->special_type == SHADER_SPECIAL_TYPE_BUMP) {
        ShaderInput *normal_in = node->input("Normal");
        if (normal_in != nullptr && normal_in->link != nullptr) {
          ShaderNode *np = normal_in->link->parent;
          if (!excl.contains(np)) {
            normal_in_offset = normal_in->link->stack_offset;
            if (normal_in_offset == SVM_STACK_INVALID) {
              can_emit_skip = false;
            }
          }
        }
      }

      /* 5. Emit `NODE_NONE` jump stub, compile `excl` + `node`, then patch jump & out_offset. */
      int stub_idx = -1;
      if (can_emit_skip) {
        stub_idx = int(current_svm_nodes.size());
        add_node(nullptr,
                 NODE_NONE,
                 SVMNodeBevelIndirectDetailSkip{
                     .jump_offset = 0,
                     .normal_in_offset = normal_in_offset,
                     .out_offset = SVM_STACK_INVALID,
                     .flags = 0,
                     ._pad = 0,
                 });
      }

      ++detail_wrap_depth;
      vector<ShaderNode *> producers;
      get_producers(node, producers);
      std::sort(producers.begin(), producers.end(), node_order_compare);
      for (ShaderNode *producer : producers) {
        generate(producer);
      }
      --detail_wrap_depth;

      generate_node(node, done);
      done.insert(node);
      done_flag[node->id] = true;

      if (stub_idx >= 0 && !compile_failed) {
        const int node_uint_size = 1 + int(sizeof(SVMNodeBevelIndirectDetailSkip) / sizeof(int));
        const int body_size = int(current_svm_nodes.size()) - (stub_idx + node_uint_size);
        const ShaderOutput *norm_out = node->output("Normal");
        auto *stub = reinterpret_cast<SVMNodeBevelIndirectDetailSkip *>(
            &current_svm_nodes[stub_idx + 1]);
        stub->jump_offset = body_size;
        stub->out_offset = (norm_out != nullptr) ? norm_out->stack_offset : SVM_STACK_INVALID;
      }
      return;
    }
    /* BEVEL: BV-INDIRECT-DETAIL-BYPASS end */

    vector<ShaderNode *> producers;
    get_producers(node, producers);
    std::sort(producers.begin(), producers.end(), node_order_compare);
    for (ShaderNode *producer : producers) {
      generate(producer);
    }
    generate_node(node, done);
    done.insert(node);
    done_flag[node->id] = true;
  };

  for (ShaderNode *node : sinks) {
    generate(node);
  }
}

void SVMCompiler::generate_closure_node(ShaderNode *node, CompilerState *state)
{
  /* Skip generating closure that are not supported or needed for a particular
   * type of shader. For example a BSDF in a volume shader. */
  const uint64_t node_feature = node->get_feature();
  if ((state->node_feature_mask & node_feature) != node_feature) {
    return;
  }

  /* execute dependencies for closure */
  for (ShaderInput *in : node->inputs) {
    if (in->link != nullptr) {
      ShaderNodeSet dependencies;
      find_dependencies(dependencies, state->nodes_done, in);
      generate_svm_nodes(dependencies, state);
    }
  }

  /* closure mix weight */
  const char *weight_name = (current_type == SHADER_TYPE_VOLUME) ? "VolumeMixWeight" :
                                                                   "SurfaceMixWeight";
  ShaderInput *weight_in = node->input(weight_name);

  if (weight_in && (weight_in->link || node->get_float(weight_in->socket_type) != 1.0f)) {
    mix_weight_offset = stack_assign(weight_in);
  }
  else {
    mix_weight_offset = SVM_STACK_INVALID;
  }

  /* compile closure itself */
  generate_node(node, state->nodes_done);

  mix_weight_offset = SVM_STACK_INVALID;

  if (current_type == SHADER_TYPE_SURFACE) {
    if (node->has_surface_transparent()) {
      current_shader->has_surface_transparent = true;
    }
    if (node->has_surface_bssrdf()) {
      current_shader->has_surface_bssrdf = true;
      if (node->has_bssrdf_bump()) {
        current_shader->has_bssrdf_bump = true;
      }
    }
    if (node->has_bump()) {
      current_shader->has_bump_from_surface = true;
    }
    if (node->has_dispersion()) {
      current_shader->has_dispersion = true;
    }
  }
}

void SVMCompiler::generated_shared_closure_nodes(ShaderNode *root_node,
                                                 ShaderNode *node,
                                                 CompilerState *state,
                                                 const ShaderNodeSet &shared)
{
  if (shared.contains(node)) {
    generate_multi_closure(root_node, node, state);
  }
  else {
    for (ShaderInput *in : node->inputs) {
      if (in->type() == SocketType::CLOSURE && in->link) {
        generated_shared_closure_nodes(root_node, in->link->parent, state, shared);
      }
    }
  }
}

void SVMCompiler::find_aov_nodes_and_dependencies(ShaderNodeSet &aov_nodes,
                                                  ShaderGraph *graph,
                                                  CompilerState *state)
{
  for (ShaderNode *node : graph->nodes) {
    if (node->special_type == SHADER_SPECIAL_TYPE_OUTPUT_AOV) {
      OutputAOVNode *aov_node = static_cast<OutputAOVNode *>(node);
      if (aov_node->offset >= 0) {
        aov_nodes.insert(aov_node);
        for (ShaderInput *in : node->inputs) {
          if (in->link != nullptr) {
            find_dependencies(aov_nodes, state->nodes_done, in);
          }
        }
      }
    }
  }
}

void SVMCompiler::generate_multi_closure(ShaderNode *root_node,
                                         ShaderNode *node,
                                         CompilerState *state)
{
  /* only generate once */
  if (state->closure_done.contains(node)) {
    return;
  }

  state->closure_done.insert(node);

  if (node->special_type == SHADER_SPECIAL_TYPE_COMBINE_CLOSURE) {
    /* weighting is already taken care of in ShaderGraph::transform_multi_closure */
    ShaderInput *cl1in = node->input("Closure1");
    ShaderInput *cl2in = node->input("Closure2");
    ShaderInput *facin = node->input("Fac");

    /* skip empty mix/add closure nodes */
    if (!cl1in->link && !cl2in->link) {
      return;
    }

    if (facin && facin->link) {
      /* mix closure: generate instructions to compute mix weight */
      ShaderNodeSet dependencies;
      find_dependencies(dependencies, state->nodes_done, facin);
      generate_svm_nodes(dependencies, state);

      /* execute shared dependencies. this is needed to allow skipping
       * of zero weight closures and their dependencies later, so we
       * ensure that they only skip dependencies that are unique to them */
      ShaderNodeSet cl1deps;
      ShaderNodeSet cl2deps;
      ShaderNodeSet shareddeps;

      find_dependencies(cl1deps, state->nodes_done, cl1in);
      find_dependencies(cl2deps, state->nodes_done, cl2in);

      const ShaderNodeIDComparator node_id_comp;
      set_intersection(cl1deps.begin(),
                       cl1deps.end(),
                       cl2deps.begin(),
                       cl2deps.end(),
                       std::inserter(shareddeps, shareddeps.begin()),
                       node_id_comp);

      /* it's possible some nodes are not shared between this mix node
       * inputs, but still needed to be always executed, this mainly
       * happens when a node of current subbranch is used by a parent
       * node or so */
      if (root_node != node) {
        for (ShaderInput *in : root_node->inputs) {
          ShaderNodeSet rootdeps;
          find_dependencies(rootdeps, state->nodes_done, in, node);
          set_intersection(rootdeps.begin(),
                           rootdeps.end(),
                           cl1deps.begin(),
                           cl1deps.end(),
                           std::inserter(shareddeps, shareddeps.begin()),
                           node_id_comp);
          set_intersection(rootdeps.begin(),
                           rootdeps.end(),
                           cl2deps.begin(),
                           cl2deps.end(),
                           std::inserter(shareddeps, shareddeps.begin()),
                           node_id_comp);
        }
      }

      /* For dependencies AOV nodes, prevent them from being categorized
       * as exclusive deps of one or the other closure, since the need to
       * execute them for AOV writing is not dependent on the closure
       * weights. */
      if (!state->aov_nodes.empty()) {
        set_intersection(state->aov_nodes.begin(),
                         state->aov_nodes.end(),
                         cl1deps.begin(),
                         cl1deps.end(),
                         std::inserter(shareddeps, shareddeps.begin()),
                         node_id_comp);
        set_intersection(state->aov_nodes.begin(),
                         state->aov_nodes.end(),
                         cl2deps.begin(),
                         cl2deps.end(),
                         std::inserter(shareddeps, shareddeps.begin()),
                         node_id_comp);
      }

      if (!shareddeps.empty()) {
        if (cl1in->link) {
          generated_shared_closure_nodes(root_node, cl1in->link->parent, state, shareddeps);
        }
        if (cl2in->link) {
          generated_shared_closure_nodes(root_node, cl2in->link->parent, state, shareddeps);
        }

        generate_svm_nodes(shareddeps, state);
      }

      /* generate instructions for input closure 1 */
      if (cl1in->link) {
        /* Add instruction to skip closure and its dependencies if mix
         * weight is zero.
         */
        const int node_start = current_svm_nodes.size();
        add_node(nullptr, NODE_JUMP_IF_ONE, SVMNodeJumpIfOne{0, stack_assign(facin)});

        generate_multi_closure(root_node, cl1in->link->parent, state);

        /* Fill in jump instruction location to be after closure. */
        const int jump_node_size = 1 + sizeof(SVMNodeJumpIfOne) / sizeof(int);
        current_svm_nodes[node_start + 1] = current_svm_nodes.size() -
                                            (node_start + jump_node_size);
      }

      /* generate instructions for input closure 2 */
      if (cl2in->link) {
        /* Add instruction to skip closure and its dependencies if mix
         * weight is zero.
         */
        const int node_start = current_svm_nodes.size();
        add_node(nullptr, NODE_JUMP_IF_ZERO, SVMNodeJumpIfZero{0, stack_assign(facin)});

        generate_multi_closure(root_node, cl2in->link->parent, state);

        /* Fill in jump instruction location to be after closure. */
        const int jump_node_size = 1 + sizeof(SVMNodeJumpIfZero) / sizeof(int);
        current_svm_nodes[node_start + 1] = current_svm_nodes.size() -
                                            (node_start + jump_node_size);
      }

      /* unassign */
      facin->stack_offset = SVM_STACK_INVALID;
    }
    else {
      /* execute closures and their dependencies, no runtime checks
       * to skip closures here because was already optimized due to
       * fixed weight or add closure that always needs both */
      if (cl1in->link) {
        generate_multi_closure(root_node, cl1in->link->parent, state);
      }
      if (cl2in->link) {
        generate_multi_closure(root_node, cl2in->link->parent, state);
      }
    }
  }
  else {
    generate_closure_node(node, state);
  }

  state->nodes_done.insert(node);
  state->nodes_done_flag[node->id] = true;
}

static void mark_nodes_requiring_derivatives(const SVMCompiler &compiler,
                                             ShaderGraph *graph,
                                             const ShaderType type)
{
  if (type == SHADER_TYPE_VOLUME) {
    /* Only support derivatives for surface for now. */
    return;
  }
  queue<ShaderNode *> traverse_queue;
  ShaderNodeSet scheduled;
  /* Check if texture nodes need derivatives. */
  for (ShaderNode *node : graph->nodes) {
    if (node->is_texture_node_and_needs_derivatives(compiler)) {
      traverse_queue.push(node);
      scheduled.insert(node);
    }
  }
  /* Mark all ancestors of texture nodes as requiring derivatives, if the texture nodes themselves
   * need derivatives. */
  while (!traverse_queue.empty()) {
    ShaderNode *node = traverse_queue.front();
    traverse_queue.pop();
    node->set_need_derivatives();
    LOG_DEBUG << "Marking " << node->name << " as requiring derivatives";
    for (ShaderInput *input : node->inputs) {
      if (input->link == nullptr) {
        continue;
      }
      if (scheduled.contains(input->link->parent)) {
        continue;
      }
      traverse_queue.push(input->link->parent);
      scheduled.insert(input->link->parent);
    }
  }
}

void SVMCompiler::compile_type(Shader *shader, ShaderGraph *graph, ShaderType type)
{
  /* Converting a shader graph into svm_nodes that can be executed
   * sequentially on the virtual machine is fairly simple. We can keep
   * looping over nodes and each time all the inputs of a node are
   * ready, we add svm_nodes for it that read the inputs from the
   * stack and write outputs back to the stack.
   *
   * With the SVM, we always sample only a single closure. We can think
   * of all closures nodes as a binary tree with mix closures as inner
   * nodes and other closures as leafs. The SVM will traverse that tree,
   * each time deciding to go left or right depending on the mix weights,
   * until a closure is found.
   *
   * We only execute nodes that are needed for the mix weights and chosen
   * closure.
   */

  current_type = type;
  current_graph = graph;

  /* get input in output node */
  ShaderNode *output = graph->output();
  ShaderInput *clin = nullptr;

  switch (type) {
    case SHADER_TYPE_SURFACE:
      clin = output->input("Surface");
      break;
    case SHADER_TYPE_VOLUME:
      clin = output->input("Volume");
      break;
    case SHADER_TYPE_DISPLACEMENT:
      clin = output->input("Displacement");
      break;
    case SHADER_TYPE_BUMP:
      clin = output->input("Normal");
      break;
    default:
      assert(0);
      break;
  }

  /* clear all compiler state */
  memset((void *)&active_stack, 0, sizeof(active_stack));
  current_svm_nodes.clear();

  for (ShaderNode *node : graph->nodes) {
    node->added_to_svm = false;
    for (ShaderInput *input : node->inputs) {
      input->stack_offset = SVM_STACK_INVALID;
    }
    for (ShaderOutput *output : node->outputs) {
      output->stack_offset = SVM_STACK_INVALID;
    }
  }

  if (shader->reference_count()) {
    mark_nodes_requiring_derivatives(*this, graph, type);
  }
  /* BEVEL: BV-INDIRECT-DETAIL-BYPASS begin */
  /* Path A: Wrap the displacement-bump prefix (`SHADER_TYPE_BUMP`, including any
   * `NODE_ENTER_BUMP_EVAL` / `NODE_LEAVE_BUMP_EVAL` pair) in a single `NODE_NONE` skip node so
   * diffuse bounces >= 2 jump directly to instruction 0 of `SHADER_TYPE_SURFACE`. */
  const bool bevel_wrap_bump_prefix = (type == SHADER_TYPE_BUMP) && !background &&
                                      bevel_indirect_detail_bypass_enabled(scene) &&
                                      shader->reference_count() && clin != nullptr &&
                                      clin->link != nullptr;
  int bevel_bump_skip_stub_idx = -1;
  if (bevel_wrap_bump_prefix) {
    bevel_bump_skip_stub_idx = int(current_svm_nodes.size());
    add_node(nullptr,
             NODE_NONE,
             SVMNodeBevelIndirectDetailSkip{
                 .jump_offset = 0,
                 .normal_in_offset = SVM_STACK_INVALID,
                 .out_offset = SVM_STACK_INVALID,
                 .flags = 0,
                 ._pad = 0,
             });
  }
  /* BEVEL: BV-INDIRECT-DETAIL-BYPASS end */

  /* for the bump shader we need add a node to store the shader state */
  /* BEVEL: BV-DISP begin */
  const DisplacementMethod effective_disp_method =
      bevel_disp_is_shader_active(shader) ? bevel_disp_effective_method(shader, true) :
                                            shader->get_displacement_method();
  const bool need_bump_state = (type == SHADER_TYPE_BUMP) &&
                               (effective_disp_method == DISPLACE_BOTH);
  /* BEVEL: BV-DISP end */
  if (need_bump_state) {
    bump_state_offset = stack_find_offset(SVM_BUMP_EVAL_STATE_SIZE);
    add_node(
        nullptr, NODE_ENTER_BUMP_EVAL, SVMNodeEnterBumpEval{.state_offset = bump_state_offset});
  }

  if (shader->reference_count()) {
    CompilerState state(graph);

    switch (type) {
      case SHADER_TYPE_SURFACE: /* generate surface shader */
        find_aov_nodes_and_dependencies(state.aov_nodes, graph, &state);
        if (shader->has_surface) {
          state.node_feature_mask = KERNEL_FEATURE_NODE_MASK_SURFACE;
        }
        break;
      case SHADER_TYPE_VOLUME: /* generate volume shader */
        if (shader->has_volume) {
          state.node_feature_mask = KERNEL_FEATURE_NODE_MASK_VOLUME;
        }
        break;
      case SHADER_TYPE_DISPLACEMENT: /* generate displacement shader */
        if (shader->has_displacement) {
          state.node_feature_mask = KERNEL_FEATURE_NODE_MASK_DISPLACEMENT;
        }
        break;
      case SHADER_TYPE_BUMP: /* generate bump shader */
        if (clin->link) {
          state.node_feature_mask = KERNEL_FEATURE_NODE_MASK_BUMP;
        }
        break;
      default:
        break;
    }

    if (clin->link) {
      generate_multi_closure(clin->link->parent, clin->link->parent, &state);
    }

    /* compile output node */
    current_node = output;
    output->compile(*this);
    current_node = nullptr;

    if (!state.aov_nodes.empty()) {
      /* AOV passes are only written if the object is directly visible, so
       * there is no point in evaluating all the nodes generated only for the
       * AOV outputs if that's not the case. Therefore, we insert
       * NODE_AOV_START into the shader before the AOV-only nodes are
       * generated which tells the kernel that it can stop evaluation
       * early if AOVs will not be written. */
      add_node(NODE_AOV_START);
      generate_svm_nodes(state.aov_nodes, &state);
    }
  }

  /* add node to restore state after bump shader has finished */
  if (need_bump_state) {
    add_node(
        nullptr, NODE_LEAVE_BUMP_EVAL, SVMNodeLeaveBumpEval{.state_offset = bump_state_offset});
    bump_state_offset = SVM_STACK_INVALID;
  }

  /* BEVEL: BV-INDIRECT-DETAIL-BYPASS begin */
  if (bevel_wrap_bump_prefix && !compile_failed && bevel_bump_skip_stub_idx >= 0) {
    const int node_uint_size = 1 + int(sizeof(SVMNodeBevelIndirectDetailSkip) / sizeof(int));
    const int body_size = int(current_svm_nodes.size()) -
                          (bevel_bump_skip_stub_idx + node_uint_size);
    if (body_size > 0) {
      auto *stub = reinterpret_cast<SVMNodeBevelIndirectDetailSkip *>(
          &current_svm_nodes[bevel_bump_skip_stub_idx + 1]);
      stub->jump_offset = body_size;
    }
    else {
      current_svm_nodes.resize(bevel_bump_skip_stub_idx);
    }
  }
  /* BEVEL: BV-INDIRECT-DETAIL-BYPASS end */

  /* if compile failed, generate empty shader */
  if (compile_failed) {
    current_svm_nodes.clear();
    compile_failed = false;
  }

  /* for bump shaders we fall thru to the surface shader, but if this is any other kind of shader
   * it ends here */
  if (type != SHADER_TYPE_BUMP) {
    add_node(NODE_END);
  }
}

void SVMCompiler::compile(Shader *shader, array<int> &svm_nodes, const int index, Summary *summary)
{
  svm_node_types_used[NODE_SHADER_JUMP] = true;
  add_node(nullptr, NODE_SHADER_JUMP, SVMNodeShaderJump{0, 0, 0});
  svm_nodes.append(current_svm_nodes);
  current_svm_nodes.clear();

  /* copy graph for shader with bump mapping */
  const int start_num_svm_nodes = svm_nodes.size();

  const double time_start = time_dt();

  const bool has_bump_from_displacement = shader->has_bump_from_displacement;

  current_shader = shader;

  /* generate bump shader */
  if (has_bump_from_displacement) {
    const scoped_timer timer((summary != nullptr) ? &summary->time_generate_bump : nullptr);
    compile_type(shader, shader->graph.get(), SHADER_TYPE_BUMP);
    svm_nodes[index + 1] = svm_nodes.size();
    svm_nodes.append(current_svm_nodes);
  }

  /* generate surface shader */
  {
    const scoped_timer timer((summary != nullptr) ? &summary->time_generate_surface : nullptr);
    compile_type(shader, shader->graph.get(), SHADER_TYPE_SURFACE);
    /* only set jump offset if there's no bump shader, as the bump shader will fall thru to this
     * one if it exists */
    if (!has_bump_from_displacement) {
      svm_nodes[index + 1] = svm_nodes.size();
    }
    svm_nodes.append(current_svm_nodes);
  }

  /* generate volume shader */
  {
    const scoped_timer timer((summary != nullptr) ? &summary->time_generate_volume : nullptr);
    compile_type(shader, shader->graph.get(), SHADER_TYPE_VOLUME);
    svm_nodes[index + 2] = svm_nodes.size();
    svm_nodes.append(current_svm_nodes);
  }

  /* generate displacement shader */
  {
    const scoped_timer timer((summary != nullptr) ? &summary->time_generate_displacement :
                                                    nullptr);
    compile_type(shader, shader->graph.get(), SHADER_TYPE_DISPLACEMENT);
    svm_nodes[index + 3] = svm_nodes.size();
    svm_nodes.append(current_svm_nodes);
  }

  /* Fill in summary information. */
  if (summary != nullptr) {
    summary->time_total = time_dt() - time_start;
    summary->peak_stack_usage = max_stack_use;
    summary->num_svm_nodes = svm_nodes.size() - start_num_svm_nodes;
  }

  /* Estimate emission for MIS. */
  shader->estimate_emission();
}

/* Compiler summary implementation. */

SVMCompiler::Summary::Summary()
    : num_svm_nodes(0),
      peak_stack_usage(0),
      time_generate_surface(0.0),
      time_generate_bump(0.0),
      time_generate_volume(0.0),
      time_generate_displacement(0.0),
      time_total(0.0)
{
}

string SVMCompiler::Summary::full_report() const
{
  string report;
  report += string_printf("Number of SVM nodes: %d\n", num_svm_nodes);
  report += string_printf("Peak stack usage:    %d\n", peak_stack_usage);

  report += string_printf("Time (in seconds):\n");
  report += string_printf("Generate:            %f\n",
                          time_generate_surface + time_generate_bump + time_generate_volume +
                              time_generate_displacement);
  report += string_printf("  Surface:           %f\n", time_generate_surface);
  report += string_printf("  Bump:              %f\n", time_generate_bump);
  report += string_printf("  Volume:            %f\n", time_generate_volume);
  report += string_printf("  Displacement:      %f\n", time_generate_displacement);

  return report;
}

/* Global state of the compiler. */

SVMCompiler::CompilerState::CompilerState(ShaderGraph *graph)
{
  int max_id = 0;
  for (ShaderNode *node : graph->nodes) {
    max_id = max(node->id, max_id);
  }
  nodes_done_flag.resize(max_id + 1, false);
  node_feature_mask = 0;
}

CCL_NAMESPACE_END
