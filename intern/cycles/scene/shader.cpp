/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "device/device.h"

#include "scene/background.h"
/* BEVEL: BV-DISP begin */
#include "scene/bevel_displacement.h"
/* BEVEL: BV-DISP end */
/* BEVEL: Phase 2C begin */
#include "kernel/bevel_shader_flags.h"
/* BEVEL: Phase 2C end */
#include "scene/camera.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/osl.h"
#include "scene/procedural.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "scene/svm.h"
#include "scene/tables.h"
#include "scene/volume.h"

#include "util/colorspace.h"
#include "util/log.h"
#include "util/murmurhash.h"
#include "util/transform.h"

#include "scene/shader.tables"

CCL_NAMESPACE_BEGIN

thread_mutex ShaderManager::lookup_table_mutex;

/* Shader */

NODE_DEFINE(Shader)
{
  NodeType *type = NodeType::add("shader", create);

  static NodeEnum emission_sampling_method_enum;
  emission_sampling_method_enum.insert("none", EMISSION_SAMPLING_NONE);
  emission_sampling_method_enum.insert("auto", EMISSION_SAMPLING_AUTO);
  emission_sampling_method_enum.insert("front", EMISSION_SAMPLING_FRONT);
  emission_sampling_method_enum.insert("back", EMISSION_SAMPLING_BACK);
  emission_sampling_method_enum.insert("front_back", EMISSION_SAMPLING_FRONT_BACK);
  SOCKET_ENUM(emission_sampling_method,
              "Emission Sampling Method",
              emission_sampling_method_enum,
              EMISSION_SAMPLING_AUTO);

  SOCKET_BOOLEAN(use_transparent_shadow, "Use Transparent Shadow", true);
  SOCKET_BOOLEAN(use_bump_map_correction, "Bump Map Correction", true);

  static NodeEnum volume_sampling_method_enum;
  volume_sampling_method_enum.insert("distance", VOLUME_SAMPLING_DISTANCE);
  volume_sampling_method_enum.insert("equiangular", VOLUME_SAMPLING_EQUIANGULAR);
  volume_sampling_method_enum.insert("multiple_importance", VOLUME_SAMPLING_MULTIPLE_IMPORTANCE);
  SOCKET_ENUM(volume_sampling_method,
              "Volume Sampling Method",
              volume_sampling_method_enum,
              VOLUME_SAMPLING_MULTIPLE_IMPORTANCE);

  static NodeEnum volume_interpolation_method_enum;
  volume_interpolation_method_enum.insert("linear", VOLUME_INTERPOLATION_LINEAR);
  volume_interpolation_method_enum.insert("cubic", VOLUME_INTERPOLATION_CUBIC);
  SOCKET_ENUM(volume_interpolation_method,
              "Volume Interpolation Method",
              volume_interpolation_method_enum,
              VOLUME_INTERPOLATION_LINEAR);

  SOCKET_FLOAT(volume_step_rate, "Volume Step Rate", 1.0f);

  static NodeEnum displacement_method_enum;
  displacement_method_enum.insert("bump", DISPLACE_BUMP);
  displacement_method_enum.insert("true", DISPLACE_TRUE);
  displacement_method_enum.insert("both", DISPLACE_BOTH);
  SOCKET_ENUM(displacement_method, "Displacement Method", displacement_method_enum, DISPLACE_BUMP);

  SOCKET_INT(pass_id, "Pass ID", 0);

  /* BEVEL: BV-DISP begin */
  SOCKET_BOOLEAN(bevel_disp_one_switch, "Bevel Displacement One-Switch", false);
  SOCKET_BOOLEAN(bevel_disp_linked, "Bevel Displacement Linked", false);
  SOCKET_INT(bevel_disp_max_subdivisions, "Bevel Displacement Max Subdivisions", 10);
  SOCKET_FLOAT(bevel_disp_dicing_rate, "Bevel Displacement Dicing Rate", 1.0f);
  SOCKET_BOOLEAN(bevel_disp_residual_bump, "Bevel Displacement Residual Bump", true);
  /* BEVEL: BV-DISP end */

  /* BEVEL: BV-MAT08 begin */
  SOCKET_BOOLEAN(bevel_round_edges_cache, "Bevel Round Edges Cache", false);
  /* BEVEL: BV-MAT08 end */

  return type;
}

Shader::Shader() : Node(get_node_type())
{
  pass_id = 0;

  graph = nullptr;

  has_surface = false;
  has_surface_transparent = false;
  has_surface_raytrace = false;
  has_surface_bssrdf = false;
  has_volume = false;
  has_displacement = false;
  has_bump_from_displacement = false;
  has_bump_from_surface = false;
  has_bssrdf_bump = false;
  has_surface_spatial_varying = false;
  has_volume_spatial_varying = false;
  has_volume_attribute_dependency = false;
  has_volume_connected = false;
  prev_has_surface_shadow_transparency = false;
  prev_volume_step_rate = 0.0f;
  has_light_path_node = false;
  has_aov_output_node = false;
  has_time_dependency = false;
  has_dispersion = false;

  /* BEVEL: Phase 2C begin */
  bevel_is_arch_glass = false;
  bevel_has_rough_glass = false;
  bevel_forced_transparent = false;
  /* BEVEL: Phase 2C end */

  /* BEVEL: BV-LOOKDEV-CLAY begin */
  bevel_has_glass = false;
  bevel_has_lookdev_transparency = false;
  /* BEVEL: BV-LOOKDEV-CLAY end */

  /* BEVEL: BV-SVM-OPT begin */
  bevel_svm_opt_active = false;
  /* BEVEL: BV-SVM-OPT end */

  emission_estimate = zero_float3();
  emission_sampling = EMISSION_SAMPLING_NONE;
  emission_is_constant = true;

  displacement_method = DISPLACE_BUMP;

  id = -1;

  need_update_uvs = true;
  need_update_attribute = true;
  need_update_displacement = true;
  need_update_shadow_transparency = true;
  shadow_transparency_needs_realloc = true;
  /* BEVEL: BV-DISP begin */
  bevel_disp_active = false;
  /* BEVEL: BV-DISP end */
}

static float3 output_estimate_emission(ShaderOutput *output, bool &is_constant)
{
  /* Only supports a few nodes for now, not arbitrary shader graphs. */
  ShaderNode *node = (output) ? output->parent : nullptr;

  if (node == nullptr) {
    return zero_float3();
  }
  if (node->type == EmissionNode::get_node_type() ||
      node->type == BackgroundNode::get_node_type() ||
      node->type == PrincipledBsdfNode::get_node_type())
  {
    const bool is_principled = (node->type == PrincipledBsdfNode::get_node_type());
    /* Emission and Background node. */
    ShaderInput *color_in = node->input(is_principled ? "Emission Color" : "Color");
    ShaderInput *strength_in = node->input(is_principled ? "Emission Strength" : "Strength");

    if (is_principled) {
      /* Too many parameters (coat, sheen, alpha) influence Emission for the Principled BSDF. */
      is_constant = false;
    }

    float3 estimate = one_float3();

    if (color_in->link) {
      is_constant = false;
    }
    else {
      estimate *= node->get_float3(color_in->socket_type);
    }

    if (strength_in->link) {
      is_constant = false;
      estimate *= output_estimate_emission(strength_in->link, is_constant);
    }
    else {
      estimate *= node->get_float(strength_in->socket_type);
    }

    return estimate;
  }
  if (node->type == LightFalloffNode::get_node_type() ||
      node->type == IESLightNode::get_node_type())
  {
    /* Get strength from Light Falloff and IES texture node. */
    ShaderInput *strength_in = node->input("Strength");
    is_constant = false;

    return (strength_in->link) ? output_estimate_emission(strength_in->link, is_constant) :
                                 make_float3(node->get_float(strength_in->socket_type));
  }
  if (node->type == AddClosureNode::get_node_type()) {
    /* Add Closure. */
    ShaderInput *closure1_in = node->input("Closure1");
    ShaderInput *closure2_in = node->input("Closure2");

    const float3 estimate1 = (closure1_in->link) ?
                                 output_estimate_emission(closure1_in->link, is_constant) :
                                 zero_float3();
    const float3 estimate2 = (closure2_in->link) ?
                                 output_estimate_emission(closure2_in->link, is_constant) :
                                 zero_float3();

    return estimate1 + estimate2;
  }
  if (node->type == MixClosureNode::get_node_type()) {
    /* Mix Closure. */
    ShaderInput *fac_in = node->input("Fac");
    ShaderInput *closure1_in = node->input("Closure1");
    ShaderInput *closure2_in = node->input("Closure2");

    const float3 estimate1 = (closure1_in->link) ?
                                 output_estimate_emission(closure1_in->link, is_constant) :
                                 zero_float3();
    const float3 estimate2 = (closure2_in->link) ?
                                 output_estimate_emission(closure2_in->link, is_constant) :
                                 zero_float3();

    if (fac_in->link) {
      is_constant = false;
      return estimate1 + estimate2;
    }

    const float fac = node->get_float(fac_in->socket_type);
    return (1.0f - fac) * estimate1 + fac * estimate2;
  }

  /* Other nodes, potentially OSL nodes with arbitrary code for which all we can
   * determine is if it has emission or not. */
  const bool has_emission = node->has_surface_emission();
  float3 estimate;

  if (output->type() == SocketType::CLOSURE) {
    if (has_emission) {
      estimate = one_float3();
      is_constant = false;
    }
    else {
      estimate = zero_float3();
    }

    for (const ShaderInput *in : node->inputs) {
      if (in->type() == SocketType::CLOSURE && in->link) {
        estimate += output_estimate_emission(in->link, is_constant);
      }
    }
  }
  else {
    estimate = one_float3();
    is_constant = false;
  }

  return estimate;
}

void Shader::estimate_emission()
{
  /* If the shader has AOVs, they need to be evaluated, so we can't skip the shader. */
  emission_is_constant = true;

  for (ShaderNode *node : graph->nodes) {
    if (node->special_type == SHADER_SPECIAL_TYPE_OUTPUT_AOV) {
      emission_is_constant = false;
      break;
    }
  }

  ShaderInput *surf = graph->output()->input("Surface");
  emission_estimate = output_estimate_emission(surf->link, emission_is_constant);

  if (is_zero(emission_estimate)) {
    emission_sampling = EMISSION_SAMPLING_NONE;
  }
  else if (emission_sampling_method == EMISSION_SAMPLING_AUTO) {
    /* Automatically disable MIS when emission is low, to avoid weakly emitting
     * using a lot of memory in the light tree and potentially wasting samples
     * where indirect light samples are sufficient.
     * Possible optimization: estimate front and back emission separately. */

    /* Lower importance of emission nodes from automatic value/color to shader conversion, as these
     * are likely used for previewing and can be slow to build a light tree for on dense meshes. */
    float scale = 1.0f;
    const ShaderOutput *output = surf->link;
    if (output && output->parent->type == EmissionNode::get_node_type()) {
      const EmissionNode *emission_node = static_cast<const EmissionNode *>(output->parent);
      if (emission_node->from_auto_conversion) {
        scale = 0.1f;
      }
    }

    emission_sampling = (reduce_max(fabs(emission_estimate * scale)) > 0.5f) ?
                            EMISSION_SAMPLING_FRONT_BACK :
                            EMISSION_SAMPLING_NONE;
  }
  else {
    emission_sampling = emission_sampling_method;
  }
}

void Shader::set_graph(unique_ptr<ShaderGraph> &&graph_)
{
  /* do this here already so that we can detect if mesh or object attributes
   * are needed, since the node attribute callbacks check if their sockets
   * are connected but proxy nodes should not count */
  /* BEVEL: BV-DISP begin */
  const bool want_disp_hash = (displacement_method != DISPLACE_BUMP) ||
                              (bevel_disp_one_switch && bevel_disp_linked);
  /* BEVEL: BV-DISP end */
  if (graph_) {
    graph_->remove_proxy_nodes();

    if (want_disp_hash) {
      graph_->compute_displacement_hash();
    }
  }

  /* update geometry if displacement changed */
  if (want_disp_hash) {
    const char *old_hash = (graph) ? graph->displacement_hash.c_str() : "";
    const char *new_hash = (graph_) ? graph_->displacement_hash.c_str() : "";

    if (strcmp(old_hash, new_hash) != 0) {
      need_update_displacement = true;
    }
  }

  /* assign graph */
  graph = std::move(graph_);

  /* Store info here before graph optimization to make sure that
   * nodes that get optimized away still count. */
  has_volume_connected = graph->has_volume_connected();
}

bool Shader::has_surface_shadow_transparency() const
{
  if (!use_transparent_shadow) {
    return false;
  }

  for (ShaderNode *node : graph->nodes) {
    if (node->has_surface_transparent()) {
      return true;
    }
  }

  return false;
}

void Shader::tag_update(Scene *scene)
{
  /* update tag */
  tag_modified();

  scene->shader_manager->tag_update(scene, ShaderManager::SHADER_MODIFIED);

  /* if the shader previously was emissive, update light distribution,
   * if the new shader is emissive, a light manager update tag will be
   * done in the shader manager device update. */
  if (emission_sampling != EMISSION_SAMPLING_NONE) {
    scene->light_manager->tag_update(scene, LightManager::SHADER_MODIFIED);
  }

  /* Special handle of background MIS light for now: for some reason it
   * has use_mis set to false. We are quite close to release now, so
   * better to be safe.
   */
  if (this == scene->background->get_shader(scene)) {
    scene->light_manager->need_update_background = true;
    if (scene->light_manager->has_background_light(scene)) {
      scene->light_manager->tag_update(scene, LightManager::SHADER_MODIFIED);
    }
  }

  /* quick detection of which kind of shaders we have to avoid loading
   * e.g. surface attributes when there is only a volume shader. this could
   * be more fine grained but it's better than nothing */
  OutputNode *output = graph->output();
  const bool prev_has_volume = has_volume;
  has_surface = has_surface || output->input("Surface")->link;
  has_volume = has_volume || output->input("Volume")->link;
  has_displacement = has_displacement || output->input("Displacement")->link;

  if (!has_surface && !has_volume) {
    /* If we need to output surface AOVs, add a Transparent BSDF so that the
     * surface shader runs. */
    for (ShaderNode *node : graph->nodes) {
      if (node->special_type == SHADER_SPECIAL_TYPE_OUTPUT_AOV) {
        for (const ShaderInput *in : node->inputs) {
          if (in->link) {
            TransparentBsdfNode *transparent = graph->create_node<TransparentBsdfNode>();
            graph->connect(transparent->output("BSDF"), output->input("Surface"));
            has_surface = true;
            break;
          }
        }
        if (has_surface) {
          break;
        }
      }
    }
  }

  /* get requested attributes. this could be optimized by pruning unused
   * nodes here already, but that's the job of the shader manager currently,
   * and may not be so great for interactive rendering where you temporarily
   * disconnect a node */

  const AttributeRequestSet prev_attributes = attributes;
  const AttributeRequestSet prev_global_attributes = global_attributes;

  /* BEVEL: BV-SVM-OPT begin */
  bevel_svm_opt_active = (scene != nullptr && scene->integrator != nullptr &&
                          scene->integrator->get_bevel_enabled() &&
                          scene->shader_manager != nullptr && !scene->shader_manager->use_osl());
  /* BEVEL: BV-SVM-OPT end */

  attributes.clear();
  global_attributes.clear();
  for (ShaderNode *node : graph->nodes) {
    node->attributes(this, &attributes);
    node->global_attributes(this, &global_attributes);
  }

  /* BEVEL: BV-DISP begin */
  const bool bevel_enabled_now = scene->integrator && scene->integrator->get_bevel_enabled();
  if (has_displacement) {
    if (bevel_disp_effective_method(this, bevel_enabled_now) == DISPLACE_BOTH) {
      attributes.add(ATTR_STD_POSITION_UNDISPLACED);
      attributes.add(ATTR_STD_NORMAL_UNDISPLACED);
    }
    if (displacement_method_is_modified() || bevel_disp_one_switch_is_modified() ||
        bevel_disp_linked_is_modified() || bevel_disp_max_subdivisions_is_modified() ||
        bevel_disp_dicing_rate_is_modified() || bevel_disp_residual_bump_is_modified())
    {
      need_update_displacement = true;
      scene->geometry_manager->tag_update(scene, GeometryManager::SHADER_DISPLACEMENT_MODIFIED);
      scene->object_manager->need_flags_update = true;
    }
  }
  bevel_disp_set_shader_active(this, bevel_disp_shader_wants_true_disp(this, bevel_enabled_now));
  /* BEVEL: BV-DISP end */

  /* compare if the attributes changed, mesh manager will check
   * need_update_attribute, update the relevant meshes and clear it. */
  if (attributes.modified(prev_attributes) || global_attributes.modified(prev_global_attributes)) {
    need_update_attribute = true;
    scene->geometry_manager->tag_update(scene, GeometryManager::SHADER_ATTRIBUTE_MODIFIED);
    scene->procedural_manager->tag_update();
  }

  if (prev_has_surface_shadow_transparency != has_surface_shadow_transparency()) {
    prev_has_surface_shadow_transparency = !prev_has_surface_shadow_transparency;
    shadow_transparency_needs_realloc = true;
    /* BEVEL: P15-B3 begin */
    if (scene->object_manager) {
      scene->object_manager->need_flags_update = true;
    }
    /* BEVEL: P15-B3 end */
  }

  need_update_shadow_transparency = prev_has_surface_shadow_transparency;

  if (has_volume != prev_has_volume || volume_step_rate != prev_volume_step_rate) {
    scene->geometry_manager->need_flags_update = true;
    scene->object_manager->need_flags_update = true;
    scene->volume_manager->need_update_step_size = true;
    prev_volume_step_rate = volume_step_rate;
  }

  if (has_volume || prev_has_volume) {
    scene->volume_manager->tag_update(this);
  }
}

void Shader::tag_used(Scene *scene)
{
  /* if an unused shader suddenly gets used somewhere, it needs to be
   * recompiled because it was skipped for compilation before */
  if (!reference_count()) {
    tag_modified();
    /* We do not reference here as the shader will be referenced when added to a socket. */
    scene->shader_manager->tag_update(scene, ShaderManager::SHADER_MODIFIED);
  }
}

bool Shader::need_update_geometry() const
{
  return need_update_uvs || need_update_attribute || need_update_displacement;
}

/* Shader Manager */

ShaderManager::ShaderManager() : thin_film_table_offset_(TABLE_OFFSET_INVALID)
{
  update_flags = UPDATE_ALL;

  init_xyz_transforms();
}

ShaderManager::~ShaderManager() = default;

unique_ptr<ShaderManager> ShaderManager::create(const int shadingsystem)
{
  unique_ptr<ShaderManager> manager;

  (void)shadingsystem; /* Ignored when built without OSL. */

#ifdef WITH_OSL
  if (shadingsystem == SHADINGSYSTEM_OSL) {
    manager = make_unique<OSLShaderManager>();
  }
  else
#endif
  {
    manager = make_unique<SVMShaderManager>();
  }

  return manager;
}

uint64_t ShaderManager::get_attribute_id(ustring name)
{
  const thread_scoped_spin_lock lock(attribute_lock_);

  /* get a unique id for each name, for SVM attribute lookup */
  const AttributeIDMap::iterator it = unique_attribute_id.find(name);

  if (it != unique_attribute_id.end()) {
    return it->second;
  }

  const uint64_t id = ATTR_STD_NUM + unique_attribute_id.size();
  unique_attribute_id[name] = id;
  return id;
}

uint64_t ShaderManager::get_attribute_id(AttributeStandard std)
{
  return (uint64_t)std;
}

int ShaderManager::get_shader_id(const Shader *shader, bool smooth)
{
  /* get a shader id to pass to the kernel */
  int id = shader->id;

  /* smooth flag */
  if (smooth) {
    id |= SHADER_SMOOTH_NORMAL;
  }

  /* default flags */
  id |= SHADER_CAST_SHADOW;

  return id;
}

void ShaderManager::device_update_pre(Device * /*device*/,
                                      DeviceScene *dscene,
                                      Scene *scene,
                                      Progress & /*progress*/)
{
  /* This optimizes the shader graphs, but does not update anything on the device yet.
   * After this we'll know the kernel features actually used, to load the kernels. */
  if (!need_update()) {
    return;
  }

  /* BEVEL: BV-LOOKDEV-CLAY begin */
  /* Fast-path: when only the viewport lookdev override mode changed and the SVM jump-table
   * and clay/wireframe tail programs are already compiled, skip all graph finalization. */
  if (update_flags == SHADER_LOOKDEV_OVERRIDE && bevel_can_fast_swap_lookdev(scene, dscene)) {
    return;
  }
  /* BEVEL: BV-LOOKDEV-CLAY end */

  uint id = 0;
  for (Shader *shader : scene->shaders) {
    shader->id = id++;
  }

  /* Those shaders should always be compiled as they are used as a fallback if a shader cannot be
   * found, e.g. bad shader index for the triangle shaders on a Mesh. */
  assert(scene->default_surface->reference_count() != 0);
  assert(scene->default_light->reference_count() != 0);
  assert(scene->default_background->reference_count() != 0);
  assert(scene->default_empty->reference_count() != 0);
  assert(scene->default_gsplat->reference_count() != 0);

  /* Preprocess shader graph. */
  bool has_volumes = false;
  /* BEVEL: BV-DISP begin */
  const bool bevel_enabled = scene->integrator && scene->integrator->get_bevel_enabled();
  /* BEVEL: BV-DISP end */
  /* BEVEL: BV-LT03 begin */
  const bool bevel_lt03_on = bevel_enabled && scene->integrator->get_bevel_lt03_glass_shadows();
  /* BEVEL: BV-LT03 end */

  for (Shader *shader : scene->shaders) {
    /* BEVEL: P15-B3 begin */
    const bool prev_shadow_trans = shader->has_surface_shadow_transparency();
    const bool prev_forced_trans = shader->bevel_forced_transparent;
    const bool prev_surf_trans = shader->has_surface_transparent;
    /* BEVEL: P15-B3 end */
    /* BEVEL: BV-SVM-OPT begin */
    shader->bevel_svm_opt_active = bevel_enabled && !use_osl();
    /* BEVEL: BV-SVM-OPT end */
    if (shader->is_modified()) {
      ShaderNode *output = shader->graph->output();
      /* BEVEL: BV-DISP begin */
      shader->has_displacement = output->input("Displacement")->link != nullptr;
      const DisplacementMethod disp_method = bevel_disp_effective_method(shader, bevel_enabled);
      shader->has_bump_from_displacement = (disp_method != DISPLACE_TRUE) &&
                                           output->input("Surface")->link &&
                                           output->input("Displacement")->link;
      shader->has_bssrdf_bump = shader->has_bump_from_displacement;

      shader->graph->finalize(
          scene, shader->has_bump_from_displacement, disp_method == DISPLACE_BOTH);
      /* BEVEL: BV-DISP end */

      shader->has_surface = output->input("Surface")->link != nullptr;
      shader->has_surface_transparent = false;
      shader->has_surface_raytrace = false;
      shader->has_surface_bssrdf = false;
      shader->has_surface_spatial_varying = false;
      shader->has_volume = output->input("Volume")->link != nullptr;
      shader->has_volume_spatial_varying = false;
      shader->has_volume_attribute_dependency = false;
      shader->has_displacement = output->input("Displacement")->link != nullptr;
      shader->has_bump_from_surface = false;
      shader->has_dispersion = false;

      /* Determine both properties. */
      shader->has_light_path_node = false;
      shader->has_aov_output_node = false;
      shader->has_time_dependency = false;
      for (ShaderNode *node : shader->graph->nodes) {
        if (node->special_type == SHADER_SPECIAL_TYPE_LIGHT_PATH) {
          /* TODO: check if the light path node is linked to the volume output. */
          shader->has_light_path_node = true;
        }
        else if (node->special_type == SHADER_SPECIAL_TYPE_OUTPUT_AOV) {
          shader->has_aov_output_node = true;
        }
        else if (node->special_type == SHADER_SPECIAL_TYPE_SCENE_TIME) {
          shader->has_time_dependency = true;
        }
      }

      /* BEVEL: BV-LIGHT-RAY-FAST begin */
      /* Compute emission sampling after graph finalization so `LightManager::bevel_should_use_light_tree()`
       * (invoked in `Scene::update_kernel_features()` before `ShaderManager::device_update_post()`)
       * counts active emissive mesh triangles accurately on the first render. */
      if (bevel_enabled && !use_osl()) {
        shader->estimate_emission();
      }
      /* BEVEL: BV-LIGHT-RAY-FAST end */
    }

    /* BEVEL: BV-DISP begin */
    bevel_disp_set_shader_active(shader, bevel_disp_shader_wants_true_disp(shader, bevel_enabled));
    /* BEVEL: BV-DISP end */

    /* BEVEL: BV-LT03 begin */
    const bool prev_arch_glass = shader->bevel_is_arch_glass;
    shader->bevel_is_arch_glass = false;
    shader->bevel_has_rough_glass = false;
    if (shader->bevel_forced_transparent && shader->graph) {
      bool truly_transparent = false;
      for (ShaderNode *node : shader->graph->nodes) {
        if (node->has_surface_transparent()) {
          truly_transparent = true;
          break;
        }
      }
      shader->has_surface_transparent = truly_transparent;
      shader->bevel_forced_transparent = false;
    }

    if (bevel_enabled && shader->graph && shader->has_surface) {
      bool has_true_transparent = false;
      bool has_glass_or_refraction = false;
      bool has_rough_glass = false;

      for (ShaderNode *node : shader->graph->nodes) {
        if (node->has_surface_transparent()) {
          has_true_transparent = true;
        }
        if (node->type == GlassBsdfNode::get_node_type()) {
          has_glass_or_refraction = true;
          ShaderInput *rough_in = node->input("Roughness");
          const bool rough_linked = (rough_in && rough_in->link != nullptr);
          const float r_val = static_cast<const GlassBsdfNode *>(node)->get_roughness();
          if (rough_linked || r_val > 0.0f) {
            has_rough_glass = true;
          }
        }
        else if (node->type == RefractionBsdfNode::get_node_type()) {
          has_glass_or_refraction = true;
          ShaderInput *rough_in = node->input("Roughness");
          const bool rough_linked = (rough_in && rough_in->link != nullptr);
          const float r_val = static_cast<const RefractionBsdfNode *>(node)->get_roughness();
          if (rough_linked || r_val > 0.0f) {
            has_rough_glass = true;
          }
        }
        else if (node->type == PrincipledBsdfNode::get_node_type()) {
          const PrincipledBsdfNode *principled = static_cast<const PrincipledBsdfNode *>(node);
          ShaderInput *tw_in = node->input("Transmission Weight");
          const bool has_tx = (principled->get_transmission_weight() > 0.0f) ||
                              (tw_in && tw_in->link && principled->get_transmission_weight() >= 0.0f);
          ShaderInput *rough_in = node->input("Roughness");
          const bool rough_linked = (rough_in && rough_in->link != nullptr);
          const float rough_val = principled->get_roughness();
          if (has_tx) {
            has_glass_or_refraction = true;
            if (rough_linked || rough_val > 0.0f) {
              has_rough_glass = true;
            }
          }
        }
      }

      shader->bevel_has_rough_glass = has_rough_glass;
      if (bevel_lt03_on && has_glass_or_refraction && shader->get_use_transparent_shadow()) {
        shader->bevel_is_arch_glass = true;
        if (!shader->has_surface_transparent && !has_true_transparent) {
          shader->has_surface_transparent = true;
          shader->bevel_forced_transparent = true;
        }
      }
    }

    if ((shader->bevel_is_arch_glass != prev_arch_glass ||
         shader->has_surface_shadow_transparency() != prev_shadow_trans ||
         shader->bevel_forced_transparent != prev_forced_trans ||
         shader->has_surface_transparent != prev_surf_trans) &&
        scene->object_manager)
    {
      scene->object_manager->need_flags_update = true;
    }
    /* BEVEL: BV-LT03 end */

    /* BEVEL: BV-LOOKDEV-CLAY begin */
    /* Independent of BV-LT03 so CLAY_PRESERVE_GLASS preserves glass and transparent windows even
     * when BV-LT03 is disabled. Deliberately avoids blindly trusting `has_surface_transparent`,
     * which triggers on opaque PBR library materials authored with unlinked `Alpha = 0.9999`
     * (below `1 - CLOSURE_WEIGHT_CUTOFF`) and on Huang hair shaders. */
    shader->bevel_has_glass = false;
    shader->bevel_has_lookdev_transparency = false;
    if (shader->graph && shader->has_surface) {
      for (ShaderNode *node : shader->graph->nodes) {
        if (node->type == GlassBsdfNode::get_node_type() ||
            node->type == RefractionBsdfNode::get_node_type())
        {
          shader->bevel_has_glass = true;
        }
        else if (node->type == TransparentBsdfNode::get_node_type() ||
                 node->type == RayPortalBsdfNode::get_node_type())
        {
          shader->bevel_has_lookdev_transparency = true;
        }
        else if (node->type == PrincipledBsdfNode::get_node_type()) {
          const PrincipledBsdfNode *principled = static_cast<const PrincipledBsdfNode *>(node);
          const ShaderInput *tw_in = node->input("Transmission Weight");
          if (principled->get_transmission_weight() > 0.01f ||
              (tw_in != nullptr && tw_in->link != nullptr))
          {
            shader->bevel_has_glass = true;
          }
          const ShaderInput *alpha_in = node->input("Alpha");
          if ((alpha_in != nullptr && alpha_in->link != nullptr) ||
              principled->get_alpha() < 0.99f)
          {
            shader->bevel_has_lookdev_transparency = true;
          }
        }
      }
    }
    /* BEVEL: BV-LOOKDEV-CLAY end */

    if (shader->reference_count()) {
      has_volumes |= shader->has_volume;
    }
  }

  /* Set this early as it is needed by volume rendering passes. */
  KernelIntegrator *kintegrator = &dscene->data.integrator;
  if (bool(kintegrator->use_volumes) != has_volumes) {
    scene->tag_has_volume_modified();
    kintegrator->use_volumes = has_volumes;
  }
}

void ShaderManager::device_update_post(Device *device,
                                       DeviceScene *dscene,
                                       Scene *scene,
                                       Progress &progress)
{
  device_update_specific(device, dscene, scene, progress);

  /* This runs after kernels have been loaded, so can copy to device. */
  dscene->shaders.copy_to_device_if_modified();
  dscene->svm_nodes.copy_to_device_if_modified();
}

/* BEVEL: BV-VOL-FAST begin */
namespace {

bool bevel_scene_has_non_voxel_attr(const Scene *scene, const ustring name)
{
  if (name.empty()) {
    return false;
  }
  if (scene == nullptr) {
    return true;
  }
  for (const Object *object : scene->objects) {
    for (const ParamValue &param : object->attributes) {
      if (param.name() == name) {
        return true;
      }
    }
  }
  const AttributeStandard std_attr = Attribute::name_standard(name);
  for (const Geometry *geom : scene->geometry) {
    const Attribute *attr = geom->attributes.find(name);
    if (attr == nullptr && std_attr != ATTR_STD_NONE) {
      attr = geom->attributes.find(std_attr);
    }
    if (attr != nullptr &&
        (attr->element == ATTR_ELEMENT_MESH || attr->element == ATTR_ELEMENT_OBJECT))
    {
      return true;
    }
  }
  return false;
}

/* Walk a finalized homogeneous volume subgraph from `output->input("Volume")->link` and compute
 * its exact constant extinction `sigma_t` matching `kernel/svm/closure.h`. Returns `false` on any
 * linked/unsupported/negative/spatial-varying node so the kernel falls back to exact SVM. */
bool bevel_extract_constant_volume_extinction(ShaderOutput *out,
                                              float3 &sigma_t,
                                              const Scene *scene,
                                              const int depth = 0)
{
  if (out == nullptr || out->parent == nullptr || depth > 32) {
    return false;
  }

  ShaderNode *node = out->parent;
  const NodeType *type = node->type;

  if (type == AbsorptionVolumeNode::get_node_type()) {
    if (node->input("Color")->link != nullptr || node->input("Density")->link != nullptr) {
      return false;
    }
    const auto *vol = static_cast<const AbsorptionVolumeNode *>(node);
    const float d = fmaxf(vol->get_density(), 0.0f);
    const float3 color = vol->get_color();
    if (d > 0.0f && (color.x > 1.0f || color.y > 1.0f || color.z > 1.0f)) {
      return false;
    }
    sigma_t = (one_float3() - color) * d;
    return true;
  }

  if (type == ScatterVolumeNode::get_node_type()) {
    if (node->input("Color")->link != nullptr || node->input("Density")->link != nullptr) {
      return false;
    }
    const auto *vol = static_cast<const ScatterVolumeNode *>(node);
    const float d = fmaxf(vol->get_density(), 0.0f);
    const float3 color = vol->get_color();
    if (d > 0.0f && (color.x < 0.0f || color.y < 0.0f || color.z < 0.0f)) {
      return false;
    }
    sigma_t = color * d;
    return true;
  }

  if (type == VolumeCoefficientsNode::get_node_type()) {
    if (node->input("Scatter Coefficients")->link != nullptr ||
        node->input("Absorption Coefficients")->link != nullptr)
    {
      return false;
    }
    const auto *vol = static_cast<const VolumeCoefficientsNode *>(node);
    const float3 sum = vol->get_scatter_coeffs() + vol->get_absorption_coeffs();
    if (sum.x < 0.0f || sum.y < 0.0f || sum.z < 0.0f) {
      return false;
    }
    sigma_t = sum;
    return true;
  }

  if (type == PrincipledVolumeNode::get_node_type()) {
    if (node->input("Density")->link != nullptr || node->input("Color")->link != nullptr ||
        node->input("Absorption Color")->link != nullptr)
    {
      return false;
    }
    const auto *pvol = static_cast<const PrincipledVolumeNode *>(node);
    const float d = fmaxf(pvol->get_density(), 0.0f);
    if (d <= 0.0f) {
      sigma_t = zero_float3();
      return true;
    }
    if (bevel_scene_has_non_voxel_attr(scene, pvol->get_density_attribute()) ||
        bevel_scene_has_non_voxel_attr(scene, pvol->get_color_attribute()))
    {
      return false;
    }
    const float3 color = pvol->get_color();
    const float3 raw_abs_color = pvol->get_absorption_color();
    if (color.x < 0.0f || color.y < 0.0f || color.z < 0.0f || raw_abs_color.x < 0.0f ||
        raw_abs_color.y < 0.0f || raw_abs_color.z < 0.0f)
    {
      return false;
    }
    const float3 abs_color = make_float3(
        sqrtf(raw_abs_color.x), sqrtf(raw_abs_color.y), sqrtf(raw_abs_color.z));
    const float3 absorption = max(one_float3() - color, zero_float3()) *
                              max(one_float3() - abs_color, zero_float3());
    sigma_t = (color + absorption) * d;
    return true;
  }

  if (type == EmissionNode::get_node_type()) {
    sigma_t = zero_float3();
    return true;
  }

  if (type == AddClosureNode::get_node_type()) {
    ShaderInput *cl1 = node->input("Closure1");
    ShaderInput *cl2 = node->input("Closure2");
    float3 s1 = zero_float3();
    float3 s2 = zero_float3();
    if (cl1 != nullptr && cl1->link != nullptr &&
        !bevel_extract_constant_volume_extinction(cl1->link, s1, scene, depth + 1))
    {
      return false;
    }
    if (cl2 != nullptr && cl2->link != nullptr &&
        !bevel_extract_constant_volume_extinction(cl2->link, s2, scene, depth + 1))
    {
      return false;
    }
    sigma_t = s1 + s2;
    return true;
  }

  if (type == MixClosureNode::get_node_type()) {
    ShaderInput *fac_in = node->input("Fac");
    if (fac_in != nullptr && fac_in->link != nullptr) {
      return false;
    }
    const auto *mix_node = static_cast<const MixClosureNode *>(node);
    const float fac = saturatef(mix_node->get_fac());
    ShaderInput *cl1 = node->input("Closure1");
    ShaderInput *cl2 = node->input("Closure2");
    float3 s1 = zero_float3();
    float3 s2 = zero_float3();
    if (fac < 1.0f && cl1 != nullptr && cl1->link != nullptr &&
        !bevel_extract_constant_volume_extinction(cl1->link, s1, scene, depth + 1))
    {
      return false;
    }
    if (fac > 0.0f && cl2 != nullptr && cl2->link != nullptr &&
        !bevel_extract_constant_volume_extinction(cl2->link, s2, scene, depth + 1))
    {
      return false;
    }
    sigma_t = (1.0f - fac) * s1 + fac * s2;
    return true;
  }

  return false;
}

}  // namespace
/* BEVEL: BV-VOL-FAST end */

void ShaderManager::device_update_common(Device * /*device*/,
                                         DeviceScene *dscene,
                                         Scene *scene,
                                         Progress & /*progress*/)
{
  /* BEVEL: P15-B3 begin */
  /* Record prior per-shader SD_HAS_TRANSPARENT_SHADOW bits before freeing `dscene->shaders` so
   * interactive shader edits (e.g. Principled Alpha 1.0 <-> 0.5, volume/arch-glass changes)
   * refresh `SD_OBJECT_BEVEL_HAS_TRANSPARENT_SHADOW` via `object_manager->need_flags_update`
   * without triggering a spurious full geometry/BVH rebuild. */
  vector<uint8_t> prev_transparent_shadow;
  const bool had_prev_shaders = (dscene->shaders.size() > 0);
  if (had_prev_shaders) {
    prev_transparent_shadow.resize(dscene->shaders.size());
    const KernelShader *prev_kshader = dscene->shaders.data();
    for (size_t i = 0; i < dscene->shaders.size(); ++i) {
      prev_transparent_shadow[i] = (prev_kshader[i].flags & SD_HAS_TRANSPARENT_SHADOW) != 0;
    }
  }
  bool transparent_shadow_flags_changed = false;
  /* BEVEL: P15-B3 end */

  dscene->shaders.free();

  if (scene->shaders.empty()) {
    /* BEVEL: P15-B3 begin */
    if (had_prev_shaders && scene->object_manager) {
      scene->object_manager->need_flags_update = true;
    }
    /* BEVEL: P15-B3 end */
    return;
  }

  KernelShader *kshader = dscene->shaders.alloc(scene->shaders.size());
  bool has_transparent_shadow = false;
  size_t shader_idx = 0;

  for (Shader *shader : scene->shaders) {
    uint flag = 0;

    if (shader->emission_sampling == EMISSION_SAMPLING_FRONT) {
      flag |= SD_MIS_FRONT;
    }
    else if (shader->emission_sampling == EMISSION_SAMPLING_BACK) {
      flag |= SD_MIS_BACK;
    }
    else if (shader->emission_sampling == EMISSION_SAMPLING_FRONT_BACK) {
      flag |= SD_MIS_FRONT | SD_MIS_BACK;
    }

    if (!is_zero(shader->emission_estimate)) {
      flag |= SD_HAS_EMISSION;
    }
    if ((shader->has_surface_transparent ||
         /* BEVEL: BV-LT03 begin */
         shader->bevel_is_arch_glass
         /* BEVEL: BV-LT03 end */
         ) &&
        shader->get_use_transparent_shadow())
    {
      flag |= SD_HAS_TRANSPARENT_SHADOW;
    }
    /* BEVEL: BV-B2-1 begin */
    if (shader->has_surface_transparent && !shader->bevel_forced_transparent) {
      flag |= SD_BEVEL_HAS_SURFACE_TRANSPARENT;
    }
    /* BEVEL: BV-B2-1 end */
    if (shader->has_surface_raytrace) {
      flag |= SD_HAS_RAYTRACE;
    }
    if (shader->has_volume) {
      flag |= SD_HAS_VOLUME;
      /* todo: this could check more fine grained, to skip useless volumes
       * enclosed inside an opaque bsdf.
       */
      flag |= SD_HAS_TRANSPARENT_SHADOW;
    }
    /* in this case we can assume transparent surface */
    if (shader->has_volume_connected && !shader->has_surface) {
      flag |= SD_HAS_ONLY_VOLUME;
    }
    if (shader->has_volume && shader->has_volume_spatial_varying) {
      flag |= SD_HETEROGENEOUS_VOLUME;
    }
    if (shader->has_volume_attribute_dependency) {
      flag |= SD_NEED_VOLUME_ATTRIBUTES;
    }
    if (shader->has_bssrdf_bump) {
      flag |= SD_HAS_BSSRDF_BUMP;
    }
    if (shader->get_volume_sampling_method() == VOLUME_SAMPLING_EQUIANGULAR) {
      flag |= SD_VOLUME_EQUIANGULAR;
    }
    if (shader->get_volume_sampling_method() == VOLUME_SAMPLING_MULTIPLE_IMPORTANCE) {
      flag |= SD_VOLUME_MIS;
    }
    if (shader->get_volume_interpolation_method() == VOLUME_INTERPOLATION_CUBIC) {
      flag |= SD_VOLUME_CUBIC;
    }
    if (shader->has_bump_from_displacement) {
      flag |= SD_HAS_BUMP_FROM_DISPLACEMENT;
    }
    if (shader->has_bump_from_surface) {
      flag |= SD_HAS_BUMP_FROM_SURFACE;
    }
    /* BEVEL: BV-DISP begin */
    const bool bevel_enabled = scene->integrator && scene->integrator->get_bevel_enabled();
    if (bevel_disp_effective_method(shader, bevel_enabled) != DISPLACE_BUMP) {
      flag |= SD_HAS_DISPLACEMENT;
    }
    /* BEVEL: BV-DISP end */
    if (shader->get_use_bump_map_correction()) {
      flag |= SD_USE_BUMP_MAP_CORRECTION;
    }

    /* constant emission check */
    if (shader->emission_is_constant) {
      flag |= SD_HAS_CONSTANT_EMISSION;
    }

    if (shader->has_light_path_node) {
      flag |= SD_HAS_LIGHT_PATH_NODE;
    }
    if (shader->has_dispersion) {
      flag |= SD_REQUIRES_WAVELENGTH;
    }

    const uint32_t cryptomatte_id = util_murmur_hash3(
        shader->name.c_str(), shader->name.length(), 0);

    /* regular shader */
    kshader->flags = flag;
    kshader->pass_id = shader->get_pass_id();
    kshader->constant_emission[0] = shader->emission_estimate.x;
    kshader->constant_emission[1] = shader->emission_estimate.y;
    kshader->constant_emission[2] = shader->emission_estimate.z;
    kshader->cryptomatte_id = util_hash_to_float(cryptomatte_id);
    /* BEVEL: Phase 2C begin */
    uint16_t bevel_flags = BEVEL_SHADER_FLAG_NONE;
    int bevel_pad3 = 0;
    if (bevel_enabled) {
      if (shader->bevel_is_arch_glass) {
        bevel_flags |= BEVEL_SHADER_FLAG_ARCH_GLASS;
      }
      if (shader->bevel_has_rough_glass) {
        bevel_flags |= BEVEL_SHADER_FLAG_ROUGH_GLASS;
      }
      if (shader->get_bevel_round_edges_cache()) {
        bevel_flags |= BEVEL_SHADER_FLAG_ROUND_EDGES;
      }
      /* BEVEL: BV-VOL-FAST begin */
      if (!use_osl() && shader->graph && shader->has_volume &&
          !shader->has_volume_spatial_varying && !shader->has_light_path_node)
      {
        ShaderOutput *vol_out = shader->graph->output()->input("Volume")->link;
        float3 sigma_t = zero_float3();
        uint16_t vol_flag = BEVEL_SHADER_FLAG_NONE;
        int vol_packed = 0;
        if (bevel_extract_constant_volume_extinction(vol_out, sigma_t, scene) &&
            bevel_vol_pack_extinction(sigma_t, &vol_flag, &vol_packed))
        {
          bevel_flags |= vol_flag;
          bevel_pad3 = vol_packed;
        }
      }
      /* BEVEL: BV-VOL-FAST end */
    }
    kshader->pad2 = static_cast<int>(bevel_shader_pack_meta(bevel_flags, 0));
    kshader->pad3 = bevel_pad3;
    /* BEVEL: Phase 2C end */
    kshader++;

    has_transparent_shadow |= (flag & SD_HAS_TRANSPARENT_SHADOW) != 0;

    /* BEVEL: P15-B3 begin */
    const uint8_t cur_transparent_shadow = (flag & SD_HAS_TRANSPARENT_SHADOW) != 0;
    if (had_prev_shaders &&
        (shader_idx >= prev_transparent_shadow.size() ||
         prev_transparent_shadow[shader_idx] != cur_transparent_shadow))
    {
      transparent_shadow_flags_changed = true;
    }
    ++shader_idx;
    /* BEVEL: P15-B3 end */
  }

  /* BEVEL: P15-B3 begin */
  if (had_prev_shaders && prev_transparent_shadow.size() != scene->shaders.size()) {
    transparent_shadow_flags_changed = true;
  }
  if (transparent_shadow_flags_changed && scene->object_manager) {
    scene->object_manager->need_flags_update = true;
  }
  /* BEVEL: P15-B3 end */

  /* lookup tables */
  KernelTables *ktables = &dscene->data.tables;
  ktables->ggx_E = ensure_bsdf_table(dscene, scene, table_ggx_E);
  ktables->ggx_Eavg = ensure_bsdf_table(dscene, scene, table_ggx_Eavg);
  ktables->ggx_glass_E = ensure_bsdf_table(dscene, scene, table_ggx_glass_E);
  ktables->ggx_glass_Eavg = ensure_bsdf_table(dscene, scene, table_ggx_glass_Eavg);
  ktables->ggx_glass_inv_E = ensure_bsdf_table(dscene, scene, table_ggx_glass_inv_E);
  ktables->ggx_glass_inv_Eavg = ensure_bsdf_table(dscene, scene, table_ggx_glass_inv_Eavg);
  ktables->sheen_ltc = ensure_bsdf_table(dscene, scene, table_sheen_ltc);
  ktables->ggx_gen_schlick_ior_s = ensure_bsdf_table(dscene, scene, table_ggx_gen_schlick_ior_s);
  ktables->ggx_gen_schlick_s = ensure_bsdf_table(dscene, scene, table_ggx_gen_schlick_s);

  if (thin_film_table_offset_ == TABLE_OFFSET_INVALID) {
    thin_film_table_offset_ = scene->lookup_tables->add_table(dscene, thin_film_table);
  }
  dscene->data.tables.thin_film_table = (int)thin_film_table_offset_;

  /* integrator */
  KernelIntegrator *kintegrator = &dscene->data.integrator;
  /* TODO(sergey): De-duplicate with flags set in integrator.cpp. */
  kintegrator->transparent_shadows = has_transparent_shadow;

  /* film */
  KernelFilm *kfilm = &dscene->data.film;
  /* color space, needs to be here because e.g. displacement shaders could depend on it */
  kfilm->xyz_to_r = make_float4(xyz_to_r);
  kfilm->xyz_to_g = make_float4(xyz_to_g);
  kfilm->xyz_to_b = make_float4(xyz_to_b);
  kfilm->rgb_to_y = make_float4(rgb_to_y);
  kfilm->white_xyz = make_float4(white_xyz);
  kfilm->rec709_to_r = make_float4(rec709_to_r);
  kfilm->rec709_to_g = make_float4(rec709_to_g);
  kfilm->rec709_to_b = make_float4(rec709_to_b);
  kfilm->is_rec709 = scene_linear_interop_id == "lin_rec709_scene";
}

void ShaderManager::device_free_common(Device * /*device*/, DeviceScene *dscene, Scene *scene)
{
  for (auto &entry : bsdf_tables) {
    scene->lookup_tables->remove_table(&entry.second);
  }
  bsdf_tables.clear();
  scene->lookup_tables->remove_table(&thin_film_table_offset_);
  thin_film_table_offset_ = TABLE_OFFSET_INVALID;

  dscene->shaders.free();
}

void ShaderManager::add_default(Scene *scene)
{
  /* default surface */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();

    PrincipledBsdfNode *bsdf = graph->create_node<PrincipledBsdfNode>();
    graph->connect(bsdf->output("BSDF"), graph->output()->input("Surface"));

    Shader *shader = scene->create_node<Shader>();
    shader->name = "default_surface";
    shader->set_graph(std::move(graph));
    shader->reference();
    scene->default_surface = shader;
    shader->tag_update(scene);
  }

  /* default volume */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();

    PrincipledVolumeNode *principled = graph->create_node<PrincipledVolumeNode>();

    graph->connect(principled->output("Volume"), graph->output()->input("Volume"));

    Shader *shader = scene->create_node<Shader>();
    shader->name = "default_volume";
    shader->set_graph(std::move(graph));
    scene->default_volume = shader;
    shader->tag_update(scene);
    /* No default reference for the volume to avoid compiling volume kernels if there are no
     * actual volumes in the scene */
  }

  /* default light */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();

    EmissionNode *emission = graph->create_node<EmissionNode>();
    emission->set_color(make_float3(0.8f, 0.8f, 0.8f));
    emission->set_strength(0.0f);

    graph->connect(emission->output("Emission"), graph->output()->input("Surface"));

    Shader *shader = scene->create_node<Shader>();
    shader->name = "default_light";
    shader->set_graph(std::move(graph));
    shader->reference();
    scene->default_light = shader;
    shader->tag_update(scene);
  }

  /* default background */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();

    Shader *shader = scene->create_node<Shader>();
    shader->name = "default_background";
    shader->set_graph(std::move(graph));
    shader->reference();
    scene->default_background = shader;
    shader->tag_update(scene);
  }

  /* default empty */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();

    Shader *shader = scene->create_node<Shader>();
    shader->name = "default_empty";
    shader->set_graph(std::move(graph));
    shader->reference();
    scene->default_empty = shader;
    shader->tag_update(scene);
  }

  /* Default Gaussian splat. */
  {
    unique_ptr<ShaderGraph> graph = make_unique<ShaderGraph>();

    AttributeNode *attribute = graph->create_node<AttributeNode>();
    attribute->set_attribute(ustring("radiance"));
    EmissionNode *emission = graph->create_node<EmissionNode>();
    emission->set_strength(1.0f);
    graph->connect(attribute->output("Color"), emission->input("Color"));
    graph->connect(emission->output("Emission"), graph->output()->input("Surface"));

    Shader *shader = scene->create_node<Shader>();
    shader->name = "default_gsplat";
    shader->set_graph(std::move(graph));
    shader->reference();
    scene->default_gsplat = shader;
    shader->tag_update(scene);
  }
}

uint64_t ShaderManager::get_graph_kernel_features(ShaderGraph *graph)
{
  uint64_t kernel_features = 0;

  for (ShaderNode *node : graph->nodes) {
    kernel_features |= node->get_feature();
    if (node->special_type == SHADER_SPECIAL_TYPE_CLOSURE) {
      BsdfBaseNode *bsdf_node = static_cast<BsdfBaseNode *>(node);
      if (CLOSURE_IS_VOLUME(bsdf_node->get_closure_type())) {
        kernel_features |= KERNEL_FEATURE_NODE_VOLUME;
      }
    }
    if (node->has_surface_bssrdf()) {
      kernel_features |= KERNEL_FEATURE_SUBSURFACE;
    }
    if (node->has_surface_transparent()) {
      kernel_features |= KERNEL_FEATURE_TRANSPARENT;
    }
  }

  return kernel_features;
}

uint64_t ShaderManager::get_kernel_features(Scene *scene)
{
  uint64_t kernel_features = KERNEL_FEATURE_NODE_BSDF | KERNEL_FEATURE_NODE_EMISSION;
  /* BEVEL: BV-DISP begin */
  const bool bevel_enabled = scene->integrator && scene->integrator->get_bevel_enabled();
  /* BEVEL: BV-DISP end */
  for (int i = 0; i < scene->shaders.size(); i++) {
    Shader *shader = scene->shaders[i];
    if (!shader->reference_count()) {
      continue;
    }

    /* Gather requested features from all the nodes from the graph nodes. */
    kernel_features |= get_graph_kernel_features(shader->graph.get());
    ShaderNode *output_node = shader->graph->output();
    if (output_node->input("Displacement")->link != nullptr) {
      kernel_features |= KERNEL_FEATURE_NODE_BUMP;
      /* BEVEL: BV-DISP begin */
      if (bevel_disp_effective_method(shader, bevel_enabled) == DISPLACE_BOTH) {
        kernel_features |= KERNEL_FEATURE_NODE_BUMP_STATE;
      }
      /* BEVEL: BV-DISP end */
    }
    /* On top of volume nodes, also check if we need volume sampling because
     * e.g. an Emission node would slip through the KERNEL_FEATURE_NODE_VOLUME check */
    if (shader->has_volume_connected) {
      kernel_features |= KERNEL_FEATURE_VOLUME;
    }
    /* BEVEL: BV-LT03 begin */
    if (shader->bevel_is_arch_glass && shader->get_use_transparent_shadow()) {
      kernel_features |= KERNEL_FEATURE_TRANSPARENT;
    }
    /* BEVEL: BV-LT03 end */
  }

  if (use_osl()) {
    kernel_features |= KERNEL_FEATURE_OSL_SHADING;
  }

  return kernel_features;
}

float ShaderManager::linear_rgb_to_gray(const float3 c)
{
  return dot(c, rgb_to_y);
}

float3 ShaderManager::rec709_to_scene_linear(const float3 c)
{
  return to_local(c, rec709_to_r, rec709_to_g, rec709_to_b);
}

string ShaderManager::get_cryptomatte_materials(Scene *scene)
{
  string manifest = "{";
  unordered_set<ustring> materials;
  for (Shader *shader : scene->shaders) {
    if (materials.contains(shader->name)) {
      continue;
    }
    materials.insert(shader->name);
    const uint32_t cryptomatte_id = util_murmur_hash3(
        shader->name.c_str(), shader->name.length(), 0);
    manifest += string_printf("\"%s\":\"%08x\",", shader->name.c_str(), cryptomatte_id);
  }
  manifest[manifest.size() - 1] = '}';
  return manifest;
}

void ShaderManager::tag_update(Scene * /*scene*/, uint32_t /*flag*/)
{
  /* update everything for now */
  update_flags = ShaderManager::UPDATE_ALL;
}

/* BEVEL: BV-LOOKDEV-CLAY begin */
void ShaderManager::set_bevel_lookdev_override(Scene * /*scene*/, BevelLookdevOverride mode)
{
  if (use_osl()) {
    /* Safe no-op when OSL shading is active. */
    return;
  }
  if (mode < BEVEL_LOOKDEV_OFF || mode >= BEVEL_LOOKDEV_NUM) {
    mode = BEVEL_LOOKDEV_OFF;
  }
  if (mode != bevel_lookdev_override_) {
    bevel_lookdev_override_ = mode;
    /* Tag ONLY `SHADER_LOOKDEV_OVERRIDE` (never `SHADER_MODIFIED`) so `SVMShaderManager`
     * takes the `< 0.2 ms` in-place jump-table hot-swap path without recompiling graphs. */
    update_flags |= SHADER_LOOKDEV_OVERRIDE;
  }
}
/* BEVEL: BV-LOOKDEV-CLAY end */

bool ShaderManager::need_update() const
{
  return update_flags != UPDATE_NONE;
}

void ShaderManager::compute_thin_film_table(const Transform &xyz_to_rgb)
{
  /* Our implementation of Thin Film Fresnel is based on
   * "A Practical Extension to Microfacet Theory for the Modeling of Varying Iridescence"
   * by Laurent Belcour and Pascal Barla
   * (https://belcour.github.io/blog/research/publication/2017/05/01/brdf-thin-film.html).
   *
   * The idea there is that for a naive implementation of Thin Film interference, you'd compute
   * the reflectivity for a given wavelength using Airy summation, and then numerically integrate
   * the product of this reflectivity function and the Color Matching Functions of the colorspace
   * you're working in to obtain the RGB (or XYZ) values.
   * However, this integration would require too many evaluations to be practical.
   * Therefore, they reformulate the computation as a rapidly converging series involving the
   * Fourier transform of the CMFs.
   *
   * Specifically, we need to:
   * - Compute the RGB CMFs from the XYZ CMFs using the working color space's XYZ-to-RGB matrix
   * - Resample the RGB CMFs to be parametrized by frequency instead of wavelength as usual
   * - Compute the FFT of the CMFs
   * - Store the result as a LUT
   * - Look up the values for each channel at runtime based on the optical path difference and
   *   phase shift.
   *
   * Computing an FFT here would be annoying, so we'd like to precompute it, but we only know
   * the XYZ-to-RGB matrix at runtime. Luckily, both resampling and FFT are linear operations,
   * so we can precompute the FFT of the resampled XYZ CMFs and then multiply each entry with
   * the XYZ-to-RGB matrix to get the RGB LUT.
   *
   * That's what this function does: We load the precomputed values, convert to RGB, normalize
   * the result to make the DC term equal to 1, and then store that into the final table that's
   * used by the kernel.
   */
  assert(sizeof(table_thin_film_cmf) == 6 * THIN_FILM_TABLE_SIZE * sizeof(float));
  thin_film_table.resize(6 * THIN_FILM_TABLE_SIZE);

  float3 normalization;
  for (int i = 0; i < THIN_FILM_TABLE_SIZE; i++) {
    const float *table_row = table_thin_film_cmf[i];
    /* Load precomputed resampled Fourier-transformed XYZ CMFs. */
    const float3 xyzReal = make_float3(table_row[0], table_row[1], table_row[2]);
    const float3 xyzImag = make_float3(table_row[3], table_row[4], table_row[5]);

    /* Linearly combine precomputed data to produce the RGB equivalents. Works since both
     * resampling and Fourier transformation are linear operations. */
    const float3 rgbReal = transform_direction(&xyz_to_rgb, xyzReal);
    const float3 rgbImag = transform_direction(&xyz_to_rgb, xyzImag);

    /* We normalize all entries by the first element. Since that is the DC component, it normalizes
     * the CMF (in non-Fourier space) to an area of 1. */
    if (i == 0) {
      normalization = 1.0f / rgbReal;
    }

    /* Store in lookup table. */
    thin_film_table[i + 0 * THIN_FILM_TABLE_SIZE] = rgbReal.x * normalization.x;
    thin_film_table[i + 1 * THIN_FILM_TABLE_SIZE] = rgbReal.y * normalization.y;
    thin_film_table[i + 2 * THIN_FILM_TABLE_SIZE] = rgbReal.z * normalization.z;
    thin_film_table[i + 3 * THIN_FILM_TABLE_SIZE] = rgbImag.x * normalization.x;
    thin_film_table[i + 4 * THIN_FILM_TABLE_SIZE] = rgbImag.y * normalization.y;
    thin_film_table[i + 5 * THIN_FILM_TABLE_SIZE] = rgbImag.z * normalization.z;
  }
}

void ShaderManager::init_xyz_transforms()
{
  const Transform xyz_to_rgb = ColorSpaceManager::get_xyz_to_scene_linear_rgb();

  scene_linear_interop_id = ColorSpaceManager::get_scene_linear_interop_id();

  if (scene_linear_interop_id == "lin_rec709_scene") {
    rec709_to_r = make_float3(1.0f, 0.0f, 0.0f);
    rec709_to_g = make_float3(0.0f, 1.0f, 0.0f);
    rec709_to_b = make_float3(0.0f, 0.0f, 1.0f);
  }
  else {
    const Transform xyz_to_rec709 = ColorSpaceManager::get_xyz_to_rec709();
    const Transform rec709_to_rgb = xyz_to_rgb * transform_inverse(xyz_to_rec709);
    rec709_to_r = make_float3(rec709_to_rgb.x);
    rec709_to_g = make_float3(rec709_to_rgb.y);
    rec709_to_b = make_float3(rec709_to_rgb.z);
  }

  xyz_to_r = make_float3(xyz_to_rgb.x);
  xyz_to_g = make_float3(xyz_to_rgb.y);
  xyz_to_b = make_float3(xyz_to_rgb.z);

  const Transform rgb_to_xyz = transform_inverse(xyz_to_rgb);
  rgb_to_y = make_float3(rgb_to_xyz.y);
  white_xyz = transform_direction(&rgb_to_xyz, one_float3());

  compute_thin_film_table(xyz_to_rgb);
}

size_t ShaderManager::ensure_bsdf_table_impl(DeviceScene *dscene,
                                             Scene *scene,
                                             const float *table,
                                             const size_t n)
{
  /* Since the BSDF tables are static arrays, we can use their address to identify them. */
  if (!(bsdf_tables.count(table))) {
    vector<float> entries(table, table + n);
    bsdf_tables[table] = scene->lookup_tables->add_table(dscene, entries);
  }
  return bsdf_tables[table];
}

CCL_NAMESPACE_END
