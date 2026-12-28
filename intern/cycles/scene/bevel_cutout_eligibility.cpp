/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-1 -- Fast Cut-Out Shadows eligibility analysis. */

#include "scene/bevel_cutout_eligibility.h"

#include <algorithm>

#include "kernel/types.h"

#include "scene/geometry.h"
#include "scene/image.h"
#include "scene/integrator.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "util/map.h"

CCL_NAMESPACE_BEGIN

const char *bevel_cutout_shader_reject_text(const BevelCutoutShaderReject r)
{
  switch (r) {
    case BEVEL_CUTOUT_SHADER_OK:
      return "eligible";
    case BEVEL_CUTOUT_REJ_NO_CUTOUT:
      return "no image cut-out";
    case BEVEL_CUTOUT_REJ_ALPHA_NOT_IMAGE:
      return "alpha does not come from an image";
    case BEVEL_CUTOUT_REJ_TINTED_TRANSPARENT:
      return "tinted or linked Transparent BSDF";
    case BEVEL_CUTOUT_REJ_UV_PATH:
      return "image vector is not a plain UV map";
    case BEVEL_CUTOUT_REJ_PROJECTION:
      return "image projection is not flat";
    case BEVEL_CUTOUT_REJ_IMAGE_KIND:
      return "image is not a single still";
    case BEVEL_CUTOUT_REJ_NO_TRANSPARENT_SHADOW:
      return "Transparent Shadows off";
    case BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY:
      return "other transparency or holdout in the shader";
    case BEVEL_CUTOUT_REJ_EMISSION:
      return "emission";
    case BEVEL_CUTOUT_REJ_VOLUME:
      return "volume";
    case BEVEL_CUTOUT_REJ_DISPLACEMENT:
      return "true displacement";
    case BEVEL_CUTOUT_REJ_AOV:
      return "AOV output";
    case BEVEL_CUTOUT_REJ_LIGHT_PATH:
      return "Light Path node";
    case BEVEL_CUTOUT_REJ_OSL:
      return "OSL script";
    case BEVEL_CUTOUT_SHADER_REJECT_NUM:
      break;
  }
  return "unknown";
}

const char *bevel_cutout_object_reject_text(const BevelCutoutObjectReject r)
{
  switch (r) {
    case BEVEL_CUTOUT_OBJ_OK:
      return "eligible";
    case BEVEL_CUTOUT_OBJ_NOT_MESH:
      return "not a triangle mesh";
    case BEVEL_CUTOUT_OBJ_SUBDIV:
      return "subdivided";
    case BEVEL_CUTOUT_OBJ_DEFORM_MOTION:
      return "deformation motion blur";
  }
  return "unknown";
}

namespace {

template<typename T> bool is_a(const ShaderNode *node)
{
  return node != nullptr && node->type == T::get_node_type();
}

ShaderNode *linked_node(const ShaderInput *in)
{
  return (in && in->link) ? in->link->parent : nullptr;
}

/* Resolve plain UV map input from `vec`. Accepts unlinked `Vector` on `ImageTextureNode` itself
 * (`depth == 0`, default UV), `UVMapNode` / `TextureCoordinateNode.UV` (not from dupli), and
 * pass-through identity `MappingNode` (`POINT`, `TEXTURE`, or `VECTOR` with unlinked zero
 * Location/Rotation and unit Scale). */
bool uv_from_socket(ShaderInput *vec, ustring &r_uv_map, const int depth = 0)
{
  if (vec == nullptr || depth > 8) {
    return false;
  }
  ShaderNode *uv = linked_node(vec);
  if (uv == nullptr) {
    /* Unlinked Vector is default UV only on ImageTextureNode itself, and only when no constant
     * vector was folded into it during `ShaderGraph::finalize()` (for example an unlinked
     * MappingNode folding to constant `(0, 0, 0)`). */
    return depth == 0 && !vec->constant_folded_in;
  }
  if (is_a<UVMapNode>(uv)) {
    const UVMapNode *n = static_cast<const UVMapNode *>(uv);
    if (n->get_from_dupli()) {
      return false;
    }
    r_uv_map = n->get_attribute();
    return true;
  }
  if (is_a<TextureCoordinateNode>(uv)) {
    const TextureCoordinateNode *n = static_cast<const TextureCoordinateNode *>(uv);
    if (n->get_from_dupli() || vec->link->name() != "UV") {
      return false;
    }
    r_uv_map = ustring();
    return true;
  }
  if (is_a<MappingNode>(uv)) {
    MappingNode *m = static_cast<MappingNode *>(uv);
    const NodeMappingType mtype = m->get_mapping_type();
    if (mtype != NODE_MAPPING_TYPE_POINT && mtype != NODE_MAPPING_TYPE_TEXTURE &&
        mtype != NODE_MAPPING_TYPE_VECTOR)
    {
      return false;
    }
    const ShaderInput *loc = m->input("Location");
    const ShaderInput *rot = m->input("Rotation");
    const ShaderInput *scl = m->input("Scale");
    if ((loc && loc->link) || (rot && rot->link) || (scl && scl->link)) {
      return false;
    }
    if (!(m->get_location() == zero_float3()) || !(m->get_rotation() == zero_float3()) ||
        !(m->get_scale() == one_float3()))
    {
      return false;
    }
    return uv_from_socket(m->input("Vector"), r_uv_map, depth + 1);
  }
  return false;
}

/* Validate the image node supplying alpha (either `.Alpha` or `.Color` via luminance conversion).
 * Returns OK and fills `out`, or the reject reason. */
BevelCutoutShaderReject image_alpha(ShaderInput *alpha_in,
                                    BevelCutoutShaderAlpha &out,
                                    const ImageManager *images)
{
  if (!alpha_in || !alpha_in->link) {
    return BEVEL_CUTOUT_REJ_NO_CUTOUT;
  }
  ShaderOutput *img_out = alpha_in->link;
  ShaderNode *src = img_out->parent;
  bool use_color_luma = false;

  /* Finalized graphs insert `ConvertNode` (`NODE_CONVERT_CF`) when linking `ImageTexture.Color`
   * to a float socket (`Principled.Alpha` or `MixShader.Fac`); explicit `RGBToBWNode` compiles to
   * the same `NODE_CONVERT_CF` luminance op. Also accept a direct `.Color` link if present. */
  if (is_a<RGBToBWNode>(src)) {
    ShaderInput *col_in = src->input("Color");
    if (!col_in || !col_in->link) {
      return BEVEL_CUTOUT_REJ_ALPHA_NOT_IMAGE;
    }
    img_out = col_in->link;
    src = img_out->parent;
    use_color_luma = true;
  }
  else if (src && src->shader_node_type() == NODE_CONVERT) {
    ConvertNode *cvt = static_cast<ConvertNode *>(src);
    if (cvt->convert_type() != NODE_CONVERT_CF || cvt->inputs.empty() || !cvt->inputs[0]->link) {
      return BEVEL_CUTOUT_REJ_ALPHA_NOT_IMAGE;
    }
    img_out = cvt->inputs[0]->link;
    src = img_out->parent;
    use_color_luma = true;
  }

  if (!is_a<ImageTextureNode>(src)) {
    return BEVEL_CUTOUT_REJ_ALPHA_NOT_IMAGE;
  }
  if (use_color_luma) {
    if (img_out->name() != "Color") {
      return BEVEL_CUTOUT_REJ_ALPHA_NOT_IMAGE;
    }
  }
  else if (img_out->name() == "Color") {
    use_color_luma = true;
  }
  else if (img_out->name() != "Alpha") {
    return BEVEL_CUTOUT_REJ_ALPHA_NOT_IMAGE;
  }

  ImageTextureNode *img = static_cast<ImageTextureNode *>(src);
  /* FLAT projection only (box, sphere and tube compute their own coordinates). */
  if (img->get_projection() != NODE_IMAGE_PROJ_FLAT) {
    return BEVEL_CUTOUT_REJ_PROJECTION;
  }
  /* The node's own texture mapping transforms the vector before the lookup. */
  if (!img->tex_mapping.skip()) {
    return BEVEL_CUTOUT_REJ_UV_PATH;
  }
  /* Vector: unlinked (default UV), plain UV Map / Texture Coordinate UV, or identity Mapping. */
  if (!uv_from_socket(img->input("Vector"), out.uv_map)) {
    return BEVEL_CUTOUT_REJ_UV_PATH;
  }
  /* A single still image: no sequence or movie, no UDIM tiles. A packed / builtin image has its
   * handle from sync; an unpacked file only has its filename until the SVM compiler adds it
   * during shader compilation: accepted here, resolved during device update. */
  const bool has_handle = !img->handle.empty();
  if (img->get_animated() || !img->get_tiles().empty() ||
      (!has_handle && img->get_filename().empty()) || (has_handle && img->handle.num_tiles() > 1))
  {
    return BEVEL_CUTOUT_REJ_IMAGE_KIND;
  }
  /* Texture cache: a file the cache serves as tiles and mips is not a plain still. Conservative
   * here (auto cache, or a .tx file); the device bake re-checks the tile descriptor. */
  if (images && images->get_use_texture_cache() && !img->get_filename().empty() &&
      (images->get_auto_texture_cache() || string_endswith(img->get_filename().string(), ".tx")))
  {
    return BEVEL_CUTOUT_REJ_IMAGE_KIND;
  }
  out.image_texture_id = has_handle ? img->handle.kernel_id() : -1;
  out.handle = img->handle;
  out.interpolation = int(img->get_interpolation());
  out.extension = int(img->get_extension());
  out.use_color_luma = use_color_luma;
  return BEVEL_CUTOUT_SHADER_OK;
}

bool principled_alpha_opaque(PrincipledBsdfNode *p)
{
  ShaderInput *a = p->input("Alpha");
  return !(a && a->link) && p->get_alpha() >= 1.0f;
}

/* The thin-wall glass half of `PrincipledBsdfNode::has_surface_transparent` (smooth thin glass is a
 * transparent closure for non-camera rays), conservatively without the roughness test. */
bool principled_thin_glass(PrincipledBsdfNode *p)
{
  ShaderInput *thin = p->input("Thin Wall");
  ShaderInput *trans = p->input("Transmission Weight");
  return ((thin && thin->link) || p->get_thin_wall()) &&
         ((trans && trans->link) || p->get_transmission_weight() >= CLOSURE_WEIGHT_CUTOFF);
}

/* Match a single cutout closure branch (Mix Shader with white Transparent BSDF, or Principled BSDF
 * with image alpha). Requires the cutout node itself to have exactly one downstream link. */
BevelCutoutShaderReject match_cutout_branch(ShaderNode *node,
                                            BevelCutoutShaderAlpha &out,
                                            const ImageManager *images,
                                            ShaderNode *&r_cutout_principled,
                                            ShaderNode *&r_cutout_transparent,
                                            int &r_expected_transparent)
{
  r_cutout_principled = nullptr;
  r_cutout_transparent = nullptr;
  r_expected_transparent = 0;

  if (is_a<MixClosureNode>(node)) {
    ShaderNode *c1 = linked_node(node->input("Closure1"));
    ShaderNode *c2 = linked_node(node->input("Closure2"));
    const bool t1 = is_a<TransparentBsdfNode>(c1), t2 = is_a<TransparentBsdfNode>(c2);
    if (t1 == t2) {
      return BEVEL_CUTOUT_REJ_NO_CUTOUT;
    }
    ShaderNode *trans = t1 ? c1 : c2;
    ShaderInput *col = trans->input("Color");
    const float3 c = static_cast<const TransparentBsdfNode *>(trans)->get_color();
    if ((col && col->link) || c.x != 1.0f || c.y != 1.0f || c.z != 1.0f) {
      return BEVEL_CUTOUT_REJ_TINTED_TRANSPARENT;
    }
    /* The Transparent BSDF feeds this Mix only, and the Mix feeds only its single parent; a second
     * link would add transparency where the alpha is 1. */
    if (trans->output("BSDF")->links.size() != 1 || node->output("Closure")->links.size() != 1) {
      return BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY;
    }
    r_cutout_transparent = trans;
    out.invert = t2; /* Transparent in slot 2: alpha 1 is transparent. */
    r_expected_transparent = 1;
    return image_alpha(node->input("Fac"), out, images);
  }
  if (is_a<PrincipledBsdfNode>(node)) {
    /* The cut-out Principled must not also be smooth thin glass and must feed only its parent. */
    if (principled_thin_glass(static_cast<PrincipledBsdfNode *>(node)) ||
        node->output("BSDF")->links.size() != 1)
    {
      return BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY;
    }
    r_cutout_principled = node;
    return image_alpha(node->input("Alpha"), out, images);
  }
  return BEVEL_CUTOUT_REJ_NO_CUTOUT;
}

/* Whether the sibling branch of a root `AddClosureNode` contributes zero transparent closure
 * weight (e.g. `TranslucentBsdfNode`, `DiffuseBsdfNode`, opaque `PrincipledBsdfNode`). */
bool is_non_transparent_add_sibling(ShaderNode *other)
{
  if (other == nullptr) {
    return true;
  }
  if (is_a<TransparentBsdfNode>(other) || is_a<MixClosureNode>(other) ||
      is_a<AddClosureNode>(other) || is_a<HoldoutNode>(other) || is_a<RayPortalBsdfNode>(other))
  {
    return false;
  }
  if (is_a<PrincipledBsdfNode>(other)) {
    PrincipledBsdfNode *p = static_cast<PrincipledBsdfNode *>(other);
    if (!principled_alpha_opaque(p) || principled_thin_glass(p)) {
      return false;
    }
  }
  return !other->has_surface_transparent();
}

struct CachedMeshCutout {
  bool eligible = false;
  ustring uv_map;
  AttributeElement uv_element = ATTR_ELEMENT_NONE;
  size_t eligible_triangles = 0;
};

}  // namespace

BevelCutoutShaderAlpha bevel_cutout_shader_alpha(const Shader &shader, const ImageManager *images)
{
  BevelCutoutShaderAlpha out;
  ShaderGraph *graph = shader.graph.get();
  if (!graph) {
    return out;
  }

  /* Scene-wide transparent depth veto, independent of this shader's own verdict. */
  for (ShaderNode *node : graph->nodes) {
    if (is_a<LightPathNode>(node)) {
      ShaderOutput *td = node->output("Transparent Depth");
      if (td && !td->links.empty()) {
        out.reads_transparent_depth = true;
      }
    }
  }

  /* Surface output reached from exactly one cut-out (Mix Shader + white Transparent BSDF,
   * Principled BSDF Alpha, or Add Shader combining one such cut-out with a non-transparent
   * closure such as Translucent BSDF). The graph is finalised, so proxy nodes are gone. */
  ShaderNode *output = graph->output();
  ShaderNode *root = linked_node(output->input("Surface"));
  ShaderNode *cutout_principled = nullptr;
  ShaderNode *cutout_transparent = nullptr;
  int expected_transparent = 0;
  if (is_a<AddClosureNode>(root)) {
    if (root->output("Closure")->links.size() != 1) {
      out.reject = BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY;
      return out;
    }
    ShaderNode *c1 = linked_node(root->input("Closure1"));
    ShaderNode *c2 = linked_node(root->input("Closure2"));

    BevelCutoutShaderAlpha cand1;
    cand1.reads_transparent_depth = out.reads_transparent_depth;
    ShaderNode *p1 = nullptr;
    ShaderNode *t1 = nullptr;
    int et1 = 0;
    const BevelCutoutShaderReject r1 = match_cutout_branch(c1, cand1, images, p1, t1, et1);

    if (r1 == BEVEL_CUTOUT_SHADER_OK) {
      if (!is_non_transparent_add_sibling(c2)) {
        out.reject = BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY;
        return out;
      }
      out = std::move(cand1);
      out.reject = BEVEL_CUTOUT_SHADER_OK;
      cutout_principled = p1;
      cutout_transparent = t1;
      expected_transparent = et1;
    }
    else {
      BevelCutoutShaderAlpha cand2;
      cand2.reads_transparent_depth = out.reads_transparent_depth;
      ShaderNode *p2 = nullptr;
      ShaderNode *t2 = nullptr;
      int et2 = 0;
      const BevelCutoutShaderReject r2 = match_cutout_branch(c2, cand2, images, p2, t2, et2);
      if (r2 == BEVEL_CUTOUT_SHADER_OK) {
        if (!is_non_transparent_add_sibling(c1)) {
          out.reject = BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY;
          return out;
        }
        out = std::move(cand2);
        out.reject = BEVEL_CUTOUT_SHADER_OK;
        cutout_principled = p2;
        cutout_transparent = t2;
        expected_transparent = et2;
      }
      else {
        out.reject = (r1 != BEVEL_CUTOUT_REJ_NO_CUTOUT) ? r1 : r2;
        return out;
      }
    }
  }
  else {
    out.reject = match_cutout_branch(
        root, out, images, cutout_principled, cutout_transparent, expected_transparent);
  }
  if (out.reject != BEVEL_CUTOUT_SHADER_OK) {
    return out;
  }

  /* Transparent Shadows on: otherwise the shadow filter treats the surface as opaque already. */
  if (!shader.get_use_transparent_shadow()) {
    out.reject = BEVEL_CUTOUT_REJ_NO_TRANSPARENT_SHADOW;
    return out;
  }

  /* BEVEL: BV-LT03 begin */
  /* Reject shaders handled by BV-LT03 architectural glass shadows (including masked/decal
   * Principled glass panes) so BV-OMM never short-circuits `alpha == 1` glass regions to opaque. */
  if (shader.bevel_is_arch_glass) {
    out.reject = BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY;
    return out;
  }
  /* BEVEL: BV-LT03 end */

  /* Reject any other transparency, holdout, emission, volume, true displacement, AOV output,
   * Light Path, or OSL script in the graph. */
  int transparent = 0;
  for (ShaderNode *node : graph->nodes) {
    if (is_a<TransparentBsdfNode>(node) || is_a<HoldoutNode>(node) ||
        is_a<RayPortalBsdfNode>(node))
    {
      if (is_a<TransparentBsdfNode>(node)) {
        transparent++;
      }
      else {
        out.reject = BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY;
        return out;
      }
    }
    else if (is_a<PrincipledBsdfNode>(node) && node != cutout_principled &&
             !principled_alpha_opaque(static_cast<PrincipledBsdfNode *>(node)))
    {
      out.reject = BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY;
      return out;
    }
    else if (node->special_type == SHADER_SPECIAL_TYPE_OSL) {
      out.reject = BEVEL_CUTOUT_REJ_OSL;
      return out;
    }
    if (node != cutout_transparent && node != cutout_principled && node->has_surface_transparent())
    {
      out.reject = BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY;
      return out;
    }
  }
  if (transparent != expected_transparent) {
    out.reject = BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY;
    return out;
  }
  for (ShaderNode *node : graph->nodes) {
    if (is_a<EmissionNode>(node) || is_a<BackgroundNode>(node)) {
      out.reject = BEVEL_CUTOUT_REJ_EMISSION;
      return out;
    }
    if (is_a<PrincipledBsdfNode>(node)) {
      PrincipledBsdfNode *p = static_cast<PrincipledBsdfNode *>(node);
      if (p->has_surface_emission()) {
        out.reject = BEVEL_CUTOUT_REJ_EMISSION;
        return out;
      }
    }
  }
  if (linked_node(output->input("Volume")) != nullptr) {
    out.reject = BEVEL_CUTOUT_REJ_VOLUME;
    return out;
  }
  if (linked_node(output->input("Displacement")) != nullptr &&
      shader.get_displacement_method() != DISPLACE_BUMP)
  {
    out.reject = BEVEL_CUTOUT_REJ_DISPLACEMENT;
    return out;
  }
  for (ShaderNode *node : graph->nodes) {
    if (node->special_type == SHADER_SPECIAL_TYPE_OUTPUT_AOV) {
      out.reject = BEVEL_CUTOUT_REJ_AOV;
      return out;
    }
  }
  for (ShaderNode *node : graph->nodes) {
    if (node->special_type == SHADER_SPECIAL_TYPE_LIGHT_PATH) {
      out.reject = BEVEL_CUTOUT_REJ_LIGHT_PATH;
      return out;
    }
  }
  return out;
}

BevelCutoutObjectReject bevel_cutout_object_reject(const Object &object)
{
  const Geometry *geom = object.get_geometry();
  if (!geom || !geom->is_mesh()) {
    return BEVEL_CUTOUT_OBJ_NOT_MESH;
  }
  const Mesh *mesh = static_cast<const Mesh *>(geom);
  if (mesh->get_subdivision_type() != Mesh::SUBDIVISION_NONE) {
    return BEVEL_CUTOUT_OBJ_SUBDIV;
  }
  if (mesh->has_motion_blur()) {
    return BEVEL_CUTOUT_OBJ_DEFORM_MOTION;
  }
  return BEVEL_CUTOUT_OBJ_OK;
}

const Attribute *bevel_cutout_find_uv_attribute(const Mesh &mesh, const ustring &uv_map)
{
  const Attribute *attr = uv_map.empty() ? mesh.attributes.find(ATTR_STD_UV) :
                                           mesh.attributes.find(uv_map);
  if (!attr || attr->type != TypeFloat2) {
    return nullptr;
  }
  if (attr->element != ATTR_ELEMENT_CORNER && attr->element != ATTR_ELEMENT_VERTEX &&
      attr->element != ATTR_ELEMENT_FACE)
  {
    return nullptr;
  }
  return attr;
}

BevelCutoutScan bevel_cutout_scan(const Scene *scene)
{
  BevelCutoutScan scan;
  if (!scene) {
    return scan;
  }

  /* BEVEL: BV-LT03 begin */
  const bool bevel_lt03_on = (scene->integrator != nullptr &&
                              scene->integrator->get_bevel_enabled() &&
                              scene->integrator->get_bevel_lt03_glass_shadows());
  auto shader_has_lt03_transmission = [](const Shader &shader) -> bool {
    if (shader.bevel_is_arch_glass) {
      return true;
    }
    if (!shader.graph) {
      return false;
    }
    for (ShaderNode *node : shader.graph->nodes) {
      if (is_a<GlassBsdfNode>(node) || is_a<RefractionBsdfNode>(node)) {
        return true;
      }
      if (is_a<PrincipledBsdfNode>(node)) {
        const PrincipledBsdfNode *p = static_cast<const PrincipledBsdfNode *>(node);
        const ShaderInput *tw = node->input("Transmission Weight");
        if (p->get_transmission_weight() > 0.0f || (tw != nullptr && tw->link != nullptr)) {
          return true;
        }
      }
    }
    return false;
  };
  /* BEVEL: BV-LT03 end */

  for (const Shader *shader : scene->shaders) {
    BevelCutoutShaderAlpha a = bevel_cutout_shader_alpha(*shader, scene->image_manager.get());
    /* BEVEL: BV-LT03 begin */
    if (bevel_lt03_on && a.reject == BEVEL_CUTOUT_SHADER_OK &&
        shader_has_lt03_transmission(*shader))
    {
      a.reject = BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY;
    }
    /* BEVEL: BV-LT03 end */
    if (shader->reference_count()) {
      scan.reads_transparent_depth |= a.reads_transparent_depth;
      if (a.reject == BEVEL_CUTOUT_SHADER_OK) {
        scan.eligible_shaders++;
      }
    }
    scan.shaders[shader] = std::move(a);
  }

  /* Cache mesh UV resolution and eligible triangle counts so instanced geometry is scanned once. */
  map<const Mesh *, CachedMeshCutout> mesh_cache;

  for (const Object *object : scene->objects) {
    if (bevel_cutout_object_reject(*object) != BEVEL_CUTOUT_OBJ_OK) {
      continue;
    }
    const Mesh *mesh = static_cast<const Mesh *>(object->get_geometry());
    auto it = mesh_cache.find(mesh);
    if (it == mesh_cache.end()) {
      CachedMeshCutout info;
      const array<Node *> &used = mesh->get_used_shaders();
      /* Resolve eligible shader slots and verify that each slot's UV attribute exists on `mesh`. */
      struct SlotUV {
        bool valid = false;
        ustring uv_map;
        AttributeElement element = ATTR_ELEMENT_NONE;
      };
      vector<SlotUV> slot_uv(used.size());
      bool any_valid_slot = false;
      for (size_t i = 0; i < used.size(); i++) {
        const auto found = scan.shaders.find(static_cast<const Shader *>(used[i]));
        if (found == scan.shaders.end() || found->second.reject != BEVEL_CUTOUT_SHADER_OK) {
          continue;
        }
        const Attribute *attr = bevel_cutout_find_uv_attribute(*mesh, found->second.uv_map);
        if (!attr) {
          continue;
        }
        slot_uv[i].valid = true;
        slot_uv[i].uv_map = found->second.uv_map;
        slot_uv[i].element = attr->element;
        any_valid_slot = true;
      }

      if (any_valid_slot) {
        const size_t num_tris = mesh->num_triangles();
        const array<int> &tri_shader = mesh->get_shader();
        /* Count eligible triangles per distinct UV map; if multiple UV maps are used by cutout
         * shaders on one mesh, pick the UV map with the most triangles (others fall back cleanly
         * to stock via `obj.z != sh.z`). */
        struct UVCount {
          ustring uv_map;
          AttributeElement element = ATTR_ELEMENT_NONE;
          size_t count = 0;
        };
        vector<UVCount> uv_counts;
        for (size_t t = 0; t < num_tris && t < tri_shader.size(); t++) {
          const int slot = tri_shader[t];
          if (slot < 0 || size_t(slot) >= slot_uv.size() || !slot_uv[slot].valid) {
            continue;
          }
          const SlotUV &su = slot_uv[slot];
          bool matched = false;
          for (UVCount &uc : uv_counts) {
            if (uc.uv_map == su.uv_map) {
              uc.count++;
              matched = true;
              break;
            }
          }
          if (!matched) {
            uv_counts.push_back({su.uv_map, su.element, 1});
          }
        }
        size_t best_idx = 0;
        size_t best_count = 0;
        for (size_t k = 0; k < uv_counts.size(); k++) {
          if (uv_counts[k].count > best_count) {
            best_count = uv_counts[k].count;
            best_idx = k;
          }
        }
        if (best_count > 0) {
          info.eligible = true;
          info.uv_map = uv_counts[best_idx].uv_map;
          info.uv_element = uv_counts[best_idx].element;
          info.eligible_triangles = best_count;
        }
      }
      it = mesh_cache.insert({mesh, std::move(info)}).first;
    }

    const CachedMeshCutout &info = it->second;
    if (!info.eligible || info.eligible_triangles == 0) {
      continue;
    }
    BevelCutoutObjectEntry entry;
    entry.object = object;
    entry.mesh = mesh;
    entry.uv_map = info.uv_map;
    entry.uv_element = info.uv_element;
    entry.eligible_triangles = info.eligible_triangles;
    scan.eligible_triangles += entry.eligible_triangles;
    scan.objects.push_back(std::move(entry));
  }

  return scan;
}

CCL_NAMESPACE_END
