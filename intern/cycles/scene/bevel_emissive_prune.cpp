/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-EMISSIVE-PRUNE -- Host-only texture-space zero-emission mesh-light pruning and
 * LightTree luminance weighting. */

#include "scene/bevel_emissive_prune.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <tuple>
#include <utility>

#include "kernel/svm/types.h"
#include "kernel/types.h"

#include "scene/devicescene.h"
#include "scene/geometry.h"
#include "scene/image.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "util/color.h"
#include "util/half.h"
#include "util/map.h"
#include "util/math_base.h"

CCL_NAMESPACE_BEGIN

bool bevel_emissive_prune_env_disabled()
{
  const char *val = std::getenv("BEVEL_DISABLE_EMISSIVE_PRUNE");
  return val != nullptr && val[0] != '\0' && std::strcmp(val, "0") != 0;
}

const char *bevel_emissive_reject_text(const BevelEmissiveReject r)
{
  switch (r) {
    case BEVEL_EMISSIVE_OK:
      return "eligible";
    case BEVEL_EMISSIVE_REJ_NO_GRAPH:
      return "no shader graph";
    case BEVEL_EMISSIVE_REJ_NO_EMISSION:
      return "no emission";
    case BEVEL_EMISSIVE_REJ_UNSUPPORTED_ROOT:
      return "unsupported surface closure root";
    case BEVEL_EMISSIVE_REJ_EXTRA_EMISSION:
      return "multiple emissive branches";
    case BEVEL_EMISSIVE_REJ_NOT_IMAGE:
      return "emission not driven by image texture";
    case BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP:
      return "unsupported operation on emission chain";
    case BEVEL_EMISSIVE_REJ_UV_PATH:
      return "image vector is not a plain UV map";
    case BEVEL_EMISSIVE_REJ_PROJECTION:
      return "image projection is not flat";
    case BEVEL_EMISSIVE_REJ_IMAGE_KIND:
      return "image is not a single still";
    case BEVEL_EMISSIVE_REJ_LIGHT_PATH:
      return "Light Path node feeds emission";
    case BEVEL_EMISSIVE_REJ_OSL:
      return "OSL shader";
    case BEVEL_EMISSIVE_REJECT_NUM:
      break;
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

bool float3_finite_nonneg(const float3 v)
{
  return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z) && v.x >= 0.0f &&
         v.y >= 0.0f && v.z >= 0.0f;
}

/* Detect any LightPathNode reachable upstream from `node` (used for diagnostics and strict
 * rejection of view/bounce-dependent emission gating). */
bool subtree_uses_light_path(const ShaderNode *node, const int depth = 0)
{
  if (node == nullptr || depth > 16) {
    return false;
  }
  if (node->special_type == SHADER_SPECIAL_TYPE_LIGHT_PATH) {
    return true;
  }
  for (const ShaderInput *in : node->inputs) {
    if (in && in->link && subtree_uses_light_path(in->link->parent, depth + 1)) {
      return true;
    }
  }
  return false;
}

/* Resolve plain UV map input from `vec`. Matches `bevel_cutout_eligibility.cpp`: accepts unlinked
 * `Vector` on `ImageTextureNode` itself (`depth == 0`, default UV, not constant-folded),
 * `UVMapNode` / `TextureCoordinateNode.UV` (`!from_dupli`), and identity `MappingNode`. */
bool uv_from_socket(ShaderInput *vec, ustring &r_uv_map, const int depth = 0)
{
  if (vec == nullptr || depth > 8) {
    return false;
  }
  ShaderNode *uv = linked_node(vec);
  if (uv == nullptr) {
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

/* Validate a single plain-UV flat-projected non-animated single-still `ImageTextureNode`,
 * optionally reached through `RGBToBWNode`, `ConvertNode` (`NODE_CONVERT_CF` / `NODE_CONVERT_FV`),
 * or (when `allow_mul_scaling` is true) pure `Math(MULTIPLY)` / `MixColor(MULTIPLY)` /
 * `Mix(MULTIPLY)` with a non-negative finite constant. */
BevelEmissiveReject trace_image_source(ShaderOutput *src_out,
                                       const bool allow_mul_scaling,
                                       BevelEmissiveShaderInfo &out,
                                       const ImageManager *images,
                                       const int depth = 0)
{
  if (src_out == nullptr || src_out->parent == nullptr) {
    return BEVEL_EMISSIVE_REJ_NOT_IMAGE;
  }
  if (depth > 8) {
    return BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
  }

  ShaderNode *src = src_out->parent;
  if (src->special_type == SHADER_SPECIAL_TYPE_OSL) {
    return BEVEL_EMISSIVE_REJ_OSL;
  }
  if (src->special_type == SHADER_SPECIAL_TYPE_LIGHT_PATH) {
    return BEVEL_EMISSIVE_REJ_LIGHT_PATH;
  }

  if (is_a<ImageTextureNode>(src)) {
    const ustring sock_name = src_out->name();
    if (sock_name == "Color") {
      out.channel_mode = BEVEL_EMISSIVE_CHANNEL_RGB;
    }
    else if (sock_name == "Alpha") {
      out.channel_mode = BEVEL_EMISSIVE_CHANNEL_ALPHA;
    }
    else {
      return BEVEL_EMISSIVE_REJ_NOT_IMAGE;
    }

    ImageTextureNode *img = static_cast<ImageTextureNode *>(src);
    if (img->get_projection() != NODE_IMAGE_PROJ_FLAT) {
      return BEVEL_EMISSIVE_REJ_PROJECTION;
    }
    if (!img->tex_mapping.skip()) {
      return BEVEL_EMISSIVE_REJ_UV_PATH;
    }
    if (!uv_from_socket(img->input("Vector"), out.uv_map)) {
      return BEVEL_EMISSIVE_REJ_UV_PATH;
    }

    const bool has_handle = !img->handle.empty();
    if (img->get_animated() || !img->get_tiles().empty() ||
        (!has_handle && img->get_filename().empty()) ||
        (has_handle && img->handle.num_tiles() > 1))
    {
      return BEVEL_EMISSIVE_REJ_IMAGE_KIND;
    }
    if (images && images->get_use_texture_cache() && !img->get_filename().empty() &&
        string_endswith(img->get_filename().string(), ".tx"))
    {
      return BEVEL_EMISSIVE_REJ_IMAGE_KIND;
    }

    out.image_texture_id = has_handle ? img->handle.kernel_id() : -1;
    out.handle = img->handle;
    out.interpolation = int(img->get_interpolation());
    out.extension = int(img->get_extension());
    return BEVEL_EMISSIVE_OK;
  }

  if (is_a<RGBToBWNode>(src)) {
    ShaderInput *col_in = src->input("Color");
    if (!col_in || !col_in->link) {
      return BEVEL_EMISSIVE_REJ_NOT_IMAGE;
    }
    const BevelEmissiveReject r = trace_image_source(
        col_in->link, allow_mul_scaling, out, images, depth + 1);
    if (r == BEVEL_EMISSIVE_OK && out.channel_mode == BEVEL_EMISSIVE_CHANNEL_RGB) {
      out.channel_mode = BEVEL_EMISSIVE_CHANNEL_LUMA;
    }
    return r;
  }

  if (src->shader_node_type() == NODE_CONVERT) {
    ConvertNode *cvt = static_cast<ConvertNode *>(src);
    const NodeConvert ct = cvt->convert_type();
    if ((ct != NODE_CONVERT_CF && ct != NODE_CONVERT_FV) || cvt->inputs.empty() ||
        !cvt->inputs[0]->link)
    {
      return BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    const BevelEmissiveReject r = trace_image_source(
        cvt->inputs[0]->link, allow_mul_scaling, out, images, depth + 1);
    if (r == BEVEL_EMISSIVE_OK && ct == NODE_CONVERT_CF &&
        out.channel_mode == BEVEL_EMISSIVE_CHANNEL_RGB)
    {
      out.channel_mode = BEVEL_EMISSIVE_CHANNEL_LUMA;
    }
    return r;
  }

  if (allow_mul_scaling && is_a<MathNode>(src)) {
    MathNode *m = static_cast<MathNode *>(src);
    if (m->get_math_type() != NODE_MATH_MULTIPLY) {
      return subtree_uses_light_path(src) ? BEVEL_EMISSIVE_REJ_LIGHT_PATH :
                                            BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    ShaderInput *v1 = m->input("Value1");
    ShaderInput *v2 = m->input("Value2");
    const bool l1 = (v1 && v1->link != nullptr);
    const bool l2 = (v2 && v2->link != nullptr);
    if (l1 == l2) {
      return subtree_uses_light_path(src) ? BEVEL_EMISSIVE_REJ_LIGHT_PATH :
                                            BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    const float c = l1 ? m->get_value2() : m->get_value1();
    if (!std::isfinite(c) || c < 0.0f) {
      return BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    ShaderOutput *child_out = l1 ? v1->link : v2->link;
    const BevelEmissiveReject r = trace_image_source(
        child_out, allow_mul_scaling, out, images, depth + 1);
    if (r == BEVEL_EMISSIVE_OK && out.channel_mode == BEVEL_EMISSIVE_CHANNEL_RGB) {
      out.channel_mode = BEVEL_EMISSIVE_CHANNEL_LUMA;
    }
    return r;
  }

  if (allow_mul_scaling && is_a<MixColorNode>(src)) {
    MixColorNode *mix = static_cast<MixColorNode *>(src);
    if (mix->get_blend_type() != NODE_MIX_MUL) {
      return subtree_uses_light_path(src) ? BEVEL_EMISSIVE_REJ_LIGHT_PATH :
                                            BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    ShaderInput *fac_in = mix->input("Factor");
    ShaderInput *a_in = mix->input("A");
    ShaderInput *b_in = mix->input("B");
    if (fac_in && fac_in->link != nullptr) {
      return subtree_uses_light_path(fac_in->link->parent) ? BEVEL_EMISSIVE_REJ_LIGHT_PATH :
                                                             BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    const float fac = mix->get_fac();
    if (!std::isfinite(fac) || fac < 0.0f) {
      return BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    const bool la = (a_in && a_in->link != nullptr);
    const bool lb = (b_in && b_in->link != nullptr);
    if (la == lb) {
      return subtree_uses_light_path(src) ? BEVEL_EMISSIVE_REJ_LIGHT_PATH :
                                            BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    /* svm_mix_mul(t, A, B) = A * ((1 - t) + t * B):
     * - When A is the image and B is a finite non-negative constant, A == 0 guarantees output == 0
     *   for any finite t >= 0.
     * - When B is the image and A is constant, output == 0 when B == 0 ONLY if effective t == 1. */
    if (la) {
      if (!float3_finite_nonneg(mix->get_b())) {
        return BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
      }
      return trace_image_source(a_in->link, allow_mul_scaling, out, images, depth + 1);
    }
    const bool fac_is_one = (fac == 1.0f) || (mix->get_use_clamp() && fac >= 1.0f);
    if (!fac_is_one || !float3_finite_nonneg(mix->get_a())) {
      return BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    return trace_image_source(b_in->link, allow_mul_scaling, out, images, depth + 1);
  }

  if (allow_mul_scaling && is_a<MixNode>(src)) {
    MixNode *mix = static_cast<MixNode *>(src);
    if (mix->get_mix_type() != NODE_MIX_MUL) {
      return subtree_uses_light_path(src) ? BEVEL_EMISSIVE_REJ_LIGHT_PATH :
                                            BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    ShaderInput *fac_in = mix->input("Fac");
    ShaderInput *a_in = mix->input("Color1");
    ShaderInput *b_in = mix->input("Color2");
    if (fac_in && fac_in->link != nullptr) {
      return subtree_uses_light_path(fac_in->link->parent) ? BEVEL_EMISSIVE_REJ_LIGHT_PATH :
                                                             BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    const float fac = mix->get_fac();
    if (!std::isfinite(fac) || fac < 0.0f) {
      return BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    const bool la = (a_in && a_in->link != nullptr);
    const bool lb = (b_in && b_in->link != nullptr);
    if (la == lb) {
      return subtree_uses_light_path(src) ? BEVEL_EMISSIVE_REJ_LIGHT_PATH :
                                            BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    if (la) {
      if (!float3_finite_nonneg(mix->get_color2())) {
        return BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
      }
      return trace_image_source(a_in->link, allow_mul_scaling, out, images, depth + 1);
    }
    /* Legacy MixNode always saturates `Fac` into [0, 1]. */
    if (fac < 1.0f || !float3_finite_nonneg(mix->get_color1())) {
      return BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    return trace_image_source(b_in->link, allow_mul_scaling, out, images, depth + 1);
  }

  /* Anything else (ColorRamp, MapRange, Invert, Curves, Gamma, HueSat, procedural textures,
   * Attribute, VertexColor, Math(ADD/SUB/POWER/DIV/...), etc.) is strictly rejected. */
  return subtree_uses_light_path(src) ? BEVEL_EMISSIVE_REJ_LIGHT_PATH :
                                        BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
}

/* Strictly verify that a closure branch contributes zero surface emission. */
bool branch_has_strictly_zero_emission(ShaderNode *node, const int depth = 0)
{
  if (node == nullptr) {
    return true;
  }
  if (depth > 16 || node->special_type == SHADER_SPECIAL_TYPE_OSL) {
    return false;
  }
  if (is_a<EmissionNode>(node) || is_a<BackgroundNode>(node)) {
    return false;
  }
  if (is_a<PrincipledBsdfNode>(node)) {
    PrincipledBsdfNode *p = static_cast<PrincipledBsdfNode *>(node);
    if (p->has_surface_emission()) {
      return false;
    }
    const ShaderInput *col_in = p->input("Emission Color");
    const ShaderInput *str_in = p->input("Emission Strength");
    const bool col_zero = (col_in && col_in->link == nullptr) && is_zero(p->get_emission_color());
    const bool str_zero = (str_in && str_in->link == nullptr) &&
                          (p->get_emission_strength() == 0.0f);
    return col_zero || str_zero;
  }
  if (is_a<AddClosureNode>(node) || is_a<MixClosureNode>(node)) {
    return branch_has_strictly_zero_emission(linked_node(node->input("Closure1")), depth + 1) &&
           branch_has_strictly_zero_emission(linked_node(node->input("Closure2")), depth + 1);
  }
  if (node->has_surface_emission()) {
    return false;
  }
  for (const ShaderInput *in : node->inputs) {
    if (in && in->type() == SocketType::CLOSURE && in->link != nullptr) {
      return false;
    }
  }
  return true;
}

BevelEmissiveReject match_emissive_branch(ShaderNode *node,
                                          BevelEmissiveShaderInfo &out,
                                          const ImageManager *images,
                                          const int depth = 0)
{
  if (node == nullptr) {
    return BEVEL_EMISSIVE_REJ_NO_EMISSION;
  }
  if (depth > 8) {
    return BEVEL_EMISSIVE_REJ_UNSUPPORTED_ROOT;
  }
  if (node->special_type == SHADER_SPECIAL_TYPE_OSL) {
    return BEVEL_EMISSIVE_REJ_OSL;
  }

  /* 1. PrincipledBsdfNode: Emission Color linked (with constant Emission Strength > 0), OR
   *    Emission Strength linked (with constant non-zero Emission Color).
   *    `needs_sentinel = false` because Principled skips `emission_setup` when `is_zero(emission)`.
   */
  if (is_a<PrincipledBsdfNode>(node)) {
    PrincipledBsdfNode *p = static_cast<PrincipledBsdfNode *>(node);
    ShaderInput *col_in = p->input("Emission Color");
    ShaderInput *str_in = p->input("Emission Strength");
    const bool col_linked = (col_in && col_in->link != nullptr);
    const bool str_linked = (str_in && str_in->link != nullptr);

    if (col_linked && !str_linked) {
      const float str = p->get_emission_strength();
      if (!std::isfinite(str) || str <= 0.0f) {
        return BEVEL_EMISSIVE_REJ_NO_EMISSION;
      }
      const BevelEmissiveReject r = trace_image_source(col_in->link, true, out, images);
      if (r == BEVEL_EMISSIVE_OK) {
        out.invert_fac = false;
        out.needs_sentinel = false;
      }
      return r;
    }
    if (str_linked && !col_linked) {
      const float3 col = p->get_emission_color();
      if (!std::isfinite(col.x) || !std::isfinite(col.y) || !std::isfinite(col.z) ||
          is_zero(col))
      {
        return BEVEL_EMISSIVE_REJ_NO_EMISSION;
      }
      const BevelEmissiveReject r = trace_image_source(str_in->link, true, out, images);
      if (r == BEVEL_EMISSIVE_OK) {
        if (out.channel_mode == BEVEL_EMISSIVE_CHANNEL_RGB) {
          out.channel_mode = BEVEL_EMISSIVE_CHANNEL_LUMA;
        }
        out.invert_fac = false;
        out.needs_sentinel = false;
      }
      return r;
    }
    if (col_linked && str_linked) {
      if (subtree_uses_light_path(col_in->link->parent) ||
          subtree_uses_light_path(str_in->link->parent))
      {
        return BEVEL_EMISSIVE_REJ_LIGHT_PATH;
      }
      return BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    return p->has_surface_emission() ? BEVEL_EMISSIVE_REJ_NOT_IMAGE :
                                       BEVEL_EMISSIVE_REJ_NO_EMISSION;
  }

  /* 2. EmissionNode: Color linked (constant Strength > 0), OR Strength linked (constant non-zero
   *    Color). `needs_sentinel = true` because `svm_node_closure_emission` unconditionally sets
   *    `SR_EMISSION` even when `weight == (0,0,0)`. */
  if (is_a<EmissionNode>(node)) {
    EmissionNode *e = static_cast<EmissionNode *>(node);
    ShaderInput *col_in = e->input("Color");
    ShaderInput *str_in = e->input("Strength");
    const bool col_linked = (col_in && col_in->link != nullptr);
    const bool str_linked = (str_in && str_in->link != nullptr);

    if (col_linked && !str_linked) {
      const float str = e->get_strength();
      if (!std::isfinite(str) || str <= 0.0f) {
        return BEVEL_EMISSIVE_REJ_NO_EMISSION;
      }
      const BevelEmissiveReject r = trace_image_source(col_in->link, true, out, images);
      if (r == BEVEL_EMISSIVE_OK) {
        out.invert_fac = false;
        out.needs_sentinel = true;
      }
      return r;
    }
    if (str_linked && !col_linked) {
      const float3 col = e->get_color();
      if (!std::isfinite(col.x) || !std::isfinite(col.y) || !std::isfinite(col.z) ||
          is_zero(col))
      {
        return BEVEL_EMISSIVE_REJ_NO_EMISSION;
      }
      const BevelEmissiveReject r = trace_image_source(str_in->link, true, out, images);
      if (r == BEVEL_EMISSIVE_OK) {
        if (out.channel_mode == BEVEL_EMISSIVE_CHANNEL_RGB) {
          out.channel_mode = BEVEL_EMISSIVE_CHANNEL_LUMA;
        }
        out.invert_fac = false;
        out.needs_sentinel = true;
      }
      return r;
    }
    if (col_linked && str_linked) {
      if (subtree_uses_light_path(col_in->link->parent) ||
          subtree_uses_light_path(str_in->link->parent))
      {
        return BEVEL_EMISSIVE_REJ_LIGHT_PATH;
      }
      return BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    return BEVEL_EMISSIVE_REJ_NOT_IMAGE;
  }

  /* 3. MixClosureNode:
   *    - Fac linked to ImageTexture.{Color,Alpha} gating an EmissionNode on one slot while the
   *      sibling slot has strictly zero emission (`needs_sentinel = false` because
   *      `svm_node_closure_emission` skips `emission_setup` when `mix_weight == 0`).
   *    - Constant unlinked Fac mixing one eligible emissive branch with a zero-emission sibling.
   */
  if (is_a<MixClosureNode>(node)) {
    ShaderNode *c1 = linked_node(node->input("Closure1"));
    ShaderNode *c2 = linked_node(node->input("Closure2"));
    ShaderInput *fac_in = node->input("Fac");
    const bool z1 = branch_has_strictly_zero_emission(c1);
    const bool z2 = branch_has_strictly_zero_emission(c2);

    if (z1 && z2) {
      return BEVEL_EMISSIVE_REJ_NO_EMISSION;
    }
    if (!z1 && !z2) {
      return BEVEL_EMISSIVE_REJ_EXTRA_EMISSION;
    }

    if (fac_in && fac_in->link != nullptr) {
      ShaderNode *em_slot = z1 ? c2 : c1;
      const bool invert_fac = !z1; /* Emission in Closure1 => weight = 1 - saturate(fac). */

      if (is_a<EmissionNode>(em_slot)) {
        /* Reject LightPath feeding the gated EmissionNode's Color/Strength. */
        if (subtree_uses_light_path(em_slot)) {
          return BEVEL_EMISSIVE_REJ_LIGHT_PATH;
        }
        /* For `invert_fac` (weight = 1 - fac), disallow multiplicative scaling on Fac since
         * multiplying 1.0 by a constant != 1.0 breaks `1 - fac == 0`. */
        const BevelEmissiveReject r = trace_image_source(
            fac_in->link, !invert_fac, out, images);
        if (r == BEVEL_EMISSIVE_OK) {
          if (out.channel_mode == BEVEL_EMISSIVE_CHANNEL_RGB) {
            out.channel_mode = BEVEL_EMISSIVE_CHANNEL_LUMA;
          }
          out.invert_fac = invert_fac;
          out.needs_sentinel = false;
        }
        return r;
      }
      if (subtree_uses_light_path(fac_in->link->parent)) {
        return BEVEL_EMISSIVE_REJ_LIGHT_PATH;
      }
      return BEVEL_EMISSIVE_REJ_UNSUPPORTED_ROOT;
    }

    /* Constant unlinked Fac: recurse into the single emissive branch. */
    const float fac = static_cast<const MixClosureNode *>(node)->get_fac();
    if (!std::isfinite(fac)) {
      return BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP;
    }
    if ((z1 && fac <= 0.0f) || (z2 && fac >= 1.0f)) {
      return BEVEL_EMISSIVE_REJ_NO_EMISSION;
    }
    ShaderNode *em_slot = z1 ? c2 : c1;
    return match_emissive_branch(em_slot, out, images, depth + 1);
  }

  /* 4. AddClosureNode: eligible iff one branch is eligible and the sibling has strictly zero
   *    emission. */
  if (is_a<AddClosureNode>(node)) {
    ShaderNode *c1 = linked_node(node->input("Closure1"));
    ShaderNode *c2 = linked_node(node->input("Closure2"));
    const bool z1 = branch_has_strictly_zero_emission(c1);
    const bool z2 = branch_has_strictly_zero_emission(c2);

    if (z1 && z2) {
      return BEVEL_EMISSIVE_REJ_NO_EMISSION;
    }
    if (!z1 && !z2) {
      return BEVEL_EMISSIVE_REJ_EXTRA_EMISSION;
    }
    ShaderNode *em_slot = z1 ? c2 : c1;
    return match_emissive_branch(em_slot, out, images, depth + 1);
  }

  return node->has_surface_emission() ? BEVEL_EMISSIVE_REJ_UNSUPPORTED_ROOT :
                                        BEVEL_EMISSIVE_REJ_NO_EMISSION;
}

bool bevel_half_is_finite(const half h)
{
  return ((uint16_t(h) >> 10) & 0x001f) < 31;
}

/* Exact sRGB -> linear helper preserving 0.0 -> 0.0 and 1.0 -> 1.0 without float32 ULP drift,
 * and guaranteeing strictly positive outputs for strictly positive inputs. */
float srgb_to_linear_exact(const float v)
{
  if (v <= 0.0f) {
    return 0.0f;
  }
  if (v == 1.0f) {
    return 1.0f;
  }
  const float lin = color_srgb_to_linear(v);
  return (lin > 0.0f) ? lin : v;
}

/* Wrap an integer texel interval `[lo, hi]` along one axis into 0..2 in-image spans
 * `[span_lo[k], span_hi[k]]`, matching Cycles' `kernel/util/image.h` (`wrap_periodic`,
 * `wrap_clamp`, `wrap_mirror`, and `EXTENSION_CLIP`). */
int wrap_texel_span(const int lo,
                    const int hi,
                    const int size,
                    const int extension,
                    int span_lo[2],
                    int span_hi[2],
                    bool &r_outside)
{
  r_outside = false;
  if (extension == EXTENSION_CLIP) {
    r_outside = (lo < 0 || hi >= size);
    const int l = std::max(lo, 0);
    const int h = std::min(hi, size - 1);
    if (l > h) {
      return 0;
    }
    span_lo[0] = l;
    span_hi[0] = h;
    return 1;
  }
  if (extension == EXTENSION_EXTEND) {
    span_lo[0] = std::min(std::max(lo, 0), size - 1);
    span_hi[0] = std::min(std::max(hi, 0), size - 1);
    return 1;
  }

  const int period = (extension == EXTENSION_MIRROR) ? (2 * size) : size;
  if (hi - lo + 1 >= period) {
    span_lo[0] = 0;
    span_hi[0] = size - 1;
    return 1;
  }

  int a = lo % period;
  if (a < 0) {
    a += period;
  }
  const int b = a + (hi - lo);

  if (extension == EXTENSION_REPEAT) {
    if (b < size) {
      span_lo[0] = a;
      span_hi[0] = b;
      return 1;
    }
    span_lo[0] = a;
    span_hi[0] = size - 1;
    span_lo[1] = 0;
    span_hi[1] = b - size;
    return 2;
  }

  /* EXTENSION_MIRROR, period = 2 * size: direct `[0, size)` and mirrored `[size, 2 * size)`. */
  int dlo = size;
  int dhi = -1;
  int mlo = size;
  int mhi = -1;
  int pos = a;
  while (pos <= b) {
    const int t = pos % period;
    const int seg_end = std::min(b, pos + (t < size ? size - 1 - t : period - 1 - t));
    const int seg_len = seg_end - pos;
    if (t < size) {
      dlo = std::min(dlo, t);
      dhi = std::max(dhi, t + seg_len);
    }
    else {
      mlo = std::min(mlo, 2 * size - 1 - (t + seg_len));
      mhi = std::max(mhi, 2 * size - 1 - t);
    }
    pos = seg_end + 1;
  }
  int n = 0;
  if (dhi >= 0) {
    span_lo[n] = dlo;
    span_hi[n] = dhi;
    n++;
  }
  if (mhi >= 0) {
    span_lo[n] = mlo;
    span_hi[n] = mhi;
    n++;
  }
  return n;
}

/* Convert a UV interval `[u_min, u_max]` with texel filter pad `pad` into 0..2 in-image texel
 * spans without risking int32 overflow on extreme UV coordinates. */
int uv_interval_to_texel_spans(const float u_min,
                               const float u_max,
                               const int size,
                               const int pad,
                               const int extension,
                               int span_lo[2],
                               int span_hi[2],
                               bool &r_outside)
{
  r_outside = false;
  const double lo_d = std::floor(double(u_min) * double(size)) - double(pad);
  const double hi_d = std::floor(double(u_max) * double(size)) + double(pad);

  if (extension == EXTENSION_CLIP) {
    if (hi_d < 0.0 || lo_d >= double(size)) {
      r_outside = true;
      return 0;
    }
    r_outside = (lo_d < 0.0 || hi_d >= double(size));
    span_lo[0] = int(std::max(lo_d, 0.0));
    span_hi[0] = int(std::min(hi_d, double(size - 1)));
    return (span_lo[0] <= span_hi[0]) ? 1 : 0;
  }

  if (extension == EXTENSION_EXTEND) {
    const double max_idx = double(size - 1);
    span_lo[0] = int(std::min(std::max(lo_d, 0.0), max_idx));
    span_hi[0] = int(std::min(std::max(hi_d, 0.0), max_idx));
    return 1;
  }

  /* EXTENSION_REPEAT or EXTENSION_MIRROR. */
  const double period = (extension == EXTENSION_MIRROR) ? (2.0 * double(size)) : double(size);
  if ((hi_d - lo_d + 1.0) >= period) {
    span_lo[0] = 0;
    span_hi[0] = size - 1;
    return 1;
  }

  /* Beyond float32 precision (~2^23 texels), conservatively cover the full span. */
  constexpr double MAX_SAFE_TEXEL = 8388608.0;
  if (std::fabs(lo_d) > MAX_SAFE_TEXEL || std::fabs(hi_d) > MAX_SAFE_TEXEL) {
    span_lo[0] = 0;
    span_hi[0] = size - 1;
    return 1;
  }

  return wrap_texel_span(int(lo_d), int(hi_d), size, extension, span_lo, span_hi, r_outside);
}

/* Read triangle `prim_id`'s 3 UV coordinates from a validated `TypeFloat2` attribute. */
bool triangle_uv_bbox(const Mesh &mesh,
                      const Attribute &attr,
                      const float2 *uv_data,
                      const size_t prim_id,
                      float &r_u_min,
                      float &r_u_max,
                      float &r_v_min,
                      float &r_v_max)
{
  float2 uv0, uv1, uv2;
  if (attr.element == ATTR_ELEMENT_CORNER) {
    const size_t base = prim_id * 3;
    if (base + 2 >= size_t(attr.size)) {
      return false;
    }
    uv0 = uv_data[base + 0];
    uv1 = uv_data[base + 1];
    uv2 = uv_data[base + 2];
  }
  else if (attr.element == ATTR_ELEMENT_VERTEX) {
    const Mesh::Triangle tri = mesh.get_triangle(prim_id);
    if (tri.v[0] < 0 || tri.v[1] < 0 || tri.v[2] < 0 || tri.v[0] >= attr.size ||
        tri.v[1] >= attr.size || tri.v[2] >= attr.size)
    {
      return false;
    }
    uv0 = uv_data[tri.v[0]];
    uv1 = uv_data[tri.v[1]];
    uv2 = uv_data[tri.v[2]];
  }
  else if (attr.element == ATTR_ELEMENT_FACE) {
    if (prim_id >= size_t(attr.size)) {
      return false;
    }
    uv0 = uv1 = uv2 = uv_data[prim_id];
  }
  else {
    return false;
  }

  r_u_min = std::min(uv0.x, std::min(uv1.x, uv2.x));
  r_u_max = std::max(uv0.x, std::max(uv1.x, uv2.x));
  r_v_min = std::min(uv0.y, std::min(uv1.y, uv2.y));
  r_v_max = std::max(uv0.y, std::max(uv1.y, uv2.y));
  return true;
}

}  // namespace

BevelEmissiveShaderInfo bevel_emissive_analyze_shader(const Shader &shader,
                                                      const ImageManager *images)
{
  BevelEmissiveShaderInfo out;
  ShaderGraph *graph = shader.graph.get();
  if (!graph) {
    out.reject = BEVEL_EMISSIVE_REJ_NO_GRAPH;
    return out;
  }

  for (const ShaderNode *node : graph->nodes) {
    if (node && node->special_type == SHADER_SPECIAL_TYPE_OSL) {
      out.reject = BEVEL_EMISSIVE_REJ_OSL;
      return out;
    }
  }

  ShaderNode *output = graph->output();
  if (!output) {
    out.reject = BEVEL_EMISSIVE_REJ_NO_GRAPH;
    return out;
  }

  ShaderNode *root = linked_node(output->input("Surface"));
  out.reject = match_emissive_branch(root, out, images);
  return out;
}

const Attribute *bevel_emissive_find_uv_attribute(const Mesh &mesh, const ustring &uv_map)
{
  const Attribute *attr = uv_map.empty() ? mesh.attributes.find(ATTR_STD_UV) :
                                           mesh.attributes.find(uv_map);
  if (!attr || attr->type != TypeFloat2 || attr->has_motion() || attr->size <= 0 ||
      attr->data<float2>() == nullptr)
  {
    return nullptr;
  }
  if (attr->element != ATTR_ELEMENT_CORNER && attr->element != ATTR_ELEMENT_VERTEX &&
      attr->element != ATTR_ELEMENT_FACE)
  {
    return nullptr;
  }
  return attr;
}

bool BevelEmissiveGrid::build(const ImageManager::BevelFullHostImageView &view,
                              const BevelEmissiveChannelMode mode)
{
  width = 0;
  height = 0;
  bw = 0;
  bh = 0;
  channel_mode = mode;
  alpha_always_one = false;
  valid = false;
  global_summary = {};
  blocks.clear();

  if (view.pixels == nullptr || view.width <= 0 || view.height <= 0) {
    return false;
  }

  const ImageDataType dtype = view.data_type;
  const bool is_4ch = (dtype == IMAGE_DATA_TYPE_BYTE4 || dtype == IMAGE_DATA_TYPE_USHORT4 ||
                       dtype == IMAGE_DATA_TYPE_HALF4 || dtype == IMAGE_DATA_TYPE_FLOAT4);
  const bool is_1ch = (dtype == IMAGE_DATA_TYPE_BYTE || dtype == IMAGE_DATA_TYPE_USHORT ||
                       dtype == IMAGE_DATA_TYPE_HALF || dtype == IMAGE_DATA_TYPE_FLOAT);
  if (!is_4ch && !is_1ch) {
    return false;
  }

  width = view.width;
  height = view.height;
  bw = (width + BEVEL_EMISSIVE_BLOCK_SIZE - 1) >> BEVEL_EMISSIVE_BLOCK_SHIFT;
  bh = (height + BEVEL_EMISSIVE_BLOCK_SIZE - 1) >> BEVEL_EMISSIVE_BLOCK_SHIFT;

  /* 1-channel images always return Alpha = 1.0 in Cycles (even outside CLIP bounds). */
  if (mode == BEVEL_EMISSIVE_CHANNEL_ALPHA && is_1ch) {
    alpha_always_one = true;
    global_summary.max_val = 1.0f;
    global_summary.min_val = 1.0f;
    global_summary.avg_luma = 1.0f;
    global_summary.has_nonfinite = 0;
    valid = true;
    return true;
  }

  /* 256-entry LUT for BYTE / BYTE4 (sRGB linearized if `view.is_srgb`, exact 0 and 1 endpoints).
   */
  float byte_lut[256];
  if (dtype == IMAGE_DATA_TYPE_BYTE || dtype == IMAGE_DATA_TYPE_BYTE4) {
    byte_lut[0] = 0.0f;
    byte_lut[255] = 1.0f;
    for (int i = 1; i < 255; i++) {
      const float v = float(i) * (1.0f / 255.0f);
      byte_lut[i] = view.is_srgb ? srgb_to_linear_exact(v) : v;
    }
  }

  const bool read_alpha = (mode == BEVEL_EMISSIVE_CHANNEL_ALPHA);
  const bool is_srgb = view.is_srgb;

  blocks.resize(size_t(bw) * size_t(bh));
  float g_max = 0.0f;
  float g_min = FLT_MAX;
  double g_luma_sum = 0.0;
  uint64_t g_texel_count = 0;
  uint8_t g_nonfinite = 0;

  for (int by = 0; by < bh; by++) {
    const int y0 = by << BEVEL_EMISSIVE_BLOCK_SHIFT;
    const int y1 = std::min(y0 + BEVEL_EMISSIVE_BLOCK_SIZE, height);

    for (int bx = 0; bx < bw; bx++) {
      const int x0 = bx << BEVEL_EMISSIVE_BLOCK_SHIFT;
      const int x1 = std::min(x0 + BEVEL_EMISSIVE_BLOCK_SIZE, width);

      float b_max = 0.0f;
      float b_min = FLT_MAX;
      double b_luma_sum = 0.0;
      uint32_t b_texels = 0;
      uint8_t b_nonfinite = 0;

      for (int y = y0; y < y1; y++) {
        const size_t row_off = size_t(y) * size_t(width);
        for (int x = x0; x < x1; x++) {
          const size_t idx = row_off + size_t(x);
          b_texels++;

          if (read_alpha) {
            /* 4-channel alpha (always linear, never sRGB-converted). */
            float a = 0.0f;
            bool finite = true;
            if (dtype == IMAGE_DATA_TYPE_BYTE4) {
              const uchar4 p = static_cast<const uchar4 *>(view.pixels)[idx];
              a = float(p.w) * (1.0f / 255.0f);
            }
            else if (dtype == IMAGE_DATA_TYPE_USHORT4) {
              const ushort4 p = static_cast<const ushort4 *>(view.pixels)[idx];
              a = float(p.w) * (1.0f / 65535.0f);
            }
            else if (dtype == IMAGE_DATA_TYPE_HALF4) {
              const half4 p = static_cast<const half4 *>(view.pixels)[idx];
              if (!bevel_half_is_finite(p.w)) {
                finite = false;
              }
              else {
                a = half_to_float_image(p.w);
                finite = std::isfinite(a);
              }
            }
            else {
              const float4 p = static_cast<const float4 *>(view.pixels)[idx];
              a = p.w;
              finite = std::isfinite(a);
            }

            if (!finite) {
              b_nonfinite = 1;
              b_max = FLT_MAX;
              b_min = 0.0f;
              continue;
            }
            const float abs_a = std::fabs(a);
            if (abs_a > b_max) {
              b_max = abs_a;
            }
            if (a < b_min) {
              b_min = a;
            }
            b_luma_sum += double(abs_a);
          }
          else {
            /* RGB or RGB->Luma mode. */
            float r = 0.0f, g = 0.0f, b = 0.0f;
            float r_lin = 0.0f, g_lin = 0.0f, b_lin = 0.0f;
            bool finite = true;

            switch (dtype) {
              case IMAGE_DATA_TYPE_BYTE4: {
                const uchar4 p = static_cast<const uchar4 *>(view.pixels)[idx];
                r_lin = byte_lut[p.x];
                g_lin = byte_lut[p.y];
                b_lin = byte_lut[p.z];
                r = r_lin;
                g = g_lin;
                b = b_lin;
                break;
              }
              case IMAGE_DATA_TYPE_BYTE: {
                const uint8_t p = static_cast<const uint8_t *>(view.pixels)[idx];
                r_lin = g_lin = b_lin = byte_lut[p];
                r = g = b = r_lin;
                break;
              }
              case IMAGE_DATA_TYPE_USHORT4: {
                const ushort4 p = static_cast<const ushort4 *>(view.pixels)[idx];
                constexpr float inv65535 = 1.0f / 65535.0f;
                r = float(p.x) * inv65535;
                g = float(p.y) * inv65535;
                b = float(p.z) * inv65535;
                r_lin = is_srgb ? srgb_to_linear_exact(r) : r;
                g_lin = is_srgb ? srgb_to_linear_exact(g) : g;
                b_lin = is_srgb ? srgb_to_linear_exact(b) : b;
                break;
              }
              case IMAGE_DATA_TYPE_USHORT: {
                const uint16_t p = static_cast<const uint16_t *>(view.pixels)[idx];
                const float v = float(p) * (1.0f / 65535.0f);
                const float vl = is_srgb ? srgb_to_linear_exact(v) : v;
                r = g = b = v;
                r_lin = g_lin = b_lin = vl;
                break;
              }
              case IMAGE_DATA_TYPE_HALF4: {
                const half4 p = static_cast<const half4 *>(view.pixels)[idx];
                if (!bevel_half_is_finite(p.x) || !bevel_half_is_finite(p.y) ||
                    !bevel_half_is_finite(p.z))
                {
                  finite = false;
                }
                else {
                  r = half_to_float_image(p.x);
                  g = half_to_float_image(p.y);
                  b = half_to_float_image(p.z);
                  finite = std::isfinite(r) && std::isfinite(g) && std::isfinite(b);
                  if (finite) {
                    r_lin = (is_srgb && r >= 0.0f) ? srgb_to_linear_exact(r) : r;
                    g_lin = (is_srgb && g >= 0.0f) ? srgb_to_linear_exact(g) : g;
                    b_lin = (is_srgb && b >= 0.0f) ? srgb_to_linear_exact(b) : b;
                  }
                }
                break;
              }
              case IMAGE_DATA_TYPE_HALF: {
                const half p = static_cast<const half *>(view.pixels)[idx];
                if (!bevel_half_is_finite(p)) {
                  finite = false;
                }
                else {
                  const float v = half_to_float_image(p);
                  finite = std::isfinite(v);
                  if (finite) {
                    const float vl = (is_srgb && v >= 0.0f) ? srgb_to_linear_exact(v) : v;
                    r = g = b = v;
                    r_lin = g_lin = b_lin = vl;
                  }
                }
                break;
              }
              case IMAGE_DATA_TYPE_FLOAT4: {
                const float4 p = static_cast<const float4 *>(view.pixels)[idx];
                r = p.x;
                g = p.y;
                b = p.z;
                finite = std::isfinite(r) && std::isfinite(g) && std::isfinite(b);
                if (finite) {
                  r_lin = (is_srgb && r >= 0.0f) ? srgb_to_linear_exact(r) : r;
                  g_lin = (is_srgb && g >= 0.0f) ? srgb_to_linear_exact(g) : g;
                  b_lin = (is_srgb && b >= 0.0f) ? srgb_to_linear_exact(b) : b;
                }
                break;
              }
              case IMAGE_DATA_TYPE_FLOAT: {
                const float v = static_cast<const float *>(view.pixels)[idx];
                finite = std::isfinite(v);
                if (finite) {
                  const float vl = (is_srgb && v >= 0.0f) ? srgb_to_linear_exact(v) : v;
                  r = g = b = v;
                  r_lin = g_lin = b_lin = vl;
                }
                break;
              }
              default:
                return false;
            }

            if (!finite) {
              b_nonfinite = 1;
              b_max = FLT_MAX;
              b_min = 0.0f;
              continue;
            }

            /* Preserve any non-zero channel (including negative floats) so we never falsely prune.
             */
            const float c_max = std::max(std::fabs(r_lin),
                                         std::max(std::fabs(g_lin), std::fabs(b_lin)));
            const float raw_max = std::max(std::fabs(r), std::max(std::fabs(g), std::fabs(b)));
            const float tmax = (c_max > 0.0f) ? c_max : raw_max;
            if (tmax > b_max) {
              b_max = tmax;
            }
            const float tmin = std::min(r_lin, std::min(g_lin, b_lin));
            if (tmin < b_min) {
              b_min = tmin;
            }
            const float luma = 0.2126f * std::fabs(r_lin) + 0.7152f * std::fabs(g_lin) +
                               0.0722f * std::fabs(b_lin);
            b_luma_sum += double(luma);
          }
        }
      }

      BevelEmissiveBlock &blk = blocks[size_t(by) * size_t(bw) + size_t(bx)];
      blk.max_val = b_max;
      blk.min_val = (b_texels > 0) ? b_min : 0.0f;
      blk.avg_luma = (b_texels > 0 && !b_nonfinite) ? float(b_luma_sum / double(b_texels)) : 0.0f;
      blk.has_nonfinite = b_nonfinite;

      if (b_max > g_max) {
        g_max = b_max;
      }
      if (blk.min_val < g_min) {
        g_min = blk.min_val;
      }
      g_luma_sum += b_luma_sum;
      g_texel_count += b_texels;
      g_nonfinite |= b_nonfinite;
    }
  }

  global_summary.max_val = g_max;
  global_summary.min_val = (g_texel_count > 0) ? g_min : 0.0f;
  global_summary.avg_luma = (g_texel_count > 0 && !g_nonfinite) ?
                                float(g_luma_sum / double(g_texel_count)) :
                                0.0f;
  global_summary.has_nonfinite = g_nonfinite;
  valid = true;
  return true;
}

BevelEmissiveQueryResult BevelEmissiveGrid::query_uv_bbox(float u_min,
                                                          float u_max,
                                                          float v_min,
                                                          float v_max,
                                                          const int interpolation,
                                                          const int extension,
                                                          const bool invert_fac) const
{
  BevelEmissiveQueryResult res;
  if (!valid || width <= 0 || height <= 0) {
    res.prune = false;
    res.energy_scale = 1.0f;
    return res;
  }

  /* 1-channel image read via Alpha is identically 1.0 everywhere (even outside CLIP). */
  if (alpha_always_one) {
    res.max_val = 1.0f;
    res.min_val = 1.0f;
    if (invert_fac) {
      res.prune = true;
      res.energy_scale = 0.0f;
    }
    else {
      res.prune = false;
      res.energy_scale = 1.0f;
    }
    return res;
  }

  if (!std::isfinite(u_min) || !std::isfinite(u_max) || !std::isfinite(v_min) ||
      !std::isfinite(v_max))
  {
    res.prune = false;
    res.energy_scale = 1.0f;
    res.max_val = global_summary.max_val;
    res.min_val = 0.0f;
    return res;
  }

  if (u_min > u_max) {
    std::swap(u_min, u_max);
  }
  if (v_min > v_max) {
    std::swap(v_min, v_max);
  }

  /* Exact filter-support + rounding padding matching `bevel_cutout_bake.h`:
   * Closest = +-1, Linear = +-2, Cubic/Smart = +-3. */
  const bool is_cubic = (interpolation == INTERPOLATION_CUBIC ||
                         interpolation == INTERPOLATION_SMART);
  const int pad = (interpolation == INTERPOLATION_CLOSEST) ? 1 :
                  (interpolation == INTERPOLATION_LINEAR)  ? 2 :
                                                             3;

  int xl[2], xh[2], yl[2], yh[2];
  bool x_outside = false;
  bool y_outside = false;
  const int nx = uv_interval_to_texel_spans(u_min, u_max, width, pad, extension, xl, xh, x_outside);
  const int ny = uv_interval_to_texel_spans(
      v_min, v_max, height, pad, extension, yl, yh, y_outside);

  /* Completely outside CLIP bounds (with !alpha_always_one): every sample returns 0.0. */
  if (nx == 0 || ny == 0) {
    res.max_val = 0.0f;
    res.min_val = 0.0f;
    if (!invert_fac) {
      res.prune = true;
      res.energy_scale = 0.0f;
    }
    else {
      res.prune = false;
      res.energy_scale = 1.0f;
    }
    return res;
  }

  float max_val = 0.0f;
  float min_val = FLT_MAX;
  float avg_luma = 0.0f;
  uint8_t has_nonfinite = 0;

  /* O(1) fast path when the query covers the full image. */
  if (nx == 1 && ny == 1 && xl[0] == 0 && xh[0] == width - 1 && yl[0] == 0 && yh[0] == height - 1)
  {
    max_val = global_summary.max_val;
    min_val = global_summary.min_val;
    avg_luma = global_summary.avg_luma;
    has_nonfinite = global_summary.has_nonfinite;
  }
  else {
    double luma_sum = 0.0;
    uint64_t blk_count = 0;
    for (int iy = 0; iy < ny; iy++) {
      const int by0 = yl[iy] >> BEVEL_EMISSIVE_BLOCK_SHIFT;
      const int by1 = yh[iy] >> BEVEL_EMISSIVE_BLOCK_SHIFT;
      for (int ix = 0; ix < nx; ix++) {
        const int bx0 = xl[ix] >> BEVEL_EMISSIVE_BLOCK_SHIFT;
        const int bx1 = xh[ix] >> BEVEL_EMISSIVE_BLOCK_SHIFT;
        for (int by = by0; by <= by1; by++) {
          const size_t row = size_t(by) * size_t(bw);
          for (int bx = bx0; bx <= bx1; bx++) {
            const BevelEmissiveBlock &blk = blocks[row + size_t(bx)];
            if (blk.max_val > max_val) {
              max_val = blk.max_val;
            }
            if (blk.min_val < min_val) {
              min_val = blk.min_val;
            }
            luma_sum += double(blk.avg_luma);
            blk_count++;
            has_nonfinite |= blk.has_nonfinite;
          }
        }
      }
    }
    avg_luma = (blk_count > 0) ? float(luma_sum / double(blk_count)) : 0.0f;
  }

  if (x_outside || y_outside) {
    /* Out-of-bounds CLIP texels contribute 0.0 (never affect max_val, force min_val to 0.0). */
    min_val = 0.0f;
  }

  res.max_val = max_val;
  res.min_val = min_val;

  if (has_nonfinite) {
    res.prune = false;
    res.energy_scale = 1.0f;
    return res;
  }

  if (!invert_fac) {
    if (max_val == 0.0f) {
      res.prune = true;
      res.energy_scale = 0.0f;
      return res;
    }
    /* Conservative floor prevents under-weighting a tiny bright hot-spot pixel to 0. */
    float scale = std::max(avg_luma, 1e-4f * max_val);
    if (!(scale > 0.0f) || !std::isfinite(scale)) {
      scale = FLT_MIN;
    }
    else if (scale > 1e8f) {
      scale = 1e8f;
    }
    res.prune = false;
    res.energy_scale = scale;
    return res;
  }

  /* `invert_fac` (MixClosure with EmissionNode in Closure1, weight = 1 - saturate(fac)):
   * For Cubic/Smart interpolation, negative filter lobes could dip below 1.0 if neighboring
   * HDR texels vary above 1.0, so require uniform 1.0 (`min_val == 1.0 && max_val == 1.0`);
   * for Closest/Linear (non-negative weights), `min_val >= 1.0` guarantees `fac >= 1.0`. */
  const bool inverted_zero = is_cubic ? (min_val == 1.0f && max_val == 1.0f) : (min_val >= 1.0f);
  if (inverted_zero) {
    res.prune = true;
    res.energy_scale = 0.0f;
    return res;
  }

  const float eff_max = clamp(1.0f - min_val, 0.0f, 1.0f);
  const float eff_avg = clamp(1.0f - avg_luma, 0.0f, 1.0f);
  float scale = std::max(eff_avg, 1e-4f * eff_max);
  if (!(scale > 0.0f) || !std::isfinite(scale)) {
    scale = 1e-4f;
  }
  res.prune = false;
  res.energy_scale = scale;
  return res;
}

void bevel_emissive_build_prune_data(const Scene *scene,
                                     const DeviceScene *dscene,
                                     BevelEmissivePruneData &out)
{
  out = {};
  if (scene == nullptr || dscene == nullptr || scene->image_manager == nullptr) {
    return;
  }

  /* 1. Analyze used emissive shaders. */
  map<const Shader *, BevelEmissiveShaderInfo> shader_infos;
  size_t eligible_shaders = 0;
  for (const Shader *shader : scene->shaders) {
    if (shader == nullptr || !shader->reference_count() ||
        shader->emission_sampling == EMISSION_SAMPLING_NONE)
    {
      continue;
    }
    BevelEmissiveShaderInfo info = bevel_emissive_analyze_shader(*shader,
                                                                 scene->image_manager.get());
    /* Release temporary ImageHandle immediately after extracting `image_texture_id`. */
    info.handle.clear();
    if (info.reject == BEVEL_EMISSIVE_OK && info.image_texture_id >= 0 &&
        info.image_texture_id != KERNEL_IMAGE_NONE)
    {
      eligible_shaders++;
      shader_infos[shader] = std::move(info);
    }
  }

  out.eligible_shaders = eligible_shaders;
  if (eligible_shaders == 0) {
    return;
  }

  /* 2. Lazy per-(image_texture_id, channel_mode) block grid cache. */
  struct GridKey {
    int image_texture_id = -1;
    int channel_mode = 0;
    bool operator<(const GridKey &o) const
    {
      return std::tie(image_texture_id, channel_mode) <
             std::tie(o.image_texture_id, o.channel_mode);
    }
  };
  map<GridKey, BevelEmissiveGrid> grid_cache;

  auto get_grid = [&](const BevelEmissiveShaderInfo &info) -> const BevelEmissiveGrid * {
    const GridKey key{info.image_texture_id, int(info.channel_mode)};
    auto it = grid_cache.find(key);
    if (it != grid_cache.end()) {
      return it->second.valid ? &it->second : nullptr;
    }
    BevelEmissiveGrid grid;
    ImageManager::BevelFullHostImageView view;
    if (scene->image_manager->bevel_get_full_host_image(*dscene, info.image_texture_id, view)) {
      grid.build(view, info.channel_mode);
    }
    auto inserted = grid_cache.emplace(key, std::move(grid)).first;
    return inserted->second.valid ? &inserted->second : nullptr;
  };

  /* 3. Evaluate each unique emissive mesh once, and link all instanced objects to it. */
  const size_t num_objects = scene->objects.size();
  out.object_has_pruning.assign(num_objects, 0);
  out.object_mesh_index.assign(num_objects, -1);

  map<const Mesh *, int> mesh_to_idx;

  for (size_t obj_idx = 0; obj_idx < num_objects; obj_idx++) {
    const Object *object = scene->objects[obj_idx];
    if (object == nullptr || object->get_geometry() == nullptr ||
        !object->get_geometry()->is_mesh() || !object->usable_as_light())
    {
      continue;
    }

    const Mesh *mesh = static_cast<const Mesh *>(object->get_geometry());
    const size_t num_tris = mesh->num_triangles();
    if (num_tris == 0) {
      continue;
    }

    auto mit = mesh_to_idx.find(mesh);
    if (mit == mesh_to_idx.end()) {
      const array<Node *> &used_shaders = mesh->get_used_shaders();
      struct SlotData {
        bool emissive = false;
        bool eligible = false;
        const BevelEmissiveShaderInfo *info = nullptr;
        const BevelEmissiveGrid *grid = nullptr;
        const Attribute *uv_attr = nullptr;
        const float2 *uv_data = nullptr;
      };

      auto build_slot_data = [&](const Shader *sh) -> SlotData {
        SlotData sd;
        if (sh == nullptr || sh->emission_sampling == EMISSION_SAMPLING_NONE) {
          return sd;
        }
        sd.emissive = true;
        auto sit = shader_infos.find(sh);
        if (sit == shader_infos.end()) {
          return sd;
        }
        const BevelEmissiveShaderInfo &info = sit->second;
        const Attribute *uv_attr = bevel_emissive_find_uv_attribute(*mesh, info.uv_map);
        if (uv_attr == nullptr) {
          return sd;
        }
        const BevelEmissiveGrid *grid = get_grid(info);
        if (grid == nullptr) {
          return sd;
        }
        sd.eligible = true;
        sd.info = &info;
        sd.grid = grid;
        sd.uv_attr = uv_attr;
        sd.uv_data = uv_attr->data<float2>();
        return sd;
      };

      vector<SlotData> slots(used_shaders.size());
      bool any_eligible_slot = false;
      for (size_t s = 0; s < used_shaders.size(); s++) {
        slots[s] = build_slot_data(static_cast<const Shader *>(used_shaders[s]));
        any_eligible_slot |= slots[s].eligible;
      }
      const SlotData default_slot = build_slot_data(scene->default_surface);
      any_eligible_slot |= default_slot.eligible;

      if (!any_eligible_slot) {
        mesh_to_idx[mesh] = -1;
        continue;
      }

      BevelEmissiveMeshPrune mp;
      mp.tri_active.assign(num_tris, 1);
      mp.tri_energy_scale.assign(num_tris, 1.0f);

      const array<int> &mesh_shaders = mesh->get_shader();
      int first_emissive_tri = -1;
      int first_sentinel_tri = -1;

      for (size_t t = 0; t < num_tris; t++) {
        const int slot_idx = (t < mesh_shaders.size()) ? mesh_shaders[t] : -1;
        const SlotData &slot = (slot_idx >= 0 && size_t(slot_idx) < slots.size()) ?
                                   slots[slot_idx] :
                                   default_slot;
        if (!slot.emissive) {
          continue;
        }

        mp.total_emissive_tris++;
        if (first_emissive_tri < 0) {
          first_emissive_tri = int(t);
        }

        if (!slot.eligible) {
          mp.surviving_tris++;
          if (mp.first_surviving_tri < 0) {
            mp.first_surviving_tri = int(t);
          }
          continue;
        }

        float u_min = 0.0f, u_max = 0.0f, v_min = 0.0f, v_max = 0.0f;
        if (!triangle_uv_bbox(
                *mesh, *slot.uv_attr, slot.uv_data, t, u_min, u_max, v_min, v_max))
        {
          mp.surviving_tris++;
          if (mp.first_surviving_tri < 0) {
            mp.first_surviving_tri = int(t);
          }
          continue;
        }

        const BevelEmissiveQueryResult q = slot.grid->query_uv_bbox(u_min,
                                                                    u_max,
                                                                    v_min,
                                                                    v_max,
                                                                    slot.info->interpolation,
                                                                    slot.info->extension,
                                                                    slot.info->invert_fac);
        if (q.prune) {
          mp.tri_active[t] = 0;
          mp.tri_energy_scale[t] = 0.0f;
          mp.pruned_tris++;
          mp.has_pruning_or_weighting = true;
          if (slot.info->needs_sentinel) {
            mp.needs_sentinel = true;
            if (first_sentinel_tri < 0) {
              first_sentinel_tri = int(t);
            }
          }
        }
        else {
          mp.tri_active[t] = 1;
          mp.tri_energy_scale[t] = q.energy_scale;
          mp.surviving_tris++;
          mp.weighted_tris++;
          mp.has_pruning_or_weighting = true;
          if (mp.first_surviving_tri < 0) {
            mp.first_surviving_tri = int(t);
          }
        }
      }

      /* CRITICAL TRAP 1A: If all emissive triangles were pruned on a `needs_sentinel` mesh
       * (e.g. standalone EmissionNode where `svm_node_closure_emission` unconditionally sets
       * `SR_EMISSION`), retain one sentinel triangle with minimal positive energy so
       * `triangle_to_tree` and `light_to_tree` stay valid and finite for BSDF MIS lookups. */
      if (mp.surviving_tris == 0 && mp.pruned_tris > 0 && mp.needs_sentinel) {
        const int sentinel_tri = (first_sentinel_tri >= 0) ? first_sentinel_tri :
                                                             first_emissive_tri;
        if (sentinel_tri >= 0 && size_t(sentinel_tri) < num_tris) {
          mp.tri_active[sentinel_tri] = 1;
          mp.tri_energy_scale[sentinel_tri] = 1e-4f;
          mp.pruned_tris--;
          mp.surviving_tris = 1;
          mp.first_surviving_tri = sentinel_tri;
        }
      }

      if (mp.has_pruning_or_weighting) {
        const int new_idx = int(out.meshes.size());
        out.meshes.push_back(std::move(mp));
        mit = mesh_to_idx.emplace(mesh, new_idx).first;
      }
      else {
        mit = mesh_to_idx.emplace(mesh, -1).first;
      }
    }

    const int mesh_idx = mit->second;
    if (mesh_idx >= 0) {
      out.object_has_pruning[obj_idx] = 1;
      out.object_mesh_index[obj_idx] = mesh_idx;
      const BevelEmissiveMeshPrune &mp = out.meshes[mesh_idx];
      out.total_emissive_tris += mp.total_emissive_tris;
      out.pruned_tris += mp.pruned_tris;
      out.weighted_tris += mp.weighted_tris;
    }
  }
}

CCL_NAMESPACE_END
