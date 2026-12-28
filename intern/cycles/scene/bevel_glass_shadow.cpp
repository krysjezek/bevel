/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-GLASS-SHADOW -- Architectural Glass Shadow Shortcut: host-side shadow-ray partial
 * evaluator for `ShaderGraph`. */

#include "scene/bevel_glass_shadow.h"

#include <cmath>
#include <unordered_map>

#include "kernel/geom/bevel_glass_shadow.h"
#include "kernel/svm/boolean_math.h"
#include "kernel/svm/color_util.h"
#include "kernel/svm/integer_math.h"
#include "kernel/svm/math_util.h"
#include "kernel/svm/ramp_util.h"
#include "kernel/svm/types.h"
#include "kernel/types.h"

#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "util/color.h"
#include "util/math_base.h"
#include "util/math_float3.h"

CCL_NAMESPACE_BEGIN

const char *bevel_glass_shadow_tier_text(const BevelGlassShadowTier tier)
{
  switch (tier) {
    case BEVEL_GLASS_SHADOW_TIER_NONE:
      return "none";
    case BEVEL_GLASS_SHADOW_TIER_OPAQUE:
      return "opaque (Tier 0)";
    case BEVEL_GLASS_SHADOW_TIER_WHITE:
      return "white transparent (Tier 1)";
    case BEVEL_GLASS_SHADOW_TIER_TINT:
      return "tinted transparent (Tier 2)";
    case BEVEL_GLASS_SHADOW_TIER_BACK_TRANS:
      return "backfacing transparent (Tier 3a)";
    case BEVEL_GLASS_SHADOW_TIER_FRONT_TRANS:
      return "frontfacing transparent (Tier 3b)";
  }
  return "unknown";
}

uint4 bevel_glass_shadow_pack(const BevelGlassShadowResult &result)
{
  switch (result.tier) {
    case BEVEL_GLASS_SHADOW_TIER_OPAQUE:
      return bevel_glass_shadow_pack_opaque();
    case BEVEL_GLASS_SHADOW_TIER_WHITE:
      return bevel_glass_shadow_pack_white();
    case BEVEL_GLASS_SHADOW_TIER_TINT:
      return bevel_glass_shadow_pack_tint(result.tint);
    case BEVEL_GLASS_SHADOW_TIER_BACK_TRANS:
      return bevel_glass_shadow_pack_back_trans(result.tint);
    case BEVEL_GLASS_SHADOW_TIER_FRONT_TRANS:
      return bevel_glass_shadow_pack_front_trans(result.tint);
    case BEVEL_GLASS_SHADOW_TIER_NONE:
      break;
  }
  return make_uint4(BEVEL_CUTOUT_GRID_NONE, 0u, 0u, 0u);
}

namespace {

constexpr int MAX_EVAL_DEPTH = 64;

template<typename T> bool is_a(const ShaderNode *node)
{
  return node != nullptr && node->type == T::get_node_type();
}

bool is_finite_float3(const float3 v)
{
  return isfinite_safe(v.x) && isfinite_safe(v.y) && isfinite_safe(v.z);
}

float smootherstep_host(const float edge0, const float edge1, float x)
{
  x = clamp(safe_divide((x - edge0), (edge1 - edge0)), 0.0f, 1.0f);
  return x * x * x * (x * (x * 6.0f - 15.0f) + 10.0f);
}

bool math_op_uses_value2(const NodeMathType type)
{
  switch (type) {
    case NODE_MATH_SQRT:
    case NODE_MATH_INV_SQRT:
    case NODE_MATH_ABSOLUTE:
    case NODE_MATH_RADIANS:
    case NODE_MATH_DEGREES:
    case NODE_MATH_ROUND:
    case NODE_MATH_FLOOR:
    case NODE_MATH_CEIL:
    case NODE_MATH_FRACTION:
    case NODE_MATH_TRUNC:
    case NODE_MATH_SINE:
    case NODE_MATH_COSINE:
    case NODE_MATH_TANGENT:
    case NODE_MATH_SINH:
    case NODE_MATH_COSH:
    case NODE_MATH_TANH:
    case NODE_MATH_ARCSINE:
    case NODE_MATH_ARCCOSINE:
    case NODE_MATH_ARCTANGENT:
    case NODE_MATH_SIGN:
    case NODE_MATH_EXPONENT:
      return false;
    default:
      return true;
  }
}

bool math_op_uses_value3(const NodeMathType type)
{
  switch (type) {
    case NODE_MATH_WRAP:
    case NODE_MATH_COMPARE:
    case NODE_MATH_MULTIPLY_ADD:
    case NODE_MATH_SMOOTH_MIN:
    case NODE_MATH_SMOOTH_MAX:
      return true;
    default:
      return false;
  }
}

bool integer_math_uses_value2(const NodeIntegerMathType type)
{
  switch (type) {
    case NODE_INTEGER_MATH_ABSOLUTE:
    case NODE_INTEGER_MATH_NEGATE:
    case NODE_INTEGER_MATH_SIGN:
      return false;
    default:
      return true;
  }
}

bool integer_math_uses_value3(const NodeIntegerMathType type)
{
  return type == NODE_INTEGER_MATH_MULTIPLY_ADD;
}

bool vector_math_uses_vector2(const NodeVectorMathType type)
{
  switch (type) {
    case NODE_VECTOR_MATH_LENGTH:
    case NODE_VECTOR_MATH_SCALE:
    case NODE_VECTOR_MATH_NORMALIZE:
    case NODE_VECTOR_MATH_ROUND:
    case NODE_VECTOR_MATH_FLOOR:
    case NODE_VECTOR_MATH_CEIL:
    case NODE_VECTOR_MATH_FRACTION:
    case NODE_VECTOR_MATH_ABSOLUTE:
    case NODE_VECTOR_MATH_SIGN:
    case NODE_VECTOR_MATH_SINE:
    case NODE_VECTOR_MATH_COSINE:
    case NODE_VECTOR_MATH_TANGENT:
      return false;
    default:
      return true;
  }
}

bool vector_math_uses_vector3(const NodeVectorMathType type)
{
  switch (type) {
    case NODE_VECTOR_MATH_FACEFORWARD:
    case NODE_VECTOR_MATH_MULTIPLY_ADD:
    case NODE_VECTOR_MATH_WRAP:
      return true;
    default:
      return false;
  }
}

bool vector_math_uses_scale(const NodeVectorMathType type)
{
  return type == NODE_VECTOR_MATH_SCALE || type == NODE_VECTOR_MATH_REFRACT;
}

/* Pure opaque surface closures: on a shadow ray these never call `bsdf_transparent_setup` and
 * never set `SR_RAY_PORTAL`. Explicitly enumerated so unknown/future closures bail out safely. */
bool is_pure_opaque_surface_closure(const ShaderNode *node)
{
  return is_a<DiffuseBsdfNode>(node) || is_a<GlossyBsdfNode>(node) || is_a<GlassBsdfNode>(node) ||
         is_a<RefractionBsdfNode>(node) || is_a<TranslucentBsdfNode>(node) ||
         is_a<SheenBsdfNode>(node) || is_a<MetallicBsdfNode>(node) || is_a<ToonBsdfNode>(node) ||
         is_a<SubsurfaceScatteringNode>(node) || is_a<PrincipledHairBsdfNode>(node) ||
         is_a<HairBsdfNode>(node) || is_a<EmissionNode>(node) || is_a<BackgroundNode>(node) ||
         is_a<HoldoutNode>(node);
}

class ShadowRayPartialEvaluator {
 public:
  ShadowRayPartialEvaluator(const ShaderGraph &graph,
                            ShaderManager *shader_manager,
                            const float backfacing_val,
                            const bool defer_arch_glass_to_lt03 = false)
      : graph_(graph),
        shader_manager_(shader_manager),
        backfacing_val_(backfacing_val),
        defer_arch_glass_to_lt03_(defer_arch_glass_to_lt03)
  {
  }

  bool used_backfacing = false;

  bool evaluate_surface(float3 &r_transparency)
  {
    OutputNode *output = const_cast<ShaderGraph &>(graph_).output();
    if (output == nullptr) {
      return false;
    }
    ShaderInput *surface_in = output->input("Surface");
    if (surface_in == nullptr || surface_in->link == nullptr) {
      return false;
    }

    /* Phase 1: Walk closure tree (`MixClosureNode` / `AddClosureNode`) accumulating exact per-leaf
     * `mix_weight`, matching `ShaderGraph::transform_multi_closure` so a closure shared across
     * multiple branches sums its weights before `CLOSURE_WEIGHT_CUTOFF` testing. Zero-weight
     * branches are short-circuited identically to `svm_node_closure_bsdf`. */
    std::unordered_map<ShaderNode *, float> leaf_weights;
    vector<ShaderNode *> leaf_order;
    if (!collect_closure_weights(
            surface_in->link->parent, 1.0f, leaf_weights, leaf_order, 0))
    {
      return false;
    }

    /* Phase 2: Sum transparent extinction from every active leaf closure. */
    float3 total = zero_float3();
    for (ShaderNode *leaf : leaf_order) {
      const float weight = leaf_weights[leaf];
      if (!(weight > 0.0f) || !isfinite_safe(weight)) {
        if (weight == 0.0f) {
          continue;
        }
        return false;
      }

      if (is_a<TransparentBsdfNode>(leaf)) {
        float3 col = zero_float3();
        if (!eval_float3(leaf->input("Color"), col, 0) || !is_finite_float3(col)) {
          return false;
        }
        const float3 w = col * weight;
        if (!is_finite_float3(w)) {
          return false;
        }
        if (fabsf(average(w)) >= CLOSURE_WEIGHT_CUTOFF) {
          total += w;
        }
      }
      else if (is_a<PrincipledBsdfNode>(leaf)) {
        /* Reject thin-walled glass with non-zero transmission: `bsdf_thin_glass_setup` creates
         * a view-dependent transparent closure on non-camera rays.
         * Also defer to BV-LT03 when `shader.bevel_is_arch_glass` is true and transmission is
         * reachable with non-zero shadow-ray weight (e.g. `Principled(Transmission=1, Alpha=0.5)`),
         * so BV-GLASS-SHADOW never steals Fresnel glass transmittance from BV-LT03. */
        int thin_wall = 0;
        if (!eval_int(leaf->input("Thin Wall"), thin_wall, 0)) {
          return false;
        }
        if (thin_wall != 0 || defer_arch_glass_to_lt03_) {
          float transmission = 0.0f;
          if (!eval_float(leaf->input("Transmission Weight"), transmission, 0) ||
              !isfinite_safe(transmission))
          {
            return false;
          }
          if (saturatef(transmission) > CLOSURE_WEIGHT_CUTOFF) {
            return false;
          }
        }

        float alpha_raw = 1.0f;
        if (!eval_float(leaf->input("Alpha"), alpha_raw, 0) || !isfinite_safe(alpha_raw)) {
          return false;
        }
        const float alpha = saturatef(alpha_raw);
        if (alpha < 1.0f) {
          const float3 w = make_float3(weight) * (1.0f - alpha);
          if (!is_finite_float3(w)) {
            return false;
          }
          if (fabsf(average(w)) >= CLOSURE_WEIGHT_CUTOFF) {
            total += w;
          }
        }
      }
      else if (is_pure_opaque_surface_closure(leaf)) {
        /* BEVEL: BV-LT03 begin */
        /* When BV-LT03 is active on this shader, any Glass or Refraction BSDF reachable with
         * non-zero shadow-ray weight (e.g. `Mix(Glass, Transparent, 0.2)`) emits view-dependent
         * Fresnel glass shadow transmittance via BV-LT03 and must not be short-circuited by
         * BV-GLASS-SHADOW. Dead branches under `IsShadowRay == 1` (e.g. `Mix(Glass, Transparent,
         * IsShadowRay)`) are already pruned in Phase 1 and continue using BV-GLASS-SHADOW. */
        if (defer_arch_glass_to_lt03_ &&
            (is_a<GlassBsdfNode>(leaf) || is_a<RefractionBsdfNode>(leaf)))
        {
          return false;
        }
        /* BEVEL: BV-LT03 end */
        /* Contributes zero transparent extinction on shadow rays. */
      }
      else {
        /* Unknown closure (e.g. RayPortalBsdfNode, OSL, future closure types): bail out. */
        return false;
      }
    }

    if (!is_finite_float3(total)) {
      return false;
    }
    r_transparency = total;
    return true;
  }

 private:
  struct CachedVal {
    bool valid = false;
    float f = 0.0f;
    float3 v = zero_float3();
    int i = 0;
  };

  const ShaderGraph &graph_;
  ShaderManager *shader_manager_ = nullptr;
  float backfacing_val_ = 0.0f;
  bool defer_arch_glass_to_lt03_ = false;

  std::unordered_map<const ShaderOutput *, CachedVal> float_cache_;
  std::unordered_map<const ShaderOutput *, CachedVal> float3_cache_;
  std::unordered_map<const ShaderOutput *, CachedVal> int_cache_;

  bool linear_rgb_to_gray_exact(const float3 c, float &r_gray) const
  {
    if (shader_manager_ != nullptr) {
      r_gray = shader_manager_->linear_rgb_to_gray(c);
      return true;
    }
    /* Standard linear Rec.709 luminance weights matching default `ShaderManager::rgb_to_y`. */
    r_gray = dot(c, make_float3(0.2126729f, 0.7151522f, 0.0721750f));
    return true;
  }

  bool collect_closure_weights(ShaderNode *node,
                               const float weight,
                               std::unordered_map<ShaderNode *, float> &leaf_weights,
                               vector<ShaderNode *> &leaf_order,
                               const int depth)
  {
    if (node == nullptr || weight == 0.0f) {
      return true;
    }
    if (depth > MAX_EVAL_DEPTH || !isfinite_safe(weight)) {
      return false;
    }

    if (is_a<MixClosureNode>(node)) {
      float fac_raw = 0.5f;
      if (!eval_float(node->input("Fac"), fac_raw, depth + 1) || !isfinite_safe(fac_raw)) {
        return false;
      }
      const float fac = saturatef(fac_raw);
      const float w1 = weight * (1.0f - fac);
      const float w2 = weight * fac;

      if (w1 > 0.0f) {
        ShaderInput *c1 = node->input("Closure1");
        if (c1 && c1->link) {
          if (!collect_closure_weights(c1->link->parent, w1, leaf_weights, leaf_order, depth + 1))
          {
            return false;
          }
        }
      }
      if (w2 > 0.0f) {
        ShaderInput *c2 = node->input("Closure2");
        if (c2 && c2->link) {
          if (!collect_closure_weights(c2->link->parent, w2, leaf_weights, leaf_order, depth + 1))
          {
            return false;
          }
        }
      }
      return true;
    }

    if (is_a<AddClosureNode>(node)) {
      ShaderInput *c1 = node->input("Closure1");
      if (c1 && c1->link) {
        if (!collect_closure_weights(c1->link->parent, weight, leaf_weights, leaf_order, depth + 1))
        {
          return false;
        }
      }
      ShaderInput *c2 = node->input("Closure2");
      if (c2 && c2->link) {
        if (!collect_closure_weights(c2->link->parent, weight, leaf_weights, leaf_order, depth + 1))
        {
          return false;
        }
      }
      return true;
    }

    auto it = leaf_weights.find(node);
    if (it == leaf_weights.end()) {
      leaf_weights.emplace(node, weight);
      leaf_order.push_back(node);
    }
    else {
      it->second += weight;
    }
    return true;
  }

  /* --- Input socket readers (handle both unlinked constants and linked outputs) --- */

  bool eval_float(const ShaderInput *in, float &r_val, const int depth)
  {
    if (in == nullptr || depth > MAX_EVAL_DEPTH) {
      return false;
    }
    if (in->link == nullptr) {
      if (in->type() == SocketType::FLOAT) {
        r_val = in->parent->get_float(in->socket_type);
        return isfinite_safe(r_val);
      }
      if (in->type() == SocketType::INT) {
        r_val = float(in->parent->get_int(in->socket_type));
        return true;
      }
      return false;
    }
    return eval_output_as_float(in->link, r_val, depth + 1);
  }

  bool eval_int(const ShaderInput *in, int &r_val, const int depth)
  {
    if (in == nullptr || depth > MAX_EVAL_DEPTH) {
      return false;
    }
    if (in->link == nullptr) {
      if (in->type() == SocketType::INT) {
        r_val = in->parent->get_int(in->socket_type);
        return true;
      }
      if (in->type() == SocketType::FLOAT) {
        const float f = in->parent->get_float(in->socket_type);
        if (!isfinite_safe(f)) {
          return false;
        }
        r_val = int(f);
        return true;
      }
      return false;
    }
    return eval_output_as_int(in->link, r_val, depth + 1);
  }

  bool eval_float3(const ShaderInput *in, float3 &r_val, const int depth)
  {
    if (in == nullptr || depth > MAX_EVAL_DEPTH) {
      return false;
    }
    if (in->link == nullptr) {
      if (SocketType::is_float3(in->type())) {
        r_val = in->parent->get_float3(in->socket_type);
        return is_finite_float3(r_val);
      }
      if (in->type() == SocketType::FLOAT) {
        const float f = in->parent->get_float(in->socket_type);
        if (!isfinite_safe(f)) {
          return false;
        }
        r_val = make_float3(f, f, f);
        return true;
      }
      return false;
    }
    return eval_output_as_float3(in->link, r_val, depth + 1);
  }

  /* --- Implicit type adaptation across output -> input links (for unfinalized graphs) --- */

  bool eval_output_as_float(const ShaderOutput *out, float &r_val, const int depth)
  {
    if (out == nullptr) {
      return false;
    }
    if (out->type() == SocketType::FLOAT) {
      return eval_output_float(out, r_val, depth);
    }
    if (out->type() == SocketType::INT) {
      int iv = 0;
      if (!eval_output_int(out, iv, depth)) {
        return false;
      }
      r_val = float(iv);
      return true;
    }
    if (SocketType::is_float3(out->type())) {
      float3 v = zero_float3();
      if (!eval_output_float3(out, v, depth)) {
        return false;
      }
      if (out->type() == SocketType::COLOR) {
        return linear_rgb_to_gray_exact(v, r_val);
      }
      r_val = average(v);
      return isfinite_safe(r_val);
    }
    return false;
  }

  bool eval_output_as_int(const ShaderOutput *out, int &r_val, const int depth)
  {
    if (out == nullptr) {
      return false;
    }
    if (out->type() == SocketType::INT) {
      return eval_output_int(out, r_val, depth);
    }
    if (out->type() == SocketType::FLOAT) {
      float fv = 0.0f;
      if (!eval_output_float(out, fv, depth) || !isfinite_safe(fv)) {
        return false;
      }
      r_val = int(fv);
      return true;
    }
    if (SocketType::is_float3(out->type())) {
      float fv = 0.0f;
      if (!eval_output_as_float(out, fv, depth) || !isfinite_safe(fv)) {
        return false;
      }
      r_val = int(fv);
      return true;
    }
    return false;
  }

  bool eval_output_as_float3(const ShaderOutput *out, float3 &r_val, const int depth)
  {
    if (out == nullptr) {
      return false;
    }
    if (SocketType::is_float3(out->type())) {
      return eval_output_float3(out, r_val, depth);
    }
    if (out->type() == SocketType::FLOAT) {
      float fv = 0.0f;
      if (!eval_output_float(out, fv, depth)) {
        return false;
      }
      r_val = make_float3(fv, fv, fv);
      return true;
    }
    if (out->type() == SocketType::INT) {
      int iv = 0;
      if (!eval_output_int(out, iv, depth)) {
        return false;
      }
      const float fv = float(iv);
      r_val = make_float3(fv, fv, fv);
      return true;
    }
    return false;
  }

  /* --- Typed output evaluators with memoization --- */

  bool eval_output_float(const ShaderOutput *out, float &r_val, const int depth)
  {
    if (out == nullptr || depth > MAX_EVAL_DEPTH) {
      return false;
    }
    auto it = float_cache_.find(out);
    if (it != float_cache_.end()) {
      if (!it->second.valid) {
        return false;
      }
      r_val = it->second.f;
      return true;
    }
    /* Insert invalid sentinel before recursing to guard against cycles. */
    float_cache_.emplace(out, CachedVal{});

    float val = 0.0f;
    const bool ok = eval_output_float_uncached(out, val, depth) && isfinite_safe(val);
    if (ok) {
      CachedVal cv;
      cv.valid = true;
      cv.f = val;
      float_cache_[out] = cv;
      r_val = val;
    }
    return ok;
  }

  bool eval_output_int(const ShaderOutput *out, int &r_val, const int depth)
  {
    if (out == nullptr || depth > MAX_EVAL_DEPTH) {
      return false;
    }
    auto it = int_cache_.find(out);
    if (it != int_cache_.end()) {
      if (!it->second.valid) {
        return false;
      }
      r_val = it->second.i;
      return true;
    }
    int_cache_.emplace(out, CachedVal{});

    int val = 0;
    const bool ok = eval_output_int_uncached(out, val, depth);
    if (ok) {
      CachedVal cv;
      cv.valid = true;
      cv.i = val;
      int_cache_[out] = cv;
      r_val = val;
    }
    return ok;
  }

  bool eval_output_float3(const ShaderOutput *out, float3 &r_val, const int depth)
  {
    if (out == nullptr || depth > MAX_EVAL_DEPTH) {
      return false;
    }
    auto it = float3_cache_.find(out);
    if (it != float3_cache_.end()) {
      if (!it->second.valid) {
        return false;
      }
      r_val = it->second.v;
      return true;
    }
    float3_cache_.emplace(out, CachedVal{});

    float3 val = zero_float3();
    const bool ok = eval_output_float3_uncached(out, val, depth) && is_finite_float3(val);
    if (ok) {
      CachedVal cv;
      cv.valid = true;
      cv.v = val;
      float3_cache_[out] = cv;
      r_val = val;
    }
    return ok;
  }

  bool eval_output_float_uncached(const ShaderOutput *out, float &r_val, const int depth)
  {
    ShaderNode *node = out->parent;
    if (node == nullptr) {
      return false;
    }

    if (is_a<LightPathNode>(node)) {
      const ustring name = out->name();
      if (name == "Is Shadow Ray") {
        r_val = 1.0f;
        return true;
      }
      if (name == "Is Camera Ray" || name == "Is Diffuse Ray" || name == "Is Glossy Ray" ||
          name == "Is Singular Ray" || name == "Is Reflection Ray" ||
          name == "Is Transmission Ray" || name == "Is Volume Scatter Ray")
      {
        r_val = 0.0f;
        return true;
      }
      /* Ray Length, Ray Depth, Transparent Depth, Diffuse/Glossy/Transmission/Portal Depth:
       * non-constant -> bail out. */
      return false;
    }

    if (is_a<GeometryNode>(node)) {
      if (out->name() == "Backfacing") {
        used_backfacing = true;
        r_val = backfacing_val_;
        return true;
      }
      return false;
    }

    if (is_a<ValueNode>(node)) {
      r_val = static_cast<const ValueNode *>(node)->get_value();
      return true;
    }

    if (node->shader_node_type() == NODE_CONVERT) {
      ConvertNode *cvt = static_cast<ConvertNode *>(node);
      if (cvt->inputs.empty()) {
        return false;
      }
      switch (cvt->convert_type()) {
        case NODE_CONVERT_IF: {
          int iv = 0;
          if (!eval_int(cvt->inputs[0], iv, depth)) {
            return false;
          }
          r_val = float(iv);
          return true;
        }
        case NODE_CONVERT_CF: {
          float3 c = zero_float3();
          if (!eval_float3(cvt->inputs[0], c, depth)) {
            return false;
          }
          return linear_rgb_to_gray_exact(c, r_val);
        }
        case NODE_CONVERT_VF: {
          float3 v = zero_float3();
          if (!eval_float3(cvt->inputs[0], v, depth)) {
            return false;
          }
          r_val = average(v);
          return true;
        }
        default:
          return false;
      }
    }

    if (is_a<RGBToBWNode>(node)) {
      float3 c = zero_float3();
      if (!eval_float3(node->input("Color"), c, depth)) {
        return false;
      }
      return linear_rgb_to_gray_exact(c, r_val);
    }

    if (is_a<MathNode>(node)) {
      const MathNode *m = static_cast<const MathNode *>(node);
      const NodeMathType op = m->get_math_type();
      float v1 = 0.0f;
      float v2 = 0.0f;
      float v3 = 0.0f;
      if (!eval_float(node->input("Value1"), v1, depth)) {
        return false;
      }
      if (math_op_uses_value2(op) && !eval_float(node->input("Value2"), v2, depth)) {
        return false;
      }
      if (math_op_uses_value3(op) && !eval_float(node->input("Value3"), v3, depth)) {
        return false;
      }
      float res = svm_math(op, v1, v2, v3);
      if (m->get_use_clamp()) {
        res = saturatef(res);
      }
      r_val = res;
      return true;
    }

    if (is_a<ClampNode>(node)) {
      const ClampNode *c = static_cast<const ClampNode *>(node);
      float val = 0.0f;
      float mn = 0.0f;
      float mx = 1.0f;
      if (!eval_float(node->input("Value"), val, depth) ||
          !eval_float(node->input("Min"), mn, depth) ||
          !eval_float(node->input("Max"), mx, depth))
      {
        return false;
      }
      if (c->get_clamp_type() == NODE_CLAMP_RANGE && mn > mx) {
        r_val = clamp(val, mx, mn);
      }
      else {
        r_val = clamp(val, mn, mx);
      }
      return true;
    }

    if (is_a<MapRangeNode>(node)) {
      const MapRangeNode *mr = static_cast<const MapRangeNode *>(node);
      float val = 0.0f, from_min = 0.0f, from_max = 1.0f, to_min = 0.0f, to_max = 1.0f,
            steps = 4.0f;
      if (!eval_float(node->input("Value"), val, depth) ||
          !eval_float(node->input("From Min"), from_min, depth) ||
          !eval_float(node->input("From Max"), from_max, depth) ||
          !eval_float(node->input("To Min"), to_min, depth) ||
          !eval_float(node->input("To Max"), to_max, depth))
      {
        return false;
      }
      const NodeMapRangeType rtype = mr->get_range_type();
      if (rtype == NODE_MAP_RANGE_STEPPED && !eval_float(node->input("Steps"), steps, depth)) {
        return false;
      }
      float result = 0.0f;
      if (from_max != from_min) {
        float factor = val;
        switch (rtype) {
          default:
          case NODE_MAP_RANGE_LINEAR:
            factor = (val - from_min) / (from_max - from_min);
            break;
          case NODE_MAP_RANGE_STEPPED:
            factor = (val - from_min) / (from_max - from_min);
            factor = (steps > 0.0f) ? floorf(factor * (steps + 1.0f)) / steps : 0.0f;
            break;
          case NODE_MAP_RANGE_SMOOTHSTEP:
            factor = (from_min > from_max) ? 1.0f - smoothstep(from_max, from_min, factor) :
                                             smoothstep(from_min, from_max, factor);
            break;
          case NODE_MAP_RANGE_SMOOTHERSTEP:
            factor = (from_min > from_max) ? 1.0f - smootherstep_host(from_max, from_min, factor) :
                                             smootherstep_host(from_min, from_max, factor);
            break;
        }
        result = to_min + factor * (to_max - to_min);
      }
      /* In finalized graphs `MapRangeNode::expand` already inserted a trailing `ClampNode`. */
      if (!graph_.finalized && mr->get_clamp()) {
        result = (to_min > to_max) ? clamp(result, to_max, to_min) : clamp(result, to_min, to_max);
      }
      r_val = result;
      return true;
    }

    if (is_a<MixFloatNode>(node)) {
      const MixFloatNode *mf = static_cast<const MixFloatNode *>(node);
      float fac = 0.5f;
      if (!eval_float(node->input("Factor"), fac, depth)) {
        return false;
      }
      if (mf->get_use_clamp()) {
        fac = saturatef(fac);
      }
      if (fac == 0.0f) {
        return eval_float(node->input("A"), r_val, depth);
      }
      if (fac == 1.0f) {
        return eval_float(node->input("B"), r_val, depth);
      }
      float a = 0.0f, b = 0.0f;
      if (!eval_float(node->input("A"), a, depth) || !eval_float(node->input("B"), b, depth)) {
        return false;
      }
      r_val = endvalue_preserving_mix(a, b, fac);
      return true;
    }

    if (is_a<SeparateColorNode>(node)) {
      const SeparateColorNode *sc = static_cast<const SeparateColorNode *>(node);
      float3 col = zero_float3();
      if (!eval_float3(node->input("Color"), col, depth)) {
        return false;
      }
      const float3 sep = svm_separate_color(sc->get_color_type(), col);
      const ustring name = out->name();
      if (name == "Red") {
        r_val = sep.x;
        return true;
      }
      if (name == "Green") {
        r_val = sep.y;
        return true;
      }
      if (name == "Blue") {
        r_val = sep.z;
        return true;
      }
      return false;
    }

    if (is_a<SeparateXYZNode>(node)) {
      float3 vec = zero_float3();
      if (!eval_float3(node->input("Vector"), vec, depth)) {
        return false;
      }
      const ustring name = out->name();
      if (name == "X") {
        r_val = vec.x;
        return true;
      }
      if (name == "Y") {
        r_val = vec.y;
        return true;
      }
      if (name == "Z") {
        r_val = vec.z;
        return true;
      }
      return false;
    }

    if (is_a<GetVectorComponentNode>(node)) {
      float3 vec = zero_float3();
      int idx = 0;
      if (!eval_float3(node->input("Vector"), vec, depth) ||
          !eval_int(node->input("Index"), idx, depth))
      {
        return false;
      }
      r_val = (idx >= 0 && idx <= 2) ? vec[idx] : 0.0f;
      return true;
    }

    if (is_a<VectorMathNode>(node) && out->name() == "Value") {
      const VectorMathNode *vm = static_cast<const VectorMathNode *>(node);
      const NodeVectorMathType op = vm->get_math_type();
      float3 a = zero_float3(), b = zero_float3(), c = zero_float3();
      float scale = 1.0f;
      if (!eval_float3(node->input("Vector1"), a, depth)) {
        return false;
      }
      if (vector_math_uses_vector2(op) && !eval_float3(node->input("Vector2"), b, depth)) {
        return false;
      }
      if (vector_math_uses_vector3(op) && !eval_float3(node->input("Vector3"), c, depth)) {
        return false;
      }
      if (vector_math_uses_scale(op) && !eval_float(node->input("Scale"), scale, depth)) {
        return false;
      }
      float out_f = 0.0f;
      float3 out_v = zero_float3();
      svm_vector_math(&out_f, &out_v, op, a, b, c, scale);
      r_val = out_f;
      return true;
    }

    if (is_a<RGBRampNode>(node) && out->name() == "Alpha") {
      const RGBRampNode *ramp = static_cast<const RGBRampNode *>(node);
      const array<float> &ra = ramp->get_ramp_alpha();
      if (ra.empty() || ra.size() != ramp->get_ramp().size()) {
        return false;
      }
      float fac = 0.0f;
      if (!eval_float(node->input("Fac"), fac, depth)) {
        return false;
      }
      r_val = float_ramp_lookup(ra.data(), fac, ramp->get_interpolate(), false, int(ra.size()));
      return true;
    }

    return false;
  }

  bool eval_output_int_uncached(const ShaderOutput *out, int &r_val, const int depth)
  {
    ShaderNode *node = out->parent;
    if (node == nullptr) {
      return false;
    }

    if (node->shader_node_type() == NODE_CONVERT) {
      ConvertNode *cvt = static_cast<ConvertNode *>(node);
      if (cvt->inputs.empty()) {
        return false;
      }
      switch (cvt->convert_type()) {
        case NODE_CONVERT_FI: {
          float fv = 0.0f;
          if (!eval_float(cvt->inputs[0], fv, depth)) {
            return false;
          }
          r_val = int(fv);
          return true;
        }
        case NODE_CONVERT_CI: {
          float3 c = zero_float3();
          float g = 0.0f;
          if (!eval_float3(cvt->inputs[0], c, depth) || !linear_rgb_to_gray_exact(c, g)) {
            return false;
          }
          r_val = int(g);
          return true;
        }
        case NODE_CONVERT_VI: {
          float3 v = zero_float3();
          if (!eval_float3(cvt->inputs[0], v, depth)) {
            return false;
          }
          r_val = int(average(v));
          return true;
        }
        default:
          return false;
      }
    }

    if (is_a<BooleanMathNode>(node)) {
      const BooleanMathNode *bm = static_cast<const BooleanMathNode *>(node);
      const NodeBooleanMathType op = bm->get_math_type();
      int b1 = 0, b2 = 0;
      if (!eval_int(node->input("Boolean1"), b1, depth)) {
        return false;
      }
      if (op != NODE_BOOLEAN_MATH_NOT && !eval_int(node->input("Boolean2"), b2, depth)) {
        return false;
      }
      r_val = svm_boolean_math(op, b1, b2);
      return true;
    }

    if (is_a<IntegerMathNode>(node)) {
      const IntegerMathNode *im = static_cast<const IntegerMathNode *>(node);
      const NodeIntegerMathType op = im->get_math_type();
      int i1 = 0, i2 = 0, i3 = 0;
      if (!eval_int(node->input("Value1"), i1, depth)) {
        return false;
      }
      if (integer_math_uses_value2(op) && !eval_int(node->input("Value2"), i2, depth)) {
        return false;
      }
      if (integer_math_uses_value3(op) && !eval_int(node->input("Value3"), i3, depth)) {
        return false;
      }
      r_val = svm_integer_math(op, i1, i2, i3);
      return true;
    }

    return false;
  }

  bool eval_output_float3_uncached(const ShaderOutput *out, float3 &r_val, const int depth)
  {
    ShaderNode *node = out->parent;
    if (node == nullptr) {
      return false;
    }

    if (is_a<ColorNode>(node)) {
      r_val = static_cast<const ColorNode *>(node)->get_value();
      return true;
    }

    if (node->shader_node_type() == NODE_CONVERT) {
      ConvertNode *cvt = static_cast<ConvertNode *>(node);
      if (cvt->inputs.empty()) {
        return false;
      }
      switch (cvt->convert_type()) {
        case NODE_CONVERT_FV: {
          float fv = 0.0f;
          if (!eval_float(cvt->inputs[0], fv, depth)) {
            return false;
          }
          r_val = make_float3(fv, fv, fv);
          return true;
        }
        case NODE_CONVERT_IV: {
          int iv = 0;
          if (!eval_int(cvt->inputs[0], iv, depth)) {
            return false;
          }
          const float fv = float(iv);
          r_val = make_float3(fv, fv, fv);
          return true;
        }
        case NODE_CONVERT_NONE:
          return eval_float3(cvt->inputs[0], r_val, depth);
        default:
          return false;
      }
    }

    if (is_a<MixNode>(node)) {
      const MixNode *m = static_cast<const MixNode *>(node);
      float fac_raw = 0.5f;
      if (!eval_float(node->input("Fac"), fac_raw, depth)) {
        return false;
      }
      const float fac = saturatef(fac_raw);
      const NodeMix mtype = m->get_mix_type();
      const bool use_clamp = m->get_use_clamp();
      if (mtype == NODE_MIX_BLEND) {
        if (fac == 0.0f) {
          float3 c1 = zero_float3();
          if (!eval_float3(node->input("Color1"), c1, depth)) {
            return false;
          }
          r_val = use_clamp ? saturate(c1) : c1;
          return true;
        }
        if (fac == 1.0f) {
          float3 c2 = zero_float3();
          if (!eval_float3(node->input("Color2"), c2, depth)) {
            return false;
          }
          r_val = use_clamp ? saturate(c2) : c2;
          return true;
        }
      }
      float3 c1 = zero_float3(), c2 = zero_float3();
      if (!eval_float3(node->input("Color1"), c1, depth) ||
          !eval_float3(node->input("Color2"), c2, depth))
      {
        return false;
      }
      float3 res = svm_mix(mtype, fac, c1, c2);
      if (use_clamp) {
        res = saturate(res);
      }
      r_val = res;
      return true;
    }

    if (is_a<MixColorNode>(node)) {
      const MixColorNode *mc = static_cast<const MixColorNode *>(node);
      float fac = 0.5f;
      if (!eval_float(node->input("Factor"), fac, depth)) {
        return false;
      }
      if (mc->get_use_clamp()) {
        fac = saturatef(fac);
      }
      const NodeMix btype = mc->get_blend_type();
      const bool clamp_res = mc->get_use_clamp_result();
      if (btype == NODE_MIX_BLEND) {
        if (fac == 0.0f) {
          float3 a = zero_float3();
          if (!eval_float3(node->input("A"), a, depth)) {
            return false;
          }
          r_val = clamp_res ? saturate(a) : a;
          return true;
        }
        if (fac == 1.0f) {
          float3 b = zero_float3();
          if (!eval_float3(node->input("B"), b, depth)) {
            return false;
          }
          r_val = clamp_res ? saturate(b) : b;
          return true;
        }
      }
      float3 a = zero_float3(), b = zero_float3();
      if (!eval_float3(node->input("A"), a, depth) || !eval_float3(node->input("B"), b, depth)) {
        return false;
      }
      float3 res = svm_mix(btype, fac, a, b);
      if (clamp_res) {
        res = saturate(res);
      }
      r_val = res;
      return true;
    }

    if (is_a<MixVectorNode>(node)) {
      const MixVectorNode *mv = static_cast<const MixVectorNode *>(node);
      float fac = 0.5f;
      if (!eval_float(node->input("Factor"), fac, depth)) {
        return false;
      }
      if (mv->get_use_clamp()) {
        fac = saturatef(fac);
      }
      if (fac == 0.0f) {
        return eval_float3(node->input("A"), r_val, depth);
      }
      if (fac == 1.0f) {
        return eval_float3(node->input("B"), r_val, depth);
      }
      float3 a = zero_float3(), b = zero_float3();
      if (!eval_float3(node->input("A"), a, depth) || !eval_float3(node->input("B"), b, depth)) {
        return false;
      }
      r_val = endvalue_preserving_mix(a, b, fac);
      return true;
    }

    if (is_a<MixVectorNonUniformNode>(node)) {
      const MixVectorNonUniformNode *mv = static_cast<const MixVectorNonUniformNode *>(node);
      float3 fac = make_float3(0.5f);
      if (!eval_float3(node->input("Factor"), fac, depth)) {
        return false;
      }
      if (mv->get_use_clamp()) {
        fac = saturate(fac);
      }
      float3 a = zero_float3(), b = zero_float3();
      if (!eval_float3(node->input("A"), a, depth) || !eval_float3(node->input("B"), b, depth)) {
        return false;
      }
      r_val = endvalue_preserving_mix(a, b, fac);
      return true;
    }

    if (is_a<InvertNode>(node)) {
      float fac = 1.0f;
      float3 col = zero_float3();
      if (!eval_float(node->input("Fac"), fac, depth) ||
          !eval_float3(node->input("Color"), col, depth))
      {
        return false;
      }
      r_val = interp(col, one_float3() - col, fac);
      return true;
    }

    if (is_a<CombineColorNode>(node)) {
      const CombineColorNode *cc = static_cast<const CombineColorNode *>(node);
      float r = 0.0f, g = 0.0f, b = 0.0f;
      if (!eval_float(node->input("Red"), r, depth) ||
          !eval_float(node->input("Green"), g, depth) ||
          !eval_float(node->input("Blue"), b, depth))
      {
        return false;
      }
      r_val = svm_combine_color(cc->get_color_type(), make_float3(r, g, b));
      return true;
    }

    if (is_a<CombineXYZNode>(node)) {
      float x = 0.0f, y = 0.0f, z = 0.0f;
      if (!eval_float(node->input("X"), x, depth) || !eval_float(node->input("Y"), y, depth) ||
          !eval_float(node->input("Z"), z, depth))
      {
        return false;
      }
      r_val = make_float3(x, y, z);
      return true;
    }

    if (is_a<GammaNode>(node)) {
      float3 col = zero_float3();
      float gamma = 1.0f;
      if (!eval_float3(node->input("Color"), col, depth) ||
          !eval_float(node->input("Gamma"), gamma, depth))
      {
        return false;
      }
      r_val = svm_math_gamma_color(col, gamma);
      return true;
    }

    if (is_a<BrightContrastNode>(node)) {
      float3 col = zero_float3();
      float bright = 0.0f, contrast = 0.0f;
      if (!eval_float3(node->input("Color"), col, depth) ||
          !eval_float(node->input("Bright"), bright, depth) ||
          !eval_float(node->input("Contrast"), contrast, depth))
      {
        return false;
      }
      r_val = svm_brightness_contrast(col, bright, contrast);
      return true;
    }

    if (is_a<HSVNode>(node)) {
      float hue = 0.5f, sat = 1.0f, val = 1.0f, fac = 1.0f;
      float3 in_color = zero_float3();
      if (!eval_float(node->input("Hue"), hue, depth) ||
          !eval_float(node->input("Saturation"), sat, depth) ||
          !eval_float(node->input("Value"), val, depth) ||
          !eval_float(node->input("Fac"), fac, depth) ||
          !eval_float3(node->input("Color"), in_color, depth))
      {
        return false;
      }
      float3 color = rgb_to_hsv(in_color);
      color.x = fractf(color.x + hue + 0.5f);
      color.y = saturatef(color.y * sat);
      color.z *= val;
      color = hsv_to_rgb(color);
      color.x = max(fac * color.x + (1.0f - fac) * in_color.x, 0.0f);
      color.y = max(fac * color.y + (1.0f - fac) * in_color.y, 0.0f);
      color.z = max(fac * color.z + (1.0f - fac) * in_color.z, 0.0f);
      r_val = color;
      return true;
    }

    if (is_a<RGBRampNode>(node) && out->name() == "Color") {
      const RGBRampNode *ramp = static_cast<const RGBRampNode *>(node);
      const array<packed_float3> &rc = ramp->get_ramp();
      if (rc.empty() || rc.size() != ramp->get_ramp_alpha().size()) {
        return false;
      }
      float fac = 0.0f;
      if (!eval_float(node->input("Fac"), fac, depth)) {
        return false;
      }
      r_val = rgb_ramp_lookup(rc.data(), fac, ramp->get_interpolate(), false, int(rc.size()));
      return true;
    }

    if (is_a<VectorMathNode>(node) && out->name() == "Vector") {
      const VectorMathNode *vm = static_cast<const VectorMathNode *>(node);
      const NodeVectorMathType op = vm->get_math_type();
      float3 a = zero_float3(), b = zero_float3(), c = zero_float3();
      float scale = 1.0f;
      if (!eval_float3(node->input("Vector1"), a, depth)) {
        return false;
      }
      if (vector_math_uses_vector2(op) && !eval_float3(node->input("Vector2"), b, depth)) {
        return false;
      }
      if (vector_math_uses_vector3(op) && !eval_float3(node->input("Vector3"), c, depth)) {
        return false;
      }
      if (vector_math_uses_scale(op) && !eval_float(node->input("Scale"), scale, depth)) {
        return false;
      }
      float out_f = 0.0f;
      float3 out_v = zero_float3();
      svm_vector_math(&out_f, &out_v, op, a, b, c, scale);
      r_val = out_v;
      return true;
    }

    return false;
  }
};

BevelGlassShadowResult classify_constant_tint(const float3 t)
{
  BevelGlassShadowResult res;
  if (!is_finite_float3(t)) {
    return res;
  }
  if (is_zero(t)) {
    res.tier = BEVEL_GLASS_SHADOW_TIER_OPAQUE;
    res.tint = zero_float3();
    return res;
  }
  if (t.x == 1.0f && t.y == 1.0f && t.z == 1.0f) {
    res.tier = BEVEL_GLASS_SHADOW_TIER_WHITE;
    res.tint = one_float3();
    return res;
  }
  res.tier = BEVEL_GLASS_SHADOW_TIER_TINT;
  res.tint = t;
  return res;
}

}  // namespace

BevelGlassShadowResult bevel_glass_shadow_analyze_shader(const Shader &shader,
                                                         ShaderManager *shader_manager)
{
  BevelGlassShadowResult none;
  if (!shader.graph || !shader.get_use_transparent_shadow()) {
    return none;
  }

  /* Strict volume rejection: `shade_shadow.h` runs `volume_stack_enter_exit` for volume
   * boundaries, which must never be bypassed. */
  OutputNode *output = shader.graph->output();
  if (output == nullptr || shader.has_volume || shader.has_volume_connected ||
      (output->input("Volume") && output->input("Volume")->link != nullptr))
  {
    return none;
  }

  /* Reject any OSL node in the graph. */
  for (const ShaderNode *node : shader.graph->nodes) {
    if (node->special_type == SHADER_SPECIAL_TYPE_OSL) {
      return none;
    }
  }

  /* Pass 1: evaluate under `IsShadowRay = 1, Backfacing = 0`. */
  const bool defer_arch_glass_to_lt03 = shader.bevel_is_arch_glass;
  ShadowRayPartialEvaluator eval_front(
      *shader.graph, shader_manager, 0.0f, defer_arch_glass_to_lt03);
  float3 t_front = zero_float3();
  if (!eval_front.evaluate_surface(t_front)) {
    return none;
  }

  if (!eval_front.used_backfacing) {
    return classify_constant_tint(t_front);
  }

  /* Pass 2: `Geometry.Backfacing` was read along the shadow path; evaluate `Backfacing = 1`. */
  ShadowRayPartialEvaluator eval_back(
      *shader.graph, shader_manager, 1.0f, defer_arch_glass_to_lt03);
  float3 t_back = zero_float3();
  if (!eval_back.evaluate_surface(t_back)) {
    return none;
  }

  if (t_front == t_back) {
    return classify_constant_tint(t_front);
  }

  /* Tier 3: one side is opaque (0,0,0) and the other side is exact IEEE-754 float3 tint. */
  if (is_zero(t_front) && !is_zero(t_back)) {
    BevelGlassShadowResult res;
    res.tier = BEVEL_GLASS_SHADOW_TIER_BACK_TRANS;
    res.tint = t_back;
    return res;
  }
  if (!is_zero(t_front) && is_zero(t_back)) {
    BevelGlassShadowResult res;
    res.tier = BEVEL_GLASS_SHADOW_TIER_FRONT_TRANS;
    res.tint = t_front;
    return res;
  }

  /* Both sides are distinct non-zero tints: bail to stock for 100% IEEE-754 bit-identity. */
  return none;
}

BevelGlassShadowScan bevel_glass_shadow_scan(const Scene *scene)
{
  BevelGlassShadowScan scan;
  if (scene == nullptr) {
    return scan;
  }

  for (const Shader *shader : scene->shaders) {
    if (shader == nullptr || !shader->reference_count() || !shader->graph) {
      continue;
    }

    /* Scene-wide transparent depth veto across every used shader. */
    for (const ShaderNode *node : shader->graph->nodes) {
      if (is_a<LightPathNode>(node)) {
        const ShaderOutput *td = const_cast<ShaderNode *>(node)->output("Transparent Depth");
        if (td && !td->links.empty()) {
          scan.reads_transparent_depth = true;
        }
      }
    }

    /* BEVEL: BV-LT03 begin */
    if (shader->bevel_forced_transparent) {
      continue;
    }
    /* BEVEL: BV-LT03 end */

    /* Only shaders with `SD_HAS_TRANSPARENT_SHADOW` reach the shadow transparent filter.
     * Check both the compiled flag and finalized graph nodes so scanning also works before
     * `ShaderManager::device_update_pre()` (e.g. host unit tests). */
    bool has_transparent_node = shader->has_surface_transparent;
    if (!has_transparent_node) {
      for (ShaderNode *node : shader->graph->nodes) {
        if (node->has_surface_transparent()) {
          has_transparent_node = true;
          break;
        }
      }
    }
    if (!shader->get_use_transparent_shadow() || !has_transparent_node) {
      continue;
    }

    const BevelGlassShadowResult res = bevel_glass_shadow_analyze_shader(
        *shader, scene->shader_manager.get());
    if (res.eligible()) {
      scan.eligible_shaders++;
    }
    scan.shaders[shader] = res;
  }

  return scan;
}

CCL_NAMESPACE_END
