/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-GLASS-SHADOW -- Architectural Glass Shadow Shortcut unit tests:
 * sentinel packing/unpacking bit-identity, pure kernel filter action (Tiers 0/1/2/3a/3b,
 * bounce limit, zero-throughput termination, Round 2+ multi-round guard), host-side shadow-ray
 * partial evaluator, and scene policy integration. */

#include <cstring>

#include <gtest/gtest.h>

#include "device/device.h"

#include "kernel/device/cpu/compat.h"
#include "kernel/features.h"
#include "kernel/geom/bevel_cutout_lookup.h"
#include "kernel/geom/bevel_glass_shadow.h"
#include "kernel/types.h"

#include "scene/bevel_cutout.h"
#include "scene/bevel_glass_shadow.h"
#include "scene/integrator.h"
#include "scene/mesh.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "util/colorspace.h"
#include "util/stats.h"

CCL_NAMESPACE_BEGIN

/* --- Sentinel Packing / Unpacking & Bit-Identity ----------------------------------------- */

TEST(BevelGlassShadowKernel, SentinelConstantsAndBitExactPacking)
{
  EXPECT_EQ(BEVEL_CUTOUT_GRID_NONE, 0xFFFFFFFFu);
  EXPECT_EQ(BEVEL_GLASS_SHADOW_CONST_OPAQUE, 0xFFFFFFFEu);
  EXPECT_EQ(BEVEL_GLASS_SHADOW_CONST_WHITE, 0xFFFFFFFDu);
  EXPECT_EQ(BEVEL_GLASS_SHADOW_CONST_TINT, 0xFFFFFFFCu);
  EXPECT_EQ(BEVEL_GLASS_SHADOW_BACK_TRANS, 0xFFFFFFFBu);
  EXPECT_EQ(BEVEL_GLASS_SHADOW_FRONT_TRANS, 0xFFFFFFFAu);
  EXPECT_EQ(BEVEL_GLASS_SHADOW_SENTINEL_MIN, 0xFFFFFFFAu);

  EXPECT_FALSE(bevel_glass_shadow_is_sentinel(0u));
  EXPECT_FALSE(bevel_glass_shadow_is_sentinel(12345u));
  EXPECT_FALSE(bevel_glass_shadow_is_sentinel(BEVEL_CUTOUT_GRID_NONE));
  EXPECT_TRUE(bevel_glass_shadow_is_sentinel(BEVEL_GLASS_SHADOW_CONST_OPAQUE));
  EXPECT_TRUE(bevel_glass_shadow_is_sentinel(BEVEL_GLASS_SHADOW_CONST_WHITE));
  EXPECT_TRUE(bevel_glass_shadow_is_sentinel(BEVEL_GLASS_SHADOW_CONST_TINT));
  EXPECT_TRUE(bevel_glass_shadow_is_sentinel(BEVEL_GLASS_SHADOW_BACK_TRANS));
  EXPECT_TRUE(bevel_glass_shadow_is_sentinel(BEVEL_GLASS_SHADOW_FRONT_TRANS));

  EXPECT_FALSE(bevel_glass_shadow_is_backfacing_sentinel(BEVEL_GLASS_SHADOW_CONST_OPAQUE));
  EXPECT_FALSE(bevel_glass_shadow_is_backfacing_sentinel(BEVEL_GLASS_SHADOW_CONST_WHITE));
  EXPECT_FALSE(bevel_glass_shadow_is_backfacing_sentinel(BEVEL_GLASS_SHADOW_CONST_TINT));
  EXPECT_TRUE(bevel_glass_shadow_is_backfacing_sentinel(BEVEL_GLASS_SHADOW_BACK_TRANS));
  EXPECT_TRUE(bevel_glass_shadow_is_backfacing_sentinel(BEVEL_GLASS_SHADOW_FRONT_TRANS));

  /* Exact IEEE-754 float3 bit-identity across Tier 2 and Tier 3 sentinels. */
  const float3 exact_tint = make_float3(0.8371923f, 0.9123456f, 0.9631729f);
  const uint4 packed_tint = bevel_glass_shadow_pack_tint(exact_tint);
  const float3 unpacked_tint = bevel_glass_shadow_unpack_tint(packed_tint);
  EXPECT_EQ(__float_as_uint(unpacked_tint.x), __float_as_uint(exact_tint.x));
  EXPECT_EQ(__float_as_uint(unpacked_tint.y), __float_as_uint(exact_tint.y));
  EXPECT_EQ(__float_as_uint(unpacked_tint.z), __float_as_uint(exact_tint.z));

  const uint4 packed_back = bevel_glass_shadow_pack_back_trans(exact_tint);
  const float3 unpacked_back = bevel_glass_shadow_unpack_tint(packed_back);
  EXPECT_EQ(packed_back.x, BEVEL_GLASS_SHADOW_BACK_TRANS);
  EXPECT_EQ(__float_as_uint(unpacked_back.x), __float_as_uint(exact_tint.x));
  EXPECT_EQ(__float_as_uint(unpacked_back.y), __float_as_uint(exact_tint.y));
  EXPECT_EQ(__float_as_uint(unpacked_back.z), __float_as_uint(exact_tint.z));

  const uint4 packed_front = bevel_glass_shadow_pack_front_trans(exact_tint);
  const float3 unpacked_front = bevel_glass_shadow_unpack_tint(packed_front);
  EXPECT_EQ(packed_front.x, BEVEL_GLASS_SHADOW_FRONT_TRANS);
  EXPECT_EQ(__float_as_uint(unpacked_front.x), __float_as_uint(exact_tint.x));
  EXPECT_EQ(__float_as_uint(unpacked_front.y), __float_as_uint(exact_tint.y));
  EXPECT_EQ(__float_as_uint(unpacked_front.z), __float_as_uint(exact_tint.z));
}

/* --- Pure Kernel Filter Action (Tiers 0/1/2/3a/3b & Multi-Round Guard) ------------------- */

TEST(BevelGlassShadowKernel, FilterActionAllTiers)
{
  /* Non-sentinel entries fall through to stock / D1 cut-out. */
  {
    uint hits = 0;
    float3 tp = one_float3();
    EXPECT_EQ(bevel_glass_shadow_filter_action(
                  make_uint4(BEVEL_CUTOUT_GRID_NONE, 0u, 0u, 0u), true, false, false, &hits, 8, &tp),
              BEVEL_GLASS_SHADOW_ACTION_STOCK);
    EXPECT_EQ(bevel_glass_shadow_filter_action(
                  make_uint4(0u, 0u, 0u, 0u), true, false, false, &hits, 8, &tp),
              BEVEL_GLASS_SHADOW_ACTION_STOCK);
    EXPECT_EQ(hits, 0u);
    EXPECT_EQ(tp, one_float3());
  }

  /* Tier 0: constant opaque blocks immediately on both Round 1 and Round 2+. */
  {
    uint hits = 0;
    float3 tp = one_float3();
    EXPECT_EQ(bevel_glass_shadow_filter_action(
                  bevel_glass_shadow_pack_opaque(), false, false, false, &hits, 8, &tp),
              BEVEL_GLASS_SHADOW_ACTION_BLOCK);
    EXPECT_EQ(bevel_glass_shadow_filter_action(
                  bevel_glass_shadow_pack_opaque(), false, false, true, &hits, 8, &tp),
              BEVEL_GLASS_SHADOW_ACTION_BLOCK);
  }

  /* Tier 1: constant white transparent increments hits, leaves throughput unchanged, respects cap. */
  {
    uint hits = 0;
    float3 tp = one_float3();
    EXPECT_EQ(bevel_glass_shadow_filter_action(
                  bevel_glass_shadow_pack_white(), false, false, false, &hits, 2, &tp),
              BEVEL_GLASS_SHADOW_ACTION_SKIP);
    EXPECT_EQ(hits, 1u);
    EXPECT_EQ(tp, one_float3());
    EXPECT_EQ(bevel_glass_shadow_filter_action(
                  bevel_glass_shadow_pack_white(), false, false, false, &hits, 2, &tp),
              BEVEL_GLASS_SHADOW_ACTION_SKIP);
    EXPECT_EQ(hits, 2u);
    /* Exceeding max_transparent_hits blocks identically to stock. */
    EXPECT_EQ(bevel_glass_shadow_filter_action(
                  bevel_glass_shadow_pack_white(), false, false, false, &hits, 2, &tp),
              BEVEL_GLASS_SHADOW_ACTION_BLOCK);
    EXPECT_EQ(hits, 3u);
  }

  /* Tier 2: constant tint multiplies throughput bit-exactly and blocks if throughput reaches 0. */
  {
    uint hits = 0;
    float3 tp = one_float3();
    const float3 tint = make_float3(0.8f, 0.9f, 0.95f);
    EXPECT_EQ(bevel_glass_shadow_filter_action(
                  bevel_glass_shadow_pack_tint(tint), false, false, false, &hits, 8, &tp),
              BEVEL_GLASS_SHADOW_ACTION_SKIP);
    EXPECT_EQ(hits, 1u);
    EXPECT_EQ(__float_as_uint(tp.x), __float_as_uint(tint.x));
    EXPECT_EQ(__float_as_uint(tp.y), __float_as_uint(tint.y));
    EXPECT_EQ(__float_as_uint(tp.z), __float_as_uint(tint.z));

    /* Orthogonal channel tints (red * green = 0) terminate early as BLOCK. */
    tp = make_float3(1.0f, 0.0f, 0.0f);
    EXPECT_EQ(bevel_glass_shadow_filter_action(
                  bevel_glass_shadow_pack_tint(make_float3(0.0f, 1.0f, 0.0f)),
                  false,
                  false,
                  false,
                  &hits,
                  8,
                  &tp),
              BEVEL_GLASS_SHADOW_ACTION_BLOCK);
  }

  /* Tier 3a (BACK_TRANS) and Tier 3b (FRONT_TRANS). */
  {
    const float3 tint = make_float3(0.5f, 0.75f, 1.0f);
    const uint4 back_sh = bevel_glass_shadow_pack_back_trans(tint);
    const uint4 front_sh = bevel_glass_shadow_pack_front_trans(tint);

    /* Motion / invalid backfacing bails safely to STOCK. */
    uint hits = 0;
    float3 tp = one_float3();
    EXPECT_EQ(bevel_glass_shadow_filter_action(back_sh, false, true, false, &hits, 8, &tp),
              BEVEL_GLASS_SHADOW_ACTION_STOCK);
    EXPECT_EQ(bevel_glass_shadow_filter_action(front_sh, false, false, false, &hits, 8, &tp),
              BEVEL_GLASS_SHADOW_ACTION_STOCK);

    /* BACK_TRANS: frontfacing -> BLOCK, backfacing -> SKIP + tint. */
    EXPECT_EQ(bevel_glass_shadow_filter_action(back_sh, true, false, false, &hits, 8, &tp),
              BEVEL_GLASS_SHADOW_ACTION_BLOCK);
    EXPECT_EQ(hits, 0u);
    EXPECT_EQ(bevel_glass_shadow_filter_action(back_sh, true, true, false, &hits, 8, &tp),
              BEVEL_GLASS_SHADOW_ACTION_SKIP);
    EXPECT_EQ(hits, 1u);
    EXPECT_EQ(tp, tint);

    /* FRONT_TRANS: backfacing -> BLOCK, frontfacing -> SKIP + tint. */
    hits = 0;
    tp = one_float3();
    EXPECT_EQ(bevel_glass_shadow_filter_action(front_sh, true, true, false, &hits, 8, &tp),
              BEVEL_GLASS_SHADOW_ACTION_BLOCK);
    EXPECT_EQ(hits, 0u);
    EXPECT_EQ(bevel_glass_shadow_filter_action(front_sh, true, false, false, &hits, 8, &tp),
              BEVEL_GLASS_SHADOW_ACTION_SKIP);
    EXPECT_EQ(hits, 1u);
    EXPECT_EQ(tp, tint);
  }
}

TEST(BevelGlassShadowKernel, MultiRoundAccumDoneGuardPreventsDoubleCountingAndTinting)
{
  const float3 tint = make_float3(0.5f, 0.5f, 0.5f);
  uint hits = 4;
  float3 tp = make_float3(0.25f, 0.25f, 0.25f);

  /* Round 2+ (`accum_done = true`): skip transparent hits without changing hits or throughput,
   * even when `hits == max_transparent_hits` (already checked in Round 1). */
  EXPECT_EQ(bevel_glass_shadow_filter_action(
                bevel_glass_shadow_pack_white(), false, false, true, &hits, 4, &tp),
            BEVEL_GLASS_SHADOW_ACTION_SKIP);
  EXPECT_EQ(hits, 4u);
  EXPECT_EQ(tp, make_float3(0.25f, 0.25f, 0.25f));

  EXPECT_EQ(bevel_glass_shadow_filter_action(
                bevel_glass_shadow_pack_tint(tint), false, false, true, &hits, 4, &tp),
            BEVEL_GLASS_SHADOW_ACTION_SKIP);
  EXPECT_EQ(hits, 4u);
  EXPECT_EQ(tp, make_float3(0.25f, 0.25f, 0.25f));

  EXPECT_EQ(bevel_glass_shadow_filter_action(
                bevel_glass_shadow_pack_back_trans(tint), true, true, true, &hits, 4, &tp),
            BEVEL_GLASS_SHADOW_ACTION_SKIP);
  EXPECT_EQ(hits, 4u);
  EXPECT_EQ(tp, make_float3(0.25f, 0.25f, 0.25f));

  /* Opaque side of Tier 3 still blocks on Round 2+. */
  EXPECT_EQ(bevel_glass_shadow_filter_action(
                bevel_glass_shadow_pack_back_trans(tint), true, false, true, &hits, 4, &tp),
            BEVEL_GLASS_SHADOW_ACTION_BLOCK);
}

/* --- Host-Side Shadow-Ray Partial Evaluator Tests ---------------------------------------- */

namespace {

class BevelGlassShadowTest : public testing::Test {
 protected:
  Stats stats;
  Profiler profiler;
  DeviceInfo device_info;
  unique_ptr<Device> device_cpu;
  SceneParams scene_params;
  unique_ptr<Scene> scene;
  int next_id = 100;

  void SetUp() override
  {
    ColorSpaceManager::init_fallback_config();
    device_cpu = Device::create(device_info, stats, profiler, true);
    scene = make_unique<Scene>(scene_params, device_cpu.get());
  }

  void TearDown() override
  {
    scene.reset();
    device_cpu.reset();
  }

  Shader *finish(unique_ptr<ShaderGraph> &&g,
                 const bool transparent_shadow = true,
                 const bool finalize = true)
  {
    Shader *shader = scene->create_node<Shader>();
    shader->set_use_transparent_shadow(transparent_shadow);
    shader->set_graph(std::move(g));
    if (finalize) {
      shader->graph->finalize(scene.get());
    }
    shader->id = next_id++;
    return shader;
  }

  BevelGlassShadowResult analyze(unique_ptr<ShaderGraph> &&g,
                                 const bool transparent_shadow = true,
                                 const bool finalize = true)
  {
    Shader *sh = finish(std::move(g), transparent_shadow, finalize);
    return bevel_glass_shadow_analyze_shader(*sh, scene->shader_manager.get());
  }
};

}  // namespace

TEST_F(BevelGlassShadowTest, Tier0OpaqueClosuresAndShadowRayBranch)
{
  /* Plain Glass BSDF -> Tier 0 opaque. */
  {
    auto g = make_unique<ShaderGraph>();
    GlassBsdfNode *glass = g->create_node<GlassBsdfNode>();
    g->connect(glass->output("BSDF"), g->output()->input("Surface"));
    const BevelGlassShadowResult res = analyze(std::move(g));
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_OPAQUE);
  }

  /* MixShader(LightPath.IsShadowRay, Transparent, Diffuse): has_surface_transparent is true,
   * yet on shadow rays IsShadowRay == 1 selects Diffuse -> Tier 0 opaque! */
  {
    auto g = make_unique<ShaderGraph>();
    LightPathNode *lp = g->create_node<LightPathNode>();
    TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
    DiffuseBsdfNode *diff = g->create_node<DiffuseBsdfNode>();
    MixClosureNode *mix = g->create_node<MixClosureNode>();
    g->connect(lp->output("Is Shadow Ray"), mix->input("Fac"));
    g->connect(trans->output("BSDF"), mix->input("Closure1"));
    g->connect(diff->output("BSDF"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Surface"));
    const BevelGlassShadowResult res = analyze(std::move(g));
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_OPAQUE);
    EXPECT_EQ(bevel_glass_shadow_pack(res).x, BEVEL_GLASS_SHADOW_CONST_OPAQUE);
  }

  /* Principled BSDF with Alpha = 1.0 and Thin Wall = 0 -> Tier 0 opaque. */
  {
    auto g = make_unique<ShaderGraph>();
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_alpha(1.0f);
    p->set_transmission_weight(1.0f);
    p->set_thin_wall(0);
    g->connect(p->output("BSDF"), g->output()->input("Surface"));
    const BevelGlassShadowResult res = analyze(std::move(g));
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_OPAQUE);
  }
}

TEST_F(BevelGlassShadowTest, Tier1WhiteTransparent)
{
  /* Direct Transparent(1,1,1) -> Tier 1 white. */
  {
    auto g = make_unique<ShaderGraph>();
    TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
    trans->set_color(one_float3());
    g->connect(trans->output("BSDF"), g->output()->input("Surface"));
    const BevelGlassShadowResult res = analyze(std::move(g));
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_WHITE);
    EXPECT_EQ(bevel_glass_shadow_pack(res).x, BEVEL_GLASS_SHADOW_CONST_WHITE);
  }

  /* Principled BSDF with Alpha = 0.0 -> Tier 1 white. */
  {
    auto g = make_unique<ShaderGraph>();
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_alpha(0.0f);
    g->connect(p->output("BSDF"), g->output()->input("Surface"));
    const BevelGlassShadowResult res = analyze(std::move(g));
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_WHITE);
  }
}

TEST_F(BevelGlassShadowTest, Tier2TintedPrincipledAndFoldedNodes)
{
  /* Principled BSDF with Alpha = 0.3 -> constant tint (0.7, 0.7, 0.7). */
  {
    auto g = make_unique<ShaderGraph>();
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_alpha(0.3f);
    g->connect(p->output("BSDF"), g->output()->input("Surface"));
    const BevelGlassShadowResult res = analyze(std::move(g));
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_TINT);
    EXPECT_FLOAT_EQ(res.tint.x, 0.7f);
    EXPECT_FLOAT_EQ(res.tint.y, 0.7f);
    EXPECT_FLOAT_EQ(res.tint.z, 0.7f);
  }

  /* AddShader of two tinted transparents -> exact sum. */
  {
    auto g = make_unique<ShaderGraph>();
    TransparentBsdfNode *t1 = g->create_node<TransparentBsdfNode>();
    t1->set_color(make_float3(0.2f, 0.3f, 0.4f));
    TransparentBsdfNode *t2 = g->create_node<TransparentBsdfNode>();
    t2->set_color(make_float3(0.5f, 0.2f, 0.1f));
    AddClosureNode *add = g->create_node<AddClosureNode>();
    g->connect(t1->output("BSDF"), add->input("Closure1"));
    g->connect(t2->output("BSDF"), add->input("Closure2"));
    g->connect(add->output("Closure"), g->output()->input("Surface"));
    const BevelGlassShadowResult res = analyze(std::move(g));
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_TINT);
    EXPECT_FLOAT_EQ(res.tint.x, 0.7f);
    EXPECT_FLOAT_EQ(res.tint.y, 0.5f);
    EXPECT_FLOAT_EQ(res.tint.z, 0.5f);
  }

  /* Folded color math: Invert(Fac=1.0, Color=(0.2, 0.1, 0.05)) -> (0.8, 0.9, 0.95). */
  {
    auto g = make_unique<ShaderGraph>();
    ColorNode *c = g->create_node<ColorNode>();
    c->set_value(make_float3(0.2f, 0.1f, 0.05f));
    InvertNode *inv = g->create_node<InvertNode>();
    inv->set_fac(1.0f);
    g->connect(c->output("Color"), inv->input("Color"));
    TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
    g->connect(inv->output("Color"), trans->input("Color"));
    g->connect(trans->output("BSDF"), g->output()->input("Surface"));
    const BevelGlassShadowResult res = analyze(std::move(g));
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_TINT);
    EXPECT_FLOAT_EQ(res.tint.x, 0.8f);
    EXPECT_FLOAT_EQ(res.tint.y, 0.9f);
    EXPECT_FLOAT_EQ(res.tint.z, 0.95f);
  }
}

TEST_F(BevelGlassShadowTest, NestedArchvizGlassWindowsV2Pattern)
{
  /* Simulate a common architectural glass shader: complex spatially-varying camera branch (Fresnel +
   * Noise + ImageTexture + Glass + Glossy) mixed via `Math(MAXIMUM, IsShadowRay, IsDiffuseRay)`
   * into a tinted Transparent BSDF whose color is computed through MixColor(IsShadowRay, Noise,
   * constant glass tint). On shadow rays the entire non-constant branch short-circuits cleanly! */
  auto g = make_unique<ShaderGraph>();

  NoiseTextureNode *noise = g->create_node<NoiseTextureNode>();
  FresnelNode *fresnel = g->create_node<FresnelNode>();
  GlassBsdfNode *glass = g->create_node<GlassBsdfNode>();
  GlossyBsdfNode *glossy = g->create_node<GlossyBsdfNode>();
  g->connect(noise->output("Color"), glass->input("Color"));

  MixClosureNode *cam_mix = g->create_node<MixClosureNode>();
  g->connect(fresnel->output("Fac"), cam_mix->input("Fac"));
  g->connect(glass->output("BSDF"), cam_mix->input("Closure1"));
  g->connect(glossy->output("BSDF"), cam_mix->input("Closure2"));

  LightPathNode *lp = g->create_node<LightPathNode>();
  MathNode *max_lp = g->create_node<MathNode>();
  max_lp->set_math_type(NODE_MATH_MAXIMUM);
  g->connect(lp->output("Is Shadow Ray"), max_lp->input("Value1"));
  g->connect(lp->output("Is Diffuse Ray"), max_lp->input("Value2"));

  const float3 window_tint = make_float3(0.87f, 0.93f, 0.91f);
  MixColorNode *tint_mix = g->create_node<MixColorNode>();
  tint_mix->set_blend_type(NODE_MIX_BLEND);
  tint_mix->set_b(window_tint);
  g->connect(lp->output("Is Shadow Ray"), tint_mix->input("Factor"));
  g->connect(noise->output("Color"), tint_mix->input("A"));

  TransparentBsdfNode *shadow_trans = g->create_node<TransparentBsdfNode>();
  g->connect(tint_mix->output("Result"), shadow_trans->input("Color"));

  MixClosureNode *root_mix = g->create_node<MixClosureNode>();
  g->connect(max_lp->output("Value"), root_mix->input("Fac"));
  g->connect(cam_mix->output("Closure"), root_mix->input("Closure1"));
  g->connect(shadow_trans->output("BSDF"), root_mix->input("Closure2"));
  g->connect(root_mix->output("Closure"), g->output()->input("Surface"));

  const BevelGlassShadowResult res = analyze(std::move(g));
  EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_TINT);
  EXPECT_EQ(__float_as_uint(res.tint.x), __float_as_uint(window_tint.x));
  EXPECT_EQ(__float_as_uint(res.tint.y), __float_as_uint(window_tint.y));
  EXPECT_EQ(__float_as_uint(res.tint.z), __float_as_uint(window_tint.z));
}

TEST_F(BevelGlassShadowTest, Tier3BackfacingPortals)
{
  /* Tier 3a (`classroom` `dayLight_portal` pattern):
   * MixShader(Geometry.Backfacing, Diffuse, Transparent(1,1,1)) -> front opaque, back white. */
  {
    auto g = make_unique<ShaderGraph>();
    GeometryNode *geom = g->create_node<GeometryNode>();
    DiffuseBsdfNode *diff = g->create_node<DiffuseBsdfNode>();
    TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
    trans->set_color(one_float3());
    MixClosureNode *mix = g->create_node<MixClosureNode>();
    g->connect(geom->output("Backfacing"), mix->input("Fac"));
    g->connect(diff->output("BSDF"), mix->input("Closure1"));
    g->connect(trans->output("BSDF"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Surface"));

    const BevelGlassShadowResult res = analyze(std::move(g));
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_BACK_TRANS);
    EXPECT_EQ(res.tint, one_float3());
    EXPECT_EQ(bevel_glass_shadow_pack(res).x, BEVEL_GLASS_SHADOW_BACK_TRANS);
  }

  /* Tier 3b: MixShader(Geometry.Backfacing, Transparent(tint), Glass) -> front tint, back opaque. */
  {
    auto g = make_unique<ShaderGraph>();
    GeometryNode *geom = g->create_node<GeometryNode>();
    const float3 tint = make_float3(0.8f, 0.9f, 1.0f);
    TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
    trans->set_color(tint);
    GlassBsdfNode *glass = g->create_node<GlassBsdfNode>();
    MixClosureNode *mix = g->create_node<MixClosureNode>();
    g->connect(geom->output("Backfacing"), mix->input("Fac"));
    g->connect(trans->output("BSDF"), mix->input("Closure1"));
    g->connect(glass->output("BSDF"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Surface"));

    const BevelGlassShadowResult res = analyze(std::move(g));
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_FRONT_TRANS);
    EXPECT_EQ(res.tint, tint);
    EXPECT_EQ(bevel_glass_shadow_pack(res).x, BEVEL_GLASS_SHADOW_FRONT_TRANS);
  }

  /* Tier 3 via PrincipledBSDF(Alpha = Geometry.Backfacing):
   * Front (Backfacing=0 -> Alpha=0 -> white trans), Back (Backfacing=1 -> Alpha=1 -> opaque). */
  {
    auto g = make_unique<ShaderGraph>();
    GeometryNode *geom = g->create_node<GeometryNode>();
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    g->connect(geom->output("Backfacing"), p->input("Alpha"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));

    const BevelGlassShadowResult res = analyze(std::move(g));
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_FRONT_TRANS);
    EXPECT_EQ(res.tint, one_float3());
  }

  /* Both sides distinct non-zero tints -> rejected to preserve exact IEEE-754 float3 identity. */
  {
    auto g = make_unique<ShaderGraph>();
    GeometryNode *geom = g->create_node<GeometryNode>();
    TransparentBsdfNode *t1 = g->create_node<TransparentBsdfNode>();
    t1->set_color(make_float3(0.2f, 0.2f, 0.2f));
    TransparentBsdfNode *t2 = g->create_node<TransparentBsdfNode>();
    t2->set_color(make_float3(0.8f, 0.8f, 0.8f));
    MixClosureNode *mix = g->create_node<MixClosureNode>();
    g->connect(geom->output("Backfacing"), mix->input("Fac"));
    g->connect(t1->output("BSDF"), mix->input("Closure1"));
    g->connect(t2->output("BSDF"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Surface"));

    const BevelGlassShadowResult res = analyze(std::move(g));
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_NONE);
  }
}

TEST_F(BevelGlassShadowTest, StrictRejections)
{
  /* Transparent Shadows off -> rejected. */
  {
    auto g = make_unique<ShaderGraph>();
    TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
    g->connect(trans->output("BSDF"), g->output()->input("Surface"));
    EXPECT_EQ(analyze(std::move(g), /*transparent_shadow=*/false).tier,
              BEVEL_GLASS_SHADOW_TIER_NONE);
  }

  /* Linked Volume output -> rejected so volume_stack_enter_exit is never bypassed. */
  {
    auto g = make_unique<ShaderGraph>();
    TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
    AbsorptionVolumeNode *vol = g->create_node<AbsorptionVolumeNode>();
    g->connect(trans->output("BSDF"), g->output()->input("Surface"));
    g->connect(vol->output("Volume"), g->output()->input("Volume"));
    EXPECT_EQ(analyze(std::move(g)).tier, BEVEL_GLASS_SHADOW_TIER_NONE);
  }

  /* LightPath.Transparent Depth -> rejected. */
  {
    auto g = make_unique<ShaderGraph>();
    LightPathNode *lp = g->create_node<LightPathNode>();
    TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
    DiffuseBsdfNode *diff = g->create_node<DiffuseBsdfNode>();
    MixClosureNode *mix = g->create_node<MixClosureNode>();
    g->connect(lp->output("Transparent Depth"), mix->input("Fac"));
    g->connect(trans->output("BSDF"), mix->input("Closure1"));
    g->connect(diff->output("BSDF"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Surface"));
    EXPECT_EQ(analyze(std::move(g)).tier, BEVEL_GLASS_SHADOW_TIER_NONE);
  }

  /* LightPath.Ray Length -> rejected. */
  {
    auto g = make_unique<ShaderGraph>();
    LightPathNode *lp = g->create_node<LightPathNode>();
    TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
    DiffuseBsdfNode *diff = g->create_node<DiffuseBsdfNode>();
    MixClosureNode *mix = g->create_node<MixClosureNode>();
    g->connect(lp->output("Ray Length"), mix->input("Fac"));
    g->connect(trans->output("BSDF"), mix->input("Closure1"));
    g->connect(diff->output("BSDF"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Surface"));
    EXPECT_EQ(analyze(std::move(g)).tier, BEVEL_GLASS_SHADOW_TIER_NONE);
  }

  /* Textured Alpha on PrincipledBSDF -> rejected (handled by D1 cut-out or stock). */
  {
    auto g = make_unique<ShaderGraph>();
    ImageTextureNode *img = g->create_node<ImageTextureNode>();
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    g->connect(img->output("Alpha"), p->input("Alpha"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));
    EXPECT_EQ(analyze(std::move(g)).tier, BEVEL_GLASS_SHADOW_TIER_NONE);
  }

  /* PrincipledBSDF with Thin Wall = 1 and Transmission Weight > 0 -> rejected (view-dependent). */
  {
    auto g = make_unique<ShaderGraph>();
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_thin_wall(1);
    p->set_transmission_weight(1.0f);
    p->set_alpha(1.0f);
    g->connect(p->output("BSDF"), g->output()->input("Surface"));
    EXPECT_EQ(analyze(std::move(g)).tier, BEVEL_GLASS_SHADOW_TIER_NONE);
  }

  /* RayPortalBsdfNode -> rejected. */
  {
    auto g = make_unique<ShaderGraph>();
    RayPortalBsdfNode *portal = g->create_node<RayPortalBsdfNode>();
    g->connect(portal->output("BSDF"), g->output()->input("Surface"));
    EXPECT_EQ(analyze(std::move(g)).tier, BEVEL_GLASS_SHADOW_TIER_NONE);
  }
}

TEST_F(BevelGlassShadowTest, SceneScanAndPolicyFeatureFlag)
{
  /* Create one eligible glass shader and tag it used. */
  auto g = make_unique<ShaderGraph>();
  LightPathNode *lp = g->create_node<LightPathNode>();
  GlassBsdfNode *glass = g->create_node<GlassBsdfNode>();
  TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
  trans->set_color(make_float3(0.9f, 0.95f, 0.95f));
  MixClosureNode *mix = g->create_node<MixClosureNode>();
  g->connect(lp->output("Is Shadow Ray"), mix->input("Fac"));
  g->connect(glass->output("BSDF"), mix->input("Closure1"));
  g->connect(trans->output("BSDF"), mix->input("Closure2"));
  g->connect(mix->output("Closure"), g->output()->input("Surface"));
  Shader *glass_sh = finish(std::move(g));
  glass_sh->tag_used(scene.get());
  Mesh *glass_mesh = scene->create_node<Mesh>();
  array<Node *> glass_used;
  glass_used.push_back_slow(glass_sh);
  glass_mesh->set_used_shaders(glass_used);

  const BevelGlassShadowScan scan = bevel_glass_shadow_scan(scene.get());
  EXPECT_EQ(scan.eligible_shaders, 1u);
  EXPECT_FALSE(scan.reads_transparent_depth);

  /* Stock mode -> feature bit must stay 0. */
  scene->integrator->set_bevel_enabled(false);
  scene->integrator->set_bevel_cutout_switch(false);
  scene->integrator->set_bevel_glass_shadow(true);
  EXPECT_EQ(scene->bevel_cutout->update_policy(scene.get(), 0) & KERNEL_FEATURE_BEVEL_GLASS_SHADOW,
            0ULL);

  /* Bevel mode + glass_shadow on (even with cutout switch off) -> sets GLASS_SHADOW bit only! */
  scene->integrator->set_bevel_enabled(true);
  const uint64_t feats = scene->bevel_cutout->update_policy(scene.get(), 0);
  EXPECT_NE(feats & KERNEL_FEATURE_BEVEL_GLASS_SHADOW, 0ULL);
  EXPECT_EQ(feats & KERNEL_FEATURE_BEVEL_CUTOUT, 0ULL);
  EXPECT_TRUE(scene->bevel_cutout->glass_shadow_active());
  EXPECT_FALSE(scene->bevel_cutout->kernel_feature_active());

  /* Adding a used shader that reads LightPath.Transparent Depth vetoes glass-shadow scene-wide. */
  auto g_td = make_unique<ShaderGraph>();
  LightPathNode *lp2 = g_td->create_node<LightPathNode>();
  TransparentBsdfNode *t2 = g_td->create_node<TransparentBsdfNode>();
  DiffuseBsdfNode *d2 = g_td->create_node<DiffuseBsdfNode>();
  MixClosureNode *m2 = g_td->create_node<MixClosureNode>();
  g_td->connect(lp2->output("Transparent Depth"), m2->input("Fac"));
  g_td->connect(t2->output("BSDF"), m2->input("Closure1"));
  g_td->connect(d2->output("BSDF"), m2->input("Closure2"));
  g_td->connect(m2->output("Closure"), g_td->output()->input("Surface"));
  Shader *td_sh = finish(std::move(g_td));
  td_sh->tag_used(scene.get());
  Mesh *td_mesh = scene->create_node<Mesh>();
  array<Node *> td_used;
  td_used.push_back_slow(td_sh);
  td_mesh->set_used_shaders(td_used);

  EXPECT_EQ(scene->bevel_cutout->update_policy(scene.get(), 0) & KERNEL_FEATURE_BEVEL_GLASS_SHADOW,
            0ULL);
}

TEST_F(BevelGlassShadowTest, ArchGlassThreeWayArbitrationWithLT03)
{
  /* 1. `Mix(Glass, Transparent, IsShadowRay)` with `bevel_is_arch_glass == true`:
   *    Glass is dead under `IsShadowRay == 1` -> MUST still use BV-GLASS-SHADOW. */
  {
    auto g = make_unique<ShaderGraph>();
    LightPathNode *lp = g->create_node<LightPathNode>();
    GlassBsdfNode *glass = g->create_node<GlassBsdfNode>();
    TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
    trans->set_color(make_float3(0.9f, 0.95f, 1.0f));
    MixClosureNode *mix = g->create_node<MixClosureNode>();
    g->connect(lp->output("Is Shadow Ray"), mix->input("Fac"));
    g->connect(glass->output("BSDF"), mix->input("Closure1"));
    g->connect(trans->output("BSDF"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Surface"));
    Shader *sh = finish(std::move(g));
    sh->bevel_is_arch_glass = true;
    const BevelGlassShadowResult res = bevel_glass_shadow_analyze_shader(
        *sh, scene->shader_manager.get());
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_TINT);
  }

  /* 2. `Mix(Glass, Transparent, 0.2)` with `bevel_is_arch_glass == true`:
   *    Glass has non-zero shadow-ray weight (0.8) -> MUST defer to BV-LT03 (`TIER_NONE`). */
  {
    auto g = make_unique<ShaderGraph>();
    GlassBsdfNode *glass = g->create_node<GlassBsdfNode>();
    TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
    MixClosureNode *mix = g->create_node<MixClosureNode>();
    mix->set_fac(0.2f);
    g->connect(glass->output("BSDF"), mix->input("Closure1"));
    g->connect(trans->output("BSDF"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Surface"));
    Shader *sh = finish(std::move(g));
    sh->bevel_is_arch_glass = true;
    const BevelGlassShadowResult res = bevel_glass_shadow_analyze_shader(
        *sh, scene->shader_manager.get());
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_NONE);
  }

  /* 3. `Principled(Transmission=1.0, Alpha=0.5)` with `bevel_is_arch_glass == true`:
   *    Transmitting Principled is active on shadow rays -> MUST defer to BV-LT03 (`TIER_NONE`). */
  {
    auto g = make_unique<ShaderGraph>();
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_transmission_weight(1.0f);
    p->set_alpha(0.5f);
    g->connect(p->output("BSDF"), g->output()->input("Surface"));
    Shader *sh = finish(std::move(g));
    sh->bevel_is_arch_glass = true;
    const BevelGlassShadowResult res = bevel_glass_shadow_analyze_shader(
        *sh, scene->shader_manager.get());
    EXPECT_EQ(res.tier, BEVEL_GLASS_SHADOW_TIER_NONE);
  }
}

CCL_NAMESPACE_END
