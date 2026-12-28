/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-1 -- Fast Cut-Out Shadows policy, shader/object/UV eligibility, and grid cache. */

#include <cstring>
#include <set>
#include <string>

#include <gtest/gtest.h>

#include "device/bevel_cutout_cache.h"
#include "device/device.h"

#include "scene/bevel_cutout.h"
#include "scene/bevel_cutout_eligibility.h"
#include "scene/hair.h"
#include "scene/image.h"
#include "scene/integrator.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "util/colorspace.h"
#include "util/profiling.h"
#include "util/stats.h"

/* BEVEL: BV-OPTIX-SHADOW-FILTER-FUSE begin */
#include "kernel/globals.h"
#include "kernel/integrator/state.h"
#include "kernel/geom/bevel_cutout_state.h"
/* BEVEL: BV-OPTIX-SHADOW-FILTER-FUSE end */

CCL_NAMESPACE_BEGIN

namespace {

BevelCutoutInputs all_clear()
{
  BevelCutoutInputs in;
  in.bevel_mode = true;
  in.switch_on = true;
  in.baking = false;
  in.all_devices_supported = true;
  in.osl_shading = false;
  in.light_path_transparent_depth = false;
  in.spatial_splits_bvh = false;
  in.eligible_triangles = 100;
  in.has_byte_cap = true;
  in.byte_cap = BEVEL_CUTOUT_MAX_BYTES;
  in.estimated_bytes = 4096;
  return in;
}

}  // namespace

/* --- Policy ------------------------------------------------------------------------------- */

TEST(BevelCutoutPolicy, AllClearOn)
{
  EXPECT_EQ(bevel_cutout_reason(all_clear()), BEVEL_CUTOUT_ON);
}

TEST(BevelCutoutPolicy, StockOffWinsOverAllVetoes)
{
  BevelCutoutInputs in = all_clear();
  in.bevel_mode = false;
  EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_OFF_STOCK);
  in.switch_on = false;
  in.baking = true;
  in.all_devices_supported = false;
  in.osl_shading = true;
  in.spatial_splits_bvh = true;
  in.light_path_transparent_depth = true;
  in.eligible_triangles = 0;
  EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_OFF_STOCK);
}

TEST(BevelCutoutPolicy, IndividualVetoes)
{
  {
    BevelCutoutInputs in = all_clear();
    in.switch_on = false;
    EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_OFF_SWITCH);
  }
  {
    BevelCutoutInputs in = all_clear();
    in.baking = true;
    EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_OFF_BAKE);
  }
  {
    BevelCutoutInputs in = all_clear();
    in.all_devices_supported = false;
    EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_OFF_DEVICE);
  }
  {
    BevelCutoutInputs in = all_clear();
    in.osl_shading = true;
    EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_OFF_OSL);
  }
  {
    BevelCutoutInputs in = all_clear();
    in.spatial_splits_bvh = true;
    EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_OFF_SPATIAL_SPLITS);
    EXPECT_STREQ(bevel_cutout_reason_text(BEVEL_CUTOUT_OFF_SPATIAL_SPLITS),
                 "spatial splits (CPU / CUDA)");
  }
  {
    BevelCutoutInputs in = all_clear();
    in.light_path_transparent_depth = true;
    EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_OFF_TRANSPARENT_DEPTH_NODE);
  }
  {
    BevelCutoutInputs in = all_clear();
    in.eligible_triangles = 0;
    EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_OFF_NO_CUTOUTS);
    in.eligible_triangles = 1;
    EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_ON);
  }
  {
    BevelCutoutInputs in = all_clear();
    in.has_byte_cap = true;
    in.byte_cap = 1024;
    in.estimated_bytes = 1025;
    EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_OFF_VRAM);
    in.estimated_bytes = 1024;
    EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_ON);
    /* Zero budget with an explicit cap active means OFF_VRAM (even at estimated_bytes == 0). */
    in.byte_cap = 0;
    in.estimated_bytes = 0;
    EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_OFF_VRAM);
    in.estimated_bytes = 999999;
    EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_OFF_VRAM);
    /* Uncapped (`has_byte_cap == false`) never trips OFF_VRAM. */
    in.has_byte_cap = false;
    EXPECT_EQ(bevel_cutout_reason(in), BEVEL_CUTOUT_ON);
  }
}

TEST(BevelCutoutPolicy, DeviceSupportAndLeafFlattening)
{
  EXPECT_TRUE(bevel_cutout_device_supported(DEVICE_CPU));
  EXPECT_TRUE(bevel_cutout_device_supported(DEVICE_CUDA));
  EXPECT_TRUE(bevel_cutout_device_supported(DEVICE_OPTIX));
  EXPECT_FALSE(bevel_cutout_device_supported(DEVICE_HIP));
  EXPECT_FALSE(bevel_cutout_device_supported(DEVICE_HIPRT));
  EXPECT_FALSE(bevel_cutout_device_supported(DEVICE_METAL));
  EXPECT_FALSE(bevel_cutout_device_supported(DEVICE_ONEAPI));
  EXPECT_FALSE(bevel_cutout_device_supported(DEVICE_NONE));
  EXPECT_FALSE(bevel_cutout_device_supported(DEVICE_MULTI));
  EXPECT_FALSE(bevel_cutout_device_supported(DEVICE_DUMMY));

  DeviceInfo a;
  a.type = DEVICE_OPTIX;
  DeviceInfo b;
  b.type = DEVICE_CPU;
  DeviceInfo multi;
  multi.type = DEVICE_MULTI;
  multi.multi_devices = {a, b};
  const vector<DeviceInfo> leaves = bevel_cutout_leaf_devices(multi);
  ASSERT_EQ(leaves.size(), 2u);
  EXPECT_EQ(leaves[0].type, DEVICE_OPTIX);
  EXPECT_EQ(leaves[1].type, DEVICE_CPU);
  EXPECT_EQ(bevel_cutout_leaf_devices(a).size(), 1u);
}

TEST(BevelCutoutPolicy, ResolveBlockShiftAndStatusTexts)
{
  EXPECT_EQ(bevel_cutout_resolve_block_shift(0), BEVEL_CUTOUT_DEFAULT_BLOCK_SHIFT);
  EXPECT_EQ(bevel_cutout_resolve_block_shift(-2), BEVEL_CUTOUT_DEFAULT_BLOCK_SHIFT);
  EXPECT_EQ(bevel_cutout_resolve_block_shift(1), 1);
  EXPECT_EQ(bevel_cutout_resolve_block_shift(2), 2);
  EXPECT_EQ(bevel_cutout_resolve_block_shift(3), 3);
  EXPECT_EQ(bevel_cutout_resolve_block_shift(7), BEVEL_CUTOUT_MAX_BLOCK_SHIFT);

  std::set<std::string> texts;
  for (int r = 0; r < BEVEL_CUTOUT_REASON_NUM; r++) {
    const char *t = bevel_cutout_reason_text(BevelCutoutReason(r));
    ASSERT_NE(t, nullptr);
    EXPECT_GT(strlen(t), 1u);
    texts.insert(t);
  }
  EXPECT_EQ(texts.size(), size_t(BEVEL_CUTOUT_REASON_NUM));

  BevelCutoutStatus st;
  st.reason = BEVEL_CUTOUT_ON;
  st.block_size = 4;
  EXPECT_EQ(bevel_cutout_status_text(st), "on (B4)");
  st.debug_mode = BEVEL_CUTOUT_MODE_PROBE_OPAQUE;
  EXPECT_EQ(bevel_cutout_status_text(st), "on (B4), debug probe (image changed)");
  st.debug_mode = BEVEL_CUTOUT_MODE_PROBE_INVERT;
  EXPECT_EQ(bevel_cutout_status_text(st), "on (B4), debug probe inverted (image changed)");
  st.debug_mode = BEVEL_CUTOUT_MODE_NORMAL;
  st.stats.valid = true;
  st.stats.skipped_grids = 1;
  EXPECT_EQ(bevel_cutout_status_text(st), "on (B4), partial: VRAM");
  st.reason = BEVEL_CUTOUT_OFF_STOCK;
  EXPECT_EQ(bevel_cutout_status_text(st), "off (Stock Cycles mode)");
}

/* --- Eligibility & Scene Policy (including Viewport / Preview) ---------------------------- */

namespace {

class BevelCutoutEligibility : public testing::Test {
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

  struct Cut {
    ShaderGraph *graph = nullptr;
    ImageTextureNode *image = nullptr;
    MixClosureNode *mix = nullptr;
    TransparentBsdfNode *transparent = nullptr;
    DiffuseBsdfNode *diffuse = nullptr;
    PrincipledBsdfNode *principled = nullptr;
  };

  ImageTextureNode *add_image(ShaderGraph *g)
  {
    ImageTextureNode *img = g->create_node<ImageTextureNode>();
    img->handle = scene->image_manager->add_image("bevel_cutout_leaf.png", img->image_params());
    return img;
  }

  unique_ptr<ShaderGraph> mix_cutout(Cut &c, const bool transparent_second = false)
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    c.graph = g.get();
    c.image = add_image(g.get());
    c.mix = g->create_node<MixClosureNode>();
    c.transparent = g->create_node<TransparentBsdfNode>();
    c.diffuse = g->create_node<DiffuseBsdfNode>();
    g->connect(c.image->output("Alpha"), c.mix->input("Fac"));
    g->connect(c.image->output("Color"), c.diffuse->input("Color"));
    g->connect(c.transparent->output("BSDF"),
               c.mix->input(transparent_second ? "Closure2" : "Closure1"));
    g->connect(c.diffuse->output("BSDF"),
               c.mix->input(transparent_second ? "Closure1" : "Closure2"));
    g->connect(c.mix->output("Closure"), g->output()->input("Surface"));
    return g;
  }

  unique_ptr<ShaderGraph> principled_cutout(Cut &c)
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    c.graph = g.get();
    c.image = add_image(g.get());
    c.principled = g->create_node<PrincipledBsdfNode>();
    g->connect(c.image->output("Alpha"), c.principled->input("Alpha"));
    g->connect(c.image->output("Color"), c.principled->input("Base Color"));
    g->connect(c.principled->output("BSDF"), g->output()->input("Surface"));
    return g;
  }

  Shader *finish(unique_ptr<ShaderGraph> &&g,
                 const bool transparent_shadow = true,
                 const DisplacementMethod displacement = DISPLACE_BUMP)
  {
    Shader *shader = scene->create_node<Shader>();
    shader->set_use_transparent_shadow(transparent_shadow);
    shader->set_displacement_method(displacement);
    shader->set_graph(std::move(g));
    shader->graph->finalize(scene.get());
    shader->id = next_id++;
    return shader;
  }

  BevelCutoutShaderAlpha analyse(unique_ptr<ShaderGraph> &&g,
                                 const bool transparent_shadow = true,
                                 const DisplacementMethod displacement = DISPLACE_BUMP)
  {
    return bevel_cutout_shader_alpha(*finish(std::move(g), transparent_shadow, displacement));
  }

  Mesh *cards_mesh(const int num_tris,
                   const array<Node *> &shaders,
                   const int slot_every,
                   const bool with_uv = true,
                   const AttributeElement uv_elem = ATTR_ELEMENT_CORNER,
                   const ustring uv_name = ustring())
  {
    Mesh *mesh = scene->create_node<Mesh>();
    array<Node *> used = shaders;
    mesh->set_used_shaders(used);
    mesh->resize_mesh(3 * num_tris, num_tris);
    int *tris = mesh->get_triangles().data();
    int *shader = mesh->get_shader().data();
    for (int t = 0; t < num_tris; t++) {
      tris[3 * t + 0] = 3 * t;
      tris[3 * t + 1] = 3 * t + 1;
      tris[3 * t + 2] = 3 * t + 2;
      shader[t] = slot_every > 0 ? (t % slot_every) : 0;
    }
    if (with_uv) {
      if (uv_name.empty()) {
        if (uv_elem == ATTR_ELEMENT_CORNER) {
          mesh->attributes.add(ATTR_STD_UV);
        }
        else {
          Attribute *a = mesh->attributes.add(ustring("UVMap"), TypeFloat2, uv_elem);
          a->std = ATTR_STD_UV;
        }
      }
      else {
        mesh->attributes.add(uv_name, TypeFloat2, uv_elem);
      }
    }
    return mesh;
  }

  Object *add_object(Geometry *geom, const uint visibility = PATH_RAY_VISIBILITY_ALL)
  {
    Object *ob = scene->create_node<Object>();
    ob->set_geometry(geom);
    ob->set_visibility(visibility);
    return ob;
  }
};

}  // namespace

TEST_F(BevelCutoutEligibility, ViewportPreviewAndLowBouncesAllowed)
{
  /* D1 allows both final renders and interactive rendered viewport (`preview = true`,
   * `background = false`) and has no transparent-bounce floor veto. */
  SceneParams preview_params;
  preview_params.background = false;
  scene.reset();
  scene = make_unique<Scene>(preview_params, device_cpu.get());

  Cut c;
  Shader *leaf = finish(mix_cutout(c));
  leaf->reference();
  array<Node *> used;
  used.push_back_slow(leaf);
  Mesh *mesh = cards_mesh(6, used, 0);
  add_object(mesh);

  scene->integrator->set_bevel_enabled(true);
  scene->integrator->set_bevel_cutout_switch(true);
  scene->integrator->set_transparent_max_bounce(4);

  const uint64_t feats = scene->bevel_cutout->update_policy(scene.get(), 0);
  EXPECT_EQ(feats, KERNEL_FEATURE_BEVEL_CUTOUT);
  EXPECT_EQ(scene->bevel_cutout->reason, BEVEL_CUTOUT_ON);
  EXPECT_TRUE(scene->bevel_cutout->kernel_feature_active());
  const BevelCutoutStatus st = scene->bevel_cutout->status();
  EXPECT_TRUE(st.has_status);
  EXPECT_TRUE(st.active);
  EXPECT_TRUE(st.preview);
  EXPECT_EQ(st.stats.eligible_triangles, 6u);
  EXPECT_EQ(st.stats.eligible_objects, 1u);
  EXPECT_EQ(st.stats.eligible_shaders, 1u);

  /* OSL custom camera without OSL shading still disables the Bevel variant cleanly. */
  const uint64_t osl_cam_feats = scene->bevel_cutout->update_policy(scene.get(),
                                                                    KERNEL_FEATURE_OSL_CAMERA);
  EXPECT_EQ(osl_cam_feats, 0u);
  EXPECT_EQ(scene->bevel_cutout->reason, BEVEL_CUTOUT_OFF_OSL);
  EXPECT_FALSE(scene->bevel_cutout->status().active);

  /* Zero session byte cap disables cutout with OFF_VRAM instead of bypassing the check. */
  scene->bevel_cutout->has_session_cap = true;
  scene->bevel_cutout->session_byte_cap = 0;
  const uint64_t zero_cap_feats = scene->bevel_cutout->update_policy(scene.get(), 0);
  EXPECT_EQ(zero_cap_feats, 0u);
  EXPECT_EQ(scene->bevel_cutout->reason, BEVEL_CUTOUT_OFF_VRAM);
  EXPECT_FALSE(scene->bevel_cutout->status().active);

  /* Zero uploaded grids deactivates status cleanly with the reported reason. */
  scene->bevel_cutout->has_session_cap = false;
  ASSERT_EQ(scene->bevel_cutout->update_policy(scene.get(), 0), KERNEL_FEATURE_BEVEL_CUTOUT);
  BevelCutoutD1Stats empty_stats;
  empty_stats.valid = true;
  scene->bevel_cutout->set_device_stats(empty_stats, BEVEL_CUTOUT_OFF_NO_CUTOUTS);
  EXPECT_FALSE(scene->bevel_cutout->status().active);
  EXPECT_EQ(scene->bevel_cutout->status().reason, BEVEL_CUTOUT_OFF_NO_CUTOUTS);
  EXPECT_EQ(scene->bevel_cutout->status().text,
            "off (no image cut-outs with Transparent Shadows)");
}

TEST_F(BevelCutoutEligibility, MixAndPrincipledAccepted)
{
  {
    Cut c;
    auto g = mix_cutout(c);
    const int id = c.image->handle.kernel_id();
    c.image->set_interpolation(INTERPOLATION_CLOSEST);
    c.image->set_extension(EXTENSION_CLIP);
    const BevelCutoutShaderAlpha a = analyse(std::move(g));
    EXPECT_EQ(a.reject, BEVEL_CUTOUT_SHADER_OK);
    EXPECT_FALSE(a.invert);
    EXPECT_EQ(a.image_texture_id, id);
    EXPECT_EQ(a.interpolation, int(INTERPOLATION_CLOSEST));
    EXPECT_EQ(a.extension, int(EXTENSION_CLIP));
    EXPECT_TRUE(a.uv_map.empty());
  }
  {
    Cut c;
    const BevelCutoutShaderAlpha a = analyse(mix_cutout(c, true));
    EXPECT_EQ(a.reject, BEVEL_CUTOUT_SHADER_OK);
    EXPECT_TRUE(a.invert);
  }
  {
    Cut c;
    const BevelCutoutShaderAlpha a = analyse(principled_cutout(c));
    EXPECT_EQ(a.reject, BEVEL_CUTOUT_SHADER_OK);
    EXPECT_FALSE(a.invert);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    UVMapNode *uv = g->create_node<UVMapNode>();
    uv->set_attribute(ustring("LeafUV"));
    g->connect(uv->output("UV"), c.image->input("Vector"));
    const BevelCutoutShaderAlpha a = analyse(std::move(g));
    EXPECT_EQ(a.reject, BEVEL_CUTOUT_SHADER_OK);
    EXPECT_EQ(a.uv_map, ustring("LeafUV"));
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    TextureCoordinateNode *tc = g->create_node<TextureCoordinateNode>();
    g->connect(tc->output("UV"), c.image->input("Vector"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_SHADER_OK);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    ConvertNode *proxy = g->create_node<ConvertNode>(SocketType::FLOAT, SocketType::FLOAT, true);
    g->disconnect(c.mix->input("Fac"));
    g->connect(c.image->output("Alpha"), proxy->inputs[0]);
    g->connect(proxy->outputs[0], c.mix->input("Fac"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_SHADER_OK);
  }
  {
    /* Unpacked external filename without a handle yet is accepted for later device resolution. */
    Cut c;
    auto g = mix_cutout(c);
    c.image->handle.clear();
    c.image->set_filename(ustring("//textures/leaf.png"));
    const BevelCutoutShaderAlpha a = analyse(std::move(g));
    EXPECT_EQ(a.reject, BEVEL_CUTOUT_SHADER_OK);
    EXPECT_EQ(a.image_texture_id, -1);
  }
}

TEST_F(BevelCutoutEligibility, ShaderRejectReasons)
{
  {
    Cut c;
    auto g = mix_cutout(c);
    c.transparent->set_color(make_float3(0.9f, 0.9f, 0.9f));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_TINTED_TRANSPARENT);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    UVMapNode *uv = g->create_node<UVMapNode>();
    MappingNode *map = g->create_node<MappingNode>();
    map->set_location(make_float3(0.01f, 0.0f, 0.0f));
    g->connect(uv->output("UV"), map->input("Vector"));
    g->connect(map->output("Vector"), c.image->input("Vector"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_UV_PATH);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    NoiseTextureNode *noise = g->create_node<NoiseTextureNode>();
    g->disconnect(c.mix->input("Fac"));
    g->connect(noise->output("Fac"), c.mix->input("Fac"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_ALPHA_NOT_IMAGE);
  }
  {
    Cut c;
    auto g = principled_cutout(c);
    NoiseTextureNode *noise = g->create_node<NoiseTextureNode>();
    g->disconnect(c.principled->input("Alpha"));
    g->connect(noise->output("Color"), c.principled->input("Alpha"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_ALPHA_NOT_IMAGE);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    c.image->set_projection(NODE_IMAGE_PROJ_BOX);
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_PROJECTION);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    c.image->handle.clear();
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_IMAGE_KIND);
  }
  {
    Cut c;
    EXPECT_EQ(analyse(mix_cutout(c), false).reject, BEVEL_CUTOUT_REJ_NO_TRANSPARENT_SHADOW);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    TransparentBsdfNode *t2 = g->create_node<TransparentBsdfNode>();
    AddClosureNode *add = g->create_node<AddClosureNode>();
    g->disconnect(c.mix->input("Closure2"));
    g->connect(c.diffuse->output("BSDF"), add->input("Closure1"));
    g->connect(t2->output("BSDF"), add->input("Closure2"));
    g->connect(add->output("Closure"), c.mix->input("Closure2"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY);
  }
  {
    Cut c;
    auto g = principled_cutout(c);
    c.principled->set_thin_wall(1);
    c.principled->set_transmission_weight(1.0f);
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    HoldoutNode *h = g->create_node<HoldoutNode>();
    AddClosureNode *add = g->create_node<AddClosureNode>();
    g->disconnect(c.mix->input("Closure2"));
    g->connect(c.diffuse->output("BSDF"), add->input("Closure1"));
    g->connect(h->output("Holdout"), add->input("Closure2"));
    g->connect(add->output("Closure"), c.mix->input("Closure2"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    EmissionNode *emit = g->create_node<EmissionNode>();
    emit->set_strength(0.2f);
    emit->set_color(one_float3());
    AddClosureNode *add = g->create_node<AddClosureNode>();
    g->disconnect(c.mix->input("Closure2"));
    g->connect(c.diffuse->output("BSDF"), add->input("Closure1"));
    g->connect(emit->output("Emission"), add->input("Closure2"));
    g->connect(add->output("Closure"), c.mix->input("Closure2"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_EMISSION);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    PrincipledVolumeNode *v = g->create_node<PrincipledVolumeNode>();
    g->connect(v->output("Volume"), g->output()->input("Volume"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_VOLUME);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    DisplacementNode *disp = g->create_node<DisplacementNode>();
    g->connect(c.image->output("Alpha"), disp->input("Height"));
    g->connect(disp->output("Displacement"), g->output()->input("Displacement"));
    EXPECT_EQ(analyse(std::move(g), true, DISPLACE_TRUE).reject, BEVEL_CUTOUT_REJ_DISPLACEMENT);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    OutputAOVNode *aov = g->create_node<OutputAOVNode>();
    aov->set_name(ustring("leaf"));
    g->connect(c.image->output("Color"), aov->input("Color"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_AOV);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    LightPathNode *lp = g->create_node<LightPathNode>();
    MixColorNode *mixc = g->create_node<MixColorNode>();
    g->connect(lp->output("Is Camera Ray"), mixc->input("Factor"));
    g->connect(c.image->output("Color"), mixc->input("B"));
    g->disconnect(c.diffuse->input("Color"));
    g->connect(mixc->output("Result"), c.diffuse->input("Color"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_LIGHT_PATH);
  }
}

TEST_F(BevelCutoutEligibility, IdentityMappingPassThroughAndNonIdentityReject)
{
  /* Identity Mapping (POINT, TEXTURE, VECTOR) passes through both finalized and unfinalized. */
  for (const NodeMappingType mtype :
       {NODE_MAPPING_TYPE_POINT, NODE_MAPPING_TYPE_TEXTURE, NODE_MAPPING_TYPE_VECTOR})
  {
    Cut c;
    auto g = mix_cutout(c);
    UVMapNode *uv = g->create_node<UVMapNode>();
    uv->set_attribute(ustring("FoliageUV"));
    MappingNode *map = g->create_node<MappingNode>();
    map->set_mapping_type(mtype);
    g->connect(uv->output("UV"), map->input("Vector"));
    g->connect(map->output("Vector"), c.image->input("Vector"));

    /* Unfinalized graph directly exercises `uv_from_socket`'s MappingNode recursion. */
    Shader *unfin = scene->create_node<Shader>();
    unfin->set_use_transparent_shadow(true);
    unfin->set_displacement_method(DISPLACE_BUMP);
    unfin->set_graph(std::move(g));
    unfin->id = next_id++;
    const BevelCutoutShaderAlpha a_unfin = bevel_cutout_shader_alpha(*unfin);
    EXPECT_EQ(a_unfin.reject, BEVEL_CUTOUT_SHADER_OK);
    EXPECT_EQ(a_unfin.uv_map, ustring("FoliageUV"));

    /* Finalized graph is also accepted. */
    unfin->graph->finalize(scene.get());
    const BevelCutoutShaderAlpha a_fin = bevel_cutout_shader_alpha(*unfin);
    EXPECT_EQ(a_fin.reject, BEVEL_CUTOUT_SHADER_OK);
    EXPECT_EQ(a_fin.uv_map, ustring("FoliageUV"));
  }

  /* Identity Mapping from TextureCoordinate.UV accepted. */
  {
    Cut c;
    auto g = principled_cutout(c);
    TextureCoordinateNode *tc = g->create_node<TextureCoordinateNode>();
    MappingNode *map = g->create_node<MappingNode>();
    g->connect(tc->output("UV"), map->input("Vector"));
    g->connect(map->output("Vector"), c.image->input("Vector"));
    const BevelCutoutShaderAlpha a = analyse(std::move(g));
    EXPECT_EQ(a.reject, BEVEL_CUTOUT_SHADER_OK);
    EXPECT_TRUE(a.uv_map.empty());
  }

  /* Non-identity rotation, scale, NORMAL type, linked input, and unlinked Vector rejected. */
  {
    Cut c;
    auto g = mix_cutout(c);
    UVMapNode *uv = g->create_node<UVMapNode>();
    MappingNode *map = g->create_node<MappingNode>();
    map->set_rotation(make_float3(0.0f, 0.0f, 0.1f));
    g->connect(uv->output("UV"), map->input("Vector"));
    g->connect(map->output("Vector"), c.image->input("Vector"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_UV_PATH);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    UVMapNode *uv = g->create_node<UVMapNode>();
    MappingNode *map = g->create_node<MappingNode>();
    map->set_scale(make_float3(2.0f, 2.0f, 1.0f));
    g->connect(uv->output("UV"), map->input("Vector"));
    g->connect(map->output("Vector"), c.image->input("Vector"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_UV_PATH);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    UVMapNode *uv = g->create_node<UVMapNode>();
    MappingNode *map = g->create_node<MappingNode>();
    map->set_mapping_type(NODE_MAPPING_TYPE_NORMAL);
    g->connect(uv->output("UV"), map->input("Vector"));
    g->connect(map->output("Vector"), c.image->input("Vector"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_UV_PATH);
  }
  {
    Cut c;
    auto g = mix_cutout(c);
    UVMapNode *uv = g->create_node<UVMapNode>();
    MappingNode *map = g->create_node<MappingNode>();
    TextureCoordinateNode *tc = g->create_node<TextureCoordinateNode>();
    g->connect(uv->output("UV"), map->input("Vector"));
    g->connect(tc->output("Object"), map->input("Location"));
    g->connect(map->output("Vector"), c.image->input("Vector"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_UV_PATH);
  }
  {
    /* Unlinked Mapping.Vector evaluates to constant (0, 0, 0), not default UV -> rejected. */
    Cut c;
    auto g = mix_cutout(c);
    MappingNode *map = g->create_node<MappingNode>();
    g->connect(map->output("Vector"), c.image->input("Vector"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_UV_PATH);
  }
}

TEST_F(BevelCutoutEligibility, AddClosureWithNonTransparentSibling)
{
  /* AddClosure(Principled(Alpha), Translucent) in both slot orders -> accepted. */
  for (const bool reverse : {false, true}) {
    Cut c;
    auto g = principled_cutout(c);
    g->disconnect(g->output()->input("Surface"));
    TranslucentBsdfNode *translucent = g->create_node<TranslucentBsdfNode>();
    AddClosureNode *add = g->create_node<AddClosureNode>();
    g->connect(c.principled->output("BSDF"), add->input(reverse ? "Closure2" : "Closure1"));
    g->connect(translucent->output("BSDF"), add->input(reverse ? "Closure1" : "Closure2"));
    g->connect(add->output("Closure"), g->output()->input("Surface"));
    const BevelCutoutShaderAlpha a = analyse(std::move(g));
    EXPECT_EQ(a.reject, BEVEL_CUTOUT_SHADER_OK);
    EXPECT_FALSE(a.invert);
    EXPECT_FALSE(a.use_color_luma);
  }

  /* AddClosure(MixCutout, Translucent) -> accepted (normal and inverted). */
  for (const bool inv : {false, true}) {
    Cut c;
    auto g = mix_cutout(c, inv);
    g->disconnect(g->output()->input("Surface"));
    TranslucentBsdfNode *translucent = g->create_node<TranslucentBsdfNode>();
    AddClosureNode *add = g->create_node<AddClosureNode>();
    g->connect(c.mix->output("Closure"), add->input("Closure1"));
    g->connect(translucent->output("BSDF"), add->input("Closure2"));
    g->connect(add->output("Closure"), g->output()->input("Surface"));
    const BevelCutoutShaderAlpha a = analyse(std::move(g));
    EXPECT_EQ(a.reject, BEVEL_CUTOUT_SHADER_OK);
    EXPECT_EQ(a.invert, inv);
  }

  /* AddClosure(Principled(Alpha), TransparentBsdf) -> rejected (both orders). */
  for (const bool reverse : {false, true}) {
    Cut c;
    auto g = principled_cutout(c);
    g->disconnect(g->output()->input("Surface"));
    TransparentBsdfNode *trans = g->create_node<TransparentBsdfNode>();
    AddClosureNode *add = g->create_node<AddClosureNode>();
    g->connect(c.principled->output("BSDF"), add->input(reverse ? "Closure2" : "Closure1"));
    g->connect(trans->output("BSDF"), add->input(reverse ? "Closure1" : "Closure2"));
    g->connect(add->output("Closure"), g->output()->input("Surface"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY);
  }

  /* AddClosure(Principled(Alpha), MixClosure(Diffuse, Glossy)) -> rejected. */
  {
    Cut c;
    auto g = principled_cutout(c);
    g->disconnect(g->output()->input("Surface"));
    DiffuseBsdfNode *d = g->create_node<DiffuseBsdfNode>();
    GlossyBsdfNode *gl = g->create_node<GlossyBsdfNode>();
    MixClosureNode *mix2 = g->create_node<MixClosureNode>();
    g->connect(d->output("BSDF"), mix2->input("Closure1"));
    g->connect(gl->output("BSDF"), mix2->input("Closure2"));
    AddClosureNode *add = g->create_node<AddClosureNode>();
    g->connect(c.principled->output("BSDF"), add->input("Closure1"));
    g->connect(mix2->output("Closure"), add->input("Closure2"));
    g->connect(add->output("Closure"), g->output()->input("Surface"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY);
  }

  /* AddClosure(Principled(Alpha), Holdout) -> rejected. */
  {
    Cut c;
    auto g = principled_cutout(c);
    g->disconnect(g->output()->input("Surface"));
    HoldoutNode *h = g->create_node<HoldoutNode>();
    AddClosureNode *add = g->create_node<AddClosureNode>();
    g->connect(c.principled->output("BSDF"), add->input("Closure1"));
    g->connect(h->output("Holdout"), add->input("Closure2"));
    g->connect(add->output("Closure"), g->output()->input("Surface"));
    EXPECT_EQ(analyse(std::move(g)).reject, BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY);
  }
}

TEST_F(BevelCutoutEligibility, ColorLumaOpacityAccepted)
{
  /* ImageTexture.Color -> Principled.Alpha (auto-inserts ConvertNode NODE_CONVERT_CF). */
  {
    Cut c;
    auto g = principled_cutout(c);
    g->disconnect(c.principled->input("Alpha"));
    g->connect(c.image->output("Color"), c.principled->input("Alpha"));
    const BevelCutoutShaderAlpha a = analyse(std::move(g));
    EXPECT_EQ(a.reject, BEVEL_CUTOUT_SHADER_OK);
    EXPECT_TRUE(a.use_color_luma);
    EXPECT_FALSE(a.invert);
  }
  /* ImageTexture.Color -> MixShader.Fac (normal and inverted). */
  for (const bool inv : {false, true}) {
    Cut c;
    auto g = mix_cutout(c, inv);
    g->disconnect(c.mix->input("Fac"));
    g->connect(c.image->output("Color"), c.mix->input("Fac"));
    const BevelCutoutShaderAlpha a = analyse(std::move(g));
    EXPECT_EQ(a.reject, BEVEL_CUTOUT_SHADER_OK);
    EXPECT_TRUE(a.use_color_luma);
    EXPECT_EQ(a.invert, inv);
  }
  /* ImageTexture.Color -> RGBToBW -> Principled.Alpha. */
  {
    Cut c;
    auto g = principled_cutout(c);
    g->disconnect(c.principled->input("Alpha"));
    RGBToBWNode *bw = g->create_node<RGBToBWNode>();
    g->connect(c.image->output("Color"), bw->input("Color"));
    g->connect(bw->output("Val"), c.principled->input("Alpha"));
    const BevelCutoutShaderAlpha a = analyse(std::move(g));
    EXPECT_EQ(a.reject, BEVEL_CUTOUT_SHADER_OK);
    EXPECT_TRUE(a.use_color_luma);
  }
}

TEST_F(BevelCutoutEligibility, ObjectRejectAndUvElements)
{
  Cut c;
  Shader *leaf = finish(mix_cutout(c));
  leaf->reference();
  array<Node *> used;
  used.push_back_slow(leaf);

  /* Non-mesh (Hair and nullptr geometry). */
  Hair *hair = scene->create_node<Hair>();
  Object *hair_ob = add_object(hair);
  EXPECT_EQ(bevel_cutout_object_reject(*hair_ob), BEVEL_CUTOUT_OBJ_NOT_MESH);

  Object *null_ob = scene->create_node<Object>();
  EXPECT_EQ(bevel_cutout_object_reject(*null_ob), BEVEL_CUTOUT_OBJ_NOT_MESH);

  /* Subdiv mesh rejected. */
  Mesh *subdiv = cards_mesh(4, used, 0);
  subdiv->set_subdivision_type(Mesh::SUBDIVISION_CATMULL_CLARK);
  Object *subdiv_ob = add_object(subdiv);
  EXPECT_EQ(bevel_cutout_object_reject(*subdiv_ob), BEVEL_CUTOUT_OBJ_SUBDIV);

  /* Deformation motion blur rejected. */
  Mesh *deform = cards_mesh(4, used, 0);
  deform->set_use_motion_blur(true);
  deform->set_motion_steps(3);
  Attribute *attr_P = deform->attributes.find(ATTR_STD_POSITION);
  if (attr_P == nullptr) {
    attr_P = deform->attributes.add(ATTR_STD_POSITION);
  }
  attr_P->add_motion(deform);
  Object *deform_ob = add_object(deform);
  EXPECT_EQ(bevel_cutout_object_reject(*deform_ob), BEVEL_CUTOUT_OBJ_DEFORM_MOTION);

  /* UV attribute resolution for CORNER, VERTEX, FACE, and missing/wrong-type attributes. */
  for (const AttributeElement elem : {ATTR_ELEMENT_CORNER, ATTR_ELEMENT_VERTEX, ATTR_ELEMENT_FACE})
  {
    Mesh *m = cards_mesh(2, used, 0, true, elem);
    const Attribute *a = bevel_cutout_find_uv_attribute(*m, ustring());
    ASSERT_NE(a, nullptr);
    EXPECT_EQ(a->element, elem);
  }
  Mesh *no_uv = cards_mesh(2, used, 0, false);
  EXPECT_EQ(bevel_cutout_find_uv_attribute(*no_uv, ustring()), nullptr);
  no_uv->attributes.add(ustring("BadType"), TypeFloat, ATTR_ELEMENT_CORNER);
  EXPECT_EQ(bevel_cutout_find_uv_attribute(*no_uv, ustring("BadType")), nullptr);
}

TEST_F(BevelCutoutEligibility, SceneScanMultiMaterialInstancesAndTransparentDepth)
{
  Cut c1;
  Shader *good = finish(mix_cutout(c1));
  good->reference();
  Cut c2;
  auto g2 = mix_cutout(c2);
  c2.transparent->set_color(make_float3(0.5f, 0.5f, 0.5f));
  Shader *bad = finish(std::move(g2));
  bad->reference();

  array<Node *> used;
  used.push_back_slow(good);
  used.push_back_slow(bad);
  Mesh *mesh = cards_mesh(10, used, 2);
  /* Two instances of the same mesh -> 5 eligible triangles each, 10 total. */
  add_object(mesh);
  add_object(mesh);

  /* Mesh with no UV map contributes 0 triangles. */
  Mesh *no_uv = cards_mesh(6, used, 0, false);
  add_object(no_uv);

  const BevelCutoutScan scan = bevel_cutout_scan(scene.get());
  EXPECT_EQ(scan.eligible_shaders, 1u);
  EXPECT_EQ(scan.objects.size(), 2u);
  EXPECT_EQ(scan.eligible_triangles, 10u);
  EXPECT_FALSE(scan.reads_transparent_depth);

  /* Add a referenced shader reading Light Path Transparent Depth -> scene veto flagged. */
  unique_ptr<ShaderGraph> td_g = make_unique<ShaderGraph>();
  LightPathNode *lp = td_g->create_node<LightPathNode>();
  DiffuseBsdfNode *d = td_g->create_node<DiffuseBsdfNode>();
  td_g->connect(lp->output("Transparent Depth"), d->input("Roughness"));
  td_g->connect(d->output("BSDF"), td_g->output()->input("Surface"));
  Shader *td_sh = finish(std::move(td_g));
  td_sh->reference();
  EXPECT_TRUE(bevel_cutout_scan(scene.get()).reads_transparent_depth);
}

/* --- BevelCutoutCache --------------------------------------------------------------------- */

namespace {

BevelCutoutGridKey make_key(const uint64_t gen, const int shift = 2)
{
  BevelCutoutGridKey k;
  k.image_load_generation = gen;
  k.width = 64;
  k.height = 64;
  k.interpolation = BEVEL_CUTOUT_INTERP_LINEAR;
  k.extension = BEVEL_CUTOUT_EXT_REPEAT;
  k.invert = false;
  k.alpha_one = false;
  k.block_shift = shift;
  k.verify = false;
  k.device_fingerprint = 42u;
  return k;
}

std::shared_ptr<BevelCutoutGridData> make_grid_data(const size_t word_count)
{
  auto g = std::make_shared<BevelCutoutGridData>();
  g->width = 64;
  g->height = 64;
  g->bw = 16;
  g->bh = 16;
  g->block_shift = 2;
  g->words.assign(word_count, 0u);
  return g;
}

}  // namespace

TEST(BevelCutoutCache, HitMissEvictAndClear)
{
  BevelCutoutCache cache;
  int calls = 0;
  auto bake_fn = [&](const size_t words) {
    return [&, words]() {
      calls++;
      return make_grid_data(words);
    };
  };

  const BevelCutoutGridKey k1 = make_key(1);
  auto a = cache.acquire(k1, bake_fn(16));
  auto b = cache.acquire(k1, bake_fn(16));
  ASSERT_NE(a, nullptr);
  EXPECT_EQ(a.get(), b.get());
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(cache.bakes_since_reset(), 1);
  EXPECT_EQ(cache.hits_since_reset(), 1);
  EXPECT_EQ(cache.size(), 1u);
  EXPECT_EQ(cache.resident_bytes(), 16u * sizeof(uint));

  /* Different key field causes a miss. */
  BevelCutoutGridKey k2 = k1;
  k2.invert = true;
  auto c = cache.acquire(k2, bake_fn(8));
  ASSERT_NE(c, nullptr);
  EXPECT_NE(c.get(), a.get());
  EXPECT_EQ(cache.size(), 2u);
  EXPECT_EQ(cache.resident_bytes(), 24u * sizeof(uint));

  /* `use_color_luma` isolates `.Color` luminance grids from `.Alpha` grids of the same image. */
  BevelCutoutGridKey k3 = k1;
  k3.use_color_luma = true;
  EXPECT_NE(k3, k1);
  EXPECT_TRUE((k1 < k3) || (k3 < k1));

  /* Returning nullptr from bake() is never cached. */
  const BevelCutoutGridKey k_fail = make_key(99);
  int fail_calls = 0;
  auto null_bake = [&]() -> std::shared_ptr<BevelCutoutGridData> {
    fail_calls++;
    return nullptr;
  };
  EXPECT_EQ(cache.acquire(k_fail, null_bake), nullptr);
  EXPECT_EQ(cache.acquire(k_fail, null_bake), nullptr);
  EXPECT_EQ(fail_calls, 2);
  EXPECT_EQ(cache.size(), 2u);

  /* Update 1 ends: both k1 and k2 were used, so both survive. */
  cache.end_scene_update();
  EXPECT_EQ(cache.size(), 2u);

  /* Update 2 uses only k1 -> k2 is evicted on end_scene_update(). */
  cache.reset_counters();
  EXPECT_EQ(cache.acquire(k1, bake_fn(16)).get(), a.get());
  EXPECT_EQ(cache.hits_since_reset(), 1);
  EXPECT_EQ(cache.bakes_since_reset(), 0);
  cache.end_scene_update();
  EXPECT_EQ(cache.size(), 1u);
  EXPECT_EQ(cache.resident_bytes(), 16u * sizeof(uint));

  /* clear() drops everything. */
  cache.clear();
  EXPECT_EQ(cache.size(), 0u);
  EXPECT_EQ(cache.resident_bytes(), 0u);
}

TEST(BevelCutoutCache, DeviceFingerprintDeterminism)
{
  DeviceInfo d1;
  d1.type = DEVICE_CUDA;
  d1.id = "CUDA_0";
  DeviceInfo d2 = d1;
  DeviceInfo d3 = d1;
  d3.id = "CUDA_1";
  EXPECT_EQ(bevel_cutout_device_fingerprint(d1), bevel_cutout_device_fingerprint(d2));
  EXPECT_NE(bevel_cutout_device_fingerprint(d1), bevel_cutout_device_fingerprint(d3));

  EXPECT_EQ(bevel_cutout_device_fingerprint(vector<string>{"OPTIX_0", "CPU"}),
            bevel_cutout_device_fingerprint(vector<string>{"OPTIX_0", "CPU"}));
  EXPECT_NE(bevel_cutout_device_fingerprint(vector<string>{"OPTIX_0"}),
            bevel_cutout_device_fingerprint(vector<string>{"OPTIX_1"}));
}

/* --- BV-OPTIX-SHADOW-FILTER-FUSE: Fused Shadow Filter Parity ------------------------------ */

namespace {

struct ShadowFilterOutcome {
  int action = BEVEL_SHADOW_FILTER_STOCK;
  uint hits = 0u;
  float3 throughput = one_float3();
};

/* Reference implementation matching the pre-fusion separate glass-shadow + cut-out paths. */
ShadowFilterOutcome run_separate_shadow_filter(KernelGlobals kg,
                                               IntegratorShadowState state,
                                               const int object,
                                               const int prim,
                                               const int type,
                                               const float u,
                                               const float v,
                                               const uint init_hits,
                                               const uint max_hits,
                                               const float3 init_tp)
{
  ShadowFilterOutcome out;
  out.action = BEVEL_SHADOW_FILTER_STOCK;
  out.hits = init_hits;
  out.throughput = init_tp;

  if ((kernel_data.kernel_features & KERNEL_FEATURE_BEVEL_GLASS_SHADOW) &&
      (type & PRIMITIVE_TRIANGLE) != 0)
  {
    uint bevel_hits = out.hits;
    float3 bevel_tp = out.throughput;
    const int glass_action = bevel_glass_shadow_eval(
        kg, state, object, prim, type, &bevel_hits, max_hits, &bevel_tp);
    if (glass_action == BEVEL_GLASS_SHADOW_ACTION_BLOCK) {
      out.action = BEVEL_SHADOW_FILTER_BLOCK;
      out.throughput = zero_float3();
      return out;
    }
    if (glass_action == BEVEL_GLASS_SHADOW_ACTION_SKIP) {
      out.action = BEVEL_SHADOW_FILTER_SKIP;
      out.hits = bevel_hits;
      out.throughput = bevel_tp;
      return out;
    }
  }

  if ((kernel_data.kernel_features & KERNEL_FEATURE_BEVEL_CUTOUT) &&
      bevel_cutout_hit_applies(type))
  {
    uint bevel_hits = out.hits;
    const uint bevel_state = bevel_cutout_state(kg, object, prim, u, v);
    const bool bevel_accum_done = (bevel_state == BEVEL_CUTOUT_TRANSPARENT) &&
                                  ((INTEGRATOR_STATE(state, shadow_path, flag) &
                                    PATH_RAY_BEVEL_SHADOW_ACCUM_DONE) != 0u);
    const int cutout_action = bevel_cutout_filter_action_round(
        bevel_state, bevel_accum_done, &bevel_hits, max_hits);
    if (cutout_action == BEVEL_CUTOUT_FILTER_BLOCK) {
      out.action = BEVEL_SHADOW_FILTER_BLOCK;
      out.throughput = zero_float3();
      return out;
    }
    if (cutout_action == BEVEL_CUTOUT_FILTER_SKIP) {
      out.action = BEVEL_SHADOW_FILTER_SKIP;
      out.hits = bevel_hits;
      return out;
    }
  }

  return out;
}

ShadowFilterOutcome run_fused_shadow_filter(KernelGlobals kg,
                                            IntegratorShadowState state,
                                            const int shader,
                                            const int object,
                                            const int prim,
                                            const int type,
                                            const float u,
                                            const float v,
                                            const uint init_hits,
                                            const uint max_hits,
                                            const float3 init_tp)
{
  ShadowFilterOutcome out;
  out.hits = init_hits;
  out.throughput = init_tp;
  uint bevel_hits = init_hits;
  float3 bevel_tp = init_tp;
  const int action = bevel_shadow_filter_resolve(
      kg, state, shader, object, prim, type, u, v, &bevel_hits, max_hits, &bevel_tp);
  out.action = action;
  if (action == BEVEL_SHADOW_FILTER_BLOCK) {
    out.throughput = zero_float3();
  }
  else if (action == BEVEL_SHADOW_FILTER_SKIP) {
    out.hits = bevel_hits;
    out.throughput = bevel_tp;
  }
  return out;
}

struct BevelShadowFilterFixture {
  static constexpr int SHADER_CUTOUT = 0;
  static constexpr int SHADER_UNMANAGED = 1;
  static constexpr int SHADER_GLASS_OPAQUE = 2;
  static constexpr int SHADER_GLASS_WHITE = 3;
  static constexpr int SHADER_GLASS_TINT = 4;
  static constexpr int SHADER_GLASS_BACK_TRANS = 5;
  static constexpr int SHADER_GLASS_FRONT_TRANS = 6;
  static constexpr int NUM_SHADERS = 7;

  static constexpr int OBJ_STATIC = 0;
  static constexpr int OBJ_MOTION = 1;
  static constexpr int NUM_OBJECTS = 2;

  KernelGlobalsCPU base_kg;
  Profiler profiler;
  unique_ptr<ThreadKernelGlobalsCPU> tkg;

  uint tri_shaders[NUM_SHADERS] = {};
  uint4 cutout_shaders[NUM_SHADERS] = {};
  int4 cutout_objects[NUM_OBJECTS] = {};
  uint4 cutout_grids[1] = {};
  uint cutout_states[1] = {};
  float2 corner_uvs[NUM_SHADERS * 3] = {};
  KernelObject objects[NUM_OBJECTS] = {};
  uint object_flags[NUM_OBJECTS] = {};
  packed_uint3 tri_vindices[NUM_SHADERS] = {};
  packed_float3 tri_verts[3] = {};

  BevelShadowFilterFixture()
  {
    /* 8x8 image with block_shift=2 (B=4 -> 2x2 blocks):
     * (0,0)=TRANSPARENT, (1,0)=OPAQUE, (0,1)=UNKNOWN, (1,1)=TRANSPARENT. */
    uint word = 0u;
    word |= bevel_cutout_pack_state(BEVEL_CUTOUT_TRANSPARENT, 0u);
    word |= bevel_cutout_pack_state(BEVEL_CUTOUT_OPAQUE, 1u);
    word |= bevel_cutout_pack_state(BEVEL_CUTOUT_UNKNOWN, 2u);
    word |= bevel_cutout_pack_state(BEVEL_CUTOUT_TRANSPARENT, 3u);
    for (uint k = 4u; k < 16u; k++) {
      word |= bevel_cutout_pack_state(BEVEL_CUTOUT_UNKNOWN, k);
    }
    cutout_states[0] = word;
    cutout_grids[0] = make_uint4(8u, 8u, bevel_cutout_pack_grid_dims(2, 2), 0u);

    const uint flags = bevel_cutout_pack_shader_flags(
        false, BEVEL_CUTOUT_EXT_REPEAT, false, BEVEL_CUTOUT_INTERP_LINEAR, false, false);
    cutout_shaders[SHADER_CUTOUT] = make_uint4(0u, flags, 0u, 2u);
    cutout_shaders[SHADER_UNMANAGED] = make_uint4(BEVEL_CUTOUT_GRID_NONE, 0u, 0u, 0u);
    cutout_shaders[SHADER_GLASS_OPAQUE] = bevel_glass_shadow_pack_opaque();
    cutout_shaders[SHADER_GLASS_WHITE] = bevel_glass_shadow_pack_white();
    cutout_shaders[SHADER_GLASS_TINT] = bevel_glass_shadow_pack_tint(
        make_float3(0.5f, 0.75f, 0.25f));
    cutout_shaders[SHADER_GLASS_BACK_TRANS] = bevel_glass_shadow_pack_back_trans(
        make_float3(0.4f, 0.6f, 0.8f));
    cutout_shaders[SHADER_GLASS_FRONT_TRANS] = bevel_glass_shadow_pack_front_trans(
        make_float3(0.25f, 0.5f, 0.9f));

    cutout_objects[OBJ_STATIC] = make_int4(0, ATTR_ELEMENT_CORNER, 0, 0);
    cutout_objects[OBJ_MOTION] = make_int4(BEVEL_CUTOUT_UV_NONE, ATTR_ELEMENT_NONE, 0, 0);

    std::memset(objects, 0, sizeof(objects));
    objects[OBJ_STATIC].position_offset = 0;
    objects[OBJ_STATIC].itfm = transform_identity();
    objects[OBJ_MOTION].position_offset = 0;
    objects[OBJ_MOTION].itfm = transform_identity();

    object_flags[OBJ_STATIC] = SD_OBJECT_TRANSFORM_APPLIED;
    object_flags[OBJ_MOTION] = SD_OBJECT_TRANSFORM_APPLIED | SD_OBJECT_MOTION;

    /* Unit triangle in XY plane: Ng = (0, 0, +1).
     * Corner UVs (0,0), (1,0), (0,1) -> interpolated UV equals barycentric (u, v). */
    tri_verts[0] = packed_float3(make_float3(0.0f, 0.0f, 0.0f));
    tri_verts[1] = packed_float3(make_float3(1.0f, 0.0f, 0.0f));
    tri_verts[2] = packed_float3(make_float3(0.0f, 1.0f, 0.0f));
    for (int p = 0; p < NUM_SHADERS; p++) {
      tri_shaders[p] = uint(p) | uint(SHADER_SMOOTH_NORMAL);
      tri_vindices[p] = make_packed_uint3(0u, 1u, 2u);
      corner_uvs[p * 3 + 0] = make_float2(0.0f, 0.0f);
      corner_uvs[p * 3 + 1] = make_float2(1.0f, 0.0f);
      corner_uvs[p * 3 + 2] = make_float2(0.0f, 1.0f);
    }

    base_kg.tri_shader = {tri_shaders, NUM_SHADERS};
    base_kg.attributes_float2 = {corner_uvs, NUM_SHADERS * 3};
    base_kg.objects = {objects, NUM_OBJECTS};
    base_kg.object_flag = {object_flags, NUM_OBJECTS};
    base_kg.tri_vindex = {tri_vindices, NUM_SHADERS};
    base_kg.tri_verts = {tri_verts, 3};

    rebuild(KERNEL_FEATURE_BEVEL_GLASS_SHADOW | KERNEL_FEATURE_BEVEL_CUTOUT, true, true);
  }

  void rebuild(const uint64_t features,
               const bool bind_shader_table,
               const bool bind_cutout_tables)
  {
    base_kg.data.kernel_features = features;
    tkg = make_unique<ThreadKernelGlobalsCPU>(base_kg, nullptr, profiler, 0);
    if (bind_shader_table) {
      tkg->bevel.bevel_cutout_shader = {cutout_shaders, NUM_SHADERS};
    }
    if (bind_cutout_tables) {
      tkg->bevel.bevel_cutout_object = {cutout_objects, NUM_OBJECTS};
      tkg->bevel.bevel_cutout_grid = {cutout_grids, 1};
      tkg->bevel.bevel_cutout_states = {cutout_states, 1};
    }
  }

  KernelGlobals kg() const
  {
    return tkg.get();
  }
};

void expect_outcomes_equal(const ShadowFilterOutcome &got,
                           const ShadowFilterOutcome &want,
                           const char *label)
{
  EXPECT_EQ(got.action, want.action) << label;
  EXPECT_EQ(got.hits, want.hits) << label;
  EXPECT_EQ(__float_as_uint(got.throughput.x), __float_as_uint(want.throughput.x)) << label;
  EXPECT_EQ(__float_as_uint(got.throughput.y), __float_as_uint(want.throughput.y)) << label;
  EXPECT_EQ(__float_as_uint(got.throughput.z), __float_as_uint(want.throughput.z)) << label;
}

}  // namespace

TEST(BevelShadowFilterResolve, ParityAcrossCutoutAndGlassTiers)
{
  BevelShadowFilterFixture fx;
  IntegratorShadowStateCPU state;
  std::memset(&state, 0, sizeof(state));

  const float3 init_tp = make_float3(0.8f, 0.9f, 1.0f);

  /* Cut-out shader UV cases: transparent (0.25, 0.25), opaque (0.75, 0.25), unknown (0.25, 0.75). */
  struct CutoutCase {
    float u;
    float v;
    int expected_action;
    uint expected_hits_delta;
  };
  const CutoutCase cutout_cases[] = {
      {0.25f, 0.25f, BEVEL_SHADOW_FILTER_SKIP, 1u},
      {0.75f, 0.25f, BEVEL_SHADOW_FILTER_BLOCK, 0u},
      {0.25f, 0.75f, BEVEL_SHADOW_FILTER_STOCK, 0u},
  };

  for (const bool accum_done : {false, true}) {
    state.shadow_path.flag = accum_done ? PATH_RAY_BEVEL_SHADOW_ACCUM_DONE : 0u;
    state.shadow_ray.D = make_float3(0.0f, 0.0f, -1.0f); /* frontfacing */

    for (const uint init_hits : {0u, 4u}) {
      const uint max_hits = 4u;
      for (const CutoutCase &cc : cutout_cases) {
        const ShadowFilterOutcome want = run_separate_shadow_filter(
            fx.kg(),
            &state,
            fx.OBJ_STATIC,
            fx.SHADER_CUTOUT,
            PRIMITIVE_TRIANGLE,
            cc.u,
            cc.v,
            init_hits,
            max_hits,
            init_tp);
        const ShadowFilterOutcome got = run_fused_shadow_filter(
            fx.kg(),
            &state,
            fx.SHADER_CUTOUT,
            fx.OBJ_STATIC,
            fx.SHADER_CUTOUT,
            PRIMITIVE_TRIANGLE,
            cc.u,
            cc.v,
            init_hits,
            max_hits,
            init_tp);
        expect_outcomes_equal(got, want, "cutout parity");

        if (!accum_done && init_hits == 0u) {
          EXPECT_EQ(got.action, cc.expected_action);
          EXPECT_EQ(got.hits, init_hits + cc.expected_hits_delta);
        }
        if (accum_done && cc.expected_action == BEVEL_SHADOW_FILTER_SKIP) {
          /* Round 2+ skips transparent hits without incrementing hits even at max_hits. */
          EXPECT_EQ(got.action, BEVEL_SHADOW_FILTER_SKIP);
          EXPECT_EQ(got.hits, init_hits);
        }
      }
    }
  }

  /* Glass-shadow Tiers 0..3b + NONE across frontfacing/backfacing, Round 1/2+, and hit limits. */
  const int all_shaders[] = {
      fx.SHADER_UNMANAGED,
      fx.SHADER_GLASS_OPAQUE,
      fx.SHADER_GLASS_WHITE,
      fx.SHADER_GLASS_TINT,
      fx.SHADER_GLASS_BACK_TRANS,
      fx.SHADER_GLASS_FRONT_TRANS,
  };
  const int prim_types[] = {
      PRIMITIVE_TRIANGLE,
      PRIMITIVE_MOTION_TRIANGLE,
      PRIMITIVE_CURVE_THICK,
  };
  const int objs[] = {fx.OBJ_STATIC, fx.OBJ_MOTION};

  for (const bool backfacing : {false, true}) {
    /* Ng = (0,0,+1): ray D=(0,0,-1) is frontfacing, D=(0,0,+1) is backfacing. */
    state.shadow_ray.D = make_float3(0.0f, 0.0f, backfacing ? 1.0f : -1.0f);
    for (const bool accum_done : {false, true}) {
      state.shadow_path.flag = accum_done ? PATH_RAY_BEVEL_SHADOW_ACCUM_DONE : 0u;
      for (const uint init_hits : {0u, 4u}) {
        for (const int obj : objs) {
          for (const int type : prim_types) {
            for (const int sh : all_shaders) {
              const ShadowFilterOutcome want = run_separate_shadow_filter(
                  fx.kg(), &state, obj, sh, type, 0.25f, 0.25f, init_hits, 4u, init_tp);
              const ShadowFilterOutcome got = run_fused_shadow_filter(
                  fx.kg(), &state, sh, obj, sh, type, 0.25f, 0.25f, init_hits, 4u, init_tp);
              expect_outcomes_equal(got, want, "glass+none parity");
            }
          }
        }
      }
    }
  }

  /* Spot-check explicit Tier 0..3b actions on static triangle, Round 1, frontfacing & backfacing. */
  state.shadow_path.flag = 0u;
  state.shadow_ray.D = make_float3(0.0f, 0.0f, -1.0f); /* frontfacing */
  EXPECT_EQ(run_fused_shadow_filter(fx.kg(),
                                    &state,
                                    fx.SHADER_GLASS_OPAQUE,
                                    fx.OBJ_STATIC,
                                    fx.SHADER_GLASS_OPAQUE,
                                    PRIMITIVE_TRIANGLE,
                                    0.25f,
                                    0.25f,
                                    0u,
                                    4u,
                                    init_tp)
                .action,
            BEVEL_SHADOW_FILTER_BLOCK);
  EXPECT_EQ(run_fused_shadow_filter(fx.kg(),
                                    &state,
                                    fx.SHADER_GLASS_WHITE,
                                    fx.OBJ_STATIC,
                                    fx.SHADER_GLASS_WHITE,
                                    PRIMITIVE_TRIANGLE,
                                    0.25f,
                                    0.25f,
                                    0u,
                                    4u,
                                    init_tp)
                .action,
            BEVEL_SHADOW_FILTER_SKIP);
  {
    const ShadowFilterOutcome tint_out = run_fused_shadow_filter(fx.kg(),
                                                                 &state,
                                                                 fx.SHADER_GLASS_TINT,
                                                                 fx.OBJ_STATIC,
                                                                 fx.SHADER_GLASS_TINT,
                                                                 PRIMITIVE_TRIANGLE,
                                                                 0.25f,
                                                                 0.25f,
                                                                 0u,
                                                                 4u,
                                                                 init_tp);
    EXPECT_EQ(tint_out.action, BEVEL_SHADOW_FILTER_SKIP);
    EXPECT_FLOAT_EQ(tint_out.throughput.x, init_tp.x * 0.5f);
    EXPECT_FLOAT_EQ(tint_out.throughput.y, init_tp.y * 0.75f);
    EXPECT_FLOAT_EQ(tint_out.throughput.z, init_tp.z * 0.25f);
  }
  /* Tier 3a (BACK_TRANS): frontfacing -> BLOCK; backfacing -> SKIP. */
  EXPECT_EQ(run_fused_shadow_filter(fx.kg(),
                                    &state,
                                    fx.SHADER_GLASS_BACK_TRANS,
                                    fx.OBJ_STATIC,
                                    fx.SHADER_GLASS_BACK_TRANS,
                                    PRIMITIVE_TRIANGLE,
                                    0.25f,
                                    0.25f,
                                    0u,
                                    4u,
                                    init_tp)
                .action,
            BEVEL_SHADOW_FILTER_BLOCK);
  /* Tier 3b (FRONT_TRANS): frontfacing -> SKIP; backfacing -> BLOCK. */
  EXPECT_EQ(run_fused_shadow_filter(fx.kg(),
                                    &state,
                                    fx.SHADER_GLASS_FRONT_TRANS,
                                    fx.OBJ_STATIC,
                                    fx.SHADER_GLASS_FRONT_TRANS,
                                    PRIMITIVE_TRIANGLE,
                                    0.25f,
                                    0.25f,
                                    0u,
                                    4u,
                                    init_tp)
                .action,
            BEVEL_SHADOW_FILTER_SKIP);

  state.shadow_ray.D = make_float3(0.0f, 0.0f, 1.0f); /* backfacing */
  EXPECT_EQ(run_fused_shadow_filter(fx.kg(),
                                    &state,
                                    fx.SHADER_GLASS_BACK_TRANS,
                                    fx.OBJ_STATIC,
                                    fx.SHADER_GLASS_BACK_TRANS,
                                    PRIMITIVE_TRIANGLE,
                                    0.25f,
                                    0.25f,
                                    0u,
                                    4u,
                                    init_tp)
                .action,
            BEVEL_SHADOW_FILTER_SKIP);
  EXPECT_EQ(run_fused_shadow_filter(fx.kg(),
                                    &state,
                                    fx.SHADER_GLASS_FRONT_TRANS,
                                    fx.OBJ_STATIC,
                                    fx.SHADER_GLASS_FRONT_TRANS,
                                    PRIMITIVE_TRIANGLE,
                                    0.25f,
                                    0.25f,
                                    0u,
                                    4u,
                                    init_tp)
                .action,
            BEVEL_SHADOW_FILTER_BLOCK);
}

TEST(BevelShadowFilterResolve, DisabledFeatureFlagsAndUnallocatedTables)
{
  BevelShadowFilterFixture fx;
  IntegratorShadowStateCPU state;
  std::memset(&state, 0, sizeof(state));
  state.shadow_ray.D = make_float3(0.0f, 0.0f, -1.0f);
  const float3 init_tp = one_float3();

  /* 1. Both feature flags disabled + unallocated tables -> must return STOCK without touching
   * bevel_cutout_shader or bevel_cutout_object. */
  fx.rebuild(0ULL, /*bind_shader_table=*/false, /*bind_cutout_tables=*/false);
  for (int sh = 0; sh < fx.NUM_SHADERS; sh++) {
    const ShadowFilterOutcome want = run_separate_shadow_filter(
        fx.kg(), &state, fx.OBJ_STATIC, sh, PRIMITIVE_TRIANGLE, 0.25f, 0.25f, 0u, 4u, init_tp);
    const ShadowFilterOutcome got = run_fused_shadow_filter(
        fx.kg(), &state, sh, fx.OBJ_STATIC, sh, PRIMITIVE_TRIANGLE, 0.25f, 0.25f, 0u, 4u, init_tp);
    expect_outcomes_equal(got, want, "both disabled");
    EXPECT_EQ(got.action, BEVEL_SHADOW_FILTER_STOCK);
  }

  /* 2. Glass-shadow ONLY (cut-out tables unallocated): glass sentinels resolve, cut-out returns
   * STOCK safely without touching bevel_cutout_object/grid/states. */
  fx.rebuild(
      KERNEL_FEATURE_BEVEL_GLASS_SHADOW, /*bind_shader_table=*/true, /*bind_cutout_tables=*/false);
  for (int sh = 0; sh < fx.NUM_SHADERS; sh++) {
    const ShadowFilterOutcome want = run_separate_shadow_filter(
        fx.kg(), &state, fx.OBJ_STATIC, sh, PRIMITIVE_TRIANGLE, 0.25f, 0.25f, 0u, 4u, init_tp);
    const ShadowFilterOutcome got = run_fused_shadow_filter(
        fx.kg(), &state, sh, fx.OBJ_STATIC, sh, PRIMITIVE_TRIANGLE, 0.25f, 0.25f, 0u, 4u, init_tp);
    expect_outcomes_equal(got, want, "glass-shadow only");
  }
  EXPECT_EQ(run_fused_shadow_filter(fx.kg(),
                                    &state,
                                    fx.SHADER_CUTOUT,
                                    fx.OBJ_STATIC,
                                    fx.SHADER_CUTOUT,
                                    PRIMITIVE_TRIANGLE,
                                    0.25f,
                                    0.25f,
                                    0u,
                                    4u,
                                    init_tp)
                .action,
            BEVEL_SHADOW_FILTER_STOCK);
  EXPECT_EQ(run_fused_shadow_filter(fx.kg(),
                                    &state,
                                    fx.SHADER_GLASS_WHITE,
                                    fx.OBJ_STATIC,
                                    fx.SHADER_GLASS_WHITE,
                                    PRIMITIVE_TRIANGLE,
                                    0.25f,
                                    0.25f,
                                    0u,
                                    4u,
                                    init_tp)
                .action,
            BEVEL_SHADOW_FILTER_SKIP);

  /* 3. Cut-out ONLY (glass-shadow feature flag disabled): cut-out resolves, glass sentinels
   * return STOCK without triggering glass-shadow shortcut. */
  fx.rebuild(
      KERNEL_FEATURE_BEVEL_CUTOUT, /*bind_shader_table=*/true, /*bind_cutout_tables=*/true);
  for (int sh = 0; sh < fx.NUM_SHADERS; sh++) {
    const ShadowFilterOutcome want = run_separate_shadow_filter(
        fx.kg(), &state, fx.OBJ_STATIC, sh, PRIMITIVE_TRIANGLE, 0.25f, 0.25f, 0u, 4u, init_tp);
    const ShadowFilterOutcome got = run_fused_shadow_filter(
        fx.kg(), &state, sh, fx.OBJ_STATIC, sh, PRIMITIVE_TRIANGLE, 0.25f, 0.25f, 0u, 4u, init_tp);
    expect_outcomes_equal(got, want, "cutout only");
  }
  EXPECT_EQ(run_fused_shadow_filter(fx.kg(),
                                    &state,
                                    fx.SHADER_CUTOUT,
                                    fx.OBJ_STATIC,
                                    fx.SHADER_CUTOUT,
                                    PRIMITIVE_TRIANGLE,
                                    0.25f,
                                    0.25f,
                                    0u,
                                    4u,
                                    init_tp)
                .action,
            BEVEL_SHADOW_FILTER_SKIP);
  EXPECT_EQ(run_fused_shadow_filter(fx.kg(),
                                    &state,
                                    fx.SHADER_GLASS_OPAQUE,
                                    fx.OBJ_STATIC,
                                    fx.SHADER_GLASS_OPAQUE,
                                    PRIMITIVE_TRIANGLE,
                                    0.25f,
                                    0.25f,
                                    0u,
                                    4u,
                                    init_tp)
                .action,
            BEVEL_SHADOW_FILTER_STOCK);
  EXPECT_EQ(run_fused_shadow_filter(fx.kg(),
                                    &state,
                                    fx.SHADER_GLASS_WHITE,
                                    fx.OBJ_STATIC,
                                    fx.SHADER_GLASS_WHITE,
                                    PRIMITIVE_TRIANGLE,
                                    0.25f,
                                    0.25f,
                                    0u,
                                    4u,
                                    init_tp)
                .action,
            BEVEL_SHADOW_FILTER_STOCK);
}

TEST_F(BevelCutoutEligibility, RejectsArchGlassMaskedDecalPanes)
{
  /* 1. Direct shader check: Principled cutout flagged `bevel_is_arch_glass` is rejected. */
  {
    Cut c;
    auto g = principled_cutout(c);
    c.principled->set_transmission_weight(1.0f);
    Shader *sh = finish(std::move(g));
    sh->bevel_is_arch_glass = true;
    EXPECT_EQ(bevel_cutout_shader_alpha(*sh).reject, BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY);
  }

  /* 2. Scene scan with BV-LT03 active rejects Principled(Transmission > 0, Alpha = Image)
   *    even before `ShaderManager::device_update_pre()` sets `bevel_is_arch_glass`. */
  {
    Cut c;
    auto g = principled_cutout(c);
    c.principled->set_transmission_weight(1.0f);
    Shader *sh = finish(std::move(g));
    sh->bevel_is_arch_glass = false;
    sh->reference();
    scene->integrator->set_bevel_enabled(true);
    scene->integrator->set_bevel_lt03_glass_shadows(true);

    const BevelCutoutScan scan = bevel_cutout_scan(scene.get());
    const auto it = scan.shaders.find(sh);
    ASSERT_NE(it, scan.shaders.end());
    EXPECT_EQ(it->second.reject, BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY);
  }
}

CCL_NAMESPACE_END
