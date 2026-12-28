/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-EMISSIVE-PRUNE -- Texture-space zero-emission mesh-light pruning & LightTree
 * luminance weighting unit tests. */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "device/device.h"

#include "kernel/features.h"
#include "kernel/types.h"

#include "scene/bevel_emissive_prune.h"
#include "scene/image.h"
#include "scene/image_loader.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/light_tree.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "util/colorspace.h"
#include "util/half.h"
#include "util/image_metadata.h"
#include "util/progress.h"
#include "util/stats.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Minimal in-memory ImageLoader for end-to-end host image loading inside `ImageManager`. */
class TestMemoryByte4Loader : public ImageLoader {
 public:
  int width = 0;
  int height = 0;
  vector<uchar4> pixels;
  string tag;
  ustring colorspace = u_colorspace_srgb;

  TestMemoryByte4Loader(const int w,
                        const int h,
                        vector<uchar4> px,
                        string name_tag,
                        const ustring cs = u_colorspace_srgb)
      : width(w), height(h), pixels(std::move(px)), tag(std::move(name_tag)), colorspace(cs)
  {
  }

  bool load_metadata(ImageMetaData &metadata,
                     const ImageLoaderParams & /*params*/,
                     Progress & /*progress*/) override
  {
    metadata.width = width;
    metadata.height = height;
    metadata.channels = 4;
    metadata.type = IMAGE_DATA_TYPE_BYTE4;
    metadata.colorspace = colorspace;
    return true;
  }

  bool load_pixels(const ImageMetaData &metadata, void *dst) override
  {
    if (pixels.empty()) {
      return false;
    }
    if (metadata.type == IMAGE_DATA_TYPE_BYTE4) {
      std::memcpy(dst, pixels.data(), pixels.size() * sizeof(uchar4));
    }
    else if (metadata.type == IMAGE_DATA_TYPE_HALF4) {
      half4 *out = static_cast<half4 *>(dst);
      for (size_t i = 0; i < pixels.size(); i++) {
        out[i] = half4{float_to_half_image(float(pixels[i].x) * (1.0f / 255.0f)),
                       float_to_half_image(float(pixels[i].y) * (1.0f / 255.0f)),
                       float_to_half_image(float(pixels[i].z) * (1.0f / 255.0f)),
                       float_to_half_image(float(pixels[i].w) * (1.0f / 255.0f))};
      }
    }
    else if (metadata.type == IMAGE_DATA_TYPE_FLOAT4) {
      float4 *out = static_cast<float4 *>(dst);
      for (size_t i = 0; i < pixels.size(); i++) {
        out[i] = make_float4(float(pixels[i].x) * (1.0f / 255.0f),
                             float(pixels[i].y) * (1.0f / 255.0f),
                             float(pixels[i].z) * (1.0f / 255.0f),
                             float(pixels[i].w) * (1.0f / 255.0f));
      }
    }
    else {
      return false;
    }
    metadata.conform_pixels(dst);
    return true;
  }

  string name() const override
  {
    return tag;
  }

  bool equals(const ImageLoader &other) const override
  {
    const auto *o = dynamic_cast<const TestMemoryByte4Loader *>(&other);
    return o != nullptr && tag == o->tag;
  }
};

class BevelEmissivePruneTest : public testing::Test {
 protected:
  Stats stats;
  Profiler profiler;
  DeviceInfo device_info;
  unique_ptr<Device> device_cpu;
  SceneParams scene_params;
  unique_ptr<Scene> scene;
  int next_shader_id = 100;

  void SetUp() override
  {
    ColorSpaceManager::init_fallback_config();
    device_cpu = Device::create(device_info, stats, profiler, true);
    scene = make_unique<Scene>(scene_params, device_cpu.get());
    scene->default_light->id = 0;
    scene->default_light->emission_estimate = one_float3();
    scene->default_surface->id = 1;
    scene->default_background->id = 2;
    scene->integrator->set_bevel_enabled(true);
    scene->integrator->set_use_light_tree(true);
  }

  void TearDown() override
  {
    scene.reset();
    device_cpu.reset();
  }

  ImageTextureNode *add_stub_image(ShaderGraph *g, const string &filename = "emissive_mask.png")
  {
    ImageTextureNode *img = g->create_node<ImageTextureNode>();
    img->set_filename(ustring(filename));
    img->handle = scene->image_manager->add_image(filename, img->image_params());
    return img;
  }

  Shader *finalize_shader(unique_ptr<ShaderGraph> &&g)
  {
    Shader *shader = scene->create_node<Shader>();
    shader->set_graph(std::move(g));
    shader->graph->finalize(scene.get());
    shader->estimate_emission();
    shader->id = next_shader_id++;
    shader->reference();
    return shader;
  }

  /* Create a grid of `num_tris` UV-mapped triangles spanning U in [0, 1] in uniform strips. */
  Object *add_strip_mesh(Shader *shader, const int num_tris)
  {
    Mesh *mesh = scene->create_node<Mesh>();
    array<Node *> used(1);
    used[0] = shader;
    mesh->set_used_shaders(used);
    mesh->resize_mesh(3 * num_tris, num_tris);

    packed_float3 *verts = mesh->get_position_for_write();
    int *tris = mesh->get_triangles().data();
    int *tri_shaders = mesh->get_shader().data();
    Attribute *uv_attr = mesh->attributes.add(ATTR_STD_UV);
    float2 *uvs = uv_attr->data_for_write<float2>();

    const float du = 1.0f / float(num_tris);
    for (int t = 0; t < num_tris; t++) {
      const float x0 = float(t) * du;
      const float x1 = x0 + du * 0.5f;
      verts[3 * t + 0] = make_float3(x0, 0.0f, 0.0f);
      verts[3 * t + 1] = make_float3(x1, 0.0f, 0.0f);
      verts[3 * t + 2] = make_float3(x0, 0.5f, 0.0f);

      tris[3 * t + 0] = 3 * t + 0;
      tris[3 * t + 1] = 3 * t + 1;
      tris[3 * t + 2] = 3 * t + 2;
      tri_shaders[t] = 0;

      /* Place UV well inside strip `[t*du, (t+1)*du]` with small inset. */
      const float u0 = (float(t) + 0.25f) * du;
      const float u1 = (float(t) + 0.75f) * du;
      uvs[3 * t + 0] = make_float2(u0, 0.25f);
      uvs[3 * t + 1] = make_float2(u1, 0.25f);
      uvs[3 * t + 2] = make_float2(u0, 0.75f);
    }

    mesh->compute_bounds();
    Object *obj = scene->create_node<Object>();
    obj->set_geometry(mesh);
    obj->set_tfm(transform_identity());
    obj->compute_bounds(false);
    obj->index = int(scene->objects.size() - 1);
    return obj;
  }
};

}  // namespace

/* --- 1. Shader Eligibility Accept / Reject Matrix ----------------------------------------- */

TEST_F(BevelEmissivePruneTest, AcceptPrincipledEmissionColorAndStrength)
{
  /* Principled.Emission Color -> ImageTexture.Color (constant Strength > 0). */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_strength(5.0f);
    g->connect(img->output("Color"), p->input("Emission Color"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    BevelEmissiveShaderInfo info = bevel_emissive_analyze_shader(*sh);
    EXPECT_EQ(info.reject, BEVEL_EMISSIVE_OK);
    EXPECT_EQ(info.channel_mode, BEVEL_EMISSIVE_CHANNEL_RGB);
    EXPECT_FALSE(info.needs_sentinel);
    EXPECT_FALSE(info.invert_fac);
  }

  /* Principled.Emission Strength -> ImageTexture.Alpha (constant Color). */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_color(make_float3(1.0f, 0.8f, 0.4f));
    g->connect(img->output("Alpha"), p->input("Emission Strength"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    BevelEmissiveShaderInfo info = bevel_emissive_analyze_shader(*sh);
    EXPECT_EQ(info.reject, BEVEL_EMISSIVE_OK);
    EXPECT_EQ(info.channel_mode, BEVEL_EMISSIVE_CHANNEL_ALPHA);
    EXPECT_FALSE(info.needs_sentinel);
  }

  /* Principled.Emission Strength -> RGBToBW -> ImageTexture.Color. */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    RGBToBWNode *bw = g->create_node<RGBToBWNode>();
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_color(one_float3());
    g->connect(img->output("Color"), bw->input("Color"));
    g->connect(bw->output("Val"), p->input("Emission Strength"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    BevelEmissiveShaderInfo info = bevel_emissive_analyze_shader(*sh);
    EXPECT_EQ(info.reject, BEVEL_EMISSIVE_OK);
    EXPECT_EQ(info.channel_mode, BEVEL_EMISSIVE_CHANNEL_LUMA);
    EXPECT_FALSE(info.needs_sentinel);
  }

  /* Principled.Emission Strength -> Math(MULTIPLY, 10.0) -> ImageTexture.Color. */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    MathNode *mul = g->create_node<MathNode>();
    mul->set_math_type(NODE_MATH_MULTIPLY);
    mul->set_value2(10.0f);
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_color(one_float3());
    g->connect(img->output("Color"), mul->input("Value1"));
    g->connect(mul->output("Value"), p->input("Emission Strength"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    BevelEmissiveShaderInfo info = bevel_emissive_analyze_shader(*sh);
    EXPECT_EQ(info.reject, BEVEL_EMISSIVE_OK);
    EXPECT_EQ(info.channel_mode, BEVEL_EMISSIVE_CHANNEL_LUMA);
    EXPECT_FALSE(info.needs_sentinel);
  }

  /* Principled.Emission Color -> MixColor(MULTIPLY, A=Image, B=const tint, Factor=0.5). */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    MixColorNode *mix = g->create_node<MixColorNode>();
    mix->set_blend_type(NODE_MIX_MUL);
    mix->set_fac(0.5f);
    mix->set_b(make_float3(1.0f, 0.5f, 0.25f));
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_strength(3.0f);
    g->connect(img->output("Color"), mix->input("A"));
    g->connect(mix->output("Result"), p->input("Emission Color"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    BevelEmissiveShaderInfo info = bevel_emissive_analyze_shader(*sh);
    EXPECT_EQ(info.reject, BEVEL_EMISSIVE_OK);
    EXPECT_EQ(info.channel_mode, BEVEL_EMISSIVE_CHANNEL_RGB);
    EXPECT_FALSE(info.needs_sentinel);
  }
}

TEST_F(BevelEmissivePruneTest, AcceptEmissionNodeMixClosureAndAddClosure)
{
  /* Standalone EmissionNode -> needs_sentinel == true. */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    EmissionNode *em = g->create_node<EmissionNode>();
    em->set_strength(8.0f);
    g->connect(img->output("Color"), em->input("Color"));
    g->connect(em->output("Emission"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    BevelEmissiveShaderInfo info = bevel_emissive_analyze_shader(*sh);
    EXPECT_EQ(info.reject, BEVEL_EMISSIVE_OK);
    EXPECT_TRUE(info.needs_sentinel);
    EXPECT_FALSE(info.invert_fac);
  }

  /* MixClosure(Fac = Image.Alpha, Closure1 = Diffuse, Closure2 = Emission) -> invert_fac=false,
   * needs_sentinel=false. */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    DiffuseBsdfNode *diff = g->create_node<DiffuseBsdfNode>();
    EmissionNode *em = g->create_node<EmissionNode>();
    em->set_strength(10.0f);
    MixClosureNode *mix = g->create_node<MixClosureNode>();
    g->connect(img->output("Alpha"), mix->input("Fac"));
    g->connect(diff->output("BSDF"), mix->input("Closure1"));
    g->connect(em->output("Emission"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    BevelEmissiveShaderInfo info = bevel_emissive_analyze_shader(*sh);
    EXPECT_EQ(info.reject, BEVEL_EMISSIVE_OK);
    EXPECT_EQ(info.channel_mode, BEVEL_EMISSIVE_CHANNEL_ALPHA);
    EXPECT_FALSE(info.invert_fac);
    EXPECT_FALSE(info.needs_sentinel);
  }

  /* MixClosure(Fac = Image.Color, Closure1 = Emission, Closure2 = Diffuse) -> invert_fac=true,
   * needs_sentinel=false. */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    DiffuseBsdfNode *diff = g->create_node<DiffuseBsdfNode>();
    EmissionNode *em = g->create_node<EmissionNode>();
    em->set_strength(10.0f);
    MixClosureNode *mix = g->create_node<MixClosureNode>();
    g->connect(img->output("Color"), mix->input("Fac"));
    g->connect(em->output("Emission"), mix->input("Closure1"));
    g->connect(diff->output("BSDF"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    BevelEmissiveShaderInfo info = bevel_emissive_analyze_shader(*sh);
    EXPECT_EQ(info.reject, BEVEL_EMISSIVE_OK);
    EXPECT_EQ(info.channel_mode, BEVEL_EMISSIVE_CHANNEL_LUMA);
    EXPECT_TRUE(info.invert_fac);
    EXPECT_FALSE(info.needs_sentinel);
  }

  /* AddClosure(Diffuse, Emission(Image.Color)) -> accepted with needs_sentinel=true. */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    DiffuseBsdfNode *diff = g->create_node<DiffuseBsdfNode>();
    EmissionNode *em = g->create_node<EmissionNode>();
    em->set_strength(6.0f);
    AddClosureNode *add = g->create_node<AddClosureNode>();
    g->connect(img->output("Color"), em->input("Color"));
    g->connect(diff->output("BSDF"), add->input("Closure1"));
    g->connect(em->output("Emission"), add->input("Closure2"));
    g->connect(add->output("Closure"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    BevelEmissiveShaderInfo info = bevel_emissive_analyze_shader(*sh);
    EXPECT_EQ(info.reject, BEVEL_EMISSIVE_OK);
    EXPECT_TRUE(info.needs_sentinel);
  }
}

TEST_F(BevelEmissivePruneTest, RejectUnsafeOpsProjectionsUVsAndUDIM)
{
  /* Reject ColorRamp. */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    RGBRampNode *ramp = g->create_node<RGBRampNode>();
    array<packed_float3> colors(2);
    colors[0] = make_float3(0.1f, 0.1f, 0.1f);
    colors[1] = one_float3();
    ramp->set_ramp(colors);
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_strength(5.0f);
    g->connect(img->output("Color"), ramp->input("Fac"));
    g->connect(ramp->output("Color"), p->input("Emission Color"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    EXPECT_NE(bevel_emissive_analyze_shader(*sh).reject, BEVEL_EMISSIVE_OK);
  }

  /* Reject Math(ADD). */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    MathNode *add = g->create_node<MathNode>();
    add->set_math_type(NODE_MATH_ADD);
    add->set_value2(0.1f);
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_color(one_float3());
    g->connect(img->output("Color"), add->input("Value1"));
    g->connect(add->output("Value"), p->input("Emission Strength"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    EXPECT_EQ(bevel_emissive_analyze_shader(*sh).reject, BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP);
  }

  /* Reject MixColor(MULTIPLY) with image in B and Factor < 1.0 (leaks (1-t)*A when B==0). */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    MixColorNode *mix = g->create_node<MixColorNode>();
    mix->set_blend_type(NODE_MIX_MUL);
    mix->set_fac(0.5f);
    mix->set_a(one_float3());
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_strength(5.0f);
    g->connect(img->output("Color"), mix->input("B"));
    g->connect(mix->output("Result"), p->input("Emission Color"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    EXPECT_EQ(bevel_emissive_analyze_shader(*sh).reject, BEVEL_EMISSIVE_REJ_UNSUPPORTED_OP);
  }

  /* Reject InvertNode, MapRangeNode, procedural NoiseTexture, Attribute, LightPath. */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    InvertNode *inv = g->create_node<InvertNode>();
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_strength(5.0f);
    g->connect(img->output("Color"), inv->input("Color"));
    g->connect(inv->output("Color"), p->input("Emission Color"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));
    EXPECT_NE(bevel_emissive_analyze_shader(*finalize_shader(std::move(g))).reject,
              BEVEL_EMISSIVE_OK);
  }
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    NoiseTextureNode *noise = g->create_node<NoiseTextureNode>();
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_strength(5.0f);
    g->connect(noise->output("Color"), p->input("Emission Color"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));
    EXPECT_NE(bevel_emissive_analyze_shader(*finalize_shader(std::move(g))).reject,
              BEVEL_EMISSIVE_OK);
  }
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    LightPathNode *lp = g->create_node<LightPathNode>();
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_color(one_float3());
    g->connect(lp->output("Is Camera Ray"), p->input("Emission Strength"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));
    EXPECT_EQ(bevel_emissive_analyze_shader(*finalize_shader(std::move(g))).reject,
              BEVEL_EMISSIVE_REJ_LIGHT_PATH);
  }

  /* Reject BOX projection, UDIM tiles, and non-UV (Object) coordinates. */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    img->set_projection(NODE_IMAGE_PROJ_BOX);
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_strength(5.0f);
    g->connect(img->output("Color"), p->input("Emission Color"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));
    EXPECT_EQ(bevel_emissive_analyze_shader(*finalize_shader(std::move(g))).reject,
              BEVEL_EMISSIVE_REJ_PROJECTION);
  }
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    array<int> tiles(2);
    tiles[0] = 1001;
    tiles[1] = 1002;
    img->set_tiles(tiles);
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_strength(5.0f);
    g->connect(img->output("Color"), p->input("Emission Color"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));
    EXPECT_EQ(bevel_emissive_analyze_shader(*finalize_shader(std::move(g))).reject,
              BEVEL_EMISSIVE_REJ_IMAGE_KIND);
  }
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = add_stub_image(g.get());
    TextureCoordinateNode *tc = g->create_node<TextureCoordinateNode>();
    g->connect(tc->output("Object"), img->input("Vector"));
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_strength(5.0f);
    g->connect(img->output("Color"), p->input("Emission Color"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));
    EXPECT_EQ(bevel_emissive_analyze_shader(*finalize_shader(std::move(g))).reject,
              BEVEL_EMISSIVE_REJ_UV_PATH);
  }
}

/* --- 2. Block Grid, Filter-Support Padding (+-1 / +-2), and All 4 Extension Modes --------- */

TEST(BevelEmissiveGridTest, FilterBleedPaddingLinearVsCubicAndAllExtensions)
{
  /* 64x64 image (4x4 grid of 16x16 blocks). Set a single bright texel at (16, 16) in block (1,1);
   * block (0,0) covering [0..15]x[0..15] is strictly zero. */
  const int W = 64;
  const int H = 64;
  vector<uchar4> px(W * H, make_uchar4(0, 0, 0, 255));
  px[16 * W + 16] = make_uchar4(255, 255, 255, 255);

  ImageManager::BevelFullHostImageView view;
  view.pixels = px.data();
  view.width = W;
  view.height = H;
  view.data_type = IMAGE_DATA_TYPE_BYTE4;
  view.is_srgb = true;

  BevelEmissiveGrid grid;
  ASSERT_TRUE(grid.build(view, BEVEL_EMISSIVE_CHANNEL_RGB));

  /* Exact filter-rounding padding matching `bevel_cutout_bake.h`:
   * CLOSEST (+-1), LINEAR (+-2), CUBIC/SMART (+-3).
   * Bright texel is at (16, 16) in block (1, 1):
   * - Texel (13, 13): LINEAR (+-2 -> [11..15]) PRUNED; CUBIC/SMART (+-3 -> [10..16]) NOT PRUNED!
   * - Texel (14, 14): CLOSEST (+-1 -> [13..15]) PRUNED; LINEAR (+-2 -> [12..16]) NOT PRUNED! */
  const float u13 = 13.5f / float(W);
  const float u14 = 14.5f / float(W);
  const float u15 = 15.5f / float(W);

  EXPECT_TRUE(grid.query_uv_bbox(u13, u13, u13, u13, INTERPOLATION_LINEAR, EXTENSION_CLIP, false).prune);
  EXPECT_FALSE(grid.query_uv_bbox(u13, u13, u13, u13, INTERPOLATION_CUBIC, EXTENSION_CLIP, false).prune);
  EXPECT_FALSE(grid.query_uv_bbox(u13, u13, u13, u13, INTERPOLATION_SMART, EXTENSION_CLIP, false).prune);

  EXPECT_TRUE(grid.query_uv_bbox(u14, u14, u14, u14, INTERPOLATION_CLOSEST, EXTENSION_CLIP, false).prune);
  EXPECT_FALSE(grid.query_uv_bbox(u14, u14, u14, u14, INTERPOLATION_LINEAR, EXTENSION_CLIP, false).prune);
  EXPECT_FALSE(grid.query_uv_bbox(u14, u14, u14, u14, INTERPOLATION_CUBIC, EXTENSION_CLIP, false).prune);
  EXPECT_FALSE(grid.query_uv_bbox(u14, u14, u14, u14, INTERPOLATION_SMART, EXTENSION_CLIP, false).prune);

  /* Texel (15, 15): CLOSEST (+-1 -> [14..16]) touches block (1, 1) -> NOT PRUNED! */
  EXPECT_FALSE(grid.query_uv_bbox(u15, u15, u15, u15, INTERPOLATION_CLOSEST, EXTENSION_CLIP, false).prune);
  EXPECT_FALSE(grid.query_uv_bbox(u15, u15, u15, u15, INTERPOLATION_LINEAR, EXTENSION_CLIP, false).prune);

  /* Now test all 4 ExtensionTypes with bright texel at border (0, 0) in block (0,0). */
  std::fill(px.begin(), px.end(), make_uchar4(0, 0, 0, 255));
  px[0] = make_uchar4(255, 255, 255, 255);
  ASSERT_TRUE(grid.build(view, BEVEL_EMISSIVE_CHANNEL_RGB));

  /* UV completely outside [-0.5, -0.25]:
   * - CLIP: outside -> PRUNED!
   * - EXTEND: clamps to (0, 0) (bright!) -> NOT PRUNED! */
  EXPECT_TRUE(grid.query_uv_bbox(-0.5f, -0.25f, -0.5f, -0.25f, INTERPOLATION_LINEAR, EXTENSION_CLIP, false).prune);
  EXPECT_FALSE(grid.query_uv_bbox(-0.5f, -0.25f, -0.5f, -0.25f, INTERPOLATION_LINEAR, EXTENSION_EXTEND, false).prune);

  /* UV just outside CLIP:
   * - (-1.5/64 -> texel -2): CLOSEST (+-1 -> [-3..-1]) PRUNED; LINEAR (+-2 -> [-4..0]) NOT PRUNED!
   * - (-2.5/64 -> texel -3): LINEAR (+-2 -> [-5..-1]) PRUNED; CUBIC (+-3 -> [-6..0]) NOT PRUNED! */
  const float u_neg2 = -1.5f / float(W);
  const float u_neg3 = -2.5f / float(W);
  EXPECT_TRUE(grid.query_uv_bbox(u_neg2, u_neg2, u_neg2, u_neg2, INTERPOLATION_CLOSEST, EXTENSION_CLIP, false).prune);
  EXPECT_FALSE(grid.query_uv_bbox(u_neg2, u_neg2, u_neg2, u_neg2, INTERPOLATION_LINEAR, EXTENSION_CLIP, false).prune);
  EXPECT_TRUE(grid.query_uv_bbox(u_neg3, u_neg3, u_neg3, u_neg3, INTERPOLATION_LINEAR, EXTENSION_CLIP, false).prune);
  EXPECT_FALSE(grid.query_uv_bbox(u_neg3, u_neg3, u_neg3, u_neg3, INTERPOLATION_CUBIC, EXTENSION_CLIP, false).prune);

  /* REPEAT wrap across right border: texel 63 (+-1 pad -> [62..64] wraps to 0!) -> NOT PRUNED! */
  const float u63 = 63.5f / float(W);
  EXPECT_FALSE(grid.query_uv_bbox(u63, u63, u63, u63, INTERPOLATION_LINEAR, EXTENSION_REPEAT, false).prune);
  /* REPEAT wrapping full span u in [0, 1.2] -> covers full image -> NOT PRUNED! */
  EXPECT_FALSE(grid.query_uv_bbox(0.0f, 1.2f, 0.0f, 0.1f, INTERPOLATION_LINEAR, EXTENSION_REPEAT, false).prune);

  /* MIRROR: texel -1 mirrors to 0 (bright!), while texel 63 mirrors to 63 (block 3,3 = black!). */
  const float u_m1 = -0.5f / float(W);
  EXPECT_FALSE(grid.query_uv_bbox(u_m1, u_m1, u_m1, u_m1, INTERPOLATION_LINEAR, EXTENSION_MIRROR, false).prune);
  EXPECT_TRUE(grid.query_uv_bbox(u63, u63, u63, u63, INTERPOLATION_LINEAR, EXTENSION_MIRROR, false).prune);
  /* MIRROR UV in [1.9, 1.99] mirrors to [0.01, 0.1] (block 0,0 = bright!) -> NOT PRUNED! */
  EXPECT_FALSE(grid.query_uv_bbox(1.9f, 1.99f, 0.0f, 0.05f, INTERPOLATION_LINEAR, EXTENSION_MIRROR, false).prune);
}

TEST(BevelEmissiveGridTest, DataFormatsNonFiniteSafetyAvgLumaFloorAndInvertFac)
{
  const int W = 32;
  const int H = 32;

  /* 1. BYTE 1-channel with a single bright hot-spot pixel: verify avg_luma floor >= 1e-4*max. */
  {
    vector<uint8_t> px(W * H, 0);
    px[0] = 255;
    ImageManager::BevelFullHostImageView view;
    view.pixels = px.data();
    view.width = W;
    view.height = H;
    view.data_type = IMAGE_DATA_TYPE_BYTE;
    view.is_srgb = true;

    BevelEmissiveGrid grid;
    ASSERT_TRUE(grid.build(view, BEVEL_EMISSIVE_CHANNEL_RGB));
    const BevelEmissiveQueryResult q_full = grid.query_uv_bbox(
        0.0f, 1.0f, 0.0f, 1.0f, INTERPOLATION_LINEAR, EXTENSION_REPEAT, false);
    EXPECT_FALSE(q_full.prune);
    EXPECT_GE(q_full.energy_scale, 1e-4f * q_full.max_val);

    /* Far corner block (1,1) is strictly black -> pruned. */
    const BevelEmissiveQueryResult q_blk11 = grid.query_uv_bbox(
        0.7f, 0.8f, 0.7f, 0.8f, INTERPOLATION_LINEAR, EXTENSION_CLIP, false);
    EXPECT_TRUE(q_blk11.prune);
  }

  /* 2. HALF4 with HDR pixel + zero region. */
  {
    vector<half4> px(W * H, {float_to_half(0.0f), float_to_half(0.0f), float_to_half(0.0f), float_to_half(1.0f)});
    px[0] = {float_to_half(10.0f), float_to_half(10.0f), float_to_half(10.0f), float_to_half(1.0f)};
    ImageManager::BevelFullHostImageView view;
    view.pixels = px.data();
    view.width = W;
    view.height = H;
    view.data_type = IMAGE_DATA_TYPE_HALF4;
    view.is_srgb = false;

    BevelEmissiveGrid grid;
    ASSERT_TRUE(grid.build(view, BEVEL_EMISSIVE_CHANNEL_RGB));
    const BevelEmissiveQueryResult q_hot = grid.query_uv_bbox(
        0.0f, 0.1f, 0.0f, 0.1f, INTERPOLATION_LINEAR, EXTENSION_CLIP, false);
    EXPECT_FALSE(q_hot.prune);
    EXPECT_GT(q_hot.energy_scale, 0.0f);
    EXPECT_TRUE(grid.query_uv_bbox(0.7f, 0.8f, 0.7f, 0.8f, INTERPOLATION_LINEAR, EXTENSION_CLIP, false).prune);
  }

  /* 3. FLOAT4 with NaN pixel: must NEVER prune and must return finite energy_scale. */
  {
    vector<float4> px(W * H, make_float4(0.0f, 0.0f, 0.0f, 1.0f));
    px[0] = make_float4(std::numeric_limits<float>::quiet_NaN(), 0.0f, 0.0f, 1.0f);
    ImageManager::BevelFullHostImageView view;
    view.pixels = px.data();
    view.width = W;
    view.height = H;
    view.data_type = IMAGE_DATA_TYPE_FLOAT4;
    view.is_srgb = false;

    BevelEmissiveGrid grid;
    ASSERT_TRUE(grid.build(view, BEVEL_EMISSIVE_CHANNEL_RGB));
    const BevelEmissiveQueryResult q_nan = grid.query_uv_bbox(
        0.0f, 0.1f, 0.0f, 0.1f, INTERPOLATION_LINEAR, EXTENSION_CLIP, false);
    EXPECT_FALSE(q_nan.prune);
    EXPECT_TRUE(std::isfinite(q_nan.energy_scale));
  }

  /* 4. BYTE4 sRGB invert_fac: exact white (255,255,255) must have min_val == 1.0 and prune! */
  {
    vector<uchar4> px(W * H, make_uchar4(255, 255, 255, 255));
    /* Bottom-left block (0,0) has one dark texel -> NOT pruned under invert_fac. */
    px[0] = make_uchar4(0, 0, 0, 255);
    ImageManager::BevelFullHostImageView view;
    view.pixels = px.data();
    view.width = W;
    view.height = H;
    view.data_type = IMAGE_DATA_TYPE_BYTE4;
    view.is_srgb = true;

    BevelEmissiveGrid grid;
    ASSERT_TRUE(grid.build(view, BEVEL_EMISSIVE_CHANNEL_LUMA));
    EXPECT_FALSE(grid.query_uv_bbox(0.05f, 0.15f, 0.05f, 0.15f, INTERPOLATION_LINEAR, EXTENSION_EXTEND, true).prune);
    EXPECT_TRUE(grid.query_uv_bbox(0.7f, 0.8f, 0.7f, 0.8f, INTERPOLATION_LINEAR, EXTENSION_EXTEND, true).prune);
    /* Under CLIP outside [0,1], outside texels are 0 -> invert_fac must NOT prune! */
    EXPECT_FALSE(grid.query_uv_bbox(-0.5f, -0.25f, -0.5f, -0.25f, INTERPOLATION_LINEAR, EXTENSION_CLIP, true).prune);
  }
}

/* --- 3. Sentinel vs 0-Surviving Pruning & Stock Mode 0-Pruning ---------------------------- */

TEST_F(BevelEmissivePruneTest, NeedsSentinelVsZeroSurvivingAndStockIdentity)
{
  const int W = 64;
  const int H = 64;
  /* 100%-black image. */
  vector<uchar4> all_black(W * H, make_uchar4(0, 0, 0, 255));

  /* Case A: PrincipledBsdf (needs_sentinel == false) + 100%-black texture -> 0 surviving tris,
   * omitted cleanly from LightTree. */
  {
    ImageParams params;
    params.colorspace = u_colorspace_srgb;
    ImageHandle handle = scene->image_manager->add_image(
        make_unique<TestMemoryByte4Loader>(W, H, all_black, "all_black_principled"), params, true);

    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = g->create_node<ImageTextureNode>();
    img->handle = handle;
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_strength(5.0f);
    g->connect(img->output("Color"), p->input("Emission Color"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    Object *obj = add_strip_mesh(sh, 16);

    Progress progress;
    scene->image_manager->device_update(device_cpu.get(), scene.get(), progress);

    BevelEmissivePruneData prune;
    bevel_emissive_build_prune_data(scene.get(), &scene->dscene, prune);
    const BevelEmissiveMeshPrune *mp = prune.for_object(obj->index);
    ASSERT_NE(mp, nullptr);
    EXPECT_FALSE(mp->needs_sentinel);
    EXPECT_EQ(mp->surviving_tris, 0u);
    EXPECT_EQ(mp->pruned_tris, 16u);

    /* LightTree omits the 0-surviving non-sentinel mesh cleanly. */
    scene->dscene.data.integrator.num_lights = 0;
    scene->dscene.data.integrator.num_distant_lights = 0;
    LightTree tree(scene.get(), &scene->dscene, progress, 8, &prune);
    LightTreeNode *root = tree.build(scene.get(), &scene->dscene);
    EXPECT_EQ(root, nullptr);
    EXPECT_EQ(tree.num_emitters(), 0u);

    /* Stock mode (`emissive_prune == nullptr`): 0 triangles pruned -> all 16 triangles present! */
    LightTree stock_tree(scene.get(), &scene->dscene, progress, 8, nullptr);
    LightTreeNode *stock_root = stock_tree.build(scene.get(), &scene->dscene);
    ASSERT_NE(stock_root, nullptr);
    EXPECT_EQ(stock_tree.num_emitters(), 17u); /* 16 triangles + 1 mesh emitter */
  }

  /* Case B: Standalone EmissionNode (needs_sentinel == true) + 100%-black texture -> keeps 1
   * sentinel triangle (`surviving_tris == 1`) so `triangle_to_tree` stays valid & in-bounds! */
  {
    scene.reset();
    scene = make_unique<Scene>(scene_params, device_cpu.get());
    scene->default_light->id = 0;
    scene->default_surface->id = 1;
    scene->default_background->id = 2;
    scene->integrator->set_bevel_enabled(true);
    scene->integrator->set_use_light_tree(true);

    ImageParams params;
    params.colorspace = u_colorspace_srgb;
    ImageHandle handle = scene->image_manager->add_image(
        make_unique<TestMemoryByte4Loader>(W, H, all_black, "all_black_emission"), params, true);

    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = g->create_node<ImageTextureNode>();
    img->handle = handle;
    EmissionNode *em = g->create_node<EmissionNode>();
    em->set_strength(10.0f);
    g->connect(img->output("Color"), em->input("Color"));
    g->connect(em->output("Emission"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    Object *obj = add_strip_mesh(sh, 16);

    Progress progress;
    scene->image_manager->device_update(device_cpu.get(), scene.get(), progress);

    BevelEmissivePruneData prune;
    bevel_emissive_build_prune_data(scene.get(), &scene->dscene, prune);
    const BevelEmissiveMeshPrune *mp = prune.for_object(obj->index);
    ASSERT_NE(mp, nullptr);
    EXPECT_TRUE(mp->needs_sentinel);
    EXPECT_EQ(mp->surviving_tris, 1u);
    EXPECT_EQ(mp->pruned_tris, 15u);
    EXPECT_EQ(mp->first_surviving_tri, 0);
    EXPECT_EQ(mp->tri_active[0], 1u);

    /* Run full `LightManager::device_update` with Light Tree enabled and verify `triangle_to_tree`
     * points every pruned triangle to the sentinel emitter index (in-bounds, zero OOB). */
    scene->dscene.data.kernel_features |= KERNEL_FEATURE_LIGHT_TREE;
    scene->light_manager->tag_update(scene.get(), LightManager::UPDATE_ALL);
    scene->light_manager->device_update(device_cpu.get(), &scene->dscene, scene.get(), progress);

    ASSERT_EQ(scene->dscene.light_tree_emitters.size(), 2u); /* 1 sentinel tri + 1 mesh emitter */
    ASSERT_EQ(scene->dscene.triangle_to_tree.size(), 16u);
    const uint lookup_offset = scene->dscene.object_lookup_offset[obj->index];
    const uint sentinel_emitter = scene->dscene.triangle_to_tree[lookup_offset];
    EXPECT_LT(sentinel_emitter, scene->dscene.light_tree_emitters.size());
    for (int t = 0; t < 16; t++) {
      EXPECT_EQ(scene->dscene.triangle_to_tree[lookup_offset + t], sentinel_emitter);
    }

    /* Stock mode (`bevel_enabled = false`): 0 triangles pruned -> all 16 triangles in Light Tree! */
    scene->integrator->set_bevel_enabled(false);
    scene->light_manager->tag_update(scene.get(), LightManager::UPDATE_ALL);
    scene->light_manager->device_update(device_cpu.get(), &scene->dscene, scene.get(), progress);
    EXPECT_EQ(scene->dscene.light_tree_emitters.size(), 17u); /* 16 triangles + 1 mesh emitter */
  }

  /* Case C: 90%-black / 10%-bright texture on a 40-triangle strip mesh -> prunes >= 80% in both
   * LightTree (with luminance-weighted energy) and LightDistribution (with exact geometric area).
   */
  {
    scene.reset();
    scene = make_unique<Scene>(scene_params, device_cpu.get());
    scene->default_light->id = 0;
    scene->default_surface->id = 1;
    scene->default_background->id = 2;
    scene->integrator->set_bevel_enabled(true);
    scene->integrator->set_use_light_tree(false);

    /* Bright only in the last 16 columns (x in [112..127] of 128 -> 12.5% bright, 87.5% black). */
    const int PW = 128;
    const int PH = 32;
    vector<uchar4> partial_px(PW * PH, make_uchar4(0, 0, 0, 255));
    for (int y = 0; y < PH; y++) {
      for (int x = 112; x < PW; x++) {
        partial_px[y * PW + x] = make_uchar4(255, 255, 255, 255);
      }
    }

    ImageParams params;
    params.colorspace = u_colorspace_srgb;
    params.extension = EXTENSION_CLIP;
    ImageHandle handle = scene->image_manager->add_image(
        make_unique<TestMemoryByte4Loader>(PW, PH, partial_px, "partial_principled"),
        params,
        true);

    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    ImageTextureNode *img = g->create_node<ImageTextureNode>();
    img->set_extension(EXTENSION_CLIP);
    img->handle = handle;
    PrincipledBsdfNode *p = g->create_node<PrincipledBsdfNode>();
    p->set_emission_strength(10.0f);
    g->connect(img->output("Color"), p->input("Emission Color"));
    g->connect(p->output("BSDF"), g->output()->input("Surface"));

    Shader *sh = finalize_shader(std::move(g));
    add_strip_mesh(sh, 40);

    Progress progress;
    scene->image_manager->device_update(device_cpu.get(), scene.get(), progress);

    /* Distribution mode (`use_light_tree = false`): prunes >= 80% triangles, keeps exact area! */
    scene->dscene.data.kernel_features &= ~KERNEL_FEATURE_LIGHT_TREE;
    scene->light_manager->tag_update(scene.get(), LightManager::UPDATE_ALL);
    scene->light_manager->device_update(device_cpu.get(), &scene->dscene, scene.get(), progress);

    const int bevel_dist_count = scene->dscene.data.integrator.num_distribution;
    EXPECT_GT(bevel_dist_count, 0);
    EXPECT_LE(bevel_dist_count, 8); /* >= 80% of 40 triangles pruned */

    /* Each triangle has exact geometric area = 0.5 * (0.5 / 40) * 0.5 = 1 / 320. */
    const float expected_single_tri_area = 0.5f * (0.5f / 40.0f) * 0.5f;
    const float expected_pdf = 1.0f / (float(bevel_dist_count) * expected_single_tri_area);
    EXPECT_NEAR(scene->dscene.data.integrator.distribution_pdf_triangles,
                expected_pdf,
                expected_pdf * 1e-4f);

    /* LightTree mode: same surviving triangle count. */
    scene->integrator->set_use_light_tree(true);
    scene->dscene.data.kernel_features |= KERNEL_FEATURE_LIGHT_TREE;
    scene->light_manager->tag_update(scene.get(), LightManager::UPDATE_ALL);
    scene->light_manager->device_update(device_cpu.get(), &scene->dscene, scene.get(), progress);
    EXPECT_EQ(int(scene->dscene.light_tree_emitters.size()), bevel_dist_count + 1);
  }
}

CCL_NAMESPACE_END
