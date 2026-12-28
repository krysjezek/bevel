/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-VOL-FAST -- Unit tests for compact `ShaderDataVolumeStorage` sizing/alignment,
 * `bevel_vol_pack_extinction` / `bevel_vol_unpack_extinction` (exact FP32 scalar + RGB9E5 +
 * dynamic range / negative / NaN rejection), and host-side constant volume extinction extraction
 * in `ShaderManager::device_update_common()`. */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include "device/device.h"

#include "kernel/bevel_shader_flags.h"
#include "kernel/types.h"

#include "scene/camera.h"
#include "scene/integrator.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "util/colorspace.h"
#include "util/math.h"
#include "util/param.h"
#include "util/profiling.h"
#include "util/progress.h"
#include "util/stats.h"
#include "util/thread.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

/* --- ShaderDataVolumeStorage Size & Alignment Invariants --------------------------------- */

TEST(BevelVolFastLayout, ShaderDataVolumeStorageSizeAndAlignment)
{
  static_assert(MAX_CLOSURE >= MAX_VOLUME_CLOSURE, "MAX_CLOSURE must be >= MAX_VOLUME_CLOSURE");
  EXPECT_GE(MAX_CLOSURE, MAX_VOLUME_CLOSURE);
  EXPECT_EQ(MAX_VOLUME_CLOSURE, 8);
  EXPECT_EQ(SHADER_DATA_ALIGNMENT, 16);

  /* Mirror the GPU-only `ShaderDataVolumeStorage` definition in `kernel/types.h` and verify
   * exact size, alignment, closure capacity, and per-thread local-memory savings. */
  struct ccl_align(SHADER_DATA_ALIGNMENT) VolumeStorageCheck {
    char pad[sizeof(ShaderData) - sizeof(ShaderClosure) * (MAX_CLOSURE - MAX_VOLUME_CLOSURE)];
  };

  const size_t expected_size = sizeof(ShaderData) -
                               sizeof(ShaderClosure) * (MAX_CLOSURE - MAX_VOLUME_CLOSURE);
  EXPECT_EQ(sizeof(VolumeStorageCheck), expected_size);
  EXPECT_EQ(alignof(VolumeStorageCheck), size_t(16));
  EXPECT_EQ(alignof(VolumeStorageCheck), alignof(ShaderData));

  /* Must hold all header fields plus `MAX_VOLUME_CLOSURE` slots with zero overflow. */
  const size_t required_bytes = offsetof(ShaderData, closure) +
                                sizeof(ShaderClosure) * MAX_VOLUME_CLOSURE;
  EXPECT_LE(required_bytes, sizeof(VolumeStorageCheck));

  /* At default `MAX_CLOSURE = 64` (and `sizeof(ShaderClosure) = 80`), saves 4,480 B/thread. */
  const size_t saved_bytes = sizeof(ShaderData) - sizeof(VolumeStorageCheck);
  EXPECT_EQ(saved_bytes, sizeof(ShaderClosure) * (MAX_CLOSURE - MAX_VOLUME_CLOSURE));
  if (MAX_CLOSURE == 64 && sizeof(ShaderClosure) == 80) {
    EXPECT_EQ(saved_bytes, size_t(4480));
  }
}

/* --- Constant Volume Extinction Pack / Unpack (Scalar FP32 & RGB9E5) --------------------- */

TEST(BevelVolFastPack, FlagBitsDisjointAndScalarBitExact)
{
  EXPECT_EQ(BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_SCALAR, (1u << 6u));
  EXPECT_EQ(BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_RGB, (1u << 7u));
  EXPECT_EQ(BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_MASK &
                (BEVEL_SHADER_FLAG_ARCH_GLASS | BEVEL_SHADER_FLAG_ROUGH_GLASS |
                 BEVEL_SHADER_FLAG_ROUND_EDGES),
            0u);

  const float scalar_values[] = {0.0f, -0.0f, 1e-4f, 0.25f, 12.5f, 1000.0f, 100000.0f};
  for (const float v : scalar_values) {
    uint16_t flag = BEVEL_SHADER_FLAG_NONE;
    int packed = 0;
    const float3 sigma = make_float3(v, v, v);
    ASSERT_TRUE(bevel_vol_pack_extinction(sigma, &flag, &packed)) << "v=" << v;
    EXPECT_EQ(flag, BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_SCALAR);

    const float3 unpacked = bevel_vol_unpack_extinction(flag, packed);
    const float expected = (v == 0.0f) ? 0.0f : v;
    EXPECT_EQ(__float_as_uint(unpacked.x), __float_as_uint(expected));
    EXPECT_EQ(__float_as_uint(unpacked.y), __float_as_uint(expected));
    EXPECT_EQ(__float_as_uint(unpacked.z), __float_as_uint(expected));
  }
}

TEST(BevelVolFastPack, Rgb9e5ColoredWaterAndFogWithinTolerance)
{
  const float3 colored_samples[] = {
      make_float3(0.35f, 0.12f, 0.08f),   /* tinted water */
      make_float3(0.8f, 0.6f, 0.5f),      /* warm fog */
      make_float3(1.2f, 0.9f, 0.7f),      /* dense colored smoke */
      make_float3(0.05f, 0.04f, 0.025f),  /* light mist */
      make_float3(25.0f, 18.0f, 12.0f),   /* optically thick absorption */
      make_float3(1.9999f, 1.0f, 0.5f),   /* rounding-overflow exponent bump boundary */
      make_float3(1.80f, 1.64f, 1.68f),   /* principled volume tinted extinction */
      make_float3(0.5f, 0.0f, 0.25f),     /* exact zero channel */
  };

  for (const float3 &sigma : colored_samples) {
    uint16_t flag = BEVEL_SHADER_FLAG_NONE;
    int packed = 0;
    ASSERT_TRUE(bevel_vol_pack_extinction(sigma, &flag, &packed))
        << "sigma=(" << sigma.x << "," << sigma.y << "," << sigma.z << ")";
    EXPECT_EQ(flag, BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_RGB);

    const float3 unpacked = bevel_vol_unpack_extinction(flag, packed);
    EXPECT_LE(fabsf(unpacked.x - sigma.x), 0.002f * fmaxf(sigma.x, 1e-4f));
    EXPECT_LE(fabsf(unpacked.y - sigma.y), 0.002f * fmaxf(sigma.y, 1e-4f));
    EXPECT_LE(fabsf(unpacked.z - sigma.z), 0.002f * fmaxf(sigma.z, 1e-4f));
  }
}

TEST(BevelVolFastPack, RejectsExtremeHdrDynamicRangeNegativeAndNonFinite)
{
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();

  const float3 rejected_samples[] = {
      /* Extreme cross-channel dynamic range: secondary channel quantization > 0.2%. */
      make_float3(100.0f, 0.01f, 0.01f),
      make_float3(10.0f, 0.001f, 0.001f),
      /* Above RGB9E5 maximum (65408.0f) for non-scalar RGB. */
      make_float3(100000.0f, 1.0f, 1.0f),
      make_float3(70000.0f, 65000.0f, 60000.0f),
      /* Negative channels. */
      make_float3(-0.1f, 0.5f, 0.5f),
      make_float3(0.5f, -1e-5f, 0.5f),
      make_float3(-1.0f, -1.0f, -1.0f),
      /* NaN and Inf. */
      make_float3(qnan, 0.5f, 0.5f),
      make_float3(qnan, qnan, qnan),
      make_float3(inf, 0.5f, 0.5f),
      make_float3(inf, inf, inf),
      make_float3(-inf, 0.5f, 0.5f),
  };

  for (const float3 &sigma : rejected_samples) {
    uint16_t flag = BEVEL_SHADER_FLAG_ARCH_GLASS;
    int packed = 12345;
    EXPECT_FALSE(bevel_vol_pack_extinction(sigma, &flag, &packed))
        << "sigma=(" << sigma.x << "," << sigma.y << "," << sigma.z << ")";
    EXPECT_EQ(flag, BEVEL_SHADER_FLAG_NONE);
    EXPECT_EQ(packed, 0);
  }
}

/* --- Host Volume Graph Extractor Tests (via ShaderManager::device_update_common) --------- */

namespace {

class BevelVolFastShaderTest : public testing::Test {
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

  Shader *add_volume_shader(unique_ptr<ShaderGraph> &&graph)
  {
    Shader *shader = scene->create_node<Shader>();
    shader->set_graph(std::move(graph));
    shader->tag_update(scene.get());
    shader->tag_used(scene.get());
    Mesh *mesh = scene->create_node<Mesh>();
    array<Node *> used;
    used.push_back_slow(shader);
    mesh->set_used_shaders(used);
    Object *obj = scene->create_node<Object>();
    obj->set_geometry(mesh);
    return shader;
  }

  void update_shaders()
  {
    scene->shader_manager->device_update_pre(
        device_cpu.get(), &scene->dscene, scene.get(), progress);
    scene->shader_manager->device_update_post(
        device_cpu.get(), &scene->dscene, scene.get(), progress);
  }

  KernelShader get_kshader(const Shader *shader) const
  {
    return scene->dscene.shaders.data()[shader->id];
  }
};

}  // namespace

TEST_F(BevelVolFastShaderTest, ExtractsAllSupportedHomogeneousVolumeNodes)
{
  init_scene(/*bevel_enabled=*/true);

  /* 1. AbsorptionVolumeNode (neutral scalar): (1 - 0.2) * 2.5 = 2.0. */
  Shader *sh_abs_scalar = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *abs = g->create_node<AbsorptionVolumeNode>();
    abs->set_color(make_float3(0.2f, 0.2f, 0.2f));
    abs->set_density(2.5f);
    g->connect(abs->output("Volume"), g->output()->input("Volume"));
    sh_abs_scalar = add_volume_shader(std::move(g));
  }

  /* 2. AbsorptionVolumeNode (colored RGB9E5): (1 - (0.65, 0.88, 0.92)) * 1.0 = (0.35, 0.12, 0.08).
   */
  Shader *sh_abs_rgb = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *abs = g->create_node<AbsorptionVolumeNode>();
    abs->set_color(make_float3(0.65f, 0.88f, 0.92f));
    abs->set_density(1.0f);
    g->connect(abs->output("Volume"), g->output()->input("Volume"));
    sh_abs_rgb = add_volume_shader(std::move(g));
  }

  /* 3. ScatterVolumeNode (neutral scalar): 0.5 * 3.0 = 1.5. */
  Shader *sh_scat_scalar = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *scat = g->create_node<ScatterVolumeNode>();
    scat->set_color(make_float3(0.5f, 0.5f, 0.5f));
    scat->set_density(3.0f);
    g->connect(scat->output("Volume"), g->output()->input("Volume"));
    sh_scat_scalar = add_volume_shader(std::move(g));
  }

  /* 4. ScatterVolumeNode (colored RGB9E5): (0.8, 0.6, 0.5) * 2.0 = (1.6, 1.2, 1.0). */
  Shader *sh_scat_rgb = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *scat = g->create_node<ScatterVolumeNode>();
    scat->set_color(make_float3(0.8f, 0.6f, 0.5f));
    scat->set_density(2.0f);
    g->connect(scat->output("Volume"), g->output()->input("Volume"));
    sh_scat_rgb = add_volume_shader(std::move(g));
  }

  /* 5. VolumeCoefficientsNode: scatter(0.5, 0.3, 0.2) + absorption(0.3, 0.3, 0.2) = (0.8, 0.6,
   * 0.4). */
  Shader *sh_coeffs = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *vc = g->create_node<VolumeCoefficientsNode>();
    vc->set_scatter_coeffs(make_float3(0.5f, 0.3f, 0.2f));
    vc->set_absorption_coeffs(make_float3(0.3f, 0.3f, 0.2f));
    g->connect(vc->output("Volume"), g->output()->input("Volume"));
    sh_coeffs = add_volume_shader(std::move(g));
  }

  /* 6. PrincipledVolumeNode (default density_attribute="density", unused in scene):
   * color=(0.5, 0.5, 0.5), absorption_color=(0, 0, 0), density=1.5 -> sigma_t=(1.5, 1.5, 1.5). */
  Shader *sh_principled_scalar = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *pv = g->create_node<PrincipledVolumeNode>();
    pv->set_color(make_float3(0.5f, 0.5f, 0.5f));
    pv->set_absorption_color(zero_float3());
    pv->set_density(1.5f);
    g->connect(pv->output("Volume"), g->output()->input("Volume"));
    sh_principled_scalar = add_volume_shader(std::move(g));
  }

  /* 7. PrincipledVolumeNode (colored, empty density_attribute):
   * color=(0.8, 0.4, 0.2), absorption_color=(0.25, 0.09, 0.04) -> sqrt=(0.5, 0.3, 0.2),
   * absorption=(0.2*0.5, 0.6*0.7, 0.8*0.8)=(0.10, 0.42, 0.64),
   * sigma_t = (color + absorption) * 2.0 = (1.80, 1.64, 1.68). */
  Shader *sh_principled_rgb = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *pv = g->create_node<PrincipledVolumeNode>();
    pv->set_density_attribute(ustring());
    pv->set_color(make_float3(0.8f, 0.4f, 0.2f));
    pv->set_absorption_color(make_float3(0.25f, 0.09f, 0.04f));
    pv->set_density(2.0f);
    g->connect(pv->output("Volume"), g->output()->input("Volume"));
    sh_principled_rgb = add_volume_shader(std::move(g));
  }

  /* 8. EmissionNode -> zero extinction (SCALAR 0.0f). */
  Shader *sh_emission = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *em = g->create_node<EmissionNode>();
    em->set_color(make_float3(1.0f, 0.5f, 0.2f));
    em->set_strength(5.0f);
    g->connect(em->output("Emission"), g->output()->input("Volume"));
    sh_emission = add_volume_shader(std::move(g));
  }

  /* 9. AddClosureNode: Absorption(color=0.5, density=1.0 -> 0.5) + Scatter(color=0.5, density=3.0
   * -> 1.5) = 2.0. */
  Shader *sh_add = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *abs = g->create_node<AbsorptionVolumeNode>();
    abs->set_color(make_float3(0.5f, 0.5f, 0.5f));
    abs->set_density(1.0f);
    auto *scat = g->create_node<ScatterVolumeNode>();
    scat->set_color(make_float3(0.5f, 0.5f, 0.5f));
    scat->set_density(3.0f);
    auto *add = g->create_node<AddClosureNode>();
    g->connect(abs->output("Volume"), add->input("Closure1"));
    g->connect(scat->output("Volume"), add->input("Closure2"));
    g->connect(add->output("Closure"), g->output()->input("Volume"));
    sh_add = add_volume_shader(std::move(g));
  }

  /* 10. MixClosureNode (fac=0.25): 0.75 * Absorption(color=0, density=4.0 -> 4.0) +
   * 0.25 * Scatter(color=1, density=8.0 -> 8.0) = 5.0. */
  Shader *sh_mix = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *abs = g->create_node<AbsorptionVolumeNode>();
    abs->set_color(zero_float3());
    abs->set_density(4.0f);
    auto *scat = g->create_node<ScatterVolumeNode>();
    scat->set_color(one_float3());
    scat->set_density(8.0f);
    auto *mix = g->create_node<MixClosureNode>();
    mix->set_fac(0.25f);
    g->connect(abs->output("Volume"), mix->input("Closure1"));
    g->connect(scat->output("Volume"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Volume"));
    sh_mix = add_volume_shader(std::move(g));
  }

  update_shaders();

  auto expect_scalar = [&](const Shader *sh, const float expected) {
    const KernelShader ks = get_kshader(sh);
    const uint16_t flags = bevel_shader_unpack_flags(static_cast<uint32_t>(ks.pad2));
    EXPECT_EQ(flags & BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_MASK,
              BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_SCALAR);
    const float3 unpacked = bevel_vol_unpack_extinction(flags, ks.pad3);
    EXPECT_EQ(__float_as_uint(unpacked.x), __float_as_uint(expected));
    EXPECT_EQ(__float_as_uint(unpacked.y), __float_as_uint(expected));
    EXPECT_EQ(__float_as_uint(unpacked.z), __float_as_uint(expected));
  };

  auto expect_rgb = [&](const Shader *sh, const float3 expected) {
    const KernelShader ks = get_kshader(sh);
    const uint16_t flags = bevel_shader_unpack_flags(static_cast<uint32_t>(ks.pad2));
    EXPECT_EQ(flags & BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_MASK,
              BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_RGB);
    const float3 unpacked = bevel_vol_unpack_extinction(flags, ks.pad3);
    EXPECT_LE(fabsf(unpacked.x - expected.x), 0.002f * fmaxf(expected.x, 1e-4f));
    EXPECT_LE(fabsf(unpacked.y - expected.y), 0.002f * fmaxf(expected.y, 1e-4f));
    EXPECT_LE(fabsf(unpacked.z - expected.z), 0.002f * fmaxf(expected.z, 1e-4f));
  };

  expect_scalar(sh_abs_scalar, 2.0f);
  expect_rgb(sh_abs_rgb, make_float3(0.35f, 0.12f, 0.08f));
  expect_scalar(sh_scat_scalar, 1.5f);
  expect_rgb(sh_scat_rgb, make_float3(1.6f, 1.2f, 1.0f));
  expect_rgb(sh_coeffs, make_float3(0.8f, 0.6f, 0.4f));
  expect_scalar(sh_principled_scalar, 1.5f);
  expect_rgb(sh_principled_rgb, make_float3(1.80f, 1.64f, 1.68f));
  expect_scalar(sh_emission, 0.0f);
  expect_scalar(sh_add, 2.0f);
  expect_scalar(sh_mix, 5.0f);
}

TEST_F(BevelVolFastShaderTest, RejectsLinkedSpatialVaryingLightPathAndStockMode)
{
  init_scene(/*bevel_enabled=*/true);

  /* 1. Spatial-varying linked Density (NoiseTexture -> ScatterVolume.Density). */
  Shader *sh_noise_density = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *noise = g->create_node<NoiseTextureNode>();
    auto *scat = g->create_node<ScatterVolumeNode>();
    g->connect(noise->output("Fac"), scat->input("Density"));
    g->connect(scat->output("Volume"), g->output()->input("Volume"));
    sh_noise_density = add_volume_shader(std::move(g));
  }

  /* 2. Non-spatial linked Density (ObjectInfo.Random -> AbsorptionVolume.Density). */
  Shader *sh_objinfo_density = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *oi = g->create_node<ObjectInfoNode>();
    auto *abs = g->create_node<AbsorptionVolumeNode>();
    g->connect(oi->output("Random"), abs->input("Density"));
    g->connect(abs->output("Volume"), g->output()->input("Volume"));
    sh_objinfo_density = add_volume_shader(std::move(g));
  }

  /* 3. Linked MixClosure.Fac (ObjectInfo.Random -> MixClosure.Fac). */
  Shader *sh_linked_mix = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *oi = g->create_node<ObjectInfoNode>();
    auto *abs = g->create_node<AbsorptionVolumeNode>();
    auto *scat = g->create_node<ScatterVolumeNode>();
    auto *mix = g->create_node<MixClosureNode>();
    g->connect(oi->output("Random"), mix->input("Fac"));
    g->connect(abs->output("Volume"), mix->input("Closure1"));
    g->connect(scat->output("Volume"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Volume"));
    sh_linked_mix = add_volume_shader(std::move(g));
  }

  /* 4. Shader with LightPathNode -> must fall back to exact SVM. */
  Shader *sh_light_path = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *lp = g->create_node<LightPathNode>();
    auto *abs = g->create_node<AbsorptionVolumeNode>();
    auto *em = g->create_node<EmissionNode>();
    auto *mix = g->create_node<MixClosureNode>();
    g->connect(lp->output("Is Shadow Ray"), mix->input("Fac"));
    g->connect(abs->output("Volume"), mix->input("Closure1"));
    g->connect(em->output("Emission"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Volume"));
    sh_light_path = add_volume_shader(std::move(g));
  }

  /* 5. PrincipledVolumeNode when a scene object provides an object-level "density" attribute ->
   * conservatively rejected. */
  Shader *sh_principled_attr = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *pv = g->create_node<PrincipledVolumeNode>();
    pv->set_density_attribute(ustring("custom_density"));
    pv->set_density(1.0f);
    g->connect(pv->output("Volume"), g->output()->input("Volume"));
    sh_principled_attr = add_volume_shader(std::move(g));
    float density_val = 2.0f;
    scene->objects.back()->attributes.emplace_back(ustring("custom_density"), TypeFloat, 1, &density_val);
  }

  update_shaders();

  auto expect_rejected = [&](const Shader *sh) {
    const KernelShader ks = get_kshader(sh);
    const uint16_t flags = bevel_shader_unpack_flags(static_cast<uint32_t>(ks.pad2));
    EXPECT_EQ(flags & BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_MASK, 0u);
    EXPECT_EQ(ks.pad3, 0);
  };

  expect_rejected(sh_noise_density);
  expect_rejected(sh_objinfo_density);
  expect_rejected(sh_linked_mix);
  expect_rejected(sh_light_path);
  expect_rejected(sh_principled_attr);

  /* 6. Stock mode (`bevel_enabled = false`) leaves flags clear and `pad3 == 0` even for simple
   * constant homogeneous volumes. */
  scene.reset();
  device_cpu.reset();
  init_scene(/*bevel_enabled=*/false);
  Shader *sh_stock = nullptr;
  {
    auto g = make_unique<ShaderGraph>();
    auto *abs = g->create_node<AbsorptionVolumeNode>();
    abs->set_color(make_float3(0.2f, 0.2f, 0.2f));
    abs->set_density(2.0f);
    g->connect(abs->output("Volume"), g->output()->input("Volume"));
    sh_stock = add_volume_shader(std::move(g));
  }
  update_shaders();
  expect_rejected(sh_stock);
}

CCL_NAMESPACE_END
