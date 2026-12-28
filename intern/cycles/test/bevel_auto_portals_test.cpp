/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-AUTO-PORTALS -- Unit tests for 100% host-only automatic architectural glass sky
 * portals (`scene/bevel_auto_portals.{h,cpp}`). */

#include <algorithm>
#include <cmath>
#include <cstring>

#include <gtest/gtest.h>

#include "device/device.h"

#include "kernel/features.h"
#include "kernel/types.h"
#include "scene/shader.h"
#include "scene/background.h"
#include "scene/bevel_auto_portals.h"
#include "scene/camera.h"
#include "scene/integrator.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"

#include "util/colorspace.h"
#include "util/math.h"
#include "util/profiling.h"
#include "util/stats.h"
#include "util/transform.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr float kPi = 3.14159265358979323846f;

class BevelAutoPortalsTest : public testing::Test {
 protected:
  Stats stats;
  Profiler profiler;
  DeviceInfo device_info;
  unique_ptr<Device> device_cpu;
  SceneParams scene_params;
  unique_ptr<Scene> scene;

  void SetUp() override
  {
    ColorSpaceManager::init_fallback_config();
    device_cpu = Device::create(device_info, stats, profiler, true);
    scene = make_unique<Scene>(scene_params, device_cpu.get());

    scene->integrator->set_bevel_enabled(true);
    scene->integrator->set_bevel_auto_portals(true);
    scene->integrator->set_bevel_lt03_glass_shadows(true);

    /* Place camera at origin by default. */
    scene->camera->set_matrix(transform_identity());

    /* Add a contributing BackgroundLight + active sky world shader. */
    set_world_sky(make_float3(0.6f, 0.8f, 1.0f), 2.0f);
    add_background_light(one_float3());
  }

  void TearDown() override
  {
    scene.reset();
    device_cpu.reset();
  }

  void set_world_sky(const float3 color, const float strength)
  {
    Shader *bg_shader = scene->default_background;
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    BackgroundNode *bg_node = g->create_node<BackgroundNode>();
    bg_node->set_color(color);
    bg_node->set_strength(strength);
    g->connect(bg_node->output("Background"), g->output()->input("Surface"));
    bg_shader->set_graph(std::move(g));
    bg_shader->has_surface = true;
    bg_shader->estimate_emission();
    scene->background->set_use_shader(true);
    scene->background->set_shader(bg_shader);
    scene->background->set_visibility(PATH_RAY_VISIBILITY_ALL);
  }

  Object *add_background_light(const float3 strength)
  {
    BackgroundLight *bg_light = scene->create_node<BackgroundLight>();
    bg_light->set_strength(strength);
    bg_light->set_use_mis(true);
    Object *ob = scene->create_node<Object>();
    ob->set_geometry(bg_light);
    return ob;
  }

  Object *add_manual_portal(const float3 pos, const float size_u, const float size_v)
  {
    AreaLight *portal = scene->create_node<AreaLight>();
    portal->set_is_portal(true);
    portal->set_sizeu(size_u);
    portal->set_sizev(size_v);
    Object *ob = scene->create_node<Object>();
    ob->set_geometry(portal);
    ob->set_tfm(transform_translate(pos));
    return ob;
  }

  Shader *make_arch_glass_shader(const bool mark_flag = true)
  {
    Shader *shader = scene->create_node<Shader>();
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    GlassBsdfNode *glass = g->create_node<GlassBsdfNode>();
    glass->set_IOR(1.5f);
    glass->set_roughness(0.0f);
    g->connect(glass->output("BSDF"), g->output()->input("Surface"));
    shader->set_graph(std::move(g));
    shader->set_use_transparent_shadow(true);
    shader->has_surface = true;
    shader->bevel_is_arch_glass = mark_flag;
    shader->estimate_emission();
    return shader;
  }

  Shader *make_diffuse_shader()
  {
    Shader *shader = scene->create_node<Shader>();
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    DiffuseBsdfNode *diff = g->create_node<DiffuseBsdfNode>();
    g->connect(diff->output("BSDF"), g->output()->input("Surface"));
    shader->set_graph(std::move(g));
    shader->has_surface = true;
    shader->estimate_emission();
    return shader;
  }

  Shader *make_emissive_shader(const float3 color, const float strength)
  {
    Shader *shader = scene->create_node<Shader>();
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    EmissionNode *em = g->create_node<EmissionNode>();
    em->set_color(color);
    em->set_strength(strength);
    g->connect(em->output("Emission"), g->output()->input("Surface"));
    shader->set_graph(std::move(g));
    shader->has_surface = true;
    shader->estimate_emission();
    return shader;
  }

  /* Add a vertical rectangular quad centered at `center`, spanning `width` along X and `height`
   * along Z (normal +/-Y), optionally transformed by `tfm`. */
  Object *add_quad_xz(const float3 center,
                      const float width,
                      const float height,
                      Shader *shader,
                      const Transform &tfm = transform_identity(),
                      const bool apply_tfm = false)
  {
    Mesh *mesh = scene->create_node<Mesh>();
    array<Node *> used;
    used.push_back_slow(shader);
    mesh->set_used_shaders(used);

    mesh->resize_mesh(4, 2);
    packed_float3 *verts = mesh->get_position_for_write();
    const float hx = 0.5f * width;
    const float hz = 0.5f * height;
    verts[0] = center + make_float3(-hx, 0.0f, -hz);
    verts[1] = center + make_float3(+hx, 0.0f, -hz);
    verts[2] = center + make_float3(+hx, 0.0f, +hz);
    verts[3] = center + make_float3(-hx, 0.0f, +hz);

    int *tris = mesh->get_triangles().data();
    tris[0] = 0;
    tris[1] = 1;
    tris[2] = 2;
    tris[3] = 0;
    tris[4] = 2;
    tris[5] = 3;

    int *tri_shaders = mesh->get_shader().data();
    tri_shaders[0] = 0;
    tri_shaders[1] = 0;

    if (apply_tfm) {
      mesh->apply_transform(tfm, false);
      mesh->transform_applied = true;
    }
    mesh->compute_bounds();

    Object *ob = scene->create_node<Object>();
    ob->set_geometry(mesh);
    ob->set_tfm(tfm);
    ob->compute_bounds(false);
    return ob;
  }

  /* Add an axis-aligned solid box of dimensions (sx, sy, sz) centered at `center` (12 tris). */
  Object *add_box(const float3 center,
                  const float sx,
                  const float sy,
                  const float sz,
                  Shader *shader,
                  const Transform &tfm = transform_identity())
  {
    Mesh *mesh = scene->create_node<Mesh>();
    array<Node *> used;
    used.push_back_slow(shader);
    mesh->set_used_shaders(used);

    mesh->resize_mesh(8, 12);
    packed_float3 *verts = mesh->get_position_for_write();
    const float hx = 0.5f * sx;
    const float hy = 0.5f * sy;
    const float hz = 0.5f * sz;
    verts[0] = center + make_float3(-hx, -hy, -hz);
    verts[1] = center + make_float3(+hx, -hy, -hz);
    verts[2] = center + make_float3(+hx, +hy, -hz);
    verts[3] = center + make_float3(-hx, +hy, -hz);
    verts[4] = center + make_float3(-hx, -hy, +hz);
    verts[5] = center + make_float3(+hx, -hy, +hz);
    verts[6] = center + make_float3(+hx, +hy, +hz);
    verts[7] = center + make_float3(-hx, +hy, +hz);

    static const int kBoxTris[12][3] = {
        {0, 2, 1}, {0, 3, 2}, /* -Z */
        {4, 5, 6}, {4, 6, 7}, /* +Z */
        {0, 1, 5}, {0, 5, 4}, /* -Y */
        {2, 3, 7}, {2, 7, 6}, /* +Y */
        {0, 4, 7}, {0, 7, 3}, /* -X */
        {1, 2, 6}, {1, 6, 5}, /* +X */
    };
    int *tris = mesh->get_triangles().data();
    int *tri_shaders = mesh->get_shader().data();
    for (int t = 0; t < 12; ++t) {
      tris[t * 3 + 0] = kBoxTris[t][0];
      tris[t * 3 + 1] = kBoxTris[t][1];
      tris[t * 3 + 2] = kBoxTris[t][2];
      tri_shaders[t] = 0;
    }
    mesh->compute_bounds();

    Object *ob = scene->create_node<Object>();
    ob->set_geometry(mesh);
    ob->set_tfm(tfm);
    ob->compute_bounds(false);
    return ob;
  }

  /* Add a closed UV sphere centered at `center` with `radius`. */
  Object *add_uv_sphere(const float3 center,
                        const float radius,
                        const int segs,
                        const int rings,
                        Shader *shader)
  {
    Mesh *mesh = scene->create_node<Mesh>();
    array<Node *> used;
    used.push_back_slow(shader);
    mesh->set_used_shaders(used);

    vector<float3> pts;
    vector<int> idx;
    pts.push_back(center + make_float3(0.0f, 0.0f, +radius)); /* top pole = 0 */
    for (int r = 1; r < rings; ++r) {
      const float theta = kPi * static_cast<float>(r) / static_cast<float>(rings);
      const float st = std::sin(theta);
      const float ct = std::cos(theta);
      for (int s = 0; s < segs; ++s) {
        const float phi = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(segs);
        pts.push_back(center +
                      make_float3(radius * st * std::cos(phi), radius * st * std::sin(phi), radius * ct));
      }
    }
    const int bottom_idx = static_cast<int>(pts.size());
    pts.push_back(center + make_float3(0.0f, 0.0f, -radius));

    /* Top cap. */
    for (int s = 0; s < segs; ++s) {
      const int s_next = (s + 1) % segs;
      idx.push_back(0);
      idx.push_back(1 + s);
      idx.push_back(1 + s_next);
    }
    /* Middle rings. */
    for (int r = 0; r < rings - 2; ++r) {
      const int row0 = 1 + r * segs;
      const int row1 = 1 + (r + 1) * segs;
      for (int s = 0; s < segs; ++s) {
        const int s_next = (s + 1) % segs;
        idx.push_back(row0 + s);
        idx.push_back(row1 + s);
        idx.push_back(row1 + s_next);

        idx.push_back(row0 + s);
        idx.push_back(row1 + s_next);
        idx.push_back(row0 + s_next);
      }
    }
    /* Bottom cap. */
    const int last_row = 1 + (rings - 2) * segs;
    for (int s = 0; s < segs; ++s) {
      const int s_next = (s + 1) % segs;
      idx.push_back(bottom_idx);
      idx.push_back(last_row + s_next);
      idx.push_back(last_row + s);
    }

    const int ntris = static_cast<int>(idx.size() / 3);
    mesh->resize_mesh(static_cast<int>(pts.size()), ntris);
    packed_float3 *verts = mesh->get_position_for_write();
    for (size_t i = 0; i < pts.size(); ++i) {
      verts[i] = pts[i];
    }
    int *tris = mesh->get_triangles().data();
    int *tri_shaders = mesh->get_shader().data();
    for (int t = 0; t < ntris; ++t) {
      tris[t * 3 + 0] = idx[t * 3 + 0];
      tris[t * 3 + 1] = idx[t * 3 + 1];
      tris[t * 3 + 2] = idx[t * 3 + 2];
      tri_shaders[t] = 0;
    }
    mesh->compute_bounds();

    Object *ob = scene->create_node<Object>();
    ob->set_geometry(mesh);
    ob->compute_bounds(false);
    return ob;
  }

  /* Add an open cylindrical glass wall (no caps). */
  Object *add_cylinder(const float3 center,
                       const float radius,
                       const float height,
                       const int segs,
                       Shader *shader)
  {
    Mesh *mesh = scene->create_node<Mesh>();
    array<Node *> used;
    used.push_back_slow(shader);
    mesh->set_used_shaders(used);

    const float hz = 0.5f * height;
    mesh->resize_mesh(segs * 2, segs * 2);
    packed_float3 *verts = mesh->get_position_for_write();
    for (int s = 0; s < segs; ++s) {
      const float phi = 2.0f * kPi * static_cast<float>(s) / static_cast<float>(segs);
      const float x = radius * std::cos(phi);
      const float y = radius * std::sin(phi);
      verts[2 * s + 0] = center + make_float3(x, y, -hz);
      verts[2 * s + 1] = center + make_float3(x, y, +hz);
    }
    int *tris = mesh->get_triangles().data();
    int *tri_shaders = mesh->get_shader().data();
    for (int s = 0; s < segs; ++s) {
      const int s_next = (s + 1) % segs;
      const int b0 = 2 * s;
      const int t0 = 2 * s + 1;
      const int b1 = 2 * s_next;
      const int t1 = 2 * s_next + 1;
      tris[(2 * s + 0) * 3 + 0] = b0;
      tris[(2 * s + 0) * 3 + 1] = b1;
      tris[(2 * s + 0) * 3 + 2] = t1;
      tri_shaders[2 * s + 0] = 0;

      tris[(2 * s + 1) * 3 + 0] = b0;
      tris[(2 * s + 1) * 3 + 1] = t1;
      tris[(2 * s + 1) * 3 + 2] = t0;
      tri_shaders[2 * s + 1] = 0;
    }
    mesh->compute_bounds();

    Object *ob = scene->create_node<Object>();
    ob->set_geometry(mesh);
    ob->compute_bounds(false);
    return ob;
  }

  void expect_orthonormal_frame(const BevelAutoPortalRect &r)
  {
    EXPECT_NEAR(len(r.normal), 1.0f, 1e-4f);
    EXPECT_NEAR(len(r.axis_u), 1.0f, 1e-4f);
    EXPECT_NEAR(len(r.axis_v), 1.0f, 1e-4f);
    EXPECT_NEAR(dot(r.axis_u, r.axis_v), 0.0f, 1e-4f);
    EXPECT_NEAR(dot(r.axis_u, r.normal), 0.0f, 1e-4f);
    EXPECT_NEAR(dot(r.axis_v, r.normal), 0.0f, 1e-4f);
    EXPECT_NEAR(dot(cross(r.axis_u, r.axis_v), r.normal), 1.0f, 1e-4f);
    EXPECT_GT(r.len_u, 0.0f);
    EXPECT_GT(r.len_v, 0.0f);
    EXPECT_NEAR(r.area, r.len_u * r.len_v, 1e-4f);
  }
};

/* --------------------------------------------------------------------
 * 1. Arch-glass quad & thin-slab extraction (axis-aligned, rotated, and transformed).
 */

TEST_F(BevelAutoPortalsTest, ExtractsExactQuadAndRotatedThinSlab)
{
  Shader *glass = make_arch_glass_shader();
  /* Camera at (0, -2, 1.5), vertical window quad at y = +3, width = 2.4m, height = 1.6m. */
  scene->camera->set_matrix(transform_translate(0.0f, -2.0f, 1.5f));
  add_quad_xz(make_float3(0.5f, 3.0f, 1.5f), 2.4f, 1.6f, glass);

  EXPECT_TRUE(bevel_auto_portals_has_candidates(scene.get()));

  vector<BevelAutoPortalRect> portals;
  ASSERT_TRUE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  ASSERT_EQ(portals.size(), 1u);

  const BevelAutoPortalRect &p = portals[0];
  expect_orthonormal_frame(p);
  EXPECT_NEAR(p.center.x, 0.5f, 1e-4f);
  EXPECT_NEAR(p.center.y, 3.0f, 1e-4f);
  EXPECT_NEAR(p.center.z, 1.5f, 1e-4f);
  /* Oriented inward toward camera at y = -2 -> normal = (0, -1, 0). */
  EXPECT_NEAR(p.normal.x, 0.0f, 1e-4f);
  EXPECT_NEAR(p.normal.y, -1.0f, 1e-4f);
  EXPECT_NEAR(p.normal.z, 0.0f, 1e-4f);
  const float min_side = std::min(p.len_u, p.len_v);
  const float max_side = std::max(p.len_u, p.len_v);
  EXPECT_NEAR(min_side, 1.6f, 1e-3f);
  EXPECT_NEAR(max_side, 2.4f, 1e-3f);
  EXPECT_NEAR(p.area, 2.4f * 1.6f, 1e-3f);

  /* Now test a rotated thin solid glass slab (thickness = 0.02m, 2.0m x 1.2m, rotated 37 deg
   * around Z via unapplied object transform). */
  scene->objects.clear();
  add_background_light(one_float3());
  const float angle = 37.0f * (kPi / 180.0f);
  const Transform slab_tfm = transform_translate(3.0f, 4.0f, 2.0f) *
                             transform_rotate(angle, make_float3(0.0f, 0.0f, 1.0f));
  add_box(zero_float3(), 2.0f, 0.02f, 1.2f, glass, slab_tfm);

  portals.clear();
  ASSERT_TRUE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  ASSERT_EQ(portals.size(), 1u);

  const BevelAutoPortalRect &s = portals[0];
  expect_orthonormal_frame(s);
  EXPECT_NEAR(s.center.x, 3.0f, 1e-3f);
  EXPECT_NEAR(s.center.y, 4.0f, 1e-3f);
  EXPECT_NEAR(s.center.z, 2.0f, 1e-3f);
  EXPECT_NEAR(std::min(s.len_u, s.len_v), 1.2f, 2e-2f);
  EXPECT_NEAR(std::max(s.len_u, s.len_v), 2.0f, 2e-2f);
  EXPECT_NEAR(s.area, 2.4f, 3e-2f);
  /* Normal must point toward camera at (0, -2, 1.5). */
  EXPECT_GT(dot(s.normal, make_float3(0.0f, -2.0f, 1.5f) - s.center), 0.0f);
}

/* --------------------------------------------------------------------
 * 2. Curved glass & non-planar geometry rejected cleanly.
 */

TEST_F(BevelAutoPortalsTest, RejectsCurvedGlassThickCubeAndTinyShard)
{
  Shader *glass = make_arch_glass_shader();
  scene->camera->set_matrix(transform_translate(0.0f, -5.0f, 0.0f));

  /* Sphere (alignment ~= 0.50 < 0.85). */
  add_uv_sphere(make_float3(0.0f, 0.0f, 0.0f), 1.0f, 24, 16, glass);
  /* Open cylinder (alignment ~= 0.64 < 0.85). */
  add_cylinder(make_float3(3.0f, 0.0f, 0.0f), 0.8f, 2.0f, 24, glass);
  /* Thick cube (1m x 1m x 1m, alignment = 0.333 < 0.85). */
  add_box(make_float3(-3.0f, 0.0f, 0.0f), 1.0f, 1.0f, 1.0f, glass);
  /* Tiny flat shard (0.05m x 0.05m, below min edge/area). */
  add_quad_xz(make_float3(0.0f, 2.0f, 0.0f), 0.05f, 0.05f, glass);

  EXPECT_FALSE(bevel_auto_portals_has_candidates(scene.get()));

  vector<BevelAutoPortalRect> portals;
  EXPECT_FALSE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  EXPECT_TRUE(portals.empty());
}

/* --------------------------------------------------------------------
 * 3. Coplanar merge with gap-ratio guard (touching panes & double-glazing merge; wide gap stays
 *    separate).
 */

TEST_F(BevelAutoPortalsTest, CoplanarMergeRespectsGapRatioGuard)
{
  Shader *glass = make_arch_glass_shader();
  scene->camera->set_matrix(transform_translate(0.0f, -4.0f, 1.0f));

  /* Case A: 2 touching coplanar panes -> merges into 1 portal (width 2.0 x height 1.0). */
  add_quad_xz(make_float3(0.5f, 2.0f, 1.0f), 1.0f, 1.0f, glass);
  add_quad_xz(make_float3(1.5f, 2.0f, 1.0f), 1.0f, 1.0f, glass);

  vector<BevelAutoPortalRect> portals;
  ASSERT_TRUE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  ASSERT_EQ(portals.size(), 1u);
  EXPECT_NEAR(portals[0].center.x, 1.0f, 1e-3f);
  EXPECT_NEAR(portals[0].center.y, 2.0f, 1e-3f);
  EXPECT_NEAR(portals[0].area, 2.0f, 1e-3f);

  /* Case B: Double-glazed parallel panes separated by 2 cm -> merges into 1 portal. */
  scene->objects.clear();
  add_background_light(one_float3());
  add_quad_xz(make_float3(0.0f, 2.00f, 1.0f), 2.0f, 1.5f, glass);
  add_quad_xz(make_float3(0.0f, 2.02f, 1.0f), 2.0f, 1.5f, glass);

  portals.clear();
  ASSERT_TRUE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  ASSERT_EQ(portals.size(), 1u);
  EXPECT_NEAR(portals[0].center.y, 2.01f, 1e-3f);
  EXPECT_NEAR(portals[0].area, 3.0f, 1e-3f);

  /* Case C: 2 coplanar panes separated by a 1.5m opaque wall gap:
   * area1 = 1.0, area2 = 1.0, merged = 3.5 > 1.25 * (1.0 + 1.0) = 2.5 -> stays 2 separate portals! */
  scene->objects.clear();
  add_background_light(one_float3());
  add_quad_xz(make_float3(0.5f, 2.0f, 1.0f), 1.0f, 1.0f, glass);
  add_quad_xz(make_float3(3.0f, 2.0f, 1.0f), 1.0f, 1.0f, glass);

  portals.clear();
  ASSERT_TRUE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  ASSERT_EQ(portals.size(), 2u);
  EXPECT_NEAR(portals[0].area, 1.0f, 1e-3f);
  EXPECT_NEAR(portals[1].area, 1.0f, 1e-3f);
}

/* --------------------------------------------------------------------
 * 4. Top-16 area cap: 20 panes -> top 16 sorted descending by area.
 */

TEST_F(BevelAutoPortalsTest, CapsToTop16LargestPortalsByArea)
{
  Shader *glass = make_arch_glass_shader();
  scene->camera->set_matrix(transform_translate(0.0f, -10.0f, 0.0f));

  /* Create 20 panes on separate parallel planes (spacing 1.0m > 0.05m so none merge) with areas
   * 1.0, 2.0, ..., 20.0 m^2. */
  for (int i = 1; i <= 20; ++i) {
    const float w = static_cast<float>(i);
    add_quad_xz(make_float3(0.0f, static_cast<float>(i), 0.0f), w, 1.0f, glass);
  }

  vector<BevelAutoPortalRect> portals;
  ASSERT_TRUE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  ASSERT_EQ(portals.size(), static_cast<size_t>(kMaxBevelAutoPortals));

  for (int k = 0; k < kMaxBevelAutoPortals; ++k) {
    const float expected_area = static_cast<float>(20 - k);
    EXPECT_NEAR(portals[k].area, expected_area, 1e-3f) << "Mismatch at rank " << k;
  }
}

/* --------------------------------------------------------------------
 * 5. Classroom-pattern & safety rejections (black world, emissive mesh, disabled switches,
 *    special object flags).
 */

TEST_F(BevelAutoPortalsTest, RejectsBlackWorldEmissiveWindowAndDisabledModes)
{
  Shader *glass = make_arch_glass_shader();
  scene->camera->set_matrix(transform_translate(0.0f, -3.0f, 1.0f));
  add_quad_xz(make_float3(0.0f, 2.0f, 1.0f), 2.0f, 1.5f, glass);

  /* Baseline: valid sky + arch-glass produces 1 portal. */
  vector<BevelAutoPortalRect> portals;
  ASSERT_TRUE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  ASSERT_EQ(portals.size(), 1u);

  /* Black world `(0,0,0)` strength `0` (classroom/main.blend pattern) -> 0 portals. */
  set_world_sky(zero_float3(), 0.0f);
  EXPECT_FALSE(bevel_auto_portals_has_candidates(scene.get()));
  EXPECT_FALSE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  EXPECT_TRUE(portals.empty());

  /* Restore bright sky. */
  set_world_sky(make_float3(1.0f, 1.0f, 1.0f), 3.0f);

  /* Disabled via bevel_auto_portals = false -> 0 portals. */
  scene->integrator->set_bevel_auto_portals(false);
  EXPECT_FALSE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  scene->integrator->set_bevel_auto_portals(true);

  /* Disabled via Stock mode (bevel_enabled = false) -> 0 portals. */
  scene->integrator->set_bevel_enabled(false);
  EXPECT_FALSE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  scene->integrator->set_bevel_enabled(true);

  /* Emissive window mesh (`classroom` OBwindows pattern) -> 0 portals. */
  scene->objects.clear();
  add_background_light(one_float3());
  Shader *em_win = make_emissive_shader(make_float3(1.0f, 0.95f, 0.9f), 5.0f);
  em_win->bevel_is_arch_glass = true; /* Even if mistakenly flagged, emission MUST veto! */
  add_quad_xz(make_float3(0.0f, 2.0f, 1.0f), 2.0f, 1.5f, em_win);
  EXPECT_FALSE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  EXPECT_TRUE(portals.empty());

  /* Holdout / shadow catcher / caustics caster / invisible-to-diffuse -> 0 portals. */
  scene->objects.clear();
  add_background_light(one_float3());
  Object *ob_holdout = add_quad_xz(make_float3(0.0f, 2.0f, 1.0f), 2.0f, 1.5f, glass);
  ob_holdout->set_use_holdout(true);
  Object *ob_sc = add_quad_xz(make_float3(0.0f, 3.0f, 1.0f), 2.0f, 1.5f, glass);
  ob_sc->set_is_shadow_catcher(true);
  Object *ob_caustic = add_quad_xz(make_float3(0.0f, 4.0f, 1.0f), 2.0f, 1.5f, glass);
  ob_caustic->set_is_caustics_caster(true);
  Object *ob_nodiff = add_quad_xz(make_float3(0.0f, 5.0f, 1.0f), 2.0f, 1.5f, glass);
  ob_nodiff->set_visibility(PATH_RAY_VISIBILITY_CAMERA);

  EXPECT_FALSE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  EXPECT_TRUE(portals.empty());
}

/* --------------------------------------------------------------------
 * 6. Manual portal non-override: if any user portal exists, emit 0 auto-portals.
 */

TEST_F(BevelAutoPortalsTest, NeverOverridesManualUserPortals)
{
  Shader *glass = make_arch_glass_shader();
  scene->camera->set_matrix(transform_translate(0.0f, -3.0f, 1.0f));
  add_quad_xz(make_float3(0.0f, 2.0f, 1.0f), 2.0f, 1.5f, glass);
  add_manual_portal(make_float3(0.0f, 2.0f, 1.0f), 2.0f, 1.5f);

  EXPECT_FALSE(bevel_auto_portals_has_candidates(scene.get()));

  vector<BevelAutoPortalRect> portals;
  EXPECT_FALSE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  EXPECT_TRUE(portals.empty());
}

/* --------------------------------------------------------------------
 * 7. Normal orientation: ambiguous camera & camera-outside-looking-in emit paired portals.
 */

TEST_F(BevelAutoPortalsTest, NormalOrientationAmbiguousAndOutsideLookingIn)
{
  Shader *glass = make_arch_glass_shader();
  Shader *wall = make_diffuse_shader();

  /* Case A: Camera lies directly on the window plane (|dot| == 0 <= 0.25), no opaque geometry ->
   * emits paired opposite-facing portals. */
  scene->camera->set_matrix(transform_translate(0.0f, 2.0f, 1.0f));
  add_quad_xz(make_float3(0.0f, 2.0f, 1.0f), 2.0f, 1.5f, glass);

  vector<BevelAutoPortalRect> portals;
  ASSERT_TRUE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  ASSERT_EQ(portals.size(), 2u);
  expect_orthonormal_frame(portals[0]);
  expect_orthonormal_frame(portals[1]);
  EXPECT_NEAR(dot(portals[0].normal, portals[1].normal), -1.0f, 1e-4f);

  /* Case B: Opaque room centered at y = 0, window at y = +2, camera OUTSIDE at y = +6 ->
   * emits paired portals with primary portal oriented inward toward the room (-Y). */
  scene->camera->set_matrix(transform_translate(0.0f, 6.0f, 1.0f));
  add_box(make_float3(0.0f, 0.0f, 1.0f), 4.0f, 0.2f, 3.0f, wall);

  portals.clear();
  ASSERT_TRUE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  ASSERT_EQ(portals.size(), 2u);
  EXPECT_NEAR(portals[0].normal.y, -1.0f, 1e-4f); /* Primary points into room (-Y). */
  EXPECT_NEAR(portals[1].normal.y, +1.0f, 1e-4f); /* Secondary points toward camera (+Y). */
}

/* --------------------------------------------------------------------
 * 8. Multi-material frame + glass object extracts ONLY glass pane aperture.
 */

TEST_F(BevelAutoPortalsTest, MultiMaterialFrameAndGlassExtractsOnlyGlassPane)
{
  Shader *frame_mat = make_diffuse_shader();
  Shader *glass_mat = make_arch_glass_shader();
  scene->camera->set_matrix(transform_translate(0.0f, -3.0f, 1.0f));

  Mesh *mesh = scene->create_node<Mesh>();
  array<Node *> used;
  used.push_back_slow(frame_mat);
  used.push_back_slow(glass_mat);
  mesh->set_used_shaders(used);

  /* 8 vertices: outer 4m x 3m frame quad (slot 0) + inner 1.5m x 1.0m glass quad (slot 1). */
  mesh->resize_mesh(8, 4);
  packed_float3 *verts = mesh->get_position_for_write();
  verts[0] = make_float3(-2.0f, 2.0f, -0.5f);
  verts[1] = make_float3(+2.0f, 2.0f, -0.5f);
  verts[2] = make_float3(+2.0f, 2.0f, +2.5f);
  verts[3] = make_float3(-2.0f, 2.0f, +2.5f);

  verts[4] = make_float3(-0.75f, 2.0f, 0.5f);
  verts[5] = make_float3(+0.75f, 2.0f, 0.5f);
  verts[6] = make_float3(+0.75f, 2.0f, 1.5f);
  verts[7] = make_float3(-0.75f, 2.0f, 1.5f);

  int *tris = mesh->get_triangles().data();
  int *tri_shaders = mesh->get_shader().data();
  tris[0] = 0; tris[1] = 1; tris[2] = 2; tri_shaders[0] = 0;
  tris[3] = 0; tris[4] = 2; tris[5] = 3; tri_shaders[1] = 0;
  tris[6] = 4; tris[7] = 5; tris[8] = 6; tri_shaders[2] = 1;
  tris[9] = 4; tris[10] = 6; tris[11] = 7; tri_shaders[3] = 1;
  mesh->compute_bounds();

  Object *ob = scene->create_node<Object>();
  ob->set_geometry(mesh);
  ob->compute_bounds(false);

  vector<BevelAutoPortalRect> portals;
  ASSERT_TRUE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  ASSERT_EQ(portals.size(), 1u);
  EXPECT_NEAR(portals[0].center.x, 0.0f, 1e-4f);
  EXPECT_NEAR(portals[0].center.y, 2.0f, 1e-4f);
  EXPECT_NEAR(portals[0].center.z, 1.0f, 1e-4f);
  EXPECT_NEAR(portals[0].area, 1.5f * 1.0f, 1e-3f);
}

/* --------------------------------------------------------------------
 * 9. KernelLight portal packing matches Cycles' `kernel/light/background.h` contract.
 */

TEST_F(BevelAutoPortalsTest, FillKernelLightMatchesCyclesPortalContract)
{
  BevelAutoPortalRect rect;
  rect.center = make_float3(1.25f, 3.5f, 2.0f);
  rect.normal = make_float3(0.0f, -1.0f, 0.0f);
  rect.axis_u = make_float3(1.0f, 0.0f, 0.0f);
  rect.len_u = 2.5f;
  rect.axis_v = make_float3(0.0f, 0.0f, 1.0f);
  rect.len_v = 1.6f;
  rect.area = rect.len_u * rect.len_v;

  KernelLight klight;
  std::memset(&klight, 0xA5, sizeof(klight)); /* Poison to ensure full initialization. */
  bevel_auto_portals_fill_kernel_light(rect, klight);

  EXPECT_EQ(klight.type, LIGHT_AREA);
  EXPECT_EQ(klight.object_id, OBJECT_NONE);
  EXPECT_EQ(klight.shader_id, SHADER_NONE);
  EXPECT_FLOAT_EQ(klight.co.x, rect.center.x);
  EXPECT_FLOAT_EQ(klight.co.y, rect.center.y);
  EXPECT_FLOAT_EQ(klight.co.z, rect.center.z);
  EXPECT_FLOAT_EQ(klight.area.dir.x, rect.normal.x);
  EXPECT_FLOAT_EQ(klight.area.dir.y, rect.normal.y);
  EXPECT_FLOAT_EQ(klight.area.dir.z, rect.normal.z);
  EXPECT_FLOAT_EQ(klight.area.axis_u.x, rect.axis_u.x);
  EXPECT_FLOAT_EQ(klight.area.axis_u.y, rect.axis_u.y);
  EXPECT_FLOAT_EQ(klight.area.axis_u.z, rect.axis_u.z);
  EXPECT_FLOAT_EQ(klight.area.len_u, rect.len_u);
  EXPECT_FLOAT_EQ(klight.area.axis_v.x, rect.axis_v.x);
  EXPECT_FLOAT_EQ(klight.area.axis_v.y, rect.axis_v.y);
  EXPECT_FLOAT_EQ(klight.area.axis_v.z, rect.axis_v.z);
  EXPECT_FLOAT_EQ(klight.area.len_v, rect.len_v);
  EXPECT_GT(klight.area.invarea, 0.0f);
  EXPECT_NEAR(klight.area.invarea, 1.0f / (rect.len_u * rect.len_v), 1e-6f);
  EXPECT_EQ(klight.pad, 0);
}

/* --------------------------------------------------------------------
 * 10. Respects `dscene->object_flag` `SD_OBJECT_BEVEL_ARCH_GLASS` when DeviceScene is provided.
 */

TEST_F(BevelAutoPortalsTest, RespectsDeviceSceneArchGlassFlag)
{
  Shader *glass = make_arch_glass_shader();
  scene->camera->set_matrix(transform_translate(0.0f, -3.0f, 1.0f));
  Object *win_ob = add_quad_xz(make_float3(0.0f, 2.0f, 1.0f), 2.0f, 1.5f, glass);

  int idx = 0;
  for (Object *ob : scene->objects) {
    ob->index = idx++;
  }

  uint *flags = scene->dscene.object_flag.alloc(scene->objects.size());
  for (size_t i = 0; i < scene->objects.size(); ++i) {
    flags[i] = 0u;
  }

  /* With LT03 on and SD_OBJECT_BEVEL_ARCH_GLASS cleared -> rejected. */
  vector<BevelAutoPortalRect> portals;
  EXPECT_FALSE(bevel_auto_portals_extract(scene.get(), &scene->dscene, portals));
  EXPECT_TRUE(portals.empty());

  /* Set SD_OBJECT_BEVEL_ARCH_GLASS -> extracted! */
  flags[win_ob->index] = SD_OBJECT_BEVEL_ARCH_GLASS;
  ASSERT_TRUE(bevel_auto_portals_extract(scene.get(), &scene->dscene, portals));
  ASSERT_EQ(portals.size(), 1u);

  scene->dscene.object_flag.free();
}

/* --------------------------------------------------------------------
 * 11. 10,000-object instanced non-glass early-out & O(1) mesh filter correctness.
 */

TEST_F(BevelAutoPortalsTest, InstancedNonGlass10kObjectsEarlyOutAndGlassSelection)
{
  Shader *opaque = make_diffuse_shader();
  scene->camera->set_matrix(transform_translate(0.0f, -2.0f, 1.0f));

  /* Build 1 shared opaque box mesh and instantiate it 10,000 times. */
  Object *proto_ob = add_box(zero_float3(), 0.2f, 0.2f, 0.2f, opaque);
  Geometry *opaque_mesh = proto_ob->get_geometry();
  for (int i = 0; i < 9999; ++i) {
    Object *inst = scene->create_node<Object>();
    inst->set_geometry(opaque_mesh);
    inst->set_tfm(transform_translate(float(i % 100) * 0.5f, 0.0f, float(i / 100) * 0.5f));
    inst->compute_bounds(false);
  }

  /* 0 arch-glass shaders -> O(|shaders|) immediate early-out with 0 portals. */
  EXPECT_FALSE(bevel_auto_portals_has_candidates(scene.get()));
  vector<BevelAutoPortalRect> portals;
  EXPECT_FALSE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  EXPECT_TRUE(portals.empty());

  /* Add an arch-glass shader with 1 curved sphere instanced 100 times (not flat) -> still 0. */
  Shader *glass = make_arch_glass_shader();
  Object *sphere_proto = add_uv_sphere(make_float3(0.0f, 1.0f, 0.0f), 0.5f, 16, 12, glass);
  Geometry *sphere_mesh = sphere_proto->get_geometry();
  for (int i = 0; i < 99; ++i) {
    Object *inst = scene->create_node<Object>();
    inst->set_geometry(sphere_mesh);
    inst->set_tfm(transform_translate(float(i + 1) * 2.0f, 1.0f, 0.0f));
    inst->compute_bounds(false);
  }
  EXPECT_FALSE(bevel_auto_portals_has_candidates(scene.get()));
  EXPECT_FALSE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  EXPECT_TRUE(portals.empty());

  /* Add 1 flat architectural glass window at y = +4 -> extracts exactly that 1 window. */
  add_quad_xz(make_float3(0.0f, 4.0f, 1.5f), 2.0f, 1.5f, glass);
  EXPECT_TRUE(bevel_auto_portals_has_candidates(scene.get()));
  ASSERT_TRUE(bevel_auto_portals_extract(scene.get(), nullptr, portals));
  ASSERT_EQ(portals.size(), 1u);
  expect_orthonormal_frame(portals[0]);
  EXPECT_NEAR(portals[0].center.y, 4.0f, 1e-4f);
  EXPECT_NEAR(portals[0].normal.y, -1.0f, 1e-4f);
  EXPECT_NEAR(portals[0].area, 3.0f, 1e-3f);
}

/* --------------------------------------------------------------------
 * 12. LightManager per-update cache lifecycle and invalidation on `tag_update()` / scene changes.
 */

class TestAutoPortalsLightManager : public LightManager {
 public:
  using LightManager::bevel_auto_portals_cache_;
  using LightManager::device_update_lights;
  using LightManager::test_enabled_lights;
};

TEST_F(BevelAutoPortalsTest, LightManagerCacheInvalidationOnTagUpdateAndSceneChange)
{
  Shader *glass = make_arch_glass_shader();
  scene->camera->set_matrix(transform_translate(0.0f, -3.0f, 1.0f));
  add_quad_xz(make_float3(0.0f, 2.0f, 1.0f), 2.0f, 1.5f, glass);

  auto reindex_objects = [&]() {
    int idx = 0;
    for (Object *ob : scene->objects) {
      ob->index = idx++;
    }
  };
  reindex_objects();

  TestAutoPortalsLightManager lm;
  EXPECT_FALSE(lm.bevel_auto_portals_cache_.valid);

  /* `test_enabled_lights` populates the per-update cache once and enables BackgroundLight. */
  lm.test_enabled_lights(scene.get(), &scene->dscene);
  EXPECT_TRUE(lm.bevel_auto_portals_cache_.valid);
  EXPECT_EQ(lm.bevel_auto_portals_cache_.portals.size(), 1u);
  EXPECT_EQ(lm.bevel_auto_portals_cache_.num_glass_objects, 1u);
  EXPECT_TRUE(lm.has_background_light(scene.get()));

  /* `device_update_lights` consumes and clears the cache with zero redundant scan. */
  lm.device_update_lights(&scene->dscene, scene.get());
  EXPECT_FALSE(lm.bevel_auto_portals_cache_.valid);
  EXPECT_TRUE(lm.bevel_auto_portals_cache_.portals.empty());
  EXPECT_EQ(scene->dscene.data.integrator.num_portals, 1);
  EXPECT_FLOAT_EQ(scene->dscene.data.background.portal_weight, 1.0f);

  /* Populate cache again, then mutate scene and call `tag_update()` -> cache must invalidate. */
  lm.test_enabled_lights(scene.get(), &scene->dscene);
  ASSERT_TRUE(lm.bevel_auto_portals_cache_.valid);
  ASSERT_EQ(lm.bevel_auto_portals_cache_.portals.size(), 1u);

  add_quad_xz(make_float3(0.0f, 5.0f, 1.0f), 2.5f, 1.5f, glass);
  reindex_objects();
  lm.tag_update(scene.get(), LightManager::OBJECT_MANAGER);
  EXPECT_FALSE(lm.bevel_auto_portals_cache_.valid);
  EXPECT_TRUE(lm.bevel_auto_portals_cache_.portals.empty());

  /* Subsequent `device_update_lights` recomputes freshly -> sees both windows (2 portals). */
  lm.device_update_lights(&scene->dscene, scene.get());
  EXPECT_EQ(scene->dscene.data.integrator.num_portals, 2);
  EXPECT_FLOAT_EQ(scene->dscene.data.background.portal_weight, 1.0f);

  /* Remove glass windows and re-run through `tag_update` -> `test_enabled_lights` ->
   * `device_update_lights` -> 0 portals and portal_weight reset to 0. */
  scene->objects.clear();
  add_background_light(one_float3());
  reindex_objects();
  lm.tag_update(scene.get(), LightManager::LIGHT_MODIFIED);
  lm.test_enabled_lights(scene.get(), &scene->dscene);
  EXPECT_TRUE(lm.bevel_auto_portals_cache_.valid);
  EXPECT_TRUE(lm.bevel_auto_portals_cache_.portals.empty());

  lm.device_update_lights(&scene->dscene, scene.get());
  EXPECT_FALSE(lm.bevel_auto_portals_cache_.valid);
  EXPECT_EQ(scene->dscene.data.integrator.num_portals, 0);
  EXPECT_FLOAT_EQ(scene->dscene.data.background.portal_weight, 0.0f);

  lm.device_free(device_cpu.get(), &scene->dscene, true);
}

/* --------------------------------------------------------------------
 * 13. `bevel_auto_portals_has_candidates` (`stop_on_first`) parity with full `extract`.
 */

TEST_F(BevelAutoPortalsTest, HasCandidatesMatchesExtractAcrossScenarios)
{
  auto check_parity = [&](const bool expected, const char *label) {
    vector<BevelAutoPortalRect> portals;
    const bool has_cand = bevel_auto_portals_has_candidates(scene.get());
    const bool extracted = bevel_auto_portals_extract(scene.get(), nullptr, portals);
    EXPECT_EQ(has_cand, expected) << label;
    EXPECT_EQ(extracted, expected) << label;
    EXPECT_EQ(has_cand, extracted) << label;
    EXPECT_EQ(!portals.empty(), expected) << label;
  };

  scene->camera->set_matrix(transform_translate(0.0f, -3.0f, 1.0f));
  check_parity(false, "no glass");

  Shader *glass = make_arch_glass_shader();
  add_uv_sphere(make_float3(0.0f, 2.0f, 1.0f), 1.0f, 20, 14, glass);
  check_parity(false, "curved sphere only");

  add_quad_xz(make_float3(-2.0f, 2.0f, 1.0f), 1.5f, 1.2f, glass);
  check_parity(true, "curved + 1 flat quad");

  add_quad_xz(make_float3(+2.0f, 4.0f, 1.0f), 2.0f, 1.5f, glass);
  check_parity(true, "multiple flat quads (stop_on_first early-out)");

  set_world_sky(zero_float3(), 0.0f);
  check_parity(false, "black world");

  set_world_sky(make_float3(0.8f, 0.9f, 1.0f), 2.0f);
  scene->integrator->set_bevel_enabled(false);
  check_parity(false, "stock mode");
  scene->integrator->set_bevel_enabled(true);

  add_manual_portal(make_float3(0.0f, 2.0f, 1.0f), 2.0f, 1.5f);
  check_parity(false, "manual portal veto");

  /* Emissive glass only -> false. */
  scene->objects.clear();
  add_background_light(one_float3());
  Shader *em = make_emissive_shader(make_float3(1.0f, 1.0f, 1.0f), 2.0f);
  em->bevel_is_arch_glass = true;
  add_quad_xz(make_float3(0.0f, 2.0f, 1.0f), 2.0f, 1.5f, em);
  check_parity(false, "emissive glass veto");
}

/* --------------------------------------------------------------------
 * 14. `LightManager::bevel_should_use_light_tree` lazy short-circuit with auto-portals.
 */

TEST_F(BevelAutoPortalsTest, ShouldUseLightTreeLazyAutoPortalsShortCircuit)
{
  auto add_area_light = [&](const float3 pos) {
    AreaLight *light = scene->create_node<AreaLight>();
    light->set_strength(one_float3());
    light->set_sizeu(1.0f);
    light->set_sizev(1.0f);
    light->set_is_enabled(true);
    Object *ob = scene->create_node<Object>();
    ob->set_geometry(light);
    ob->set_tfm(transform_translate(pos));
    return ob;
  };

  scene->integrator->set_use_light_tree(true);
  scene->integrator->set_bevel_enabled(true);
  scene->integrator->set_bevel_auto_portals(true);
  Shader *bg_shader = scene->background->get_shader(scene.get());
  bg_shader->has_surface_spatial_varying = false;

  /* 2 area lights + uniform sky + NO arch-glass -> 2 active emitters -> bypass Light Tree. */
  add_area_light(make_float3(-2.0f, 0.0f, 2.0f));
  add_area_light(make_float3(+2.0f, 0.0f, 2.0f));
  EXPECT_FALSE(
      LightManager::bevel_should_use_light_tree(scene.get(), KERNEL_FEATURE_PATH_TRACING));

  /* Adding 1 arch-glass window enables uniform sky via auto-portal -> 3 emitters -> Light Tree ON. */
  Shader *glass = make_arch_glass_shader();
  add_quad_xz(make_float3(0.0f, 3.0f, 1.0f), 2.0f, 1.5f, glass);
  EXPECT_TRUE(
      LightManager::bevel_should_use_light_tree(scene.get(), KERNEL_FEATURE_PATH_TRACING));

  /* 1 area light + uniform sky + arch-glass -> even with auto-portal, 1 + 1 = 2 <= 2 -> bypass. */
  scene->objects.clear();
  add_background_light(one_float3());
  add_area_light(make_float3(0.0f, 0.0f, 2.0f));
  add_quad_xz(make_float3(0.0f, 3.0f, 1.0f), 2.0f, 1.5f, glass);
  EXPECT_FALSE(
      LightManager::bevel_should_use_light_tree(scene.get(), KERNEL_FEATURE_PATH_TRACING));

  /* 3 area lights + uniform sky + NO glass -> short-circuits > 2 -> Light Tree ON. */
  scene->objects.clear();
  add_background_light(one_float3());
  add_area_light(make_float3(-2.0f, 0.0f, 2.0f));
  add_area_light(make_float3(0.0f, 0.0f, 2.0f));
  add_area_light(make_float3(+2.0f, 0.0f, 2.0f));
  EXPECT_TRUE(
      LightManager::bevel_should_use_light_tree(scene.get(), KERNEL_FEATURE_PATH_TRACING));

  /* 2 area lights + spatially varying sky (use_mis = true) + NO glass -> 3 emitters -> ON. */
  scene->objects.clear();
  add_background_light(one_float3());
  add_area_light(make_float3(-2.0f, 0.0f, 2.0f));
  add_area_light(make_float3(+2.0f, 0.0f, 2.0f));
  bg_shader->has_surface_spatial_varying = true;
  EXPECT_TRUE(
      LightManager::bevel_should_use_light_tree(scene.get(), KERNEL_FEATURE_PATH_TRACING));
  bg_shader->has_surface_spatial_varying = false;

  /* 2 area lights + uniform sky + manual portal -> 3 emitters -> Light Tree ON. */
  add_manual_portal(make_float3(0.0f, 3.0f, 1.0f), 2.0f, 1.5f);
  EXPECT_TRUE(
      LightManager::bevel_should_use_light_tree(scene.get(), KERNEL_FEATURE_PATH_TRACING));

  /* Stock mode (`bevel_enabled = false`) preserves Light Tree unconditionally. */
  scene->objects.clear();
  add_background_light(one_float3());
  add_area_light(make_float3(0.0f, 0.0f, 2.0f));
  scene->integrator->set_bevel_enabled(false);
  EXPECT_TRUE(
      LightManager::bevel_should_use_light_tree(scene.get(), KERNEL_FEATURE_PATH_TRACING));
}

}  // namespace

CCL_NAMESPACE_END
