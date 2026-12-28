/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "device/device.h"
#include "kernel/features.h"
#include "kernel/geom/bevel_geom_compact.h"
#include "kernel/types.h"
#include "scene/geometry.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "util/colorspace.h"
#include "util/math.h"
#include "util/profiling.h"
#include "util/progress.h"
#include "util/stats.h"

CCL_NAMESPACE_BEGIN

namespace {

float angular_error_deg(const float3 a, const float3 b)
{
  /* Use Kahan's stable 2*atan2(|na - nb|, |na + nb|) in double precision:
   * float32 acosf(dot(na, nb)) loses all resolution below ~0.028 deg (1 ULP below 1.0f). */
  const double ax = double(a.x), ay = double(a.y), az = double(a.z);
  const double bx = double(b.x), by = double(b.y), bz = double(b.z);
  const double alen = std::sqrt(ax * ax + ay * ay + az * az);
  const double blen = std::sqrt(bx * bx + by * by + bz * bz);
  const double nax = ax / alen, nay = ay / alen, naz = az / alen;
  const double nbx = bx / blen, nby = by / blen, nbz = bz / blen;
  const double dx = nax - nbx, dy = nay - nby, dz = naz - nbz;
  const double sx = nax + nbx, sy = nay + nby, sz = naz + nbz;
  const double angle_rad = 2.0 * std::atan2(std::sqrt(dx * dx + dy * dy + dz * dz),
                                            std::sqrt(sx * sx + sy * sy + sz * sz));
  return float(angle_rad * (180.0 / 3.14159265358979323846));
}

}  // namespace

TEST(BevelGeomCompact, FeatureBitAndAttributeElements)
{
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_GEOM_COMPACT, 1ULL << 42ULL);
  EXPECT_NE(KERNEL_FEATURE_BEVEL_VARIANT_MASK & KERNEL_FEATURE_BEVEL_GEOM_COMPACT, 0ULL);

  /* `__BEVEL_GEOM_COMPACT__` must remain GPU Bevel-variant-only so CPU objects stay stock. */
#ifdef __BEVEL_GEOM_COMPACT__
  FAIL() << "__BEVEL_GEOM_COMPACT__ must not be defined on CPU builds";
#endif

  EXPECT_EQ(ATTR_ELEMENT_IS_OCT_TANGENT, 1 << 11);
  EXPECT_EQ(ATTR_ELEMENT_IS_UNORM16, 1 << 12);
  EXPECT_EQ(ATTR_ELEMENT_CORNER_OCT_TANGENT, ATTR_ELEMENT_CORNER | ATTR_ELEMENT_IS_OCT_TANGENT);
  EXPECT_EQ(ATTR_ELEMENT_CORNER_UNORM16, ATTR_ELEMENT_CORNER | ATTR_ELEMENT_IS_UNORM16);

  /* Both packed element values must fit in `AttributeMap::element` (`uint16_t`) and preserve
   * `ATTR_ELEMENT_CORNER` without setting `ATTR_ELEMENT_VERTEX` or `ATTR_ELEMENT_IS_NORMAL`. */
  EXPECT_LE(uint32_t(ATTR_ELEMENT_CORNER_OCT_TANGENT), 0xFFFFu);
  EXPECT_LE(uint32_t(ATTR_ELEMENT_CORNER_UNORM16), 0xFFFFu);

  EXPECT_NE(ATTR_ELEMENT_CORNER_OCT_TANGENT & ATTR_ELEMENT_CORNER, 0);
  EXPECT_EQ(ATTR_ELEMENT_CORNER_OCT_TANGENT & ATTR_ELEMENT_VERTEX, 0);
  EXPECT_EQ(ATTR_ELEMENT_CORNER_OCT_TANGENT & ATTR_ELEMENT_IS_NORMAL, 0);
  EXPECT_EQ(ATTR_ELEMENT_CORNER_OCT_TANGENT & ATTR_ELEMENT_IS_UNORM16, 0);

  EXPECT_NE(ATTR_ELEMENT_CORNER_UNORM16 & ATTR_ELEMENT_CORNER, 0);
  EXPECT_EQ(ATTR_ELEMENT_CORNER_UNORM16 & ATTR_ELEMENT_VERTEX, 0);
  EXPECT_EQ(ATTR_ELEMENT_CORNER_UNORM16 & ATTR_ELEMENT_IS_NORMAL, 0);
  EXPECT_EQ(ATTR_ELEMENT_CORNER_UNORM16 & ATTR_ELEMENT_IS_OCT_TANGENT, 0);
}

TEST(BevelGeomCompact, OctahedralTangentCardinalAxesAndSymmetry)
{
  const float3 cardinals[] = {
      make_float3(1.0f, 0.0f, 0.0f),
      make_float3(-1.0f, 0.0f, 0.0f),
      make_float3(0.0f, 1.0f, 0.0f),
      make_float3(0.0f, -1.0f, 0.0f),
      make_float3(0.0f, 0.0f, 1.0f),
      make_float3(0.0f, 0.0f, -1.0f),
  };

  for (const float3 &axis : cardinals) {
    for (const float sign : {1.0f, -1.0f}) {
      const uint32_t packed = bevel_geom_compact_encode_tangent(axis, sign);
      EXPECT_EQ(packed & BEVEL_GEOM_COMPACT_ZERO_BIT, 0u);

      const float3 decoded = bevel_geom_compact_decode_tangent(packed);
      const float decoded_sign = bevel_geom_compact_decode_tangent_sign(packed);

      EXPECT_FLOAT_EQ(decoded.x, axis.x);
      EXPECT_FLOAT_EQ(decoded.y, axis.y);
      EXPECT_FLOAT_EQ(decoded.z, axis.z);
      EXPECT_FLOAT_EQ(decoded_sign, sign);
    }
  }

  /* Negation symmetry on arbitrary non-cardinal directions. */
  const float3 dirs[] = {
      normalize(make_float3(0.3f, 0.5f, 0.8f)),
      normalize(make_float3(-0.7f, 0.2f, 0.6f)),
      normalize(make_float3(0.4f, -0.8f, -0.3f)),
      normalize(make_float3(-0.25f, -0.6f, -0.75f)),
  };
  for (const float3 &d : dirs) {
    const float3 dec_pos = bevel_geom_compact_decode_tangent(
        bevel_geom_compact_encode_tangent(d, 1.0f));
    const float3 dec_neg = bevel_geom_compact_decode_tangent(
        bevel_geom_compact_encode_tangent(-d, -1.0f));
    EXPECT_NEAR(dec_pos.x, -dec_neg.x, 1e-6f);
    EXPECT_NEAR(dec_pos.y, -dec_neg.y, 1e-6f);
    EXPECT_NEAR(dec_pos.z, -dec_neg.z, 1e-6f);
  }
}

TEST(BevelGeomCompact, OctahedralTangentFibonacciSphereAccuracy)
{
  constexpr int kNumSamples = 8192;
  const float golden_angle = M_PI_F * (3.0f - sqrtf(5.0f));

  float max_err_deg = 0.0f;
  for (int i = 0; i < kNumSamples; i++) {
    const float y = 1.0f - (float(i) / float(kNumSamples - 1)) * 2.0f;
    const float r = sqrtf(max(0.0f, 1.0f - y * y));
    const float theta = golden_angle * float(i);
    const float3 dir = normalize(make_float3(cosf(theta) * r, y, sinf(theta) * r));
    const float sign = (i & 1) ? -1.0f : 1.0f;

    const uint32_t packed = bevel_geom_compact_encode_tangent(dir, sign);
    const float3 decoded = bevel_geom_compact_decode_tangent(packed);
    const float decoded_sign = bevel_geom_compact_decode_tangent_sign(packed);

    EXPECT_TRUE(isfinite_safe(decoded));
    EXPECT_NEAR(len(decoded), 1.0f, 1e-5f);
    EXPECT_FLOAT_EQ(decoded_sign, sign);

    const float err_deg = angular_error_deg(dir, decoded);
    if (err_deg > max_err_deg) {
      max_err_deg = err_deg;
    }
  }

  /* 15-bit symmetric octahedral encoding achieves ~0.0074 deg worst case (< 0.01 deg). */
  EXPECT_LT(max_err_deg, 0.01f);

  /* Also check equator seam points just above and below z = 0. */
  const float seam_z[] = {-1e-5f, -1e-7f, 0.0f, 1e-7f, 1e-5f};
  for (const float z : seam_z) {
    for (int k = 0; k < 32; k++) {
      const float a = float(k) * (2.0f * M_PI_F / 32.0f);
      const float3 dir = normalize(make_float3(cosf(a), sinf(a), z));
      const uint32_t packed = bevel_geom_compact_encode_tangent(dir, -1.0f);
      const float3 decoded = bevel_geom_compact_decode_tangent(packed);
      EXPECT_LT(angular_error_deg(dir, decoded), 0.01f);
      EXPECT_FLOAT_EQ(bevel_geom_compact_decode_tangent_sign(packed), -1.0f);
    }
  }
}

TEST(BevelGeomCompact, OctahedralTangentDegenerateZero)
{
  const float3 zeros[] = {
      make_float3(0.0f, 0.0f, 0.0f),
      make_float3(1e-8f, -1e-8f, 0.0f),
      make_float3(-5e-7f, 0.0f, 0.0f),
  };

  for (const float3 &z : zeros) {
    for (const float sign : {1.0f, -1.0f}) {
      const uint32_t packed = bevel_geom_compact_encode_tangent(z, sign);
      EXPECT_NE(packed & BEVEL_GEOM_COMPACT_ZERO_BIT, 0u);

      const float3 decoded = bevel_geom_compact_decode_tangent(packed);
      const float decoded_sign = bevel_geom_compact_decode_tangent_sign(packed);

      EXPECT_FLOAT_EQ(decoded.x, 0.0f);
      EXPECT_FLOAT_EQ(decoded.y, 0.0f);
      EXPECT_FLOAT_EQ(decoded.z, 0.0f);
      EXPECT_FLOAT_EQ(decoded_sign, sign);
    }
  }
}

TEST(BevelGeomCompact, Unorm16UvRoundTrip)
{
  /* Exact boundary round-trips for 0.0 and 1.0. */
  const float2 corners[] = {
      make_float2(0.0f, 0.0f),
      make_float2(1.0f, 0.0f),
      make_float2(0.0f, 1.0f),
      make_float2(1.0f, 1.0f),
  };
  for (const float2 &uv : corners) {
    const float2 dec = bevel_geom_compact_decode_uv_unorm16(
        bevel_geom_compact_encode_uv_unorm16(uv));
    EXPECT_FLOAT_EQ(dec.x, uv.x);
    EXPECT_FLOAT_EQ(dec.y, uv.y);
  }

  /* Dense interior grid: max quantization error must not exceed 1 / 131070. */
  constexpr float kMaxAllowedErr = (1.0f / 131070.0f) + 1e-7f;
  float max_err = 0.0f;
  constexpr int kGrid = 257;
  for (int iy = 0; iy < kGrid; iy++) {
    const float v = float(iy) / float(kGrid - 1);
    for (int ix = 0; ix < kGrid; ix++) {
      const float u = float(ix) / float(kGrid - 1);
      const float2 uv = make_float2(u, v);
      const float2 dec = bevel_geom_compact_decode_uv_unorm16(
          bevel_geom_compact_encode_uv_unorm16(uv));
      max_err = max(max_err, fabsf(dec.x - uv.x));
      max_err = max(max_err, fabsf(dec.y - uv.y));
    }
  }
  EXPECT_LE(max_err, kMaxAllowedErr);
}

TEST(BevelGeomCompact, UvEligibilityGuards)
{
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();

  /* Empty / null rejected. */
  EXPECT_FALSE(bevel_geom_compact_uv_eligible(nullptr, 4));
  const float2 valid_uvs[] = {
      make_float2(0.0f, 0.0f),
      make_float2(1.0f, 1.0f),
      make_float2(0.25f, 0.75f),
      make_float2(-0.0f, 0.5f),
  };
  EXPECT_FALSE(bevel_geom_compact_uv_eligible(valid_uvs, 0));
  EXPECT_TRUE(bevel_geom_compact_uv_eligible(valid_uvs, 4));

  /* Out-of-range, UDIM, tiled, negative, NaN, and Inf coordinates must all be rejected. */
  const float2 bad_cases[] = {
      make_float2(-1e-5f, 0.5f),  /* u < 0 */
      make_float2(1.0001f, 0.5f), /* u > 1 */
      make_float2(0.5f, -0.01f),  /* v < 0 */
      make_float2(0.5f, 1.01f),   /* v > 1 */
      make_float2(1.25f, 0.5f),   /* UDIM 1002 */
      make_float2(0.5f, 1.5f),    /* UDIM 1011 */
      make_float2(4.0f, 4.0f),    /* tiled [0, 4] */
      make_float2(nan_f, 0.5f),   /* NaN u */
      make_float2(0.5f, nan_f),   /* NaN v */
      make_float2(inf_f, 0.5f),   /* +Inf u */
      make_float2(0.5f, -inf_f),  /* -Inf v */
  };

  for (const float2 &bad : bad_cases) {
    std::vector<float2> arr(valid_uvs, valid_uvs + 4);
    arr[2] = bad;
    EXPECT_FALSE(bevel_geom_compact_uv_eligible(arr.data(), arr.size()));
  }
}

TEST(BevelGeomCompact, TangentPairEligibilityGuards)
{
  const float nan_f = std::numeric_limits<float>::quiet_NaN();
  const float inf_f = std::numeric_limits<float>::infinity();

  const packed_float3 valid_t[] = {
      packed_float3(make_float3(1.0f, 0.0f, 0.0f)),
      packed_float3(normalize(make_float3(0.3f, -0.7f, 0.6f))),
      packed_float3(make_float3(0.0f, 0.0f, 0.0f)), /* degenerate MikkTSpace zero allowed */
      packed_float3(make_float3(0.0f, 0.0f, -1.0f)),
  };
  const float valid_s[] = {1.0f, -1.0f, 1.0f, -1.0f};

  EXPECT_FALSE(bevel_geom_compact_tangent_pair_eligible(nullptr, valid_s, 4));
  EXPECT_FALSE(bevel_geom_compact_tangent_pair_eligible(valid_t, nullptr, 4));
  EXPECT_FALSE(bevel_geom_compact_tangent_pair_eligible(valid_t, valid_s, 0));
  EXPECT_TRUE(bevel_geom_compact_tangent_pair_eligible(valid_t, valid_s, 4));

  /* Non-unit or non-finite tangents must be rejected. */
  const packed_float3 bad_tangents[] = {
      packed_float3(make_float3(2.0f, 0.0f, 0.0f)),
      packed_float3(make_float3(0.5f, 0.0f, 0.0f)),
      packed_float3(make_float3(1.02f, 0.0f, 0.0f)),
      packed_float3(make_float3(0.01f, 0.0f, 0.0f)),
      packed_float3(make_float3(nan_f, 0.0f, 0.0f)),
      packed_float3(make_float3(0.0f, inf_f, 0.0f)),
      packed_float3(make_float3(0.0f, 0.0f, -inf_f)),
  };
  for (const packed_float3 &bt : bad_tangents) {
    std::vector<packed_float3> t(valid_t, valid_t + 4);
    t[1] = bt;
    EXPECT_FALSE(bevel_geom_compact_tangent_pair_eligible(t.data(), valid_s, t.size()));
  }

  /* Non-+/-1 or non-finite signs must be rejected. */
  const float bad_signs[] = {0.0f, 0.5f, -0.5f, 2.0f, -1.05f, nan_f, inf_f, -inf_f};
  for (const float bs : bad_signs) {
    std::vector<float> s(valid_s, valid_s + 4);
    s[2] = bs;
    EXPECT_FALSE(bevel_geom_compact_tangent_pair_eligible(valid_t, s.data(), s.size()));
  }
}

TEST(BevelGeomCompact, ParallelEligibilityMatchesSerialAcrossBoundaries)
{
  const float nan_f = std::numeric_limits<float>::quiet_NaN();

  /* Null / zero-count guards. */
  EXPECT_FALSE(bevel_geom_compact_uv_eligible_parallel(nullptr, 16384));
  EXPECT_FALSE(bevel_geom_compact_tangent_pair_eligible_parallel(nullptr, nullptr, 16384));

  const size_t counts[] = {16383u, 16384u, 65537u};
  for (const size_t count : counts) {
    std::vector<float2> uvs(count);
    std::vector<packed_float3> tangents(count);
    std::vector<float> signs(count);

    for (size_t i = 0; i < count; ++i) {
      const float t = float(i) / float(count - 1);
      uvs[i] = make_float2(t, 1.0f - t);
      if ((i % 97u) == 0u) {
        tangents[i] = packed_float3(make_float3(0.0f, 0.0f, 0.0f));
      }
      else {
        const float a = float(i % 360u) * (M_2PI_F / 360.0f);
        const float z = -0.8f + 1.6f * float((i / 360u) % 101u) / 100.0f;
        const float r = sqrtf(max(0.0f, 1.0f - z * z));
        tangents[i] = packed_float3(normalize(make_float3(r * cosf(a), r * sinf(a), z)));
      }
      signs[i] = (i & 1u) ? -1.0f : 1.0f;
    }

    EXPECT_EQ(bevel_geom_compact_uv_eligible_parallel(uvs.data(), count),
              bevel_geom_compact_uv_eligible(uvs.data(), count))
        << "valid UV count=" << count;
    EXPECT_TRUE(bevel_geom_compact_uv_eligible_parallel(uvs.data(), count));

    EXPECT_EQ(bevel_geom_compact_tangent_pair_eligible_parallel(
                  tangents.data(), signs.data(), count),
              bevel_geom_compact_tangent_pair_eligible(tangents.data(), signs.data(), count))
        << "valid tangent count=" << count;
    EXPECT_TRUE(
        bevel_geom_compact_tangent_pair_eligible_parallel(tangents.data(), signs.data(), count));

    const size_t bad_indices[] = {0u, count / 2u, count - 1u};
    for (const size_t bad_idx : bad_indices) {
      /* Invalid UV (out-of-range and NaN). */
      const float2 saved_uv = uvs[bad_idx];
      uvs[bad_idx] = make_float2(1.25f, 0.5f);
      EXPECT_FALSE(bevel_geom_compact_uv_eligible(uvs.data(), count));
      EXPECT_FALSE(bevel_geom_compact_uv_eligible_parallel(uvs.data(), count))
          << "bad UV out-of-range count=" << count << " idx=" << bad_idx;

      uvs[bad_idx] = make_float2(0.5f, nan_f);
      EXPECT_FALSE(bevel_geom_compact_uv_eligible(uvs.data(), count));
      EXPECT_FALSE(bevel_geom_compact_uv_eligible_parallel(uvs.data(), count))
          << "bad UV NaN count=" << count << " idx=" << bad_idx;
      uvs[bad_idx] = saved_uv;

      /* Invalid tangent length. */
      const packed_float3 saved_tan = tangents[bad_idx];
      tangents[bad_idx] = packed_float3(make_float3(2.0f, 0.0f, 0.0f));
      EXPECT_FALSE(
          bevel_geom_compact_tangent_pair_eligible(tangents.data(), signs.data(), count));
      EXPECT_FALSE(bevel_geom_compact_tangent_pair_eligible_parallel(
          tangents.data(), signs.data(), count))
          << "bad tangent count=" << count << " idx=" << bad_idx;
      tangents[bad_idx] = saved_tan;

      /* Invalid sign. */
      const float saved_sign = signs[bad_idx];
      signs[bad_idx] = 0.5f;
      EXPECT_FALSE(
          bevel_geom_compact_tangent_pair_eligible(tangents.data(), signs.data(), count));
      EXPECT_FALSE(bevel_geom_compact_tangent_pair_eligible_parallel(
          tangents.data(), signs.data(), count))
          << "bad sign count=" << count << " idx=" << bad_idx;
      signs[bad_idx] = saved_sign;
    }
  }
}

namespace {

class TestGeomCompactGeometryManager : public GeometryManager {
 public:
  using GeometryManager::device_update_attributes;
};

}  // namespace

TEST(BevelGeomCompact, AllowGeomCompactPreDispSkipAndParallelEncodeTransition)
{
  ColorSpaceManager::init_fallback_config();
  Stats stats;
  Profiler profiler;
  DeviceInfo device_info;
  unique_ptr<Device> device_cpu = Device::create(device_info, stats, profiler, true);
  SceneParams scene_params;
  unique_ptr<Scene> scene = make_unique<Scene>(scene_params, device_cpu.get());

  Shader *shader = scene->create_node<Shader>();
  shader->attributes.add(ATTR_STD_UV);
  shader->attributes.add(ATTR_STD_UV_TANGENT);
  shader->attributes.add(ATTR_STD_UV_TANGENT_SIGN);

  /* 6000 triangles -> 18000 corners (>= 16384 threshold), exercising both parallel eligibility
   * scanning and parallel `AttributeTableEntry::add_encoded()`. */
  constexpr size_t kNumTris = 6000;
  constexpr size_t kNumCorners = kNumTris * 3;

  Mesh *mesh = scene->create_node<Mesh>();
  array<Node *> used;
  used.push_back_slow(shader);
  mesh->set_used_shaders(used);
  mesh->resize_mesh(3, kNumTris);
  mesh->prim_offset = 0;

  packed_float3 *verts = mesh->get_position_for_write();
  verts[0] = make_float3(0.0f, 0.0f, 0.0f);
  verts[1] = make_float3(1.0f, 0.0f, 0.0f);
  verts[2] = make_float3(0.0f, 1.0f, 0.0f);

  int *tris = mesh->get_triangles().data();
  int *tri_shaders = mesh->get_shader().data();
  for (size_t t = 0; t < kNumTris; ++t) {
    tris[t * 3 + 0] = 0;
    tris[t * 3 + 1] = 1;
    tris[t * 3 + 2] = 2;
    tri_shaders[t] = 0;
  }

  Attribute *uv_attr = mesh->attributes.add(ATTR_STD_UV);
  Attribute *tan_attr = mesh->attributes.add(ATTR_STD_UV_TANGENT);
  Attribute *sign_attr = mesh->attributes.add(ATTR_STD_UV_TANGENT_SIGN);
  ASSERT_NE(uv_attr, nullptr);
  ASSERT_NE(tan_attr, nullptr);
  ASSERT_NE(sign_attr, nullptr);
  ASSERT_EQ(uv_attr->size, int(kNumCorners));
  ASSERT_EQ(tan_attr->size, int(kNumCorners));
  ASSERT_EQ(sign_attr->size, int(kNumCorners));

  float2 *uv_data = uv_attr->data_for_write<float2>();
  packed_float3 *tan_data = tan_attr->data_for_write<packed_float3>();
  float *sign_data = sign_attr->data_for_write<float>();
  for (size_t k = 0; k < kNumCorners; ++k) {
    const float u = float(k % 257u) / 256.0f;
    const float v = float((k / 257u) % 129u) / 128.0f;
    uv_data[k] = make_float2(u, v);

    const float angle = float(k % 720u) * (M_2PI_F / 720.0f);
    const float z = -0.75f + 1.5f * float((k / 720u) % 25u) / 24.0f;
    const float r = sqrtf(max(0.0f, 1.0f - z * z));
    tan_data[k] = packed_float3(normalize(make_float3(r * cosf(angle), r * sinf(angle), z)));
    sign_data[k] = (k & 1u) ? -1.0f : 1.0f;
  }

  Object *ob = scene->create_node<Object>();
  ob->set_geometry(mesh);

  DeviceScene &dscene = scene->dscene;
  dscene.data.kernel_features = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_GEOM_COMPACT;

  const uint64_t uv_id = scene->shader_manager->get_attribute_id(ATTR_STD_UV);
  const uint64_t tan_id = scene->shader_manager->get_attribute_id(ATTR_STD_UV_TANGENT);
  const uint64_t sign_id = scene->shader_manager->get_attribute_id(ATTR_STD_UV_TANGENT_SIGN);

  auto find_map_entry = [&](const uint64_t id) -> const AttributeMap * {
    const AttributeMap *map = dscene.attributes_map.data();
    const size_t n = dscene.attributes_map.size();
    for (size_t i = mesh->attr_map_offset; i < n; i += ATTR_PRIM_TYPES) {
      if (map[i].id == uint64_t(ATTR_STD_NONE)) {
        break;
      }
      if (map[i].id == id) {
        return &map[i];
      }
    }
    return nullptr;
  };

  auto clear_all_modified = [&]() {
    mesh->attributes.clear_modified();
    dscene.attributes_map.clear_modified();
    dscene.attributes_float.clear_modified();
    dscene.attributes_float2.clear_modified();
    dscene.attributes_float3.clear_modified();
    dscene.attributes_normal.clear_modified();
  };

  Progress progress;
  TestGeomCompactGeometryManager gm;

  /* 1. Pre-displacement call (`allow_geom_compact = false`): must skip compaction even with
   *    `KERNEL_FEATURE_BEVEL_GEOM_COMPACT` enabled. */
  gm.device_update_attributes(device_cpu.get(), &dscene, scene.get(), progress, false);
  EXPECT_EQ(dscene.attributes_float2.size(), kNumCorners);
  EXPECT_EQ(dscene.attributes_float3.size(), kNumCorners);
  EXPECT_EQ(dscene.attributes_float.size(), kNumCorners);
  EXPECT_EQ(dscene.attributes_normal.size(), 0u);

  const AttributeMap *uv_map_uncomp = find_map_entry(uv_id);
  const AttributeMap *tan_map_uncomp = find_map_entry(tan_id);
  const AttributeMap *sign_map_uncomp = find_map_entry(sign_id);
  ASSERT_NE(uv_map_uncomp, nullptr);
  ASSERT_NE(tan_map_uncomp, nullptr);
  ASSERT_NE(sign_map_uncomp, nullptr);
  EXPECT_EQ(uv_map_uncomp->element, uint16_t(ATTR_ELEMENT_CORNER));
  EXPECT_EQ(tan_map_uncomp->element, uint16_t(ATTR_ELEMENT_CORNER));
  EXPECT_EQ(sign_map_uncomp->element, uint16_t(ATTR_ELEMENT_CORNER));

  /* 2. Post-BVH call (`allow_geom_compact = true`) with modified flags cleared: must reallocate
   *    and compact UV + tangent+sign into `attributes_normal`, bit-exact with serial encoders. */
  clear_all_modified();
  gm.device_update_attributes(device_cpu.get(), &dscene, scene.get(), progress, true);
  EXPECT_EQ(dscene.attributes_float2.size(), 0u);
  EXPECT_EQ(dscene.attributes_float3.size(), 0u);
  EXPECT_EQ(dscene.attributes_float.size(), 0u);
  EXPECT_EQ(dscene.attributes_normal.size(), kNumCorners * 2);

  const AttributeMap *uv_map_comp = find_map_entry(uv_id);
  const AttributeMap *tan_map_comp = find_map_entry(tan_id);
  const AttributeMap *sign_map_comp = find_map_entry(sign_id);
  ASSERT_NE(uv_map_comp, nullptr);
  ASSERT_NE(tan_map_comp, nullptr);
  ASSERT_NE(sign_map_comp, nullptr);
  EXPECT_EQ(uv_map_comp->element, uint16_t(ATTR_ELEMENT_CORNER_UNORM16));
  EXPECT_EQ(tan_map_comp->element, uint16_t(ATTR_ELEMENT_CORNER_OCT_TANGENT));
  EXPECT_EQ(sign_map_comp->element, uint16_t(ATTR_ELEMENT_CORNER_OCT_TANGENT));
  EXPECT_EQ(tan_map_comp->offset, sign_map_comp->offset);
  ASSERT_GE(uv_map_comp->offset, 0);
  ASSERT_GE(tan_map_comp->offset, 0);

  const packed_normal *packed_buf = dscene.attributes_normal.data();
  ASSERT_NE(packed_buf, nullptr);
  const size_t uv_off = size_t(uv_map_comp->offset);
  const size_t tan_off = size_t(tan_map_comp->offset);
  for (size_t k = 0; k < kNumCorners; ++k) {
    const uint32_t expected_uv = bevel_geom_compact_encode_uv_unorm16(uv_data[k]);
    EXPECT_EQ(packed_buf[uv_off + k].value, expected_uv) << "UV mismatch at k=" << k;

    const uint32_t expected_tan = bevel_geom_compact_encode_tangent(
        float3(tan_data[k]), sign_data[k]);
    EXPECT_EQ(packed_buf[tan_off + k].value, expected_tan) << "Tangent mismatch at k=" << k;
  }

  /* 3. Interactive reverse transition (`compacted -> uncompacted`, `allow_geom_compact = false`)
   *    with modified flags cleared: `bevel_geom_compact_last_` must force reallocation back to
   *    full-precision arrays. */
  clear_all_modified();
  gm.device_update_attributes(device_cpu.get(), &dscene, scene.get(), progress, false);
  EXPECT_EQ(dscene.attributes_float2.size(), kNumCorners);
  EXPECT_EQ(dscene.attributes_float3.size(), kNumCorners);
  EXPECT_EQ(dscene.attributes_float.size(), kNumCorners);
  EXPECT_EQ(dscene.attributes_normal.size(), 0u);

  const AttributeMap *uv_map_restored = find_map_entry(uv_id);
  const AttributeMap *tan_map_restored = find_map_entry(tan_id);
  const AttributeMap *sign_map_restored = find_map_entry(sign_id);
  ASSERT_NE(uv_map_restored, nullptr);
  ASSERT_NE(tan_map_restored, nullptr);
  ASSERT_NE(sign_map_restored, nullptr);
  EXPECT_EQ(uv_map_restored->element, uint16_t(ATTR_ELEMENT_CORNER));
  EXPECT_EQ(tan_map_restored->element, uint16_t(ATTR_ELEMENT_CORNER));
  EXPECT_EQ(sign_map_restored->element, uint16_t(ATTR_ELEMENT_CORNER));

  const float2 *restored_uvs = dscene.attributes_float2.data();
  EXPECT_FLOAT_EQ(restored_uvs[0].x, uv_data[0].x);
  EXPECT_FLOAT_EQ(restored_uvs[kNumCorners - 1].y, uv_data[kNumCorners - 1].y);

  gm.device_free(device_cpu.get(), &dscene, true);
}

CCL_NAMESPACE_END
