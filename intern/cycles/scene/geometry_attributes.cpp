/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "bvh/bvh.h"

/* BEVEL: BV-OPTIX-ASYNC-BVH begin */
#include <atomic>
#include <cstring>
#include <type_traits>
/* BEVEL: BV-OPTIX-ASYNC-BVH end */

#include "device/device.h"

/* BEVEL: Phase 5B begin */
#include "kernel/features.h"
#include "kernel/geom/bevel_geom_compact.h"
/* BEVEL: Phase 5B end */

#include "scene/attribute.h"
#include "scene/camera.h"
#include "scene/geometry.h"
#include "scene/hair.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/pointcloud.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_nodes.h"

#include "util/log.h"
#include "util/map.h"
#include "util/progress.h"
#include "util/set.h"
#include "util/string.h"
#include "util/task.h"

CCL_NAMESPACE_BEGIN

bool Geometry::need_attribute(const Scene *scene, AttributeStandard std)
{
  if (std == ATTR_STD_NONE) {
    return false;
  }

  if (scene->need_global_attribute(std)) {
    return true;
  }

  for (Node *node : used_shaders) {
    Shader *shader = static_cast<Shader *>(node);
    if (shader->attributes.find(std)) {
      return true;
    }
  }

  return false;
}

bool Geometry::need_attribute(Scene *scene, ustring name)
{
  if (name.empty()) {
    return false;
  }

  for (const Shader *shader : scene->shaders) {
    if (shader->global_attributes.find(name)) {
      return true;
    }
  }

  for (Node *node : used_shaders) {
    Shader *shader = static_cast<Shader *>(node);
    if (shader->attributes.find(name)) {
      return true;
    }
  }

  return false;
}

AttributeRequestSet Geometry::needed_attributes()
{
  AttributeRequestSet result;

  for (Node *node : used_shaders) {
    Shader *shader = static_cast<Shader *>(node);
    result.add(shader->attributes);
  }

  return result;
}

bool Geometry::has_voxel_attributes() const
{
  for (const Attribute &attr : attributes.attributes) {
    if (attr.element & ATTR_ELEMENT_VOXEL) {
      return true;
    }
  }

  return false;
}

/* Generate a normal attribute map entry from an attribute descriptor. */
static void emit_attribute_map_entry(AttributeMap *attr_map,
                                     const size_t index,
                                     const uint64_t id,
                                     const TypeDesc type,
                                     const AttributeDescriptor &desc)
{
  attr_map[index].id = id;
  attr_map[index].element = desc.element;
  attr_map[index].offset = as_uint(desc.offset);

  if (type == TypeFloat) {
    attr_map[index].type = NODE_ATTR_FLOAT;
  }
  else if (type == TypeMatrix) {
    attr_map[index].type = NODE_ATTR_MATRIX;
  }
  else if (type == TypeFloat2) {
    attr_map[index].type = NODE_ATTR_FLOAT2;
  }
  else if (type == TypeFloat4) {
    attr_map[index].type = NODE_ATTR_FLOAT4;
  }
  else if (type == TypeRGBA) {
    attr_map[index].type = NODE_ATTR_RGBA;
  }
  else if (type == TypeQuaternion) {
    attr_map[index].type = NODE_ATTR_QUATERNION;
  }
  else if (type == TypePackedSphericalHarmonicsRest) {
    attr_map[index].type = NODE_ATTR_SPHERICAL_HARMONICS_REST;
  }
  else {
    attr_map[index].type = NODE_ATTR_FLOAT3;
  }
}

/* Generate an attribute map end marker, optionally including a link to another map.
 * Links are used to connect object attribute maps to mesh attribute maps. */
static void emit_attribute_map_terminator(AttributeMap *attr_map,
                                          const size_t index,
                                          const bool chain,
                                          const uint chain_link)
{
  for (int j = 0; j < ATTR_PRIM_TYPES; j++) {
    attr_map[index + j].id = ATTR_STD_NONE;
    attr_map[index + j].element = chain;                     /* link is valid flag */
    attr_map[index + j].offset = chain ? chain_link + j : 0; /* link to the correct sub-entry */
    attr_map[index + j].type = 0;
  }
}

/* Generate all necessary attribute map entries from the attribute request. */
static void emit_attribute_mapping(AttributeMap *attr_map,
                                   const size_t index,
                                   const uint64_t id,
                                   AttributeRequest &req)
{
  emit_attribute_map_entry(attr_map, index, id, req.type, req.desc);
}

void GeometryManager::update_svm_attributes(Device * /*unused*/,
                                            DeviceScene *dscene,
                                            Scene *scene,
                                            vector<AttributeRequestSet> &geom_attributes,
                                            vector<AttributeRequestSet> &object_attributes)
{
  /* for SVM, the attributes_map table is used to lookup the offset of an
   * attribute, based on a unique shader attribute id. */
  const bool use_osl = scene->shader_manager->use_osl();

  /* compute array stride */
  size_t attr_map_size = 0;

  for (size_t i = 0; i < scene->geometry.size(); i++) {
    Geometry *geom = scene->geometry[i];
    geom->attr_map_offset = attr_map_size;

    size_t attr_count = 0;
    if (use_osl) {
      for (const AttributeRequest &req : geom_attributes[i].requests) {
        if (req.std != ATTR_STD_NONE &&
            scene->shader_manager->get_attribute_id(req.std) != (uint64_t)req.std)
        {
          attr_count += 2;
        }
        else {
          attr_count += 1;
        }
      }
    }
    else {
      attr_count = geom_attributes[i].size();
    }

    attr_map_size += (attr_count + 1) * ATTR_PRIM_TYPES;
  }

  for (size_t i = 0; i < scene->objects.size(); i++) {
    Object *object = scene->objects[i];

    /* only allocate a table for the object if it actually has attributes */
    if (object_attributes[i].size() == 0) {
      object->attr_map_offset = 0;
    }
    else {
      object->attr_map_offset = attr_map_size;
      attr_map_size += (object_attributes[i].size() + 1) * ATTR_PRIM_TYPES;
    }
  }

  if (attr_map_size == 0) {
    return;
  }

  if ((attr_map_size == dscene->attributes_map.size()) && !dscene->attributes_map.need_realloc()) {
    return;
  }

  /* create attribute map */
  AttributeMap *attr_map = dscene->attributes_map.alloc(attr_map_size);
  memset(attr_map, 0, dscene->attributes_map.size() * sizeof(*attr_map));

  for (size_t i = 0; i < scene->geometry.size(); i++) {
    Geometry *geom = scene->geometry[i];
    AttributeRequestSet &attributes = geom_attributes[i];

    /* set geometry attributes */
    size_t index = geom->attr_map_offset;

    for (AttributeRequest &req : attributes.requests) {
      uint64_t id;
      if (req.std == ATTR_STD_NONE) {
        id = scene->shader_manager->get_attribute_id(req.name);
      }
      else {
        id = scene->shader_manager->get_attribute_id(req.std);
      }

      emit_attribute_mapping(attr_map, index, id, req);
      index += ATTR_PRIM_TYPES;

      if (use_osl) {
        /* Some standard attributes are explicitly referenced via their standard ID, so add those
         * again in case they were added under a different attribute ID. */
        if (req.std != ATTR_STD_NONE && id != (uint64_t)req.std) {
          emit_attribute_mapping(attr_map, index, (uint64_t)req.std, req);
          index += ATTR_PRIM_TYPES;
        }
      }
    }

    emit_attribute_map_terminator(attr_map, index, false, 0);
  }

  for (size_t i = 0; i < scene->objects.size(); i++) {
    Object *object = scene->objects[i];
    AttributeRequestSet &attributes = object_attributes[i];

    /* set object attributes */
    if (attributes.size() > 0) {
      size_t index = object->attr_map_offset;

      for (AttributeRequest &req : attributes.requests) {
        uint64_t id;
        if (req.std == ATTR_STD_NONE) {
          id = scene->shader_manager->get_attribute_id(req.name);
        }
        else {
          id = scene->shader_manager->get_attribute_id(req.std);
        }

        emit_attribute_mapping(attr_map, index, id, req);
        index += ATTR_PRIM_TYPES;
      }

      emit_attribute_map_terminator(attr_map, index, true, object->geometry->attr_map_offset);
    }
  }

  /* copy to device */
  dscene->attributes_map.copy_to_device();
}

/* BEVEL: BV-PREP-FAST begin */
static constexpr size_t kBevelGeomCompactParallelThreshold = 16384;
static constexpr size_t kBevelGeomCompactEncodeGrainSize = 4096;

bool bevel_geom_compact_uv_eligible_parallel(const float2 *uvs, const size_t count)
{
  if (uvs == nullptr || count == 0) {
    return false;
  }
  if (count < kBevelGeomCompactParallelThreshold) {
    return bevel_geom_compact_uv_eligible(uvs, count);
  }

  std::atomic<bool> ok{true};
  parallel_for(blocked_range<size_t>(0, count, kBevelGeomCompactParallelThreshold),
               [&](const blocked_range<size_t> &r) {
                 const size_t begin = r.begin();
                 const size_t len = r.end() - begin;
                 if (len == 0 || !ok.load(std::memory_order_relaxed)) {
                   return;
                 }
                 if (!bevel_geom_compact_uv_eligible(uvs + begin, len)) {
                   ok.store(false, std::memory_order_relaxed);
                 }
               });
  return ok.load(std::memory_order_relaxed);
}

bool bevel_geom_compact_tangent_pair_eligible_parallel(const packed_float3 *tangents,
                                                       const float *signs,
                                                       const size_t count)
{
  if (tangents == nullptr || signs == nullptr || count == 0) {
    return false;
  }
  if (count < kBevelGeomCompactParallelThreshold) {
    return bevel_geom_compact_tangent_pair_eligible(tangents, signs, count);
  }

  std::atomic<bool> ok{true};
  parallel_for(blocked_range<size_t>(0, count, kBevelGeomCompactParallelThreshold),
               [&](const blocked_range<size_t> &r) {
                 const size_t begin = r.begin();
                 const size_t len = r.end() - begin;
                 if (len == 0 || !ok.load(std::memory_order_relaxed)) {
                   return;
                 }
                 if (!bevel_geom_compact_tangent_pair_eligible(
                         tangents + begin, signs + begin, len))
                 {
                   ok.store(false, std::memory_order_relaxed);
                 }
               });
  return ok.load(std::memory_order_relaxed);
}
/* BEVEL: BV-PREP-FAST end */

template<typename T> struct AttributeTableEntry {
  device_vector<T> &data;
  size_t offset;
  size_t size;

  void reserve(const size_t attr_size)
  {
    size += attr_size;
  }

  /* Templated on U since we'll want to assign float3 values to a packed_float3 device_vector. */
  template<typename U> size_t add(const U *attr_data, const size_t attr_size, const bool modified)
  {
    assert(data.size() >= offset + attr_size);
    size_t start_offset = offset;
    if (modified) {
      /* BEVEL: BV-OPTIX-ASYNC-BVH begin */
      if constexpr (std::is_same_v<T, U> && std::is_trivially_copyable_v<T>) {
        if (attr_size > 0) {
          std::memcpy(&data[offset], attr_data, attr_size * sizeof(T));
        }
      }
      else {
        for (size_t k = 0; k < attr_size; k++) {
          data[offset + k] = attr_data[k];
        }
      }
      /* BEVEL: BV-OPTIX-ASYNC-BVH end */
      data.tag_modified();
    }
    offset += attr_size;
    return start_offset;
  }

  void alloc()
  {
    data.alloc(size);
  }

  /* BEVEL: Phase 5B begin */
  template<typename Fn>
  size_t add_encoded(const size_t attr_size, const bool modified, Fn &&encode_fn)
  {
    assert(data.size() >= offset + attr_size);
    const size_t start_offset = offset;
    if (modified && attr_size > 0) {
      T *dst = &data[offset];
      if (attr_size >= kBevelGeomCompactParallelThreshold) {
        parallel_for(blocked_range<size_t>(0, attr_size, kBevelGeomCompactEncodeGrainSize),
                     [dst, &encode_fn](const blocked_range<size_t> &r) {
                       for (size_t k = r.begin(); k < r.end(); k++) {
                         dst[k] = encode_fn(k);
                       }
                     });
      }
      else {
        for (size_t k = 0; k < attr_size; k++) {
          dst[k] = encode_fn(k);
        }
      }
      data.tag_modified();
    }
    offset += attr_size;
    return start_offset;
  }
  /* BEVEL: Phase 5B end */
};

/* BEVEL: Phase 5B begin */
static bool bevel_ends_with(const string &str, const char *suffix, const size_t suffix_len)
{
  return str.size() > suffix_len &&
         str.compare(str.size() - suffix_len, suffix_len, suffix, suffix_len) == 0;
}

/* Locate a matching corner tangent + tangent_sign pair on `geom` for either member of the pair.
 * Supports standard UV tangents, undisplaced tangents, and named `<uv>.tangent` /
 * `<uv>.undisplaced_tangent` pairs. */
static bool bevel_find_tangent_pair(Geometry *geom,
                                    Attribute *attr,
                                    Attribute *&r_tangent,
                                    Attribute *&r_sign)
{
  r_tangent = nullptr;
  r_sign = nullptr;

  if (geom == nullptr || attr == nullptr || !geom->is_mesh() ||
      attr->element != ATTR_ELEMENT_CORNER)
  {
    return false;
  }

  switch (attr->std) {
    case ATTR_STD_UV_TANGENT:
      r_tangent = attr;
      r_sign = geom->attributes.find(ATTR_STD_UV_TANGENT_SIGN);
      break;
    case ATTR_STD_UV_TANGENT_SIGN:
      r_sign = attr;
      r_tangent = geom->attributes.find(ATTR_STD_UV_TANGENT);
      break;
    case ATTR_STD_UV_TANGENT_UNDISPLACED:
      r_tangent = attr;
      r_sign = geom->attributes.find(ATTR_STD_UV_TANGENT_SIGN_UNDISPLACED);
      break;
    case ATTR_STD_UV_TANGENT_SIGN_UNDISPLACED:
      r_sign = attr;
      r_tangent = geom->attributes.find(ATTR_STD_UV_TANGENT_UNDISPLACED);
      break;
    default: {
      if (attr->name.empty()) {
        return false;
      }
      const string name = attr->name.string();
      static constexpr char kTan[] = ".tangent";
      static constexpr char kSign[] = ".tangent_sign";
      static constexpr char kUndispTan[] = ".undisplaced_tangent";
      static constexpr char kUndispSign[] = ".undisplaced_tangent_sign";

      if (bevel_ends_with(name, kSign, sizeof(kSign) - 1)) {
        r_sign = attr;
        const string partner = name.substr(0, name.size() - (sizeof(kSign) - 1)) + kTan;
        r_tangent = geom->attributes.find(ustring(partner));
      }
      else if (bevel_ends_with(name, kTan, sizeof(kTan) - 1)) {
        r_tangent = attr;
        const string partner = name.substr(0, name.size() - (sizeof(kTan) - 1)) + kSign;
        r_sign = geom->attributes.find(ustring(partner));
      }
      else if (bevel_ends_with(name, kUndispSign, sizeof(kUndispSign) - 1)) {
        r_sign = attr;
        const string partner = name.substr(0, name.size() - (sizeof(kUndispSign) - 1)) +
                               kUndispTan;
        r_tangent = geom->attributes.find(ustring(partner));
      }
      else if (bevel_ends_with(name, kUndispTan, sizeof(kUndispTan) - 1)) {
        r_tangent = attr;
        const string partner = name.substr(0, name.size() - (sizeof(kUndispTan) - 1)) +
                               kUndispSign;
        r_sign = geom->attributes.find(ustring(partner));
      }
      else {
        return false;
      }
      break;
    }
  }

  if (r_tangent == nullptr || r_sign == nullptr || r_tangent == r_sign) {
    return false;
  }
  if (r_tangent->element != ATTR_ELEMENT_CORNER || r_sign->element != ATTR_ELEMENT_CORNER ||
      r_tangent->type != TypeVector || r_sign->type != TypeFloat || r_tangent->has_motion() ||
      r_sign->has_motion())
  {
    return false;
  }
  return true;
}
/* BEVEL: Phase 5B end */

class AttributeTableBuilder {
 public:
  AttributeTableBuilder(DeviceScene *dscene, const bool geom_compact_active_ = false)
      : attr_float{dscene->attributes_float, 0, 0},
        attr_float2{dscene->attributes_float2, 0, 0},
        attr_float3{dscene->attributes_float3, 0, 0},
        attr_float4{dscene->attributes_float4, 0, 0},
        attr_uchar4{dscene->attributes_uchar4, 0, 0},
        attr_normal{dscene->attributes_normal, 0, 0},
        attr_quaternion{dscene->attributes_quaternion, 0, 0},
        attr_spherical_harmonics_rest{dscene->attributes_spherical_harmonics_rest, 0, 0},
        tri_verts{dscene->tri_verts, 0, 0},
        curve_keys{dscene->curve_keys, 0, 0},
        points{dscene->points, 0, 0},
        geom_compact_active(geom_compact_active_)
  {
  }

  AttributeTableEntry<float> attr_float;
  AttributeTableEntry<float2> attr_float2;
  AttributeTableEntry<packed_float3> attr_float3;
  AttributeTableEntry<float4> attr_float4;
  AttributeTableEntry<uchar4> attr_uchar4;
  AttributeTableEntry<packed_normal> attr_normal;
  AttributeTableEntry<Quaternion> attr_quaternion;
  AttributeTableEntry<PackedSphericalHarmonicsRest> attr_spherical_harmonics_rest;

  /* Positions in dedicated arrays, gives better BVH2 performance. */
  AttributeTableEntry<packed_float3> tri_verts;
  AttributeTableEntry<float4> curve_keys;
  AttributeTableEntry<float4> points;

  /* BEVEL: Phase 5B begin */
  struct CompactTangentPair {
    Attribute *tangent = nullptr;
    Attribute *sign = nullptr;
  };

  bool geom_compact_active = false;
  /* Per-attribute packing decisions evaluated once during `reserve()` and consumed in `add()`. */
  unordered_map<const Attribute *, CompactTangentPair> compact_tangent_map;
  unordered_set<const Attribute *> compact_tangent_reserved;
  unordered_set<const Attribute *> compact_tangent_rejected;
  unordered_map<const Attribute *, int> compact_tangent_offsets;
  unordered_set<const Attribute *> compact_uv_set;

  size_t compact_tangent_pairs = 0;
  size_t compact_uv_attrs = 0;
  size_t compact_uncompressed_bytes = 0;
  size_t compact_packed_bytes = 0;

  size_t compact_saved_bytes() const
  {
    return (compact_uncompressed_bytes > compact_packed_bytes) ?
               (compact_uncompressed_bytes - compact_packed_bytes) :
               0;
  }
  /* BEVEL: Phase 5B end */

  void add(Geometry *geom,
           Attribute *mattr,
           AttributePrimitive prim,
           TypeDesc &type,
           AttributeDescriptor &desc)
  {
    if (mattr == nullptr) {
      /* attribute not found */
      desc.element = ATTR_ELEMENT_NONE;
      desc.offset = 0;
      return;
    }

    /* For hair and pointcloud, pack combined position + radius as float4. */
    if (mattr->std == ATTR_STD_POSITION && (geom->is_hair() || geom->is_pointcloud())) {
      add_position_radius(geom, mattr, type, desc);
      return;
    }
    if (mattr->std == ATTR_STD_RADIUS && (geom->is_hair() || geom->is_pointcloud())) {
      desc.element = ATTR_ELEMENT_NONE;
      desc.offset = 0;
      return;
    }

    /* BEVEL: Phase 5B begin */
    if (geom_compact_active && geom->is_mesh() && prim == ATTR_PRIM_GEOMETRY) {
      const auto tan_it = compact_tangent_map.find(mattr);
      if (tan_it != compact_tangent_map.end()) {
        const CompactTangentPair &pair = tan_it->second;
        desc.element = ATTR_ELEMENT_CORNER_OCT_TANGENT;
        type = mattr->type;

        const auto off_it = compact_tangent_offsets.find(pair.tangent);
        if (off_it != compact_tangent_offsets.end()) {
          desc.offset = off_it->second;
          return;
        }

        const size_t per_step = Attribute::element_size(geom, ATTR_ELEMENT_CORNER, prim);
        const packed_float3 *tangents = pair.tangent->data<packed_float3>();
        const float *signs = pair.sign->data<float>();
        const bool pair_modified = pair.tangent->modified || pair.sign->modified ||
                                   attr_normal.data.need_realloc();
        int offset = int(attr_normal.add_encoded(per_step, pair_modified, [&](const size_t k) {
          packed_normal pn;
          pn.value = bevel_geom_compact_encode_tangent(float3(tangents[k]), signs[k]);
          return pn;
        }));
        Mesh *mesh = static_cast<Mesh *>(geom);
        offset -= 3 * mesh->prim_offset;

        compact_tangent_offsets[pair.tangent] = offset;
        desc.offset = offset;
        return;
      }

      if (compact_uv_set.find(mattr) != compact_uv_set.end()) {
        const size_t per_step = Attribute::element_size(geom, ATTR_ELEMENT_CORNER, prim);
        const float2 *uvs = mattr->data<float2>();
        const bool uv_modified = mattr->modified || attr_normal.data.need_realloc();
        int offset = int(attr_normal.add_encoded(per_step, uv_modified, [&](const size_t k) {
          packed_normal pn;
          pn.value = bevel_geom_compact_encode_uv_unorm16(uvs[k]);
          return pn;
        }));
        Mesh *mesh = static_cast<Mesh *>(geom);
        offset -= 3 * mesh->prim_offset;

        desc.element = ATTR_ELEMENT_CORNER_UNORM16;
        desc.offset = offset;
        type = mattr->type;
        return;
      }
    }
    /* BEVEL: Phase 5B end */

    /* Store element and type. */
    desc.element = mattr->element;
    type = mattr->type;

    /* Store attribute data in arrays, including possible motion steps. */
    const size_t per_step = Attribute::element_size(geom, mattr->element, prim);
    const int num_motion = mattr->motion.size();

    const AttributeElement &element = desc.element;
    int &offset = desc.offset;

    if (mattr->element & ATTR_ELEMENT_VOXEL) {
      /* store slot in offset value */
      const ImageHandle &handle = mattr->data_voxel();
      offset = handle.kernel_id();
    }
    else if (mattr->element & ATTR_ELEMENT_IS_BYTE) {
      offset = attr_uchar4.add(mattr->data<uchar4>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_uchar4.add(mattr->data<uchar4>(step), per_step, mattr->modified);
      }
    }
    else if (mattr->element & ATTR_ELEMENT_IS_NORMAL) {
      offset = attr_normal.add(mattr->data<packed_normal>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_normal.add(mattr->data<packed_normal>(step), per_step, mattr->modified);
      }
    }
    else if (mattr->type == TypeFloat) {
      offset = attr_float.add(mattr->data<float>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_float.add(mattr->data<float>(step), per_step, mattr->modified);
      }
    }
    else if (mattr->type == TypeFloat2) {
      offset = attr_float2.add(mattr->data<float2>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_float2.add(mattr->data<float2>(step), per_step, mattr->modified);
      }
    }
    else if (mattr->type == TypeMatrix) {
      offset = attr_float4.add(
          (const float4 *)mattr->data<Transform>(), per_step * 3, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_float4.add(
            (const float4 *)mattr->data<Transform>(step), per_step * 3, mattr->modified);
      }
    }
    else if (mattr->type == TypeQuaternion) {
      offset = attr_quaternion.add(mattr->data<Quaternion>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_quaternion.add(mattr->data<Quaternion>(step), per_step, mattr->modified);
      }
    }
    else if (mattr->type == TypePackedSphericalHarmonicsRest) {
      offset = attr_spherical_harmonics_rest.add(
          mattr->data<PackedSphericalHarmonicsRest>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_spherical_harmonics_rest.add(
            mattr->data<PackedSphericalHarmonicsRest>(step), per_step, mattr->modified);
      }
    }
    else if (mattr->type == TypeFloat4 || mattr->type == TypeRGBA) {
      offset = attr_float4.add(mattr->data<float4>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        attr_float4.add(mattr->data<float4>(step), per_step, mattr->modified);
      }
    }
    else {
      AttributeTableEntry<packed_float3> &table = (mattr->std == ATTR_STD_POSITION) ? tri_verts :
                                                                                      attr_float3;
      offset = table.add(mattr->data<packed_float3>(), per_step, mattr->modified);
      for (int step = 1; step <= num_motion; step++) {
        table.add(mattr->data<packed_float3>(step), per_step, mattr->modified);
      }
    }

    /* Primitive index is global, not per object, so we sneak a correction
     * for that in here. Vertex index is per object. */
    if (geom->is_mesh() || geom->is_volume()) {
      Mesh *mesh = static_cast<Mesh *>(geom);
      if (element & ATTR_ELEMENT_FACE) {
        offset -= mesh->prim_offset;
      }
      else if (element & ATTR_ELEMENT_CORNER) {
        offset -= 3 * mesh->prim_offset;
      }
    }
    else if (geom->is_hair()) {
      Hair *hair = static_cast<Hair *>(geom);
      if (element & ATTR_ELEMENT_CURVE) {
        offset -= hair->prim_offset;
      }
    }
    else if (geom->is_pointcloud()) {
      if (element & ATTR_ELEMENT_VERTEX) {
        offset -= geom->prim_offset;
      }
    }
  }

  void reserve(Geometry *geom, Attribute *mattr, AttributePrimitive prim)
  {
    if (mattr == nullptr) {
      return;
    }

    /* BEVEL: Phase 5B begin */
    if (geom_compact_active && geom->is_mesh() && prim == ATTR_PRIM_GEOMETRY &&
        mattr->element == ATTR_ELEMENT_CORNER && !mattr->has_motion())
    {
      const size_t per_step = Attribute::element_size(geom, mattr->element, prim);
      if (per_step > 0) {
        /* 1. Paired corner tangent + sign -> 32-bit octahedral tangent+sign in `attr_normal`. */
        Attribute *pair_tangent = nullptr;
        Attribute *pair_sign = nullptr;
        if (bevel_find_tangent_pair(geom, mattr, pair_tangent, pair_sign)) {
          const auto existing_it = compact_tangent_map.find(pair_tangent);
          if (existing_it != compact_tangent_map.end()) {
            compact_tangent_map[mattr] = existing_it->second;
            compact_uncompressed_bytes += per_step * ((mattr == pair_tangent) ?
                                                          sizeof(packed_float3) :
                                                          sizeof(float));
            return;
          }
          if (compact_tangent_rejected.find(pair_tangent) == compact_tangent_rejected.end()) {
            if (pair_tangent->size == int(per_step) && pair_sign->size == int(per_step) &&
                pair_tangent->data() != nullptr && pair_sign->data() != nullptr &&
                bevel_geom_compact_tangent_pair_eligible_parallel(
                    pair_tangent->data<packed_float3>(), pair_sign->data<float>(), per_step))
            {
              const CompactTangentPair pair = {pair_tangent, pair_sign};
              compact_tangent_map[pair_tangent] = pair;
              compact_tangent_map[pair_sign] = pair;
              compact_uncompressed_bytes += per_step * ((mattr == pair_tangent) ?
                                                            sizeof(packed_float3) :
                                                            sizeof(float));
              if (compact_tangent_reserved.insert(pair_tangent).second) {
                attr_normal.reserve(per_step);
                compact_packed_bytes += per_step * sizeof(packed_normal);
                compact_tangent_pairs++;
              }
              return;
            }
            compact_tangent_rejected.insert(pair_tangent);
          }
        }

        /* 2. Corner UV (`TypeFloat2`) in `[0, 1]^2` -> UNORM16 in `attr_normal`.
         * Exclude `ATTR_STD_PTEX_UV` which `primitive_ptex()` fetches as `float3`. */
        if (mattr->type == TypeFloat2 && mattr->std != ATTR_STD_PTEX_UV &&
            mattr->size == int(per_step) && mattr->data() != nullptr &&
            bevel_geom_compact_uv_eligible_parallel(mattr->data<float2>(), per_step))
        {
          compact_uv_set.insert(mattr);
          attr_normal.reserve(per_step);
          compact_uncompressed_bytes += per_step * sizeof(float2);
          compact_packed_bytes += per_step * sizeof(packed_normal);
          compact_uv_attrs++;
          return;
        }
      }
    }
    /* BEVEL: Phase 5B end */

    /* Must match the number of steps written by add(), which is derived from
     * the attribute's own stored motion steps rather than geom->get_motion_steps(). */
    const int steps = mattr->num_motion_steps();
    const size_t size = Attribute::element_size(geom, mattr->element, prim) * steps;

    if (mattr->element & ATTR_ELEMENT_VOXEL) {
      /* pass */
    }
    else if (mattr->element & ATTR_ELEMENT_IS_BYTE) {
      attr_uchar4.reserve(size);
    }
    else if (mattr->element & ATTR_ELEMENT_IS_NORMAL) {
      attr_normal.reserve(size);
    }
    else if (mattr->type == TypeFloat) {
      attr_float.reserve(size);
    }
    else if (mattr->type == TypeFloat2) {
      attr_float2.reserve(size);
    }
    else if (mattr->type == TypeMatrix) {
      attr_float4.reserve(size * 3);
    }
    else if (mattr->type == TypeFloat4 || mattr->type == TypeRGBA) {
      attr_float4.reserve(size);
    }
    else if (mattr->type == TypeQuaternion) {
      attr_quaternion.reserve(size);
    }
    else if (mattr->type == TypePackedSphericalHarmonicsRest) {
      attr_spherical_harmonics_rest.reserve(size);
    }
    else {
      AttributeTableEntry<packed_float3> &table = (mattr->std == ATTR_STD_POSITION) ? tri_verts :
                                                                                      attr_float3;
      table.reserve(size);
    }
  }

  /* Pack combined position + radius for hair and point cloud. */
  void add_position_radius(Geometry *geom,
                           Attribute *attr_P,
                           TypeDesc &type,
                           AttributeDescriptor &desc)
  {
    Attribute *attr_R = geom->attributes.find(ATTR_STD_RADIUS);
    const size_t base_size = attr_P->size;
    const int steps = attr_P->has_motion() ? geom->get_motion_steps() : 1;
    const size_t total_size = base_size * steps;

    vector<float4> combined(total_size);
    for (int step = 0; step < steps; step++) {
      const packed_float3 *P = attr_P->data<packed_float3>(step);
      const float *R = attr_R->data<float>(step);
      const size_t dst_offset = size_t(step) * base_size;
      for (size_t i = 0; i < base_size; i++) {
        combined[dst_offset + i] = make_float4(P[i], R[i]);
      }
    }

    desc.element = attr_P->element;
    type = TypeFloat4;

    int &offset = desc.offset;
    const bool modified = attr_P->modified || attr_R->modified;
    AttributeTableEntry<float4> &table = geom->is_hair() ? curve_keys : points;
    offset = table.add(combined.data(), total_size, modified);

    /* Pointcloud uses global primitive index. */
    if (geom->is_pointcloud()) {
      offset -= geom->prim_offset;
    }
  }

  void reserve_position_radius(Geometry *geom, Attribute *attr_P)
  {
    const int steps = attr_P->has_motion() ? geom->get_motion_steps() : 1;
    const size_t total_size = attr_P->size * steps;
    AttributeTableEntry<float4> &table = geom->is_hair() ? curve_keys : points;
    table.reserve(total_size);
  }

  void alloc()
  {
    attr_float.alloc();
    attr_float2.alloc();
    attr_float3.alloc();
    attr_float4.alloc();
    attr_uchar4.alloc();
    attr_normal.alloc();
    attr_quaternion.alloc();
    attr_spherical_harmonics_rest.alloc();
    tri_verts.alloc();
    curve_keys.alloc();
    points.alloc();
  }

  void copy_to_device_if_modified()
  {
    attr_float.data.copy_to_device_if_modified();
    attr_float2.data.copy_to_device_if_modified();
    attr_float3.data.copy_to_device_if_modified();
    attr_float4.data.copy_to_device_if_modified();
    attr_uchar4.data.copy_to_device_if_modified();
    attr_normal.data.copy_to_device_if_modified();
    attr_quaternion.data.copy_to_device_if_modified();
    attr_spherical_harmonics_rest.data.copy_to_device_if_modified();
    tri_verts.data.copy_to_device_if_modified();
    curve_keys.data.copy_to_device_if_modified();
    points.data.copy_to_device_if_modified();
  }
};

void GeometryManager::device_update_attributes(Device *device,
                                               DeviceScene *dscene,
                                               Scene *scene,
                                               Progress &progress,
                                               const bool allow_geom_compact)
{
  progress.set_status("Updating Mesh", "Computing attributes");

  /* gather per mesh requested attributes. as meshes may have multiple
   * shaders assigned, this merges the requested attributes that have
   * been set per shader by the shader manager */
  vector<AttributeRequestSet> geom_attributes(scene->geometry.size());
  AttributeRequestSet global_attributes;
  scene->need_global_attributes(global_attributes);

  for (size_t i = 0; i < scene->geometry.size(); i++) {
    Geometry *geom = scene->geometry[i];

    geom->index = i;
    geom_attributes[i].add(global_attributes);

    for (Node *node : geom->get_used_shaders()) {
      Shader *shader = static_cast<Shader *>(node);
      geom_attributes[i].add(shader->attributes);
    }

    for (const Attribute &attr : geom->attributes.attributes) {
      switch (attr.std) {
        case ATTR_STD_POSITION:
        case ATTR_STD_VERTEX_NORMAL:
        case ATTR_STD_CORNER_NORMAL:
        case ATTR_STD_SHADOW_TRANSPARENCY:
          geom_attributes[i].add(attr.std);
          break;
        default:
          break;
      }
      if (geom->is_pointcloud() &&
          static_cast<PointCloud *>(geom)->get_render_as() == PointCloud::RENDER_AS_GSPLATS)
      {
        switch (attr.std) {
          case ATTR_STD_GSPLAT_RADIANCE_BASE:
          case ATTR_STD_GSPLAT_RADIANCE_SPHERICAL_HARMONICS_REST:
          case ATTR_STD_GSPLAT_SCALE:
          case ATTR_STD_GSPLAT_ROTATION:
            geom_attributes[i].add(attr.std);
            break;
          default:
            break;
        }
      }
    }
  }

  /* convert object attributes to use the same data structures as geometry ones */
  vector<AttributeRequestSet> object_attributes(scene->objects.size());
  vector<AttributeSet> object_attribute_values;

  object_attribute_values.reserve(scene->objects.size());

  for (size_t i = 0; i < scene->objects.size(); i++) {
    Object *object = scene->objects[i];
    Geometry *geom = object->geometry;
    const size_t geom_idx = geom->index;

    assert(geom_idx < scene->geometry.size() && scene->geometry[geom_idx] == geom);

    object_attribute_values.push_back(AttributeSet(geom, ATTR_PRIM_GEOMETRY));

    AttributeRequestSet &geom_requests = geom_attributes[geom_idx];
    AttributeRequestSet &attributes = object_attributes[i];
    AttributeSet &values = object_attribute_values[i];

    for (size_t j = 0; j < object->attributes.size(); j++) {
      const ParamValue &param = object->attributes[j];

      /* add attributes that are requested and not already handled by the mesh */
      if (geom_requests.find(param.name()) && !geom->attributes.find(param.name())) {
        attributes.add(param.name());

        Attribute *attr = values.add(param.name(), param.type(), ATTR_ELEMENT_OBJECT);
        assert(param.nvalues() == attr->size);
        memcpy(attr->data_for_write(), param.data(), param.datasize());
      }
    }
  }

  /* mesh attribute are stored in a single array per data type. here we fill
   * those arrays, and set the offset and element type to create attribute
   * maps next */

  /* Pre-allocate attributes to avoid arrays re-allocation which would
   * take 2x of overall attribute memory usage.
   */
  /* BEVEL: Phase 5B begin */
  const bool geom_compact_active =
      allow_geom_compact &&
      (dscene->data.kernel_features & KERNEL_FEATURE_BEVEL_GEOM_COMPACT) != 0ULL;
  AttributeTableBuilder builder(dscene, geom_compact_active);
  /* BEVEL: Phase 5B end */

  for (size_t i = 0; i < scene->geometry.size(); i++) {
    Geometry *geom = scene->geometry[i];
    AttributeRequestSet &attributes = geom_attributes[i];
    unordered_set<const Attribute *> reserved;
    for (AttributeRequest &req : attributes.requests) {
      Attribute *attr = geom->attributes.find(req);
      if (attr && !reserved.insert(attr).second) {
        /* Store attribute requested in different ways once. */
        continue;
      }
      if (attr && (geom->is_hair() || geom->is_pointcloud())) {
        /* Special cases for packed position + radius. */
        if (attr->std == ATTR_STD_POSITION) {
          builder.reserve_position_radius(geom, attr);
          continue;
        }
        if (attr->std == ATTR_STD_RADIUS) {
          continue;
        }
      }
      builder.reserve(geom, attr, ATTR_PRIM_GEOMETRY);
    }
  }

  for (size_t i = 0; i < scene->objects.size(); i++) {
    Object *object = scene->objects[i];

    for (Attribute &attr : object_attribute_values[i].attributes) {
      builder.reserve(object->geometry, &attr, ATTR_PRIM_GEOMETRY);
    }
  }

  /* BEVEL: Phase 5B begin */
  if (geom_compact_active || bevel_geom_compact_last_) {
    if (builder.attr_normal.size != dscene->attributes_normal.size() ||
        builder.attr_float.size != dscene->attributes_float.size() ||
        builder.attr_float2.size != dscene->attributes_float2.size() ||
        builder.attr_float3.size != dscene->attributes_float3.size())
    {
      dscene->attributes_map.tag_realloc();
      dscene->attributes_normal.tag_realloc();
      dscene->attributes_float.tag_realloc();
      dscene->attributes_float2.tag_realloc();
      dscene->attributes_float3.tag_realloc();
    }
  }
  /* BEVEL: Phase 5B end */

  builder.alloc();

  /* The order of those flags needs to match that of AttrKernelDataType. */
  const bool attributes_need_realloc[int(AttrKernelDataType::NUM)] = {
      dscene->attributes_float.need_realloc(),
      dscene->attributes_float2.need_realloc(),
      dscene->attributes_float3.need_realloc(),
      dscene->attributes_float4.need_realloc(),
      dscene->attributes_uchar4.need_realloc(),
      dscene->attributes_normal.need_realloc(),
      dscene->attributes_quaternion.need_realloc(),
      dscene->attributes_spherical_harmonics_rest.need_realloc(),
  };

  /* Fill in attributes. */
  for (size_t i = 0; i < scene->geometry.size(); i++) {
    Geometry *geom = scene->geometry[i];
    AttributeRequestSet &attributes = geom_attributes[i];

    unordered_map<const Attribute *, const AttributeRequest *> added;

    for (AttributeRequest &req : attributes.requests) {
      Attribute *attr = geom->attributes.find(req);

      if (attr) {
        const auto it = added.find(attr);
        if (it != added.end()) {
          /* Store attribute requested in different ways once. */
          req.type = it->second->type;
          req.desc = it->second->desc;
          continue;
        }
        added[attr] = &req;

        /* force a copy if we need to reallocate all the data */
        attr->modified |= attributes_need_realloc[int(Attribute::kernel_type(*attr))];
        /* BEVEL: Phase 5B begin */
        if (geom_compact_active) {
          attr->modified |= attributes_need_realloc[int(AttrKernelDataType::NORMAL)];
        }
        /* BEVEL: Phase 5B end */
      }

      builder.add(geom, attr, ATTR_PRIM_GEOMETRY, req.type, req.desc);

      if (progress.get_cancel()) {
        return;
      }
    }
  }

  for (size_t i = 0; i < scene->objects.size(); i++) {
    Object *object = scene->objects[i];
    AttributeRequestSet &attributes = object_attributes[i];
    AttributeSet &values = object_attribute_values[i];

    unordered_map<const Attribute *, const AttributeRequest *> added;

    for (AttributeRequest &req : attributes.requests) {
      Attribute *attr = values.find(req);

      if (attr) {
        const auto it = added.find(attr);
        if (it != added.end()) {
          /* Store attribute requested in different ways once. */
          req.type = it->second->type;
          req.desc = it->second->desc;
          continue;
        }
        added[attr] = &req;

        attr->modified |= attributes_need_realloc[int(Attribute::kernel_type(*attr))];
      }

      builder.add(object->geometry, attr, ATTR_PRIM_GEOMETRY, req.type, req.desc);

      if (progress.get_cancel()) {
        return;
      }
    }
  }

  /* create attribute lookup maps */
  if (scene->shader_manager->use_osl()) {
    update_osl_globals(device, scene);
  }

  update_svm_attributes(device, dscene, scene, geom_attributes, object_attributes);

  if (progress.get_cancel()) {
    return;
  }

  /* copy to device */
  progress.set_status("Updating Mesh", "Copying Attributes to device");

  builder.copy_to_device_if_modified();

  if (progress.get_cancel()) {
    return;
  }

  /* BEVEL: Phase 5B begin */
  if (geom_compact_active && builder.compact_saved_bytes() > 0) {
    LOG_INFO << "Bevel Geom-Compact: packed " << builder.compact_tangent_pairs
             << " tangent+sign pair(s) and " << builder.compact_uv_attrs
             << " corner UV map(s) ("
             << string_human_readable_size(builder.compact_uncompressed_bytes) << " -> "
             << string_human_readable_size(builder.compact_packed_bytes) << ", saved "
             << string_human_readable_size(builder.compact_saved_bytes()) << ").";
  }
  bevel_geom_compact_last_ = geom_compact_active;
  /* BEVEL: Phase 5B end */

  /* After mesh attributes and patch tables have been copied to device memory,
   * we need to update offsets in the objects. */
  scene->object_manager->device_update_geom_offsets(device, dscene, scene);
}

CCL_NAMESPACE_END
