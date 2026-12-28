/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#include "bvh/bvh.h"

#include "device/device.h"

/* BEVEL: Phase 5B begin */
#include "kernel/features.h"
/* BEVEL: Phase 5B end */

#include "scene/attribute.h"
/* BEVEL: BV-DISP begin */
#include "scene/bevel_displacement.h"
#include "scene/bevel_image_dedupe.h" /* BEVEL: BV-SYNC-OVERLAP */
#include "scene/integrator.h"
/* BEVEL: BV-DISP end */
#include "scene/camera.h"
#include "scene/geometry.h"
#include "scene/hair.h"
#include "scene/light.h"
#include "scene/mesh.h"
#include "scene/object.h"
#include "scene/osl.h"
#include "scene/pointcloud.h"
#include "scene/scene.h"
#include "scene/shader.h"
#include "scene/shader_nodes.h"
#include "scene/stats.h"
#include "scene/volume.h"

#include "subd/split.h"

#ifdef WITH_OSL
#  include "kernel/osl/globals.h"
#endif

#include "util/log.h"
#include "util/progress.h"
#include "util/task.h"

CCL_NAMESPACE_BEGIN

/* Geometry */

NODE_ABSTRACT_DEFINE(Geometry)
{
  NodeType *type = NodeType::add("geometry_base", nullptr);

  SOCKET_UINT(motion_steps, "Motion Steps", 0);
  SOCKET_BOOLEAN(use_motion_blur, "Use Motion Blur", false);
  SOCKET_NODE_ARRAY(used_shaders, "Shaders", Shader::get_node_type());

  return type;
}

Geometry::Geometry(const NodeType *node_type, const Type type)
    : Node(node_type), geometry_type(type), attributes(this, ATTR_PRIM_GEOMETRY)
{
  need_update_rebuild = false;
  need_update_bvh_for_offset = false;

  transform_applied = false;
  transform_negative_scaled = false;
  transform_normal = transform_identity();
  bounds = BoundBox::empty;

  has_volume = false;
  has_surface_bssrdf = false;

  attr_map_offset = 0;
  prim_offset = 0;
}

Geometry::~Geometry()
{
  dereference_all_used_nodes();
}

void Geometry::clear(bool preserve_shaders)
{
  if (!preserve_shaders) {
    used_shaders.clear();
  }

  transform_applied = false;
  transform_negative_scaled = false;
  transform_normal = transform_identity();
  tag_modified();
}

const packed_float3 *Geometry::get_position() const
{
  const Attribute *attr = attributes.find(ATTR_STD_POSITION);
  return attr ? attr->data<packed_float3>() : nullptr;
}

packed_float3 *Geometry::get_position_for_write()
{
  Attribute *attr = attributes.add(ATTR_STD_POSITION);
  attr->modified = true;
  tag_modified();
  return attr->data_for_write<packed_float3>();
}

void Geometry::tag_position_modified()
{
  Attribute *attr = attributes.add(ATTR_STD_POSITION);
  attr->modified = true;
  tag_modified();
}

bool Geometry::position_is_modified() const
{
  Attribute *attr = attributes.find(ATTR_STD_POSITION);
  return (attr) ? attr->modified : false;
}

const float *Geometry::get_radius() const
{
  const Attribute *attr = attributes.find(ATTR_STD_RADIUS);
  return attr ? attr->data<float>() : nullptr;
}

float *Geometry::get_radius_for_write()
{
  Attribute *attr = attributes.add(ATTR_STD_RADIUS);
  attr->modified = true;
  tag_modified();
  return attr->data_for_write<float>();
}

void Geometry::tag_radius_modified()
{
  Attribute *attr = attributes.add(ATTR_STD_RADIUS);
  attr->modified = true;
  tag_modified();
}

bool Geometry::radius_is_modified() const
{
  Attribute *attr = attributes.find(ATTR_STD_RADIUS);
  return (attr) ? attr->modified : false;
}

float Geometry::motion_time(const int step) const
{
  return (motion_steps > 1) ? 2.0f * step / (motion_steps - 1) - 1.0f : 0.0f;
}

int Geometry::motion_step(const float time) const
{
  if (motion_steps > 1) {
    int attr_step = 0;

    for (int step = 0; step < motion_steps; step++) {
      const float step_time = motion_time(step);
      if (step_time == time) {
        return attr_step;
      }

      /* Center step is stored in a separate attribute. */
      if (step != motion_steps / 2) {
        attr_step++;
      }
    }
  }

  return -1;
}

bool Geometry::need_build_bvh(BVHLayout layout) const
{
  return is_instanced() || layout == BVH_LAYOUT_OPTIX || layout == BVH_LAYOUT_MULTI_OPTIX ||
         layout == BVH_LAYOUT_METAL || layout == BVH_LAYOUT_MULTI_OPTIX_EMBREE ||
         layout == BVH_LAYOUT_MULTI_METAL || layout == BVH_LAYOUT_MULTI_METAL_EMBREE ||
         layout == BVH_LAYOUT_HIPRT || layout == BVH_LAYOUT_MULTI_HIPRT ||
         layout == BVH_LAYOUT_MULTI_HIPRT_EMBREE || layout == BVH_LAYOUT_EMBREEGPU ||
         layout == BVH_LAYOUT_MULTI_EMBREEGPU || layout == BVH_LAYOUT_MULTI_EMBREEGPU_EMBREE;
}

bool Geometry::is_instanced() const
{
  /* Currently we treat subsurface objects as instanced.
   *
   * While it might be not very optimal for ray traversal, it avoids having
   * duplicated BVH in the memory, saving quite some space.
   */
  return !transform_applied || has_surface_bssrdf;
}

bool Geometry::has_true_displacement() const
{
  for (Node *node : used_shaders) {
    Shader *shader = static_cast<Shader *>(node);
    if ((shader->has_displacement && shader->get_displacement_method() != DISPLACE_BUMP)
        /* BEVEL: BV-DISP begin */
        || (shader->has_displacement && bevel_disp_is_shader_active(shader) &&
            bevel_disp_effective_method(shader, true) != DISPLACE_BUMP)
        /* BEVEL: BV-DISP end */
    )
    {
      return true;
    }
  }

  return false;
}

bool Geometry::has_motion_blur() const
{
  if (!use_motion_blur) {
    return false;
  }
  const Attribute *attr_P = attributes.find(ATTR_STD_POSITION);
  return attr_P && attr_P->has_motion();
}

void Geometry::tag_update(Scene *scene, bool rebuild)
{
  if (rebuild) {
    need_update_rebuild = true;
    scene->light_manager->tag_update(scene, LightManager::MESH_NEED_REBUILD);
  }
  else {
    for (Node *node : used_shaders) {
      Shader *shader = static_cast<Shader *>(node);
      if (shader->emission_sampling != EMISSION_SAMPLING_NONE) {
        scene->light_manager->tag_update(scene, LightManager::EMISSIVE_MESH_MODIFIED);
        break;
      }
    }
  }

  scene->geometry_manager->tag_update(scene, GeometryManager::GEOMETRY_MODIFIED);
}

/* Geometry Manager */

GeometryManager::GeometryManager()
{
  update_flags = UPDATE_ALL;
  need_flags_update = true;
}

GeometryManager::~GeometryManager() = default;

void GeometryManager::update_interactive_motion(Scene *scene)
{
  bool update = false;

  parallel_for(blocked_range<size_t>(0, scene->geometry.size(), 32),
               [&](const blocked_range<size_t> &r) {
                 for (size_t i = r.begin(); i != r.end(); i++) {
                   Geometry *geom = scene->geometry[i];

                   Attribute *attr_P = geom->attributes.find(ATTR_STD_POSITION);
                   if (attr_P == nullptr || !attr_P->has_motion()) {
                     continue;
                   }

                   /* Compares pointers in case center and prev are implicitly shared. */
                   const void *center = attr_P->data();
                   const void *prev = attr_P->data(1);
                   if (center == prev ||
                       std::memcmp(center, prev, attr_P->data_sizeof() * attr_P->size) == 0) {
                     continue;
                   }

                   if (geom->is_mesh()) {
                     static_cast<Mesh *>(geom)->copy_center_to_motion_step(0);
                   }
                   else if (geom->is_hair()) {
                     static_cast<Hair *>(geom)->copy_center_to_motion_step(0);
                   }
                   else if (geom->is_pointcloud()) {
                     static_cast<PointCloud *>(geom)->copy_center_to_motion_step(0);
                   }
                   attr_P->modified = update = true;
                 }
               });

  if (update) {
    tag_update(scene, TRANSFORM_MODIFIED);
  }
}

void GeometryManager::update_osl_globals(Device *device, Scene *scene)
{
#ifdef WITH_OSL
  OSLGlobals *og = device->get_cpu_osl_memory();
  if (og == nullptr) {
    /* Can happen when rendering with multiple GPUs, but no CPU (in which case the name maps filled
     * below are not used anyway) */
    return;
  }

  og->object_name_map.clear();
  og->object_names.clear();

  for (size_t i = 0; i < scene->objects.size(); i++) {
    /* set object name to object index map */
    Object *object = scene->objects[i];
    og->object_name_map[object->name] = i;
    og->object_names.push_back(object->name);
  }
#else
  (void)device;
  (void)scene;
#endif
}

static void update_device_flags_attribute(uint32_t &device_update_flags,
                                          const AttributeSet &attributes)
{
  for (const Attribute &attr : attributes.attributes) {
    if (!attr.modified) {
      continue;
    }

    const AttrKernelDataType kernel_type = Attribute::kernel_type(attr);

    switch (kernel_type) {
      case AttrKernelDataType::FLOAT: {
        device_update_flags |= ATTR_FLOAT_MODIFIED;
        break;
      }
      case AttrKernelDataType::FLOAT2: {
        device_update_flags |= ATTR_FLOAT2_MODIFIED;
        break;
      }
      case AttrKernelDataType::FLOAT3: {
        device_update_flags |= ATTR_FLOAT3_MODIFIED;
        break;
      }
      case AttrKernelDataType::FLOAT4: {
        device_update_flags |= ATTR_FLOAT4_MODIFIED;
        break;
      }
      case AttrKernelDataType::UCHAR4: {
        device_update_flags |= ATTR_UCHAR4_MODIFIED;
        break;
      }
      case AttrKernelDataType::NORMAL: {
        device_update_flags |= ATTR_NORMAL_MODIFIED;
        break;
      }
      case AttrKernelDataType::QUATERNION: {
        device_update_flags |= ATTR_QUATERNION_MODIFIED;
        break;
      }
      case AttrKernelDataType::SPHERICAL_HARMONICS_REST: {
        device_update_flags |= ATTR_SPHERICAL_HARMONICS_REST_MODIFIED;
        break;
      }
      case AttrKernelDataType::NUM: {
        break;
      }
    }
  }
}

static void update_attribute_realloc_flags(uint32_t &device_update_flags,
                                           const AttributeSet &attributes)
{
  if (attributes.modified(AttrKernelDataType::FLOAT)) {
    device_update_flags |= ATTR_FLOAT_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::FLOAT2)) {
    device_update_flags |= ATTR_FLOAT2_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::FLOAT3)) {
    device_update_flags |= ATTR_FLOAT3_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::FLOAT4)) {
    device_update_flags |= ATTR_FLOAT4_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::UCHAR4)) {
    device_update_flags |= ATTR_UCHAR4_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::NORMAL)) {
    device_update_flags |= ATTR_NORMAL_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::QUATERNION)) {
    device_update_flags |= ATTR_QUATERNION_NEEDS_REALLOC;
  }
  if (attributes.modified(AttrKernelDataType::SPHERICAL_HARMONICS_REST)) {
    device_update_flags |= ATTR_SPHERICAL_HARMONICS_REST_NEEDS_REALLOC;
  }
}

void GeometryManager::geom_calc_offset(Scene *scene, BVHLayout bvh_layout)
{
  size_t tri_size = 0;

  size_t curve_size = 0;
  size_t curve_segment_size = 0;

  size_t point_size = 0;

  size_t face_size = 0;
  size_t corner_size = 0;

  for (Geometry *geom : scene->geometry) {
    bool prim_offset_changed = false;

    if (geom->is_mesh() || geom->is_volume()) {
      Mesh *mesh = static_cast<Mesh *>(geom);

      prim_offset_changed = (mesh->prim_offset != tri_size);

      mesh->prim_offset = tri_size;

      mesh->face_offset = face_size;
      mesh->corner_offset = corner_size;

      tri_size += mesh->num_triangles();

      face_size += mesh->get_num_subd_faces();
      corner_size += mesh->subd_face_corners.size();
    }
    else if (geom->is_hair()) {
      Hair *hair = static_cast<Hair *>(geom);

      prim_offset_changed = (hair->curve_segment_offset != curve_segment_size);
      hair->curve_segment_offset = curve_segment_size;
      hair->prim_offset = curve_size;

      curve_size += hair->num_curves();
      curve_segment_size += hair->num_segments();
    }
    else if (geom->is_pointcloud()) {
      PointCloud *pointcloud = static_cast<PointCloud *>(geom);

      prim_offset_changed = (pointcloud->prim_offset != point_size);

      /* Changing Render As on point cloud is likely to change its underlying BVH type (i.e. Render
       * As Points uses hardware-accelerated point primitives, and Render As GSplats uses custom
       * primitives). */
      if (pointcloud->render_as_is_modified()) {
        geom->need_update_rebuild = true;
      }

      pointcloud->prim_offset = point_size;
      point_size += pointcloud->num_points();
    }

    if (prim_offset_changed) {
      /* Need to rebuild BVH in OptiX, since refit only allows modified mesh data.
       * Metal has optimization for static BVH, that also require a rebuild. */
      const bool need_update_rebuild = (bvh_layout == BVH_LAYOUT_OPTIX ||
                                        bvh_layout == BVH_LAYOUT_MULTI_OPTIX ||
                                        bvh_layout == BVH_LAYOUT_MULTI_OPTIX_EMBREE) ||
                                       ((bvh_layout == BVH_LAYOUT_METAL ||
                                         bvh_layout == BVH_LAYOUT_MULTI_METAL ||
                                         bvh_layout == BVH_LAYOUT_MULTI_METAL_EMBREE) &&
                                        scene->params.bvh_type == BVH_TYPE_STATIC);
      geom->need_update_rebuild |= need_update_rebuild;
      geom->need_update_bvh_for_offset = true;
    }
  }
}

void GeometryManager::device_update_preprocess(Device *device, Scene *scene, Progress &progress)
{
  /* BEVEL: Phase 5B begin */
  const bool geom_compact_active =
      (scene->dscene.data.kernel_features & KERNEL_FEATURE_BEVEL_GEOM_COMPACT) != 0ULL;
  const bool geom_compact_toggled = (geom_compact_active != bevel_geom_compact_last_);
  if (geom_compact_toggled) {
    /* Force full attribute re-upload when toggling Stock <-> Bevel Geom-Compact under persistent
     * data or interactive viewport sessions, even when no mesh geometry was otherwise modified. */
    tag_update(scene, SHADER_ATTRIBUTE_MODIFIED);
    need_flags_update = true;
  }
  /* BEVEL: Phase 5B end */

  if (!need_update() && !need_flags_update) {
    return;
  }

  uint32_t device_update_flags = 0;

  const scoped_callback_timer timer([scene](double time) {
    if (scene->update_stats) {
      scene->update_stats->geometry.times.add_entry({"device_update_preprocess", time});
    }
  });

  progress.set_status("Updating Meshes Flags");

  /* Update flags. */
  bool volume_images_updated = false;

  for (Geometry *geom : scene->geometry) {
    const bool prev_has_volume = geom->has_volume;
    geom->has_volume = false;

    update_attribute_realloc_flags(device_update_flags, geom->attributes);

    if (geom->is_mesh()) {
      Mesh *mesh = static_cast<Mesh *>(geom);
      update_attribute_realloc_flags(device_update_flags, mesh->subd_attributes);
    }

    for (Node *node : geom->get_used_shaders()) {
      Shader *shader = static_cast<Shader *>(node);
      if (shader->has_volume) {
        geom->has_volume = true;
      }

      if (shader->has_surface_bssrdf) {
        geom->has_surface_bssrdf = true;
      }

      if (shader->need_update_uvs) {
        device_update_flags |= ATTR_FLOAT2_NEEDS_REALLOC;

        /* Attributes might need to be tessellated if added. */
        if (geom->is_mesh()) {
          Mesh *mesh = static_cast<Mesh *>(geom);
          if (mesh->need_tessellation()) {
            mesh->tag_modified();
          }
        }
      }

      if (shader->need_update_attribute) {
        device_update_flags |= ATTRS_NEED_REALLOC;

        /* Attributes might need to be tessellated if added. */
        if (geom->is_mesh()) {
          Mesh *mesh = static_cast<Mesh *>(geom);
          if (mesh->need_tessellation()) {
            mesh->tag_modified();
          }
        }
      }

      if (shader->need_update_displacement) {
        /* tag displacement related sockets as modified */
        if (geom->is_mesh()) {
          Mesh *mesh = static_cast<Mesh *>(geom);
          mesh->tag_position_modified();
          mesh->tag_subd_dicing_rate_modified();
          mesh->tag_subd_max_level_modified();
          mesh->tag_subd_objecttoworld_modified();

          device_update_flags |= ATTRS_NEED_REALLOC;
        }
      }

      if (geom->is_hair()) {
        if (shader->shadow_transparency_needs_realloc) {
          device_update_flags |= ATTR_FLOAT_NEEDS_REALLOC;
        }
        if (shader->need_update_shadow_transparency) {
          Attribute *attr = geom->attributes.find(ATTR_STD_SHADOW_TRANSPARENCY);
          if (attr) {
            attr->modified = true;
          }
        }
      }
    }

    /* only check for modified attributes if we do not need to reallocate them already */
    if ((device_update_flags & ATTRS_NEED_REALLOC) == 0) {
      update_device_flags_attribute(device_update_flags, geom->attributes);
      /* don't check for subd_attributes, as if they were modified, we would need to reallocate
       * anyway */
    }

    /* Re-create volume mesh if we will rebuild or refit the BVH. Note we
     * should only do it in that case, otherwise the BVH and mesh can go
     * out of sync. */
    if (geom->is_volume() && (geom->is_modified() || (update_flags & VOLUME_MODIFIED))) {
      /* Create volume meshes if there is voxel data. */
      if (!volume_images_updated) {
        progress.set_status("Updating Meshes Volume Bounds");
        device_update_volume_images(device, scene, progress);
        volume_images_updated = true;
      }

      Volume *volume = static_cast<Volume *>(geom);
      create_volume_mesh(scene, volume, progress);

      /* always reallocate when we have a volume, as we need to rebuild the BVH */
      device_update_flags |= DEVICE_MESH_DATA_NEEDS_REALLOC;
    }

    if (geom->has_volume) {
      if (geom->is_modified()) {
        scene->volume_manager->tag_update({geom});
      }
      if (!prev_has_volume) {
        scene->volume_manager->tag_update();
      }
    }
    else if (prev_has_volume) {
      scene->volume_manager->tag_update({geom});
    }

    if (geom->is_hair()) {
      Hair *hair = static_cast<Hair *>(geom);

      if (hair->need_update_rebuild) {
        device_update_flags |= DEVICE_CURVE_DATA_NEEDS_REALLOC;
      }
      else if (hair->is_modified()) {
        device_update_flags |= DEVICE_CURVE_DATA_MODIFIED;
      }
    }

    if (geom->is_mesh()) {
      Mesh *mesh = static_cast<Mesh *>(geom);

      if (mesh->need_update_rebuild) {
        device_update_flags |= DEVICE_MESH_DATA_NEEDS_REALLOC;
      }
      else if (mesh->is_modified()) {
        device_update_flags |= DEVICE_MESH_DATA_MODIFIED;
      }
    }

    if (geom->is_pointcloud()) {
      PointCloud *pointcloud = static_cast<PointCloud *>(geom);

      if (pointcloud->need_update_rebuild) {
        device_update_flags |= DEVICE_POINT_DATA_NEEDS_REALLOC;
      }
      else if (pointcloud->is_modified()) {
        device_update_flags |= DEVICE_POINT_DATA_MODIFIED;
      }
    }
  }

  if (update_flags & (MESH_ADDED | MESH_REMOVED | MOTION_PASS_NEEDED)) {
    device_update_flags |= DEVICE_MESH_DATA_NEEDS_REALLOC;
  }

  if (update_flags & (HAIR_ADDED | HAIR_REMOVED | MOTION_PASS_NEEDED)) {
    device_update_flags |= DEVICE_CURVE_DATA_NEEDS_REALLOC;
  }

  if (update_flags & (POINT_ADDED | POINT_REMOVED | MOTION_PASS_NEEDED)) {
    device_update_flags |= DEVICE_POINT_DATA_NEEDS_REALLOC;
  }

  /* tag the device arrays for reallocation or modification */
  DeviceScene *dscene = &scene->dscene;

  if (device_update_flags & (DEVICE_MESH_DATA_NEEDS_REALLOC | DEVICE_CURVE_DATA_NEEDS_REALLOC |
                             DEVICE_POINT_DATA_NEEDS_REALLOC))
  {
    scene->bvh.reset();

    dscene->bvh_nodes.tag_realloc();
    dscene->bvh_leaf_nodes.tag_realloc();
    dscene->object_node.tag_realloc();
    dscene->prim_type.tag_realloc();
    dscene->prim_visibility.tag_realloc();
    dscene->prim_index.tag_realloc();
    dscene->prim_object.tag_realloc();
    dscene->prim_time.tag_realloc();

    if (device_update_flags & DEVICE_MESH_DATA_NEEDS_REALLOC) {
      dscene->tri_vindex.tag_realloc();
      dscene->tri_shader.tag_realloc();
    }

    if (device_update_flags & DEVICE_CURVE_DATA_NEEDS_REALLOC) {
      dscene->curves.tag_realloc();
      dscene->curve_segments.tag_realloc();
    }

    if (device_update_flags & DEVICE_POINT_DATA_NEEDS_REALLOC) {
      dscene->points_shader.tag_realloc();
    }
  }

  if ((update_flags & VISIBILITY_MODIFIED) != 0) {
    dscene->prim_visibility.tag_modified();
  }

  if (device_update_flags & ATTR_FLOAT_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_float.tag_realloc();
  }
  else if (device_update_flags & ATTR_FLOAT_MODIFIED) {
    dscene->attributes_float.tag_modified();
  }

  if (device_update_flags & ATTR_FLOAT2_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_float2.tag_realloc();
  }
  else if (device_update_flags & ATTR_FLOAT2_MODIFIED) {
    dscene->attributes_float2.tag_modified();
  }

  if (device_update_flags & ATTR_FLOAT3_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_float3.tag_realloc();
    dscene->tri_verts.tag_realloc();
    dscene->curve_keys.tag_realloc();
    dscene->points.tag_realloc();
  }
  else if (device_update_flags & ATTR_FLOAT3_MODIFIED) {
    dscene->attributes_float3.tag_modified();
  }

  if (device_update_flags & ATTR_FLOAT4_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_float4.tag_realloc();
  }
  else if (device_update_flags & ATTR_FLOAT4_MODIFIED) {
    dscene->attributes_float4.tag_modified();
  }

  if (device_update_flags & ATTR_UCHAR4_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_uchar4.tag_realloc();
  }
  else if (device_update_flags & ATTR_UCHAR4_MODIFIED) {
    dscene->attributes_uchar4.tag_modified();
  }

  if (device_update_flags & ATTR_NORMAL_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_normal.tag_realloc();
  }
  else if (device_update_flags & ATTR_NORMAL_MODIFIED) {
    dscene->attributes_normal.tag_modified();
  }

  if (device_update_flags & ATTR_QUATERNION_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_quaternion.tag_realloc();
  }
  else if (device_update_flags & ATTR_QUATERNION_MODIFIED) {
    dscene->attributes_quaternion.tag_modified();
  }

  if (device_update_flags & ATTR_SPHERICAL_HARMONICS_REST_NEEDS_REALLOC) {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_spherical_harmonics_rest.tag_realloc();
  }
  else if (device_update_flags & ATTR_SPHERICAL_HARMONICS_REST_MODIFIED) {
    dscene->attributes_spherical_harmonics_rest.tag_modified();
  }

  /* BEVEL: Phase 5B begin */
  /* Live Stock <-> Bevel Geom-Compact toggling, or any float/float2/float3 attribute realloc or
   * in-place modification while Geom-Compact is active, must reallocate and re-upload all
   * interacting attribute tables so packed entries in `attributes_normal` and `attributes_map`
   * stay strictly synchronized. */
  if (geom_compact_toggled ||
      (geom_compact_active &&
       (device_update_flags &
        (ATTR_FLOAT_NEEDS_REALLOC | ATTR_FLOAT2_NEEDS_REALLOC | ATTR_FLOAT3_NEEDS_REALLOC |
         ATTR_FLOAT_MODIFIED | ATTR_FLOAT2_MODIFIED | ATTR_FLOAT3_MODIFIED)) != 0))
  {
    dscene->attributes_map.tag_realloc();
    dscene->attributes_normal.tag_realloc();
    dscene->attributes_float.tag_realloc();
    dscene->attributes_float2.tag_realloc();
    dscene->attributes_float3.tag_realloc();
  }
  /* BEVEL: Phase 5B end */

  if (device_update_flags & DEVICE_MESH_DATA_MODIFIED) {
    /* if anything else than vertices or shaders are modified, we would need to reallocate, so
     * these are the only arrays that can be updated */
    dscene->tri_shader.tag_modified();
  }

  if (device_update_flags & DEVICE_CURVE_DATA_MODIFIED) {
    dscene->curves.tag_modified();
    dscene->curve_segments.tag_modified();
  }

  if (device_update_flags & DEVICE_POINT_DATA_MODIFIED) {
    dscene->points_shader.tag_modified();
  }

  need_flags_update = false;
}

void GeometryManager::device_update_displacement_images(Device *device,
                                                        Scene *scene,
                                                        Progress &progress)
{
  progress.set_status("Updating Displacement Images");
  ImageManager *image_manager = scene->image_manager.get();
  set<const ImageSingle *> bump_images;
#ifdef WITH_OSL
  bool has_osl_node = false;
#endif
  /* BEVEL: BV-DISP begin */
  const bool bevel_enabled = scene->integrator && scene->integrator->get_bevel_enabled();
  /* BEVEL: BV-DISP end */
  for (Geometry *geom : scene->geometry) {
    if (geom->is_modified()) {
      /* Geometry-level check for hair shadow transparency.
       * This matches the logic in the `Hair::update_shadow_transparency()`, avoiding access to
       * possible non-loaded images. */
      bool need_shadow_transparency = false;
      if (geom->is_hair()) {
        Hair *hair = static_cast<Hair *>(geom);
        need_shadow_transparency = hair->need_shadow_transparency();
      }

      for (Node *node : geom->get_used_shaders()) {
        Shader *shader = static_cast<Shader *>(node);
        /* BEVEL: BV-DISP begin */
        const bool is_true_displacement =
            shader->has_displacement &&
            (bevel_disp_effective_method(shader, bevel_enabled) != DISPLACE_BUMP);
        /* BEVEL: BV-DISP end */
        if (!is_true_displacement && !need_shadow_transparency) {
          continue;
        }
        for (ShaderNode *node : shader->graph->nodes) {
#ifdef WITH_OSL
          if (node->special_type == SHADER_SPECIAL_TYPE_OSL) {
            has_osl_node = true;
          }
#endif
          if (node->special_type != SHADER_SPECIAL_TYPE_IMAGE_SLOT) {
            continue;
          }

          ImageSlotTextureNode *image_node = static_cast<ImageSlotTextureNode *>(node);
          if (!image_node->handle.empty()) {
            image_node->handle.add_to_set(bump_images);
          }
        }
      }
    }
  }

#ifdef WITH_OSL
  /* If any OSL node is used for displacement, it may reference a texture. But it's
   * unknown which ones, so have to load them all. */
  if (has_osl_node) {
    OSLShaderManager::osl_image_handles(device, image_manager, bump_images);
  }
#endif

  image_manager->device_load_images(device, scene, progress, bump_images);
}

void GeometryManager::device_update_volume_images(Device *device, Scene *scene, Progress &progress)
{
  progress.set_status("Updating Volume Images");
  TaskPool pool;
  ImageManager *image_manager = scene->image_manager.get();
  set<const ImageSingle *> volume_images;

  for (Geometry *geom : scene->geometry) {
    if (!geom->is_modified()) {
      continue;
    }

    for (Attribute &attr : geom->attributes.attributes) {
      if (!(attr.element & ATTR_ELEMENT_VOXEL)) {
        continue;
      }

      const ImageHandle &handle = attr.data_voxel();
      if (!handle.empty()) {
        handle.add_to_set(volume_images);
      }
    }
  }

  image_manager->device_load_images(device, scene, progress, volume_images);
}

void GeometryManager::device_update(Device *device,
                                    DeviceScene *dscene,
                                    Scene *scene,
                                    Progress &progress)
{
  if (!need_update()) {
    return;
  }

  LOG_INFO << "Total " << scene->geometry.size() << " meshes.";

  bool true_displacement_used = false;
  bool curve_need_update_shadow_transparency = false;
  size_t num_tessellation = 0;
  /* BEVEL: BV-DISP begin */
  const bool bevel_enabled = scene->integrator && scene->integrator->get_bevel_enabled();
  /* BEVEL: BV-DISP end */

  {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (normals)", time});
      }
    });

    for (Geometry *geom : scene->geometry) {
      if (geom->is_modified()) {
        if (geom->is_mesh() || geom->is_volume()) {
          Mesh *mesh = static_cast<Mesh *>(geom);

          /* Test if we need tessellation and setup normals if required. */
          if (mesh->need_tessellation()) {
            num_tessellation++;
            /* OPENSUBDIV Catmull-Clark does not make use of input normals and will overwrite them.
             */
#ifdef WITH_OPENSUBDIV
            if (mesh->get_subdivision_type() != Mesh::SUBDIVISION_CATMULL_CLARK)
#endif
            {
              mesh->add_vertex_normals();
            }
          }
          else {
            mesh->add_vertex_normals();
          }

          /* Test if we need displacement. */
          /* BEVEL: BV-DISP begin */
          if (bevel_disp_geometry_has_true_displacement(mesh, bevel_enabled)) {
            true_displacement_used = true;
          }
          /* BEVEL: BV-DISP end */
        }
        else if (geom->is_pointcloud()) {
          /* Precompute gsplat bounding sphere for faster access to its bounds. */
          PointCloud *pointcloud = static_cast<PointCloud *>(geom);
          pointcloud->update_gsplat_radii();
        }
      }

      if (progress.get_cancel()) {
        return;
      }
    }

    for (Geometry *geom : scene->geometry) {
      if (geom->is_hair()) {
        Hair *hair = static_cast<Hair *>(geom);
        if (hair->need_shadow_transparency() &&
            (geom->is_modified() || hair->need_update_shadow_transparency()))
        {
          curve_need_update_shadow_transparency = true;
          break;
        }
      }

      if (progress.get_cancel()) {
        return;
      }
    }
  }

  if (progress.get_cancel()) {
    return;
  }

  /* Tessellate meshes that are using subdivision */
  const scoped_callback_timer timer([scene, num_tessellation](double time) {
    if (scene->update_stats) {
      scene->update_stats->geometry.times.add_entry(
          {(num_tessellation) ? "device_update (tessellation and tangents)" :
                                "device_update (tangents)",
           time});
    }
  });

  Camera *dicing_camera = scene->dicing_camera;
  if (num_tessellation) {
    dicing_camera->set_screen_size(dicing_camera->get_full_width(),
                                   dicing_camera->get_full_height());
    dicing_camera->update(scene);
  }

  /* BEVEL: BV-DISP begin */
  size_t bevel_disp_total_budget_bytes = 0;
  unordered_map<const Mesh *, BevelDispPreparedMeshSubd> bevel_disp_prepared;
  if (bevel_enabled && num_tessellation > 0) {
    const int budget_mb = max(scene->integrator->get_bevel_disp_vram_budget_mb(), 16);
    bevel_disp_total_budget_bytes = static_cast<size_t>(budget_mb) * 1024ULL * 1024ULL;
    bevel_disp_prepare_scene_subd_params(
        scene, dicing_camera, bevel_disp_total_budget_bytes, bevel_disp_prepared);
  }
  /* BEVEL: BV-DISP end */

  size_t i = 0;
  thread_mutex status_mutex;
  auto update_mesh_prep = [&](Mesh *mesh) {
    /* Apply generated attribute if needed or remove if not needed */
    mesh->update_generated(scene);

    if (num_tessellation && mesh->need_tessellation()) {
      {
        const thread_scoped_lock status_lock(status_mutex);
        string msg = "Tessellating ";
        if (mesh->name.empty()) {
          msg += string_printf("%u/%u", (uint)(i + 1), (uint)num_tessellation);
        }
        else {
          msg += string_printf(
              "%s %u/%u", mesh->name.c_str(), (uint)(i + 1), (uint)num_tessellation);
        }

        progress.set_status("Updating Mesh", msg);
        i++;
      }

      SubdParams subd_params(mesh);
      subd_params.dicing_rate = mesh->get_subd_dicing_rate();
      subd_params.max_level = mesh->get_subd_max_level();
      if (mesh->get_subd_adaptive_space() == Mesh::SUBDIVISION_ADAPTIVE_SPACE_PIXEL) {
        subd_params.objecttoworld = mesh->get_subd_objecttoworld();
        subd_params.camera = dicing_camera;
      }

      /* BEVEL: BV-DISP begin */
      if (bevel_enabled && bevel_disp_mesh_wants_auto_subd(mesh, true)) {
        const auto prepared_it = bevel_disp_prepared.find(mesh);
        if (prepared_it != bevel_disp_prepared.end()) {
          const BevelDispPreparedMeshSubd &prep = prepared_it->second;
          subd_params.dicing_rate = prep.dicing_rate;
          subd_params.max_level = prep.max_level;
          if (!prep.use_camera) {
            subd_params.camera = nullptr;
          }
          bevel_disp_register_mesh_split_config(mesh, prep.split_cfg);
          mesh->tessellate(subd_params);
          bevel_disp_unregister_mesh_split_config(mesh);
        }
        else {
          BevelDispSplitConfig split_cfg;
          bevel_disp_prepare_subd_params(
              mesh, scene, dicing_camera, bevel_disp_total_budget_bytes, subd_params, split_cfg);
          bevel_disp_register_mesh_split_config(mesh, split_cfg);
          mesh->tessellate(subd_params);
          bevel_disp_unregister_mesh_split_config(mesh);
        }
      }
      else {
        mesh->tessellate(subd_params);
      }
      /* BEVEL: BV-DISP end */
    }

    /* Apply tangents for generated and UVs (if any need them) or remove if not needed */
    mesh->update_tangents(scene, true);
    /* BEVEL: BV-DISP begin */
    if (!bevel_disp_geometry_has_true_displacement(mesh, bevel_enabled)) {
      mesh->update_tangents(scene, false);
    }
    /* BEVEL: BV-DISP end */
  };

  if (bevel_enabled) {
    /* BEVEL: BV-SYNC-OVERLAP begin */
    /* LPT largest-mesh-first scheduling: build a local sorted list of dirty meshes descending by
     * `num_triangles + num_subd_faces * 16` so heavy MikkTSpace/tessellation meshes start at t=0.
     * NEVER mutate `scene->geometry` so `prim_offset` and Stock bit-identity stay preserved. */
    std::vector<Mesh *> dirty_meshes;
    dirty_meshes.reserve(scene->geometry.size());
    for (Geometry *geom : scene->geometry) {
      if (geom->is_modified() && geom->is_mesh()) {
        dirty_meshes.push_back(static_cast<Mesh *>(geom));
      }
    }
    if (dirty_meshes.size() > 1) {
      dirty_meshes = bevel_lpt_order_descending(dirty_meshes, [](const Mesh *mesh) {
        return bevel_lpt_mesh_weight(mesh->num_triangles(), mesh->get_num_subd_faces());
      });
    }
    parallel_for_each(dirty_meshes.begin(), dirty_meshes.end(), [&](Mesh *mesh) {
      if (progress.get_cancel()) {
        return;
      }
      update_mesh_prep(mesh);
    });
    /* BEVEL: BV-SYNC-OVERLAP end */
  }
  else {
    parallel_for_each(scene->geometry.begin(), scene->geometry.end(), [&](Geometry *geom) {
      if (progress.get_cancel()) {
        return;
      }

      if (!(geom->is_modified() && geom->is_mesh())) {
        return;
      }

      update_mesh_prep(static_cast<Mesh *>(geom));
    });
  }

  if (progress.get_cancel()) {
    return;
  }

  /* Update images needed for true displacement. */
  if (true_displacement_used || curve_need_update_shadow_transparency) {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry(
            {"device_update (displacement: load images)", time});
      }
    });
    device_update_displacement_images(device, scene, progress);
    scene->object_manager->device_update_flags(device, dscene, scene, progress, false);
  }

  /* Device update. */
  device_free(device, dscene, false);

  const BVHLayout bvh_layout = BVHParams::best_bvh_layout(
      scene->params.bvh_layout, device->get_bvh_layout_mask(dscene->data.kernel_features));
  geom_calc_offset(scene, bvh_layout);
  if (true_displacement_used || curve_need_update_shadow_transparency) {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry(
            {"device_update (displacement: copy meshes to device)", time});
      }
    });
    device_update_mesh(device, dscene, scene, progress);
  }

  if (progress.get_cancel()) {
    return;
  }

  /* Apply transforms, to prepare for static BVH building. */
  if (scene->params.bvh_type == BVH_TYPE_STATIC) {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->object.times.add_entry(
            {"device_update (apply static transforms)", time});
      }
    });

    progress.set_status("Updating Objects", "Applying Static Transformations");
    scene->object_manager->apply_static_transforms(dscene, scene, progress);
  }

  if (progress.get_cancel()) {
    return;
  }

  /* Attributes must be uploaded to the device before displacement and hair shadow
   * transparency, which run shader evaluation. Otherwise the upload is deferred
   * until after BVH building. */
  const bool need_attributes_before_bvh = true_displacement_used ||
                                          curve_need_update_shadow_transparency;

  if (need_attributes_before_bvh) {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (attributes)", time});
      }
    });
    /* BEVEL: BV-PREP-FAST begin */
    /* Skip geom-compact scanning & encoding on the temporary pre-displacement upload; the final
     * post-BVH upload packs eligible UVs and tangents once displacement settles. */
    device_update_attributes(device, dscene, scene, progress, /*allow_geom_compact=*/false);
    /* BEVEL: BV-PREP-FAST end */
    if (progress.get_cancel()) {
      return;
    }
  }

  /* Update displacement. */
  bool displacement_done = false;
  {
    /* Copy constant data needed by shader evaluation. */
    device->const_copy_to("data", &dscene->data, sizeof(dscene->data));

    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (displacement)", time});
      }
    });

    for (Geometry *geom : scene->geometry) {
      if (geom->is_modified()) {
        if (geom->is_mesh()) {
          Mesh *mesh = static_cast<Mesh *>(geom);
          if (displace(device, scene, mesh, progress)) {
            displacement_done = true;
            need_flags_update = true;
          }
        }
      }

      if (progress.get_cancel()) {
        return;
      }
    }
  }

  if (progress.get_cancel()) {
    return;
  }

  /* Update hair shadow transparency. */
  bool curve_shadow_transparency_done = false;
  {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry(
            {"device_update (curve shadow transparency)", time});
      }
    });

    for (Geometry *geom : scene->geometry) {
      if (geom->is_hair()) {
        Hair *hair = static_cast<Hair *>(geom);
        if (hair->update_shadow_transparency(device, scene, progress)) {
          curve_shadow_transparency_done = true;
        }
      }

      if (progress.get_cancel()) {
        return;
      }
    }
  }

  if (progress.get_cancel()) {
    return;
  }

  /* Displacement and hair shadow transparency modified the geometry. Free device buffers
   * that need to be reallocated, so the BVH and attributes are rebuilt from the updated
   * data below. Freeing the attribute buffers uploaded earlier also keeps them from
   * overlapping with the temporary BVH building buffers, lowering peak memory usage. */
  if (displacement_done || curve_shadow_transparency_done) {
    device_free(device, dscene, false);
  }

  /* Update the BVH even when there is no geometry so the kernel's BVH data is still valid,
   * especially when removing all of the objects during interactive renders.
   * Also update the BVH if the transformations change, we cannot rely on tagging the Geometry
   * as modified in this case, as we may accumulate displacement if the vertices do not also
   * change. */
  bool need_update_scene_bvh = (scene->bvh == nullptr ||
                                (update_flags & (TRANSFORM_MODIFIED | VISIBILITY_MODIFIED)) != 0);
  {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (build object BVHs)", time});
      }
    });

    /* BEVEL: BV-OPTIX-ASYNC-BVH begin */
    bool bevel_batched_done = false;
    if (bevel_enabled &&
        (bvh_layout == BVH_LAYOUT_OPTIX || bvh_layout == BVH_LAYOUT_MULTI_OPTIX ||
         bvh_layout == BVH_LAYOUT_MULTI_OPTIX_EMBREE))
    {
      vector<Geometry *> dirty_geoms;
      for (Geometry *geom : scene->geometry) {
        if (geom->is_modified() || geom->need_update_bvh_for_offset) {
          need_update_scene_bvh = true;
          dirty_geoms.push_back(geom);
        }
      }

      if (dirty_geoms.size() > 1) {
        /* Compute geometry bounds in parallel before batched BVH construction. */
        parallel_for(blocked_range<size_t>(0, dirty_geoms.size()),
                     [&](const blocked_range<size_t> &r) {
                       for (size_t idx = r.begin(); idx != r.end(); ++idx) {
                         if (progress.get_cancel()) {
                           return;
                         }
                         dirty_geoms[idx]->compute_bounds();
                       }
                     });

        if (!progress.get_cancel()) {
          /* Keep dummy Object instances alive for the duration of the batched build,
           * matching Geometry::compute_bvh(). */
          vector<unique_ptr<Object>> dummy_objects;
          vector<BVH *> batch_bvhs;
          vector<bool> batch_refits;
          vector<Geometry *> newly_created_bvhs;
          dummy_objects.reserve(dirty_geoms.size());
          batch_bvhs.reserve(dirty_geoms.size());
          batch_refits.reserve(dirty_geoms.size());
          newly_created_bvhs.reserve(dirty_geoms.size());

          BVHParams bparams;
          bparams.use_spatial_split = scene->params.use_bvh_spatial_split;
          bparams.use_compact_structure = scene->params.use_bvh_compact_structure;
          bparams.bvh_layout = bvh_layout;
          bparams.use_unaligned_nodes = dscene->data.bvh.have_curves &&
                                        scene->params.use_bvh_unaligned_nodes;
          bparams.num_motion_triangle_steps = scene->params.num_bvh_time_steps;
          bparams.num_motion_curve_steps = scene->params.num_bvh_time_steps;
          bparams.num_motion_point_steps = scene->params.num_bvh_time_steps;
          bparams.bvh_type = scene->params.bvh_type;
          bparams.curve_subdivisions = scene->params.curve_subdivisions();

          for (Geometry *geom : dirty_geoms) {
            if (!geom->need_build_bvh(bvh_layout)) {
              continue;
            }

            dummy_objects.push_back(make_unique<Object>());
            Object &object = *dummy_objects.back();
            object.set_is_shadow_catcher(true);
            object.set_visibility(PATH_RAY_VISIBILITY_OBJECT_ALL);
            object.set_geometry(geom);

            vector<Geometry *> geometry;
            geometry.push_back(geom);
            vector<Object *> objects;
            objects.push_back(&object);

            if (geom->bvh && !geom->need_update_rebuild &&
                scene->params.bvh_type == BVH_TYPE_DYNAMIC)
            {
              geom->bvh->replace_geometry(geometry, objects);
              batch_bvhs.push_back(geom->bvh.get());
              batch_refits.push_back(true);
            }
            else {
              geom->bvh = BVH::create(bparams, geometry, objects, device);
              newly_created_bvhs.push_back(geom);
              batch_bvhs.push_back(geom->bvh.get());
              batch_refits.push_back(false);
            }
          }

          if (batch_bvhs.size() > 1) {
            progress.set_status("Updating Geometry BVHs",
                                string_printf("Building %u BVHs", (uint)batch_bvhs.size()));
            try {
              bevel_batched_done = device->bevel_build_bvh_batch(
                  batch_bvhs, batch_refits, progress);
            }
            catch (const std::bad_alloc &) {
              progress.set_error("Out of memory");
              bevel_batched_done = true;
            }

            if (bevel_batched_done) {
              if (!progress.get_cancel()) {
                for (Geometry *geom : dirty_geoms) {
                  geom->need_update_rebuild = false;
                  geom->need_update_bvh_for_offset = false;
                }
              }
              else {
                /* Do not leave unbuilt BVH shells marked clean if cancelled mid-batch. */
                for (Geometry *geom : newly_created_bvhs) {
                  if (geom->bvh) {
                    geom->need_update_rebuild = true;
                  }
                }
              }
            }
          }

          if (!bevel_batched_done) {
            /* Restore unbuilt BVH shells before falling back to stock per-geometry compute_bvh,
             * so BVH_TYPE_DYNAMIC does not mistake an unbuilt shell for a refittable BVH. */
            for (Geometry *geom : newly_created_bvhs) {
              geom->bvh.reset();
            }
          }
        }
      }
    }
    /* BEVEL: BV-OPTIX-ASYNC-BVH end */

    if (!bevel_batched_done) {
      size_t i = 0;
      size_t num_bvh = 0;
      for (Geometry *geom : scene->geometry) {
        if (geom->is_modified() || geom->need_update_bvh_for_offset) {
          need_update_scene_bvh = true;

          if (geom->need_build_bvh(bvh_layout)) {
            i++;
            num_bvh++;
          }

          /* Note the use of #bvh_task_pool_, see its definition for details. */
          bvh_task_pool_.push([geom, device, dscene, scene, &progress, i, &num_bvh] {
            geom->compute_bvh(device, dscene, &scene->params, &progress, i, num_bvh);
          });
        }
      }

      TaskPool::Summary summary;
      bvh_task_pool_.wait_work(&summary);
      LOG_DEBUG << "Objects BVH build pool statistics:\n" << summary.full_report();
    }
  }

  for (Shader *shader : scene->shaders) {
    shader->need_update_uvs = false;
    shader->need_update_attribute = false;
    shader->need_update_displacement = false;
    shader->need_update_shadow_transparency = false;
    shader->shadow_transparency_needs_realloc = false;
  }

  const Scene::MotionType need_motion = scene->need_motion();
  const bool motion_blur = need_motion == Scene::MOTION_BLUR;

  /* Update objects. */
  {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (compute bounds)", time});
      }
    });
    for (Object *object : scene->objects) {
      object->compute_bounds(motion_blur);
    }
  }

  if (progress.get_cancel()) {
    return;
  }

  if (need_update_scene_bvh) {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (build scene BVH)", time});
      }
    });
    device_update_bvh(device, dscene, scene, progress);
    if (progress.get_cancel()) {
      return;
    }
  }

  /* Always set BVH layout again after displacement where it was set to none,
   * to avoid ray-tracing at that stage. */
  dscene->data.bvh.bvh_layout = BVHParams::best_bvh_layout(
      scene->params.bvh_layout, device->get_bvh_layout_mask(dscene->data.kernel_features));

  /* Upload attributes to the device.
   *
   * This is deferred until after BVH building so the attribute buffers do not overlap with
   * the temporary buffers allocated during BVH building. */
  {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry({"device_update (attributes)", time});
      }
    });
    /* BEVEL: BV-PREP-FAST begin */
    device_update_attributes(device, dscene, scene, progress, /*allow_geom_compact=*/true);
    /* BEVEL: BV-PREP-FAST end */
    if (progress.get_cancel()) {
      return;
    }
  }

  {
    const scoped_callback_timer timer([scene](double time) {
      if (scene->update_stats) {
        scene->update_stats->geometry.times.add_entry(
            {"device_update (copy meshes to device)", time});
      }
    });
    device_update_mesh(device, dscene, scene, progress);
    if (progress.get_cancel()) {
      return;
    }
  }

  /* unset flags */

  for (Geometry *geom : scene->geometry) {
    geom->clear_modified();
    geom->attributes.clear_modified();

    if (geom->is_mesh()) {
      Mesh *mesh = static_cast<Mesh *>(geom);
      mesh->subd_attributes.clear_modified();
    }
  }

  update_flags = UPDATE_NONE;

  dscene->bvh_nodes.clear_modified();
  dscene->bvh_leaf_nodes.clear_modified();
  dscene->object_node.clear_modified();
  dscene->prim_type.clear_modified();
  dscene->prim_visibility.clear_modified();
  dscene->prim_index.clear_modified();
  dscene->prim_object.clear_modified();
  dscene->prim_time.clear_modified();
  dscene->tri_shader.clear_modified();
  dscene->tri_vindex.clear_modified();
  dscene->tri_verts.clear_modified();
  dscene->curves.clear_modified();
  dscene->curve_keys.clear_modified();
  dscene->curve_segments.clear_modified();
  dscene->points.clear_modified();
  dscene->points_shader.clear_modified();
  dscene->attributes_map.clear_modified();
  dscene->attributes_float.clear_modified();
  dscene->attributes_float2.clear_modified();
  dscene->attributes_float3.clear_modified();
  dscene->attributes_float4.clear_modified();
  dscene->attributes_uchar4.clear_modified();
  dscene->attributes_normal.clear_modified();
  dscene->attributes_quaternion.clear_modified();
  dscene->attributes_spherical_harmonics_rest.clear_modified();
}

void GeometryManager::device_free(Device *device, DeviceScene *dscene, bool force_free)
{
  dscene->bvh_nodes.free_if_need_realloc(force_free);
  dscene->bvh_leaf_nodes.free_if_need_realloc(force_free);
  dscene->object_node.free_if_need_realloc(force_free);
  dscene->prim_type.free_if_need_realloc(force_free);
  dscene->prim_visibility.free_if_need_realloc(force_free);
  dscene->prim_index.free_if_need_realloc(force_free);
  dscene->prim_object.free_if_need_realloc(force_free);
  dscene->prim_time.free_if_need_realloc(force_free);
  dscene->tri_shader.free_if_need_realloc(force_free);
  dscene->tri_vindex.free_if_need_realloc(force_free);
  dscene->tri_verts.free_if_need_realloc(force_free);
  dscene->curves.free_if_need_realloc(force_free);
  dscene->curve_keys.free_if_need_realloc(force_free);
  dscene->curve_segments.free_if_need_realloc(force_free);
  dscene->points.free_if_need_realloc(force_free);
  dscene->points_shader.free_if_need_realloc(force_free);
  dscene->attributes_map.free_if_need_realloc(force_free);
  dscene->attributes_float.free_if_need_realloc(force_free);
  dscene->attributes_float2.free_if_need_realloc(force_free);
  dscene->attributes_float3.free_if_need_realloc(force_free);
  dscene->attributes_float4.free_if_need_realloc(force_free);
  dscene->attributes_uchar4.free_if_need_realloc(force_free);
  dscene->attributes_normal.free_if_need_realloc(force_free);
  dscene->attributes_quaternion.free_if_need_realloc(force_free);
  dscene->attributes_spherical_harmonics_rest.free_if_need_realloc(force_free);

  /* BEVEL: Phase 5B begin */
  if (force_free) {
    bevel_geom_compact_last_ = false;
  }
  /* BEVEL: Phase 5B end */

  /* Signal for shaders like displacement not to do ray tracing. */
  dscene->data.bvh.bvh_layout = BVH_LAYOUT_NONE;

#ifdef WITH_OSL
  OSLGlobals *og = device->get_cpu_osl_memory();

  if (og) {
    og->object_name_map.clear();
    og->object_names.clear();
  }
#else
  (void)device;
#endif
}

void GeometryManager::tag_update(Scene *scene, const uint32_t flag)
{
  update_flags |= flag;

  /* do not tag the object manager for an update if it is the one who tagged us */
  if ((flag & OBJECT_MANAGER) == 0) {
    scene->object_manager->tag_update(scene, ObjectManager::GEOMETRY_MANAGER);
  }
}

bool GeometryManager::need_update() const
{
  return update_flags != UPDATE_NONE;
}

void GeometryManager::collect_statistics(const Scene *scene, RenderStats *stats)
{
  for (const Geometry *geometry : scene->geometry) {
    stats->mesh.geometry.add_entry(
        NamedSizeEntry(string(geometry->name.c_str()), geometry->get_total_size_in_bytes()));
  }
}

CCL_NAMESPACE_END
