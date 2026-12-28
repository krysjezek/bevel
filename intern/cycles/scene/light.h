/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "kernel/types.h"

#include "graph/node.h"

#include "scene/bevel_auto_portals.h"
#include "scene/geometry.h"

#include "util/ies.h"
#include "util/thread.h"
#include "util/types.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class Device;
class DeviceScene;
class Object;
class Progress;
class Scene;
class Shader;
/* BEVEL: BV-EMISSIVE-PRUNE begin */
struct BevelEmissivePruneData;
/* BEVEL: BV-EMISSIVE-PRUNE end */

class Light : public Geometry {
 public:
  NODE_ABSTRACT_DECLARE;

  Light(const NodeType *node_type, const Geometry::Type type);

  NODE_SOCKET_API(LightType, light_type)
  NODE_SOCKET_API(float3, strength)

  NODE_SOCKET_API(bool, cast_shadow)
  NODE_SOCKET_API(bool, use_mis)
  NODE_SOCKET_API(bool, use_caustics)

  NODE_SOCKET_API(bool, is_enabled)

  NODE_SOCKET_API(int, max_bounces)

  /* Normalize power by the surface area of the light. */
  NODE_SOCKET_API(bool, normalize)

  /* BEVEL: BV-LT04 begin */
  NODE_SOCKET_API(float, bevel_camera_mult)
  NODE_SOCKET_API(float, bevel_diffuse_mult)
  NODE_SOCKET_API(float, bevel_glossy_mult)
  NODE_SOCKET_API(float, bevel_transmission_mult)
  NODE_SOCKET_API(float, bevel_volume_mult)
  NODE_SOCKET_API(float, bevel_shadow_opacity)

  bool bevel_lt04_has_contrib_mult() const;
  bool bevel_lt04_has_non_neutral() const;
  bool bevel_lt04_has_shadow_opacity() const;
  /* BEVEL: BV-LT04 end */

  void tag_update(Scene *scene);

  /* Check whether the light has contribution the scene. */
  bool has_contribution(const Scene *scene, const Object *object);

  /* Shader */
  Shader *get_shader() const;

  virtual float area(const Transform &tfm) const = 0;

  /* Geometry */
  void compute_bounds() override;
  void apply_transform(const Transform &tfm, const bool apply_to_motion) override;
  void get_uv_tiles(ustring map, unordered_set<int> &tiles) override;
  PrimitiveType primitive_type() const override;

  void copy_to_kernel(KernelLight *klight,
                      const Scene *scene,
                      const Object *object,
                      const uint shader_flags) const;
  virtual void copy_to_kernel(KernelLight *klight,
                              const Scene *scene,
                              const Object *object) const = 0;

  virtual bool is_traceable() const = 0;

  bool is_spot_light() const;
  bool is_point_light() const;
  bool is_area_light() const;
  bool is_sun_light() const;
  bool is_background_light() const;
  bool is_distant_light() const;
  virtual bool is_portal_light() const
  {
    return false;
  }

  friend class LightManager;
  friend class LightTree;
};

class PointLight : public Light {
 public:
  NODE_DECLARE;

  PointLight();
  PointLight(const NodeType *node_type, const Geometry::Type type) : Light(node_type, type) {};

  float area(const Transform &tfm) const override;
  void copy_to_kernel(KernelLight *klight,
                      const Scene *scene,
                      const Object *object) const override;
  bool is_traceable() const override
  {
    return radius > 0.0f;
  };

  NODE_SOCKET_API(float, radius)
  NODE_SOCKET_API(bool, is_sphere)
};

class SpotLight : public PointLight {
 public:
  NODE_DECLARE;

  SpotLight();
  void copy_to_kernel(KernelLight *klight,
                      const Scene *scene,
                      const Object *object) const override;

  NODE_SOCKET_API(float, angle)
  NODE_SOCKET_API(float, smooth)
};

class AreaLight : public Light {
 public:
  NODE_DECLARE;

  AreaLight();

  float area(const Transform &tfm) const override;
  void copy_to_kernel(KernelLight *klight,
                      const Scene *scene,
                      const Object *object) const override;
  bool is_traceable() const override
  {
    return sizeu * sizev > 0.0f;
  };

  bool is_portal_light() const override
  {
    return is_portal;
  }

  NODE_SOCKET_API(float, sizeu)
  NODE_SOCKET_API(float, sizev)
  NODE_SOCKET_API(bool, ellipse)
  NODE_SOCKET_API(float, spread)
  NODE_SOCKET_API(bool, is_portal)
};

class SunLight : public Light {
 public:
  NODE_DECLARE;

  SunLight();

  float area(const Transform &tfm) const override;
  void copy_to_kernel(KernelLight *klight,
                      const Scene *scene,
                      const Object *object) const override;
  bool is_traceable() const override
  {
    return false;
  };

  NODE_SOCKET_API(float, angle)
};

class BackgroundLight : public Light {
 public:
  NODE_DECLARE;

  BackgroundLight();

  float area(const Transform &tfm) const override;
  void copy_to_kernel(KernelLight *klight,
                      const Scene *scene,
                      const Object *object) const override;
  bool is_traceable() const override
  {
    return false;
  };

  NODE_SOCKET_API(int, map_resolution)
  NODE_SOCKET_API(float, average_radiance)
};

class LightManager {
 public:
  enum : uint32_t {
    MESH_NEED_REBUILD = (1 << 0),
    EMISSIVE_MESH_MODIFIED = (1 << 1),
    LIGHT_MODIFIED = (1 << 2),
    LIGHT_ADDED = (1 << 3),
    LIGHT_REMOVED = (1 << 4),
    OBJECT_MANAGER = (1 << 5),
    SHADER_COMPILED = (1 << 6),
    SHADER_MODIFIED = (1 << 7),

    /* tag everything in the manager for an update */
    UPDATE_ALL = ~0u,

    UPDATE_NONE = 0u,
  };

  /* Need to update background (including multiple importance map) */
  bool need_update_background;

  LightManager();

  /* IES texture management */
  int add_ies(const string &content, const bool log_parsing_error);
  int add_ies_from_file(const string &filename);
  void remove_ies(const int slot);

  void device_update(Device *device, DeviceScene *dscene, Scene *scene, Progress &progress);
  void device_free(Device *device, DeviceScene *dscene, const bool free_background = true);

  void tag_update(Scene *scene, const uint32_t flag);

  bool need_update() const;

  /* Check whether there is a background light. */
  bool has_background_light(Scene *scene);

  /* BEVEL: BV-LIGHT-RAY-FAST begin */
  struct BevelPackedLightEntry {
    const Object *object;
    const Light *light;
    int light_index;
  };

  /* Build the ordered list of enabled non-portal lights mapped to `dscene->lights[]` indices.
   * When `packed_three_bucket` is false (Stock mode), emits lights in exact upstream
   * `scene->objects` order. When true (Bevel mode), emits contiguous buckets:
   *   Bucket 0: [0 .. num_distant - num_background) = LIGHT_SUN
   *   Bucket 1: [num_distant - num_background .. num_distant) = LIGHT_BACKGROUND
   *   Bucket 2: [num_distant .. num_lights) = Local lights (POINT/SPOT/AREA)
   * preserving relative order within each bucket. Used across `device_update_lights`,
   * `device_update_distribution`, and `LightTree::LightTree` so all 3 sites stay 1:1 synced. */
  static vector<BevelPackedLightEntry> bevel_build_packed_light_order(
      const Scene *scene, const bool packed_three_bucket);

  /* Return false to auto-bypass Light Tree (clearing KERNEL_FEATURE_LIGHT_TREE) in Bevel mode
   * when Light Linking is inactive and total active emitters (enabled non-portal lights plus
   * emissive mesh triangles) is <= 2. Always returns `scene->integrator->get_use_light_tree()` in
   * Stock mode. */
  static bool bevel_should_use_light_tree(const Scene *scene, const uint64_t kernel_features);
  /* BEVEL: BV-LIGHT-RAY-FAST end */

 protected:
  /* Optimization: disable light which is either unsupported or
   * which doesn't contribute to the scene or which is only used for MIS
   * and scene doesn't need MIS.
   */
  void test_enabled_lights(Scene *scene, const DeviceScene *dscene = nullptr);
  /* Count lights in the scene. */
  void count_lights(KernelIntegrator *kintegrator, const Scene *scene);

  void device_update_lights(DeviceScene *dscene, Scene *scene);
  void device_update_distribution(Device *device,
                                  DeviceScene *dscene,
                                  Scene *scene,
                                  Progress &progress,
                                  /* BEVEL: BV-EMISSIVE-PRUNE begin */
                                  const BevelEmissivePruneData *emissive_prune = nullptr
                                  /* BEVEL: BV-EMISSIVE-PRUNE end */
  );
  void device_update_tree(Device *device,
                          DeviceScene *dscene,
                          Scene *scene,
                          Progress &progress,
                          /* BEVEL: BV-EMISSIVE-PRUNE begin */
                          const BevelEmissivePruneData *emissive_prune = nullptr
                          /* BEVEL: BV-EMISSIVE-PRUNE end */
  );
  void device_update_background(Device *device,
                                DeviceScene *dscene,
                                Scene *scene,
                                Progress &progress);
  void device_update_ies(DeviceScene *dscene);

  struct IESSlot {
    IESFile ies;
    uint hash;
    int users;
  };

  vector<unique_ptr<IESSlot>> ies_slots;
  thread_mutex ies_mutex;

  bool last_background_enabled;
  int last_background_resolution;

  uint32_t update_flags;

  /* BEVEL: BV-AUTO-PORTALS begin */
  struct BevelAutoPortalsCache {
    bool valid = false;
    vector<BevelAutoPortalRect> portals;
    size_t num_glass_objects = 0;
  };
  BevelAutoPortalsCache bevel_auto_portals_cache_;
  /* BEVEL: BV-AUTO-PORTALS end */
};

CCL_NAMESPACE_END
