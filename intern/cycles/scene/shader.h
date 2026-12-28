/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: Phase 5A begin */
#include <atomic>
/* BEVEL: Phase 5A end */

#ifdef WITH_OSL
#  include <cstdint> /* Needed before `sdlexec.h` for `int32_t` with GCC 15.1. */
/* So no context pollution happens from indirectly included windows.h */
#  ifdef _WIN32
#    include "util/windows.h"
#  endif
#  include <OSL/oslexec.h>
#endif

#include "kernel/types.h"
#include "scene/attribute.h"

#include "graph/node.h"

#include "util/map.h"
#include "util/param.h"
#include "util/string.h"
#include "util/thread.h"
#include "util/types.h"
#include "util/unique_ptr.h"

CCL_NAMESPACE_BEGIN

/* BEVEL: Phase 5A begin */
/* 12-bit Principled BSDF active-lobe bitmask for NVRTC CUDA shader specialization pruning. */
#ifndef BEVEL_PRINCIPLED_LOBE_BITS_DEFINED
#  define BEVEL_PRINCIPLED_LOBE_BITS_DEFINED
#  define BEVEL_PRINCIPLED_LOBE_ALPHA (1u << 0u)
#  define BEVEL_PRINCIPLED_LOBE_SHEEN (1u << 1u)
#  define BEVEL_PRINCIPLED_LOBE_COAT (1u << 2u)
#  define BEVEL_PRINCIPLED_LOBE_EMISSION (1u << 3u)
#  define BEVEL_PRINCIPLED_LOBE_METALLIC (1u << 4u)
#  define BEVEL_PRINCIPLED_LOBE_TRANSMISSION (1u << 5u)
#  define BEVEL_PRINCIPLED_LOBE_SUBSURFACE (1u << 6u)
#  define BEVEL_PRINCIPLED_LOBE_ANISOTROPIC (1u << 7u)
#  define BEVEL_PRINCIPLED_LOBE_THIN_FILM (1u << 8u)
#  define BEVEL_PRINCIPLED_LOBE_THIN_WALL (1u << 9u)
#  define BEVEL_PRINCIPLED_LOBE_OREN_NAYAR (1u << 10u)
#  define BEVEL_PRINCIPLED_LOBE_DISPERSION (1u << 11u)
#  define BEVEL_PRINCIPLED_LOBE_ALL 0x0FFFu
#endif
/* BEVEL: Phase 5A end */

class Device;
class DeviceScene;
class Mesh;
class Progress;
class Scene;
class ShaderGraph;
struct float3;

enum ShadingSystem { SHADINGSYSTEM_OSL, SHADINGSYSTEM_SVM };

/* Keep those in sync with the python-defined enum. */

enum VolumeSampling {
  VOLUME_SAMPLING_DISTANCE = 0,
  VOLUME_SAMPLING_EQUIANGULAR = 1,
  VOLUME_SAMPLING_MULTIPLE_IMPORTANCE = 2,

  VOLUME_NUM_SAMPLING,
};

enum VolumeInterpolation {
  VOLUME_INTERPOLATION_LINEAR = 0,
  VOLUME_INTERPOLATION_CUBIC = 1,

  VOLUME_NUM_INTERPOLATION,
};

enum DisplacementMethod {
  DISPLACE_BUMP = 0,
  DISPLACE_TRUE = 1,
  DISPLACE_BOTH = 2,

  DISPLACE_NUM_METHODS,
};

/* BEVEL: BV-LOOKDEV-CLAY begin */
/* Keep in sync with `enum_bevel_lookdev_override` in `intern/cycles/blender/addon/properties.py`. */
enum BevelLookdevOverride {
  BEVEL_LOOKDEV_OFF = 0,
  BEVEL_LOOKDEV_CLAY = 1,
  BEVEL_LOOKDEV_CLAY_PRESERVE_GLASS = 2,
  BEVEL_LOOKDEV_CLAY_WIREFRAME = 3,

  BEVEL_LOOKDEV_NUM = 4,
};
/* BEVEL: BV-LOOKDEV-CLAY end */

/* Shader describing the appearance of a Mesh, Light or Background.
 *
 * While there is only a single shader graph, it has three outputs: surface,
 * volume and displacement, that the shader manager will compile and execute
 * separately. */

class Shader : public Node {
 public:
  NODE_DECLARE

  /* shader graph */
  unique_ptr<ShaderGraph> graph;

  NODE_SOCKET_API(int, pass_id)

  /* sampling */
  NODE_SOCKET_API(EmissionSampling, emission_sampling_method)
  NODE_SOCKET_API(bool, use_transparent_shadow)
  NODE_SOCKET_API(bool, use_bump_map_correction)
  NODE_SOCKET_API(VolumeSampling, volume_sampling_method)
  NODE_SOCKET_API(int, volume_interpolation_method)
  NODE_SOCKET_API(float, volume_step_rate)

  /* displacement */
  NODE_SOCKET_API(DisplacementMethod, displacement_method)

  /* BEVEL: BV-DISP begin */
  NODE_SOCKET_API(bool, bevel_disp_one_switch)
  NODE_SOCKET_API(bool, bevel_disp_linked)
  NODE_SOCKET_API(int, bevel_disp_max_subdivisions)
  NODE_SOCKET_API(float, bevel_disp_dicing_rate)
  NODE_SOCKET_API(bool, bevel_disp_residual_bump)
  /* BEVEL: BV-DISP end */

  /* BEVEL: BV-MAT08 begin */
  NODE_SOCKET_API(bool, bevel_round_edges_cache)
  /* BEVEL: BV-MAT08 end */

  float prev_volume_step_rate;
  bool prev_has_surface_shadow_transparency;

  /* synchronization */
  bool need_update_uvs;
  bool need_update_attribute;
  bool need_update_displacement;
  bool need_update_shadow_transparency;
  bool shadow_transparency_needs_realloc;

  /* If the shader has only volume components, the surface is assumed to
   * be transparent.
   * However, graph optimization might remove the volume subgraph, but
   * since the user connected something to the volume output the surface
   * should still be transparent.
   * Therefore, has_volume_connected stores whether some volume sub-tree
   * was connected before optimization. */
  bool has_volume_connected;

  /* information about shader after compiling */
  bool has_surface;
  bool has_surface_transparent;
  bool has_surface_raytrace;
  bool has_volume;
  bool has_displacement;
  bool has_surface_bssrdf;
  bool has_bump_from_surface;
  bool has_bump_from_displacement;
  bool has_bssrdf_bump;
  bool has_surface_spatial_varying;
  bool has_volume_spatial_varying;
  bool has_volume_attribute_dependency;
  bool has_light_path_node;
  bool has_aov_output_node;
  bool has_time_dependency;
  bool has_dispersion;

  /* BEVEL: Phase 2C begin */
  bool bevel_is_arch_glass;
  bool bevel_has_rough_glass;
  bool bevel_forced_transparent;
  /* BEVEL: Phase 2C end */

  /* BEVEL: BV-LOOKDEV-CLAY begin */
  /* True when the finalized surface graph contains GlassBsdfNode, RefractionBsdfNode, or
   * PrincipledBsdfNode with Transmission Weight > 0.01 or linked (independent of BV-LT03). */
  bool bevel_has_glass;
  /* True when the finalized surface graph contains genuine transparency/cutout intent for
   * `CLAY_PRESERVE_GLASS`: TransparentBsdfNode, RayPortalBsdfNode, or PrincipledBsdfNode with
   * linked Alpha or unlinked Alpha < 0.99. Excludes near-opaque PBR library materials authored
   * with Alpha = 0.9999 and Huang hair, which set Cycles' strict `has_surface_transparent`. */
  bool bevel_has_lookdev_transparency;
  /* BEVEL: BV-LOOKDEV-CLAY end */

  /* BEVEL: BV-SVM-OPT begin */
  /* Cached `bevel_enabled && !use_osl` flag populated in `Shader::tag_update` and
   * `ShaderManager::device_update_common` for gating `NormalMapNode` / `PrincipledBsdfNode`
   * attribute pruning without touching Stock Cycles. */
  bool bevel_svm_opt_active = false;
  /* BEVEL: BV-SVM-OPT end */

  /* BEVEL: BV-DISP begin */
  /* Cached true-displacement activation state for this shader (replaces process-global set). */
  mutable bool bevel_disp_active = false;
  /* BEVEL: BV-DISP end */

  float3 emission_estimate;
  EmissionSampling emission_sampling;
  bool emission_is_constant;

  /* requested mesh attributes */
  AttributeRequestSet attributes;
  AttributeRequestSet global_attributes;

  /* determined before compiling */
  uint id;

#ifdef WITH_OSL
  /* Compiled osl shading state references. */
  struct OSLCache {
    OSL::ShaderGroupRef surface;
    OSL::ShaderGroupRef bump;
    OSL::ShaderGroupRef displacement;
    OSL::ShaderGroupRef volume;
  };
  map<Device *, OSLCache> osl_cache;
#endif

  Shader();

  /* Estimate emission of this shader based on the shader graph. This works only in very simple
   * cases. But it helps improve light importance sampling in common cases.
   *
   * If the emission is fully constant, returns true, so that shader evaluation can be skipped
   * entirely for a light. */
  void estimate_emission();

  void set_graph(unique_ptr<ShaderGraph> &&graph);
  void tag_update(Scene *scene);
  void tag_used(Scene *scene);

  /* Return true when either of the surface or displacement socket of the output node is linked.
   * This should be used to ensure that surface attributes are also requested even when only the
   * displacement socket is linked. */
  bool has_surface_link() const
  {
    return has_surface || has_displacement;
  }

  bool need_update_geometry() const;

  bool has_surface_shadow_transparency() const;
};

/* Shader Manager virtual base class
 *
 * From this the SVM and OSL shader managers are derived, that do the actual
 * shader compiling and device updating. */

class ShaderManager {
 public:
  enum : uint32_t {
    SHADER_ADDED = (1 << 0),
    SHADER_MODIFIED = (1 << 2),
    /* BEVEL: BV-LOOKDEV-CLAY begin */
    SHADER_LOOKDEV_OVERRIDE = (1 << 3),
    /* BEVEL: BV-LOOKDEV-CLAY end */

    /* tag everything in the manager for an update */
    UPDATE_ALL = ~0u,

    UPDATE_NONE = 0u,
  };

  static unique_ptr<ShaderManager> create(const int shadingsystem);
  virtual ~ShaderManager();

  virtual bool use_osl()
  {
    return false;
  }

  /* device update */
  void device_update_pre(Device *device, DeviceScene *dscene, Scene *scene, Progress &progress);
  void device_update_post(Device *device, DeviceScene *dscene, Scene *scene, Progress &progress);
  virtual void device_free(Device *device, DeviceScene *dscene, Scene *scene) = 0;

  /* get globally unique id for a type of attribute */
  virtual uint64_t get_attribute_id(ustring name);
  virtual uint64_t get_attribute_id(AttributeStandard std);

  /* get shader id for mesh faces */
  int get_shader_id(const Shader *shader, bool smooth = false);

  /* add default shaders to scene, to use as default for things that don't
   * have any shader assigned explicitly */
  static void add_default(Scene *scene);

  /* Selective nodes compilation. */
  uint64_t get_kernel_features(Scene *scene);

  float linear_rgb_to_gray(const float3 c);
  float3 rec709_to_scene_linear(const float3 c);

  string get_cryptomatte_materials(Scene *scene);

  void tag_update(Scene *scene, const uint32_t flag);

  bool need_update() const;

  void init_xyz_transforms();

  const string &get_scene_linear_interop_id()
  {
    return scene_linear_interop_id;
  }

  /* BEVEL: Phase 5A + 7B begin */
  /* Host-only closure, Principled BSDF lobe, per-slot domain SVM mask, peak stack, and max
   * surface closure metadata populated during SVM shader compilation for CUDA NVRTC
   * specialization pruning (`.bvcs` abi_version = 3). */
  static constexpr int BEVEL_SPEC_SLOT_SHADOW = 0;
  static constexpr int BEVEL_SPEC_SLOT_SURFACE = 1;
  static constexpr int BEVEL_SPEC_SLOT_LIGHT_BG = 2;
  static constexpr int BEVEL_SPEC_SLOT_VOLUME = 3;
  static constexpr int BEVEL_SPEC_NUM_SLOTS = 4;

  void bevel_reset_spec_masks()
  {
    bevel_used_closure_mask_.store(0ULL, std::memory_order_relaxed);
    bevel_used_principled_lobe_mask_.store(0U, std::memory_order_relaxed);
    for (int s = 0; s < BEVEL_SPEC_NUM_SLOTS; ++s) {
      bevel_slot_svm_mask_lo_[s] = 0ULL;
      bevel_slot_svm_mask_hi_[s] = 0ULL;
      bevel_slot_peak_stack_[s] = 0;
    }
    bevel_max_surface_closures_ = 0;
    bevel_spec_masks_recorded_.store(false, std::memory_order_relaxed);
  }

  void bevel_mark_spec_masks_recorded()
  {
    bevel_spec_masks_recorded_.store(true, std::memory_order_release);
  }

  bool bevel_has_recorded_spec_masks() const
  {
    return bevel_spec_masks_recorded_.load(std::memory_order_acquire);
  }

  void bevel_record_closure_type(const ClosureType type)
  {
    const uint idx = uint(type);
    if (idx < 64u) {
      bevel_used_closure_mask_.fetch_or(1ULL << uint64_t(idx), std::memory_order_relaxed);
    }
  }

  void bevel_record_principled_lobes(const uint32_t lobes)
  {
    bevel_used_principled_lobe_mask_.fetch_or(lobes, std::memory_order_relaxed);
  }

  uint64_t bevel_get_used_closure_mask() const
  {
    return bevel_used_closure_mask_.load(std::memory_order_acquire);
  }

  uint32_t bevel_get_used_principled_lobe_mask() const
  {
    return bevel_used_principled_lobe_mask_.load(std::memory_order_acquire);
  }

  void bevel_set_slot_spec_data(const int slot,
                                const uint64_t svm_lo,
                                const uint64_t svm_hi,
                                const int peak_stack)
  {
    if (slot >= 0 && slot < BEVEL_SPEC_NUM_SLOTS) {
      bevel_slot_svm_mask_lo_[slot] = svm_lo;
      bevel_slot_svm_mask_hi_[slot] = svm_hi;
      bevel_slot_peak_stack_[slot] = peak_stack;
    }
  }

  void bevel_set_max_surface_closures(const int count)
  {
    bevel_max_surface_closures_ = count;
  }

  uint64_t bevel_get_slot_svm_mask_lo(const int slot) const
  {
    return (slot >= 0 && slot < BEVEL_SPEC_NUM_SLOTS) ? bevel_slot_svm_mask_lo_[slot] : 0ULL;
  }

  uint64_t bevel_get_slot_svm_mask_hi(const int slot) const
  {
    return (slot >= 0 && slot < BEVEL_SPEC_NUM_SLOTS) ? bevel_slot_svm_mask_hi_[slot] : 0ULL;
  }

  int bevel_get_slot_peak_stack(const int slot) const
  {
    return (slot >= 0 && slot < BEVEL_SPEC_NUM_SLOTS) ? bevel_slot_peak_stack_[slot] : 0;
  }

  int bevel_get_max_surface_closures() const
  {
    return bevel_max_surface_closures_;
  }
  /* BEVEL: Phase 5A + 7B end */

  /* BEVEL: BV-LOOKDEV-CLAY begin */
  /* Live viewport-only clay / clay+glass / clay+wireframe lookdev override via in-place SVM
   * jump-table hot-swap. Safe no-op on OSLShaderManager. Tags only `SHADER_LOOKDEV_OVERRIDE`
   * (never `SHADER_MODIFIED`) so no shader graph recompile or BVH/mesh/image re-sync occurs. */
  virtual void set_bevel_lookdev_override(Scene *scene, BevelLookdevOverride mode);
  BevelLookdevOverride get_bevel_lookdev_override() const
  {
    return bevel_lookdev_override_;
  }
  /* BEVEL: BV-LOOKDEV-CLAY end */

 protected:
  ShaderManager();

  uint32_t update_flags;

  using AttributeIDMap = unordered_map<ustring, uint64_t>;
  AttributeIDMap unique_attribute_id;

  static thread_mutex lookup_table_mutex;

  unordered_map<const float *, size_t> bsdf_tables;
  size_t thin_film_table_offset_;

  thread_spin_lock attribute_lock_;

  float3 xyz_to_r;
  float3 xyz_to_g;
  float3 xyz_to_b;
  float3 rgb_to_y;
  float3 white_xyz;
  float3 rec709_to_r;
  float3 rec709_to_g;
  float3 rec709_to_b;
  string scene_linear_interop_id;
  vector<float> thin_film_table;

  template<std::size_t n>
  size_t ensure_bsdf_table(DeviceScene *dscene, Scene *scene, const float (&table)[n])
  {
    return ensure_bsdf_table_impl(dscene, scene, table, n);
  }
  size_t ensure_bsdf_table_impl(DeviceScene *dscene,
                                Scene *scene,
                                const float *table,
                                const size_t n);

  void compute_thin_film_table(const Transform &xyz_to_rgb);

  uint64_t get_graph_kernel_features(ShaderGraph *graph);

  virtual void device_update_specific(Device *device,
                                      DeviceScene *dscene,
                                      Scene *scene,
                                      Progress &progress) = 0;

  void device_update_common(Device *device, DeviceScene *dscene, Scene *scene, Progress &progress);
  void device_free_common(Device *device, DeviceScene *dscene, Scene *scene);

  /* BEVEL: Phase 5A + 7B begin */
  std::atomic<uint64_t> bevel_used_closure_mask_{0ULL};
  std::atomic<uint32_t> bevel_used_principled_lobe_mask_{0U};
  uint64_t bevel_slot_svm_mask_lo_[BEVEL_SPEC_NUM_SLOTS] = {0ULL, 0ULL, 0ULL, 0ULL};
  uint64_t bevel_slot_svm_mask_hi_[BEVEL_SPEC_NUM_SLOTS] = {0ULL, 0ULL, 0ULL, 0ULL};
  int bevel_slot_peak_stack_[BEVEL_SPEC_NUM_SLOTS] = {0, 0, 0, 0};
  int bevel_max_surface_closures_ = 0;
  std::atomic<bool> bevel_spec_masks_recorded_{false};
  /* BEVEL: Phase 5A + 7B end */

  /* BEVEL: BV-LOOKDEV-CLAY begin */
  virtual bool bevel_can_fast_swap_lookdev(const Scene * /*scene*/,
                                           const DeviceScene * /*dscene*/) const
  {
    return false;
  }

  BevelLookdevOverride bevel_lookdev_override_ = BEVEL_LOOKDEV_OFF;
  /* BEVEL: BV-LOOKDEV-CLAY end */
};

CCL_NAMESPACE_END
