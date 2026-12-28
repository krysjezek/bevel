/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-1 -- Fast Cut-Out Shadows (`scene.cycles.bevel_omm`): texture-space conservative
 * cut-out grid policy, status reporting, and scene manager.
 *
 * Active in both final renders and rendered viewport when enabled in Bevel mode on supported
 * devices (CPU, CUDA, OptiX). Look-neutral compared to stock Cycles: every skipped TRANSPARENT hit
 * counts toward `transparent_max_bounces` just like stock. */

#pragma once

#include <atomic>
#include <utility>
#include <vector>

#include "device/bevel_cutout_bake.h"
#include "device/bevel_cutout_cache.h"
#include "device/device.h"

#include "kernel/features.h"

#include "scene/bevel_cutout_eligibility.h"
#include "scene/bevel_glass_shadow.h"

#include "util/string.h"
#include "util/types.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class DeviceScene;
class Progress;
class Scene;

/* Default texture-space block shift: 2 -> 4x4 texel blocks (`B = 4`). */
constexpr int BEVEL_CUTOUT_DEFAULT_BLOCK_SHIFT = 2;
constexpr int BEVEL_CUTOUT_MIN_BLOCK_SHIFT = 1; /* B = 2 */
constexpr int BEVEL_CUTOUT_MAX_BLOCK_SHIFT = 3; /* B = 8 */

/* Resident cap for cut-out grids and lookup tables on non-discrete devices. */
constexpr size_t BEVEL_CUTOUT_MAX_BYTES = size_t(256) << 20;

/* Blender debug value (`--debug-value`, `bpy.app.debug_value`) reserved for cut-out test hooks. */
constexpr int BEVEL_CUTOUT_DEBUG_VALUE = 9110;

/* Debug modes for `debug_bevel_cutout_mode` (tests and diagnostics only). */
enum BevelCutoutDebugMode {
  BEVEL_CUTOUT_MODE_NORMAL = 0,
  BEVEL_CUTOUT_MODE_PROBE_OPAQUE = 1,
  BEVEL_CUTOUT_MODE_PROBE_INVERT = 2,
};

/* Resolve `debug_bevel_cutout_block_shift` (0 = default `BEVEL_CUTOUT_DEFAULT_BLOCK_SHIFT`, else
 * clamped to `[BEVEL_CUTOUT_MIN_BLOCK_SHIFT, BEVEL_CUTOUT_MAX_BLOCK_SHIFT]`). */
int bevel_cutout_resolve_block_shift(int debug_block_shift);

/* Whether `type` has a Bevel cut-out kernel implementation (CPU, CUDA, OptiX). */
bool bevel_cutout_device_supported(DeviceType type);

/* The leaf devices of a (multi-)device info. */
vector<DeviceInfo> bevel_cutout_leaf_devices(const DeviceInfo &info);

/* Scene-level policy inputs. */
struct BevelCutoutInputs {
  bool bevel_mode = false;
  bool switch_on = false;
  bool baking = false;
  bool all_devices_supported = false;
  bool osl_shading = false;
  bool light_path_transparent_depth = false;
  /* Spatial splits on CPU (Embree HQ) or CUDA (BVH2) can report a primitive twice; skipped hits
   * cannot be deduplicated against recorded hits. */
  bool spatial_splits_bvh = false;
  size_t eligible_triangles = 0;
  bool has_byte_cap = false;
  size_t byte_cap = 0;
  size_t estimated_bytes = 0;
};

enum BevelCutoutReason {
  BEVEL_CUTOUT_ON = 0,
  BEVEL_CUTOUT_OFF_STOCK,
  BEVEL_CUTOUT_OFF_SWITCH,
  BEVEL_CUTOUT_OFF_BAKE,
  BEVEL_CUTOUT_OFF_DEVICE,
  BEVEL_CUTOUT_OFF_OSL,
  BEVEL_CUTOUT_OFF_TRANSPARENT_DEPTH_NODE,
  BEVEL_CUTOUT_OFF_SPATIAL_SPLITS,
  BEVEL_CUTOUT_OFF_NO_CUTOUTS,
  BEVEL_CUTOUT_OFF_VRAM,
  BEVEL_CUTOUT_REASON_NUM,
};

BevelCutoutReason bevel_cutout_reason(const BevelCutoutInputs &in);
const char *bevel_cutout_reason_text(BevelCutoutReason r);

/* Device bake and lookup table statistics for the texture-space grid path. */
struct BevelCutoutD1Stats {
  bool valid = false;
  uint64_t generation = 0;
  size_t eligible_shaders = 0;
  size_t eligible_objects = 0;
  size_t eligible_triangles = 0;
  size_t baked_grids = 0;
  size_t cached_grids = 0;
  int block_size = 1 << BEVEL_CUTOUT_DEFAULT_BLOCK_SHIFT;
  size_t resident_bytes = 0;
  size_t scratch_bytes = 0;
  double bake_ms = 0.0;
  uint64_t verify_violations = 0;
  uint64_t verify_checked = 0;
  uint64_t known_blocks = 0;
  uint64_t total_blocks = 0;
  size_t skipped_grids = 0;
  size_t unbakeable_grids = 0;
  size_t verify_dropped_grids = 0;
  /* BEVEL: BV-GLASS-SHADOW: shaders encoded with glass-shadow sentinels in bevel_cutout_shader. */
  size_t glass_shadow_shaders = 0;
};

/* Status of the last render synchronised in this process (for `_cycles.bevel_cutout_status` and
 * the Overrides UI status line). */
struct BevelCutoutStatus {
  bool has_status = false;
  uint64_t generation = 0;
  bool active = false;
  bool preview = false;
  BevelCutoutReason reason = BEVEL_CUTOUT_OFF_SWITCH;
  int block_size = 1 << BEVEL_CUTOUT_DEFAULT_BLOCK_SHIFT;
  int debug_mode = BEVEL_CUTOUT_MODE_NORMAL;
  string text;
  BevelCutoutD1Stats stats;
  /* std::vector (not guarded ccl::vector): the last status lives in a process-wide static, which
   * the guarded allocator's exit-time leak check would otherwise report. */
  std::vector<std::pair<string, string>> shaders;
};

BevelCutoutStatus bevel_cutout_last_status();
string bevel_cutout_status_text(const BevelCutoutStatus &s);

/* Publishes updated device bake / table statistics into the process-wide last status. */
void bevel_cutout_store_stats(const BevelCutoutD1Stats &stats,
                              BevelCutoutReason deactivate_reason = BEVEL_CUTOUT_ON);

/* Per-scene Fast Cut-Out Shadows manager. */
class BevelCutoutManager {
 public:
  BevelCutoutInputs inputs;
  BevelCutoutReason reason = BEVEL_CUTOUT_OFF_SWITCH;
  /* Kernel features this manager requests (`KERNEL_FEATURE_BEVEL_CUTOUT`,
   * `KERNEL_FEATURE_BEVEL_GLASS_SHADOW`, or 0). */
  uint64_t kernel_features = 0;
  /* Eligibility of the last evaluation that got past the cheap reasons. */
  BevelCutoutScan scan;
  /* BEVEL: BV-GLASS-SHADOW: last glass-shadow eligibility scan and switch state. */
  BevelGlassShadowScan glass_scan;
  bool glass_shadow_switch = false;

  /* Effective settings for the current scene update. */
  int block_shift = BEVEL_CUTOUT_DEFAULT_BLOCK_SHIFT;
  int debug_mode = BEVEL_CUTOUT_MODE_NORMAL;
  bool verify_bake = false;

  /* Resident cap from the session's VRAM budget (set before scene update); when unset,
   * `BEVEL_CUTOUT_MAX_BYTES` applies unless overridden by `debug_bevel_cutout_cap_mb`. */
  bool has_session_cap = false;
  size_t session_byte_cap = 0;

  /* Thread-safe per-image baked grid cache (`device/bevel_cutout_cache.h`). */
  BevelCutoutCache cache;

  /* Evaluate policy from scene settings and eligibility scan, log on change, update status, and
   * return the kernel feature bit(s) to add. */
  uint64_t update_policy(Scene *scene, uint64_t features);
  uint64_t update_kernel_features(Scene *scene, uint64_t features);

  /* Signal the start of a new render so its first evaluation logs again. */
  void begin_render()
  {
    log_next_ = true;
  }

  /* BEVEL: Phase 5B #2C begin */
  /* Scoped scene-dirtiness hint passed by `Scene::device_update()` before managers clear their
   * modified flags. When `dirty == false` and all cutout settings + cached state still match,
   * `update_policy()` and `device_update()` skip redundant per-frame scene rescans on camera-only
   * persistent-data frames. Resets to `dirty = true` on `end_scene_update()` so direct callers
   * (e.g. unit tests) always perform a full scan. */
  void begin_scene_update(const bool dirty)
  {
    scene_dirty_ = dirty;
  }
  void mark_scene_dirty()
  {
    scene_dirty_ = true;
  }
  void end_scene_update()
  {
    scene_dirty_ = true;
  }
  /* BEVEL: Phase 5B #2C end */

  /* Implemented in `scene/bevel_cutout_device.cpp`:
   * - `device_update`: bakes per-image grids (reusing `cache` where valid) and uploads
   *   `bevel_cutout_shader`, `bevel_cutout_object`, `bevel_cutout_grid`, and `bevel_cutout_states`
   *   when `kernel_feature_active()` is true; frees them otherwise.
   * - `device_free`: frees resident device arrays and resets resident stats.
   * - `park_free`: frees device arrays and clears `cache`; returns bytes freed. */
  void device_update(Device *device, DeviceScene *dscene, Scene *scene, Progress &progress);
  void device_free(Device *device, DeviceScene *dscene);
  size_t park_free(Device *device, DeviceScene *dscene);

  /* Record completed device bake statistics on this manager and publish to last status. */
  void set_device_stats(const BevelCutoutD1Stats &stats,
                        BevelCutoutReason deactivate_reason = BEVEL_CUTOUT_ON);

  bool kernel_feature_active() const
  {
    return (kernel_features & KERNEL_FEATURE_BEVEL_CUTOUT) != 0;
  }

  /* BEVEL: BV-GLASS-SHADOW begin */
  bool glass_shadow_active() const
  {
    return (kernel_features & KERNEL_FEATURE_BEVEL_GLASS_SHADOW) != 0;
  }

  bool any_feature_active() const
  {
    return (kernel_features & (KERNEL_FEATURE_BEVEL_CUTOUT | KERNEL_FEATURE_BEVEL_GLASS_SHADOW)) !=
           0;
  }
  /* BEVEL: BV-GLASS-SHADOW end */

  size_t resident_bytes() const
  {
    return stats_.resident_bytes;
  }

  size_t last_scratch_bytes() const
  {
    return stats_.scratch_bytes;
  }

  const BevelCutoutD1Stats &stats() const
  {
    return stats_;
  }

  BevelCutoutStatus status() const
  {
    return status_;
  }

 private:
  BevelCutoutD1Stats stats_;
  BevelCutoutStatus status_;
  bool logged_ = false;
  string logged_text_;
  double scan_seconds_ = 0.0;
  std::atomic<bool> log_next_ = false;
  /* BEVEL: Phase 5B #2C begin */
  struct PolicyCacheKey {
    bool bevel_mode = false;
    bool switch_on = false;
    bool glass_shadow_switch = false;
    bool baking = false;
    bool preview = false;
    bool osl_shading = false;
    bool spatial_splits_bvh = false;
    int block_shift = BEVEL_CUTOUT_DEFAULT_BLOCK_SHIFT;
    int debug_mode = BEVEL_CUTOUT_MODE_NORMAL;
    bool verify_bake = false;
    uint64_t device_fingerprint = 0;
    size_t shader_count = 0;
    size_t object_count = 0;
    size_t geometry_count = 0;
    size_t byte_cap = 0;
  };
  bool scene_dirty_ = true;
  bool policy_valid_ = false;
  PolicyCacheKey cached_policy_key_;
  bool device_valid_ = false;
  uint64_t device_cached_features_ = 0;
  uint64_t device_cached_fp_ = 0;
  int device_cached_block_shift_ = BEVEL_CUTOUT_DEFAULT_BLOCK_SHIFT;
  int device_cached_debug_mode_ = BEVEL_CUTOUT_MODE_NORMAL;
  bool device_cached_verify_ = false;
  size_t device_cached_byte_cap_ = 0;
  bool device_cached_has_cutout_grids_ = false;
  bool device_cached_has_glass_shaders_ = false;
  /* BEVEL: Phase 5B #2C end */
};

/* Called once from `Scene::update_kernel_features` after every other feature is known. */
uint64_t bevel_cutout_update_kernel_features(Scene *scene, uint64_t features);

CCL_NAMESPACE_END
