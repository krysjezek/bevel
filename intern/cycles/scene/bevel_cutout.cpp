/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-1 -- Fast Cut-Out Shadows policy, status formatting, and manager. */

#include "scene/bevel_cutout.h"

#include <algorithm>

#include "kernel/features.h"

#include "scene/bake.h"
#include "scene/integrator.h"
#include "scene/scene.h"
#include "scene/shader.h"

#include "util/log.h"
#include "util/math_base.h"
#include "util/thread.h"
#include "util/time.h"

CCL_NAMESPACE_BEGIN

int bevel_cutout_resolve_block_shift(const int debug_block_shift)
{
  if (debug_block_shift <= 0) {
    return BEVEL_CUTOUT_DEFAULT_BLOCK_SHIFT;
  }
  return clamp(debug_block_shift, BEVEL_CUTOUT_MIN_BLOCK_SHIFT, BEVEL_CUTOUT_MAX_BLOCK_SHIFT);
}

bool bevel_cutout_device_supported(const DeviceType type)
{
  switch (type) {
    case DEVICE_CPU:
    case DEVICE_CUDA:
    case DEVICE_OPTIX:
      return true;
    case DEVICE_HIP:
    case DEVICE_HIPRT:
    case DEVICE_METAL:
    case DEVICE_ONEAPI:
    case DEVICE_NONE:
    case DEVICE_MULTI:
    case DEVICE_DUMMY:
      break;
  }
  return false;
}

vector<DeviceInfo> bevel_cutout_leaf_devices(const DeviceInfo &info)
{
  if (info.type != DEVICE_MULTI) {
    return {info};
  }
  vector<DeviceInfo> out;
  for (const DeviceInfo &sub : info.multi_devices) {
    const vector<DeviceInfo> leaves = bevel_cutout_leaf_devices(sub);
    out.insert(out.end(), leaves.begin(), leaves.end());
  }
  return out;
}

BevelCutoutReason bevel_cutout_reason(const BevelCutoutInputs &in)
{
  /* Cheapest and most specific first: Stock mode wins over everything. */
  if (!in.bevel_mode) {
    return BEVEL_CUTOUT_OFF_STOCK;
  }
  if (!in.switch_on) {
    return BEVEL_CUTOUT_OFF_SWITCH;
  }
  if (in.baking) {
    return BEVEL_CUTOUT_OFF_BAKE;
  }
  if (!in.all_devices_supported) {
    return BEVEL_CUTOUT_OFF_DEVICE;
  }
  if (in.osl_shading) {
    return BEVEL_CUTOUT_OFF_OSL;
  }
  if (in.spatial_splits_bvh) {
    /* Spatial splits on CPU/CUDA can report a primitive twice; skipped hits cannot be
     * deduplicated against recorded hits. */
    return BEVEL_CUTOUT_OFF_SPATIAL_SPLITS;
  }
  if (in.light_path_transparent_depth) {
    /* Shadow-ray shader evaluations would see different transparent depths. */
    return BEVEL_CUTOUT_OFF_TRANSPARENT_DEPTH_NODE;
  }
  if (in.eligible_triangles == 0) {
    return BEVEL_CUTOUT_OFF_NO_CUTOUTS;
  }
  if (in.has_byte_cap && (in.byte_cap == 0 || in.estimated_bytes > in.byte_cap)) {
    return BEVEL_CUTOUT_OFF_VRAM;
  }
  return BEVEL_CUTOUT_ON;
}

const char *bevel_cutout_reason_text(const BevelCutoutReason r)
{
  switch (r) {
    case BEVEL_CUTOUT_ON:
      return "on";
    case BEVEL_CUTOUT_OFF_STOCK:
      return "Stock Cycles mode";
    case BEVEL_CUTOUT_OFF_SWITCH:
      return "switched off";
    case BEVEL_CUTOUT_OFF_BAKE:
      return "baking";
    case BEVEL_CUTOUT_OFF_DEVICE:
      return "not supported on this device";
    case BEVEL_CUTOUT_OFF_OSL:
      return "OSL";
    case BEVEL_CUTOUT_OFF_TRANSPARENT_DEPTH_NODE:
      return "a shader reads Light Path Transparent Depth";
    case BEVEL_CUTOUT_OFF_SPATIAL_SPLITS:
      return "spatial splits (CPU / CUDA)";
    case BEVEL_CUTOUT_OFF_NO_CUTOUTS:
      return "no image cut-outs with Transparent Shadows";
    case BEVEL_CUTOUT_OFF_VRAM:
      return "not enough memory";
    case BEVEL_CUTOUT_REASON_NUM:
      break;
  }
  return "unknown";
}

string bevel_cutout_status_text(const BevelCutoutStatus &s)
{
  if (s.reason != BEVEL_CUTOUT_ON) {
    return string("off (") + bevel_cutout_reason_text(s.reason) + ")";
  }
  string text = string_printf("on (B%d)", s.block_size);
  if (s.debug_mode == BEVEL_CUTOUT_MODE_PROBE_OPAQUE) {
    text += ", debug probe (image changed)";
  }
  else if (s.debug_mode == BEVEL_CUTOUT_MODE_PROBE_INVERT) {
    text += ", debug probe inverted (image changed)";
  }
  if (s.stats.valid && s.stats.skipped_grids > 0) {
    text += ", partial: VRAM";
  }
  return text;
}

namespace {

thread_mutex bevel_cutout_status_mutex;
BevelCutoutStatus bevel_cutout_status_last;
uint64_t bevel_cutout_status_generation = 0;
uint64_t bevel_cutout_stats_generation = 0;

void apply_stats_to_status(BevelCutoutStatus &st,
                           const BevelCutoutD1Stats &stats,
                           const BevelCutoutReason deactivate_reason,
                           const BevelCutoutReason policy_reason)
{
  st.stats = stats;
  if (stats.block_size > 0) {
    st.block_size = stats.block_size;
  }
  if (deactivate_reason != BEVEL_CUTOUT_ON &&
      (st.reason == BEVEL_CUTOUT_ON || policy_reason == BEVEL_CUTOUT_ON))
  {
    st.reason = deactivate_reason;
    st.active = false;
  }
  else if (deactivate_reason == BEVEL_CUTOUT_ON && policy_reason == BEVEL_CUTOUT_ON &&
           stats.valid && (stats.baked_grids + stats.cached_grids > 0))
  {
    st.reason = BEVEL_CUTOUT_ON;
    st.active = true;
  }
  st.text = bevel_cutout_status_text(st);
}

}  // namespace

BevelCutoutStatus bevel_cutout_last_status()
{
  const thread_scoped_lock lock(bevel_cutout_status_mutex);
  return bevel_cutout_status_last;
}

void bevel_cutout_store_stats(const BevelCutoutD1Stats &stats,
                              const BevelCutoutReason deactivate_reason)
{
  const thread_scoped_lock lock(bevel_cutout_status_mutex);
  BevelCutoutD1Stats stamped = stats;
  stamped.generation = ++bevel_cutout_stats_generation;
  apply_stats_to_status(
      bevel_cutout_status_last, stamped, deactivate_reason, bevel_cutout_status_last.reason);
}

void BevelCutoutManager::set_device_stats(const BevelCutoutD1Stats &stats,
                                          const BevelCutoutReason deactivate_reason)
{
  stats_ = stats;
  {
    const thread_scoped_lock lock(bevel_cutout_status_mutex);
    stats_.generation = ++bevel_cutout_stats_generation;
    apply_stats_to_status(status_, stats_, deactivate_reason, reason);
    bevel_cutout_status_last = status_;
  }
}

uint64_t BevelCutoutManager::update_policy(Scene *scene, const uint64_t features)
{
  const Integrator *integrator = scene->integrator;
  const bool preview = !scene->params.background;

  BevelCutoutInputs in;
  in.bevel_mode = integrator->get_bevel_enabled();
  in.switch_on = integrator->get_bevel_cutout_switch();
  in.baking = integrator->get_bevel_cutout_baking() ||
              (scene->bake_manager && scene->bake_manager->get_baking());
  /* BEVEL: BV-GLASS-SHADOW begin */
  glass_shadow_switch = integrator->get_bevel_glass_shadow();
  /* BEVEL: BV-GLASS-SHADOW end */

  block_shift = bevel_cutout_resolve_block_shift(integrator->get_bevel_cutout_debug_block_shift());
  debug_mode = clamp(
      integrator->get_bevel_cutout_debug_mode(), int(BEVEL_CUTOUT_MODE_NORMAL), int(BEVEL_CUTOUT_MODE_PROBE_INVERT));
  verify_bake = integrator->get_bevel_cutout_verify();

  /* BEVEL: Phase 5B #2C begin */
  /* Fast path for camera-only persistent-data frames: if scene geometry/shaders/objects/images
   * and cutout settings are unchanged and a valid prior policy exists, reuse the cached policy
   * without rescanning every shader and mesh in the scene. */
  const int cap_mb_early = integrator->get_bevel_cutout_cap_mb();
  const size_t eff_byte_cap = cap_mb_early > 0 ? size_t(cap_mb_early) << 20 :
                              has_session_cap  ? session_byte_cap :
                                                 BEVEL_CUTOUT_MAX_BYTES;
  const bool osl_shading_early = (scene->shader_manager && scene->shader_manager->use_osl()) ||
                                 ((features & KERNEL_FEATURE_OSL_CAMERA) != 0);
  const uint64_t dev_fp_early = scene->device ? bevel_cutout_device_fingerprint(scene->device->info) :
                                                0u;
  PolicyCacheKey cur_policy_key;
  cur_policy_key.bevel_mode = in.bevel_mode;
  cur_policy_key.switch_on = in.switch_on;
  cur_policy_key.glass_shadow_switch = glass_shadow_switch;
  cur_policy_key.baking = in.baking;
  cur_policy_key.preview = preview;
  cur_policy_key.osl_shading = osl_shading_early;
  cur_policy_key.spatial_splits_bvh = scene->params.use_bvh_spatial_split;
  cur_policy_key.block_shift = block_shift;
  cur_policy_key.debug_mode = debug_mode;
  cur_policy_key.verify_bake = verify_bake;
  cur_policy_key.device_fingerprint = dev_fp_early;
  cur_policy_key.shader_count = scene->shaders.size();
  cur_policy_key.object_count = scene->objects.size();
  cur_policy_key.geometry_count = scene->geometry.size();
  cur_policy_key.byte_cap = eff_byte_cap;

  if (!scene_dirty_ && policy_valid_) {
    const PolicyCacheKey &k = cached_policy_key_;
    const bool core_match =
        k.bevel_mode == cur_policy_key.bevel_mode && k.switch_on == cur_policy_key.switch_on &&
        k.glass_shadow_switch == cur_policy_key.glass_shadow_switch &&
        k.baking == cur_policy_key.baking && k.preview == cur_policy_key.preview &&
        k.osl_shading == cur_policy_key.osl_shading &&
        k.spatial_splits_bvh == cur_policy_key.spatial_splits_bvh &&
        k.block_shift == cur_policy_key.block_shift && k.debug_mode == cur_policy_key.debug_mode &&
        k.verify_bake == cur_policy_key.verify_bake &&
        k.device_fingerprint == cur_policy_key.device_fingerprint &&
        k.shader_count == cur_policy_key.shader_count &&
        k.object_count == cur_policy_key.object_count &&
        k.geometry_count == cur_policy_key.geometry_count;
    const size_t glass_table_bytes_early = std::max(scene->shaders.size(), size_t(1)) *
                                           sizeof(uint4);
    const bool cap_compatible =
        (eff_byte_cap == k.byte_cap) ||
        (reason != BEVEL_CUTOUT_OFF_VRAM && stats_.skipped_grids == 0 &&
         eff_byte_cap >= stats_.resident_bytes && eff_byte_cap >= inputs.estimated_bytes &&
         eff_byte_cap >= glass_table_bytes_early);
    if (core_match && cap_compatible) {
      inputs.byte_cap = eff_byte_cap;
      return kernel_features;
    }
  }
  /* BEVEL: Phase 5B #2C end */

  vector<DeviceInfo> leaves;
  scan = BevelCutoutScan();
  glass_scan = BevelGlassShadowScan();
  scan_seconds_ = 0.0;

  /* Zero tax: skip device / scene scan whenever the cheap checks already disable both features. */
  if (in.bevel_mode && (in.switch_on || glass_shadow_switch) && !in.baking) {
    if (scene->device) {
      scene->device->foreach_device([&](Device *sub) { leaves.push_back(sub->info); });
    }
    in.all_devices_supported = !leaves.empty();
    for (const DeviceInfo &leaf : leaves) {
      if (!bevel_cutout_device_supported(leaf.type)) {
        in.all_devices_supported = false;
      }
    }
    in.osl_shading = (scene->shader_manager && scene->shader_manager->use_osl()) ||
                     ((features & KERNEL_FEATURE_OSL_CAMERA) != 0);
    in.spatial_splits_bvh = scene->params.use_bvh_spatial_split &&
                            std::any_of(leaves.begin(), leaves.end(), [](const DeviceInfo &d) {
                              return d.type == DEVICE_CPU || d.type == DEVICE_CUDA;
                            });
    if (in.all_devices_supported && !in.osl_shading && !in.spatial_splits_bvh) {
      const double t0 = time_dt();
      if (in.switch_on) {
        scan = bevel_cutout_scan(scene);
      }
      if (glass_shadow_switch) {
        glass_scan = bevel_glass_shadow_scan(scene);
      }
      scan_seconds_ = time_dt() - t0;
    }
    in.light_path_transparent_depth = scan.reads_transparent_depth ||
                                      glass_scan.reads_transparent_depth;
    in.eligible_triangles = scan.eligible_triangles;

    const int cap_mb = integrator->get_bevel_cutout_cap_mb();
    in.has_byte_cap = true;
    in.byte_cap = cap_mb > 0      ? size_t(cap_mb) << 20 :
                  has_session_cap ? session_byte_cap :
                                    BEVEL_CUTOUT_MAX_BYTES;
    /* Conservative lower bound for fixed per-shader/per-object lookup tables; full grid bytes
     * are checked against `byte_cap` once images are loaded in `device_update`. */
    in.estimated_bytes = scene->shaders.size() * sizeof(uint4) +
                         scene->objects.size() * sizeof(int4);
  }

  inputs = in;
  reason = bevel_cutout_reason(in);
  kernel_features = (reason == BEVEL_CUTOUT_ON) ? KERNEL_FEATURE_BEVEL_CUTOUT : 0;

  /* BEVEL: BV-GLASS-SHADOW begin */
  const size_t glass_table_bytes = std::max(scene->shaders.size(), size_t(1)) * sizeof(uint4);
  const bool glass_fits_cap = !in.has_byte_cap ||
                              (in.byte_cap > 0 && glass_table_bytes <= in.byte_cap);
  const bool glass_ok = in.bevel_mode && glass_shadow_switch && !in.baking &&
                        in.all_devices_supported && !in.osl_shading && !in.spatial_splits_bvh &&
                        !in.light_path_transparent_depth && glass_scan.eligible_shaders > 0 &&
                        glass_fits_cap;
  if (glass_ok) {
    kernel_features |= KERNEL_FEATURE_BEVEL_GLASS_SHADOW;
  }
  /* BEVEL: BV-GLASS-SHADOW end */

  BevelCutoutStatus st;
  st.has_status = true;
  st.active = (reason == BEVEL_CUTOUT_ON);
  st.preview = preview;
  st.reason = reason;
  st.block_size = 1 << block_shift;
  st.debug_mode = debug_mode;
  st.stats.eligible_shaders = scan.eligible_shaders;
  st.stats.eligible_objects = scan.objects.size();
  st.stats.eligible_triangles = scan.eligible_triangles;
  st.stats.block_size = st.block_size;
  st.stats.glass_shadow_shaders = glass_ok ? glass_scan.eligible_shaders : 0;
  st.text = bevel_cutout_status_text(st);
  for (const auto &entry : scan.shaders) {
    if (entry.first->reference_count()) {
      st.shaders.emplace_back(entry.first->name.string(),
                              bevel_cutout_shader_reject_text(entry.second.reject));
    }
  }

  /* Log once per render and on status change (avoid repeating across redraws / kernel reloads). */
  string log_key = st.text + "|" + std::to_string(st.stats.eligible_shaders) + "|" +
                   std::to_string(st.stats.eligible_objects) + "|" +
                   std::to_string(st.stats.eligible_triangles) + "|" +
                   std::to_string(st.stats.glass_shadow_shaders);
  const bool log = !logged_ || log_key != logged_text_ || log_next_.exchange(false);
  if (log) {
    LOG_INFO << "Bevel Fast Cut-Out Shadows" << (preview ? " (viewport): " : ": ") << st.text;
    if (st.active || !st.shaders.empty()) {
      for (const auto &sh : st.shaders) {
        LOG_INFO << "Bevel cut-out shader \"" << sh.first << "\": " << sh.second;
      }
      LOG_INFO << "Bevel cut-out scan: " << scan_seconds_ * 1000.0 << " ms, "
               << scan.eligible_shaders << " shader(s), " << scan.objects.size() << " object(s), "
               << scan.eligible_triangles << " triangle(s)";
    }
    if (glass_ok) {
      LOG_INFO << "Bevel Glass Shadow Shortcut" << (preview ? " (viewport): " : ": ")
               << glass_scan.eligible_shaders << " shader(s) eligible";
    }
  }
  logged_ = true;
  logged_text_ = std::move(log_key);

  if (!st.active) {
    stats_ = st.stats;
  }

  {
    const thread_scoped_lock lock(bevel_cutout_status_mutex);
    st.generation = ++bevel_cutout_status_generation;
    status_ = st;
    bevel_cutout_status_last = st;
  }

  /* Do not hold image references past policy evaluation (`device_update` re-scans once images
   * are loaded). */
  for (auto &entry : scan.shaders) {
    entry.second.handle.clear();
  }

  /* BEVEL: Phase 5B #2C begin */
  cached_policy_key_ = cur_policy_key;
  policy_valid_ = true;
  /* BEVEL: Phase 5B #2C end */

  return kernel_features;
}

uint64_t BevelCutoutManager::update_kernel_features(Scene *scene, const uint64_t features)
{
  return update_policy(scene, features);
}

uint64_t bevel_cutout_update_kernel_features(Scene *scene, const uint64_t features)
{
  if (!scene || !scene->bevel_cutout) {
    return 0;
  }
  return scene->bevel_cutout->update_policy(scene, features);
}

CCL_NAMESPACE_END
