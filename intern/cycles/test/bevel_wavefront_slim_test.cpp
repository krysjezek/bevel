/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-WAVEFRONT-SLIM -- Unit tests for feature-gated `shadow_isect` SoA compaction,
 * zero-stall GPU compaction upper-bound calculation, and dirty-flagged `integrator_state`
 * upload invalidation (`integrator/bevel_wavefront_slim.h`). */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include "integrator/bevel_wavefront_slim.h"
#include "integrator/path_trace_work_gpu.h"
#include "kernel/features.h"
#include "kernel/integrator/bevel_bg_direct.h"
#include "kernel/integrator/state.h"
#include "kernel/types.h"

CCL_NAMESPACE_BEGIN

/* BEVEL: P14-F begin */
bool bevel_cpu_should_use_morton_tiles(const uint64_t kernel_features,
                                       const bool disabled_by_env,
                                       const int64_t width,
                                       const int64_t height);
void bevel_cpu_morton_tile_coords(const int64_t tile_index,
                                  const int tiles_x,
                                  const int tiles_y,
                                  int &r_tile_x,
                                  int &r_tile_y);
void bevel_cpu_morton_8x8_local_coords(const int local_index, int &r_lx, int &r_ly);
/* BEVEL: P14-F end */

namespace {

constexpr size_t kShadowIsectFieldsPerSlot = 6; /* t, u, v, prim, object, type */
constexpr size_t kShadowIsectBytesPerField = sizeof(float);
constexpr size_t kShadowIsectFullBytes = INTEGRATOR_SHADOW_ISECT_SIZE_GPU *
                                         kShadowIsectFieldsPerSlot * kShadowIsectBytesPerField;

size_t compute_shadow_isect_bytes_per_state(const uint64_t kernel_features,
                                            const bool transparent_shadows)
{
  static const char *const kMembers[kShadowIsectFieldsPerSlot] = {
      "t", "u", "v", "prim", "object", "type"};
  size_t total_bytes = 0;
  for (int slot = 0; slot < int(INTEGRATOR_SHADOW_ISECT_SIZE_GPU); ++slot) {
    for (const char *member : kMembers) {
      const bool is_object_or_prim = (std::strcmp(member, "object") == 0) ||
                                     (std::strcmp(member, "prim") == 0);
      const bool needed_direct = bevel_shadow_isect_slot_needed(
          kernel_features, transparent_shadows, slot, is_object_or_prim);
      const bool needed_dispatch = bevel_state_array_member_needed(
          kernel_features, transparent_shadows, "shadow_isect", member, slot);
      EXPECT_EQ(needed_direct, needed_dispatch) << "slot=" << slot << " member=" << member;
      if (needed_direct) {
        total_bytes += kShadowIsectBytesPerField;
      }
    }
  }
  return total_bytes;
}

}  // namespace

TEST(BevelWavefrontSlim, FeatureBitAndVariantMask)
{
  EXPECT_EQ(KERNEL_FEATURE_BEVEL_COMPACT_ASYNC, 1ULL << 41ULL);
  EXPECT_NE(KERNEL_FEATURE_BEVEL_VARIANT_MASK & KERNEL_FEATURE_BEVEL_COMPACT_ASYNC, 0ULL);
  EXPECT_EQ(INTEGRATOR_SHADOW_ISECT_SIZE_GPU, 4U);
  EXPECT_EQ(kShadowIsectFullBytes, 96u);
}

TEST(BevelWavefrontSlim, ShadowIsectStockAlwaysAllocatesFull96Bytes)
{
  const uint64_t stock_features = KERNEL_FEATURE_PATH_TRACING;
  EXPECT_EQ(compute_shadow_isect_bytes_per_state(stock_features, false), 96u);
  EXPECT_EQ(compute_shadow_isect_bytes_per_state(stock_features, true), 96u);
  EXPECT_EQ(compute_shadow_isect_bytes_per_state(stock_features | KERNEL_FEATURE_SHADOW_LINKING,
                                                 false),
            96u);
}

TEST(BevelWavefrontSlim, ShadowIsectOpaqueOnlyCompactsTo8BytesSaving88Bytes)
{
  const uint64_t opaque_features = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_COMPACT_ASYNC;
  const size_t bytes = compute_shadow_isect_bytes_per_state(opaque_features, false);
  EXPECT_EQ(bytes, 8u);
  EXPECT_EQ(kShadowIsectFullBytes - bytes, 88u);

  /* Critical invariant: slot 3 (INTEGRATOR_SHADOW_ISECT_SIZE_GPU - 1) `.object` and `.prim` MUST
   * remain allocated for `integrator_state_{read,write}_shadow_ray_self`. */
  const int self_slot = int(INTEGRATOR_SHADOW_ISECT_SIZE_GPU) - 1;
  EXPECT_TRUE(bevel_shadow_isect_slot_needed(opaque_features, false, self_slot, true));
  EXPECT_FALSE(bevel_shadow_isect_slot_needed(opaque_features, false, self_slot, false));
  for (int slot = 0; slot < self_slot; ++slot) {
    EXPECT_FALSE(bevel_shadow_isect_slot_needed(opaque_features, false, slot, true))
        << "slot=" << slot;
    EXPECT_FALSE(bevel_shadow_isect_slot_needed(opaque_features, false, slot, false))
        << "slot=" << slot;
  }

  /* Unrelated Bevel features (including LT03 on opaque scenes and LT04 shadow opacity without
   * transparent shadows) keep opaque-only compaction active (8 B/state, saving 88 B/state). */
  const uint64_t extra_opaque_features = opaque_features | KERNEL_FEATURE_BEVEL_SHADOW_DIRECT |
                                         KERNEL_FEATURE_BEVEL_BOUNDED_VNDF |
                                         KERNEL_FEATURE_BEVEL_SMART_CLAMP |
                                         KERNEL_FEATURE_BEVEL_LT03 |
                                         KERNEL_FEATURE_BEVEL_LT04_SHADOW;
  EXPECT_EQ(compute_shadow_isect_bytes_per_state(extra_opaque_features, false), 8u);
}

TEST(BevelWavefrontSlim, ShadowIsectShadowLinkingAllocates32BytesSaving64Bytes)
{
  const uint64_t features = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_COMPACT_ASYNC |
                            KERNEL_FEATURE_SHADOW_LINKING;
  const size_t bytes = compute_shadow_isect_bytes_per_state(features, false);
  EXPECT_EQ(bytes, 32u);
  EXPECT_EQ(kShadowIsectFullBytes - bytes, 64u);

  /* Slot 0: all 6 fields allocated for `integrator_state_{read,write}_shadow_light_isect`. */
  EXPECT_TRUE(bevel_shadow_isect_slot_needed(features, false, 0, true));
  EXPECT_TRUE(bevel_shadow_isect_slot_needed(features, false, 0, false));
  /* Slots 1 and 2: unused -> null. */
  EXPECT_FALSE(bevel_shadow_isect_slot_needed(features, false, 1, true));
  EXPECT_FALSE(bevel_shadow_isect_slot_needed(features, false, 1, false));
  EXPECT_FALSE(bevel_shadow_isect_slot_needed(features, false, 2, true));
  EXPECT_FALSE(bevel_shadow_isect_slot_needed(features, false, 2, false));
  /* Slot 3: only `.object` and `.prim` allocated. */
  EXPECT_TRUE(bevel_shadow_isect_slot_needed(features, false, 3, true));
  EXPECT_FALSE(bevel_shadow_isect_slot_needed(features, false, 3, false));
}

TEST(BevelWavefrontSlim, ShadowIsectAllSlotsFeaturesAllocateFull96Bytes)
{
  const uint64_t base = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_COMPACT_ASYNC;

  /* `transparent_shadows == true` forces all 96 bytes even without `VOLUME`/`MNEE`. */
  EXPECT_EQ(compute_shadow_isect_bytes_per_state(base, true), 96u);

  /* Opaque Bevel scenes (`transparent_shadows == false`) with `BEVEL_CUTOUT`,
   * `BEVEL_GLASS_SHADOW`, `BEVEL_LT03`, or `KERNEL_FEATURE_TRANSPARENT` still compact
   * `shadow_isect` from 96 B -> 8 B/state (32 B/state with `SHADOW_LINKING`). Whenever
   * multi-hit transparent shadows are actually active, `transparent_shadows` is true and
   * allocates all 96 B/state. */
  const uint64_t opaque_safe_features[] = {
      KERNEL_FEATURE_TRANSPARENT,
      KERNEL_FEATURE_BEVEL_CUTOUT,
      KERNEL_FEATURE_BEVEL_GLASS_SHADOW,
      KERNEL_FEATURE_BEVEL_LT03,
  };
  for (const uint64_t feat : opaque_safe_features) {
    EXPECT_EQ(compute_shadow_isect_bytes_per_state(base | feat, false), 8u)
        << "opaque_feat=0x" << std::hex << feat;
    EXPECT_EQ(compute_shadow_isect_bytes_per_state(base | feat | KERNEL_FEATURE_SHADOW_LINKING,
                                                   false),
              32u)
        << "opaque_feat_with_shadow_linking=0x" << std::hex << feat;
    EXPECT_EQ(compute_shadow_isect_bytes_per_state(base | feat, true), 96u)
        << "transparent_shadows_feat=0x" << std::hex << feat;
  }

  /* Combined opaque Bevel features with `!transparent_shadows` still compact to 8 B/state. */
  const uint64_t combined_bevel_opaque = base | KERNEL_FEATURE_BEVEL_CUTOUT |
                                         KERNEL_FEATURE_BEVEL_GLASS_SHADOW |
                                         KERNEL_FEATURE_BEVEL_LT03;
  EXPECT_EQ(compute_shadow_isect_bytes_per_state(combined_bevel_opaque, false), 8u);
  EXPECT_EQ(compute_shadow_isect_bytes_per_state(combined_bevel_opaque, true), 96u);

  /* `BEVEL_SHADOW_ISECT_ALL_SLOTS_FEATURE_MASK` is strictly `VOLUME | MNEE`. */
  EXPECT_EQ(BEVEL_SHADOW_ISECT_ALL_SLOTS_FEATURE_MASK, KERNEL_FEATURE_VOLUME | KERNEL_FEATURE_MNEE);
  const uint64_t full_slot_features[] = {
      KERNEL_FEATURE_VOLUME,
      KERNEL_FEATURE_MNEE,
  };
  for (const uint64_t feat : full_slot_features) {
    EXPECT_EQ(compute_shadow_isect_bytes_per_state(base | feat, false), 96u)
        << "feature_bit=0x" << std::hex << feat;
    EXPECT_EQ(compute_shadow_isect_bytes_per_state(base | feat | KERNEL_FEATURE_SHADOW_LINKING,
                                                   false),
              96u)
        << "feature_bit_with_shadow_linking=0x" << std::hex << feat;
  }
}

TEST(BevelWavefrontSlim, NonShadowIsectArrayMembersUnaffected)
{
  const uint64_t opaque_features = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_COMPACT_ASYNC;
  for (int slot = 0; slot < 4; ++slot) {
    EXPECT_TRUE(bevel_state_array_member_needed(
        opaque_features, false, "volume_stack", "object", slot));
    EXPECT_TRUE(bevel_state_array_member_needed(
        opaque_features, false, "volume_stack", "shader", slot));
    EXPECT_TRUE(bevel_state_array_member_needed(
        opaque_features, false, "shadow_volume_stack", "object", slot));
    EXPECT_TRUE(bevel_state_array_member_needed(
        opaque_features, false, "shadow_volume_stack", "shader", slot));
  }
}

TEST(BevelWavefrontSlim, CompactPathsUpperBoundEdgeCases)
{
  /* Degenerate / empty cases. */
  EXPECT_EQ(bevel_compact_paths_upper_bound(0, 0), 0);
  EXPECT_EQ(bevel_compact_paths_upper_bound(0, 1024), 0);
  EXPECT_EQ(bevel_compact_paths_upper_bound(100, 100), 0);
  EXPECT_EQ(bevel_compact_paths_upper_bound(100, 50), 0);
  EXPECT_EQ(bevel_compact_paths_upper_bound(-10, 100), 0);
  EXPECT_EQ(bevel_compact_paths_upper_bound(10, -5), 0);

  /* Tail smaller than active count: bounded by `max_active - num_active`. */
  EXPECT_EQ(bevel_compact_paths_upper_bound(1000, 1001), 1);
  EXPECT_EQ(bevel_compact_paths_upper_bound(1000, 1250), 250);

  /* Active count smaller than tail: bounded by `num_active`. */
  EXPECT_EQ(bevel_compact_paths_upper_bound(64, 1024), 64);
  EXPECT_EQ(bevel_compact_paths_upper_bound(1, 4194304), 1);

  /* Exact midpoint: `num_active == max_active - num_active`. */
  EXPECT_EQ(bevel_compact_paths_upper_bound(512, 1024), 512);

  /* Large 4x path pool sizes (4M / 8M states). */
  EXPECT_EQ(bevel_compact_paths_upper_bound(1048576, 4194304), 1048576);
  EXPECT_EQ(bevel_compact_paths_upper_bound(3145728, 4194304), 1048576);
  EXPECT_EQ(bevel_compact_paths_upper_bound(2097152, 8388608), 2097152);
}

TEST(BevelWavefrontSlim, IntegratorStateUploadDirtyAndEpochInvalidation)
{
  IntegratorStateGPU uploaded{};
  IntegratorStateGPU current{};
  std::memset(&uploaded, 0, sizeof(uploaded));
  std::memset(&current, 0, sizeof(current));

  /* Initial state (`valid == false`) always requires upload. */
  EXPECT_TRUE(bevel_integrator_state_upload_needed(
      false, 0, 0, &uploaded, &current, sizeof(IntegratorStateGPU)));

  /* Valid snapshot with matching epoch and identical bytes skips upload. */
  EXPECT_FALSE(bevel_integrator_state_upload_needed(
      true, 7, 7, &uploaded, &current, sizeof(IntegratorStateGPU)));

  /* Epoch increment (module reload / specialization swap) forces re-upload even if bytes match. */
  EXPECT_TRUE(bevel_integrator_state_upload_needed(
      true, 7, 8, &uploaded, &current, sizeof(IntegratorStateGPU)));

  /* Any byte mutation in `IntegratorStateGPU` forces re-upload even with unchanged epoch. */
  current.sort_partition_divisor = 65536;
  EXPECT_TRUE(bevel_integrator_state_upload_needed(
      true, 7, 7, &uploaded, &current, sizeof(IntegratorStateGPU)));

  /* Syncing snapshot clears dirty state again. */
  std::memcpy(&uploaded, &current, sizeof(IntegratorStateGPU));
  EXPECT_FALSE(bevel_integrator_state_upload_needed(
      true, 7, 7, &uploaded, &current, sizeof(IntegratorStateGPU)));

  /* Pointer field change (e.g., `shadow_isect[3].object` reallocated) forces re-upload. */
  int dummy_storage = 0;
  current.shadow_isect[INTEGRATOR_SHADOW_ISECT_SIZE_GPU - 1].object = &dummy_storage;
  EXPECT_TRUE(bevel_integrator_state_upload_needed(
      true, 7, 7, &uploaded, &current, sizeof(IntegratorStateGPU)));

  /* Zero-size edge case and null-pointer safety. */
  EXPECT_FALSE(bevel_integrator_state_upload_needed(true, 1, 1, nullptr, nullptr, 0));
  EXPECT_TRUE(bevel_integrator_state_upload_needed(true, 1, 1, nullptr, &current, 8));
  EXPECT_TRUE(bevel_integrator_state_upload_needed(true, 1, 1, &uploaded, nullptr, 8));
}

TEST(BevelWavefrontSlim, StateMemberNeededGatesVolumeFieldsOnlyOnNonVolumeBevel)
{
  const uint64_t stock = KERNEL_FEATURE_PATH_TRACING;
  const uint64_t bevel_no_vol = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_COMPACT_ASYNC;
  const uint64_t bevel_vol = bevel_no_vol | KERNEL_FEATURE_VOLUME;

  /* Stock always allocates all 4 volume-tracking fields even without KERNEL_FEATURE_VOLUME. */
  EXPECT_TRUE(bevel_state_member_needed(stock, "path", "optical_depth"));
  EXPECT_TRUE(bevel_state_member_needed(stock, "path", "volume_bounce"));
  EXPECT_TRUE(bevel_state_member_needed(stock, "path", "volume_bounds_bounce"));
  EXPECT_TRUE(bevel_state_member_needed(stock, "shadow_path", "volume_bounds_bounce"));

  /* Bevel without volumes skips allocating the 4 volume-tracking fields (8 B main + 2 B shadow). */
  EXPECT_FALSE(bevel_state_member_needed(bevel_no_vol, "path", "optical_depth"));
  EXPECT_FALSE(bevel_state_member_needed(bevel_no_vol, "path", "volume_bounce"));
  EXPECT_FALSE(bevel_state_member_needed(bevel_no_vol, "path", "volume_bounds_bounce"));
  EXPECT_FALSE(bevel_state_member_needed(bevel_no_vol, "shadow_path", "volume_bounds_bounce"));

  /* Unrelated fields on `path` and `shadow_path` remain allocated. */
  EXPECT_TRUE(bevel_state_member_needed(bevel_no_vol, "path", "bounce"));
  EXPECT_TRUE(bevel_state_member_needed(bevel_no_vol, "path", "transparent_bounce"));
  EXPECT_TRUE(bevel_state_member_needed(bevel_no_vol, "path", "throughput"));
  EXPECT_TRUE(bevel_state_member_needed(bevel_no_vol, "shadow_path", "transparent_bounce"));
  EXPECT_TRUE(bevel_state_member_needed(bevel_no_vol, "shadow_path", "queued_kernel"));
  EXPECT_TRUE(bevel_state_member_needed(bevel_no_vol, "ray", "P"));

  /* Bevel with `KERNEL_FEATURE_VOLUME` allocates all 4 fields. */
  EXPECT_TRUE(bevel_state_member_needed(bevel_vol, "path", "optical_depth"));
  EXPECT_TRUE(bevel_state_member_needed(bevel_vol, "path", "volume_bounce"));
  EXPECT_TRUE(bevel_state_member_needed(bevel_vol, "path", "volume_bounds_bounce"));
  EXPECT_TRUE(bevel_state_member_needed(bevel_vol, "shadow_path", "volume_bounds_bounce"));
}

TEST(BevelWavefrontSlim, ActiveSortPartitionsClampsToNeededBlocks)
{
  /* Exact multiples and partial tail partitions. */
  EXPECT_EQ(bevel_active_sort_partitions(65536, 65536, 32), 1);
  EXPECT_EQ(bevel_active_sort_partitions(65537, 65536, 32), 2);
  EXPECT_EQ(bevel_active_sort_partitions(200000, 65536, 32), 4);
  EXPECT_EQ(bevel_active_sort_partitions(1, 65536, 32), 1);

  /* Never exceeds `num_sort_partitions` even if `work_size` is huge. */
  EXPECT_EQ(bevel_active_sort_partitions(32 * 65536, 65536, 32), 32);
  EXPECT_EQ(bevel_active_sort_partitions(64 * 65536, 65536, 32), 32);

  /* Degenerate inputs safely return 1. */
  EXPECT_EQ(bevel_active_sort_partitions(0, 65536, 32), 1);
  EXPECT_EQ(bevel_active_sort_partitions(-10, 65536, 32), 1);
  EXPECT_EQ(bevel_active_sort_partitions(1000, 0, 32), 1);
  EXPECT_EQ(bevel_active_sort_partitions(1000, 65536, 1), 1);
  EXPECT_EQ(bevel_active_sort_partitions(1000, 65536, 0), 1);
}

TEST(BevelWavefrontSlim, BgDirectEligiblePolicyMatrix)
{
  const uint64_t kEnabled = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_SHADOW_DIRECT;

  /* Baseline eligible case: constant opaque background, camera ray, no sun lights, no passes. */
  auto eligible = [&](uint64_t features = KERNEL_FEATURE_PATH_TRACING |
                                          KERNEL_FEATURE_BEVEL_SHADOW_DIRECT,
                      bool has_rb = true,
                      int num_distant = 1,
                      int num_bg = 1,
                      bool has_sc = false,
                      bool ao_bounce = false,
                      int pass_flag = 0,
                      int crypto = 0,
                      int denoise_flag = 0,
                      int light_pass_flag = PASSMASK(COMBINED),
                      bool vol_guiding = false,
                      uint32_t path_flag = PATH_RAY_MIS_SKIP | PATH_RAY_TRANSPARENT_BACKGROUND,
                      uint32_t path_vis = PATH_RAY_VISIBILITY_CAMERA,
                      bool mnee_cull = false,
                      bool bg_transparent = false,
                      bool bg_const = true,
                      bool bg_mis = true) {
    return bevel_bg_direct_eligible(features,
                                    has_rb,
                                    num_distant,
                                    num_bg,
                                    has_sc,
                                    ao_bounce,
                                    pass_flag,
                                    crypto,
                                    denoise_flag,
                                    light_pass_flag,
                                    vol_guiding,
                                    path_flag,
                                    path_vis,
                                    mnee_cull,
                                    bg_transparent,
                                    bg_const,
                                    bg_mis);
  };

  EXPECT_TRUE(eligible());

  /* Feature bit or missing render buffer disables bypass. */
  EXPECT_FALSE(eligible(KERNEL_FEATURE_PATH_TRACING));
  EXPECT_FALSE(eligible(kEnabled, false));

  /* Any sun light (`num_distant != num_bg`) disables bypass. */
  EXPECT_FALSE(eligible(kEnabled, true, 2, 1));
  EXPECT_TRUE(eligible(kEnabled, true, 0, 0));

  /* Disallowed feature bits / flags disable bypass. */
  EXPECT_FALSE(eligible(kEnabled | KERNEL_FEATURE_SHADOW_CATCHER));
  EXPECT_FALSE(eligible(kEnabled | KERNEL_FEATURE_LIGHT_PASSES));
  EXPECT_FALSE(eligible(kEnabled | KERNEL_FEATURE_AO));
  EXPECT_FALSE(eligible(kEnabled | KERNEL_FEATURE_BEVEL_LT04));
  EXPECT_FALSE(eligible(kEnabled, true, 1, 1, /*has_sc=*/true));
  EXPECT_FALSE(eligible(kEnabled, true, 1, 1, false, /*ao_bounce=*/true));
  EXPECT_FALSE(eligible(kEnabled, true, 1, 1, false, false, /*pass_flag=*/PASSMASK(DEPTH)));
  EXPECT_FALSE(eligible(kEnabled, true, 1, 1, false, false, 0, /*crypto=*/1));
  EXPECT_FALSE(
      eligible(kEnabled, true, 1, 1, false, false, 0, 0, 0, PASSMASK(COMBINED), /*vol_guiding=*/true));
  EXPECT_FALSE(eligible(kEnabled,
                        true,
                        1,
                        1,
                        false,
                        false,
                        0,
                        0,
                        0,
                        PASSMASK(COMBINED),
                        false,
                        PATH_RAY_MIS_SKIP,
                        PATH_RAY_VISIBILITY_CAMERA,
                        /*mnee_cull=*/true));

  /* Denoising passes: primary ray with `PATH_RAY_DENOISING_FEATURES` falls back, while indirect
   * misses (with `PATH_RAY_DENOISING_FEATURES` cleared) still qualify even with OIDN ON! */
  EXPECT_FALSE(eligible(kEnabled,
                        true,
                        1,
                        1,
                        false,
                        false,
                        0,
                        0,
                        /*denoise_flag=*/1,
                        PASSMASK(COMBINED),
                        false,
                        PATH_RAY_MIS_SKIP | PATH_RAY_DENOISING_FEATURES,
                        PATH_RAY_VISIBILITY_CAMERA));
  EXPECT_TRUE(eligible(kEnabled,
                       true,
                       1,
                       1,
                       false,
                       false,
                       0,
                       0,
                       /*denoise_flag=*/1,
                       PASSMASK(COMBINED),
                       false,
                       /*path_flag=*/0U,
                       PATH_RAY_VISIBILITY_DIFFUSE,
                       false,
                       false,
                       /*bg_const=*/true,
                       /*bg_mis=*/false));

  /* Case (a): Transparent background ray bypasses even for non-constant HDRI background, unless
   * the Background light pass is requested. */
  EXPECT_TRUE(eligible(kEnabled,
                       true,
                       1,
                       1,
                       false,
                       false,
                       0,
                       0,
                       0,
                       PASSMASK(COMBINED),
                       false,
                       PATH_RAY_TRANSPARENT_BACKGROUND,
                       PATH_RAY_VISIBILITY_CAMERA,
                       false,
                       /*bg_transparent=*/true,
                       /*bg_const=*/false,
                       /*bg_mis=*/true));
  EXPECT_FALSE(eligible(kEnabled,
                        true,
                        1,
                        1,
                        false,
                        false,
                        0,
                        0,
                        0,
                        PASSMASK(COMBINED) | PASSMASK(BACKGROUND),
                        false,
                        PATH_RAY_TRANSPARENT_BACKGROUND,
                        PATH_RAY_VISIBILITY_CAMERA,
                        false,
                        /*bg_transparent=*/true,
                        /*bg_const=*/false,
                        /*bg_mis=*/true));

  /* Case (b): Non-transparent ray needs constant emission AND (!use_mis || camera || MIS_SKIP). */
  EXPECT_FALSE(eligible(kEnabled,
                        true,
                        1,
                        1,
                        false,
                        false,
                        0,
                        0,
                        0,
                        PASSMASK(COMBINED),
                        false,
                        PATH_RAY_MIS_SKIP,
                        PATH_RAY_VISIBILITY_CAMERA,
                        false,
                        false,
                        /*bg_const=*/false,
                        /*bg_mis=*/false));
  /* Indirect diffuse ray with bg MIS enabled must fall back to SHADE_BACKGROUND for MIS weight. */
  EXPECT_FALSE(eligible(kEnabled,
                        true,
                        1,
                        1,
                        false,
                        false,
                        0,
                        0,
                        0,
                        PASSMASK(COMBINED),
                        false,
                        /*path_flag=*/0U,
                        PATH_RAY_VISIBILITY_DIFFUSE,
                        false,
                        false,
                        /*bg_const=*/true,
                        /*bg_mis=*/true));
  /* Indirect singular ray (`PATH_RAY_MIS_SKIP`) with constant bg + MIS still qualifies! */
  EXPECT_TRUE(eligible(kEnabled,
                       true,
                       1,
                       1,
                       false,
                       false,
                       0,
                       0,
                       0,
                       PASSMASK(COMBINED),
                       false,
                       PATH_RAY_MIS_SKIP,
                       PATH_RAY_VISIBILITY_GLOSSY,
                       false,
                       false,
                       /*bg_const=*/true,
                       /*bg_mis=*/true));
}

/* BEVEL: P14-E2 begin */
TEST(BevelWavefrontSlim, SkipInitFromCameraSyncPolicyMatrix)
{
  const uint64_t kStock = KERNEL_FEATURE_PATH_TRACING;
  const uint64_t kBevel = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_COMPACT_ASYNC;

  /* Baseline Bevel perspective and orthographic clean bounce-0 chunks qualify. */
  EXPECT_TRUE(bevel_can_skip_init_from_camera_sync(kBevel,
                                                   /*disabled_by_env=*/false,
                                                   /*is_bake=*/false,
                                                   /*has_adaptive_aux_buffer=*/false,
                                                   /*cam_is_inside_volume=*/false,
                                                   /*has_shadow_catcher=*/false,
                                                   CAMERA_PERSPECTIVE,
                                                   /*all_queues_empty=*/true,
                                                   /*new_paths=*/65536));
  EXPECT_TRUE(bevel_can_skip_init_from_camera_sync(kBevel,
                                                   false,
                                                   false,
                                                   false,
                                                   false,
                                                   false,
                                                   CAMERA_ORTHOGRAPHIC,
                                                   true,
                                                   1024));

  /* Stock mode and env kill-switch MUST disable sync skip. */
  EXPECT_FALSE(bevel_can_skip_init_from_camera_sync(
      kStock, false, false, false, false, false, CAMERA_PERSPECTIVE, true, 65536));
  EXPECT_FALSE(bevel_can_skip_init_from_camera_sync(
      kBevel, /*disabled_by_env=*/true, false, false, false, false, CAMERA_PERSPECTIVE, true, 65536));

  /* Adaptive sampling, bake, volumes, shadow catcher, panorama/custom camera, non-empty queues,
   * and zero new paths MUST fall back to synchronous readback. */
  EXPECT_FALSE(bevel_can_skip_init_from_camera_sync(
      kBevel, false, /*is_bake=*/true, false, false, false, CAMERA_PERSPECTIVE, true, 65536));
  EXPECT_FALSE(bevel_can_skip_init_from_camera_sync(
      kBevel, false, false, /*has_adaptive_aux_buffer=*/true, false, false, CAMERA_PERSPECTIVE, true, 65536));
  EXPECT_FALSE(bevel_can_skip_init_from_camera_sync(
      kBevel | KERNEL_FEATURE_VOLUME, false, false, false, false, false, CAMERA_PERSPECTIVE, true, 65536));
  EXPECT_FALSE(bevel_can_skip_init_from_camera_sync(
      kBevel, false, false, false, /*cam_is_inside_volume=*/true, false, CAMERA_PERSPECTIVE, true, 65536));
  EXPECT_FALSE(bevel_can_skip_init_from_camera_sync(
      kBevel, false, false, false, false, /*has_shadow_catcher=*/true, CAMERA_PERSPECTIVE, true, 65536));
  EXPECT_FALSE(bevel_can_skip_init_from_camera_sync(
      kBevel, false, false, false, false, false, CAMERA_PANORAMA, true, 65536));
  EXPECT_FALSE(bevel_can_skip_init_from_camera_sync(
      kBevel, false, false, false, false, false, CAMERA_CUSTOM, true, 65536));
  EXPECT_FALSE(bevel_can_skip_init_from_camera_sync(
      kBevel, false, false, false, false, false, CAMERA_PERSPECTIVE, /*all_queues_empty=*/false, 65536));
  EXPECT_FALSE(bevel_can_skip_init_from_camera_sync(
      kBevel, false, false, false, false, false, CAMERA_PERSPECTIVE, true, /*new_paths=*/0));
}

TEST(BevelWavefrontSlim, BatchLeafKernelsPolicyMatrix)
{
  const uint64_t kStock = KERNEL_FEATURE_PATH_TRACING;
  const uint64_t kBevel = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_COMPACT_ASYNC;

  /* Enabled in Bevel mode when >= 2 disjoint leaf queues are non-zero and selected is a leaf. */
  EXPECT_TRUE(bevel_can_batch_leaf_kernels(
      kBevel, false, false, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW, 100, 50, 0));
  EXPECT_TRUE(bevel_can_batch_leaf_kernels(
      kBevel, false, false, DEVICE_KERNEL_INTEGRATOR_SHADE_BACKGROUND, 0, 50, 10));
  EXPECT_TRUE(bevel_can_batch_leaf_kernels(
      kBevel, false, false, DEVICE_KERNEL_INTEGRATOR_SHADE_LIGHT_FORWARD, 25, 0, 40));
  EXPECT_TRUE(bevel_can_batch_leaf_kernels(
      kBevel, false, false, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW, 100, 50, 10));

  /* Never enabled in Stock mode, with env kill-switch, or with shadow catcher. */
  EXPECT_FALSE(bevel_can_batch_leaf_kernels(
      kStock, false, false, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW, 100, 50, 10));
  EXPECT_FALSE(bevel_can_batch_leaf_kernels(
      kBevel, /*disabled_by_env=*/true, false, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW, 100, 50, 10));
  EXPECT_FALSE(bevel_can_batch_leaf_kernels(
      kBevel, false, /*has_shadow_catcher=*/true, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW, 100, 50, 10));

  /* Disabled when selected kernel is not a leaf or fewer than 2 leaf queues are active. */
  EXPECT_FALSE(bevel_can_batch_leaf_kernels(
      kBevel, false, false, DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE, 100, 50, 10));
  EXPECT_FALSE(bevel_can_batch_leaf_kernels(
      kBevel, false, false, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST, 100, 50, 10));
  EXPECT_FALSE(bevel_can_batch_leaf_kernels(
      kBevel, false, false, DEVICE_KERNEL_INTEGRATOR_SHADE_SHADOW, 100, 0, 0));
  EXPECT_FALSE(bevel_can_batch_leaf_kernels(
      kBevel, false, false, DEVICE_KERNEL_INTEGRATOR_SHADE_BACKGROUND, 0, 0, 0));
}

TEST(BevelWavefrontSlim, BatchIntersectPairPolicyMatrix)
{
  const uint64_t kStock = KERNEL_FEATURE_PATH_TRACING;
  const uint64_t kBevel = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_COMPACT_ASYNC;

  /* Enabled in Bevel mode when BOTH INTERSECT_SHADOW and INTERSECT_CLOSEST are queued. */
  EXPECT_TRUE(bevel_can_batch_intersect_pair(
      kBevel, false, false, false, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST, 500, 1000));
  EXPECT_TRUE(bevel_can_batch_intersect_pair(
      kBevel, false, false, false, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, 1000, 500));

  /* Never enabled in Stock mode, with env kill-switch, shadow catcher, or shadow pressure drain. */
  EXPECT_FALSE(bevel_can_batch_intersect_pair(
      kStock, false, false, false, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST, 500, 1000));
  EXPECT_FALSE(bevel_can_batch_intersect_pair(
      kBevel, /*disabled_by_env=*/true, false, false, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST, 500, 1000));
  EXPECT_FALSE(bevel_can_batch_intersect_pair(
      kBevel, false, /*has_shadow_catcher=*/true, false, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST, 500, 1000));
  EXPECT_FALSE(bevel_can_batch_intersect_pair(
      kBevel, false, false, /*shadow_pressure_drain=*/true, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, 500, 1000));

  /* Disabled for non-intersect kernels or when either queue is zero. */
  EXPECT_FALSE(bevel_can_batch_intersect_pair(
      kBevel, false, false, false, DEVICE_KERNEL_INTEGRATOR_SHADE_SURFACE, 500, 1000));
  EXPECT_FALSE(bevel_can_batch_intersect_pair(
      kBevel, false, false, false, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST, 0, 1000));
  EXPECT_FALSE(bevel_can_batch_intersect_pair(
      kBevel, false, false, false, DEVICE_KERNEL_INTEGRATOR_INTERSECT_SHADOW, 500, 0));
  EXPECT_FALSE(bevel_can_batch_intersect_pair(
      kBevel, false, false, false, DEVICE_KERNEL_INTEGRATOR_INTERSECT_CLOSEST, 0, 0));
}
/* BEVEL: P14-E2 end */

/* BEVEL: P14-F begin */
TEST(BevelWavefrontSlim, CpuMortonTilesPolicyAndBijection)
{
  const uint64_t kStock = KERNEL_FEATURE_PATH_TRACING;
  const uint64_t kBevel = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BEVEL_COMPACT_ASYNC;

  /* Policy gating: strictly Bevel mode, >= 16x16, and not disabled by env. */
  EXPECT_FALSE(bevel_cpu_should_use_morton_tiles(kStock, false, 1920, 1080));
  EXPECT_FALSE(bevel_cpu_should_use_morton_tiles(kBevel, /*disabled_by_env=*/true, 1920, 1080));
  EXPECT_FALSE(bevel_cpu_should_use_morton_tiles(kBevel, false, 15, 16));
  EXPECT_FALSE(bevel_cpu_should_use_morton_tiles(kBevel, false, 16, 15));
  EXPECT_TRUE(bevel_cpu_should_use_morton_tiles(kBevel, false, 16, 16));
  EXPECT_TRUE(bevel_cpu_should_use_morton_tiles(kBevel, false, 17, 13 + 3));
  EXPECT_TRUE(bevel_cpu_should_use_morton_tiles(kBevel, false, 1920, 1080));

  /* Verify 6-bit 8x8 local Morton Z-order is an exact bijection onto [0, 8) x [0, 8). */
  int local_hits[64] = {};
  for (int i = 0; i < 64; ++i) {
    int lx = -1;
    int ly = -1;
    bevel_cpu_morton_8x8_local_coords(i, lx, ly);
    ASSERT_GE(lx, 0);
    ASSERT_LT(lx, 8);
    ASSERT_GE(ly, 0);
    ASSERT_LT(ly, 8);
    local_hits[ly * 8 + lx] += 1;
  }
  for (int idx = 0; idx < 64; ++idx) {
    EXPECT_EQ(local_hits[idx], 1) << "local_idx=" << idx;
  }

  /* Verify full tile + local pixel bijection across multiples and non-multiples of 8 and 32. */
  struct Resolution {
    int w;
    int h;
  };
  const Resolution kResolutions[] = {
      {1, 1},
      {7, 9},
      {16, 16},
      {17, 13},
      {25, 31},
      {32, 32},
      {33, 33},
      {127, 95},
      {1920, 1080},
  };
  for (const Resolution &res : kResolutions) {
    const int tiles_x = (res.w + 7) / 8;
    const int tiles_y = (res.h + 7) / 8;
    const int64_t num_tiles = int64_t(tiles_x) * int64_t(tiles_y);
    std::vector<uint8_t> tile_seen(size_t(num_tiles), 0);
    std::vector<uint8_t> pixel_seen(size_t(res.w) * size_t(res.h), 0);
    int64_t visited_pixels = 0;

    for (int64_t tile_idx = 0; tile_idx < num_tiles; ++tile_idx) {
      int tx = -1;
      int ty = -1;
      bevel_cpu_morton_tile_coords(tile_idx, tiles_x, tiles_y, tx, ty);
      ASSERT_GE(tx, 0) << res.w << "x" << res.h << " tile=" << tile_idx;
      ASSERT_LT(tx, tiles_x) << res.w << "x" << res.h << " tile=" << tile_idx;
      ASSERT_GE(ty, 0) << res.w << "x" << res.h << " tile=" << tile_idx;
      ASSERT_LT(ty, tiles_y) << res.w << "x" << res.h << " tile=" << tile_idx;
      const size_t flat_tile = size_t(ty) * size_t(tiles_x) + size_t(tx);
      ASSERT_EQ(tile_seen[flat_tile], 0u) << res.w << "x" << res.h << " dup tile (" << tx << ","
                                          << ty << ")";
      tile_seen[flat_tile] = 1u;

      const int base_x = tx * 8;
      const int base_y = ty * 8;
      for (int local_idx = 0; local_idx < 64; ++local_idx) {
        int lx = -1;
        int ly = -1;
        bevel_cpu_morton_8x8_local_coords(local_idx, lx, ly);
        const int x = base_x + lx;
        const int y = base_y + ly;
        if (x >= res.w || y >= res.h) {
          continue;
        }
        const size_t flat_px = size_t(y) * size_t(res.w) + size_t(x);
        ASSERT_EQ(pixel_seen[flat_px], 0u) << res.w << "x" << res.h << " dup px (" << x << ","
                                           << y << ")";
        pixel_seen[flat_px] = 1u;
        ++visited_pixels;
      }
    }

    EXPECT_EQ(visited_pixels, int64_t(res.w) * int64_t(res.h)) << res.w << "x" << res.h;
    for (size_t i = 0; i < pixel_seen.size(); ++i) {
      ASSERT_EQ(pixel_seen[i], 1u) << res.w << "x" << res.h << " missed pixel index=" << i;
    }
  }
}
/* BEVEL: P14-F end */

CCL_NAMESPACE_END
