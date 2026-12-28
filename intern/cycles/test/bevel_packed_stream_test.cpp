/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming -- pressure planner unit tests. */

#include <cstdlib>

#include <gtest/gtest.h>

#include "device/bevel_vram_budget.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr size_t MiB = size_t(1) << 20;
constexpr size_t GiB = size_t(1) << 30;

void set_env_var(const char *name, const char *value)
{
#ifdef _WIN32
  _putenv_s(name, value ? value : "");
#else
  if (value) {
    setenv(name, value, 1);
  }
  else {
    unsetenv(name);
  }
#endif
}

struct ScopedPackedStreamEnv {
  ScopedPackedStreamEnv()
  {
    set_env_var("BEVEL_PACKED_STREAM", nullptr);
    set_env_var("BEVEL_PACKED_STREAM_HEADROOM_MB", nullptr);
  }
  ~ScopedPackedStreamEnv()
  {
    set_env_var("BEVEL_PACKED_STREAM", nullptr);
    set_env_var("BEVEL_PACKED_STREAM_HEADROOM_MB", nullptr);
  }
};

/* Construct a BevelVramState with a known headroom (`available - frame_reserve == headroom`).
 * With total = 10 GiB (base reserve = 1 GiB) and denoiser_scratch = 1 GiB (frame reserve = 2 GiB),
 * setting `free = 2 GiB + headroom` yields exact headroom. */
BevelVramState make_vram_with_headroom(const size_t headroom)
{
  BevelVramState s;
  s.total = 10 * GiB;
  s.denoiser_scratch = 1 * GiB;
  s.free = 2 * GiB + headroom;
  return s;
}

BevelPackedStreamCandidate make_cand(const size_t index,
                                     const int width,
                                     const int height,
                                     const size_t full_bytes,
                                     const bool is_cutout = false)
{
  BevelPackedStreamCandidate c;
  c.index = index;
  c.width = width;
  c.height = height;
  c.full_bytes = full_bytes;
  c.is_cutout = is_cutout;
  return c;
}

}  // namespace

TEST(BevelPackedStream, OffPolicyNeverTriggers)
{
  ScopedPackedStreamEnv env;
  const BevelVramState tight = make_vram_with_headroom(512 * MiB);
  const vector<BevelPackedStreamCandidate> candidates = {
      make_cand(0, 4096, 4096, 64 * MiB),
      make_cand(1, 8192, 8192, 256 * MiB),
      make_cand(2, 4096, 4096, 64 * MiB),
  };

  const BevelPackedStreamPlan plan = bevel_plan_packed_mip_streaming(
      BEVEL_PACKED_STREAM_OFF, tight, 0, candidates);

  EXPECT_FALSE(plan.triggered);
  EXPECT_TRUE(plan.promote_indices.empty());
  EXPECT_EQ(plan.promoted_full_bytes, 0u);
}

TEST(BevelPackedStream, AlwaysPolicyPromotesEligibleExcludesSmallAndCutout)
{
  ScopedPackedStreamEnv env;
  const BevelVramState roomy = make_vram_with_headroom(8 * GiB);
  const vector<BevelPackedStreamCandidate> candidates = {
      make_cand(10, 256, 256, 1 * MiB, false),      /* < 512px -> excluded */
      make_cand(11, 511, 511, 1 * MiB, false),      /* < 512px -> excluded */
      make_cand(12, 512, 128, 2 * MiB, false),      /* max(w, h) == 512 -> eligible */
      make_cand(13, 4096, 4096, 64 * MiB, true),    /* cutout -> excluded */
      make_cand(14, 2048, 2048, 16 * MiB, false),   /* eligible */
      make_cand(15, 8192, 8192, 256 * MiB, false),  /* eligible (largest) */
  };

  const BevelPackedStreamPlan plan = bevel_plan_packed_mip_streaming(
      BEVEL_PACKED_STREAM_ALWAYS, roomy, 0, candidates);

  EXPECT_TRUE(plan.triggered);
  ASSERT_EQ(plan.promote_indices.size(), 3u);
  /* Sorted largest-first. */
  EXPECT_EQ(plan.promote_indices[0], 15u);
  EXPECT_EQ(plan.promote_indices[1], 14u);
  EXPECT_EQ(plan.promote_indices[2], 12u);
  EXPECT_EQ(plan.promoted_full_bytes, (256 + 16 + 2) * MiB);
}

TEST(BevelPackedStream, AutoAmpleVramZeroOverhead)
{
  ScopedPackedStreamEnv env;
  /* Headroom = 4000 MiB -> trigger threshold (85%) = 3400 MiB. */
  const BevelVramState roomy = make_vram_with_headroom(4000 * MiB);
  const vector<BevelPackedStreamCandidate> candidates = {
      make_cand(0, 4096, 4096, 512 * MiB),
      make_cand(1, 4096, 4096, 512 * MiB),
      make_cand(2, 4096, 4096, 512 * MiB),
  };

  /* 1536 MiB <= 3400 MiB -> must NOT trigger. */
  const BevelPackedStreamPlan plan = bevel_plan_packed_mip_streaming(
      BEVEL_PACKED_STREAM_AUTO, roomy, 0, candidates);

  EXPECT_FALSE(plan.triggered);
  EXPECT_EQ(plan.headroom_bytes, 4000 * MiB);
  EXPECT_EQ(plan.planned_full_bytes, 1536 * MiB);
  EXPECT_TRUE(plan.promote_indices.empty());
  EXPECT_EQ(plan.promoted_full_bytes, 0u);
}

TEST(BevelPackedStream, AutoMidRangeVramDoesNotSpuriouslyTrigger)
{
  ScopedPackedStreamEnv env;
  /* Phase 5B #2B: Headroom = 1000 MiB -> trigger = 850 MiB (85%).
   * 560 MiB (56%, e.g. junkshop with > 6 GiB free) and 840 MiB (84%) must NOT trigger,
   * while 860 MiB (86%) MUST trigger. */
  const BevelVramState mid = make_vram_with_headroom(1000 * MiB);
  {
    const vector<BevelPackedStreamCandidate> candidates = {
        make_cand(0, 4096, 4096, 300 * MiB, false),
        make_cand(1, 4096, 4096, 260 * MiB, false),
    };
    const BevelPackedStreamPlan plan = bevel_plan_packed_mip_streaming(
        BEVEL_PACKED_STREAM_AUTO, mid, 0, candidates);
    EXPECT_FALSE(plan.triggered);
    EXPECT_TRUE(plan.promote_indices.empty());
  }
  {
    const vector<BevelPackedStreamCandidate> candidates = {
        make_cand(0, 4096, 4096, 440 * MiB, false),
        make_cand(1, 4096, 4096, 400 * MiB, false),
    };
    const BevelPackedStreamPlan plan = bevel_plan_packed_mip_streaming(
        BEVEL_PACKED_STREAM_AUTO, mid, 0, candidates);
    EXPECT_FALSE(plan.triggered);
    EXPECT_TRUE(plan.promote_indices.empty());
  }
  {
    const vector<BevelPackedStreamCandidate> candidates = {
        make_cand(0, 4096, 4096, 460 * MiB, false),
        make_cand(1, 4096, 4096, 400 * MiB, false),
    };
    const BevelPackedStreamPlan plan = bevel_plan_packed_mip_streaming(
        BEVEL_PACKED_STREAM_AUTO, mid, 0, candidates);
    EXPECT_TRUE(plan.triggered);
    ASSERT_EQ(plan.promote_indices.size(), 2u);
  }
}

TEST(BevelPackedStream, AutoTightVramPromotesLargestFirstUntilTargetRatio)
{
  ScopedPackedStreamEnv env;
  /* Headroom = 1000 MiB -> trigger = 850 MiB (85%), target = 300 MiB (30%). */
  const BevelVramState tight = make_vram_with_headroom(1000 * MiB);
  const vector<BevelPackedStreamCandidate> candidates = {
      make_cand(0, 4096, 4096, 64 * MiB, false),   /* eligible (small) */
      make_cand(1, 8192, 8192, 400 * MiB, false),  /* eligible (largest) */
      make_cand(2, 4096, 4096, 64 * MiB, true),    /* cutout -> never promoted */
      make_cand(3, 8192, 8192, 356 * MiB, false),  /* eligible (2nd largest) */
      make_cand(4, 256, 256, 16 * MiB, false),     /* < 512px -> never promoted */
  };
  /* Total planned = 900 MiB > 850 MiB -> triggers!
   * Promote idx 1 (400 MiB): remaining = 500 MiB (> 300 MiB).
   * Promote idx 3 (356 MiB): remaining = 144 MiB (<= 300 MiB) -> stop!
   * idx 0 (64 MiB), idx 2 (cutout), idx 4 (< 512px) remain full-res. */
  const BevelPackedStreamPlan plan = bevel_plan_packed_mip_streaming(
      BEVEL_PACKED_STREAM_AUTO, tight, 0, candidates);

  EXPECT_TRUE(plan.triggered);
  EXPECT_EQ(plan.headroom_bytes, 1000 * MiB);
  EXPECT_EQ(plan.planned_full_bytes, 900 * MiB);
  ASSERT_EQ(plan.promote_indices.size(), 2u);
  EXPECT_EQ(plan.promote_indices[0], 1u);
  EXPECT_EQ(plan.promote_indices[1], 3u);
  EXPECT_EQ(plan.promoted_full_bytes, 756 * MiB);
  EXPECT_LE(plan.planned_full_bytes - plan.promoted_full_bytes, 300 * MiB);
}

TEST(BevelPackedStream, AutoAccountsForResidentImageBytes)
{
  ScopedPackedStreamEnv env;
  /* Headroom = 1000 MiB -> trigger = 850 MiB (85%), target = 300 MiB (30%).
   * Resident images already occupy 700 MiB; new candidates add 200 MiB (total 900 MiB > 850 MiB).
   */
  const BevelVramState tight = make_vram_with_headroom(1000 * MiB);
  const vector<BevelPackedStreamCandidate> candidates = {
      make_cand(0, 4096, 4096, 128 * MiB, false),
      make_cand(1, 2048, 2048, 72 * MiB, false),
  };

  const BevelPackedStreamPlan plan = bevel_plan_packed_mip_streaming(
      BEVEL_PACKED_STREAM_AUTO, tight, 700 * MiB, candidates);

  EXPECT_TRUE(plan.triggered);
  EXPECT_EQ(plan.planned_full_bytes, 900 * MiB);
  /* Promoting both leaves 700 MiB resident (cannot drop below resident), so both eligible are
   * promoted. */
  ASSERT_EQ(plan.promote_indices.size(), 2u);
  EXPECT_EQ(plan.promote_indices[0], 0u);
  EXPECT_EQ(plan.promote_indices[1], 1u);
  EXPECT_EQ(plan.promoted_full_bytes, 200 * MiB);
}

TEST(BevelPackedStream, AutoMapHostSpillTriggersDespiteAmpleFree)
{
  ScopedPackedStreamEnv env;
  BevelVramState spilled = make_vram_with_headroom(6 * GiB);
  spilled.map_host_used = 128 * MiB;

  const vector<BevelPackedStreamCandidate> candidates = {
      make_cand(0, 2048, 2048, 16 * MiB, false),
      make_cand(1, 4096, 4096, 64 * MiB, false),
      make_cand(2, 4096, 4096, 64 * MiB, true),  /* cutout excluded */
      make_cand(3, 256, 256, 1 * MiB, false),    /* small excluded */
  };

  const BevelPackedStreamPlan plan = bevel_plan_packed_mip_streaming(
      BEVEL_PACKED_STREAM_AUTO, spilled, 0, candidates);

  EXPECT_TRUE(plan.triggered);
  ASSERT_EQ(plan.promote_indices.size(), 2u);
  EXPECT_EQ(plan.promote_indices[0], 1u);
  EXPECT_EQ(plan.promote_indices[1], 0u);
  EXPECT_EQ(plan.promoted_full_bytes, 80 * MiB);
}

TEST(BevelPackedStream, SmallAndCutoutOnlyNeverPromote)
{
  ScopedPackedStreamEnv env;
  const BevelVramState tight = make_vram_with_headroom(64 * MiB);
  const vector<BevelPackedStreamCandidate> candidates = {
      make_cand(0, 256, 256, 32 * MiB, false),
      make_cand(1, 4096, 4096, 64 * MiB, true),
  };

  const BevelPackedStreamPlan plan_auto = bevel_plan_packed_mip_streaming(
      BEVEL_PACKED_STREAM_AUTO, tight, 0, candidates);
  EXPECT_FALSE(plan_auto.triggered);
  EXPECT_TRUE(plan_auto.promote_indices.empty());

  const BevelPackedStreamPlan plan_always = bevel_plan_packed_mip_streaming(
      BEVEL_PACKED_STREAM_ALWAYS, tight, 0, candidates);
  EXPECT_FALSE(plan_always.triggered);
  EXPECT_TRUE(plan_always.promote_indices.empty());
}

TEST(BevelPackedStream, EnvOverridesPolicyAndHeadroomMb)
{
  ScopedPackedStreamEnv env;
  const BevelVramState roomy = make_vram_with_headroom(8 * GiB);
  const vector<BevelPackedStreamCandidate> candidates = {
      make_cand(0, 4096, 4096, 128 * MiB, false),
      make_cand(1, 4096, 4096, 128 * MiB, false),
  };

  /* Simulate a tight 280 MiB headroom GPU via env var: trigger = 238 MiB (85%),
   * target = 84 MiB (30%). */
  set_env_var("BEVEL_PACKED_STREAM_HEADROOM_MB", "280");
  const BevelPackedStreamPlan simulated = bevel_plan_packed_mip_streaming(
      BEVEL_PACKED_STREAM_AUTO, roomy, 0, candidates);
  EXPECT_TRUE(simulated.triggered);
  EXPECT_EQ(simulated.headroom_bytes, 280 * MiB);
  /* 256 MiB > 238 MiB; promoting 1 leaves 128 MiB > 84 MiB; promoting 2 leaves 0 <= 84 MiB. */
  ASSERT_EQ(simulated.promote_indices.size(), 2u);

  /* BEVEL_PACKED_STREAM=off suppresses streaming even when headroom is tight. */
  set_env_var("BEVEL_PACKED_STREAM", "off");
  const BevelPackedStreamPlan forced_off = bevel_plan_packed_mip_streaming(
      BEVEL_PACKED_STREAM_AUTO, roomy, 0, candidates);
  EXPECT_FALSE(forced_off.triggered);
  EXPECT_TRUE(forced_off.promote_indices.empty());

  /* BEVEL_PACKED_STREAM=always promotes even under roomy headroom. */
  set_env_var("BEVEL_PACKED_STREAM_HEADROOM_MB", nullptr);
  set_env_var("BEVEL_PACKED_STREAM", "always");
  const BevelPackedStreamPlan forced_always = bevel_plan_packed_mip_streaming(
      BEVEL_PACKED_STREAM_AUTO, roomy, 0, candidates);
  EXPECT_TRUE(forced_always.triggered);
  ASSERT_EQ(forced_always.promote_indices.size(), 2u);
}

CCL_NAMESPACE_END
