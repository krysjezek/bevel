/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-5 -- Fast Cut-Out Shadows in the shared VRAM budget: resident cap, yield to an
 * untiled frame, post-update yield check, and keeping cutout arrays out of transient frees. */

#include <cstring>

#include <gtest/gtest.h>

#include "device/bevel_vram_budget.h"
#include "device/bevel_vram_reclaim.h"
#include "integrator/bevel_pipe_hygiene.h"
#include "scene/bevel_cutout.h"
#include "session/bevel_tiles.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr size_t MiB = size_t(1) << 20;
constexpr size_t GiB = size_t(1) << 30;

}  // namespace

TEST(BevelCutoutBudget, NonDiscreteMaxBytes)
{
  BevelVramState s;
  EXPECT_EQ(bevel_cutout_byte_cap(s, false), BEVEL_CUTOUT_CAP_MAX_BYTES);
  EXPECT_EQ(BEVEL_CUTOUT_CAP_MAX_BYTES, BEVEL_CUTOUT_MAX_BYTES);
}

TEST(BevelCutoutBudget, SixteenthOfHeadroom)
{
  BevelVramState s;
  s.total = 10 * GiB;
  s.denoiser_scratch = 256 * MiB;
  s.free = 2 * GiB;
  const size_t reserve = bevel_pipe_frame_reserve(s);
  ASSERT_LT(reserve, s.free);
  EXPECT_EQ(bevel_cutout_byte_cap(s, true), (s.free - reserve) / 16);

  /* Plenty of headroom clamps at the fixed maximum. */
  s.free = 9 * GiB;
  EXPECT_EQ(bevel_cutout_byte_cap(s, true), BEVEL_CUTOUT_CAP_MAX_BYTES);
}

TEST(BevelCutoutBudget, CapZeroWhenNoHeadroom)
{
  BevelVramState s;
  s.total = 10 * GiB;
  s.free = 512 * MiB;
  EXPECT_EQ(bevel_cutout_byte_cap(s, true), size_t(0));
}

TEST(BevelCutoutBudget, ResidentCutoutBytesCredited)
{
  BevelVramState s;
  s.total = 10 * GiB;
  s.free = 2 * GiB;
  const size_t cap = bevel_cutout_byte_cap(s, true);
  BevelVramState after = s;
  after.free -= cap;
  after.bevel_cutout_bytes = cap;
  EXPECT_EQ(bevel_cutout_byte_cap(after, true), cap);
}

TEST(BevelCutoutBudget, YieldsBeforeUntiled)
{
  const size_t overhead = 64 * MiB;
  for (size_t free_mib = 5000; free_mib <= 8000; free_mib += 16) {
    BevelUntiledBudget b;
    b.vram.total = 10 * GiB;
    b.vram.free = free_mib * MiB - overhead;
    b.full_frame_bytes = size_t(3840) * 2160 * 256;
    b.gpu_denoiser = true;
    const bool fits = bevel_untiled_fits(b);
    const size_t need = fits ? bevel_untiled_need_bytes(b) : 0;
    const size_t cap = bevel_cutout_byte_cap(b.vram, true, need);
    BevelUntiledBudget charged = b;
    charged.vram.free -= cap;
    charged.vram.bevel_cutout_bytes = cap;
    if (fits) {
      EXPECT_TRUE(bevel_untiled_fits(charged)) << free_mib << " MiB free, cap " << (cap >> 20);
    }
    else {
      const size_t room = bevel_vram_sat_sub(bevel_pipe_available(b.vram),
                                             bevel_pipe_frame_reserve(b.vram));
      EXPECT_EQ(cap, std::min(BEVEL_CUTOUT_CAP_MAX_BYTES, room / 16)) << free_mib;
    }
    EXPECT_LE(cap, BEVEL_CUTOUT_CAP_MAX_BYTES);
  }
}

TEST(BevelCutoutBudget, YieldAfterSceneUpdate)
{
  BevelVramState before;
  before.total = 10 * GiB;
  before.free = 9 * GiB;
  const size_t cap_before = bevel_cutout_byte_cap(before, true);
  EXPECT_EQ(cap_before, BEVEL_CUTOUT_CAP_MAX_BYTES);

  const size_t resident = cap_before;
  BevelVramState after = before;
  after.free = 3 * GiB - resident;
  after.bevel_cutout_bytes = resident;
  const size_t cap_after = bevel_cutout_byte_cap(after, true);
  EXPECT_LT(cap_after, cap_before);
  EXPECT_TRUE(bevel_cutout_must_yield(resident, cap_after));
  EXPECT_FALSE(bevel_cutout_must_yield(cap_after, cap_after));

  /* Once yielded to cap_after, the next frame's cap stabilizes with no oscillation. */
  BevelVramState next = after;
  next.free = after.free + (resident - cap_after);
  next.bevel_cutout_bytes = cap_after;
  EXPECT_EQ(bevel_cutout_byte_cap(next, true), cap_after);
  EXPECT_FALSE(bevel_cutout_must_yield(cap_after, bevel_cutout_byte_cap(next, true)));
}

TEST(BevelPipeHygiene, CutoutNotTransient)
{
  const char *kept[] = {
      "bevel_cutout_shader",
      "bevel_cutout_object",
      "bevel_cutout_grid",
      "bevel_cutout_states",
  };
  for (const BevelPipeTransientEntry &entry : bevel_pipe_transient_allowlist()) {
    EXPECT_EQ(strstr(entry.member, "bevel_cutout"), nullptr) << entry.member;
    EXPECT_EQ(strstr(entry.member, "bevel_omm"), nullptr) << entry.member;
  }
  const std::vector<const char *> never = bevel_pipe_transient_never_freed();
  for (const char *name : kept) {
    bool found = false;
    for (const char *n : never) {
      found |= (strcmp(n, name) == 0);
    }
    EXPECT_TRUE(found) << name;
  }
}

TEST(BevelVramReclaim, CutoutTablesFollowGlobalMemoryPolicy)
{
  BevelVramReclaimCandidate dev_only;
  dev_only.type = MEM_DEVICE_ONLY;
  dev_only.device_size = dev_only.memory_size = 8 * MiB;
  dev_only.is_shared = true;
  dev_only.has_host_pointer = true;
  dev_only.shared_counter = 1;
  EXPECT_FALSE(bevel_vram_reclaim_is_eligible(dev_only));

  BevelVramReclaimCandidate global_table = dev_only;
  global_table.type = MEM_GLOBAL;
  EXPECT_TRUE(bevel_vram_reclaim_is_eligible(global_table));
}

CCL_NAMESPACE_END
