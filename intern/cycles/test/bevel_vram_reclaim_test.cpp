/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B9-1 -- host reclaim of spilled scene data (Block 9 Part 1b): the pure policy. */

#include <limits>

#include <gtest/gtest.h>

#include "device/bevel_vram_budget.h"
#include "device/bevel_vram_reclaim.h"

CCL_NAMESPACE_BEGIN

namespace {

constexpr size_t MiB = size_t(1) << 20;
constexpr size_t GiB = size_t(1) << 30;
constexpr size_t TOTAL_3080 = 10 * GiB;

BevelVramReclaimCandidate make_candidate(const size_t id,
                                         const MemoryType type,
                                         const size_t device_size,
                                         const bool host_equals_shared = false)
{
  BevelVramReclaimCandidate c;
  c.id = id;
  c.type = type;
  c.device_size = device_size;
  c.memory_size = device_size;
  c.is_shared = true;
  c.is_owned_by_device = true;
  c.has_host_pointer = true;
  c.host_equals_shared = host_equals_shared;
  c.shared_counter = 1;
  c.is_array = false;
  c.is_image_info = false;
  return c;
}

BevelVramReclaimBudget allowance_budget(const size_t allowance)
{
  BevelVramReclaimBudget budget;
  budget.allowance = allowance;
  budget.free_floor = 0;
  return budget;
}

size_t planned_bytes(const vector<BevelVramReclaimDecision> &plan)
{
  size_t bytes = 0;
  for (const BevelVramReclaimDecision &d : plan) {
    bytes += d.device_size;
  }
  return bytes;
}

}  // namespace

TEST(BevelVramReclaim, GlobalBeforeTexturePriority)
{
  vector<BevelVramReclaimCandidate> candidates;
  candidates.push_back(make_candidate(10, MEM_IMAGE_TEXTURE, 256 * MiB));
  candidates.push_back(make_candidate(11, MEM_GLOBAL, 16 * MiB));
  candidates.push_back(make_candidate(12, MEM_IMAGE_TEXTURE, 64 * MiB));
  candidates.push_back(make_candidate(13, MEM_GLOBAL, 128 * MiB));
  candidates.push_back(make_candidate(14, MEM_GLOBAL, 64 * MiB));

  /* Never promoted: other memory types, the image info table and backend arrays. */
  candidates.push_back(make_candidate(20, MEM_READ_ONLY, 32 * MiB));
  candidates.push_back(make_candidate(21, MEM_READ_WRITE, 32 * MiB));
  candidates.push_back(make_candidate(22, MEM_DEVICE_ONLY, 32 * MiB));
  BevelVramReclaimCandidate image_info_entry = make_candidate(23, MEM_GLOBAL, 4 * MiB);
  image_info_entry.is_image_info = true;
  candidates.push_back(image_info_entry);
  BevelVramReclaimCandidate array_entry = make_candidate(24, MEM_IMAGE_TEXTURE, 32 * MiB);
  array_entry.is_array = true;
  candidates.push_back(array_entry);

  const vector<BevelVramReclaimDecision> plan = bevel_vram_plan_reclaim(candidates,
                                                                        allowance_budget(2 * GiB));
  ASSERT_EQ(plan.size(), 5u);
  /* Globals (read on every traversal and shading step) largest first, then images. */
  EXPECT_EQ(plan[0].id, 13u);
  EXPECT_EQ(plan[1].id, 14u);
  EXPECT_EQ(plan[2].id, 11u);
  EXPECT_EQ(plan[3].id, 10u);
  EXPECT_EQ(plan[4].id, 12u);
  EXPECT_EQ(plan[0].type, MEM_GLOBAL);
  EXPECT_EQ(plan[3].type, MEM_IMAGE_TEXTURE);

  /* Equal sizes: deterministic order by id. */
  vector<BevelVramReclaimCandidate> ties;
  ties.push_back(make_candidate(9, MEM_GLOBAL, 64 * MiB));
  ties.push_back(make_candidate(3, MEM_GLOBAL, 64 * MiB));
  ties.push_back(make_candidate(7, MEM_GLOBAL, 64 * MiB));
  const vector<BevelVramReclaimDecision> tie_plan = bevel_vram_plan_reclaim(
      ties, allowance_budget(512 * MiB));
  ASSERT_EQ(tie_plan.size(), 3u);
  EXPECT_EQ(tie_plan[0].id, 3u);
  EXPECT_EQ(tie_plan[1].id, 7u);
  EXPECT_EQ(tie_plan[2].id, 9u);
}

TEST(BevelVramReclaim, SafeWhenHostEqualsShared)
{
  /* 1. Separate host copy (a texture moved by `move_textures_to_host`): no copy-out. */
  const BevelVramReclaimCandidate independent = make_candidate(1, MEM_GLOBAL, 64 * MiB, false);
  EXPECT_TRUE(bevel_vram_reclaim_is_eligible(independent));
  /* 2. host_pointer == shared_pointer (allocated in host memory to begin with), sole owner, no
   *    pitch padding: eligible, and the host data is copied out before the shared memory goes. */
  const BevelVramReclaimCandidate aliased = make_candidate(2, MEM_GLOBAL, 32 * MiB, true);
  EXPECT_TRUE(bevel_vram_reclaim_is_eligible(aliased));
  /* 3. No CPU copy at all. */
  BevelVramReclaimCandidate no_host = make_candidate(3, MEM_GLOBAL, 64 * MiB, false);
  no_host.has_host_pointer = false;
  EXPECT_FALSE(bevel_vram_reclaim_is_eligible(no_host));
  /* 4. Shared by several devices (multi-device). */
  BevelVramReclaimCandidate multi_shared = make_candidate(4, MEM_GLOBAL, 32 * MiB, true);
  multi_shared.shared_counter = 2;
  EXPECT_FALSE(bevel_vram_reclaim_is_eligible(multi_shared));
  /* 5. Invalid reference count. */
  BevelVramReclaimCandidate zero_ref = make_candidate(5, MEM_GLOBAL, 32 * MiB, true);
  zero_ref.shared_counter = 0;
  EXPECT_FALSE(bevel_vram_reclaim_is_eligible(zero_ref));
  /* 6. Aliased with a pitch-padded device layout: the layouts differ, never. */
  BevelVramReclaimCandidate padded_alias = make_candidate(6, MEM_IMAGE_TEXTURE, 32 * MiB, true);
  padded_alias.memory_size = 30 * MiB;
  EXPECT_FALSE(bevel_vram_reclaim_is_eligible(padded_alias));
  /* 7. Separate host copy with pitch padding: safe (the 2D copy handles the pitch). */
  BevelVramReclaimCandidate padded = make_candidate(7, MEM_IMAGE_TEXTURE, 34 * MiB, false);
  padded.memory_size = 32 * MiB;
  EXPECT_TRUE(bevel_vram_reclaim_is_eligible(padded));
  /* 8. Owned through a multi-device key, not this device. */
  BevelVramReclaimCandidate foreign = make_candidate(8, MEM_GLOBAL, 16 * MiB, false);
  foreign.is_owned_by_device = false;
  EXPECT_FALSE(bevel_vram_reclaim_is_eligible(foreign));

  const vector<BevelVramReclaimCandidate> all = {
      independent, aliased, no_host, multi_shared, zero_ref, padded_alias, padded, foreign};
  const vector<BevelVramReclaimDecision> plan = bevel_vram_plan_reclaim(all,
                                                                        allowance_budget(1 * GiB));
  ASSERT_EQ(plan.size(), 3u);
  EXPECT_EQ(plan[0].id, 1u);
  EXPECT_FALSE(plan[0].needs_host_copy_out);
  EXPECT_EQ(plan[1].id, 2u);
  EXPECT_TRUE(plan[1].needs_host_copy_out);
  EXPECT_EQ(plan[2].id, 7u);
  EXPECT_FALSE(plan[2].needs_host_copy_out);
}

TEST(BevelVramReclaim, NanoVdbLinear)
{
  /* NanoVDB grids are linear device memory read through a raw pointer: no texture object, no
   * pitch, the image info gets the device pointer. */
  const BevelVramReclaimLayout vdb = bevel_vram_reclaim_layout(
      MEM_IMAGE_TEXTURE, true, 0, 96 * MiB, 96 * MiB, 256);
  EXPECT_FALSE(vdb.pitched);
  EXPECT_FALSE(vdb.tex_object);
  EXPECT_EQ(vdb.alloc_size, 96 * MiB);

  /* A 2D byte4 image 1000 px wide: rows of 4000 bytes padded to the 256-byte pitch alignment,
   * like `CUDADevice::image_alloc`. */
  const size_t src_pitch = 1000 * 4;
  const BevelVramReclaimLayout img = bevel_vram_reclaim_layout(
      MEM_IMAGE_TEXTURE, false, 500, src_pitch * 500, src_pitch, 256);
  EXPECT_TRUE(img.pitched);
  EXPECT_TRUE(img.tex_object);
  EXPECT_EQ(img.alloc_size, size_t(4096) * 500);

  /* A 1D (linear) image keeps its size and still needs a texture object. */
  const BevelVramReclaimLayout lin = bevel_vram_reclaim_layout(
      MEM_IMAGE_TEXTURE, false, 0, 4 * MiB, 4 * MiB, 256);
  EXPECT_FALSE(lin.pitched);
  EXPECT_TRUE(lin.tex_object);
  EXPECT_EQ(lin.alloc_size, 4 * MiB);

  /* Global memory: linear, no texture object (the kernel global pointer is re-copied). */
  const BevelVramReclaimLayout glob = bevel_vram_reclaim_layout(
      MEM_GLOBAL, false, 0, 8 * MiB, 8 * MiB, 256);
  EXPECT_FALSE(glob.pitched);
  EXPECT_FALSE(glob.tex_object);
  EXPECT_EQ(glob.alloc_size, 8 * MiB);
}

TEST(BevelVramReclaim, RespectsAllowanceNotStockHeadroom)
{
  /* A 3080 with 4 GiB free and a 3.5 GiB frame reserve: next render buffers 1 GiB, stock pool
   * 768 MiB, unmeasured denoiser scratch 768 MiB, base reserve 1 GiB. */
  BevelVramState s;
  s.total = TOTAL_3080;
  s.free = 4 * GiB;
  s.next_buffers_bytes = 1 * GiB;
  s.pool_stock_bytes = 768 * MiB;
  /* No pool is allocated yet: the hygiene reserve has no pool term (2816 MiB), the reclaim
   * reserve holds the stock-size pool (3584 MiB). */
  ASSERT_EQ(bevel_pipe_frame_reserve(s), size_t(2816) * MiB);
  const BevelVramReclaimBudget budget = bevel_vram_reclaim_budget(s);
  EXPECT_EQ(budget.allowance, 512 * MiB);
  EXPECT_EQ(budget.free_floor, size_t(3584) * MiB);

  vector<BevelVramReclaimCandidate> candidates;
  candidates.push_back(make_candidate(1, MEM_GLOBAL, 300 * MiB));
  candidates.push_back(make_candidate(2, MEM_IMAGE_TEXTURE, 300 * MiB));
  candidates.push_back(make_candidate(3, MEM_IMAGE_TEXTURE, 200 * MiB));
  candidates.push_back(make_candidate(4, MEM_IMAGE_TEXTURE, 64 * MiB));
  const vector<BevelVramReclaimDecision> plan = bevel_vram_plan_reclaim(candidates, budget);
  /* Stock's headrooms (32 / 128 MiB below 4 GiB free) would have moved all 864 MiB. */
  EXPECT_LE(planned_bytes(plan), 512 * MiB);
  ASSERT_EQ(plan.size(), 2u);
  EXPECT_EQ(plan[0].id, 1u);
  EXPECT_EQ(plan[1].id, 3u);
  EXPECT_EQ(planned_bytes(plan), 500 * MiB);

  /* Exact fit at the allowance, one byte over does not. */
  vector<BevelVramReclaimCandidate> exact = {make_candidate(5, MEM_GLOBAL, 512 * MiB)};
  EXPECT_EQ(bevel_vram_plan_reclaim(exact, budget).size(), 1u);
  exact[0].device_size = exact[0].memory_size = 512 * MiB + 1;
  EXPECT_TRUE(bevel_vram_plan_reclaim(exact, budget).empty());

  /* Each move re-checks the live free memory against the floor (another process may have taken
   * VRAM since the plan), and the remaining allowance. Overflow-safe. */
  EXPECT_TRUE(bevel_vram_reclaim_fits_live(4 * GiB, budget.free_floor, 512 * MiB, 512 * MiB));
  EXPECT_FALSE(bevel_vram_reclaim_fits_live(4 * GiB - 1, budget.free_floor, 512 * MiB, 512 * MiB));
  /* An external process took 1 GiB since the plan: this move no longer fits. */
  EXPECT_FALSE(bevel_vram_reclaim_fits_live(3 * GiB, budget.free_floor, 300 * MiB, 512 * MiB));
  EXPECT_FALSE(bevel_vram_reclaim_fits_live(8 * GiB, budget.free_floor, 512 * MiB, 511 * MiB));
  EXPECT_FALSE(bevel_vram_reclaim_fits_live(1 * GiB, budget.free_floor, 1, 512 * MiB));
  EXPECT_FALSE(bevel_vram_reclaim_fits_live(8 * GiB, 0, 0, 512 * MiB));
  EXPECT_FALSE(bevel_vram_reclaim_fits_live(
      8 * GiB, 0, std::numeric_limits<size_t>::max(), std::numeric_limits<size_t>::max() - 1));

  /* With the pool released (hygiene free, or Block 1 before the full-frame denoise) the reserve
   * still holds the stock-size pool: the pool's floor is never given to reclaim. */
  BevelVramState released = s;
  released.pool_bytes = 0;
  released.resident_pool_bytes = 0;
  EXPECT_EQ(bevel_vram_reclaim_budget(released).allowance, 512 * MiB);
  /* An enlarged resident pool is credited (the pool yields to reclaim: it re-sizes after it). */
  BevelVramState enlarged = s;
  enlarged.free = 3328 * MiB;
  enlarged.pool_bytes = 2 * GiB;
  enlarged.resident_pool_bytes = 2 * GiB;
  EXPECT_EQ(bevel_vram_reclaim_budget(enlarged).allowance, 512 * MiB);
  EXPECT_EQ(bevel_vram_reclaim_budget(enlarged).free_floor, size_t(2816) * MiB);
  /* Never more than is free. */
  BevelVramState over = enlarged;
  over.free = 100 * MiB;
  over.resident_pool_bytes = over.pool_bytes = 8 * GiB;
  over.resident_denoiser_scratch = 4 * GiB; /* Credit above the reserve: floor 0. */
  EXPECT_EQ(bevel_vram_reclaim_budget(over).free_floor, size_t(0));
  EXPECT_EQ(bevel_vram_reclaim_budget(over).allowance, 100 * MiB);
}

TEST(BevelVramReclaim, LatchArmedPromotedDisabled)
{
  BevelReclaimLatch latch;
  EXPECT_EQ(latch.state, BEVEL_RECLAIM_ARMED);
  EXPECT_TRUE(latch.allows_reclaim());

  /* Host-mapped memory growing while armed (the hog arrives) changes nothing. */
  EXPECT_FALSE(latch.observe(2 * GiB));
  EXPECT_EQ(latch.state, BEVEL_RECLAIM_ARMED);
  /* A reclaim that moved nothing changes nothing. */
  latch.on_promoted(0, 2 * GiB);
  EXPECT_EQ(latch.state, BEVEL_RECLAIM_ARMED);

  /* A promotion: 1.6 of 2 GiB back on the device. */
  latch.on_promoted(1600 * MiB, 400 * MiB);
  EXPECT_EQ(latch.state, BEVEL_RECLAIM_PROMOTED);
  EXPECT_TRUE(latch.allows_reclaim());
  /* Stable or shrinking host-mapped memory: still promoted; a second partial promotion moves the
   * baseline down. */
  EXPECT_FALSE(latch.observe(400 * MiB));
  latch.on_promoted(400 * MiB, 0);
  EXPECT_EQ(latch.state, BEVEL_RECLAIM_PROMOTED);
  EXPECT_FALSE(latch.observe(0));

  /* A spill after the promotion: the ping-pong. Disabled, reported exactly once. */
  EXPECT_TRUE(latch.observe(64 * MiB));
  EXPECT_EQ(latch.state, BEVEL_RECLAIM_DISABLED);
  EXPECT_FALSE(latch.allows_reclaim());
  EXPECT_FALSE(latch.observe(1 * GiB));
  EXPECT_FALSE(latch.observe(0));

  /* Sticky for the session: nothing re-arms it. */
  latch.on_promoted(1 * GiB, 0);
  EXPECT_EQ(latch.state, BEVEL_RECLAIM_DISABLED);
  EXPECT_FALSE(latch.allows_reclaim());
}

TEST(BevelVramReclaim, NoPlanWhenNothingSpilled)
{
  const BevelVramReclaimBudget budget = allowance_budget(4 * GiB);
  /* Empty input. */
  EXPECT_TRUE(bevel_vram_plan_reclaim({}, budget).empty());
  /* Resident allocations (not in mapped host memory) are never candidates. */
  vector<BevelVramReclaimCandidate> resident;
  resident.push_back(make_candidate(1, MEM_GLOBAL, 64 * MiB));
  resident.push_back(make_candidate(2, MEM_IMAGE_TEXTURE, 128 * MiB));
  for (BevelVramReclaimCandidate &c : resident) {
    c.is_shared = false;
  }
  EXPECT_TRUE(bevel_vram_plan_reclaim(resident, budget).empty());
  /* A zero allowance (the frame reserve is not held) plans nothing, even with spilled data. */
  vector<BevelVramReclaimCandidate> spilled = {make_candidate(3, MEM_GLOBAL, 16 * MiB)};
  EXPECT_TRUE(bevel_vram_plan_reclaim(spilled, allowance_budget(0)).empty());
  /* The session skips the device walk entirely without host-mapped memory. */
  EXPECT_FALSE(bevel_vram_reclaim_worth_trying(0, 4 * GiB));
  EXPECT_FALSE(bevel_vram_reclaim_worth_trying(64 * MiB, 0));
  EXPECT_TRUE(bevel_vram_reclaim_worth_trying(64 * MiB, 1));
}

TEST(BevelVramReclaim, TiledDenoisePeakHeld)
{
  /* Pressure scenario on a 10 GB GPU (4K interior, 4 tiles, OIDN GPU, Persistent Data, hygiene on):
   * a full-frame denoise moved 2196 MiB of textures to the host while a 3.2 GB second process held
   * the device. At the next frame's start 3882 MiB were free
   * (3198 at the frame end + 684 freed by hygiene) because of those moved textures; the reserve
   * without the denoise (tile buffer 34 + stock pool 650 + base 1024 MiB, scratch resident)
   * promoted 1360 MiB back, the next denoise's 1360 MiB temporary full-frame buffer spilled them
   * again and the latch disabled the reclaim. A frame's VRAM peak is 1362 MiB over its start. */
  EXPECT_EQ(bevel_vram_reclaim_frame_transient(true, false, true, 1360 * MiB), 1360 * MiB);
  /* Untiled on the denoiser's device: in place, nothing. On another device: the copy. */
  EXPECT_EQ(bevel_vram_reclaim_frame_transient(false, false, true, 1360 * MiB), size_t(0));
  EXPECT_EQ(bevel_vram_reclaim_frame_transient(false, true, true, 1360 * MiB), 1360 * MiB);
  /* No GPU denoiser: nothing. */
  EXPECT_EQ(bevel_vram_reclaim_frame_transient(true, true, false, 1360 * MiB), size_t(0));

  BevelVramState s;
  s.total = TOTAL_3080;
  s.free = 3882 * MiB;
  s.next_buffers_bytes = 34 * MiB;
  s.pool_stock_bytes = 650 * MiB;
  s.denoiser_scratch = s.resident_denoiser_scratch = 1590 * MiB;
  s.map_host_used = 2196 * MiB;
  /* Without the transient: the run's numbers (floor 1708 MiB, allowance 2174 MiB). */
  EXPECT_EQ(bevel_vram_reclaim_budget(s).free_floor, size_t(1708) * MiB);
  EXPECT_EQ(bevel_vram_reclaim_budget(s).allowance, size_t(2174) * MiB);
  /* With it: what comes back still leaves the frame's re-allocations, the temporary full-frame
   * buffer and the base reserve free. */
  s.frame_transient_bytes = bevel_vram_reclaim_frame_transient(true, false, true, 1360 * MiB);
  const BevelVramReclaimBudget budget = bevel_vram_reclaim_budget(s);
  EXPECT_EQ(budget.free_floor, size_t(3068) * MiB);
  EXPECT_EQ(budget.allowance, size_t(814) * MiB);
  EXPECT_GE(s.free - budget.allowance - 684 * MiB - 1360 * MiB, size_t(1024) * MiB);
  /* The hog left (3.2 GB more free): everything spilled fits again. */
  s.free += 3200 * MiB;
  EXPECT_GE(bevel_vram_reclaim_budget(s).allowance, s.map_host_used);
  /* The transient is a reclaim term only: the hygiene pressure reserve is unchanged. */
  BevelVramState h = s;
  h.frame_transient_bytes = 0;
  EXPECT_EQ(bevel_pipe_frame_reserve(s), bevel_pipe_frame_reserve(h));
}

TEST(BevelVramReclaim, NoPromotionWhileAnotherProcessHoldsMore)
{
  /* Full-frame denoise transient under sustained external VRAM load: while the other process is
   * alive, the device-wide margin showed 909 MiB available with the temporary buffer and the
   * base reserve still free, and the next denoise spilled 1392 MiB again (empirical: the
   * device-wide figure overstated what the driver let this process allocate while the hog held
   * memory). Other processes' use above the session's baseline (+256 MiB slack) is charged against
   * the allowance and added to the floor (a charge rather than a veto, so lasting small growth
   * on a roomy card does not block the reclaim for the rest of the session). */
  BevelVramState s;
  s.free = 3882 * MiB;         /* device-wide (NVML clamp) */
  s.process_free = 7100 * MiB; /* per-process view: blind to the 3.2 GB hog (looser) */
  EXPECT_EQ(bevel_pipe_external_bytes(s), 3218 * MiB);
  s.process_free = 1000 * MiB; /* Never negative. */
  EXPECT_EQ(bevel_pipe_external_bytes(s), size_t(0));
  s.process_free = 0; /* Unknown per-process figure: no external use visible (Linux, TCC). */
  EXPECT_EQ(bevel_pipe_external_bytes(s), size_t(0));

  /* E2 run 4 (frame 367, hog alive): 2084 MiB other use, baseline 0, allowance 909 MiB with the
   * one-buffer transient -> nothing moves, and the floor rises by the excess. */
  BevelVramReclaimBudget e2;
  e2.allowance = 909 * MiB;
  e2.free_floor = 3069 * MiB;
  const size_t excess = 2084 * MiB - BEVEL_RECLAIM_EXTERNAL_SLACK;
  const BevelVramReclaimBudget held = bevel_vram_reclaim_charge_external(e2, 2084 * MiB, true, 0);
  EXPECT_EQ(held.allowance, size_t(0));
  EXPECT_EQ(held.free_floor, 3069 * MiB + excess);
  /* Hog gone: back at the baseline, nothing charged. */
  const BevelVramReclaimBudget back = bevel_vram_reclaim_charge_external(e2, 0, true, 0);
  EXPECT_EQ(back.allowance, 909 * MiB);
  EXPECT_EQ(back.free_floor, 3069 * MiB);
  /* Within the slack: nothing charged; one byte over: one byte charged. */
  EXPECT_EQ(
      bevel_vram_reclaim_charge_external(e2, BEVEL_RECLAIM_EXTERNAL_SLACK, true, 0).allowance,
      909 * MiB);
  EXPECT_EQ(
      bevel_vram_reclaim_charge_external(e2, BEVEL_RECLAIM_EXTERNAL_SLACK + 1, true, 0).allowance,
      909 * MiB - 1);
  /* A roomy 16 GB display card whose desktop grew by 300 MiB since the baseline and stays there:
   * 44 MiB charged, the reclaim still promotes gigabytes (the old veto blocked it for good). */
  BevelVramReclaimBudget roomy;
  roomy.allowance = 4 * GiB;
  roomy.free_floor = 3 * GiB;
  const BevelVramReclaimBudget grown = bevel_vram_reclaim_charge_external(
      roomy, 1800 * MiB, true, 1500 * MiB);
  EXPECT_EQ(grown.allowance, 4 * GiB - 44 * MiB);
  EXPECT_EQ(grown.free_floor, 3 * GiB + 44 * MiB);
  /* No baseline yet (the spill came on the session's first frame): nothing charged; the latch is
   * the net. */
  EXPECT_EQ(bevel_vram_reclaim_charge_external(e2, 2084 * MiB, false, 0).allowance, 909 * MiB);

  /* The baseline is taken only at a frame end with nothing host-mapped. */
  EXPECT_TRUE(bevel_vram_reclaim_external_baseline_frame(0));
  EXPECT_FALSE(bevel_vram_reclaim_external_baseline_frame(2196 * MiB));
}

CCL_NAMESPACE_END
