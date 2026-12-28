/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: BV-B9-1 begin */
/* Host reclaim of spilled scene data (Block 9 Part 1b): the policy, pure and header-only so the
 * GTest runs it on the CPU. The mechanism is `CUDADevice::bevel_reclaim_host_memory()`, called by
 * `Session` once per frame after the scene update.
 *
 * Under VRAM pressure stock Cycles moves textures and global scene buffers to mapped host memory
 * (`GPUDevice::move_textures_to_host`, or the host fallback of `generic_alloc`) and never moves
 * them back: with Persistent Data every later frame reads them over PCIe (E2: +46 % per frame for
 * the rest of the session after a 3 GB second process left). The reclaim moves them back once the
 * device has room again:
 * 1. Budget: at most `bevel_pipe_reclaim_allowance` in total, so the frame reserve
 *    shared with the path pool, the render buffers, the denoiser and BV-B5-1's untiled frame stays
 *    free. The reserve holds at least the stock-size path pool (never given to reclaim); an
 *    enlarged pool counts as available, because it re-sizes after the reclaim and yields.
 * 2. Each move re-queries the device's free memory and keeps the floor (another process may have
 *    taken memory since the plan).
 * 3. Priority: MEM_GLOBAL (geometry, attributes, shaders, lights: read on every traversal and
 *    shading step) largest first, then MEM_IMAGE_TEXTURE largest first.
 * 4. Safety (`host_pointer == shared_pointer` invariant):
 *    - an allocation without a CPU copy, shared by several devices or reached through a
 *      multi-device key is never moved (so multi-device sessions do not reclaim);
 *    - an aliased allocation (host_pointer == shared_pointer) is moved only with an identical
 *      layout, and its CPU data is copied to a fresh host buffer before the shared memory is
 *      freed (`needs_host_copy_out`).
 * 5. Latch (`BevelReclaimLatch`): a spill after a promotion is a ping-pong; reclaim is then off
 * for the rest of the session (logged once). */

#include <algorithm>
#include <cstddef>

#include "device/bevel_vram_budget.h"
#include "device/memory.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

/* One allocation of the device, as the planner sees it. */
struct BevelVramReclaimCandidate {
  /* Caller's identifier (index into its snapshot). */
  size_t id = 0;
  /* Only MEM_GLOBAL and MEM_IMAGE_TEXTURE are promotable. */
  MemoryType type = MEM_READ_ONLY;
  /* Bytes of the allocation (with any 2D pitch padding). */
  size_t device_size = 0;
  /* Logical host buffer size (`mem.memory_size()`). */
  size_t memory_size = 0;
  /* In mapped host memory (`mem.is_shared(device)`). */
  bool is_shared = false;
  /* `mem.device == device` (not reached through a multi-device key). */
  bool is_owned_by_device = true;
  /* `mem.host_pointer != nullptr`. */
  bool has_host_pointer = false;
  /* `mem.host_pointer == mem.shared_pointer`. */
  bool host_equals_shared = false;
  /* `mem.shared_counter`. */
  int shared_counter = 0;
  /* Backed by a backend array object (never moved by stock either). */
  bool is_array = false;
  /* The image info table (never host-mapped). */
  bool is_image_info = false;
};

struct BevelVramReclaimDecision {
  size_t id = 0;
  MemoryType type = MEM_READ_ONLY;
  size_t device_size = 0;
  /* host_pointer == shared_pointer: copy `memory_size` bytes to a fresh host buffer and point
   * `host_pointer` at it before the shared memory is freed. */
  bool needs_host_copy_out = false;
};

struct BevelVramReclaimBudget {
  /* Bytes the reclaim may move back in total (`bevel_pipe_reclaim_allowance`). */
  size_t allowance = 0;
  /* Free device memory every move must leave: the frame reserve minus what of it is resident
   * (the per-move live re-check). */
  size_t free_floor = 0;
};

/* The reclaim budget at a frame start (after the scene update): the shared frame reserve plus the
 * frame's denoise transient (`frame_transient_bytes`), with the path-pool term at least the
 * stock-size pool. A released pool (hygiene free, or Block 1's release
 * before a full-frame denoise) re-allocates at least its stock floor; an enlarged resident pool is
 * credited as available, because it re-sizes after the reclaim and yields to it. */
inline BevelVramReclaimBudget bevel_vram_reclaim_budget(const BevelVramState &state)
{
  BevelVramState s = state;
  s.pool_bytes = std::max(s.pool_bytes, s.pool_stock_bytes);
  BevelVramReclaimBudget budget;
  const size_t reserve = bevel_vram_sat_add(bevel_pipe_frame_reserve(s), s.frame_transient_bytes);
  const size_t resident = bevel_vram_sat_add(s.resident_pool_bytes, s.resident_denoiser_scratch);
  budget.free_floor = bevel_vram_sat_sub(reserve, resident);
  budget.allowance = std::min(bevel_vram_sat_sub(bevel_pipe_available(s), reserve), s.free);
  return budget;
}

/* Device memory the coming frame's GPU denoise allocates for a while (on top of the resident
 * denoiser scratch), which the reclaim must leave free: the full-frame "temporary buffer on
 * denoiser device" when the denoise does not run in place, i.e. for a tiled render (the full frame
 * is assembled for the denoise) or a denoiser on another device. An untiled frame on the
 * denoiser's own device denoises its resident work buffer in place: nothing. E2 (4K interior benchmark, 4 tiles,
 * OIDN GPU, RTX 3080): the VRAM peak of a frame is 1362 MiB over its start, one full-frame buffer
 * (1360 MiB). Without the term a promotion right after a spill refilled the room the denoise
 * needs, the next denoise spilled again and the latch disabled the reclaim. */
inline size_t bevel_vram_reclaim_frame_transient(const bool tiled,
                                                 const bool denoiser_on_other_device,
                                                 const bool gpu_denoiser,
                                                 const size_t full_frame_bytes)
{
  if (!gpu_denoiser || !(tiled || denoiser_on_other_device)) {
    return 0;
  }
  return full_frame_bytes;
}

/* Other processes' device memory (`bevel_pipe_external_bytes`) the reclaim tolerates above the
 * session's baseline (driver and compositor noise). */
inline constexpr size_t BEVEL_RECLAIM_EXTERNAL_SLACK = size_t(256) << 20;

/* Other processes' device memory above the session's baseline (the last frame end with nothing
 * host-mapped) plus the slack is charged against the reclaim budget: taken off the allowance and
 * added to the floor (a charge rather than a veto, so a desktop or second app that grew a
 * little and stays never blocks reclaim for the rest of the session on a roomy card).
 *
 * An empirical guard (E2 run 3, RTX 3080 under WDDM): with a 3.2 GB second process still holding
 * memory, the device-wide (NVML) margin said 896 MiB could come back with the denoise's temporary
 * buffer and the base reserve still free, yet the next denoise moved 1392 MiB to the host again.
 * The per-process `cuMemGetInfo` view is looser there (blind to the other process), so stock's
 * headroom check is not what tripped; more plausibly the driver's per-process budget made an
 * allocation in `generic_alloc` fail and fall back to host memory. With the charge, the E2 hog's
 * 2084 MiB excess exceeds the ~900 MiB allowance: nothing moves while it lives. Without a baseline
 * yet: no charge; the latch is the safety net.
 *
 * The double count is deliberate: other processes' memory is already outside `state.free` (and
 * so outside the allowance and the live `free_now()` check), and charging their excess again here
 * is the empirical WDDM margin that reproduces the E2 result; do not "fix" it into a no-op. */
inline BevelVramReclaimBudget bevel_vram_reclaim_charge_external(BevelVramReclaimBudget budget,
                                                                 const size_t external_now,
                                                                 const bool have_baseline,
                                                                 const size_t external_baseline)
{
  if (!have_baseline) {
    return budget;
  }
  const size_t excess = bevel_vram_sat_sub(
      external_now, bevel_vram_sat_add(external_baseline, BEVEL_RECLAIM_EXTERNAL_SLACK));
  budget.allowance = bevel_vram_sat_sub(budget.allowance, excess);
  budget.free_floor = bevel_vram_sat_add(budget.free_floor, excess);
  return budget;
}

/* A frame end that may set the baseline: the device held everything (nothing host-mapped). */
inline bool bevel_vram_reclaim_external_baseline_frame(const size_t map_host_used)
{
  return map_host_used == 0;
}

/* No device walk without host-mapped memory or without an allowance. */
inline bool bevel_vram_reclaim_worth_trying(const size_t map_host_used, const size_t allowance)
{
  return map_host_used > 0 && allowance > 0;
}

inline int bevel_vram_reclaim_priority(const MemoryType type)
{
  if (type == MEM_GLOBAL) {
    return 0;
  }
  if (type == MEM_IMAGE_TEXTURE) {
    return 1;
  }
  return 2;
}

inline bool bevel_vram_reclaim_is_eligible(const BevelVramReclaimCandidate &candidate)
{
  if (candidate.type != MEM_GLOBAL && candidate.type != MEM_IMAGE_TEXTURE) {
    return false;
  }
  if (candidate.is_image_info || candidate.is_array) {
    return false;
  }
  if (!candidate.is_shared || !candidate.is_owned_by_device) {
    return false;
  }
  if (candidate.device_size == 0 || candidate.memory_size == 0 ||
      candidate.device_size < candidate.memory_size)
  {
    return false;
  }
  if (!candidate.has_host_pointer) {
    return false;
  }
  if (candidate.shared_counter != 1) {
    return false;
  }
  if (candidate.host_equals_shared && candidate.device_size != candidate.memory_size) {
    /* Aliased host/shared buffers exist only without pitch padding. */
    return false;
  }
  return true;
}

inline bool bevel_vram_reclaim_compare(const BevelVramReclaimCandidate &a,
                                       const BevelVramReclaimCandidate &b)
{
  const int priority_a = bevel_vram_reclaim_priority(a.type);
  const int priority_b = bevel_vram_reclaim_priority(b.type);
  if (priority_a != priority_b) {
    return priority_a < priority_b;
  }
  if (a.device_size != b.device_size) {
    return a.device_size > b.device_size;
  }
  return a.id < b.id;
}

/* Greedy plan within the allowance: eligible candidates in priority order; one that does not fit
 * the remaining allowance is skipped, smaller ones after it may still fit. */
inline vector<BevelVramReclaimDecision> bevel_vram_plan_reclaim(
    const vector<BevelVramReclaimCandidate> &candidates, const BevelVramReclaimBudget &budget)
{
  vector<BevelVramReclaimCandidate> eligible;
  eligible.reserve(candidates.size());
  for (const BevelVramReclaimCandidate &candidate : candidates) {
    if (bevel_vram_reclaim_is_eligible(candidate)) {
      eligible.push_back(candidate);
    }
  }
  std::sort(eligible.begin(), eligible.end(), bevel_vram_reclaim_compare);

  vector<BevelVramReclaimDecision> plan;
  size_t remaining = budget.allowance;
  for (const BevelVramReclaimCandidate &candidate : eligible) {
    if (candidate.device_size > remaining) {
      continue;
    }
    remaining -= candidate.device_size;
    BevelVramReclaimDecision decision;
    decision.id = candidate.id;
    decision.type = candidate.type;
    decision.device_size = candidate.device_size;
    decision.needs_host_copy_out = candidate.host_equals_shared;
    plan.push_back(decision);
  }
  return plan;
}

/* The per-move live check: `alloc` fits the remaining allowance and leaves `free_floor` of the
 * free memory queried right now. Overflow-safe. */
inline bool bevel_vram_reclaim_fits_live(const size_t free_now,
                                         const size_t free_floor,
                                         const size_t alloc,
                                         const size_t remaining_allowance)
{
  if (alloc == 0 || alloc > remaining_allowance) {
    return false;
  }
  return alloc <= bevel_vram_sat_sub(free_now, free_floor);
}

/* Device layout of a promoted allocation, as `CUDADevice::image_alloc` / `global_alloc` make it:
 * - 2D images: pitch-aligned rows (`pitched`), size `align_up(src_pitch, pitch_alignment) * h`;
 * - 1D images and NanoVDB grids: linear, `memory_size`;
 * - every image except NanoVDB is read through a texture object; NanoVDB through its pointer;
 * - globals: linear, read through the kernel global pointer. */
struct BevelVramReclaimLayout {
  size_t alloc_size = 0;
  bool pitched = false;
  bool tex_object = false;
};

inline BevelVramReclaimLayout bevel_vram_reclaim_layout(const MemoryType type,
                                                        const bool is_nanovdb,
                                                        const size_t data_height,
                                                        const size_t memory_size,
                                                        const size_t src_pitch,
                                                        const size_t pitch_alignment)
{
  BevelVramReclaimLayout layout;
  layout.alloc_size = memory_size;
  if (type != MEM_IMAGE_TEXTURE) {
    return layout;
  }
  layout.tex_object = !is_nanovdb;
  if (data_height > 0) { /* As stock: by height only (NanoVDB grids are 1D). */
    const size_t align = pitch_alignment ? pitch_alignment : 1;
    layout.pitched = true;
    layout.alloc_size = ((src_pitch + align - 1) / align) * align * data_height;
  }
  return layout;
}

/* Per-session ping-pong guard: ARMED -> PROMOTED (a reclaim moved bytes back) ->
 * DISABLED (host-mapped memory grew again after it: a spill right after a promotion). DISABLED is
 * sticky for the session: one recovery per session, then stock behaviour. */
enum BevelReclaimLatchState {
  BEVEL_RECLAIM_ARMED,
  BEVEL_RECLAIM_PROMOTED,
  BEVEL_RECLAIM_DISABLED,
};

struct BevelReclaimLatch {
  BevelReclaimLatchState state = BEVEL_RECLAIM_ARMED;
  /* Host-mapped bytes right after the last promotion: growth above it is a spill. */
  size_t map_host_after_promotion = 0;

  bool allows_reclaim() const
  {
    return state != BEVEL_RECLAIM_DISABLED;
  }
  /* A reclaim moved `promoted` bytes back; `map_host_now` is the host-mapped memory after it. */
  void on_promoted(const size_t promoted, const size_t map_host_now)
  {
    if (state == BEVEL_RECLAIM_DISABLED || promoted == 0) {
      return;
    }
    state = BEVEL_RECLAIM_PROMOTED;
    map_host_after_promotion = map_host_now;
  }
  /* The host-mapped memory now (frame end, next scene update). True exactly once: when this
   * observation disabled the reclaim, so the caller logs it once. */
  bool observe(const size_t map_host_now)
  {
    if (state == BEVEL_RECLAIM_PROMOTED && map_host_now > map_host_after_promotion) {
      state = BEVEL_RECLAIM_DISABLED;
      return true;
    }
    return false;
  }
};

CCL_NAMESPACE_END
/* BEVEL: BV-B9-1 end */
