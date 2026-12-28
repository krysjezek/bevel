/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: BV-B9-0 begin */
/* Shared device VRAM budget helpers.
 *
 * Pure, header-only helpers shared by the path pool, untiled sizing,
 * transient free, and host reclaim, so they all agree on what "free" means and on what
 * the next frame is about to re-allocate. No device state: callers fill a `BevelVramState`. */

/* BEVEL: BV-B10-5 */
#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdlib>
#include <cstring>

#include "device/device.h"
#include "integrator/bevel_path_pool.h" /* bevel_path_pool_reserve_bytes (inline). */

CCL_NAMESPACE_BEGIN

/* Device memory at a frame boundary, in bytes. */
struct BevelVramState {
  /* Driver-reported device memory. */
  size_t total = 0, free = 0;
  /* Render buffers the next frame allocates; 0 when they are still allocated. */
  size_t next_buffers_bytes = 0;
  /* Last path-state allocation (the Block 1 pool or the stock pool). */
  size_t pool_bytes = 0;
  /* Free-VRAM drop across the session's first `denoise_buffer`; 0 = not measured yet. */
  size_t denoiser_scratch = 0;
  /* `GPUDevice::map_host_used` now and at the start of the frame (growth = a spill). */
  size_t map_host_used = 0, map_host_used_frame_start = 0;
  /* Bytes the transient free (Part 1a) released that the next frame re-allocates before its budget
   * consumers measure, and that they do not count themselves: the wavefront / sort / display
   * scratch only (`BevelPipeFreedBytes::pending_realloc_bytes`). The render buffers are in the
   * consumers' own need terms and the path pool is what the pool sizing decides, so neither is in
   * it (subtracting them again counted them twice). */
  size_t pending_realloc = 0;
  /* BEVEL: BV-B9-1 begin */
  /* Of `pool_bytes` / `denoiser_scratch`, what is still allocated now (at a frame end): the next
   * frame keeps it, so it counts as available against the frame reserve. 0 when not resident or
   * not known. */
  size_t resident_pool_bytes = 0;
  size_t resident_denoiser_scratch = 0;
  /* Device memory the coming frame allocates for a while and frees again (the full-frame denoise
   * of a tiled render, `bevel_vram_reclaim_frame_transient`). Held by the host reclaim budget only
   * (`bevel_vram_reclaim_budget`); the hygiene pressure reserve does not use it. */
  size_t frame_transient_bytes = 0;
  /* The per-process free figure (`cuMemGetInfo`, which under WDDM does not see other processes);
   * 0 = unknown. With `free` (device-wide) it gives the other processes' use. */
  size_t process_free = 0;
  /* BEVEL: BV-B9-1 end */
  /* BEVEL: BV-B5-1 begin */
  /* Path states of the stock-size pool the Block 1 pool shrinks to (its floor), at the current
   * kernel features; also known before the first pool allocation. 0 = unknown. */
  size_t pool_stock_bytes = 0;
  /* BEVEL: BV-B5-1 end */
  /* BEVEL: BV-B10-5 begin */
  /* Fast Cut-Out Shadows resident device memory (grid states and lookup tables): kept across
   * frames, never transient, never freed by the frame-end free. Already outside `free`, so the
   * next frame keeps it (credited by `bevel_cutout_byte_cap`). */
  size_t bevel_cutout_bytes = 0;
  /* BEVEL: BV-B10-5 end */
};

/* Stand-in for an unmeasured denoiser scratch: the OIDN retry cap. */
inline constexpr size_t BEVEL_DENOISER_SCRATCH_FALLBACK = size_t(768) << 20;

/* BEVEL: BV-B5-1 begin */
/* Of the denoiser scratch the frame reserve holds (`denoiser_scratch`, the fallback while
 * unmeasured), what is allocated already and so outside `free`:
 * - the measured scratch while the denoiser is alive (it stays allocated between frames);
 * - the fallback when the denoiser has denoised but the scratch was not measured (the probe only
 *   runs with VRAM hygiene on): its memory is just as resident, and crediting 0 against a reserve
 *   that holds the fallback would double-count the same bytes;
 * - 0 before the first denoise or without a denoiser (it still has to allocate). */
inline size_t bevel_pipe_resident_denoiser_scratch(const bool denoiser_alive,
                                                   const bool has_denoised,
                                                   const size_t measured_scratch)
{
  if (!denoiser_alive) {
    return 0;
  }
  if (measured_scratch) {
    return measured_scratch;
  }
  return has_denoised ? BEVEL_DENOISER_SCRATCH_FALLBACK : 0;
}
/* BEVEL: BV-B5-1 end */

/* Gate tool: `BEVEL_PIPE_HYGIENE_ALWAYS=1` (any value but empty or "0") makes
 * `bevel_pipe_under_pressure` true, to measure what the pressure trigger saves. Read on every
 * call (once per frame at most), so a test or tool can set and unset it. */
inline bool bevel_pipe_hygiene_always()
{
  const char *value = getenv("BEVEL_PIPE_HYGIENE_ALWAYS");
  return value != nullptr && value[0] != '\0' && strcmp(value, "0") != 0;
}

inline size_t bevel_vram_sat_add(const size_t a, const size_t b)
{
  return (a > size_t(-1) - b) ? size_t(-1) : a + b;
}

inline size_t bevel_vram_sat_sub(const size_t a, const size_t b)
{
  return (a > b) ? a - b : 0;
}

/* Devices whose memory is separate VRAM with a driver free-memory query: CUDA and OptiX, or a
 * multi-device whose non-CPU sub-devices are all CUDA/OptiX (at least one). False for Metal
 * (unified memory), CPU, HIP, oneAPI and everything else. Parts 1 and 2 act only when true. */
inline bool bevel_pipe_is_discrete_vram(const DeviceInfo &info)
{
  if (info.type == DEVICE_CUDA || info.type == DEVICE_OPTIX) {
    return true;
  }
  if (info.type != DEVICE_MULTI) {
    return false;
  }
  bool has_gpu = false;
  for (const DeviceInfo &sub_info : info.multi_devices) {
    if (sub_info.type == DEVICE_CPU) {
      continue;
    }
    if (!bevel_pipe_is_discrete_vram(sub_info)) {
      return false;
    }
    has_gpu = true;
  }
  return has_gpu;
}

/* VRAM the next frame needs free: its render buffers + the path states + the denoiser scratch
 * (the fallback while unmeasured) + the base reserve for the card.
 * There is no separate term for `pending_realloc` (the 12-48 MiB of wavefront scratch a transient
 * free leaves to re-allocate); the base reserve covers it. Add it if the base reserve is ever
 * tuned down. */
inline size_t bevel_pipe_frame_reserve(const BevelVramState &s)
{
  const size_t scratch = s.denoiser_scratch ? s.denoiser_scratch : BEVEL_DENOISER_SCRATCH_FALLBACK;
  size_t reserve = bevel_vram_sat_add(s.next_buffers_bytes, s.pool_bytes);
  reserve = bevel_vram_sat_add(reserve, scratch);
  return bevel_vram_sat_add(reserve, bevel_path_pool_reserve_bytes(s.total));
}

/* BEVEL: BV-B9-1 begin */
/* VRAM available to the next frame against the frame reserve: free plus the resident pool and
 * denoiser scratch, which the reserve counts but the next frame keeps (saturating). */
inline size_t bevel_pipe_available(const BevelVramState &s)
{
  return bevel_vram_sat_add(
      s.free, bevel_vram_sat_add(s.resident_pool_bytes, s.resident_denoiser_scratch));
}
/* BEVEL: BV-B9-1 end */

/* BEVEL: BV-B10-5 begin */
/* Resident cap of Fast Cut-Out Shadows: on a device without discrete VRAM (CPU, Metal) the fixed
 * maximum; on a discrete GPU a sixteenth of what the next frame leaves: available plus the cut-out
 * bytes already resident, minus the frame reserve and, when the coming frame may render untiled,
 * its untiled need. Charging the cap therefore never takes an untiled frame's room. */
inline constexpr size_t BEVEL_CUTOUT_CAP_MAX_BYTES = size_t(256) << 20;
inline size_t bevel_cutout_byte_cap(const BevelVramState &s,
                                    const bool discrete_vram,
                                    const size_t untiled_need = 0)
{
  if (!discrete_vram) {
    return BEVEL_CUTOUT_CAP_MAX_BYTES;
  }
  const size_t room = bevel_vram_sat_sub(
      bevel_vram_sat_add(bevel_pipe_available(s), s.bevel_cutout_bytes),
      bevel_vram_sat_add(bevel_pipe_frame_reserve(s), untiled_need));
  return std::min(BEVEL_CUTOUT_CAP_MAX_BYTES, room / 16);
}

/* After the scene update (the scene now resident, so `free` is the real figure), cut-out memory
 * must yield when it exceeds the cap measured then; the scene updates once more with that cap. */
inline bool bevel_cutout_must_yield(const size_t resident_cutout_bytes, const size_t cap_after)
{
  return resident_cutout_bytes > cap_after;
}
/* BEVEL: BV-B10-5 end */

/* Under pressure: less available than the frame reserve, or the device spilled to host memory
 * during the frame. Always true while `BEVEL_PIPE_HYGIENE_ALWAYS` is set. */
inline bool bevel_pipe_under_pressure(const BevelVramState &s)
{
  if (bevel_pipe_hygiene_always()) {
    return true;
  }
  /* Resident pool and scratch count as available against the frame reserve. */
  return bevel_pipe_available(s) < bevel_pipe_frame_reserve(s) ||
         s.map_host_used > s.map_host_used_frame_start;
}

/* Free VRAM minus what the next frame re-allocates after a transient free (never negative). */
inline size_t bevel_pipe_free_effective(const BevelVramState &s)
{
  return bevel_vram_sat_sub(s.free, s.pending_realloc);
}

/* VRAM host reclaim may move back to the device: available minus the frame reserve (never
 * negative), the same accounting as `bevel_pipe_under_pressure`. */
inline size_t bevel_pipe_reclaim_allowance(const BevelVramState &s)
{
  /* Resident pool and scratch count as available against the frame reserve. */
  return bevel_vram_sat_sub(bevel_pipe_available(s), bevel_pipe_frame_reserve(s));
}

/* BEVEL: BV-B9-1 begin */
/* Free-memory input for the budget consumers (path pool sizing and untiled fit).
 * With VRAM hygiene active, free minus what the frame-end transient free
 * left for the next frame to re-allocate before them (`bevel_pipe_free_effective`); otherwise
 * exactly the raw figure, as before Block 9. */
inline size_t bevel_pipe_budget_free_bytes(const bool hygiene_active, const BevelVramState &s)
{
  return hygiene_active ? bevel_pipe_free_effective(s) : s.free;
}

/* Device memory other processes hold, as far as visible: the per-process free figure minus the
 * device-wide one (Windows WDDM with NVML). 0 when the per-process figure is unknown or when both
 * views agree (Linux, TCC). */
inline size_t bevel_pipe_external_bytes(const BevelVramState &s)
{
  return s.process_free ? bevel_vram_sat_sub(s.process_free, s.free) : 0;
}

/* Whether the denoiser's scratch lands on the GPU that decides the budget (the tightest work's
 * device): not for a CPU denoiser; yes for the same Device object or another Device object on the
 * same physical GPU (`bevel_path_pool_same_gpu`, as pool sizing compares them).
 * A separate `denoise_device_` on the same GPU must keep the scratch reserve. Also applies to
 * untiled accounting (with hygiene off). */
inline bool bevel_pipe_scratch_on_tightest_gpu(const bool denoiser_on_cpu,
                                               const bool same_device_object,
                                               const bool same_physical_gpu)
{
  if (denoiser_on_cpu) {
    return false;
  }
  return same_device_object || same_physical_gpu;
}

/* The resident denoiser scratch to credit on the device that decides the budget (the tightest).
 * When the denoiser lives on another device (multi-GPU, or a separate denoise device) its scratch
 * is neither needed nor present here: credit exactly what the frame reserve holds for it (the
 * measured scratch, else the fallback), so reserve and credit cancel. */
inline size_t bevel_pipe_resident_scratch_for_device(const bool denoiser_on_device,
                                                     const size_t resident_scratch,
                                                     const size_t measured_scratch)
{
  if (denoiser_on_device) {
    return resident_scratch;
  }
  return measured_scratch ? measured_scratch : BEVEL_DENOISER_SCRATCH_FALLBACK;
}
/* BEVEL: BV-B9-1 end */

/* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming begin */
/* Pressure-triggered mip/tile streaming policy for packed/builtin images. */
enum BevelPackedStreamPolicy {
  BEVEL_PACKED_STREAM_OFF = 0,
  BEVEL_PACKED_STREAM_AUTO = 1,
  BEVEL_PACKED_STREAM_ALWAYS = 2,
};

struct BevelPackedStreamCandidate {
  size_t index = 0;
  int width = 0;
  int height = 0;
  size_t full_bytes = 0;
  bool is_cutout = false;
};

struct BevelPackedStreamPlan {
  bool triggered = false;
  size_t planned_full_bytes = 0;
  size_t headroom_bytes = 0;
  size_t promoted_full_bytes = 0;
  vector<size_t> promote_indices;
};

/* Parse optional `BEVEL_PACKED_STREAM=off|auto|always` env override. Returns true if a valid
 * override was present and written to `r_policy`. */
inline bool bevel_packed_stream_env_policy(BevelPackedStreamPolicy &r_policy)
{
  const char *val = getenv("BEVEL_PACKED_STREAM");
  if (val == nullptr || val[0] == '\0') {
    return false;
  }
  auto eq_ci = [](const char *a, const char *b) {
    while (*a && *b) {
      const unsigned char ca = static_cast<unsigned char>(*a++);
      const unsigned char cb = static_cast<unsigned char>(*b++);
      if (std::tolower(ca) != std::tolower(cb)) {
        return false;
      }
    }
    return *a == '\0' && *b == '\0';
  };
  if (eq_ci(val, "off") || eq_ci(val, "0") || eq_ci(val, "false")) {
    r_policy = BEVEL_PACKED_STREAM_OFF;
    return true;
  }
  if (eq_ci(val, "auto") || eq_ci(val, "1") || eq_ci(val, "true")) {
    r_policy = BEVEL_PACKED_STREAM_AUTO;
    return true;
  }
  if (eq_ci(val, "always") || eq_ci(val, "2")) {
    r_policy = BEVEL_PACKED_STREAM_ALWAYS;
    return true;
  }
  return false;
}

/* Parse optional `BEVEL_PACKED_STREAM_HEADROOM_MB=<N>` env override for deterministic low-headroom
 * GPU testing. Returns true when a valid non-negative integer MiB override is set. */
inline bool bevel_packed_stream_env_headroom_bytes(size_t &r_headroom_bytes)
{
  const char *val = getenv("BEVEL_PACKED_STREAM_HEADROOM_MB");
  if (val == nullptr || val[0] == '\0') {
    return false;
  }
  char *endptr = nullptr;
  const long long mb = std::strtoll(val, &endptr, 10);
  if (endptr == val || *endptr != '\0' || mb < 0) {
    return false;
  }
  const size_t u_mb = static_cast<size_t>(mb);
  const size_t max_mb = size_t(-1) >> 20;
  r_headroom_bytes = (u_mb > max_mb) ? size_t(-1) : (u_mb << 20);
  return true;
}

/* Pure planner deciding which pending packed/builtin images to promote to on-demand tiled mip
 * streaming. Small textures (`max(width, height) < min_dim`) and cutout masks (`is_cutout`) stay
 * full-res with zero tile indirection cost.
 * BEVEL Phase 5B #2B: default AUTO trigger threshold is 0.85 so scenes comfortably fitting in
 * VRAM (e.g. ~56% VRAM with > 6 GiB free) keep full-resolution textures with zero tile overhead. */
inline BevelPackedStreamPlan bevel_plan_packed_mip_streaming(
    BevelPackedStreamPolicy policy,
    const BevelVramState &vram,
    const size_t resident_image_bytes,
    const vector<BevelPackedStreamCandidate> &candidates,
    const int min_dim = 512,
    const double trigger_ratio = 0.85,
    const double target_ratio = 0.30)
{
  BevelPackedStreamPlan plan;
  bevel_packed_stream_env_policy(policy);
  if (policy == BEVEL_PACKED_STREAM_OFF) {
    return plan;
  }

  size_t headroom = bevel_vram_sat_sub(bevel_pipe_available(vram), bevel_pipe_frame_reserve(vram));
  size_t env_headroom = 0;
  if (bevel_packed_stream_env_headroom_bytes(env_headroom)) {
    headroom = env_headroom;
  }
  plan.headroom_bytes = headroom;

  size_t total_planned = resident_image_bytes;
  for (const BevelPackedStreamCandidate &c : candidates) {
    total_planned = bevel_vram_sat_add(total_planned, c.full_bytes);
  }
  plan.planned_full_bytes = total_planned;

  vector<const BevelPackedStreamCandidate *> eligible;
  eligible.reserve(candidates.size());
  for (const BevelPackedStreamCandidate &c : candidates) {
    if (c.is_cutout) {
      continue;
    }
    if (std::max(c.width, c.height) < min_dim) {
      continue;
    }
    eligible.push_back(&c);
  }

  if (eligible.empty()) {
    return plan;
  }

  std::sort(eligible.begin(),
            eligible.end(),
            [](const BevelPackedStreamCandidate *a, const BevelPackedStreamCandidate *b) {
              if (a->full_bytes != b->full_bytes) {
                return a->full_bytes > b->full_bytes;
              }
              return a->index < b->index;
            });

  if (policy == BEVEL_PACKED_STREAM_ALWAYS) {
    plan.triggered = true;
    plan.promote_indices.reserve(eligible.size());
    for (const BevelPackedStreamCandidate *c : eligible) {
      plan.promote_indices.push_back(c->index);
      plan.promoted_full_bytes = bevel_vram_sat_add(plan.promoted_full_bytes, c->full_bytes);
    }
    return plan;
  }

  /* BEVEL_PACKED_STREAM_AUTO */
  const double clamped_trigger = std::max(0.0, trigger_ratio);
  const double clamped_target = std::max(0.0, target_ratio);
  const size_t trigger_bytes = size_t(double(headroom) * clamped_trigger);
  const size_t target_bytes = size_t(double(headroom) * clamped_target);

  const bool over_budget = total_planned > trigger_bytes;
  const bool spilled = vram.map_host_used > 0;
  if (!over_budget && !spilled) {
    return plan;
  }

  plan.triggered = true;
  const size_t effective_target = spilled ? 0 : target_bytes;
  size_t remaining_full_bytes = total_planned;
  for (const BevelPackedStreamCandidate *c : eligible) {
    if (remaining_full_bytes <= effective_target) {
      break;
    }
    plan.promote_indices.push_back(c->index);
    plan.promoted_full_bytes = bevel_vram_sat_add(plan.promoted_full_bytes, c->full_bytes);
    remaining_full_bytes = bevel_vram_sat_sub(remaining_full_bytes, c->full_bytes);
  }
  return plan;
}
/* BEVEL: Phase 3C Packed-Image Mip/Tile Streaming end */

CCL_NAMESPACE_END
/* BEVEL: BV-B9-0 end */
