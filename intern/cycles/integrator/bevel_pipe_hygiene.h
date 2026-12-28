/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: BV-B9-1 begin */
/* Persistent Data VRAM hygiene (Block 9 Part 1a): the frame-end transient free.
 *
 * Policy only, pure and header-only so the GTest runs it on the CPU. The mechanism is
 * `PathTrace::bevel_free_transient_device_memory()` and `Session::bevel_pipe_frame_end()`.
 *
 * The free never destroys a denoiser. The Phase 0 version reset `PathTrace::denoiser_` after
 * every Persistent Data render, so the next render re-created the OIDN/OptiX device, filters and
 * scratch (the ~4.5 % denoiser tax). Only the buffers below are freed, and only under VRAM
 * pressure; with headroom nothing is freed. */

#include <cstddef>
#include <vector>

#include "device/bevel_vram_budget.h"

CCL_NAMESPACE_BEGIN

/* What one allowlist entry releases. */
enum BevelPipeTransientKind {
  /* Every path-trace work's `RenderBuffers` (reset to empty parameters). */
  BEVEL_PIPE_TRANSIENT_RENDER_BUFFERS,
  /* `PathTraceWorkGPU::integrator_state_soa_`, with the feature keys reset so the next frame
   * re-sizes it (the Block 1 pool re-sizes against the free VRAM of that moment). */
  BEVEL_PIPE_TRANSIENT_PATH_STATES,
  /* Queue, sort, partition, path-split and work-tile scratch of `PathTraceWorkGPU`. */
  BEVEL_PIPE_TRANSIENT_WAVEFRONT_SCRATCH,
  /* `PathTraceWorkGPU::display_rgba_half_`. */
  BEVEL_PIPE_TRANSIENT_DISPLAY_SCRATCH,
  /* The buffers inside `big_tile_denoise_work_`; the object itself is kept. */
  BEVEL_PIPE_TRANSIENT_DENOISE_WORK_BUFFERS,
};

struct BevelPipeTransientEntry {
  const char *owner;  /* Class holding the member. */
  const char *member; /* Member name, as in the source. */
  BevelPipeTransientKind kind;
};

/* The allowlist: everything the frame-end free releases. Keep it in step with
 * `PathTrace::bevel_free_transient_device_memory()` and
 * `PathTraceWorkGPU::bevel_free_transient_device_memory()`. */
inline std::vector<BevelPipeTransientEntry> bevel_pipe_transient_allowlist()
{
  return {
      {"PathTraceWork", "buffers_", BEVEL_PIPE_TRANSIENT_RENDER_BUFFERS},
      {"PathTraceWorkGPU", "integrator_state_soa_", BEVEL_PIPE_TRANSIENT_PATH_STATES},
      {"PathTraceWorkGPU", "integrator_queue_counter_", BEVEL_PIPE_TRANSIENT_WAVEFRONT_SCRATCH},
      {"PathTraceWorkGPU",
       "integrator_shader_sort_counter_",
       BEVEL_PIPE_TRANSIENT_WAVEFRONT_SCRATCH},
      {"PathTraceWorkGPU",
       "integrator_shader_raytrace_sort_counter_",
       BEVEL_PIPE_TRANSIENT_WAVEFRONT_SCRATCH},
      {"PathTraceWorkGPU",
       "integrator_shader_sort_prefix_sum_",
       BEVEL_PIPE_TRANSIENT_WAVEFRONT_SCRATCH},
      {"PathTraceWorkGPU",
       "integrator_shader_sort_partition_key_offsets_",
       BEVEL_PIPE_TRANSIENT_WAVEFRONT_SCRATCH},
      {"PathTraceWorkGPU",
       "integrator_next_main_path_index_",
       BEVEL_PIPE_TRANSIENT_WAVEFRONT_SCRATCH},
      {"PathTraceWorkGPU",
       "integrator_next_shadow_path_index_",
       BEVEL_PIPE_TRANSIENT_WAVEFRONT_SCRATCH},
      {"PathTraceWorkGPU", "queued_paths_", BEVEL_PIPE_TRANSIENT_WAVEFRONT_SCRATCH},
      {"PathTraceWorkGPU", "num_queued_paths_", BEVEL_PIPE_TRANSIENT_WAVEFRONT_SCRATCH},
      {"PathTraceWorkGPU", "work_tiles_", BEVEL_PIPE_TRANSIENT_WAVEFRONT_SCRATCH},
      {"PathTraceWorkGPU", "display_rgba_half_", BEVEL_PIPE_TRANSIENT_DISPLAY_SCRATCH},
      {"PathTrace", "big_tile_denoise_work_->buffers_", BEVEL_PIPE_TRANSIENT_DENOISE_WORK_BUFFERS},
  };
}

/* Members the free must never touch, on purpose:
 * - the denoiser (its device handles, filters and scratch live for the whole session, as stock)
 * - `big_tile_denoise_work_` itself (only its buffers are freed)
 * - `cpu_device_` (the CPU fallback denoiser device)
 * - Block 3's host device and in-memory full frames
 * - any later block's cross-frame memory */
inline std::vector<const char *> bevel_pipe_transient_never_freed()
{
  return {
      "denoiser_",              /* PathTrace: the denoiser and everything inside it. */
      "big_tile_denoise_work_", /* PathTrace: the object (only its buffers are freed). */
      "cpu_device_",            /* PathTrace: the CPU fallback denoiser device. */
      "bevel_host_device_",     /* BlenderSession (Block 3): the replay host device. */
      "bevel_full_buffers_",    /* BlenderSession (Block 3): in-memory frames to write. */
      /* BEVEL: BV-B10-5: Fast Cut-Out Shadows (resident across frames, charged to the budget). */
      "bevel_cutout_shader",    /* DeviceScene: per-shader grid id, flags, UV slot, block shift. */
      "bevel_cutout_object",    /* DeviceScene: per-object UV attribute offset/element/slot. */
      "bevel_cutout_grid",      /* DeviceScene: per-grid dimensions and state word offset. */
      "bevel_cutout_states",    /* DeviceScene: packed 2-bit conservative block states. */
      /* BEVEL: BV-LT04: Per-light contribution multipliers (resident across frames). */
      "bevel_light_mults",      /* DeviceScene: Slot 0 neutral, Slot 1 World, Slots 2..N lights. */
  };
}

/* The frame-end hook runs only with the switch on, Persistent Data, and a discrete-VRAM device
 * (`bevel_pipe_is_discrete_vram`). Everything else is stock. */
inline bool bevel_pipe_hygiene_active(const bool switch_on,
                                      const bool persistent_data,
                                      const bool discrete_vram)
{
  return switch_on && persistent_data && discrete_vram;
}

/* What the frame-end hook does once active. */
struct BevelPipeFrameEndPlan {
  /* Flush delayed device frees (OptiX BVH buffers). Cheap; always done when active. */
  bool flush_delayed_frees = false;
  /* Free the transient allowlist: only under pressure (`bevel_pipe_under_pressure`). */
  bool free_transient = false;
};

inline BevelPipeFrameEndPlan bevel_pipe_frame_end_plan(const BevelVramState &state)
{
  BevelPipeFrameEndPlan plan;
  plan.flush_delayed_frees = true;
  plan.free_transient = bevel_pipe_under_pressure(state);
  return plan;
}

/* What one transient free released, by kind. */
struct BevelPipeFreedBytes {
  /* Render buffers of the works and of `big_tile_denoise_work_`. */
  size_t buffers = 0;
  /* Path states and the `queued_paths_` index (`bevel_path_pool_freeable_bytes`). */
  size_t pool = 0;
  /* Wavefront queue / sort / path-split / work-tile scratch and the display half buffer. */
  size_t scratch = 0;

  size_t total() const
  {
    return bevel_vram_sat_add(bevel_vram_sat_add(buffers, pool), scratch);
  }
  /* What the next frame's budget consumers must subtract from free memory (`pending_realloc`):
   * only the scratch. The buffers are counted by the consumers' own need terms (the pool's pending
   * buffer, the untiled full-frame need) and the pool is what the pool sizing decides. */
  size_t pending_realloc_bytes() const
  {
    return scratch;
  }
};

/* `pending_realloc` after the hook: the freed bytes are re-allocated by the next frame. */
inline size_t bevel_pipe_pending_realloc_after(const BevelPipeFrameEndPlan &plan,
                                               const size_t pending_realloc,
                                               const size_t freed_bytes)
{
  return plan.free_transient ? bevel_vram_sat_add(pending_realloc, freed_bytes) : pending_realloc;
}

/* The denoiser-scratch measurement (`PathTrace::BevelDenoiserScratchProbe`): measured once per
 * denoiser, and again after `set_denoiser_params` re-creates the denoiser (a type change). */
struct BevelDenoiserScratchState {
  bool measured = false;
  size_t bytes = 0; /* 0 = unknown: the reserve uses `BEVEL_DENOISER_SCRATCH_FALLBACK`. */

  /* A new denoiser: its scratch is unknown until its first denoise. */
  void on_denoiser_created()
  {
    measured = false;
    bytes = 0;
  }
  /* Whether the coming denoise is measured: armed (hygiene active, discrete VRAM), a GPU
   * denoiser, and not measured since the denoiser was created. */
  bool should_measure(const bool armed, const bool gpu_denoiser) const
  {
    return armed && gpu_denoiser && !measured;
  }
  /* The probe ran (with or without a usable reading). */
  void record(const size_t free_before, const size_t free_after)
  {
    measured = true;
    bytes = bevel_vram_sat_sub(free_before, free_after);
  }
};

CCL_NAMESPACE_END
/* BEVEL: BV-B9-1 end */
