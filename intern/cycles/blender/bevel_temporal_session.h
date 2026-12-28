/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-3 -- temporal denoising: activation rules and the process-wide stage.
 *
 * The stage (NONE / BAKE / REPLAY) is process state set by the Bevel temporal operator or CLI
 * through `_cycles.bevel_temporal_stage`; it is never saved in the `.blend`. A render takes part
 * in a temporal stage only when `bevel_temporal_activation` holds for it, so every other render
 * (stills, Ctrl+F12, viewport, previews, baking, Stock Cycles mode) stays stock.
 *
 * Kept free of Blender types so it can be unit tested; `blender/sync.cpp` gathers the inputs. */

#pragma once

#include "util/string.h"
#include "util/types.h"

CCL_NAMESPACE_BEGIN

enum BevelTemporalStage { BEVEL_TEMPORAL_NONE, BEVEL_TEMPORAL_BAKE, BEVEL_TEMPORAL_REPLAY };

struct BevelTemporalInputs {
  /* Bevel mode (false = Stock Cycles mode). */
  bool bevel_mode;
  /* Offline render session (false = viewport). */
  bool background;
  /* Material / world preview render. */
  bool preview;
  /* Bake to texture or vertex colors. */
  bool baking;
  /* Part of an animation render (Render Animation / `render(animation=True)` / `-a`). */
  bool animation;
  /* Denoising is enabled for this render (scene and view layer). */
  bool denoise_use;
  /* Motion blur is enabled for this view layer. */
  bool motion_blur;
  /* The render camera is panoramic. */
  bool panorama;
  /* The view layer's Shadow Catcher pass is on. Its replay output would be the noisy shadow
   * catcher computed against the blend, so temporal denoising refuses it (BV-B3-6). */
  bool shadow_catcher_pass;
  /* Scene frame step. */
  int frame_step;
  BevelTemporalStage stage;
};

/* True only for `bevel_mode && background && !preview && !baking && animation && denoise_use &&
 * !panorama && !shadow_catcher_pass && frame_step == 1 && stage != NONE`. When false and `reason`
 * is given, it receives a short reason naming the first failing input; when true it is cleared. */
bool bevel_temporal_activation(const BevelTemporalInputs &in, string *reason);

/* Process-wide stage. `manifest` is the cache manifest path the stage works on. `farm`: a replay
 * of a farm chunk, which needs every record of each frame's halo (no window may be cut short by a
 * missing record; BV-B3-10: in mode BOTH every frame within 2R). `run_id` (BV-B3-7, BAKE): the
 * operator's run, written into the manifests as the run marker. */
void bevel_temporal_set_stage(BevelTemporalStage stage,
                              const string &manifest,
                              bool farm = false,
                              const string &run_id = "");
/* BV-B3-7: the run id a bake writes as the manifests' run marker ("": none). */
string bevel_temporal_run_id();
BevelTemporalStage bevel_temporal_stage();
/* Valid until the next `bevel_temporal_set_stage`. */
const string &bevel_temporal_manifest_path();
bool bevel_temporal_farm();
/* Changes with every `bevel_temporal_set_stage`, so state kept for one stage (the replay's record
 * caches) is never reused by the next. */
uint64_t bevel_temporal_stage_generation();

/* "NONE" / "BAKE" / "REPLAY". */
const char *bevel_temporal_stage_name(BevelTemporalStage stage);
bool bevel_temporal_stage_from_name(const string &name, BevelTemporalStage *stage);

/* Evaluate the activation for the render being synchronized on this thread and remember it (with
 * the current stage) for `bevel_temporal_bake_active`. Offline, non-preview renders also update
 * the last-render status returned by `bevel_temporal_status`. Returns the activation. */
bool bevel_temporal_sync_activation(const BevelTemporalInputs &in);

/* The render last synchronized on this thread is an active temporal bake. */
bool bevel_temporal_bake_active();

struct BevelTemporalStatus {
  BevelTemporalStage stage = BEVEL_TEMPORAL_NONE;
  string manifest;
  /* A final render has been synchronized since the process started. */
  bool has_last_render = false;
  /* Activation of the last final render and its reason ("" when active). */
  bool last_active = false;
  BevelTemporalStage last_stage = BEVEL_TEMPORAL_NONE;
  string last_reason;
};

BevelTemporalStatus bevel_temporal_status();

CCL_NAMESPACE_END
