/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B3-3 -- temporal denoising: activation rules and the process-wide stage. */

#include "blender/bevel_temporal_session.h"

#include "util/thread.h"

CCL_NAMESPACE_BEGIN

namespace {

thread_mutex g_mutex;
BevelTemporalStage g_stage = BEVEL_TEMPORAL_NONE;
string g_manifest;
bool g_farm = false;
/* BV-B3-7: the run marker a bake writes into the manifests. */
string g_run_id;
uint64_t g_generation = 0;
BevelTemporalStatus g_last;

/* Activation of the render last synchronized on this thread. Thread local so a viewport
 * synchronizing on another thread never changes what a final render sees, and the other way
 * around. */
thread_local bool t_bake_active = false;

}  // namespace

bool bevel_temporal_activation(const BevelTemporalInputs &in, string *reason)
{
  const char *why = nullptr;
  if (!in.bevel_mode) {
    why = "stock mode";
  }
  else if (!in.background) {
    why = "viewport render";
  }
  else if (in.preview) {
    why = "preview render";
  }
  else if (in.baking) {
    why = "baking";
  }
  else if (!in.animation) {
    why = "not an animation render";
  }
  else if (!in.denoise_use) {
    why = "denoising off";
  }
  else if (in.panorama) {
    why = "panoramic camera";
  }
  else if (in.shadow_catcher_pass) {
    why = "shadow catcher pass on";
  }
  else if (in.frame_step != 1) {
    why = "frame step is not 1";
  }
  else if (in.stage == BEVEL_TEMPORAL_NONE) {
    why = "no temporal stage";
  }

  if (reason) {
    *reason = why ? why : "";
  }
  return why == nullptr;
}

void bevel_temporal_set_stage(BevelTemporalStage stage,
                              const string &manifest,
                              const bool farm,
                              const string &run_id)
{
  const thread_scoped_lock lock(g_mutex);
  g_stage = stage;
  g_manifest = manifest;
  g_farm = farm;
  g_run_id = run_id;
  g_generation++;
}

string bevel_temporal_run_id()
{
  const thread_scoped_lock lock(g_mutex);
  return g_run_id;
}

bool bevel_temporal_farm()
{
  const thread_scoped_lock lock(g_mutex);
  return g_farm;
}

uint64_t bevel_temporal_stage_generation()
{
  const thread_scoped_lock lock(g_mutex);
  return g_generation;
}

BevelTemporalStage bevel_temporal_stage()
{
  const thread_scoped_lock lock(g_mutex);
  return g_stage;
}

const string &bevel_temporal_manifest_path()
{
  const thread_scoped_lock lock(g_mutex);
  return g_manifest;
}

const char *bevel_temporal_stage_name(BevelTemporalStage stage)
{
  switch (stage) {
    case BEVEL_TEMPORAL_BAKE:
      return "BAKE";
    case BEVEL_TEMPORAL_REPLAY:
      return "REPLAY";
    case BEVEL_TEMPORAL_NONE:
    default:
      return "NONE";
  }
}

bool bevel_temporal_stage_from_name(const string &name, BevelTemporalStage *stage)
{
  for (const BevelTemporalStage s :
       {BEVEL_TEMPORAL_NONE, BEVEL_TEMPORAL_BAKE, BEVEL_TEMPORAL_REPLAY})
  {
    if (name == bevel_temporal_stage_name(s)) {
      *stage = s;
      return true;
    }
  }
  return false;
}

bool bevel_temporal_sync_activation(const BevelTemporalInputs &in)
{
  string reason;
  const bool active = bevel_temporal_activation(in, &reason);
  t_bake_active = active && in.stage == BEVEL_TEMPORAL_BAKE;

  if (in.background && !in.preview) {
    const thread_scoped_lock lock(g_mutex);
    g_last.has_last_render = true;
    g_last.last_active = active;
    g_last.last_stage = in.stage;
    g_last.last_reason = reason;
  }
  return active;
}

bool bevel_temporal_bake_active()
{
  return t_bake_active;
}

BevelTemporalStatus bevel_temporal_status()
{
  const thread_scoped_lock lock(g_mutex);
  BevelTemporalStatus status = g_last;
  status.stage = g_stage;
  status.manifest = g_manifest;
  return status;
}

CCL_NAMESPACE_END
