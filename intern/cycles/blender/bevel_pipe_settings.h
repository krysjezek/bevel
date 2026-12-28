/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: BV-B9-0 begin */
/* Block 9 (PIPE) switches, read once from `scene.cycles`. Every field is false unless
 * `bevel_mode == 'BEVEL'`, so Stock mode never reaches a PIPE hook. The resolution rule is
 * Blender-free (inline) so the unit test can use it without linking the Blender glue.
 * Every field is false unless Bevel mode is on and its switch is enabled. */

#include "util/defines.h"

namespace blender {
struct Scene;
}  // namespace blender

CCL_NAMESPACE_BEGIN

struct BevelPipeSettings {
  /* `scene.cycles.bevel_mode == 'BEVEL'`. */
  bool bevel_mode = false;
  /* Part 1, BV-B9-1: Persistent Data VRAM hygiene and host reclaim. */
  bool vram_hygiene = false;
  /* Part 2, BV-B9-2: F12 / rendered-viewport auto-evict. */
  bool auto_evict = false;
  /* Exact GPU image deduplication. */
  bool image_dedupe = false;
};

/* `raw` as stored on the scene, all-off unless `bevel_mode`. */
inline BevelPipeSettings bevel_pipe_settings_resolve(const bool bevel_mode,
                                                     const BevelPipeSettings &raw)
{
  BevelPipeSettings settings;
  if (!bevel_mode) {
    return settings;
  }
  settings = raw;
  settings.bevel_mode = true;
  return settings;
}

/* The PIPE switches of `b_scene` (all-off for a null scene or a scene without Cycles settings).
 * Read in `create_session`, `reset_session`, `synchronize` and `render` once the parts' hooks
 * exist. */
BevelPipeSettings bevel_pipe_settings(blender::Scene *b_scene);

/* BEVEL: BV-B9-2 begin */
/* Blender's render job is running (`G.is_rendering`: set for the whole F12 or Ctrl+F12 job, UI or
 * background, including the gaps between the frames of an animation). Auto-evict never parks
 * while it is. */
bool bevel_blender_render_job_running();
/* The debug value that exposes the auto-evict debug hooks (`--debug-value 9191`). */
#define BEVEL_ARBITER_DEBUG_VALUE 9191
/* Blender's debug value (`G.debug_value`). */
int bevel_blender_debug_value();
/* BEVEL: BV-B9-2 end */

CCL_NAMESPACE_END
/* BEVEL: BV-B9-0 end */
