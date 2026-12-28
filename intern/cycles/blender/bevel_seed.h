/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: BV-B5-5 begin */
/* Per-frame noise seed by default in Bevel mode. Pure activation rule: Blender-free so the unit
 * test can compile it directly. */

#include "util/defines.h"

CCL_NAMESPACE_BEGIN

/* True when a render should seed its noise per frame as `use_animated_seed` does, without touching
 * the saved setting: Bevel mode, switch on, final render (not viewport, material preview or
 * baking). */
inline bool bevel_animated_seed_active(const bool bevel_mode,
                                       const bool switch_on,
                                       const bool viewport,
                                       const bool engine_preview,
                                       const bool baking)
{
  return bevel_mode && switch_on && !viewport && !engine_preview && !baking;
}

CCL_NAMESPACE_END
/* BEVEL: BV-B5-5 end */
