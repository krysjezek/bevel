/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B9-0 begin */
/* Block 9 (PIPE) settings reader: the Phase 0 `bevel_get_pipe_settings` moved out of
 * `session.cpp`. */

#include "blender/bevel_pipe_settings.h"

#include "BKE_global.hh" /* BEVEL: BV-B9-2 */
#include "DNA_scene_types.h"
#include "RNA_access.hh"

CCL_NAMESPACE_BEGIN

namespace {

/* A missing property (add-on not registered, older add-on) reads as `default_value`. */
bool bevel_read_bool_prop(blender::PointerRNA &ptr, const char *name, const bool default_value)
{
  blender::PropertyRNA *prop = RNA_struct_find_property(&ptr, name);
  if (prop == nullptr) {
    return default_value;
  }
  return RNA_property_boolean_get(&ptr, prop);
}

/* `bevel_mode`: 0 = 'BEVEL' (default), 1 = 'STOCK'. Missing or out of range reads as 'BEVEL',
 * as `sync.cpp` does (`get_enum(cscene, "bevel_mode", 2, 0)`). */
bool bevel_read_bevel_mode(blender::PointerRNA &ptr)
{
  blender::PropertyRNA *prop = RNA_struct_find_property(&ptr, "bevel_mode");
  if (prop == nullptr) {
    return true;
  }
  const int value = RNA_property_enum_get(&ptr, prop);
  return value < 0 || value >= 2 || value == 0;
}

}  // namespace

BevelPipeSettings bevel_pipe_settings(blender::Scene *b_scene)
{
  if (b_scene == nullptr) {
    return BevelPipeSettings();
  }
  blender::PointerRNA scene_rna_ptr = RNA_id_pointer_create(&b_scene->id);
  blender::PointerRNA cscene = RNA_pointer_get(&scene_rna_ptr, "cycles");
  if (cscene.data == nullptr || cscene.type == nullptr) {
    return BevelPipeSettings();
  }

  const bool bevel_mode = bevel_read_bevel_mode(cscene);
  if (!bevel_mode) {
    /* Stock mode: the switches are not even read. */
    return BevelPipeSettings();
  }
  BevelPipeSettings raw;
  raw.vram_hygiene = bevel_read_bool_prop(cscene, "bevel_pipe_vram_hygiene", false);
  raw.auto_evict = bevel_read_bool_prop(cscene, "bevel_pipe_auto_evict", false);
  raw.image_dedupe = bevel_read_bool_prop(cscene, "bevel_pipe_image_dedupe", false);
  return bevel_pipe_settings_resolve(bevel_mode, raw);
}

/* BEVEL: BV-B9-2 begin */
bool bevel_blender_render_job_running()
{
  return blender::G.is_rendering;
}

int bevel_blender_debug_value()
{
  return blender::G.debug_value;
}
/* BEVEL: BV-B9-2 end */

CCL_NAMESPACE_END
/* BEVEL: BV-B9-0 end */
