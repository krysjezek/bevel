/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-1 -- Fast Cut-Out Shadows eligibility.
 *
 * Conservative: anything not recognised is ineligible. A shader qualifies only when its alpha
 * comes purely from a UV-mapped still image: the shadow any-hit filter may then replace the leaf
 * shader with a baked texture-space conservative block state (TRANSPARENT: alpha exactly 0,
 * OPAQUE: alpha exactly 1) without changing what the shadow ray would have computed. The analysis
 * runs on finalised graphs (`ShaderManager::device_update_pre` finalises them before
 * `Scene::update_kernel_features`). */

#pragma once

#include "scene/attribute.h"
#include "scene/image.h"

#include "util/map.h"
#include "util/param.h"
#include "util/string.h"
#include "util/types.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class ImageManager;
class Mesh;
class Object;
class Scene;
class Shader;

enum BevelCutoutShaderReject {
  BEVEL_CUTOUT_SHADER_OK = 0,
  BEVEL_CUTOUT_REJ_NO_CUTOUT,
  BEVEL_CUTOUT_REJ_ALPHA_NOT_IMAGE,
  BEVEL_CUTOUT_REJ_TINTED_TRANSPARENT,
  BEVEL_CUTOUT_REJ_UV_PATH,
  BEVEL_CUTOUT_REJ_PROJECTION,
  BEVEL_CUTOUT_REJ_IMAGE_KIND,
  BEVEL_CUTOUT_REJ_NO_TRANSPARENT_SHADOW,
  BEVEL_CUTOUT_REJ_EXTRA_TRANSPARENCY,
  BEVEL_CUTOUT_REJ_EMISSION,
  BEVEL_CUTOUT_REJ_VOLUME,
  BEVEL_CUTOUT_REJ_DISPLACEMENT,
  BEVEL_CUTOUT_REJ_AOV,
  BEVEL_CUTOUT_REJ_LIGHT_PATH,
  BEVEL_CUTOUT_REJ_OSL,
  BEVEL_CUTOUT_SHADER_REJECT_NUM,
};
const char *bevel_cutout_shader_reject_text(BevelCutoutShaderReject r);

struct BevelCutoutShaderAlpha {
  BevelCutoutShaderReject reject = BEVEL_CUTOUT_REJ_NO_CUTOUT;
  /* `ImageHandle::kernel_id()` of the alpha image; -1 for an unpacked file whose handle the SVM
   * compiler creates after `update_kernel_features` (resolved during device update). */
  int image_texture_id = -1;
  /* Image handle (empty until SVM compilation adds it for an unpacked file). Held only during a
   * scene update and cleared after policy evaluation. */
  ImageHandle handle;
  int interpolation = 0; /* InterpolationType of the image node */
  int extension = 0;     /* ExtensionType of the image node */
  ustring uv_map;           /* empty = default render UV (`ATTR_STD_UV`) */
  bool invert = false;      /* Transparent BSDF in the Mix Shader's second slot */
  bool use_color_luma = false; /* Alpha comes from ImageTexture.Color luminance (RGB -> Float) */
  /* Scene-wide flag (set for every used shader, eligible or not). */
  bool reads_transparent_depth = false;
};

/* Shader eligibility rules on a finalised graph. `images` (optional) rejects images that the
 * texture cache may serve as tiles and mips. */
BevelCutoutShaderAlpha bevel_cutout_shader_alpha(const Shader &shader,
                                                 const ImageManager *images = nullptr);

enum BevelCutoutObjectReject {
  BEVEL_CUTOUT_OBJ_OK = 0,
  BEVEL_CUTOUT_OBJ_NOT_MESH,
  BEVEL_CUTOUT_OBJ_SUBDIV,
  BEVEL_CUTOUT_OBJ_DEFORM_MOTION,
};
const char *bevel_cutout_object_reject_text(BevelCutoutObjectReject r);

/* Object eligibility rules: static non-subdivided triangle mesh without deformation motion blur. */
BevelCutoutObjectReject bevel_cutout_object_reject(const Object &object);

/* Resolve a UV attribute on `mesh` (`uv_map.empty()` -> `ATTR_STD_UV`). Returns nullptr unless
 * the attribute exists, is `TypeFloat2`, and uses a supported element (`CORNER`, `VERTEX`, or
 * `FACE`). */
const Attribute *bevel_cutout_find_uv_attribute(const Mesh &mesh, const ustring &uv_map);

/* Eligible object entry whose mesh has at least one eligible cutout shader and resolves its UV
 * attribute cleanly. */
struct BevelCutoutObjectEntry {
  const Object *object = nullptr;
  const Mesh *mesh = nullptr;
  ustring uv_map; /* empty = default render UV (`ATTR_STD_UV`) */
  AttributeElement uv_element = ATTR_ELEMENT_NONE;
  size_t eligible_triangles = 0;
};

/* Scene-level summary of an eligibility scan. */
struct BevelCutoutScan {
  /* Per shader result across `scene->shaders`, for diagnostics and tests. */
  map<const Shader *, BevelCutoutShaderAlpha> shaders;
  /* Count of used shaders with `reject == BEVEL_CUTOUT_SHADER_OK`. */
  size_t eligible_shaders = 0;
  /* Eligible objects that have at least one eligible cutout shader and resolve their UV attribute. */
  vector<BevelCutoutObjectEntry> objects;
  /* Total triangles on eligible objects with an eligible cutout shader matching their UV map. */
  size_t eligible_triangles = 0;
  /* Scene-level veto: any used shader reads Light Path Transparent Depth. */
  bool reads_transparent_depth = false;
};

/* Scan every shader and mesh object in `scene`. */
BevelCutoutScan bevel_cutout_scan(const Scene *scene);

CCL_NAMESPACE_END
