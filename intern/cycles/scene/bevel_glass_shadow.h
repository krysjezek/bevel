/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-GLASS-SHADOW -- Architectural Glass Shadow Shortcut: host-side shadow-ray partial
 * evaluator for `ShaderGraph`.
 *
 * Pure compiler constant-folding / partial evaluation of a `ShaderGraph` under shadow-ray
 * conditions (`IsShadowRay = 1`, all other Light Path ray-type flags = 0). Exact sibling of
 * Cycles' `Shader::estimate_emission()` (`SD_HAS_CONSTANT_EMISSION`), 100% bit-identical to
 * stock `shade_shadow` evaluation.
 *
 * Eligible shaders pack into the existing `bevel_cutout_shader` (`uint4` per shader) array using
 * high sentinels (`0xFFFFFFFAu..0xFFFFFFFEu`), requiring zero new device arrays. */

#pragma once

#include "util/map.h"
#include "util/types.h"

CCL_NAMESPACE_BEGIN

class Scene;
class Shader;
class ShaderManager;

enum BevelGlassShadowTier {
  /* Ineligible or non-constant along shadow ray -> stock `shade_shadow` path. */
  BEVEL_GLASS_SHADOW_TIER_NONE = 0,
  /* Tier 0: shadow ray hits pure opaque closure -> terminate shadow ray immediately. */
  BEVEL_GLASS_SHADOW_TIER_OPAQUE = 1,
  /* Tier 1: shadow ray is constant pure `TransparentBSDF(1, 1, 1)` -> skip hit, no tint. */
  BEVEL_GLASS_SHADOW_TIER_WHITE = 2,
  /* Tier 2: shadow ray is constant `TransparentBSDF(r, g, b)` -> multiply throughput by tint. */
  BEVEL_GLASS_SHADOW_TIER_TINT = 3,
  /* Tier 3a: frontfacing = opaque, backfacing = constant `TransparentBSDF(r, g, b)`. */
  BEVEL_GLASS_SHADOW_TIER_BACK_TRANS = 4,
  /* Tier 3b: frontfacing = constant `TransparentBSDF(r, g, b)`, backfacing = opaque. */
  BEVEL_GLASS_SHADOW_TIER_FRONT_TRANS = 5,
};

const char *bevel_glass_shadow_tier_text(BevelGlassShadowTier tier);

struct BevelGlassShadowResult {
  BevelGlassShadowTier tier = BEVEL_GLASS_SHADOW_TIER_NONE;
  /* Constant transparent tint for Tiers 1/2/3 (exact IEEE-754 float3). Zero for NONE/OPAQUE. */
  float3 tint = zero_float3();

  bool eligible() const
  {
    return tier != BEVEL_GLASS_SHADOW_TIER_NONE;
  }
};

/* Pack a `BevelGlassShadowResult` into a `uint4` entry for `bevel_cutout_shader`.
 * Returns `(BEVEL_CUTOUT_GRID_NONE, 0, 0, 0)` when `!result.eligible()`. */
uint4 bevel_glass_shadow_pack(const BevelGlassShadowResult &result);

/* Partial-evaluate `shader` under `IsShadowRay = 1` (and optionally `Geometry.Backfacing` in
 * `{0, 1}`). Conservative: rejects volume shaders, OSL shaders, shaders with `Transparent Shadows`
 * off, and any shadow-reachable node depending on spatial/ray-state inputs (textures, normals,
 * Fresnel, Transparent Depth, Ray Length, attributes, etc.).
 *
 * Pass `shader_manager` when available so `RGBToBW` / color-to-float conversions use the active
 * scene color space (`linear_rgb_to_gray`). */
BevelGlassShadowResult bevel_glass_shadow_analyze_shader(
    const Shader &shader, ShaderManager *shader_manager = nullptr);

/* Scene-level summary of a glass-shadow eligibility scan. */
struct BevelGlassShadowScan {
  /* Per-shader analysis results across `scene->shaders` (only for used shaders with
   * `has_surface_shadow_transparency()`). */
  map<const Shader *, BevelGlassShadowResult> shaders;
  /* Count of used shaders with `has_surface_shadow_transparency()` that qualified. */
  size_t eligible_shaders = 0;
  /* Scene-wide veto: any used shader reads `Light Path -> Transparent Depth`. */
  bool reads_transparent_depth = false;
};

/* Scan every used shader in `scene` for Architectural Glass Shadow Shortcut eligibility and the
 * scene-wide `Light Path -> Transparent Depth` veto. */
BevelGlassShadowScan bevel_glass_shadow_scan(const Scene *scene);

CCL_NAMESPACE_END
