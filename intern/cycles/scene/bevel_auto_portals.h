/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: BV-AUTO-PORTALS -- 100% host-only automatic unbiased sky portals on flat architectural
 * glass windows. Extracts oriented rectangular portals from eligible architectural glass meshes
 * and packs them into Cycles' existing `KernelLight` portal slots (zero kernel edits). */

#include "kernel/types.h"

#include "util/types.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class DeviceScene;
class Scene;

/* Maximum number of auto-placed portals packed into `dscene->lights` (sorted by area descending). */
static constexpr int kMaxBevelAutoPortals = 16;

/* Oriented rectangular sky portal extracted from an architectural glass window pane.
 *
 * Normal orientation contract (matches `kernel/light/background.h`):
 * - Cycles samples a portal for shading point `P` iff `dot(normal, P - center) > 1e-4f`.
 * - `(axis_u, axis_v, normal)` form a right-handed orthonormal frame (`cross(axis_u, axis_v) == normal`).
 * - When the camera (or opaque scene centroid) sits clearly on one side of the window plane
 *   (`|dot(ref - center, normal)| > 0.25f`) and does not conflict with the interior geometry side,
 *   a single inward-facing portal is emitted.
 * - When the camera lies near the window plane (`|dot| <= 0.25f`), is absent, or sits on the
 *   opposite side of the window from the opaque scene centroid (e.g., exterior camera looking into
 *   a room or interior glass partition), a paired opposite-facing portal is emitted subject to the
 *   `kMaxBevelAutoPortals` cap (all primary portals are prioritized before secondary pairs). */
struct BevelAutoPortalRect {
  float3 center = zero_float3();
  float3 normal = zero_float3();
  float3 axis_u = zero_float3();
  float len_u = 0.0f;
  float3 axis_v = zero_float3();
  float len_v = 0.0f;
  float area = 0.0f;
};

/* Fast check for `LightManager::test_enabled_lights()` so constant-sky worlds enable their
 * `BackgroundLight` when auto-portals will be placed and no manual user portals exist. */
bool bevel_auto_portals_has_candidates(const Scene *scene);

/* Extract up to `kMaxBevelAutoPortals` unbiased rectangular sky portals from eligible flat
 * architectural glass window objects. Returns true iff `out_portals` is non-empty.
 * `dscene` may be `nullptr` (e.g., unit tests or pre-device-update queries), in which case
 * architectural glass eligibility is evaluated directly from scene shaders and geometry.
 * `emit_log` controls whether extraction emits the summary `LOG_INFO` line (callers caching
 * results can pass `false` and log on consume). `out_num_glass_objects` optionally receives the
 * count of contributing architectural glass objects. */
bool bevel_auto_portals_extract(const Scene *scene,
                                const DeviceScene *dscene,
                                vector<BevelAutoPortalRect> &out_portals,
                                bool emit_log = true,
                                size_t *out_num_glass_objects = nullptr);

/* Pack a `BevelAutoPortalRect` into a Cycles `KernelLight` matching Cycles' exact portal contract
 * (`background_portal_data_fetch_and_check_side`, `background_portal_sample`,
 * `background_portal_pdf`). */
void bevel_auto_portals_fill_kernel_light(const BevelAutoPortalRect &rect, KernelLight &klight);

CCL_NAMESPACE_END
