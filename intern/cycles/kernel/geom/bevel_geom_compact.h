/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: Phase 5B (BV-GEOM-COMPACT, feature bit 42) -- Octahedral Tangents+Sign & UNORM16 Corner
 * UVs packed into 32-bit `packed_normal::value` entries in `attributes_normal`.
 *
 * Device-packing-only architecture:
 * - Host `Mesh::attributes` stays untouched in full precision (`float2`, `packed_float3`, `float`).
 * - Packing happens exclusively at device-upload time in `AttributeTableBuilder` when
 *   `KERNEL_FEATURE_BEVEL_GEOM_COMPACT` is active.
 * - Kernel decode paths live strictly under `#ifdef __BEVEL_GEOM_COMPACT__` (GPU Bevel variant
 *   only), leaving Stock GPU cubins/PTXs and CPU objects 100% identical.
 *
 * Bit layouts (uint32_t stored in `packed_normal::value`):
 * - Octahedral Tangent + Sign (`ATTR_ELEMENT_CORNER_OCT_TANGENT`):
 *     bits  0..14 : 15-bit symmetric octahedral X in `0..32766` (exact -1.0, 0.0, +1.0)
 *     bits 15..29 : 15-bit symmetric octahedral Y in `0..32766` (exact -1.0, 0.0, +1.0)
 *     bit  30     : tangent sign (`0 => +1.0f`, `1 => -1.0f`, exact lossless)
 *     bit  31     : `is_zero` flag (`1` when `dot(T, T) < 1e-12f`, decodes to `(0, 0, 0)`)
 * - UNORM16 Corner UV (`ATTR_ELEMENT_CORNER_UNORM16`):
 *     bits  0..15 : `uint16_t` UNORM16 U in `[0, 1]` (exact 0.0 and 1.0, max error <= 1/131070)
 *     bits 16..31 : `uint16_t` UNORM16 V in `[0, 1]` (exact 0.0 and 1.0, max error <= 1/131070)
 */

#pragma once

#include "util/defines.h"
#include "util/math_base.h"
#include "util/math_float2.h"
#include "util/math_float3.h"
#include "util/types_base.h"

CCL_NAMESPACE_BEGIN

/* Symmetric 15-bit quantization (`0..32766`, midpoint `16383`) gives exact representation of
 * `-1.0f`, `0.0f`, and `+1.0f` (0.0 deg error on all 6 cardinal axes) and exact negation symmetry,
 * with worst-case angular error ~0.0074 deg (< 0.01 deg) across the entire unit sphere. */
#define BEVEL_GEOM_COMPACT_OCT_BITS 15u
#define BEVEL_GEOM_COMPACT_OCT_MASK 0x7FFFu
#define BEVEL_GEOM_COMPACT_OCT_MAX 32766u
#define BEVEL_GEOM_COMPACT_OCT_HALF 16383.0f
#define BEVEL_GEOM_COMPACT_OCT_INV_HALF (1.0f / 16383.0f)
#define BEVEL_GEOM_COMPACT_SIGN_BIT (1u << 30u)
#define BEVEL_GEOM_COMPACT_ZERO_BIT (1u << 31u)

/* Encode a unit (or degenerate zero) tangent vector and its +/-1 handedness sign into 32 bits. */
ccl_device_inline uint32_t bevel_geom_compact_encode_tangent(const float3 t, const float sign)
{
  const uint32_t sign_bit = (sign < 0.0f) ? BEVEL_GEOM_COMPACT_SIGN_BIT : 0u;
  const float len_sq = dot(t, t);
  if (len_sq < 1e-12f) {
    return BEVEL_GEOM_COMPACT_ZERO_BIT | sign_bit;
  }

  const float inv_l1 = 1.0f / (fabsf(t.x) + fabsf(t.y) + fabsf(t.z));
  float vx = t.x * inv_l1;
  float vy = t.y * inv_l1;
  if (t.z < 0.0f) {
    const float wrap_x = (1.0f - fabsf(vy)) * ((vx >= 0.0f) ? 1.0f : -1.0f);
    const float wrap_y = (1.0f - fabsf(vx)) * ((vy >= 0.0f) ? 1.0f : -1.0f);
    vx = wrap_x;
    vy = wrap_y;
  }

  const uint32_t qx = uint32_t(clamp(vx * BEVEL_GEOM_COMPACT_OCT_HALF +
                                         (BEVEL_GEOM_COMPACT_OCT_HALF + 0.5f),
                                     0.0f,
                                     float(BEVEL_GEOM_COMPACT_OCT_MAX)));
  const uint32_t qy = uint32_t(clamp(vy * BEVEL_GEOM_COMPACT_OCT_HALF +
                                         (BEVEL_GEOM_COMPACT_OCT_HALF + 0.5f),
                                     0.0f,
                                     float(BEVEL_GEOM_COMPACT_OCT_MAX)));
  return qx | (qy << BEVEL_GEOM_COMPACT_OCT_BITS) | sign_bit;
}

/* Decode an octahedral tangent vector from a 32-bit packed tangent+sign word. */
ccl_device_inline float3 bevel_geom_compact_decode_tangent(const uint32_t packed)
{
  if ((packed & BEVEL_GEOM_COMPACT_ZERO_BIT) != 0u) {
    return make_float3(0.0f, 0.0f, 0.0f);
  }

  float nx = (float(packed & BEVEL_GEOM_COMPACT_OCT_MASK) - BEVEL_GEOM_COMPACT_OCT_HALF) *
             BEVEL_GEOM_COMPACT_OCT_INV_HALF;
  float ny = (float((packed >> BEVEL_GEOM_COMPACT_OCT_BITS) & BEVEL_GEOM_COMPACT_OCT_MASK) -
              BEVEL_GEOM_COMPACT_OCT_HALF) *
             BEVEL_GEOM_COMPACT_OCT_INV_HALF;
  const float nz = 1.0f - fabsf(nx) - fabsf(ny);
  const float t = max(-nz, 0.0f);
  nx += (nx >= 0.0f) ? -t : t;
  ny += (ny >= 0.0f) ? -t : t;
  return normalize(make_float3(nx, ny, nz));
}

/* Decode exact +/-1.0f tangent sign from bit 30 of a 32-bit packed tangent+sign word. */
ccl_device_inline float bevel_geom_compact_decode_tangent_sign(const uint32_t packed)
{
  return ((packed & BEVEL_GEOM_COMPACT_SIGN_BIT) != 0u) ? -1.0f : 1.0f;
}

/* Encode a corner UV in [0, 1]^2 into two UNORM16 lanes packed in 32 bits. */
ccl_device_inline uint32_t bevel_geom_compact_encode_uv_unorm16(const float2 uv)
{
  const uint32_t qu = uint32_t(clamp(uv.x * 65535.0f + 0.5f, 0.0f, 65535.0f));
  const uint32_t qv = uint32_t(clamp(uv.y * 65535.0f + 0.5f, 0.0f, 65535.0f));
  return qu | (qv << 16u);
}

/* Decode a corner UV in [0, 1]^2 from a 32-bit packed UNORM16 word. */
ccl_device_inline float2 bevel_geom_compact_decode_uv_unorm16(const uint32_t packed)
{
  const float u = float(packed & 0xFFFFu) * (1.0f / 65535.0f);
  const float v = float(packed >> 16u) * (1.0f / 65535.0f);
  return make_float2(u, v);
}

#ifndef __KERNEL_GPU__

/* Host eligibility scanner for UNORM16 corner UVs.
 * Returns true iff `count > 0` and every corner UV is finite and lies strictly within `[0, 1]^2`.
 * Tiled UVs (`> 1.0`), negative UVs (`< 0.0`), UDIMs (`>= 1.0` tile offsets), and NaN/Inf are
 * rejected and stay in full-precision `attributes_float2`. */
inline bool bevel_geom_compact_uv_eligible(const float2 *uvs, const size_t count)
{
  if (uvs == nullptr || count == 0) {
    return false;
  }
  for (size_t i = 0; i < count; i++) {
    const float u = uvs[i].x;
    const float v = uvs[i].y;
    if (!(isfinite_safe(u) && isfinite_safe(v) && u >= 0.0f && u <= 1.0f && v >= 0.0f &&
          v <= 1.0f))
    {
      return false;
    }
  }
  return true;
}

/* Host eligibility scanner for paired corner tangent + sign attributes.
 * Returns true iff `count > 0` and every element is finite, each tangent is either degenerate zero
 * (`len_sq < 1e-12f`) or unit length (`|len_sq - 1| <= 1e-2f`), and each sign is +/-1
 * (`||s| - 1| <= 1e-3f`). */
inline bool bevel_geom_compact_tangent_pair_eligible(const packed_float3 *tangents,
                                                     const float *signs,
                                                     const size_t count)
{
  if (tangents == nullptr || signs == nullptr || count == 0) {
    return false;
  }
  for (size_t i = 0; i < count; i++) {
    const float tx = tangents[i].x;
    const float ty = tangents[i].y;
    const float tz = tangents[i].z;
    const float s = signs[i];
    if (!(isfinite_safe(tx) && isfinite_safe(ty) && isfinite_safe(tz) && isfinite_safe(s))) {
      return false;
    }
    const float len_sq = tx * tx + ty * ty + tz * tz;
    if (!(len_sq < 1e-12f || fabsf(len_sq - 1.0f) <= 1e-2f)) {
      return false;
    }
    if (!(fabsf(fabsf(s) - 1.0f) <= 1e-3f)) {
      return false;
    }
  }
  return true;
}

#endif /* !__KERNEL_GPU__ */

CCL_NAMESPACE_END
