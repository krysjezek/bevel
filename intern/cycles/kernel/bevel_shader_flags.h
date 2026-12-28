/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "util/defines.h"
#include "util/math_base.h"
#include "util/math_float3.h"
#include "util/types.h"

CCL_NAMESPACE_BEGIN

/* Shared Bevel shader metadata bitfield packed into `KernelShader::pad2`.
 *
 * Layout (32-bit unsigned value stored in `KernelShader::pad2`):
 * - Bits  0..15: `BevelShaderFlag` feature/classification bits.
 * - Bits 16..23: signed 8-bit `int8_t` dielectric priority (`[-128, 127]`, default `0`).
 * - Bits 24..31: reserved (zero).
 */
enum BevelShaderFlag : uint32_t {
  BEVEL_SHADER_FLAG_NONE = 0u,
  BEVEL_SHADER_FLAG_ARCH_GLASS = (1u << 0u),
  BEVEL_SHADER_FLAG_ROUGH_GLASS = (1u << 3u),
  BEVEL_SHADER_FLAG_ROUND_EDGES = (1u << 5u),
  /* BEVEL: BV-VOL-FAST begin */
  /* Constant homogeneous volume extinction stored in `KernelShader::pad3`:
   * - `SCALAR`: exact IEEE-754 FP32 scalar `sigma_t` (`__float_as_int(sigma_t)`).
   * - `RGB`: unsigned `RGB9E5` (9-bit R/G/B mantissas + 5-bit shared exponent, bias 15). */
  BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_SCALAR = (1u << 6u),
  BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_RGB = (1u << 7u),
  /* BEVEL: BV-VOL-FAST end */
};

/* BEVEL: BV-VOL-FAST begin */
#define BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_MASK \
  (BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_SCALAR | BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_RGB)
/* BEVEL: BV-VOL-FAST end */

ccl_device_inline uint32_t bevel_shader_pack_meta(const uint16_t flags, const int8_t priority = 0)
{
  const uint32_t prio_bits = static_cast<uint32_t>(static_cast<uint8_t>(priority));
  return static_cast<uint32_t>(flags) | (prio_bits << 16u);
}

ccl_device_inline uint16_t bevel_shader_get_flags(const uint32_t meta)
{
  return static_cast<uint16_t>(meta & 0xFFFFu);
}

ccl_device_inline uint16_t bevel_shader_unpack_flags(const uint32_t meta)
{
  return bevel_shader_get_flags(meta);
}

ccl_device_inline int8_t bevel_shader_unpack_priority(const uint32_t meta)
{
  const uint32_t raw = (meta >> 16u) & 0xFFu;
  return (raw >= 128u) ? static_cast<int8_t>(static_cast<int>(raw) - 256) :
                         static_cast<int8_t>(raw);
}

/* BEVEL: BV-VOL-FAST begin */
/* Unpack constant volume extinction `sigma_t` from `BevelShaderFlag` bits and `KernelShader::pad3`.
 * `RGB9E5` layout (GL_EXT_texture_shared_exponent, bias 15, 9-bit mantissas):
 * - bits  0.. 8: 9-bit unsigned R mantissa (`0..511`)
 * - bits  9..17: 9-bit unsigned G mantissa (`0..511`)
 * - bits 18..26: 9-bit unsigned B mantissa (`0..511`)
 * - bits 27..31: 5-bit unsigned shared exponent `E` (`0..31`), scale = `2^(E - 15 - 9) = 2^(E - 24)`.
 */
ccl_device_inline float3 bevel_vol_unpack_extinction(const uint16_t flags, const int packed)
{
  if ((flags & BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_SCALAR) != 0u) {
    const float s = __int_as_float(packed);
    return make_float3(s, s, s);
  }
  const uint32_t u = static_cast<uint32_t>(packed);
  const uint32_t exp_s = (u >> 27u) & 0x1Fu;
  /* `E - 24` in `[-24, +7]` maps to IEEE-754 biased exponent `(E - 24) + 127 = E + 103` in
   * `[103, 134]` (always a normal power of 2). */
  const float scale = __uint_as_float((exp_s + 103u) << 23u);
  const float r = float(u & 0x1FFu) * scale;
  const float g = float((u >> 9u) & 0x1FFu) * scale;
  const float b = float((u >> 18u) & 0x1FFu) * scale;
  return make_float3(r, g, b);
}

/* Pack non-negative finite constant volume extinction `sigma_t` into `KernelShader::pad3` and its
 * corresponding `BevelShaderFlag` bit (`SCALAR` or `RGB`).
 *
 * Returns `false` (leaving `*r_flag = BEVEL_SHADER_FLAG_NONE` and `*r_packed = 0`) if `sigma_t`
 * has negative/non-finite channels or if `RGB9E5` round-trip error exceeds
 * `0.002f * max(sigma_t[c], 1e-4f)` on any channel, guaranteeing safe exact SVM fallback. */
ccl_device_inline bool bevel_vol_pack_extinction(const float3 sigma_t,
                                                 ccl_private uint16_t *r_flag,
                                                 ccl_private int *r_packed)
{
  *r_flag = BEVEL_SHADER_FLAG_NONE;
  *r_packed = 0;

  if (!isfinite_safe(sigma_t.x) || !isfinite_safe(sigma_t.y) || !isfinite_safe(sigma_t.z) ||
      sigma_t.x < 0.0f || sigma_t.y < 0.0f || sigma_t.z < 0.0f)
  {
    return false;
  }

  /* Equal-channel (neutral/greyscale or zero) extinction: exact IEEE-754 FP32 bit-identity. */
  if (sigma_t.x == sigma_t.y && sigma_t.y == sigma_t.z) {
    const float s = (sigma_t.x == 0.0f) ? 0.0f : sigma_t.x;
    *r_flag = BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_SCALAR;
    *r_packed = __float_as_int(s);
    return true;
  }

  /* Distinct RGB channels: encode as unsigned RGB9E5 (max representable = 511 * 2^7 = 65408.0f). */
  const float max_c = fmaxf(sigma_t.x, fmaxf(sigma_t.y, sigma_t.z));
  if (max_c > 65408.0f) {
    return false;
  }

  const int flt_exp = int((__float_as_uint(max_c) >> 23u) & 0xFFu) - 127;
  int exp_s = max(0, min(31, flt_exp + 16));
  /* `inv_scale = 2^(24 - exp_s)`, biased IEEE-754 exponent `(24 - exp_s) + 127 = 151 - exp_s` in
   * `[120, 151]`. */
  float inv_scale = __uint_as_float(static_cast<uint32_t>(151 - exp_s) << 23u);
  if (static_cast<uint32_t>(max_c * inv_scale + 0.5f) >= 512u && exp_s < 31) {
    exp_s += 1;
    inv_scale *= 0.5f;
  }

  const uint32_t r = min(static_cast<uint32_t>(sigma_t.x * inv_scale + 0.5f), 511u);
  const uint32_t g = min(static_cast<uint32_t>(sigma_t.y * inv_scale + 0.5f), 511u);
  const uint32_t b = min(static_cast<uint32_t>(sigma_t.z * inv_scale + 0.5f), 511u);
  const uint32_t packed_u = r | (g << 9u) | (b << 18u) | (static_cast<uint32_t>(exp_s) << 27u);
  const int packed_i = static_cast<int>(packed_u);

  const float3 unpacked = bevel_vol_unpack_extinction(
      BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_RGB, packed_i);
  if (fabsf(unpacked.x - sigma_t.x) > 0.002f * fmaxf(sigma_t.x, 1e-4f) ||
      fabsf(unpacked.y - sigma_t.y) > 0.002f * fmaxf(sigma_t.y, 1e-4f) ||
      fabsf(unpacked.z - sigma_t.z) > 0.002f * fmaxf(sigma_t.z, 1e-4f))
  {
    return false;
  }

  *r_flag = BEVEL_SHADER_FLAG_CONST_VOL_EXTINCTION_RGB;
  *r_packed = packed_i;
  return true;
}
/* BEVEL: BV-VOL-FAST end */

CCL_NAMESPACE_END
