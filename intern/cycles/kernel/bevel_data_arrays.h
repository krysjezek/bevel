/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-3 -- Bevel kernel data arrays. Included at the end of `kernel/data_arrays.h`,
 * except by the GPU launch-parameter structs, which define `KERNEL_DATA_ARRAYS_EXCLUDE_BEVEL` and
 * list these after every stock member (CUDA, OptiX; only in the Bevel variant), so stock members
 * keep their stock offsets and the stock modules keep their stock constant bank. Backends without
 * a variant (HIP, HIP RT, Metal, oneAPI) exclude them entirely.
 *
 * One section per Bevel kernel feature, each under its own guard; no `#include` here (this file is
 * expanded inside struct bodies). The includer defines and undefines `KERNEL_DATA_ARRAY` /
 * `KERNEL_DATA_ARRAY_WRITABLE`. Each array is allocated only while its feature bit is set. */

#ifdef __BEVEL_CUTOUT__
/* Fast Cut-Out Shadows (texture-space conservative cut-out grid):
 * - `bevel_cutout_shader`: indexed by global shader index (`tri_shader[prim] & SHADER_MASK`):
 *     .x: grid_id (`BEVEL_CUTOUT_GRID_NONE = 0xFFFFFFFFu` if not eligible)
 *     .y: packed flags (invert, extension, alpha_is_one, interpolation, probe_opaque, probe_invert)
 *     .z: uv_slot_id (0 = default render UV)
 *     .w: block_shift (e.g. 2 for B = 4, 1 for B = 2)
 * - `bevel_cutout_object`: indexed by object index:
 *     .x: uv_attr_offset (`BEVEL_CUTOUT_UV_NONE = INT_MIN` if ineligible or multi-UV mismatch)
 *     .y: uv_attr_element (`ATTR_ELEMENT_CORNER`, `ATTR_ELEMENT_VERTEX`, `ATTR_ELEMENT_FACE`)
 *     .z: uv_slot_id (must match `bevel_cutout_shader[shader].z`)
 *     .w: reserved (0)
 * - `bevel_cutout_grid`: indexed by grid_id:
 *     .x: width (image width in texels)
 *     .y: height (image height in texels)
 *     .z: bw | (bh << 16) (grid dimensions in blocks)
 *     .w: word_offset (starting uint index in `bevel_cutout_states`)
 * - `bevel_cutout_states`: packed 2-bit states (`TRANSPARENT=0`, `OPAQUE=1`, `UNKNOWN=3`),
 *   16 blocks per uint word, row-major `block_index = by * bw + bx`. */
KERNEL_DATA_ARRAY(uint4, bevel_cutout_shader)
KERNEL_DATA_ARRAY(int4, bevel_cutout_object)
KERNEL_DATA_ARRAY(uint4, bevel_cutout_grid)
KERNEL_DATA_ARRAY(uint, bevel_cutout_states)
#endif /* __BEVEL_CUTOUT__ */

#if defined(__BEVEL_LT04__) || defined(__KERNEL_BEVEL_VARIANT__)
/* Native Per-Light Contribution Multipliers & Linear Shadow Opacity (BV-LT04):
 * - Slot 0: neutral identity entry (all 1.0f).
 * - Slot 1 (`BEVEL_LT04_WORLD_SLOT`): World environment entry.
 * - Slots 2..N: non-neutral lights (`KernelLight::pad = slot`).
 * BEVEL Phase 12: Keep this pointer in `KernelParamsCUDA` whenever `__KERNEL_BEVEL_VARIANT__` is
 * defined (even when NVRTC `#undef __BEVEL_LT04__` strips LT04 shading code) so specialized
 * cubins preserve exact `KernelParamsCUDA` ABI parity with the primary Bevel module. */
KERNEL_DATA_ARRAY(KernelBevelLightMult, bevel_light_mults)
#endif /* __BEVEL_LT04__ || __KERNEL_BEVEL_VARIANT__ */
