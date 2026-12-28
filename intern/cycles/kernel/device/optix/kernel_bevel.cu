/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-3 -- OptiX main module with Bevel kernel features compiled in. Loaded instead of
 * the stock module only when the scene requests KERNEL_FEATURE_BEVEL_VARIANT_MASK, so the stock
 * module contains no Bevel kernel code (`kernel/features.h`). */

#define __KERNEL_BEVEL_VARIANT__
/* BEVEL: P14-C/P15 fix -- Distinguish `kernel_optix_bevel.ptx` (which runs inside the single-GAS
 * `bevel_subsurface_blas_pipeline_` where `scene_intersect_local<false>` must trace direct BLAS)
 * from `kernel_optix_shader_raytrace_bevel.ptx` (which runs inside `PIP_SHADE` on TLAS). */
#define __BEVEL_OPTIX_SUBSURFACE_DIRECT_BLAS__
#include "kernel/device/optix/kernel.cu"
