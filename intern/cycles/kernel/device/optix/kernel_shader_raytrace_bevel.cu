/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-3 -- OptiX shader-raytrace module with Bevel kernel features compiled in. Loaded
 * instead of the stock module only when the scene requests KERNEL_FEATURE_BEVEL_VARIANT_MASK, so
 * the stock module contains no Bevel kernel code (`kernel/features.h`). */

#define __KERNEL_BEVEL_VARIANT__
#include "kernel/device/optix/kernel_shader_raytrace.cu"
