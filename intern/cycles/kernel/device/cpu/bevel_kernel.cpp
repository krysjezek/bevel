/* SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 * SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Dedicated inlined Bevel CPU megakernel entry point (base CPU architecture).
 * Compiled with `__KERNEL_BEVEL_CPU_VARIANT__` defined so runtime-gated Bevel CPU helpers
 * force-inline into `bevel_kernel_cpu_integrator_megakernel`, while stock `kernel.cpp` stays
 * byte-identical when Bevel features are off. */

/* On x86-64, our minimum is SSE4.2, so avoid the extra kernel and compile this
 * one with SSE4.2 intrinsics.
 */
#if defined(__x86_64__) || defined(_M_X64)
#  define __KERNEL_SSE__
#  define __KERNEL_SSE2__
#  define __KERNEL_SSE3__
#  define __KERNEL_SSSE3__
#  define __KERNEL_SSE42__
#endif

/* When building kernel for native machine detect kernel features from the flags
 * set by compiler.
 */
#ifdef WITH_KERNEL_NATIVE
#  ifdef __SSE4_2__
#    ifndef __KERNEL_SSE42__
#      define __KERNEL_SSE42__
#    endif
#  endif
#  ifdef __AVX__
#    ifndef __KERNEL_SSE__
#      define __KERNEL_SSE__
#    endif
#    define __KERNEL_AVX__
#  endif
#  ifdef __AVX2__
#    ifndef __KERNEL_SSE__
#      define __KERNEL_SSE__
#    endif
#    define __KERNEL_AVX2__
#  endif
#endif

/* quiet unused define warnings */
#if defined(__KERNEL_SSE2__)
/* do nothing */
#endif

#define __KERNEL_BEVEL_CPU_VARIANT__

#include "kernel/device/cpu/globals.h"
#include "kernel/device/cpu/kernel.h"
#define KERNEL_ARCH cpu

// clang-format off
#include "kernel/device/cpu/compat.h"

#include "kernel/globals.h"

#include "kernel/util/image.h"

#include "kernel/integrator/state.h"
#include "kernel/integrator/state_flow.h"
#include "kernel/integrator/state_util.h"

/* Ensure BEVEL_LT03_COLD is force-inlined across all headers included by init_from_camera.h and
 * megakernel.h. */
#define BEVEL_LT03_COLD ccl_device_forceinline

#include "kernel/integrator/init_from_camera.h"
#include "kernel/integrator/megakernel.h"
// clang-format on

CCL_NAMESPACE_BEGIN

bool BEVEL_KERNEL_FUNCTION_FULL_NAME(integrator_init_from_camera)(const ThreadKernelGlobalsCPU *kg,
                                                                  IntegratorStateCPU *state,
                                                                  KernelWorkTile *tile,
                                                                  ccl_global float *render_buffer)
{
  return integrator_init_from_camera(
      kg, state, tile, render_buffer, tile->x, tile->y, tile->start_sample);
}

void BEVEL_KERNEL_FUNCTION_FULL_NAME(integrator_megakernel)(const ThreadKernelGlobalsCPU *kg,
                                                            IntegratorStateCPU *state,
                                                            ccl_global float *render_buffer)
{
  integrator_megakernel(kg, state, render_buffer);
}

#undef KERNEL_ARCH

CCL_NAMESPACE_END
