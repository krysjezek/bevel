/* SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 * SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Dedicated inlined Bevel CPU megakernel entry point (AVX2). Compiled with AVX2
 * optimization flags and `__KERNEL_BEVEL_CPU_VARIANT__` defined so runtime-gated Bevel CPU
 * helpers force-inline into `bevel_kernel_cpu_avx2_integrator_megakernel`, while stock
 * `kernel_avx2.cpp` stays byte-identical when Bevel features are off. */

#include "util/optimization.h"

#ifndef WITH_CYCLES_OPTIMIZED_KERNEL_AVX2
#  define KERNEL_STUB
#else
/* SSE optimization disabled for now on 32 bit, see bug #36316. */
#  if !(defined(__GNUC__) && (defined(i386) || defined(_M_IX86)))
#    define __KERNEL_SSE__
#    define __KERNEL_SSE2__
#    define __KERNEL_SSE3__
#    define __KERNEL_SSSE3__
#    define __KERNEL_SSE42__
#    define __KERNEL_AVX__
#    define __KERNEL_AVX2__
#  endif
#endif /* WITH_CYCLES_OPTIMIZED_KERNEL_AVX2 */

#define __KERNEL_BEVEL_CPU_VARIANT__

#include "kernel/device/cpu/globals.h"
#include "kernel/device/cpu/kernel.h"
#define KERNEL_ARCH cpu_avx2

// clang-format off
#include "kernel/device/cpu/compat.h"

#ifndef KERNEL_STUB
#  include "kernel/globals.h"

#  include "kernel/util/image.h"

#  include "kernel/integrator/state.h"
#  include "kernel/integrator/state_flow.h"
#  include "kernel/integrator/state_util.h"

/* Ensure BEVEL_LT03_COLD is force-inlined across all headers included by init_from_camera.h and
 * megakernel.h. */
#  define BEVEL_LT03_COLD ccl_device_forceinline

#  include "kernel/integrator/init_from_camera.h"
#  include "kernel/integrator/megakernel.h"
#else
#  define STUB_ASSERT(arch, name) \
    assert(!(#name " kernel stub for architecture " #arch " was called!"))
#endif /* KERNEL_STUB */
// clang-format on

CCL_NAMESPACE_BEGIN

bool BEVEL_KERNEL_FUNCTION_FULL_NAME(integrator_init_from_camera)(const ThreadKernelGlobalsCPU *kg,
                                                                  IntegratorStateCPU *state,
                                                                  KernelWorkTile *tile,
                                                                  ccl_global float *render_buffer)
{
#ifdef KERNEL_STUB
  STUB_ASSERT(KERNEL_ARCH, bevel_integrator_init_from_camera);
  (void)kg;
  (void)state;
  (void)tile;
  (void)render_buffer;
  return false;
#else
  return integrator_init_from_camera(
      kg, state, tile, render_buffer, tile->x, tile->y, tile->start_sample);
#endif
}

void BEVEL_KERNEL_FUNCTION_FULL_NAME(integrator_megakernel)(const ThreadKernelGlobalsCPU *kg,
                                                            IntegratorStateCPU *state,
                                                            ccl_global float *render_buffer)
{
#ifdef KERNEL_STUB
  STUB_ASSERT(KERNEL_ARCH, bevel_integrator_megakernel);
  (void)kg;
  (void)state;
  (void)render_buffer;
#else
  integrator_megakernel(kg, state, render_buffer);
#endif
}

#undef KERNEL_STUB
#undef STUB_ASSERT
#undef KERNEL_ARCH

CCL_NAMESPACE_END
