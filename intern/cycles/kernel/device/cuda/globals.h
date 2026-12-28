/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* Constant Globals */

#pragma once

#include "kernel/types.h"

#include "kernel/integrator/state.h"
#include "kernel/util/profiler.h"

#include "util/color.h"
#include "util/types_image.h"

CCL_NAMESPACE_BEGIN

/* Not actually used, just a nullptr pointer that gets passed everywhere, which we
 * hope gets optimized out by the compiler. */
struct KernelGlobalsGPU {
  int unused[1];
};
using KernelGlobals = const ccl_global KernelGlobalsGPU *ccl_restrict;

struct KernelParamsCUDA {
  /* Global scene data and textures */
  KernelData data;
#if defined(__KERNEL_GPU__) && defined(__KERNEL_BEVEL_VARIANT__)
/* BEVEL: P15-B4 begin */
/* Read-only global cache (`ld.global.nc`) and alias-free hoisting for immutable scene arrays in
 * Bevel GPU modules (CUDA + NVRTC specialized cubins); host C++ and stock cubins stay unchanged. */
#  define KERNEL_DATA_ARRAY(type, name) const type *__restrict__ name;
/* BEVEL: P15-B4 end */
#else
#  define KERNEL_DATA_ARRAY(type, name) const type *name;
#endif
#define KERNEL_DATA_ARRAY_WRITABLE(type, name) type *name;
/* BEVEL: BV-B10-3 begin */
#define KERNEL_DATA_ARRAYS_EXCLUDE_BEVEL
/* BEVEL: BV-B10-3 end */
#include "kernel/data_arrays.h"
/* BEVEL: BV-B10-3 begin */
#undef KERNEL_DATA_ARRAYS_EXCLUDE_BEVEL
/* BEVEL: BV-B10-3 end */

  /* Integrator state */
  IntegratorStateGPU integrator_state;
  /* BEVEL: BV-B10-3 begin */
  /* Bevel arrays last, and only in the Bevel variant module (plus host code addressing by
   * offset): the stock module's `kernel_params` stays bit-for-bit identical to stock. */
#if !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__)
#  if defined(__KERNEL_GPU__) && defined(__KERNEL_BEVEL_VARIANT__)
/* BEVEL: P15-B4 begin */
#    define KERNEL_DATA_ARRAY(type, name) const type *__restrict__ name;
/* BEVEL: P15-B4 end */
#  else
#    define KERNEL_DATA_ARRAY(type, name) const type *name;
#  endif
#  define KERNEL_DATA_ARRAY_WRITABLE(type, name) type *name;
#  include "kernel/bevel_data_arrays.h"
#  undef KERNEL_DATA_ARRAY
#  undef KERNEL_DATA_ARRAY_WRITABLE
#endif
  /* BEVEL: BV-B10-3 end */
};

#ifdef __KERNEL_GPU__
__constant__ KernelParamsCUDA kernel_params;
#endif

/* Abstraction macros */
#define kernel_data kernel_params.data
#define kernel_data_fetch(name, index) kernel_params.name[(index)]
#define kernel_data_array(name) (kernel_params.name)
#define kernel_integrator_state kernel_params.integrator_state

CCL_NAMESPACE_END
