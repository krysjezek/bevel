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

/* Launch parameters */
struct KernelParamsOptiX {
  /* Kernel arguments */
  const int *path_index_array;
  float *render_buffer;
  uint *shader_eval_cache_miss;
  int shader_eval_offset;

  /* Init kernel arguments */
  int num_tiles;
  int max_tile_work_size;

  /* Global scene data and textures */
  KernelData data;
#if defined(__KERNEL_GPU__) && defined(__KERNEL_BEVEL_VARIANT__)
/* BEVEL: P15-B4 begin */
/* Read-only global cache (`ld.global.nc`) and alias-free hoisting for immutable scene arrays in
 * Bevel OptiX PTX; host C++ and stock OptiX PTX stay unchanged. */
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

  void *osl_colorsystem;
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
  /* BEVEL: BV-OPTIX-HW-TRACE begin */
#  if defined(__KERNEL_GPU__) && defined(__KERNEL_BEVEL_VARIANT__)
  /* BEVEL: P15-B4 begin */
  const uint64_t *__restrict__ bevel_object_blas_handle;
  /* BEVEL: P15-B4 end */
#  else
  const uint64_t *bevel_object_blas_handle;
#  endif
  uint32_t bevel_optix_flags;
  uint32_t bevel_optix_pad;
  /* BEVEL: BV-OPTIX-HW-TRACE end */
#endif
  /* BEVEL: BV-B10-3 end */
};

#ifdef __NVCC__
extern "C"
#  ifndef __CUDACC_RDC__
    static
#  endif
    __constant__ KernelParamsOptiX kernel_params;
#endif

/* Abstraction macros */
#define kernel_data kernel_params.data
#define kernel_data_array(name) kernel_params.name
#define kernel_data_fetch(name, index) kernel_params.name[(index)]
#define kernel_integrator_state kernel_params.integrator_state

CCL_NAMESPACE_END
