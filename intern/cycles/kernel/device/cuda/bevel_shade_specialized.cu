/* SPDX-FileCopyrightText: 2011-2026 Blender Foundation
 * SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: Phase 3A -- Specialized 4-Slot CUDA Shading Translation Unit.
 *
 * Compiled on demand via NVRTC (or nvcc) with scene-specific `-D__KERNEL_FEATURES__=...ULL`,
 * per-slot `-D__BEVEL_SVM_MASK_LO__=...ULL`, `-D__BEVEL_SVM_MASK_HI__=...ULL`,
 * `-D__MAX_CLOSURE__=<N>`, `-DBEVEL_SPEC_SVM_STACK_SIZE=<M>`, and
 * `-DBEVEL_SPEC_SLOT=0|1|2|3` so each shading slot includes only its minimal headers and compiles
 * in parallel in ~8-20s while preserving exact `kernel_params` constant-memory layout and C-linkage
 * entry-point ABI (`kernel_gpu_integrator_shade_*`) matching `kernel/device/gpu/kernel.h`. */

#if defined(__CUDACC_RTC__)
#  include <cfloat>
#  include <climits>
#  include <cmath>
#  include <cstddef>
#  include <cstdint>
#  include <type_traits>
#endif

#if defined(__CUDA_ARCH__) || defined(__CUDACC_RTC__)

#  include "kernel/device/cuda/compat.h"
#  include "kernel/device/cuda/config.h"
/* Defines `__constant__ KernelParamsCUDA kernel_params;` with exact layout matching `kernel.cu`. */
#  include "kernel/device/cuda/globals.h"

/* BEVEL: P0 Thin-Wall Principled Subsurface under NVRTC CUDA-Spec.
 * Must be defined BEFORE `surface_shader.h` -> `svm/svm.h` -> `svm/closure.h` is included!
 * When a scene uses only `Thin Wall = True` Principled Subsurface (pure Diffuse + Translucent
 * via `bsdf_thin_subsurface_setup`, zero BSSRDF), `KERNEL_FEATURE_SUBSURFACE == 0` strips
 * `__SUBSURFACE__` for register savings. This helper preserves the thin-wall subsurface path
 * without re-enabling BSSRDF codegen or shifting Stock kernel line numbers / binaries. */
#  if defined(BEVEL_CUDA_SPEC_PRINCIPLED_LOBES) && !defined(__SUBSURFACE__)
#    define BEVEL_CUDA_SPEC_APPLY_THIN_SUBSURFACE( \
        sd, stack, data, N, weight, clamped_base_color, thin_wall, out_sss_weight) \
      do { \
        if constexpr (BEVEL_PRINCIPLED_LOBE_USED(BEVEL_PRINCIPLED_LOBE_SUBSURFACE) && \
                      BEVEL_PRINCIPLED_LOBE_USED(BEVEL_PRINCIPLED_LOBE_THIN_WALL)) \
        { \
          if (thin_wall) { \
            (out_sss_weight) = saturatef(stack_load((stack), (data).subsurface_weight)); \
            if ((out_sss_weight) > CLOSURE_WEIGHT_CUTOFF) { \
              const float _aniso = stack_load((stack), (data).subsurface_anisotropy); \
              const Spectrum _cw = (clamped_base_color) * (out_sss_weight) * (weight); \
              const float _dr = saturatef(stack_load((stack), (data).diffuse_roughness)); \
              bsdf_thin_subsurface_setup((sd), (N), _cw, _aniso, _dr, (clamped_base_color)); \
            } \
          } \
        } \
      } while (0)
#  else
#    define BEVEL_CUDA_SPEC_APPLY_THIN_SUBSURFACE( \
        sd, stack, data, N, weight, clamped_base_color, thin_wall, out_sss_weight) \
      ((void)0)
#  endif

#  include "kernel/device/gpu/image.h"

#  include "kernel/sample/lcg.h"
#  include "kernel/tables.h"

#  include "kernel/integrator/state.h"
#  include "kernel/integrator/state_flow.h"
#  include "kernel/integrator/state_util.h"
/* `kernel/film/denoising_passes.h` (included by `shade_volume.h` and `shade_shadow.h`) relies on
 * `camera.h`, `primitive.h`, and `surface_shader.h` having been included beforehand. */
#  include "kernel/camera/camera.h"
#  include "kernel/geom/primitive.h"
#  include "kernel/integrator/surface_shader.h"

/* BEVEL: Phase 15 P15-B1 begin */
#  ifdef BEVEL_SPEC_NO_AO_BOUNCES
/* Ensure `path_state.h` is parsed before overriding `path_state_ao_bounce` to compile-time
 * `false` for all downstream slot headers (e.g. `shade_background.h`). */
#    include "kernel/integrator/path_state.h"
#    define path_state_ao_bounce(kg, state) ((void)(kg), (void)(state), false)
#  endif
/* BEVEL: Phase 15 P15-B1 end */

/* BEVEL: Phase 7B + BV-VOL-SLOT3-L1 + Phase 12 begin */
#  ifdef __MAX_CLOSURE__
#    if defined(BEVEL_SPEC_SLOT) && (BEVEL_SPEC_SLOT == 3)
static_assert(MAX_CLOSURE >= 4 && MAX_CLOSURE <= 8,
              "BEVEL_SPEC: __MAX_CLOSURE__ for volume slot 3 must be in [4, 8]");
#    else
static_assert(MAX_CLOSURE >= CAUSTICS_MAX_CLOSURE && MAX_CLOSURE <= 64,
              "BEVEL_SPEC: __MAX_CLOSURE__ must be in [4, 64]");
#    endif
#  endif
#  ifdef BEVEL_SPEC_MAX_VOLUME_CLOSURE
static_assert(MAX_VOLUME_CLOSURE >= 4 && MAX_VOLUME_CLOSURE <= 8,
              "BEVEL_SPEC: BEVEL_SPEC_MAX_VOLUME_CLOSURE must be in [4, 8]");
#  endif
#  ifdef BEVEL_SPEC_SVM_STACK_SIZE
static_assert(SVM_STACK_SIZE >= 16 && SVM_STACK_SIZE <= 255,
              "BEVEL_SPEC: BEVEL_SPEC_SVM_STACK_SIZE must be in [16, 255]");
#  endif
/* BEVEL: Phase 7B + BV-VOL-SLOT3-L1 + Phase 12 end */

#  ifndef BEVEL_SPEC_SLOT
#    error "BEVEL_SPEC_SLOT must be defined (0=shadow, 1=surface, 2=light_bg, 3=volume)"
#  endif

#  if BEVEL_SPEC_SLOT == 0
/* SLOT_SHADOW (Phase 13 spill-checked 2-tier ladder: 5x128 @ 96 regs -> 4x128 @ 128 regs
 * via `-DBEVEL_SPEC_SHADOW_BLOCK_SIZE` / `-DBEVEL_SPEC_SHADOW_MAX_REGS` /
 * `-DBEVEL_SPEC_SHADOW_MIN_BLOCKS`). */
#    include "kernel/integrator/shade_shadow.h"

#    ifndef BEVEL_SPEC_SHADOW_BLOCK_SIZE
#      define BEVEL_SPEC_SHADOW_BLOCK_SIZE 128
#    endif
#    ifndef BEVEL_SPEC_SHADOW_MAX_REGS
#      define BEVEL_SPEC_SHADOW_MAX_REGS 128
#    endif
#    ifndef BEVEL_SPEC_SHADOW_MIN_BLOCKS
#      define BEVEL_SPEC_SHADOW_MIN_BLOCKS \
        (GPU_MULTIPRESSOR_MAX_REGISTERS / \
         (BEVEL_SPEC_SHADOW_BLOCK_SIZE * BEVEL_SPEC_SHADOW_MAX_REGS))
#    endif
static_assert(BEVEL_SPEC_SHADOW_BLOCK_SIZE > 0 &&
                  BEVEL_SPEC_SHADOW_BLOCK_SIZE <= GPU_BLOCK_MAX_THREADS,
              "BEVEL_SPEC: BEVEL_SPEC_SHADOW_BLOCK_SIZE out of range");
static_assert(BEVEL_SPEC_SHADOW_MIN_BLOCKS >= 1 &&
                  BEVEL_SPEC_SHADOW_MIN_BLOCKS <= GPU_MULTIPROCESSOR_MAX_BLOCKS,
              "BEVEL_SPEC: BEVEL_SPEC_SHADOW_MIN_BLOCKS out of range");

extern "C" __global__ void __launch_bounds__(BEVEL_SPEC_SHADOW_BLOCK_SIZE,
                                             BEVEL_SPEC_SHADOW_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_shade_shadow,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_shade_shadow(nullptr, state, render_buffer));
  }
}
ccl_gpu_kernel_postfix

#  elif BEVEL_SPEC_SLOT == 1
/* SLOT_SURFACE (default L2b_clean 3x128 CTAs/SM @ 168 regs, zero spills; Phase 12 lean PBR
 * 2-tier spill-checked ladder attempts 4x128 @ 128 regs -> 3x128 @ 168 regs
 * via `-DBEVEL_SPEC_SURFACE_MAX_REGS` / `-DBEVEL_SPEC_SURFACE_MIN_BLOCKS`). */
#    include "kernel/integrator/shade_surface.h"

#    ifndef BEVEL_SPEC_SURFACE_MAX_REGS
#      define BEVEL_SPEC_SURFACE_MAX_REGS 168
#    endif
#    ifndef BEVEL_SPEC_SURFACE_MIN_BLOCKS
#      define BEVEL_SPEC_SURFACE_MIN_BLOCKS \
        (GPU_MULTIPRESSOR_MAX_REGISTERS / (128 * BEVEL_SPEC_SURFACE_MAX_REGS))
#    endif
static_assert(BEVEL_SPEC_SURFACE_MIN_BLOCKS >= 1 &&
                  BEVEL_SPEC_SURFACE_MIN_BLOCKS <= GPU_MULTIPROCESSOR_MAX_BLOCKS,
              "BEVEL_SPEC: BEVEL_SPEC_SURFACE_MIN_BLOCKS out of range");

extern "C" __global__ void __launch_bounds__(128, BEVEL_SPEC_SURFACE_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_shade_surface,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_shade_surface(nullptr, state, render_buffer));
  }
}
ccl_gpu_kernel_postfix

#  elif BEVEL_SPEC_SLOT == 2
/* SLOT_LIGHT_BG (Phase 15 P15-B1 spill-checked 2-tier ladder: 5x128 @ 96 regs -> 4x128 @ 128 regs
 * via `-DBEVEL_SPEC_LIGHT_BG_BLOCK_SIZE` / `-DBEVEL_SPEC_LIGHT_BG_MAX_REGS` /
 * `-DBEVEL_SPEC_LIGHT_BG_MIN_BLOCKS`). */
#    include "kernel/integrator/shade_background.h"
#    include "kernel/integrator/shade_light.h"

#    ifndef BEVEL_SPEC_LIGHT_BG_BLOCK_SIZE
#      define BEVEL_SPEC_LIGHT_BG_BLOCK_SIZE 128
#    endif
#    ifndef BEVEL_SPEC_LIGHT_BG_MAX_REGS
#      define BEVEL_SPEC_LIGHT_BG_MAX_REGS 128
#    endif
#    ifndef BEVEL_SPEC_LIGHT_BG_MIN_BLOCKS
#      define BEVEL_SPEC_LIGHT_BG_MIN_BLOCKS \
        (GPU_MULTIPRESSOR_MAX_REGISTERS / \
         (BEVEL_SPEC_LIGHT_BG_BLOCK_SIZE * BEVEL_SPEC_LIGHT_BG_MAX_REGS))
#    endif
static_assert(BEVEL_SPEC_LIGHT_BG_BLOCK_SIZE > 0 &&
                  BEVEL_SPEC_LIGHT_BG_BLOCK_SIZE <= GPU_BLOCK_MAX_THREADS,
              "BEVEL_SPEC: BEVEL_SPEC_LIGHT_BG_BLOCK_SIZE out of range");
static_assert(BEVEL_SPEC_LIGHT_BG_MIN_BLOCKS >= 1 &&
                  BEVEL_SPEC_LIGHT_BG_MIN_BLOCKS <= GPU_MULTIPROCESSOR_MAX_BLOCKS,
              "BEVEL_SPEC: BEVEL_SPEC_LIGHT_BG_MIN_BLOCKS out of range");

extern "C" __global__ void __launch_bounds__(BEVEL_SPEC_LIGHT_BG_BLOCK_SIZE,
                                             BEVEL_SPEC_LIGHT_BG_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_shade_light_nee,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_shade_light_nee(nullptr, state, render_buffer));
  }
}
ccl_gpu_kernel_postfix

extern "C" __global__ void __launch_bounds__(BEVEL_SPEC_LIGHT_BG_BLOCK_SIZE,
                                             BEVEL_SPEC_LIGHT_BG_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_shade_light_forward,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_shade_light_forward(nullptr, state, render_buffer));
  }
}
ccl_gpu_kernel_postfix

extern "C" __global__ void __launch_bounds__(BEVEL_SPEC_LIGHT_BG_BLOCK_SIZE,
                                             BEVEL_SPEC_LIGHT_BG_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_shade_background,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_shade_background(nullptr, state, render_buffer));
  }
}
ccl_gpu_kernel_postfix

#  elif BEVEL_SPEC_SLOT == 3
/* SLOT_VOLUME (Phase 14 P14-E1 spill-checked 2-tier ladder: 4x128 @ 128 regs -> 3x128 @ 168 regs
 * via `-DBEVEL_SPEC_VOLUME_BLOCK_SIZE` / `-DBEVEL_SPEC_VOLUME_MAX_REGS` /
 * `-DBEVEL_SPEC_VOLUME_MIN_BLOCKS`). */
#    ifdef __VOLUME__
#      include "kernel/integrator/shade_volume.h"

#      ifndef BEVEL_SPEC_VOLUME_BLOCK_SIZE
#        define BEVEL_SPEC_VOLUME_BLOCK_SIZE 128
#      endif
#      ifndef BEVEL_SPEC_VOLUME_MAX_REGS
#        define BEVEL_SPEC_VOLUME_MAX_REGS 168
#      endif
#      ifndef BEVEL_SPEC_VOLUME_MIN_BLOCKS
#        define BEVEL_SPEC_VOLUME_MIN_BLOCKS \
          (GPU_MULTIPRESSOR_MAX_REGISTERS / \
           (BEVEL_SPEC_VOLUME_BLOCK_SIZE * BEVEL_SPEC_VOLUME_MAX_REGS))
#      endif
static_assert(BEVEL_SPEC_VOLUME_BLOCK_SIZE > 0 &&
                  BEVEL_SPEC_VOLUME_BLOCK_SIZE <= GPU_BLOCK_MAX_THREADS,
              "BEVEL_SPEC: BEVEL_SPEC_VOLUME_BLOCK_SIZE out of range");
static_assert(BEVEL_SPEC_VOLUME_MIN_BLOCKS >= 1 &&
                  BEVEL_SPEC_VOLUME_MIN_BLOCKS <= GPU_MULTIPROCESSOR_MAX_BLOCKS,
              "BEVEL_SPEC: BEVEL_SPEC_VOLUME_MIN_BLOCKS out of range");

extern "C" __global__ void __launch_bounds__(BEVEL_SPEC_VOLUME_BLOCK_SIZE,
                                             BEVEL_SPEC_VOLUME_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_shade_volume,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_shade_volume(nullptr, state, render_buffer));
  }
}
ccl_gpu_kernel_postfix

extern "C" __global__ void __launch_bounds__(BEVEL_SPEC_VOLUME_BLOCK_SIZE,
                                             BEVEL_SPEC_VOLUME_MIN_BLOCKS)
    ccl_gpu_kernel_signature(integrator_shade_volume_ray_marching,
                             const ccl_global int *path_index_array,
                             ccl_global float *render_buffer,
                             const int work_size)
{
  const int global_index = ccl_gpu_global_id_x();

  if (ccl_gpu_kernel_within_bounds(global_index, work_size)) {
    const int state = (path_index_array) ? path_index_array[global_index] : global_index;
    ccl_gpu_kernel_call(integrator_shade_volume_ray_marching(nullptr, state, render_buffer));
  }
}
ccl_gpu_kernel_postfix
#    endif

#  else
#    error "Invalid BEVEL_SPEC_SLOT value (expected 0, 1, 2, or 3)"
#  endif

#  ifdef BEVEL_SPEC_NO_AO_BOUNCES
#    undef path_state_ao_bounce
#  endif

#endif
