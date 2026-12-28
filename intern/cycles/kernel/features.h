/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "util/types.h"

CCL_NAMESPACE_BEGIN

/* Kernel Feature Flags
 *
 * These are set from the host side depending on which features are used by the scene,
 * either for runtime checks or specialization.
 *
 * NOTE: Keep kernel features as defines as they are used by the preprocessor to do
 * compile time optimization while using adaptive kernel compilation. */

/* Shader nodes. */
#define KERNEL_FEATURE_NODE_BSDF (1ULL << 0ULL)
#define KERNEL_FEATURE_NODE_EMISSION (1ULL << 1ULL)
#define KERNEL_FEATURE_NODE_VOLUME (1ULL << 2ULL)
#define KERNEL_FEATURE_NODE_BUMP (1ULL << 3ULL)
#define KERNEL_FEATURE_NODE_BUMP_STATE (1ULL << 4ULL)
#define KERNEL_FEATURE_NODE_VORONOI_EXTRA (1ULL << 5ULL)
#define KERNEL_FEATURE_NODE_RAYTRACE (1ULL << 6ULL)
#define KERNEL_FEATURE_NODE_AOV (1ULL << 7ULL)
#define KERNEL_FEATURE_NODE_LIGHT_PATH (1ULL << 8ULL)
#define KERNEL_FEATURE_NODE_PRINCIPLED_HAIR (1ULL << 9ULL)
#define KERNEL_FEATURE_NODE_PORTAL (1ULL << 10ULL)

/* Use path tracing kernels. */
#define KERNEL_FEATURE_PATH_TRACING (1ULL << 11ULL)

/* BVH/sampling kernel features. */
#define KERNEL_FEATURE_POINTCLOUD (1ULL << 12ULL)
#define KERNEL_FEATURE_HAIR_RIBBON (1ULL << 13ULL)
#define KERNEL_FEATURE_HAIR_THICK (1ULL << 14ULL)
#define KERNEL_FEATURE_HAIR (KERNEL_FEATURE_HAIR_RIBBON | KERNEL_FEATURE_HAIR_THICK)
#define KERNEL_FEATURE_OBJECT_MOTION (1ULL << 15ULL)

/* Denotes whether baking functionality is needed. */
#define KERNEL_FEATURE_BAKING (1ULL << 16ULL)

/* Use subsurface scattering materials. */
#define KERNEL_FEATURE_SUBSURFACE (1ULL << 17ULL)

/* Use volume materials. */
#define KERNEL_FEATURE_VOLUME (1ULL << 18ULL)

/* Use Transparent shadows */
#define KERNEL_FEATURE_TRANSPARENT (1ULL << 19ULL)

/* Use shadow catcher. */
#define KERNEL_FEATURE_SHADOW_CATCHER (1ULL << 20ULL)

/* Light render passes. */
#define KERNEL_FEATURE_LIGHT_PASSES (1ULL << 21ULL)

/* AO. */
#define KERNEL_FEATURE_AO_PASS (1ULL << 22ULL)
#define KERNEL_FEATURE_AO_ADDITIVE (1ULL << 23ULL)
#define KERNEL_FEATURE_AO (KERNEL_FEATURE_AO_PASS | KERNEL_FEATURE_AO_ADDITIVE)

/* MNEE. */
#define KERNEL_FEATURE_MNEE (1ULL << 24ULL)

/* Path guiding. */
#define KERNEL_FEATURE_PATH_GUIDING (1ULL << 25ULL)

/* OSL. */
#define KERNEL_FEATURE_OSL_SHADING (1ULL << 26ULL)
#define KERNEL_FEATURE_OSL_CAMERA (1ULL << 27ULL)

/* Light and shadow linking. */
#define KERNEL_FEATURE_LIGHT_LINKING (1ULL << 28ULL)
#define KERNEL_FEATURE_SHADOW_LINKING (1ULL << 29ULL)

/* Use denoising kernels and output denoising passes. */
#define KERNEL_FEATURE_DENOISING (1ULL << 30ULL)

/* Light tree. */
#define KERNEL_FEATURE_LIGHT_TREE (1ULL << 31ULL)

/* Gaussian splats. */
#define KERNEL_FEATURE_GSPLATS (1ULL << 32ULL)

/* BEVEL: Phase 5A begin */
/* Specular-Chain Preserving C1 Soft-Knee Firefly Suppressor (BV-SMART-CLAMP). */
#define KERNEL_FEATURE_BEVEL_SMART_CLAMP (1ULL << 40ULL)
/* BEVEL: Phase 5A end */
/* BEVEL: Phase 5B begin */
/* Zero-stall GPU path compaction, warp-shuffle shader sort & feature-gated shadow_isect
 * (BV-WAVEFRONT-SLIM). */
#define KERNEL_FEATURE_BEVEL_COMPACT_ASYNC (1ULL << 41ULL)
/* Octahedral tangents+sign & UNORM16 corner UVs in attributes_normal (BV-GEOM-COMPACT). */
#define KERNEL_FEATURE_BEVEL_GEOM_COMPACT (1ULL << 42ULL)
/* BEVEL: Phase 5B end */

/* BEVEL: Phase 4A begin */
/* OptiX 8+ Hardware-Opaque Fast-Path (BV-OPTIX-OPAQUE, retired no-op; bit reserved). */
#define KERNEL_FEATURE_BEVEL_OPTIX_OPAQUE (1ULL << 48ULL)
/* Unoccluded Shadow Ray Direct-Write & Shadow-Queue Bypass (BV-SHADOW-DIRECT). */
#define KERNEL_FEATURE_BEVEL_SHADOW_DIRECT (1ULL << 49ULL)
/* Perceptual Tone-Mapped + Denoiser-Guide-Aware Adaptive Sampling (BV-PERCEPTUAL-AS). */
#define KERNEL_FEATURE_BEVEL_PERCEPTUAL_AS (1ULL << 50ULL)
/* BEVEL: Phase 4A end */
/* BEVEL: Phase 2C begin */
/* Clean Glass Shadows & Emission Through Glass (BV-LT03). */
#define KERNEL_FEATURE_BEVEL_LT03 (1ULL << 52ULL)
/* Ray-Free Round Edges & Cached Curvature/Cavity (BV-MAT08). */
#define KERNEL_FEATURE_BEVEL_MAT08 (1ULL << 53ULL)
/* Native Per-Light Contribution Multipliers (BV-LT04). */
#define KERNEL_FEATURE_BEVEL_LT04 (1ULL << 54ULL)
/* Linear Shadow Opacity (BV-LT04). */
#define KERNEL_FEATURE_BEVEL_LT04_SHADOW (1ULL << 55ULL)
/* BEVEL: Phase 2C end */
/* BEVEL: BV-B10-3 begin */
/* Fast Cut-Out Shadows (texture-space conservative cut-out grid). Reserved in the high Bevel
 * feature range to avoid colliding with upstream Cycles feature bits. */
#define KERNEL_FEATURE_BEVEL_CUTOUT (1ULL << 56ULL)
/* BEVEL: BV-P1-4 begin */
/* Bounded VNDF sampling for pure-reflection GGX (Dupuy & Benyoub HPG 2023 + Eto & Tokuyoshi
 * SIGGRAPH Asia 2023 / JCGT 2024). */
#define KERNEL_FEATURE_BEVEL_BOUNDED_VNDF (1ULL << 57ULL)
/* BEVEL: BV-P1-4 end */
/* BEVEL: Phase 2B begin */
/* Per-kernel L2b_clean CUDA launch bounds + pinned wavefront queue counters (BV-P2B-1). */
#define KERNEL_FEATURE_BEVEL_LAUNCH_BOUNDS (1ULL << 58ULL)
/* Architectural Glass Shadow Shortcut (BV-GLASS-SHADOW). */
#define KERNEL_FEATURE_BEVEL_GLASS_SHADOW (1ULL << 59ULL)
/* Unbiased stochastic shadow RR + Bounce-1+ RR & Glass TIR exit RR (BV-TURBO-TRANSPORT). */
#define KERNEL_FEATURE_BEVEL_TURBO_TRANSPORT (1ULL << 60ULL)
/* Dual-engine fast volume indirect stepping & transmittance (BV-FAST-VOLUME-INDIRECT). */
#define KERNEL_FEATURE_BEVEL_FAST_VOLUME_INDIRECT (1ULL << 61ULL)
/* BEVEL: Phase 2B end */
/* Bevel kernel features that require the Bevel kernel variant on GPU backends with one. */
#define KERNEL_FEATURE_BEVEL_VARIANT_MASK \
  (KERNEL_FEATURE_BEVEL_SMART_CLAMP | KERNEL_FEATURE_BEVEL_COMPACT_ASYNC | \
   KERNEL_FEATURE_BEVEL_GEOM_COMPACT | KERNEL_FEATURE_BEVEL_OPTIX_OPAQUE | \
   KERNEL_FEATURE_BEVEL_SHADOW_DIRECT | KERNEL_FEATURE_BEVEL_PERCEPTUAL_AS | \
   KERNEL_FEATURE_BEVEL_LT03 | KERNEL_FEATURE_BEVEL_MAT08 | KERNEL_FEATURE_BEVEL_LT04 | \
   KERNEL_FEATURE_BEVEL_LT04_SHADOW | KERNEL_FEATURE_BEVEL_CUTOUT | \
   KERNEL_FEATURE_BEVEL_BOUNDED_VNDF | KERNEL_FEATURE_BEVEL_LAUNCH_BOUNDS | \
   KERNEL_FEATURE_BEVEL_GLASS_SHADOW | KERNEL_FEATURE_BEVEL_TURBO_TRANSPORT | \
   KERNEL_FEATURE_BEVEL_FAST_VOLUME_INDIRECT)
/* BEVEL: BV-B10-3 end */

/* Shader node feature mask, to specialize shader evaluation for kernels. */

#define KERNEL_FEATURE_NODE_MASK_SURFACE_LIGHT \
  (KERNEL_FEATURE_NODE_EMISSION | KERNEL_FEATURE_NODE_VORONOI_EXTRA | \
   KERNEL_FEATURE_NODE_LIGHT_PATH | KERNEL_FEATURE_NODE_PORTAL)
#define KERNEL_FEATURE_NODE_MASK_SURFACE_BACKGROUND \
  (KERNEL_FEATURE_NODE_MASK_SURFACE_LIGHT | KERNEL_FEATURE_NODE_AOV)
#define KERNEL_FEATURE_NODE_MASK_SURFACE_SHADOW \
  (KERNEL_FEATURE_NODE_BSDF | KERNEL_FEATURE_NODE_EMISSION | KERNEL_FEATURE_NODE_BUMP | \
   KERNEL_FEATURE_NODE_BUMP_STATE | KERNEL_FEATURE_NODE_VORONOI_EXTRA | \
   KERNEL_FEATURE_NODE_LIGHT_PATH | KERNEL_FEATURE_NODE_PRINCIPLED_HAIR | \
   KERNEL_FEATURE_NODE_PORTAL)
#define KERNEL_FEATURE_NODE_MASK_SURFACE \
  (KERNEL_FEATURE_NODE_MASK_SURFACE_SHADOW | KERNEL_FEATURE_NODE_RAYTRACE | \
   KERNEL_FEATURE_NODE_AOV | KERNEL_FEATURE_NODE_LIGHT_PATH)
#define KERNEL_FEATURE_NODE_MASK_VOLUME \
  (KERNEL_FEATURE_NODE_EMISSION | KERNEL_FEATURE_NODE_VOLUME | \
   KERNEL_FEATURE_NODE_VORONOI_EXTRA | KERNEL_FEATURE_NODE_LIGHT_PATH | \
   KERNEL_FEATURE_NODE_PORTAL)
#define KERNEL_FEATURE_NODE_MASK_DISPLACEMENT \
  (KERNEL_FEATURE_NODE_VORONOI_EXTRA | KERNEL_FEATURE_NODE_BUMP | \
   KERNEL_FEATURE_NODE_BUMP_STATE | KERNEL_FEATURE_NODE_PORTAL)
#define KERNEL_FEATURE_NODE_MASK_BUMP KERNEL_FEATURE_NODE_MASK_DISPLACEMENT

#define IF_KERNEL_FEATURE(feature) \
  if constexpr ((node_feature_mask & (KERNEL_FEATURE_##feature)) != 0U)
#define IF_KERNEL_NODES_FEATURE(feature) \
  if constexpr ((node_feature_mask & (KERNEL_FEATURE_NODE_##feature)) != 0U)
#define IF_NOT_KERNEL_NODES_FEATURE(feature) \
  if constexpr ((node_feature_mask & (KERNEL_FEATURE_NODE_##feature)) == 0U)

/* Kernel Feature Guards
 *
 * These are used throughout the code to disable code for certain features entirely.
 * They can be commented out for faster builds, or to measure the performance impact
 * of the existence of the extra code in the kernel.
 *
 * Commenting out the first set of feature guards should work well to reduce kernel
 * compile time while still working for many scenes. */

#define __AO__
#define __LIGHT_LINKING__
#define __MNEE__
#define __OBJECT_MOTION__
#define __POINTCLOUD__
#define __PRINCIPLED_HAIR__
#define __SHADER_RAYTRACE__
#define __SHADOW_CATCHER__
#define __SHADOW_LINKING__
#define __GSPLATS__
#define __SUBSURFACE__
#define __TRANSPARENT_SHADOWS__
#define __VOLUME__
/* BEVEL: BV-B10-3 begin */
/* Fast Cut-Out Shadows kernel code and data. On CUDA and OptiX it compiles only into the Bevel
 * kernel variant (`kernel_bevel_sm_XX`, `kernel_optix*_bevel`), loaded only when
 * `KERNEL_FEATURE_BEVEL_VARIANT_MASK` is requested, so stock binaries carry zero tax. On CPU it
 * stays behind the runtime feature bit inside a never-inlined lookup function. */
#if !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__)
#  define __BEVEL_CUTOUT__
#endif
/* BEVEL: BV-B10-3 end */
/* BEVEL: BV-P1-4 begin */
/* Bounded VNDF GGX sampling. Same variant isolation as `__BEVEL_CUTOUT__`: on GPU it compiles
 * only into the Bevel kernel variant (`__KERNEL_BEVEL_VARIANT__`), leaving stock CUDA cubins and
 * stock OptiX PTXs byte-identical; on CPU it stays behind `KERNEL_FEATURE_BEVEL_BOUNDED_VNDF`
 * inside never-inlined `bevel_*` helpers. */
#if !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__)
#  define __BEVEL_BOUNDED_VNDF__
#endif
/* BEVEL: BV-P1-4 end */
/* BEVEL: Phase 2B begin */
/* Architectural Glass Shadow Shortcut, Turbo Transport, and Fast Volume Indirect. Same variant
 * isolation as `__BEVEL_CUTOUT__`: compiled only into `__KERNEL_BEVEL_VARIANT__` on GPU so stock
 * CUDA cubins and stock OptiX PTXs remain 100% byte-identical, and gated behind runtime feature
 * bits inside never-inlined `bevel_*` helpers on CPU. */
#if !defined(__KERNEL_GPU__) || defined(__KERNEL_BEVEL_VARIANT__)
#  define __BEVEL_GLASS_SHADOW__
#  define __BEVEL_TURBO_TRANSPORT__
#  define __BEVEL_FAST_VOLUME_INDIRECT__
/* BEVEL: Phase 2C begin */
#  define __BEVEL_LT03__
#  define __BEVEL_MAT08__
#  define __BEVEL_LT04__
/* BEVEL: Phase 2C end */
/* BEVEL: Phase 4A begin */
#  define __BEVEL_PERCEPTUAL_AS__
/* BEVEL: Phase 4A end */
/* BEVEL: Phase 5A begin */
#  define __BEVEL_SMART_CLAMP__
/* BEVEL: Phase 5A end */
/* BEVEL: BV-SVM-OPT-P2 begin */
#  define __BEVEL_PRINCIPLED_SIMPLE__
/* BEVEL: BV-SVM-OPT-P2 end */
#endif
/* BEVEL: Phase 2B end */
/* BEVEL: Phase 4A begin */
#if defined(__KERNEL_GPU__) && defined(__KERNEL_BEVEL_VARIANT__)
#  define __BEVEL_SHADOW_DIRECT__
/* BEVEL: Phase 5B begin */
#  define __BEVEL_COMPACT_ASYNC__
#  define __BEVEL_GEOM_COMPACT__
/* BEVEL: Phase 5B end */
#endif
/* BEVEL: Phase 4A end */

#define __CAUSTICS_TRICKS__
#define __CLAMP_SAMPLE__
#define __DENOISING_FEATURES__
#define __DPDU__
#define __HAIR__
#define __LIGHT_TREE__
#define __PASSES__
#define __RAY_DIFFERENTIALS__
#define __VISIBILITY_FLAG__
#define __SVM__
#define __SPECTRAL__

/* Device specific features */

#ifdef WITH_OSL
#  define __OSL__
#  ifdef __KERNEL_OPTIX__
/* Kernels with OSL support are built separately in OptiX and don't need SVM. */
#    undef __SVM__
#  endif
#endif
#ifndef __KERNEL_GPU__
#  if defined(WITH_PATH_GUIDING)
#    define __PATH_GUIDING__
#  endif
#  define __VOLUME_RECORD_ALL__
#endif /* !__KERNEL_GPU__ */

/* Scene-based selective features compilation. */

#ifdef __KERNEL_FEATURES__
/* BEVEL: Phase 3A begin */
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_NODE_RAYTRACE)
#    undef __SHADER_RAYTRACE__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_LIGHT_TREE)
#    undef __LIGHT_TREE__
#  endif
/* BEVEL: Phase 3A end */
/* BEVEL: Phase 5A begin */
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_BEVEL_SMART_CLAMP)
#    undef __BEVEL_SMART_CLAMP__
#  endif
/* BEVEL: Phase 5A end */
/* BEVEL: Phase 12 BV-SPEC-LMEM-SLIM begin */
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_BEVEL_LT03)
#    undef __BEVEL_LT03__
#  endif
#  if !(__KERNEL_FEATURES__ & (KERNEL_FEATURE_BEVEL_LT04 | KERNEL_FEATURE_BEVEL_LT04_SHADOW))
#    undef __BEVEL_LT04__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_BEVEL_MAT08)
#    undef __BEVEL_MAT08__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_BEVEL_TURBO_TRANSPORT)
#    undef __BEVEL_TURBO_TRANSPORT__
#  endif
/* BEVEL: Phase 13 begin */
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_BEVEL_BOUNDED_VNDF)
#    undef __BEVEL_BOUNDED_VNDF__
#  endif
/* BEVEL: Phase 13 end */
#  ifdef BEVEL_SPEC_NO_DPDU
#    undef __DPDU__
#  endif
#  ifdef BEVEL_SPEC_NO_SPECTRAL
#    undef __SPECTRAL__
#  endif
/* BEVEL: Phase 12 BV-SPEC-LMEM-SLIM end */
/* BEVEL: Phase 15 P15-B1 begin */
#  ifdef BEVEL_SPEC_NO_CLAMP
#    undef __CLAMP_SAMPLE__
#  endif
/* BEVEL: Phase 15 P15-B1 end */
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_OBJECT_MOTION)
#    undef __OBJECT_MOTION__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_HAIR)
#    undef __HAIR__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_POINTCLOUD)
#    undef __POINTCLOUD__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_VOLUME)
#    undef __VOLUME__
#    if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_TRANSPARENT)
#      undef __TRANSPARENT_SHADOWS__
#    endif
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_SUBSURFACE)
#    undef __SUBSURFACE__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_SHADOW_CATCHER)
#    undef __SHADOW_CATCHER__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_DENOISING)
#    undef __DENOISING_FEATURES__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_AO)
#    undef __AO__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_MNEE)
#    undef __MNEE__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_PATH_GUIDING)
#    undef __PATH_GUIDING__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_NODE_PRINCIPLED_HAIR)
#    undef __PRINCIPLED_HAIR__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_LIGHT_LINKING)
#    undef __LIGHT_LINKING__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_SHADOW_LINKING)
#    undef __SHADOW_LINKING__
#  endif
#  if !(__KERNEL_FEATURES__ & KERNEL_FEATURE_GSPLATS)
#    undef __GSPLATS__
#  endif
/* BEVEL: Phase 3A begin */
#  if defined(__VOLUME__) && !defined(__DENOISING_FEATURES__)
/* Upstream `shade_volume.h` references `VolumeIntegrateState::albedo` unconditionally in
 * `volume_integrate_homogeneous`; keep `__DENOISING_FEATURES__` active whenever `__VOLUME__` is
 * enabled under selective `__KERNEL_FEATURES__` compilation. */
#    define __DENOISING_FEATURES__
#  endif
/* BEVEL: Phase 3A end */
#endif

#ifdef WITH_CYCLES_DEBUG_NAN
#  define __KERNEL_DEBUG_NAN__
#endif

/* Features that enable others */

#if defined(__SUBSURFACE__) || defined(__SHADER_RAYTRACE__)
#  define __BVH_LOCAL__
#endif

/* Feature mask for integrator states, to allocate state memory only when
 * certain features are on or off. */

struct KernelFeatureRequest {
  uint64_t on;
  uint64_t off;

  explicit KernelFeatureRequest(const uint64_t on) : on(on), off(0) {}
  KernelFeatureRequest(const uint64_t on, const uint64_t off) : on(on), off(off) {}

  bool test(const uint64_t features) const
  {
    return (features & on) && !(features & off);
  }
};

CCL_NAMESPACE_END
