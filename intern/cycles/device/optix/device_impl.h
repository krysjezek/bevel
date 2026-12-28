/* SPDX-FileCopyrightText: 2019 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2019-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#ifdef WITH_OPTIX

#  include "device/cuda/device_impl.h"
#  include "device/optix/util.h"  // IWYU pragma: keep
#  include "kernel/osl/globals.h"

#  include "util/task.h"

#include <atomic> /* BEVEL: BV-P1-2 */

CCL_NAMESPACE_BEGIN

class BVHOptiX;
/* BEVEL: BV-OPTIX-ASYNC-BVH begin */
class Geometry;
/* BEVEL: BV-OPTIX-ASYNC-BVH end */
struct KernelParamsOptiX;

/* List of OptiX program groups. */
enum {
  /* Ray generation */
  PG_RGEN_INTERSECT_CLOSEST,
  PG_RGEN_INTERSECT_SHADOW,
  PG_RGEN_INTERSECT_SUBSURFACE,
  PG_RGEN_INTERSECT_VOLUME_STACK,
  PG_RGEN_INTERSECT_DEDICATED_LIGHT,
  PG_RGEN_INTERSECT_MNEE,
  PG_RGEN_SHADE_BACKGROUND,
  PG_RGEN_SHADE_LIGHT_NEE,
  PG_RGEN_SHADE_LIGHT_FORWARD,
  PG_RGEN_SHADE_SURFACE,
  PG_RGEN_SHADE_SURFACE_RAYTRACE,
  PG_RGEN_SHADE_VOLUME,
  PG_RGEN_SHADE_VOLUME_RAY_MARCHING,
  PG_RGEN_SHADE_SHADOW,
  PG_RGEN_SHADE_DEDICATED_LIGHT,
  PG_RGEN_EVAL_DISPLACE,
  PG_RGEN_EVAL_BACKGROUND,
  PG_RGEN_EVAL_CURVE_SHADOW_TRANSPARENCY,
  PG_RGEN_INIT_FROM_CAMERA,
  PG_RGEN_EVAL_VOLUME_DENSITY,

  /* Miss */
  PG_MISS,

  /* Hit */
  PG_HITD, /* Default hit group. */
  PG_HITS, /* __SHADOW_RECORD_ALL__ hit group. */
  PG_HITL, /* __BVH_LOCAL__ hit group (only used for triangles). */
  PG_HITV, /* __VOLUME__ hit group. */
  PG_HITD_MOTION,
  PG_HITS_MOTION,
  PG_HITL_MOTION,
  PG_HITV_MOTION,
  PG_HITD_CURVE_LINEAR,
  PG_HITS_CURVE_LINEAR,
  PG_HITV_CURVE_LINEAR,
  PG_HITL_CURVE_LINEAR,
  PG_HITD_CURVE_LINEAR_MOTION,
  PG_HITS_CURVE_LINEAR_MOTION,
  PG_HITV_CURVE_LINEAR_MOTION,
  PG_HITL_CURVE_LINEAR_MOTION,
  PG_HITD_CURVE_RIBBON,
  PG_HITS_CURVE_RIBBON,
  PG_HITV_CURVE_RIBBON,
  PG_HITL_CURVE_RIBBON,
  PG_HITD_POINTCLOUD,
  PG_HITS_POINTCLOUD,
  PG_HITV_POINTCLOUD,
  PG_HITL_POINTCLOUD,

  /* Callable */
  PG_CALL_SVM_AO,
  PG_CALL_SVM_BEVEL,

  NUM_PROGRAM_GROUPS
};

static const int MISS_PROGRAM_GROUP_OFFSET = PG_MISS;
static const int NUM_MISS_PROGRAM_GROUPS = 1;
static const int HIT_PROGAM_GROUP_OFFSET = PG_HITD;
static const int NUM_HIT_PROGRAM_GROUPS = 24;
static const int CALLABLE_PROGRAM_GROUPS_BASE = PG_CALL_SVM_AO;
static const int NUM_CALLABLE_PROGRAM_GROUPS = 2;

/* List of OptiX pipelines. */
enum { PIP_SHADE, PIP_INTERSECT, NUM_PIPELINES };

/* A single shader binding table entry. */
struct SbtRecord {
  char header[OPTIX_SBT_RECORD_HEADER_SIZE];
};

class OptiXDevice : public CUDADevice {
 public:
  OptixDeviceContext context = nullptr;

  OptixModule optix_module = nullptr;
  OptixModule mnee_module = nullptr;
  OptixModule shader_raytrace_module = nullptr;
  OptixModule builtin_modules[4] = {};
  OptixPipeline pipelines[NUM_PIPELINES] = {};
  OptixProgramGroup groups[NUM_PROGRAM_GROUPS] = {};
  OptixPipelineCompileOptions pipeline_options = {};

#  ifdef WITH_OSL
  OSLGlobals osl_globals;
  vector<OptixModule> osl_modules;
  vector<OptixProgramGroup> osl_groups;
  OptixModule osl_camera_module = nullptr;
  OptixModule osl_shadow_module = nullptr;
  OptixModule osl_shadow_curve_module = nullptr;
  OptixModule osl_volume_module = nullptr;
  device_vector<uint8_t> osl_colorsystem;
#  endif

  device_vector<SbtRecord> sbt_data;
  device_only_memory<KernelParamsOptiX> launch_params;
  /* BEVEL: BV-OPTIX-HW-TRACE begin */
  /* Dedicated single-GAS, triangle-only subsurface BLAS pipeline (P14-C): isolates
   * `OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS` from `PIP_INTERSECT` so primary/shadow rays
   * keep pure `ALLOW_SINGLE_LEVEL_INSTANCING` while non-motion-blur SSS runs direct BLAS. */
  enum {
    BEVEL_SUB_PG_RGEN = 0,
    BEVEL_SUB_PG_MISS = 1,
    BEVEL_SUB_PG_HITL = 2,
    BEVEL_SUB_NUM_PROGRAM_GROUPS = 3,
  };
  enum {
    BEVEL_SUB_SBT_RGEN_OFFSET = 0,
    BEVEL_SUB_SBT_MISS_OFFSET = 1,
    BEVEL_SUB_SBT_HIT_OFFSET = 2,
    BEVEL_SUB_SBT_HIT_COUNT = 3,
    BEVEL_SUB_SBT_NUM_RECORDS = 5,
  };
  OptixModule bevel_subsurface_blas_module_ = nullptr;
  OptixProgramGroup bevel_subsurface_blas_groups_[BEVEL_SUB_NUM_PROGRAM_GROUPS] = {};
  OptixPipeline bevel_subsurface_blas_pipeline_ = nullptr;
  device_vector<SbtRecord> bevel_subsurface_blas_sbt_;
  device_vector<uint64_t> bevel_object_blas_handle;
  uint32_t bevel_optix_flags_ = 0;
  bool bevel_has_vis_mask_fallback_ = false;
  bool bevel_object_blas_valid_ = false;
  bool bevel_all_meshes_have_direct_blas_ = false;
  /* BEVEL: BV-OPTIX-HW-TRACE end */
  /* BEVEL: BV-B10-3 begin */
  /* The loaded pipeline uses the Bevel variant modules; launches pass only the stock launch
   * parameters otherwise (OptiX rejects a size larger than the modules declare). */
  bool bevel_variant_pipeline_ = false;
  /* BEVEL: P15-B3b begin */
  /* True when the loaded Bevel OptiX modules bound `data.integrator.transparent_shadows = 0` at
   * compile time (zero referenced transparent, volume, glass-shadow, or cutout shaders). */
  bool bevel_bound_transparent_shadows_zero_ = false;
  /* BEVEL: P15-B3b end */
  size_t bevel_launch_params_size() const;
  /* BEVEL: BV-B10-3 end */

 private:
  OptixTraversableHandle tlas_handle = 0;
  vector<unique_ptr<device_only_memory<char>>> delayed_free_bvh_memory;
  thread_mutex delayed_free_bvh_mutex;
  /* BEVEL: BV-OPTIX-ASYNC-BVH begin */
  thread_mutex bvh_build_mutex_;
  std::atomic<bool> bevel_async_bvh_ = false;
  unsigned int compute_geom_build_flags(const Geometry *geom) const;
  bool bevel_async_bvh_active() const;
  /* BEVEL: BV-OPTIX-ASYNC-BVH end */

 public:
  OptiXDevice(const DeviceInfo &info, Stats &stats, Profiler &profiler, bool headless);
  ~OptiXDevice() override;

  BVHLayoutMask get_bvh_layout_mask(uint64_t kernel_features) const override;

  string compile_kernel_get_common_cflags(uint64_t kernel_features);

  void create_optix_module(TaskPool &pool,
                           OptixModuleCompileOptions &module_options,
                           string &ptx_data,
                           OptixModule &module,
                           OptixResult &failure_reason);
  /* BEVEL: BV-OPTIX-HW-TRACE begin */
  void create_optix_module(TaskPool &pool,
                           const OptixModuleCompileOptions &module_options,
                           const OptixPipelineCompileOptions &pipe_options,
                           const string &ptx_data,
                           OptixModule &module,
                           OptixResult &failure_reason);
  void bevel_destroy_subsurface_blas_pipeline();
  void bevel_update_optix_hw_trace_params();
  /* BEVEL: BV-OPTIX-HW-TRACE end */

  bool load_kernels(uint64_t kernel_features) override;

  bool load_osl_kernels() override;

  bool build_optix_bvh(BVHOptiX *bvh,
                       OptixBuildOperation operation,
                       const OptixBuildInput &build_input,
                       uint16_t num_motion_steps);

  void build_bvh(BVH *bvh, Progress &progress, bool refit) override;

  void release_bvh(BVH *bvh) override;
  void free_bvh_memory_delayed();

  /* BEVEL: BV-B9-1 begin */
  void bevel_flush_delayed_frees() override;
  /* BEVEL: BV-B9-1 end */

  /* BEVEL: BV-P1-2 begin */
  std::atomic<bool> bevel_async_launch_params_ = false;
  void set_bevel_async_launch_params(bool enabled) override
  {
    bevel_async_launch_params_.store(enabled, std::memory_order_relaxed);
  }
  bool bevel_async_launch_params() const
  {
    return bevel_async_launch_params_.load(std::memory_order_relaxed);
  }
  /* BEVEL: BV-P1-2 end */

  /* BEVEL: BV-OPTIX-ASYNC-BVH begin */
  void set_bevel_async_bvh(bool enabled) override
  {
    bevel_async_bvh_.store(enabled, std::memory_order_relaxed);
  }
  bool bevel_build_bvh_batch(const vector<BVH *> &bvhs,
                             const vector<bool> &refits,
                             Progress &progress) override;
  /* BEVEL: BV-OPTIX-ASYNC-BVH end */

  void const_copy_to(const char *name, void *host, const size_t size) override;

  void update_launch_params(const size_t offset, void *data, const size_t data_size);

  unique_ptr<DeviceQueue> gpu_queue_create() override;

  OSLGlobals *get_cpu_osl_memory() override;
};

CCL_NAMESPACE_END

#endif /* WITH_OPTIX */
