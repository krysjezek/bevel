/* SPDX-FileCopyrightText: 2019 NVIDIA Corporation
 * SPDX-FileCopyrightText: 2019-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#ifdef WITH_OPTIX

#  include "device/optix/device_impl.h"
#  include "device/optix/queue.h"

#  include "bvh/bvh.h"
#  include "bvh/optix.h"

#  include "scene/hair.h"
#  include "scene/mesh.h"
#  include "scene/object.h"
#  include "scene/pointcloud.h"
#  include "scene/scene.h"
/* BEVEL: BV-OPTIX-OPAQUE begin */
#  include "scene/shader.h"
/* BEVEL: BV-OPTIX-OPAQUE end */

#  include "util/algorithm.h"
/* BEVEL: BV-OPTIX-ASYNC-BVH begin */
#  include "util/aligned_malloc.h"
/* BEVEL: BV-OPTIX-ASYNC-BVH end */
#  include "util/debug.h"
#  include "util/log.h"
#  include "util/path.h"
#  include "util/progress.h"
#  include "util/task.h"
#  include "util/time.h"

/* BEVEL: BV-OPTIX-ASYNC-BVH begin */
#  include <cstdlib>
#  include <utility>
/* BEVEL: BV-OPTIX-ASYNC-BVH end */

#  define __KERNEL_OPTIX__
#  include "kernel/device/optix/globals.h"
/* BEVEL: BV-OPTIX-HW-TRACE begin */
#  include "device/optix/bevel_optix_hw_trace.h"
/* BEVEL: BV-OPTIX-HW-TRACE end */

CCL_NAMESPACE_BEGIN

/* BEVEL: BV-OPTIX-HW-TRACE begin */
static bool bevel_optix_hw_trace_disabled_by_env()
{
  return bevel_optix_hw_trace_env_value_disabled(std::getenv("BEVEL_DISABLE_OPTIX_HW_TRACE"));
}
/* BEVEL: BV-OPTIX-HW-TRACE end */

/* BEVEL: P15-B3b begin */
#  if OPTIX_ABI_VERSION >= 55
static constexpr bool bevel_optix_payload_word_valid(const unsigned int s)
{
  const bool caller_w = (s & OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE) != 0u;
  const bool caller_r = (s & OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_READ) != 0u;
  const bool shader_w = (s & (OPTIX_PAYLOAD_SEMANTICS_IS_WRITE |
                              OPTIX_PAYLOAD_SEMANTICS_AH_WRITE |
                              OPTIX_PAYLOAD_SEMANTICS_CH_WRITE |
                              OPTIX_PAYLOAD_SEMANTICS_MS_WRITE)) != 0u;
  const bool shader_r = (s & (OPTIX_PAYLOAD_SEMANTICS_IS_READ |
                              OPTIX_PAYLOAD_SEMANTICS_AH_READ |
                              OPTIX_PAYLOAD_SEMANTICS_CH_READ |
                              OPTIX_PAYLOAD_SEMANTICS_MS_READ)) != 0u;
  return (caller_w && shader_r) || (shader_w && (caller_r || shader_r));
}
#  endif
/* BEVEL: P15-B3b end */

static void execute_optix_task(TaskPool &pool, OptixTask task, OptixResult &failure_reason)
{
  OptixTask additional_tasks[16];
  unsigned int num_additional_tasks = 0;

  const OptixResult result = optixTaskExecute(task, additional_tasks, 16, &num_additional_tasks);
  if (result == OPTIX_SUCCESS) {
    for (unsigned int i = 0; i < num_additional_tasks; ++i) {
      pool.push([&pool, additional_task = additional_tasks[i], &failure_reason] {
        execute_optix_task(pool, additional_task, failure_reason);
      });
    }
  }
  else {
    failure_reason = result;
  }
}

OptiXDevice::OptiXDevice(const DeviceInfo &info, Stats &stats, Profiler &profiler, bool headless)
    : CUDADevice(info, stats, profiler, headless),
#  ifdef WITH_OSL
      osl_colorsystem(this, "osl_colorsystem", MEM_READ_ONLY),
#  endif
      sbt_data(this, "__sbt", MEM_READ_ONLY),
      launch_params(this, "kernel_params", false),
      /* BEVEL: BV-OPTIX-HW-TRACE begin */
      bevel_subsurface_blas_sbt_(this, "__bevel_sub_sbt", MEM_READ_ONLY),
      bevel_object_blas_handle(this, "bevel_object_blas_handle", MEM_READ_ONLY)
      /* BEVEL: BV-OPTIX-HW-TRACE end */
{
  /* Make the CUDA context current. */
  if (!cuContext) {
    /* Do not initialize if CUDA context creation failed already. */
    return;
  }
  const CUDAContextScope scope(this);

  /* Create OptiX context for this device. */
  OptixDeviceContextOptions options = {};
  options.logCallbackLevel = 4; /* Fatal = 1, Error = 2, Warning = 3, Print = 4. */
  options.logCallbackFunction = [](unsigned int level, const char *, const char *message, void *) {
    switch (level) {
      case 1:
        LOG_FATAL << message;
        break;
      case 2:
        LOG_ERROR << message;
        break;
      case 3:
        LOG_WARNING << message;
        break;
      case 4:
        LOG_DEBUG << message;
        break;
      default:
        break;
    }
  };
  if (DebugFlags().optix.use_debug) {
    LOG_INFO << "Using OptiX debug mode.";
    options.validationMode = OPTIX_DEVICE_CONTEXT_VALIDATION_MODE_ALL;
  }
  optix_assert(optixDeviceContextCreate(cuContext, &options, &context));
  optix_assert(optixDeviceContextSetLogCallback(
      context, options.logCallbackFunction, options.logCallbackData, options.logCallbackLevel));

  unsigned int rtcore_version = 0;
  optix_assert(optixDeviceContextGetProperty(
      context, OPTIX_DEVICE_PROPERTY_RTCORE_VERSION, &rtcore_version, sizeof(rtcore_version)));
  this->info.use_hardware_raytracing = rtcore_version > 0;

  /* Fix weird compiler bug that assigns wrong size. */
  launch_params.data_elements = sizeof(KernelParamsOptiX);

  /* Allocate launch parameter buffer memory on device. */
  launch_params.alloc_to_device(1);
}

OptiXDevice::~OptiXDevice()
{
  /* BEVEL: BV-SPEC-PREFETCH begin */
  /* Join any in-flight CUDA spec prefetch worker before tearing down OptiX/CUDA state. */
  bevel_cancel_spec_prefetch();
  /* BEVEL: BV-SPEC-PREFETCH end */

  /* Make CUDA context current. */
  const CUDAContextScope scope(this);

  free_bvh_memory_delayed();

  sbt_data.free();
  /* BEVEL: BV-OPTIX-HW-TRACE begin */
  bevel_destroy_subsurface_blas_pipeline();
  bevel_subsurface_blas_sbt_.free();
  bevel_object_blas_handle.free();
  /* BEVEL: BV-OPTIX-HW-TRACE end */
  image_info.free();
  launch_params.free();

  /* Unload modules. */
  if (optix_module != nullptr) {
    optixModuleDestroy(optix_module);
  }
  if (mnee_module != nullptr) {
    optixModuleDestroy(mnee_module);
  }
  if (shader_raytrace_module != nullptr) {
    optixModuleDestroy(shader_raytrace_module);
  }
  for (OptixModule &builtin_module : builtin_modules) {
    if (builtin_module != nullptr) {
      optixModuleDestroy(builtin_module);
      builtin_module = nullptr;
    }
  }
  for (int i = 0; i < NUM_PIPELINES; ++i) {
    if (pipelines[i] != nullptr) {
      optixPipelineDestroy(pipelines[i]);
    }
  }
  for (int i = 0; i < NUM_PROGRAM_GROUPS; ++i) {
    if (groups[i] != nullptr) {
      optixProgramGroupDestroy(groups[i]);
    }
  }

#  ifdef WITH_OSL
  if (osl_camera_module != nullptr) {
    optixModuleDestroy(osl_camera_module);
  }
  if (osl_shadow_module != nullptr) {
    optixModuleDestroy(osl_shadow_module);
  }
  if (osl_shadow_curve_module != nullptr) {
    optixModuleDestroy(osl_shadow_curve_module);
  }
  if (osl_volume_module != nullptr) {
    optixModuleDestroy(osl_volume_module);
  }
  for (const OptixModule &module : osl_modules) {
    if (module != nullptr) {
      optixModuleDestroy(module);
    }
  }
  for (const OptixProgramGroup &group : osl_groups) {
    if (group != nullptr) {
      optixProgramGroupDestroy(group);
    }
  }
  osl_colorsystem.free();
#  endif

  optixDeviceContextDestroy(context);
}

unique_ptr<DeviceQueue> OptiXDevice::gpu_queue_create()
{
  return make_unique<OptiXDeviceQueue>(this);
}

BVHLayoutMask OptiXDevice::get_bvh_layout_mask(const uint64_t /*kernel_features*/) const
{
  /* OptiX has its own internal acceleration structure format. */
  return BVH_LAYOUT_OPTIX;
}

static string get_optix_include_dir()
{
  const char *env_dir = getenv("OPTIX_ROOT_DIR");
  const char *default_dir = CYCLES_RUNTIME_OPTIX_ROOT_DIR;

  if (env_dir && env_dir[0]) {
    const string env_include_dir = path_join(env_dir, "include");
    return env_include_dir;
  }
  if (default_dir[0]) {
    const string default_include_dir = path_join(default_dir, "include");
    return default_include_dir;
  }

  return string();
}

string OptiXDevice::compile_kernel_get_common_cflags(const uint64_t kernel_features)
{
  string common_cflags = CUDADevice::compile_kernel_get_common_cflags(kernel_features);

  /* Add OptiX SDK include directory to include paths. */
  common_cflags += string_printf(" -I\"%s\"", get_optix_include_dir().c_str());

  /* Specialization for shader ray-tracing. */
  if (kernel_features & KERNEL_FEATURE_NODE_RAYTRACE) {
    common_cflags += " --keep-device-functions";
  }

  return common_cflags;
}

void OptiXDevice::create_optix_module(TaskPool &pool,
                                      OptixModuleCompileOptions &module_options,
                                      string &ptx_data,
                                      OptixModule &module,
                                      OptixResult &result)
{
  create_optix_module(pool, module_options, pipeline_options, ptx_data, module, result);
}

/* BEVEL: BV-OPTIX-HW-TRACE begin */
void OptiXDevice::create_optix_module(TaskPool &pool,
                                      const OptixModuleCompileOptions &module_options,
                                      const OptixPipelineCompileOptions &pipe_options,
                                      const string &ptx_data,
                                      OptixModule &module,
                                      OptixResult &result)
{
  OptixTask task = nullptr;
  result = optixModuleCreateWithTasks(context,
                                      &module_options,
                                      &pipe_options,
                                      ptx_data.data(),
                                      ptx_data.size(),
                                      nullptr,
                                      nullptr,
                                      &module,
                                      &task);
  if (result == OPTIX_SUCCESS) {
    pool.push([&pool, task, &result] { execute_optix_task(pool, task, result); });
  }
}

void OptiXDevice::bevel_destroy_subsurface_blas_pipeline()
{
  if (bevel_subsurface_blas_pipeline_ != nullptr) {
    optixPipelineDestroy(bevel_subsurface_blas_pipeline_);
    bevel_subsurface_blas_pipeline_ = nullptr;
  }
  for (int i = 0; i < BEVEL_SUB_NUM_PROGRAM_GROUPS; ++i) {
    if (bevel_subsurface_blas_groups_[i] != nullptr) {
      optixProgramGroupDestroy(bevel_subsurface_blas_groups_[i]);
      bevel_subsurface_blas_groups_[i] = nullptr;
    }
  }
  if (bevel_subsurface_blas_module_ != nullptr) {
    optixModuleDestroy(bevel_subsurface_blas_module_);
    bevel_subsurface_blas_module_ = nullptr;
  }
}

void OptiXDevice::bevel_update_optix_hw_trace_params()
{
  const bool hw_trace_disabled = bevel_optix_hw_trace_disabled_by_env();
  const bool sub_blas_active = (bevel_subsurface_blas_pipeline_ != nullptr) &&
                               (bevel_subsurface_blas_sbt_.device_pointer != 0) &&
                               bevel_all_meshes_have_direct_blas_ && !hw_trace_disabled;
  const bool main_allow_single_gas =
      (pipeline_options.traversableGraphFlags == OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY) ||
      ((pipeline_options.traversableGraphFlags &
        OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS) != 0);
  const bool allow_single_gas = main_allow_single_gas || sub_blas_active;

  bevel_optix_flags_ = bevel_optix_compute_flags(
      bevel_has_vis_mask_fallback_,
      bevel_object_blas_valid_ && (bevel_object_blas_handle.device_pointer != 0),
      allow_single_gas,
      hw_trace_disabled);
  if (hw_trace_disabled) {
    bevel_optix_flags_ |= BEVEL_OPTIX_FLAG_HW_TRACE_DISABLED;
  }
  else if (sub_blas_active &&
           (bevel_optix_flags_ & BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED) != 0u)
  {
    bevel_optix_flags_ |= BEVEL_OPTIX_FLAG_SUBSURFACE_SINGLE_GAS;
  }

  if (bevel_variant_pipeline_ && launch_params.device_pointer != 0) {
    uint64_t blas_ptr = (bevel_optix_flags_ & BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED) ?
                            static_cast<uint64_t>(bevel_object_blas_handle.device_pointer) :
                            0ULL;
    uint32_t optix_pad = 0u;
    update_launch_params(
        offsetof(KernelParamsOptiX, bevel_object_blas_handle), &blas_ptr, sizeof(blas_ptr));
    update_launch_params(offsetof(KernelParamsOptiX, bevel_optix_flags),
                         &bevel_optix_flags_,
                         sizeof(bevel_optix_flags_));
    update_launch_params(
        offsetof(KernelParamsOptiX, bevel_optix_pad), &optix_pad, sizeof(optix_pad));
  }
}
/* BEVEL: BV-OPTIX-HW-TRACE end */

/* Add hit and miss programs to the pipeline group, which are needed by shader raytrace and MNEE
 * and live in a separate OptiX module. */
static void add_hit_miss_program_groups(const OptixProgramGroup *groups,
                                        vector<OptixProgramGroup> &pipeline_groups)
{
  if (groups[PG_MISS] != nullptr) {
    pipeline_groups.push_back(groups[PG_MISS]);
  }

  for (int i = HIT_PROGAM_GROUP_OFFSET; i < HIT_PROGAM_GROUP_OFFSET + NUM_HIT_PROGRAM_GROUPS; i++)
  {
    if (groups[i] != nullptr) {
      pipeline_groups.push_back(groups[i]);
    }
  }
}

/* Compute required stack size for hit programs, which are needed by shader raytrace and MNEE
 * and live in a separate OptiX module. */
static unsigned int hit_program_continuation_stack_size(const OptixStackSizes *stack_size)
{
  unsigned int trace_css = 0;
  for (int i = HIT_PROGAM_GROUP_OFFSET; i < HIT_PROGAM_GROUP_OFFSET + NUM_HIT_PROGRAM_GROUPS; i++)
  {
    trace_css = std::max(trace_css, stack_size[i].cssCH);
    trace_css = std::max(trace_css, stack_size[i].cssIS + stack_size[i].cssAH);
  }
  return trace_css;
}

/* BEVEL: BV-B10-3 begin */
size_t OptiXDevice::bevel_launch_params_size() const
{
  /* The stock modules declare `kernel_params` up to the last stock member, `osl_colorsystem`
   * (kernel/device/optix/globals.h); the Bevel arrays follow it only in the variant. */
  static_assert(sizeof(KernelParamsOptiX) % alignof(KernelParamsOptiX) == 0);
  const size_t stock_size = align_up(offsetof(KernelParamsOptiX, osl_colorsystem) +
                                         sizeof(void *),
                                     alignof(KernelParamsOptiX));
  assert(stock_size <= sizeof(KernelParamsOptiX));
  return bevel_variant_pipeline_ ? sizeof(KernelParamsOptiX) : stock_size;
}
/* BEVEL: BV-B10-3 end */

bool OptiXDevice::load_kernels(const uint64_t kernel_features)
{
  if (have_error()) {
    /* Abort early if context creation failed already. */
    return false;
  }

#  ifdef WITH_OSL
  const bool use_osl_shading = (kernel_features & KERNEL_FEATURE_OSL_SHADING);
  const bool use_osl_camera = (kernel_features & KERNEL_FEATURE_OSL_CAMERA);
  const bool use_osl_volume = use_osl_shading && (kernel_features & KERNEL_FEATURE_VOLUME);
#  else
  const bool use_osl_shading = false;
  const bool use_osl_camera = false;
#  endif
  const bool use_shader_raytrace = (kernel_features & KERNEL_FEATURE_NODE_RAYTRACE);
  const bool use_mnee = (kernel_features & KERNEL_FEATURE_MNEE);

  /* Skip creating OptiX module if only doing denoising. */
  const bool need_optix_kernels = (kernel_features &
                                   (KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_BAKING));

  /* Detect existence of OptiX kernel and SDK here early. So we can error out
   * before compiling the CUDA kernels, to avoid failing right after when
   * compiling the OptiX kernel. */
  string suffix = use_osl_shading ? "_osl" : "";
  /* BEVEL: BV-B10-3 begin */
  /* Bevel kernel variant (never with OSL shading or OSL camera: the policies turn Bevel kernel
   * features off). */
  const bool bevel_variant = !use_osl_shading && !use_osl_camera &&
                             (kernel_features & KERNEL_FEATURE_BEVEL_VARIANT_MASK) != 0;
  const string bevel_suffix = bevel_variant ? "_bevel" : "";
  suffix += bevel_suffix;
  /* `bevel_variant_pipeline_` is set once the pipelines exist. */
  const double bevel_load_t0 = time_dt();
  /* BEVEL: BV-B10-3 end */
  string ptx_filename;
  if (need_optix_kernels) {
    ptx_filename = path_get("lib/kernel_optix" + suffix + ".ptx.zst");
    if (use_adaptive_compilation() || path_file_size(ptx_filename) == -1) {
      std::string optix_include_dir = get_optix_include_dir();
      if (optix_include_dir.empty()) {
        set_error(
            "Unable to compile OptiX kernels at runtime. Set OPTIX_ROOT_DIR environment variable "
            "to a directory containing the OptiX SDK.");
        return false;
      }
      if (!path_is_directory(optix_include_dir)) {
        set_error(string_printf(
            "OptiX headers not found at %s, unable to compile OptiX kernels at runtime. Install "
            "OptiX SDK in the specified location, or set OPTIX_ROOT_DIR environment variable to a "
            "directory containing the OptiX SDK.",
            optix_include_dir.c_str()));
        return false;
      }
    }
  }

  /* Load CUDA modules because we need some of the utility kernels. */
  if (!CUDADevice::load_kernels(kernel_features)) {
    return false;
  }

  if (!need_optix_kernels) {
    return true;
  }

  const CUDAContextScope scope(this);

  /* Unload existing OptiX module and pipelines first. */
  if (optix_module != nullptr) {
    optixModuleDestroy(optix_module);
    optix_module = nullptr;
  }
  if (mnee_module != nullptr) {
    optixModuleDestroy(mnee_module);
    mnee_module = nullptr;
  }
  if (shader_raytrace_module != nullptr) {
    optixModuleDestroy(shader_raytrace_module);
    shader_raytrace_module = nullptr;
  }
  for (OptixModule &builtin_module : builtin_modules) {
    if (builtin_module != nullptr) {
      optixModuleDestroy(builtin_module);
      builtin_module = nullptr;
    }
  }
  for (int i = 0; i < NUM_PIPELINES; ++i) {
    if (pipelines[i] != nullptr) {
      optixPipelineDestroy(pipelines[i]);
      pipelines[i] = nullptr;
    }
  }
  /* BEVEL: BV-B10-3 begin */
  bevel_variant_pipeline_ = false;
  /* BEVEL: P15-B3b begin */
  bevel_bound_transparent_shadows_zero_ = false;
  /* BEVEL: P15-B3b end */
  /* BEVEL: BV-OPTIX-HW-TRACE begin */
  bevel_destroy_subsurface_blas_pipeline();
  /* BEVEL: BV-OPTIX-HW-TRACE end */
  /* BEVEL: BV-B10-3 end */
  for (int i = 0; i < NUM_PROGRAM_GROUPS; ++i) {
    if (groups[i] != nullptr) {
      optixProgramGroupDestroy(groups[i]);
      groups[i] = nullptr;
    }
  }

#  ifdef WITH_OSL
  if (osl_camera_module != nullptr) {
    optixModuleDestroy(osl_camera_module);
    osl_camera_module = nullptr;
  }
  if (osl_shadow_module != nullptr) {
    optixModuleDestroy(osl_shadow_module);
    osl_shadow_module = nullptr;
  }
  if (osl_shadow_curve_module != nullptr) {
    optixModuleDestroy(osl_shadow_curve_module);
    osl_shadow_curve_module = nullptr;
  }
  if (osl_volume_module != nullptr) {
    optixModuleDestroy(osl_volume_module);
    osl_volume_module = nullptr;
  }

  /* Recreating base OptiX module invalidates all OSL modules too, since they link against it. */
  for (const OptixModule &module : osl_modules) {
    if (module != nullptr) {
      optixModuleDestroy(module);
    }
  }
  osl_modules.clear();

  for (const OptixProgramGroup &group : osl_groups) {
    if (group != nullptr) {
      optixProgramGroupDestroy(group);
    }
  }
  osl_groups.clear();
#  endif

  OptixModuleCompileOptions module_options = {};
  module_options.maxRegisterCount = 0; /* Do not set an explicit register limit. */

  if (DebugFlags().optix.use_debug) {
    module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_0;
    module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_FULL;
  }
  else {
    module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
    module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;
  }

  module_options.boundValues = nullptr;
  module_options.numBoundValues = 0;
  module_options.payloadTypes = nullptr;
  module_options.numPayloadTypes = 0;

  /* BEVEL: P14-D2 / P15-B3b begin */
  /* Compile-time constant folding via `OptixModuleCompileBoundValueEntry` (Bevel variant only).
   * Invariance audit:
   * - `data.kernel_features` is NOT bound because `bevel_cutout_device.cpp` mutates
   *   CUTOUT/GLASS_SHADOW and `path_trace.cpp` (G-buffer pre-pass) clears/restores feature bits
   *   post-`load_kernels()` without reloading OptiX pipelines.
   * - `data.integrator.transparent_shadows` IS bound to `0` iff
   *   `(kernel_features & (KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_VOLUME |
   *     KERNEL_FEATURE_BEVEL_GLASS_SHADOW | KERNEL_FEATURE_BEVEL_CUTOUT)) == 0ULL`:
   *   `ShaderManager::get_kernel_features()` sets `KERNEL_FEATURE_TRANSPARENT` for every
   *   referenced transparent or arch-glass shader and `KERNEL_FEATURE_VOLUME` for every referenced
   *   volume shader, so zero referenced shaders can have `SD_HAS_TRANSPARENT_SHADOW`.
   *   `OptiXDevice::const_copy_to("data", ...)` also pins the OptiX `launch_params` slot to `0`
   *   so transient writes from unreferenced `scene->default_volume` in `ShaderManager` /
   *   Lookdev Clay never mismatch the bound value under OptiX validation mode.
   * - `bevel_optix_flags` is NOT bound because `build_bvh()` / `release_bvh()` mutate it.
   * - The remaining fields below are strictly guaranteed `0` whenever their gating feature bit is
   *   clear in `kernel_features` (enabling the feature changes `kernel_features` and reloads
   *   kernels). */
#  if OPTIX_ABI_VERSION >= 55
  static constexpr int kBevelOptixBoundZero = 0;
  OptixModuleCompileBoundValueEntry bevel_bound_values[6] = {};
  unsigned int num_bevel_bound_values = 0;
  bool bind_transparent_shadows_zero = false;
  if (bevel_variant) {
    auto add_zero_bound_int = [&](const size_t offset, const char *annotation) {
      OptixModuleCompileBoundValueEntry &entry = bevel_bound_values[num_bevel_bound_values++];
      entry.pipelineParamOffsetInBytes = offset;
      entry.sizeInBytes = sizeof(int);
      entry.boundValuePtr = &kBevelOptixBoundZero;
      entry.annotation = annotation;
    };
    if ((kernel_features & KERNEL_FEATURE_MNEE) == 0ULL) {
      add_zero_bound_int(offsetof(KernelParamsOptiX, data) + offsetof(KernelData, integrator) +
                             offsetof(KernelIntegrator, use_caustics),
                         "data.integrator.use_caustics=0");
    }
    if ((kernel_features & KERNEL_FEATURE_VOLUME) == 0ULL) {
      add_zero_bound_int(offsetof(KernelParamsOptiX, data) + offsetof(KernelData, integrator) +
                             offsetof(KernelIntegrator, use_volumes),
                         "data.integrator.use_volumes=0");
    }
    if ((kernel_features & KERNEL_FEATURE_SHADOW_CATCHER) == 0ULL) {
      add_zero_bound_int(offsetof(KernelParamsOptiX, data) + offsetof(KernelData, integrator) +
                             offsetof(KernelIntegrator, has_shadow_catcher),
                         "data.integrator.has_shadow_catcher=0");
    }
    if ((kernel_features & KERNEL_FEATURE_PATH_GUIDING) == 0ULL) {
      add_zero_bound_int(offsetof(KernelParamsOptiX, data) + offsetof(KernelData, integrator) +
                             offsetof(KernelIntegrator, use_guiding),
                         "data.integrator.use_guiding=0");
      add_zero_bound_int(offsetof(KernelParamsOptiX, data) + offsetof(KernelData, integrator) +
                             offsetof(KernelIntegrator, train_guiding),
                         "data.integrator.train_guiding=0");
    }
    if ((kernel_features & (KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_VOLUME |
                            KERNEL_FEATURE_BEVEL_GLASS_SHADOW | KERNEL_FEATURE_BEVEL_CUTOUT)) ==
        0ULL)
    {
      add_zero_bound_int(offsetof(KernelParamsOptiX, data) + offsetof(KernelData, integrator) +
                             offsetof(KernelIntegrator, transparent_shadows),
                         "data.integrator.transparent_shadows=0");
      bind_transparent_shadows_zero = true;
    }
    if (num_bevel_bound_values > 0) {
      module_options.boundValues = bevel_bound_values;
      module_options.numBoundValues = num_bevel_bound_values;
    }
  }

  /* Explicit per-ray-type `OptixPayloadType` semantics (Bevel pipelines ONLY; Stock keeps
   * legacy `pipeline_options.numPayloadValues = 8` and `numPayloadTypes = 0`):
   *   ID_0 (`Closest`, 8 words): `PG_HITD*`, `PG_HITV*`, `PG_MISS` — `p0..p3,p5` have no caller
   *     write or AH/IS access (dead on `optixTraverse`); `p6,p7` (`ray*`) are `CALLER_WRITE |
   *     AH_READ` only (dead after AH, never preserved into CH/MS or back to caller).
   *   ID_1 (`ShadowAll`, 5 words): `PG_HITS*` — compacted from 8 RW words to 5 read-only words
   *     (`p0,p1=&payload`, `p2,p3=ray`, `p4=ray_visibility`), zero caller read / AH write / CH/MS.
   *   ID_2 (`Local`, 8 words): `PG_HITL*` & `bevel_subsurface_blas_module_` — 7 of 8 words are
   *     pure `CALLER_WRITE | AH_READ`, only `p5` has `AH_WRITE | CALLER_READ`, zero CH/MS/IS. */
  static constexpr unsigned int kBevelPayloadSemanticsClosest[8] = {
      /* p0: isect.t (CH/MS out) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_READ | OPTIX_PAYLOAD_SEMANTICS_CH_WRITE |
          OPTIX_PAYLOAD_SEMANTICS_MS_WRITE,
      /* p1: isect.u (CH out) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_READ | OPTIX_PAYLOAD_SEMANTICS_CH_WRITE,
      /* p2: isect.v (CH out) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_READ | OPTIX_PAYLOAD_SEMANTICS_CH_WRITE,
      /* p3: isect.prim (CH out) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_READ | OPTIX_PAYLOAD_SEMANTICS_CH_WRITE,
      /* p4: visibility (IS/AH in) / isect.object (CH out) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_READ_WRITE | OPTIX_PAYLOAD_SEMANTICS_IS_READ |
          OPTIX_PAYLOAD_SEMANTICS_AH_READ | OPTIX_PAYLOAD_SEMANTICS_CH_WRITE,
      /* p5: isect.type (CH/MS out) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_READ | OPTIX_PAYLOAD_SEMANTICS_CH_WRITE |
          OPTIX_PAYLOAD_SEMANTICS_MS_WRITE,
      /* p6: ray ptr lo (AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ,
      /* p7: ray ptr hi (AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ,
  };
  static constexpr unsigned int kBevelPayloadSemanticsShadowAll[5] = {
      /* p0: payload ptr lo (AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ,
      /* p1: payload ptr hi (AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ,
      /* p2: ray ptr lo (AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ,
      /* p3: ray ptr hi (AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ,
      /* p4: ray_visibility (IS/AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_IS_READ |
          OPTIX_PAYLOAD_SEMANTICS_AH_READ,
  };
  static constexpr unsigned int kBevelPayloadSemanticsLocal[8] = {
      /* p0: lcg_state ptr lo (AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ,
      /* p1: lcg_state ptr hi (AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ,
      /* p2: local_isect ptr lo (AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ,
      /* p3: local_isect ptr hi (AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ,
      /* p4: packed local_object (AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ,
      /* p5: packed max_hits (AH in) / hit flag when max_hits == 0 (AH out) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_READ_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ_WRITE,
      /* p6: ray ptr lo (AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ,
      /* p7: ray ptr hi (AH in only) */
      OPTIX_PAYLOAD_SEMANTICS_TRACE_CALLER_WRITE | OPTIX_PAYLOAD_SEMANTICS_AH_READ,
  };
  static_assert(bevel_optix_payload_word_valid(kBevelPayloadSemanticsClosest[0]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsClosest[1]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsClosest[2]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsClosest[3]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsClosest[4]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsClosest[5]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsClosest[6]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsClosest[7]),
                "Closest payload semantics must have writer and downstream reader per word");
  static_assert(bevel_optix_payload_word_valid(kBevelPayloadSemanticsShadowAll[0]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsShadowAll[1]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsShadowAll[2]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsShadowAll[3]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsShadowAll[4]),
                "ShadowAll payload semantics must have writer and downstream reader per word");
  static_assert(bevel_optix_payload_word_valid(kBevelPayloadSemanticsLocal[0]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsLocal[1]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsLocal[2]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsLocal[3]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsLocal[4]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsLocal[5]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsLocal[6]) &&
                    bevel_optix_payload_word_valid(kBevelPayloadSemanticsLocal[7]),
                "Local payload semantics must have writer and downstream reader per word");
  static const OptixPayloadType kBevelPayloadTypes[3] = {
      {8u, kBevelPayloadSemanticsClosest},
      {5u, kBevelPayloadSemanticsShadowAll},
      {8u, kBevelPayloadSemanticsLocal},
  };
  const bool use_bevel_payload_types = bevel_variant;
  if (use_bevel_payload_types) {
    module_options.numPayloadTypes = 3;
    module_options.payloadTypes = kBevelPayloadTypes;
  }
#  else
  const bool bind_transparent_shadows_zero = false;
  const bool use_bevel_payload_types = false;
#  endif
  /* BEVEL: P14-D2 / P15-B3b end */

  /* Default to no motion blur and two-level graph, since it is the fastest option. */
  pipeline_options.usesMotionBlur = false;
  pipeline_options.traversableGraphFlags =
      OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING;
  /* BEVEL: P15-B3b begin */
  pipeline_options.numPayloadValues = use_bevel_payload_types ? 0 : 8;
  /* BEVEL: P15-B3b end */
  pipeline_options.numAttributeValues = 2; /* u, v */
  pipeline_options.exceptionFlags = OPTIX_EXCEPTION_FLAG_NONE;
  pipeline_options.pipelineLaunchParamsVariableName = "kernel_params"; /* See globals.h */

  pipeline_options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
  if (kernel_features & KERNEL_FEATURE_HAIR_THICK) {
    pipeline_options.usesPrimitiveTypeFlags |= OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_LINEAR |
                                               OPTIX_PRIMITIVE_TYPE_FLAGS_ROUND_CATMULLROM;
  }
  if (kernel_features & (KERNEL_FEATURE_HAIR_RIBBON | KERNEL_FEATURE_POINTCLOUD)) {
    pipeline_options.usesPrimitiveTypeFlags |= OPTIX_PRIMITIVE_TYPE_FLAGS_CUSTOM;
  }

  /* Keep track of whether motion blur is enabled, so to enable/disable motion in BVH builds
   * This is necessary since objects may be reported to have motion if the Vector pass is
   * active, but may still need to be rendered without motion blur if that isn't active as well. */
  if (kernel_features & KERNEL_FEATURE_OBJECT_MOTION) {
    pipeline_options.usesMotionBlur = true;
    /* Motion blur can insert motion transforms into the traversal graph.
     * It is no longer a two-level graph then, so need to set flags to allow any configuration. */
    pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_ANY;
  }
  /* BEVEL: BV-OPTIX-HW-TRACE begin */
  /* Keep pure OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_LEVEL_INSTANCING on `PIP_INTERSECT` when
   * motion blur is off so primary/shadow rays retain specialized two-level IAS->GAS hardware
   * traversal. For non-motion-blur SSS scenes without volumes, compile a tiny parallel single-GAS,
   * triangle-only module (`bevel_subsurface_blas_module_`) and 3-group pipeline (`P14-C`) so
   * `DEVICE_KERNEL_INTEGRATOR_INTERSECT_SUBSURFACE` gets full direct-BLAS traversal with zero
   * penalty to `PIP_INTERSECT`. */
  const bool build_subsurface_blas_pipeline = bevel_optix_use_subsurface_blas_pipeline(
      bevel_variant,
      pipeline_options.usesMotionBlur != 0,
      (kernel_features & KERNEL_FEATURE_SUBSURFACE) != 0ULL,
      /*all_meshes_have_direct_blas=*/true,
      bevel_optix_hw_trace_disabled_by_env(),
      (kernel_features & KERNEL_FEATURE_VOLUME) != 0ULL);
  OptixPipelineCompileOptions sub_pipeline_options = pipeline_options;
  if (build_subsurface_blas_pipeline) {
    sub_pipeline_options.traversableGraphFlags = OPTIX_TRAVERSABLE_GRAPH_FLAG_ALLOW_SINGLE_GAS;
    sub_pipeline_options.usesPrimitiveTypeFlags = OPTIX_PRIMITIVE_TYPE_FLAGS_TRIANGLE;
  }
  /* BEVEL: BV-OPTIX-HW-TRACE end */

  { /* Load and compile PTX modules with OptiX kernels.
     * All in one TaskPool so the OptiX driver can compile them concurrently. */
    string base_ptx_data;
    if (use_adaptive_compilation() || path_file_size(ptx_filename) == -1) {
      string cflags = compile_kernel_get_common_cflags(kernel_features);
      ptx_filename = compile_kernel(cflags, ("kernel" + suffix).c_str(), true);
    }
    LOG_INFO << "OptiX: Loading module from " << ptx_filename;
    if (ptx_filename.empty() || !path_read_compressed_text(ptx_filename, base_ptx_data)) {
      set_error(string_printf("Failed to load OptiX kernel from '%s'", ptx_filename.c_str()));
      return false;
    }

    auto load_optional_module = [this, &kernel_features](const string &name,
                                                         string &ptx_data) -> bool {
      string filename = path_get("lib/" + name + ".ptx.zst");
      if (use_adaptive_compilation() || path_file_size(filename) == -1) {
        /* Map kernel_optix_foo.ptx to kernel_foo.cu. */
        const char *suffix = "_optix";
        string source_name = name;
        const size_t optix_pos = source_name.find(suffix);
        if (optix_pos != string::npos) {
          source_name.erase(optix_pos, strlen(suffix));
        }

        /* Runtime compile. */
        const string cflags = compile_kernel_get_common_cflags(kernel_features);
        filename = compile_kernel(cflags, source_name.c_str(), true);
      }
      LOG_INFO << "OptiX: Loading optional module from " << filename;
      if (filename.empty() || !path_read_compressed_text(filename, ptx_data)) {
        set_error(string_printf("Failed to load OptiX kernel from '%s'", filename.c_str()));
        return false;
      }
      return true;
    };

    string mnee_ptx_data;
    if (use_mnee &&
        !load_optional_module(use_osl_shading ? "kernel_optix_osl_mnee" :
                                                "kernel_optix_mnee" + bevel_suffix,
                              mnee_ptx_data))
    {
      return false;
    }
    string shader_raytrace_ptx_data;
    if (use_shader_raytrace &&
        !load_optional_module(use_osl_shading ? "kernel_optix_osl_shader_raytrace" :
                                                "kernel_optix_shader_raytrace" + bevel_suffix,
                              shader_raytrace_ptx_data))
    {
      return false;
    }
#  ifdef WITH_OSL
    string osl_camera_ptx_data;
    if (use_osl_camera && !load_optional_module("kernel_optix_osl_camera", osl_camera_ptx_data)) {
      return false;
    }
    string osl_shadow_ptx_data;
    if (use_osl_shading && !load_optional_module("kernel_optix_osl_shadow", osl_shadow_ptx_data)) {
      return false;
    }
    string osl_shadow_curve_ptx_data;
    if (use_osl_shading &&
        !load_optional_module("kernel_optix_osl_shadow_curve", osl_shadow_curve_ptx_data))
    {
      return false;
    }
    string osl_volume_ptx_data;
    if (use_osl_volume && !load_optional_module("kernel_optix_osl_volume", osl_volume_ptx_data)) {
      return false;
    }
#  endif

    TaskPool pool;
    OptixResult base_result = OPTIX_SUCCESS;
    OptixResult mnee_result = OPTIX_SUCCESS;
    OptixResult shader_raytrace_result = OPTIX_SUCCESS;
    /* BEVEL: BV-OPTIX-HW-TRACE begin */
    OptixResult sub_blas_result = OPTIX_SUCCESS;
    /* BEVEL: BV-OPTIX-HW-TRACE end */
#  ifdef WITH_OSL
    OptixResult osl_camera_result = OPTIX_SUCCESS;
    OptixResult osl_shadow_result = OPTIX_SUCCESS;
    OptixResult osl_shadow_curve_result = OPTIX_SUCCESS;
    OptixResult osl_volume_result = OPTIX_SUCCESS;
#  endif

    const scoped_timer load_module_timer;
    LOG_INFO << "OptiX: Creating modules.";
    create_optix_module(pool, module_options, base_ptx_data, optix_module, base_result);
    /* BEVEL: BV-OPTIX-HW-TRACE begin */
    if (build_subsurface_blas_pipeline) {
      create_optix_module(pool,
                          module_options,
                          sub_pipeline_options,
                          base_ptx_data,
                          bevel_subsurface_blas_module_,
                          sub_blas_result);
    }
    /* BEVEL: BV-OPTIX-HW-TRACE end */
    if (use_mnee) {
      create_optix_module(pool, module_options, mnee_ptx_data, mnee_module, mnee_result);
    }
    if (use_shader_raytrace) {
      create_optix_module(pool,
                          module_options,
                          shader_raytrace_ptx_data,
                          shader_raytrace_module,
                          shader_raytrace_result);
    }
#  ifdef WITH_OSL
    if (use_osl_shading) {
      create_optix_module(
          pool, module_options, osl_shadow_ptx_data, osl_shadow_module, osl_shadow_result);
      create_optix_module(pool,
                          module_options,
                          osl_shadow_curve_ptx_data,
                          osl_shadow_curve_module,
                          osl_shadow_curve_result);
    }
    if (use_osl_camera) {
      create_optix_module(
          pool, module_options, osl_camera_ptx_data, osl_camera_module, osl_camera_result);
    }
    if (use_osl_volume) {
      create_optix_module(
          pool, module_options, osl_volume_ptx_data, osl_volume_module, osl_volume_result);
    }
#  endif
    pool.wait_work();
    LOG_INFO << "OptiX: modules created in " << load_module_timer.get_time() << " seconds.";

    if (base_result != OPTIX_SUCCESS) {
      set_error(string_printf("Failed to load OptiX kernel from '%s' (%s)",
                              ptx_filename.c_str(),
                              optixGetErrorName(base_result)));
      return false;
    }
    if (mnee_result != OPTIX_SUCCESS) {
      set_error(
          string_printf("Failed to load OptiX MNEE kernel (%s)", optixGetErrorName(mnee_result)));
      return false;
    }
    if (shader_raytrace_result != OPTIX_SUCCESS) {
      set_error(string_printf("Failed to load OptiX shader ray-tracing kernel (%s)",
                              optixGetErrorName(shader_raytrace_result)));
      return false;
    }
    /* BEVEL: BV-OPTIX-HW-TRACE begin */
    if (build_subsurface_blas_pipeline && sub_blas_result != OPTIX_SUCCESS) {
      LOG_WARNING << "OptiX: Failed to create dedicated subsurface BLAS module ("
                  << optixGetErrorName(sub_blas_result) << "); falling back to PIP_INTERSECT.";
      if (bevel_subsurface_blas_module_ != nullptr) {
        optixModuleDestroy(bevel_subsurface_blas_module_);
        bevel_subsurface_blas_module_ = nullptr;
      }
    }
    /* BEVEL: BV-OPTIX-HW-TRACE end */
#  ifdef WITH_OSL
    if (osl_camera_result != OPTIX_SUCCESS) {
      set_error(string_printf("Failed to load OptiX OSL camera kernel (%s)",
                              optixGetErrorName(osl_camera_result)));
      return false;
    }
    if (osl_shadow_result != OPTIX_SUCCESS) {
      set_error(string_printf("Failed to load OptiX OSL shadow kernel (%s)",
                              optixGetErrorName(osl_shadow_result)));
      return false;
    }
    if (osl_shadow_curve_result != OPTIX_SUCCESS) {
      set_error(string_printf("Failed to load OptiX OSL shadow curve kernel (%s)",
                              optixGetErrorName(osl_shadow_curve_result)));
      return false;
    }
    if (osl_volume_result != OPTIX_SUCCESS) {
      set_error(string_printf("Failed to load OptiX OSL volume kernel (%s)",
                              optixGetErrorName(osl_volume_result)));
      return false;
    }
#  endif
  }

  /* Create program groups. */
  OptixProgramGroupDesc group_descs[NUM_PROGRAM_GROUPS] = {};
  OptixProgramGroupOptions group_options = {}; /* There are no options currently. */
  group_descs[PG_RGEN_INTERSECT_CLOSEST].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
  group_descs[PG_RGEN_INTERSECT_CLOSEST].raygen.module = optix_module;
  group_descs[PG_RGEN_INTERSECT_CLOSEST].raygen.entryFunctionName =
      "__raygen__kernel_optix_integrator_intersect_closest";
  group_descs[PG_RGEN_INTERSECT_SHADOW].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
  group_descs[PG_RGEN_INTERSECT_SHADOW].raygen.module = optix_module;
  group_descs[PG_RGEN_INTERSECT_SHADOW].raygen.entryFunctionName =
      "__raygen__kernel_optix_integrator_intersect_shadow";
  group_descs[PG_RGEN_INTERSECT_SUBSURFACE].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
  group_descs[PG_RGEN_INTERSECT_SUBSURFACE].raygen.module = optix_module;
  group_descs[PG_RGEN_INTERSECT_SUBSURFACE].raygen.entryFunctionName =
      "__raygen__kernel_optix_integrator_intersect_subsurface";
  group_descs[PG_RGEN_INTERSECT_VOLUME_STACK].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
  group_descs[PG_RGEN_INTERSECT_VOLUME_STACK].raygen.module = optix_module;
  group_descs[PG_RGEN_INTERSECT_VOLUME_STACK].raygen.entryFunctionName =
      "__raygen__kernel_optix_integrator_intersect_volume_stack";
  group_descs[PG_RGEN_INTERSECT_DEDICATED_LIGHT].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
  group_descs[PG_RGEN_INTERSECT_DEDICATED_LIGHT].raygen.module = optix_module;
  group_descs[PG_RGEN_INTERSECT_DEDICATED_LIGHT].raygen.entryFunctionName =
      "__raygen__kernel_optix_integrator_intersect_dedicated_light";
  group_descs[PG_MISS].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
  group_descs[PG_MISS].miss.module = optix_module;
  group_descs[PG_MISS].miss.entryFunctionName = "__miss__kernel_optix_miss";
  group_descs[PG_HITD].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
  group_descs[PG_HITD].hitgroup.moduleCH = optix_module;
  group_descs[PG_HITD].hitgroup.entryFunctionNameCH = "__closesthit__kernel_optix_hit";
  group_descs[PG_HITD].hitgroup.moduleAH = optix_module;
  group_descs[PG_HITD].hitgroup.entryFunctionNameAH = "__anyhit__kernel_optix_visibility_test";
  group_descs[PG_HITS].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
  group_descs[PG_HITS].hitgroup.moduleAH = optix_module;
  group_descs[PG_HITS].hitgroup.entryFunctionNameAH = "__anyhit__kernel_optix_shadow_all_hit";
  group_descs[PG_HITV].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
  group_descs[PG_HITV].hitgroup.moduleCH = optix_module;
  group_descs[PG_HITV].hitgroup.entryFunctionNameCH = "__closesthit__kernel_optix_hit";
  group_descs[PG_HITV].hitgroup.moduleAH = optix_module;
  group_descs[PG_HITV].hitgroup.entryFunctionNameAH = "__anyhit__kernel_optix_volume_test";

  OptixProgramGroupDesc ignore_desc = {};
  ignore_desc.kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
  ignore_desc.hitgroup.moduleCH = optix_module;
  ignore_desc.hitgroup.entryFunctionNameCH = "__closesthit__kernel_optix_ignore";
  ignore_desc.hitgroup.moduleAH = optix_module;
  ignore_desc.hitgroup.entryFunctionNameAH = "__anyhit__kernel_optix_ignore";

  if (kernel_features & KERNEL_FEATURE_HAIR_THICK) {
    /* Built-in thick curve intersection. Built-in IS modules do not declare `kernel_params`, so
     * strip `boundValues` before querying them, while keeping `payloadTypes` so `__intersection__is`
     * matches the hit-group program group payload types on OptiX ABI >= 55. */
    OptixModuleCompileOptions builtin_module_options = module_options;
    builtin_module_options.boundValues = nullptr;
    builtin_module_options.numBoundValues = 0;

    OptixBuiltinISOptions builtin_options = {};
    builtin_options.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_ROUND_CATMULLROM;
    builtin_options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE |
                                 OPTIX_BUILD_FLAG_ALLOW_COMPACTION | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    builtin_options.curveEndcapFlags = OPTIX_CURVE_ENDCAP_DEFAULT; /* Disable end-caps. */
    builtin_options.usesMotionBlur = false;

    optix_assert(optixBuiltinISModuleGet(
        context, &builtin_module_options, &pipeline_options, &builtin_options, &builtin_modules[0]));

    group_descs[PG_HITD].hitgroup.moduleIS = builtin_modules[0];
    group_descs[PG_HITD].hitgroup.entryFunctionNameIS = nullptr;
    group_descs[PG_HITS].hitgroup.moduleIS = builtin_modules[0];
    group_descs[PG_HITS].hitgroup.entryFunctionNameIS = nullptr;

    if (pipeline_options.usesMotionBlur) {
      builtin_options.usesMotionBlur = true;

      optix_assert(optixBuiltinISModuleGet(context,
                                           &builtin_module_options,
                                           &pipeline_options,
                                           &builtin_options,
                                           &builtin_modules[1]));

      group_descs[PG_HITD_MOTION] = group_descs[PG_HITD];
      group_descs[PG_HITD_MOTION].hitgroup.moduleIS = builtin_modules[1];
      group_descs[PG_HITS_MOTION] = group_descs[PG_HITS];
      group_descs[PG_HITS_MOTION].hitgroup.moduleIS = builtin_modules[1];
    }

    builtin_options.builtinISModuleType = OPTIX_PRIMITIVE_TYPE_ROUND_LINEAR;
    builtin_options.usesMotionBlur = false;

    optix_assert(optixBuiltinISModuleGet(
        context, &builtin_module_options, &pipeline_options, &builtin_options, &builtin_modules[2]));

    group_descs[PG_HITD_CURVE_LINEAR] = group_descs[PG_HITD];
    group_descs[PG_HITD_CURVE_LINEAR].hitgroup.moduleIS = builtin_modules[2];
    group_descs[PG_HITS_CURVE_LINEAR] = group_descs[PG_HITS];
    group_descs[PG_HITS_CURVE_LINEAR].hitgroup.moduleIS = builtin_modules[2];
    group_descs[PG_HITV_CURVE_LINEAR] = ignore_desc;
    group_descs[PG_HITL_CURVE_LINEAR] = ignore_desc;

    if (pipeline_options.usesMotionBlur) {
      builtin_options.usesMotionBlur = true;

      optix_assert(optixBuiltinISModuleGet(context,
                                           &builtin_module_options,
                                           &pipeline_options,
                                           &builtin_options,
                                           &builtin_modules[3]));

      group_descs[PG_HITD_CURVE_LINEAR_MOTION] = group_descs[PG_HITD_CURVE_LINEAR];
      group_descs[PG_HITD_CURVE_LINEAR_MOTION].hitgroup.moduleIS = builtin_modules[3];
      group_descs[PG_HITS_CURVE_LINEAR_MOTION] = group_descs[PG_HITS_CURVE_LINEAR];
      group_descs[PG_HITS_CURVE_LINEAR_MOTION].hitgroup.moduleIS = builtin_modules[3];
      group_descs[PG_HITV_CURVE_LINEAR_MOTION] = ignore_desc;
      group_descs[PG_HITL_CURVE_LINEAR_MOTION] = ignore_desc;
    }
  }
  if (kernel_features & KERNEL_FEATURE_HAIR_RIBBON) {
    /* Custom ribbon intersection. */
    group_descs[PG_HITD_CURVE_RIBBON] = group_descs[PG_HITD];
    group_descs[PG_HITD_CURVE_RIBBON].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    group_descs[PG_HITD_CURVE_RIBBON].hitgroup.moduleIS = optix_module;
    group_descs[PG_HITD_CURVE_RIBBON].hitgroup.entryFunctionNameIS =
        "__intersection__curve_ribbon";
    group_descs[PG_HITS_CURVE_RIBBON] = group_descs[PG_HITS];
    group_descs[PG_HITS_CURVE_RIBBON].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    group_descs[PG_HITS_CURVE_RIBBON].hitgroup.moduleIS = optix_module;
    group_descs[PG_HITS_CURVE_RIBBON].hitgroup.entryFunctionNameIS =
        "__intersection__curve_ribbon";
    group_descs[PG_HITV_CURVE_RIBBON] = ignore_desc;
    group_descs[PG_HITL_CURVE_RIBBON] = ignore_desc;
  }

  if (kernel_features & KERNEL_FEATURE_POINTCLOUD) {
    group_descs[PG_HITD_POINTCLOUD] = group_descs[PG_HITD];
    group_descs[PG_HITD_POINTCLOUD].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    group_descs[PG_HITD_POINTCLOUD].hitgroup.moduleIS = optix_module;
    group_descs[PG_HITD_POINTCLOUD].hitgroup.entryFunctionNameIS = "__intersection__point";
    group_descs[PG_HITS_POINTCLOUD] = group_descs[PG_HITS];
    group_descs[PG_HITS_POINTCLOUD].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    group_descs[PG_HITS_POINTCLOUD].hitgroup.moduleIS = optix_module;
    group_descs[PG_HITS_POINTCLOUD].hitgroup.entryFunctionNameIS = "__intersection__point";
    group_descs[PG_HITV_POINTCLOUD] = ignore_desc;
    group_descs[PG_HITL_POINTCLOUD] = ignore_desc;
  }

  /* Add hit group for local intersections. */
  if (kernel_features & (KERNEL_FEATURE_SUBSURFACE | KERNEL_FEATURE_NODE_RAYTRACE)) {
    group_descs[PG_HITL].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    group_descs[PG_HITL].hitgroup.moduleAH = optix_module;
    group_descs[PG_HITL].hitgroup.entryFunctionNameAH = "__anyhit__kernel_optix_local_hit";
  }

  /* Shader ray-tracing replaces some functions with direct callables. */
  if (use_shader_raytrace) {
    group_descs[PG_RGEN_SHADE_SURFACE_RAYTRACE].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_SHADE_SURFACE_RAYTRACE].raygen.module = shader_raytrace_module;
    group_descs[PG_RGEN_SHADE_SURFACE_RAYTRACE].raygen.entryFunctionName =
        "__raygen__kernel_optix_integrator_shade_surface_raytrace";

    /* Kernels with OSL shading support are built without SVM, so can skip those direct callables
     * there. */
    if (!use_osl_shading) {
      group_descs[PG_CALL_SVM_AO].kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
      group_descs[PG_CALL_SVM_AO].callables.moduleDC = shader_raytrace_module;
      group_descs[PG_CALL_SVM_AO].callables.entryFunctionNameDC = "__direct_callable__svm_node_ao";
      group_descs[PG_CALL_SVM_BEVEL].kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
      group_descs[PG_CALL_SVM_BEVEL].callables.moduleDC = shader_raytrace_module;
      group_descs[PG_CALL_SVM_BEVEL].callables.entryFunctionNameDC =
          "__direct_callable__svm_node_bevel";
    }
  }

  if (use_mnee) {
    group_descs[PG_RGEN_INTERSECT_MNEE].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_INTERSECT_MNEE].raygen.module = mnee_module;
    group_descs[PG_RGEN_INTERSECT_MNEE].raygen.entryFunctionName =
        "__raygen__kernel_optix_integrator_intersect_mnee";
  }

#  ifdef WITH_OSL
  /* OSL uses direct callables to execute, so shading needs to be done in OptiX if OSL is used. */
  if (use_osl_shading) {
    group_descs[PG_RGEN_SHADE_BACKGROUND].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_SHADE_BACKGROUND].raygen.module = optix_module;
    group_descs[PG_RGEN_SHADE_BACKGROUND].raygen.entryFunctionName =
        "__raygen__kernel_optix_integrator_shade_background";
    group_descs[PG_RGEN_SHADE_LIGHT_NEE].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_SHADE_LIGHT_NEE].raygen.module = optix_module;
    group_descs[PG_RGEN_SHADE_LIGHT_NEE].raygen.entryFunctionName =
        "__raygen__kernel_optix_integrator_shade_light_nee";
    group_descs[PG_RGEN_SHADE_LIGHT_FORWARD].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_SHADE_LIGHT_FORWARD].raygen.module = optix_module;
    group_descs[PG_RGEN_SHADE_LIGHT_FORWARD].raygen.entryFunctionName =
        "__raygen__kernel_optix_integrator_shade_light_forward";
    group_descs[PG_RGEN_SHADE_SURFACE].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_SHADE_SURFACE].raygen.module = optix_module;
    group_descs[PG_RGEN_SHADE_SURFACE].raygen.entryFunctionName =
        "__raygen__kernel_optix_integrator_shade_surface";
    if (use_osl_volume) {
      group_descs[PG_RGEN_SHADE_VOLUME].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
      group_descs[PG_RGEN_SHADE_VOLUME].raygen.module = osl_volume_module;
      group_descs[PG_RGEN_SHADE_VOLUME].raygen.entryFunctionName =
          "__raygen__kernel_optix_integrator_shade_volume";
      group_descs[PG_RGEN_SHADE_VOLUME_RAY_MARCHING].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
      group_descs[PG_RGEN_SHADE_VOLUME_RAY_MARCHING].raygen.module = osl_volume_module;
      group_descs[PG_RGEN_SHADE_VOLUME_RAY_MARCHING].raygen.entryFunctionName =
          "__raygen__kernel_optix_integrator_shade_volume_ray_marching";
    }
    group_descs[PG_RGEN_SHADE_SHADOW].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_SHADE_SHADOW].raygen.module = osl_shadow_module;
    group_descs[PG_RGEN_SHADE_SHADOW].raygen.entryFunctionName =
        "__raygen__kernel_optix_integrator_shade_shadow";
    group_descs[PG_RGEN_SHADE_DEDICATED_LIGHT].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_SHADE_DEDICATED_LIGHT].raygen.module = optix_module;
    group_descs[PG_RGEN_SHADE_DEDICATED_LIGHT].raygen.entryFunctionName =
        "__raygen__kernel_optix_integrator_shade_dedicated_light";
    group_descs[PG_RGEN_EVAL_DISPLACE].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_EVAL_DISPLACE].raygen.module = optix_module;
    group_descs[PG_RGEN_EVAL_DISPLACE].raygen.entryFunctionName =
        "__raygen__kernel_optix_shader_eval_displace";
    group_descs[PG_RGEN_EVAL_BACKGROUND].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_EVAL_BACKGROUND].raygen.module = optix_module;
    group_descs[PG_RGEN_EVAL_BACKGROUND].raygen.entryFunctionName =
        "__raygen__kernel_optix_shader_eval_background";
    group_descs[PG_RGEN_EVAL_CURVE_SHADOW_TRANSPARENCY].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_EVAL_CURVE_SHADOW_TRANSPARENCY].raygen.module = osl_shadow_curve_module;
    group_descs[PG_RGEN_EVAL_CURVE_SHADOW_TRANSPARENCY].raygen.entryFunctionName =
        "__raygen__kernel_optix_shader_eval_curve_shadow_transparency";
    group_descs[PG_RGEN_EVAL_VOLUME_DENSITY].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_EVAL_VOLUME_DENSITY].raygen.module = optix_module;
    group_descs[PG_RGEN_EVAL_VOLUME_DENSITY].raygen.entryFunctionName =
        "__raygen__kernel_optix_shader_eval_volume_density";
  }

  /* When using custom OSL cameras, integrator_init_from_camera is its own specialized module. */
  if (use_osl_camera) {
    group_descs[PG_RGEN_INIT_FROM_CAMERA].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    group_descs[PG_RGEN_INIT_FROM_CAMERA].raygen.module = osl_camera_module;
    group_descs[PG_RGEN_INIT_FROM_CAMERA].raygen.entryFunctionName =
        "__raygen__kernel_optix_integrator_init_from_camera";
  }
#  endif

#  if OPTIX_ABI_VERSION >= 55
  /* BEVEL: P15-B3b begin */
  if (use_bevel_payload_types) {
    for (int i = 0; i < NUM_PROGRAM_GROUPS; ++i) {
      OptixProgramGroupOptions pg_options = {};
      if (group_descs[i].kind == OPTIX_PROGRAM_GROUP_KIND_MISS) {
        pg_options.payloadType = &kBevelPayloadTypes[0];
      }
      else if (group_descs[i].kind == OPTIX_PROGRAM_GROUP_KIND_HITGROUP) {
        if (i == PG_HITS || i == PG_HITS_MOTION || i == PG_HITS_CURVE_LINEAR ||
            i == PG_HITS_CURVE_LINEAR_MOTION || i == PG_HITS_CURVE_RIBBON ||
            i == PG_HITS_POINTCLOUD)
        {
          pg_options.payloadType = &kBevelPayloadTypes[1];
        }
        else if (i == PG_HITL || i == PG_HITL_MOTION || i == PG_HITL_CURVE_LINEAR ||
                 i == PG_HITL_CURVE_LINEAR_MOTION || i == PG_HITL_CURVE_RIBBON ||
                 i == PG_HITL_POINTCLOUD)
        {
          pg_options.payloadType = &kBevelPayloadTypes[2];
        }
        else {
          pg_options.payloadType = &kBevelPayloadTypes[0];
        }
      }
      optix_assert(optixProgramGroupCreate(
          context, &group_descs[i], 1, &pg_options, nullptr, nullptr, &groups[i]));
    }
  }
  else
  /* BEVEL: P15-B3b end */
#  endif
  {
    optix_assert(optixProgramGroupCreate(
        context, group_descs, NUM_PROGRAM_GROUPS, &group_options, nullptr, nullptr, groups));
  }

  /* Get program stack sizes. */
  auto get_pipeline_stack_size = [&](OptixPipeline pipeline,
                                     const vector<OptixProgramGroup> &pipeline_groups,
                                     unsigned int &trace_css) {
    vector<OptixStackSizes> stack_size(NUM_PROGRAM_GROUPS);
    for (int i = 0; i < NUM_PROGRAM_GROUPS; ++i) {
      /* Only groups that are part of the pipeline, otherwise this is an error. */
      if (groups[i] != nullptr &&
          std::find(pipeline_groups.begin(), pipeline_groups.end(), groups[i]) !=
              pipeline_groups.end())
      {
        optix_assert(optixProgramGroupGetStackSize(groups[i], &stack_size[i], pipeline));
      }
    }

    /* Calculate maximum trace continuation stack size. */
    trace_css = hit_program_continuation_stack_size(stack_size.data());

    return stack_size;
  };

  /* Set up SBT, which in this case is used only to select between different programs. */
  sbt_data.alloc(NUM_PROGRAM_GROUPS);
  memset(sbt_data.host_pointer, 0, sizeof(SbtRecord) * NUM_PROGRAM_GROUPS);
  for (int i = 0; i < NUM_PROGRAM_GROUPS; ++i) {
    if (groups[i] != nullptr) {
      optix_assert(optixSbtRecordPackHeader(groups[i], &sbt_data[i]));
    }
  }
  sbt_data.copy_to_device(); /* Upload SBT to device. */

  OptixPipelineLinkOptions link_options = {};
  link_options.maxTraceDepth = 1;

  if (use_osl_shading || use_osl_camera) {
    /* OSL kernels will be (re)created on by OSL manager. */
  }
  else if (use_shader_raytrace || use_mnee) {
    /* Create shader ray-tracing and MNEE pipeline. */
    vector<OptixProgramGroup> pipeline_groups;
    pipeline_groups.reserve(NUM_PROGRAM_GROUPS);
    if (use_shader_raytrace) {
      pipeline_groups.push_back(groups[PG_RGEN_SHADE_SURFACE_RAYTRACE]);
      pipeline_groups.push_back(groups[PG_CALL_SVM_AO]);
      pipeline_groups.push_back(groups[PG_CALL_SVM_BEVEL]);
    }
    if (use_mnee) {
      pipeline_groups.push_back(groups[PG_RGEN_INTERSECT_MNEE]);
    }
    add_hit_miss_program_groups(groups, pipeline_groups);

    /* BEVEL: P0-OPTIX-OSL-LOG begin */
    char log[4096] = {};
    size_t log_size = sizeof(log);
    const OptixResult pip_res = optixPipelineCreate(context,
                                                    &pipeline_options,
                                                    &link_options,
                                                    pipeline_groups.data(),
                                                    pipeline_groups.size(),
                                                    log,
                                                    &log_size,
                                                    &pipelines[PIP_SHADE]);
    if (pip_res != OPTIX_SUCCESS && log_size > 1) {
      log[sizeof(log) - 1] = '\0';
      LOG_ERROR << "OptiX pipeline link log: " << log;
    }
    optix_assert(pip_res);
    /* BEVEL: P0-OPTIX-OSL-LOG end */

    unsigned int trace_css;
    vector<OptixStackSizes> stack_size = get_pipeline_stack_size(
        pipelines[PIP_SHADE], pipeline_groups, trace_css);

    /* Combine ray generation and trace continuation stack size. */
    const unsigned int css = std::max(stack_size[PG_RGEN_SHADE_SURFACE_RAYTRACE].cssRG,
                                      stack_size[PG_RGEN_INTERSECT_MNEE].cssRG) +
                             link_options.maxTraceDepth * trace_css;
    const unsigned int dss = std::max(stack_size[PG_CALL_SVM_AO].dssDC,
                                      stack_size[PG_CALL_SVM_BEVEL].dssDC);

    /* Set stack size depending on pipeline options. */
    optix_assert(optixPipelineSetStackSize(
        pipelines[PIP_SHADE], 0, dss, css, pipeline_options.usesMotionBlur ? 3 : 2));
  }

  { /* Create intersection-only pipeline. */
    vector<OptixProgramGroup> pipeline_groups;
    pipeline_groups.reserve(NUM_PROGRAM_GROUPS);
    pipeline_groups.push_back(groups[PG_RGEN_INTERSECT_CLOSEST]);
    pipeline_groups.push_back(groups[PG_RGEN_INTERSECT_SHADOW]);
    pipeline_groups.push_back(groups[PG_RGEN_INTERSECT_SUBSURFACE]);
    pipeline_groups.push_back(groups[PG_RGEN_INTERSECT_VOLUME_STACK]);
    pipeline_groups.push_back(groups[PG_RGEN_INTERSECT_DEDICATED_LIGHT]);
    pipeline_groups.push_back(groups[PG_MISS]);
    pipeline_groups.push_back(groups[PG_HITD]);
    pipeline_groups.push_back(groups[PG_HITS]);
    pipeline_groups.push_back(groups[PG_HITL]);
    pipeline_groups.push_back(groups[PG_HITV]);
    if (pipeline_options.usesMotionBlur) {
      pipeline_groups.push_back(groups[PG_HITD_MOTION]);
      pipeline_groups.push_back(groups[PG_HITS_MOTION]);
    }
    if (kernel_features & KERNEL_FEATURE_HAIR_THICK) {
      pipeline_groups.push_back(groups[PG_HITD_CURVE_LINEAR]);
      pipeline_groups.push_back(groups[PG_HITS_CURVE_LINEAR]);
      if (pipeline_options.usesMotionBlur) {
        pipeline_groups.push_back(groups[PG_HITD_CURVE_LINEAR_MOTION]);
        pipeline_groups.push_back(groups[PG_HITS_CURVE_LINEAR_MOTION]);
      }
    }
    if (kernel_features & KERNEL_FEATURE_HAIR_RIBBON) {
      pipeline_groups.push_back(groups[PG_HITD_CURVE_RIBBON]);
      pipeline_groups.push_back(groups[PG_HITS_CURVE_RIBBON]);
    }
    if (kernel_features & KERNEL_FEATURE_POINTCLOUD) {
      pipeline_groups.push_back(groups[PG_HITD_POINTCLOUD]);
      pipeline_groups.push_back(groups[PG_HITS_POINTCLOUD]);
    }

    optix_assert(optixPipelineCreate(context,
                                     &pipeline_options,
                                     &link_options,
                                     pipeline_groups.data(),
                                     pipeline_groups.size(),
                                     nullptr,
                                     nullptr,
                                     &pipelines[PIP_INTERSECT]));

    unsigned int trace_css;
    vector<OptixStackSizes> stack_size = get_pipeline_stack_size(
        pipelines[PIP_INTERSECT], pipeline_groups, trace_css);

    /* Calculate continuation stack size based on the maximum of all ray generation stack sizes. */
    const unsigned int css =
        std::max(stack_size[PG_RGEN_INTERSECT_CLOSEST].cssRG,
                 std::max(stack_size[PG_RGEN_INTERSECT_SHADOW].cssRG,
                          std::max(stack_size[PG_RGEN_INTERSECT_SUBSURFACE].cssRG,
                                   stack_size[PG_RGEN_INTERSECT_VOLUME_STACK].cssRG))) +
        link_options.maxTraceDepth * trace_css;

    optix_assert(optixPipelineSetStackSize(
        pipelines[PIP_INTERSECT], 0, 0, css, pipeline_options.usesMotionBlur ? 3 : 2));
  }

  /* BEVEL: BV-OPTIX-HW-TRACE begin */
  if (build_subsurface_blas_pipeline && bevel_subsurface_blas_module_ != nullptr && !have_error())
  {
    OptixProgramGroupDesc sub_descs[BEVEL_SUB_NUM_PROGRAM_GROUPS] = {};
    sub_descs[BEVEL_SUB_PG_RGEN].kind = OPTIX_PROGRAM_GROUP_KIND_RAYGEN;
    sub_descs[BEVEL_SUB_PG_RGEN].raygen.module = bevel_subsurface_blas_module_;
    sub_descs[BEVEL_SUB_PG_RGEN].raygen.entryFunctionName =
        "__raygen__kernel_optix_integrator_intersect_subsurface";

    /* Dedicated single-GAS subsurface pipeline only executes `optixTraverse` with
     * `BEVEL_OPTIX_PAYLOAD_TYPE_LOCAL` (never invoking a miss program), so use a null miss
     * program group bound to `kBevelPayloadTypes[2]` instead of `__miss__kernel_optix_miss`. */
    sub_descs[BEVEL_SUB_PG_MISS].kind = OPTIX_PROGRAM_GROUP_KIND_MISS;
    sub_descs[BEVEL_SUB_PG_MISS].miss.module = nullptr;
    sub_descs[BEVEL_SUB_PG_MISS].miss.entryFunctionName = nullptr;

    sub_descs[BEVEL_SUB_PG_HITL].kind = OPTIX_PROGRAM_GROUP_KIND_HITGROUP;
    sub_descs[BEVEL_SUB_PG_HITL].hitgroup.moduleAH = bevel_subsurface_blas_module_;
    sub_descs[BEVEL_SUB_PG_HITL].hitgroup.entryFunctionNameAH =
        "__anyhit__kernel_optix_local_hit";

#  if OPTIX_ABI_VERSION >= 55
    /* BEVEL: P15-B3b begin */
    if (use_bevel_payload_types) {
      OptixProgramGroupOptions sub_pg_opts[BEVEL_SUB_NUM_PROGRAM_GROUPS] = {};
      sub_pg_opts[BEVEL_SUB_PG_RGEN].payloadType = nullptr;
      sub_pg_opts[BEVEL_SUB_PG_MISS].payloadType = &kBevelPayloadTypes[2];
      sub_pg_opts[BEVEL_SUB_PG_HITL].payloadType = &kBevelPayloadTypes[2];
      for (int i = 0; i < BEVEL_SUB_NUM_PROGRAM_GROUPS; ++i) {
        optix_assert(optixProgramGroupCreate(context,
                                             &sub_descs[i],
                                             1,
                                             &sub_pg_opts[i],
                                             nullptr,
                                             nullptr,
                                             &bevel_subsurface_blas_groups_[i]));
      }
    }
    else
    /* BEVEL: P15-B3b end */
#  endif
    {
      optix_assert(optixProgramGroupCreate(context,
                                           sub_descs,
                                           BEVEL_SUB_NUM_PROGRAM_GROUPS,
                                           &group_options,
                                           nullptr,
                                           nullptr,
                                           bevel_subsurface_blas_groups_));
    }

    optix_assert(optixPipelineCreate(context,
                                     &sub_pipeline_options,
                                     &link_options,
                                     bevel_subsurface_blas_groups_,
                                     BEVEL_SUB_NUM_PROGRAM_GROUPS,
                                     nullptr,
                                     nullptr,
                                     &bevel_subsurface_blas_pipeline_));

    if (!have_error() && bevel_subsurface_blas_pipeline_ != nullptr) {
      OptixStackSizes sub_stack[BEVEL_SUB_NUM_PROGRAM_GROUPS] = {};
      for (int i = 0; i < BEVEL_SUB_NUM_PROGRAM_GROUPS; ++i) {
        optix_assert(optixProgramGroupGetStackSize(
            bevel_subsurface_blas_groups_[i], &sub_stack[i], bevel_subsurface_blas_pipeline_));
      }
      const unsigned int sub_trace_css = std::max(
          sub_stack[BEVEL_SUB_PG_HITL].cssCH,
          sub_stack[BEVEL_SUB_PG_HITL].cssIS + sub_stack[BEVEL_SUB_PG_HITL].cssAH);
      const unsigned int sub_css = sub_stack[BEVEL_SUB_PG_RGEN].cssRG +
                                   link_options.maxTraceDepth * sub_trace_css;
      /* Single-GAS traversable graph depth is 1. */
      optix_assert(optixPipelineSetStackSize(bevel_subsurface_blas_pipeline_, 0, 0, sub_css, 1));

      bevel_subsurface_blas_sbt_.alloc(BEVEL_SUB_SBT_NUM_RECORDS);
      memset(bevel_subsurface_blas_sbt_.host_pointer,
             0,
             sizeof(SbtRecord) * BEVEL_SUB_SBT_NUM_RECORDS);
      optix_assert(optixSbtRecordPackHeader(
          bevel_subsurface_blas_groups_[BEVEL_SUB_PG_RGEN],
          &bevel_subsurface_blas_sbt_[BEVEL_SUB_SBT_RGEN_OFFSET]));
      optix_assert(optixSbtRecordPackHeader(
          bevel_subsurface_blas_groups_[BEVEL_SUB_PG_MISS],
          &bevel_subsurface_blas_sbt_[BEVEL_SUB_SBT_MISS_OFFSET]));
      /* Populate all 3 hitgroup slots with `PG_HITL` so `SBToffset = 0` and `SBToffset = 2` both
       * land cleanly on `__anyhit__kernel_optix_local_hit`. */
      for (int h = 0; h < BEVEL_SUB_SBT_HIT_COUNT; ++h) {
        optix_assert(optixSbtRecordPackHeader(
            bevel_subsurface_blas_groups_[BEVEL_SUB_PG_HITL],
            &bevel_subsurface_blas_sbt_[BEVEL_SUB_SBT_HIT_OFFSET + h]));
      }
      bevel_subsurface_blas_sbt_.copy_to_device();
      LOG_INFO << "OptiX: Dedicated single-GAS subsurface BLAS pipeline created (css=" << sub_css
               << " B).";
    }
    else {
      bevel_destroy_subsurface_blas_pipeline();
    }
  }
  else {
    bevel_subsurface_blas_sbt_.free();
  }
  /* BEVEL: BV-OPTIX-HW-TRACE end */

  /* BEVEL: BV-B10-3 begin */
  /* The pipelines exist now: launches pass the variant's launch-parameter size only from here.
   * With OSL shading the pipelines are the stock OSL ones (no Bevel variant). */
  bevel_variant_pipeline_ = bevel_variant && !have_error();
  /* BEVEL: P15-B3b begin */
  bevel_bound_transparent_shadows_zero_ = bevel_variant_pipeline_ && bind_transparent_shadows_zero;
  /* BEVEL: P15-B3b end */
  /* BEVEL: BV-OPTIX-HW-TRACE begin */
  bevel_update_optix_hw_trace_params();
  /* BEVEL: BV-OPTIX-HW-TRACE end */
  LOG_INFO << "Bevel kernel variant: OptiX pipeline "
           << (bevel_variant_pipeline_ ? "bevel" : "stock") << ", launch parameters "
           << bevel_launch_params_size() << " B, load_kernels " << (time_dt() - bevel_load_t0)
           << " s";
  /* BEVEL: BV-B10-3 end */
  return !have_error();
}

bool OptiXDevice::load_osl_kernels()
{
#  ifdef WITH_OSL
  if (have_error()) {
    return false;
  }

  struct OSLKernel {
    string ptx;
    ustring fused_entry;
  };

  auto get_osl_kernel = [&](const OSL::ShaderGroupRef &group) {
    if (!group) {
      return OSLKernel{};
    }
    /* Other attribute access crashes when there are no layers. */
    int num_layers = 0;
    osl_globals.ss->getattribute(group.get(), "num_layers", num_layers);
    if (num_layers == 0) {
      return OSLKernel{};
    }

    string osl_ptx;
    ustring fused_name;

    osl_globals.ss->getattribute(group.get(), "group_fused_name", fused_name);
    osl_globals.ss->getattribute(
        group.get(), "ptx_compiled_version", OSL::TypeDesc::PTR, &osl_ptx);

    int groupdata_size = 0;
    osl_globals.ss->getattribute(group.get(), "llvm_groupdata_size", groupdata_size);
    if (groupdata_size == 0) {
      // Old attribute name from our patched OSL version as fallback.
      osl_globals.ss->getattribute(group.get(), "groupdata_size", groupdata_size);
    }
    if (groupdata_size > 2048) { /* See 'group_data' array in kernel/osl/osl.h */
      set_error(
          string_printf("Requested OSL group data size (%d) is greater than the maximum "
                        "supported with OptiX (2048)",
                        groupdata_size));
      return OSLKernel{};
    }

    return OSLKernel{std::move(osl_ptx), std::move(fused_name)};
  };

  /* This has to be in the same order as the ShaderType enum, so that the index calculation in
   * osl_eval_nodes checks out */
  vector<OSLKernel> osl_kernels;
  osl_kernels.emplace_back(get_osl_kernel(osl_globals.camera_state));
  for (const OSL::ShaderGroupRef &group : osl_globals.surface_state) {
    osl_kernels.emplace_back(get_osl_kernel(group));
  }
  for (const OSL::ShaderGroupRef &group : osl_globals.volume_state) {
    osl_kernels.emplace_back(get_osl_kernel(group));
  }
  for (const OSL::ShaderGroupRef &group : osl_globals.displacement_state) {
    osl_kernels.emplace_back(get_osl_kernel(group));
  }
  for (const OSL::ShaderGroupRef &group : osl_globals.bump_state) {
    osl_kernels.emplace_back(get_osl_kernel(group));
  }

  if (have_error()) {
    return false;
  }

  const CUDAContextScope scope(this);

  if (pipelines[PIP_SHADE]) {
    optixPipelineDestroy(pipelines[PIP_SHADE]);
  }

  for (OptixModule &module : osl_modules) {
    if (module != nullptr) {
      optixModuleDestroy(module);
      module = nullptr;
    }
  }
  for (OptixProgramGroup &group : osl_groups) {
    if (group != nullptr) {
      optixProgramGroupDestroy(group);
      group = nullptr;
    }
  }

  /* We always need to reserve a spot for the camera shader group, but if it's unused
   * and there are no other shader groups, we can skip creating the pipeline. */
  if (osl_kernels.size() == 1 && osl_kernels[0].ptx.empty()) {
    return true;
  }

  OptixProgramGroupOptions group_options = {}; /* There are no options currently. */
  OptixModuleCompileOptions module_options = {};
  module_options.optLevel = OPTIX_COMPILE_OPTIMIZATION_LEVEL_3;
  module_options.debugLevel = OPTIX_COMPILE_DEBUG_LEVEL_NONE;

  /* In addition to the modules for each OSL group, we need to load our own osl_services.ptx
   * as well as the shadeops.ptx that's embedded in OSL. */
  size_t id_osl_services = osl_kernels.size();
  size_t id_osl_shadeops = osl_kernels.size() + 1;
  osl_groups.resize(osl_kernels.size() + 2);
  osl_modules.resize(osl_kernels.size() + 2);

  { /* Load and compile PTX module with OSL services. */
    string osl_services_ptx, ptx_filename = path_get("lib/kernel_optix_osl_services.ptx.zst");
    if (!path_read_compressed_text(ptx_filename, osl_services_ptx)) {
      set_error(string_printf("Failed to load OptiX OSL services kernel from '%s'",
                              ptx_filename.c_str()));
      return false;
    }

    const char *shadeops_ptx_ptr = nullptr;
    osl_globals.ss->getattribute("shadeops_cuda_ptx", OSL::TypeDesc::PTR, &shadeops_ptx_ptr);
    int shadeops_ptx_size = 0;
    osl_globals.ss->getattribute("shadeops_cuda_ptx_size", OSL::TypeDesc::INT, &shadeops_ptx_size);
    string shadeops_ptx(shadeops_ptx_ptr, shadeops_ptx_size);

    TaskPool pool;
    OptixResult services_result, shadeops_result;
    {
      const scoped_timer timer;
      LOG_INFO << "OptiX: Creating OSL services and shaderops modules.";
      create_optix_module(
          pool, module_options, osl_services_ptx, osl_modules[id_osl_services], services_result);
      create_optix_module(
          pool, module_options, shadeops_ptx, osl_modules[id_osl_shadeops], shadeops_result);
      pool.wait_work();
      LOG_INFO << "OptiX: OSL services and shaderops modules created in " << timer.get_time()
               << " seconds.";
    }

    {
      if (services_result != OPTIX_SUCCESS) {
        set_error(string_printf("Failed to load OptiX OSL services kernel from '%s' (%s)",
                                ptx_filename.c_str(),
                                optixGetErrorName(services_result)));
        return false;
      }
      OptixProgramGroupDesc group_desc = {};
      group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
      group_desc.callables.entryFunctionNameDC = "__direct_callable__dummy_services";
      group_desc.callables.moduleDC = osl_modules[id_osl_services];

      optix_assert(optixProgramGroupCreate(context,
                                           &group_desc,
                                           1,
                                           &group_options,
                                           nullptr,
                                           nullptr,
                                           &osl_groups[id_osl_services]));
    }

    {
      if (shadeops_result != OPTIX_SUCCESS) {
        set_error(string_printf("Failed to load OptiX OSL shadeops kernel (%s)",
                                optixGetErrorName(shadeops_result)));
        return false;
      }
      OptixProgramGroupDesc group_desc = {};
      group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
      group_desc.callables.entryFunctionNameDC = "__direct_callable__dummy_shadeops";
      group_desc.callables.moduleDC = osl_modules[id_osl_shadeops];

      optix_assert(optixProgramGroupCreate(context,
                                           &group_desc,
                                           1,
                                           &group_options,
                                           nullptr,
                                           nullptr,
                                           &osl_groups[id_osl_shadeops]));
    }
  }

  TaskPool pool;
  vector<OptixResult> results(osl_kernels.size(), OPTIX_SUCCESS);

  {
    const scoped_timer timer;
    LOG_INFO << "OptiX: Creating OSL kernel modules.";
    for (size_t i = 0; i < osl_kernels.size(); ++i) {
      if (osl_kernels[i].ptx.empty()) {
        continue;
      }
      create_optix_module(pool, module_options, osl_kernels[i].ptx, osl_modules[i], results[i]);
    }
    pool.wait_work();
    LOG_INFO << "OptiX: OSL kernel modules created in " << timer.get_time() << " seconds.";
  }

  for (size_t i = 0; i < osl_kernels.size(); ++i) {
    if (osl_kernels[i].ptx.empty()) {
      continue;
    }

    if (results[i] != OPTIX_SUCCESS) {
      set_error(string_printf("Failed to load OptiX OSL kernel for %s (%s)",
                              osl_kernels[i].fused_entry.c_str(),
                              optixGetErrorName(results[i])));
      return false;
    }

    OptixProgramGroupDesc group_desc = {};
    group_desc.kind = OPTIX_PROGRAM_GROUP_KIND_CALLABLES;
    group_desc.callables.entryFunctionNameDC = osl_kernels[i].fused_entry.c_str();
    group_desc.callables.moduleDC = osl_modules[i];

    optix_assert(optixProgramGroupCreate(
        context, &group_desc, 1, &group_options, nullptr, nullptr, &osl_groups[i]));
  }

  /* Update SBT with new entries. */
  sbt_data.alloc(NUM_PROGRAM_GROUPS + osl_groups.size());
  for (int i = 0; i < NUM_PROGRAM_GROUPS; ++i) {
    if (groups[i] != nullptr) {
      optix_assert(optixSbtRecordPackHeader(groups[i], &sbt_data[i]));
    }
  }
  for (size_t i = 0; i < osl_groups.size(); ++i) {
    if (osl_groups[i] != nullptr) {
      optix_assert(optixSbtRecordPackHeader(osl_groups[i], &sbt_data[NUM_PROGRAM_GROUPS + i]));
    }
    else {
      /* Default to "__direct_callable__dummy_services", so that OSL evaluation for empty
       * materials has direct callables to call and does not crash. */
      optix_assert(optixSbtRecordPackHeader(osl_groups[id_osl_services],
                                            &sbt_data[NUM_PROGRAM_GROUPS + i]));
    }
  }
  sbt_data.copy_to_device(); /* Upload updated SBT to device. */

  OptixPipelineLinkOptions link_options = {};
  link_options.maxTraceDepth = 0;

  {
    vector<OptixProgramGroup> pipeline_groups;
    pipeline_groups.reserve(NUM_PROGRAM_GROUPS);
    pipeline_groups.push_back(groups[PG_RGEN_SHADE_BACKGROUND]);
    pipeline_groups.push_back(groups[PG_RGEN_SHADE_LIGHT_NEE]);
    pipeline_groups.push_back(groups[PG_RGEN_SHADE_LIGHT_FORWARD]);
    pipeline_groups.push_back(groups[PG_RGEN_SHADE_SURFACE]);
    if (groups[PG_RGEN_SHADE_SURFACE_RAYTRACE] != nullptr) {
      pipeline_groups.push_back(groups[PG_RGEN_SHADE_SURFACE_RAYTRACE]);
    }
    if (groups[PG_CALL_SVM_AO] != nullptr) {
      pipeline_groups.push_back(groups[PG_CALL_SVM_AO]);
    }
    if (groups[PG_CALL_SVM_BEVEL] != nullptr) {
      pipeline_groups.push_back(groups[PG_CALL_SVM_BEVEL]);
    }
    if (groups[PG_RGEN_INTERSECT_MNEE] != nullptr) {
      pipeline_groups.push_back(groups[PG_RGEN_INTERSECT_MNEE]);
    }
    if (groups[PG_RGEN_SHADE_VOLUME] != nullptr) {
      pipeline_groups.push_back(groups[PG_RGEN_SHADE_VOLUME]);
    }
    pipeline_groups.push_back(groups[PG_RGEN_SHADE_SHADOW]);
    pipeline_groups.push_back(groups[PG_RGEN_SHADE_DEDICATED_LIGHT]);
    pipeline_groups.push_back(groups[PG_RGEN_EVAL_DISPLACE]);
    pipeline_groups.push_back(groups[PG_RGEN_EVAL_BACKGROUND]);
    pipeline_groups.push_back(groups[PG_RGEN_EVAL_CURVE_SHADOW_TRANSPARENCY]);
    pipeline_groups.push_back(groups[PG_RGEN_INIT_FROM_CAMERA]);
    pipeline_groups.push_back(groups[PG_RGEN_EVAL_VOLUME_DENSITY]);

    /* For shader ray-tracing, trace depth and hit program groups are needed. */
    if (groups[PG_RGEN_SHADE_SURFACE_RAYTRACE] != nullptr ||
        groups[PG_RGEN_INTERSECT_MNEE] != nullptr)
    {
      link_options.maxTraceDepth = 1;
      add_hit_miss_program_groups(groups, pipeline_groups);
    }

    for (const OptixProgramGroup &group : osl_groups) {
      if (group != nullptr) {
        pipeline_groups.push_back(group);
      }
    }

    /* BEVEL: P0-OPTIX-OSL-LOG begin */
    char log[4096] = {};
    size_t log_size = sizeof(log);
    const OptixResult pip_res = optixPipelineCreate(context,
                                                    &pipeline_options,
                                                    &link_options,
                                                    pipeline_groups.data(),
                                                    pipeline_groups.size(),
                                                    log,
                                                    &log_size,
                                                    &pipelines[PIP_SHADE]);
    if (pip_res != OPTIX_SUCCESS && log_size > 1) {
      log[sizeof(log) - 1] = '\0';
      LOG_ERROR << "OptiX OSL pipeline link log: " << log;
    }
    optix_assert(pip_res);
    /* BEVEL: P0-OPTIX-OSL-LOG end */

    /* Get program stack sizes. */
    OptixStackSizes stack_size[NUM_PROGRAM_GROUPS] = {};
    vector<OptixStackSizes> osl_stack_size(osl_groups.size());

    for (int i = 0; i < NUM_PROGRAM_GROUPS; ++i) {
      if (groups[i] != nullptr) {
        optix_assert(
            optixProgramGroupGetStackSize(groups[i], &stack_size[i], pipelines[PIP_SHADE]));
      }
    }
    for (size_t i = 0; i < osl_groups.size(); ++i) {
      if (osl_groups[i] != nullptr) {
        optix_assert(optixProgramGroupGetStackSize(
            osl_groups[i], &osl_stack_size[i], pipelines[PIP_SHADE]));
      }
    }

    const unsigned int trace_css = hit_program_continuation_stack_size(stack_size);
    const unsigned int css = std::max(stack_size[PG_RGEN_SHADE_SURFACE_RAYTRACE].cssRG,
                                      stack_size[PG_RGEN_INTERSECT_MNEE].cssRG) +
                             link_options.maxTraceDepth * trace_css;
    unsigned int dss = std::max(stack_size[PG_CALL_SVM_AO].dssDC,
                                stack_size[PG_CALL_SVM_BEVEL].dssDC);
    for (unsigned int i = 0; i < osl_stack_size.size(); ++i) {
      dss = std::max(dss, osl_stack_size[i].dssDC);
    }

    optix_assert(optixPipelineSetStackSize(
        pipelines[PIP_SHADE], 0, dss, css, pipeline_options.usesMotionBlur ? 3 : 2));
  }

  /* Copy colorsystem data from OSL to the device. */
  {
    /* The interface here is somewhat complex, since the colorsystem contains strings whose
     * representation is different between CPU and GPU.
     * OSL's ColorSystem type therefore consists of two parts: First the "fixed data" (e.g. floats)
     * that is identical between both, and then the strings.
     * To perform this conversion, in addition to the pointer to the CPU data, we query two sizes:
     * The total size of the CPU data and the number of strings. */
    uint8_t *cpu_data = nullptr;
    size_t cpu_data_sizes[2] = {0, 0};
    osl_globals.ss->getattribute("colorsystem", OSL::TypeDesc::PTR, &cpu_data);
    osl_globals.ss->getattribute(
        "colorsystem:sizes", TypeDesc(TypeDesc::LONGLONG, 2), (void *)cpu_data_sizes);

    size_t cpu_full_size = cpu_data_sizes[0];
    size_t num_strings = cpu_data_sizes[1];
    size_t fixed_data_size = cpu_full_size - sizeof(ustringhash) * num_strings;

    /* Allocate a buffer to fit the fixed data, as well as all the strings in GPU form. */
    uint8_t *gpu_data = osl_colorsystem.alloc(fixed_data_size + sizeof(size_t) * num_strings);

    /* Copy the fixed data as-is. */
    memcpy(gpu_data, cpu_data, fixed_data_size);

    /* Convert each string to GPU format. */
    ustringhash *cpu_strings = reinterpret_cast<ustringhash *>(cpu_data + fixed_data_size);
    size_t *gpu_strings = reinterpret_cast<size_t *>(gpu_data + fixed_data_size);
    for (int i = 0; i < num_strings; i++) {
      gpu_strings[i] = cpu_strings[i].hash();
    }

    /* Copy GPU form of the data to the device. */
    osl_colorsystem.copy_to_device();

    update_launch_params(offsetof(KernelParamsOptiX, osl_colorsystem),
                         &osl_colorsystem.device_pointer,
                         sizeof(device_ptr));
  }

  return !have_error();
#  else
  return false;
#  endif
}

OSLGlobals *OptiXDevice::get_cpu_osl_memory()
{
#  ifdef WITH_OSL
  return &osl_globals;
#  else
  return nullptr;
#  endif
}

/* BEVEL: BV-OPTIX-ASYNC-BVH begin */
bool OptiXDevice::bevel_async_bvh_active() const
{
  if (!bevel_async_bvh_.load(std::memory_order_relaxed)) {
    return false;
  }
  const char *env = std::getenv("BEVEL_DISABLE_ASYNC_BVH");
  if (env != nullptr && env[0] != '\0' && env[0] != '0') {
    return false;
  }
  return true;
}

unsigned int OptiXDevice::compute_geom_build_flags(const Geometry *geom) const
{
  /* Force a single any-hit call, so shadow record-all behavior works correctly. */
  unsigned int build_flags = OPTIX_GEOMETRY_FLAG_REQUIRE_SINGLE_ANYHIT_CALL;
  if (geom->is_hair()) {
    const Hair *hair = static_cast<const Hair *>(geom);
    if (hair->curve_shape == CURVE_RIBBON) {
      /* Disable visibility test any-hit program, since it is already checked during
       * intersection. Those trace calls that require any-hit can force it with a ray flag. */
      build_flags |= OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
    }
  }
  else if (geom->is_pointcloud()) {
    /* Disable visibility test any-hit program, since it is already checked during
     * intersection. Those trace calls that require anyhit can force it with a ray flag. */
    build_flags |= OPTIX_GEOMETRY_FLAG_DISABLE_ANYHIT;
  }
  return build_flags;
}
/* BEVEL: BV-OPTIX-ASYNC-BVH end */

bool OptiXDevice::build_optix_bvh(BVHOptiX *bvh,
                                  OptixBuildOperation operation,
                                  const OptixBuildInput &build_input,
                                  const uint16_t num_motion_steps)
{
  /* Allocate and build acceleration structures only one at a time per device, to prevent
   * parallel builds from running out of memory (since both original and compacted acceleration
   * structure memory may be allocated at the same time for the duration of this function). */
  thread_scoped_lock lock(bvh_build_mutex_);

  const CUDAContextScope scope(this);

  bool use_fast_trace_bvh = (bvh->params.bvh_type == BVH_TYPE_STATIC);

  /* Compute memory usage. */
  OptixAccelBufferSizes sizes = {};
  OptixAccelBuildOptions options = {};
  options.operation = operation;
  if (build_input.type == OPTIX_BUILD_INPUT_TYPE_CURVES) {
    /* The build flags have to match the ones used to query the built-in curve intersection
     * program (see optixBuiltinISModuleGet above) */
    options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION |
                         OPTIX_BUILD_FLAG_ALLOW_UPDATE;
    use_fast_trace_bvh = true;
  }
  else if (use_fast_trace_bvh) {
    LOG_INFO << "Using fast to trace OptiX BVH";
    options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE | OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
  }
  else {
    LOG_INFO << "Using fast to update OptiX BVH";
    options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_BUILD | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
  }

  options.motionOptions.numKeys = num_motion_steps;
  options.motionOptions.flags = OPTIX_MOTION_FLAG_START_VANISH | OPTIX_MOTION_FLAG_END_VANISH;
  options.motionOptions.timeBegin = 0.0f;
  options.motionOptions.timeEnd = 1.0f;

  optix_assert(optixAccelComputeMemoryUsage(context, &options, &build_input, 1, &sizes));

  /* Allocate required output buffers. */
  const size_t temp_size = (operation == OPTIX_BUILD_OPERATION_UPDATE) ?
                               sizes.tempUpdateSizeInBytes :
                               sizes.tempSizeInBytes;
  device_only_memory<char> temp_mem(this, "optix temp as build mem", true);
  temp_mem.alloc_to_device(align_up(temp_size, 8) + 8);
  if (!temp_mem.device_pointer) {
    /* Make sure temporary memory allocation succeeded. */
    return false;
  }

  /* Acceleration structure memory has to be allocated on the device (not allowed on the host). */
  device_only_memory<char> &out_data = *bvh->as_data;
  if (operation == OPTIX_BUILD_OPERATION_BUILD) {
    assert(out_data.device == this);
    out_data.alloc_to_device(sizes.outputSizeInBytes);
    if (!out_data.device_pointer) {
      return false;
    }
  }
  else {
    assert(out_data.device_pointer && out_data.device_size >= sizes.outputSizeInBytes);
  }

  /* Finally build the acceleration structure. */
  OptixAccelEmitDesc compacted_size_prop = {};
  compacted_size_prop.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
  /* A tiny space was allocated for this property at the end of the temporary buffer above.
   * Make sure this pointer is 8-byte aligned. */
  compacted_size_prop.result = align_up(temp_mem.device_pointer + temp_size, 8);

  OptixTraversableHandle out_handle = 0;
  optix_assert(optixAccelBuild(context,
                               nullptr,
                               &options,
                               &build_input,
                               1,
                               temp_mem.device_pointer,
                               temp_size,
                               out_data.device_pointer,
                               sizes.outputSizeInBytes,
                               &out_handle,
                               use_fast_trace_bvh ? &compacted_size_prop : nullptr,
                               use_fast_trace_bvh ? 1 : 0));
  bvh->traversable_handle = static_cast<uint64_t>(out_handle);

  /* Wait for all operations to finish. */
  cuda_assert(cuStreamSynchronize(nullptr));

  /* Compact acceleration structure to save memory (do not do this in viewport for faster builds).
   */
  if (use_fast_trace_bvh) {
    uint64_t compacted_size = sizes.outputSizeInBytes;
    cuda_assert(cuMemcpyDtoH(&compacted_size, compacted_size_prop.result, sizeof(compacted_size)));

    /* Temporary memory is no longer needed, so free it now to make space. */
    temp_mem.free();

    /* There is no point compacting if the size does not change. */
    if (compacted_size < sizes.outputSizeInBytes) {
      device_only_memory<char> compacted_data(this, "optix compacted as", false);
      compacted_data.alloc_to_device(compacted_size);
      if (!compacted_data.device_pointer) {
        /* Do not compact if memory allocation for compacted acceleration structure fails.
         * Can just use the uncompacted one then, so succeed here regardless. */
        return !have_error();
      }

      optix_assert(optixAccelCompact(context,
                                     nullptr,
                                     out_handle,
                                     compacted_data.device_pointer,
                                     compacted_size,
                                     &out_handle));
      bvh->traversable_handle = static_cast<uint64_t>(out_handle);

      /* Wait for compaction to finish. */
      cuda_assert(cuStreamSynchronize(nullptr));

      std::swap(out_data.device_size, compacted_data.device_size);
      std::swap(out_data.device_pointer, compacted_data.device_pointer);
      /* Original acceleration structure memory is freed when 'compacted_data' goes out of scope.
       */
    }
  }

  return !have_error();
}

/* BEVEL: BV-OPTIX-ASYNC-BVH begin */
bool OptiXDevice::bevel_build_bvh_batch(const vector<BVH *> &bvhs,
                                        const vector<bool> &refits,
                                        Progress &progress)
{
  if (!bevel_async_bvh_active()) {
    return false;
  }
  if (bvhs.size() <= 1 || bvhs.size() != refits.size()) {
    return false;
  }

  for (BVH *bvh : bvhs) {
    if (!bvh || bvh->params.top_level || bvh->geometry.size() != 1) {
      return false;
    }
  }

  if (progress.get_cancel() || have_error()) {
    return true;
  }

  enum class BatchGeomKind {
    NONE,
    MESH,
    HAIR_CURVES,
    HAIR_RIBBON,
    POINTCLOUD,
  };

  struct BatchItem {
    size_t orig_index = 0;
    BVHOptiX *bvh = nullptr;
    Geometry *geom = nullptr;
    BatchGeomKind kind = BatchGeomKind::NONE;
    OptixBuildOperation operation = OPTIX_BUILD_OPERATION_BUILD;
    bool use_fast_trace_bvh = false;
    bool needs_compaction_phase = false;
    bool uses_uncompacted_slab = false;
    unsigned int build_flags = 0;
    uint16_t num_motion_steps = 1;
    size_t num_primitives = 0;
    size_t num_vertices = 0;
    size_t index_bytes = 0;
    size_t vertex_or_aabb_bytes = 0;
    size_t index_sub_offset = 0;
    size_t vertex_sub_offset = 0;
    size_t input_bytes = 0;
    OptixAccelBuildOptions options = {};
    size_t output_size = 0;
    size_t temp_size = 0;

    /* Per-chunk assignments. */
    size_t input_offset = 0;
    size_t uncompacted_offset = 0;
    int stream_idx = 0;
    OptixTraversableHandle build_handle = 0;
    OptixTraversableHandle final_handle = 0;
    bool phase1_enqueued = false;
  };

  auto fill_build_input = [](const BatchItem &item,
                             const CUdeviceptr base_ptr,
                             vector<CUdeviceptr> &ptrs_a,
                             vector<CUdeviceptr> &ptrs_b,
                             unsigned int &flags_storage,
                             OptixBuildInput &build_input) {
    build_input = {};
    ptrs_a.clear();
    ptrs_b.clear();
    flags_storage = item.build_flags;

    if (item.kind == BatchGeomKind::MESH) {
      const Mesh *mesh = static_cast<const Mesh *>(item.geom);
      const CUdeviceptr verts_base = base_ptr + item.vertex_sub_offset;
      ptrs_a.reserve(item.num_motion_steps);
      for (size_t step = 0; step < item.num_motion_steps; ++step) {
        ptrs_a.push_back(verts_base + item.num_vertices * step * sizeof(packed_float3));
      }
      build_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
      build_input.triangleArray.vertexBuffers = ptrs_a.data();
      build_input.triangleArray.numVertices = static_cast<unsigned int>(item.num_vertices);
      build_input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
      build_input.triangleArray.vertexStrideInBytes = sizeof(packed_float3);
      build_input.triangleArray.indexBuffer = base_ptr + item.index_sub_offset;
      build_input.triangleArray.numIndexTriplets = static_cast<unsigned int>(item.num_primitives);
      build_input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
      build_input.triangleArray.indexStrideInBytes = 3 * sizeof(int);
      build_input.triangleArray.flags = &flags_storage;
      build_input.triangleArray.numSbtRecords = 1;
      build_input.triangleArray.primitiveIndexOffset = mesh->prim_offset;
    }
    else if (item.kind == BatchGeomKind::HAIR_CURVES) {
      const Hair *hair = static_cast<const Hair *>(item.geom);
      const CUdeviceptr verts_base = base_ptr + item.vertex_sub_offset;
      ptrs_a.reserve(item.num_motion_steps);
      ptrs_b.reserve(item.num_motion_steps);
      for (size_t step = 0; step < item.num_motion_steps; ++step) {
        const CUdeviceptr step_ptr = verts_base + step * item.num_vertices * sizeof(float4);
        ptrs_a.push_back(step_ptr);
        ptrs_b.push_back(step_ptr + 3 * sizeof(float));
      }
      build_input.type = OPTIX_BUILD_INPUT_TYPE_CURVES;
      build_input.curveArray.curveType = (hair->curve_shape == CURVE_THICK_LINEAR) ?
                                             OPTIX_PRIMITIVE_TYPE_ROUND_LINEAR :
                                             OPTIX_PRIMITIVE_TYPE_ROUND_CATMULLROM;
      build_input.curveArray.numPrimitives = static_cast<unsigned int>(item.num_primitives);
      build_input.curveArray.vertexBuffers = ptrs_a.data();
      build_input.curveArray.numVertices = static_cast<unsigned int>(item.num_vertices);
      build_input.curveArray.vertexStrideInBytes = sizeof(float4);
      build_input.curveArray.widthBuffers = ptrs_b.data();
      build_input.curveArray.widthStrideInBytes = sizeof(float4);
      build_input.curveArray.indexBuffer = base_ptr + item.index_sub_offset;
      build_input.curveArray.indexStrideInBytes = sizeof(int);
      build_input.curveArray.flag = item.build_flags;
      build_input.curveArray.primitiveIndexOffset = hair->curve_segment_offset;
    }
    else if (item.kind == BatchGeomKind::HAIR_RIBBON) {
      const Hair *hair = static_cast<const Hair *>(item.geom);
      const CUdeviceptr aabb_base = base_ptr + item.vertex_sub_offset;
      ptrs_a.reserve(item.num_motion_steps);
      for (size_t step = 0; step < item.num_motion_steps; ++step) {
        ptrs_a.push_back(aabb_base + step * item.num_primitives * sizeof(OptixAabb));
      }
      build_input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
      build_input.customPrimitiveArray.aabbBuffers = ptrs_a.data();
      build_input.customPrimitiveArray.numPrimitives = static_cast<unsigned int>(
          item.num_primitives);
      build_input.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
      build_input.customPrimitiveArray.flags = &flags_storage;
      build_input.customPrimitiveArray.numSbtRecords = 1;
      build_input.customPrimitiveArray.primitiveIndexOffset = hair->curve_segment_offset;
    }
    else if (item.kind == BatchGeomKind::POINTCLOUD) {
      const PointCloud *pointcloud = static_cast<const PointCloud *>(item.geom);
      const CUdeviceptr aabb_base = base_ptr + item.vertex_sub_offset;
      ptrs_a.reserve(item.num_motion_steps);
      for (size_t step = 0; step < item.num_motion_steps; ++step) {
        ptrs_a.push_back(aabb_base + step * item.num_primitives * sizeof(OptixAabb));
      }
      build_input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
      build_input.customPrimitiveArray.aabbBuffers = ptrs_a.data();
      build_input.customPrimitiveArray.numPrimitives = static_cast<unsigned int>(
          item.num_primitives);
      build_input.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
      build_input.customPrimitiveArray.flags = &flags_storage;
      build_input.customPrimitiveArray.numSbtRecords = 1;
      build_input.customPrimitiveArray.primitiveIndexOffset = pointcloud->prim_offset;
    }
  };

  struct BatchResources {
    enum : int { kNumStreams = 4 };
    CUstream streams[kNumStreams] = {};
    int num_streams = 0;
    CUevent upload_done = nullptr;
    void *host_staging = nullptr;
    size_t host_staging_bytes = 0;
    bool host_staging_pinned = false;

    bool init()
    {
      for (int s = 0; s < kNumStreams; ++s) {
        if (cuStreamCreate(&streams[s], CU_STREAM_NON_BLOCKING) != CUDA_SUCCESS) {
          break;
        }
        num_streams++;
      }
      if (num_streams == 0) {
        return false;
      }
      if (cuEventCreate(&upload_done, CU_EVENT_DISABLE_TIMING) != CUDA_SUCCESS) {
        return false;
      }
      return true;
    }

    void sync_all_streams()
    {
      for (int s = 0; s < num_streams; ++s) {
        if (streams[s] != nullptr) {
          cuStreamSynchronize(streams[s]);
        }
      }
    }

    void free_host_staging()
    {
      if (host_staging != nullptr) {
        if (host_staging_pinned) {
          cuMemFreeHost(host_staging);
        }
        else {
          util_aligned_free(host_staging, host_staging_bytes);
        }
        host_staging = nullptr;
        host_staging_bytes = 0;
        host_staging_pinned = false;
      }
    }

    bool ensure_host_staging(const size_t bytes)
    {
      if (bytes == 0 || host_staging_bytes >= bytes) {
        return true;
      }
      free_host_staging();
      if (cuMemAllocHost(&host_staging, bytes) == CUDA_SUCCESS && host_staging != nullptr) {
        host_staging_bytes = bytes;
        host_staging_pinned = true;
        return true;
      }
      host_staging = util_aligned_malloc(bytes, 64);
      if (host_staging != nullptr) {
        host_staging_bytes = bytes;
        host_staging_pinned = false;
        return true;
      }
      return false;
    }

    ~BatchResources()
    {
      /* Always drain every stream before freeing pinned host staging or destroying event/streams.
       * Device slabs are declared BEFORE BatchResources so they are freed AFTER this sync. */
      sync_all_streams();
      free_host_staging();
      if (upload_done != nullptr) {
        cuEventDestroy(upload_done);
        upload_done = nullptr;
      }
      for (int s = 0; s < num_streams; ++s) {
        if (streams[s] != nullptr) {
          cuStreamDestroy(streams[s]);
          streams[s] = nullptr;
        }
      }
    }
  };

  free_bvh_memory_delayed();
  progress.set_substatus("Building OptiX acceleration structures");

  vector<size_t> fallback_indices;
  bool handled_batch = false;

  {
    thread_scoped_lock lock(bvh_build_mutex_);
    const CUDAContextScope scope(this);

    /* Query available VRAM and choose a safe dynamic slab budget. */
    size_t free_vram = 0;
    if (!bevel_device_wide_free_memory(free_vram)) {
      size_t total_vram = 0;
      get_device_memory_info(total_vram, free_vram);
    }
    const size_t max_budget = (free_vram >= (6ULL << 30)) ? (512ULL << 20) : (256ULL << 20);
    const size_t batch_vram_budget = std::clamp<size_t>(free_vram / 4, 64ULL << 20, max_budget);

    /* Pass 1: Metadata & OptiX memory usage estimation (single context scope, zero GPU work). */
    vector<BatchItem> batch_items;
    vector<BVHOptiX *> empty_clear_bvhs;
    batch_items.reserve(bvhs.size());

    vector<CUdeviceptr> tmp_ptrs_a;
    vector<CUdeviceptr> tmp_ptrs_b;
    unsigned int tmp_flags = 0;

    for (size_t i = 0; i < bvhs.size(); ++i) {
      BVHOptiX *const bvh_optix = static_cast<BVHOptiX *>(bvhs[i]);
      Geometry *const geom = bvh_optix->geometry[0];
      bool use_fast_trace_bvh = (bvh_optix->params.bvh_type == BVH_TYPE_STATIC);

      OptixBuildOperation operation = OPTIX_BUILD_OPERATION_BUILD;
      if (refits[i] && !use_fast_trace_bvh && bvh_optix->traversable_handle != 0 &&
          bvh_optix->as_data && bvh_optix->as_data->device_pointer != 0)
      {
        operation = OPTIX_BUILD_OPERATION_UPDATE;
      }

      BatchItem item;
      item.orig_index = i;
      item.bvh = bvh_optix;
      item.geom = geom;
      item.build_flags = compute_geom_build_flags(geom);

      if (geom->is_hair()) {
        Hair *const hair = static_cast<Hair *>(geom);
        const size_t num_segments = hair->num_segments();
        if (num_segments == 0) {
          if (operation == OPTIX_BUILD_OPERATION_BUILD) {
            empty_clear_bvhs.push_back(bvh_optix);
          }
          continue;
        }
        const Attribute *attr_P = hair->attributes.find(ATTR_STD_POSITION);
        const Attribute *attr_R = hair->attributes.find(ATTR_STD_RADIUS);
        if (!attr_P || !attr_R) {
          fallback_indices.push_back(i);
          continue;
        }
        size_t num_motion_steps = 1;
        if (pipeline_options.usesMotionBlur && hair->get_use_motion_blur() && attr_P->has_motion())
        {
          num_motion_steps = hair->get_motion_steps();
        }
        item.num_motion_steps = static_cast<uint16_t>(num_motion_steps);
        item.num_primitives = num_segments;

        if (hair->curve_shape == CURVE_THICK || hair->curve_shape == CURVE_THICK_LINEAR) {
          item.kind = BatchGeomKind::HAIR_CURVES;
          item.num_vertices = (hair->curve_shape == CURVE_THICK_LINEAR) ?
                                  hair->num_keys() :
                                  (hair->num_keys() + 2 * hair->num_curves());
          item.index_bytes = num_segments * sizeof(int);
          item.vertex_or_aabb_bytes = item.num_vertices * num_motion_steps * sizeof(float4);
          item.index_sub_offset = 0;
          item.vertex_sub_offset = align_up(item.index_bytes, size_t(16));
          item.input_bytes = align_up(item.vertex_sub_offset + item.vertex_or_aabb_bytes,
                                      size_t(16));
        }
        else {
          item.kind = BatchGeomKind::HAIR_RIBBON;
          item.index_bytes = 0;
          item.vertex_or_aabb_bytes = num_segments * num_motion_steps * sizeof(OptixAabb);
          item.index_sub_offset = 0;
          item.vertex_sub_offset = 0;
          item.input_bytes = align_up(item.vertex_or_aabb_bytes, size_t(16));
        }
      }
      else if (geom->is_mesh() || geom->is_volume()) {
        Mesh *const mesh = static_cast<Mesh *>(geom);
        const size_t num_triangles = mesh->num_triangles();
        if (num_triangles == 0) {
          if (operation == OPTIX_BUILD_OPERATION_BUILD) {
            empty_clear_bvhs.push_back(bvh_optix);
          }
          continue;
        }
        const Attribute *attr_P = mesh->attributes.find(ATTR_STD_POSITION);
        if (!attr_P) {
          fallback_indices.push_back(i);
          continue;
        }
        size_t num_motion_steps = 1;
        if (pipeline_options.usesMotionBlur && mesh->get_use_motion_blur() && attr_P->has_motion())
        {
          num_motion_steps = mesh->get_motion_steps();
        }
        item.kind = BatchGeomKind::MESH;
        item.num_motion_steps = static_cast<uint16_t>(num_motion_steps);
        item.num_primitives = num_triangles;
        item.num_vertices = mesh->num_verts();
        item.index_bytes = mesh->get_triangles().size() * sizeof(int);
        item.vertex_or_aabb_bytes = item.num_vertices * num_motion_steps * sizeof(packed_float3);
        item.index_sub_offset = 0;
        item.vertex_sub_offset = align_up(item.index_bytes, size_t(16));
        item.input_bytes = align_up(item.vertex_sub_offset + item.vertex_or_aabb_bytes,
                                    size_t(16));
      }
      else if (geom->is_pointcloud()) {
        PointCloud *const pointcloud = static_cast<PointCloud *>(geom);
        const size_t num_points = pointcloud->num_points();
        if (num_points == 0) {
          if (operation == OPTIX_BUILD_OPERATION_BUILD) {
            empty_clear_bvhs.push_back(bvh_optix);
          }
          continue;
        }
        const Attribute *attr_P = pointcloud->attributes.find(ATTR_STD_POSITION);
        const Attribute *attr_R = pointcloud->attributes.find(ATTR_STD_RADIUS);
        if (!attr_P || !attr_R) {
          fallback_indices.push_back(i);
          continue;
        }
        size_t num_motion_steps = 1;
        if (pipeline_options.usesMotionBlur && pointcloud->get_use_motion_blur() &&
            attr_P->has_motion())
        {
          num_motion_steps = pointcloud->get_motion_steps();
        }
        item.kind = BatchGeomKind::POINTCLOUD;
        item.num_motion_steps = static_cast<uint16_t>(num_motion_steps);
        item.num_primitives = num_points;
        item.index_bytes = 0;
        item.vertex_or_aabb_bytes = num_points * num_motion_steps * sizeof(OptixAabb);
        item.index_sub_offset = 0;
        item.vertex_sub_offset = 0;
        item.input_bytes = align_up(item.vertex_or_aabb_bytes, size_t(16));
      }
      else {
        fallback_indices.push_back(i);
        continue;
      }

      /* Build options matching build_optix_bvh() identically. */
      item.options = {};
      item.options.operation = operation;
      if (item.kind == BatchGeomKind::HAIR_CURVES) {
        item.options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE |
                                  OPTIX_BUILD_FLAG_ALLOW_COMPACTION |
                                  OPTIX_BUILD_FLAG_ALLOW_UPDATE;
        use_fast_trace_bvh = true;
      }
      else if (use_fast_trace_bvh) {
        item.options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_TRACE |
                                  OPTIX_BUILD_FLAG_ALLOW_COMPACTION;
      }
      else {
        item.options.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_BUILD |
                                  OPTIX_BUILD_FLAG_ALLOW_UPDATE;
      }
      item.options.motionOptions.numKeys = item.num_motion_steps;
      item.options.motionOptions.flags = OPTIX_MOTION_FLAG_START_VANISH |
                                         OPTIX_MOTION_FLAG_END_VANISH;
      item.options.motionOptions.timeBegin = 0.0f;
      item.options.motionOptions.timeEnd = 1.0f;
      item.use_fast_trace_bvh = use_fast_trace_bvh;
      item.operation = operation;

      /* Query OptiX buffer sizes using a non-zero 16-byte aligned dummy device pointer. */
      OptixBuildInput dummy_input = {};
      fill_build_input(item, CUdeviceptr(16), tmp_ptrs_a, tmp_ptrs_b, tmp_flags, dummy_input);

      OptixAccelBufferSizes sizes = {};
      if (optixAccelComputeMemoryUsage(context, &item.options, &dummy_input, 1, &sizes) !=
          OPTIX_SUCCESS)
      {
        fallback_indices.push_back(i);
        continue;
      }

      /* If an existing AS buffer cannot hold an in-place UPDATE, switch to full BUILD. */
      if (item.operation == OPTIX_BUILD_OPERATION_UPDATE &&
          bvh_optix->as_data->device_size < sizes.outputSizeInBytes)
      {
        item.operation = OPTIX_BUILD_OPERATION_BUILD;
        item.options.operation = OPTIX_BUILD_OPERATION_BUILD;
        if (optixAccelComputeMemoryUsage(context, &item.options, &dummy_input, 1, &sizes) !=
            OPTIX_SUCCESS)
        {
          fallback_indices.push_back(i);
          continue;
        }
      }

      item.output_size = sizes.outputSizeInBytes;
      item.temp_size = (item.operation == OPTIX_BUILD_OPERATION_UPDATE) ?
                           sizes.tempUpdateSizeInBytes :
                           sizes.tempSizeInBytes;

      if (item.operation == OPTIX_BUILD_OPERATION_BUILD && item.use_fast_trace_bvh) {
        item.uses_uncompacted_slab = true;
        item.needs_compaction_phase = true;
      }
      else if (item.operation == OPTIX_BUILD_OPERATION_BUILD) {
        item.uses_uncompacted_slab = false;
        item.needs_compaction_phase = false;
      }
      else {
        item.uses_uncompacted_slab = false;
        item.needs_compaction_phase = item.use_fast_trace_bvh;
      }

      /* Giant-mesh bypass: keep single-mesh peak VRAM minimal via stock build_bvh(). */
      const size_t item_uncompacted = item.uses_uncompacted_slab ?
                                          align_up(item.output_size,
                                                   size_t(OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT)) :
                                          0;
      const size_t item_scratch = align_up(item.temp_size,
                                           size_t(OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT));
      if (item.input_bytes + item_uncompacted + item_scratch > batch_vram_budget) {
        fallback_indices.push_back(i);
        continue;
      }

      batch_items.push_back(item);
    }

    if (batch_items.size() <= 1) {
      return false;
    }

    /* Slabs MUST be declared BEFORE BatchResources so ~BatchResources() drains all streams before
     * any device slab is freed (C++ reverse destruction order). */
    device_only_memory<char> input_slab(this, "optix batch input slab", true);
    device_only_memory<char> scratch_slab(this, "optix batch scratch slab", true);
    device_only_memory<char> uncompacted_slab(this, "optix batch uncompacted as", false);
    device_only_memory<uint64_t> compacted_sizes_dev(this, "optix batch compacted sizes", true);

    BatchResources res;
    if (!res.init()) {
      return false;
    }

    /* Commit empty-geometry clears now that we are committed to the batched path. */
    for (BVHOptiX *empty_bvh : empty_clear_bvhs) {
      empty_bvh->as_data->free();
      empty_bvh->traversable_handle = 0;
    }
    handled_batch = true;

    /* Partition batch_items into VRAM-bounded chunks. */
    struct ChunkRange {
      size_t begin = 0;
      size_t end = 0;
    };
    vector<ChunkRange> chunks;
    /* Cap per-chunk async launches well below NVIDIA OptiX's ~128-entry internal CBL command-list
     * ring buffer so >128-mesh scenes (e.g. Blender 3.5 Splash with 1,070 unique meshes) drain
     * streams between chunks and never overflow the ring with CUDA_ERROR_INVALID_VALUE. */
    constexpr size_t kMaxItemsPerChunk = 64;
    {
      size_t chunk_begin = 0;
      size_t chunk_input = 0;
      size_t chunk_uncompacted = 0;
      size_t chunk_max_temp = 0;

      for (size_t idx = 0; idx < batch_items.size(); ++idx) {
        const BatchItem &item = batch_items[idx];
        const size_t item_uncompacted = item.uses_uncompacted_slab ?
                                            align_up(item.output_size,
                                                     size_t(OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT)) :
                                            0;
        const size_t item_scratch = align_up(item.temp_size,
                                             size_t(OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT));

        const size_t next_count = (idx - chunk_begin) + 1;
        const size_t next_input = chunk_input + item.input_bytes;
        const size_t next_uncompacted = chunk_uncompacted + item_uncompacted;
        const size_t next_max_temp = std::max(chunk_max_temp, item_scratch);
        const size_t next_scratch_est = std::min<size_t>(next_count, res.num_streams) *
                                        next_max_temp;

        if (idx > chunk_begin && (next_input + next_uncompacted + next_scratch_est >
                                      batch_vram_budget ||
                                  next_count > kMaxItemsPerChunk))
        {
          chunks.push_back({chunk_begin, idx});
          chunk_begin = idx;
          chunk_input = item.input_bytes;
          chunk_uncompacted = item_uncompacted;
          chunk_max_temp = item_scratch;
        }
        else {
          chunk_input = next_input;
          chunk_uncompacted = next_uncompacted;
          chunk_max_temp = next_max_temp;
        }
      }
      if (chunk_begin < batch_items.size()) {
        chunks.push_back({chunk_begin, batch_items.size()});
      }
    }

    vector<uint64_t> host_compacted_sizes;
    for (size_t chunk_idx = 0; chunk_idx < chunks.size(); ++chunk_idx) {
      if (progress.get_cancel() || have_error()) {
        break;
      }

      const size_t chunk_begin = chunks[chunk_idx].begin;
      const size_t chunk_end = chunks[chunk_idx].end;
      const size_t chunk_count = chunk_end - chunk_begin;

      /* Compute per-chunk offsets and balance items across K streams. */
      size_t total_input_bytes = 0;
      size_t total_uncompacted_bytes = 0;
      size_t stream_work[BatchResources::kNumStreams] = {};
      size_t stream_max_temp[BatchResources::kNumStreams] = {};
      bool any_compaction = false;

      for (size_t idx = chunk_begin; idx < chunk_end; ++idx) {
        BatchItem &item = batch_items[idx];
        item.input_offset = align_up(total_input_bytes, size_t(16));
        total_input_bytes = item.input_offset + item.input_bytes;

        if (item.uses_uncompacted_slab) {
          item.uncompacted_offset = align_up(total_uncompacted_bytes,
                                             size_t(OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT));
          total_uncompacted_bytes = item.uncompacted_offset +
                                    align_up(item.output_size,
                                             size_t(OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT));
        }

        if (item.needs_compaction_phase) {
          any_compaction = true;
        }

        /* Greedy min-load assignment across K streams. */
        int best_stream = 0;
        for (int s = 1; s < res.num_streams; ++s) {
          if (stream_work[s] < stream_work[best_stream]) {
            best_stream = s;
          }
        }
        item.stream_idx = best_stream;
        stream_work[best_stream] += std::max<size_t>(item.output_size, size_t(1));
        stream_max_temp[best_stream] = std::max(
            stream_max_temp[best_stream],
            align_up(item.temp_size, size_t(OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT)));
      }

      size_t stream_scratch_offset[BatchResources::kNumStreams] = {};
      size_t total_scratch_bytes = 0;
      for (int s = 0; s < res.num_streams; ++s) {
        stream_scratch_offset[s] = align_up(total_scratch_bytes,
                                            size_t(OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT));
        total_scratch_bytes = stream_scratch_offset[s] + stream_max_temp[s];
      }

      /* Parallel host staging into one pinned buffer (pure CPU, zero CUDA calls). */
      if (!res.ensure_host_staging(total_input_bytes)) {
        for (size_t idx = chunk_begin; idx < batch_items.size(); ++idx) {
          fallback_indices.push_back(batch_items[idx].orig_index);
        }
        break;
      }

      uint8_t *const staging_base = static_cast<uint8_t *>(res.host_staging);
      parallel_for(blocked_range<size_t>(chunk_begin, chunk_end),
                   [&](const blocked_range<size_t> &r) {
                     for (size_t idx = r.begin(); idx != r.end(); ++idx) {
                       const BatchItem &item = batch_items[idx];
                       uint8_t *const dst_base = staging_base + item.input_offset;

                       if (item.kind == BatchGeomKind::MESH) {
                         const Mesh *const mesh = static_cast<const Mesh *>(item.geom);
                         memcpy(dst_base + item.index_sub_offset,
                                mesh->get_triangles().data(),
                                item.index_bytes);

                         const Attribute *attr_P = mesh->attributes.find(ATTR_STD_POSITION);
                         packed_float3 *const dst_verts = reinterpret_cast<packed_float3 *>(
                             dst_base + item.vertex_sub_offset);
                         for (size_t step = 0; step < item.num_motion_steps; ++step) {
                           const packed_float3 *verts = attr_P->data_at_time_step<packed_float3>(
                               step, item.num_motion_steps);
                           memcpy(dst_verts + item.num_vertices * step,
                                  verts,
                                  item.num_vertices * sizeof(packed_float3));
                         }
                       }
                       else if (item.kind == BatchGeomKind::HAIR_CURVES) {
                         const Hair *const hair = static_cast<const Hair *>(item.geom);
                         const Attribute *attr_P = hair->attributes.find(ATTR_STD_POSITION);
                         const Attribute *attr_R = hair->attributes.find(ATTR_STD_RADIUS);
                         int *const index_data = reinterpret_cast<int *>(dst_base +
                                                                         item.index_sub_offset);
                         float4 *const vertex_data = reinterpret_cast<float4 *>(
                             dst_base + item.vertex_sub_offset);

                         for (size_t step = 0; step < item.num_motion_steps; ++step) {
                           const packed_float3 *keys = attr_P->data_at_time_step<packed_float3>(
                               step, item.num_motion_steps);
                           const float *curve_radius_step = attr_R->data_at_time_step<float>(
                               step, item.num_motion_steps);

                           for (size_t curve_index = 0,
                                       segment_index = 0,
                                       vertex_index = step * item.num_vertices;
                                curve_index < hair->num_curves();
                                ++curve_index)
                           {
                             const Hair::Curve curve = hair->get_curve(curve_index);
                             const int first_key_index = curve.first_key;

                             if (hair->curve_shape == CURVE_THICK_LINEAR) {
                               for (int k = 0; k < curve.num_segments(); ++k) {
                                 if (step == 0) {
                                   index_data[segment_index++] = static_cast<int>(vertex_index);
                                 }
                                 vertex_data[vertex_index++] = make_float4(
                                     float3(keys[first_key_index + k]),
                                     curve_radius_step[first_key_index + k]);
                               }

                               const int last_key_index = first_key_index + curve.num_keys - 1;
                               vertex_data[vertex_index++] = make_float4(
                                   float3(keys[last_key_index]),
                                   curve_radius_step[last_key_index]);
                             }
                             else {
                               vertex_data[vertex_index++] = make_float4(
                                   float3(keys[first_key_index]),
                                   curve_radius_step[first_key_index]);

                               for (int k = 0; k < curve.num_segments(); ++k) {
                                 if (step == 0) {
                                   index_data[segment_index++] = static_cast<int>(vertex_index -
                                                                                  1);
                                 }
                                 vertex_data[vertex_index++] = make_float4(
                                     float3(keys[first_key_index + k]),
                                     curve_radius_step[first_key_index + k]);
                               }

                               const int last_key_index = first_key_index + curve.num_keys - 1;
                               vertex_data[vertex_index++] = make_float4(
                                   float3(keys[last_key_index]),
                                   curve_radius_step[last_key_index]);
                               vertex_data[vertex_index++] = make_float4(
                                   float3(keys[last_key_index]),
                                   curve_radius_step[last_key_index]);
                             }
                           }
                         }
                       }
                       else if (item.kind == BatchGeomKind::HAIR_RIBBON) {
                         const Hair *const hair = static_cast<const Hair *>(item.geom);
                         const Attribute *attr_P = hair->attributes.find(ATTR_STD_POSITION);
                         const Attribute *attr_R = hair->attributes.find(ATTR_STD_RADIUS);
                         OptixAabb *const aabb_data = reinterpret_cast<OptixAabb *>(
                             dst_base + item.vertex_sub_offset);

                         for (size_t step = 0; step < item.num_motion_steps; ++step) {
                           const packed_float3 *keys = attr_P->data_at_time_step<packed_float3>(
                               step, item.num_motion_steps);
                           const float *curve_radius_step = attr_R->data_at_time_step<float>(
                               step, item.num_motion_steps);

                           for (size_t curve_index = 0, seg_i = 0;
                                curve_index < hair->num_curves();
                                ++curve_index)
                           {
                             const Hair::Curve curve = hair->get_curve(curve_index);
                             for (int segment = 0; segment < curve.num_segments();
                                  ++segment, ++seg_i)
                             {
                               BoundBox bounds = BoundBox::empty;
                               curve.bounds_grow(segment, keys, curve_radius_step, bounds);

                               const size_t out_idx = step * item.num_primitives + seg_i;
                               aabb_data[out_idx].minX = bounds.min.x;
                               aabb_data[out_idx].minY = bounds.min.y;
                               aabb_data[out_idx].minZ = bounds.min.z;
                               aabb_data[out_idx].maxX = bounds.max.x;
                               aabb_data[out_idx].maxY = bounds.max.y;
                               aabb_data[out_idx].maxZ = bounds.max.z;
                             }
                           }
                         }
                       }
                       else if (item.kind == BatchGeomKind::POINTCLOUD) {
                         const PointCloud *const pointcloud = static_cast<const PointCloud *>(
                             item.geom);
                         const Attribute *attr_P = pointcloud->attributes.find(ATTR_STD_POSITION);
                         const Attribute *attr_R = pointcloud->attributes.find(ATTR_STD_RADIUS);
                         OptixAabb *const aabb_data = reinterpret_cast<OptixAabb *>(
                             dst_base + item.vertex_sub_offset);

                         for (size_t step = 0; step < item.num_motion_steps; ++step) {
                           const packed_float3 *points = attr_P->data_at_time_step<packed_float3>(
                               step, item.num_motion_steps);
                           const float *radius = attr_R->data_at_time_step<float>(
                               step, item.num_motion_steps);

                           for (size_t pt_i = 0; pt_i < item.num_primitives; ++pt_i) {
                             const PointCloud::Point point = pointcloud->get_point(pt_i);
                             BoundBox bounds = BoundBox::empty;
                             point.bounds_grow(points, radius, bounds);

                             const size_t out_idx = step * item.num_primitives + pt_i;
                             aabb_data[out_idx].minX = bounds.min.x;
                             aabb_data[out_idx].minY = bounds.min.y;
                             aabb_data[out_idx].minZ = bounds.min.z;
                             aabb_data[out_idx].maxX = bounds.max.x;
                             aabb_data[out_idx].maxY = bounds.max.y;
                             aabb_data[out_idx].maxZ = bounds.max.z;
                           }
                         }
                       }
                     }
                   });

      /* Allocate or reuse device slabs before enqueueing async transfers/builds. */
      bool slab_ok = true;
      if (total_input_bytes > 0) {
        input_slab.alloc_to_device(total_input_bytes, false);
        slab_ok &= (input_slab.device_pointer != 0);
      }
      if (slab_ok && total_scratch_bytes > 0) {
        scratch_slab.alloc_to_device(total_scratch_bytes, false);
        slab_ok &= (scratch_slab.device_pointer != 0);
      }
      if (slab_ok && total_uncompacted_bytes > 0) {
        uncompacted_slab.alloc_to_device(total_uncompacted_bytes, false);
        slab_ok &= (uncompacted_slab.device_pointer != 0);
      }
      if (slab_ok && any_compaction) {
        compacted_sizes_dev.alloc_to_device(chunk_count, false);
        slab_ok &= (compacted_sizes_dev.device_pointer != 0);
      }

      if (!slab_ok) {
        input_slab.free();
        scratch_slab.free();
        uncompacted_slab.free();
        compacted_sizes_dev.free();
        for (size_t idx = chunk_begin; idx < batch_items.size(); ++idx) {
          fallback_indices.push_back(batch_items[idx].orig_index);
        }
        break;
      }

      /* Prepare permanent output buffers for Case A/B BEFORE async launches so no cuMemAlloc
       * serializes between cuMemcpyHtoDAsync and K-stream optixAccelBuild launches. */
      for (size_t idx = chunk_begin; idx < chunk_end; ++idx) {
        BatchItem &item = batch_items[idx];
        item.phase1_enqueued = false;
        item.build_handle = 0;
        item.final_handle = 0;
        if (item.uses_uncompacted_slab) {
          item.bvh->as_data->free();
          item.bvh->traversable_handle = 0;
        }
        else if (item.operation == OPTIX_BUILD_OPERATION_BUILD) {
          assert(item.bvh->as_data->device == this);
          item.bvh->as_data->free();
          item.bvh->traversable_handle = 0;
          item.bvh->as_data->alloc_to_device(item.output_size);
        }
      }

      /* Phase 1: Single async HtoD on stream 0 + event barrier + K-stream optixAccelBuild. */
      if (total_input_bytes > 0) {
        cuda_assert(cuMemcpyHtoDAsync(
            input_slab.device_pointer, res.host_staging, total_input_bytes, res.streams[0]));
        cuda_assert(cuEventRecord(res.upload_done, res.streams[0]));
        for (int s = 1; s < res.num_streams; ++s) {
          cuda_assert(cuStreamWaitEvent(res.streams[s], res.upload_done, 0));
        }
      }

      for (size_t idx = chunk_begin; idx < chunk_end; ++idx) {
        BatchItem &item = batch_items[idx];
        const size_t local_idx = idx - chunk_begin;

        CUdeviceptr out_ptr = 0;
        if (item.uses_uncompacted_slab) {
          out_ptr = uncompacted_slab.device_pointer + item.uncompacted_offset;
        }
        else {
          if (!item.bvh->as_data->device_pointer) {
            fallback_indices.push_back(item.orig_index);
            continue;
          }
          out_ptr = item.bvh->as_data->device_pointer;
        }

        OptixBuildInput build_input = {};
        fill_build_input(item,
                         input_slab.device_pointer + item.input_offset,
                         tmp_ptrs_a,
                         tmp_ptrs_b,
                         tmp_flags,
                         build_input);

        const CUdeviceptr scratch_ptr = (item.temp_size > 0) ?
                                            (scratch_slab.device_pointer +
                                             stream_scratch_offset[item.stream_idx]) :
                                            0;

        OptixAccelEmitDesc emit_desc = {};
        if (item.needs_compaction_phase) {
          emit_desc.type = OPTIX_PROPERTY_TYPE_COMPACTED_SIZE;
          emit_desc.result = compacted_sizes_dev.device_pointer + local_idx * sizeof(uint64_t);
        }

        optix_assert(optixAccelBuild(context,
                                     res.streams[item.stream_idx],
                                     &item.options,
                                     &build_input,
                                     1,
                                     scratch_ptr,
                                     item.temp_size,
                                     out_ptr,
                                     item.output_size,
                                     &item.build_handle,
                                     item.needs_compaction_phase ? &emit_desc : nullptr,
                                     item.needs_compaction_phase ? 1 : 0));
        item.phase1_enqueued = true;
        if (!item.uses_uncompacted_slab) {
          item.final_handle = item.build_handle;
        }
      }

      /* Single Phase-1 stream sync barrier. */
      for (int s = 0; s < res.num_streams; ++s) {
        cuda_assert(cuStreamSynchronize(res.streams[s]));
      }
      if (have_error()) {
        break;
      }

      /* Single DtoH readback of all emitted compacted sizes in the chunk. */
      host_compacted_sizes.assign(chunk_count, 0);
      if (any_compaction) {
        cuda_assert(cuMemcpyDtoH(host_compacted_sizes.data(),
                                 compacted_sizes_dev.device_pointer,
                                 chunk_count * sizeof(uint64_t)));
      }

      /* Reclaim input/scratch slabs before Phase 2 permanent allocations if last chunk or low
       * VRAM headroom. */
      const bool is_last_chunk = (chunk_idx + 1 == chunks.size());
      size_t post_phase1_free = 0;
      if (!bevel_device_wide_free_memory(post_phase1_free)) {
        size_t tmp_total = 0;
        get_device_memory_info(tmp_total, post_phase1_free);
      }
      const bool release_slabs_now = is_last_chunk || post_phase1_free < (512ULL << 20);
      if (release_slabs_now) {
        input_slab.free();
        scratch_slab.free();
      }

      /* Phase 2: Pre-allocate permanent compacted ASes, then enqueue K-stream optixAccelCompact. */
      vector<std::pair<size_t, unique_ptr<device_only_memory<char>>>> inplace_compacted;
      struct CompactLaunch {
        size_t item_idx = 0;
        CUdeviceptr dst_ptr = 0;
        uint64_t csize = 0;
      };
      vector<CompactLaunch> compact_launches;

      if (any_compaction) {
        compact_launches.reserve(chunk_count);
        for (size_t idx = chunk_begin; idx < chunk_end; ++idx) {
          BatchItem &item = batch_items[idx];
          if (!item.phase1_enqueued || !item.needs_compaction_phase) {
            continue;
          }
          const uint64_t csize = host_compacted_sizes[idx - chunk_begin];
          if (item.uses_uncompacted_slab) {
            if (csize == 0) {
              set_error("OptiX batched compaction reported zero compacted size");
              break;
            }
            const size_t alloc_size = align_up(static_cast<size_t>(csize),
                                               size_t(OPTIX_ACCEL_BUFFER_BYTE_ALIGNMENT));
            assert(item.bvh->as_data->device == this);
            item.bvh->as_data->alloc_to_device(alloc_size);
            if (!item.bvh->as_data->device_pointer) {
              fallback_indices.push_back(item.orig_index);
              continue;
            }
            compact_launches.push_back({idx, item.bvh->as_data->device_pointer, csize});
          }
          else {
            /* Case C (in-place curve UPDATE): compact only if smaller than existing allocation. */
            if (csize > 0 && csize < item.bvh->as_data->device_size) {
              auto compacted = make_unique<device_only_memory<char>>(
                  this, "optix compacted as", false);
              compacted->alloc_to_device(static_cast<size_t>(csize));
              if (compacted->device_pointer) {
                const CUdeviceptr dst_ptr = compacted->device_pointer;
                inplace_compacted.emplace_back(idx, std::move(compacted));
                compact_launches.push_back({idx, dst_ptr, csize});
              }
            }
          }
        }
      }

      if (have_error()) {
        break;
      }

      for (const CompactLaunch &launch : compact_launches) {
        BatchItem &item = batch_items[launch.item_idx];
        optix_assert(optixAccelCompact(context,
                                       res.streams[item.stream_idx],
                                       item.build_handle,
                                       launch.dst_ptr,
                                       launch.csize,
                                       &item.final_handle));
      }

      /* Single Phase-2 stream sync barrier. */
      if (!compact_launches.empty()) {
        for (int s = 0; s < res.num_streams; ++s) {
          cuda_assert(cuStreamSynchronize(res.streams[s]));
        }
      }
      if (have_error()) {
        break;
      }

      /* Swap compacted buffers for Case C in-place curve updates. */
      for (auto &entry : inplace_compacted) {
        device_only_memory<char> &out_data = *batch_items[entry.first].bvh->as_data;
        std::swap(out_data.device_size, entry.second->device_size);
        std::swap(out_data.device_pointer, entry.second->device_pointer);
      }

      /* Commit final traversable handles for all completed items in this chunk. */
      for (size_t idx = chunk_begin; idx < chunk_end; ++idx) {
        BatchItem &item = batch_items[idx];
        if (item.phase1_enqueued && item.final_handle != 0) {
          item.bvh->traversable_handle = static_cast<uint64_t>(item.final_handle);
        }
      }

      if (release_slabs_now) {
        uncompacted_slab.free();
      }
    }
  }

  /* Run any giant-mesh or OOM fallback items after batch slabs, streams, and bvh_build_mutex_
   * have been released (zero deadlock risk and minimal peak VRAM). */
  if (handled_batch && !progress.get_cancel() && !have_error()) {
    for (const size_t idx : fallback_indices) {
      if (progress.get_cancel() || have_error()) {
        break;
      }
      const bool fallback_refit = refits[idx] &&
                                  static_cast<BVHOptiX *>(bvhs[idx])->traversable_handle != 0;
      build_bvh(bvhs[idx], progress, fallback_refit);
    }
  }

  if (have_error()) {
    progress.set_error("Failed to build OptiX acceleration structure");
  }

  return handled_batch;
}
/* BEVEL: BV-OPTIX-ASYNC-BVH end */

void OptiXDevice::build_bvh(BVH *bvh, Progress &progress, bool refit)
{
  const bool use_fast_trace_bvh = (bvh->params.bvh_type == BVH_TYPE_STATIC);

  free_bvh_memory_delayed();

  BVHOptiX *const bvh_optix = static_cast<BVHOptiX *>(bvh);

  progress.set_substatus("Building OptiX acceleration structure");

  if (!bvh->params.top_level) {
    assert(bvh->objects.size() == 1 && bvh->geometry.size() == 1);

    /* Refit is only possible in viewport for now (because AS is built with
     * OPTIX_BUILD_FLAG_ALLOW_UPDATE only there, see above). */
    OptixBuildOperation operation = OPTIX_BUILD_OPERATION_BUILD;
    if (refit && !use_fast_trace_bvh) {
      assert(bvh_optix->traversable_handle != 0);
      operation = OPTIX_BUILD_OPERATION_UPDATE;
    }
    else {
      bvh_optix->as_data->free();
      bvh_optix->traversable_handle = 0;
    }

    /* Build bottom level acceleration structures (BLAS). */
    Geometry *const geom = bvh->geometry[0];
    if (geom->is_hair()) {
      /* Build BLAS for curve primitives. */
      Hair *const hair = static_cast<Hair *const>(geom);
      if (hair->num_segments() == 0) {
        return;
      }

      const size_t num_segments = hair->num_segments();

      size_t num_motion_steps = 1;
      const Attribute *attr_P = hair->attributes.find(ATTR_STD_POSITION);
      const Attribute *attr_R = hair->attributes.find(ATTR_STD_RADIUS);
      if (pipeline_options.usesMotionBlur && hair->get_use_motion_blur() && attr_P->has_motion()) {
        num_motion_steps = hair->get_motion_steps();
      }

      device_vector<OptixAabb> aabb_data(this, "optix temp aabb data", MEM_READ_ONLY);
      device_vector<int> index_data(this, "optix temp index data", MEM_READ_ONLY);
      device_vector<float4> vertex_data(this, "optix temp vertex data", MEM_READ_ONLY);
      /* Four control points for each curve segment. */
      size_t num_vertices = num_segments * 4;
      if (hair->curve_shape == CURVE_THICK_LINEAR) {
        num_vertices = hair->num_keys();
        index_data.alloc(num_segments);
        vertex_data.alloc(num_vertices * num_motion_steps);
      }
      else if (hair->curve_shape == CURVE_THICK) {
        num_vertices = hair->num_keys() + 2 * hair->num_curves();
        index_data.alloc(num_segments);
        vertex_data.alloc(num_vertices * num_motion_steps);
      }
      else {
        aabb_data.alloc(num_segments * num_motion_steps);
      }

      /* Get AABBs for each motion step. */
      for (size_t step = 0; step < num_motion_steps; ++step) {
        const packed_float3 *keys = attr_P->data_at_time_step<packed_float3>(step,
                                                                             num_motion_steps);
        const float *curve_radius_step = attr_R->data_at_time_step<float>(step, num_motion_steps);

        if (hair->curve_shape == CURVE_THICK || hair->curve_shape == CURVE_THICK_LINEAR) {
          for (size_t curve_index = 0, segment_index = 0, vertex_index = step * num_vertices;
               curve_index < hair->num_curves();
               ++curve_index)
          {
            const Hair::Curve curve = hair->get_curve(curve_index);

            if (hair->curve_shape == CURVE_THICK_LINEAR) {
              const int first_key_index = curve.first_key;

              for (int k = 0; k < curve.num_segments(); ++k) {
                if (step == 0) {
                  index_data[segment_index++] = vertex_index;
                }
                vertex_data[vertex_index++] = make_float4(float3(keys[first_key_index + k]),
                                                          curve_radius_step[first_key_index + k]);
              }

              const int last_key_index = first_key_index + curve.num_keys - 1;
              vertex_data[vertex_index++] = make_float4(float3(keys[last_key_index]),
                                                        curve_radius_step[last_key_index]);
            }
            else {
              const int first_key_index = curve.first_key;
              vertex_data[vertex_index++] = make_float4(float3(keys[first_key_index]),
                                                        curve_radius_step[first_key_index]);

              for (int k = 0; k < curve.num_segments(); ++k) {
                if (step == 0) {
                  index_data[segment_index++] = vertex_index - 1;
                }
                vertex_data[vertex_index++] = make_float4(float3(keys[first_key_index + k]),
                                                          curve_radius_step[first_key_index + k]);
              }

              const int last_key_index = first_key_index + curve.num_keys - 1;
              vertex_data[vertex_index++] = make_float4(float3(keys[last_key_index]),
                                                        curve_radius_step[last_key_index]);
              vertex_data[vertex_index++] = make_float4(float3(keys[last_key_index]),
                                                        curve_radius_step[last_key_index]);
            }
          }
        }
        else {
          for (size_t curve_index = 0, i = 0; curve_index < hair->num_curves(); ++curve_index) {
            const Hair::Curve curve = hair->get_curve(curve_index);

            for (int segment = 0; segment < curve.num_segments(); ++segment, ++i) {
              BoundBox bounds = BoundBox::empty;
              curve.bounds_grow(segment, keys, curve_radius_step, bounds);

              const size_t index = step * num_segments + i;
              aabb_data[index].minX = bounds.min.x;
              aabb_data[index].minY = bounds.min.y;
              aabb_data[index].minZ = bounds.min.z;
              aabb_data[index].maxX = bounds.max.x;
              aabb_data[index].maxY = bounds.max.y;
              aabb_data[index].maxZ = bounds.max.z;
            }
          }
        }
      }

      /* Upload AABB data to GPU. */
      aabb_data.copy_to_device();
      index_data.copy_to_device();
      vertex_data.copy_to_device();

      vector<device_ptr> aabb_ptrs;
      aabb_ptrs.reserve(num_motion_steps);
      vector<device_ptr> width_ptrs;
      vector<device_ptr> vertex_ptrs;
      width_ptrs.reserve(num_motion_steps);
      vertex_ptrs.reserve(num_motion_steps);
      for (size_t step = 0; step < num_motion_steps; ++step) {
        aabb_ptrs.push_back(aabb_data.device_pointer + step * num_segments * sizeof(OptixAabb));
        const device_ptr base_ptr = vertex_data.device_pointer +
                                    step * num_vertices * sizeof(float4);
        width_ptrs.push_back(base_ptr + 3 * sizeof(float)); /* Offset by vertex size. */
        vertex_ptrs.push_back(base_ptr);
      }

      /* BEVEL: BV-OPTIX-ASYNC-BVH begin */
      unsigned int build_flags = compute_geom_build_flags(geom);
      /* BEVEL: BV-OPTIX-ASYNC-BVH end */
      OptixBuildInput build_input = {};
      if (hair->curve_shape != CURVE_RIBBON) {
        build_input.type = OPTIX_BUILD_INPUT_TYPE_CURVES;
        if (hair->curve_shape == CURVE_THICK_LINEAR) {
          build_input.curveArray.curveType = OPTIX_PRIMITIVE_TYPE_ROUND_LINEAR;
        }
        else {
          build_input.curveArray.curveType = OPTIX_PRIMITIVE_TYPE_ROUND_CATMULLROM;
        }
        build_input.curveArray.numPrimitives = num_segments;
        build_input.curveArray.vertexBuffers = (CUdeviceptr *)vertex_ptrs.data();
        build_input.curveArray.numVertices = num_vertices;
        build_input.curveArray.vertexStrideInBytes = sizeof(float4);
        build_input.curveArray.widthBuffers = (CUdeviceptr *)width_ptrs.data();
        build_input.curveArray.widthStrideInBytes = sizeof(float4);
        build_input.curveArray.indexBuffer = (CUdeviceptr)index_data.device_pointer;
        build_input.curveArray.indexStrideInBytes = sizeof(int);
        build_input.curveArray.flag = build_flags;
        build_input.curveArray.primitiveIndexOffset = hair->curve_segment_offset;
      }
      else {
        build_input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
        build_input.customPrimitiveArray.aabbBuffers = (CUdeviceptr *)aabb_ptrs.data();
        build_input.customPrimitiveArray.numPrimitives = num_segments;
        build_input.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
        build_input.customPrimitiveArray.flags = &build_flags;
        build_input.customPrimitiveArray.numSbtRecords = 1;
        build_input.customPrimitiveArray.primitiveIndexOffset = hair->curve_segment_offset;
      }

      if (!build_optix_bvh(bvh_optix, operation, build_input, num_motion_steps)) {
        progress.set_error("Failed to build OptiX acceleration structure");
      }
    }
    else if (geom->is_mesh() || geom->is_volume()) {
      /* Build BLAS for triangle primitives. */
      Mesh *const mesh = static_cast<Mesh *const>(geom);
      if (mesh->num_triangles() == 0) {
        return;
      }

      const size_t num_verts = mesh->num_verts();

      size_t num_motion_steps = 1;
      const Attribute *attr_P = mesh->attributes.find(ATTR_STD_POSITION);
      if (pipeline_options.usesMotionBlur && mesh->get_use_motion_blur() && attr_P->has_motion()) {
        num_motion_steps = mesh->get_motion_steps();
      }

      device_vector<int> index_data(this, "optix temp index data", MEM_READ_ONLY);
      index_data.alloc(mesh->get_triangles().size());
      memcpy(index_data.data(),
             mesh->get_triangles().data(),
             mesh->get_triangles().size() * sizeof(int));
      device_vector<packed_float3> vertex_data(this, "optix temp vertex data", MEM_READ_ONLY);
      vertex_data.alloc(num_verts * num_motion_steps);

      for (size_t step = 0; step < num_motion_steps; ++step) {
        const packed_float3 *verts = attr_P->data_at_time_step<packed_float3>(step,
                                                                              num_motion_steps);
        std::copy_n(verts, num_verts, vertex_data.data() + num_verts * step);
      }

      /* Upload triangle data to GPU. */
      index_data.copy_to_device();
      vertex_data.copy_to_device();

      vector<device_ptr> vertex_ptrs;
      vertex_ptrs.reserve(num_motion_steps);
      for (size_t step = 0; step < num_motion_steps; ++step) {
        vertex_ptrs.push_back(vertex_data.device_pointer +
                              num_verts * step * sizeof(packed_float3));
      }

      /* BEVEL: BV-OPTIX-ASYNC-BVH begin */
      unsigned int build_flags = compute_geom_build_flags(geom);
      /* BEVEL: BV-OPTIX-ASYNC-BVH end */
      OptixBuildInput build_input = {};
      build_input.type = OPTIX_BUILD_INPUT_TYPE_TRIANGLES;
      build_input.triangleArray.vertexBuffers = (CUdeviceptr *)vertex_ptrs.data();
      build_input.triangleArray.numVertices = num_verts;
      build_input.triangleArray.vertexFormat = OPTIX_VERTEX_FORMAT_FLOAT3;
      build_input.triangleArray.vertexStrideInBytes = sizeof(packed_float3);
      build_input.triangleArray.indexBuffer = index_data.device_pointer;
      build_input.triangleArray.numIndexTriplets = mesh->num_triangles();
      build_input.triangleArray.indexFormat = OPTIX_INDICES_FORMAT_UNSIGNED_INT3;
      build_input.triangleArray.indexStrideInBytes = 3 * sizeof(int);
      build_input.triangleArray.flags = &build_flags;
      /* The SBT does not store per primitive data since Cycles already allocates separate
       * buffers for that purpose. OptiX does not allow this to be zero though, so just pass in
       * one and rely on that having the same meaning in this case. */
      build_input.triangleArray.numSbtRecords = 1;
      build_input.triangleArray.primitiveIndexOffset = mesh->prim_offset;

      if (!build_optix_bvh(bvh_optix, operation, build_input, num_motion_steps)) {
        progress.set_error("Failed to build OptiX acceleration structure");
      }
    }
    else if (geom->is_pointcloud()) {
      /* Build BLAS for points primitives. */
      PointCloud *const pointcloud = static_cast<PointCloud *const>(geom);
      const size_t num_points = pointcloud->num_points();
      if (num_points == 0) {
        return;
      }

      size_t num_motion_steps = 1;
      Attribute *attr_P = pointcloud->attributes.find(ATTR_STD_POSITION);
      Attribute *attr_R = pointcloud->attributes.find(ATTR_STD_RADIUS);
      if (pipeline_options.usesMotionBlur && pointcloud->get_use_motion_blur() &&
          attr_P->has_motion())
      {
        num_motion_steps = pointcloud->get_motion_steps();
      }

      device_vector<OptixAabb> aabb_data(this, "optix temp aabb data", MEM_READ_ONLY);
      aabb_data.alloc(num_points * num_motion_steps);

      /* Get AABBs for each motion step. */
      for (size_t step = 0; step < num_motion_steps; ++step) {
        const packed_float3 *points = attr_P->data_at_time_step<packed_float3>(step,
                                                                               num_motion_steps);
        const float *radius = attr_R->data_at_time_step<float>(step, num_motion_steps);

        for (size_t i = 0; i < num_points; ++i) {
          const PointCloud::Point point = pointcloud->get_point(i);
          BoundBox bounds = BoundBox::empty;
          point.bounds_grow(points, radius, bounds);

          const size_t index = step * num_points + i;
          aabb_data[index].minX = bounds.min.x;
          aabb_data[index].minY = bounds.min.y;
          aabb_data[index].minZ = bounds.min.z;
          aabb_data[index].maxX = bounds.max.x;
          aabb_data[index].maxY = bounds.max.y;
          aabb_data[index].maxZ = bounds.max.z;
        }
      }

      /* Upload AABB data to GPU. */
      aabb_data.copy_to_device();

      vector<device_ptr> aabb_ptrs;
      aabb_ptrs.reserve(num_motion_steps);
      for (size_t step = 0; step < num_motion_steps; ++step) {
        aabb_ptrs.push_back(aabb_data.device_pointer + step * num_points * sizeof(OptixAabb));
      }

      /* BEVEL: BV-OPTIX-ASYNC-BVH begin */
      unsigned int build_flags = compute_geom_build_flags(geom);
      /* BEVEL: BV-OPTIX-ASYNC-BVH end */
      OptixBuildInput build_input = {};
      build_input.type = OPTIX_BUILD_INPUT_TYPE_CUSTOM_PRIMITIVES;
      build_input.customPrimitiveArray.aabbBuffers = (CUdeviceptr *)aabb_ptrs.data();
      build_input.customPrimitiveArray.numPrimitives = num_points;
      build_input.customPrimitiveArray.strideInBytes = sizeof(OptixAabb);
      build_input.customPrimitiveArray.flags = &build_flags;
      build_input.customPrimitiveArray.numSbtRecords = 1;
      build_input.customPrimitiveArray.primitiveIndexOffset = pointcloud->prim_offset;

      if (!build_optix_bvh(bvh_optix, operation, build_input, num_motion_steps)) {
        progress.set_error("Failed to build OptiX acceleration structure");
      }
    }
  }
  else {
    unsigned int num_instances = 0;
    unsigned int max_num_instances = 0xFFFFFFFF;

    /* BEVEL: BV-OPTIX-TLAS-REFIT begin */
    const bool tlas_refit_candidate = bevel_async_bvh_active() && refit && !use_fast_trace_bvh &&
                                      !pipeline_options.usesMotionBlur &&
                                      bvh_optix->traversable_handle != 0 && bvh_optix->as_data &&
                                      bvh_optix->as_data->device_pointer != 0;
    if (!tlas_refit_candidate) {
      bvh_optix->as_data->free();
      bvh_optix->traversable_handle = 0;
      bvh_optix->bevel_tlas_num_instances = 0;
    }
    bvh_optix->motion_transform_data->free();
    /* BEVEL: BV-OPTIX-TLAS-REFIT end */

    optixDeviceContextGetProperty(context,
                                  OPTIX_DEVICE_PROPERTY_LIMIT_MAX_INSTANCE_ID,
                                  &max_num_instances,
                                  sizeof(max_num_instances));
    /* Do not count first bit, which is used to distinguish instanced and non-instanced objects. */
    max_num_instances >>= 1;
    if (bvh->objects.size() > max_num_instances) {
      progress.set_error(
          "Failed to build OptiX acceleration structure because there are too many instances");
      return;
    }

    /* Fill instance descriptions. */
    device_vector<OptixInstance> instances(this, "optix tlas instances", MEM_READ_ONLY);
    instances.alloc(bvh->objects.size());

    /* Calculate total motion transform size and allocate memory for them. */
    size_t motion_transform_offset = 0;
    /* BEVEL: BV-OPTIX-TLAS-REFIT begin */
    vector<uint8_t> motion_transform_host;
    vector<std::pair<unsigned int, CUdeviceptr>> motion_transform_instances;
    /* BEVEL: BV-OPTIX-TLAS-REFIT end */
    if (pipeline_options.usesMotionBlur) {
      size_t total_motion_transform_size = 0;
      for (Object *const ob : bvh->objects) {
        if (ob->is_traceable() && ob->use_motion()) {
          total_motion_transform_size = align_up(total_motion_transform_size,
                                                 OPTIX_TRANSFORM_BYTE_ALIGNMENT);
          const size_t motion_keys = max(ob->get_motion().size(), (size_t)2) - 2;
          total_motion_transform_size = total_motion_transform_size +
                                        sizeof(OptixSRTMotionTransform) +
                                        motion_keys * sizeof(OptixSRTData);
        }
      }

      assert(bvh_optix->motion_transform_data->device == this);
      bvh_optix->motion_transform_data->alloc_to_device(total_motion_transform_size);
      if (total_motion_transform_size > 0) {
        if (!bvh_optix->motion_transform_data->device_pointer) {
          progress.set_error("Failed to allocate OptiX motion transform buffer");
          return;
        }
        motion_transform_host.resize(total_motion_transform_size, 0);
      }
    }

    /* BEVEL: BV-OPTIX-HW-TRACE begin */
    const bool hw_trace_disabled = bevel_optix_hw_trace_disabled_by_env();
    bool has_vis_mask_fallback = false;
    int max_device_index = -1;
    for (Object *ob : bvh->objects) {
      const int dev_idx = ob->get_device_index();
      if (dev_idx > max_device_index) {
        max_device_index = dev_idx;
      }
    }
    const bool track_direct_blas = !hw_trace_disabled && (max_device_index >= 0);
    if (track_direct_blas) {
      bevel_object_blas_handle.alloc(static_cast<size_t>(max_device_index) + 1);
      memset(bevel_object_blas_handle.data(),
             0,
             bevel_object_blas_handle.size() * sizeof(uint64_t));
    }
    bool any_direct_blas = false;
    bool all_meshes_have_direct_blas = true;
    /* BEVEL: BV-OPTIX-HW-TRACE end */

    for (Object *ob : bvh->objects) {
      /* Skip non-traceable objects. */
      if (!ob->is_traceable()) {
        continue;
      }

      BVHOptiX *const blas = static_cast<BVHOptiX *>(ob->get_geometry()->bvh.get());
      OptixTraversableHandle handle = blas->traversable_handle;
      if (handle == 0) {
        continue;
      }

      OptixInstance &instance = instances[num_instances++];
      memset(&instance, 0, sizeof(instance));

      /* Clear transform to identity matrix. */
      instance.transform[0] = 1.0f;
      instance.transform[5] = 1.0f;
      instance.transform[10] = 1.0f;

      /* Set user instance ID to object index. */
      instance.instanceId = ob->get_device_index();

      /* Add some of the object visibility bits to the mask.
       * __prim_visibility contains the combined visibility bits of all instances, so is not
       * reliable if they differ between instances. But the OptiX visibility mask can only contain
       * 8 bits, so have to trade-off here and select just a few important ones.
       */
      instance.visibilityMask = ob->visibility_for_tracing() & 0xFF;

      /* Have to have at least one bit in the mask, or else instance would always be culled. */
      if (0 == instance.visibilityMask) {
        instance.visibilityMask = 0xFF;
        /* BEVEL: BV-OPTIX-HW-TRACE begin */
        has_vis_mask_fallback = true;
        /* BEVEL: BV-OPTIX-HW-TRACE end */
      }

      /* BEVEL: BV-OPTIX-HW-TRACE begin */
      {
        const Geometry *const geom = ob->get_geometry();
        const bool is_mesh = geom->is_mesh();
        const bool is_volume = geom->is_volume();
        bool recorded_direct_blas = false;
        if (track_direct_blas) {
          const bool obj_or_geom_motion = ob->use_motion() || geom->has_motion_blur();
          if (bevel_optix_direct_blas_eligible(true,
                                               handle != 0,
                                               is_mesh,
                                               is_volume,
                                               pipeline_options.usesMotionBlur,
                                               obj_or_geom_motion))
          {
            const int dev_idx = ob->get_device_index();
            if (dev_idx >= 0 && static_cast<size_t>(dev_idx) < bevel_object_blas_handle.size()) {
              bevel_object_blas_handle[dev_idx] = static_cast<uint64_t>(handle);
              any_direct_blas = true;
              recorded_direct_blas = true;
            }
          }
        }
        if (is_mesh && !is_volume && !recorded_direct_blas) {
          all_meshes_have_direct_blas = false;
        }
      }
      /* BEVEL: BV-OPTIX-HW-TRACE end */

      if (ob->get_geometry()->is_hair()) {
        const Hair *hair = static_cast<const Hair *>(ob->get_geometry());
        if (hair->curve_shape == CURVE_RIBBON) {
          instance.sbtOffset = PG_HITD_CURVE_RIBBON - PG_HITD;

          /* Also skip curve ribbons in local trace calls. */
          instance.visibilityMask |= 4;
        }
        else if (hair->curve_shape == CURVE_THICK_LINEAR) {
          instance.sbtOffset = PG_HITD_CURVE_LINEAR - PG_HITD;
          if (pipeline_options.usesMotionBlur && hair->has_motion_blur()) {
            instance.sbtOffset = PG_HITD_CURVE_LINEAR_MOTION - PG_HITD;
          }
        }
        else {
          if (pipeline_options.usesMotionBlur && hair->has_motion_blur()) {
            /* Select between motion blur and non-motion blur built-in intersection module. */
            instance.sbtOffset = PG_HITD_MOTION - PG_HITD;
          }
        }
      }
      else if (ob->get_geometry()->is_pointcloud()) {
        /* Use the hit group that has an intersection program for point clouds. */
        instance.sbtOffset = PG_HITD_POINTCLOUD - PG_HITD;

        /* Also skip point clouds in local trace calls. */
        instance.visibilityMask |= 4;
      }
      /* Can disable __anyhit__kernel_optix_visibility_test by default (except for thick curves,
       * since it needs to filter out end-caps there).
       *
       * It is enabled where necessary (visibility mask exceeds 8 bits or the other any-hit
       * programs like __anyhit__kernel_optix_shadow_all_hit) via OPTIX_RAY_FLAG_ENFORCE_ANYHIT.
       */
      instance.flags = OPTIX_INSTANCE_FLAG_DISABLE_ANYHIT;

      /* Insert motion traversable if object has motion. */
      if (pipeline_options.usesMotionBlur && ob->use_motion()) {
        size_t motion_keys = max(ob->get_motion().size(), (size_t)2) - 2;
        size_t motion_transform_size = sizeof(OptixSRTMotionTransform) +
                                       motion_keys * sizeof(OptixSRTData);

        motion_transform_offset = align_up(motion_transform_offset,
                                           OPTIX_TRANSFORM_BYTE_ALIGNMENT);
        const size_t current_offset = motion_transform_offset;
        CUdeviceptr motion_transform_gpu = bvh_optix->motion_transform_data->device_pointer +
                                           current_offset;
        motion_transform_offset += motion_transform_size;

        /* BEVEL: BV-OPTIX-TLAS-REFIT begin */
        /* Pack motion transform into contiguous host staging vector for a single batched upload.
         */
        OptixSRTMotionTransform *motion_transform = reinterpret_cast<OptixSRTMotionTransform *>(
            motion_transform_host.data() + current_offset);
        motion_transform->child = handle;
        motion_transform->motionOptions.numKeys = ob->get_motion().size();
        motion_transform->motionOptions.flags = OPTIX_MOTION_FLAG_NONE;
        motion_transform->motionOptions.timeBegin = 0.0f;
        motion_transform->motionOptions.timeEnd = 1.0f;

        OptixSRTData *const srt_data = motion_transform->srtData;
        array<DecomposedTransform> decomp(ob->get_motion().size());
        transform_motion_decompose(
            decomp.data(), ob->get_motion().data(), ob->get_motion().size());

        for (size_t i = 0; i < ob->get_motion().size(); ++i) {
          /* Scale. */
          srt_data[i].sx = decomp[i].y.w; /* scale.x.x */
          srt_data[i].sy = decomp[i].z.w; /* scale.y.y */
          srt_data[i].sz = decomp[i].w.w; /* scale.z.z */

          /* Shear. */
          srt_data[i].a = decomp[i].z.x; /* scale.x.y */
          srt_data[i].b = decomp[i].z.y; /* scale.x.z */
          srt_data[i].c = decomp[i].w.x; /* scale.y.z */
          assert(decomp[i].z.z == 0.0f); /* scale.y.x */
          assert(decomp[i].w.y == 0.0f); /* scale.z.x */
          assert(decomp[i].w.z == 0.0f); /* scale.z.y */

          /* Pivot point. */
          srt_data[i].pvx = 0.0f;
          srt_data[i].pvy = 0.0f;
          srt_data[i].pvz = 0.0f;

          /* Rotation. */
          srt_data[i].qx = decomp[i].x.x;
          srt_data[i].qy = decomp[i].x.y;
          srt_data[i].qz = decomp[i].x.z;
          srt_data[i].qw = decomp[i].x.w;

          /* Translation. */
          srt_data[i].tx = decomp[i].y.x;
          srt_data[i].ty = decomp[i].y.y;
          srt_data[i].tz = decomp[i].y.z;
        }

        motion_transform_instances.emplace_back(num_instances - 1, motion_transform_gpu);
        /* BEVEL: BV-OPTIX-TLAS-REFIT end */
      }
      else {
        instance.traversableHandle = handle;

        if (ob->get_geometry()->is_instanced()) {
          /* Set transform matrix. */
          memcpy(instance.transform, &ob->get_tfm(), sizeof(instance.transform));
        }
      }
    }

    /* BEVEL: BV-OPTIX-TLAS-REFIT begin */
    /* Upload all motion transforms in one contiguous HtoD copy, then resolve handles. */
    if (motion_transform_offset > 0) {
      const CUDAContextScope scope(this);
      cuda_assert(cuMemcpyHtoD(bvh_optix->motion_transform_data->device_pointer,
                               motion_transform_host.data(),
                               motion_transform_offset));
      for (const auto &entry : motion_transform_instances) {
        optix_assert(optixConvertPointerToTraversableHandle(
            context,
            entry.second,
            OPTIX_TRAVERSABLE_TYPE_SRT_MOTION_TRANSFORM,
            &instances[entry.first].traversableHandle));
      }
    }
    /* BEVEL: BV-OPTIX-TLAS-REFIT end */

    /* Upload instance descriptions. */
    instances.resize(num_instances);
    instances.copy_to_device();

    /* Build top-level acceleration structure (TLAS) */
    OptixBuildInput build_input = {};
    build_input.type = OPTIX_BUILD_INPUT_TYPE_INSTANCES;
    build_input.instanceArray.instances = instances.device_pointer;
    build_input.instanceArray.numInstances = num_instances;

    /* BEVEL: BV-OPTIX-TLAS-REFIT begin */
    OptixBuildOperation tlas_op = OPTIX_BUILD_OPERATION_BUILD;
    if (tlas_refit_candidate && num_instances > 0 &&
        num_instances == bvh_optix->bevel_tlas_num_instances)
    {
      const CUDAContextScope scope(this);
      OptixAccelBuildOptions probe_opts = {};
      probe_opts.operation = OPTIX_BUILD_OPERATION_UPDATE;
      probe_opts.buildFlags = OPTIX_BUILD_FLAG_PREFER_FAST_BUILD | OPTIX_BUILD_FLAG_ALLOW_UPDATE;
      OptixAccelBufferSizes probe_sizes = {};
      if (optixAccelComputeMemoryUsage(context, &probe_opts, &build_input, 1, &probe_sizes) ==
              OPTIX_SUCCESS &&
          bvh_optix->as_data->device_size >= probe_sizes.outputSizeInBytes)
      {
        tlas_op = OPTIX_BUILD_OPERATION_UPDATE;
      }
    }
    if (tlas_op == OPTIX_BUILD_OPERATION_BUILD && tlas_refit_candidate) {
      bvh_optix->as_data->free();
      bvh_optix->traversable_handle = 0;
      bvh_optix->bevel_tlas_num_instances = 0;
    }

    if (!build_optix_bvh(bvh_optix, tlas_op, build_input, 0)) {
      bvh_optix->bevel_tlas_num_instances = 0;
      progress.set_error("Failed to build OptiX acceleration structure");
    }
    else {
      bvh_optix->bevel_tlas_num_instances = (!use_fast_trace_bvh &&
                                             !pipeline_options.usesMotionBlur) ?
                                                num_instances :
                                                0;
    }
    /* BEVEL: BV-OPTIX-TLAS-REFIT end */
    tlas_handle = bvh_optix->traversable_handle;

    /* BEVEL: BV-OPTIX-HW-TRACE begin */
    bevel_has_vis_mask_fallback_ = has_vis_mask_fallback;
    if (track_direct_blas && any_direct_blas && !have_error()) {
      bevel_object_blas_handle.copy_to_device();
      bevel_object_blas_valid_ = (bevel_object_blas_handle.device_pointer != 0);
    }
    else {
      bevel_object_blas_handle.free();
      bevel_object_blas_valid_ = false;
    }
    bevel_all_meshes_have_direct_blas_ = bevel_object_blas_valid_ && any_direct_blas &&
                                         all_meshes_have_direct_blas;
    bevel_update_optix_hw_trace_params();
    /* BEVEL: BV-OPTIX-HW-TRACE end */
  }
}

void OptiXDevice::release_bvh(BVH *bvh)
{
  thread_scoped_lock lock(delayed_free_bvh_mutex);
  /* Do delayed free of BVH memory, since geometry holding BVH might be deleted
   * while GPU is still rendering. */
  BVHOptiX *const bvh_optix = static_cast<BVHOptiX *>(bvh);

  delayed_free_bvh_memory.emplace_back(std::move(bvh_optix->as_data));
  delayed_free_bvh_memory.emplace_back(std::move(bvh_optix->motion_transform_data));
  bvh_optix->traversable_handle = 0;
  /* BEVEL: BV-OPTIX-TLAS-REFIT begin */
  bvh_optix->bevel_tlas_num_instances = 0;
  /* BEVEL: BV-OPTIX-TLAS-REFIT end */
  /* BEVEL: BV-OPTIX-HW-TRACE begin */
  if (bvh->params.top_level) {
    bevel_object_blas_valid_ = false;
    bevel_all_meshes_have_direct_blas_ = false;
    bevel_optix_flags_ &= ~(BEVEL_OPTIX_FLAG_DIRECT_BLAS_ENABLED |
                            BEVEL_OPTIX_FLAG_SUBSURFACE_SINGLE_GAS);
    if (bevel_variant_pipeline_ && cuContext != nullptr && launch_params.device_pointer != 0) {
      uint64_t null_blas_ptr = 0ULL;
      update_launch_params(offsetof(KernelParamsOptiX, bevel_object_blas_handle),
                           &null_blas_ptr,
                           sizeof(null_blas_ptr));
      update_launch_params(offsetof(KernelParamsOptiX, bevel_optix_flags),
                           &bevel_optix_flags_,
                           sizeof(bevel_optix_flags_));
    }
    bevel_object_blas_handle.free();
  }
  /* BEVEL: BV-OPTIX-HW-TRACE end */
}

void OptiXDevice::free_bvh_memory_delayed()
{
  thread_scoped_lock lock(delayed_free_bvh_mutex);
  delayed_free_bvh_memory.free_memory();
}

/* BEVEL: BV-B9-1 begin */
void OptiXDevice::bevel_flush_delayed_frees()
{
  if (!cuContext) {
    return;
  }
  const CUDAContextScope scope(this);
  free_bvh_memory_delayed();
}
/* BEVEL: BV-B9-1 end */

void OptiXDevice::const_copy_to(const char *name, void *host, const size_t size)
{
  /* Set constant memory for CUDA module. */
  CUDADevice::const_copy_to(name, host, size);

  if (strcmp(name, "data") == 0) {
    assert(size <= sizeof(KernelData));

    /* Update traversable handle (since it is different for each device on multi devices). */
    KernelData *const data = (KernelData *)host;
    *(OptixTraversableHandle *)&data->device_bvh = tlas_handle;

    update_launch_params(offsetof(KernelParamsOptiX, data), host, size);
    /* BEVEL: P15-B3b begin */
    /* Keep OptiX `launch_params.data.integrator.transparent_shadows` strictly 0 whenever the
     * loaded Bevel modules bound it to 0 (prevents validation mismatches if `ShaderManager` /
     * Lookdev Clay transiently set it from unreferenced `scene->default_volume` without
     * re-running `Integrator::device_update()`, while leaving `host` untouched for CUDA). */
    constexpr size_t kTransparentShadowsOffset = offsetof(KernelData, integrator) +
                                                 offsetof(KernelIntegrator, transparent_shadows);
    if (bevel_variant_pipeline_ && bevel_bound_transparent_shadows_zero_ &&
        size >= kTransparentShadowsOffset + sizeof(int) &&
        data->integrator.transparent_shadows != 0)
    {
      int zero = 0;
      update_launch_params(
          offsetof(KernelParamsOptiX, data) + kTransparentShadowsOffset, &zero, sizeof(zero));
    }
    /* BEVEL: P15-B3b end */
    return;
  }

  /* Update data storage pointers in launch parameters. */
#  define KERNEL_DATA_ARRAY(data_type, data_name) \
    if (strcmp(name, #data_name) == 0) { \
      update_launch_params(offsetof(KernelParamsOptiX, data_name), host, size); \
      return; \
    }
  KERNEL_DATA_ARRAY(IntegratorStateGPU, integrator_state)
#  include "kernel/data_arrays.h"
#  undef KERNEL_DATA_ARRAY
}

void OptiXDevice::update_launch_params(const size_t offset, void *data, const size_t data_size)
{
  const CUDAContextScope scope(this);

  cuda_assert(cuMemcpyHtoD(launch_params.device_pointer + offset, data, data_size));
}

CCL_NAMESPACE_END

#endif /* WITH_OPTIX */
