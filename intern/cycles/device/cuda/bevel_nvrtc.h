/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: Phase 3A begin */
/* Safe dynamic NVRTC loader and in-memory CUBIN compiler for Bevel CUDA shading specialization.
 *
 * Never includes <nvrtc.h> and never links against nvrtc at build time: the 11 C-ABI entry points
 * are declared directly here and resolved at runtime from the installed CUDA Toolkit (or explicit
 * `BEVEL_NVRTC_PATH` override) with strict DLL search-order hygiene and a driver-version guard.
 * Never calls the CUDA Driver API. */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "util/defines.h"

CCL_NAMESPACE_BEGIN

using BevelNvrtcProgram = void *;
using BevelNvrtcResult = int;

static constexpr BevelNvrtcResult BEVEL_NVRTC_SUCCESS = 0;

/* Minimal 11-symbol C-ABI subset of NVIDIA's NVRTC runtime API. */
using BevelNvrtcVersionFn = BevelNvrtcResult (*)(int *major, int *minor);
using BevelNvrtcCreateProgramFn = BevelNvrtcResult (*)(BevelNvrtcProgram *prog,
                                                       const char *src,
                                                       const char *name,
                                                       int num_headers,
                                                       const char *const *headers,
                                                       const char *const *include_names);
using BevelNvrtcDestroyProgramFn = BevelNvrtcResult (*)(BevelNvrtcProgram *prog);
using BevelNvrtcCompileProgramFn = BevelNvrtcResult (*)(BevelNvrtcProgram prog,
                                                        int num_options,
                                                        const char *const *options);
using BevelNvrtcGetProgramLogSizeFn = BevelNvrtcResult (*)(BevelNvrtcProgram prog,
                                                           size_t *log_size_ret);
using BevelNvrtcGetProgramLogFn = BevelNvrtcResult (*)(BevelNvrtcProgram prog, char *log);
using BevelNvrtcGetCUBINSizeFn = BevelNvrtcResult (*)(BevelNvrtcProgram prog,
                                                      size_t *cubin_size_ret);
using BevelNvrtcGetCUBINFn = BevelNvrtcResult (*)(BevelNvrtcProgram prog, char *cubin);
using BevelNvrtcGetPTXSizeFn = BevelNvrtcResult (*)(BevelNvrtcProgram prog, size_t *ptx_size_ret);
using BevelNvrtcGetPTXFn = BevelNvrtcResult (*)(BevelNvrtcProgram prog, char *ptx);
using BevelNvrtcGetErrorStringFn = const char *(*)(BevelNvrtcResult result);

struct BevelNvrtcApi {
  BevelNvrtcVersionFn version = nullptr;
  BevelNvrtcCreateProgramFn create_program = nullptr;
  BevelNvrtcDestroyProgramFn destroy_program = nullptr;
  BevelNvrtcCompileProgramFn compile_program = nullptr;
  BevelNvrtcGetProgramLogSizeFn get_program_log_size = nullptr;
  BevelNvrtcGetProgramLogFn get_program_log = nullptr;
  BevelNvrtcGetCUBINSizeFn get_cubin_size = nullptr;
  BevelNvrtcGetCUBINFn get_cubin = nullptr;
  BevelNvrtcGetPTXSizeFn get_ptx_size = nullptr;
  BevelNvrtcGetPTXFn get_ptx = nullptr;
  BevelNvrtcGetErrorStringFn get_error_string = nullptr;

  int version_major = 0;
  int version_minor = 0;
  bool available = false;

  uint32_t version_code() const
  {
    return available ? uint32_t(version_major * 100 + version_minor) : 0u;
  }
};

struct BevelNvrtcCompileRequest {
  int sm_arch = 0;
  bool bevel_variant = false;
  bool use_nanovdb = false;
  uint64_t kernel_features = 0;
  uint64_t svm_mask_lo = 0;
  uint64_t svm_mask_hi = 0;
  /* BEVEL: Phase 5A + Phase 12..15 begin */
  uint64_t closure_mask = ~0ULL;
  uint32_t principled_lobe_mask = ~0U;
  int block_size = 0; /* 0 => slot default (128) */
  int max_regs = 0;   /* 0 => slot default (168 surface/volume, 128 shadow/light_bg) */
  int min_blocks = 0; /* 0 => derived from block_size/max_regs */
  uint32_t spec_flags = 0u; /* BEVEL_SPEC_FLAG_* scene-invariant bitmask */
  bool verbose_ptxas = false;
  /* BEVEL: Phase 5A + Phase 12..15 end */
  /* BEVEL: Phase 7B + Phase 12 begin */
  int max_closures = 64;    /* Specialized __MAX_CLOSURE__ in {4, 6, 8, 12, 16, 24, 32, 64} */
  int svm_stack_size = 255; /* Specialized BEVEL_SPEC_SVM_STACK_SIZE in {16..255} */
  bool slim_closure = false;
  bool no_dpdu = false;
  bool no_spectral = false;
  /* BEVEL: Phase 7B + Phase 12 end */
  int slot = 0;
  std::string source_dir;
};

/* BEVEL: Phase 13 begin */
/* CUDA Minor Version Compatibility (MVC) check for native SASS CUBINs compiled via
 * `nvrtcGetCUBIN` (`-arch=sm_XX`, never PTX):
 * - Any NVRTC version `<= cuda_driver_version` is compatible.
 * - For CUDA 11.x / 12.x / 13.x (`nvrtc_major >= 11`), any NVRTC sharing the same major version
 *   as `cuda_driver_version` is compatible under NVIDIA CUDA MVC (e.g. CUDA 13.4 NVRTC on a
 *   CUDA 13.2 driver `13020`), while cross-major newer NVRTC (e.g. 13.4 on 12.8 driver `12080`)
 *   and pre-MVC CUDA < 11 newer minor versions are rejected. */
bool bevel_nvrtc_version_compatible_with_driver(int nvrtc_major,
                                                int nvrtc_minor,
                                                int cuda_driver_version);
/* BEVEL: Phase 13 end */

/* BEVEL: Phase 5A begin */
/* Lightweight filesystem-only probe for the highest driver-compatible NVRTC library (exact/older
 * preferred over same-major MVC). Performs ZERO `LoadLibraryExW` / `dlopen` calls (< 0.2 ms) so
 * warm `.bvcs` cache hits never pay the 50-80 ms NVRTC DLL load penalty.
 * `cuda_driver_version` uses CUDA Driver API encoding (`major * 1000 + minor * 10`, e.g. 13040).
 * Returns the probed NVRTC version in the same `major * 1000 + minor * 10` encoding, or 0 if no
 * compatible NVRTC library is found. Honors `BEVEL_NVRTC_PATH`. */
int bevel_nvrtc_probe_version_lightweight(int cuda_driver_version);

/* Returns true iff NVRTC has been dynamically loaded via `LoadLibraryExW` / `dlopen` in this
 * process. Used by diagnostics and tests to prove warm renders load zero NVRTC DLLs. */
bool bevel_nvrtc_is_loaded();
/* BEVEL: Phase 5A end */

/* BEVEL: Phase 12 begin */
#ifdef _WIN32
struct BevelNvrtcWin32CandidateInfo {
  int major = 0;
  int minor = 0;
  int source_rank = 0; /* 2 = exe_dir, 1 = exe_dir/blender.shared, 0 = Program Files */
  std::string dll_path;
};

/* Collect compatible Win32 NVRTC candidates for an explicit application directory (and optionally
 * Program Files CUDA Toolkit installs) without loading any DLL. Exposed for unit tests. */
std::vector<BevelNvrtcWin32CandidateInfo> bevel_nvrtc_collect_win32_candidates_for_test(
    const std::string &app_dir,
    int cuda_driver_version,
    bool include_program_files = false);
#endif
/* BEVEL: Phase 12 end */

/* Thread-safe lazy initialization of NVRTC.
 * `cuda_driver_version` uses CUDA Driver API encoding (`major * 1000 + minor * 10`, e.g. 13040).
 * Returns `major * 100 + minor` (e.g. 1304) when a driver-compatible NVRTC library is available
 * (including same-major CUDA 11+ MVC), or 0 if unavailable / incompatible. Honors
 * `BEVEL_NVRTC_PATH`. */
uint32_t bevel_nvrtc_init(int cuda_driver_version);

/* BEVEL: Phase 15 P15-B1 begin */
/* Build the exact NVRTC option vector for `req` (pure host helper; performs zero NVRTC loads). */
std::vector<std::string> bevel_nvrtc_build_compile_options(const BevelNvrtcCompileRequest &req);
/* BEVEL: Phase 15 P15-B1 end */

/* Thread-safe NVRTC compilation of `bevel_shade_specialized.cu` directly to SASS CUBIN using
 * virtual in-memory STL shim headers (zero host MSVC / libc++ header dependency).
 * Returns true on success with non-empty `out_cubin`. */
bool bevel_nvrtc_compile_cubin(const BevelNvrtcCompileRequest &req,
                               std::vector<char> &out_cubin,
                               std::string &out_log);

CCL_NAMESPACE_END
/* BEVEL: Phase 3A end */
