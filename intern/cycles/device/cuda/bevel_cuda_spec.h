/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: Phase 3A begin */
/* Scene-specialized CUDA shading kernel cache and 3-thread asynchronous NVRTC compiler pool. */

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "util/defines.h"

CCL_NAMESPACE_BEGIN

static constexpr int BEVEL_CUDA_SPEC_NUM_SLOTS = 4;
/* BEVEL: Phase 5A + 7B + 8B + BV-VOL-SLOT3-L1 + Phase 12 + Phase 13 + Phase 14 + Phase 15 + ThinSSS + RC-Strip begin */
static constexpr uint32_t BEVEL_CUDA_SPEC_ABI_VERSION = 11u;

/* Scene-invariant KernelFilm / KernelIntegrator specialization flags hashed into
 * `BevelCudaSpecKey` and validated on every `CUDADevice::const_copy_to("data")`.
 * Default `0u` is conservative / unpruned (all generic paths kept). */
static constexpr uint32_t BEVEL_SPEC_FLAG_NO_DATA_PASSES = (1u << 0u);
static constexpr uint32_t BEVEL_SPEC_FLAG_NO_CLAMP = (1u << 1u);
static constexpr uint32_t BEVEL_SPEC_FLAG_NO_AO_BOUNCES = (1u << 2u);
static constexpr uint32_t BEVEL_SPEC_FLAG_NO_FILTER_GLOSSY = (1u << 3u);
static constexpr uint32_t BEVEL_SPEC_FLAG_NO_HOLDOUT = (1u << 4u);
/* BEVEL: Phase 15 P15-B1 end */

/* 12-bit Principled BSDF active-lobe bitmask (mirrors `scene/shader.h` and kernel headers). */
#ifndef BEVEL_PRINCIPLED_LOBE_BITS_DEFINED
#  define BEVEL_PRINCIPLED_LOBE_BITS_DEFINED
#  define BEVEL_PRINCIPLED_LOBE_ALPHA (1u << 0u)
#  define BEVEL_PRINCIPLED_LOBE_SHEEN (1u << 1u)
#  define BEVEL_PRINCIPLED_LOBE_COAT (1u << 2u)
#  define BEVEL_PRINCIPLED_LOBE_EMISSION (1u << 3u)
#  define BEVEL_PRINCIPLED_LOBE_METALLIC (1u << 4u)
#  define BEVEL_PRINCIPLED_LOBE_TRANSMISSION (1u << 5u)
#  define BEVEL_PRINCIPLED_LOBE_SUBSURFACE (1u << 6u)
#  define BEVEL_PRINCIPLED_LOBE_ANISOTROPIC (1u << 7u)
#  define BEVEL_PRINCIPLED_LOBE_THIN_FILM (1u << 8u)
#  define BEVEL_PRINCIPLED_LOBE_THIN_WALL (1u << 9u)
#  define BEVEL_PRINCIPLED_LOBE_OREN_NAYAR (1u << 10u)
#  define BEVEL_PRINCIPLED_LOBE_DISPERSION (1u << 11u)
#  define BEVEL_PRINCIPLED_LOBE_ALL 0x0FFFu
#endif
/* BEVEL: Phase 5A end */

enum BevelCudaSpecSlot : int {
  BEVEL_CUDA_SPEC_SLOT_SHADOW = 0,
  BEVEL_CUDA_SPEC_SLOT_SURFACE = 1,
  BEVEL_CUDA_SPEC_SLOT_LIGHT_BG = 2,
  BEVEL_CUDA_SPEC_SLOT_VOLUME = 3,
};

struct BevelCudaSpecKey {
  uint32_t abi_version = BEVEL_CUDA_SPEC_ABI_VERSION;
  uint32_t nvrtc_version = 0;  /* major * 100 + minor */
  int sm_arch = 0;             /* major * 10 + minor, e.g. 89 */
  bool bevel_variant = false;  /* true => -D__KERNEL_BEVEL_VARIANT__ */
  bool use_nanovdb = false;
  uint64_t kernel_features = 0;
  uint64_t svm_mask_lo = 0;
  uint64_t svm_mask_hi = 0;
  /* BEVEL: Phase 5A begin */
  uint64_t closure_mask = ~0ULL;
  uint32_t principled_lobe_mask = ~0U;
  /* BEVEL: Phase 5A end */
  /* BEVEL: Phase 7B begin */
  /* Per-slot domain SVM masks, bucketed MAX_CLOSURE, and bucketed SVM_STACK_SIZE.
   * When both `slot_svm_mask_lo[s]` and `slot_svm_mask_hi[s]` are 0, falls back to scene-wide
   * `svm_mask_lo` / `svm_mask_hi`. */
  uint64_t slot_svm_mask_lo[BEVEL_CUDA_SPEC_NUM_SLOTS] = {0, 0, 0, 0};
  uint64_t slot_svm_mask_hi[BEVEL_CUDA_SPEC_NUM_SLOTS] = {0, 0, 0, 0};
  int slot_max_closures[BEVEL_CUDA_SPEC_NUM_SLOTS] = {64, 64, 64, 64};
  int slot_svm_stack[BEVEL_CUDA_SPEC_NUM_SLOTS] = {255, 255, 255, 255};
  /* BEVEL: Phase 7B end */
  /* BEVEL: Phase 12 BV-SPEC-LMEM-SLIM begin */
  bool slim_closure = false;
  bool need_dpdu = true;
  bool need_spectral = true;
  /* BEVEL: Phase 12 BV-SPEC-LMEM-SLIM end */
  /* BEVEL: Phase 15 P15-B1 begin */
  uint32_t spec_flags = 0u;
  /* BEVEL: Phase 15 P15-B1 end */

  bool operator==(const BevelCudaSpecKey &o) const;
  bool operator!=(const BevelCudaSpecKey &o) const { return !(*this == o); }
};

/* Mask kernel_features down to shading-relevant bits so irrelevant flags don't cause misses. */
uint64_t bevel_cuda_spec_mask_features(uint64_t raw_features);

/* BEVEL: Phase 15 P15-B1 begin */
/* Derive 100%-lossless `BEVEL_SPEC_FLAG_*` scene-invariant flags from `KernelData`.
 * `has_holdout_objects` and `closure_mask` default conservatively (`true`, `~0ULL`) so
 * `BEVEL_SPEC_FLAG_NO_HOLDOUT` is emitted only when zero holdout objects AND zero holdout
 * closures AND no `FILTER_CLOSURE_TRANSPARENT` / baking are proven. */
uint32_t bevel_cuda_spec_derive_flags(const struct KernelData &data,
                                      bool has_holdout_objects = true,
                                      uint64_t closure_mask = ~0ULL);
/* BEVEL: Phase 15 P15-B1 end */

/* Extract 112-bit SVM usage mask from KernelSVMUsage, force-setting NODE_END & NODE_SHADER_JUMP. */
void bevel_cuda_spec_extract_svm_mask(const struct KernelSVMUsage &usage,
                                      uint64_t &out_lo,
                                      uint64_t &out_hi);

/* BEVEL: Phase 5A begin */
/* Expand recorded SVM closure mask (including virtual/composite closures such as
 * CLOSURE_BSDF_PRINCIPLED_ID, MULTI_GGX, PHYSICAL_CONDUCTOR, F82_CONDUCTOR, MIE, etc.) into the
 * complete set of runtime ShaderClosure::type bits that kernel/closure/bsdf.h and
 * kernel/svm/closure.h may allocate or dispatch. Safe fallback: raw_closure_mask == 0 -> ~0ULL. */
uint64_t bevel_cuda_spec_expand_closure_mask(uint64_t raw_closure_mask,
                                             uint32_t principled_lobe_mask);

/* True if `kernel_features` qualifies for the lean PBR 2-tier `(128, 128, 4) -> (128, 168, 3)`
 * surface occupancy ladder (no PRINCIPLED_HAIR). SUBSURFACE, VOLUME, and NODE_RAYTRACE are
 * eligible and spill/lmem-checked automatically via `ptxas`. */
bool bevel_cuda_spec_is_lean_pbr_profile(uint64_t kernel_features);

/* BEVEL: Phase 12 BV-SPEC-LMEM-SLIM begin */
/* True when 64-byte slim ShaderClosure (`-DBEVEL_SPEC_SLIM_CLOSURE`) is 100% lossless:
 * no SUBSURFACE / HAIR / PRINCIPLED_HAIR features, no anisotropic / sheen / subsurface
 * Principled lobes, no incompatible runtime closures (Sheen, Ashikhmin-Shirley, Principled Hair,
 * BSSRDF), and no anisotropic standalone Metallic/Glossy/Glass BSDF nodes. */
bool bevel_cuda_spec_can_use_slim_closure(uint64_t kernel_features,
                                          uint32_t principled_lobe_mask,
                                          uint64_t closure_mask,
                                          bool has_aniso_standalone = false);

/* True when `__DPDU__` (`ShaderData::dPdu` / `dPdv`) is required by features or SVM nodes.
 * False only when no bump / bump_state / hair / principled_hair / baking feature is set AND
 * the SVM mask contains none of NODE_GEOMETRY, NODE_TANGENT, NODE_SET_BUMP, NODE_ENTER_BUMP_EVAL,
 * NODE_SET_DISPLACEMENT, NODE_DISPLACEMENT, NODE_VECTOR_DISPLACEMENT, or any *_DERIVATIVE node. */
bool bevel_cuda_spec_needs_dpdu(uint64_t kernel_features,
                                uint64_t svm_mask_lo,
                                uint64_t svm_mask_hi);

/* True when `__SPECTRAL__` (`ShaderData::rand_wavelength`) is required (dispersion Principled
 * lobe, `NODE_WAVELENGTH` in SVM mask, or any active shader with `SD_REQUIRES_WAVELENGTH`). */
bool bevel_cuda_spec_needs_spectral(uint32_t principled_lobe_mask,
                                    uint64_t svm_mask_lo,
                                    uint64_t svm_mask_hi,
                                    bool has_shader_dispersion = false);

struct BevelSurfaceTierConfig {
  int block_size = 128;
  int max_regs = 168;
  int min_blocks = 3;
};

/* Ordered occupancy ladders per slot:
 * - SLOT_SURFACE: lean PBR {(128, 128, 4), (128, 168, 3)}, heavy {(128, 168, 3)}.
 * - SLOT_SHADOW: {(128, 96, 5), (128, 128, 4)}.
 * - SLOT_VOLUME: {(128, 128, 4), (128, 168, 3)}.
 * - SLOT_LIGHT_BG: {(128, 96, 5), (128, 128, 4)}. */
std::vector<BevelSurfaceTierConfig> bevel_cuda_spec_surface_tiers(uint64_t kernel_features);
std::vector<BevelSurfaceTierConfig> bevel_cuda_spec_shadow_tiers();
std::vector<BevelSurfaceTierConfig> bevel_cuda_spec_volume_tiers();
std::vector<BevelSurfaceTierConfig> bevel_cuda_spec_light_bg_tiers();

/* Effective MAX_CLOSURE for `slot` under `key`. Clamps SLOT_VOLUME to [4, 8], other slots to
 * [4, 64], and ensures SLOT_SHADOW meets MAX_VOLUME_CLOSURE when KERNEL_FEATURE_VOLUME is set
 * (since SLOT_SHADOW compiles `volume_shadow` / `ShaderDataVolumeStorage` from `shade_volume.h`). */
int bevel_cuda_spec_effective_slot_max_closures(const BevelCudaSpecKey &key,
                                                BevelCudaSpecSlot slot);

using BevelSurfaceTierCompileFn = std::function<bool(
    const BevelSurfaceTierConfig &tier, std::vector<char> &out_cubin, std::string &out_log)>;

/* Unified spill-checked & L1-thrash-guarded occupancy ladder across all 4 specialization slots:
 * - SLOT_SURFACE / SLOT_VOLUME: accepts higher-occupancy tier iff 0 spills and lmem/stack <= 2048 B.
 * - SLOT_SHADOW: accepts `(128, 96, 5)` iff 0 spills.
 * - SLOT_LIGHT_BG: accepts `(128, 96, 5)` iff 0 spills and 0 B lmem. */
bool bevel_cuda_spec_compile_slot_ladder(BevelCudaSpecSlot slot,
                                         uint64_t kernel_features,
                                         const BevelSurfaceTierCompileFn &compile_tier,
                                         std::vector<char> &out_cubin,
                                         std::string &out_log,
                                         BevelSurfaceTierConfig &out_selected_tier);

inline bool bevel_cuda_spec_compile_surface_ladder(const uint64_t kernel_features,
                                                   const BevelSurfaceTierCompileFn &compile_tier,
                                                   std::vector<char> &out_cubin,
                                                   std::string &out_log,
                                                   BevelSurfaceTierConfig &out_selected_tier)
{
  return bevel_cuda_spec_compile_slot_ladder(BEVEL_CUDA_SPEC_SLOT_SURFACE,
                                             kernel_features,
                                             compile_tier,
                                             out_cubin,
                                             out_log,
                                             out_selected_tier);
}

inline bool bevel_cuda_spec_compile_shadow_ladder(const BevelSurfaceTierCompileFn &compile_tier,
                                                  std::vector<char> &out_cubin,
                                                  std::string &out_log,
                                                  BevelSurfaceTierConfig &out_selected_tier)
{
  return bevel_cuda_spec_compile_slot_ladder(
      BEVEL_CUDA_SPEC_SLOT_SHADOW, 0ULL, compile_tier, out_cubin, out_log, out_selected_tier);
}

inline bool bevel_cuda_spec_compile_volume_ladder(const BevelSurfaceTierCompileFn &compile_tier,
                                                  std::vector<char> &out_cubin,
                                                  std::string &out_log,
                                                  BevelSurfaceTierConfig &out_selected_tier)
{
  return bevel_cuda_spec_compile_slot_ladder(
      BEVEL_CUDA_SPEC_SLOT_VOLUME, 0ULL, compile_tier, out_cubin, out_log, out_selected_tier);
}

inline bool bevel_cuda_spec_compile_light_bg_ladder(const BevelSurfaceTierCompileFn &compile_tier,
                                                    std::vector<char> &out_cubin,
                                                    std::string &out_log,
                                                    BevelSurfaceTierConfig &out_selected_tier)
{
  return bevel_cuda_spec_compile_slot_ladder(
      BEVEL_CUDA_SPEC_SLOT_LIGHT_BG, 0ULL, compile_tier, out_cubin, out_log, out_selected_tier);
}
/* BEVEL: Phase 12..15 end */

/* BEVEL: Phase 7B + Phase 12 begin */
/* Bucket required surface closure count into {4, 6, 8, 12, 16, 24, 32, 64}. Minimum 4 matches
 * `CAUSTICS_MAX_CLOSURE = 4` so `ShaderDataCausticsStorage` remains valid. */
int bevel_cuda_spec_bucket_max_closures(int needed);

/* BEVEL: BV-VOL-SLOT3-L1 begin */
/* Bucket required volume closure count into {4, 8} for BEVEL_CUDA_SPEC_SLOT_VOLUME. */
int bevel_cuda_spec_bucket_volume_closures(int needed);

/* Bucket required volume SVM stack depth (with +4 safety margin) into
 * {16, 24, 32, 48, 64, 96, 128, 255}. */
int bevel_cuda_spec_bucket_volume_svm_stack(int needed);
/* BEVEL: BV-VOL-SLOT3-L1 end */

/* Bucket required SVM stack depth (with +4 safety margin) into
 * {16, 24, 32, 48, 64, 96, 128, 255}. */
int bevel_cuda_spec_bucket_svm_stack(int needed);

/* Fast stat-only recursive source directory fingerprint (< 2 ms on NTFS, zero file reads),
 * mixed with compile-time ABI constants for instant warm `.bvcs` cache validation. */
std::string bevel_cuda_spec_source_fingerprint(const std::string &source_dir);

/* BEVEL: BV-SPEC-PREFETCH begin */
/* Environment toggles for CUDA shader specialization and async warm `.bvcs` prefetch. */
bool bevel_cuda_spec_disabled();
bool bevel_cuda_spec_prefetch_disabled();
bool bevel_cuda_spec_prefetch_cpu_only();

/* Cross-track closure-count invalidation predicate used by `CUDADevice::const_copy_to("data")`.
 * Prevents spurious invalidation when specialized surface buckets are tighter than stock
 * `kernel_data.max_closures` (e.g. bucket 8 vs stock 12), while still invalidating immediately
 * if `kdata_max_closures` later grows beyond both the compiled bucket and the adopted baseline. */
bool bevel_cuda_spec_closures_uncovered(int kdata_max_closures,
                                        uint64_t kernel_features,
                                        int active_surface_max_closures,
                                        int baseline_kdata_max_closures);
/* BEVEL: BV-SPEC-PREFETCH end */

/* Maximum per-thread local memory / stack frame allowed for the 4-block/SM `(128, 128)` lean
 * PBR surface occupancy tier before L1 thrashing outweighs the extra warp concurrency. */
static constexpr uint64_t BEVEL_SPEC_LEAN_MAX_LMEM_BYTES = 2048ULL;
/* BEVEL: Phase 7B end */

struct BevelPtxasSpillInfo {
  bool parsed = false;
  uint64_t registers = 0;
  uint64_t stack_frame_bytes = 0;
  uint64_t spill_stores_bytes = 0;
  uint64_t spill_loads_bytes = 0;
  uint64_t lmem_bytes = 0;

  bool has_spills() const
  {
    return !parsed || spill_stores_bytes > 0 || spill_loads_bytes > 0;
  }

  bool has_spills_or_excess_lmem() const
  {
    return has_spills() || lmem_bytes > BEVEL_SPEC_LEAN_MAX_LMEM_BYTES ||
           stack_frame_bytes > BEVEL_SPEC_LEAN_MAX_LMEM_BYTES;
  }
};

/* Parse NVRTC `--ptxas-options=-v` verbose log for register count, stack frame, spill
 * stores/loads, and local memory bytes across all functions in the translation unit. */
BevelPtxasSpillInfo bevel_cuda_spec_parse_ptxas_spills(const std::string &ptxas_log);

/* BEVEL: Phase 14 Fix 2B begin */
/* Pure C++ ELF64 CUBIN metadata fallback parser used when NVIDIA ComputeCache suppresses
 * `ptxas -v` output in `nvrtcGetProgramLog`. Extracts max kernel register count from
 * `.text.kernel_gpu_integrator_*` (`sh_info >> 24`) / `.nv.info*` (`EIATTR_REGCOUNT`) and max
 * per-thread local/frame bytes from `.nv.local.kernel_gpu_integrator_*` / `.nv.info*`
 * (`EIATTR_FRAME_SIZE`), with full bounds checking against malformed buffers. */
bool bevel_cuda_spec_parse_cubin_elf64_stats(const std::vector<char> &cubin,
                                             BevelPtxasSpillInfo &out_info);
/* BEVEL: Phase 14 Fix 2B end */
/* BEVEL: Phase 5A end */

/* Return true if slot should be compiled for this key (e.g. SLOT_SHADOW needs TRANSPARENT|VOLUME,
 * SLOT_VOLUME needs VOLUME). */
bool bevel_cuda_spec_slot_needed(const BevelCudaSpecKey &key, BevelCudaSpecSlot slot);

/* Compute hex cache key string (including cached Cycles source dir hash). */
std::string bevel_cuda_spec_key_hex(const BevelCudaSpecKey &key, BevelCudaSpecSlot slot);

/* Try loading validated CUBIN from disk cache (<1-2 ms). Returns true on valid hit. */
bool bevel_cuda_spec_cache_load(const BevelCudaSpecKey &key,
                                BevelCudaSpecSlot slot,
                                std::vector<char> &out_cubin);

/* Atomically save CUBIN with 16-byte integrity header [magic 'BVCS', ver, size, crc32] + LRU cap
 * 128 entries / 512 MiB. */
bool bevel_cuda_spec_cache_save(const BevelCudaSpecKey &key,
                                BevelCudaSpecSlot slot,
                                const std::vector<char> &cubin);

struct BevelCudaSpecCompiledSlot {
  uint64_t generation = 0;
  BevelCudaSpecSlot slot = BEVEL_CUDA_SPEC_SLOT_SHADOW;
  std::vector<char> cubin;
};

using BevelCudaSpecReadyFn = std::function<void(BevelCudaSpecCompiledSlot &&)>;

/* Process-wide thread-safe 3-thread async NVRTC compiler pool. Never touches CUDA Driver API! */
class BevelCudaSpecCompiler {
 public:
  static BevelCudaSpecCompiler &instance();

  /* Check & lazily init NVRTC (returns version major*100+minor, or 0 if unavailable / > driver). */
  uint32_t available_nvrtc_version(int cuda_driver_version);

  /* Enqueue missing slot for background NVRTC compile. Callback runs on worker thread (never call
   * CUDA Driver API inside callback — just push into device's pending queue & set atomic flag!).
   * `cuda_driver_version` (driver-encoded `major*1000+minor*10`) is used to lazily load NVRTC on
   * actual cache misses inside the worker thread. */
  void enqueue(uint64_t device_token,
               uint64_t generation,
               const BevelCudaSpecKey &key,
               BevelCudaSpecSlot slot,
               const std::string &source_dir,
               BevelCudaSpecReadyFn on_ready,
               int cuda_driver_version = 0);

  /* Mark prior jobs for this device_token cancelled so workers skip/drop stale compiles. */
  void cancel_for_device(uint64_t device_token, uint64_t min_valid_generation);

  /* BEVEL: Phase 5.1 begin */
  /* Return true if any background specialization job for `(device_token, generation)` is
   * currently queued or in-flight. Lock-free fast-path returns false without instantiating the
   * singleton if specialization has never run in this process. */
  static bool has_active_jobs(uint64_t device_token, uint64_t generation);
  /* BEVEL: Phase 5.1 end */

  /* Join worker threads cleanly before process logging/CLG teardown. Never instantiates the
   * singleton if specialization was never used. Safe to call multiple times. */
  static void shutdown();

 private:
  struct Impl;
  BevelCudaSpecCompiler();
  ~BevelCudaSpecCompiler();
  BevelCudaSpecCompiler(const BevelCudaSpecCompiler &) = delete;
  BevelCudaSpecCompiler &operator=(const BevelCudaSpecCompiler &) = delete;

  std::unique_ptr<Impl> impl_;
};

/* BEVEL: Phase 5.1 begin */
/* Artist-facing status text reported while background NVRTC shader specialization is active. */
const char *bevel_cuda_spec_compiling_status_message();
/* BEVEL: Phase 5.1 end */

CCL_NAMESPACE_END
/* BEVEL: Phase 3A end */
