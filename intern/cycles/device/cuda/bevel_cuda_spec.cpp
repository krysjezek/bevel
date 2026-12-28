/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: Phase 3A begin */
/* Scene-specialized CUDA shading kernel key/mask logic, content-addressed disk cache with
 * integrity validation + LRU eviction, and 3-thread async NVRTC compiler pool. */

#include "device/cuda/bevel_cuda_spec.h"
#include "device/cuda/bevel_nvrtc.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#  include "util/windows.h"

#  include <knownfolders.h>
#  include <process.h>
#  include <shlobj.h>
#else
#  include <unistd.h>
#endif

#include "kernel/features.h"
#include "kernel/svm/types.h"
#include "kernel/types.h"
/* BEVEL: Phase 7B begin */
#include "kernel/device/cuda/globals.h"
/* BEVEL: Phase 7B end */
#include "util/log.h"
#include "util/md5.h"
#include "util/path.h"
#include "util/string.h"
#include "util/version.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Shading-relevant feature bits inspected under `#ifdef __KERNEL_FEATURES__` in kernel/features.h
 * or specialized via NVRTC macros (`BEVEL_SPEC_NO_LIGHT_PASSES`, `BEVEL_SPEC_NO_PORTAL`).
 * Irrelevant bits (PATH_TRACING, CPU-only PATH_GUIDING/OSL, runtime-only Bevel variant sub-bits,
 * and per-node flags already encoded in svm_mask_lo/hi) are masked out so toggling them never
 * causes unnecessary cache misses or recompiles.
 * BEVEL Phase 5A + 12 + 13 + 15: Include Smart Clamp, LT03/LT04/LT04_SHADOW/MAT08/
 * TURBO_TRANSPORT/BOUNDED_VNDF, BUMP/BUMP_STATE/BAKING, LIGHT_PASSES, and NODE_PORTAL so
 * compile-time stripping produces distinct, lossless cubins. */
constexpr uint64_t kShadingFeatureMask =
    KERNEL_FEATURE_NODE_BUMP | KERNEL_FEATURE_NODE_BUMP_STATE | KERNEL_FEATURE_NODE_RAYTRACE |
    KERNEL_FEATURE_NODE_PRINCIPLED_HAIR | KERNEL_FEATURE_NODE_PORTAL | KERNEL_FEATURE_POINTCLOUD |
    KERNEL_FEATURE_HAIR | KERNEL_FEATURE_OBJECT_MOTION | KERNEL_FEATURE_BAKING |
    KERNEL_FEATURE_SUBSURFACE | KERNEL_FEATURE_VOLUME | KERNEL_FEATURE_TRANSPARENT |
    KERNEL_FEATURE_SHADOW_CATCHER | KERNEL_FEATURE_LIGHT_PASSES | KERNEL_FEATURE_AO |
    KERNEL_FEATURE_MNEE | KERNEL_FEATURE_LIGHT_LINKING | KERNEL_FEATURE_SHADOW_LINKING |
    KERNEL_FEATURE_DENOISING | KERNEL_FEATURE_LIGHT_TREE | KERNEL_FEATURE_GSPLATS |
    KERNEL_FEATURE_BEVEL_SMART_CLAMP | KERNEL_FEATURE_BEVEL_LT03 | KERNEL_FEATURE_BEVEL_LT04 |
    KERNEL_FEATURE_BEVEL_LT04_SHADOW | KERNEL_FEATURE_BEVEL_MAT08 |
    KERNEL_FEATURE_BEVEL_BOUNDED_VNDF | KERNEL_FEATURE_BEVEL_TURBO_TRANSPORT;

constexpr uint32_t kCacheMagic = 0x53435642u; /* 'BVCS' in little-endian */
constexpr uint32_t kCacheVersion = BEVEL_CUDA_SPEC_ABI_VERSION;
constexpr uint32_t kMaxCubinPayloadBytes = 128u * 1024u * 1024u;
constexpr size_t kCacheMaxEntries = 128u;
constexpr uint64_t kCacheMaxTotalBytes = 512ULL * 1024ULL * 1024ULL;
constexpr int kCompilerWorkerThreads = 3;

struct CacheHeader {
  uint32_t magic;
  uint32_t version;
  uint32_t payload_size;
  uint32_t crc32;
};
static_assert(sizeof(CacheHeader) == 16, "BVCS cache header must be exactly 16 bytes");

/* Standard IEEE 802.3 CRC-32 (polynomial 0xEDB88320). */
uint32_t compute_crc32(const void *data, const size_t size)
{
  static const uint32_t *table = []() -> const uint32_t * {
    static uint32_t t[256];
    for (uint32_t i = 0; i < 256u; i++) {
      uint32_t c = i;
      for (int bit = 0; bit < 8; bit++) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1u)) : (c >> 1u);
      }
      t[i] = c;
    }
    return t;
  }();

  const uint8_t *bytes = static_cast<const uint8_t *>(data);
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < size; i++) {
    crc = table[(crc ^ bytes[i]) & 0xFFu] ^ (crc >> 8u);
  }
  return crc ^ 0xFFFFFFFFu;
}

std::filesystem::path fs_path_from_utf8(const std::string &utf8)
{
#ifdef _WIN32
  return std::filesystem::path(string_to_wstring(utf8));
#else
  return std::filesystem::path(utf8);
#endif
}

std::string cached_cycles_source_hash()
{
  const std::string source_dir = path_get("source");
  static std::mutex s_mutex;
  static std::string s_last_dir;
  static std::string s_last_hash;
  static bool s_initialized = false;

  const std::lock_guard<std::mutex> lock(s_mutex);
  if (!s_initialized || s_last_dir != source_dir) {
    s_last_dir = source_dir;
    /* BEVEL: Phase 7B begin */
    s_last_hash = bevel_cuda_spec_source_fingerprint(source_dir);
    /* BEVEL: Phase 7B end */
    s_initialized = true;
  }
  return s_last_hash;
}

std::string resolve_cache_dir()
{
  const char *env_dir = std::getenv("BEVEL_CUDA_SPEC_CACHE_DIR");
  if (env_dir != nullptr && env_dir[0] != '\0') {
    return std::string(env_dir);
  }

#ifdef _WIN32
  PWSTR local_app_data = nullptr;
  if (SHGetKnownFolderPath(FOLDERID_LocalAppData, KF_FLAG_DEFAULT, nullptr, &local_app_data) ==
          S_OK &&
      local_app_data != nullptr)
  {
    const std::string base = string_from_wstring(local_app_data);
    CoTaskMemFree(local_app_data);
    return path_join(base, path_join("Bevel", path_join("cache", "cuda_spec")));
  }
  CoTaskMemFree(local_app_data);
  return path_cache_get("cuda_spec");
#else
  const char *xdg = std::getenv("XDG_CACHE_HOME");
  if (xdg != nullptr && xdg[0] != '\0') {
    return path_join(std::string(xdg), path_join("bevel", "cuda_spec"));
  }
  const char *home = std::getenv("HOME");
  if (home != nullptr && home[0] != '\0') {
    return path_join(std::string(home), path_join(".cache", path_join("bevel", "cuda_spec")));
  }
  return path_cache_get("cuda_spec");
#endif
}

uint64_t current_process_id()
{
#ifdef _WIN32
  return uint64_t(_getpid());
#else
  return uint64_t(getpid());
#endif
}

uint64_t current_thread_hash()
{
  return uint64_t(std::hash<std::thread::id>{}(std::this_thread::get_id()));
}

void evict_lru_cache_entries_with_limits(const std::filesystem::path &dir_path,
                                         const size_t max_entries,
                                         const uint64_t max_total_bytes)
{
  struct CacheEntry {
    std::filesystem::file_time_type mtime;
    uint64_t size_bytes = 0ULL;
    std::filesystem::path path;
  };

  std::error_code ec;
  std::vector<CacheEntry> entries;
  uint64_t total_bytes = 0ULL;
  for (const auto &it : std::filesystem::directory_iterator(dir_path, ec)) {
    if (ec) {
      break;
    }
    std::error_code entry_ec;
    if (!it.is_regular_file(entry_ec) || entry_ec) {
      continue;
    }
    const std::filesystem::path p = it.path();
    if (p.extension() != ".bvcs") {
      continue;
    }
    const auto mtime = it.last_write_time(entry_ec);
    if (entry_ec) {
      continue;
    }
    const uintmax_t file_size = it.file_size(entry_ec);
    if (entry_ec) {
      continue;
    }
    const uint64_t sz = uint64_t(file_size);
    total_bytes += sz;
    entries.push_back(CacheEntry{mtime, sz, p});
  }

  if (entries.size() <= max_entries && total_bytes <= max_total_bytes) {
    return;
  }

  std::sort(entries.begin(), entries.end(), [](const CacheEntry &a, const CacheEntry &b) {
    if (a.mtime != b.mtime) {
      return a.mtime < b.mtime;
    }
    return a.path < b.path;
  });

  size_t remaining = entries.size();
  for (size_t i = 0; i < entries.size(); i++) {
    if (remaining <= max_entries && total_bytes <= max_total_bytes) {
      break;
    }
    if (remaining <= 1u) {
      /* Always retain at least the single newest valid cache entry. */
      break;
    }
    std::error_code rm_ec;
    if (std::filesystem::remove(entries[i].path, rm_ec) && !rm_ec) {
      total_bytes = (total_bytes >= entries[i].size_bytes) ? (total_bytes - entries[i].size_bytes) :
                                                             0ULL;
      --remaining;
    }
  }
}

void evict_lru_cache_entries(const std::filesystem::path &dir_path)
{
  evict_lru_cache_entries_with_limits(dir_path, kCacheMaxEntries, kCacheMaxTotalBytes);
}

const char *slot_name(const BevelCudaSpecSlot slot)
{
  switch (slot) {
    case BEVEL_CUDA_SPEC_SLOT_SHADOW:
      return "shadow";
    case BEVEL_CUDA_SPEC_SLOT_SURFACE:
      return "surface";
    case BEVEL_CUDA_SPEC_SLOT_LIGHT_BG:
      return "light_bg";
    case BEVEL_CUDA_SPEC_SLOT_VOLUME:
      return "volume";
  }
  return "unknown";
}

/* BEVEL: Phase 7B begin */
void fnv1a_update(uint64_t &hash, const void *data, const size_t len)
{
  const uint8_t *bytes = static_cast<const uint8_t *>(data);
  for (size_t i = 0; i < len; ++i) {
    hash ^= uint64_t(bytes[i]);
    hash *= 1099511628211ULL;
  }
}

void fnv1a_u64(uint64_t &hash, const uint64_t value)
{
  fnv1a_update(hash, &value, sizeof(value));
}

void effective_slot_svm_mask(const BevelCudaSpecKey &key,
                             const BevelCudaSpecSlot slot,
                             uint64_t &out_lo,
                             uint64_t &out_hi)
{
  const int idx = int(slot);
  if (idx >= 0 && idx < BEVEL_CUDA_SPEC_NUM_SLOTS &&
      (key.slot_svm_mask_lo[idx] != 0ULL || key.slot_svm_mask_hi[idx] != 0ULL))
  {
    out_lo = key.slot_svm_mask_lo[idx];
    out_hi = key.slot_svm_mask_hi[idx];
    return;
  }
  out_lo = key.svm_mask_lo;
  out_hi = key.svm_mask_hi;
}

int effective_slot_max_closures(const BevelCudaSpecKey &key, const BevelCudaSpecSlot slot)
{
  const int idx = int(slot);
  if (idx >= 0 && idx < BEVEL_CUDA_SPEC_NUM_SLOTS && key.slot_max_closures[idx] > 0) {
    /* BEVEL: BV-VOL-SLOT3-L1 + Phase 12 begin */
    if (slot == BEVEL_CUDA_SPEC_SLOT_VOLUME) {
      return std::clamp(key.slot_max_closures[idx], 4, 8);
    }
    int max_closures = std::clamp(key.slot_max_closures[idx], 4, 64);
    if (slot == BEVEL_CUDA_SPEC_SLOT_SHADOW &&
        (key.kernel_features & KERNEL_FEATURE_VOLUME) != 0ULL)
    {
      /* `SLOT_SHADOW` compiles `volume_shadow` from `shade_volume.h`, which instantiates
       * `ShaderDataVolumeStorage` and requires `MAX_CLOSURE >= MAX_VOLUME_CLOSURE`. */
      max_closures = std::max(max_closures, int(MAX_VOLUME_CLOSURE));
    }
    return max_closures;
    /* BEVEL: BV-VOL-SLOT3-L1 + Phase 12 end */
  }
  return (slot == BEVEL_CUDA_SPEC_SLOT_VOLUME) ? 8 : 64;
}

int effective_slot_svm_stack(const BevelCudaSpecKey &key, const BevelCudaSpecSlot slot)
{
  const int idx = int(slot);
  if (idx >= 0 && idx < BEVEL_CUDA_SPEC_NUM_SLOTS && key.slot_svm_stack[idx] > 0) {
    /* BEVEL: BV-VOL-SLOT3-L1 + Phase 12 begin */
    return std::clamp(key.slot_svm_stack[idx], 16, 255);
    /* BEVEL: BV-VOL-SLOT3-L1 + Phase 12 end */
  }
  return 255;
}
/* BEVEL: Phase 7B end */

/* BEVEL: Phase 14 Fix 2B begin */
constexpr uint64_t kSurfaceVolumeElf64BoundaryMaxLmemBytes = 1024ULL;
constexpr uint64_t kShadowElf64BoundaryMaxLmemBytes = 512ULL;

/* Apply pure-C++ CUBIN ELF64 metadata fallback when NVIDIA ComputeCache suppresses `ptxas -v`.
 * Safety rule:
 * - Strictly below the register cap (`elf_regs < tier.max_regs`): cap-induced spilling is
 *   impossible -> accept (`parsed = true`, `spill_stores/loads = 0`; caller still enforces lmem).
 * - Exactly at the register cap (`elf_regs == tier.max_regs`): accept only when local/frame bytes
 *   stay within `boundary_max_lmem_bytes` (1024 B surface/volume, 512 B shadow); otherwise stay
 *   conservatively unverified (`parsed = false`) so the ladder falls back to the next tier. */
bool apply_cubin_elf64_fallback(const std::vector<char> &cubin,
                                const BevelSurfaceTierConfig &tier,
                                const uint64_t boundary_max_lmem_bytes,
                                BevelPtxasSpillInfo &spill)
{
  BevelPtxasSpillInfo elf_info;
  if (!bevel_cuda_spec_parse_cubin_elf64_stats(cubin, elf_info) || elf_info.registers == 0ULL) {
    return false;
  }

  const uint64_t elf_regs = elf_info.registers;
  const uint64_t elf_local_bytes = std::max(elf_info.lmem_bytes, elf_info.stack_frame_bytes);
  spill.registers = elf_regs;
  spill.stack_frame_bytes = elf_local_bytes;
  spill.lmem_bytes = elf_local_bytes;
  spill.spill_stores_bytes = 0ULL;
  spill.spill_loads_bytes = 0ULL;

  if (tier.max_regs > 0 &&
      (elf_regs < uint64_t(tier.max_regs) ||
       (elf_regs == uint64_t(tier.max_regs) && elf_local_bytes <= boundary_max_lmem_bytes)))
  {
    spill.parsed = true;
  }
  else {
    spill.parsed = false;
  }
  return true;
}
/* BEVEL: Phase 14 Fix 2B end */

}  // namespace

bool BevelCudaSpecKey::operator==(const BevelCudaSpecKey &o) const
{
  if (!(abi_version == o.abi_version && nvrtc_version == o.nvrtc_version &&
        sm_arch == o.sm_arch && bevel_variant == o.bevel_variant &&
        use_nanovdb == o.use_nanovdb && kernel_features == o.kernel_features &&
        svm_mask_lo == o.svm_mask_lo && svm_mask_hi == o.svm_mask_hi &&
        closure_mask == o.closure_mask && principled_lobe_mask == o.principled_lobe_mask &&
        slim_closure == o.slim_closure && need_dpdu == o.need_dpdu &&
        need_spectral == o.need_spectral && spec_flags == o.spec_flags))
  {
    return false;
  }
  for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
    if (slot_svm_mask_lo[s] != o.slot_svm_mask_lo[s] ||
        slot_svm_mask_hi[s] != o.slot_svm_mask_hi[s] ||
        slot_max_closures[s] != o.slot_max_closures[s] ||
        slot_svm_stack[s] != o.slot_svm_stack[s])
    {
      return false;
    }
  }
  return true;
}

uint64_t bevel_cuda_spec_mask_features(const uint64_t raw_features)
{
  return raw_features & kShadingFeatureMask;
}

/* BEVEL: Phase 15 P15-B1 begin */
uint32_t bevel_cuda_spec_derive_flags(const KernelData &data,
                                      const bool has_holdout_objects,
                                      const uint64_t closure_mask)
{
  uint32_t flags = 0u;

  /* Bits in `KernelFilm::pass_flag` that `film_write_data_passes` or `svm_node_aov_check`
   * actually depend on. Adaptive sampling (`PASS_ADAPTIVE_AUX_BUFFER`, `PASS_SAMPLE_COUNT`),
   * shadow catcher, guiding debug, and volume guiding passes do not use `data_passes.h`. */
  constexpr int kDataPassWriteMask =
      PASSMASK(DEPTH) | PASSMASK(POSITION) | PASSMASK(NORMAL) | PASSMASK(ROUGHNESS) |
      PASSMASK(UV) | PASSMASK(OBJECT_ID) | PASSMASK(MATERIAL_ID) | PASSMASK(MOTION) |
      PASSMASK(MOTION_WEIGHT) | PASSMASK(CRYPTOMATTE) | PASSMASK(AOV_COLOR) |
      PASSMASK(AOV_VALUE) | PASSMASK(DIFFUSE_COLOR) | PASSMASK(GLOSSY_COLOR) |
      PASSMASK(TRANSMISSION_COLOR) | PASSMASK(MIST);

  if ((data.film.pass_flag & kDataPassWriteMask) == 0 && data.film.cryptomatte_passes == 0 &&
      data.film.pass_lightgroup == PASS_UNUSED &&
      data.film.pass_denoising_backward_motion == PASS_UNUSED &&
      (data.kernel_features & KERNEL_FEATURE_NODE_AOV) == 0ULL)
  {
    flags |= BEVEL_SPEC_FLAG_NO_DATA_PASSES;
  }

  if (data.integrator.sample_clamp_direct == FLT_MAX &&
      data.integrator.sample_clamp_indirect == FLT_MAX)
  {
    flags |= BEVEL_SPEC_FLAG_NO_CLAMP;
  }

  if (data.integrator.ao_bounces == 0) {
    flags |= BEVEL_SPEC_FLAG_NO_AO_BOUNCES;
  }

  if (data.integrator.filter_glossy == FLT_MAX) {
    flags |= BEVEL_SPEC_FLAG_NO_FILTER_GLOSSY;
  }

  const bool has_holdout_closure = (closure_mask == 0ULL) ||
                                   ((closure_mask & (1ULL << uint64_t(CLOSURE_HOLDOUT_ID))) !=
                                    0ULL);
  if (!has_holdout_objects && !has_holdout_closure &&
      (data.integrator.filter_closures & FILTER_CLOSURE_TRANSPARENT) == 0 &&
      (data.kernel_features & KERNEL_FEATURE_BAKING) == 0ULL)
  {
    flags |= BEVEL_SPEC_FLAG_NO_HOLDOUT;
  }

  return flags;
}
/* BEVEL: Phase 15 P15-B1 end */

void bevel_cuda_spec_extract_svm_mask(const KernelSVMUsage &usage,
                                      uint64_t &out_lo,
                                      uint64_t &out_hi)
{
  static_assert(int(NODE_NUM) <= 128, "Bevel CUDA spec SVM mask supports at most 128 node types");

  uint64_t lo = 0;
  uint64_t hi = 0;

  auto set_bit = [&](const int node_idx) {
    if (node_idx >= 0 && node_idx < 64) {
      lo |= (1ULL << uint64_t(node_idx));
    }
    else if (node_idx >= 64 && node_idx < 128) {
      hi |= (1ULL << uint64_t(node_idx - 64));
    }
  };

#define SHADER_NODE_TYPE(name) \
  if (usage.name != 0) { \
    set_bit(int(name)); \
  }
#define SHADER_NODE_TYPE_DERIVATIVE(name) \
  SHADER_NODE_TYPE(name) \
  SHADER_NODE_TYPE(name##_DERIVATIVE)
#include "kernel/svm/node_types_template.h"

  /* Always force-set NODE_END and NODE_SHADER_JUMP so SVM execution loops never lose termination
   * or jump instructions even when a scene reports zero node usage. */
  set_bit(int(NODE_END));
  set_bit(int(NODE_SHADER_JUMP));

  out_lo = lo;
  out_hi = hi;
}

/* BEVEL: Phase 5A begin */
uint64_t bevel_cuda_spec_expand_closure_mask(const uint64_t raw_closure_mask,
                                             const uint32_t principled_lobe_mask)
{
  static_assert(int(BEVEL_NBUILTIN_CLOSURES) <= 64,
                "Bevel CUDA spec closure mask requires BEVEL_NBUILTIN_CLOSURES <= 64");

  if (raw_closure_mask == 0ULL) {
    return ~0ULL;
  }

  auto bit = [](const ClosureType c) -> uint64_t { return 1ULL << uint64_t(c); };
  auto has = [&](const ClosureType c) -> bool { return (raw_closure_mask & bit(c)) != 0ULL; };

  uint64_t out = raw_closure_mask;

  /* Principled BSDF composite expansion driven by active principled_lobe_mask. */
  if (has(CLOSURE_BSDF_PRINCIPLED_ID)) {
    /* Base diffuse + dielectric GGX specular lobes are always reachable in Principled BSDF. */
    out |= bit(CLOSURE_BSDF_DIFFUSE_ID) | bit(CLOSURE_BSDF_MICROFACET_GGX_ID);

    if ((principled_lobe_mask & BEVEL_PRINCIPLED_LOBE_ALPHA) != 0U) {
      out |= bit(CLOSURE_BSDF_TRANSPARENT_ID);
    }
    if ((principled_lobe_mask & BEVEL_PRINCIPLED_LOBE_SHEEN) != 0U) {
      out |= bit(CLOSURE_BSDF_SHEEN_ID);
    }
    if ((principled_lobe_mask & BEVEL_PRINCIPLED_LOBE_COAT) != 0U) {
      out |= bit(CLOSURE_BSDF_MICROFACET_GGX_ID);
    }
    if ((principled_lobe_mask & BEVEL_PRINCIPLED_LOBE_METALLIC) != 0U) {
      out |= bit(CLOSURE_BSDF_MICROFACET_GGX_ID);
    }
    if ((principled_lobe_mask & BEVEL_PRINCIPLED_LOBE_TRANSMISSION) != 0U) {
      /* Transmission can allocate GGX glass, BV-LT03 transparent shadow, and thin-wall glass. */
      out |= bit(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID) | bit(CLOSURE_BSDF_TRANSPARENT_ID);
      if ((principled_lobe_mask & BEVEL_PRINCIPLED_LOBE_THIN_WALL) != 0U) {
        out |= bit(CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID);
      }
    }
    if ((principled_lobe_mask & BEVEL_PRINCIPLED_LOBE_SUBSURFACE) != 0U) {
      out |= bit(CLOSURE_BSSRDF_BURLEY_ID) | bit(CLOSURE_BSSRDF_RANDOM_WALK_ID) |
             bit(CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID) | bit(CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID);
      if ((principled_lobe_mask & BEVEL_PRINCIPLED_LOBE_THIN_WALL) != 0U) {
        /* Thin-wall subsurface allocates translucent (+ Oren-Nayar / rough translucent). */
        out |= bit(CLOSURE_BSDF_TRANSLUCENT_ID) | bit(CLOSURE_BSDF_DIFFUSE_ID);
        if ((principled_lobe_mask & BEVEL_PRINCIPLED_LOBE_OREN_NAYAR) != 0U) {
          out |= bit(CLOSURE_BSDF_OREN_NAYAR_ID) | bit(CLOSURE_BSDF_ROUGH_TRANSLUCENT_ID);
        }
      }
    }
    if ((principled_lobe_mask & BEVEL_PRINCIPLED_LOBE_OREN_NAYAR) != 0U) {
      out |= bit(CLOSURE_BSDF_OREN_NAYAR_ID);
    }
  }

  /* BEVEL: BV-SVM-OPT-P2 begin */
  /* Compact Principled BSDF allocates only Lambertian diffuse and GGX microfacet specular/metal. */
  if (has(CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID)) {
    out |= bit(CLOSURE_BSDF_DIFFUSE_ID) | bit(CLOSURE_BSDF_MICROFACET_GGX_ID);
  }
  /* BEVEL: BV-SVM-OPT-P2 end */

  /* Standalone Diffuse BSDF node can allocate Oren-Nayar when roughness > 0. */
  if (has(CLOSURE_BSDF_DIFFUSE_ID)) {
    out |= bit(CLOSURE_BSDF_OREN_NAYAR_ID);
  }

  /* Virtual Multi-GGX glossy allocates runtime CLOSURE_BSDF_MICROFACET_GGX_ID. */
  if (has(CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID)) {
    out |= bit(CLOSURE_BSDF_MICROFACET_GGX_ID);
  }

  /* Virtual Multi-GGX glass allocates runtime CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID (+ BV-LT03). */
  if (has(CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID)) {
    out |= bit(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID) | bit(CLOSURE_BSDF_TRANSPARENT_ID);
  }

  /* Glass and Refraction closures can allocate transparent shadow closures under BV-LT03. */
  if (has(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID) ||
      has(CLOSURE_BSDF_MICROFACET_BECKMANN_GLASS_ID) ||
      has(CLOSURE_BSDF_MICROFACET_GGX_REFRACTION_ID) ||
      has(CLOSURE_BSDF_MICROFACET_BECKMANN_REFRACTION_ID))
  {
    out |= bit(CLOSURE_BSDF_TRANSPARENT_ID);
  }

  /* Metallic BSDF virtual closures dispatch to GGX or Beckmann microfacet. */
  if (has(CLOSURE_BSDF_PHYSICAL_CONDUCTOR) || has(CLOSURE_BSDF_F82_CONDUCTOR)) {
    out |= bit(CLOSURE_BSDF_MICROFACET_GGX_ID) | bit(CLOSURE_BSDF_MICROFACET_BECKMANN_ID);
  }

  /* Huang Principled Hair falls back to transparent outside projected elliptical width. */
  if (has(CLOSURE_BSDF_HAIR_HUANG_ID)) {
    out |= bit(CLOSURE_BSDF_TRANSPARENT_ID);
  }

  /* BSSRDF falls back to diffuse when radius is tiny (`bssrdf_setup`) and on subsurface exit. */
  if (has(CLOSURE_BSSRDF_BURLEY_ID) || has(CLOSURE_BSSRDF_RANDOM_WALK_ID) ||
      has(CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID) || has(CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID))
  {
    out |= bit(CLOSURE_BSDF_DIFFUSE_ID);
  }

  /* Virtual Volume Mie phase closure allocates both Henyey-Greenstein and Draine closures. */
  if (has(CLOSURE_VOLUME_MIE_ID)) {
    out |= bit(CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID) | bit(CLOSURE_VOLUME_DRAINE_ID);
  }

  return out;
}

bool bevel_cuda_spec_is_lean_pbr_profile(const uint64_t kernel_features)
{
  /* BEVEL: Phase 12 + Phase 13: SUBSURFACE, VOLUME, and NODE_RAYTRACE are unlocked for the
   * 2-tier (128, 128, 4) -> (128, 168, 3) ladder (SLOT_SURFACE does not compile shade_volume or
   * shade_surface_raytrace, and the 0-spill + lmem <= BEVEL_SPEC_LEAN_MAX_LMEM_BYTES ptxas gate
   * protects against spills). */
  constexpr uint64_t kHeavyFeatures = KERNEL_FEATURE_NODE_PRINCIPLED_HAIR;
  return (kernel_features & kHeavyFeatures) == 0ULL;
}

/* BEVEL: Phase 12 BV-SPEC-LMEM-SLIM begin */
bool bevel_cuda_spec_can_use_slim_closure(const uint64_t kernel_features,
                                          const uint32_t principled_lobe_mask,
                                          const uint64_t closure_mask,
                                          const bool has_aniso_standalone)
{
  constexpr uint64_t kBlockedFeatures = KERNEL_FEATURE_SUBSURFACE | KERNEL_FEATURE_HAIR |
                                        KERNEL_FEATURE_NODE_PRINCIPLED_HAIR;
  if ((kernel_features & kBlockedFeatures) != 0ULL) {
    return false;
  }

  constexpr uint32_t kBlockedPrincipledLobes = BEVEL_PRINCIPLED_LOBE_ANISOTROPIC |
                                               BEVEL_PRINCIPLED_LOBE_SHEEN |
                                               BEVEL_PRINCIPLED_LOBE_SUBSURFACE;
  if ((principled_lobe_mask & kBlockedPrincipledLobes) != 0U) {
    return false;
  }

  if (closure_mask == 0ULL) {
    return false;
  }

  auto bit = [](const ClosureType c) -> uint64_t { return 1ULL << uint64_t(c); };
  const uint64_t blocked_closures = bit(CLOSURE_BSDF_SHEEN_ID) |
                                    bit(CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID) |
                                    bit(CLOSURE_BSDF_HAIR_CHIANG_ID) |
                                    bit(CLOSURE_BSDF_HAIR_HUANG_ID) |
                                    bit(CLOSURE_BSSRDF_BURLEY_ID) |
                                    bit(CLOSURE_BSSRDF_RANDOM_WALK_ID) |
                                    bit(CLOSURE_BSSRDF_RANDOM_WALK_LEGACY_ID) |
                                    bit(CLOSURE_BSSRDF_RANDOM_WALK_SKIN_ID);
  if ((closure_mask & blocked_closures) != 0ULL) {
    return false;
  }

  return !has_aniso_standalone;
}

bool bevel_cuda_spec_needs_dpdu(const uint64_t kernel_features,
                                const uint64_t svm_mask_lo,
                                const uint64_t svm_mask_hi)
{
  constexpr uint64_t kDpduFeatures = KERNEL_FEATURE_NODE_BUMP | KERNEL_FEATURE_NODE_BUMP_STATE |
                                     KERNEL_FEATURE_HAIR | KERNEL_FEATURE_NODE_PRINCIPLED_HAIR |
                                     KERNEL_FEATURE_BAKING;
  if ((kernel_features & kDpduFeatures) != 0ULL) {
    return true;
  }

  static const std::pair<uint64_t, uint64_t> kDpduSvmMasks = []() {
    uint64_t lo = 0ULL;
    uint64_t hi = 0ULL;
    auto add_node = [&](const int idx) {
      if (idx >= 0 && idx < 64) {
        lo |= (1ULL << uint64_t(idx));
      }
      else if (idx >= 64 && idx < 128) {
        hi |= (1ULL << uint64_t(idx - 64));
      }
    };
    add_node(int(NODE_GEOMETRY));
    add_node(int(NODE_TANGENT));
    add_node(int(NODE_SET_BUMP));
    add_node(int(NODE_ENTER_BUMP_EVAL));
    add_node(int(NODE_SET_DISPLACEMENT));
    add_node(int(NODE_DISPLACEMENT));
    add_node(int(NODE_VECTOR_DISPLACEMENT));
#define SHADER_NODE_TYPE(name)
#define SHADER_NODE_TYPE_DERIVATIVE(name) add_node(int(name##_DERIVATIVE));
#include "kernel/svm/node_types_template.h"
    return std::make_pair(lo, hi);
  }();

  return ((svm_mask_lo & kDpduSvmMasks.first) != 0ULL) ||
         ((svm_mask_hi & kDpduSvmMasks.second) != 0ULL);
}

bool bevel_cuda_spec_needs_spectral(const uint32_t principled_lobe_mask,
                                    const uint64_t svm_mask_lo,
                                    const uint64_t svm_mask_hi,
                                    const bool has_shader_dispersion)
{
  if (has_shader_dispersion || (principled_lobe_mask & BEVEL_PRINCIPLED_LOBE_DISPERSION) != 0U) {
    return true;
  }

  constexpr int kWavelengthIdx = int(NODE_WAVELENGTH);
  if constexpr (kWavelengthIdx >= 0 && kWavelengthIdx < 64) {
    return (svm_mask_lo & (1ULL << uint64_t(kWavelengthIdx & 63))) != 0ULL;
  }
  else if constexpr (kWavelengthIdx >= 64 && kWavelengthIdx < 128) {
    return (svm_mask_hi & (1ULL << uint64_t((kWavelengthIdx - 64) & 63))) != 0ULL;
  }
  return false;
}

std::vector<BevelSurfaceTierConfig> bevel_cuda_spec_surface_tiers(const uint64_t kernel_features)
{
  if (bevel_cuda_spec_is_lean_pbr_profile(kernel_features)) {
    return {
        BevelSurfaceTierConfig{128, 128, 4},
        BevelSurfaceTierConfig{128, 168, 3},
    };
  }
  return {
      BevelSurfaceTierConfig{128, 168, 3},
  };
}

std::vector<BevelSurfaceTierConfig> bevel_cuda_spec_shadow_tiers()
{
  return {
      BevelSurfaceTierConfig{128, 96, 5},
      BevelSurfaceTierConfig{128, 128, 4},
  };
}

std::vector<BevelSurfaceTierConfig> bevel_cuda_spec_volume_tiers()
{
  return {
      BevelSurfaceTierConfig{128, 128, 4},
      BevelSurfaceTierConfig{128, 168, 3},
  };
}

std::vector<BevelSurfaceTierConfig> bevel_cuda_spec_light_bg_tiers()
{
  return {
      BevelSurfaceTierConfig{128, 96, 5},
      BevelSurfaceTierConfig{128, 128, 4},
  };
}

int bevel_cuda_spec_effective_slot_max_closures(const BevelCudaSpecKey &key,
                                                const BevelCudaSpecSlot slot)
{
  return effective_slot_max_closures(key, slot);
}

bool bevel_cuda_spec_compile_slot_ladder(const BevelCudaSpecSlot slot,
                                         const uint64_t kernel_features,
                                         const BevelSurfaceTierCompileFn &compile_tier,
                                         std::vector<char> &out_cubin,
                                         std::string &out_log,
                                         BevelSurfaceTierConfig &out_selected_tier)
{
  out_cubin.clear();
  out_log.clear();

  struct SlotLadderPolicy {
    const char *label = "SLOT_SURFACE";
    std::vector<BevelSurfaceTierConfig> tiers;
    uint64_t elf64_boundary_max_lmem = kSurfaceVolumeElf64BoundaryMaxLmemBytes;
    bool enforce_lmem_limit = false;
    bool require_zero_lmem = false;
    bool log_surface_l1_thrash_notice = false;
  };

  SlotLadderPolicy policy;
  switch (slot) {
    case BEVEL_CUDA_SPEC_SLOT_SURFACE:
      policy.label = "SLOT_SURFACE";
      policy.tiers = bevel_cuda_spec_surface_tiers(kernel_features);
      policy.elf64_boundary_max_lmem = kSurfaceVolumeElf64BoundaryMaxLmemBytes;
      policy.enforce_lmem_limit = true;
      policy.log_surface_l1_thrash_notice = true;
      break;
    case BEVEL_CUDA_SPEC_SLOT_SHADOW:
      policy.label = "SLOT_SHADOW";
      policy.tiers = bevel_cuda_spec_shadow_tiers();
      policy.elf64_boundary_max_lmem = kShadowElf64BoundaryMaxLmemBytes;
      break;
    case BEVEL_CUDA_SPEC_SLOT_VOLUME:
      policy.label = "SLOT_VOLUME";
      policy.tiers = bevel_cuda_spec_volume_tiers();
      policy.elf64_boundary_max_lmem = kSurfaceVolumeElf64BoundaryMaxLmemBytes;
      policy.enforce_lmem_limit = true;
      break;
    case BEVEL_CUDA_SPEC_SLOT_LIGHT_BG:
      policy.label = "SLOT_LIGHT_BG";
      policy.tiers = bevel_cuda_spec_light_bg_tiers();
      policy.elf64_boundary_max_lmem = 0ULL;
      policy.require_zero_lmem = true;
      break;
    default:
      out_selected_tier = BevelSurfaceTierConfig{};
      return false;
  }

  out_selected_tier = policy.tiers.back();
  if (!compile_tier) {
    return false;
  }

  for (size_t i = 0; i < policy.tiers.size(); ++i) {
    const BevelSurfaceTierConfig &tier = policy.tiers[i];
    const bool is_fallback_tier = (i + 1 == policy.tiers.size());

    std::vector<char> tier_cubin;
    std::string tier_log;
    const bool ok = compile_tier(tier, tier_cubin, tier_log);
    if (!ok) {
      if (is_fallback_tier) {
        out_log = std::move(tier_log);
        return false;
      }
      LOG_INFO << "Bevel CUDA spec: " << policy.label << " (" << tier.block_size << ","
               << tier.max_regs << ", min_blocks=" << tier.min_blocks
               << ") attempt failed; trying next tier";
      continue;
    }

    BevelPtxasSpillInfo spill = bevel_cuda_spec_parse_ptxas_spills(tier_log);
    bool used_elf64_fallback = false;
    if (!spill.parsed) {
      used_elf64_fallback = apply_cubin_elf64_fallback(
          tier_cubin, tier, policy.elf64_boundary_max_lmem, spill);
    }

    if (!is_fallback_tier) {
      bool accepted = false;
      if (policy.enforce_lmem_limit) {
        accepted = !spill.has_spills_or_excess_lmem();
      }
      else if (policy.require_zero_lmem) {
        accepted = !spill.has_spills() && spill.lmem_bytes == 0ULL;
      }
      else {
        accepted = !spill.has_spills();
      }

      if (accepted) {
        LOG_INFO << "Bevel CUDA spec: " << policy.label << " (" << tier.block_size << ","
                 << tier.max_regs << ", min_blocks=" << tier.min_blocks << ") tier ACCEPTED "
                 << "(regs=" << spill.registers << ", stack=" << spill.stack_frame_bytes
                 << " B, lmem=" << spill.lmem_bytes << " B"
                 << (used_elf64_fallback ? ", elf64_fallback=1" : "") << ")";
        out_cubin = std::move(tier_cubin);
        out_log = std::move(tier_log);
        out_selected_tier = tier;
        return true;
      }

      LOG_INFO << "Bevel CUDA spec: " << policy.label << " (" << tier.block_size << ","
               << tier.max_regs << ", min_blocks=" << tier.min_blocks << ") tier reported "
               << "regs=" << spill.registers << " stack=" << spill.stack_frame_bytes
               << " B spill_stores=" << spill.spill_stores_bytes
               << " B spill_loads=" << spill.spill_loads_bytes << " B lmem=" << spill.lmem_bytes
               << " B ("
               << (policy.enforce_lmem_limit ?
                       ("limit=" + std::to_string(BEVEL_SPEC_LEAN_MAX_LMEM_BYTES) + " B, ") :
                       std::string())
               << "parsed=" << (spill.parsed ? 1 : 0)
               << (used_elf64_fallback ? ", elf64_fallback=1" : "")
               << (spill.parsed ? std::string() :
                                  (", log_len=" + std::to_string(tier_log.size()) + ", log=\"" +
                                   tier_log.substr(0, 200) + "\""))
               << "); trying next tier";
      continue;
    }

    if (policy.log_surface_l1_thrash_notice && spill.parsed && spill.registers > 0 &&
        spill.registers <= 128 &&
        (spill.lmem_bytes > BEVEL_SPEC_LEAN_MAX_LMEM_BYTES ||
         spill.stack_frame_bytes > BEVEL_SPEC_LEAN_MAX_LMEM_BYTES))
    {
      LOG_INFO << "Bevel CUDA spec: L1-thrash guard notice on SLOT_SURFACE (128,168): "
               << "regs=" << spill.registers << " <= 128 with stack=" << spill.stack_frame_bytes
               << " B, lmem=" << spill.lmem_bytes << " B (> " << BEVEL_SPEC_LEAN_MAX_LMEM_BYTES
               << " B); CUDA scheduler may step to 4 blocks/SM";
    }
    out_cubin = std::move(tier_cubin);
    out_log = std::move(tier_log);
    out_selected_tier = tier;
    return true;
  }

  return false;
}
/* BEVEL: Phase 12..15 end */

/* BEVEL: Phase 7B + Phase 12 begin */
int bevel_cuda_spec_bucket_max_closures(const int needed)
{
  if (needed <= 4) {
    return 4;
  }
  if (needed <= 6) {
    return 6;
  }
  if (needed <= 8) {
    return 8;
  }
  if (needed <= 12) {
    return 12;
  }
  if (needed <= 16) {
    return 16;
  }
  if (needed <= 24) {
    return 24;
  }
  if (needed <= 32) {
    return 32;
  }
  return 64;
}

/* BEVEL: BV-VOL-SLOT3-L1 begin */
int bevel_cuda_spec_bucket_volume_closures(const int needed)
{
  return (needed <= 4) ? 4 : 8;
}

int bevel_cuda_spec_bucket_volume_svm_stack(const int needed)
{
  return bevel_cuda_spec_bucket_svm_stack(needed);
}
/* BEVEL: BV-VOL-SLOT3-L1 end */

int bevel_cuda_spec_bucket_svm_stack(const int needed)
{
  const int padded = (needed > 0) ? (needed + 4) : 4;
  if (padded <= 16) {
    return 16;
  }
  if (padded <= 24) {
    return 24;
  }
  if (padded <= 32) {
    return 32;
  }
  if (padded <= 48) {
    return 48;
  }
  if (padded <= 64) {
    return 64;
  }
  if (padded <= 96) {
    return 96;
  }
  if (padded <= 128) {
    return 128;
  }
  return 255;
}

std::string bevel_cuda_spec_source_fingerprint(const std::string &source_dir)
{
  struct SourceEntry {
    std::string rel_path;
    uint64_t size = 0;
    int64_t mtime_ticks = 0;
  };

  uint64_t file_count = 0;
  uint64_t total_bytes = 0;
  int64_t max_mtime = 0;
  std::vector<SourceEntry> entries;

  if (!source_dir.empty()) {
    const std::filesystem::path root = fs_path_from_utf8(source_dir);
    std::error_code ec;
    if (std::filesystem::is_directory(root, ec) && !ec) {
      entries.reserve(512);
      std::filesystem::recursive_directory_iterator it(
          root, std::filesystem::directory_options::skip_permission_denied, ec);
      const std::filesystem::recursive_directory_iterator end;
      while (!ec && it != end) {
        std::error_code entry_ec;
        if (it->is_regular_file(entry_ec) && !entry_ec) {
          const uint64_t sz = uint64_t(it->file_size(entry_ec));
          if (!entry_ec) {
            const auto mtime = it->last_write_time(entry_ec);
            if (!entry_ec) {
              const int64_t ticks = static_cast<int64_t>(mtime.time_since_epoch().count());
              const std::filesystem::path rel = it->path().lexically_relative(root);
#ifdef _WIN32
              std::string rel_utf8 = string_from_wstring(rel.generic_wstring());
#else
              std::string rel_utf8 = rel.generic_string();
#endif
              if (file_count == 0 || ticks > max_mtime) {
                max_mtime = ticks;
              }
              ++file_count;
              total_bytes += sz;
              entries.push_back(SourceEntry{std::move(rel_utf8), sz, ticks});
            }
          }
        }
        it.increment(ec);
      }
    }
  }

  std::sort(entries.begin(), entries.end(), [](const SourceEntry &a, const SourceEntry &b) {
    return a.rel_path < b.rel_path;
  });

  uint64_t fnv = 14695981039346656037ULL;
  /* Mix compile-time ABI constants and Cycles version string so struct/enum/build changes always
   * invalidate immediately. */
  fnv1a_u64(fnv, uint64_t(BEVEL_CUDA_SPEC_ABI_VERSION));
  fnv1a_u64(fnv, uint64_t(sizeof(KernelParamsCUDA)));
  fnv1a_u64(fnv, uint64_t(sizeof(KernelData)));
  fnv1a_u64(fnv, uint64_t(NODE_NUM));
  fnv1a_u64(fnv, uint64_t(NBUILTIN_CLOSURES));
  fnv1a_u64(fnv, uint64_t(BEVEL_NBUILTIN_CLOSURES));
  const std::string_view cycles_ver(CYCLES_VERSION_STRING);
  fnv1a_u64(fnv, uint64_t(cycles_ver.size()));
  fnv1a_update(fnv, cycles_ver.data(), cycles_ver.size());

  /* Mix aggregate directory summary. */
  fnv1a_u64(fnv, file_count);
  fnv1a_u64(fnv, total_bytes);
  fnv1a_u64(fnv, static_cast<uint64_t>(max_mtime));

  /* Mix sorted per-file (rel_path, size, mtime). */
  for (const SourceEntry &e : entries) {
    fnv1a_u64(fnv, uint64_t(e.rel_path.size()));
    fnv1a_update(fnv, e.rel_path.data(), e.rel_path.size());
    fnv1a_u64(fnv, e.size);
    fnv1a_u64(fnv, static_cast<uint64_t>(e.mtime_ticks));
  }

  return string_printf("%016llx_%llu_%llu_%lld",
                       static_cast<unsigned long long>(fnv),
                       static_cast<unsigned long long>(file_count),
                       static_cast<unsigned long long>(total_bytes),
                       static_cast<long long>(max_mtime));
}
/* BEVEL: Phase 7B end */

/* BEVEL: BV-SPEC-PREFETCH begin */
namespace {

bool spec_env_flag_enabled(const char *name)
{
  const char *value = std::getenv(name);
  return value != nullptr && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

}  // namespace

bool bevel_cuda_spec_disabled()
{
  return spec_env_flag_enabled("BEVEL_DISABLE_CUDA_SPEC");
}

bool bevel_cuda_spec_prefetch_disabled()
{
  return spec_env_flag_enabled("BEVEL_DISABLE_SPEC_PREFETCH");
}

bool bevel_cuda_spec_prefetch_cpu_only()
{
  return spec_env_flag_enabled("BEVEL_SPEC_PREFETCH_CPU_ONLY");
}

bool bevel_cuda_spec_closures_uncovered(const int kdata_max_closures,
                                        const uint64_t kernel_features,
                                        const int active_surface_max_closures,
                                        const int baseline_kdata_max_closures)
{
  return (kdata_max_closures < MAX_CLOSURE) &&
         ((kernel_features & KERNEL_FEATURE_VOLUME) == 0ULL) &&
         (kdata_max_closures > active_surface_max_closures) &&
         (kdata_max_closures > baseline_kdata_max_closures);
}
/* BEVEL: BV-SPEC-PREFETCH end */

namespace {

bool is_ascii_digit(const char c)
{
  return c >= '0' && c <= '9';
}

bool is_ascii_alnum(const char c)
{
  return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

void accumulate_ptxas_bytes_metric(const std::string &log,
                                   const char *suffix,
                                   uint64_t &out_value,
                                   bool &out_found,
                                   const bool take_max)
{
  const size_t suffix_len = std::strlen(suffix);
  size_t pos = 0;
  while ((pos = log.find(suffix, pos)) != std::string::npos) {
    size_t d_end = pos;
    size_t d_start = d_end;
    while (d_start > 0 && is_ascii_digit(log[d_start - 1])) {
      d_start--;
    }
    if (d_start < d_end && (d_start == 0 || !is_ascii_alnum(log[d_start - 1]))) {
      uint64_t val = 0;
      for (size_t i = d_start; i < d_end; i++) {
        val = val * 10ULL + uint64_t(log[i] - '0');
      }
      out_value = take_max ? std::max(out_value, val) : (out_value + val);
      out_found = true;
    }
    pos += suffix_len;
  }
}

void parse_ptxas_max_registers(const std::string &log, uint64_t &out_max, bool &out_found)
{
  static constexpr const char *kSuffix = " registers";
  const size_t suffix_len = std::strlen(kSuffix);
  size_t pos = 0;
  while ((pos = log.find("sed ", pos)) != std::string::npos) {
    if (pos == 0 || (log[pos - 1] != 'U' && log[pos - 1] != 'u') ||
        (pos > 1 && is_ascii_alnum(log[pos - 2])))
    {
      pos += 4;
      continue;
    }
    size_t d_start = pos + 4;
    while (d_start < log.size() && log[d_start] == ' ') {
      d_start++;
    }
    size_t d_end = d_start;
    while (d_end < log.size() && is_ascii_digit(log[d_end])) {
      d_end++;
    }
    if (d_end > d_start && d_end + suffix_len <= log.size() &&
        log.compare(d_end, suffix_len, kSuffix) == 0)
    {
      uint64_t val = 0;
      for (size_t i = d_start; i < d_end; i++) {
        val = val * 10ULL + uint64_t(log[i] - '0');
      }
      if (val > out_max) {
        out_max = val;
      }
      out_found = true;
    }
    pos = d_start;
  }
}

}  // namespace

BevelPtxasSpillInfo bevel_cuda_spec_parse_ptxas_spills(const std::string &ptxas_log)
{
  BevelPtxasSpillInfo info;
  bool saw_stack = false;
  bool saw_spill_stores = false;
  bool saw_spill_loads = false;
  bool saw_lmem = false;
  bool saw_regs = false;

  accumulate_ptxas_bytes_metric(
      ptxas_log, " bytes stack frame", info.stack_frame_bytes, saw_stack, /*take_max=*/true);
  accumulate_ptxas_bytes_metric(
      ptxas_log, " bytes spill stores", info.spill_stores_bytes, saw_spill_stores, /*take_max=*/false);
  accumulate_ptxas_bytes_metric(
      ptxas_log, " bytes spill loads", info.spill_loads_bytes, saw_spill_loads, /*take_max=*/false);
  accumulate_ptxas_bytes_metric(
      ptxas_log, " bytes lmem", info.lmem_bytes, saw_lmem, /*take_max=*/true);
  parse_ptxas_max_registers(ptxas_log, info.registers, saw_regs);

  info.parsed = saw_stack || saw_spill_stores || saw_spill_loads || saw_lmem || saw_regs;
  return info;
}

/* BEVEL: Phase 14 Fix 2B begin */
bool bevel_cuda_spec_parse_cubin_elf64_stats(const std::vector<char> &cubin,
                                             BevelPtxasSpillInfo &out_info)
{
  out_info = BevelPtxasSpillInfo{};

  constexpr size_t kElf64EhdrSize = 64u;
  constexpr size_t kElf64ShdrSize = 64u;
  constexpr uint32_t kShtNoBits = 8u;
  if (cubin.size() < kElf64EhdrSize) {
    return false;
  }

  const uint8_t *data = reinterpret_cast<const uint8_t *>(cubin.data());
  const uint64_t total_size = uint64_t(cubin.size());

  /* Validate ELF64 little-endian magic and class. */
  if (data[0] != 0x7Fu || data[1] != 'E' || data[2] != 'L' || data[3] != 'F' || data[4] != 2u ||
      data[5] != 1u)
  {
    return false;
  }

  auto read_u16 = [](const uint8_t *p) -> uint16_t {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
  };
  auto read_u32 = [](const uint8_t *p) -> uint32_t {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
  };
  auto read_u64 = [](const uint8_t *p) -> uint64_t {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
  };

  const uint64_t e_shoff = read_u64(data + 40);
  const uint16_t e_shentsize = read_u16(data + 58);
  const uint16_t e_shnum = read_u16(data + 60);
  const uint16_t e_shstrndx = read_u16(data + 62);

  if (e_shoff < kElf64EhdrSize || e_shentsize < kElf64ShdrSize || e_shnum == 0u ||
      e_shstrndx >= e_shnum || e_shoff > total_size)
  {
    return false;
  }

  const uint64_t sh_table_bytes = uint64_t(e_shnum) * uint64_t(e_shentsize);
  if (sh_table_bytes > total_size - e_shoff) {
    return false;
  }

  const uint8_t *shstr_hdr = data + e_shoff + uint64_t(e_shstrndx) * uint64_t(e_shentsize);
  const uint64_t shstr_off = read_u64(shstr_hdr + 24);
  const uint64_t shstr_size = read_u64(shstr_hdr + 32);
  if (shstr_off > total_size || shstr_size == 0ULL || shstr_size > total_size - shstr_off) {
    return false;
  }

  const char *shstr_base = reinterpret_cast<const char *>(data + shstr_off);
  auto get_section_name = [&](const uint32_t name_off) -> std::string_view {
    if (uint64_t(name_off) >= shstr_size) {
      return std::string_view{};
    }
    const char *start = shstr_base + name_off;
    const size_t max_len = size_t(shstr_size - uint64_t(name_off));
    const void *nul = std::memchr(start, '\0', max_len);
    const size_t len = nul ? size_t(static_cast<const char *>(nul) - start) : max_len;
    return std::string_view(start, len);
  };
  auto starts_with = [](const std::string_view s, const std::string_view prefix) -> bool {
    return s.size() >= prefix.size() && s.substr(0, prefix.size()) == prefix;
  };

  bool found_kernel_text = false;
  uint64_t max_text_regs = 0ULL;
  uint64_t max_info_regs = 0ULL;
  uint64_t max_local_bytes = 0ULL;

  for (uint16_t i = 0; i < e_shnum; ++i) {
    const uint8_t *sh = data + e_shoff + uint64_t(i) * uint64_t(e_shentsize);
    const uint32_t sh_name = read_u32(sh + 0);
    const uint32_t sh_type = read_u32(sh + 4);
    const uint64_t sh_offset = read_u64(sh + 24);
    const uint64_t sh_size = read_u64(sh + 32);
    const uint32_t sh_info = read_u32(sh + 44);
    const std::string_view name = get_section_name(sh_name);

    if (starts_with(name, ".text.kernel_gpu_integrator_")) {
      found_kernel_text = true;
      const uint64_t regs = uint64_t((sh_info >> 24u) & 0xFFu);
      max_text_regs = std::max(max_text_regs, regs);
    }
    else if (starts_with(name, ".nv.local.kernel_gpu_integrator_")) {
      max_local_bytes = std::max(max_local_bytes, sh_size);
    }
    else if (name == ".nv.info" || starts_with(name, ".nv.info.")) {
      if (sh_type == kShtNoBits || sh_offset > total_size || sh_size > total_size - sh_offset) {
        continue;
      }
      const uint8_t *sec = data + sh_offset;
      uint64_t pos = 0ULL;
      while (pos + 4ULL <= sh_size) {
        const uint8_t fmt = sec[pos];
        const uint8_t attr = sec[pos + 1];
        const uint16_t val_or_size = read_u16(sec + pos + 2);
        if (fmt == 1u || fmt == 2u || fmt == 3u) {
          if (fmt == 3u) {
            if (attr == 0x2Fu && val_or_size > 0u && val_or_size <= 255u) {
              max_info_regs = std::max(max_info_regs, uint64_t(val_or_size));
            }
            else if (attr == 0x11u) {
              max_local_bytes = std::max(max_local_bytes, uint64_t(val_or_size));
            }
          }
          pos += 4ULL;
        }
        else if (fmt == 4u) {
          const uint64_t payload_len = uint64_t(val_or_size);
          if (payload_len > sh_size - (pos + 4ULL)) {
            break;
          }
          if (attr == 0x2Fu) {
            uint32_t rc = 0u;
            if (payload_len >= 8ULL) {
              rc = read_u32(sec + pos + 8ULL);
            }
            else if (payload_len == 4ULL) {
              rc = read_u32(sec + pos + 4ULL);
            }
            if (rc > 0u && rc <= 255u) {
              max_info_regs = std::max(max_info_regs, uint64_t(rc));
            }
          }
          else if (attr == 0x11u) {
            uint32_t fs = 0u;
            if (payload_len >= 8ULL) {
              fs = read_u32(sec + pos + 8ULL);
            }
            else if (payload_len == 4ULL) {
              fs = read_u32(sec + pos + 4ULL);
            }
            max_local_bytes = std::max(max_local_bytes, uint64_t(fs));
          }
          const uint64_t step = 4ULL + ((payload_len + 3ULL) & ~3ULL);
          if (step > sh_size - pos) {
            break;
          }
          pos += step;
        }
        else {
          break;
        }
      }
    }
  }

  const uint64_t effective_regs = std::max(max_text_regs, max_info_regs);
  if (!found_kernel_text || effective_regs == 0ULL) {
    return false;
  }

  out_info.parsed = true;
  out_info.registers = effective_regs;
  out_info.stack_frame_bytes = max_local_bytes;
  out_info.lmem_bytes = max_local_bytes;
  out_info.spill_stores_bytes = 0ULL;
  out_info.spill_loads_bytes = 0ULL;
  return true;
}
/* BEVEL: Phase 14 Fix 2B end */
/* BEVEL: Phase 5A end */

bool bevel_cuda_spec_slot_needed(const BevelCudaSpecKey &key, const BevelCudaSpecSlot slot)
{
  switch (slot) {
    case BEVEL_CUDA_SPEC_SLOT_SHADOW:
      return (key.kernel_features & (KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_VOLUME)) != 0ULL;
    case BEVEL_CUDA_SPEC_SLOT_SURFACE:
      return true;
    case BEVEL_CUDA_SPEC_SLOT_LIGHT_BG:
      return true;
    case BEVEL_CUDA_SPEC_SLOT_VOLUME:
      return (key.kernel_features & KERNEL_FEATURE_VOLUME) != 0ULL;
  }
  return false;
}

std::string bevel_cuda_spec_key_hex(const BevelCudaSpecKey &key, const BevelCudaSpecSlot slot)
{
  const std::string src_hash = cached_cycles_source_hash();
  /* BEVEL: Phase 7B begin */
  uint64_t eff_svm_lo = 0ULL;
  uint64_t eff_svm_hi = 0ULL;
  effective_slot_svm_mask(key, slot, eff_svm_lo, eff_svm_hi);
  const int eff_max_closures = effective_slot_max_closures(key, slot);
  const int eff_svm_stack = effective_slot_svm_stack(key, slot);
  const std::string canonical = string_printf(
      "BVCS|abi=%u|nvrtc=%u|sm=%d|bevel=%d|nanovdb=%d|feat=%016llx|lo=%016llx|hi=%016llx|"
      "closure=%016llx|plobes=%08x|maxcl=%d|stack=%d|slim=%d|dpdu=%d|spec=%d|sflags=%08x|"
      "slot=%d|src=%s",
      key.abi_version,
      key.nvrtc_version,
      key.sm_arch,
      key.bevel_variant ? 1 : 0,
      key.use_nanovdb ? 1 : 0,
      static_cast<unsigned long long>(key.kernel_features),
      static_cast<unsigned long long>(eff_svm_lo),
      static_cast<unsigned long long>(eff_svm_hi),
      static_cast<unsigned long long>(key.closure_mask),
      key.principled_lobe_mask,
      eff_max_closures,
      eff_svm_stack,
      key.slim_closure ? 1 : 0,
      key.need_dpdu ? 1 : 0,
      key.need_spectral ? 1 : 0,
      key.spec_flags,
      int(slot),
      src_hash.c_str());
  /* BEVEL: Phase 7B end */

  MD5Hash md5;
  md5.append(canonical);
  return md5.get_hex();
}

bool bevel_cuda_spec_cache_load(const BevelCudaSpecKey &key,
                                const BevelCudaSpecSlot slot,
                                std::vector<char> &out_cubin)
{
  const std::string cache_dir = resolve_cache_dir();
  if (cache_dir.empty()) {
    return false;
  }

  const std::string hex = bevel_cuda_spec_key_hex(key, slot);
  const std::string file_path = path_join(cache_dir, hex + ".bvcs");
  const std::filesystem::path fs_path = fs_path_from_utf8(file_path);

  std::error_code ec;
  if (!std::filesystem::is_regular_file(fs_path, ec) || ec) {
    return false;
  }

  const uintmax_t actual_size = std::filesystem::file_size(fs_path, ec);
  if (ec || actual_size < sizeof(CacheHeader)) {
    return false;
  }

  FILE *fp = path_fopen(file_path, "rb");
  if (!fp) {
    return false;
  }

  CacheHeader hdr{};
  const size_t hdr_read = std::fread(&hdr, 1, sizeof(hdr), fp);
  if (hdr_read != sizeof(hdr) || hdr.magic != kCacheMagic || hdr.version != kCacheVersion ||
      hdr.payload_size == 0u || hdr.payload_size > kMaxCubinPayloadBytes ||
      actual_size != uintmax_t(sizeof(CacheHeader)) + uintmax_t(hdr.payload_size))
  {
    std::fclose(fp);
    LOG_WARNING << "Bevel CUDA spec: rejecting invalid/corrupted cache entry " << file_path;
    return false;
  }

  std::vector<char> payload(hdr.payload_size);
  const size_t payload_read = std::fread(payload.data(), 1, payload.size(), fp);
  std::fclose(fp);

  if (payload_read != payload.size()) {
    LOG_WARNING << "Bevel CUDA spec: short read on cache entry " << file_path;
    return false;
  }

  const uint32_t actual_crc = compute_crc32(payload.data(), payload.size());
  if (actual_crc != hdr.crc32) {
    LOG_WARNING << "Bevel CUDA spec: CRC mismatch on cache entry " << file_path;
    return false;
  }

  /* Touch mtime for LRU tracking (best effort; ignore failures on read-only mounts). */
  std::error_code touch_ec;
  std::filesystem::last_write_time(
      fs_path, std::filesystem::file_time_type::clock::now(), touch_ec);

  out_cubin = std::move(payload);
  return true;
}

bool bevel_cuda_spec_cache_save(const BevelCudaSpecKey &key,
                                const BevelCudaSpecSlot slot,
                                const std::vector<char> &cubin)
{
  if (cubin.empty() || cubin.size() > kMaxCubinPayloadBytes) {
    return false;
  }

  const std::string cache_dir = resolve_cache_dir();
  if (cache_dir.empty()) {
    return false;
  }

  const std::filesystem::path dir_fs = fs_path_from_utf8(cache_dir);
  std::error_code ec;
  std::filesystem::create_directories(dir_fs, ec);
  if (ec) {
    LOG_WARNING << "Bevel CUDA spec: failed to create cache dir " << cache_dir;
    return false;
  }

  static std::atomic<uint64_t> s_tmp_seq{0};
  const uint64_t seq = s_tmp_seq.fetch_add(1, std::memory_order_relaxed);
  const std::string hex = bevel_cuda_spec_key_hex(key, slot);
  const std::string final_path = path_join(cache_dir, hex + ".bvcs");
  const std::string tmp_path = string_printf(
      "%s.tmp.%llu.%llu.%llu",
      final_path.c_str(),
      static_cast<unsigned long long>(current_process_id()),
      static_cast<unsigned long long>(current_thread_hash()),
      static_cast<unsigned long long>(seq));

  CacheHeader hdr;
  hdr.magic = kCacheMagic;
  hdr.version = kCacheVersion;
  hdr.payload_size = uint32_t(cubin.size());
  hdr.crc32 = compute_crc32(cubin.data(), cubin.size());

  FILE *fp = path_fopen(tmp_path, "wb");
  if (!fp) {
    return false;
  }

  const bool wrote_hdr = std::fwrite(&hdr, 1, sizeof(hdr), fp) == sizeof(hdr);
  const bool wrote_body = wrote_hdr &&
                          (std::fwrite(cubin.data(), 1, cubin.size(), fp) == cubin.size());
  const bool flushed = wrote_body && (std::fflush(fp) == 0);
  const bool closed = (std::fclose(fp) == 0);

  if (!flushed || !closed) {
    std::error_code rm_ec;
    std::filesystem::remove(fs_path_from_utf8(tmp_path), rm_ec);
    return false;
  }

#ifdef _WIN32
  const std::wstring tmp_w = string_to_wstring(tmp_path);
  const std::wstring final_w = string_to_wstring(final_path);
  if (!MoveFileExW(tmp_w.c_str(), final_w.c_str(), MOVEFILE_REPLACE_EXISTING)) {
    std::error_code rm_ec;
    std::filesystem::remove(fs_path_from_utf8(tmp_path), rm_ec);
    return false;
  }
#else
  if (std::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
    std::error_code rm_ec;
    std::filesystem::remove(fs_path_from_utf8(tmp_path), rm_ec);
    return false;
  }
#endif

  evict_lru_cache_entries(dir_fs);
  return true;
}

/* Host-testable entry point for verifying `.bvcs` count + total-byte LRU eviction directly. */
void bevel_cuda_spec_evict_lru_cache_for_test(const std::string &cache_dir,
                                              const size_t max_entries,
                                              const uint64_t max_total_bytes)
{
  if (cache_dir.empty()) {
    return;
  }
  evict_lru_cache_entries_with_limits(
      fs_path_from_utf8(cache_dir), max_entries, max_total_bytes);
}

/* --------------------------------------------------------------------
 * Process-wide 3-thread async NVRTC compiler pool.
 */

struct BevelCudaSpecCompiler::Impl {
  struct Job {
    uint64_t device_token = 0;
    uint64_t generation = 0;
    int cuda_driver_version = 0;
    BevelCudaSpecKey key;
    BevelCudaSpecSlot slot = BEVEL_CUDA_SPEC_SLOT_SHADOW;
    std::string source_dir;
    BevelCudaSpecReadyFn on_ready;
  };

  struct ActiveJobKey {
    uint64_t device_token = 0;
    uint64_t generation = 0;
  };

  std::mutex mutex;
  std::condition_variable cv;
  std::condition_variable callback_done_cv;
  std::deque<Job> queue;
  std::vector<ActiveJobKey> in_flight;
  std::unordered_map<uint64_t, uint64_t> min_valid_gen;
  std::unordered_map<uint64_t, std::vector<std::thread::id>> active_callbacks;
  std::vector<std::thread> workers;
  bool workers_started = false;
  bool stopping = false;

  bool is_cancelled_locked(const uint64_t device_token, const uint64_t generation) const
  {
    const auto it = min_valid_gen.find(device_token);
    return it != min_valid_gen.end() && generation < it->second;
  }

  void ensure_workers_started_locked()
  {
    if (workers_started || stopping) {
      return;
    }
    workers_started = true;
    workers.reserve(kCompilerWorkerThreads);
    for (int i = 0; i < kCompilerWorkerThreads; i++) {
      workers.emplace_back([this]() { worker_loop(); });
    }
  }

  void worker_loop()
  {
    struct InFlightGuard {
      Impl *impl = nullptr;
      uint64_t device_token = 0;
      uint64_t generation = 0;
      InFlightGuard(Impl *impl_, const uint64_t token_, const uint64_t gen_)
          : impl(impl_), device_token(token_), generation(gen_)
      {
      }
      ~InFlightGuard()
      {
        if (impl == nullptr) {
          return;
        }
        const std::lock_guard<std::mutex> lock(impl->mutex);
        for (auto it = impl->in_flight.begin(); it != impl->in_flight.end(); ++it) {
          if (it->device_token == device_token && it->generation == generation) {
            impl->in_flight.erase(it);
            break;
          }
        }
      }
      InFlightGuard(const InFlightGuard &) = delete;
      InFlightGuard &operator=(const InFlightGuard &) = delete;
    };

    for (;;) {
      Job job;
      {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [this]() { return stopping || !queue.empty(); });
        if (stopping) {
          return;
        }
        job = std::move(queue.front());
        queue.pop_front();
        if (is_cancelled_locked(job.device_token, job.generation)) {
          continue;
        }
        /* Register in-flight BEFORE releasing mutex so has_active_jobs() sees zero gap between
         * dequeuing and finishing the job. */
        in_flight.push_back(ActiveJobKey{job.device_token, job.generation});
      }
      InFlightGuard in_flight_guard{this, job.device_token, job.generation};

      /* Fast path: check disk cache in case a sibling device/thread just persisted it. */
      std::vector<char> cubin;
      bool ok = bevel_cuda_spec_cache_load(job.key, job.slot, cubin);
      if (!ok) {
        /* BEVEL: Phase 5A begin */
        /* Lazily load NVRTC DLL only on an actual cache miss (warm renders never load NVRTC). */
        const int effective_driver_ver =
            (job.cuda_driver_version > 0) ?
                job.cuda_driver_version :
                int((job.key.nvrtc_version / 100u) * 1000u + (job.key.nvrtc_version % 100u) * 10u);
        if (bevel_nvrtc_init(effective_driver_ver) == 0u) {
          LOG_WARNING << "Bevel CUDA spec: lazy NVRTC init failed for slot=" << slot_name(job.slot)
                      << " (driver=" << effective_driver_ver << ")";
          continue;
        }
        /* BEVEL: Phase 5A end */

        BevelNvrtcCompileRequest req;
        req.sm_arch = job.key.sm_arch;
        req.bevel_variant = job.key.bevel_variant;
        req.use_nanovdb = job.key.use_nanovdb;
        req.kernel_features = job.key.kernel_features;
        /* BEVEL: Phase 7B + Phase 12 begin */
        effective_slot_svm_mask(job.key, job.slot, req.svm_mask_lo, req.svm_mask_hi);
        req.max_closures = effective_slot_max_closures(job.key, job.slot);
        req.svm_stack_size = effective_slot_svm_stack(job.key, job.slot);
        req.slim_closure = job.key.slim_closure;
        const bool slot_need_dpdu =
            (job.slot == BEVEL_CUDA_SPEC_SLOT_SURFACE) ?
                job.key.need_dpdu :
                (job.key.need_dpdu ||
                 bevel_cuda_spec_needs_dpdu(
                     job.key.kernel_features, req.svm_mask_lo, req.svm_mask_hi));
        req.no_dpdu = !slot_need_dpdu;
        req.no_spectral = !job.key.need_spectral;
        /* BEVEL: Phase 7B + Phase 12 end */
        /* BEVEL: Phase 15 P15-B1 begin */
        req.spec_flags = job.key.spec_flags;
        /* BEVEL: Phase 15 P15-B1 end */
        req.closure_mask = job.key.closure_mask;
        req.principled_lobe_mask = job.key.principled_lobe_mask;
        req.slot = int(job.slot);
        req.source_dir = job.source_dir;

        const auto t0 = std::chrono::steady_clock::now();
        std::string compile_log;
        int winning_tier_max_regs = 0;
        int winning_tier_min_blocks = 0;

        /* BEVEL: Phase 5A + 7B + Phase 12..15 begin */
        /* Unified spill-checked occupancy ladder across all 4 specialization slots. */
        BevelSurfaceTierConfig selected_tier{};
        ok = bevel_cuda_spec_compile_slot_ladder(
            job.slot,
            job.key.kernel_features,
            [&](const BevelSurfaceTierConfig &tier,
                std::vector<char> &tier_cubin,
                std::string &tier_log) -> bool {
              BevelNvrtcCompileRequest tier_req = req;
              tier_req.block_size = tier.block_size;
              tier_req.max_regs = tier.max_regs;
              tier_req.min_blocks = tier.min_blocks;
              tier_req.verbose_ptxas = true;
              return bevel_nvrtc_compile_cubin(tier_req, tier_cubin, tier_log);
            },
            cubin,
            compile_log,
            selected_tier);
        if (ok) {
          winning_tier_max_regs = selected_tier.max_regs;
          winning_tier_min_blocks = selected_tier.min_blocks;
        }
        /* BEVEL: Phase 5A + 7B + Phase 12..15 end */

        const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - t0)
                                      .count();

        bool is_stopping = false;
        {
          const std::lock_guard<std::mutex> lock(mutex);
          is_stopping = stopping;
        }

        if (!ok || cubin.empty()) {
          if (!is_stopping) {
            LOG_WARNING << "Bevel CUDA spec: NVRTC compile failed for slot=" << slot_name(job.slot)
                        << " sm_" << job.key.sm_arch << " (" << elapsed_ms
                        << " ms): " << compile_log.substr(0, 512);
          }
          continue;
        }

        /* BEVEL: Phase 14 Fix 2A begin */
        /* Always persist a valid finished CUBIN to disk cache (atomic <2 ms write, zero CUDA
         * context dependency) even when shutdown() began while this NVRTC compile was in flight.
         * Only logging and in-memory callback delivery (`job.on_ready`) are skipped when stopping.
         */
        bevel_cuda_spec_cache_save(job.key, job.slot, cubin);
        /* BEVEL: Phase 14 Fix 2A end */

        if (!is_stopping) {
          const std::string tier_suffix = std::string(", ") + slot_name(job.slot) +
                                          "_max_regs=" + std::to_string(winning_tier_max_regs) +
                                          ", min_blocks=" + std::to_string(winning_tier_min_blocks);
          LOG_INFO << "Bevel CUDA spec: compiled slot=" << slot_name(job.slot) << " sm_"
                   << job.key.sm_arch << " in " << elapsed_ms << " ms (" << cubin.size()
                   << " bytes, max_closures=" << req.max_closures
                   << ", svm_stack=" << req.svm_stack_size
                   << ", slim=" << (req.slim_closure ? 1 : 0)
                   << ", dpdu=" << (req.no_dpdu ? 0 : 1)
                   << ", spectral=" << (req.no_spectral ? 0 : 1)
                   << ", sflags=" << string_printf("0x%x", req.spec_flags) << tier_suffix << ")";
        }
      }

      /* Deliver compiled CUBIN to caller if not stopping and not cancelled. */
      const std::thread::id worker_tid = std::this_thread::get_id();
      {
        const std::lock_guard<std::mutex> lock(mutex);
        if (stopping || is_cancelled_locked(job.device_token, job.generation)) {
          continue;
        }
        active_callbacks[job.device_token].push_back(worker_tid);
      }

      if (job.on_ready) {
        BevelCudaSpecCompiledSlot compiled;
        compiled.generation = job.generation;
        compiled.slot = job.slot;
        compiled.cubin = std::move(cubin);
        job.on_ready(std::move(compiled));
      }

      {
        const std::lock_guard<std::mutex> lock(mutex);
        auto it = active_callbacks.find(job.device_token);
        if (it != active_callbacks.end()) {
          auto &tids = it->second;
          auto tid_it = std::find(tids.begin(), tids.end(), worker_tid);
          if (tid_it != tids.end()) {
            tids.erase(tid_it);
          }
          if (tids.empty()) {
            active_callbacks.erase(it);
          }
          callback_done_cv.notify_all();
        }
      }
    }
  }

  void shutdown()
  {
    std::vector<std::thread> to_join;
    {
      const std::lock_guard<std::mutex> lock(mutex);
      stopping = true;
      queue.clear();
      to_join.swap(workers);
    }
    cv.notify_all();
    for (std::thread &t : to_join) {
      if (t.joinable()) {
        t.join();
      }
    }
  }
};

namespace {
std::atomic<BevelCudaSpecCompiler *> g_compiler_instance{nullptr};
}  // namespace

BevelCudaSpecCompiler::BevelCudaSpecCompiler() : impl_(std::make_unique<Impl>())
{
  g_compiler_instance.store(this, std::memory_order_release);
}

BevelCudaSpecCompiler::~BevelCudaSpecCompiler()
{
  g_compiler_instance.store(nullptr, std::memory_order_release);
  if (impl_) {
    impl_->shutdown();
  }
}

BevelCudaSpecCompiler &BevelCudaSpecCompiler::instance()
{
  static BevelCudaSpecCompiler compiler;
  return compiler;
}

void BevelCudaSpecCompiler::shutdown()
{
  BevelCudaSpecCompiler *inst = g_compiler_instance.load(std::memory_order_acquire);
  if (inst != nullptr && inst->impl_) {
    inst->impl_->shutdown();
  }
}

/* BEVEL: Phase 5.1 begin */
bool BevelCudaSpecCompiler::has_active_jobs(const uint64_t device_token,
                                            const uint64_t generation)
{
  if (device_token == 0ULL || generation == 0ULL) {
    return false;
  }
  BevelCudaSpecCompiler *inst = g_compiler_instance.load(std::memory_order_acquire);
  if (inst == nullptr || !inst->impl_) {
    return false;
  }
  const std::lock_guard<std::mutex> lock(inst->impl_->mutex);
  if (inst->impl_->stopping || inst->impl_->is_cancelled_locked(device_token, generation)) {
    return false;
  }
  for (const Impl::Job &j : inst->impl_->queue) {
    if (j.device_token == device_token && j.generation == generation) {
      return true;
    }
  }
  for (const Impl::ActiveJobKey &active : inst->impl_->in_flight) {
    if (active.device_token == device_token && active.generation == generation) {
      return true;
    }
  }
  return false;
}

const char *bevel_cuda_spec_compiling_status_message()
{
  return "Bevel: optimizing scene shaders (first render only, cached for future runs)...";
}
/* BEVEL: Phase 5.1 end */

uint32_t BevelCudaSpecCompiler::available_nvrtc_version(const int cuda_driver_version)
{
  return bevel_nvrtc_init(cuda_driver_version);
}

void BevelCudaSpecCompiler::enqueue(const uint64_t device_token,
                                    const uint64_t generation,
                                    const BevelCudaSpecKey &key,
                                    const BevelCudaSpecSlot slot,
                                    const std::string &source_dir,
                                    BevelCudaSpecReadyFn on_ready,
                                    const int cuda_driver_version)
{
  const std::lock_guard<std::mutex> lock(impl_->mutex);
  if (impl_->stopping || impl_->is_cancelled_locked(device_token, generation)) {
    return;
  }
  impl_->ensure_workers_started_locked();

  Impl::Job job;
  job.device_token = device_token;
  job.generation = generation;
  job.cuda_driver_version = cuda_driver_version;
  job.key = key;
  job.slot = slot;
  job.source_dir = source_dir;
  job.on_ready = std::move(on_ready);
  impl_->queue.push_back(std::move(job));
  impl_->cv.notify_one();
}

void BevelCudaSpecCompiler::cancel_for_device(const uint64_t device_token,
                                              const uint64_t min_valid_generation)
{
  std::unique_lock<std::mutex> lock(impl_->mutex);
  uint64_t &cur = impl_->min_valid_gen[device_token];
  if (min_valid_generation > cur) {
    cur = min_valid_generation;
  }

  impl_->queue.erase(std::remove_if(impl_->queue.begin(),
                                    impl_->queue.end(),
                                    [&](const Impl::Job &j) {
                                      return j.device_token == device_token &&
                                             j.generation < min_valid_generation;
                                    }),
                     impl_->queue.end());

  /* Wait for any in-flight callback for this device_token on other threads so callers destroying
   * device state never race with `on_ready`. */
  const std::thread::id self_tid = std::this_thread::get_id();
  impl_->callback_done_cv.wait(lock, [&]() {
    auto it = impl_->active_callbacks.find(device_token);
    if (it == impl_->active_callbacks.end()) {
      return true;
    }
    for (const std::thread::id &tid : it->second) {
      if (tid != self_tid) {
        return false;
      }
    }
    return true;
  });

  if (min_valid_generation == UINT64_MAX) {
    /* Device is being destroyed and all queued jobs/callbacks have been drained: reclaim map entry. */
    impl_->min_valid_gen.erase(device_token);
  }
}

CCL_NAMESPACE_END
/* BEVEL: Phase 3A end */
