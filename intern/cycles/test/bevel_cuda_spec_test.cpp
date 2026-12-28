/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: Phase 3A begin */
/* Unit tests for CUDA shading kernel specialization key/mask logic, content-addressed disk cache
 * integrity + LRU eviction, and graceful NVRTC unavailability fallback. */

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "device/cuda/bevel_cuda_spec.h"
#include "device/cuda/bevel_nvrtc.h"
#include "device/device.h"
#include "kernel/features.h"
#include "kernel/svm/types.h"
#include "kernel/types.h"
#include "scene/shader.h"
#include "scene/shader_graph.h"
#include "scene/shader_nodes.h"
#include "util/path.h"
#include "util/profiling.h"
#include "util/stats.h"
#include "util/string.h"
#include "util/unique_ptr.h"

CCL_NAMESPACE_BEGIN

/* Defined in `device/cuda/bevel_cuda_spec.cpp` for direct host-side LRU eviction testing. */
void bevel_cuda_spec_evict_lru_cache_for_test(const std::string &cache_dir,
                                              size_t max_entries,
                                              uint64_t max_total_bytes);

/* Defined in `scene/svm.cpp` for direct surface closure-count regression testing. */
int bevel_count_surface_closures(Shader *shader);

namespace {

class ScopedEnvVar {
 public:
  ScopedEnvVar(const char *name, const std::string &value) : name_(name)
  {
    const char *prev = std::getenv(name);
    if (prev != nullptr) {
      had_prev_ = true;
      prev_value_ = prev;
    }
    set_env(name_.c_str(), value.c_str());
  }

  ~ScopedEnvVar()
  {
    if (had_prev_) {
      set_env(name_.c_str(), prev_value_.c_str());
    }
    else {
      unset_env(name_.c_str());
    }
  }

  ScopedEnvVar(const ScopedEnvVar &) = delete;
  ScopedEnvVar &operator=(const ScopedEnvVar &) = delete;

 private:
  static void set_env(const char *name, const char *value)
  {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
  }

  static void unset_env(const char *name)
  {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
  }

  std::string name_;
  bool had_prev_ = false;
  std::string prev_value_;
};

class ScopedTempDir {
 public:
  explicit ScopedTempDir(const std::string &tag)
  {
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    std::error_code ec;
    const std::filesystem::path base = std::filesystem::temp_directory_path(ec);
    path_ = base / ("bevel_cuda_spec_test_" + tag + "_" + std::to_string(now_ns));
    std::filesystem::create_directories(path_, ec);
  }

  ~ScopedTempDir()
  {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }

  std::string utf8() const
  {
#ifdef _WIN32
    return string_from_wstring(path_.native());
#else
    return path_.string();
#endif
  }

  const std::filesystem::path &fs_path() const
  {
    return path_;
  }

 private:
  std::filesystem::path path_;
};

BevelCudaSpecKey make_sample_key()
{
  BevelCudaSpecKey key;
  key.abi_version = BEVEL_CUDA_SPEC_ABI_VERSION;
  key.nvrtc_version = 1304;
  key.sm_arch = 89;
  key.bevel_variant = true;
  key.use_nanovdb = false;
  key.kernel_features = bevel_cuda_spec_mask_features(
      KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_LIGHT_TREE | KERNEL_FEATURE_DENOISING);
  key.svm_mask_lo = 0x3ULL | (1ULL << uint64_t(NODE_CLOSURE_BSDF));
  key.svm_mask_hi = 1ULL << 2ULL;
  key.closure_mask = bevel_cuda_spec_expand_closure_mask(
      1ULL << uint64_t(CLOSURE_BSDF_PRINCIPLED_ID), BEVEL_PRINCIPLED_LOBE_ALPHA);
  key.principled_lobe_mask = BEVEL_PRINCIPLED_LOBE_ALPHA;
  return key;
}

bool read_raw_file(const std::filesystem::path &p, std::vector<char> &out)
{
  std::ifstream ifs(p, std::ios::binary | std::ios::ate);
  if (!ifs) {
    return false;
  }
  const std::streamsize sz = ifs.tellg();
  if (sz < 0) {
    return false;
  }
  ifs.seekg(0, std::ios::beg);
  out.resize(size_t(sz));
  return sz == 0 || bool(ifs.read(out.data(), sz));
}

bool write_raw_file(const std::filesystem::path &p, const std::vector<char> &data)
{
  std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
  if (!ofs) {
    return false;
  }
  if (!data.empty()) {
    ofs.write(data.data(), std::streamsize(data.size()));
  }
  return bool(ofs);
}

}  // namespace

TEST(BevelCudaSpec, FeatureMaskPreservesShadingBitsAndDropsIrrelevant)
{
  const uint64_t shading_bits =
      KERNEL_FEATURE_NODE_BUMP | KERNEL_FEATURE_NODE_BUMP_STATE | KERNEL_FEATURE_NODE_RAYTRACE |
      KERNEL_FEATURE_NODE_PRINCIPLED_HAIR | KERNEL_FEATURE_NODE_PORTAL |
      KERNEL_FEATURE_POINTCLOUD | KERNEL_FEATURE_HAIR | KERNEL_FEATURE_OBJECT_MOTION |
      KERNEL_FEATURE_BAKING | KERNEL_FEATURE_SUBSURFACE | KERNEL_FEATURE_VOLUME |
      KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_SHADOW_CATCHER | KERNEL_FEATURE_LIGHT_PASSES |
      KERNEL_FEATURE_AO | KERNEL_FEATURE_MNEE | KERNEL_FEATURE_LIGHT_LINKING |
      KERNEL_FEATURE_SHADOW_LINKING | KERNEL_FEATURE_DENOISING | KERNEL_FEATURE_LIGHT_TREE |
      KERNEL_FEATURE_GSPLATS | KERNEL_FEATURE_BEVEL_SMART_CLAMP |
      KERNEL_FEATURE_BEVEL_LT03 | KERNEL_FEATURE_BEVEL_LT04 | KERNEL_FEATURE_BEVEL_LT04_SHADOW |
      KERNEL_FEATURE_BEVEL_MAT08 | KERNEL_FEATURE_BEVEL_BOUNDED_VNDF |
      KERNEL_FEATURE_BEVEL_TURBO_TRANSPORT;

  EXPECT_EQ(bevel_cuda_spec_mask_features(shading_bits), shading_bits);
  EXPECT_EQ(bevel_cuda_spec_mask_features(0ULL), 0ULL);

  const uint64_t irrelevant_bevel_bits =
      KERNEL_FEATURE_BEVEL_VARIANT_MASK &
      ~(KERNEL_FEATURE_BEVEL_SMART_CLAMP |
        KERNEL_FEATURE_BEVEL_LT03 | KERNEL_FEATURE_BEVEL_LT04 | KERNEL_FEATURE_BEVEL_LT04_SHADOW |
        KERNEL_FEATURE_BEVEL_MAT08 | KERNEL_FEATURE_BEVEL_BOUNDED_VNDF |
        KERNEL_FEATURE_BEVEL_TURBO_TRANSPORT);
  const uint64_t irrelevant_bits =
      KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_PATH_GUIDING | KERNEL_FEATURE_OSL_SHADING |
      KERNEL_FEATURE_OSL_CAMERA | KERNEL_FEATURE_NODE_BSDF | KERNEL_FEATURE_NODE_EMISSION |
      irrelevant_bevel_bits;

  EXPECT_EQ(bevel_cuda_spec_mask_features(irrelevant_bits), 0ULL);
  EXPECT_EQ(bevel_cuda_spec_mask_features(shading_bits | irrelevant_bits), shading_bits);
}

TEST(BevelCudaSpec, ExtractSvmMaskForceSetsEndAndJump)
{
  KernelSVMUsage usage;
  std::memset(&usage, 0, sizeof(usage));

  uint64_t lo = 0;
  uint64_t hi = 0;
  bevel_cuda_spec_extract_svm_mask(usage, lo, hi);

  /* NODE_END and NODE_SHADER_JUMP must ALWAYS be forced set even for empty usage. */
  const uint64_t expected_forced = (1ULL << uint64_t(NODE_END)) |
                                   (1ULL << uint64_t(NODE_SHADER_JUMP));
  EXPECT_EQ(lo, expected_forced);
  EXPECT_EQ(hi, 0ULL);

  /* Set nodes in both low (<64) and high (>=64) bit ranges, including derivative variants. */
  usage.NODE_CLOSURE_BSDF = 1;
  usage.NODE_TEX_IMAGE = 1;
  usage.NODE_TEX_IMAGE_DERIVATIVE = 1;
  usage.NODE_MIX = 1;
  usage.NODE_BEVEL = 1;
  usage.NODE_MIX_COLOR = 1;
  usage.NODE_BEVEL_ROUND_EDGES = 1;

  bevel_cuda_spec_extract_svm_mask(usage, lo, hi);

  auto bit_is_set = [&](const ShaderNodeType node) -> bool {
    const int idx = int(node);
    if (idx < 64) {
      return ((lo >> uint64_t(idx)) & 1ULL) != 0ULL;
    }
    return ((hi >> uint64_t(idx - 64)) & 1ULL) != 0ULL;
  };

  EXPECT_TRUE(bit_is_set(NODE_END));
  EXPECT_TRUE(bit_is_set(NODE_SHADER_JUMP));
  EXPECT_TRUE(bit_is_set(NODE_CLOSURE_BSDF));
  EXPECT_TRUE(bit_is_set(NODE_TEX_IMAGE));
  EXPECT_TRUE(bit_is_set(NODE_TEX_IMAGE_DERIVATIVE));
  EXPECT_TRUE(bit_is_set(NODE_MIX));
  EXPECT_TRUE(bit_is_set(NODE_BEVEL));
  EXPECT_TRUE(bit_is_set(NODE_MIX_COLOR));
  EXPECT_TRUE(bit_is_set(NODE_BEVEL_ROUND_EDGES));

  /* Unset nodes must remain 0. */
  EXPECT_FALSE(bit_is_set(NODE_CLOSURE_VOLUME));
  EXPECT_FALSE(bit_is_set(NODE_TEX_VORONOI));
  EXPECT_FALSE(bit_is_set(NODE_RAYCAST));

  /* Verify high word is non-zero because NODE_BEVEL / NODE_MIX_COLOR / NODE_BEVEL_ROUND_EDGES
   * sit at enum indices >= 64. */
  EXPECT_GE(int(NODE_BEVEL_ROUND_EDGES), 64);
  EXPECT_NE(hi, 0ULL);
}

TEST(BevelCudaSpec, SlotNeededRules)
{
  BevelCudaSpecKey key;
  key.kernel_features = 0ULL;

  EXPECT_FALSE(bevel_cuda_spec_slot_needed(key, BEVEL_CUDA_SPEC_SLOT_SHADOW));
  EXPECT_TRUE(bevel_cuda_spec_slot_needed(key, BEVEL_CUDA_SPEC_SLOT_SURFACE));
  EXPECT_TRUE(bevel_cuda_spec_slot_needed(key, BEVEL_CUDA_SPEC_SLOT_LIGHT_BG));
  EXPECT_FALSE(bevel_cuda_spec_slot_needed(key, BEVEL_CUDA_SPEC_SLOT_VOLUME));

  /* Transparent shadows alone activates SLOT_SHADOW but not SLOT_VOLUME. */
  key.kernel_features = KERNEL_FEATURE_TRANSPARENT;
  EXPECT_TRUE(bevel_cuda_spec_slot_needed(key, BEVEL_CUDA_SPEC_SLOT_SHADOW));
  EXPECT_TRUE(bevel_cuda_spec_slot_needed(key, BEVEL_CUDA_SPEC_SLOT_SURFACE));
  EXPECT_TRUE(bevel_cuda_spec_slot_needed(key, BEVEL_CUDA_SPEC_SLOT_LIGHT_BG));
  EXPECT_FALSE(bevel_cuda_spec_slot_needed(key, BEVEL_CUDA_SPEC_SLOT_VOLUME));

  /* Volume activates both SLOT_SHADOW and SLOT_VOLUME. */
  key.kernel_features = KERNEL_FEATURE_VOLUME;
  EXPECT_TRUE(bevel_cuda_spec_slot_needed(key, BEVEL_CUDA_SPEC_SLOT_SHADOW));
  EXPECT_TRUE(bevel_cuda_spec_slot_needed(key, BEVEL_CUDA_SPEC_SLOT_SURFACE));
  EXPECT_TRUE(bevel_cuda_spec_slot_needed(key, BEVEL_CUDA_SPEC_SLOT_LIGHT_BG));
  EXPECT_TRUE(bevel_cuda_spec_slot_needed(key, BEVEL_CUDA_SPEC_SLOT_VOLUME));
}

TEST(BevelCudaSpec, KeyEqualityAndHexSensitivity)
{
  const BevelCudaSpecKey base = make_sample_key();
  BevelCudaSpecKey same = base;
  EXPECT_TRUE(base == same);
  EXPECT_FALSE(base != same);

  const std::string hex_base = bevel_cuda_spec_key_hex(base, BEVEL_CUDA_SPEC_SLOT_SURFACE);
  EXPECT_FALSE(hex_base.empty());
  EXPECT_EQ(hex_base, bevel_cuda_spec_key_hex(same, BEVEL_CUDA_SPEC_SLOT_SURFACE));
  for (const char c : hex_base) {
    const bool is_hex = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    EXPECT_TRUE(is_hex) << "Non-hex character in cache key: " << c;
  }

  /* Changing slot must change key hex. */
  EXPECT_NE(hex_base, bevel_cuda_spec_key_hex(base, BEVEL_CUDA_SPEC_SLOT_SHADOW));

  /* Changing any struct field must change equality and key hex. */
  {
    BevelCudaSpecKey k = base;
    k.sm_arch = 86;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), hex_base);
  }
  {
    BevelCudaSpecKey k = base;
    k.bevel_variant = !base.bevel_variant;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), hex_base);
  }
  {
    BevelCudaSpecKey k = base;
    k.use_nanovdb = !base.use_nanovdb;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), hex_base);
  }
  {
    BevelCudaSpecKey k = base;
    k.svm_mask_hi ^= 1ULL;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), hex_base);
  }
  {
    BevelCudaSpecKey k = base;
    k.closure_mask ^= (1ULL << uint64_t(CLOSURE_BSDF_SHEEN_ID));
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), hex_base);
  }
  {
    BevelCudaSpecKey k = base;
    k.principled_lobe_mask ^= BEVEL_PRINCIPLED_LOBE_COAT;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), hex_base);
  }
  {
    BevelCudaSpecKey k = base;
    k.kernel_features |= KERNEL_FEATURE_BEVEL_SMART_CLAMP;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), hex_base);
  }
  {
    BevelCudaSpecKey k = base;
    k.slim_closure = !base.slim_closure;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), hex_base);
  }
  {
    BevelCudaSpecKey k = base;
    k.need_dpdu = !base.need_dpdu;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), hex_base);
  }
  {
    BevelCudaSpecKey k = base;
    k.need_spectral = !base.need_spectral;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), hex_base);
  }
  {
    BevelCudaSpecKey k = base;
    k.spec_flags ^= BEVEL_SPEC_FLAG_NO_DATA_PASSES;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), hex_base);
  }
}

TEST(BevelCudaSpec, Phase5AAbiVersionAndClosureExpansionSafety)
{
  BevelCudaSpecKey default_key;
  EXPECT_EQ(BEVEL_CUDA_SPEC_ABI_VERSION, 11u);
  EXPECT_EQ(default_key.abi_version, 11u);
  EXPECT_EQ(default_key.closure_mask, ~0ULL);
  EXPECT_EQ(default_key.principled_lobe_mask, ~0U);
  EXPECT_FALSE(default_key.slim_closure);
  EXPECT_TRUE(default_key.need_dpdu);
  EXPECT_TRUE(default_key.need_spectral);
  EXPECT_EQ(default_key.spec_flags, 0u);
  for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
    EXPECT_EQ(default_key.slot_svm_mask_lo[s], 0ULL);
    EXPECT_EQ(default_key.slot_svm_mask_hi[s], 0ULL);
    EXPECT_EQ(default_key.slot_max_closures[s], 64);
    EXPECT_EQ(default_key.slot_svm_stack[s], 255);
  }

  auto bit = [](const ClosureType c) -> uint64_t { return 1ULL << uint64_t(c); };

  /* Empty closure mask falls back safely to unpruned (~0ULL). */
  EXPECT_EQ(bevel_cuda_spec_expand_closure_mask(0ULL, 0U), ~0ULL);

  /* Lean Principled BSDF (all 12 optional lobes off): only PRINCIPLED + DIFFUSE + GGX. */
  {
    const uint64_t expanded = bevel_cuda_spec_expand_closure_mask(
        bit(CLOSURE_BSDF_PRINCIPLED_ID), 0U);
    EXPECT_NE(expanded & bit(CLOSURE_BSDF_PRINCIPLED_ID), 0ULL);
    EXPECT_NE(expanded & bit(CLOSURE_BSDF_DIFFUSE_ID), 0ULL);
    EXPECT_NE(expanded & bit(CLOSURE_BSDF_MICROFACET_GGX_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSDF_TRANSPARENT_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSDF_SHEEN_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSDF_OREN_NAYAR_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSDF_MICROFACET_BECKMANN_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSSRDF_RANDOM_WALK_ID), 0ULL);
  }

  /* Principled BSDF with Transmission + Thin Wall + Sheen + Oren-Nayar + Subsurface. */
  {
    const uint32_t lobes = BEVEL_PRINCIPLED_LOBE_TRANSMISSION | BEVEL_PRINCIPLED_LOBE_THIN_WALL |
                           BEVEL_PRINCIPLED_LOBE_SHEEN | BEVEL_PRINCIPLED_LOBE_OREN_NAYAR |
                           BEVEL_PRINCIPLED_LOBE_SUBSURFACE;
    const uint64_t expanded = bevel_cuda_spec_expand_closure_mask(
        bit(CLOSURE_BSDF_PRINCIPLED_ID), lobes);
    EXPECT_NE(expanded & bit(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID), 0ULL);
    EXPECT_NE(expanded & bit(CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID), 0ULL);
    EXPECT_NE(expanded & bit(CLOSURE_BSDF_TRANSPARENT_ID), 0ULL);
    EXPECT_NE(expanded & bit(CLOSURE_BSDF_SHEEN_ID), 0ULL);
    EXPECT_NE(expanded & bit(CLOSURE_BSDF_OREN_NAYAR_ID), 0ULL);
    EXPECT_NE(expanded & bit(CLOSURE_BSDF_TRANSLUCENT_ID), 0ULL);
    EXPECT_NE(expanded & bit(CLOSURE_BSDF_ROUGH_TRANSLUCENT_ID), 0ULL);
    EXPECT_NE(expanded & bit(CLOSURE_BSSRDF_RANDOM_WALK_ID), 0ULL);
  }

  /* BEVEL: BV-SVM-OPT-P2 begin */
  /* Compact Principled Simple BSDF expands ONLY to PRINCIPLED_SIMPLE + DIFFUSE + GGX. */
  {
    const uint64_t expanded = bevel_cuda_spec_expand_closure_mask(
        bit(CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID), 0U);
    EXPECT_NE(expanded & bit(CLOSURE_BSDF_PRINCIPLED_SIMPLE_ID), 0ULL);
    EXPECT_NE(expanded & bit(CLOSURE_BSDF_DIFFUSE_ID), 0ULL);
    EXPECT_NE(expanded & bit(CLOSURE_BSDF_MICROFACET_GGX_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSDF_PRINCIPLED_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSDF_TRANSPARENT_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSDF_SHEEN_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSDF_OREN_NAYAR_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSDF_THIN_GLASS_TRANSMISSION_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSDF_MICROFACET_BECKMANN_ID), 0ULL);
    EXPECT_EQ(expanded & bit(CLOSURE_BSSRDF_RANDOM_WALK_ID), 0ULL);
  }
  /* BEVEL: BV-SVM-OPT-P2 end */

  /* Virtual-to-runtime expansions for standalone SVM closures. */
  EXPECT_NE(bevel_cuda_spec_expand_closure_mask(bit(CLOSURE_BSDF_MICROFACET_MULTI_GGX_ID), 0U) &
                bit(CLOSURE_BSDF_MICROFACET_GGX_ID),
            0ULL);
  {
    const uint64_t mggx_glass = bevel_cuda_spec_expand_closure_mask(
        bit(CLOSURE_BSDF_MICROFACET_MULTI_GGX_GLASS_ID), 0U);
    EXPECT_NE(mggx_glass & bit(CLOSURE_BSDF_MICROFACET_GGX_GLASS_ID), 0ULL);
    EXPECT_NE(mggx_glass & bit(CLOSURE_BSDF_TRANSPARENT_ID), 0ULL);
  }
  {
    const uint64_t cond = bevel_cuda_spec_expand_closure_mask(
        bit(CLOSURE_BSDF_PHYSICAL_CONDUCTOR), 0U);
    EXPECT_NE(cond & bit(CLOSURE_BSDF_MICROFACET_GGX_ID), 0ULL);
    EXPECT_NE(cond & bit(CLOSURE_BSDF_MICROFACET_BECKMANN_ID), 0ULL);
  }
  {
    const uint64_t f82 = bevel_cuda_spec_expand_closure_mask(bit(CLOSURE_BSDF_F82_CONDUCTOR), 0U);
    EXPECT_NE(f82 & bit(CLOSURE_BSDF_MICROFACET_GGX_ID), 0ULL);
    EXPECT_NE(f82 & bit(CLOSURE_BSDF_MICROFACET_BECKMANN_ID), 0ULL);
  }
  EXPECT_NE(bevel_cuda_spec_expand_closure_mask(bit(CLOSURE_BSDF_DIFFUSE_ID), 0U) &
                bit(CLOSURE_BSDF_OREN_NAYAR_ID),
            0ULL);
  EXPECT_NE(bevel_cuda_spec_expand_closure_mask(bit(CLOSURE_BSDF_HAIR_HUANG_ID), 0U) &
                bit(CLOSURE_BSDF_TRANSPARENT_ID),
            0ULL);
  EXPECT_NE(bevel_cuda_spec_expand_closure_mask(bit(CLOSURE_BSSRDF_RANDOM_WALK_ID), 0U) &
                bit(CLOSURE_BSDF_DIFFUSE_ID),
            0ULL);
  {
    const uint64_t mie = bevel_cuda_spec_expand_closure_mask(bit(CLOSURE_VOLUME_MIE_ID), 0U);
    EXPECT_NE(mie & bit(CLOSURE_VOLUME_HENYEY_GREENSTEIN_ID), 0ULL);
    EXPECT_NE(mie & bit(CLOSURE_VOLUME_DRAINE_ID), 0ULL);
  }
}

TEST(BevelCudaSpec, LeanPbrProfileDetection)
{
  const uint64_t lean = KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_LIGHT_TREE |
                        KERNEL_FEATURE_DENOISING | KERNEL_FEATURE_BEVEL_SMART_CLAMP;
  EXPECT_TRUE(bevel_cuda_spec_is_lean_pbr_profile(0ULL));
  EXPECT_TRUE(bevel_cuda_spec_is_lean_pbr_profile(lean));
  /* Phase 12 + Phase 13: SUBSURFACE, VOLUME, and NODE_RAYTRACE are unlocked for the
   * spill-checked 2-tier (128, 128, 4) -> (128, 168, 3) occupancy ladder. */
  EXPECT_TRUE(bevel_cuda_spec_is_lean_pbr_profile(lean | KERNEL_FEATURE_SUBSURFACE));
  EXPECT_TRUE(bevel_cuda_spec_is_lean_pbr_profile(lean | KERNEL_FEATURE_VOLUME));
  EXPECT_TRUE(bevel_cuda_spec_is_lean_pbr_profile(lean | KERNEL_FEATURE_NODE_RAYTRACE));
  EXPECT_TRUE(bevel_cuda_spec_is_lean_pbr_profile(lean | KERNEL_FEATURE_VOLUME |
                                                  KERNEL_FEATURE_NODE_RAYTRACE));

  EXPECT_FALSE(bevel_cuda_spec_is_lean_pbr_profile(lean | KERNEL_FEATURE_NODE_PRINCIPLED_HAIR));
}

TEST(BevelCudaSpec, PtxasSpillLogParser)
{
  EXPECT_EQ(BEVEL_SPEC_LEAN_MAX_LMEM_BYTES, 2048ULL);

  /* 1. Clean 0-spill, 0-stack, 0-lmem ptxas log -> ACCEPTS (128, 128). */
  {
    const std::string clean_log =
        "ptxas info    : 0 bytes gmem\n"
        "ptxas info    : Compiling entry function 'kernel_gpu_integrator_shade_surface' for 'sm_89'\n"
        "ptxas info    : Function properties for kernel_gpu_integrator_shade_surface\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 128 registers, 400 bytes cmem[0]\n";
    const BevelPtxasSpillInfo info = bevel_cuda_spec_parse_ptxas_spills(clean_log);
    EXPECT_TRUE(info.parsed);
    EXPECT_EQ(info.registers, 128u);
    EXPECT_EQ(info.stack_frame_bytes, 0u);
    EXPECT_EQ(info.spill_stores_bytes, 0u);
    EXPECT_EQ(info.spill_loads_bytes, 0u);
    EXPECT_EQ(info.lmem_bytes, 0u);
    EXPECT_FALSE(info.has_spills_or_excess_lmem());
  }

  /* 2. 0-spill + lmem <= 2048 B (and stack frame <= 2048 B) -> ACCEPTS (128, 128). */
  {
    const std::string lean_lmem_log =
        "ptxas info    : Function properties for kernel_gpu_integrator_shade_surface\n"
        "    1536 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 128 registers, 2048 bytes lmem, 400 bytes cmem[0]\n";
    const BevelPtxasSpillInfo info = bevel_cuda_spec_parse_ptxas_spills(lean_lmem_log);
    EXPECT_TRUE(info.parsed);
    EXPECT_EQ(info.registers, 128u);
    EXPECT_EQ(info.stack_frame_bytes, 1536u);
    EXPECT_EQ(info.lmem_bytes, 2048u);
    EXPECT_FALSE(info.has_spills_or_excess_lmem());
  }

  /* 3. Non-zero register spill stores/loads (including in a helper function) -> REJECTS. */
  {
    const std::string spilled_log =
        "ptxas info    : Function properties for _ZN3ccl21svm_node_closure_bsdfEv\n"
        "    0 bytes stack frame, 64 bytes spill stores, 96 bytes spill loads\n"
        "ptxas info    : Function properties for kernel_gpu_integrator_shade_surface\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 128 registers, 400 bytes cmem[0]\n";
    const BevelPtxasSpillInfo info = bevel_cuda_spec_parse_ptxas_spills(spilled_log);
    EXPECT_TRUE(info.parsed);
    EXPECT_EQ(info.spill_stores_bytes, 64u);
    EXPECT_EQ(info.spill_loads_bytes, 96u);
    EXPECT_TRUE(info.has_spills_or_excess_lmem());
  }

  /* 4. Excess local memory (> 2048 B, e.g. unspecialized 6432 B) with 0 spills -> REJECTS. */
  {
    const std::string lmem_log =
        "ptxas info    : Function properties for kernel_gpu_integrator_shade_surface\n"
        "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 128 registers, 2049 bytes lmem, 400 bytes cmem[0]\n";
    const BevelPtxasSpillInfo info = bevel_cuda_spec_parse_ptxas_spills(lmem_log);
    EXPECT_TRUE(info.parsed);
    EXPECT_EQ(info.lmem_bytes, 2049u);
    EXPECT_TRUE(info.has_spills_or_excess_lmem());
  }

  /* 5. Excess stack frame (> 2048 B) with 0 spills -> REJECTS. */
  {
    const std::string stack_log =
        "ptxas info    : Function properties for kernel_gpu_integrator_shade_surface\n"
        "    6432 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 128 registers, 400 bytes cmem[0]\n";
    const BevelPtxasSpillInfo info = bevel_cuda_spec_parse_ptxas_spills(stack_log);
    EXPECT_TRUE(info.parsed);
    EXPECT_EQ(info.stack_frame_bytes, 6432u);
    EXPECT_TRUE(info.has_spills_or_excess_lmem());
  }

  /* 6. Empty / unrecognized log fails safe -> has_spills_or_excess_lmem() is true. */
  {
    const BevelPtxasSpillInfo info = bevel_cuda_spec_parse_ptxas_spills("");
    EXPECT_FALSE(info.parsed);
    EXPECT_TRUE(info.has_spills_or_excess_lmem());
  }
}

TEST(BevelCudaSpec, BucketMaxClosuresAndSvmStack)
{
  /* Phase 12 MAX_CLOSURE buckets: {4, 6, 8, 12, 16, 24, 32, 64} (CAUSTICS_MAX_CLOSURE = 4 min). */
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(-1), 4);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(0), 4);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(1), 4);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(4), 4);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(5), 6);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(6), 6);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(7), 8);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(8), 8);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(9), 12);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(12), 12);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(13), 16);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(16), 16);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(17), 24);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(24), 24);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(25), 32);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(32), 32);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(33), 64);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(64), 64);
  EXPECT_EQ(bevel_cuda_spec_bucket_max_closures(96), 64);

  /* Phase 12 SVM_STACK_SIZE buckets: {16, 24, 32, 48, 64, 96, 128, 255} with +4 safety margin. */
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(-1), 16);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(0), 16);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(12), 16);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(13), 24);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(20), 24);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(21), 32);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(28), 32);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(29), 48);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(44), 48);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(45), 64);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(60), 64);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(61), 96);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(92), 96);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(93), 128);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(124), 128);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(125), 255);
  EXPECT_EQ(bevel_cuda_spec_bucket_svm_stack(255), 255);

  /* BEVEL: BV-VOL-SLOT3-L1 begin */
  /* Volume closure buckets: {4, 8}. */
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_closures(-1), 4);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_closures(0), 4);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_closures(1), 4);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_closures(2), 4);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_closures(4), 4);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_closures(5), 8);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_closures(8), 8);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_closures(16), 8);

  /* Volume SVM_STACK_SIZE buckets match finer {16, 24, 32, 48, 64, 96, 128, 255}. */
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_svm_stack(-1), 16);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_svm_stack(0), 16);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_svm_stack(12), 16);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_svm_stack(13), 24);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_svm_stack(28), 32);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_svm_stack(29), 48);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_svm_stack(60), 64);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_svm_stack(61), 96);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_svm_stack(93), 128);
  EXPECT_EQ(bevel_cuda_spec_bucket_volume_svm_stack(125), 255);
  /* BEVEL: BV-VOL-SLOT3-L1 end */
}

TEST(BevelCudaSpec, PerSlotKeyDifferentiation)
{
  BevelCudaSpecKey base = make_sample_key();
  for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
    base.slot_svm_mask_lo[s] = base.svm_mask_lo;
    base.slot_svm_mask_hi[s] = base.svm_mask_hi;
    base.slot_max_closures[s] = (s == BEVEL_CUDA_SPEC_SLOT_SURFACE) ? 16 : 8;
    base.slot_svm_stack[s] = (s == BEVEL_CUDA_SPEC_SLOT_SURFACE) ? 64 : 32;
  }

  const std::string surf_hex = bevel_cuda_spec_key_hex(base, BEVEL_CUDA_SPEC_SLOT_SURFACE);
  const std::string shadow_hex = bevel_cuda_spec_key_hex(base, BEVEL_CUDA_SPEC_SLOT_SHADOW);
  const std::string light_hex = bevel_cuda_spec_key_hex(base, BEVEL_CUDA_SPEC_SLOT_LIGHT_BG);
  const std::string vol_hex = bevel_cuda_spec_key_hex(base, BEVEL_CUDA_SPEC_SLOT_VOLUME);

  /* Changing SLOT_SURFACE max_closures changes SLOT_SURFACE key hex, not SLOT_LIGHT_BG. */
  {
    BevelCudaSpecKey k = base;
    k.slot_max_closures[BEVEL_CUDA_SPEC_SLOT_SURFACE] = 32;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), surf_hex);
    EXPECT_EQ(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_LIGHT_BG), light_hex);
  }

  /* Changing SLOT_SURFACE svm_stack changes SLOT_SURFACE key hex, not SLOT_SHADOW. */
  {
    BevelCudaSpecKey k = base;
    k.slot_svm_stack[BEVEL_CUDA_SPEC_SLOT_SURFACE] = 128;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), surf_hex);
    EXPECT_EQ(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SHADOW), shadow_hex);
  }

  /* Changing per-slot svm_mask_lo/hi affects only the targeted slot's cache key hex. */
  {
    BevelCudaSpecKey k = base;
    k.slot_svm_mask_lo[BEVEL_CUDA_SPEC_SLOT_VOLUME] ^= (1ULL << uint64_t(NODE_TEX_NOISE));
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_VOLUME), vol_hex);
    EXPECT_EQ(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), surf_hex);
    EXPECT_EQ(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SHADOW), shadow_hex);
    EXPECT_EQ(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_LIGHT_BG), light_hex);
  }
  {
    BevelCudaSpecKey k = base;
    k.slot_svm_mask_hi[BEVEL_CUDA_SPEC_SLOT_SHADOW] ^= 1ULL;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SHADOW), shadow_hex);
    EXPECT_EQ(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), surf_hex);
  }

  /* BEVEL: BV-VOL-SLOT3-L1 begin */
  /* Volume slot max_closures=4 vs 8 and svm_stack=16 vs 32 produce distinct volume cache keys
   * without perturbing surface/shadow/light_bg slots. */
  {
    BevelCudaSpecKey k = base;
    k.slot_max_closures[BEVEL_CUDA_SPEC_SLOT_VOLUME] = 4;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_VOLUME), vol_hex);
    EXPECT_EQ(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), surf_hex);
    EXPECT_EQ(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SHADOW), shadow_hex);
    EXPECT_EQ(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_LIGHT_BG), light_hex);
  }
  {
    BevelCudaSpecKey k = base;
    k.slot_svm_stack[BEVEL_CUDA_SPEC_SLOT_VOLUME] = 16;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_VOLUME), vol_hex);
    EXPECT_EQ(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), surf_hex);
  }
  /* BEVEL: BV-VOL-SLOT3-L1 end */
}

TEST(BevelCudaSpec, FastStatSourceFingerprintSpeedAndInvalidation)
{
  ScopedTempDir tmp("src_fp");
  std::error_code ec;
  const std::filesystem::path sub_a = tmp.fs_path() / "kernel" / "svm";
  const std::filesystem::path sub_b = tmp.fs_path() / "kernel" / "integrator";
  std::filesystem::create_directories(sub_a, ec);
  std::filesystem::create_directories(sub_b, ec);

  for (int i = 0; i < 32; ++i) {
    ASSERT_TRUE(write_raw_file(sub_a / ("node_" + std::to_string(i) + ".h"), {'a', 'b', 'c'}));
    ASSERT_TRUE(write_raw_file(sub_b / ("pass_" + std::to_string(i) + ".h"), {'x', 'y', 'z', '!'}));
  }

  const auto t0 = std::chrono::steady_clock::now();
  const std::string fp1 = bevel_cuda_spec_source_fingerprint(tmp.utf8());
  const double elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - t0)
                                .count();
  EXPECT_FALSE(fp1.empty());
  EXPECT_LT(elapsed_ms, 50.0);
  EXPECT_EQ(fp1, bevel_cuda_spec_source_fingerprint(tmp.utf8()));

  /* 1. Changing a file's size immediately changes the fingerprint. */
  const std::filesystem::path target = sub_a / "node_7.h";
  ASSERT_TRUE(write_raw_file(target, {'a', 'b', 'c', 'd', 'e'}));
  const std::string fp2 = bevel_cuda_spec_source_fingerprint(tmp.utf8());
  EXPECT_NE(fp2, fp1);

  /* 2. Changing only a file's mtime (same size) immediately changes the fingerprint. */
  const auto cur_mtime = std::filesystem::last_write_time(target, ec);
  ASSERT_FALSE(ec);
  std::filesystem::last_write_time(target, cur_mtime + std::chrono::seconds(5), ec);
  ASSERT_FALSE(ec);
  const std::string fp3 = bevel_cuda_spec_source_fingerprint(tmp.utf8());
  EXPECT_NE(fp3, fp2);

  /* 3. Adding a new file immediately changes the fingerprint. */
  ASSERT_TRUE(write_raw_file(sub_b / "extra.h", {'1'}));
  const std::string fp4 = bevel_cuda_spec_source_fingerprint(tmp.utf8());
  EXPECT_NE(fp4, fp3);
}

TEST(BevelCudaSpec, LightweightNvrtcProbeNeverLoadsDll)
{
  /* No prior test loads NVRTC. */
  EXPECT_FALSE(bevel_nvrtc_is_loaded());

  /* Missing override returns 0 without loading. */
  {
    ScopedEnvVar env_nvrtc("BEVEL_NVRTC_PATH", "__nonexistent__");
    EXPECT_EQ(bevel_nvrtc_probe_version_lightweight(13040), 0);
    EXPECT_EQ(bevel_nvrtc_probe_version_lightweight(0), 0);
    EXPECT_FALSE(bevel_nvrtc_is_loaded());
  }

  /* Dummy empty file in a CUDA/v13.4/bin/x64 layout: LoadLibraryExW would fail if called,
   * while lightweight metadata probe extracts 13040 and respects the driver-version ceiling. */
  {
    ScopedTempDir tmp("nvrtc_probe");
#ifdef _WIN32
    const std::filesystem::path dll_dir = tmp.fs_path() / "CUDA" / "v13.4" / "bin" / "x64";
    const std::filesystem::path dll_path = dll_dir / "nvrtc64_130_0.dll";
#else
    const std::filesystem::path dll_dir = tmp.fs_path() / "cuda-13.4" / "lib64";
    const std::filesystem::path dll_path = dll_dir / "libnvrtc.so.13.4";
#endif
    std::error_code ec;
    std::filesystem::create_directories(dll_dir, ec);
    ASSERT_TRUE(write_raw_file(dll_path, {'D', 'U', 'M', 'M', 'Y'}));

#ifdef _WIN32
    const std::string dll_utf8 = string_from_wstring(dll_path.native());
#else
    const std::string dll_utf8 = dll_path.string();
#endif
    ScopedEnvVar env_nvrtc("BEVEL_NVRTC_PATH", dll_utf8);
    EXPECT_EQ(bevel_nvrtc_probe_version_lightweight(13040), 13040);
    EXPECT_EQ(bevel_nvrtc_probe_version_lightweight(14000), 13040);
    /* Phase 13: Same-major CUDA 13 MVC accepts 13.4 NVRTC on 13.2/13.0 drivers, while rejecting
     * cross-major CUDA 12.8 drivers. */
    EXPECT_EQ(bevel_nvrtc_probe_version_lightweight(13020), 13040);
    EXPECT_EQ(bevel_nvrtc_probe_version_lightweight(13000), 13040);
    EXPECT_EQ(bevel_nvrtc_probe_version_lightweight(12080), 0);
    EXPECT_EQ(bevel_nvrtc_probe_version_lightweight(0), 0);
    EXPECT_FALSE(bevel_nvrtc_is_loaded());
  }

  /* Host toolkit probe (if installed) must also leave NVRTC unloaded. */
  {
    ScopedEnvVar env_nvrtc("BEVEL_NVRTC_PATH", "");
    const int probed = bevel_nvrtc_probe_version_lightweight(99000);
    if (probed > 0) {
      EXPECT_LE(probed, 99000);
      EXPECT_EQ(probed % 10, 0);
      EXPECT_GE(probed, 11000);
    }
    EXPECT_EQ(bevel_nvrtc_probe_version_lightweight(1000), 0);
    EXPECT_FALSE(bevel_nvrtc_is_loaded());
  }
}

TEST(BevelCudaSpec, DiskCacheRoundTripAndCorruptionRejection)
{
  ScopedTempDir tmp("roundtrip");
  ScopedEnvVar env_cache("BEVEL_CUDA_SPEC_CACHE_DIR", tmp.utf8());

  const BevelCudaSpecKey key = make_sample_key();
  const BevelCudaSpecSlot slot = BEVEL_CUDA_SPEC_SLOT_SURFACE;

  std::vector<char> loaded;
  EXPECT_FALSE(bevel_cuda_spec_cache_load(key, slot, loaded));

  std::vector<char> payload(4096);
  for (size_t i = 0; i < payload.size(); i++) {
    payload[i] = char((i * 131u + 17u) & 0xFFu);
  }

  ASSERT_TRUE(bevel_cuda_spec_cache_save(key, slot, payload));
  ASSERT_TRUE(bevel_cuda_spec_cache_load(key, slot, loaded));
  EXPECT_EQ(loaded, payload);

  const std::filesystem::path entry_path =
      tmp.fs_path() / (bevel_cuda_spec_key_hex(key, slot) + ".bvcs");
  ASSERT_TRUE(std::filesystem::exists(entry_path));

  std::vector<char> valid_raw;
  ASSERT_TRUE(read_raw_file(entry_path, valid_raw));
  ASSERT_EQ(valid_raw.size(), 16u + payload.size());

  /* 1. Corrupt magic header bytes -> rejected. */
  {
    std::vector<char> bad = valid_raw;
    bad[0] ^= 0x01;
    ASSERT_TRUE(write_raw_file(entry_path, bad));
    EXPECT_FALSE(bevel_cuda_spec_cache_load(key, slot, loaded));
  }

  /* 2. Corrupt version header field -> rejected. */
  {
    std::vector<char> bad = valid_raw;
    bad[4] = 99;
    ASSERT_TRUE(write_raw_file(entry_path, bad));
    EXPECT_FALSE(bevel_cuda_spec_cache_load(key, slot, loaded));
  }

  /* 3. Flip a single bit in payload (CRC-32 mismatch) -> rejected. */
  {
    std::vector<char> bad = valid_raw;
    bad[16 + 123] ^= 0x40;
    ASSERT_TRUE(write_raw_file(entry_path, bad));
    EXPECT_FALSE(bevel_cuda_spec_cache_load(key, slot, loaded));
  }

  /* 4. Truncated file -> rejected. */
  {
    std::vector<char> bad(valid_raw.begin(), valid_raw.begin() + 100);
    ASSERT_TRUE(write_raw_file(entry_path, bad));
    EXPECT_FALSE(bevel_cuda_spec_cache_load(key, slot, loaded));
  }

  /* 5. Trailing garbage appended -> rejected. */
  {
    std::vector<char> bad = valid_raw;
    bad.push_back(0x5A);
    ASSERT_TRUE(write_raw_file(entry_path, bad));
    EXPECT_FALSE(bevel_cuda_spec_cache_load(key, slot, loaded));
  }

  /* 6. Re-saving atomically replaces corrupted file and recovers cleanly. */
  ASSERT_TRUE(bevel_cuda_spec_cache_save(key, slot, payload));
  loaded.clear();
  ASSERT_TRUE(bevel_cuda_spec_cache_load(key, slot, loaded));
  EXPECT_EQ(loaded, payload);
}

TEST(BevelCudaSpec, DiskCacheLruEvictionCap128AndByteLimit)
{
  /* 1. Entry count cap: 135 saves cap at 128 entries (retaining > 64 and the newest entry). */
  {
    ScopedTempDir tmp("lru_count");
    ScopedEnvVar env_cache("BEVEL_CUDA_SPEC_CACHE_DIR", tmp.utf8());

    const std::vector<char> payload = {'E', 'L', 'F', 1, 2, 3, 4, 5};
    BevelCudaSpecKey last_key = make_sample_key();

    for (uint64_t i = 0; i < 135; i++) {
      BevelCudaSpecKey key = make_sample_key();
      key.svm_mask_hi = i + 1ULL;
      ASSERT_TRUE(bevel_cuda_spec_cache_save(key, BEVEL_CUDA_SPEC_SLOT_LIGHT_BG, payload));
      last_key = key;
    }

    size_t bvcs_count = 0;
    std::error_code ec;
    for (const auto &entry : std::filesystem::directory_iterator(tmp.fs_path(), ec)) {
      if (entry.is_regular_file(ec) && entry.path().extension() == ".bvcs") {
        bvcs_count++;
      }
    }
    EXPECT_EQ(bvcs_count, 128u);

    std::vector<char> loaded;
    EXPECT_TRUE(bevel_cuda_spec_cache_load(last_key, BEVEL_CUDA_SPEC_SLOT_LIGHT_BG, loaded));
    EXPECT_EQ(loaded, payload);
  }

  /* 2. Byte-size cap + oldest-mtime eviction + non-.bvcs preservation. */
  {
    ScopedTempDir tmp("lru_bytes");
    const std::vector<char> blob(2048u, 'B');
    const auto base_time = std::filesystem::file_time_type::clock::now() - std::chrono::hours(1);

    std::vector<std::filesystem::path> files;
    for (int i = 0; i < 6; ++i) {
      const std::filesystem::path p = tmp.fs_path() / ("entry_" + std::to_string(i) + ".bvcs");
      ASSERT_TRUE(write_raw_file(p, blob));
      std::error_code ec;
      std::filesystem::last_write_time(p, base_time + std::chrono::seconds(i * 10), ec);
      ASSERT_FALSE(ec);
      files.push_back(p);
    }
    const std::filesystem::path unrelated = tmp.fs_path() / "keep_me.txt";
    ASSERT_TRUE(write_raw_file(unrelated, blob));

    /* Cap at 128 entries / 5000 bytes -> evicts oldest 4 `.bvcs` files, keeps newest 2 (4096 B). */
    bevel_cuda_spec_evict_lru_cache_for_test(tmp.utf8(), 128u, 5000ULL);

    for (int i = 0; i < 4; ++i) {
      EXPECT_FALSE(std::filesystem::exists(files[i])) << "Oldest entry " << i << " should evict";
    }
    EXPECT_TRUE(std::filesystem::exists(files[4]));
    EXPECT_TRUE(std::filesystem::exists(files[5]));
    EXPECT_TRUE(std::filesystem::exists(unrelated));

    /* 3. Count limit stricter than byte limit: cap at 1 entry / 1 MB -> keeps only newest. */
    bevel_cuda_spec_evict_lru_cache_for_test(tmp.utf8(), 1u, 1024ULL * 1024ULL);
    EXPECT_FALSE(std::filesystem::exists(files[4]));
    EXPECT_TRUE(std::filesystem::exists(files[5]));

    /* 4. Single newest valid entry is retained even if it alone exceeds max_total_bytes. */
    ASSERT_TRUE(write_raw_file(files[4], blob));
    {
      std::error_code ec;
      std::filesystem::last_write_time(files[4], base_time + std::chrono::seconds(40), ec);
      ASSERT_FALSE(ec);
    }
    bevel_cuda_spec_evict_lru_cache_for_test(tmp.utf8(), 128u, 512ULL);
    EXPECT_FALSE(std::filesystem::exists(files[4]));
    EXPECT_TRUE(std::filesystem::exists(files[5]));
  }
}

TEST(BevelCudaSpec, NvrtcNonExistentPathReturnsUnavailableCleanly)
{
  ScopedEnvVar env_nvrtc("BEVEL_NVRTC_PATH", "__nonexistent__");

  BevelCudaSpecCompiler &compiler = BevelCudaSpecCompiler::instance();
  EXPECT_EQ(compiler.available_nvrtc_version(13040), 0u);
  EXPECT_EQ(compiler.available_nvrtc_version(12080), 0u);
  EXPECT_EQ(compiler.available_nvrtc_version(0), 0u);

  /* Cancellation for an unused device token must complete immediately without blocking. */
  compiler.cancel_for_device(0xDEADBEEFULL, 42ULL);
}

/* BEVEL: BV-SPEC-PREFETCH begin */
TEST(BevelCudaSpec, PrefetchKeyMatchAndFeatureMismatch)
{
  ScopedTempDir tmp("prefetch_key");
  ScopedEnvVar env_cache("BEVEL_CUDA_SPEC_CACHE_DIR", tmp.utf8());

  BevelCudaSpecKey predicted = make_sample_key();
  predicted.kernel_features |= KERNEL_FEATURE_BEVEL_SMART_CLAMP;
  for (int s = 0; s < BEVEL_CUDA_SPEC_NUM_SLOTS; ++s) {
    predicted.slot_svm_mask_lo[s] = predicted.svm_mask_lo;
    predicted.slot_svm_mask_hi[s] = predicted.svm_mask_hi;
    predicted.slot_max_closures[s] = 8;
    predicted.slot_svm_stack[s] = 64;
  }

  /* 1. Identical final key matches predicted prefetch key and resolves to same `.bvcs` cache entry. */
  const BevelCudaSpecKey matched_final = predicted;
  EXPECT_TRUE(predicted == matched_final);
  EXPECT_FALSE(predicted != matched_final);
  EXPECT_EQ(bevel_cuda_spec_key_hex(predicted, BEVEL_CUDA_SPEC_SLOT_SURFACE),
            bevel_cuda_spec_key_hex(matched_final, BEVEL_CUDA_SPEC_SLOT_SURFACE));

  const std::vector<char> predicted_cubin = {'S', 'C', '_', 'O', 'N', 1, 2, 3, 4};
  ASSERT_TRUE(
      bevel_cuda_spec_cache_save(predicted, BEVEL_CUDA_SPEC_SLOT_SURFACE, predicted_cubin));

  std::vector<char> loaded;
  EXPECT_TRUE(bevel_cuda_spec_cache_load(matched_final, BEVEL_CUDA_SPEC_SLOT_SURFACE, loaded));
  EXPECT_EQ(loaded, predicted_cubin);

  /* 2. Clearing a shading feature bit after prefetch start MUST mismatch so optimize_for_scene()
   * discards prefetched modules cleanly. */
  BevelCudaSpecKey feature_cleared = predicted;
  feature_cleared.kernel_features &= ~KERNEL_FEATURE_BEVEL_SMART_CLAMP;
  EXPECT_NE(predicted, feature_cleared);
  EXPECT_FALSE(predicted == feature_cleared);
  EXPECT_NE(bevel_cuda_spec_key_hex(predicted, BEVEL_CUDA_SPEC_SLOT_SURFACE),
            bevel_cuda_spec_key_hex(feature_cleared, BEVEL_CUDA_SPEC_SLOT_SURFACE));

  /* Cache entry written for predicted key must NOT satisfy the feature-cleared final key. */
  loaded.clear();
  EXPECT_FALSE(bevel_cuda_spec_cache_load(feature_cleared, BEVEL_CUDA_SPEC_SLOT_SURFACE, loaded));
}

TEST(BevelCudaSpec, PrefetchEnvGuards)
{
  /* Default / empty / "0" -> disabled flags are false. */
  {
    ScopedEnvVar env_spec("BEVEL_DISABLE_CUDA_SPEC", "");
    ScopedEnvVar env_prefetch("BEVEL_DISABLE_SPEC_PREFETCH", "");
    ScopedEnvVar env_cpu_only("BEVEL_SPEC_PREFETCH_CPU_ONLY", "");
    EXPECT_FALSE(bevel_cuda_spec_disabled());
    EXPECT_FALSE(bevel_cuda_spec_prefetch_disabled());
    EXPECT_FALSE(bevel_cuda_spec_prefetch_cpu_only());
  }
  {
    ScopedEnvVar env_spec("BEVEL_DISABLE_CUDA_SPEC", "0");
    ScopedEnvVar env_prefetch("BEVEL_DISABLE_SPEC_PREFETCH", "0");
    ScopedEnvVar env_cpu_only("BEVEL_SPEC_PREFETCH_CPU_ONLY", "0");
    EXPECT_FALSE(bevel_cuda_spec_disabled());
    EXPECT_FALSE(bevel_cuda_spec_prefetch_disabled());
    EXPECT_FALSE(bevel_cuda_spec_prefetch_cpu_only());
  }

  /* "1" toggles each guard independently. */
  {
    ScopedEnvVar env_spec("BEVEL_DISABLE_CUDA_SPEC", "1");
    ScopedEnvVar env_prefetch("BEVEL_DISABLE_SPEC_PREFETCH", "0");
    ScopedEnvVar env_cpu_only("BEVEL_SPEC_PREFETCH_CPU_ONLY", "0");
    EXPECT_TRUE(bevel_cuda_spec_disabled());
    EXPECT_FALSE(bevel_cuda_spec_prefetch_disabled());
    EXPECT_FALSE(bevel_cuda_spec_prefetch_cpu_only());
  }
  {
    ScopedEnvVar env_spec("BEVEL_DISABLE_CUDA_SPEC", "0");
    ScopedEnvVar env_prefetch("BEVEL_DISABLE_SPEC_PREFETCH", "1");
    ScopedEnvVar env_cpu_only("BEVEL_SPEC_PREFETCH_CPU_ONLY", "0");
    EXPECT_FALSE(bevel_cuda_spec_disabled());
    EXPECT_TRUE(bevel_cuda_spec_prefetch_disabled());
    EXPECT_FALSE(bevel_cuda_spec_prefetch_cpu_only());
  }
  {
    ScopedEnvVar env_spec("BEVEL_DISABLE_CUDA_SPEC", "0");
    ScopedEnvVar env_prefetch("BEVEL_DISABLE_SPEC_PREFETCH", "0");
    ScopedEnvVar env_cpu_only("BEVEL_SPEC_PREFETCH_CPU_ONLY", "1");
    EXPECT_FALSE(bevel_cuda_spec_disabled());
    EXPECT_FALSE(bevel_cuda_spec_prefetch_disabled());
    EXPECT_TRUE(bevel_cuda_spec_prefetch_cpu_only());
  }
}

TEST(BevelCudaSpec, DeviceNoOpPrefetchAndClosureInvalidationGuard)
{
  /* 1. Base Device no-op hooks must be safe (no crash, no error) on non-CUDA / dummy devices. */
  {
    Stats stats;
    Profiler profiler;
    unique_ptr<Device> device = Device::create(Device::dummy_device(), stats, profiler, true);
    ASSERT_NE(device.get(), nullptr);
    EXPECT_FALSE(device->have_error());
    device->bevel_prefetch_spec_modules(nullptr);
    device->bevel_cancel_spec_prefetch();
    device->bevel_cancel_spec_prefetch();
    EXPECT_FALSE(device->have_error());
  }

  /* 2. Cross-track closure invalidation guard:
   *    Eng 4 tightens Dielectric PBR surface bucket to 8 while F12 `kdata->max_closures` may
   *    still be 12. When `bevel_spec_active_kdata_max_closures_ == 12`, `kdata->max_closures == 12`
   *    must NOT spuriously invalidate the bucket-8 surface module. */
  const uint64_t non_volume_features = KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_LIGHT_TREE;
  EXPECT_FALSE(bevel_cuda_spec_closures_uncovered(
      /*kdata_max_closures=*/12,
      non_volume_features,
      /*active_surface_max_closures=*/8,
      /*baseline_kdata_max_closures=*/12));

  /* Smaller kdata_max_closures also stays covered. */
  EXPECT_FALSE(bevel_cuda_spec_closures_uncovered(10, non_volume_features, 8, 12));

  /* Growing kdata_max_closures beyond BOTH active bucket (8) AND baseline (12) MUST invalidate. */
  EXPECT_TRUE(bevel_cuda_spec_closures_uncovered(13, non_volume_features, 8, 12));
  EXPECT_TRUE(bevel_cuda_spec_closures_uncovered(24, non_volume_features, 8, 12));

  /* Uninitialized baseline (0) still invalidates when kdata exceeds active bucket. */
  EXPECT_TRUE(bevel_cuda_spec_closures_uncovered(12, non_volume_features, 8, 0));

  /* Within active compiled surface bucket (16) never invalidates even if baseline was smaller. */
  EXPECT_FALSE(bevel_cuda_spec_closures_uncovered(12, non_volume_features, 16, 8));
  EXPECT_FALSE(bevel_cuda_spec_closures_uncovered(16, non_volume_features, 16, 8));
  EXPECT_TRUE(bevel_cuda_spec_closures_uncovered(17, non_volume_features, 16, 8));

  /* Viewport (MAX_CLOSURE == 64) and volume scenes never trigger closure invalidation. */
  EXPECT_FALSE(bevel_cuda_spec_closures_uncovered(MAX_CLOSURE, non_volume_features, 8, 12));
  EXPECT_FALSE(bevel_cuda_spec_closures_uncovered(
      32, non_volume_features | KERNEL_FEATURE_VOLUME, 8, 12));
}
/* BEVEL: BV-SPEC-PREFETCH end */

/* BEVEL: Phase 12 BV-SPEC-LMEM-SLIM begin */
TEST(BevelCudaSpec, Phase12TwoTierSurfaceOccupancyLadder)
{
  const uint64_t lean = KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_LIGHT_TREE;
  const uint64_t lean_sss = lean | KERNEL_FEATURE_SUBSURFACE;
  const uint64_t lean_vol_rt = lean | KERNEL_FEATURE_VOLUME | KERNEL_FEATURE_NODE_RAYTRACE;
  const uint64_t heavy_hair = lean | KERNEL_FEATURE_NODE_PRINCIPLED_HAIR;

  /* 1. Verify 2-tier table ordering for lean PBR, SUBSURFACE, and VOLUME|NODE_RAYTRACE, and
   * 1-tier for heavy profiles (PRINCIPLED_HAIR). */
  const auto lean_tiers = bevel_cuda_spec_surface_tiers(lean);
  ASSERT_EQ(lean_tiers.size(), 2u);
  EXPECT_EQ(lean_tiers[0].block_size, 128);
  EXPECT_EQ(lean_tiers[0].max_regs, 128);
  EXPECT_EQ(lean_tiers[0].min_blocks, 4);
  EXPECT_EQ(lean_tiers[1].block_size, 128);
  EXPECT_EQ(lean_tiers[1].max_regs, 168);
  EXPECT_EQ(lean_tiers[1].min_blocks, 3);

  const auto sss_tiers = bevel_cuda_spec_surface_tiers(lean_sss);
  ASSERT_EQ(sss_tiers.size(), 2u);
  EXPECT_EQ(sss_tiers[0].max_regs, 128);
  EXPECT_EQ(sss_tiers[0].min_blocks, 4);
  EXPECT_EQ(sss_tiers[1].max_regs, 168);
  EXPECT_EQ(sss_tiers[1].min_blocks, 3);

  const auto vol_rt_tiers = bevel_cuda_spec_surface_tiers(lean_vol_rt);
  ASSERT_EQ(vol_rt_tiers.size(), 2u);
  EXPECT_EQ(vol_rt_tiers[0].max_regs, 128);
  EXPECT_EQ(vol_rt_tiers[0].min_blocks, 4);
  EXPECT_EQ(vol_rt_tiers[1].max_regs, 168);
  EXPECT_EQ(vol_rt_tiers[1].min_blocks, 3);

  const auto hair_tiers = bevel_cuda_spec_surface_tiers(heavy_hair);
  ASSERT_EQ(hair_tiers.size(), 1u);
  EXPECT_EQ(hair_tiers[0].max_regs, 168);
  EXPECT_EQ(hair_tiers[0].min_blocks, 3);

  const std::string clean_128 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_surface\n"
      "    1024 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
      "ptxas info    : Used 128 registers, 1536 bytes lmem, 400 bytes cmem[0]\n";
  const std::string spill_128 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_surface\n"
      "    1024 bytes stack frame, 32 bytes spill stores, 48 bytes spill loads\n"
      "ptxas info    : Used 128 registers, 1024 bytes lmem, 400 bytes cmem[0]\n";
  const std::string excess_lmem_128 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_surface\n"
      "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
      "ptxas info    : Used 128 registers, 2560 bytes lmem, 400 bytes cmem[0]\n";
  const std::string fallback_168 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_surface\n"
      "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
      "ptxas info    : Used 160 registers, 2560 bytes lmem, 400 bytes cmem[0]\n";

  /* 2. Clean 0-spill (128, 128) accepts tier 0 in 1 compile (including SUBSURFACE). */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_surface_ladder(
        lean_sss,
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = {'1', '2', '8'};
          out_l = clean_128;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{128}));
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
    EXPECT_EQ(cubin, (std::vector<char>{'1', '2', '8'}));
  }

  /* 3. Spilled (128, 128) falls back cleanly to (128, 168) in 2 compiles. */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_surface_ladder(
        lean,
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          if (tier.max_regs == 128) {
            out_c = {'1', '2', '8'};
            out_l = spill_128;
            return true;
          }
          out_c = {'1', '6', '8'};
          out_l = fallback_168;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{128, 168}));
    EXPECT_EQ(selected.max_regs, 168);
    EXPECT_EQ(selected.min_blocks, 3);
    EXPECT_EQ(cubin, (std::vector<char>{'1', '6', '8'}));
  }

  /* 4. Excess-lmem (128, 128) falls back cleanly to (128, 168) in 2 compiles. */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_surface_ladder(
        lean,
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          if (tier.max_regs == 128) {
            out_c = {'1', '2', '8'};
            out_l = excess_lmem_128;
            return true;
          }
          out_c = {'1', '6', '8'};
          out_l = fallback_168;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{128, 168}));
    EXPECT_EQ(selected.max_regs, 168);
    EXPECT_EQ(selected.min_blocks, 3);
    EXPECT_EQ(cubin, (std::vector<char>{'1', '6', '8'}));
  }

  /* 5. Heavy profile compiles directly at (128, 168) in 1 compile. */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_surface_ladder(
        heavy_hair,
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = {'1', '6', '8'};
          out_l = fallback_168;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{168}));
    EXPECT_EQ(selected.max_regs, 168);
    EXPECT_EQ(selected.min_blocks, 3);
  }
}

TEST(BevelCudaSpec, Phase12ShadowSlotVolumeMeetsMaxVolumeClosure)
{
  BevelCudaSpecKey key = make_sample_key();
  key.slot_max_closures[BEVEL_CUDA_SPEC_SLOT_SHADOW] = 4;
  key.slot_max_closures[BEVEL_CUDA_SPEC_SLOT_SURFACE] = 6;
  key.slot_max_closures[BEVEL_CUDA_SPEC_SLOT_LIGHT_BG] = 4;
  key.slot_max_closures[BEVEL_CUDA_SPEC_SLOT_VOLUME] = 4;

  /* Without KERNEL_FEATURE_VOLUME, SLOT_SHADOW keeps tight bucket 4. */
  key.kernel_features &= ~KERNEL_FEATURE_VOLUME;
  EXPECT_EQ(bevel_cuda_spec_effective_slot_max_closures(key, BEVEL_CUDA_SPEC_SLOT_SHADOW), 4);
  EXPECT_EQ(bevel_cuda_spec_effective_slot_max_closures(key, BEVEL_CUDA_SPEC_SLOT_SURFACE), 6);
  EXPECT_EQ(bevel_cuda_spec_effective_slot_max_closures(key, BEVEL_CUDA_SPEC_SLOT_LIGHT_BG), 4);

  /* With KERNEL_FEATURE_VOLUME (e.g. splash), SLOT_SHADOW compiles `volume_shadow` from
   * `shade_volume.h` and must clamp up to at least MAX_VOLUME_CLOSURE (8). */
  BevelCudaSpecKey vol_key = key;
  vol_key.kernel_features |= KERNEL_FEATURE_VOLUME;
  EXPECT_GE(bevel_cuda_spec_effective_slot_max_closures(vol_key, BEVEL_CUDA_SPEC_SLOT_SHADOW),
            MAX_VOLUME_CLOSURE);
  EXPECT_EQ(bevel_cuda_spec_effective_slot_max_closures(vol_key, BEVEL_CUDA_SPEC_SLOT_SHADOW),
            MAX_VOLUME_CLOSURE);
  /* Larger explicit shadow counts are preserved up to 64. */
  vol_key.slot_max_closures[BEVEL_CUDA_SPEC_SLOT_SHADOW] = 16;
  EXPECT_EQ(bevel_cuda_spec_effective_slot_max_closures(vol_key, BEVEL_CUDA_SPEC_SLOT_SHADOW), 16);
  /* Other slots keep their own buckets. */
  EXPECT_EQ(bevel_cuda_spec_effective_slot_max_closures(vol_key, BEVEL_CUDA_SPEC_SLOT_SURFACE), 6);
  EXPECT_EQ(bevel_cuda_spec_effective_slot_max_closures(vol_key, BEVEL_CUDA_SPEC_SLOT_LIGHT_BG), 4);
  EXPECT_EQ(bevel_cuda_spec_effective_slot_max_closures(vol_key, BEVEL_CUDA_SPEC_SLOT_VOLUME), 4);
}

TEST(BevelCudaSpec, Phase12SlimClosureDpduAndSpectralPredicates)
{
  auto cbit = [](const ClosureType c) -> uint64_t { return 1ULL << uint64_t(c); };
  auto node_bits = [](const ShaderNodeType n, uint64_t &lo, uint64_t &hi) {
    const int idx = int(n);
    if (idx < 64) {
      lo |= (1ULL << uint64_t(idx));
    }
    else {
      hi |= (1ULL << uint64_t(idx - 64));
    }
  };

  /* 1. Slim 64-byte ShaderClosure eligibility. */
  const uint64_t lean_features = KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_LIGHT_TREE;
  const uint64_t pbr_closures = bevel_cuda_spec_expand_closure_mask(
      cbit(CLOSURE_BSDF_PRINCIPLED_ID), BEVEL_PRINCIPLED_LOBE_METALLIC | BEVEL_PRINCIPLED_LOBE_COAT);
  EXPECT_TRUE(bevel_cuda_spec_can_use_slim_closure(
      lean_features, BEVEL_PRINCIPLED_LOBE_METALLIC | BEVEL_PRINCIPLED_LOBE_COAT, pbr_closures));
  EXPECT_TRUE(bevel_cuda_spec_can_use_slim_closure(
      lean_features,
      0U,
      bevel_cuda_spec_expand_closure_mask(cbit(CLOSURE_BSDF_MICROFACET_GGX_ID), 0U),
      /*has_aniso_standalone=*/false));
  EXPECT_FALSE(bevel_cuda_spec_can_use_slim_closure(
      lean_features,
      0U,
      bevel_cuda_spec_expand_closure_mask(cbit(CLOSURE_BSDF_MICROFACET_GGX_ID), 0U),
      /*has_aniso_standalone=*/true));
  EXPECT_FALSE(bevel_cuda_spec_can_use_slim_closure(
      lean_features | KERNEL_FEATURE_SUBSURFACE, 0U, pbr_closures));
  EXPECT_FALSE(bevel_cuda_spec_can_use_slim_closure(
      lean_features | KERNEL_FEATURE_HAIR, 0U, pbr_closures));
  EXPECT_FALSE(bevel_cuda_spec_can_use_slim_closure(
      lean_features | KERNEL_FEATURE_NODE_PRINCIPLED_HAIR, 0U, pbr_closures));
  EXPECT_FALSE(bevel_cuda_spec_can_use_slim_closure(
      lean_features, BEVEL_PRINCIPLED_LOBE_ANISOTROPIC, pbr_closures));
  EXPECT_FALSE(bevel_cuda_spec_can_use_slim_closure(
      lean_features, BEVEL_PRINCIPLED_LOBE_SHEEN, pbr_closures));
  EXPECT_FALSE(bevel_cuda_spec_can_use_slim_closure(
      lean_features, 0U, pbr_closures | cbit(CLOSURE_BSDF_SHEEN_ID)));
  EXPECT_FALSE(bevel_cuda_spec_can_use_slim_closure(
      lean_features, 0U, pbr_closures | cbit(CLOSURE_BSDF_ASHIKHMIN_SHIRLEY_ID)));
  EXPECT_FALSE(bevel_cuda_spec_can_use_slim_closure(lean_features, 0U, ~0ULL));
  EXPECT_FALSE(bevel_cuda_spec_can_use_slim_closure(lean_features, 0U, 0ULL));

  /* 2. `__DPDU__` requirement predicate. */
  uint64_t clean_lo = 0ULL;
  uint64_t clean_hi = 0ULL;
  node_bits(NODE_END, clean_lo, clean_hi);
  node_bits(NODE_SHADER_JUMP, clean_lo, clean_hi);
  node_bits(NODE_CLOSURE_BSDF, clean_lo, clean_hi);
  node_bits(NODE_TEX_IMAGE, clean_lo, clean_hi);
  node_bits(NODE_TEX_COORD, clean_lo, clean_hi);
  EXPECT_FALSE(bevel_cuda_spec_needs_dpdu(lean_features, clean_lo, clean_hi));

  EXPECT_TRUE(bevel_cuda_spec_needs_dpdu(lean_features | KERNEL_FEATURE_NODE_BUMP, clean_lo, clean_hi));
  EXPECT_TRUE(
      bevel_cuda_spec_needs_dpdu(lean_features | KERNEL_FEATURE_NODE_BUMP_STATE, clean_lo, clean_hi));
  EXPECT_TRUE(bevel_cuda_spec_needs_dpdu(lean_features | KERNEL_FEATURE_HAIR, clean_lo, clean_hi));
  EXPECT_TRUE(bevel_cuda_spec_needs_dpdu(
      lean_features | KERNEL_FEATURE_NODE_PRINCIPLED_HAIR, clean_lo, clean_hi));
  EXPECT_TRUE(bevel_cuda_spec_needs_dpdu(lean_features | KERNEL_FEATURE_BAKING, clean_lo, clean_hi));

  const ShaderNodeType dpdu_nodes[] = {
      NODE_GEOMETRY,
      NODE_TANGENT,
      NODE_SET_BUMP,
      NODE_ENTER_BUMP_EVAL,
      NODE_SET_DISPLACEMENT,
      NODE_DISPLACEMENT,
      NODE_VECTOR_DISPLACEMENT,
      NODE_TEX_IMAGE_DERIVATIVE,
      NODE_TEX_COORD_DERIVATIVE,
      NODE_TANGENT_DERIVATIVE,
  };
  for (const ShaderNodeType n : dpdu_nodes) {
    uint64_t lo = clean_lo;
    uint64_t hi = clean_hi;
    node_bits(n, lo, hi);
    EXPECT_TRUE(bevel_cuda_spec_needs_dpdu(lean_features, lo, hi)) << "node=" << int(n);
  }

  /* 3. `__SPECTRAL__` requirement predicate. */
  EXPECT_FALSE(bevel_cuda_spec_needs_spectral(0U, clean_lo, clean_hi, false));
  EXPECT_TRUE(bevel_cuda_spec_needs_spectral(
      BEVEL_PRINCIPLED_LOBE_DISPERSION, clean_lo, clean_hi, false));
  EXPECT_TRUE(bevel_cuda_spec_needs_spectral(0U, clean_lo, clean_hi, true));
  {
    uint64_t lo = clean_lo;
    uint64_t hi = clean_hi;
    node_bits(NODE_WAVELENGTH, lo, hi);
    EXPECT_TRUE(bevel_cuda_spec_needs_spectral(0U, lo, hi, false));
  }
}

#ifdef _WIN32
TEST(BevelCudaSpec, Phase12Win32AppDirNvrtcDiscovery)
{
  ScopedTempDir tmp("nvrtc_appdir");
  std::error_code ec;
  const std::filesystem::path shared_dir = tmp.fs_path() / "blender.shared";
  std::filesystem::create_directories(shared_dir, ec);

  const std::filesystem::path root_dll = tmp.fs_path() / "nvrtc64_128_0.dll";
  const std::filesystem::path shared_dll = shared_dir / "nvrtc64_130_0.dll";
  const std::filesystem::path shared_builtins = shared_dir / "nvrtc-builtins64_132.dll";
  ASSERT_TRUE(write_raw_file(root_dll, {'D', 'U', 'M', 'M', 'Y'}));
  ASSERT_TRUE(write_raw_file(shared_dll, {'D', 'U', 'M', 'M', 'Y'}));
  ASSERT_TRUE(write_raw_file(shared_builtins, {'D', 'U', 'M', 'M', 'Y'}));

  /* Driver 13.4 accepts both: <exe_dir> (rank 2) precedes <exe_dir>\blender.shared (rank 1),
   * and sibling nvrtc-builtins64_132.dll resolves nvrtc64_130_0.dll to exact version 13.2. */
  {
    const auto cands = bevel_nvrtc_collect_win32_candidates_for_test(tmp.utf8(), 13040, false);
    ASSERT_EQ(cands.size(), 2u);
    EXPECT_EQ(cands[0].source_rank, 2);
    EXPECT_EQ(cands[0].major, 12);
    EXPECT_EQ(cands[0].minor, 8);
    EXPECT_EQ(cands[1].source_rank, 1);
    EXPECT_EQ(cands[1].major, 13);
    EXPECT_EQ(cands[1].minor, 2);
  }

  /* Driver 13.0 accepts both 12.8 (exact/older, rank 2) and 13.2 (same-major CUDA 13 MVC,
   * rank 1), preserving bundled <exe_dir> priority first. */
  {
    const auto cands = bevel_nvrtc_collect_win32_candidates_for_test(tmp.utf8(), 13000, false);
    ASSERT_EQ(cands.size(), 2u);
    EXPECT_EQ(cands[0].source_rank, 2);
    EXPECT_EQ(cands[0].major, 12);
    EXPECT_EQ(cands[0].minor, 8);
    EXPECT_EQ(cands[1].source_rank, 1);
    EXPECT_EQ(cands[1].major, 13);
    EXPECT_EQ(cands[1].minor, 2);
  }

  /* Driver 12.0 accepts 12.8 via same-major CUDA 12 MVC while rejecting cross-major 13.2. */
  {
    const auto cands = bevel_nvrtc_collect_win32_candidates_for_test(tmp.utf8(), 12000, false);
    ASSERT_EQ(cands.size(), 1u);
    EXPECT_EQ(cands[0].source_rank, 2);
    EXPECT_EQ(cands[0].major, 12);
    EXPECT_EQ(cands[0].minor, 8);
  }

  /* Driver 11.8 rejects both cross-major 12.8 and 13.2. */
  {
    const auto cands = bevel_nvrtc_collect_win32_candidates_for_test(tmp.utf8(), 11080, false);
    EXPECT_TRUE(cands.empty());
  }

  /* Bundled discovery probe never loads any NVRTC DLL. */
  EXPECT_FALSE(bevel_nvrtc_is_loaded());
}
#endif
/* BEVEL: Phase 12 BV-SPEC-LMEM-SLIM end */

/* BEVEL: Phase 13 begin */
TEST(BevelCudaSpec, Phase13NvrtcSameMajorMvcCompatibility)
{
  /* Exact and older versions are always compatible. */
  EXPECT_TRUE(bevel_nvrtc_version_compatible_with_driver(13, 2, 13020));
  EXPECT_TRUE(bevel_nvrtc_version_compatible_with_driver(12, 8, 13020));
  EXPECT_TRUE(bevel_nvrtc_version_compatible_with_driver(10, 1, 10010));

  /* Same-major CUDA 11+ MVC accepts newer minor NVRTC on same-major driver. */
  EXPECT_TRUE(bevel_nvrtc_version_compatible_with_driver(13, 4, 13020));
  EXPECT_TRUE(bevel_nvrtc_version_compatible_with_driver(12, 6, 12020));
  EXPECT_TRUE(bevel_nvrtc_version_compatible_with_driver(11, 8, 11000));

  /* Cross-major newer NVRTC is strictly rejected. */
  EXPECT_FALSE(bevel_nvrtc_version_compatible_with_driver(13, 4, 12080));
  EXPECT_FALSE(bevel_nvrtc_version_compatible_with_driver(12, 0, 11080));

  /* Pre-MVC CUDA < 11 does not allow newer minor versions. */
  EXPECT_FALSE(bevel_nvrtc_version_compatible_with_driver(10, 2, 10010));

  /* Invalid arguments always return false. */
  EXPECT_FALSE(bevel_nvrtc_version_compatible_with_driver(0, 0, 13020));
  EXPECT_FALSE(bevel_nvrtc_version_compatible_with_driver(-1, 2, 13020));
  EXPECT_FALSE(bevel_nvrtc_version_compatible_with_driver(13, -1, 13020));
  EXPECT_FALSE(bevel_nvrtc_version_compatible_with_driver(13, 2, 0));
  EXPECT_FALSE(bevel_nvrtc_version_compatible_with_driver(13, 2, -13020));

#ifdef _WIN32
  /* Within the same source_rank, exact/older candidates sort before newer same-major MVC. */
  ScopedTempDir tmp("nvrtc_mvc_sort");
  const std::filesystem::path older_dll = tmp.fs_path() / "nvrtc64_128_0.dll";
  const std::filesystem::path mvc_dll = tmp.fs_path() / "nvrtc64_130_0.dll";
  const std::filesystem::path mvc_builtins = tmp.fs_path() / "nvrtc-builtins64_134.dll";
  ASSERT_TRUE(write_raw_file(older_dll, {'D', 'U', 'M', 'M', 'Y'}));
  ASSERT_TRUE(write_raw_file(mvc_dll, {'D', 'U', 'M', 'M', 'Y'}));
  ASSERT_TRUE(write_raw_file(mvc_builtins, {'D', 'U', 'M', 'M', 'Y'}));

  /* Driver 13.2: both 12.8 (exact/older) and 13.4 (MVC) are accepted; 12.8 precedes 13.4. */
  {
    const auto cands = bevel_nvrtc_collect_win32_candidates_for_test(tmp.utf8(), 13020, false);
    ASSERT_EQ(cands.size(), 2u);
    EXPECT_EQ(cands[0].major, 12);
    EXPECT_EQ(cands[0].minor, 8);
    EXPECT_EQ(cands[1].major, 13);
    EXPECT_EQ(cands[1].minor, 4);
  }

  /* Driver 13.4: both are exact/older; higher version 13.4 precedes 12.8. */
  {
    const auto cands = bevel_nvrtc_collect_win32_candidates_for_test(tmp.utf8(), 13040, false);
    ASSERT_EQ(cands.size(), 2u);
    EXPECT_EQ(cands[0].major, 13);
    EXPECT_EQ(cands[0].minor, 4);
    EXPECT_EQ(cands[1].major, 12);
    EXPECT_EQ(cands[1].minor, 8);
  }
#endif
}

TEST(BevelCudaSpec, Phase13ShadowSlotLadder)
{
  /* 1. Verify 2-tier SLOT_SHADOW ladder table: (128, 96, 5) -> (128, 128, 4). */
  const auto tiers = bevel_cuda_spec_shadow_tiers();
  ASSERT_EQ(tiers.size(), 2u);
  EXPECT_EQ(tiers[0].block_size, 128);
  EXPECT_EQ(tiers[0].max_regs, 96);
  EXPECT_EQ(tiers[0].min_blocks, 5);
  EXPECT_EQ(tiers[1].block_size, 128);
  EXPECT_EQ(tiers[1].max_regs, 128);
  EXPECT_EQ(tiers[1].min_blocks, 4);

  const std::string clean_96 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_shadow\n"
      "    2304 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
      "ptxas info    : used 92 registers, 400 bytes cmem[0]\n";
  const std::string spill_stores_96 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_shadow\n"
      "    512 bytes stack frame, 16 bytes spill stores, 0 bytes spill loads\n"
      "ptxas info    : Used 96 registers, 400 bytes cmem[0]\n";
  const std::string spill_loads_96 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_shadow\n"
      "    512 bytes stack frame, 0 bytes spill stores, 24 bytes spill loads\n"
      "ptxas info    : Used 96 registers, 400 bytes cmem[0]\n";
  const std::string fallback_128 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_shadow\n"
      "    512 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
      "ptxas info    : Used 112 registers, 400 bytes cmem[0]\n";

  /* Verify parser handles lowercase "used N registers" and has_spills() ignores lmem threshold. */
  {
    const BevelPtxasSpillInfo info = bevel_cuda_spec_parse_ptxas_spills(clean_96);
    EXPECT_TRUE(info.parsed);
    EXPECT_EQ(info.registers, 92u);
    EXPECT_FALSE(info.has_spills());
    EXPECT_TRUE(info.has_spills_or_excess_lmem());
  }

  /* 2. Clean 0-spill (128, 96, 5) accepts tier 0 in 1 compile. */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_shadow_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = {'9', '6'};
          out_l = clean_96;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96}));
    EXPECT_EQ(selected.block_size, 128);
    EXPECT_EQ(selected.max_regs, 96);
    EXPECT_EQ(selected.min_blocks, 5);
    EXPECT_EQ(cubin, (std::vector<char>{'9', '6'}));
  }

  /* 3. Spilled (128, 96, 5) (spill stores) falls back cleanly to (128, 128, 4) in 2 compiles. */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_shadow_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          if (tier.max_regs == 96) {
            out_c = {'9', '6'};
            out_l = spill_stores_96;
            return true;
          }
          out_c = {'1', '2', '8'};
          out_l = fallback_128;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96, 128}));
    EXPECT_EQ(selected.block_size, 128);
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
    EXPECT_EQ(cubin, (std::vector<char>{'1', '2', '8'}));
  }

  /* 4. Spilled (128, 96, 5) (spill loads) falls back cleanly to (128, 128, 4). */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_shadow_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          if (tier.max_regs == 96) {
            out_c = {'9', '6'};
            out_l = spill_loads_96;
            return true;
          }
          out_c = {'1', '2', '8'};
          out_l = fallback_128;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96, 128}));
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
  }

  /* 5. Empty / unparsed ptxas log fails safe and falls back to (128, 128, 4). */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_shadow_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = (tier.max_regs == 96) ? std::vector<char>{'9', '6'} :
                                          std::vector<char>{'1', '2', '8'};
          out_l = (tier.max_regs == 96) ? "" : fallback_128;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96, 128}));
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
    EXPECT_EQ(cubin, (std::vector<char>{'1', '2', '8'}));
  }

  /* 6. Tier 0 compile failure falls back cleanly to (128, 128, 4). */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_shadow_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          if (tier.max_regs == 96) {
            out_l = "tier 0 error";
            return false;
          }
          out_c = {'1', '2', '8'};
          out_l = fallback_128;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96, 128}));
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
  }

  /* 7. Failure on both tiers returns false and propagates fallback log. */
  {
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    EXPECT_FALSE(bevel_cuda_spec_compile_shadow_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> & /*out_c*/,
            std::string &out_l) -> bool {
          out_l = (tier.max_regs == 96) ? "tier 0 error" : "fallback error";
          return false;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(log, "fallback error");
  }
}
/* BEVEL: Phase 13 end */

/* BEVEL: Phase 14 begin */
namespace {

struct SyntheticElfSectionSpec {
  std::string name;
  uint32_t sh_type = 1u; /* SHT_PROGBITS */
  uint32_t sh_info = 0u;
  uint64_t nobits_size = 0ULL;
  std::vector<uint8_t> data;
};

void append_le16(std::vector<uint8_t> &buf, const uint16_t v)
{
  buf.push_back(uint8_t(v & 0xFFu));
  buf.push_back(uint8_t((v >> 8u) & 0xFFu));
}

void append_le32(std::vector<uint8_t> &buf, const uint32_t v)
{
  for (int i = 0; i < 4; ++i) {
    buf.push_back(uint8_t((v >> (8 * i)) & 0xFFu));
  }
}

void write_le16(std::vector<char> &buf, const size_t off, const uint16_t v)
{
  std::memcpy(buf.data() + off, &v, sizeof(v));
}

void write_le32(std::vector<char> &buf, const size_t off, const uint32_t v)
{
  std::memcpy(buf.data() + off, &v, sizeof(v));
}

void write_le64(std::vector<char> &buf, const size_t off, const uint64_t v)
{
  std::memcpy(buf.data() + off, &v, sizeof(v));
}

std::vector<char> build_synthetic_elf64_cubin(const std::vector<SyntheticElfSectionSpec> &sections)
{
  /* Build .shstrtab with leading NUL byte. */
  std::vector<uint8_t> shstrtab;
  shstrtab.push_back(0u);
  std::vector<uint32_t> name_offsets;
  name_offsets.reserve(sections.size() + 1u);
  for (const SyntheticElfSectionSpec &s : sections) {
    name_offsets.push_back(uint32_t(shstrtab.size()));
    shstrtab.insert(shstrtab.end(), s.name.begin(), s.name.end());
    shstrtab.push_back(0u);
  }
  const uint32_t shstr_name_off = uint32_t(shstrtab.size());
  const std::string shstr_name = ".shstrtab";
  shstrtab.insert(shstrtab.end(), shstr_name.begin(), shstr_name.end());
  shstrtab.push_back(0u);

  const uint16_t num_shdrs = uint16_t(1u + sections.size() + 1u); /* NULL + sections + .shstrtab */
  const uint16_t shstrndx = uint16_t(num_shdrs - 1u);

  std::vector<char> out(64u, '\0');
  /* ELF64 little-endian header. */
  out[0] = char(0x7F);
  out[1] = 'E';
  out[2] = 'L';
  out[3] = 'F';
  out[4] = 2; /* ELFCLASS64 */
  out[5] = 1; /* ELFDATA2LSB */
  out[6] = 1; /* EV_CURRENT */

  /* Append section data payloads and record their file offsets. */
  std::vector<uint64_t> data_offsets;
  data_offsets.reserve(sections.size());
  for (const SyntheticElfSectionSpec &s : sections) {
    data_offsets.push_back(uint64_t(out.size()));
    if (s.sh_type != 8u && !s.data.empty()) {
      out.insert(out.end(),
                 reinterpret_cast<const char *>(s.data.data()),
                 reinterpret_cast<const char *>(s.data.data() + s.data.size()));
    }
  }
  const uint64_t shstr_off = uint64_t(out.size());
  out.insert(out.end(),
             reinterpret_cast<const char *>(shstrtab.data()),
             reinterpret_cast<const char *>(shstrtab.data() + shstrtab.size()));

  const uint64_t e_shoff = uint64_t(out.size());
  out.resize(size_t(e_shoff + uint64_t(num_shdrs) * 64ULL), '\0');

  write_le64(out, 40u, e_shoff);
  write_le16(out, 58u, 64u);
  write_le16(out, 60u, num_shdrs);
  write_le16(out, 62u, shstrndx);

  /* Populate section headers starting at index 1 (index 0 stays SHT_NULL). */
  for (size_t i = 0; i < sections.size(); ++i) {
    const SyntheticElfSectionSpec &s = sections[i];
    const size_t sh_off = size_t(e_shoff + uint64_t(i + 1u) * 64ULL);
    write_le32(out, sh_off + 0u, name_offsets[i]);
    write_le32(out, sh_off + 4u, s.sh_type);
    write_le64(out, sh_off + 24u, data_offsets[i]);
    write_le64(out, sh_off + 32u, (s.sh_type == 8u) ? s.nobits_size : uint64_t(s.data.size()));
    write_le32(out, sh_off + 44u, s.sh_info);
  }

  /* Populate .shstrtab section header. */
  const size_t shstr_hdr_off = size_t(e_shoff + uint64_t(shstrndx) * 64ULL);
  write_le32(out, shstr_hdr_off + 0u, shstr_name_off);
  write_le32(out, shstr_hdr_off + 4u, 3u); /* SHT_STRTAB */
  write_le64(out, shstr_hdr_off + 24u, shstr_off);
  write_le64(out, shstr_hdr_off + 32u, uint64_t(shstrtab.size()));
  return out;
}

std::vector<char> make_kernel_cubin(const std::string &kernel_suffix,
                                    const uint32_t regs,
                                    const uint64_t local_bytes,
                                    const uint32_t nvinfo_regcount = 0u,
                                    const uint32_t nvinfo_frame_size = 0u)
{
  std::vector<SyntheticElfSectionSpec> secs;
  SyntheticElfSectionSpec text_sec;
  text_sec.name = ".text.kernel_gpu_integrator_" + kernel_suffix;
  text_sec.sh_type = 1u;
  text_sec.sh_info = (regs & 0xFFu) << 24u;
  text_sec.data = {0x00u, 0x00u, 0x00u, 0x00u};
  secs.push_back(std::move(text_sec));

  if (local_bytes > 0ULL) {
    SyntheticElfSectionSpec local_sec;
    local_sec.name = ".nv.local.kernel_gpu_integrator_" + kernel_suffix;
    local_sec.sh_type = 8u; /* SHT_NOBITS */
    local_sec.nobits_size = local_bytes;
    secs.push_back(std::move(local_sec));
  }

  if (nvinfo_regcount > 0u || nvinfo_frame_size > 0u) {
    SyntheticElfSectionSpec info_sec;
    info_sec.name = ".nv.info.kernel_gpu_integrator_" + kernel_suffix;
    info_sec.sh_type = 0x70000000u; /* SHT_CUDA_INFO */
    if (nvinfo_regcount > 0u) {
      info_sec.data.push_back(4u);    /* EIFMT_SVAL */
      info_sec.data.push_back(0x2Fu); /* EIATTR_REGCOUNT */
      append_le16(info_sec.data, 8u);
      append_le32(info_sec.data, 1u); /* sym_idx */
      append_le32(info_sec.data, nvinfo_regcount);
    }
    if (nvinfo_frame_size > 0u) {
      info_sec.data.push_back(4u);    /* EIFMT_SVAL */
      info_sec.data.push_back(0x11u); /* EIATTR_FRAME_SIZE */
      append_le16(info_sec.data, 8u);
      append_le32(info_sec.data, 1u); /* sym_idx */
      append_le32(info_sec.data, nvinfo_frame_size);
    }
    secs.push_back(std::move(info_sec));
  }

  return build_synthetic_elf64_cubin(secs);
}

}  // namespace

TEST(BevelCudaSpec, Phase14CubinElf64MetadataFallback)
{
  /* 1. Direct ELF64 parser extracts regs from `.text.kernel_gpu_integrator_*` and local bytes from
   * `.nv.local.kernel_gpu_integrator_*` + `.nv.info.*`. */
  {
    const std::vector<char> cubin = make_kernel_cubin("shade_surface", 123u, 768ULL);
    BevelPtxasSpillInfo info;
    ASSERT_TRUE(bevel_cuda_spec_parse_cubin_elf64_stats(cubin, info));
    EXPECT_TRUE(info.parsed);
    EXPECT_EQ(info.registers, 123u);
    EXPECT_EQ(info.lmem_bytes, 768u);
    EXPECT_EQ(info.stack_frame_bytes, 768u);
    EXPECT_EQ(info.spill_stores_bytes, 0u);
    EXPECT_EQ(info.spill_loads_bytes, 0u);
  }

  /* 2. `.nv.info.*` EIATTR_REGCOUNT (0x2f) and EIATTR_FRAME_SIZE (0x11) contribute maxima. */
  {
    const std::vector<char> cubin = make_kernel_cubin("shade_surface", 0u, 256ULL, 118u, 640u);
    BevelPtxasSpillInfo info;
    ASSERT_TRUE(bevel_cuda_spec_parse_cubin_elf64_stats(cubin, info));
    EXPECT_TRUE(info.parsed);
    EXPECT_EQ(info.registers, 118u);
    EXPECT_EQ(info.lmem_bytes, 640u);
    EXPECT_EQ(info.stack_frame_bytes, 640u);
  }

  /* 3. Malformed / truncated / non-kernel ELF64 buffers fail safely without crashes or OOB reads. */
  {
    BevelPtxasSpillInfo info;
    EXPECT_FALSE(bevel_cuda_spec_parse_cubin_elf64_stats({}, info));
    EXPECT_FALSE(bevel_cuda_spec_parse_cubin_elf64_stats({'\x7f', 'E', 'L', 'F'}, info));

    std::vector<char> valid = make_kernel_cubin("shade_surface", 123u, 512ULL);

    /* Corrupt ELF class (32-bit). */
    std::vector<char> bad_class = valid;
    bad_class[4] = 1;
    EXPECT_FALSE(bevel_cuda_spec_parse_cubin_elf64_stats(bad_class, info));

    /* Out-of-bounds section header table offset. */
    std::vector<char> bad_shoff = valid;
    write_le64(bad_shoff, 40u, uint64_t(valid.size()) + 4096ULL);
    EXPECT_FALSE(bevel_cuda_spec_parse_cubin_elf64_stats(bad_shoff, info));

    /* Truncated mid-section-header table. */
    std::vector<char> truncated(valid.begin(), valid.end() - 16);
    EXPECT_FALSE(bevel_cuda_spec_parse_cubin_elf64_stats(truncated, info));

    /* Invalid e_shstrndx >= e_shnum. */
    std::vector<char> bad_strndx = valid;
    write_le16(bad_strndx, 62u, 99u);
    EXPECT_FALSE(bevel_cuda_spec_parse_cubin_elf64_stats(bad_strndx, info));

    /* Valid ELF64 with no `.text.kernel_gpu_integrator_*` section -> rejected. */
    SyntheticElfSectionSpec non_kernel;
    non_kernel.name = ".text.some_other_function";
    non_kernel.sh_info = 96u << 24u;
    non_kernel.data = {0u, 0u, 0u, 0u};
    EXPECT_FALSE(
        bevel_cuda_spec_parse_cubin_elf64_stats(build_synthetic_elf64_cubin({non_kernel}), info));

    /* Kernel section with 0 registers -> rejected. */
    EXPECT_FALSE(bevel_cuda_spec_parse_cubin_elf64_stats(
        make_kernel_cubin("shade_surface", 0u, 0ULL), info));
  }

  /* 4. Surface ladder with empty ptxas log (ComputeCache hit):
   *    - elf_regs = 123 < 128, lmem = 1536 <= 2048 -> ACCEPTS (128, 128, 4) in 1 compile. */
  const uint64_t lean = KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_LIGHT_TREE;
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    const std::vector<char> elf_123 = make_kernel_cubin("shade_surface", 123u, 1536ULL);
    ASSERT_TRUE(bevel_cuda_spec_compile_surface_ladder(
        lean,
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = elf_123;
          out_l.clear();
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{128}));
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
    EXPECT_EQ(cubin, elf_123);
  }

  /* 5. Surface ladder boundary: elf_regs == 128 with low lmem (<= 1024 B) ACCEPTS;
   *    elf_regs == 128 with high lmem (> 1024 B) conservatively falls back to (128, 168, 3). */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    const std::vector<char> elf_128_low = make_kernel_cubin("shade_surface", 128u, 1024ULL);
    ASSERT_TRUE(bevel_cuda_spec_compile_surface_ladder(
        lean,
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = elf_128_low;
          out_l.clear();
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{128}));
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
  }
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    const std::vector<char> elf_128_high = make_kernel_cubin("shade_surface", 128u, 1025ULL);
    const std::vector<char> elf_160_fb = make_kernel_cubin("shade_surface", 160u, 1536ULL);
    ASSERT_TRUE(bevel_cuda_spec_compile_surface_ladder(
        lean,
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = (tier.max_regs == 128) ? elf_128_high : elf_160_fb;
          out_l.clear();
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{128, 168}));
    EXPECT_EQ(selected.max_regs, 168);
    EXPECT_EQ(selected.min_blocks, 3);
    EXPECT_EQ(cubin, elf_160_fb);
  }

  /* 6. Shadow ladder with empty ptxas log:
   *    - elf_regs = 85 < 96 -> ACCEPTS (128, 96, 5).
   *    - elf_regs = 96, lmem = 512 -> ACCEPTS (128, 96, 5).
   *    - elf_regs = 96, lmem = 513 -> falls back to (128, 128, 4). */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_shadow_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = make_kernel_cubin("shade_shadow", 85u, 1024ULL);
          out_l.clear();
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96}));
    EXPECT_EQ(selected.max_regs, 96);
    EXPECT_EQ(selected.min_blocks, 5);
  }
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_shadow_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = make_kernel_cubin("shade_shadow", 96u, 512ULL);
          out_l.clear();
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96}));
    EXPECT_EQ(selected.max_regs, 96);
    EXPECT_EQ(selected.min_blocks, 5);
  }
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_shadow_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = (tier.max_regs == 96) ? make_kernel_cubin("shade_shadow", 96u, 513ULL) :
                                          make_kernel_cubin("shade_shadow", 112u, 513ULL);
          out_l.clear();
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96, 128}));
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
  }
}

TEST(BevelCudaSpec, Phase14VolumeSlotLadder)
{
  /* 1. Verify 2-tier SLOT_VOLUME ladder table: (128, 128, 4) -> (128, 168, 3). */
  const auto tiers = bevel_cuda_spec_volume_tiers();
  ASSERT_EQ(tiers.size(), 2u);
  EXPECT_EQ(tiers[0].block_size, 128);
  EXPECT_EQ(tiers[0].max_regs, 128);
  EXPECT_EQ(tiers[0].min_blocks, 4);
  EXPECT_EQ(tiers[1].block_size, 128);
  EXPECT_EQ(tiers[1].max_regs, 168);
  EXPECT_EQ(tiers[1].min_blocks, 3);

  const std::string clean_128 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_volume\n"
      "    512 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
      "ptxas info    : Used 120 registers, 1024 bytes lmem, 400 bytes cmem[0]\n";
  const std::string spill_128 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_volume\n"
      "    512 bytes stack frame, 32 bytes spill stores, 48 bytes spill loads\n"
      "ptxas info    : Used 128 registers, 1024 bytes lmem, 400 bytes cmem[0]\n";
  const std::string excess_lmem_128 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_volume\n"
      "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
      "ptxas info    : Used 124 registers, 2560 bytes lmem, 400 bytes cmem[0]\n";
  const std::string fallback_168 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_volume\n"
      "    512 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
      "ptxas info    : Used 152 registers, 1024 bytes lmem, 400 bytes cmem[0]\n";

  /* 2. Clean 0-spill (128, 128, 4) accepts tier 0 in 1 compile. */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_volume_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = {'1', '2', '8'};
          out_l = clean_128;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{128}));
    EXPECT_EQ(selected.block_size, 128);
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
    EXPECT_EQ(cubin, (std::vector<char>{'1', '2', '8'}));
  }

  /* 3. Spilled (128, 128, 4) falls back cleanly to (128, 168, 3) in 2 compiles. */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_volume_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          if (tier.max_regs == 128) {
            out_c = {'1', '2', '8'};
            out_l = spill_128;
            return true;
          }
          out_c = {'1', '6', '8'};
          out_l = fallback_168;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{128, 168}));
    EXPECT_EQ(selected.max_regs, 168);
    EXPECT_EQ(selected.min_blocks, 3);
    EXPECT_EQ(cubin, (std::vector<char>{'1', '6', '8'}));
  }

  /* 4. Excess-lmem (128, 128, 4) falls back cleanly to (128, 168, 3) in 2 compiles. */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_volume_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          if (tier.max_regs == 128) {
            out_c = {'1', '2', '8'};
            out_l = excess_lmem_128;
            return true;
          }
          out_c = {'1', '6', '8'};
          out_l = fallback_168;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{128, 168}));
    EXPECT_EQ(selected.max_regs, 168);
    EXPECT_EQ(selected.min_blocks, 3);
    EXPECT_EQ(cubin, (std::vector<char>{'1', '6', '8'}));
  }

  /* 5. Empty ptxas log with valid ELF64 cubin (120 < 128 regs, 512 B lmem) accepts tier 0. */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_volume_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = make_kernel_cubin("shade_volume", 120u, 512ULL);
          out_l.clear();
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{128}));
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
  }

  /* 6. Tier 0 compile failure falls back cleanly to (128, 168, 3). */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_volume_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          if (tier.max_regs == 128) {
            out_l = "tier 0 error";
            return false;
          }
          out_c = {'1', '6', '8'};
          out_l = fallback_168;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{128, 168}));
    EXPECT_EQ(selected.max_regs, 168);
    EXPECT_EQ(selected.min_blocks, 3);
  }

  /* 7. Failure on both tiers returns false and propagates fallback log. */
  {
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    EXPECT_FALSE(bevel_cuda_spec_compile_volume_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> & /*out_c*/,
            std::string &out_l) -> bool {
          out_l = (tier.max_regs == 128) ? "tier 0 error" : "fallback error";
          return false;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(log, "fallback error");
  }
}
/* BEVEL: Phase 14 end */

/* BEVEL: Phase 15 P15-B1 begin */
TEST(BevelCudaSpec, Phase15SpecFlagsDerivationFromKernelData)
{
  auto make_clean_kdata = []() -> KernelData {
    KernelData d;
    std::memset(&d, 0, sizeof(d));
    d.kernel_features = KERNEL_FEATURE_PATH_TRACING | KERNEL_FEATURE_DENOISING;
    /* Adaptive sampling & sample count set bits in pass_flag that data_passes.h ignores. */
    d.film.pass_stride = 16;
    d.film.pass_flag = PASSMASK(ADAPTIVE_AUX_BUFFER) | PASSMASK(SAMPLE_COUNT);
    d.film.cryptomatte_passes = 0;
    d.film.pass_lightgroup = PASS_UNUSED;
    d.film.pass_denoising_backward_motion = PASS_UNUSED;
    d.integrator.sample_clamp_direct = FLT_MAX;
    d.integrator.sample_clamp_indirect = FLT_MAX;
    d.integrator.ao_bounces = 0;
    d.integrator.filter_glossy = FLT_MAX;
    d.integrator.filter_closures = 0;
    return d;
  };

  const uint64_t pbr_closure_mask = (1ULL << uint64_t(CLOSURE_BSDF_DIFFUSE_ID)) |
                                    (1ULL << uint64_t(CLOSURE_BSDF_MICROFACET_GGX_ID));
  const uint32_t all_flags = BEVEL_SPEC_FLAG_NO_DATA_PASSES | BEVEL_SPEC_FLAG_NO_CLAMP |
                             BEVEL_SPEC_FLAG_NO_AO_BOUNCES | BEVEL_SPEC_FLAG_NO_FILTER_GLOSSY |
                             BEVEL_SPEC_FLAG_NO_HOLDOUT;

  /* 1. Clean scene with no holdout objects/closures sets all 5 flags. */
  {
    const KernelData d = make_clean_kdata();
    EXPECT_EQ(bevel_cuda_spec_derive_flags(d, /*has_holdout_objects=*/false, pbr_closure_mask),
              all_flags);
    /* Conservative defaults (`has_holdout_objects=true`, `closure_mask=~0ULL`) omit NO_HOLDOUT. */
    EXPECT_EQ(bevel_cuda_spec_derive_flags(d), all_flags & ~BEVEL_SPEC_FLAG_NO_HOLDOUT);
  }

  /* 2. Any data pass, cryptomatte, lightgroup, backward motion, or AOV clears NO_DATA_PASSES. */
  const int data_pass_bits[] = {
      PASSMASK(DEPTH),
      PASSMASK(POSITION),
      PASSMASK(NORMAL),
      PASSMASK(ROUGHNESS),
      PASSMASK(UV),
      PASSMASK(OBJECT_ID),
      PASSMASK(MATERIAL_ID),
      PASSMASK(MOTION),
      PASSMASK(DIFFUSE_COLOR),
      PASSMASK(GLOSSY_COLOR),
      PASSMASK(TRANSMISSION_COLOR),
      PASSMASK(MIST),
      PASSMASK(AOV_COLOR),
      PASSMASK(AOV_VALUE),
  };
  for (const int bit : data_pass_bits) {
    KernelData d = make_clean_kdata();
    d.film.pass_flag |= bit;
    EXPECT_EQ(bevel_cuda_spec_derive_flags(d, false, pbr_closure_mask) &
                  BEVEL_SPEC_FLAG_NO_DATA_PASSES,
              0u);
  }
  {
    KernelData d = make_clean_kdata();
    d.film.cryptomatte_passes = CRYPT_OBJECT;
    EXPECT_EQ(bevel_cuda_spec_derive_flags(d, false, pbr_closure_mask) &
                  BEVEL_SPEC_FLAG_NO_DATA_PASSES,
              0u);
  }
  {
    KernelData d = make_clean_kdata();
    d.film.pass_lightgroup = 8;
    EXPECT_EQ(bevel_cuda_spec_derive_flags(d, false, pbr_closure_mask) &
                  BEVEL_SPEC_FLAG_NO_DATA_PASSES,
              0u);
  }
  {
    KernelData d = make_clean_kdata();
    d.film.pass_denoising_backward_motion = 12;
    EXPECT_EQ(bevel_cuda_spec_derive_flags(d, false, pbr_closure_mask) &
                  BEVEL_SPEC_FLAG_NO_DATA_PASSES,
              0u);
  }
  {
    KernelData d = make_clean_kdata();
    d.kernel_features |= KERNEL_FEATURE_NODE_AOV;
    EXPECT_EQ(bevel_cuda_spec_derive_flags(d, false, pbr_closure_mask) &
                  BEVEL_SPEC_FLAG_NO_DATA_PASSES,
              0u);
  }

  /* 3. Direct or indirect sample clamping clears NO_CLAMP. */
  {
    KernelData d = make_clean_kdata();
    d.integrator.sample_clamp_direct = 30.0f;
    EXPECT_EQ(bevel_cuda_spec_derive_flags(d, false, pbr_closure_mask) & BEVEL_SPEC_FLAG_NO_CLAMP,
              0u);
  }
  {
    KernelData d = make_clean_kdata();
    d.integrator.sample_clamp_indirect = 30.0f;
    EXPECT_EQ(bevel_cuda_spec_derive_flags(d, false, pbr_closure_mask) & BEVEL_SPEC_FLAG_NO_CLAMP,
              0u);
  }

  /* 4. AO bounces > 0 clears NO_AO_BOUNCES. */
  {
    KernelData d = make_clean_kdata();
    d.integrator.ao_bounces = 2;
    EXPECT_EQ(
        bevel_cuda_spec_derive_flags(d, false, pbr_closure_mask) & BEVEL_SPEC_FLAG_NO_AO_BOUNCES,
        0u);
  }

  /* 5. Finite filter_glossy clears NO_FILTER_GLOSSY. */
  {
    KernelData d = make_clean_kdata();
    d.integrator.filter_glossy = 1.0f;
    EXPECT_EQ(bevel_cuda_spec_derive_flags(d, false, pbr_closure_mask) &
                  BEVEL_SPEC_FLAG_NO_FILTER_GLOSSY,
              0u);
  }

  /* 6. Holdout object, holdout closure, FILTER_CLOSURE_TRANSPARENT, or baking clears NO_HOLDOUT. */
  {
    const KernelData d = make_clean_kdata();
    EXPECT_EQ(
        bevel_cuda_spec_derive_flags(d, /*has_holdout_objects=*/true, pbr_closure_mask) &
            BEVEL_SPEC_FLAG_NO_HOLDOUT,
        0u);
    EXPECT_EQ(bevel_cuda_spec_derive_flags(
                  d, false, pbr_closure_mask | (1ULL << uint64_t(CLOSURE_HOLDOUT_ID))) &
                  BEVEL_SPEC_FLAG_NO_HOLDOUT,
              0u);
    EXPECT_EQ(bevel_cuda_spec_derive_flags(d, false, 0ULL) & BEVEL_SPEC_FLAG_NO_HOLDOUT, 0u);
  }
  {
    KernelData d = make_clean_kdata();
    d.integrator.filter_closures = FILTER_CLOSURE_TRANSPARENT;
    EXPECT_EQ(
        bevel_cuda_spec_derive_flags(d, false, pbr_closure_mask) & BEVEL_SPEC_FLAG_NO_HOLDOUT, 0u);
  }
  {
    KernelData d = make_clean_kdata();
    d.kernel_features |= KERNEL_FEATURE_BAKING;
    EXPECT_EQ(
        bevel_cuda_spec_derive_flags(d, false, pbr_closure_mask) & BEVEL_SPEC_FLAG_NO_HOLDOUT, 0u);
  }
}

TEST(BevelCudaSpec, Phase15NvrtcMacroEmissionAndCacheKeySensitivity)
{
  auto has_opt = [](const std::vector<std::string> &opts, const std::string &needle) -> bool {
    return std::find(opts.begin(), opts.end(), needle) != opts.end();
  };

  /* 1. Verify NVRTC macro emission for LIGHT_PASSES, NODE_PORTAL, spec_flags, and LIGHT_BG tiers. */
  BevelNvrtcCompileRequest req;
  req.sm_arch = 89;
  req.bevel_variant = true;
  req.kernel_features = KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_LIGHT_TREE;
  req.spec_flags = BEVEL_SPEC_FLAG_NO_DATA_PASSES | BEVEL_SPEC_FLAG_NO_CLAMP |
                   BEVEL_SPEC_FLAG_NO_AO_BOUNCES | BEVEL_SPEC_FLAG_NO_FILTER_GLOSSY |
                   BEVEL_SPEC_FLAG_NO_HOLDOUT;
  req.slot = int(BEVEL_CUDA_SPEC_SLOT_LIGHT_BG);
  req.block_size = 128;
  req.max_regs = 96;
  req.min_blocks = 5;
  req.source_dir = "C:/cycles/src";

  const std::vector<std::string> pruned_opts = bevel_nvrtc_build_compile_options(req);
  EXPECT_TRUE(has_opt(pruned_opts, "-DBEVEL_SPEC_NO_LIGHT_PASSES"));
  EXPECT_TRUE(has_opt(pruned_opts, "-DBEVEL_SPEC_NO_PORTAL"));
  EXPECT_TRUE(has_opt(pruned_opts, "-DBEVEL_SPEC_NO_DATA_PASSES"));
  EXPECT_TRUE(has_opt(pruned_opts, "-DBEVEL_SPEC_NO_CLAMP"));
  EXPECT_TRUE(has_opt(pruned_opts, "-DBEVEL_SPEC_NO_AO_BOUNCES"));
  EXPECT_TRUE(has_opt(pruned_opts, "-DBEVEL_SPEC_NO_FILTER_GLOSSY"));
  EXPECT_TRUE(has_opt(pruned_opts, "-DBEVEL_SPEC_NO_HOLDOUT"));
  EXPECT_TRUE(has_opt(pruned_opts, "-DBEVEL_SPEC_LIGHT_BG_BLOCK_SIZE=128"));
  EXPECT_TRUE(has_opt(pruned_opts, "-DBEVEL_SPEC_LIGHT_BG_MAX_REGS=96"));
  EXPECT_TRUE(has_opt(pruned_opts, "-DBEVEL_SPEC_LIGHT_BG_MIN_BLOCKS=5"));

  /* Verify unified block_size/max_regs/min_blocks emit slot-specific macros across all slots. */
  {
    BevelNvrtcCompileRequest surf_req = req;
    surf_req.slot = int(BEVEL_CUDA_SPEC_SLOT_SURFACE);
    surf_req.max_regs = 128;
    surf_req.min_blocks = 4;
    const auto surf_opts = bevel_nvrtc_build_compile_options(surf_req);
    EXPECT_TRUE(has_opt(surf_opts, "-DBEVEL_SPEC_SURFACE_MAX_REGS=128"));
    EXPECT_TRUE(has_opt(surf_opts, "-DBEVEL_SPEC_SURFACE_MIN_BLOCKS=4"));
  }
  {
    BevelNvrtcCompileRequest sh_req = req;
    sh_req.slot = int(BEVEL_CUDA_SPEC_SLOT_SHADOW);
    const auto sh_opts = bevel_nvrtc_build_compile_options(sh_req);
    EXPECT_TRUE(has_opt(sh_opts, "-DBEVEL_SPEC_SHADOW_BLOCK_SIZE=128"));
    EXPECT_TRUE(has_opt(sh_opts, "-DBEVEL_SPEC_SHADOW_MAX_REGS=96"));
    EXPECT_TRUE(has_opt(sh_opts, "-DBEVEL_SPEC_SHADOW_MIN_BLOCKS=5"));
  }
  {
    BevelNvrtcCompileRequest vol_req = req;
    vol_req.slot = int(BEVEL_CUDA_SPEC_SLOT_VOLUME);
    vol_req.max_regs = 128;
    vol_req.min_blocks = 4;
    const auto vol_opts = bevel_nvrtc_build_compile_options(vol_req);
    EXPECT_TRUE(has_opt(vol_opts, "-DBEVEL_SPEC_VOLUME_BLOCK_SIZE=128"));
    EXPECT_TRUE(has_opt(vol_opts, "-DBEVEL_SPEC_VOLUME_MAX_REGS=128"));
    EXPECT_TRUE(has_opt(vol_opts, "-DBEVEL_SPEC_VOLUME_MIN_BLOCKS=4"));
  }

  /* Enabling LIGHT_PASSES and NODE_PORTAL and clearing spec_flags omits all 7 pruning macros. */
  BevelNvrtcCompileRequest full_req = req;
  full_req.kernel_features |= KERNEL_FEATURE_LIGHT_PASSES | KERNEL_FEATURE_NODE_PORTAL;
  full_req.spec_flags = 0u;
  const std::vector<std::string> full_opts = bevel_nvrtc_build_compile_options(full_req);
  EXPECT_FALSE(has_opt(full_opts, "-DBEVEL_SPEC_NO_LIGHT_PASSES"));
  EXPECT_FALSE(has_opt(full_opts, "-DBEVEL_SPEC_NO_PORTAL"));
  EXPECT_FALSE(has_opt(full_opts, "-DBEVEL_SPEC_NO_DATA_PASSES"));
  EXPECT_FALSE(has_opt(full_opts, "-DBEVEL_SPEC_NO_CLAMP"));
  EXPECT_FALSE(has_opt(full_opts, "-DBEVEL_SPEC_NO_AO_BOUNCES"));
  EXPECT_FALSE(has_opt(full_opts, "-DBEVEL_SPEC_NO_FILTER_GLOSSY"));
  EXPECT_FALSE(has_opt(full_opts, "-DBEVEL_SPEC_NO_HOLDOUT"));

  /* Pure option builder must never load NVRTC DLL. */
  EXPECT_FALSE(bevel_nvrtc_is_loaded());

  /* 2. Cache-key hash sensitivity: toggling every spec_flag and new feature bit changes hex. */
  const BevelCudaSpecKey base = make_sample_key();
  const std::string base_hex = bevel_cuda_spec_key_hex(base, BEVEL_CUDA_SPEC_SLOT_SURFACE);
  const uint32_t flag_bits[] = {
      BEVEL_SPEC_FLAG_NO_DATA_PASSES,
      BEVEL_SPEC_FLAG_NO_CLAMP,
      BEVEL_SPEC_FLAG_NO_AO_BOUNCES,
      BEVEL_SPEC_FLAG_NO_FILTER_GLOSSY,
      BEVEL_SPEC_FLAG_NO_HOLDOUT,
  };
  for (const uint32_t flag : flag_bits) {
    BevelCudaSpecKey k = base;
    k.spec_flags = flag;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), base_hex);
  }
  {
    BevelCudaSpecKey k = base;
    k.kernel_features |= KERNEL_FEATURE_LIGHT_PASSES;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), base_hex);
  }
  {
    BevelCudaSpecKey k = base;
    k.kernel_features |= KERNEL_FEATURE_NODE_PORTAL;
    EXPECT_NE(k, base);
    EXPECT_NE(bevel_cuda_spec_key_hex(k, BEVEL_CUDA_SPEC_SLOT_SURFACE), base_hex);
  }
}

TEST(BevelCudaSpec, Phase15LightBgSlotLadder)
{
  /* 1. Verify 2-tier SLOT_LIGHT_BG ladder table: (128, 96, 5) -> (128, 128, 4). */
  const auto tiers = bevel_cuda_spec_light_bg_tiers();
  ASSERT_EQ(tiers.size(), 2u);
  EXPECT_EQ(tiers[0].block_size, 128);
  EXPECT_EQ(tiers[0].max_regs, 96);
  EXPECT_EQ(tiers[0].min_blocks, 5);
  EXPECT_EQ(tiers[1].block_size, 128);
  EXPECT_EQ(tiers[1].max_regs, 128);
  EXPECT_EQ(tiers[1].min_blocks, 4);

  const std::string clean_96 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_background\n"
      "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
      "ptxas info    : Used 88 registers, 400 bytes cmem[0]\n";
  const std::string lmem_96 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_background\n"
      "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
      "ptxas info    : Used 88 registers, 128 bytes lmem, 400 bytes cmem[0]\n";
  const std::string spill_96 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_light_nee\n"
      "    64 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n"
      "ptxas info    : Used 96 registers, 400 bytes cmem[0]\n";
  const std::string fallback_128 =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade_background\n"
      "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
      "ptxas info    : Used 112 registers, 400 bytes cmem[0]\n";

  /* 2. Clean 0-spill, 0-lmem (128, 96, 5) accepts tier 0 in 1 compile. */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_light_bg_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = {'9', '6'};
          out_l = clean_96;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96}));
    EXPECT_EQ(selected.block_size, 128);
    EXPECT_EQ(selected.max_regs, 96);
    EXPECT_EQ(selected.min_blocks, 5);
    EXPECT_EQ(cubin, (std::vector<char>{'9', '6'}));
  }

  /* 3. Non-zero lmem (even with 0 spills) on (128, 96, 5) rejects tier 0 -> falls back to (128, 128, 4). */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_light_bg_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          if (tier.max_regs == 96) {
            out_c = {'9', '6'};
            out_l = lmem_96;
            return true;
          }
          out_c = {'1', '2', '8'};
          out_l = fallback_128;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96, 128}));
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
    EXPECT_EQ(cubin, (std::vector<char>{'1', '2', '8'}));
  }

  /* 4. Non-zero spill stores/loads on (128, 96, 5) falls back to (128, 128, 4). */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_light_bg_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          if (tier.max_regs == 96) {
            out_c = {'9', '6'};
            out_l = spill_96;
            return true;
          }
          out_c = {'1', '2', '8'};
          out_l = fallback_128;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96, 128}));
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
  }

  /* 5. Empty ptxas log with ELF64 fallback: 0 local bytes accepts (128, 96, 5); >0 rejects. */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_light_bg_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = make_kernel_cubin("shade_background", 88u, 0ULL);
          out_l.clear();
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96}));
    EXPECT_EQ(selected.max_regs, 96);
    EXPECT_EQ(selected.min_blocks, 5);
  }
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_light_bg_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          out_c = (tier.max_regs == 96) ? make_kernel_cubin("shade_background", 88u, 64ULL) :
                                          make_kernel_cubin("shade_background", 112u, 64ULL);
          out_l.clear();
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96, 128}));
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
  }

  /* 6. Tier 0 compile failure falls back cleanly; failure on both tiers propagates fallback log. */
  {
    std::vector<int> tried_regs;
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_light_bg_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          tried_regs.push_back(tier.max_regs);
          if (tier.max_regs == 96) {
            out_l = "tier 0 error";
            return false;
          }
          out_c = {'1', '2', '8'};
          out_l = fallback_128;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(tried_regs, (std::vector<int>{96, 128}));
    EXPECT_EQ(selected.max_regs, 128);
    EXPECT_EQ(selected.min_blocks, 4);
  }
  {
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    EXPECT_FALSE(bevel_cuda_spec_compile_light_bg_ladder(
        [&](const BevelSurfaceTierConfig &tier,
            std::vector<char> & /*out_c*/,
            std::string &out_l) -> bool {
          out_l = (tier.max_regs == 96) ? "tier 0 error" : "fallback error";
          return false;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(log, "fallback error");
  }
}
/* BEVEL: Phase 15 P15-B1 end */

/* BEVEL: RC-Hardening Track A/B regression tests begin */
TEST(BevelCudaSpec, HardeningElf64UnalignedSvalAndMultiKernelPtxasMax)
{
  /* 1. ELF64 `.nv.info` with a non-4B-aligned EIFMT_SVAL payload (5 bytes padded to 8 bytes)
   *    followed by EIATTR_REGCOUNT (0x2f) and EIATTR_FRAME_SIZE (0x11) must stay aligned and
   *    parse both subsequent attributes cleanly. */
  {
    std::vector<SyntheticElfSectionSpec> secs;
    SyntheticElfSectionSpec text_sec;
    text_sec.name = ".text.kernel_gpu_integrator_shade_surface";
    text_sec.sh_type = 1u;
    text_sec.sh_info = 0u; /* Force regcount to come from `.nv.info` after the unaligned SVAL. */
    text_sec.data = {0u, 0u, 0u, 0u};
    secs.push_back(std::move(text_sec));

    SyntheticElfSectionSpec info_sec;
    info_sec.name = ".nv.info.kernel_gpu_integrator_shade_surface";
    info_sec.sh_type = 0x70000000u; /* SHT_CUDA_INFO */
    /* Unaligned EIFMT_SVAL (fmt=4, attr=0x05 dummy, payload_len=5 + 3 bytes 4B padding). */
    info_sec.data.push_back(4u);
    info_sec.data.push_back(0x05u);
    append_le16(info_sec.data, 5u);
    info_sec.data.insert(info_sec.data.end(), {0xAAu, 0xBBu, 0xCCu, 0xDDu, 0xEEu});
    info_sec.data.insert(info_sec.data.end(), {0x00u, 0x00u, 0x00u}); /* 4B pad */
    /* Followed by EIATTR_REGCOUNT (116) and EIATTR_FRAME_SIZE (704). */
    info_sec.data.push_back(4u);
    info_sec.data.push_back(0x2Fu);
    append_le16(info_sec.data, 8u);
    append_le32(info_sec.data, 1u);
    append_le32(info_sec.data, 116u);
    info_sec.data.push_back(4u);
    info_sec.data.push_back(0x11u);
    append_le16(info_sec.data, 8u);
    append_le32(info_sec.data, 1u);
    append_le32(info_sec.data, 704u);
    secs.push_back(std::move(info_sec));

    BevelPtxasSpillInfo info;
    ASSERT_TRUE(bevel_cuda_spec_parse_cubin_elf64_stats(build_synthetic_elf64_cubin(secs), info));
    EXPECT_TRUE(info.parsed);
    EXPECT_EQ(info.registers, 116u);
    EXPECT_EQ(info.lmem_bytes, 704u);
    EXPECT_EQ(info.stack_frame_bytes, 704u);
  }

  /* 2. Multi-kernel ptxas log takes per-kernel std::max for stack_frame & lmem (not sum), while
   *    keeping spill stores/loads summed across all functions. */
  {
    const std::string multi_kernel_log =
        "ptxas info    : Function properties for kernel_gpu_integrator_shade_volume\n"
        "    1536 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 120 registers, 1536 bytes lmem, 400 bytes cmem[0]\n"
        "ptxas info    : Function properties for kernel_gpu_integrator_shade_volume_ray_marching\n"
        "    1280 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
        "ptxas info    : Used 112 registers, 1280 bytes lmem, 400 bytes cmem[0]\n";
    const BevelPtxasSpillInfo info = bevel_cuda_spec_parse_ptxas_spills(multi_kernel_log);
    EXPECT_TRUE(info.parsed);
    EXPECT_EQ(info.registers, 120u);
    EXPECT_EQ(info.stack_frame_bytes, 1536u);
    EXPECT_EQ(info.lmem_bytes, 1536u);
    EXPECT_EQ(info.spill_stores_bytes, 0u);
    EXPECT_EQ(info.spill_loads_bytes, 0u);
    EXPECT_FALSE(info.has_spills_or_excess_lmem());
  }
  {
    const std::string multi_spill_log =
        "ptxas info    : Function properties for helper_a\n"
        "    256 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads\n"
        "ptxas info    : Function properties for helper_b\n"
        "    512 bytes stack frame, 32 bytes spill stores, 40 bytes spill loads\n";
    const BevelPtxasSpillInfo info = bevel_cuda_spec_parse_ptxas_spills(multi_spill_log);
    EXPECT_TRUE(info.parsed);
    EXPECT_EQ(info.stack_frame_bytes, 512u);
    EXPECT_EQ(info.spill_stores_bytes, 48u);
    EXPECT_EQ(info.spill_loads_bytes, 64u);
    EXPECT_TRUE(info.has_spills());
  }
}

TEST(BevelCudaSpec, HardeningUnifiedSlotLadderDispatch)
{
  const uint64_t lean = KERNEL_FEATURE_TRANSPARENT | KERNEL_FEATURE_LIGHT_TREE;
  const std::string clean_low =
      "ptxas info    : Function properties for kernel_gpu_integrator_shade\n"
      "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
      "ptxas info    : Used 88 registers, 400 bytes cmem[0]\n";

  const struct {
    BevelCudaSpecSlot slot;
    int expected_max_regs;
    int expected_min_blocks;
  } cases[] = {
      {BEVEL_CUDA_SPEC_SLOT_SHADOW, 96, 5},
      {BEVEL_CUDA_SPEC_SLOT_SURFACE, 128, 4},
      {BEVEL_CUDA_SPEC_SLOT_LIGHT_BG, 96, 5},
      {BEVEL_CUDA_SPEC_SLOT_VOLUME, 128, 4},
  };

  for (const auto &c : cases) {
    std::vector<char> cubin;
    std::string log;
    BevelSurfaceTierConfig selected{};
    ASSERT_TRUE(bevel_cuda_spec_compile_slot_ladder(
        c.slot,
        lean,
        [&](const BevelSurfaceTierConfig & /*tier*/,
            std::vector<char> &out_c,
            std::string &out_l) -> bool {
          out_c = {'O', 'K'};
          out_l = clean_low;
          return true;
        },
        cubin,
        log,
        selected));
    EXPECT_EQ(selected.block_size, 128);
    EXPECT_EQ(selected.max_regs, c.expected_max_regs);
    EXPECT_EQ(selected.min_blocks, c.expected_min_blocks);
  }
}

TEST(BevelCudaSpec, HardeningSurfaceClosureCountingRampAndSharedDag)
{
  class TestRampBsdfNode : public DiffuseBsdfNode {
   public:
    explicit TestRampBsdfNode(const ClosureType closure_type) : closure_type_(closure_type) {}
    ClosureType get_closure_type() override
    {
      return closure_type_;
    }

   private:
    ClosureType closure_type_;
  };

  auto count_graph = [](unique_ptr<ShaderGraph> graph) -> int {
    Shader shader;
    shader.set_graph(std::move(graph));
    shader.has_surface = true;
    shader.reference();
    const int n = bevel_count_surface_closures(&shader);
    shader.dereference();
    return n;
  };

  /* 1. Diffuse Ramp BSDF and Phong Ramp BSDF each allocate 3 closure slots. */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    auto *ramp = g->create_node<TestRampBsdfNode>(CLOSURE_BSDF_DIFFUSE_RAMP_ID);
    g->connect(ramp->output("BSDF"), g->output()->input("Surface"));
    EXPECT_EQ(count_graph(std::move(g)), 3);
  }
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    auto *ramp = g->create_node<TestRampBsdfNode>(CLOSURE_BSDF_PHONG_RAMP_ID);
    g->connect(ramp->output("BSDF"), g->output()->input("Surface"));
    EXPECT_EQ(count_graph(std::move(g)), 3);
  }

  /* 2. DAG-shared closure wired into BOTH inputs of AddClosureNode and MixClosureNode must sum
   *    branches (not deduplicate via visited set). */
  {
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    GlassBsdfNode *glass = g->create_node<GlassBsdfNode>(); /* 2 closure slots */
    AddClosureNode *add = g->create_node<AddClosureNode>();
    g->connect(glass->output("BSDF"), add->input("Closure1"));
    g->connect(glass->output("BSDF"), add->input("Closure2"));
    g->connect(add->output("Closure"), g->output()->input("Surface"));
    EXPECT_EQ(count_graph(std::move(g)), 4);
  }
  {
    /* Diamond DAG: shared Diffuse (1 slot) -> Add(d, d) [= 2] -> Mix(add, add) [= 4]. */
    unique_ptr<ShaderGraph> g = make_unique<ShaderGraph>();
    DiffuseBsdfNode *diff = g->create_node<DiffuseBsdfNode>();
    AddClosureNode *add = g->create_node<AddClosureNode>();
    MixClosureNode *mix = g->create_node<MixClosureNode>();
    g->connect(diff->output("BSDF"), add->input("Closure1"));
    g->connect(diff->output("BSDF"), add->input("Closure2"));
    g->connect(add->output("Closure"), mix->input("Closure1"));
    g->connect(add->output("Closure"), mix->input("Closure2"));
    g->connect(mix->output("Closure"), g->output()->input("Surface"));
    EXPECT_EQ(count_graph(std::move(g)), 4);
  }
}
/* BEVEL: RC-Hardening Track A/B regression tests end */

/* BEVEL: Phase 5.1 begin */
TEST(BevelCudaSpec, CompilingStatusMessageAndHasActiveJobs)
{
  const char *msg = bevel_cuda_spec_compiling_status_message();
  ASSERT_NE(msg, nullptr);
  EXPECT_STREQ(
      msg, "Bevel: optimizing scene shaders (first render only, cached for future runs)...");

  /* Zero token or zero generation is always inactive. */
  EXPECT_FALSE(BevelCudaSpecCompiler::has_active_jobs(0ULL, 1ULL));
  EXPECT_FALSE(BevelCudaSpecCompiler::has_active_jobs(0xBEEFULL, 0ULL));
  EXPECT_FALSE(BevelCudaSpecCompiler::has_active_jobs(0x515151ULL, 1ULL));

  /* Enqueue a cache-backed job whose callback blocks inside the worker thread so we can
   * deterministically verify in-flight tracking and RAII cleanup without loading NVRTC. */
  ScopedTempDir tmp("active_jobs_status");
  ScopedEnvVar env_cache("BEVEL_CUDA_SPEC_CACHE_DIR", tmp.utf8());

  BevelCudaSpecKey key = make_sample_key();
  key.svm_mask_hi = 0x515151ULL;
  const std::vector<char> payload = {'B', 'V', '5', '1', 1, 2, 3, 4};
  ASSERT_TRUE(bevel_cuda_spec_cache_save(key, BEVEL_CUDA_SPEC_SLOT_LIGHT_BG, payload));

  const uint64_t token = 0x51A7E5ULL;
  const uint64_t gen = 7ULL;

  std::mutex gate_mutex;
  std::condition_variable gate_cv;
  bool entered = false;
  bool release = false;

  BevelCudaSpecCompiler &compiler = BevelCudaSpecCompiler::instance();
  compiler.enqueue(token,
                   gen,
                   key,
                   BEVEL_CUDA_SPEC_SLOT_LIGHT_BG,
                   "",
                   [&](BevelCudaSpecCompiledSlot &&compiled) {
                     EXPECT_EQ(compiled.generation, gen);
                     EXPECT_EQ(compiled.slot, BEVEL_CUDA_SPEC_SLOT_LIGHT_BG);
                     std::unique_lock<std::mutex> lock(gate_mutex);
                     entered = true;
                     gate_cv.notify_all();
                     gate_cv.wait(lock, [&]() { return release; });
                   });

  {
    std::unique_lock<std::mutex> lock(gate_mutex);
    ASSERT_TRUE(gate_cv.wait_for(lock, std::chrono::seconds(5), [&]() { return entered; }));
  }

  /* While worker is executing this job, only matching (token, gen) is active. */
  EXPECT_TRUE(BevelCudaSpecCompiler::has_active_jobs(token, gen));
  EXPECT_FALSE(BevelCudaSpecCompiler::has_active_jobs(token, gen + 1ULL));
  EXPECT_FALSE(BevelCudaSpecCompiler::has_active_jobs(token + 1ULL, gen));
  EXPECT_FALSE(BevelCudaSpecCompiler::has_active_jobs(0ULL, gen));

  {
    std::lock_guard<std::mutex> lock(gate_mutex);
    release = true;
  }
  gate_cv.notify_all();

  /* Drain callback and wait for worker's RAII InFlightGuard to release the entry. */
  compiler.cancel_for_device(token, gen + 1ULL);
  EXPECT_FALSE(BevelCudaSpecCompiler::has_active_jobs(token, gen));

  /* Wait briefly for InFlightGuard destructor to finish under worker mutex, then verify a clean
   * uncancelled generation also reports false and clean up token state. */
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  while (BevelCudaSpecCompiler::has_active_jobs(token, gen) &&
         std::chrono::steady_clock::now() < deadline)
  {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_FALSE(BevelCudaSpecCompiler::has_active_jobs(token, gen));
  compiler.cancel_for_device(token, UINT64_MAX);
}
/* BEVEL: Phase 5.1 end */

CCL_NAMESPACE_END
/* BEVEL: Phase 3A end */
