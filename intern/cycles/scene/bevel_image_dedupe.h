/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: BV-B9-3 begin */
/* Exact image dedupe (Block 9 Part 3, `bevel_pipe_image_dedupe`).
 *
 * Full (non-tiled, non-VDB) images whose loaded pixels are byte-identical, with the same key, share
 * one device copy (`KernelImageTexture::image_info_id`). The stock image manager already shares
 * images with the same file path and parameters; this catches the rest: the same pixels in different
 * files and in different packed datablocks.
 *
 * Exactness: the 128-bit hash only finds a candidate. A hit needs the same key, the same byte size
 * and `memcmp` equality with the resident slot's host pixels; without those pixels there is no
 * dedupe. The key fields are listed in `test/bevel_image_dedupe_test.cpp`. */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "util/defines.h"

CCL_NAMESPACE_BEGIN

struct BevelImageHash {
  uint64_t lo = 0;
  uint64_t hi = 0;
  /* BEVEL: BV-SYNC-OVERLAP begin */
  /* Non-zero for two-stage fast-dedupe entries so two distinct images with colliding 3-slice
   * quick-hashes release independently. Legacy full-hash entries leave `entry_id == 0`. */
  uint64_t entry_id = 0;
  /* BEVEL: BV-SYNC-OVERLAP end */

  bool is_zero() const
  {
    return (lo | hi | entry_id) == 0;
  }
  bool operator==(const BevelImageHash &other) const
  {
    return lo == other.lo && hi == other.hi && entry_id == other.entry_id;
  }
  bool operator!=(const BevelImageHash &other) const
  {
    return !(*this == other);
  }
  struct Hash {
    size_t operator()(const BevelImageHash &h) const noexcept
    {
      return size_t(h.lo ^ (h.hi * 0x9e3779b97f4a7c15ULL) ^
                    (h.entry_id * 0xbf58476d1ce4e5b9ULL));
    }
  };
};

/* Everything but the pixels that reaches the shared slot or the host conversion. */
struct BevelImageDedupeKey {
  int64_t width = 0, height = 0;                 /* Source size (before the texture limit). */
  int64_t storage_width = 0, storage_height = 0; /* Stored size (the slot's). */
  int channels = 0;
  int data_type = 0;     /* ImageDataType of the storage. */
  int interpolation = 0; /* The slot's sampler. */
  int extension = 0;     /* The slot's sampler. */
  int alpha_type = 0;    /* ImageAlphaType asked for. */
  bool is_unassociated_alpha = false;
  bool ignore_alpha = false;
  bool is_channel_packed = false;
  bool is_compressible_as_srgb = false;
  std::string colorspace;

  bool operator==(const BevelImageDedupeKey &other) const;
};

/* 128-bit hash of `key` and the `bytes` of `pixels` (OIIO farmhash). Zero (never tracked) for
 * empty input, a zero size or no channels. */
BevelImageHash bevel_image_dedupe_hash(const BevelImageDedupeKey &key,
                                       const void *pixels,
                                       size_t bytes);

/* BEVEL: BV-SYNC-OVERLAP begin */
/* Fast 3-slice pre-hash of `key`, `bytes`, and first/middle/last 4096-byte slices (or the full
 * buffer when `bytes <= 16384`). Used by `acquire_or_insert_fast()` so unique images avoid hashing
 * every byte of multi-megapixel textures. Zero for empty/invalid inputs. */
BevelImageHash bevel_image_dedupe_quick_hash(const BevelImageDedupeKey &key,
                                             const void *pixels,
                                             size_t bytes);

/* Exact byte-equality callback against an already-resident slot (runs outside cache mutex on a
 * pinned entry). */
using BevelSlotEqualFn = std::function<bool(uint32_t existing_slot)>;
/* BEVEL: BV-SYNC-OVERLAP end */

/* Host pixels of a resident slot, or nullptr when the slot or its host buffer is gone. */
using BevelResidentPixelsFn = std::function<const void *(uint32_t slot)>;
/* Byte equality of two buffers (nullptr: memcmp). Runs outside the cache's mutex. */
using BevelPixelsEqualFn = std::function<bool(const void *a, const void *b, size_t bytes)>;

struct BevelDedupeAcquireResult {
  /* The image shares `slot_id` (an earlier image's); its own copy can be freed. */
  bool hit = false;
  /* The image holds a reference (keep its hash; release it when the image is freed). False: the
   * image keeps and frees its own slot as stock. */
  bool tracked = false;
  uint32_t slot_id = 0;
  size_t refcount = 0;
  /* A failed comparison released the last reference of another image's entry (its owner was
   * freed during the comparison): the caller frees `other_slot_id`. */
  bool free_other_slot = false;
  uint32_t other_slot_id = 0;
  /* BEVEL: BV-SYNC-OVERLAP begin */
  /* Token identifying the tracked entry for subsequent `release` / `release_for_free`. */
  BevelImageHash hash;
  /* BEVEL: BV-SYNC-OVERLAP end */
};

/* Thread-safe, reference-counted map from content hash to the shared slot. */
class BevelImageDedupeCache {
 public:
  BevelImageDedupeCache() = default;
  BevelImageDedupeCache(const BevelImageDedupeCache &) = delete;
  BevelImageDedupeCache &operator=(const BevelImageDedupeCache &) = delete;

  /* An image of `key` and `hash` was just loaded into `candidate_slot` (`bytes` at `pixels`).
   * - Known hash, same key and size, `resident(slot)` equal to `pixels` byte for byte: a hit on
   *   that slot (refcount + 1). The comparison runs outside the mutex on a pinned entry.
   * - Unknown hash: inserted with `candidate_slot`, refcount 1, tracked.
   * - Zero hash, or a known hash that fails the key/size/`memcmp` guard or has no resident pixels:
   *   not tracked, `candidate_slot`. */
  BevelDedupeAcquireResult acquire_or_insert(const BevelImageDedupeKey &key,
                                             const BevelImageHash &hash,
                                             uint32_t candidate_slot,
                                             size_t bytes,
                                             const void *pixels,
                                             const BevelResidentPixelsFn &resident,
                                             const BevelPixelsEqualFn &equal = nullptr);

  /* BEVEL: BV-SYNC-OVERLAP begin */
  /* Two-stage 3-slice pre-hash acquire:
   * - Unique image (quick-hash miss): inserts immediately with ZERO full-buffer hash or `equal_fn`
   *   call.
   * - Candidate quick-hash match (`key` & `bytes` match): pins the candidate under `mutex_`,
   *   releases `mutex_`, runs `equal_fn(existing_slot)`, then re-locks to commit the hit or undo
   *   the pin (preserving the T1 pin-before-unlock invariant).
   * - Colliding quick-hash distinct image: inserted under a unique monotonic `entry_id` stored in
   *   `result.hash` so `release_for_free()` releases it independently. */
  BevelDedupeAcquireResult acquire_or_insert_fast(const BevelImageDedupeKey &key,
                                                  uint32_t candidate_slot,
                                                  size_t bytes,
                                                  const void *pixels,
                                                  const BevelSlotEqualFn &equal_fn);
  /* BEVEL: BV-SYNC-OVERLAP end */

  /* One reference less. True when it was the last one: the entry is gone and the caller frees the
   * slot (`*out_freed_slot`). False when others remain or the hash is unknown/zero. */
  bool release(const BevelImageHash &hash, uint32_t *out_freed_slot = nullptr);

  /* For an image whose device copy is about to be freed (free, park): releases its reference and
   * clears `hash`. True when the caller frees the slot: the image was not tracked, or it held the
   * last reference. */
  bool release_for_free(BevelImageHash &hash);

  bool contains(const BevelImageHash &hash) const;
  size_t refcount(const BevelImageHash &hash) const;
  size_t unique_count() const;
  size_t deduped_hits() const;
  size_t deduped_bytes_saved() const;

  void clear();

 private:
  struct Entry {
    BevelImageDedupeKey key;
    uint32_t slot_id = 0;
    size_t refcount = 0;
    size_t bytes = 0;
  };

  /* BEVEL: BV-SYNC-OVERLAP begin */
  struct FastEntry {
    BevelImageDedupeKey key;
    BevelImageHash quick_hash;
    uint32_t slot_id = 0;
    size_t refcount = 0;
    size_t bytes = 0;
  };

  static constexpr size_t kMaxFastBucketEntries = 16;

  void erase_fast_entry_locked(uint64_t entry_id, const BevelImageHash &quick_hash);
  /* BEVEL: BV-SYNC-OVERLAP end */

  mutable std::mutex mutex_;
  std::unordered_map<BevelImageHash, Entry, BevelImageHash::Hash> entries_;
  /* BEVEL: BV-SYNC-OVERLAP begin */
  std::unordered_map<uint64_t, FastEntry> fast_entries_;
  std::unordered_map<BevelImageHash, std::vector<uint64_t>, BevelImageHash::Hash> fast_buckets_;
  uint64_t next_fast_entry_id_ = 0;
  /* BEVEL: BV-SYNC-OVERLAP end */
  size_t deduped_hits_ = 0;
  size_t deduped_bytes_saved_ = 0;
};

/* BEVEL: BV-SYNC-OVERLAP begin */
/* Vectorized (SSE2 on x86-64, scalar fallback elsewhere) scan returning true iff every pixel in
 * the tightly packed RGBA8 buffer `rgba[0 .. num_pixels * 4)` has `R == G == B && A == 255`.
 * Returns true for `num_pixels == 0`; false for `rgba == nullptr && num_pixels > 0`. */
bool bevel_rgba8_is_opaque_grayscale(const uint8_t *rgba, size_t num_pixels);

/* Vectorized (SSE2 on x86-64, scalar fallback elsewhere) 1-channel pack extracting `rgba[i * 4]`
 * into `out_r[i]` for `i in [0, num_pixels)`. Bit-identical to the scalar loop. */
void bevel_rgba8_extract_red_channel(const uint8_t *rgba, uint8_t *out_r, size_t num_pixels);

/* Estimated work weight for Longest-Processing-Time-first (LPT) mesh preparation scheduling. */
inline size_t bevel_lpt_mesh_weight(const size_t num_triangles, const size_t num_subd_faces)
{
  return num_triangles + num_subd_faces * size_t(16);
}

/* Returns a new vector of `items` stably ordered descending by `weight_fn(item)`, NEVER mutating
 * the caller's input container (so scene geometry indices and `prim_offset` stay untouched). */
template<typename T, typename WeightFn>
std::vector<T> bevel_lpt_order_descending(const std::vector<T> &items, WeightFn &&weight_fn)
{
  std::vector<std::pair<size_t, size_t>> keyed;
  keyed.reserve(items.size());
  for (size_t idx = 0; idx < items.size(); ++idx) {
    keyed.emplace_back(static_cast<size_t>(weight_fn(items[idx])), idx);
  }
  std::stable_sort(keyed.begin(),
                   keyed.end(),
                   [](const std::pair<size_t, size_t> &a, const std::pair<size_t, size_t> &b) {
                     return a.first > b.first;
                   });
  std::vector<T> ordered;
  ordered.reserve(items.size());
  for (const std::pair<size_t, size_t> &entry : keyed) {
    ordered.push_back(items[entry.second]);
  }
  return ordered;
}
/* BEVEL: BV-SYNC-OVERLAP end */

CCL_NAMESPACE_END
/* BEVEL: BV-B9-3 end */
