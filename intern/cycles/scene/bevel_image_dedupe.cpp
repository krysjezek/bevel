/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B9-3 begin */
#include "scene/bevel_image_dedupe.h"

#include <algorithm>
#include <cassert>
#include <cstring>
#include <string>
#include <vector>

#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2)
#  define BEVEL_DEDUPE_HAVE_SSE2 1
#  include <emmintrin.h>
#else
#  define BEVEL_DEDUPE_HAVE_SSE2 0
#endif

#include <OpenImageIO/hash.h>

CCL_NAMESPACE_BEGIN

bool BevelImageDedupeKey::operator==(const BevelImageDedupeKey &other) const
{
  return width == other.width && height == other.height && storage_width == other.storage_width &&
         storage_height == other.storage_height && channels == other.channels &&
         data_type == other.data_type && interpolation == other.interpolation &&
         extension == other.extension && alpha_type == other.alpha_type &&
         is_unassociated_alpha == other.is_unassociated_alpha &&
         ignore_alpha == other.ignore_alpha && is_channel_packed == other.is_channel_packed &&
         is_compressible_as_srgb == other.is_compressible_as_srgb &&
         colorspace == other.colorspace;
}

namespace {

template<typename T> void bevel_append(std::string &buf, const T value)
{
  buf.append(reinterpret_cast<const char *>(&value), sizeof(T));
}

void bevel_append_key(std::string &buf, const BevelImageDedupeKey &key, const size_t bytes)
{
  bevel_append(buf, key.width);
  bevel_append(buf, key.height);
  bevel_append(buf, key.storage_width);
  bevel_append(buf, key.storage_height);
  bevel_append(buf, key.channels);
  bevel_append(buf, key.data_type);
  bevel_append(buf, key.interpolation);
  bevel_append(buf, key.extension);
  bevel_append(buf, key.alpha_type);
  bevel_append(buf, uint8_t(key.is_unassociated_alpha));
  bevel_append(buf, uint8_t(key.ignore_alpha));
  bevel_append(buf, uint8_t(key.is_channel_packed));
  bevel_append(buf, uint8_t(key.is_compressible_as_srgb));
  bevel_append(buf, uint64_t(key.colorspace.size()));
  buf += key.colorspace;
  bevel_append(buf, uint64_t(bytes));
}

}  // namespace

BevelImageHash bevel_image_dedupe_hash(const BevelImageDedupeKey &key,
                                       const void *pixels,
                                       const size_t bytes)
{
  if (pixels == nullptr || bytes == 0 || key.width <= 0 || key.height <= 0 || key.channels <= 0) {
    return BevelImageHash{};
  }
  /* The key, serialized field by field (no padding bytes), seeds the pixel hash. */
  std::string buf = "BEVEL_IMAGE_DEDUPE_V2";
  bevel_append_key(buf, key, bytes);

  namespace fh = OIIO::farmhash;
  const fh::uint128_t seed = fh::Fingerprint128(buf.data(), buf.size());
  const fh::uint128_t h = fh::Hash128WithSeed(
      static_cast<const char *>(pixels), bytes, seed);
  BevelImageHash result;
  result.lo = fh::Uint128Low64(h);
  result.hi = fh::Uint128High64(h);
  if (result.is_zero()) {
    result.lo = 1; /* Zero means "not tracked". */
  }
  return result;
}

/* BEVEL: BV-SYNC-OVERLAP begin */
BevelImageHash bevel_image_dedupe_quick_hash(const BevelImageDedupeKey &key,
                                             const void *pixels,
                                             const size_t bytes)
{
  if (pixels == nullptr || bytes == 0 || key.width <= 0 || key.height <= 0 || key.channels <= 0) {
    return BevelImageHash{};
  }
  std::string buf = "BEVEL_IMAGE_DEDUPE_QUICK_V1";
  bevel_append_key(buf, key, bytes);

  namespace fh = OIIO::farmhash;
  fh::uint128_t h = fh::Fingerprint128(buf.data(), buf.size());
  const char *data = static_cast<const char *>(pixels);
  constexpr size_t kFullHashThreshold = 16384;
  constexpr size_t kSliceBytes = 4096;
  if (bytes <= kFullHashThreshold) {
    h = fh::Hash128WithSeed(data, bytes, h);
  }
  else {
    const size_t mid_offset = (bytes - kSliceBytes) / 2;
    const size_t end_offset = bytes - kSliceBytes;
    h = fh::Hash128WithSeed(data, kSliceBytes, h);
    h = fh::Hash128WithSeed(data + mid_offset, kSliceBytes, h);
    h = fh::Hash128WithSeed(data + end_offset, kSliceBytes, h);
  }

  BevelImageHash result;
  result.lo = fh::Uint128Low64(h);
  result.hi = fh::Uint128High64(h);
  if (result.is_zero()) {
    result.lo = 1;
  }
  return result;
}
/* BEVEL: BV-SYNC-OVERLAP end */

BevelDedupeAcquireResult BevelImageDedupeCache::acquire_or_insert(
    const BevelImageDedupeKey &key,
    const BevelImageHash &hash,
    const uint32_t candidate_slot,
    const size_t bytes,
    const void *pixels,
    const BevelResidentPixelsFn &resident,
    const BevelPixelsEqualFn &equal_fn)
{
  BevelDedupeAcquireResult result;
  result.slot_id = candidate_slot;
  if (hash.is_zero() || pixels == nullptr || bytes == 0) {
    return result;
  }

  const void *resident_pixels = nullptr;
  uint32_t slot = 0;
  {
    std::unique_lock<std::mutex> lock(mutex_);
    auto it = entries_.find(hash);
    if (it == entries_.end()) {
      Entry entry;
      entry.key = key;
      entry.slot_id = candidate_slot;
      entry.refcount = 1;
      entry.bytes = bytes;
      entries_.emplace(hash, std::move(entry));
      result.tracked = true;
      result.refcount = 1;
      result.hash = hash;
      return result;
    }
    Entry &entry = it->second;
    resident_pixels = resident ? resident(entry.slot_id) : nullptr;
    if (!(entry.key == key) || entry.bytes != bytes || resident_pixels == nullptr) {
      return result; /* Not tracked: keeps its own slot. */
    }
    /* Pin: a provisional reference keeps the entry, so its slot and host pixels, alive while the
     * comparison runs without the mutex (an 8K float image is 512 MB; comparing it under
     * the mutex would serialize every other image's load). */
    entry.refcount++;
    slot = entry.slot_id;
  }

  /* The exactness guard. */
  const bool equal = equal_fn ? equal_fn(resident_pixels, pixels, bytes) :
                                std::memcmp(resident_pixels, pixels, bytes) == 0;

  const std::lock_guard<std::mutex> lock(mutex_);
  auto it = entries_.find(hash);
  /* The pin keeps the entry: it is still there and still ours (`clear` runs only in
   * `ImageManager::device_free`, never during a load). */
  assert(it != entries_.end());
  Entry &entry = it->second;
  if (!equal) {
    /* Undo the pin. When the others released meanwhile, the pin was the last reference: the
     * caller frees the slot. Not tracked either way. */
    if (--entry.refcount == 0) {
      entries_.erase(it);
      result.free_other_slot = true;
      result.other_slot_id = slot;
    }
    return result;
  }
  deduped_hits_++;
  deduped_bytes_saved_ += bytes;
  result.hit = true;
  result.tracked = true;
  result.slot_id = slot;
  result.refcount = entry.refcount;
  result.hash = hash;
  return result;
}

/* BEVEL: BV-SYNC-OVERLAP begin */
void BevelImageDedupeCache::erase_fast_entry_locked(const uint64_t entry_id,
                                                    const BevelImageHash &quick_hash)
{
  auto bucket_it = fast_buckets_.find(quick_hash);
  if (bucket_it != fast_buckets_.end()) {
    std::vector<uint64_t> &bucket = bucket_it->second;
    auto elem_it = std::find(bucket.begin(), bucket.end(), entry_id);
    if (elem_it != bucket.end()) {
      bucket.erase(elem_it);
    }
    if (bucket.empty()) {
      fast_buckets_.erase(bucket_it);
    }
  }
  fast_entries_.erase(entry_id);
}

BevelDedupeAcquireResult BevelImageDedupeCache::acquire_or_insert_fast(
    const BevelImageDedupeKey &key,
    const uint32_t candidate_slot,
    const size_t bytes,
    const void *pixels,
    const BevelSlotEqualFn &equal_fn)
{
  BevelDedupeAcquireResult result;
  result.slot_id = candidate_slot;
  const BevelImageHash quick_hash = bevel_image_dedupe_quick_hash(key, pixels, bytes);
  if (quick_hash.is_zero()) {
    return result;
  }

  std::vector<uint64_t> tried_ids;

  while (true) {
    uint64_t pinned_id = 0;
    uint32_t pinned_slot = 0;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      auto bucket_it = fast_buckets_.find(quick_hash);
      if (bucket_it != fast_buckets_.end()) {
        for (const uint64_t entry_id : bucket_it->second) {
          if (std::find(tried_ids.begin(), tried_ids.end(), entry_id) != tried_ids.end()) {
            continue;
          }
          auto entry_it = fast_entries_.find(entry_id);
          if (entry_it == fast_entries_.end()) {
            continue;
          }
          FastEntry &entry = entry_it->second;
          if (!(entry.key == key) || entry.bytes != bytes) {
            tried_ids.push_back(entry_id);
            continue;
          }
          /* Pin under mutex before unlocking for the exact byte comparison (T1 invariant). */
          entry.refcount++;
          pinned_id = entry_id;
          pinned_slot = entry.slot_id;
          tried_ids.push_back(entry_id);
          break;
        }
      }

      if (pinned_id == 0) {
        /* No matching candidate in bucket (either unique quick_hash or all colliding entries
         * failed exact comparison): insert as a fresh tracked entry with a unique `entry_id`. */
        if (bucket_it != fast_buckets_.end() && bucket_it->second.size() >= kMaxFastBucketEntries)
        {
          return result; /* Bounded chain length: leave untracked, keeps its own slot. */
        }
        const uint64_t new_id = ++next_fast_entry_id_;
        FastEntry entry;
        entry.key = key;
        entry.quick_hash = quick_hash;
        entry.slot_id = candidate_slot;
        entry.refcount = 1;
        entry.bytes = bytes;
        fast_entries_.emplace(new_id, std::move(entry));
        fast_buckets_[quick_hash].push_back(new_id);

        BevelImageHash token = quick_hash;
        token.entry_id = new_id;
        result.tracked = true;
        result.refcount = 1;
        result.hash = token;
        return result;
      }
    }

    /* Exact byte-for-byte comparison runs outside the mutex while `pinned_id` is pinned. */
    const bool equal = equal_fn ? equal_fn(pinned_slot) : false;

    const std::lock_guard<std::mutex> lock(mutex_);
    auto entry_it = fast_entries_.find(pinned_id);
    assert(entry_it != fast_entries_.end());
    FastEntry &entry = entry_it->second;
    if (equal) {
      deduped_hits_++;
      deduped_bytes_saved_ += bytes;
      BevelImageHash token = quick_hash;
      token.entry_id = pinned_id;
      result.hit = true;
      result.tracked = true;
      result.slot_id = pinned_slot;
      result.refcount = entry.refcount;
      result.hash = token;
      return result;
    }

    /* Mismatch: undo our provisional pin. */
    if (--entry.refcount == 0) {
      const BevelImageHash entry_qh = entry.quick_hash;
      erase_fast_entry_locked(pinned_id, entry_qh);
      result.free_other_slot = true;
      result.other_slot_id = pinned_slot;
      return result;
    }
  }
}
/* BEVEL: BV-SYNC-OVERLAP end */

bool BevelImageDedupeCache::release(const BevelImageHash &hash, uint32_t *out_freed_slot)
{
  if (hash.is_zero()) {
    return false;
  }
  const std::lock_guard<std::mutex> lock(mutex_);
  /* BEVEL: BV-SYNC-OVERLAP begin */
  if (hash.entry_id != 0) {
    auto it = fast_entries_.find(hash.entry_id);
    if (it == fast_entries_.end()) {
      return false;
    }
    if (it->second.refcount > 1) {
      it->second.refcount--;
      return false;
    }
    if (out_freed_slot != nullptr) {
      *out_freed_slot = it->second.slot_id;
    }
    const BevelImageHash entry_qh = it->second.quick_hash;
    erase_fast_entry_locked(hash.entry_id, entry_qh);
    return true;
  }
  /* BEVEL: BV-SYNC-OVERLAP end */
  auto it = entries_.find(hash);
  if (it == entries_.end()) {
    return false;
  }
  if (it->second.refcount > 1) {
    it->second.refcount--;
    return false;
  }
  if (out_freed_slot != nullptr) {
    *out_freed_slot = it->second.slot_id;
  }
  entries_.erase(it);
  return true;
}

bool BevelImageDedupeCache::release_for_free(BevelImageHash &hash)
{
  if (hash.is_zero()) {
    return true;
  }
  const bool last = release(hash);
  hash = BevelImageHash{};
  return last;
}

bool BevelImageDedupeCache::contains(const BevelImageHash &hash) const
{
  const std::lock_guard<std::mutex> lock(mutex_);
  if (hash.is_zero()) {
    return false;
  }
  /* BEVEL: BV-SYNC-OVERLAP begin */
  if (hash.entry_id != 0) {
    return fast_entries_.find(hash.entry_id) != fast_entries_.end();
  }
  /* BEVEL: BV-SYNC-OVERLAP end */
  return entries_.find(hash) != entries_.end();
}

size_t BevelImageDedupeCache::refcount(const BevelImageHash &hash) const
{
  const std::lock_guard<std::mutex> lock(mutex_);
  if (hash.is_zero()) {
    return 0;
  }
  /* BEVEL: BV-SYNC-OVERLAP begin */
  if (hash.entry_id != 0) {
    auto it = fast_entries_.find(hash.entry_id);
    return (it == fast_entries_.end()) ? 0 : it->second.refcount;
  }
  /* BEVEL: BV-SYNC-OVERLAP end */
  auto it = entries_.find(hash);
  return (it == entries_.end()) ? 0 : it->second.refcount;
}

size_t BevelImageDedupeCache::unique_count() const
{
  const std::lock_guard<std::mutex> lock(mutex_);
  return entries_.size() + fast_entries_.size();
}

size_t BevelImageDedupeCache::deduped_hits() const
{
  const std::lock_guard<std::mutex> lock(mutex_);
  return deduped_hits_;
}

size_t BevelImageDedupeCache::deduped_bytes_saved() const
{
  const std::lock_guard<std::mutex> lock(mutex_);
  return deduped_bytes_saved_;
}

void BevelImageDedupeCache::clear()
{
  const std::lock_guard<std::mutex> lock(mutex_);
  entries_.clear();
  /* BEVEL: BV-SYNC-OVERLAP begin */
  fast_entries_.clear();
  fast_buckets_.clear();
  next_fast_entry_id_ = 0;
  /* BEVEL: BV-SYNC-OVERLAP end */
  deduped_hits_ = 0;
  deduped_bytes_saved_ = 0;
}

/* BEVEL: BV-SYNC-OVERLAP begin */
bool bevel_rgba8_is_opaque_grayscale(const uint8_t *rgba, const size_t num_pixels)
{
  if (num_pixels == 0) {
    return true;
  }
  if (rgba == nullptr) {
    return false;
  }

  size_t i = 0;
#if BEVEL_DEDUPE_HAVE_SSE2
  const __m128i mask_r = _mm_set1_epi32(0x000000FF);
  const __m128i alpha_ff = _mm_set1_epi32(~0x00FFFFFF);

  auto check4 = [&](const __m128i v) -> __m128i {
    const __m128i r = _mm_and_si128(v, mask_r);
    const __m128i rg = _mm_or_si128(r, _mm_slli_epi32(r, 8));
    const __m128i rgb = _mm_or_si128(rg, _mm_slli_epi32(r, 16));
    const __m128i expected = _mm_or_si128(rgb, alpha_ff);
    return _mm_cmpeq_epi32(v, expected);
  };

  /* Unrolled 16-pixel (64 B = 1 cache line) loop with instant early-out. */
  for (; i + 16 <= num_pixels; i += 16) {
    const __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rgba + i * 4));
    const __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rgba + (i + 4) * 4));
    const __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rgba + (i + 8) * 4));
    const __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rgba + (i + 12) * 4));
    const __m128i eq01 = _mm_and_si128(check4(v0), check4(v1));
    const __m128i eq23 = _mm_and_si128(check4(v2), check4(v3));
    if (_mm_movemask_epi8(_mm_and_si128(eq01, eq23)) != 0xFFFF) {
      return false;
    }
  }

  /* Remaining 4-pixel SSE2 chunks. */
  for (; i + 4 <= num_pixels; i += 4) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i *>(rgba + i * 4));
    if (_mm_movemask_epi8(check4(v)) != 0xFFFF) {
      return false;
    }
  }
#endif

  /* Scalar tail (and full scalar path on non-SSE2 targets such as ARM64). */
  for (; i < num_pixels; ++i) {
    const uint8_t *px = rgba + i * 4;
    if (px[0] != px[1] || px[0] != px[2] || px[3] != 255) {
      return false;
    }
  }
  return true;
}

void bevel_rgba8_extract_red_channel(const uint8_t *rgba,
                                     uint8_t *out_r,
                                     const size_t num_pixels)
{
  if (num_pixels == 0 || rgba == nullptr || out_r == nullptr) {
    return;
  }

  size_t i = 0;
#if BEVEL_DEDUPE_HAVE_SSE2
  const __m128i mask_r = _mm_set1_epi32(0x000000FF);
  /* 16 RGBA pixels (64 B) -> 16 R bytes (16 B) per iteration via 32->16->8 SSE2 packs. */
  for (; i + 16 <= num_pixels; i += 16) {
    const __m128i p0 = _mm_and_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(rgba + i * 4)), mask_r);
    const __m128i p1 = _mm_and_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(rgba + (i + 4) * 4)), mask_r);
    const __m128i p2 = _mm_and_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(rgba + (i + 8) * 4)), mask_r);
    const __m128i p3 = _mm_and_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i *>(rgba + (i + 12) * 4)), mask_r);
    const __m128i p01 = _mm_packs_epi32(p0, p1);
    const __m128i p23 = _mm_packs_epi32(p2, p3);
    const __m128i packed = _mm_packus_epi16(p01, p23);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(out_r + i), packed);
  }
#endif

  /* Scalar tail (and full scalar path on non-SSE2 targets such as ARM64). */
  for (; i < num_pixels; ++i) {
    out_r[i] = rgba[i * 4];
  }
}
/* BEVEL: BV-SYNC-OVERLAP end */

CCL_NAMESPACE_END
/* BEVEL: BV-B9-3 end */
