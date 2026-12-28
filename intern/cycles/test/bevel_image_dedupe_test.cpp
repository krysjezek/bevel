/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B9-3 -- exact image dedupe (`scene/bevel_image_dedupe.h`).
 *
 * The dedupe key covers every field that is not pixel data and reaches the kernel or the
 * host conversion of a full (non-tiled, non-VDB) image in Cycles 5.3.
 *
 * Shared slot (`KernelImageInfo`, `scene/image_cache.cpp` `alloc_full`), read by the kernel and
 * by the device texture objects:
 *   - data_type        (`ImageMetaData::type`, the storage type: BYTE/BYTE4/HALF/.../FLOAT4)
 *   - storage_width,
 *     storage_height   (`device_image::data_width/height`: after the texture-limit downscale)
 *   - interpolation    (`ImageParams::interpolation`; also the CUDA/Metal sampler filter)
 *   - extension        (`ImageParams::extension`; also the sampler address mode)
 * Host conversion (`ImageLoader::load_pixels`, `load_full`: decode, colourspace, alpha, scale):
 *   - width, height    (`ImageMetaData::width/height`, the source size before the downscale)
 *   - channels         (`ImageMetaData::channels`)
 *   - colorspace       (`ImageMetaData::colorspace`, the resolved one)
 *   - alpha_type       (`ImageParams::alpha_type`)
 *   - is_unassociated_alpha, ignore_alpha, is_channel_packed, is_compressible_as_srgb
 *                      (`ImageMetaData`, set by `finalize`)
 * Per image, never shared (`KernelImageTexture`): the texture's own width/height, interpolation,
 * extension, 3D transform, average colour; only `image_info_id` points at the shared slot.
 * Not keyed: tiled (`.tx`) images and VDB grids are never deduplicated.
 *
 * A hit needs the same key, the same byte size and `memcmp` equality with the resident slot's host
 * pixels; the 128-bit hash only finds the candidate. */

#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include "scene/bevel_image_dedupe.h"

CCL_NAMESPACE_BEGIN

namespace {

BevelImageDedupeKey bevel_key()
{
  BevelImageDedupeKey key;
  key.width = 4;
  key.height = 4;
  key.storage_width = 4;
  key.storage_height = 4;
  key.channels = 4;
  key.data_type = 1;
  key.interpolation = 0;
  key.extension = 0;
  key.alpha_type = 0;
  key.colorspace = "sRGB";
  return key;
}

std::vector<uint8_t> bevel_pixels(const uint8_t seed, const size_t n = 64)
{
  std::vector<uint8_t> p(n);
  for (size_t i = 0; i < n; i++) {
    p[i] = uint8_t(seed + i * 7);
  }
  return p;
}

/* Resident host pixels of each slot, as `ImageCache` would return them. */
struct BevelFakeSlots {
  std::vector<const void *> pixels = std::vector<const void *>(256, nullptr);
  BevelResidentPixelsFn fn()
  {
    return [this](const uint32_t slot) -> const void * {
      return slot < pixels.size() ? pixels[slot] : nullptr;
    };
  }
};

/* Acquire `pixels` for `key` as slot `slot` (the slot holds them when inserted). */
BevelDedupeAcquireResult bevel_acquire(BevelImageDedupeCache &cache,
                                       BevelFakeSlots &slots,
                                       const BevelImageDedupeKey &key,
                                       const std::vector<uint8_t> &pixels,
                                       const uint32_t slot)
{
  slots.pixels[slot] = pixels.data();
  const BevelImageHash hash = bevel_image_dedupe_hash(key, pixels.data(), pixels.size());
  return cache.acquire_or_insert(key, hash, slot, pixels.size(), pixels.data(), slots.fn());
}

}  // namespace

TEST(BevelImageDedupe, IdenticalPixelsShareSlot)
{
  BevelImageDedupeCache cache;
  BevelFakeSlots slots;
  const BevelImageDedupeKey key = bevel_key();
  const std::vector<uint8_t> a = bevel_pixels(3);
  const std::vector<uint8_t> b = bevel_pixels(3);
  EXPECT_EQ(bevel_image_dedupe_hash(key, a.data(), a.size()),
            bevel_image_dedupe_hash(key, b.data(), b.size()));

  const BevelDedupeAcquireResult first = bevel_acquire(cache, slots, key, a, 10);
  EXPECT_FALSE(first.hit);
  EXPECT_TRUE(first.tracked);
  EXPECT_EQ(first.slot_id, 10u);
  EXPECT_EQ(first.refcount, 1u);

  const BevelDedupeAcquireResult second = bevel_acquire(cache, slots, key, b, 11);
  EXPECT_TRUE(second.hit);
  EXPECT_TRUE(second.tracked);
  EXPECT_EQ(second.slot_id, 10u);
  EXPECT_EQ(second.refcount, 2u);
  EXPECT_EQ(cache.unique_count(), 1u);
  EXPECT_EQ(cache.deduped_hits(), 1u);
  EXPECT_EQ(cache.deduped_bytes_saved(), b.size());
}

TEST(BevelImageDedupe, OneByteDifferenceDoesNotShare)
{
  BevelImageDedupeCache cache;
  BevelFakeSlots slots;
  const BevelImageDedupeKey key = bevel_key();
  const std::vector<uint8_t> a = bevel_pixels(3);
  std::vector<uint8_t> b = bevel_pixels(3);
  b[17] ^= 1;
  EXPECT_NE(bevel_image_dedupe_hash(key, a.data(), a.size()),
            bevel_image_dedupe_hash(key, b.data(), b.size()));
  EXPECT_FALSE(bevel_acquire(cache, slots, key, a, 1).hit);
  EXPECT_FALSE(bevel_acquire(cache, slots, key, b, 2).hit);
  EXPECT_EQ(cache.unique_count(), 2u);
}

TEST(BevelImageDedupe, ZeroHashAndEmptyInputsNeverTracked)
{
  const BevelImageDedupeKey key = bevel_key();
  const std::vector<uint8_t> p = bevel_pixels(1);
  EXPECT_TRUE(bevel_image_dedupe_hash(key, nullptr, 64).is_zero());
  EXPECT_TRUE(bevel_image_dedupe_hash(key, p.data(), 0).is_zero());
  BevelImageDedupeKey no_size = key;
  no_size.width = 0;
  EXPECT_TRUE(bevel_image_dedupe_hash(no_size, p.data(), p.size()).is_zero());
  BevelImageDedupeKey no_channels = key;
  no_channels.channels = 0;
  EXPECT_TRUE(bevel_image_dedupe_hash(no_channels, p.data(), p.size()).is_zero());

  BevelImageDedupeCache cache;
  BevelFakeSlots slots;
  const BevelDedupeAcquireResult res = cache.acquire_or_insert(
      key, BevelImageHash{}, 7, p.size(), p.data(), slots.fn());
  EXPECT_FALSE(res.hit);
  EXPECT_FALSE(res.tracked);
  EXPECT_EQ(res.slot_id, 7u);
  EXPECT_EQ(cache.unique_count(), 0u);
  uint32_t freed = 0;
  EXPECT_FALSE(cache.release(BevelImageHash{}, &freed));
}

TEST(BevelImageDedupe, RefcountReleaseFreesAtZero)
{
  BevelImageDedupeCache cache;
  BevelFakeSlots slots;
  const BevelImageDedupeKey key = bevel_key();
  const std::vector<uint8_t> a = bevel_pixels(5);
  const BevelImageHash hash = bevel_image_dedupe_hash(key, a.data(), a.size());
  EXPECT_FALSE(bevel_acquire(cache, slots, key, a, 42).hit);
  const std::vector<uint8_t> b = a;
  const std::vector<uint8_t> c = a;
  EXPECT_TRUE(bevel_acquire(cache, slots, key, b, 43).hit);
  EXPECT_TRUE(bevel_acquire(cache, slots, key, c, 44).hit);
  EXPECT_EQ(cache.refcount(hash), 3u);

  uint32_t freed = 0;
  EXPECT_FALSE(cache.release(hash, &freed));
  EXPECT_EQ(cache.refcount(hash), 2u);
  EXPECT_FALSE(cache.release(hash, &freed));
  EXPECT_TRUE(cache.release(hash, &freed));
  EXPECT_EQ(freed, 42u);
  EXPECT_FALSE(cache.contains(hash));
}

/* One test per key field: same bytes, the field differs -> never shared. */
#define BEVEL_KEY_SPLIT_TEST(NAME, MUTATE) \
  TEST(BevelImageDedupe, KeySplitsOn##NAME) \
  { \
    BevelImageDedupeCache cache; \
    BevelFakeSlots slots; \
    const BevelImageDedupeKey key = bevel_key(); \
    BevelImageDedupeKey other = key; \
    MUTATE; \
    const std::vector<uint8_t> a = bevel_pixels(9); \
    const std::vector<uint8_t> b = bevel_pixels(9); \
    EXPECT_NE(bevel_image_dedupe_hash(key, a.data(), a.size()), \
              bevel_image_dedupe_hash(other, b.data(), b.size())); \
    EXPECT_FALSE(bevel_acquire(cache, slots, key, a, 1).hit); \
    EXPECT_FALSE(bevel_acquire(cache, slots, other, b, 2).hit); \
    EXPECT_EQ(cache.unique_count(), 2u); \
  }

BEVEL_KEY_SPLIT_TEST(Width, other.width = 8)
BEVEL_KEY_SPLIT_TEST(Height, other.height = 8)
BEVEL_KEY_SPLIT_TEST(StorageWidth, other.storage_width = 2)
BEVEL_KEY_SPLIT_TEST(StorageHeight, other.storage_height = 2)
BEVEL_KEY_SPLIT_TEST(Channels, other.channels = 3)
BEVEL_KEY_SPLIT_TEST(DataType, other.data_type = 2)
BEVEL_KEY_SPLIT_TEST(Interpolation, other.interpolation = 1)
BEVEL_KEY_SPLIT_TEST(Extension, other.extension = 1)
BEVEL_KEY_SPLIT_TEST(AlphaType, other.alpha_type = 2)
BEVEL_KEY_SPLIT_TEST(UnassociatedAlpha, other.is_unassociated_alpha = true)
BEVEL_KEY_SPLIT_TEST(IgnoreAlpha, other.ignore_alpha = true)
BEVEL_KEY_SPLIT_TEST(ChannelPacked, other.is_channel_packed = true)
BEVEL_KEY_SPLIT_TEST(CompressibleAsSrgb, other.is_compressible_as_srgb = true)
BEVEL_KEY_SPLIT_TEST(Colorspace, other.colorspace = "Non-Color")

#undef BEVEL_KEY_SPLIT_TEST

TEST(BevelImageDedupe, KeyMismatchUnderEqualHashDoesNotShare)
{
  /* A hash collision across keys (forced): the stored key decides, not the hash. */
  BevelImageDedupeCache cache;
  BevelFakeSlots slots;
  const BevelImageDedupeKey key = bevel_key();
  BevelImageDedupeKey other = key;
  other.interpolation = 3;
  const std::vector<uint8_t> a = bevel_pixels(2);
  const std::vector<uint8_t> b = bevel_pixels(2);
  const BevelImageHash forced = bevel_image_dedupe_hash(key, a.data(), a.size());
  slots.pixels[1] = a.data();
  slots.pixels[2] = b.data();
  EXPECT_FALSE(cache.acquire_or_insert(key, forced, 1, a.size(), a.data(), slots.fn()).hit);
  const BevelDedupeAcquireResult res = cache.acquire_or_insert(
      other, forced, 2, b.size(), b.data(), slots.fn());
  EXPECT_FALSE(res.hit);
  EXPECT_FALSE(res.tracked);
  EXPECT_EQ(res.slot_id, 2u);
}

TEST(BevelImageDedupe, MemcmpGuardRejectsCollision)
{
  /* A forced equal hash with different bytes: no hit, and the second image is not tracked (it
   * keeps and frees its own slot). */
  BevelImageDedupeCache cache;
  BevelFakeSlots slots;
  const BevelImageDedupeKey key = bevel_key();
  const std::vector<uint8_t> a = bevel_pixels(2);
  const std::vector<uint8_t> b = bevel_pixels(77);
  const BevelImageHash forced = bevel_image_dedupe_hash(key, a.data(), a.size());
  slots.pixels[1] = a.data();
  slots.pixels[2] = b.data();
  EXPECT_FALSE(cache.acquire_or_insert(key, forced, 1, a.size(), a.data(), slots.fn()).hit);
  const BevelDedupeAcquireResult res = cache.acquire_or_insert(
      key, forced, 2, b.size(), b.data(), slots.fn());
  EXPECT_FALSE(res.hit);
  EXPECT_FALSE(res.tracked);
  EXPECT_EQ(res.slot_id, 2u);
  EXPECT_EQ(cache.refcount(forced), 1u);
  EXPECT_EQ(cache.deduped_hits(), 0u);
  /* Same with a different byte size. */
  const std::vector<uint8_t> c = bevel_pixels(2, 32);
  slots.pixels[3] = c.data();
  EXPECT_FALSE(cache.acquire_or_insert(key, forced, 3, c.size(), c.data(), slots.fn()).hit);
}

TEST(BevelImageDedupe, NoDedupeWithoutResidentPixels)
{
  BevelImageDedupeCache cache;
  BevelFakeSlots slots;
  const BevelImageDedupeKey key = bevel_key();
  const std::vector<uint8_t> a = bevel_pixels(4);
  const std::vector<uint8_t> b = bevel_pixels(4);
  EXPECT_FALSE(bevel_acquire(cache, slots, key, a, 1).hit);
  /* The resident slot's host buffer is gone. */
  slots.pixels[1] = nullptr;
  const BevelImageHash hash = bevel_image_dedupe_hash(key, b.data(), b.size());
  slots.pixels[2] = b.data();
  const BevelDedupeAcquireResult res = cache.acquire_or_insert(
      key, hash, 2, b.size(), b.data(), slots.fn());
  EXPECT_FALSE(res.hit);
  EXPECT_FALSE(res.tracked);
  EXPECT_EQ(res.slot_id, 2u);
  EXPECT_EQ(cache.refcount(hash), 1u);
  /* A null resident callback: no dedupe either. */
  EXPECT_FALSE(cache.acquire_or_insert(key, hash, 3, b.size(), b.data(), nullptr).hit);
}

TEST(BevelImageDedupe, ParkReleasesRefcount)
{
  /* Owner and duplicate share slot 10. Parking (or freeing) the owner releases its reference
   * only: the slot stays for the duplicate. Parking the duplicate then frees it. */
  BevelImageDedupeCache cache;
  BevelFakeSlots slots;
  const BevelImageDedupeKey key = bevel_key();
  const std::vector<uint8_t> a = bevel_pixels(6);
  const std::vector<uint8_t> b = bevel_pixels(6);
  BevelImageHash owner = bevel_acquire(cache, slots, key, a, 10).tracked ?
                             bevel_image_dedupe_hash(key, a.data(), a.size()) :
                             BevelImageHash{};
  BevelImageHash dup = bevel_acquire(cache, slots, key, b, 11).hit ?
                           bevel_image_dedupe_hash(key, b.data(), b.size()) :
                           BevelImageHash{};
  ASSERT_FALSE(owner.is_zero());
  ASSERT_FALSE(dup.is_zero());

  EXPECT_FALSE(cache.release_for_free(owner));
  EXPECT_TRUE(owner.is_zero()) << "the image forgets its reference";
  EXPECT_EQ(cache.refcount(dup), 1u);
  /* An untracked image (zero hash) always frees its own slot. */
  BevelImageHash untracked;
  EXPECT_TRUE(cache.release_for_free(untracked));
  EXPECT_TRUE(cache.release_for_free(dup));
  EXPECT_EQ(cache.unique_count(), 0u);
  /* The owner reloads after the resume: a fresh entry. */
  slots.pixels[10] = nullptr;
  EXPECT_FALSE(bevel_acquire(cache, slots, key, a, 12).hit);
}

TEST(BevelImageDedupe, ParkedAndKeptShareSlot)
{
  /* A kept image (one the park does not free: VDB-free builtin loaders such as sky) owns slot 20,
   * a parked image shares it. The park releases the parked image's reference only; the kept
   * image's slot stays. The parked image reloads after the resume and shares it again. */
  BevelImageDedupeCache cache;
  BevelFakeSlots slots;
  const BevelImageDedupeKey key = bevel_key();
  const std::vector<uint8_t> kept = bevel_pixels(12);
  const std::vector<uint8_t> parked = bevel_pixels(12);
  const BevelImageHash hash = bevel_image_dedupe_hash(key, kept.data(), kept.size());
  ASSERT_TRUE(bevel_acquire(cache, slots, key, kept, 20).tracked);
  BevelImageHash parked_ref = bevel_acquire(cache, slots, key, parked, 21).hit ? hash :
                                                                                  BevelImageHash{};
  ASSERT_FALSE(parked_ref.is_zero());
  EXPECT_FALSE(cache.release_for_free(parked_ref)) << "the park must not free the kept slot";
  EXPECT_EQ(cache.refcount(hash), 1u);
  const BevelDedupeAcquireResult reload = bevel_acquire(cache, slots, key, parked, 22);
  EXPECT_TRUE(reload.hit);
  EXPECT_EQ(reload.slot_id, 20u);
  EXPECT_EQ(cache.refcount(hash), 2u);
}

TEST(BevelImageDedupe, FailedCompareReleasesItsPin)
{
  /* The comparison pins the entry; a mismatch removes the pin and leaves the count as before. */
  BevelImageDedupeCache cache;
  BevelFakeSlots slots;
  const BevelImageDedupeKey key = bevel_key();
  const std::vector<uint8_t> a = bevel_pixels(2);
  const std::vector<uint8_t> b = bevel_pixels(90);
  const BevelImageHash forced = bevel_image_dedupe_hash(key, a.data(), a.size());
  slots.pixels[1] = a.data();
  slots.pixels[2] = b.data();
  cache.acquire_or_insert(key, forced, 1, a.size(), a.data(), slots.fn());
  const BevelDedupeAcquireResult res = cache.acquire_or_insert(
      key, forced, 2, b.size(), b.data(), slots.fn());
  EXPECT_FALSE(res.hit);
  EXPECT_FALSE(res.free_other_slot);
  EXPECT_EQ(cache.refcount(forced), 1u);
  uint32_t freed = 0;
  EXPECT_TRUE(cache.release(forced, &freed));
  EXPECT_EQ(freed, 1u);
}

TEST(BevelImageDedupe, LastReferenceReleasedWhilePinned)
{
  /* Owner is freed while another image's comparison holds the pin,
   * and the comparison fails: undoing the pin releases the last reference, the entry goes and the
   * caller must free the slot. The comparator runs outside the mutex, so it can release. */
  BevelImageDedupeCache cache;
  BevelFakeSlots slots;
  const BevelImageDedupeKey key = bevel_key();
  const std::vector<uint8_t> a = bevel_pixels(2);
  const std::vector<uint8_t> b = bevel_pixels(2);
  const BevelImageHash hash = bevel_image_dedupe_hash(key, a.data(), a.size());
  slots.pixels[1] = a.data();
  ASSERT_TRUE(cache.acquire_or_insert(key, hash, 1, a.size(), a.data(), slots.fn()).tracked);
  bool owner_freed = false;
  const BevelPixelsEqualFn release_owner_then_differ =
      [&](const void * /*x*/, const void * /*y*/, size_t /*n*/) {
        owner_freed = !cache.release(hash);  /* The pin keeps the entry: not the last. */
        return false;
      };
  slots.pixels[2] = b.data();
  const BevelDedupeAcquireResult res = cache.acquire_or_insert(
      key, hash, 2, b.size(), b.data(), slots.fn(), release_owner_then_differ);
  EXPECT_TRUE(owner_freed);
  EXPECT_FALSE(res.hit);
  EXPECT_FALSE(res.tracked);
  EXPECT_TRUE(res.free_other_slot);
  EXPECT_EQ(res.other_slot_id, 1u);
  EXPECT_FALSE(cache.contains(hash));
}

TEST(BevelImageDedupe, ClearForgetsEverything)
{
  BevelImageDedupeCache cache;
  BevelFakeSlots slots;
  const BevelImageDedupeKey key = bevel_key();
  const std::vector<uint8_t> a = bevel_pixels(8);
  bevel_acquire(cache, slots, key, a, 1);
  bevel_acquire(cache, slots, key, a, 2);
  cache.clear();
  EXPECT_EQ(cache.unique_count(), 0u);
  EXPECT_EQ(cache.deduped_hits(), 0u);
  EXPECT_EQ(cache.deduped_bytes_saved(), 0u);
}

CCL_NAMESPACE_END
