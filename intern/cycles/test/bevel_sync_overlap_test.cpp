/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-SYNC-OVERLAP -- Unit tests for:
 * 1. SSE2/scalar `bevel_rgba8_is_opaque_grayscale` & `bevel_rgba8_extract_red_channel`
 * 2. Two-stage 3-slice pre-hash dedupe (`bevel_image_dedupe_quick_hash`, `acquire_or_insert_fast`)
 * 3. LPT largest-mesh-first scheduling (`bevel_lpt_mesh_weight`, `bevel_lpt_order_descending`) */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

#include <gtest/gtest.h>

#include "scene/bevel_image_dedupe.h"

CCL_NAMESPACE_BEGIN

namespace {

bool scalar_rgba8_is_opaque_grayscale(const uint8_t *rgba, const size_t num_pixels)
{
  if (num_pixels == 0) {
    return true;
  }
  if (rgba == nullptr) {
    return false;
  }
  for (size_t i = 0; i < num_pixels; ++i) {
    const uint8_t *px = rgba + i * 4;
    if (px[0] != px[1] || px[0] != px[2] || px[3] != 255) {
      return false;
    }
  }
  return true;
}

BevelImageDedupeKey make_test_key(const int64_t width = 128, const int64_t height = 128)
{
  BevelImageDedupeKey key;
  key.width = width;
  key.height = height;
  key.storage_width = width;
  key.storage_height = height;
  key.channels = 4;
  key.data_type = 1;
  key.interpolation = 0;
  key.extension = 0;
  key.alpha_type = 0;
  key.colorspace = "sRGB";
  return key;
}

std::vector<uint8_t> make_pattern_bytes(const size_t size, const uint8_t seed)
{
  std::vector<uint8_t> data(size);
  for (size_t i = 0; i < size; ++i) {
    data[i] = uint8_t((i * 131u + seed * 17u) & 0xFFu);
  }
  return data;
}

}  // namespace

TEST(BevelSyncOverlap, Rgba8OpaqueGrayscaleMatchesScalarAllSizes)
{
  EXPECT_TRUE(bevel_rgba8_is_opaque_grayscale(nullptr, 0));
  EXPECT_FALSE(bevel_rgba8_is_opaque_grayscale(nullptr, 1));

  /* Exhaustively check sizes 0..1031 on pure opaque grayscale buffers. */
  std::vector<uint8_t> buf;
  for (size_t n = 0; n <= 1031; ++n) {
    buf.resize(n * 4);
    for (size_t i = 0; i < n; ++i) {
      const uint8_t v = uint8_t((i * 37u + n) & 0xFFu);
      buf[i * 4 + 0] = v;
      buf[i * 4 + 1] = v;
      buf[i * 4 + 2] = v;
      buf[i * 4 + 3] = 255;
    }
    EXPECT_EQ(bevel_rgba8_is_opaque_grayscale(buf.data(), n),
              scalar_rgba8_is_opaque_grayscale(buf.data(), n))
        << "size=" << n;
    EXPECT_TRUE(bevel_rgba8_is_opaque_grayscale(buf.data(), n)) << "size=" << n;
  }
}

TEST(BevelSyncOverlap, Rgba8OpaqueGrayscaleDetectsEveryLaneMismatch)
{
  /* Check R!=G, R!=B, A=254, and A=0 at every single pixel lane 0..31 plus tail lanes. */
  const size_t test_sizes[] = {32, 35, 1031};
  for (const size_t num_pixels : test_sizes) {
    std::vector<uint8_t> base(num_pixels * 4);
    for (size_t i = 0; i < num_pixels; ++i) {
      const uint8_t v = uint8_t((i * 19u + 7u) & 0xFFu);
      base[i * 4 + 0] = v;
      base[i * 4 + 1] = v;
      base[i * 4 + 2] = v;
      base[i * 4 + 3] = 255;
    }
    ASSERT_TRUE(bevel_rgba8_is_opaque_grayscale(base.data(), num_pixels));

    const auto check_lane = [&](const size_t lane) {
      /* R != G */
      {
        std::vector<uint8_t> mutated = base;
        mutated[lane * 4 + 1] ^= 1u;
        EXPECT_FALSE(bevel_rgba8_is_opaque_grayscale(mutated.data(), num_pixels))
            << "R!=G size=" << num_pixels << " lane=" << lane;
        EXPECT_EQ(bevel_rgba8_is_opaque_grayscale(mutated.data(), num_pixels),
                  scalar_rgba8_is_opaque_grayscale(mutated.data(), num_pixels));
      }
      /* R != B */
      {
        std::vector<uint8_t> mutated = base;
        mutated[lane * 4 + 2] ^= 1u;
        EXPECT_FALSE(bevel_rgba8_is_opaque_grayscale(mutated.data(), num_pixels))
            << "R!=B size=" << num_pixels << " lane=" << lane;
        EXPECT_EQ(bevel_rgba8_is_opaque_grayscale(mutated.data(), num_pixels),
                  scalar_rgba8_is_opaque_grayscale(mutated.data(), num_pixels));
      }
      /* A == 254 */
      {
        std::vector<uint8_t> mutated = base;
        mutated[lane * 4 + 3] = 254;
        EXPECT_FALSE(bevel_rgba8_is_opaque_grayscale(mutated.data(), num_pixels))
            << "A=254 size=" << num_pixels << " lane=" << lane;
        EXPECT_EQ(bevel_rgba8_is_opaque_grayscale(mutated.data(), num_pixels),
                  scalar_rgba8_is_opaque_grayscale(mutated.data(), num_pixels));
      }
      /* A == 0 */
      {
        std::vector<uint8_t> mutated = base;
        mutated[lane * 4 + 3] = 0;
        EXPECT_FALSE(bevel_rgba8_is_opaque_grayscale(mutated.data(), num_pixels))
            << "A=0 size=" << num_pixels << " lane=" << lane;
        EXPECT_EQ(bevel_rgba8_is_opaque_grayscale(mutated.data(), num_pixels),
                  scalar_rgba8_is_opaque_grayscale(mutated.data(), num_pixels));
      }
    };

    for (size_t lane = 0; lane < 32 && lane < num_pixels; ++lane) {
      check_lane(lane);
    }
    /* Also verify the final 4 tail lanes. */
    for (size_t lane = (num_pixels > 4 ? num_pixels - 4 : 0); lane < num_pixels; ++lane) {
      check_lane(lane);
    }
  }
}

TEST(BevelSyncOverlap, Rgba8ExtractRedChannelBitExactAllSizes)
{
  /* No-op safety on empty/null inputs. */
  bevel_rgba8_extract_red_channel(nullptr, nullptr, 0);

  constexpr uint8_t kSentinel = 0xA5;
  for (size_t n = 0; n <= 1031; ++n) {
    std::vector<uint8_t> rgba(n * 4);
    for (size_t i = 0; i < n; ++i) {
      /* Distinct R, G, B, A bytes so any cross-channel bleed fails immediately. */
      rgba[i * 4 + 0] = uint8_t((i * 53u + n) & 0xFFu);
      rgba[i * 4 + 1] = uint8_t((i * 97u + 13u) & 0xFFu);
      rgba[i * 4 + 2] = uint8_t((i * 193u + 71u) & 0xFFu);
      rgba[i * 4 + 3] = uint8_t((i * 29u + 211u) & 0xFFu);
    }

    std::vector<uint8_t> out(n + 16, kSentinel);
    bevel_rgba8_extract_red_channel(rgba.data(), out.data(), n);

    for (size_t i = 0; i < n; ++i) {
      ASSERT_EQ(out[i], rgba[i * 4]) << "size=" << n << " idx=" << i;
    }
    for (size_t i = n; i < out.size(); ++i) {
      ASSERT_EQ(out[i], kSentinel) << "buffer overrun at size=" << n << " idx=" << i;
    }
  }
}

TEST(BevelSyncOverlap, FastDedupeUniqueImagesSkipEqualFn)
{
  BevelImageDedupeCache cache;
  const BevelImageDedupeKey small_key = make_test_key(16, 16);
  const BevelImageDedupeKey large_key = make_test_key(128, 128);

  const std::vector<uint8_t> small_a = make_pattern_bytes(1024, 1);
  const std::vector<uint8_t> small_b = make_pattern_bytes(1024, 2);
  const std::vector<uint8_t> large_a = make_pattern_bytes(65536, 3);
  const std::vector<uint8_t> large_b = make_pattern_bytes(65536, 4);

  int equal_calls = 0;
  const BevelSlotEqualFn fail_if_called = [&](uint32_t /*slot*/) {
    equal_calls++;
    return true;
  };

  const BevelDedupeAcquireResult r1 = cache.acquire_or_insert_fast(
      small_key, 10, small_a.size(), small_a.data(), fail_if_called);
  const BevelDedupeAcquireResult r2 = cache.acquire_or_insert_fast(
      small_key, 11, small_b.size(), small_b.data(), fail_if_called);
  const BevelDedupeAcquireResult r3 = cache.acquire_or_insert_fast(
      large_key, 12, large_a.size(), large_a.data(), fail_if_called);
  const BevelDedupeAcquireResult r4 = cache.acquire_or_insert_fast(
      large_key, 13, large_b.size(), large_b.data(), fail_if_called);

  EXPECT_EQ(equal_calls, 0);
  EXPECT_TRUE(r1.tracked && !r1.hit && r1.slot_id == 10u && r1.hash.entry_id != 0u);
  EXPECT_TRUE(r2.tracked && !r2.hit && r2.slot_id == 11u && r2.hash.entry_id != 0u);
  EXPECT_TRUE(r3.tracked && !r3.hit && r3.slot_id == 12u && r3.hash.entry_id != 0u);
  EXPECT_TRUE(r4.tracked && !r4.hit && r4.slot_id == 13u && r4.hash.entry_id != 0u);
  EXPECT_EQ(cache.unique_count(), 4u);
  EXPECT_EQ(cache.deduped_hits(), 0u);
}

TEST(BevelSyncOverlap, FastDedupeExactDuplicateHitsAndReleases)
{
  BevelImageDedupeCache cache;
  const BevelImageDedupeKey key = make_test_key(128, 128);
  const std::vector<uint8_t> img_a = make_pattern_bytes(65536, 11);
  const std::vector<uint8_t> img_b = img_a;

  std::unordered_map<uint32_t, const std::vector<uint8_t> *> slots;
  slots[100] = &img_a;
  slots[101] = &img_b;

  int equal_calls = 0;
  auto make_eq = [&](const std::vector<uint8_t> &candidate) -> BevelSlotEqualFn {
    return [&](const uint32_t existing_slot) {
      equal_calls++;
      auto it = slots.find(existing_slot);
      return it != slots.end() && it->second->size() == candidate.size() &&
             std::memcmp(it->second->data(), candidate.data(), candidate.size()) == 0;
    };
  };

  BevelDedupeAcquireResult r1 = cache.acquire_or_insert_fast(
      key, 100, img_a.size(), img_a.data(), make_eq(img_a));
  EXPECT_FALSE(r1.hit);
  EXPECT_TRUE(r1.tracked);
  EXPECT_EQ(equal_calls, 0);

  BevelDedupeAcquireResult r2 = cache.acquire_or_insert_fast(
      key, 101, img_b.size(), img_b.data(), make_eq(img_b));
  EXPECT_TRUE(r2.hit);
  EXPECT_TRUE(r2.tracked);
  EXPECT_EQ(r2.slot_id, 100u);
  EXPECT_EQ(r2.refcount, 2u);
  EXPECT_EQ(r2.hash, r1.hash);
  EXPECT_EQ(equal_calls, 1);
  EXPECT_EQ(cache.unique_count(), 1u);
  EXPECT_EQ(cache.deduped_hits(), 1u);
  EXPECT_EQ(cache.deduped_bytes_saved(), img_b.size());

  BevelImageHash h1 = r1.hash;
  BevelImageHash h2 = r2.hash;
  EXPECT_FALSE(cache.release_for_free(h1));
  EXPECT_TRUE(h1.is_zero());
  EXPECT_EQ(cache.refcount(h2), 1u);
  EXPECT_TRUE(cache.release_for_free(h2));
  EXPECT_TRUE(h2.is_zero());
  EXPECT_EQ(cache.unique_count(), 0u);
}

TEST(BevelSyncOverlap, FastDedupeCollidingQuickHashDistinctImagesReleaseCleanly)
{
  /* Construct two 64 KiB images with identical first 4 KiB, middle 4 KiB, and last 4 KiB slices
   * (guaranteed identical 3-slice quick-hash), differing only in the interior gap at byte 8192. */
  BevelImageDedupeCache cache;
  const BevelImageDedupeKey key = make_test_key(128, 128);
  const std::vector<uint8_t> img_a = make_pattern_bytes(65536, 42);
  std::vector<uint8_t> img_b = img_a;
  img_b[8192] ^= 0xFFu;
  const std::vector<uint8_t> img_b_dup = img_b;

  ASSERT_EQ(bevel_image_dedupe_quick_hash(key, img_a.data(), img_a.size()),
            bevel_image_dedupe_quick_hash(key, img_b.data(), img_b.size()));

  std::unordered_map<uint32_t, const std::vector<uint8_t> *> slots;
  slots[1] = &img_a;
  slots[2] = &img_b;
  slots[3] = &img_b_dup;

  int equal_calls = 0;
  auto make_eq = [&](const std::vector<uint8_t> &candidate) -> BevelSlotEqualFn {
    return [&](const uint32_t existing_slot) {
      equal_calls++;
      auto it = slots.find(existing_slot);
      return it != slots.end() && it->second->size() == candidate.size() &&
             std::memcmp(it->second->data(), candidate.data(), candidate.size()) == 0;
    };
  };

  /* 1. Insert img_a -> slot 1, zero equal_fn calls. */
  BevelDedupeAcquireResult ra = cache.acquire_or_insert_fast(
      key, 1, img_a.size(), img_a.data(), make_eq(img_a));
  ASSERT_TRUE(ra.tracked && !ra.hit && ra.slot_id == 1u);
  EXPECT_EQ(equal_calls, 0);

  /* 2. Insert img_b (same quick_hash, differs at byte 8192) -> rejected against slot 1 via
   * equal_fn, then tracked as its own distinct entry with a unique entry_id. */
  BevelDedupeAcquireResult rb = cache.acquire_or_insert_fast(
      key, 2, img_b.size(), img_b.data(), make_eq(img_b));
  ASSERT_TRUE(rb.tracked && !rb.hit && rb.slot_id == 2u);
  EXPECT_EQ(equal_calls, 1);
  EXPECT_NE(ra.hash.entry_id, rb.hash.entry_id);
  EXPECT_NE(ra.hash, rb.hash);
  EXPECT_EQ(cache.unique_count(), 2u);

  /* 3. Exact duplicate of img_b -> scans slot 1 (false), scans slot 2 (true) -> hits slot 2! */
  BevelDedupeAcquireResult rb2 = cache.acquire_or_insert_fast(
      key, 3, img_b_dup.size(), img_b_dup.data(), make_eq(img_b_dup));
  ASSERT_TRUE(rb2.tracked && rb2.hit && rb2.slot_id == 2u);
  EXPECT_EQ(rb2.refcount, 2u);
  EXPECT_EQ(rb2.hash, rb.hash);
  EXPECT_EQ(cache.unique_count(), 2u);
  EXPECT_EQ(cache.deduped_hits(), 1u);

  /* 4. Releasing colliding entry A frees ONLY slot 1 and leaves entry B untouched. */
  uint32_t freed_slot = 0;
  EXPECT_TRUE(cache.release(ra.hash, &freed_slot));
  EXPECT_EQ(freed_slot, 1u);
  EXPECT_FALSE(cache.contains(ra.hash));
  EXPECT_TRUE(cache.contains(rb.hash));
  EXPECT_EQ(cache.refcount(rb.hash), 2u);
  EXPECT_EQ(cache.unique_count(), 1u);

  /* 5. Releasing both references to entry B frees slot 2 at refcount 0. */
  BevelImageHash hb1 = rb.hash;
  BevelImageHash hb2 = rb2.hash;
  EXPECT_FALSE(cache.release_for_free(hb1));
  EXPECT_EQ(cache.refcount(hb2), 1u);
  EXPECT_TRUE(cache.release(hb2, &freed_slot));
  EXPECT_EQ(freed_slot, 2u);
  EXPECT_EQ(cache.unique_count(), 0u);
}

TEST(BevelSyncOverlap, FastDedupePinBeforeUnlockOwnerFreedDuringCompare)
{
  /* Preserves T1 pin-before-unlock invariant: owner releases while comparator runs outside the
   * mutex and returns false; undoing the pin frees the owner's slot via `free_other_slot`. */
  BevelImageDedupeCache cache;
  const BevelImageDedupeKey key = make_test_key(128, 128);
  const std::vector<uint8_t> img_a = make_pattern_bytes(65536, 7);
  std::vector<uint8_t> img_b = img_a;
  img_b[8192] ^= 0x01u;

  const BevelDedupeAcquireResult ra = cache.acquire_or_insert_fast(
      key, 55, img_a.size(), img_a.data(), [](uint32_t) { return false; });
  ASSERT_TRUE(ra.tracked);

  bool owner_deferred_to_pin = false;
  const BevelDedupeAcquireResult rb = cache.acquire_or_insert_fast(
      key, 56, img_b.size(), img_b.data(), [&](const uint32_t existing_slot) {
        EXPECT_EQ(existing_slot, 55u);
        /* Runs outside `mutex_`, so `release` must not deadlock and must see refcount == 2 -> 1. */
        owner_deferred_to_pin = !cache.release(ra.hash);
        return false;
      });

  EXPECT_TRUE(owner_deferred_to_pin);
  EXPECT_FALSE(rb.hit);
  EXPECT_FALSE(rb.tracked);
  EXPECT_TRUE(rb.free_other_slot);
  EXPECT_EQ(rb.other_slot_id, 55u);
  EXPECT_FALSE(cache.contains(ra.hash));
  EXPECT_EQ(cache.unique_count(), 0u);
}

TEST(BevelSyncOverlap, LptOrderLargestFirstStableNonMutating)
{
  EXPECT_EQ(bevel_lpt_mesh_weight(100, 0), 100u);
  EXPECT_EQ(bevel_lpt_mesh_weight(100, 10), 260u);

  struct FakeMesh {
    int id;
    size_t tris;
    size_t subd_faces;
  };

  /* Empty and single-element edge cases. */
  const std::vector<FakeMesh> empty_in;
  EXPECT_TRUE(bevel_lpt_order_descending(
                  empty_in, [](const FakeMesh &m) { return bevel_lpt_mesh_weight(m.tris, m.subd_faces); })
                  .empty());

  const std::vector<FakeMesh> single_in = {{7, 50, 2}};
  const std::vector<FakeMesh> single_out = bevel_lpt_order_descending(
      single_in, [](const FakeMesh &m) { return bevel_lpt_mesh_weight(m.tris, m.subd_faces); });
  ASSERT_EQ(single_out.size(), 1u);
  EXPECT_EQ(single_out[0].id, 7);

  /* Mixed triangle + subd weights with ties to verify stability and non-mutation. */
  const std::vector<FakeMesh> input = {
      {0, 100, 0},   /* weight 100 */
      {1, 500, 0},   /* weight 500 (tie A) */
      {2, 20, 40},   /* weight 660 (largest: subd heavy) */
      {3, 340, 10},  /* weight 500 (tie B) */
      {4, 100, 0},   /* weight 100 (tie C) */
      {5, 1000, 0},  /* weight 1000 (heaviest overall) */
      {6, 500, 0},   /* weight 500 (tie D) */
  };
  const std::vector<FakeMesh> input_snapshot = input;

  const std::vector<FakeMesh> ordered = bevel_lpt_order_descending(
      input, [](const FakeMesh &m) { return bevel_lpt_mesh_weight(m.tris, m.subd_faces); });

  /* Input array must NEVER be mutated. */
  ASSERT_EQ(input.size(), input_snapshot.size());
  for (size_t i = 0; i < input.size(); ++i) {
    EXPECT_EQ(input[i].id, input_snapshot[i].id);
  }

  /* Expected descending order with strict tie stability: 5 (1000), 2 (660), 1/3/6 (500), 0/4 (100). */
  const std::vector<int> expected_ids = {5, 2, 1, 3, 6, 0, 4};
  ASSERT_EQ(ordered.size(), expected_ids.size());
  for (size_t i = 0; i < expected_ids.size(); ++i) {
    EXPECT_EQ(ordered[i].id, expected_ids[i]) << "position=" << i;
  }
}

CCL_NAMESPACE_END
