/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-2 -- Fast Cut-Out Shadows: thread-safe cache of baked texture-space block grids.
 * Keyed by `(image_load_generation, width, height, interpolation, extension, invert, alpha_one,
 * block_shift, verify, device_fingerprint)`: persistent-data frames and shaders sharing an image
 * reuse one baked grid, while reloaded images get a new load generation and re-bake cleanly.
 * Unused entries are dropped at `end_scene_update()`; `clear()` frees all entries (on
 * `device_free`, Auto-Evict `park_free`, or memory pressure). */

#pragma once

#include <functional>
#include <memory>

#include "util/map.h"
#include "util/string.h"
#include "util/thread.h"
#include "util/types.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class DeviceInfo;

struct BevelCutoutGridKey {
  uint64_t image_load_generation = 0;
  int width = 0;
  int height = 0;
  int interpolation = 0;
  int extension = 0;
  bool invert = false;
  bool alpha_one = false;
  bool use_color_luma = false;
  int block_shift = 2;
  bool verify = false;
  uint64_t device_fingerprint = 0;

  bool operator==(const BevelCutoutGridKey &other) const;
  bool operator<(const BevelCutoutGridKey &other) const;
};

/* Deterministic fingerprint of a device (or multi-device leaf set) for cache isolation. */
uint64_t bevel_cutout_device_fingerprint(const DeviceInfo &info);
uint64_t bevel_cutout_device_fingerprint(const vector<string> &device_ids);

/* Baked conservative 2-bit block grid for one cache key. */
struct BevelCutoutGridData {
  vector<uint> words;
  int width = 0;
  int height = 0;
  int bw = 0;
  int bh = 0;
  int block_shift = 2;
  uint64_t known_blocks = 0;
  uint64_t total_blocks = 0;
  uint64_t violations = 0;
  uint64_t checked = 0;
  uint64_t device_known_unknown_diffs = 0;
  uint64_t device_opaque_transparent_conflicts = 0;
  bool verify_dropped = false;

  size_t bytes() const
  {
    return words.size() * sizeof(uint);
  }
};

class BevelCutoutCache {
 public:
  /* Returns the cached grid for `key`, or invokes `bake()` on a miss. A null return from `bake()`
   * (device failure or memory refusal) is never cached so a subsequent update may retry. */
  std::shared_ptr<BevelCutoutGridData> acquire(
      const BevelCutoutGridKey &key,
      const std::function<std::shared_ptr<BevelCutoutGridData>()> &bake);

  /* Drops entries not acquired during the scene update that just finished, and resets the used
   * mark on surviving entries for the next update. */
  void end_scene_update();

  /* Frees all cached entries (on `device_free`, `park_free`, or memory pressure). */
  void clear();

  size_t resident_bytes() const;
  size_t size() const;

  int bakes_since_reset() const;
  int hits_since_reset() const;
  void reset_counters();

 private:
  struct Entry {
    std::shared_ptr<BevelCutoutGridData> data;
    bool used = false;
  };

  mutable thread_mutex mutex_;
  map<BevelCutoutGridKey, Entry> entries_;
  int bakes_ = 0;
  int hits_ = 0;
};

CCL_NAMESPACE_END
