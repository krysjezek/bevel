/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-2 -- Fast Cut-Out Shadows texture-space block grid cache. */

#include "device/bevel_cutout_cache.h"

#include "device/device.h"

#include <tuple>

CCL_NAMESPACE_BEGIN

namespace {

constexpr uint64_t FNV_OFFSET = 0xCBF29CE484222325ull;
constexpr uint64_t FNV_PRIME = 0x100000001B3ull;

uint64_t fnv1a(uint64_t h, const void *data, const size_t size)
{
  const unsigned char *p = static_cast<const unsigned char *>(data);
  for (size_t i = 0; i < size; i++) {
    h ^= p[i];
    h *= FNV_PRIME;
  }
  return h;
}

void hash_device_info(uint64_t &h, const DeviceInfo &info)
{
  const int32_t type = int32_t(info.type);
  h = fnv1a(h, &type, sizeof(type));
  const uint64_t id_len = info.id.size();
  h = fnv1a(h, &id_len, sizeof(id_len));
  if (!info.id.empty()) {
    h = fnv1a(h, info.id.data(), info.id.size());
  }
  if (info.type == DEVICE_MULTI) {
    const uint64_t count = info.multi_devices.size();
    h = fnv1a(h, &count, sizeof(count));
    for (const DeviceInfo &sub : info.multi_devices) {
      hash_device_info(h, sub);
    }
  }
}

}  // namespace

bool BevelCutoutGridKey::operator==(const BevelCutoutGridKey &other) const
{
  return image_load_generation == other.image_load_generation && width == other.width &&
         height == other.height && interpolation == other.interpolation &&
         extension == other.extension && invert == other.invert && alpha_one == other.alpha_one &&
         use_color_luma == other.use_color_luma && block_shift == other.block_shift &&
         verify == other.verify && device_fingerprint == other.device_fingerprint;
}

bool BevelCutoutGridKey::operator<(const BevelCutoutGridKey &other) const
{
  return std::tie(image_load_generation,
                  width,
                  height,
                  interpolation,
                  extension,
                  invert,
                  alpha_one,
                  use_color_luma,
                  block_shift,
                  verify,
                  device_fingerprint) <
         std::tie(other.image_load_generation,
                  other.width,
                  other.height,
                  other.interpolation,
                  other.extension,
                  other.invert,
                  other.alpha_one,
                  other.use_color_luma,
                  other.block_shift,
                  other.verify,
                  other.device_fingerprint);
}

uint64_t bevel_cutout_device_fingerprint(const DeviceInfo &info)
{
  uint64_t h = FNV_OFFSET;
  hash_device_info(h, info);
  return h;
}

uint64_t bevel_cutout_device_fingerprint(const vector<string> &device_ids)
{
  uint64_t h = FNV_OFFSET;
  const uint64_t count = device_ids.size();
  h = fnv1a(h, &count, sizeof(count));
  for (const string &id : device_ids) {
    const uint64_t len = id.size();
    h = fnv1a(h, &len, sizeof(len));
    if (!id.empty()) {
      h = fnv1a(h, id.data(), id.size());
    }
  }
  return h;
}

std::shared_ptr<BevelCutoutGridData> BevelCutoutCache::acquire(
    const BevelCutoutGridKey &key,
    const std::function<std::shared_ptr<BevelCutoutGridData>()> &bake)
{
  {
    const thread_scoped_lock lock(mutex_);
    auto it = entries_.find(key);
    if (it != entries_.end() && it->second.data) {
      it->second.used = true;
      hits_++;
      return it->second.data;
    }
  }

  /* Run the bake outside the mutex so parallel/device work never blocks cache readers. */
  std::shared_ptr<BevelCutoutGridData> data = bake();

  const thread_scoped_lock lock(mutex_);
  bakes_++;
  if (!data) {
    return nullptr;
  }
  Entry &e = entries_[key];
  e.data = data;
  e.used = true;
  return data;
}

void BevelCutoutCache::end_scene_update()
{
  const thread_scoped_lock lock(mutex_);
  for (auto it = entries_.begin(); it != entries_.end();) {
    if (!it->second.used) {
      it = entries_.erase(it);
    }
    else {
      it->second.used = false;
      ++it;
    }
  }
}

void BevelCutoutCache::clear()
{
  const thread_scoped_lock lock(mutex_);
  entries_.clear();
}

size_t BevelCutoutCache::resident_bytes() const
{
  const thread_scoped_lock lock(mutex_);
  size_t bytes = 0;
  for (const auto &e : entries_) {
    if (e.second.data) {
      bytes += e.second.data->bytes();
    }
  }
  return bytes;
}

size_t BevelCutoutCache::size() const
{
  const thread_scoped_lock lock(mutex_);
  return entries_.size();
}

int BevelCutoutCache::bakes_since_reset() const
{
  const thread_scoped_lock lock(mutex_);
  return bakes_;
}

int BevelCutoutCache::hits_since_reset() const
{
  const thread_scoped_lock lock(mutex_);
  return hits_;
}

void BevelCutoutCache::reset_counters()
{
  const thread_scoped_lock lock(mutex_);
  bakes_ = 0;
  hits_ = 0;
}

CCL_NAMESPACE_END
