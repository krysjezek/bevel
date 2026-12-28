/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-P2B-1 -- Pinned host memory (`MEM_FLAG_HOST_PINNED`) lifecycle, fallback, resize,
 * transient free, and stats accounting for `device_memory` / `device_vector`. */

#include <cstdlib>
#include <cstring>
#include <unordered_map>

#include <gtest/gtest.h>

#include "device/device.h"
#include "device/memory.h"
#include "kernel/integrator/state.h"

CCL_NAMESPACE_BEGIN

namespace {

/* Base mock device using `Device`'s default `bevel_host_alloc_pinned()` (returns `nullptr`),
 * tracking every regular `host_alloc` / `host_free` call to assert clean fallback and zero leaks.
 */
class MockFallbackDevice : public Device {
 public:
  MockFallbackDevice(Stats &stats_, Profiler &profiler_)
      : Device(Device::dummy_device(), stats_, profiler_, true)
  {
  }

  BVHLayoutMask get_bvh_layout_mask(const uint64_t /*kernel_features*/) const override
  {
    return 0;
  }

  void const_copy_to(const char * /*name*/, void * /*host*/, const size_t /*size*/) override {}

  void mem_alloc(device_memory & /*mem*/) override {}
  void mem_copy_to(device_memory & /*mem*/) override {}
  void mem_move_to_host(device_memory & /*mem*/) override {}
  void mem_copy_from(device_memory & /*mem*/,
                     const size_t /*y*/,
                     size_t /*w*/,
                     const size_t /*h*/,
                     size_t /*elem*/) override
  {
  }
  void mem_zero(device_memory & /*mem*/) override {}
  void mem_free(device_memory & /*mem*/) override {}

  size_t host_alloc_calls = 0;
  size_t host_free_calls = 0;
  std::unordered_map<void *, size_t> pageable_live;

 protected:
  void *host_alloc(const MemoryType type, const size_t size) override
  {
    host_alloc_calls++;
    void *ptr = Device::host_alloc(type, size);
    if (ptr != nullptr) {
      pageable_live[ptr] = size;
    }
    return ptr;
  }

  void host_free(const MemoryType type, void *host_pointer, const size_t size) override
  {
    host_free_calls++;
    auto it = pageable_live.find(host_pointer);
    EXPECT_NE(it, pageable_live.end()) << "host_free called on non-pageable or unknown pointer";
    if (it != pageable_live.end()) {
      EXPECT_EQ(it->second, size) << "host_free size mismatch";
      pageable_live.erase(it);
    }
    Device::host_free(type, host_pointer, size);
  }
};

/* Mock device with an instrumented pinned host allocator, catching any cross-allocator mismatch
 * (freeing a pinned pointer with `host_free` or vice versa), size mismatch, or leak. */
class MockPinnedDevice : public MockFallbackDevice {
 public:
  MockPinnedDevice(Stats &stats_, Profiler &profiler_) : MockFallbackDevice(stats_, profiler_) {}

  void *bevel_host_alloc_pinned(const size_t size) override
  {
    pinned_alloc_attempts++;
    if (fail_pinned_alloc || size == 0) {
      pinned_alloc_failures++;
      return nullptr;
    }
    void *ptr = std::malloc(size);
    EXPECT_NE(ptr, nullptr);
    if (ptr != nullptr) {
      pinned_alloc_successes++;
      pinned_live[ptr] = size;
    }
    return ptr;
  }

  void bevel_host_free_pinned(void *host_pointer, const size_t size) override
  {
    pinned_free_calls++;
    auto it = pinned_live.find(host_pointer);
    EXPECT_NE(it, pinned_live.end())
        << "bevel_host_free_pinned called on non-pinned or unknown pointer";
    if (it != pinned_live.end()) {
      EXPECT_EQ(it->second, size) << "bevel_host_free_pinned size mismatch";
      pinned_live.erase(it);
    }
    std::free(host_pointer);
  }

  bool fail_pinned_alloc = false;
  size_t pinned_alloc_attempts = 0;
  size_t pinned_alloc_successes = 0;
  size_t pinned_alloc_failures = 0;
  size_t pinned_free_calls = 0;
  std::unordered_map<void *, size_t> pinned_live;
};

}  // namespace

TEST(BevelPinnedQueue, FlagBitDistinct)
{
  EXPECT_EQ(MEM_FLAG_HOST_PINNED, 1u << 2u);
  EXPECT_EQ(MEM_FLAG_HOST_PINNED & MEM_FLAG_NO_HOST_FALLBACK, 0u);
  EXPECT_EQ(MEM_FLAG_HOST_PINNED & MEM_FLAG_PER_DEVICE, 0u);
}

TEST(BevelPinnedQueue, DefaultDeviceFallsBackCleanlyWithZeroLeaks)
{
  Stats stats;
  Profiler profiler;
  MockFallbackDevice device(stats, profiler);

  {
    device_vector<IntegratorQueueCounter> queue_counter(
        &device,
        "integrator_queue_counter",
        MEM_READ_WRITE,
        MEM_FLAG_NO_HOST_FALLBACK | MEM_FLAG_HOST_PINNED);
    device_vector<int> num_queued(
        &device, "num_queued_paths", MEM_READ_WRITE, MEM_FLAG_NO_HOST_FALLBACK | MEM_FLAG_HOST_PINNED);

    queue_counter.alloc(1);
    num_queued.alloc(1);

    ASSERT_NE(queue_counter.data(), nullptr);
    ASSERT_NE(num_queued.data(), nullptr);
    EXPECT_FALSE(queue_counter.bevel_is_host_pinned_allocated());
    EXPECT_FALSE(num_queued.bevel_is_host_pinned_allocated());
    EXPECT_EQ(device.host_alloc_calls, 2u);
    EXPECT_EQ(device.pageable_live.size(), 2u);
    /* Pageable fallback leaves device stats untouched (identical to stock host_alloc). */
    EXPECT_EQ(stats.mem_used, 0u);

    std::memset(queue_counter.data(), 0, sizeof(IntegratorQueueCounter));
    queue_counter.data()->num_queued[0] = 42;
    num_queued.data()[0] = 7;
    EXPECT_EQ(queue_counter.data()->num_queued[0], 42);
    EXPECT_EQ(num_queued.data()[0], 7);
  }

  EXPECT_EQ(device.host_free_calls, 2u);
  EXPECT_TRUE(device.pageable_live.empty());
  EXPECT_EQ(stats.mem_used, 0u);
}

TEST(BevelPinnedQueue, StockFlagDoesNotCallPinnedAllocator)
{
  Stats stats;
  Profiler profiler;
  MockPinnedDevice device(stats, profiler);

  {
    device_vector<IntegratorQueueCounter> queue_counter(
        &device, "integrator_queue_counter", MEM_READ_WRITE, MEM_FLAG_NO_HOST_FALLBACK);
    queue_counter.alloc(1);
    ASSERT_NE(queue_counter.data(), nullptr);
    EXPECT_FALSE(queue_counter.bevel_is_host_pinned_allocated());
    EXPECT_EQ(device.pinned_alloc_attempts, 0u);
    EXPECT_EQ(device.host_alloc_calls, 1u);
    EXPECT_EQ(stats.mem_used, 0u);
  }

  EXPECT_EQ(device.pinned_free_calls, 0u);
  EXPECT_EQ(device.host_free_calls, 1u);
  EXPECT_TRUE(device.pinned_live.empty());
  EXPECT_TRUE(device.pageable_live.empty());
}

TEST(BevelPinnedQueue, PinnedAllocFreeAndStatsLifecycle)
{
  Stats stats;
  Profiler profiler;
  MockPinnedDevice device(stats, profiler);

  {
    device_vector<IntegratorQueueCounter> queue_counter(
        &device,
        "integrator_queue_counter",
        MEM_READ_WRITE,
        MEM_FLAG_NO_HOST_FALLBACK | MEM_FLAG_HOST_PINNED);
    device_vector<int> num_queued(
        &device, "num_queued_paths", MEM_READ_WRITE, MEM_FLAG_NO_HOST_FALLBACK | MEM_FLAG_HOST_PINNED);

    queue_counter.alloc(1);
    num_queued.alloc(1);

    ASSERT_NE(queue_counter.data(), nullptr);
    ASSERT_NE(num_queued.data(), nullptr);
    EXPECT_TRUE(queue_counter.bevel_is_host_pinned_allocated());
    EXPECT_TRUE(num_queued.bevel_is_host_pinned_allocated());
    EXPECT_EQ(device.pinned_alloc_successes, 2u);
    EXPECT_EQ(device.host_alloc_calls, 0u);
    EXPECT_EQ(device.pinned_live.size(), 2u);
    EXPECT_EQ(stats.mem_used, sizeof(IntegratorQueueCounter) + sizeof(int));
    EXPECT_GE(stats.mem_peak, sizeof(IntegratorQueueCounter) + sizeof(int));

    /* Simulate `bevel_free_transient_device_memory()` followed by re-allocation on the next frame. */
    queue_counter.free();
    num_queued.free();

    EXPECT_FALSE(queue_counter.bevel_is_host_pinned_allocated());
    EXPECT_FALSE(num_queued.bevel_is_host_pinned_allocated());
    EXPECT_EQ(device.pinned_free_calls, 2u);
    EXPECT_TRUE(device.pinned_live.empty());
    EXPECT_EQ(stats.mem_used, 0u);

    queue_counter.alloc(1);
    num_queued.alloc(1);
    EXPECT_TRUE(queue_counter.bevel_is_host_pinned_allocated());
    EXPECT_TRUE(num_queued.bevel_is_host_pinned_allocated());
    EXPECT_EQ(device.pinned_alloc_successes, 4u);
    EXPECT_EQ(stats.mem_used, sizeof(IntegratorQueueCounter) + sizeof(int));
  }

  /* Destructor frees both pinned allocations cleanly. */
  EXPECT_EQ(device.pinned_free_calls, 4u);
  EXPECT_EQ(device.host_alloc_calls, 0u);
  EXPECT_EQ(device.host_free_calls, 0u);
  EXPECT_TRUE(device.pinned_live.empty());
  EXPECT_TRUE(device.pageable_live.empty());
  EXPECT_EQ(stats.mem_used, 0u);
}

TEST(BevelPinnedQueue, ResizeAndMixedFallbackLifecycle)
{
  Stats stats;
  Profiler profiler;
  MockPinnedDevice device(stats, profiler);

  {
    device_vector<int> vec(
        &device, "pinned_resize_test", MEM_READ_WRITE, MEM_FLAG_NO_HOST_FALLBACK | MEM_FLAG_HOST_PINNED);

    /* 1. Initial pinned allocation. */
    vec.alloc(4);
    ASSERT_TRUE(vec.bevel_is_host_pinned_allocated());
    for (int i = 0; i < 4; i++) {
      vec[i] = 100 + i;
    }
    EXPECT_EQ(stats.mem_used, 4 * sizeof(int));

    /* 2. Pinned -> pinned grow via `resize()`. */
    vec.resize(8);
    ASSERT_TRUE(vec.bevel_is_host_pinned_allocated());
    EXPECT_EQ(device.pinned_live.size(), 1u);
    EXPECT_EQ(stats.mem_used, 8 * sizeof(int));
    for (int i = 0; i < 4; i++) {
      EXPECT_EQ(vec[i], 100 + i);
    }
    for (int i = 4; i < 8; i++) {
      EXPECT_EQ(vec[i], 0);
    }

    /* 3. Pinned -> pinned grow via `host_only_resize()`. */
    vec.host_only_resize(12);
    ASSERT_TRUE(vec.bevel_is_host_pinned_allocated());
    EXPECT_EQ(device.pinned_live.size(), 1u);
    EXPECT_EQ(stats.mem_used, 12 * sizeof(int));
    for (int i = 0; i < 4; i++) {
      EXPECT_EQ(vec[i], 100 + i);
    }

    /* 4. Pinned -> pageable fallback mid-resize when pinned allocator fails. */
    device.fail_pinned_alloc = true;
    vec.resize(16);
    EXPECT_FALSE(vec.bevel_is_host_pinned_allocated());
    EXPECT_TRUE(device.pinned_live.empty());
    EXPECT_EQ(device.pageable_live.size(), 1u);
    EXPECT_EQ(stats.mem_used, 0u);
    for (int i = 0; i < 4; i++) {
      EXPECT_EQ(vec[i], 100 + i);
    }

    /* 5. Pageable -> pinned recovery when pinned allocator succeeds again. */
    device.fail_pinned_alloc = false;
    vec.resize(6);
    EXPECT_TRUE(vec.bevel_is_host_pinned_allocated());
    EXPECT_EQ(device.pinned_live.size(), 1u);
    EXPECT_TRUE(device.pageable_live.empty());
    EXPECT_EQ(stats.mem_used, 6 * sizeof(int));
    for (int i = 0; i < 4; i++) {
      EXPECT_EQ(vec[i], 100 + i);
    }

    /* 6. Toggle flag off (Bevel -> Stock) + free + re-alloc stays pageable. */
    vec.flags &= ~MEM_FLAG_HOST_PINNED;
    vec.free();
    EXPECT_FALSE(vec.bevel_is_host_pinned_allocated());
    EXPECT_TRUE(device.pinned_live.empty());
    EXPECT_EQ(stats.mem_used, 0u);

    vec.alloc(2);
    EXPECT_FALSE(vec.bevel_is_host_pinned_allocated());
    EXPECT_EQ(device.pageable_live.size(), 1u);
    EXPECT_EQ(stats.mem_used, 0u);
  }

  EXPECT_TRUE(device.pinned_live.empty());
  EXPECT_TRUE(device.pageable_live.empty());
  EXPECT_EQ(stats.mem_used, 0u);
}

CCL_NAMESPACE_END
