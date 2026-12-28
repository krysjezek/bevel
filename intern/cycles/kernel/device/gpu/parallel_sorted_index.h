/* SPDX-FileCopyrightText: 2021-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

CCL_NAMESPACE_BEGIN

/* Given an array of states, build an array of indices for which the states
 * are active and sorted by a given key. The prefix sum of the number of active
 * states per key must have already been computed.
 *
 * TODO: there may be ways to optimize this to avoid this many atomic ops? */

#include "kernel/device/gpu/block_sizes.h"
#include "util/atomic.h"

ccl_device_inline void gpu_parallel_sort_bucket_pass_impl(const uint num_states,
                                                          const uint partition_size,
                                                          const uint max_shaders,
                                                          const uint queued_kernel,
#if defined(__KERNEL_METAL__) || defined(__KERNEL_ONEAPI__)
                                                          ccl_gpu_shared int *buckets,
#endif
#ifdef __KERNEL_METAL__
                                                          const ushort local_id,
                                                          const ushort local_size,
                                                          const uint grid_id,
#endif
                                                          ccl_global ushort *d_queued_kernel,
                                                          ccl_global uint *d_shader_sort_key,
                                                          ccl_global int *partition_key_offsets)
{
#ifndef __KERNEL_METAL__
#  ifndef __KERNEL_ONEAPI__
  extern ccl_gpu_shared int buckets[];
#  endif

  const ushort local_id = ccl_gpu_thread_idx_x;
  const ushort local_size = ccl_gpu_block_dim_x;
  const uint grid_id = ccl_gpu_block_idx_x;
#endif

  /* Zero the bucket sizes. */
  for (uint i = local_id; i < max_shaders; i += local_size) {
    atomic_store_local(&buckets[i], 0);
  }

#ifdef __KERNEL_ONEAPI__
  /* NOTE(@nsirgien): For us here only local memory writing (buckets) is important,
   * so faster local barriers can be used. */
  ccl_gpu_local_syncthreads();
#else
  ccl_gpu_syncthreads();
#endif

  /* Determine bucket sizes within the partitions. */

  const uint partition_start = partition_size * uint(grid_id);
  const uint partition_end = min(num_states, partition_start + partition_size);

  for (int state_index = partition_start + uint(local_id); state_index < partition_end;
       state_index += uint(local_size))
  {
    ushort kernel_index = d_queued_kernel[state_index];
    if (kernel_index == queued_kernel) {
      uint key = d_shader_sort_key[state_index] % max_shaders;
#if defined(__KERNEL_CUDA__) && defined(__KERNEL_BEVEL_VARIANT__) && (__CUDA_ARCH__ >= 700)
      /* BEVEL: BV-WAVEFRONT-SLIM begin */
      const unsigned int active_mask = __activemask();
      const unsigned int match_mask = __match_any_sync(active_mask, (unsigned int)key);
      const unsigned int lane_id = (unsigned int)(local_id & 31u);
      const int leader = __ffs((int)match_mask) - 1;
      if ((int)lane_id == leader) {
        atomicAdd(&buckets[key], __popc(match_mask));
      }
      /* BEVEL: BV-WAVEFRONT-SLIM end */
#else
      atomic_fetch_and_add_uint32_shared(&buckets[key], 1);
#endif
    }
  }

#ifdef __KERNEL_ONEAPI__
  /* NOTE(@nsirgien): For us here only local memory writing (buckets) is important,
   * so faster local barriers can be used. */
  ccl_gpu_local_syncthreads();
#else
  ccl_gpu_syncthreads();
#endif

  /* Calculate the partition's local offsets from the prefix sum of bucket sizes. */

#if defined(__KERNEL_CUDA__) && !defined(__KERNEL_OPTIX__) && defined(__KERNEL_BEVEL_VARIANT__) && \
    (__CUDA_ARCH__ >= 700)
  /* BEVEL: BV-WAVEFRONT-ZERO-CONTENTION begin */
  {
    /* Static shared memory is distinct from dynamic `extern __shared__ int buckets[]`. */
    __shared__ int s_warp_totals[32];
    const uint lane_id = uint(local_id) & 31u;
    const uint warp_id = uint(local_id) >> 5u;
    const uint num_warps = (uint(local_size) + 31u) >> 5u;
    ccl_global int *dst_offsets = partition_key_offsets + uint(grid_id) * (max_shaders + 1u);

    int carry = 0;
    for (uint tile_base = 0u; tile_base < max_shaders; tile_base += uint(local_size)) {
      const uint idx = tile_base + uint(local_id);
      const int val = (idx < max_shaders) ? atomic_load_local(&buckets[idx]) : 0;

      /* Warp-level inclusive scan over this tile slice. */
      int scan = val;
      for (int delta = 1; delta < 32; delta <<= 1) {
        const int neighbor = __shfl_up_sync(0xFFFFFFFFu, scan, delta);
        if (lane_id >= uint(delta)) {
          scan += neighbor;
        }
      }

      if (lane_id == 31u) {
        s_warp_totals[warp_id] = scan;
      }
      ccl_gpu_syncthreads();

      /* Warp 0 computes inclusive prefix sum of the per-warp totals. */
      if (warp_id == 0u) {
        int warp_scan = (lane_id < num_warps) ? s_warp_totals[lane_id] : 0;
        for (int delta = 1; delta < 32; delta <<= 1) {
          const int neighbor = __shfl_up_sync(0xFFFFFFFFu, warp_scan, delta);
          if (lane_id >= uint(delta)) {
            warp_scan += neighbor;
          }
        }
        if (lane_id < num_warps) {
          s_warp_totals[lane_id] = warp_scan;
        }
      }
      ccl_gpu_syncthreads();

      const int warp_prefix = (warp_id > 0u) ? s_warp_totals[warp_id - 1u] : 0;
      const int tile_total = s_warp_totals[num_warps - 1u];
      if (idx < max_shaders) {
        dst_offsets[idx] = carry + warp_prefix + (scan - val);
      }
      carry += tile_total;

      if (tile_base + uint(local_size) < max_shaders) {
        ccl_gpu_syncthreads();
      }
    }

    /* Store the number of active states in this partition. */
    if (local_id == 0) {
      dst_offsets[max_shaders] = carry;
    }
  }
  /* BEVEL: BV-WAVEFRONT-ZERO-CONTENTION end */
#else
  if (local_id == 0) {
    int offset = 0;
    for (int i = 0; i < max_shaders; i++) {
      partition_key_offsets[i + uint(grid_id) * (max_shaders + 1)] = offset;
      offset = offset + atomic_load_local(&buckets[i]);
    }

    /* Store the number of active states in this partition. */
    partition_key_offsets[max_shaders + uint(grid_id) * (max_shaders + 1)] = offset;
  }
#endif
}

#ifdef __KERNEL_METAL__

#  define gpu_parallel_sort_bucket_pass(num_states, \
                                        partition_size, \
                                        max_shaders, \
                                        queued_kernel, \
                                        d_queued_kernel, \
                                        d_shader_sort_key, \
                                        partition_key_offsets) \
    gpu_parallel_sort_bucket_pass_impl(num_states, \
                                       partition_size, \
                                       max_shaders, \
                                       queued_kernel, \
                                       (ccl_gpu_shared int *)threadgroup_array, \
                                       metal_local_id, \
                                       metal_local_size, \
                                       metal_grid_id, \
                                       d_queued_kernel, \
                                       d_shader_sort_key, \
                                       partition_key_offsets)

#elif defined(__KERNEL_ONEAPI__)

#  define gpu_parallel_sort_bucket_pass(num_states, \
                                        partition_size, \
                                        max_shaders, \
                                        queued_kernel, \
                                        d_queued_kernel, \
                                        d_shader_sort_key, \
                                        partition_key_offsets) \
    gpu_parallel_sort_bucket_pass_impl(num_states, \
                                       partition_size, \
                                       max_shaders, \
                                       queued_kernel, \
                                       (ccl_gpu_shared int *)threadgroup_array, \
                                       d_queued_kernel, \
                                       d_shader_sort_key, \
                                       partition_key_offsets)

#else

#  define gpu_parallel_sort_bucket_pass gpu_parallel_sort_bucket_pass_impl

#endif

ccl_device_inline void gpu_parallel_sort_write_pass_impl(const uint num_states,
                                                         const uint partition_size,
                                                         const int num_states_limit,
                                                         ccl_global int *indices,
                                                         const uint max_shaders,
                                                         const uint queued_kernel,
#if defined(__KERNEL_METAL__) || defined(__KERNEL_ONEAPI__)
                                                         ccl_gpu_shared int *local_offset,
#endif
#ifdef __KERNEL_METAL__
                                                         const ushort local_id,
                                                         const ushort local_size,
                                                         const uint grid_id,
#endif
                                                         ccl_global ushort *d_queued_kernel,
                                                         ccl_global uint *d_shader_sort_key,
                                                         ccl_global int *partition_key_offsets)
{
#ifndef __KERNEL_METAL__
#  ifndef __KERNEL_ONEAPI__
  extern ccl_gpu_shared int local_offset[];
#  endif

  const ushort local_id = ccl_gpu_thread_idx_x;
  const ushort local_size = ccl_gpu_block_dim_x;
  const uint grid_id = ccl_gpu_block_idx_x;
#endif

  /* Calculate each partition's global offset from the prefix sum of the active state counts per
   * partition. */

#if defined(__KERNEL_CUDA__) && !defined(__KERNEL_OPTIX__) && defined(__KERNEL_BEVEL_VARIANT__) && \
    (__CUDA_ARCH__ >= 700)
  /* BEVEL: BV-WAVEFRONT-ZERO-CONTENTION begin */
  __shared__ int s_partition_offset;
  if (local_id < 32) {
    int sum = 0;
    const uint stride = max_shaders + 1u;
    for (uint i = uint(local_id); i < grid_id; i += 32u) {
      sum += partition_key_offsets[max_shaders + i * stride];
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
      sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
    }
    if (local_id == 0) {
      s_partition_offset = sum;
    }
  }
  ccl_gpu_syncthreads();
  const int partition_offset = s_partition_offset;
  /* BEVEL: BV-WAVEFRONT-ZERO-CONTENTION end */
#else
  int partition_offset = 0;
  for (uint i = 0; i < grid_id; i++) {
    partition_offset += partition_key_offsets[max_shaders + i * (max_shaders + 1)];
  }
#endif

  ccl_global int *key_offsets = partition_key_offsets + grid_id * (max_shaders + 1);
  for (uint i = local_id; i < max_shaders; i += local_size) {
    atomic_store_local(&local_offset[i], key_offsets[i] + partition_offset);
  }

#ifdef __KERNEL_ONEAPI__
  /* NOTE(@nsirgien): For us here only local memory writing (local_offset) is important,
   * so faster local barriers can be used. */
  ccl_gpu_local_syncthreads();
#else
  ccl_gpu_syncthreads();
#endif

  /* Write the sorted active indices. */

  const uint partition_start = partition_size * uint(grid_id);
  const uint partition_end = min(num_states, partition_start + partition_size);

  for (int state_index = partition_start + uint(local_id); state_index < partition_end;
       state_index += uint(local_size))
  {
    ushort kernel_index = d_queued_kernel[state_index];
    if (kernel_index == queued_kernel) {
      uint key = d_shader_sort_key[state_index] % max_shaders;
#if defined(__KERNEL_CUDA__) && defined(__KERNEL_BEVEL_VARIANT__) && (__CUDA_ARCH__ >= 700)
      /* BEVEL: BV-WAVEFRONT-SLIM begin */
      const unsigned int active_mask = __activemask();
      const unsigned int match_mask = __match_any_sync(active_mask, (unsigned int)key);
      const unsigned int lane_id = (unsigned int)(local_id & 31u);
      const int leader = __ffs((int)match_mask) - 1;
      int base = 0;
      if ((int)lane_id == leader) {
        base = atomicAdd(&local_offset[key], __popc(match_mask));
      }
      base = __shfl_sync(match_mask, base, leader);
      const int rank = __popc(match_mask & ((1u << lane_id) - 1u));
      const int index = base + rank;
      /* BEVEL: BV-WAVEFRONT-SLIM end */
#else
      int index = atomic_fetch_and_add_uint32_shared(&local_offset[key], 1);
#endif
      if (index < num_states_limit) {
        indices[index] = state_index;
      }
    }
  }
}

#ifdef __KERNEL_METAL__

#  define gpu_parallel_sort_write_pass(num_states, \
                                       partition_size, \
                                       num_states_limit, \
                                       indices, \
                                       max_shaders, \
                                       queued_kernel, \
                                       d_queued_kernel, \
                                       d_shader_sort_key, \
                                       partition_key_offsets) \
    gpu_parallel_sort_write_pass_impl(num_states, \
                                      partition_size, \
                                      num_states_limit, \
                                      indices, \
                                      max_shaders, \
                                      queued_kernel, \
                                      (ccl_gpu_shared int *)threadgroup_array, \
                                      metal_local_id, \
                                      metal_local_size, \
                                      metal_grid_id, \
                                      d_queued_kernel, \
                                      d_shader_sort_key, \
                                      partition_key_offsets)

#elif defined(__KERNEL_ONEAPI__)

#  define gpu_parallel_sort_write_pass(num_states, \
                                       partition_size, \
                                       num_states_limit, \
                                       indices, \
                                       max_shaders, \
                                       queued_kernel, \
                                       d_queued_kernel, \
                                       d_shader_sort_key, \
                                       partition_key_offsets) \
    gpu_parallel_sort_write_pass_impl(num_states, \
                                      partition_size, \
                                      num_states_limit, \
                                      indices, \
                                      max_shaders, \
                                      queued_kernel, \
                                      (ccl_gpu_shared int *)threadgroup_array, \
                                      d_queued_kernel, \
                                      d_shader_sort_key, \
                                      partition_key_offsets)

#else

#  define gpu_parallel_sort_write_pass gpu_parallel_sort_write_pass_impl

#endif

template<typename GetKeyOp>
__device__ void gpu_parallel_sorted_index_array(const uint state_index,
                                                const uint num_states,
                                                const int num_states_limit,
                                                ccl_global int *indices,
                                                ccl_global int *num_indices,
                                                ccl_global int *key_counter,
                                                ccl_global int *key_prefix_sum,
                                                GetKeyOp get_key_op)
{
  const int key = (state_index < num_states) ? get_key_op(state_index) :
                                               GPU_PARALLEL_SORTED_INDEX_INACTIVE_KEY;

  if (key != GPU_PARALLEL_SORTED_INDEX_INACTIVE_KEY) {
    const uint index = atomic_fetch_and_add_uint32(&key_prefix_sum[key], 1);
    if (index < num_states_limit) {
      /* Assign state index. */
      indices[index] = state_index;
    }
    else {
      /* Can't process this state now, increase the counter again
       * so that it will be handled in another iteration. */
      atomic_fetch_and_add_uint32(&key_counter[key], 1);
    }
  }
}

CCL_NAMESPACE_END
