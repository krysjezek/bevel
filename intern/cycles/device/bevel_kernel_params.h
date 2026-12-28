/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B10-3 -- Bevel kernel data arrays in the launch parameters of the GPU backends with a
 * Bevel kernel variant (CUDA, OptiX).
 *
 * The stock modules declare `kernel_params` without the Bevel arrays (they are a tail that only
 * the variant declares), so a device records the last pointer it bound to every Bevel array name,
 * whichever module is loaded, and replays the record after a switch into the variant. The record
 * holds the device's own pointer as passed to `const_copy_to`, so it is correct under MultiDevice,
 * which calls every sub-device with that sub-device's pointer. A free binds 0, so no dangling
 * pointer survives while the variant stays loaded. */

#pragma once

#include <cstring>

#include "device/memory.h"

#include "kernel/features.h"

#include "util/map.h"
#include "util/string.h"
#include "util/types.h"

CCL_NAMESPACE_BEGIN

/* Whether `name` is one of the Bevel kernel data arrays (`kernel/bevel_data_arrays.h`). */
inline bool bevel_kernel_array_name(const char *name)
{
  if (name == nullptr) {
    return false;
  }
#define KERNEL_DATA_ARRAY(type, array_name) \
  if (strcmp(name, #array_name) == 0) { \
    return true; \
  }
#define KERNEL_DATA_ARRAY_WRITABLE(type, array_name) KERNEL_DATA_ARRAY(type, array_name)
#include "kernel/bevel_data_arrays.h"
#undef KERNEL_DATA_ARRAY
#undef KERNEL_DATA_ARRAY_WRITABLE
  return false;
}

/* The last pointer a device bound to each Bevel array name. */
class BevelKernelParamsBindings {
 public:
  /* Records a `const_copy_to` of a Bevel array name; 0 (a free) removes the entry. */
  void record(const char *name, const device_ptr ptr)
  {
    if (ptr) {
      bound_[name] = ptr;
    }
    else {
      bound_.erase(name);
    }
  }

  /* The pointers to bind again after a switch into the variant, by name. */
  const map<string, device_ptr> &bound() const
  {
    return bound_;
  }

 private:
  map<string, device_ptr> bound_;
};

CCL_NAMESPACE_END
