/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: BV-B1-4 begin */
/* Device-layer helpers for the Bevel VRAM decisions, so device code does not include integrator
 * headers for them. */

#include <cstddef>

#include "util/types.h"

CCL_NAMESPACE_BEGIN

/* Free device memory for the Bevel VRAM decisions: the driver's per-process figure
 * (`cuMemGetInfo`), or the device-wide one (NVML) when known and smaller. Under WDDM the
 * per-process figure does not see other processes' allocations. */
inline size_t bevel_device_free_bytes(const size_t process_free,
                                      const bool have_device_wide,
                                      const size_t device_wide_free)
{
  return (have_device_wide && device_wide_free < process_free) ? device_wide_free : process_free;
}

CCL_NAMESPACE_END
/* BEVEL: BV-B1-4 end */
