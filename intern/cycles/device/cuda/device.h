/* SPDX-FileCopyrightText: 2011-2022 Blender Foundation
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

#include "util/string.h"
#include "util/unique_ptr.h"
#include "util/vector.h"

CCL_NAMESPACE_BEGIN

class Device;
class DeviceInfo;
class Profiler;
class Stats;

bool device_cuda_init();

unique_ptr<Device> device_cuda_create(const DeviceInfo &info,
                                      Stats &stats,
                                      Profiler &profiler,
                                      bool headless);

void device_cuda_info(vector<DeviceInfo> &devices);

string device_cuda_capabilities();

/* BEVEL: Phase 5.2 begin */
/* Return the CUDA Driver API version (`major * 1000 + minor * 10`, e.g. 13020) without creating
 * a CUDA context or loading NVRTC. Returns 0 if CUDA is unavailable or disabled at build time. */
int bevel_cuda_driver_version();
/* BEVEL: Phase 5.2 end */

CCL_NAMESPACE_END
