/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: BV-B1-4 begin */
/* Device-wide free VRAM from NVML, the NVIDIA management library that ships with the driver
 * (`nvml.dll`), loaded at run time from System32 (or the driver's NVSMI folder by absolute path):
 * no SDK, no link dependency, nothing changes when it is missing. Windows only: Linux and TCC
 * already report device-wide memory through `cuMemGetInfo`.
 *
 * Why: under the Windows display driver model (WDDM) `cuMemGetInfo` reports this process's view
 * only (for example, it can still report ~9 GiB free while another process holds 7.6 GB and
 * `nvidia-smi` shows ~1.2 GiB free). The path pool's pressure re-check and
 * the shared VRAM budget need the device-wide figure to see other GPU users. */

#include <cstddef>

#include "util/defines.h"

CCL_NAMESPACE_BEGIN

#ifdef _WIN32
/* Free memory of the GPU at `pci_bus_id` ("0000:01:00.0", as `cuDeviceGetPCIBusId` writes it).
 * False when NVML is not available or does not know the device. Thread-safe. */
bool bevel_nvml_free_memory(const char *pci_bus_id, size_t &free_bytes);
#endif

CCL_NAMESPACE_END
/* BEVEL: BV-B1-4 end */
