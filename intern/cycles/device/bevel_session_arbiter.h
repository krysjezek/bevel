/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

#pragma once

/* BEVEL: BV-B9-2 begin */
/* F12 / rendered-viewport auto-evict (Block 9 Part 2, `bevel_pipe_auto_evict`).
 *
 * An F12 session kept by Persistent Data holds its scene on the GPU while idle. When a rendered
 * viewport becomes active on a discrete-VRAM device, the arbiter parks the idle F12 session (the
 * Blender glue frees its scene device data and transient buffers, keeps the denoiser and the CPU
 * scene), and the next F12 frame resumes it (re-upload). Only discrete VRAM registers
 * (`bevel_pipe_is_discrete_vram`): Metal, CPU, HIP and oneAPI never do.
 *
 * Park eligibility is the pure `bevel_arbiter_can_park`. The render job and the pending work are
 * callbacks of the registered session, evaluated only once the cheap state rules pass.
 *
 * Lock safety: `registry_mutex_` is never held while a callback runs. Every entry carries its own
 * `op_mutex` and `alive` flag; lock order is always op_mutex -> registry_mutex_. Callbacks run under
 * the entry's op_mutex, so `unregister_session()` blocks until an in-flight callback returns, and
 * no callback reaches a session after it unregistered.
 *
 * Thread rule: every call that can park (`register_session` of a viewport,
 * `notify_viewport_active`, `notify_viewport_active_unregistered`, `poll_deferred`) must come from
 * Blender's main thread (the viewport's `view_update` / `view_draw` and the debug operator). The
 * park / F12 race is safe only because of that: the main thread cannot start an F12 render job
 * between the `G.is_rendering` check and `park_gpu`, while the F12 session's `reset_session` and
 * `sync_data` run without the scene mutex. A caller on another thread would have to take the F12
 * render lock first. The park itself is synchronous: freeing a large scene is one UI hitch. */

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "device/device.h"

CCL_NAMESPACE_BEGIN

/* An F12 session must have been idle this long before a viewport may park it (a Ctrl+F12 animation
 * or a quick re-render reuses it before that). */
inline constexpr double BEVEL_ARBITER_IDLE_GRACE_S = 2.0;

/* The arbiter's view of one registered session, for the eligibility rule. */
struct BevelArbiterParkState {
  bool registered = false;
  bool is_background_f12 = false;
  bool is_persistent = false;
  bool active_rendering = false;
  bool parked = false;
  /* Clock time the last frame finished (`notify_f12_idle`); negative before the first one. */
  double idle_since = -1.0;
};

/* True when an F12 session may be parked now: registered, background F12, Persistent Data, not
 * rendering, not parked, has finished a frame and been idle for >= `BEVEL_ARBITER_IDLE_GRACE_S`,
 * no render job running (`G.is_rendering`: covers the gaps between frames of an animation) and no
 * pending work (in-memory frames, a temporal bake/replay run mid-way). */
inline bool bevel_arbiter_can_park(const BevelArbiterParkState &entry,
                                   const double now,
                                   const bool render_job_running,
                                   const bool pending_work)
{
  if (!entry.registered || !entry.is_background_f12 || !entry.is_persistent ||
      entry.active_rendering || entry.parked || entry.idle_since < 0.0)
  {
    return false;
  }
  if (now - entry.idle_since < BEVEL_ARBITER_IDLE_GRACE_S) {
    return false;
  }
  return !render_job_running && !pending_work;
}

/* True when the grace alone refuses the park now (every other state rule passes): the park is
 * retried once the grace has passed (`BevelSessionArbiter::poll_deferred`). */
inline bool bevel_arbiter_blocked_by_grace(const BevelArbiterParkState &entry, const double now)
{
  return entry.registered && entry.is_background_f12 && entry.is_persistent &&
         !entry.active_rendering && !entry.parked && entry.idle_since >= 0.0 &&
         now - entry.idle_since < BEVEL_ARBITER_IDLE_GRACE_S;
}

/* The physical card of a device id: OptiX ids are the CUDA id (name and PCI address) plus
 * "_OptiX", so a CUDA and an OptiX session on one card match. */
inline std::string bevel_arbiter_physical_id(const std::string &id)
{
  static const std::string optix_suffix = "_OptiX";
  if (id.size() > optix_suffix.size() &&
      id.compare(id.size() - optix_suffix.size(), optix_suffix.size(), optix_suffix) == 0)
  {
    return id.substr(0, id.size() - optix_suffix.size());
  }
  return id;
}

/* The physical GPUs of a device: its card, or for a multi-device the cards of its non-CPU
 * sub-devices. */
inline std::vector<std::string> bevel_arbiter_device_ids(const DeviceInfo &info)
{
  std::vector<std::string> ids;
  if (info.type == DEVICE_MULTI) {
    for (const DeviceInfo &sub : info.multi_devices) {
      if (sub.type != DEVICE_CPU) {
        ids.push_back(bevel_arbiter_physical_id(sub.id));
      }
    }
  }
  else if (info.type != DEVICE_CPU) {
    ids.push_back(bevel_arbiter_physical_id(info.id));
  }
  return ids;
}

/* A viewport parks only F12 sessions that share one of its GPUs. An empty list is
 * unknown (the debug viewport) and shares with everything. */
inline bool bevel_arbiter_shares_device(const std::vector<std::string> &a,
                                        const std::vector<std::string> &b)
{
  if (a.empty() || b.empty()) {
    return true;
  }
  for (const std::string &id : a) {
    if (std::find(b.begin(), b.end(), id) != b.end()) {
      return true;
    }
  }
  return false;
}

/* A Blender session registers with the arbiter only with the switch on (`bevel_pipe_settings`:
 * off in Stock mode), outside material previews and on discrete VRAM. */
inline bool bevel_arbiter_should_register(const bool auto_evict,
                                          const bool is_preview,
                                          const bool discrete_vram)
{
  return auto_evict && !is_preview && discrete_vram;
}

/* Registration descriptor. */
struct BevelArbiterSession {
  void *id = nullptr;
  /* `bevel_pipe_is_discrete_vram(device info)`; false: not registered. */
  bool discrete_vram = false;
  /* Final render (F12) session; false: a rendered viewport. */
  bool is_background_f12 = false;
  bool is_persistent = false;
  /* `bevel_arbiter_device_ids` of the session's device. */
  std::vector<std::string> device_ids;
  std::function<void()> park_gpu;
  std::function<void()> resume_gpu;
  /* nullptr reads as false. */
  std::function<bool()> render_job_running;
  std::function<bool()> pending_work;
};

class BevelSessionArbiter {
 public:
  using Clock = std::function<double()>;

  /* `clock` in seconds; nullptr: `time_dt()`. */
  explicit BevelSessionArbiter(Clock clock = nullptr);
  ~BevelSessionArbiter() = default;

  BevelSessionArbiter(const BevelSessionArbiter &) = delete;
  BevelSessionArbiter &operator=(const BevelSessionArbiter &) = delete;

  /* The process-wide arbiter. */
  static BevelSessionArbiter &instance();

  /* Registers `session`, or updates a registered one (kind, Persistent Data, callbacks; its frame
   * state is kept). True only for a new registration. Not discrete VRAM or no id: nothing.
   * A viewport registering for the first time parks the idle F12 sessions. */
  bool register_session(const BevelArbiterSession &session);

  /* Unregisters `id`, waiting for an in-flight park/resume of it to return. */
  void unregister_session(void *id);

  /* A registered viewport synchronizes: parks the parkable F12 sessions. Returns how many. */
  int notify_viewport_active(void *viewport_id);
  /* As a rendered viewport becoming active, for the debug operator
   * `cycles.bevel_debug_arbiter_viewport_active` (no viewport registers). Returns how many. */
  int notify_viewport_active_unregistered();
  /* A registered viewport redraws (`view_draw`): when an earlier park was refused only by the
   * grace and the grace has now passed, parks for that viewport. One atomic load otherwise.
   * Returns how many it parked. */
  int poll_deferred();

  /* An F12 session begins a frame: active, and resumed when it was parked. */
  void notify_f12_begin(void *f12_id, bool is_persistent);
  /* An F12 session finished a frame: idle from now. */
  void notify_f12_idle(void *f12_id, bool is_persistent);

  bool is_registered(void *id) const;
  bool is_parked(void *id) const;
  size_t registered_count() const;
  size_t parked_count() const;

  /* Unregisters everything (tests). */
  void clear();

 private:
  struct Entry {
    void *id = nullptr;
    bool is_background_f12 = false;
    bool is_persistent = false;
    std::vector<std::string> device_ids;
    bool active_rendering = false;
    bool parked = false;
    double idle_since = -1.0;
    std::function<void()> park_gpu;
    std::function<void()> resume_gpu;
    std::function<bool()> render_job_running;
    std::function<bool()> pending_work;

    std::mutex op_mutex;
    bool alive = true;
  };

  BevelArbiterParkState park_state_locked(const Entry &entry) const;
  int park_idle_f12_sessions(void *requester_id);
  double now() const;

  Clock clock_;
  mutable std::mutex registry_mutex_;
  std::unordered_map<void *, std::shared_ptr<Entry>> sessions_;
  /* A park refused only by the grace window: the earliest deadline and the viewport it was
   * for (nullptr: the debug viewport). Guarded by `registry_mutex_`; `deferred_pending_` is the
   * lock-free fast path of `poll_deferred`. */
  std::atomic<bool> deferred_pending_{false};
  double deferred_deadline_ = 0.0;
  void *deferred_requester_ = nullptr;
};

CCL_NAMESPACE_END
/* BEVEL: BV-B9-2 end */
