/* SPDX-FileCopyrightText: 2026 Bevel contributors
 *
 * SPDX-License-Identifier: Apache-2.0 */

/* BEVEL: BV-B9-2 begin */
#include "device/bevel_session_arbiter.h"

#include <utility>
#include <vector>

#include "util/log.h"
#include "util/time.h"

CCL_NAMESPACE_BEGIN

BevelSessionArbiter::BevelSessionArbiter(Clock clock) : clock_(std::move(clock)) {}

BevelSessionArbiter &BevelSessionArbiter::instance()
{
  static BevelSessionArbiter arbiter;
  return arbiter;
}

double BevelSessionArbiter::now() const
{
  return clock_ ? clock_() : time_dt();
}

BevelArbiterParkState BevelSessionArbiter::park_state_locked(const Entry &entry) const
{
  BevelArbiterParkState state;
  state.registered = entry.alive;
  state.is_background_f12 = entry.is_background_f12;
  state.is_persistent = entry.is_persistent;
  state.active_rendering = entry.active_rendering;
  state.parked = entry.parked;
  state.idle_since = entry.idle_since;
  return state;
}

bool BevelSessionArbiter::register_session(const BevelArbiterSession &session)
{
  if (session.id == nullptr || !session.discrete_vram) {
    return false;
  }

  bool inserted = false;
  while (true) {
    std::shared_ptr<Entry> existing;
    {
      const std::lock_guard<std::mutex> lock(registry_mutex_);
      auto it = sessions_.find(session.id);
      if (it == sessions_.end()) {
        auto entry = std::make_shared<Entry>();
        entry->id = session.id;
        entry->is_background_f12 = session.is_background_f12;
        entry->is_persistent = session.is_persistent;
        entry->device_ids = session.device_ids;
        entry->park_gpu = session.park_gpu;
        entry->resume_gpu = session.resume_gpu;
        entry->render_job_running = session.render_job_running;
        entry->pending_work = session.pending_work;
        sessions_.emplace(session.id, std::move(entry));
        inserted = true;
        break;
      }
      existing = it->second;
    }

    /* Lock order: op_mutex -> registry_mutex_. */
    const std::lock_guard<std::mutex> op_lock(existing->op_mutex);
    const std::lock_guard<std::mutex> lock(registry_mutex_);
    auto it = sessions_.find(session.id);
    if (it == sessions_.end() || it->second != existing || !existing->alive) {
      continue; /* Unregistered or replaced meanwhile: retry. */
    }
    /* An update keeps the frame state (active, parked, idle time). */
    existing->is_background_f12 = session.is_background_f12;
    existing->is_persistent = session.is_persistent;
    existing->device_ids = session.device_ids;
    existing->park_gpu = session.park_gpu;
    existing->resume_gpu = session.resume_gpu;
    existing->render_job_running = session.render_job_running;
    existing->pending_work = session.pending_work;
    break;
  }

  if (inserted) {
    LOG_INFO << "Bevel arbiter: registered "
             << (session.is_background_f12 ? "F12" : "viewport") << " session";
  }
  /* A rendered viewport starting parks on its first registration, also when it starts paused
   * (its first sync runs before the pause check). Later syncs park
   * through `notify_viewport_active`, which is not called while the viewport is paused. */
  if (inserted && !session.is_background_f12) {
    park_idle_f12_sessions(session.id);
  }
  return inserted;
}

void BevelSessionArbiter::unregister_session(void *id)
{
  if (id == nullptr) {
    return;
  }
  std::shared_ptr<Entry> removed;
  {
    const std::lock_guard<std::mutex> lock(registry_mutex_);
    auto it = sessions_.find(id);
    if (it == sessions_.end()) {
      return;
    }
    removed = std::move(it->second);
    sessions_.erase(it);
    if (deferred_pending_.load() && deferred_requester_ == id) {
      deferred_pending_.store(false); /* Its viewport is gone. */
    }
  }
  /* Waits for an in-flight callback of this session. */
  const std::lock_guard<std::mutex> op_lock(removed->op_mutex);
  {
    const std::lock_guard<std::mutex> lock(registry_mutex_);
    removed->alive = false;
  }
  removed->park_gpu = nullptr;
  removed->resume_gpu = nullptr;
  removed->render_job_running = nullptr;
  removed->pending_work = nullptr;
}

int BevelSessionArbiter::notify_viewport_active(void *viewport_id)
{
  if (viewport_id == nullptr) {
    return 0;
  }
  {
    const std::lock_guard<std::mutex> lock(registry_mutex_);
    auto it = sessions_.find(viewport_id);
    if (it == sessions_.end() || it->second->is_background_f12) {
      return 0;
    }
  }
  return park_idle_f12_sessions(viewport_id);
}

int BevelSessionArbiter::notify_viewport_active_unregistered()
{
  return park_idle_f12_sessions(nullptr);
}

int BevelSessionArbiter::poll_deferred()
{
  if (!deferred_pending_.load()) {
    return 0;
  }
  void *requester = nullptr;
  {
    const std::lock_guard<std::mutex> lock(registry_mutex_);
    if (!deferred_pending_.load() || now() < deferred_deadline_) {
      return 0;
    }
    deferred_pending_.store(false);
    requester = deferred_requester_;
    if (requester != nullptr && sessions_.find(requester) == sessions_.end()) {
      return 0;
    }
  }
  /* Re-checks every rule (and may defer again for another session still inside its grace). */
  return park_idle_f12_sessions(requester);
}

void BevelSessionArbiter::notify_f12_begin(void *f12_id, const bool is_persistent)
{
  if (f12_id == nullptr) {
    return;
  }
  std::shared_ptr<Entry> entry;
  {
    const std::lock_guard<std::mutex> lock(registry_mutex_);
    auto it = sessions_.find(f12_id);
    if (it == sessions_.end()) {
      return;
    }
    entry = it->second;
  }

  /* Lock order: op_mutex -> registry_mutex_. Waits for a park of this session to finish. */
  const std::lock_guard<std::mutex> op_lock(entry->op_mutex);
  bool was_parked = false;
  {
    const std::lock_guard<std::mutex> lock(registry_mutex_);
    if (!entry->alive) {
      return;
    }
    entry->is_persistent = is_persistent;
    entry->active_rendering = true;
    was_parked = entry->parked;
    entry->parked = false;
  }
  if (was_parked && entry->resume_gpu) {
    entry->resume_gpu();
  }
}

void BevelSessionArbiter::notify_f12_idle(void *f12_id, const bool is_persistent)
{
  if (f12_id == nullptr) {
    return;
  }
  const double t = now();
  const std::lock_guard<std::mutex> lock(registry_mutex_);
  auto it = sessions_.find(f12_id);
  if (it == sessions_.end()) {
    return;
  }
  it->second->is_persistent = is_persistent;
  it->second->active_rendering = false;
  it->second->idle_since = t;
}

int BevelSessionArbiter::park_idle_f12_sessions(void *requester_id)
{
  const double t = now();
  std::vector<std::shared_ptr<Entry>> candidates;
  {
    const std::lock_guard<std::mutex> lock(registry_mutex_);
    std::vector<std::string> requester_devices;
    if (requester_id != nullptr) {
      auto it = sessions_.find(requester_id);
      if (it != sessions_.end()) {
        requester_devices = it->second->device_ids;
      }
    }
    for (auto &kv : sessions_) {
      const std::shared_ptr<Entry> &entry = kv.second;
      if (entry->id == requester_id ||
          !bevel_arbiter_shares_device(requester_devices, entry->device_ids))
      {
        continue;
      }
      const BevelArbiterParkState state = park_state_locked(*entry);
      if (bevel_arbiter_can_park(state, t, false, false)) {
        candidates.push_back(entry);
      }
      else if (bevel_arbiter_blocked_by_grace(state, t)) {
        /* Retried by `poll_deferred` once the grace window has passed. */
        const double deadline = state.idle_since + BEVEL_ARBITER_IDLE_GRACE_S;
        if (!deferred_pending_.load() || deadline < deferred_deadline_) {
          deferred_deadline_ = deadline;
        }
        deferred_requester_ = requester_id;
        deferred_pending_.store(true);
      }
    }
  }

  int parked = 0;
  for (const std::shared_ptr<Entry> &entry : candidates) {
    /* Lock order: op_mutex -> registry_mutex_. The callbacks run under op_mutex only: writers of
     * the callbacks hold it, and an unregister waits for it. */
    const std::lock_guard<std::mutex> op_lock(entry->op_mutex);
    {
      const std::lock_guard<std::mutex> lock(registry_mutex_);
      if (!bevel_arbiter_can_park(park_state_locked(*entry), t, false, false)) {
        continue;
      }
    }
    /* The session is idle (not rendering, its render thread does not touch what these read). */
    const bool job_running = entry->render_job_running && entry->render_job_running();
    const bool pending = entry->pending_work && entry->pending_work();
    {
      const std::lock_guard<std::mutex> lock(registry_mutex_);
      if (!bevel_arbiter_can_park(park_state_locked(*entry), t, job_running, pending)) {
        continue;
      }
      entry->parked = true;
    }
    if (entry->park_gpu) {
      entry->park_gpu();
    }
    parked++;
  }
  return parked;
}

bool BevelSessionArbiter::is_registered(void *id) const
{
  if (id == nullptr) {
    return false;
  }
  const std::lock_guard<std::mutex> lock(registry_mutex_);
  return sessions_.find(id) != sessions_.end();
}

bool BevelSessionArbiter::is_parked(void *id) const
{
  if (id == nullptr) {
    return false;
  }
  const std::lock_guard<std::mutex> lock(registry_mutex_);
  auto it = sessions_.find(id);
  return it != sessions_.end() && it->second->parked;
}

size_t BevelSessionArbiter::registered_count() const
{
  const std::lock_guard<std::mutex> lock(registry_mutex_);
  return sessions_.size();
}

size_t BevelSessionArbiter::parked_count() const
{
  const std::lock_guard<std::mutex> lock(registry_mutex_);
  size_t count = 0;
  for (const auto &kv : sessions_) {
    if (kv.second->parked) {
      count++;
    }
  }
  return count;
}

void BevelSessionArbiter::clear()
{
  std::vector<std::shared_ptr<Entry>> removed;
  {
    const std::lock_guard<std::mutex> lock(registry_mutex_);
    removed.reserve(sessions_.size());
    for (auto &kv : sessions_) {
      removed.push_back(std::move(kv.second));
    }
    sessions_.clear();
  }
  for (const std::shared_ptr<Entry> &entry : removed) {
    const std::lock_guard<std::mutex> op_lock(entry->op_mutex);
    {
      const std::lock_guard<std::mutex> lock(registry_mutex_);
      entry->alive = false;
    }
    entry->park_gpu = nullptr;
    entry->resume_gpu = nullptr;
    entry->render_job_running = nullptr;
    entry->pending_work = nullptr;
  }
}

CCL_NAMESPACE_END
/* BEVEL: BV-B9-2 end */
