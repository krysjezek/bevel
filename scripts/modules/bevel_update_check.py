# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Lightweight, zero-telemetry GitHub Releases update checker for Bevel.

- Strictly respects ``bpy.app.online_access`` (never makes network requests
  offline, in ``--background`` mode, or when ``BEVEL_DISABLE_UPDATE_CHECK=1``).
- Performs a single read-only HTTPS GET to GitHub's public Releases API with a
  24-hour local cache in the user's Bevel config directory.
- Sends zero telemetry, machine identifiers, or scene data.
- Validates the returned release URL against an explicit HTTPS allowlist before
  surfacing any download button in the UI.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
import urllib.error
import urllib.parse
import urllib.request  # bevel-security-ok: GitHub Releases update check (respects bpy.app.online_access)

import bpy


DEFAULT_RELEASES_API_URL = "https://api.github.com/repos/krysjezek/bevel/releases/latest"
ALLOWED_GITHUB_PATH_PREFIX = "/krysjezek/bevel/"
ALLOWED_DIRECT_HOSTS: frozenset[str] = frozenset({
    "bevel3d.dev",
    "www.bevel3d.dev",
    "usebevel.com",
    "www.usebevel.com",
})
CACHE_FILENAME = "bevel_update_cache.json"
CACHE_TTL_SECONDS = 24 * 60 * 60
REQUEST_TIMEOUT_SECONDS = 4.0

_SEMVER_RE = re.compile(r"^\s*[vV]?(\d+)\.(\d+)(?:\.(\d+))?\s*$")

_LOCK = threading.Lock()
_STARTED = False
_CACHE_LOADED = False
_LATEST_RELEASE: dict[str, str] | None = None


def parse_version(raw: str | None) -> tuple[int, int, int] | None:
    """Parse a stable release tag like ``v1.1`` or ``1.2.3``.

    Returns ``None`` for empty strings, malformed tags, or prerelease suffixes
    such as ``v1.1.0-rc1``.
    """
    if not isinstance(raw, str):
        return None
    match = _SEMVER_RE.match(raw)
    if match is None:
        return None
    major = int(match.group(1))
    minor = int(match.group(2))
    patch = int(match.group(3)) if match.group(3) is not None else 0
    return (major, minor, patch)


def format_version(version: tuple[int, int, int]) -> str:
    """Format a version tuple concisely for UI labels (e.g. ``1.1`` or ``1.1.2``)."""
    major, minor, patch = version
    if patch == 0:
        return f"{major}.{minor}"
    return f"{major}.{minor}.{patch}"


def current_bevel_version() -> tuple[int, int, int]:
    """Return the running Bevel version as a 3-int tuple."""
    ver = getattr(bpy.app, "bevel_version", None)
    if isinstance(ver, tuple) and len(ver) >= 3:
        try:
            return (int(ver[0]), int(ver[1]), int(ver[2]))
        except (TypeError, ValueError):
            pass
    parsed = parse_version(getattr(bpy.app, "bevel_version_string", "0.1.0"))
    return parsed if parsed is not None else (0, 1, 0)


def is_newer_version(
    candidate: tuple[int, int, int] | None,
    current: tuple[int, int, int] | None = None,
) -> bool:
    """Return True when ``candidate`` is strictly newer than ``current``."""
    if candidate is None:
        return False
    base = current if current is not None else current_bevel_version()
    return candidate > base


def is_allowed_release_url(url: str | None) -> bool:
    """Ensure release download links only point to trusted HTTPS Bevel hosts."""
    if not isinstance(url, str):
        return False
    cleaned = url.strip()
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        return False
    host = parsed.hostname.lower()
    if host == "github.com":
        return parsed.path.startswith(ALLOWED_GITHUB_PATH_PREFIX)
    return host in ALLOWED_DIRECT_HOSTS


def parse_release_payload(payload: Any) -> dict[str, str] | None:
    """Validate a GitHub Releases API JSON object and extract display metadata."""
    if not isinstance(payload, dict):
        return None
    if payload.get("draft") or payload.get("prerelease"):
        return None

    tag = str(payload.get("tag_name") or "").strip()
    parsed = parse_version(tag)
    if parsed is None:
        return None

    url = str(payload.get("html_url") or "").strip()
    if not is_allowed_release_url(url):
        return None

    return {
        "tag": tag,
        "version": format_version(parsed),
        "version_full": f"{parsed[0]}.{parsed[1]}.{parsed[2]}",
        "url": url,
    }


def is_auto_update_preference_enabled() -> bool:
    """Return False if the user turned off automatic Bevel update checks in Preferences."""
    try:
        ctx = getattr(bpy, "context", None)
        prefs = getattr(ctx, "preferences", None) if ctx is not None else None
        addons = getattr(prefs, "addons", None) if prefs is not None else None
        cycles_addon = addons.get("cycles") if addons is not None else None
        cycles_prefs = getattr(cycles_addon, "preferences", None) if cycles_addon is not None else None
        if cycles_prefs is not None and hasattr(cycles_prefs, "bevel_auto_update_check"):
            return bool(cycles_prefs.bevel_auto_update_check)
    except Exception:
        pass
    return True


def is_update_check_allowed(*, manual: bool = False) -> bool:
    """Check whether Bevel is permitted to make an update check request."""
    if os.environ.get("BEVEL_DISABLE_UPDATE_CHECK") == "1":
        return False
    if not getattr(bpy.app, "online_access", False):
        return False
    if not manual and not is_auto_update_preference_enabled():
        return False
    if not manual and getattr(bpy.app, "background", False):
        return False
    return True


def get_api_url() -> str:
    """Return the HTTPS endpoint used for release checks."""
    override = os.environ.get("BEVEL_UPDATE_CHECK_URL", "").strip()
    if override.startswith("https://"):
        return override
    return DEFAULT_RELEASES_API_URL


def get_cache_path() -> Path | None:
    """Return the local 24h update cache path inside Bevel's config directory."""
    try:
        config_dir = bpy.utils.user_resource('CONFIG', create=False)
    except Exception:
        return None
    if not config_dir:
        return None
    return Path(config_dir) / CACHE_FILENAME


def _read_cache(
    cache_path: Path | None = None,
    now: float | None = None,
) -> tuple[bool, dict[str, str] | None]:
    """Read cached release info.

    Returns ``(is_fresh, release_dict_or_none)``.
    """
    path = cache_path if cache_path is not None else get_cache_path()
    if path is None or not path.is_file():
        return (False, None)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return (False, None)
    if not isinstance(raw, dict):
        return (False, None)

    checked_at = raw.get("checked_at")
    if not isinstance(checked_at, (int, float)):
        return (False, None)

    ts = time.time() if now is None else now
    age = ts - float(checked_at)
    if age < 0.0 or age >= CACHE_TTL_SECONDS:
        return (False, None)

    release = raw.get("release")
    if release is None:
        return (True, None)
    if not isinstance(release, dict):
        return (False, None)

    tag = release.get("tag")
    url = release.get("url")
    parsed = parse_version(tag if isinstance(tag, str) else None)
    if parsed is None or not is_allowed_release_url(url if isinstance(url, str) else None):
        return (False, None)

    return (
        True,
        {
            "tag": str(tag).strip(),
            "version": format_version(parsed),
            "version_full": f"{parsed[0]}.{parsed[1]}.{parsed[2]}",
            "url": str(url).strip(),
        },
    )


def _write_cache(
    release: dict[str, str] | None,
    cache_path: Path | None = None,
    now: float | None = None,
) -> None:
    """Persist the latest check timestamp and release metadata atomically."""
    path = cache_path if cache_path is not None else get_cache_path()
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "checked_at": time.time() if now is None else float(now),
            "release": release,
        }
        tmp_path = path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        pass


def _fetch_latest_release_json(url: str | None = None) -> tuple[str, Any]:
    """Fetch JSON from GitHub Releases API.

    Returns ``("ok", parsed_json)``, ``("not_found", None)``, or ``("error", None)``.
    """
    target_url = url if url is not None else get_api_url()
    if not target_url.startswith("https://"):
        return ("error", None)

    ver_str = getattr(bpy.app, "bevel_version_string", "0.1.0")
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": f"Bevel/{ver_str}",
    }
    req = urllib.request.Request(target_url, headers=headers)  # bevel-security-ok: GitHub Releases update check (respects bpy.app.online_access)
    try:
        with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_SECONDS) as resp:  # bevel-security-ok: GitHub Releases update check (respects bpy.app.online_access)
            body = resp.read(65536)
        return ("ok", json.loads(body.decode("utf-8", errors="replace")))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return ("not_found", None)
        return ("error", None)
    except Exception:
        return ("error", None)


def _tag_ui_redraw() -> None:
    """Tag visible windows/areas for redraw from the main thread via timer."""
    try:
        wm = bpy.context.window_manager
        if wm is None:
            return None
        for window in wm.windows:
            screen = getattr(window, "screen", None)
            if screen is None:
                continue
            for area in screen.areas:
                area.tag_redraw()
    except Exception:
        pass
    return None


def _schedule_ui_redraw() -> None:
    """Schedule a safe main-thread UI redraw if ``bpy.app.timers`` is available."""
    try:
        if not getattr(bpy.app, "background", False):
            bpy.app.timers.register(_tag_ui_redraw, first_interval=0.1)
    except Exception:
        pass


def _ensure_cache_loaded() -> None:
    global _CACHE_LOADED, _LATEST_RELEASE
    with _LOCK:
        if _CACHE_LOADED:
            return
        _CACHE_LOADED = True
    is_fresh, cached_release = _read_cache()
    if is_fresh:
        with _LOCK:
            _LATEST_RELEASE = cached_release


def get_available_update() -> dict[str, str] | None:
    """Return metadata for a newer Bevel release, or ``None`` if up to date."""
    if os.environ.get("BEVEL_DISABLE_UPDATE_CHECK") == "1":
        return None
    if not is_auto_update_preference_enabled():
        return None
    _ensure_cache_loaded()
    with _LOCK:
        release = dict(_LATEST_RELEASE) if _LATEST_RELEASE is not None else None
    if release is None:
        return None
    parsed = parse_version(release.get("tag"))
    if not is_newer_version(parsed):
        return None
    if not is_allowed_release_url(release.get("url")):
        return None
    return release


def _background_worker() -> None:
    global _LATEST_RELEASE
    status, payload = _fetch_latest_release_json()
    if status != "ok":
        return
    release = parse_release_payload(payload)
    if release is None:
        return
    _write_cache(release)
    with _LOCK:
        _LATEST_RELEASE = release
    if is_newer_version(parse_version(release["tag"])):
        _schedule_ui_redraw()


def start_background_check() -> bool:
    """Kick off a non-blocking update check once per session if allowed and stale.

    Returns ``True`` if a background fetch thread was started, ``False`` otherwise.
    """
    global _STARTED, _CACHE_LOADED, _LATEST_RELEASE
    if not is_update_check_allowed(manual=False):
        return False

    with _LOCK:
        if _STARTED:
            return False
        _STARTED = True

    is_fresh, cached_release = _read_cache()
    if is_fresh:
        with _LOCK:
            _CACHE_LOADED = True
            _LATEST_RELEASE = cached_release
        return False

    with _LOCK:
        _CACHE_LOADED = True

    thread = threading.Thread(
        target=_background_worker,
        name="BevelUpdateCheck",
        daemon=True,
    )
    thread.start()
    return True


def check_now_sync() -> tuple[str, dict[str, str] | None]:
    """Perform an immediate update check (for the manual ``Check for Updates`` button).

    Returns ``(status, release_or_none)`` where ``status`` is one of:
    ``"offline"``, ``"disabled"``, ``"update_available"``, ``"up_to_date"``, ``"error"``.
    """
    global _CACHE_LOADED, _LATEST_RELEASE
    if os.environ.get("BEVEL_DISABLE_UPDATE_CHECK") == "1":
        return ("disabled", None)
    if not getattr(bpy.app, "online_access", False):
        return ("offline", None)

    status, payload = _fetch_latest_release_json()
    if status != "ok":
        return ("error", None)

    release = parse_release_payload(payload)
    if release is None:
        return ("error", None)
    _write_cache(release)
    with _LOCK:
        _CACHE_LOADED = True
        _LATEST_RELEASE = release

    if is_newer_version(parse_version(release["tag"])):
        _schedule_ui_redraw()
        return ("update_available", release)
    return ("up_to_date", release)


def _reset_state_for_tests() -> None:
    """Reset in-memory checker state (intended for unit tests only)."""
    global _STARTED, _CACHE_LOADED, _LATEST_RELEASE
    with _LOCK:
        _STARTED = False
        _CACHE_LOADED = False
        _LATEST_RELEASE = None
