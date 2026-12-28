# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Host-side VRAM sampler for the Block 9 gate (BEVEL: BV-B9-0). No Blender dependency.

Runs `nvidia-smi` as a subprocess that writes one CSV line per interval:

    2026/12/12 10:00:00.250, <memory.used MiB>, <memory.total MiB>, <utilization.gpu %>

The sampler runs under a small watchdog (this file's `--watch` mode, Blender's bundled Python): it
stops nvidia-smi when the orchestrator is gone or after `--max-minutes`.

`read_csv` turns the file into rows `{t, used_mb, total_mb, util}` where `t` is the epoch time in
seconds (nvidia-smi prints local time; the bench's frame markers are epoch seconds from the same
clock, so the two align).

    with Sampler("job.gpu.csv", interval_ms=100):
        ...  # the render
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import subprocess

TIMESTAMP_FORMAT = "%Y/%m/%d %H:%M:%S.%f"
QUERY = "timestamp,memory.used,memory.total,utilization.gpu"


def command(interval_ms: int = 100, gpu_index: int = 0) -> list[str]:
    """Query a single GPU (`-i`), defaulting to GPU 0."""
    return ["nvidia-smi", "-i", str(int(gpu_index)), f"--query-gpu={QUERY}",
            "--format=csv,noheader,nounits", "-lms", str(int(interval_ms))]


MAX_MINUTES = 70.0


def watchdog_command(python: str, csv_path: str, interval_ms: int, gpu_index: int, parent_pid: int,
                     max_minutes: float = MAX_MINUTES) -> list[str]:
    return [python, str(Path(__file__).resolve()), "--watch", "--csv", str(csv_path), "--interval",
            str(int(interval_ms)), "--gpu", str(int(gpu_index)), "--parent-pid", str(int(parent_pid)),
            "--max-minutes", str(float(max_minutes))]


def parse_watch_args(argv: list[str]) -> dict:
    out = {"csv": None, "interval": 100, "gpu": 0, "parent_pid": None, "max_minutes": MAX_MINUTES}
    i = 0
    while i < len(argv):
        key = argv[i]
        if key in ("--csv", "--interval", "--gpu", "--parent-pid", "--max-minutes") and i + 1 < len(argv):
            val = argv[i + 1]
            field = key[2:].replace("-", "_")
            out[field] = val if field == "csv" else (float(val) if field == "max_minutes" else int(val))
            i += 1
        i += 1
    return out


def _watch_main(argv: list[str]) -> None:
    import time
    sys_path = Path(__file__).resolve().parent
    import sys as _sys
    if str(sys_path) not in _sys.path:
        _sys.path.insert(0, str(sys_path))
    import bevel_vram_hog as HOG
    a = parse_watch_args(argv)
    start = time.time()
    created = HOG.process_creation_time(a["parent_pid"]) if a["parent_pid"] else None
    with open(a["csv"], "w", encoding="utf-8") as f:
        proc = subprocess.Popen(command(a["interval"], a["gpu"]), stdout=f, stderr=subprocess.DEVNULL)
        try:
            while proc.poll() is None:
                time.sleep(1.0)
                if Path(a["csv"] + ".stop").exists():  # `Sampler.stop`
                    break
                if HOG.should_exit(time.time(), start, a["max_minutes"],
                                   HOG.parent_alive(a["parent_pid"], created)):
                    break
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()


def clear_stop_file(csv_path: Path | str) -> None:
    try:
        Path(str(csv_path) + ".stop").unlink()
    except OSError:
        pass


def kill_tree(proc: subprocess.Popen) -> None:
    """Kills `proc` and its children (Windows: taskkill /T; else its process group)."""
    import sys as _sys
    if _sys.platform == "win32":
        subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
    else:
        import os
        import signal
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except OSError:
            proc.kill()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass


def parse_line(line: str) -> dict | None:
    """One CSV line, or None for anything else (a header, an error line, a cut-off last line). On a
    multi-GPU machine nvidia-smi prints one line per GPU; the caller keeps the first GPU's (the
    gate machines have one)."""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) != 4:
        return None
    try:
        t = datetime.strptime(parts[0], TIMESTAMP_FORMAT).timestamp()
        row = {"t": t, "used_mb": int(parts[1]), "total_mb": int(parts[2])}
    except ValueError:
        return None
    try:
        row["util"] = int(parts[3])
    except ValueError:
        row["util"] = None  # "[Not Supported]": still keep the memory sample.
    return row


def read_csv(path: Path | str) -> list[dict]:
    p = Path(path)
    if not str(path) or not p.is_file():
        return []
    rows = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        row = parse_line(line)
        if row is not None:
            rows.append(row)
    return rows


class Sampler:
    """`nvidia-smi` writing to `csv_path` from `start()` to `stop()` (also a context manager).
    Without nvidia-smi (a CPU-only machine) it does nothing and `available` is False."""

    def __init__(self, csv_path: Path | str, interval_ms: int = 100, gpu_index: int = 0):
        self.csv_path = Path(csv_path)
        self.interval_ms = interval_ms
        self.gpu_index = gpu_index
        self.proc: subprocess.Popen | None = None
        self._file = None
        self.available = False

    def start(self) -> "Sampler":
        """nvidia-smi under the watchdog (this file, `--watch`), bound to this process."""
        import os
        import sys as _sys
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        clear_stop_file(self.csv_path)  # A stale stop file would end the new sampler at once.
        try:
            self.proc = subprocess.Popen(
                watchdog_command(_sys.executable, str(self.csv_path), self.interval_ms, self.gpu_index,
                                 os.getpid()), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                start_new_session=(_sys.platform != "win32"))
            self.available = True
        except OSError:
            self.proc = None
        return self

    def stop(self) -> None:
        """Asks the watchdog to stop nvidia-smi (a stop file: terminating the watchdog would orphan
        nvidia-smi on Windows) and waits for it."""
        if self.proc is not None:
            stop_file = Path(str(self.csv_path) + ".stop")
            stop_file.write_text("stop", encoding="utf-8")
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                kill_tree(self.proc)  # The watchdog and its nvidia-smi.
            self.proc = None
            try:
                stop_file.unlink()
            except OSError:
                pass
        if self._file is not None:
            self._file.close()
            self._file = None

    def __enter__(self) -> "Sampler":
        return self.start()

    def __exit__(self, *_exc) -> None:
        self.stop()


if __name__ == "__main__":
    import sys
    if "--watch" in sys.argv:
        _watch_main(sys.argv[sys.argv.index("--watch") + 1:])
