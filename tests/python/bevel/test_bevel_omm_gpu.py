# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: BV-B10-1
"""Fast Cut-Out Shadows (`scene.cycles.bevel_omm`), GPU tests (label `bevel_gpu`).

Runs against every available GPU device of OPTIX / CUDA (or `--device <TYPE>`):
- On vs Off look-identity (converged mean <= 0.5%, block <= 2%) and low bounce limit parity.
- Device bake verification (`verify_violations == 0`, `verify_dropped_grids == 0`) on GPU.
- `PROBE_OPAQUE` and `PROBE_INVERT` proving the GPU variant kernel path executes.
- Block shifts (`B=2`, `B=4`, `B=8`) on GPU.
- Multi-frame Persistent Data cache hit (`cached_grids > 0`, `baked_grids == 0`).
- Auto-Evict park/resume freeing and cleanly re-baking cutout grids.
- Stock-mode GPU module identity and Bevel variant isolation.

    bevel -b --factory-startup --disable-autoexec --python test_bevel_omm_gpu.py -- [--device OPTIX] [-v]
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import bpy  # noqa: E402
import numpy as np  # noqa: E402

import bevel_metrics as M  # noqa: E402
from test_bevel_omm import (  # noqa: E402
    build,
    cutout_status,
    render,
    run_bake_verify_matrix,
    run_limit_boundary,
    run_look,
    run_probe_invert,
    set_mode,
)

DEVICES: list[str] = []
ARBITER_DEBUG_VALUE = 9191
GRACE_WAIT_S = 2.3


def enable_gpu(scene, device: str) -> bool:
    prefs = bpy.context.preferences.addons['cycles'].preferences
    try:
        prefs.compute_device_type = device
    except TypeError:
        return False
    prefs.get_devices()
    used = False
    for d in prefs.devices:
        d.use = d.type == device
        used |= d.use
    scene.cycles.device = 'GPU'
    return used


def available_devices() -> list[str]:
    out = []
    for dev in DEVICES or ["OPTIX", "CUDA"]:
        scene = bpy.context.scene
        if enable_gpu(scene, dev):
            out.append(dev)
    return out


def _isolated_env(out: Path) -> dict[str, str]:
    env = dict(os.environ)
    for key, sub in (("BLENDER_USER_CONFIG", "config"), ("BLENDER_USER_SCRIPTS", "scripts"),
                     ("BLENDER_USER_EXTENSIONS", "extensions"), ("BLENDER_USER_DATAFILES", "datafiles")):
        d = out / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    return env


def _steps(log: str) -> dict[str, str]:
    out, cur, buf = {}, None, []
    for line in log.splitlines():
        if line.startswith("VARIANT_STEP "):
            if cur is not None:
                out[cur] = "\n".join(buf)
            cur, buf = line.split(" ", 1)[1].strip(), []
        else:
            buf.append(line)
    if cur is not None:
        out[cur] = "\n".join(buf)
    return out


_VARIANT_CHILD = r"""
import sys
sys.path.insert(0, {here!r})
from pathlib import Path
import bpy
from test_bevel_omm import build, cutout_status, render, set_mode
from test_bevel_omm_gpu import enable_gpu

out = Path({out!r})
dev = {dev!r}
scene = build("omm_canopy", 48, 8)
scene.render.threads_mode = 'AUTO'
scene.render.use_persistent_data = True
assert enable_gpu(scene, dev)

def mark(tag):
    print("VARIANT_STEP " + tag, flush=True)

set_mode(scene, 'STOCK', False)
mark("stock")
render(scene, out, "stock")
mark("stock_repeat")
render(scene, out, "stock_repeat")

# BEVEL: Phase 2B -- In Bevel mode on CUDA/OptiX, KERNEL_FEATURE_BEVEL_LAUNCH_BOUNDS always uses
# the Bevel kernel variant; alternate STOCK (stock module) <-> BEVEL (Bevel variant) to exercise
# full module/pipeline switching and kernel_params replay in both directions.
for i, on in enumerate((False, True, False, True)):
    set_mode(scene, 'BEVEL' if on else 'STOCK', on)
    if hasattr(scene.cycles, "bevel_bounded_vndf"):
        scene.cycles.bevel_bounded_vndf = False
    scene.update_tag()
    mark(("on" if on else "off") + str(i))
    render(scene, out, ("on" if on else "off") + str(i))

# Bake in between switches back to stock module.
ground = bpy.data.objects["OmmGround"]
img = bpy.data.images.new("OmmBakeTarget", 16, 16)
nt = ground.data.materials[0].node_tree
node = nt.nodes.new("ShaderNodeTexImage")
node.image = img
nt.nodes.active = node
for ob in scene.objects:
    ob.select_set(False)
ground.select_set(True)
bpy.context.view_layer.objects.active = ground
uv = ground.data.uv_layers.new(name="BakeUV")
uv.uv.foreach_set("vector", [0, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1])
scene.render.use_persistent_data = False
mark("bake")
bpy.ops.object.bake(type='DIFFUSE')
print("BAKE_SUM", sum(img.pixels[:]), flush=True)

scene.render.use_persistent_data = True
set_mode(scene, 'BEVEL', True)
scene.update_tag()
mark("on_after_bake")
render(scene, out, "on_after_bake")

# GPU denoiser must keep the Bevel variant module loaded.
for denoiser in ('OPENIMAGEDENOISE', 'OPTIX') if dev == 'OPTIX' else ('OPENIMAGEDENOISE',):
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = denoiser
    scene.cycles.denoising_use_gpu = True
    scene.update_tag()
    mark("denoise_" + denoiser)
    render(scene, out, "denoise_" + denoiser)
    scene.cycles.use_denoising = False
    scene.update_tag()
    mark("after_denoise_" + denoiser)
    render(scene, out, "after_denoise_" + denoiser)

# Stock after the whole variant session must match the first Stock render at repeat floor.
set_mode(scene, 'STOCK', False)
scene.update_tag()
mark("stock_end")
render(scene, out, "stock_end")
mark("end")
"""


_EVICT_CHILD = r"""
import json
import sys
import time
sys.path.insert(0, {here!r})
from pathlib import Path
import bpy
from test_bevel_omm import build, cutout_status, render, set_mode
from test_bevel_omm_gpu import enable_gpu

out = Path({out!r})
dev = {dev!r}
scene = build("omm_canopy", 48, 8)
scene.render.threads_mode = 'AUTO'
scene.render.use_persistent_data = True
assert enable_gpu(scene, dev)

set_mode(scene, 'BEVEL', True, debug_bevel_cutout_verify=True)
scene.cycles.bevel_pipe_auto_evict = True

render(scene, out, "evict_f1")
s1 = cutout_status()
print("EVICT_S1 " + json.dumps(s1), flush=True)

time.sleep({grace!r})
bpy.ops.cycles.bevel_debug_arbiter_viewport_active()

render(scene, out, "evict_f2")
s2 = cutout_status()
print("EVICT_S2 " + json.dumps(s2), flush=True)
"""


class CutoutGpuTest(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.out = Path(self._td.name)
        self.devices = available_devices()
        if not self.devices:
            self.skipTest("no OPTIX / CUDA device")

    def tearDown(self):
        self._td.cleanup()

    def test_cutout_off_identity_and_stock_gpu(self):
        for dev in self.devices:
            with self.subTest(device=dev):
                scene = build("omm_canopy", 64, 8)
                scene.render.threads_mode = 'AUTO'
                self.assertTrue(enable_gpu(scene, dev))

                set_mode(scene, 'STOCK', False)
                off = render(scene, self.out, f"{dev}_stock")
                off2 = render(scene, self.out, f"{dev}_stock2")
                set_mode(scene, 'STOCK', True, debug_bevel_cutout_mode=1, debug_bevel_cutout_verify=True)
                tick = render(scene, self.out, f"{dev}_stock_tick")
                self.assertGreater(float(np.mean(off[..., :3])), 0.0)
                floor = max(2.0 * M.max_abs(off2, off), 1e-6)
                self.assertLessEqual(M.max_abs(tick, off), floor)
                self.assertEqual(cutout_status()["reason"], "Stock Cycles mode")
                self.assertFalse(cutout_status()["active"])

    def test_cutout_look_identity_probe_and_verify_gpu(self):
        for dev in self.devices:
            with self.subTest(device=dev):
                en = lambda sc, d=dev: enable_gpu(sc, d)
                look_dir = self.out / dev
                pinv_dir = self.out / f"{dev}_pinv"
                look_dir.mkdir(parents=True, exist_ok=True)
                pinv_dir.mkdir(parents=True, exist_ok=True)
                s = run_look(self, "omm_canopy", en, look_dir, res=64, spp=32, probe=True)
                self.assertEqual(s["verify_violations"], 0, s)
                self.assertEqual(s["verify_dropped_grids"], 0, s)
                run_probe_invert(self, en, pinv_dir)

    def test_cutout_bake_verify_matrix_gpu(self):
        for dev in self.devices:
            with self.subTest(device=dev):
                en = lambda sc, d=dev: enable_gpu(sc, d)
                (self.out / f"mat_{dev}").mkdir(parents=True, exist_ok=True)
                run_bake_verify_matrix(self, en, self.out / f"mat_{dev}")

    def test_cutout_limit_boundary_gpu(self):
        for dev in self.devices:
            with self.subTest(device=dev):
                en = lambda sc, d=dev: enable_gpu(sc, d)
                (self.out / f"lim_{dev}").mkdir(parents=True, exist_ok=True)
                run_limit_boundary(self, en, self.out / f"lim_{dev}")

    def test_cutout_block_shifts_gpu(self):
        for dev in self.devices:
            with self.subTest(device=dev):
                scene = build("omm_canopy", 48, 16)
                scene.render.threads_mode = 'AUTO'
                self.assertTrue(enable_gpu(scene, dev))
                for shift in (1, 2, 3):
                    set_mode(scene, 'BEVEL', True, debug_bevel_cutout_block_shift=shift,
                             debug_bevel_cutout_verify=True)
                    render(scene, self.out, f"{dev}_bs{shift}")
                    s = cutout_status()
                    self.assertTrue(s["active"], s)
                    self.assertEqual(s["block_size"], 1 << shift, s)
                    self.assertEqual(s["verify_violations"], 0, s)
                    self.assertGreater(s["known_blocks"], 0, s)

    def test_cutout_persistent_data_cache_hit_gpu(self):
        for dev in self.devices:
            with self.subTest(device=dev):
                scene = build("omm_canopy", 48, 8)
                scene.render.threads_mode = 'AUTO'
                scene.render.use_persistent_data = True
                self.assertTrue(enable_gpu(scene, dev))
                set_mode(scene, 'BEVEL', True, debug_bevel_cutout_verify=True)

                scene.frame_set(1)
                f1 = render(scene, self.out, f"{dev}_pf1")
                s1 = cutout_status()
                self.assertTrue(s1["active"], s1)
                self.assertGreater(s1["baked_grids"], 0, s1)
                self.assertEqual(s1["cached_grids"], 0, s1)
                self.assertEqual(s1["verify_violations"], 0, s1)

                scene.frame_set(2)
                scene.camera.location.z += 0.001
                scene.camera.update_tag()
                f2 = render(scene, self.out, f"{dev}_pf2")
                s2 = cutout_status()
                self.assertTrue(s2["active"], s2)
                self.assertEqual(s2["baked_grids"], 0, s2)
                self.assertGreater(s2["cached_grids"], 0, s2)
                self.assertGreater(float(np.mean(f1[..., :3])), 0.0)
                self.assertGreater(float(np.mean(f2[..., :3])), 0.0)

    def test_cutout_auto_evict_park_and_resume_gpu(self):
        for dev in self.devices:
            with self.subTest(device=dev):
                sub_out = self.out / f"evict_{dev}"
                sub_out.mkdir(parents=True, exist_ok=True)
                script = sub_out / "evict.py"
                script.write_text(
                    _EVICT_CHILD.format(here=str(_HERE), out=str(sub_out), dev=dev, grace=GRACE_WAIT_S),
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [bpy.app.binary_path, "-b", "--factory-startup", "--disable-autoexec",
                     "--debug-value", str(ARBITER_DEBUG_VALUE), "--debug-cycles", "--log-level", "info",
                     "--python-exit-code", "3", "--python", str(script)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                    timeout=900, env=_isolated_env(sub_out),
                )
                self.assertEqual(proc.returncode, 0, proc.stdout[-4000:])
                self.assertIn("Bevel arbiter: parked idle F12 session", proc.stdout)
                self.assertIn("Bevel arbiter: resumed parked F12 session", proc.stdout)

                s1_line = next(l for l in proc.stdout.splitlines() if l.startswith("EVICT_S1 "))
                s2_line = next(l for l in proc.stdout.splitlines() if l.startswith("EVICT_S2 "))
                s1 = json.loads(s1_line.split(" ", 1)[1])
                s2 = json.loads(s2_line.split(" ", 1)[1])
                self.assertTrue(s1["active"], s1)
                self.assertGreater(s1["baked_grids"], 0, s1)
                self.assertEqual(s1["verify_violations"], 0, s1)
                # After park_free clears the cache, resume cleanly re-bakes the grids.
                self.assertTrue(s2["active"], s2)
                self.assertGreater(s2["baked_grids"], 0, s2)
                self.assertEqual(s2["verify_violations"], 0, s2)

                f1 = M.read_rgba(sub_out / "evict_f1.exr")
                f2 = M.read_rgba(sub_out / "evict_f2.exr")
                self.assertLessEqual(M.max_abs(f2, f1), 1e-3, "resumed frame should match pre-park frame")

    def test_cutout_stock_module_identity_and_variant_isolation_gpu(self):
        for dev in self.devices:
            with self.subTest(device=dev):
                sub_out = self.out / f"variant_{dev}"
                sub_out.mkdir(parents=True, exist_ok=True)
                script = sub_out / "variant.py"
                script.write_text(
                    _VARIANT_CHILD.format(here=str(_HERE), out=str(sub_out), dev=dev),
                    encoding="utf-8",
                )
                proc = subprocess.run(
                    [bpy.app.binary_path, "-b", "--factory-startup", "--disable-autoexec",
                     "--debug-cycles", "--log-level", "info",
                     "--python-exit-code", "3", "--python", str(script)],
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                    timeout=1500, env=_isolated_env(sub_out),
                )
                self.assertEqual(proc.returncode, 0, proc.stdout[-4000:])
                steps = _steps(proc.stdout)
                self.assertIn("end", steps, proc.stdout[-4000:])

                cuda_variant = "kernel_bevel_sm_"
                optix_variant = "kernel_optix_bevel.ptx"
                for off_step in ("stock", "off0", "off2"):
                    self.assertNotIn(cuda_variant, steps[off_step], off_step)
                    self.assertNotIn(optix_variant, steps[off_step], off_step)
                for on_step in ("on1", "on3", "on_after_bake"):
                    self.assertIn(cuda_variant, steps[on_step], on_step)
                    if dev == "OPTIX":
                        self.assertIn(optix_variant, steps[on_step], on_step)

                stock_module = "Bevel kernel variant: CUDA module kernel\n"
                self.assertIn(stock_module, steps["off2"] + "\n")
                self.assertIn(stock_module, steps["bake"] + "\n")
                self.assertNotIn("CUDA module kernel_bevel", steps["bake"])
                bake_sum = float(steps["bake"].split("BAKE_SUM ", 1)[1].split()[0])
                self.assertGreater(bake_sum, 16 * 16 * 1.0)

                for k, text in steps.items():
                    self.assertNotIn("kernel_params size mismatch", text, k)
                self.assertRegex(steps["on1"], r"kernel_params (\d+) B \(expected \1 B, stock \d+ B\)")
                if dev == "OPTIX":
                    self.assertIn("Bevel kernel variant: OptiX pipeline bevel", steps["on1"])
                    self.assertIn("Bevel kernel variant: OptiX pipeline stock", steps["off2"])

                for k, text in steps.items():
                    if k.startswith("denoise_"):
                        self.assertIn("request without path tracing keeps CUDA module kernel_bevel",
                                      text, k)
                    if k.startswith("denoise_") or k.startswith("after_denoise_"):
                        self.assertNotIn(stock_module, text + "\n", k)

                stock = M.read_rgba(sub_out / "stock.exr")
                floor = max(2.0 * M.max_abs(M.read_rgba(sub_out / "stock_repeat.exr"), stock), 1e-6)
                self.assertLessEqual(M.max_abs(M.read_rgba(sub_out / "stock_end.exr"), stock), floor)
                off0 = M.read_rgba(sub_out / "off0.exr")
                self.assertLessEqual(M.max_abs(M.read_rgba(sub_out / "off2.exr"), off0), 1e-5)
                on1 = M.read_rgba(sub_out / "on1.exr")
                for name in ("on3", "on_after_bake"):
                    self.assertLessEqual(M.max_abs(M.read_rgba(sub_out / f"{name}.exr"), on1), 1e-4, name)


def main():
    argv = [sys.argv[0]]
    raw = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    i = 0
    while i < len(raw):
        if raw[i] == "--device" and i + 1 < len(raw):
            DEVICES.append(raw[i + 1].upper())
            i += 2
        else:
            argv.append(raw[i])
            i += 1
    unittest.main(argv=argv, exit=True)


if __name__ == "__main__":
    main()
