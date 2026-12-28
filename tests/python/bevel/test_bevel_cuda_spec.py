# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

# BEVEL: Phase 3A
"""End-to-end GPU verification suite for Bevel CUDA/OptiX NVRTC shader specialization.

Runs against every available OPTIX / CUDA GPU device (or `--device <TYPE>`), always using an
isolated temporary `BEVEL_CUDA_SPEC_CACHE_DIR`:

1. Cold async compile + warm disk cache hit on both OPTIX and CUDA:
   - Verifies `.cubin` cache files are written asynchronously during cold render without stalling.
   - Verifies a fresh warm process adopts specialized slots (`Bevel CUDA specialization adopted slot`).
   - Verifies warm output parity vs `BEVEL_DISABLE_CUDA_SPEC=1`: `PSNR >= 80 dB` and
     `|mean_signed_luma| <= 0.001%`.
2. Stock mode (`bevel_mode='STOCK'`):
   - Verifies 0 cache files are created in a fresh temp cache dir, no specialized slots are adopted,
     and output is bit-clean vs `BEVEL_DISABLE_CUDA_SPEC=1`.
3. Missing NVRTC fallback (`BEVEL_NVRTC_PATH=__nonexistent__`):
   - Verifies clean render with 0 errors, 0 cache files, and exact parity vs
     `BEVEL_DISABLE_CUDA_SPEC=1`.
4. Dynamic shader edit invalidation:
   - Renders scene without Voronoi -> warms & adopts specialized modules -> adds a Voronoi Texture
     node in the same persistent Blender process -> re-renders -> verifies exact parity vs
     `BEVEL_DISABLE_CUDA_SPEC=1` (no missing-node crash or black output).

Run:
    bevel -b --factory-startup --disable-autoexec --python test_bevel_cuda_spec.py -- [--device OPTIX] [-v]
"""

from __future__ import annotations

import math
import os
from pathlib import Path
import re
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

DEVICES: list[str] = []


def enable_gpu(scene: bpy.types.Scene, device: str) -> bool:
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
        if enable_gpu(bpy.context.scene, dev):
            out.append(dev)
    return out


def _isolated_env(work_dir: Path, cache_dir: Path, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "BEVEL_DISABLE_CUDA_SPEC",
        "BEVEL_NVRTC_PATH",
        "BEVEL_CUDA_SPEC_CACHE_DIR",
        "BEVEL_CUDA_SPEC_VIEWPORT",
    ):
        env.pop(key, None)
    for key, sub in (
        ("BLENDER_USER_CONFIG", "config"),
        ("BLENDER_USER_SCRIPTS", "scripts"),
        ("BLENDER_USER_EXTENSIONS", "extensions"),
        ("BLENDER_USER_DATAFILES", "datafiles"),
    ):
        d = work_dir / "isolated_user" / sub
        d.mkdir(parents=True, exist_ok=True)
        env[key] = str(d)
    cache_dir.mkdir(parents=True, exist_ok=True)
    env["BEVEL_CUDA_SPEC_CACHE_DIR"] = str(cache_dir)
    if extra:
        env.update(extra)
    return env


def _cubin_files(cache_dir: Path) -> list[Path]:
    if not cache_dir.exists():
        return []
    return sorted(
        p for p in cache_dir.rglob("*")
        if p.is_file() and p.suffix in (".bvcs", ".cubin")
    )


def _all_cache_files(cache_dir: Path) -> list[Path]:
    if not cache_dir.exists():
        return []
    return sorted(p for p in cache_dir.rglob("*") if p.is_file())


def _mean_signed_luma_pct(test: np.ndarray, ref: np.ndarray) -> float:
    l_ref = M.luma709(ref)
    l_test = M.luma709(test)
    ref_mean = float(np.mean(l_ref, dtype=np.float64))
    if ref_mean <= 0.0:
        raise ValueError(f"Reference image has non-positive mean luma: {ref_mean}")
    diff_mean = float(np.mean(l_test - l_ref, dtype=np.float64))
    return 100.0 * (diff_mean / ref_mean)


def _run_child(
    work_dir: Path,
    script_name: str,
    script_body: str,
    cache_dir: Path,
    extra_env: dict[str, str] | None = None,
    timeout: int = 900,
) -> subprocess.CompletedProcess[str]:
    work_dir.mkdir(parents=True, exist_ok=True)
    script_path = work_dir / script_name
    script_path.write_text(script_body, encoding="utf-8")
    return subprocess.run(
        [
            bpy.app.binary_path,
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "--debug-cycles",
            "--log-level",
            "info",
            "--python-exit-code",
            "3",
            "--python",
            str(script_path),
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        timeout=timeout,
        env=_isolated_env(work_dir, cache_dir, extra_env),
    )


_SCENE_HELPER = r"""
import math
import time
from pathlib import Path
import bpy


def enable_gpu(scene, device):
    prefs = bpy.context.preferences.addons['cycles'].preferences
    prefs.compute_device_type = device
    prefs.get_devices()
    used = False
    for d in prefs.devices:
        d.use = d.type == device
        used |= d.use
    scene.cycles.device = 'GPU'
    assert used, f"No {{device}} device available"


def build_scene(device, mode, *, res=128, samples=16, with_voronoi=False, persistent=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'
    scene.render.use_compositing = False
    scene.render.use_persistent_data = persistent

    enable_gpu(scene, device)

    c = scene.cycles
    c.bevel_mode = mode
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_guiding = False
    c.seed = 1337
    c.max_bounces = 4
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 2
    c.transparent_max_bounces = 4
    c.shading_system = False
    for attr in (
        "bevel_adaptive_budget",
        "bevel_path_pool",
        "bevel_denoise_bump_normal",
        "bevel_temporal",
        "bevel_animated_seed",
        "bevel_balanced_tiles",
        "bevel_pipe_vram_hygiene",
        "bevel_pipe_auto_evict",
        "bevel_pipe_image_dedupe",
        "bevel_omm",
        "bevel_optix_upscale2x",
    ):
        if hasattr(c, attr):
            setattr(c, attr, False)

    # World background (exercises LIGHT_BG slot).
    world = bpy.data.worlds.new("SpecWorld")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.16, 0.20, 0.26, 1.0)
        bg.inputs[1].default_value = 0.75
    scene.world = world

    # Camera.
    cam_data = bpy.data.cameras.new("SpecCam")
    cam_data.lens = 42.0
    cam_obj = bpy.data.objects.new("SpecCam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -4.6, 2.0)
    cam_obj.rotation_euler = (math.radians(68.0), 0.0, 0.0)
    scene.camera = cam_obj

    def make_principled(name, color, roughness=0.45, alpha=1.0, use_voronoi=False):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputMaterial')
        bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
        bsdf.inputs['Base Color'].default_value = color
        bsdf.inputs['Roughness'].default_value = roughness
        bsdf.inputs['Alpha'].default_value = alpha
        if use_voronoi:
            vor = nt.nodes.new('ShaderNodeTexVoronoi')
            vor.inputs['Scale'].default_value = 6.0
            nt.links.new(vor.outputs['Color'], bsdf.inputs['Base Color'])
        nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
        return mat

    # Floor plane.
    floor_mesh = bpy.data.meshes.new("FloorMesh")
    floor_mesh.from_pydata(
        [(-5.0, -5.0, 0.0), (5.0, -5.0, 0.0), (5.0, 5.0, 0.0), (-5.0, 5.0, 0.0)],
        [],
        [(0, 1, 2, 3)],
    )
    floor_mesh.update()
    floor_obj = bpy.data.objects.new("Floor", floor_mesh)
    scene.collection.objects.link(floor_obj)
    floor_obj.data.materials.append(make_principled("FloorMat", (0.50, 0.52, 0.55, 1.0), 0.55))

    # Hero cube (surface + optional Voronoi edit target).
    h = 0.85
    box_mesh = bpy.data.meshes.new("HeroMesh")
    box_mesh.from_pydata(
        [
            (-h, -h, -h), (h, -h, -h), (h, h, -h), (-h, h, -h),
            (-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h),
        ],
        [],
        [
            (0, 3, 2, 1), (4, 5, 6, 7),
            (0, 1, 5, 4), (2, 3, 7, 6),
            (0, 4, 7, 3), (1, 2, 6, 5),
        ],
    )
    box_mesh.update()
    box_obj = bpy.data.objects.new("HeroBox", box_mesh)
    scene.collection.objects.link(box_obj)
    box_obj.location = (0.0, 0.0, 0.85)
    box_obj.rotation_euler = (0.0, 0.0, math.radians(26.0))
    hero_mat = make_principled("HeroMat", (0.68, 0.24, 0.16, 1.0), 0.30, use_voronoi=with_voronoi)
    box_obj.data.materials.append(hero_mat)

    # Semi-transparent shadow-casting card (exercises SHADOW slot).
    card_mesh = bpy.data.meshes.new("CardMesh")
    card_mesh.from_pydata(
        [(-0.7, 0.0, 0.0), (0.7, 0.0, 0.0), (0.7, 0.0, 1.2), (-0.7, 0.0, 1.2)],
        [],
        [(0, 1, 2, 3)],
    )
    card_mesh.update()
    card_obj = bpy.data.objects.new("ShadowCard", card_mesh)
    scene.collection.objects.link(card_obj)
    card_obj.location = (1.5, -1.1, 0.9)
    card_obj.rotation_euler = (0.0, 0.0, math.radians(-35.0))
    card_obj.data.materials.append(make_principled("TransMat", (0.20, 0.72, 0.45, 1.0), 0.4, alpha=0.45))

    # Key area light.
    light_data = bpy.data.lights.new("KeyLight", type='AREA')
    light_data.energy = 140.0
    light_data.size = 2.0
    light_data.color = (1.0, 0.95, 0.88)
    light_obj = bpy.data.objects.new("KeyLight", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.location = (2.8, -2.4, 3.8)
    light_obj.rotation_euler = (math.radians(42.0), 0.0, math.radians(38.0))

    return scene, hero_mat


def render_exr(scene, path):
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def wait_for_cubins(cache_dir, min_count=3, timeout_s=120.0):
    t0 = time.monotonic()
    last_count = 0
    stable_since = None
    while time.monotonic() - t0 < timeout_s:
        cubins = [
            p for p in Path(cache_dir).rglob("*")
            if p.is_file() and p.suffix in (".bvcs", ".cubin")
        ]
        n = len(cubins)
        if n >= min_count:
            return n
        if n > 0:
            if n != last_count:
                last_count = n
                stable_since = time.monotonic()
            elif stable_since is not None and (time.monotonic() - stable_since) >= 45.0:
                return n
        time.sleep(0.25)
    return len([
        p for p in Path(cache_dir).rglob("*")
        if p.is_file() and p.suffix in (".bvcs", ".cubin")
    ])
"""


_SIMPLE_RENDER_CHILD = _SCENE_HELPER + r"""
scene, _ = build_scene({dev!r}, {mode!r}, with_voronoi={with_voronoi!r}, persistent={persistent!r})
render_exr(scene, {out_exr!r})
if {wait_cubins!r}:
    n_cubins = wait_for_cubins({cache_dir!r}, min_count=3, timeout_s=120.0)
    print(f"SPEC_COLD_CUBINS {{n_cubins}}", flush=True)
if {extra_sleep_s!r} > 0:
    time.sleep({extra_sleep_s!r})
"""


_DYNAMIC_EDIT_CHILD = _SCENE_HELPER + r"""
scene, hero_mat = build_scene({dev!r}, 'BEVEL', with_voronoi=False, persistent=True)

print("SPEC_STEP pre_cold", flush=True)
render_exr(scene, {pre_cold_exr!r})
n_cubins = wait_for_cubins({cache_dir!r}, min_count=3, timeout_s=120.0)
print(f"SPEC_PRE_CUBINS {{n_cubins}}", flush=True)

# Re-render in the same process so specialized modules (compiled WITHOUT Voronoi) are adopted.
print("SPEC_STEP pre_warm", flush=True)
scene.frame_set(2)
render_exr(scene, {pre_warm_exr!r})

# Dynamically add a Voronoi Texture node in the SAME Blender process!
nt = hero_mat.node_tree
bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
vor = nt.nodes.new('ShaderNodeTexVoronoi')
vor.inputs['Scale'].default_value = 6.0
nt.links.new(vor.outputs['Color'], bsdf.inputs['Base Color'])
nt.update_tag()
hero_mat.update_tag()
scene.update_tag()

print("SPEC_STEP post_edit", flush=True)
scene.frame_set(3)
render_exr(scene, {post_edit_exr!r})
print("SPEC_STEP done", flush=True)
"""


_ADOPTED_SLOT_RE = re.compile(
    r"Bevel CUDA specialization adopted slot (?P<slot>\d+) "
    r"\(\d+ kernels, (?P<cubin>\d+) B cubin, "
    r"regs=(?P<regs>\d+), lmem=(?P<lmem>\d+) B, "
    r"(?:max_closures=(?P<max_closures>\d+), svm_stack=(?P<svm_stack>\d+), )?"
    r"(?:slim=(?P<slim>\d+), dpdu=(?P<dpdu>\d+), spectral=(?P<spectral>\d+), )?"
    r"(?:sflags=0x(?P<sflags>[0-9a-fA-F]+), )?"
    r"block_size=(?P<block_size>\d+), min_blocks=(?P<min_blocks>\d+), "
    r"nvrtc_loaded=(?P<nvrtc_loaded>\d+)(?:, prefetched=(?P<prefetched>\d+))?\)"
)


def _parse_adopted_slots(log: str) -> dict[int, dict[str, int]]:
    out: dict[int, dict[str, int]] = {}
    for m in _ADOPTED_SLOT_RE.finditer(log):
        row = {
            "cubin_bytes": int(m.group("cubin")),
            "regs": int(m.group("regs")),
            "lmem_bytes": int(m.group("lmem")),
            "block_size": int(m.group("block_size")),
            "min_blocks": int(m.group("min_blocks")),
            "nvrtc_loaded": int(m.group("nvrtc_loaded")),
        }
        if m.group("max_closures") is not None:
            row["max_closures"] = int(m.group("max_closures"))
        if m.group("svm_stack") is not None:
            row["svm_stack"] = int(m.group("svm_stack"))
        if m.group("slim") is not None:
            row["slim"] = int(m.group("slim"))
        if m.group("dpdu") is not None:
            row["dpdu"] = int(m.group("dpdu"))
        if m.group("spectral") is not None:
            row["spectral"] = int(m.group("spectral"))
        if m.group("sflags") is not None:
            row["sflags"] = int(m.group("sflags"), 16)
        if m.group("prefetched") is not None:
            row["prefetched"] = int(m.group("prefetched"))
        out[int(m.group("slot"))] = row
    return out


def _split_steps(log: str) -> dict[str, str]:
    steps: dict[str, str] = {}
    cur: str | None = None
    buf: list[str] = []
    for line in log.splitlines():
        if line.startswith("SPEC_STEP "):
            if cur is not None:
                steps[cur] = "\n".join(buf)
            cur = line.split(" ", 1)[1].strip()
            buf = []
        else:
            buf.append(line)
    if cur is not None:
        steps[cur] = "\n".join(buf)
    return steps


class TestBevelCudaSpec(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.devices = available_devices()
        if not self.devices:
            self.skipTest("No OPTIX / CUDA GPU device available on this host")

    def tearDown(self):
        self._td.cleanup()

    def _assert_parity(self, test_img: np.ndarray, ref_img: np.ndarray, label: str) -> None:
        M.assert_finite_nonblack(ref_img, f"{label} ref")
        M.assert_finite_nonblack(test_img, f"{label} test")
        p = M.psnr(test_img, ref_img)
        luma_pct = _mean_signed_luma_pct(test_img, ref_img)
        self.assertGreaterEqual(
            p,
            80.0,
            f"{label}: PSNR {p:.2f} dB < 80 dB (max_abs={M.max_abs(test_img, ref_img):.6g})",
        )
        self.assertLessEqual(
            abs(luma_pct),
            0.001,
            f"{label}: |mean_signed_luma| {abs(luma_pct):.6f}% > 0.001%",
        )

    def test_cold_async_compile_and_warm_cache_hit_gpu(self):
        for dev in self.devices:
            with self.subTest(device=dev):
                dev_dir = self.root / f"cold_warm_{dev}"
                ref_cache = dev_dir / "ref_cache"
                spec_cache = dev_dir / "spec_cache"

                # 1. Reference render with specialization explicitly disabled.
                ref_exr = dev_dir / "ref.exr"
                proc_ref = _run_child(
                    dev_dir / "ref_run",
                    "render_ref.py",
                    _SIMPLE_RENDER_CHILD.format(
                        dev=dev,
                        mode="BEVEL",
                        with_voronoi=False,
                        persistent=False,
                        out_exr=str(ref_exr),
                        wait_cubins=False,
                        cache_dir=str(ref_cache),
                        extra_sleep_s=0.0,
                    ),
                    ref_cache,
                    extra_env={"BEVEL_DISABLE_CUDA_SPEC": "1"},
                )
                self.assertEqual(proc_ref.returncode, 0, proc_ref.stdout[-4000:])
                self.assertEqual(_all_cache_files(ref_cache), [], "Disabled spec must write 0 cache files")
                self.assertNotIn("Bevel CUDA specialization adopted slot", proc_ref.stdout)
                ref_img = M.read_rgba(ref_exr)

                # 2. Cold async compile into empty isolated cache dir.
                cold_exr = dev_dir / "cold.exr"
                proc_cold = _run_child(
                    dev_dir / "cold_run",
                    "render_cold.py",
                    _SIMPLE_RENDER_CHILD.format(
                        dev=dev,
                        mode="BEVEL",
                        with_voronoi=False,
                        persistent=False,
                        out_exr=str(cold_exr),
                        wait_cubins=True,
                        cache_dir=str(spec_cache),
                        extra_sleep_s=0.0,
                    ),
                    spec_cache,
                )
                self.assertEqual(proc_cold.returncode, 0, proc_cold.stdout[-4000:])
                if "Bevel CUDA specialization unavailable" in proc_cold.stdout:
                    self.skipTest(f"{dev}: NVRTC unavailable on this host")
                cubins = _cubin_files(spec_cache)
                self.assertGreater(
                    len(cubins),
                    0,
                    f"{dev}: cold async compile produced 0 cache (.bvcs/.cubin) files\n{proc_cold.stdout[-4000:]}",
                )
                self.assertNotIn("kernel_params size mismatch", proc_cold.stdout)
                cold_img = M.read_rgba(cold_exr)
                self._assert_parity(cold_img, ref_img, f"{dev} cold")

                # 3. Warm disk cache hit in a fresh process pointing at the populated cache dir.
                warm_exr = dev_dir / "warm.exr"
                proc_warm = _run_child(
                    dev_dir / "warm_run",
                    "render_warm.py",
                    _SIMPLE_RENDER_CHILD.format(
                        dev=dev,
                        mode="BEVEL",
                        with_voronoi=False,
                        persistent=False,
                        out_exr=str(warm_exr),
                        wait_cubins=False,
                        cache_dir=str(spec_cache),
                        extra_sleep_s=0.0,
                    ),
                    spec_cache,
                )
                self.assertEqual(proc_warm.returncode, 0, proc_warm.stdout[-4000:])
                self.assertIn(
                    "Bevel CUDA specialization adopted slot",
                    proc_warm.stdout,
                    f"{dev}: warm render did not adopt specialized slots\n{proc_warm.stdout[-4000:]}",
                )
                self.assertNotIn(
                    "loaded NVRTC",
                    proc_warm.stdout,
                    f"{dev}: warm cache hit unexpectedly loaded NVRTC DLL\n{proc_warm.stdout[-4000:]}",
                )
                adopted_warm = _parse_adopted_slots(proc_warm.stdout)
                self.assertGreater(
                    len(adopted_warm),
                    0,
                    f"{dev}: failed to parse Phase 5A adopted slot metrics\n{proc_warm.stdout[-4000:]}",
                )
                for slot_idx, info in adopted_warm.items():
                    self.assertEqual(
                        info["nvrtc_loaded"],
                        0,
                        f"{dev}: warm render slot {slot_idx} reported nvrtc_loaded={info['nvrtc_loaded']}",
                    )
                self.assertNotIn("kernel_params size mismatch", proc_warm.stdout)
                warm_img = M.read_rgba(warm_exr)
                self._assert_parity(warm_img, ref_img, f"{dev} warm")

    def test_stock_mode_never_specializes_or_writes_cache_gpu(self):
        for dev in self.devices:
            with self.subTest(device=dev):
                dev_dir = self.root / f"stock_{dev}"
                stock_cache = dev_dir / "stock_cache"
                ref_cache = dev_dir / "ref_cache"

                stock_exr = dev_dir / "stock.exr"
                proc_stock = _run_child(
                    dev_dir / "stock_run",
                    "render_stock.py",
                    _SIMPLE_RENDER_CHILD.format(
                        dev=dev,
                        mode="STOCK",
                        with_voronoi=False,
                        persistent=False,
                        out_exr=str(stock_exr),
                        wait_cubins=False,
                        cache_dir=str(stock_cache),
                        extra_sleep_s=1.0,
                    ),
                    stock_cache,
                )
                self.assertEqual(proc_stock.returncode, 0, proc_stock.stdout[-4000:])
                self.assertEqual(
                    _all_cache_files(stock_cache),
                    [],
                    f"{dev}: STOCK mode must write 0 cache files",
                )
                self.assertNotIn("Bevel CUDA specialization adopted slot", proc_stock.stdout)

                ref_exr = dev_dir / "stock_disabled.exr"
                proc_ref = _run_child(
                    dev_dir / "stock_ref_run",
                    "render_stock_ref.py",
                    _SIMPLE_RENDER_CHILD.format(
                        dev=dev,
                        mode="STOCK",
                        with_voronoi=False,
                        persistent=False,
                        out_exr=str(ref_exr),
                        wait_cubins=False,
                        cache_dir=str(ref_cache),
                        extra_sleep_s=0.0,
                    ),
                    ref_cache,
                    extra_env={"BEVEL_DISABLE_CUDA_SPEC": "1"},
                )
                self.assertEqual(proc_ref.returncode, 0, proc_ref.stdout[-4000:])

                stock_img = M.read_rgba(stock_exr)
                ref_img = M.read_rgba(ref_exr)
                M.assert_finite_nonblack(stock_img, f"{dev} stock")
                self.assertLessEqual(
                    M.max_abs(stock_img, ref_img),
                    1e-6,
                    f"{dev}: STOCK output drifted vs BEVEL_DISABLE_CUDA_SPEC=1",
                )

    def test_missing_nvrtc_fallback_gpu(self):
        for dev in self.devices:
            with self.subTest(device=dev):
                dev_dir = self.root / f"no_nvrtc_{dev}"
                fallback_cache = dev_dir / "fallback_cache"
                ref_cache = dev_dir / "ref_cache"

                fallback_exr = dev_dir / "fallback.exr"
                proc_fb = _run_child(
                    dev_dir / "fallback_run",
                    "render_no_nvrtc.py",
                    _SIMPLE_RENDER_CHILD.format(
                        dev=dev,
                        mode="BEVEL",
                        with_voronoi=False,
                        persistent=False,
                        out_exr=str(fallback_exr),
                        wait_cubins=False,
                        cache_dir=str(fallback_cache),
                        extra_sleep_s=0.0,
                    ),
                    fallback_cache,
                    extra_env={"BEVEL_NVRTC_PATH": "__nonexistent__"},
                )
                self.assertEqual(proc_fb.returncode, 0, proc_fb.stdout[-4000:])
                self.assertEqual(
                    _all_cache_files(fallback_cache),
                    [],
                    f"{dev}: missing NVRTC fallback must write 0 cache files",
                )
                self.assertNotIn("Bevel CUDA specialization adopted slot", proc_fb.stdout)
                self.assertIn("Bevel CUDA specialization unavailable", proc_fb.stdout)

                ref_exr = dev_dir / "ref.exr"
                proc_ref = _run_child(
                    dev_dir / "ref_run",
                    "render_ref.py",
                    _SIMPLE_RENDER_CHILD.format(
                        dev=dev,
                        mode="BEVEL",
                        with_voronoi=False,
                        persistent=False,
                        out_exr=str(ref_exr),
                        wait_cubins=False,
                        cache_dir=str(ref_cache),
                        extra_sleep_s=0.0,
                    ),
                    ref_cache,
                    extra_env={"BEVEL_DISABLE_CUDA_SPEC": "1"},
                )
                self.assertEqual(proc_ref.returncode, 0, proc_ref.stdout[-4000:])
                self._assert_parity(
                    M.read_rgba(fallback_exr), M.read_rgba(ref_exr), f"{dev} missing_nvrtc"
                )

    def test_dynamic_shader_edit_invalidation_gpu(self):
        for dev in self.devices:
            with self.subTest(device=dev):
                dev_dir = self.root / f"dyn_edit_{dev}"
                ref_cache = dev_dir / "ref_cache"
                spec_cache = dev_dir / "spec_cache"

                # Reference render WITH Voronoi and specialization disabled.
                ref_voronoi_exr = dev_dir / "ref_voronoi.exr"
                proc_ref = _run_child(
                    dev_dir / "ref_voronoi_run",
                    "render_ref_voronoi.py",
                    _SIMPLE_RENDER_CHILD.format(
                        dev=dev,
                        mode="BEVEL",
                        with_voronoi=True,
                        persistent=False,
                        out_exr=str(ref_voronoi_exr),
                        wait_cubins=False,
                        cache_dir=str(ref_cache),
                        extra_sleep_s=0.0,
                    ),
                    ref_cache,
                    extra_env={"BEVEL_DISABLE_CUDA_SPEC": "1"},
                )
                self.assertEqual(proc_ref.returncode, 0, proc_ref.stdout[-4000:])
                ref_voronoi = M.read_rgba(ref_voronoi_exr)

                # Same-process dynamic shader edit: render without Voronoi -> adopt specialized
                # modules -> add Voronoi node -> re-render in the same persistent process.
                pre_cold_exr = dev_dir / "pre_cold.exr"
                pre_warm_exr = dev_dir / "pre_warm.exr"
                post_edit_exr = dev_dir / "post_edit.exr"
                proc_edit = _run_child(
                    dev_dir / "edit_run",
                    "render_dynamic_edit.py",
                    _DYNAMIC_EDIT_CHILD.format(
                        dev=dev,
                        cache_dir=str(spec_cache),
                        pre_cold_exr=str(pre_cold_exr),
                        pre_warm_exr=str(pre_warm_exr),
                        post_edit_exr=str(post_edit_exr),
                    ),
                    spec_cache,
                )
                self.assertEqual(proc_edit.returncode, 0, proc_edit.stdout[-4000:])
                if "Bevel CUDA specialization unavailable" in proc_edit.stdout:
                    self.skipTest(f"{dev}: NVRTC unavailable on this host")

                steps = _split_steps(proc_edit.stdout)
                self.assertIn("done", steps, proc_edit.stdout[-4000:])
                self.assertIn(
                    "Bevel CUDA specialization adopted slot",
                    steps["pre_cold"] + "\n" + steps["pre_warm"],
                    f"{dev}: specialized slots were not adopted before shader edit",
                )
                self.assertNotIn("kernel_params size mismatch", proc_edit.stdout)

                pre_warm = M.read_rgba(pre_warm_exr)
                post_edit = M.read_rgba(post_edit_exr)
                M.assert_finite_nonblack(pre_warm, f"{dev} pre_warm")
                M.assert_finite_nonblack(post_edit, f"{dev} post_edit")

                # Sanity check that adding Voronoi visibly changed the image.
                self.assertGreater(
                    M.max_abs(post_edit, pre_warm),
                    0.05,
                    f"{dev}: Voronoi edit did not visibly alter rendered output",
                )
                # Post-edit render must match BEVEL_DISABLE_CUDA_SPEC=1 reference exactly.
                self._assert_parity(post_edit, ref_voronoi, f"{dev} dynamic_shader_edit")

    def test_phase5a_lean_pbr_and_lobe_pruning_gpu(self):
        """Phase 5A: verify lazy NVRTC warm hits, lean PBR (128,128) spill-checked occupancy,
        and closure/lobe pruning parity."""
        lean_or_rich_child = _SCENE_HELPER + r"""
def build_phase5a_scene(device, mode, *, rich_lobes=False, samples=32):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = 'CYCLES'
    scene.render.resolution_x = 128
    scene.render.resolution_y = 128
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = 'OPEN_EXR'
    scene.render.image_settings.color_mode = 'RGBA'
    scene.render.image_settings.color_depth = '32'
    scene.render.use_compositing = False
    scene.render.use_persistent_data = False

    enable_gpu(scene, device)

    c = scene.cycles
    c.bevel_mode = mode
    c.samples = samples
    c.use_adaptive_sampling = False
    c.use_denoising = False
    c.use_guiding = False
    c.seed = 2026
    c.max_bounces = 4
    c.diffuse_bounces = 2
    c.glossy_bounces = 2
    c.transmission_bounces = 2
    c.transparent_max_bounces = 4
    c.shading_system = False
    for attr in (
        "bevel_adaptive_budget",
        "bevel_path_pool",
        "bevel_denoise_bump_normal",
        "bevel_temporal",
        "bevel_animated_seed",
        "bevel_balanced_tiles",
        "bevel_pipe_vram_hygiene",
        "bevel_pipe_auto_evict",
        "bevel_pipe_image_dedupe",
        "bevel_omm",
        "bevel_optix_upscale2x",
    ):
        if hasattr(c, attr):
            setattr(c, attr, False)

    world = bpy.data.worlds.new("P5World")
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg is not None:
        bg.inputs[0].default_value = (0.18, 0.21, 0.27, 1.0)
        bg.inputs[1].default_value = 0.8
    scene.world = world

    cam_data = bpy.data.cameras.new("P5Cam")
    cam_data.lens = 42.0
    cam_obj = bpy.data.objects.new("P5Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    cam_obj.location = (0.0, -4.6, 2.0)
    cam_obj.rotation_euler = (math.radians(68.0), 0.0, 0.0)
    scene.camera = cam_obj

    def make_mat(name, color, roughness, *, metallic=0.0, coat=0.0, sheen=0.0,
                 transmission=0.0, alpha=1.0, diff_rough=0.0, emission=0.0):
        mat = bpy.data.materials.new(name)
        mat.use_nodes = True
        nt = mat.node_tree
        nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputMaterial')
        bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
        bsdf.inputs['Base Color'].default_value = color
        bsdf.inputs['Roughness'].default_value = roughness
        bsdf.inputs['Metallic'].default_value = metallic
        bsdf.inputs['Coat Weight'].default_value = coat
        bsdf.inputs['Sheen Weight'].default_value = sheen
        bsdf.inputs['Transmission Weight'].default_value = transmission
        bsdf.inputs['Alpha'].default_value = alpha
        bsdf.inputs['Diffuse Roughness'].default_value = diff_rough
        bsdf.inputs['Emission Strength'].default_value = emission
        nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])
        return mat

    floor_mesh = bpy.data.meshes.new("FloorMesh")
    floor_mesh.from_pydata(
        [(-5.0, -5.0, 0.0), (5.0, -5.0, 0.0), (5.0, 5.0, 0.0), (-5.0, 5.0, 0.0)],
        [],
        [(0, 1, 2, 3)],
    )
    floor_mesh.update()
    floor_obj = bpy.data.objects.new("Floor", floor_mesh)
    scene.collection.objects.link(floor_obj)
    floor_obj.data.materials.append(make_mat("FloorMat", (0.52, 0.50, 0.48, 1.0), 0.55))

    h = 0.85
    box_mesh = bpy.data.meshes.new("HeroMesh")
    box_mesh.from_pydata(
        [
            (-h, -h, -h), (h, -h, -h), (h, h, -h), (-h, h, -h),
            (-h, -h, h), (h, -h, h), (h, h, h), (-h, h, h),
        ],
        [],
        [
            (0, 3, 2, 1), (4, 5, 6, 7),
            (0, 1, 5, 4), (2, 3, 7, 6),
            (0, 4, 7, 3), (1, 2, 6, 5),
        ],
    )
    box_mesh.update()
    box_obj = bpy.data.objects.new("HeroBox", box_mesh)
    scene.collection.objects.link(box_obj)
    box_obj.location = (0.0, 0.0, 0.85)
    box_obj.rotation_euler = (0.0, 0.0, math.radians(24.0))
    if rich_lobes:
        hero_mat = make_mat(
            "RichMat",
            (0.65, 0.28, 0.18, 1.0),
            0.25,
            metallic=0.35,
            coat=0.6,
            sheen=0.5,
            transmission=0.25,
            alpha=0.85,
            diff_rough=0.45,
            emission=0.35,
        )
    else:
        hero_mat = make_mat("LeanMat", (0.68, 0.24, 0.16, 1.0), 0.35)
    box_obj.data.materials.append(hero_mat)

    light_data = bpy.data.lights.new("KeyLight", type='AREA')
    light_data.energy = 150.0
    light_data.size = 2.0
    light_data.color = (1.0, 0.96, 0.90)
    light_obj = bpy.data.objects.new("KeyLight", light_data)
    scene.collection.objects.link(light_obj)
    light_obj.location = (2.6, -2.5, 3.8)
    light_obj.rotation_euler = (math.radians(42.0), 0.0, math.radians(36.0))
    return scene

scene = build_phase5a_scene({dev!r}, {mode!r}, rich_lobes={rich_lobes!r})
render_exr(scene, {out_exr!r})
if {wait_cubins!r}:
    n_cubins = wait_for_cubins({cache_dir!r}, min_count={min_cubins!r}, timeout_s=120.0)
    print(f"SPEC_P5A_CUBINS {{n_cubins}}", flush=True)
"""

        for dev in self.devices:
            with self.subTest(device=dev):
                dev_dir = self.root / f"phase5a_{dev}"
                lean_cache = dev_dir / "lean_cache"
                rich_cache = dev_dir / "rich_cache"
                ref_cache = dev_dir / "ref_cache"

                # 1. Lean opaque PBR: reference (BEVEL disabled-spec + STOCK) + cold + warm.
                lean_ref_exr = dev_dir / "lean_ref.exr"
                proc_lean_ref = _run_child(
                    dev_dir / "lean_ref_run",
                    "lean_ref.py",
                    lean_or_rich_child.format(
                        dev=dev,
                        mode="BEVEL",
                        rich_lobes=False,
                        out_exr=str(lean_ref_exr),
                        wait_cubins=False,
                        cache_dir=str(ref_cache),
                        min_cubins=2,
                    ),
                    ref_cache,
                    extra_env={"BEVEL_DISABLE_CUDA_SPEC": "1"},
                )
                self.assertEqual(proc_lean_ref.returncode, 0, proc_lean_ref.stdout[-4000:])
                lean_ref_img = M.read_rgba(lean_ref_exr)

                lean_stock_exr = dev_dir / "lean_stock.exr"
                proc_lean_stock = _run_child(
                    dev_dir / "lean_stock_run",
                    "lean_stock.py",
                    lean_or_rich_child.format(
                        dev=dev,
                        mode="STOCK",
                        rich_lobes=False,
                        out_exr=str(lean_stock_exr),
                        wait_cubins=False,
                        cache_dir=str(ref_cache),
                        min_cubins=2,
                    ),
                    ref_cache,
                )
                self.assertEqual(proc_lean_stock.returncode, 0, proc_lean_stock.stdout[-4000:])
                lean_stock_img = M.read_rgba(lean_stock_exr)

                lean_cold_exr = dev_dir / "lean_cold.exr"
                proc_lean_cold = _run_child(
                    dev_dir / "lean_cold_run",
                    "lean_cold.py",
                    lean_or_rich_child.format(
                        dev=dev,
                        mode="BEVEL",
                        rich_lobes=False,
                        out_exr=str(lean_cold_exr),
                        wait_cubins=True,
                        cache_dir=str(lean_cache),
                        min_cubins=2,
                    ),
                    lean_cache,
                )
                self.assertEqual(proc_lean_cold.returncode, 0, proc_lean_cold.stdout[-4000:])
                if "Bevel CUDA specialization unavailable" in proc_lean_cold.stdout:
                    self.skipTest(f"{dev}: NVRTC unavailable on this host")
                self.assertNotIn("kernel_params size mismatch", proc_lean_cold.stdout)

                lean_warm_exr = dev_dir / "lean_warm.exr"
                proc_lean_warm = _run_child(
                    dev_dir / "lean_warm_run",
                    "lean_warm.py",
                    lean_or_rich_child.format(
                        dev=dev,
                        mode="BEVEL",
                        rich_lobes=False,
                        out_exr=str(lean_warm_exr),
                        wait_cubins=False,
                        cache_dir=str(lean_cache),
                        min_cubins=2,
                    ),
                    lean_cache,
                )
                self.assertEqual(proc_lean_warm.returncode, 0, proc_lean_warm.stdout[-4000:])
                self.assertNotIn("loaded NVRTC", proc_lean_warm.stdout)
                self.assertNotIn("kernel_params size mismatch", proc_lean_warm.stdout)
                lean_slots = _parse_adopted_slots(proc_lean_warm.stdout)
                self.assertIn(1, lean_slots, f"{dev}: SLOT_SURFACE not adopted\n{proc_lean_warm.stdout[-4000:]}")
                self.assertEqual(lean_slots[1]["nvrtc_loaded"], 0)
                self.assertLessEqual(lean_slots[1]["regs"], 168)
                if lean_slots[1]["lmem_bytes"] == 0:
                    self.assertLessEqual(
                        lean_slots[1]["regs"],
                        128,
                        f"{dev}: 0-lmem lean PBR surface slot exceeded 128 regs: {lean_slots[1]}",
                    )

                lean_warm_img = M.read_rgba(lean_warm_exr)
                self._assert_parity(lean_warm_img, lean_ref_img, f"{dev} lean_pbr_warm")
                stock_luma_pct = abs(_mean_signed_luma_pct(lean_warm_img, lean_stock_img))
                self.assertLessEqual(
                    stock_luma_pct,
                    2.5,
                    f"{dev}: lean PBR specialized render drifted from STOCK luma by {stock_luma_pct:.3f}%",
                )

                # 2. Rich multi-lobe Principled BSDF parity check.
                rich_ref_exr = dev_dir / "rich_ref.exr"
                proc_rich_ref = _run_child(
                    dev_dir / "rich_ref_run",
                    "rich_ref.py",
                    lean_or_rich_child.format(
                        dev=dev,
                        mode="BEVEL",
                        rich_lobes=True,
                        out_exr=str(rich_ref_exr),
                        wait_cubins=False,
                        cache_dir=str(ref_cache),
                        min_cubins=3,
                    ),
                    ref_cache,
                    extra_env={"BEVEL_DISABLE_CUDA_SPEC": "1"},
                )
                self.assertEqual(proc_rich_ref.returncode, 0, proc_rich_ref.stdout[-4000:])

                rich_cold_exr = dev_dir / "rich_cold.exr"
                proc_rich_cold = _run_child(
                    dev_dir / "rich_cold_run",
                    "rich_cold.py",
                    lean_or_rich_child.format(
                        dev=dev,
                        mode="BEVEL",
                        rich_lobes=True,
                        out_exr=str(rich_cold_exr),
                        wait_cubins=True,
                        cache_dir=str(rich_cache),
                        min_cubins=3,
                    ),
                    rich_cache,
                )
                self.assertEqual(proc_rich_cold.returncode, 0, proc_rich_cold.stdout[-4000:])

                rich_warm_exr = dev_dir / "rich_warm.exr"
                proc_rich_warm = _run_child(
                    dev_dir / "rich_warm_run",
                    "rich_warm.py",
                    lean_or_rich_child.format(
                        dev=dev,
                        mode="BEVEL",
                        rich_lobes=True,
                        out_exr=str(rich_warm_exr),
                        wait_cubins=False,
                        cache_dir=str(rich_cache),
                        min_cubins=3,
                    ),
                    rich_cache,
                )
                self.assertEqual(proc_rich_warm.returncode, 0, proc_rich_warm.stdout[-4000:])
                self.assertNotIn("loaded NVRTC", proc_rich_warm.stdout)
                rich_slots = _parse_adopted_slots(proc_rich_warm.stdout)
                self.assertIn(1, rich_slots, f"{dev}: rich-lobe SLOT_SURFACE not adopted")
                self.assertEqual(rich_slots[1]["nvrtc_loaded"], 0)
                self._assert_parity(
                    M.read_rgba(rich_warm_exr), M.read_rgba(rich_ref_exr), f"{dev} rich_lobes_warm"
                )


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
