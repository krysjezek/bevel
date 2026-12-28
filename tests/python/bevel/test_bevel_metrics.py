# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Unit tests for bevel_metrics and bevel_measure CLI helpers."""

from __future__ import annotations

import contextlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

_BEVEL_DIR = str(Path(__file__).resolve().parent)
if _BEVEL_DIR not in sys.path:
    sys.path.insert(0, _BEVEL_DIR)

import bevel_data
import bevel_measure
import bevel_metrics as M


def flat(v: float, h: int = 32, w: int = 32) -> np.ndarray:
    return np.full((h, w, 3), v, np.float32)


def flat_rgba(v: float, h: int = 32, w: int = 32, a: float = 1.0) -> np.ndarray:
    img = np.empty((h, w, 4), np.float32)
    img[..., :3] = v
    img[..., 3] = a
    return img


def run_cli(argv: list[str]) -> tuple[int, list[dict], str, str]:
    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()
    with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
        rc = bevel_measure.main(argv)
    stdout = stdout_buf.getvalue()
    stderr = stderr_buf.getvalue()
    results = []
    for line in stdout.splitlines():
        if line.startswith("BEVEL_RESULT "):
            results.append(json.loads(line[len("BEVEL_RESULT "):]))
    return rc, results, stdout, stderr


class _FakeOIIOSpec:
    def __init__(self, channelnames: tuple[str, ...]):
        self.channelnames = channelnames


class _FakeMultiPartInput:
    """Simulates OIIO 3.1 ImageInput across multiple EXR subimages."""

    def __init__(self, subimages: list[tuple[tuple[str, ...], np.ndarray]]):
        self._subimages = subimages
        self._idx = 0
        self.closed = False
        self.seek_calls: list[tuple[int, int]] = []

    def seek_subimage(self, sub: int, miplevel: int) -> bool:
        self.seek_calls.append((sub, miplevel))
        if 0 <= sub < len(self._subimages):
            self._idx = sub
            return True
        return False

    def spec(self) -> _FakeOIIOSpec:
        return _FakeOIIOSpec(self._subimages[self._idx][0])

    def read_image(self, _dtype: str) -> np.ndarray:
        return self._subimages[self._idx][1]

    def geterror(self) -> str:
        return "fake error"

    def close(self) -> None:
        self.closed = True


class PsnrAndDiff(unittest.TestCase):
    def test_identical_is_inf(self):
        self.assertEqual(M.psnr(flat(0.5), flat(0.5)), float("inf"))
        self.assertEqual(M.psnr_db(flat(0.5), flat(0.5)), float("inf"))
        self.assertEqual(M.max_abs(flat(0.5), flat(0.5)), 0.0)
        self.assertAlmostEqual(M.mean_ratio(flat(0.5), flat(0.5)), 1.0, places=6)

    def test_offset_001_is_40db(self):
        self.assertAlmostEqual(M.psnr(flat(0.5), flat(0.51)), 40.0, places=3)
        self.assertAlmostEqual(M.max_abs(flat(0.5), flat(0.51)), 0.01, places=6)
        self.assertAlmostEqual(M.mean_ratio(flat(0.5), flat(0.55)), 1.1, places=5)

    def test_peak_scaling(self):
        self.assertAlmostEqual(
            M.psnr(flat(0.5), flat(0.51), peak=2.0),
            40.0 + 20.0 * math.log10(2.0),
            places=3,
        )

    def test_diff_stats_values(self):
        s = M.diff_stats(flat(0.5), flat(0.55))
        self.assertEqual(set(s), {"psnr_db", "max_abs", "mean_ratio"})
        self.assertAlmostEqual(s["max_abs"], 0.05, places=6)
        self.assertAlmostEqual(s["mean_ratio"], 1.1, places=5)

    def test_diff_stats_identical(self):
        s = M.diff_stats(flat(0.5), flat(0.5))
        self.assertIsNone(s["psnr_db"])
        self.assertEqual(s["max_abs"], 0.0)

    def test_shape_mismatch_raises(self):
        with self.assertRaisesRegex(ValueError, r"\(32, 32, 3\).*\(16, 16, 3\)"):
            M.diff_stats(flat(0.5), flat(0.5, 16, 16))

    def test_nonfinite_raises(self):
        a = flat(0.5)
        a[0, 0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            M.diff_stats(a, flat(0.5))

    def test_zero_reference_raises(self):
        with self.assertRaises(ValueError):
            M.mean_ratio(flat(0.0), flat(0.5))
        with self.assertRaises(ValueError):
            M.diff_stats(flat(0.0), flat(0.5))


class SanityChecks(unittest.TestCase):
    def test_black_raises(self):
        with self.assertRaisesRegex(ValueError, "black.*scene_x"):
            M.assert_finite_nonblack(flat(0.0), "scene_x")

    def test_nan_and_inf_raise(self):
        a = flat(0.5)
        a[2, 2, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "non-finite"):
            M.assert_finite_nonblack(a, "nan_case")
        b = flat(0.5)
        b[3, 3, 1] = np.inf
        with self.assertRaisesRegex(ValueError, "non-finite"):
            M.assert_finite_nonblack(b, "inf_case")

    def test_empty_raises(self):
        with self.assertRaisesRegex(ValueError, "empty"):
            M.assert_finite_nonblack(np.zeros((0, 0, 3), np.float32), "empty_case")

    def test_valid_passes(self):
        M.assert_finite_nonblack(flat(0.2), "ok_scene")


class FlipHook(unittest.TestCase):
    def test_optional_none_when_missing(self):
        with mock.patch.object(M, "_flip_evaluator", None):
            self.assertIsNone(M.flip(flat(0.5), flat(0.5)))
            with self.assertRaises(ImportError):
                M.flip(flat(0.5), flat(0.5), required=True)

    def test_mocked_flip_evaluator(self):
        fake_mod = mock.MagicMock()
        err_map = np.array([[0.0, 0.1], [0.2, 0.4]], dtype=np.float32)
        fake_mod.evaluate.return_value = (err_map, 0.175, None)
        with mock.patch.object(M, "_flip_evaluator", fake_mod):
            res = M.flip(flat_rgba(0.5, 2, 2), flat_rgba(0.6, 2, 2), dynamic_range="HDR")
        self.assertIsNotNone(res)
        self.assertAlmostEqual(res["mean"], 0.175, places=6)
        self.assertAlmostEqual(res["max"], 0.4, places=6)
        self.assertGreaterEqual(res["p99"], 0.39)


class IdentityVerdict(unittest.TestCase):
    def test_cpu_strict_bit_identity(self):
        ok, reason = M.identity_verdict("CPU@Ryzen", {"psnr_db": None, "max_abs": 0.0, "mean_ratio": 1.0}, None)
        self.assertTrue(ok)
        self.assertEqual(reason, "bit-identical")

        ok, reason = M.identity_verdict("CPU@Ryzen", {"psnr_db": 120.0, "max_abs": 1e-6, "mean_ratio": 1.0}, None)
        self.assertFalse(ok)
        self.assertIn("max_abs", reason)

    def test_gpu_and_cpu_golden_floor(self):
        ok, _ = M.identity_verdict("OPTIX@RTX", {"psnr_db": 74.0, "max_abs": 1e-4, "mean_ratio": 1.0}, 74.0)
        self.assertTrue(ok)
        ok, _ = M.identity_verdict("METAL@M4", {"psnr_db": 73.9, "max_abs": 1e-4, "mean_ratio": 1.0}, 74.0)
        self.assertFalse(ok)
        ok, _ = M.identity_verdict(
            "CPU@Ryzen",
            {"psnr_db": 75.0, "max_abs": 1e-4, "mean_ratio": 1.0},
            74.0,
            allow_floor=True,
        )
        self.assertTrue(ok)


class BlurDetailFlicker(unittest.TestCase):
    def test_gaussian_blur(self):
        np.testing.assert_allclose(M.gaussian_blur(np.full((20, 20), 0.3, np.float32), 1.5), 0.3, atol=1e-6)
        x = np.zeros((41, 41), np.float32)
        x[20, 20] = 1.0
        self.assertAlmostEqual(float(M.gaussian_blur(x, 1.5).sum()), 1.0, places=5)
        y = np.random.default_rng(0).random((8, 8))
        np.testing.assert_array_equal(M.gaussian_blur(y, 0), y)

    def test_detail_signal(self):
        p = np.random.default_rng(1).random((64, 64)).astype(np.float32)
        d = M.detail_signal(p, p)
        self.assertEqual(d["noise_rms"], 0.0)
        self.assertAlmostEqual(d["detail_rms"], M.highpass_rms(p), places=5)

    def test_flicker_small_image_fallback(self):
        a = flat(0.4, 8, 8)
        b = flat(0.4 + 2.0 / 255.0, 8, 8)
        f = M.flicker([a, b])
        self.assertTrue(all(math.isfinite(v) for v in f.values()))
        self.assertAlmostEqual(f["blotch_mean"], 2.0, places=3)


class WarpAndResidual(unittest.TestCase):
    def setUp(self):
        self.img = np.random.default_rng(3).random((16, 16, 3)).astype(np.float32)

    def test_zero_flow_exact_including_borders(self):
        z = np.zeros((16, 16), np.float32)
        out = M.warp(self.img, z, z)
        np.testing.assert_allclose(out, self.img, atol=1e-6)
        # Verify exact last column and last row (border clamping regression check)
        np.testing.assert_allclose(out[:, -1], self.img[:, -1], atol=1e-6)
        np.testing.assert_allclose(out[-1, :], self.img[-1, :], atol=1e-6)

    def test_out_of_bounds_flow_clamps_to_exact_border(self):
        # Huge positive flow samples (w-1, h-1); huge negative samples (0, 0).
        pos = np.full((16, 16), 100.0, np.float32)
        neg = np.full((16, 16), -100.0, np.float32)
        out_pos = M.warp(self.img, pos, pos)
        out_neg = M.warp(self.img, neg, neg)
        np.testing.assert_allclose(out_pos, np.broadcast_to(self.img[-1, -1], self.img.shape), atol=1e-6)
        np.testing.assert_allclose(out_neg, np.broadcast_to(self.img[0, 0], self.img.shape), atol=1e-6)

    def test_shift_one(self):
        out = M.warp(self.img, np.ones((16, 16), np.float32), np.zeros((16, 16), np.float32))
        np.testing.assert_allclose(out[:, :15], self.img[:, 1:16], atol=1e-6)
        np.testing.assert_allclose(out[:, 15], self.img[:, 15], atol=1e-6)

    def test_step_flow(self):
        v = np.stack([np.full((2, 2), c, np.float32) for c in (1, 2, 3, 4)], -1)
        fx, fy = M.step_flow(v, -1)
        self.assertEqual((fx[0, 0], fy[0, 0]), (1, -2))
        fx, fy = M.step_flow(v, 1)
        self.assertEqual((fx[0, 0], fy[0, 0]), (-3, 4))

    def test_warped_residual_follows_motion(self):
        cur = np.roll(self.img, -1, axis=1)
        one = np.ones((16, 16), np.float32)
        r = M.warped_residual(self.img, cur, one, 0 * one, crop=(0, 16, 0, 14))
        self.assertLess(r["residual"], 1e-3)
        self.assertEqual(r["over5"], 0.0)
        self.assertTrue(math.isfinite(r["blotch"]))

    def test_warped_residual_sub16_crop_fallback_no_nan(self):
        a = flat(0.2, 20, 20)
        b = flat(0.2 + 4.0 / 255.0, 20, 20)
        z = np.zeros((20, 20), np.float32)
        r = M.warped_residual(a, b, z, z, crop=(2, 10, 3, 12))  # 8x9 crop (<16 px)
        self.assertTrue(math.isfinite(r["blotch"]))
        self.assertAlmostEqual(r["blotch"], 4.0, places=3)
        self.assertAlmostEqual(r["residual"], 4.0, places=3)

    def test_warped_residual_out_of_bounds_crop_raises(self):
        z = np.zeros((16, 16), np.float32)
        for bad_crop in ((0, 17, 0, 16), (0, 16, 0, 17), (-1, 16, 0, 16), (8, 8, 0, 16)):
            with self.assertRaises(ValueError):
                M.warped_residual(self.img, self.img, z, z, crop=bad_crop)


class MultiPartExrCanonicalSort(unittest.TestCase):
    def test_multipart_seek_subimage_and_alphabetical_channel_sorting(self):
        h, w = 6, 8
        rng = np.random.default_rng(42)
        r, g, b, a = (rng.random((h, w)).astype(np.float32) for _ in range(4))
        x, y, z, wv = (rng.random((h, w)).astype(np.float32) for _ in range(4))

        # OpenEXR alphabetical channel order: A, B, G, R and W, X, Y, Z across 2 subimages
        sub0 = (
            ("ViewLayer.Combined.A", "ViewLayer.Combined.B", "ViewLayer.Combined.G", "ViewLayer.Combined.R"),
            np.stack([a, b, g, r], axis=-1),
        )
        sub1 = (
            ("ViewLayer.Vector.W", "ViewLayer.Vector.X", "ViewLayer.Vector.Y", "ViewLayer.Vector.Z"),
            np.stack([wv, x, y, z], axis=-1),
        )
        fake_inp = _FakeMultiPartInput([sub0, sub1])
        fake_mod = mock.MagicMock()
        fake_mod.ImageInput.open.return_value = fake_inp

        with tempfile.TemporaryDirectory() as td:
            dummy = Path(td) / "multipart.exr"
            dummy.write_bytes(b"exr")
            with mock.patch.object(M, "oiio", fake_mod):
                passes = M.read_exr_passes(dummy)
            self.assertTrue(fake_inp.closed)
            self.assertEqual(fake_inp.seek_calls, [(1, 0), (2, 0)])
            self.assertEqual(set(passes.keys()), {"Combined", "Vector"})
            np.testing.assert_array_equal(passes["Combined"], np.stack([r, g, b, a], axis=-1))
            np.testing.assert_array_equal(passes["Vector"], np.stack([x, y, z, wv], axis=-1))

            # Verify read_exr_rgb returns canonical RGB from Combined
            fake_inp2 = _FakeMultiPartInput([sub0, sub1])
            fake_mod.ImageInput.open.return_value = fake_inp2
            with mock.patch.object(M, "oiio", fake_mod):
                rgb = M.read_exr_rgb(dummy)
            self.assertEqual(rgb.shape, (h, w, 3))
            np.testing.assert_array_equal(rgb, np.stack([r, g, b], axis=-1))

    @unittest.skipIf(M.oiio is None, "OpenImageIO not installed in this Python")
    def test_real_oiio_exr_roundtrip_and_canonical_sort(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rt.exr"
            src = np.random.default_rng(9).random((10, 12, 4)).astype(np.float32) * 2.5
            M.write_exr(p, src)
            dst = M.read_rgba(p)
            self.assertEqual(dst.shape, (10, 12, 4))
            np.testing.assert_array_equal(dst, src)

            rgb = M.read_exr_rgb(p)
            self.assertEqual(rgb.shape, (10, 12, 3))
            np.testing.assert_array_equal(rgb, src[..., :3])

            p_multi = Path(td) / "multi.exr"
            h, w = 8, 10
            comb = np.random.default_rng(10).random((h, w, 4)).astype(np.float32)
            vec = np.random.default_rng(11).random((h, w, 4)).astype(np.float32) - 0.5
            # Write with W,X,Y,Z order to prove canonical sorting restores X,Y,Z,W
            packed = np.concatenate(
                [
                    comb[..., [3, 2, 1, 0]],
                    vec[..., [3, 0, 1, 2]],
                ],
                axis=-1,
            )
            M.write_exr(
                p_multi,
                packed,
                channel_names=(
                    "ViewLayer.Combined.A",
                    "ViewLayer.Combined.B",
                    "ViewLayer.Combined.G",
                    "ViewLayer.Combined.R",
                    "ViewLayer.Vector.W",
                    "ViewLayer.Vector.X",
                    "ViewLayer.Vector.Y",
                    "ViewLayer.Vector.Z",
                ),
            )
            passes = M.read_exr_passes(p_multi)
            np.testing.assert_array_equal(passes["Combined"], comb)
            np.testing.assert_array_equal(passes["Vector"], vec)


class MeasureHelpers(unittest.TestCase):
    def test_default_cpu_threads_cap(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("BEVEL_CPU_THREADS", None)
            with mock.patch("os.cpu_count", return_value=24):
                self.assertEqual(bevel_measure.default_cpu_threads(), 14)
            with mock.patch("os.cpu_count", return_value=1):
                self.assertEqual(bevel_measure.default_cpu_threads(), 1)
        with mock.patch.dict(os.environ, {"BEVEL_CPU_THREADS": "8"}):
            self.assertEqual(bevel_measure.default_cpu_threads(), 8)

    def test_scene_file_mapping(self):
        self.assertEqual(bevel_measure.scene_file("bsdf/glossy_furnace"), "bsdf/glossy_furnace.exr")
        self.assertEqual(bevel_measure.scene_file("golden:studio_metal"), "golden/studio_metal.exr")
        self.assertEqual(
            bevel_measure.scene_file("motion_blur/shutter_moving_object_center#f2"),
            "motion_blur/shutter_moving_object_center__f2.exr",
        )

    def test_reset_bevel_switches_sets_stock_mode(self):
        class _FakeProp:
            def __init__(self, ident: str):
                self.identifier = ident

        class _FakeRna:
            def __init__(self, idents: list[str]):
                self.properties = [_FakeProp(i) for i in idents]

        class _FakeCycles:
            def __init__(self):
                self.bevel_mode = "BEVEL"
                self.bevel_pipe_image_dedupe = True
                self._set = {"bevel_pipe_image_dedupe"}
                self.bl_rna = _FakeRna(["bevel_mode", "bevel_pipe_image_dedupe", "samples"])

            def is_property_set(self, prop_id: str) -> bool:
                return prop_id in self._set

            def property_unset(self, prop_id: str) -> None:
                self._set.discard(prop_id)

        class _FakeScene:
            def __init__(self):
                self.cycles = _FakeCycles()
                self.view_layers = []
                self.world = None
                self.objects = []

        sc = _FakeScene()
        unset = bevel_measure.reset_bevel_switches(sc, stock_mode=True)
        self.assertEqual(unset, ["scene.cycles.bevel_pipe_image_dedupe"])
        self.assertEqual(sc.cycles.bevel_mode, "STOCK")

    def test_cli_diff_with_mocked_reader(self):
        with tempfile.TemporaryDirectory() as td:
            pa = Path(td) / "a.exr"
            pb = Path(td) / "b.exr"
            pa.write_bytes(b"a")
            pb.write_bytes(b"b")
            img_a = flat_rgba(0.5)
            img_b = flat_rgba(0.51)
            with mock.patch.object(M, "read_rgba", side_effect=[img_a, img_b]):
                rc, results, _, stderr = run_cli(["diff", str(pa), str(pb), "--max-abs-zero"])
            self.assertEqual(rc, 1, stderr)
            self.assertEqual(len(results), 1)
            self.assertAlmostEqual(results[0]["psnr_db"], 40.0, places=3)


def _checker(h: int = 128, w: int = 128, lo: float = 0.4, hi: float = 0.6) -> np.ndarray:
    """1-px checker, RGB equal, so luma alternates lo / hi."""
    yy, xx = np.mgrid[0:h, 0:w]
    v = np.where((yy + xx) % 2 == 0, lo, hi).astype(np.float64)
    return np.repeat(v[..., None], 3, axis=2)


class DetailError(unittest.TestCase):
    """Denoised-detail metric (log-luma high-pass vs the reference)."""

    def test_detail_error_identical(self):
        ref = _checker()
        d = M.detail_error(ref.copy(), ref)
        self.assertAlmostEqual(d["detail_error"], 0.0, delta=1e-12)
        self.assertAlmostEqual(d["corr"], 1.0, delta=1e-12)
        self.assertAlmostEqual(d["amp_ratio"], 1.0, delta=1e-12)
        self.assertEqual(d["mask_fraction"], 1.0)

    def test_detail_error_flat_is_one(self):
        ref = _checker()
        d = M.detail_error(np.full_like(ref, 0.5), ref)
        self.assertAlmostEqual(d["detail_error"], 1.0, delta=1e-9)
        self.assertLess(d["amp_ratio"], 1e-6)

    def test_detail_error_blur(self):
        ref = _checker()
        test = np.stack([M.gaussian_blur(ref[..., c], 3.0) for c in range(3)], axis=2)
        d = M.detail_error(test, ref)
        self.assertGreaterEqual(d["detail_error"], 0.98)
        self.assertLessEqual(d["detail_error"], 1.02)

    def test_detail_error_scale_invariant(self):
        ref = _checker()
        self.assertLess(M.detail_error(4.0 * ref, ref)["detail_error"], 1e-3)

    def test_detail_error_noise_raises(self):
        ref = _checker()
        rng = np.random.default_rng(0)
        test = ref * (1.0 + rng.normal(0.0, 0.1, ref.shape))
        d = M.detail_error(test, ref)
        self.assertGreaterEqual(d["detail_error"], 0.1)
        self.assertLessEqual(d["detail_error"], 0.5)

    def test_detail_mask_selects_detail(self):
        ref = _checker()
        ref[:, 64:, :] = 0.5
        mask = M.detail_mask(ref)
        self.assertEqual(mask.dtype, np.bool_)
        self.assertEqual(mask.shape, ref.shape[:2])
        d = M.detail_error(ref, ref, mask=mask)
        self.assertAlmostEqual(d["mask_fraction"], 0.20, delta=0.01)
        self.assertGreaterEqual(mask[:, :64].sum() / mask.sum(), 0.95)

    def test_detail_error_raises(self):
        ref = _checker()
        with self.assertRaises(ValueError):
            M.detail_error(ref[:64], ref)
        with self.assertRaises(ValueError):
            M.detail_error(ref, ref, mask=np.zeros(ref.shape[:2], bool))
        flat_ref = np.full_like(ref, 0.5)
        with self.assertRaises(ValueError):
            M.detail_error(ref, flat_ref)


class TemporalMetrics(unittest.TestCase):
    """Sequence metrics (effective gain, region bias, temporal residual)."""

    def test_noisy_gain_ideal(self):
        rng = np.random.default_rng(0)
        refs, single, accum = [], [], []
        for _ in range(8):
            ref = np.full((64, 64, 3), 0.5, np.float32)
            refs.append(ref)
            single.append(ref + rng.normal(0.0, 0.1, ref.shape).astype(np.float32))
            accum.append(ref + rng.normal(0.0, 0.1 / math.sqrt(7.0), ref.shape).astype(np.float32))
        self.assertAlmostEqual(M.noisy_gain(single, accum, refs), 7.0, delta=0.5)

    def test_noisy_gain_mask_and_errors(self):
        ref = flat(0.5)
        noisy = ref.copy()
        noisy[:16] += 0.2  # error only in the top half
        mask = np.zeros(ref.shape[:2], bool)
        mask[16:] = True
        with self.assertRaises(ValueError):
            M.noisy_gain([noisy], [ref], [ref], mask=mask)  # accum error 0 -> undefined
        with self.assertRaises(ValueError):
            M.noisy_gain([noisy], [noisy, noisy], [ref])

    def test_relmse_trim_matches_analyzer_formula(self):
        rng = np.random.default_rng(5)
        ref = rng.random((32, 32, 3)).astype(np.float32)
        test = ref + rng.normal(0, 0.05, ref.shape).astype(np.float32)
        lr = 0.2126 * ref[..., 0] + 0.7152 * ref[..., 1] + 0.0722 * ref[..., 2]
        err = ((test.astype(np.float64) - ref) ** 2).mean(axis=2) / (lr.astype(np.float64) ** 2 + 1e-2)
        flat_err = np.sort(err.ravel())
        want = flat_err[: max(1, int(flat_err.size * 0.999))].mean()
        self.assertAlmostEqual(M.relmse_trim(test, ref), want, places=9)

    def test_equivalent_spp_interp(self):
        ladder = {32: 0.04, 64: 0.02, 128: 0.01}
        self.assertAlmostEqual(M.equivalent_spp(0.014142, ladder), 90.5, delta=0.5)
        self.assertAlmostEqual(M.equivalent_spp(0.04, ladder), 32.0, places=6)
        info = M.equivalent_spp_info(0.014142, ladder)
        self.assertEqual(info["flag"], "ok")

    def test_equivalent_spp_out_of_range_flags(self):
        ladder = {32: 0.04, 64: 0.02, 128: 0.01}
        # Within one octave beyond the ladder: extrapolated along the end segment, flagged.
        info = M.equivalent_spp_info(0.0075, ladder)
        self.assertEqual(info["flag"], "extrapolated")
        self.assertAlmostEqual(info["spp"], 128 * 0.01 / 0.0075, delta=0.5)
        info = M.equivalent_spp_info(0.06, ladder)
        self.assertEqual(info["flag"], "extrapolated")
        # More than one octave beyond: inf (better than the ladder) / 0 (worse), flagged.
        info = M.equivalent_spp_info(0.001, ladder)
        self.assertEqual((info["spp"], info["flag"]), (math.inf, "above_range"))
        self.assertEqual(M.equivalent_spp(0.001, ladder), math.inf)
        info = M.equivalent_spp_info(1.0, ladder)
        self.assertEqual((info["spp"], info["flag"]), (0.0, "below_range"))
        with self.assertRaises(ValueError):
            M.equivalent_spp(0.01, {})

    def test_region_masks(self):
        h, w = 100, 100
        share = np.zeros((h, w), np.float32)
        share[:, :20] = 0.1   # diffuse 20 %
        share[:, 20:50] = 0.4  # neither 30 %
        share[:, 50:] = 0.9    # glossy 50 %
        depth = np.full((h, w), 2.0, np.float32)
        depth[:, 70:] = 4.0  # one vertical depth edge between columns 69 and 70
        ref = np.full((h, w, 3), 0.2, np.float32)
        ref[:10, :10] = 5.0  # 1 % brightest pixels
        weight = np.full((h, w), 7.0, np.float32)
        weight[:5] = 1.0  # 5 % disoccluded rows
        m = M.region_masks(ref, share, depth, weight=weight, radius=3)
        frac = {k: float(v.mean()) for k, v in m.items()}
        self.assertAlmostEqual(frac["all"], 1.0)
        self.assertAlmostEqual(frac["diffuse"], 0.20, delta=0.01)
        self.assertAlmostEqual(frac["glossy"], 0.50, delta=0.01)
        self.assertAlmostEqual(frac["highlight"], 0.01, delta=0.01)
        self.assertTrue(m["highlight"][:10, :10].all())
        # Central differences mark columns 69 and 70; dilated 2 px each side -> 6 columns.
        self.assertAlmostEqual(frac["silhouette"], 0.06, delta=0.01)
        self.assertTrue(m["silhouette"][:, 67:73].all())
        self.assertAlmostEqual(frac["disocclusion"], 0.05, delta=0.01)
        self.assertNotIn("disocclusion", M.region_masks(ref, share, depth))

    def test_region_bias(self):
        rng = np.random.default_rng(2)
        share = np.zeros((32, 32), np.float32)
        share[:, 16:] = 0.9
        depth = np.ones((32, 32), np.float32)
        refs = [rng.random((32, 32, 3)).astype(np.float32) + 0.1 for _ in range(3)]
        masks = [M.region_masks(r, share, depth) for r in refs]
        tests = []
        for r, m in zip(refs, masks):
            t = r.copy()
            t[m["glossy"]] *= 1.02
            tests.append(t)
        b = M.region_bias(tests, refs, masks)
        self.assertAlmostEqual(b["glossy"], 0.02, places=5)
        self.assertAlmostEqual(b["diffuse"], 0.0, places=6)
        self.assertGreater(b["all"], 0.0)
        # One mask dict shared by every frame gives the same answer.
        b1 = M.region_bias(tests, refs, masks[0])
        self.assertAlmostEqual(b1["glossy"], 0.02, places=5)

    def test_temporal_residual_static_zero(self):
        img = np.random.default_rng(4).random((32, 32, 3)).astype(np.float32)
        vec = np.zeros((32, 32, 4), np.float32)
        masks = {"all": np.ones((32, 32), bool), "diffuse": np.zeros((32, 32), bool)}
        masks["diffuse"][:8] = True
        r = M.temporal_residual([img, img, img], [vec, vec, vec], masks)
        self.assertEqual(r["all"], 0.0)
        self.assertEqual(r["diffuse"], 0.0)

    def test_temporal_residual_matches_warped_residual(self):
        rng = np.random.default_rng(6)
        frames = [rng.random((32, 32, 3)).astype(np.float32) for _ in range(3)]
        vecs = [rng.normal(0, 1.0, (32, 32, 4)).astype(np.float32) for _ in range(3)]
        r = M.temporal_residual(frames, vecs, {"all": np.ones((32, 32), bool)})
        want = []
        for k in range(1, 3):
            fx, fy = M.step_flow(vecs[k], -1)
            want.append(M.warped_residual(frames[k - 1], frames[k], fx, fy)["residual"])
        self.assertAlmostEqual(r["all"], float(np.mean(want)), places=4)

    def test_excess_residual_subtracts_ref(self):
        rng = np.random.default_rng(8)
        base = rng.random((32, 32, 3)).astype(np.float32) * 0.5
        refs = [base + 0.02 * k for k in range(4)]  # real change between frames: 0.02 * 255 levels
        tests = [r + rng.normal(0, 0.01, r.shape).astype(np.float32) for r in refs]
        vecs = [np.zeros((32, 32, 4), np.float32)] * 4
        masks = {"all": np.ones((32, 32), bool)}
        rt = M.temporal_residual(tests, vecs, masks)["all"]
        rr = M.temporal_residual(refs, vecs, masks)["all"]
        self.assertAlmostEqual(rr, 0.02 * 255.0, places=3)
        ex = M.excess_residual(tests, refs, vecs, masks)
        self.assertAlmostEqual(ex["all"], rt - rr, places=9)
        self.assertEqual(M.excess_residual(refs, refs, vecs, masks)["all"], 0.0)

    def test_seed_flicker_per_region(self):
        a = [flat(0.2, 32, 32)] * 2
        b = [flat(0.2, 32, 32).copy() for _ in range(2)]
        for img in b:
            img[:16] += 4.0 / 255.0
        masks = {"all": np.ones((32, 32), bool), "top": np.zeros((32, 32), bool)}
        masks["top"][:16] = True
        f = M.seed_flicker(a, b, masks)
        self.assertAlmostEqual(f["top"]["mean"], 4.0, places=3)
        self.assertAlmostEqual(f["all"]["mean"], 2.0, places=3)
        self.assertAlmostEqual(f["all"]["over2"], 50.0, places=3)

    def test_view_share(self):
        h, w = 24, 24
        comb = np.full((h, w, 3), 1.0, np.float32)
        passes = {"Combined": np.concatenate([comb, np.ones((h, w, 1), np.float32)], -1)}
        for name in ("GlossDir", "GlossInd", "TransDir", "TransInd"):
            passes[name] = np.full((h, w, 3), 0.2, np.float32)
        for name in ("GlossCol", "TransCol"):
            passes[name] = np.ones((h, w, 3), np.float32)
        s = M.view_share(passes)
        np.testing.assert_allclose(s, 0.8, atol=1e-5)
        np.testing.assert_allclose(M.view_share({"Combined": passes["Combined"]}), 0.0)
        long_names = {"Combined": passes["Combined"]}
        for kind in ("Glossy", "Transmission"):
            for part in ("Direct", "Indirect"):
                long_names[f"{kind} {part}"] = np.full((h, w, 3), 0.2, np.float32)
            long_names[f"{kind} Color"] = np.full((h, w, 3), 0.5, np.float32)
        np.testing.assert_allclose(M.view_share(long_names), 0.4, atol=1e-5)

    def test_sequence_detail(self):
        ref = _checker()
        d = M.sequence_detail([ref, ref], [ref, ref])
        self.assertAlmostEqual(d, 0.0, places=9)


def main():
    sys.argv = [__file__] + (sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])
    unittest.main()


if __name__ == "__main__":
    main()
