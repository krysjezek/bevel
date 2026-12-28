# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Verify the built-in OCIO ``Reinhard`` (``x / (1 + x)``) View Transform.

Checks:
- Factory startup default View Transform remains ``AgX``.
- ``Reinhard`` is selectable on ``sRGB``, ``Display P3``, ``Rec.1886``, and
  ``Rec.2020`` displays, alongside existing view transforms.
- End-to-end ``Image.save_render`` under ``Reinhard`` (both ``exposure = 0.0``
  and ``exposure = +1.0``) matches the exact analytical ``sRGB_OETF(e*x / (1 + e*x))``
  formula across HDR radiance patches ``0..10000``, colored patches, and negative
  wide-gamut values:
  - 8-bit PNG: ``<= 1 / 255`` (and ``0`` LSB without dithering).
  - 16-bit PNG: ``< 2e-4`` encoded sRGB and ``< 1e-4`` display-linear, with 0 NaNs.
- ``Reinhard sRGB`` View Inverse color space is registered and usable.
"""

from __future__ import annotations

import math
from pathlib import Path
import struct
import sys
import tempfile
import unittest
import zlib

import bpy


GRAY_PATCHES: tuple[float, ...] = (
    0.0,
    0.001,
    0.01,
    0.05,
    0.18,
    0.5,
    1.0,
    2.0,
    4.0,
    5.0,
    10.0,
    50.0,
    100.0,
    1000.0,
    10000.0,
)

COLOR_PATCHES: tuple[tuple[float, float, float], ...] = (
    (2.0, 0.5, 0.1),
    (10.0, 0.05, 100.0),
    (-0.5, 0.5, -10.0),
)

ALL_PATCHES: tuple[tuple[float, float, float], ...] = tuple(
    (v, v, v) for v in GRAY_PATCHES
) + COLOR_PATCHES


def srgb_oetf(linear: float) -> float:
    """Exact IEC 61966-2-1 sRGB OETF (linear -> encoded sRGB)."""
    if linear <= 0.0:
        return 0.0
    if linear <= 0.0031308:
        return 12.92 * linear
    return 1.055 * (linear ** (1.0 / 2.4)) - 0.055


def srgb_eotf(encoded: float) -> float:
    """Exact IEC 61966-2-1 sRGB EOTF (encoded sRGB -> linear)."""
    if encoded <= 0.0:
        return 0.0
    if encoded <= 0.04045:
        return encoded / 12.92
    return ((encoded + 0.055) / 1.055) ** 2.4


def reinhard_linear(x: float, exposure: float = 0.0) -> float:
    """Exact photographic Reinhard tone map ``(e*x) / (1 + e*x)`` clamped at 0."""
    scaled = x * (2.0 ** exposure)
    if scaled <= 0.0:
        return 0.0
    return scaled / (1.0 + scaled)


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def read_png_rgb_normalized(path: Path) -> tuple[int, int, int, list[tuple[float, float, float]]]:
    """Decode an 8-bit or 16-bit RGB/RGBA PNG to exact normalized ``[0, 1]`` RGB samples."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a PNG file: {path}")

    pos = 8
    width = height = bit_depth = color_type = 0
    idat_parts: list[bytes] = []
    while pos < len(data):
        length, chunk_type = struct.unpack(">I4s", data[pos : pos + 8])
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", chunk
            )
            if comp != 0 or filt != 0 or interlace != 0:
                raise ValueError("Unsupported PNG encoding flags")
        elif chunk_type == b"IDAT":
            idat_parts.append(chunk)
        elif chunk_type == b"IEND":
            break

    channels = {2: 3, 6: 4}.get(color_type)
    if channels is None or bit_depth not in (8, 16):
        raise ValueError(f"Unsupported PNG color_type={color_type}, bit_depth={bit_depth}")

    raw = zlib.decompress(b"".join(idat_parts))
    bytes_per_sample = bit_depth // 8
    bpp = channels * bytes_per_sample
    stride = width * bpp

    rows: list[bytearray] = []
    prev = bytearray(stride)
    offset = 0
    for _ in range(height):
        ftype = raw[offset]
        offset += 1
        scan = bytearray(raw[offset : offset + stride])
        offset += stride
        if ftype == 0:
            pass
        elif ftype == 1:
            for i in range(bpp, stride):
                scan[i] = (scan[i] + scan[i - bpp]) & 0xFF
        elif ftype == 2:
            for i in range(stride):
                scan[i] = (scan[i] + prev[i]) & 0xFF
        elif ftype == 3:
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + ((left + prev[i]) >> 1)) & 0xFF
        elif ftype == 4:
            for i in range(stride):
                left = scan[i - bpp] if i >= bpp else 0
                up_left = prev[i - bpp] if i >= bpp else 0
                scan[i] = (scan[i] + _paeth(left, prev[i], up_left)) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter type {ftype}")
        rows.append(scan)
        prev = scan

    max_code = float((1 << bit_depth) - 1)
    fmt = ">B" if bit_depth == 8 else ">H"
    pixels: list[tuple[float, float, float]] = []
    # Return bottom-to-top rows to match Blender's image pixel ordering.
    for row in reversed(rows):
        for x in range(width):
            base = x * bpp
            r = struct.unpack_from(fmt, row, base)[0] / max_code
            g = struct.unpack_from(fmt, row, base + bytes_per_sample)[0] / max_code
            b = struct.unpack_from(fmt, row, base + 2 * bytes_per_sample)[0] / max_code
            pixels.append((r, g, b))
    return width, height, bit_depth, pixels


def make_patch_image(name: str, patches: tuple[tuple[float, float, float], ...]) -> bpy.types.Image:
    width = len(patches)
    img = bpy.data.images.new(name=name, width=width, height=1, alpha=True, float_buffer=True)
    img.colorspace_settings.name = "Linear Rec.709"
    flat: list[float] = []
    for r, g, b in patches:
        flat.extend((r, g, b, 1.0))
    img.pixels.foreach_set(flat)
    return img


class TestBevelReinhardViewTransform(unittest.TestCase):
    def setUp(self) -> None:
        bpy.ops.wm.read_factory_settings(use_empty=False)
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_factory_default_remains_agx(self) -> None:
        scene = bpy.context.scene
        self.assertEqual(scene.display_settings.display_device, "sRGB")
        self.assertEqual(scene.view_settings.view_transform, "AgX")

    def test_reinhard_selectable_across_displays(self) -> None:
        scene = bpy.context.scene
        for display in ("sRGB", "Display P3", "Rec.1886", "Rec.2020"):
            scene.display_settings.display_device = display
            scene.view_settings.view_transform = "Reinhard"
            self.assertEqual(scene.view_settings.view_transform, "Reinhard")
            self.assertEqual(scene.view_settings.look, "None")

        # Existing built-in sRGB view transforms must remain intact.
        scene.display_settings.display_device = "sRGB"
        for vt in ("Standard", "AgX", "Filmic", "Khronos PBR Neutral", "Reinhard"):
            scene.view_settings.view_transform = vt
            self.assertEqual(scene.view_settings.view_transform, vt)

    def _save_and_read(
        self,
        img: bpy.types.Image,
        *,
        display: str,
        exposure: float,
        color_depth: str,
        tag: str,
    ) -> list[tuple[float, float, float]]:
        scene = bpy.context.scene
        scene.display_settings.display_device = display
        scene.view_settings.view_transform = "Reinhard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = exposure
        scene.view_settings.gamma = 1.0
        scene.view_settings.use_curve_mapping = False
        scene.render.dither_intensity = 0.0
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = color_depth
        scene.render.image_settings.compression = 0

        out_path = self.tmp / f"reinhard_{tag}_{color_depth}b.png"
        img.save_render(str(out_path), scene=scene)
        width, height, depth, pixels = read_png_rgb_normalized(out_path)
        self.assertEqual(width, len(ALL_PATCHES))
        self.assertEqual(height, 1)
        self.assertEqual(depth, int(color_depth))
        return pixels

    def test_exact_reinhard_accuracy_srgb(self) -> None:
        img = make_patch_image("ReinhardPatches", ALL_PATCHES)
        max_err_8bit = 0.0
        max_lsb_8bit = 0
        max_srgb_err_16bit = 0.0
        max_lin_err_16bit = 0.0

        for exposure in (0.0, 1.0):
            tag = f"exp_{exposure:+.1f}".replace("+", "p").replace("-", "m")
            px8 = self._save_and_read(
                img, display="sRGB", exposure=exposure, color_depth="8", tag=tag
            )
            px16 = self._save_and_read(
                img, display="sRGB", exposure=exposure, color_depth="16", tag=tag
            )

            for i, rgb_in in enumerate(ALL_PATCHES):
                for c in range(3):
                    x = rgb_in[c]
                    expected_lin = reinhard_linear(x, exposure=exposure)
                    expected_srgb = srgb_oetf(expected_lin)

                    got8 = px8[i][c]
                    got16 = px16[i][c]
                    self.assertFalse(math.isnan(got8) or math.isinf(got8))
                    self.assertFalse(math.isnan(got16) or math.isinf(got16))

                    # Negative inputs must clamp cleanly to 0.0 without inversion.
                    if x <= 0.0:
                        self.assertEqual(got8, 0.0)
                        self.assertEqual(got16, 0.0)

                    err8 = abs(got8 - expected_srgb)
                    lsb8 = abs(round(got8 * 255.0) - round(expected_srgb * 255.0))
                    max_err_8bit = max(max_err_8bit, err8)
                    max_lsb_8bit = max(max_lsb_8bit, lsb8)
                    self.assertLessEqual(
                        err8,
                        1.0 / 255.0,
                        f"8-bit mismatch at patch {i} ch {c} (x={x}, exp={exposure}): "
                        f"got={got8:.6f}, expected={expected_srgb:.6f}",
                    )
                    self.assertEqual(
                        lsb8,
                        0,
                        f"8-bit LSB mismatch at patch {i} ch {c} (x={x}, exp={exposure}): "
                        f"got_u8={round(got8 * 255.0)}, expected_u8={round(expected_srgb * 255.0)}",
                    )

                    err16_srgb = abs(got16 - expected_srgb)
                    got16_lin = srgb_eotf(got16)
                    err16_lin = abs(got16_lin - expected_lin)
                    max_srgb_err_16bit = max(max_srgb_err_16bit, err16_srgb)
                    max_lin_err_16bit = max(max_lin_err_16bit, err16_lin)
                    self.assertLess(
                        err16_srgb,
                        2e-4,
                        f"16-bit sRGB mismatch at patch {i} ch {c} (x={x}, exp={exposure}): "
                        f"got={got16:.6f}, expected={expected_srgb:.6f}",
                    )
                    self.assertLess(
                        err16_lin,
                        1e-4,
                        f"16-bit linear mismatch at patch {i} ch {c} (x={x}, exp={exposure}): "
                        f"got={got16_lin:.6f}, expected={expected_lin:.6f}",
                    )

        print(
            f"[REINHARD ACCURACY] max_8bit_lsb={max_lsb_8bit} "
            f"max_8bit_err={max_err_8bit:.6f} "
            f"max_16bit_srgb_err={max_srgb_err_16bit:.3e} "
            f"max_16bit_linear_err={max_lin_err_16bit:.3e}"
        )

    def test_other_displays_render_cleanly(self) -> None:
        img = make_patch_image("ReinhardMultiDisplay", ALL_PATCHES)
        for display in ("Display P3", "Rec.1886", "Rec.2020"):
            px16 = self._save_and_read(
                img,
                display=display,
                exposure=0.0,
                color_depth="16",
                tag=display.replace(" ", "_").replace(".", "_"),
            )
            # Patch 0 is black (0, 0, 0), patch 6 is x=1.0 -> linear 0.5.
            self.assertEqual(px16[0], (0.0, 0.0, 0.0))
            for r, g, b in px16:
                for v in (r, g, b):
                    self.assertFalse(math.isnan(v) or math.isinf(v))
                    self.assertGreaterEqual(v, 0.0)
                    self.assertLessEqual(v, 1.0)
            # Neutral gray x=1.0 should remain neutral and strictly inside (0, 1).
            r1, g1, b1 = px16[6]
            self.assertAlmostEqual(r1, g1, delta=1e-3)
            self.assertAlmostEqual(g1, b1, delta=1e-3)
            self.assertGreater(r1, 0.5)
            self.assertLess(r1, 0.9)

    def test_view_inverse_colorspace_roundtrip(self) -> None:
        patches = ((0.0, 0.0, 0.0), (0.18, 0.18, 0.18), (1.0, 1.0, 1.0), (4.0, 4.0, 4.0))
        img = make_patch_image("ReinhardInverseSrc", patches)
        scene = bpy.context.scene
        scene.display_settings.display_device = "sRGB"
        scene.view_settings.view_transform = "Reinhard"
        scene.view_settings.look = "None"
        scene.view_settings.exposure = 0.0
        scene.view_settings.gamma = 1.0
        scene.view_settings.use_curve_mapping = False
        scene.render.dither_intensity = 0.0
        scene.render.image_settings.file_format = "PNG"
        scene.render.image_settings.color_mode = "RGB"
        scene.render.image_settings.color_depth = "16"
        png_path = self.tmp / "reinhard_fwd.png"
        img.save_render(str(png_path), scene=scene)

        loaded = bpy.data.images.load(str(png_path))
        loaded.colorspace_settings.name = "Reinhard sRGB"
        self.assertEqual(loaded.colorspace_settings.name, "Reinhard sRGB")

        scene.render.image_settings.file_format = "OPEN_EXR"
        scene.render.image_settings.color_depth = "32"
        exr_path = self.tmp / "reinhard_inv.exr"
        loaded.save_render(str(exr_path), scene=scene)

        inv = bpy.data.images.load(str(exr_path))
        px = list(inv.pixels)
        for i, (r, _, _) in enumerate(patches):
            got = px[i * 4]
            self.assertFalse(math.isnan(got) or math.isinf(got))
            self.assertLess(
                abs(got - r),
                2e-3,
                f"View Inverse round-trip mismatch at x={r}: got={got:.6f}",
            )


def main() -> None:
    argv = [sys.argv[0]]
    if "--" in sys.argv:
        argv.extend(sys.argv[sys.argv.index("--") + 1 :])
    unittest.main(argv=argv, exit=True)


if __name__ == "__main__":
    main()
