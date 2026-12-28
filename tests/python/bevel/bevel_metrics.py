# SPDX-FileCopyrightText: 2026 Bevel contributors
# SPDX-License-Identifier: GPL-2.0-or-later

"""Pure-numpy + OpenImageIO 3.1 image metrics and EXR I/O for Bevel tests."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

try:
    import OpenImageIO as oiio
except ImportError:  # pragma: no cover - system Python without bundled OIIO
    oiio = None

try:
    import flip_evaluator as _flip_evaluator
except ImportError:
    _flip_evaluator = None


_CANONICAL_SUFFIX_ORDER: dict[str, int] = {
    "R": 0,
    "G": 1,
    "B": 2,
    "A": 3,
    "X": 0,
    "Y": 1,
    "Z": 2,
    "W": 3,
}

_RGBA_SUFFIX_ORDER: dict[str, int] = {
    "R": 0,
    "G": 1,
    "B": 2,
    "A": 3,
}


def _require_oiio() -> Any:
    if oiio is None:
        raise ImportError(
            "OpenImageIO is required for EXR/image file I/O (available in Blender's bundled Python)."
        )
    return oiio


def _canonical_channel_permutation(channel_names: list[str]) -> list[int] | None:
    """Return canonical RGBA channel indices if channel_names are an RGBA permutation."""
    if not channel_names or len(channel_names) > 4:
        return None
    suffixes = [name.rsplit(".", 1)[-1].upper() for name in channel_names]
    if len(set(suffixes)) != len(suffixes):
        return None
    if not all(s in _RGBA_SUFFIX_ORDER for s in suffixes):
        return None
    order = sorted(range(len(suffixes)), key=lambda i: _RGBA_SUFFIX_ORDER[suffixes[i]])
    if order == list(range(len(suffixes))):
        return None
    return order


def read_rgba(path: Path | str) -> np.ndarray:
    """Read an image as HxWx4 float32, top row first.

    EXR stays linear. PNG/TIFF keep their encoded 0..1 values (not linearised).
    OpenEXR alphabetical channel ordering (e.g. A,B,G,R or B,G,R) is normalised
    to canonical R,G,B,A. A missing alpha channel is filled with 1.0.
    """
    mod = _require_oiio()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Image not found: {p}")
    inp = mod.ImageInput.open(str(p))
    if inp is None:
        raise ValueError(f"Cannot open image {p}: {mod.geterror()}")
    try:
        spec = inp.spec()
        names = list(getattr(spec, "channelnames", ()) or ())
        data = inp.read_image("float")
        if data is None:
            raise ValueError(f"Cannot read image {p}: {inp.geterror()}")
    finally:
        inp.close()

    arr = np.asarray(data, dtype=np.float32)
    if arr.ndim == 2:
        h, w = arr.shape
        out = np.empty((h, w, 4), dtype=np.float32)
        out[..., 0] = arr
        out[..., 1] = arr
        out[..., 2] = arr
        out[..., 3] = 1.0
        return out

    perm = _canonical_channel_permutation(names)
    if perm is not None and len(perm) == arr.shape[2]:
        arr = arr[..., perm]

    h, w, c = arr.shape
    if c == 4:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if c == 3:
        out = np.empty((h, w, 4), dtype=np.float32)
        out[..., :3] = arr
        out[..., 3] = 1.0
        return out
    if c == 1:
        out = np.empty((h, w, 4), dtype=np.float32)
        out[..., :3] = arr
        out[..., 3] = 1.0
        return out
    if c == 2:
        out = np.empty((h, w, 4), dtype=np.float32)
        out[..., 0] = arr[..., 0]
        out[..., 1] = arr[..., 0]
        out[..., 2] = arr[..., 0]
        out[..., 3] = arr[..., 1]
        return out
    return np.ascontiguousarray(arr[..., :4], dtype=np.float32)


def write_exr(
    path: Path | str,
    rgba: np.ndarray,
    channel_names: tuple[str, ...] | None = None,
) -> None:
    """Write an HxWxC float32 array as a ZIP-compressed EXR."""
    mod = _require_oiio()
    p = Path(path)
    arr = np.ascontiguousarray(rgba, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D HxWxC array, got shape {arr.shape}")
    h, w, c = arr.shape
    spec = mod.ImageSpec(w, h, c, "float")
    spec.attribute("compression", "zip")
    if channel_names is not None:
        if len(channel_names) != c:
            raise ValueError(f"channel_names length {len(channel_names)} != channels {c}")
        spec.channelnames = tuple(channel_names)
    out = mod.ImageOutput.create(str(p))
    if out is None:
        raise ValueError(f"Cannot create EXR {p}: {mod.geterror()}")
    if not out.open(str(p), spec):
        err = out.geterror()
        out.close()
        raise ValueError(f"Cannot open EXR {p}: {err}")
    try:
        ok = out.write_image(arr)
        if not ok:
            raise ValueError(f"Failed writing EXR {p}: {out.geterror()}")
    finally:
        out.close()


def read_exr_passes(path: Path | str) -> dict[str, np.ndarray]:
    """Read a single-part or multi-part EXR into {pass_name: HxWxN float32}.

    Iterates all subimages using OIIO 3.1 `seek_subimage(sub, 0)`.
    Channels are grouped by the second-to-last dot-separated part
    (e.g. 'ViewLayer.Vector.X' -> 'Vector'). Channels with no dot go to 'rgba'.
    Within each pass, standard R/G/B/A and X/Y/Z/W suffixes are canonically
    ordered (fixing OpenEXR's alphabetical W,X,Y,Z / A,B,G,R storage order).
    """
    mod = _require_oiio()
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"EXR not found: {p}")
    inp = mod.ImageInput.open(str(p))
    if inp is None:
        raise ValueError(f"Cannot open EXR {p}: {mod.geterror()}")

    groups: dict[str, list[tuple[int, str, np.ndarray]]] = {}
    seq = 0
    try:
        sub = 0
        while True:
            if sub > 0 and not inp.seek_subimage(sub, 0):
                break
            spec = inp.spec()
            names = list(spec.channelnames)
            data = inp.read_image("float")
            if data is None:
                raise ValueError(f"Cannot read EXR {p}: {inp.geterror()}")
            arr = np.asarray(data, dtype=np.float32)
            if arr.ndim == 2:
                arr = arr[..., None]
            for i, full in enumerate(names):
                parts = full.split(".")
                if len(parts) >= 2:
                    key, suffix = parts[-2], parts[-1]
                else:
                    key, suffix = "rgba", parts[0]
                groups.setdefault(key, []).append((seq, suffix, arr[..., i]))
                seq += 1
            sub += 1
    finally:
        inp.close()

    result: dict[str, np.ndarray] = {}
    for key, entries in groups.items():
        if all(s.upper() in _CANONICAL_SUFFIX_ORDER for _, s, _ in entries):
            entries = sorted(entries, key=lambda e: (_CANONICAL_SUFFIX_ORDER[e[1].upper()], e[0]))
        result[key] = np.ascontiguousarray(
            np.stack([ch for _, _, ch in entries], axis=-1),
            dtype=np.float32,
        )
    return result


def read_exr_rgb(path: Path | str, pass_name: str | None = None) -> np.ndarray:
    """Read an RGB HxWx3 float32 array from a single-part or multi-part EXR.

    Uses `read_exr_passes` so multi-part Blender 5.3 EXRs and OpenEXR alphabetical
    channel ordering are handled canonically.
    """
    passes = read_exr_passes(path)
    if not passes:
        raise ValueError(f"No passes found in EXR: {path}")

    if pass_name is not None:
        if pass_name not in passes:
            known = sorted(passes.keys())
            raise KeyError(f"Pass {pass_name!r} not found in {path}; available: {known}")
        arr = passes[pass_name]
    else:
        arr = None
        for preferred in ("Combined", "rgba", "Beauty"):
            if preferred in passes:
                arr = passes[preferred]
                break
        if arr is None:
            for candidate in passes.values():
                if candidate.shape[-1] >= 3:
                    arr = candidate
                    break
        if arr is None:
            arr = next(iter(passes.values()))

    c = arr.shape[-1]
    if c >= 3:
        return np.ascontiguousarray(arr[..., :3], dtype=np.float32)
    if c == 1:
        return np.ascontiguousarray(np.repeat(arr, 3, axis=-1), dtype=np.float32)
    out = np.zeros((*arr.shape[:2], 3), dtype=np.float32)
    out[..., :c] = arr
    return out


def luma709(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 luminance from RGB, RGBA, or 2D grayscale image."""
    if rgb.ndim == 2:
        return np.asarray(rgb, dtype=np.float32)
    return (
        0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    ).astype(np.float32)


def luma601(rgb: np.ndarray) -> np.ndarray:
    """Rec.601 luminance matching standard display luma."""
    if rgb.ndim == 2:
        return np.asarray(rgb, dtype=np.float32)
    return (
        0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    ).astype(np.float32)


def assert_finite_nonblack(img: np.ndarray, label: str = "image") -> None:
    """Raise ValueError naming `label` if any pixel is non-finite or all RGB are 0."""
    arr = np.asarray(img)
    if arr.size == 0:
        raise ValueError(f"empty image for {label}")
    bad = int(np.count_nonzero(~np.isfinite(arr)))
    if bad:
        raise ValueError(f"non-finite pixels ({bad}) in {label}")
    rgb = arr[..., :3] if arr.ndim == 3 else arr
    if not np.any(rgb != 0):
        raise ValueError(f"black frame for {label}")


check_render_sane = assert_finite_nonblack


def _rgb_pair(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    ra = arr_a[..., :3] if arr_a.ndim == 3 else arr_a
    rb = arr_b[..., :3] if arr_b.ndim == 3 else arr_b
    return ra.astype(np.float64), rb.astype(np.float64)


def psnr(a: np.ndarray, b: np.ndarray, peak: float = 1.0) -> float:
    """PSNR in dB on RGB channels. Returns inf when MSE is 0."""
    ra, rb = _rgb_pair(a, b)
    diff = ra - rb
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return float(10.0 * math.log10((peak * peak) / mse))


psnr_db = psnr


def max_abs(a: np.ndarray, b: np.ndarray) -> float:
    """Maximum absolute difference across RGB channels."""
    ra, rb = _rgb_pair(a, b)
    return float(np.max(np.abs(ra - rb)))


def mean_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """Ratio of mean Rec.709 luminance mean(b) / mean(a)."""
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    mean_a = float(np.mean(luma709(arr_a), dtype=np.float64))
    mean_b = float(np.mean(luma709(arr_b), dtype=np.float64))
    if mean_a == 0.0:
        raise ValueError("Reference image has zero mean luma; cannot compute mean_ratio")
    return mean_b / mean_a


def diff_stats(a: np.ndarray, b: np.ndarray) -> dict[str, float | None]:
    """Compare two images: JSON-safe psnr_db (None if identical), max_abs, mean_ratio."""
    arr_a = np.asarray(a)
    arr_b = np.asarray(b)
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Shape mismatch: {arr_a.shape} vs {arr_b.shape}")
    na = int(np.count_nonzero(~np.isfinite(arr_a)))
    nb = int(np.count_nonzero(~np.isfinite(arr_b)))
    if na or nb:
        raise ValueError(f"Images contain non-finite pixels (a: {na}, b: {nb})")
    ratio = mean_ratio(arr_a, arr_b)
    p = psnr(arr_a, arr_b)
    m = max_abs(arr_a, arr_b)
    return {
        "psnr_db": None if math.isinf(p) else p,
        "max_abs": m,
        "mean_ratio": ratio,
    }


def flip(
    ref: np.ndarray,
    test: np.ndarray,
    dynamic_range: str = "LDR",
    *,
    required: bool = False,
) -> dict[str, float] | None:
    """Optional perceptual FLIP hook using `flip_evaluator` when installed.

    Returns `{"mean": ..., "p99": ..., "max": ...}` or `None` when
    `flip_evaluator` is unavailable and `required=False`.
    """
    arr_ref = np.asarray(ref, dtype=np.float32)
    arr_test = np.asarray(test, dtype=np.float32)
    if arr_ref.shape != arr_test.shape:
        raise ValueError(f"Shape mismatch: {arr_ref.shape} vs {arr_test.shape}")
    if _flip_evaluator is None:
        if required:
            raise ImportError("flip_evaluator is not installed")
        return None

    ref_rgb = np.ascontiguousarray(arr_ref[..., :3] if arr_ref.ndim == 3 else np.repeat(arr_ref[..., None], 3, axis=-1))
    test_rgb = np.ascontiguousarray(arr_test[..., :3] if arr_test.ndim == 3 else np.repeat(arr_test[..., None], 3, axis=-1))
    error_map, mean_val, _ = _flip_evaluator.evaluate(ref_rgb, test_rgb, dynamic_range)
    err = np.asarray(error_map, dtype=np.float64)
    return {
        "mean": float(mean_val),
        "p99": float(np.percentile(err, 99)),
        "max": float(np.max(err)),
    }


def identity_verdict(
    device_key: str,
    stats: dict[str, float | None],
    threshold_db: float | None,
    *,
    allow_floor: bool = False,
) -> tuple[bool, str]:
    """Return (pass, reason) for an off-identity comparison on device_key."""
    if device_key.startswith("CPU@") and not allow_floor:
        m = stats["max_abs"]
        if m == 0.0:
            return True, "bit-identical"
        return False, f"max_abs {m:g} > 0"
    if threshold_db is None:
        raise ValueError("threshold_db required for non-CPU device or allow_floor=True")
    p = stats["psnr_db"]
    if p is None:
        return True, "bit-identical"
    if p >= threshold_db:
        return True, f"{p:.2f} dB >= {threshold_db:.2f} dB"
    return False, f"{p:.2f} dB < {threshold_db:.2f} dB"


def gaussian_blur(img2d: np.ndarray, sigma: float) -> np.ndarray:
    """Separable 2D Gaussian blur matching scipy.ndimage.gaussian_filter defaults.

    Uses radius int(4.0 * sigma + 0.5) and np.pad(mode='symmetric').
    """
    if img2d.ndim != 2:
        raise ValueError(f"gaussian_blur expects 2D array, got shape {img2d.shape}")
    if sigma < 0:
        raise ValueError(f"sigma must be >= 0, got {sigma}")
    if sigma == 0:
        return np.array(img2d, copy=True)
    r = int(4.0 * sigma + 0.5)
    if r == 0:
        return np.array(img2d, copy=True)

    x = np.arange(-r, r + 1, dtype=np.float64)
    k = np.exp(-0.5 * (x / float(sigma)) ** 2)
    k /= k.sum()

    a = np.asarray(img2d, dtype=np.float64)
    h, w = a.shape

    pad_h = np.pad(a, ((0, 0), (r, r)), mode="symmetric")
    tmp = np.zeros_like(a)
    for i, wt in enumerate(k):
        tmp += wt * pad_h[:, i : i + w]

    pad_v = np.pad(tmp, ((r, r), (0, 0)), mode="symmetric")
    out = np.zeros_like(a)
    for i, wt in enumerate(k):
        out += wt * pad_v[i : i + h, :]

    out_dtype = np.result_type(img2d.dtype, np.float32)
    return out.astype(out_dtype, copy=False)


def highpass_rms(luma: np.ndarray, sigma: float = 1.5) -> float:
    """Standard deviation of luma - gaussian_blur(luma, sigma)."""
    a = np.asarray(luma, dtype=np.float64)
    hp = a - gaussian_blur(a, sigma)
    return float(np.std(hp))


def detail_signal(a_luma: np.ndarray, b_luma: np.ndarray, sigma: float = 1.5) -> dict[str, float]:
    """Separate shared fine detail from per-seed noise using two seeds of a render."""
    a = np.asarray(a_luma, dtype=np.float64)
    b = np.asarray(b_luma, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch: {a.shape} vs {b.shape}")
    ha = a - gaussian_blur(a, sigma)
    hb = b - gaussian_blur(b, sigma)
    cov = float(np.mean((ha - ha.mean()) * (hb - hb.mean())))
    detail_rms = float(math.sqrt(max(cov, 0.0)))
    noise_rms = float(math.sqrt(float(np.var(ha - hb)) / 2.0))
    return {
        "mean": float(a.mean()),
        "detail_rms": detail_rms,
        "noise_rms": noise_rms,
    }


DETAIL_FLOOR = 1e-10  # reference high-pass RMS at or below this counts as "no detail"


def _log_highpass(rgb: np.ndarray, sigma: float, eps: float) -> np.ndarray:
    """h = l - gaussian_blur(l, sigma) with l = log(luma709(rgb) + eps) (luma clipped at 0)."""
    arr = np.asarray(rgb)
    if arr.ndim == 3 and arr.shape[2] == 2:
        raise ValueError(f"expected RGB(A) or 2D luma, got shape {arr.shape}")
    a = arr.astype(np.float64)
    luma = a if a.ndim == 2 else 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    luma = np.maximum(luma, 0.0)  # Rec.709 in float64 (luma709 returns float32)
    l = np.log(luma + eps)
    return l - gaussian_blur(l, sigma)


def _box_filter(img2d: np.ndarray, window: int) -> np.ndarray:
    """Mean over a `window` x `window` box (symmetric padding) via an integral image."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    a = np.asarray(img2d, dtype=np.float64)
    r0, r1 = window // 2, window - 1 - window // 2
    p = np.pad(a, ((r0, r1), (r0, r1)), mode="symmetric")
    s = np.zeros((p.shape[0] + 1, p.shape[1] + 1))
    s[1:, 1:] = p.cumsum(axis=0).cumsum(axis=1)
    h, w = a.shape
    return (s[window:window + h, window:window + w] - s[:h, window:window + w]
            - s[window:window + h, :w] + s[:h, :w]) / float(window * window)


def detail_mask(ref_rgb: np.ndarray, sigma: float = 1.5, window: int = 9, keep: float = 0.20,
                eps: float = 0.01) -> np.ndarray:
    """Bool mask of the `keep` fraction of pixels with the densest reference detail.

    Detail density is the `window` x `window` box mean of `h_r**2` (`h_r` the log-luma high-pass
    of `detail_error`). Pixels at or above the `1 - keep` quantile are selected; ties at the
    threshold (flat regions, regular patterns) are broken in raster order so the mask holds
    exactly round(keep * N) pixels. Automatic, so production scenes need no annotation.
    """
    if not 0.0 < keep <= 1.0:
        raise ValueError(f"keep must be in (0, 1], got {keep}")
    density = _box_filter(_log_highpass(ref_rgb, sigma, eps) ** 2, window)
    n = density.size
    k = min(n, max(1, int(round(keep * n))))
    order = np.argsort(-density.ravel(), kind="stable")
    mask = np.zeros(n, dtype=bool)
    mask[order[:k]] = True
    return mask.reshape(density.shape)


def detail_error(test_rgb: np.ndarray, ref_rgb: np.ndarray, mask: np.ndarray | None = None,
                 sigma: float = 1.5, eps: float = 0.01) -> dict[str, float]:
    """How much of the reference's fine detail a (denoised) render keeps.

    With `l = log(luma709(rgb) + eps)` and `h = l - gaussian_blur(l, sigma)`, over mask `M`
    (all pixels when None): `detail_error = sum_M (h_t - h_r)^2 / sum_M h_r^2` (0 = identical
    detail, 1 = detail erased), `corr` = centred correlation of h_t and h_r, `amp_ratio` =
    sqrt(sum_M h_t^2 / sum_M h_r^2), `mask_fraction` = |M| / N. Log luma makes it exposure
    invariant. Raises ValueError on a shape mismatch, an empty mask or a reference without detail.
    """
    t, r = np.asarray(test_rgb), np.asarray(ref_rgb)
    if t.shape[:2] != r.shape[:2] or t.ndim != r.ndim:
        raise ValueError(f"Shape mismatch: {t.shape} vs {r.shape}")
    m = np.ones(r.shape[:2], dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if m.shape != r.shape[:2]:
        raise ValueError(f"mask shape {m.shape} != image shape {r.shape[:2]}")
    if not m.any():
        raise ValueError("empty detail mask")
    ht = _log_highpass(t, sigma, eps)[m]
    hr = _log_highpass(r, sigma, eps)[m]
    if not (np.all(np.isfinite(ht)) and np.all(np.isfinite(hr))):
        raise ValueError("non-finite values in detail high-pass")
    ref_energy = float(np.sum(hr * hr))
    # "== 0" up to blur round-off: a flat reference leaves ~1e-16 residue per pixel (RMS < 1e-10).
    if ref_energy <= hr.size * DETAIL_FLOOR ** 2:
        raise ValueError("reference has no detail in the mask (sum h_r^2 == 0)")
    tc, rc = ht - ht.mean(), hr - hr.mean()
    denom = math.sqrt(float(np.sum(tc * tc)) * float(np.sum(rc * rc)))
    return {
        "detail_error": float(np.sum((ht - hr) ** 2)) / ref_energy,
        "corr": float(np.sum(tc * rc)) / denom if denom > 0 else 0.0,
        "amp_ratio": math.sqrt(float(np.sum(ht * ht)) / ref_energy),
        "mask_fraction": float(m.mean()),
    }


def box(img: np.ndarray, f: int) -> np.ndarray:
    """Crop to multiples of f and return fxf block means with shape (H//f, W//f, C)."""
    if f <= 0:
        raise ValueError(f"box factor must be > 0, got {f}")
    h, w = img.shape[:2]
    c = img.shape[2] if img.ndim == 3 else 1
    a = img.reshape(h, w, c)[: h - h % f, : w - w % f]
    return a.reshape(h // f, f, w // f, f, c).mean(axis=(1, 3))


def flicker(images: list[np.ndarray]) -> dict[str, float]:
    """Pairwise instability in 8-bit display levels across seeds of the same frame."""
    if len(images) < 2:
        raise ValueError("flicker requires at least 2 images")
    rgbs = [img[..., :3].astype(np.float32, copy=False) for img in images]
    ref_shape = rgbs[0].shape
    for im in rgbs[1:]:
        if im.shape != ref_shape:
            raise ValueError(f"Shape mismatch in flicker inputs: {ref_shape} vs {im.shape}")

    vals = []
    blot = []
    use_box = ref_shape[0] >= 16 and ref_shape[1] >= 16
    boxed = [box(im, 16) for im in rgbs] if use_box else None
    for i in range(len(rgbs)):
        for j in range(i + 1, len(rgbs)):
            vals.append(np.abs(rgbs[i] - rgbs[j]).max(axis=2) * 255.0)
            if boxed is not None:
                blot.append(np.abs(boxed[i] - boxed[j]).max(axis=2) * 255.0)
            else:
                bm = np.abs(rgbs[i].mean(axis=(0, 1)) - rgbs[j].mean(axis=(0, 1))).max() * 255.0
                blot.append(np.array([[bm]], dtype=np.float32))

    d = np.stack(vals)
    b = np.stack(blot)
    return {
        "mean": float(d.mean()),
        "p99": float(np.percentile(d, 99)),
        "over2": float((d > 2.0).mean() * 100.0),
        "over5": float((d > 5.0).mean() * 100.0),
        "blotch_mean": float(b.mean()),
        "blotch_p99": float(np.percentile(b, 99)),
    }


def step_flow(v: np.ndarray, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract (fx, fy) flow from a Blender 4-channel Vector pass."""
    if step < 0:
        return v[..., 0], -v[..., 1]
    return -v[..., 2], v[..., 3]


def warp(img: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    """Bilinear backward warp sampling img at (x + fx, y + fy), top row first.

    Clamps coordinates to exact [0, w - 1] and [0, h - 1] bounds with
    `x1 = np.minimum(x0 + 1, w - 1)` so border pixels never incur a 1-px offset.
    """
    h, w = img.shape[:2]
    ys, xs = np.meshgrid(
        np.arange(h, dtype=np.float32),
        np.arange(w, dtype=np.float32),
        indexing="ij",
    )
    sx = np.clip(xs + fx, 0.0, float(w - 1))
    sy = np.clip(ys + fy, 0.0, float(h - 1))
    x0 = sx.astype(np.int32)
    y0 = sy.astype(np.int32)
    x1 = np.minimum(x0 + 1, w - 1)
    y1 = np.minimum(y0 + 1, h - 1)
    tx = (sx - x0)[..., None]
    ty = (sy - y0)[..., None]
    arr = img[..., None] if img.ndim == 2 else img
    out = (
        (arr[y0, x0] * (1.0 - tx) + arr[y0, x1] * tx) * (1.0 - ty)
        + (arr[y1, x0] * (1.0 - tx) + arr[y1, x1] * tx) * ty
    )
    if img.ndim == 2:
        out = out[..., 0]
    return out.astype(np.float32)


def warped_residual(
    prev: np.ndarray,
    cur: np.ndarray,
    fx: np.ndarray,
    fy: np.ndarray,
    crop: tuple[int, int, int, int] | None = None,
) -> dict[str, float]:
    """Residual between warp(prev, fx, fy) and cur in 8-bit display levels.

    For crops narrower or shorter than 16 px, falls back to whole-crop mean
    difference for `blotch` rather than returning NaN from an empty 16x16 box.
    """
    w = warp(prev[..., :3], fx, fy)
    c = cur[..., :3]
    if crop is not None:
        y0, y1, x0, x1 = crop
        h, width = w.shape[:2]
        if not (0 <= y0 < y1 <= h and 0 <= x0 < x1 <= width):
            raise ValueError(f"Crop {crop} out of bounds for image shape {(h, width)}")
        w = w[y0:y1, x0:x1]
        c = c[y0:y1, x0:x1]
    d = np.abs(w - c).max(axis=2) * 255.0
    residual = float(d.mean())
    over5 = float((d > 5.0).mean() * 100.0)
    bw = box(w, 16)
    bc = box(c, 16)
    if bw.size > 0:
        blotch = float(np.abs(bw - bc).max(axis=2).mean() * 255.0)
    else:
        blotch = float(np.abs(w.mean(axis=(0, 1)) - c.mean(axis=(0, 1))).max() * 255.0)
    return {
        "residual": residual,
        "over5": over5,
        "blotch": blotch,
    }


# ==============================================================================
# Sequence metrics (Block 3 temporal gate)
# ==============================================================================

RELMSE_EPS = 1e-2  # relMSE denominator: luma(ref)^2 + eps (as in the still gate's analyzer)
RELMSE_TRIM = 0.999  # relmse_trim drops the top 0.1 % of per-pixel errors
SHARE_DIFFUSE_MAX = 0.25
SHARE_GLOSSY_MIN = 0.6
HIGHLIGHT_KEEP = 0.01
SILHOUETTE_GRAD = 0.05
SILHOUETTE_DILATE = 2
SHARE_BLUR_RADIUS = 4
EQUIV_OCTAVES = 1.0  # equivalent_spp extrapolates at most this many octaves past the ladder


def relmse_map(test: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Per-pixel relative MSE: mean_c (t - r)^2 / (luma709(r)^2 + RELMSE_EPS) (non-finite test -> 0 /
    1e6, as the still gate's `reference_metrics`)."""
    t = np.nan_to_num(np.asarray(test)[..., :3].astype(np.float64), nan=0.0, posinf=1e6, neginf=0.0)
    r = np.asarray(ref)[..., :3].astype(np.float64)
    if t.shape != r.shape:
        raise ValueError(f"Shape mismatch: {t.shape} vs {r.shape}")
    lr = 0.2126 * r[..., 0] + 0.7152 * r[..., 1] + 0.0722 * r[..., 2]
    return ((t - r) ** 2).mean(axis=2) / (lr ** 2 + RELMSE_EPS)


def relmse_trim(test: np.ndarray, ref: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Mean relMSE over `mask` (all pixels when None) after dropping the top 0.1 % of pixel errors."""
    err = relmse_map(test, ref)
    if mask is not None:
        m = np.asarray(mask, dtype=bool)
        if m.shape != err.shape:
            raise ValueError(f"mask shape {m.shape} != image shape {err.shape}")
        err = err[m]
    flat = np.sort(err.ravel())
    if flat.size == 0:
        raise ValueError("empty mask")
    return float(flat[: max(1, int(flat.size * RELMSE_TRIM))].mean())


def noisy_gain(single_noisy: list, accum_noisy: list, refs: list, mask: np.ndarray | None = None) -> float:
    """Pre-denoise effective sample gain: sum_f relmse_trim(single_f, ref_f) / sum_f relmse_trim(accum_f,
    ref_f). Ideal 2R+1 on static content (accumulation of 2R+1 independent frames)."""
    if not (len(single_noisy) == len(accum_noisy) == len(refs)) or not refs:
        raise ValueError(f"noisy_gain needs equal non-empty lists, got {len(single_noisy)}, "
                         f"{len(accum_noisy)}, {len(refs)}")
    num = sum(relmse_trim(s, r, mask) for s, r in zip(single_noisy, refs))
    den = sum(relmse_trim(a, r, mask) for a, r in zip(accum_noisy, refs))
    if den <= 0.0:
        raise ValueError("accumulated sequence has zero error; gain undefined")
    return float(num / den)


def equivalent_spp_info(test_relmse: float, ladder: dict) -> dict:
    """Equivalent stock spp of `test_relmse` by log-log interpolation of a per-frame stock ladder
    `{spp: relmse}`. Returns {"spp", "flag"}: flag "ok" inside the ladder, "extrapolated" when up
    to one octave past either end (along the end segment's slope; a one-point ladder assumes
    relmse ~ 1/spp), "above_range" (spp = inf: better than the ladder can show) or "below_range"
    (spp = 0: worse) beyond that, "non_monotone" (spp = nan) when the ladder's error rises with spp anywhere (checked first)."""
    pts = sorted((int(s), float(e)) for s, e in ladder.items())
    if not pts:
        raise ValueError("empty ladder")
    if any(s <= 0 or not (e > 0.0 and math.isfinite(e)) for s, e in pts):
        raise ValueError(f"ladder needs positive spp and relmse: {ladder}")
    if not (test_relmse > 0.0 and math.isfinite(test_relmse)):
        raise ValueError(f"test relmse must be positive and finite, got {test_relmse}")
    if any(e1 > e0 for (_, e0), (_, e1) in zip(pts, pts[1:])):
        return {"spp": math.nan, "flag": "non_monotone"}  # error must fall with spp; no inverse exists
    lt = math.log(test_relmse)
    ls = [(math.log(s), math.log(e)) for s, e in pts]
    for (s0, e0), (s1, e1) in zip(ls, ls[1:]):
        if min(e0, e1) <= lt <= max(e0, e1) and e0 != e1:
            return {"spp": float(math.exp(s0 + (lt - e0) * (s1 - s0) / (e1 - e0))), "flag": "ok"}
    for s, e in ls:
        if lt == e:
            return {"spp": float(math.exp(s)), "flag": "ok"}
    better = lt < min(e for _, e in ls)
    if len(ls) == 1:
        (sa, ea), slope = ls[0], -1.0
    else:
        (s0, e0), (s1, e1) = (ls[-2], ls[-1]) if better else (ls[0], ls[1])
        slope = (e1 - e0) / (s1 - s0)
        sa, ea = (s1, e1) if better else (s0, e0)
    if slope >= 0.0:
        return {"spp": math.nan, "flag": "non_monotone"}
    est = sa + (lt - ea) / slope
    octaves = abs(est - sa) / math.log(2.0)
    if octaves > EQUIV_OCTAVES + 1e-9:
        return {"spp": math.inf, "flag": "above_range"} if better else {"spp": 0.0, "flag": "below_range"}
    return {"spp": float(math.exp(est)), "flag": "extrapolated"}


def equivalent_spp(test_relmse: float, ladder: dict) -> float:
    """`equivalent_spp_info(...)["spp"]` (inf / 0 / nan carry the out-of-range flags)."""
    return equivalent_spp_info(test_relmse, ladder)["spp"]


def require_pass(passes: dict, name: str) -> np.ndarray:
    """`passes[name]`; a missing pass raises ValueError("missing pass <name>") instead of zeros."""
    if name not in passes:
        raise ValueError(f"missing pass {name}")
    return passes[name]


def view_share(passes: dict) -> np.ndarray:
    """View-dependent share per pixel: box blur r 4 of
    mean_c((GlossDir + GlossInd) * GlossCol + (TransDir + TransInd) * TransCol) / mean_c(max(Combined, 1e-4)).

    Missing light passes count as 0 (a scene without glossy/transmission passes is all diffuse).
    `passes` is `read_exr_passes` output: multilayer EXR pass names ("Glossy Direct") or Blender's
    short names ("GlossDir").
    """
    comb = np.asarray(passes["Combined"])[..., :3].astype(np.float64)
    view = np.zeros_like(comb)

    def get(*names):
        for n in names:
            if n in passes:
                return np.asarray(passes[n])[..., :3].astype(np.float64)
        return None

    for kind, short in (("Glossy", "Gloss"), ("Transmission", "Trans")):
        lights = [get(f"{kind} {s}", f"{short}{t}") for s, t in (("Direct", "Dir"), ("Indirect", "Ind"))]
        lights = [x for x in lights if x is not None]
        if lights:
            color = get(f"{kind} Color", f"{short}Col")
            view += sum(lights) * (1.0 if color is None else color)
    share = view.mean(axis=2) / np.maximum(comb, 1e-4).mean(axis=2)
    return _box_filter(share, 2 * SHARE_BLUR_RADIUS + 1).astype(np.float32)


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    """Square (2r+1)^2 binary dilation."""
    if r <= 0:
        return mask.copy()
    h, w = mask.shape
    p = np.pad(mask, r, mode="constant")
    out = np.zeros_like(mask)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            out |= p[dy:dy + h, dx:dx + w]
    return out


def region_masks(ref_rgb: np.ndarray, share: np.ndarray, depth: np.ndarray,
                 weight: np.ndarray | None = None, radius: int = 3) -> dict[str, np.ndarray]:
    """Bool region masks for the sequence gate (from the reference frame and its passes).

    `diffuse` share < 0.25, `glossy` share > 0.6, `highlight` the brightest 1 % of reference luma
    (rank-based, ties in raster order), `silhouette` |grad log depth| > 0.05 (central differences)
    dilated 2 px, `disocclusion` accumulated weight < 2R+1 - 0.5 (only when `weight` is given),
    `all`.
    """
    r = np.asarray(ref_rgb)
    hw = r.shape[:2]
    s = np.asarray(share, dtype=np.float64)
    d = np.asarray(depth, dtype=np.float64)
    if d.ndim == 3:
        d = d[..., 0]
    if s.shape != hw or d.shape != hw:
        raise ValueError(f"share {s.shape} / depth {d.shape} != image {hw}")
    luma = luma709(r).astype(np.float64).ravel()
    k = max(1, int(math.ceil(HIGHLIGHT_KEEP * luma.size)))
    highlight = np.zeros(luma.size, dtype=bool)
    highlight[np.argsort(-luma, kind="stable")[:k]] = True
    ld = np.log(np.maximum(d, 1e-6))
    gy, gx = np.gradient(ld) if min(hw) > 1 else (np.zeros(hw), np.zeros(hw))
    masks = {
        "diffuse": s < SHARE_DIFFUSE_MAX,
        "glossy": s > SHARE_GLOSSY_MIN,
        "highlight": highlight.reshape(hw),
        "silhouette": _dilate(np.hypot(gx, gy) > SILHOUETTE_GRAD, SILHOUETTE_DILATE),
    }
    if weight is not None:
        wgt = np.asarray(weight, dtype=np.float64)
        if wgt.shape != hw:
            raise ValueError(f"weight {wgt.shape} != image {hw}")
        masks["disocclusion"] = wgt < (2 * radius + 1) - 0.5
    masks["all"] = np.ones(hw, dtype=bool)
    return masks


def _per_frame(masks, n: int) -> list[dict]:
    if isinstance(masks, dict):
        return [masks] * n
    masks = list(masks)
    if len(masks) != n:
        raise ValueError(f"{len(masks)} mask sets for {n} frames")
    return masks


def region_fractions(masks) -> dict[str, float]:
    """Mean pixel fraction of each region (over frames when `masks` is a list)."""
    sets = [masks] if isinstance(masks, dict) else list(masks)
    keys = sets[0].keys()
    return {k: float(np.mean([m[k].mean() for m in sets])) for k in keys}


def region_bias(test, ref, masks) -> dict[str, float]:
    """Per-region `sum_f sum_M luma(test) / sum_f sum_M luma(ref) - 1` (frames summed first).

    `test` / `ref` are one image or equal lists; `masks` one dict for all frames or a list of
    dicts. A region empty (or black in the reference) on every frame gives nan.
    """
    tests = test if isinstance(test, (list, tuple)) else [test]
    refs = ref if isinstance(ref, (list, tuple)) else [ref]
    if len(tests) != len(refs) or not refs:
        raise ValueError(f"region_bias needs equal non-empty lists, got {len(tests)} vs {len(refs)}")
    sets = _per_frame(masks, len(refs))
    out = {}
    for key in sets[0]:
        num = den = 0.0
        for t, r, m in zip(tests, refs, sets):
            mk = np.asarray(m[key], dtype=bool)
            num += float(luma709(np.asarray(t)).astype(np.float64)[mk].sum())
            den += float(luma709(np.asarray(r)).astype(np.float64)[mk].sum())
        out[key] = num / den - 1.0 if den > 0.0 else math.nan
    return out


def _residual_map(prev: np.ndarray, cur: np.ndarray, fx: np.ndarray, fy: np.ndarray) -> np.ndarray:
    """Per-pixel `warped_residual` difference: max-channel |warp(prev) - cur| in 8-bit levels."""
    w = warp(np.asarray(prev)[..., :3], fx, fy)
    return np.abs(w - np.asarray(cur)[..., :3]).max(axis=2) * 255.0


def temporal_residual(frames: list, vectors: list, masks) -> dict[str, float]:
    """Per region, the mean over consecutive pairs (k-1, k) of `warped_residual`'s residual: frame
    k-1 warped into frame k along frame k's Vector pass (`step_flow(v_k, -1)`; pass the
    **reference** sequence's vectors). Masks: one dict or one per frame (frame k's for pair k)."""
    if len(frames) != len(vectors) or len(frames) < 2:
        raise ValueError(f"temporal_residual needs >= 2 frames with vectors, got {len(frames)}/{len(vectors)}")
    sets = _per_frame(masks, len(frames))
    acc: dict[str, list[float]] = {k: [] for k in sets[0]}
    for k in range(1, len(frames)):
        fx, fy = step_flow(np.asarray(vectors[k]), -1)
        d = _residual_map(frames[k - 1], frames[k], fx, fy)
        for key in acc:
            mk = np.asarray(sets[k][key], dtype=bool)
            if mk.any():
                acc[key].append(float(d[mk].mean()))
    return {k: float(np.mean(v)) if v else math.nan for k, v in acc.items()}


def excess_residual(test_frames: list, ref_frames: list, vectors: list, masks) -> dict[str, float]:
    """`temporal_residual(test) - temporal_residual(ref)` per region: removes the real change between
    frames (lighting, disocclusion, warp error) that the converged reference also shows."""
    rt = temporal_residual(test_frames, vectors, masks)
    rr = temporal_residual(ref_frames, vectors, masks)
    return {k: rt[k] - rr[k] for k in rt}


def seed_flicker(frames_seed_a: list, frames_seed_b: list, masks) -> dict[str, dict[str, float]]:
    """`flicker` between two seeds of the same frames, per region, averaged over frames (static shot):
    mean / p99 of the max-channel 8-bit difference and the % of pixels over 2 and 5 levels."""
    if len(frames_seed_a) != len(frames_seed_b) or not frames_seed_a:
        raise ValueError("seed_flicker needs equal non-empty frame lists")
    sets = _per_frame(masks, len(frames_seed_a))
    acc: dict[str, list[dict]] = {k: [] for k in sets[0]}
    for a, b, m in zip(frames_seed_a, frames_seed_b, sets):
        d = np.abs(np.asarray(a)[..., :3].astype(np.float32) - np.asarray(b)[..., :3]).max(axis=2) * 255.0
        for key in acc:
            v = d[np.asarray(m[key], dtype=bool)]
            if v.size:
                acc[key].append({"mean": float(v.mean()), "p99": float(np.percentile(v, 99)),
                                 "over2": float((v > 2.0).mean() * 100.0),
                                 "over5": float((v > 5.0).mean() * 100.0)})
    return {k: ({s: float(np.mean([x[s] for x in v])) for s in v[0]} if v else {}) for k, v in acc.items()}


def sequence_detail(tests: list, refs: list, keep: float = 0.20) -> float:
    """Detail under motion: mean over frames of `detail_error(test_f, ref_f, detail_mask(ref_f))`."""
    if len(tests) != len(refs) or not refs:
        raise ValueError("sequence_detail needs equal non-empty lists")
    vals = [detail_error(t, r, mask=detail_mask(r, keep=keep))["detail_error"] for t, r in zip(tests, refs)]
    return float(np.mean(vals))


def sphere_stats(
    px: np.ndarray,
    cx: float,
    cy: float,
    r_px: float,
) -> dict[str, list[float]]:
    """Mean RGB on the disc and 0/60/80 degree rings of an ortho-rendered sphere."""
    h, w = px.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    r = np.hypot(xx + 0.5 - cx, yy + 0.5 - cy) / float(r_px)
    if px.ndim == 3 and px.shape[2] >= 4:
        alpha_ok = px[..., 3] >= 0.999
    else:
        alpha_ok = np.ones((h, w), dtype=bool)
    rgb = px[..., :3].astype(np.float64, copy=False)

    masks = {
        "disc": alpha_ok & (r < 0.97),
        "deg0": alpha_ok & (r < 0.12),
        "deg60": alpha_ok & (np.abs(r - math.sin(math.radians(60.0))) < 0.02),
        "deg80": alpha_ok & (np.abs(r - math.sin(math.radians(80.0))) < 0.005),
    }
    out: dict[str, list[float]] = {}
    for key, mask in masks.items():
        if not np.any(mask):
            raise ValueError(f"no pixels in {key}")
        out[key] = [float(x) for x in rgb[mask].mean(axis=0)]
    return out


def furnace_pass(stats: dict, lo: float = 0.995, hi: float = 1.005) -> bool:
    """Return True iff every channel of deg0, deg60, and deg80 lies in [lo, hi]."""
    for key in ("deg0", "deg60", "deg80"):
        vals = stats[key]
        if len(vals) != 3:
            raise ValueError(f"expected 3 RGB channels for {key}, got {len(vals)}")
        for v in vals:
            if not (lo <= float(v) <= hi):
                return False
    return True


def compare_bench(
    ours: dict[str, dict],
    ref: dict[str, dict],
    tolerance: float,
) -> list[str]:
    """Compare disc, deg0, and deg60 RGB channels against a reference bench dict."""
    diffs: list[str] = []
    common = 0
    for label, our_st in ours.items():
        if label in ref:
            ref_st = ref[label]
        elif (label + "_P") in ref:
            ref_st = ref[label + "_P"]
        else:
            continue
        common += 1
        for key in ("disc", "deg0", "deg60"):
            for c in range(3):
                ov = float(our_st[key][c])
                rv = float(ref_st[key][c])
                if abs(ov - rv) > tolerance:
                    diffs.append(f"{label}.{key}[{c}]: {ov:.4f} vs {rv:.4f}")
    if common == 0:
        raise ValueError("no common labels between results and reference")
    return diffs


# BEVEL: BV-B10-0 begin
# ==============================================================================
# Block 10 (Fast Cut-Out Shadows) look identity
# ==============================================================================

def block_luma_ratio(test: np.ndarray, ref: np.ndarray, block: int = 64, min_luma_frac: float = 0.05) -> dict:
    """Mean and per-block luma ratios of `test` vs `ref` (Rec.709 luma).

    {'mean': mean_luma(test) / mean_luma(ref) - 1,
     'blocks': {(by, bx): block ratio - 1} for the blocks (`block` px squares; right and bottom
               remnant strips are judged only when at least block / 2 wide) whose ref mean luma
               >= min_luma_frac * the frame mean,
     'max_abs': max |block ratio - 1| over those blocks (0.0 when none qualify),
     'worst': the (by, bx) of max_abs or None, 'n_blocks': judged blocks}."""
    lt = luma709(np.asarray(test)).astype(np.float64)
    lr = luma709(np.asarray(ref)).astype(np.float64)
    if lt.shape != lr.shape:
        raise ValueError(f"Shape mismatch: {lt.shape} vs {lr.shape}")
    if block < 1:
        raise ValueError("block must be >= 1")
    frame_mean = float(lr.mean())
    if not frame_mean > 0.0:
        raise ValueError("reference frame has zero mean luma")
    blocks: dict[tuple[int, int], float] = {}
    h, w = lr.shape
    for by in range(0, (h + block - 1) // block):
        for bx in range(0, (w + block - 1) // block):
            sl = (slice(by * block, min(h, (by + 1) * block)), slice(bx * block, min(w, (bx + 1) * block)))
            if (sl[0].stop - sl[0].start) * 2 < block or (sl[1].stop - sl[1].start) * 2 < block:
                continue
            mr = float(lr[sl].mean())
            if mr < min_luma_frac * frame_mean or not mr > 0.0:
                continue
            blocks[(by, bx)] = float(lt[sl].mean()) / mr - 1.0
    worst = max(blocks, key=lambda k: abs(blocks[k])) if blocks else None
    return {
        "mean": float(lt.mean()) / frame_mean - 1.0,
        "blocks": blocks,
        "max_abs": abs(blocks[worst]) if worst is not None else 0.0,
        "worst": worst,
        "n_blocks": len(blocks),
    }


def look_identity_verdict(on: np.ndarray, off: np.ndarray, off_seed2: np.ndarray, mean_tol: float = 0.005,
                          region_tol: float = 0.02, block: int = 64) -> dict:
    """Converged-look verdict of a look-neutral speed-up (switch on) against the switch off.

    INVALID when the noise floor (off vs off with another seed) already has a block beyond
    region_tol / 2: raise spp, never relax the bar. Else PASS when |mean(on / off) - 1| <= mean_tol
    and every judged block is within region_tol, FAIL otherwise."""
    floor = block_luma_ratio(off_seed2, off, block=block)
    r = block_luma_ratio(on, off, block=block)
    out = {
        "mean": r["mean"], "max_block": r["max_abs"], "worst_block": r["worst"], "n_blocks": r["n_blocks"],
        "floor_mean": floor["mean"], "floor_max_block": floor["max_abs"],
        "mean_tol": mean_tol, "region_tol": region_tol,
    }
    if floor["max_abs"] > region_tol / 2.0:
        out["verdict"] = "INVALID"
    elif abs(r["mean"]) <= mean_tol and r["max_abs"] <= region_tol:
        out["verdict"] = "PASS"
    else:
        out["verdict"] = "FAIL"
    return out
# BEVEL: BV-B10-0 end
