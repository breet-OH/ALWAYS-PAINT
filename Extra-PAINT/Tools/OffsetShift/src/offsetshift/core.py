"""Headless core for the whole-image DL / PAINT aligner and merge (V2).

The PAINT channel is rendered with the exact Picasso:Render settings of the
reference view (``smooth`` blur, density 0.0..1.0, magma colormap), so a
standalone PAINT export reproduces Picasso's own view pixel for pixel. The DL
image is placed on the same display grid and the two are combined additively.

Alignment is a viewport shift ``(dx, dy)`` in camera pixels, with V1's sign:
increasing dx/dy moves the PAINT channel up/left against the fixed DL image.
No GUI automation, no fixed Windows paths, no FIJI. The core needs no display.

Usage as a program (headless)::

    uv run offsetshift-core --dl DL.tif --locs table.hdf5 --out out/ --dx 0 --dy 0
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone

import numpy as np
import tifffile
from PIL import Image
from picasso import io as picasso_io
from picasso import render as picasso_render
from scipy.ndimage import affine_transform, gaussian_filter, shift as nd_shift
from scipy.signal import fftconvolve
import yaml

__version__ = "2.0.0"

#: Defaults matched to the author's reference Picasso:Render view.
DEFAULT_ZOOM = 1.5
DEFAULT_BLUR = "smooth"
DEFAULT_CONTRAST = (0.0, 1.0)
DEFAULT_COLORMAP = "magma"
DEFAULT_DL_GAIN = 0.35
DEFAULT_DL_LUT = "green"
AUTO_BNC_PERCENTILE = 99.5
MAX_CANVAS_SIDE = 4096

#: Colour weights (R, G, B) applied to the DL channel in DL.png and Merge.png.
DL_LUTS = {
    "green": (0.0, 1.0, 0.0),
    "gray": (1.0, 1.0, 1.0),
    "cyan": (0.0, 1.0, 1.0),
    "orange": (1.0, 0.5, 0.0),
    "magenta": (1.0, 0.0, 1.0),
}

#: Display-button names -> render() blur names (picasso.gui.render).
BLUR_DISPLAY_NAMES = {
    "None": None,
    "One-pixel": "smooth",
    "Global loc. prec.": "convolve",
    "Individual loc. prec.": "gaussian",
    "Individual loc. prec., iso": "gaussian_iso",
}


def sha256_of(path: str) -> str:
    """Return the SHA-256 of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def metadata_value(info: list, key: str):
    """Return a value from any metadata block Picasso wrote."""
    for block in info:
        if key in block:
            return block[key]
    raise KeyError(f"'{key}' not found in the localization metadata.")


def as_gray_2d(array: np.ndarray) -> np.ndarray:
    """Return a 2D float32 image from a TIFF (2D, RGB, or a stack)."""
    array = np.asarray(array)
    if array.ndim == 2:
        return array.astype(np.float32)
    if array.ndim == 3 and array.shape[-1] in (3, 4):
        return array[..., :3].mean(axis=-1).astype(np.float32)
    if array.ndim == 3:
        return array.max(axis=0).astype(np.float32)
    raise ValueError(f"Unsupported DL image shape: {array.shape}.")


def load_settings(path: str | None) -> dict:
    """Read a GUI-saved *_view.yaml (display pixel size, blur, contrast, cmap)."""
    if not path:
        return {}
    with open(path, encoding="utf-8") as handle:
        settings = next(yaml.safe_load_all(handle))
    blur_display = settings.get("Blur method", "One-pixel")
    return {
        "zoom": settings.get("Zoom"),
        "disp_px_size": settings.get("Display pixel size (nm)"),
        "blur_method": BLUR_DISPLAY_NAMES.get(blur_display, blur_display),
        "contrast": (
            float(settings.get("Min. density", DEFAULT_CONTRAST[0])),
            float(settings.get("Max. density", DEFAULT_CONTRAST[1])),
        ),
        "colormap": settings.get("Colormap", DEFAULT_COLORMAP),
    }


@dataclass
class Pair:
    """A DL image and a Picasso table on a shared display grid."""

    dl_path: str
    locs_path: str
    settings_path: str | None
    dl: np.ndarray
    dl_norm: np.ndarray
    locs: object
    info: list
    width: float
    height: float
    pixelsize: float
    disp_px_size: float
    dl_min: float
    dl_max: float
    dl_bnc_mode: str
    blur_method: str | None
    contrast: tuple[float, float]
    colormap: str

    @property
    def oversampling(self) -> float:
        return self.pixelsize / self.disp_px_size

    @property
    def canvas_shape(self) -> tuple[int, int]:
        return (
            int(np.ceil(self.oversampling * self.height)),
            int(np.ceil(self.oversampling * self.width)),
        )


def dl_display_range(dl: np.ndarray) -> tuple[float, float]:
    """Return the FIJI/ImageJ default ('original BnC') display range on open."""
    return float(dl.min()), float(dl.max())


def auto_bnc_range(dl: np.ndarray) -> tuple[float, float]:
    """Return the 'Auto BnC' range: 0 to the 99.5th percentile.

    This is the stretch used in the earlier V2 version, where the DL structures
    were clearly visible without clipping the bright tail of the 16-bit image.
    """
    return 0.0, float(np.percentile(dl, AUTO_BNC_PERCENTILE))


def normalize_dl(dl: np.ndarray, vmin: float, vmax: float) -> np.ndarray:
    """Stretch raw DL intensities with the FIJI/ImageJ Min/Max sliders."""
    if vmax <= vmin:
        raise ValueError(f"DL Min ({vmin}) must be below DL Max ({vmax}).")
    return np.clip((dl - vmin) / (vmax - vmin), 0.0, 1.0).astype(np.float32)


def load_pair(
    dl_path: str,
    locs_path: str,
    settings_yaml: str | None = None,
    zoom: float | None = None,
    dl_min: float | None = None,
    dl_max: float | None = None,
    dl_bnc_mode: str = "auto",
) -> Pair:
    """Load a DL TIFF, a Picasso table and the render settings."""
    dl = as_gray_2d(tifffile.imread(dl_path))
    locs, info = picasso_io.load_locs(locs_path)
    width = float(metadata_value(info, "Width"))
    height = float(metadata_value(info, "Height"))
    pixelsize = float(metadata_value(info, "Pixelsize"))
    if any(abs(a - b) > 2 for a, b in zip(dl.shape, (height, width))):
        raise ValueError(
            f"DL image {dl.shape[1]} x {dl.shape[0]} does not match the camera "
            f"frame {width:.0f} x {height:.0f}. Use the original, un-upscaled "
            "whole-frame DL image."
        )
    settings = load_settings(settings_yaml)
    if zoom is None:
        zoom = settings.get("zoom")
    if zoom is not None:
        zoom = float(zoom)
        if zoom <= 0:
            raise ValueError("zoom must be positive.")
        disp_px_size = pixelsize / zoom
    else:
        disp_px_size = float(settings.get("disp_px_size") or pixelsize / DEFAULT_ZOOM)
    oversampling = pixelsize / disp_px_size
    canvas = (int(np.ceil(oversampling * height)), int(np.ceil(oversampling * width)))
    if max(canvas) > MAX_CANVAS_SIDE:
        raise ValueError(
            f"Zoom {oversampling:.2f} gives a {canvas[1]} x {canvas[0]} canvas, "
            f"above the {MAX_CANVAS_SIDE} px limit. Lower the zoom to avoid "
            "freezing or running out of memory."
        )
    default_min, default_max = (
        auto_bnc_range(dl) if dl_bnc_mode == "auto" else dl_display_range(dl)
    )
    vmin = default_min if dl_min is None else float(dl_min)
    vmax = default_max if dl_max is None else float(dl_max)
    dl_norm = normalize_dl(dl, vmin, vmax)
    return Pair(
        dl_path=os.path.abspath(dl_path),
        locs_path=os.path.abspath(locs_path),
        settings_path=os.path.abspath(settings_yaml) if settings_yaml else None,
        dl=dl,
        dl_norm=dl_norm,
        locs=locs,
        info=info,
        width=width,
        height=height,
        pixelsize=pixelsize,
        disp_px_size=disp_px_size,
        dl_min=vmin,
        dl_max=vmax,
        dl_bnc_mode=dl_bnc_mode,
        blur_method=settings.get("blur_method", DEFAULT_BLUR),
        contrast=settings.get("contrast", DEFAULT_CONTRAST),
        colormap=settings.get("colormap", DEFAULT_COLORMAP),
    )


def viewport_for(pair: Pair, dx: float, dy: float):
    """Return the shifted whole-frame viewport, in camera pixels.

    The sign convention is V1's: increasing dx or dy shifts the viewport (and
    therefore the PAINT channel on screen) up/left relative to the fixed DL.
    """
    return ((dy, dx), (dy + pair.height, dx + pair.width))


def fit_shape(image: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Match a render to the display canvas; only rounding diffs are allowed."""
    if image.shape == shape:
        return image
    if any(abs(a - b) > 2 for a, b in zip(image.shape, shape)):
        raise ValueError(f"Render shape {image.shape} cannot fit canvas {shape}.")
    out = np.zeros(shape, dtype=np.float32)
    h = min(image.shape[0], shape[0])
    w = min(image.shape[1], shape[1])
    out[:h, :w] = image[:h, :w]
    return out


def paint_image(
    pair: Pair, dx: float, dy: float, return_raw: bool = False
) -> tuple:
    """Return (coloured_rgb, density_0_1[, raw_float]) of the PAINT render.

    Calls the same three Picasso functions as ``render_scene`` without Qt, so
    the result is byte-identical to the GUI's single-channel view.
    """
    _n, raw = picasso_render.render(
        pair.locs,
        pair.info,
        disp_px_size=pair.disp_px_size,
        viewport=viewport_for(pair, dx, dy),
        blur_method=pair.blur_method,
    )
    raw = fit_shape(np.asarray(raw, dtype=np.float32), pair.canvas_shape)
    scaled = picasso_render.scale_contrast(
        raw, vmin=pair.contrast[0], vmax=pair.contrast[1]
    )
    density = picasso_render.to_8bit(scaled)
    rgb = picasso_render.apply_colormap(density, pair.colormap)
    if return_raw:
        return rgb, density, raw
    return rgb, density


def dl_image(pair: Pair) -> np.ndarray:
    """Return the DL upscaled to the display canvas (fixed, unshifted)."""
    inv = 1.0 / pair.oversampling
    return affine_transform(
        pair.dl_norm,
        matrix=np.diag([inv, inv]),
        offset=[0.0, 0.0],
        output_shape=pair.canvas_shape,
        order=1,
        mode="constant",
        cval=0.0,
    )


def as_uint8_rgb(
    paint_rgb: np.ndarray,
    dl_norm: np.ndarray,
    mode: str,
    dl_gain: float = DEFAULT_DL_GAIN,
    dl_lut: str = DEFAULT_DL_LUT,
) -> np.ndarray:
    """Return an 8-bit RGB image for 'paint', 'dl' or 'merge'.

    ``dl_lut`` and ``dl_gain`` are applied identically to DL.png and to the DL
    channel of Merge.png, so the exported DL matches what is seen in the viewer.
    ``paint_rgb`` is the exact DNA-PAINT LUT image shown in the viewer.
    """
    if mode == "paint":
        return paint_rgb
    dl8 = np.clip(np.rint(dl_norm * 255.0 * dl_gain), 0, 255).astype(np.float32)
    weight = DL_LUTS[dl_lut]
    dl_part = np.stack([dl8 * w for w in weight], axis=-1)
    if mode == "dl":
        return np.clip(np.rint(dl_part), 0, 255).astype(np.uint8)
    if mode == "merge":
        return np.clip(paint_rgb.astype(np.float32) + dl_part, 0, 255).astype(
            np.uint8
        )
    raise ValueError(f"Unknown mode: {mode}")


def _coarse_shift(a: np.ndarray, b: np.ndarray, limit: int) -> tuple[int, int, float]:
    """Return (sx, sy, score): the shift of b onto a, by FFT correlation."""
    a0 = a - a.mean()
    b0 = b - b.mean()
    corr = fftconvolve(a0, b0[::-1, ::-1], mode="full")
    h, w = a.shape
    cy, cx = h - 1, w - 1
    y0, y1 = max(0, cy - limit), min(2 * h - 1, cy + limit + 1)
    x0, x1 = max(0, cx - limit), min(2 * w - 1, cx + limit + 1)
    sub = corr[y0:y1, x0:x1]
    iy, ix = np.unravel_index(np.argmax(sub), sub.shape)
    score = float(sub[iy, ix] / (np.linalg.norm(a0) * np.linalg.norm(b0)))
    return (x0 + ix) - cx, (y0 + iy) - cy, score


def auto_align(pair: Pair, search_px: int = 120) -> dict:
    """Measure the uniform translation between PAINT and DL.

    Tests the identity plus seven flips/rotations by normalized FFT
    cross-correlation, then refines the best translation to 0.25 display px.
    Returns dx and dy in camera pixels, using V1's sign convention, along with
    the correlation score and the shift in display pixels.
    """
    _rgb, density = paint_image(pair, 0.0, 0.0)
    dl = dl_image(pair)
    dl_s = gaussian_filter(np.clip(dl - np.percentile(dl, 40), 0, None), 2.0)
    paint_s = gaussian_filter(density.astype(np.float32), 2.0)
    variants = {
        "identity": paint_s,
        "fliplr": np.fliplr(paint_s),
        "flipud": np.flipud(paint_s),
        "rot90": np.rot90(paint_s, 1),
        "rot180": np.rot90(paint_s, 2),
        "rot270": np.rot90(paint_s, 3),
        "transpose": paint_s.T,
    }
    results = {
        name: _coarse_shift(dl_s, img, search_px) for name, img in variants.items()
    }
    orientation = max(results, key=lambda name: results[name][2])
    sx, sy, coarse_score = results[orientation]
    if orientation == "rot180":
        sx, sy = -sx, -sy  # np.rot90(..., 2) reverses both axes
    if orientation != "identity":
        raise ValueError(
            f"Best orientation is '{orientation}' (score {coarse_score:.3f}), "
            "not a plain translation. Inspect the images before merging; "
            "V2 aligns by translation only."
        )
    mask = dl_s > 0.05
    best = (coarse_score, float(sx), float(sy))
    for ry in np.arange(sy - 2.0, sy + 2.01, 0.25):
        for rx in np.arange(sx - 2.0, sx + 2.01, 0.25):
            moved = nd_shift(paint_s, (ry, rx), order=1, mode="constant", cval=0.0)
            score = float(np.corrcoef(dl_s[mask], moved[mask])[0, 1])
            if score > best[0]:
                best = (score, float(rx), float(ry))
    score, sx, sy = best
    inv = 1.0 / pair.oversampling
    return {
        "dx": -sx * inv,
        "dy": -sy * inv,
        "shift_display_px": (sx, sy),
        "score": score,
        "orientation": orientation,
    }


def save_png(rgb: np.ndarray, path: str) -> None:
    """Write an 8-bit RGB array as PNG."""
    Image.fromarray(rgb, mode="RGB").save(path)


def export_triplet(
    pair: Pair,
    out_dir: str,
    dx: float = 0.0,
    dy: float = 0.0,
    dl_gain: float = DEFAULT_DL_GAIN,
    dl_lut: str = DEFAULT_DL_LUT,
    alignment_score: float | None = None,
) -> dict:
    """Write the three RGB8 test-field PNGs, two reversible 16-bit TIFFs and the log.

    The PNGs are viewing/offset-test fields. The 16-bit grayscale TIFFs carry
    the uncoloured intensities so any LUT can be applied later in FIJI/ImageJ.
    """
    if dl_lut not in DL_LUTS:
        raise ValueError(f"dl_lut must be one of {', '.join(DL_LUTS)}.")
    if not 0.0 <= dl_gain <= 1.0:
        raise ValueError("dl_gain must be between 0 and 1.")
    os.makedirs(out_dir, exist_ok=True)
    paint_rgb, _density, raw = paint_image(pair, dx, dy, return_raw=True)
    dl_norm = dl_image(pair)
    paths = {
        "PAINT": os.path.join(out_dir, "PAINT.png"),
        "DL": os.path.join(out_dir, "DL.png"),
        "Merge": os.path.join(out_dir, "Merge.png"),
    }
    for mode, path in paths.items():
        save_png(
            as_uint8_rgb(paint_rgb, dl_norm, mode.lower(), dl_gain, dl_lut), path
        )

    # Reversible 16-bit grayscale intensities (no LUT baked in).
    raw_max = float(raw.max()) if float(raw.max()) > 0 else 1.0
    paint_16 = np.clip(np.rint(raw / raw_max * 65535.0), 0, 65535).astype(np.uint16)
    dl_16 = np.clip(np.rint(pair.dl), 0, 65535).astype(np.uint16)
    paths["PAINT density 16-bit"] = os.path.join(out_dir, "PAINT_density_16bit.tif")
    paths["DL raw 16-bit"] = os.path.join(out_dir, "DL_raw_16bit.tif")
    tifffile.imwrite(paths["PAINT density 16-bit"], paint_16)
    tifffile.imwrite(paths["DL raw 16-bit"], dl_16)

    provenance = {
        "Generated by": f"OffsetShift v{__version__} (offsetshift.core)",
        "Purpose": "offset verification / test field (not a publication figure)",
        "Timestamp (UTC)": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "Inputs": {
            "DL": {
                "Path": pair.dl_path,
                "SHA-256": sha256_of(pair.dl_path),
                "Shape (H, W)": list(pair.dl.shape),
                "DL BnC mode": pair.dl_bnc_mode,
                "DL display range (Min, Max)": [pair.dl_min, pair.dl_max],
            },
            "PAINT": {
                "Path": pair.locs_path,
                "SHA-256": sha256_of(pair.locs_path),
                "Localizations": int(len(pair.locs)),
                "Camera frame (W, H)": [pair.width, pair.height],
                "Camera pixel size (nm)": pair.pixelsize,
            },
            "Settings YAML": pair.settings_path,
        },
        "Render": {
            "Display pixel size (nm)": pair.disp_px_size,
            "Zoom (oversampling)": pair.oversampling,
            "Canvas (W, H)": [pair.canvas_shape[1], pair.canvas_shape[0]],
            "Blur method": pair.blur_method,
            "Contrast (Min. density, Max. density)": list(pair.contrast),
            "DNA-PAINT LUT": pair.colormap,
            "DL LUT": dl_lut,
            "DL gain in Merge": dl_gain,
        },
        "Alignment": {
            "dx (camera px)": dx,
            "dy (camera px)": dy,
            "dx (nm)": dx * pair.pixelsize,
            "dy (nm)": dy * pair.pixelsize,
            "Zoom-invariant": True,
            "Display shift at current zoom (px)": (
                -dx * pair.oversampling,
                -dy * pair.oversampling,
            ),
            "Auto-align correlation score (r)": alignment_score,
            "Viewport ((y_min, x_min), (y_max, x_max))": [
                list(viewport) for viewport in viewport_for(pair, dx, dy)
            ],
        },
        "Reversible 16-bit TIFFs": {
            "PAINT_density_16bit.tif": "raw density scaled to uint16 by raw max",
            "PAINT_density raw max": raw_max,
            "DL_raw_16bit.tif": "original DL intensities, uncoloured, unresampled",
        },
        "Colour mapping": {
            "PAINT": f"{pair.colormap} (Picasso:Render reference)",
            "DL": (
                f"{dl_lut} at BnC {pair.dl_bnc_mode} "
                f"({pair.dl_min:g}..{pair.dl_max:g}), gain {dl_gain:.2f}"
            ),
            "Merge": (
                f"PAINT ({pair.colormap}) + {dl_lut} DL at {dl_gain:.2f} gain, additive"
            ),
        },
        "Outputs": {key: os.path.abspath(path) for key, path in paths.items()},
    }
    log_path = os.path.join(out_dir, "alignment_log.yaml")
    with open(log_path, "w", encoding="utf-8") as handle:
        yaml.safe_dump(provenance, handle, sort_keys=False)
    paths["Log"] = log_path
    return paths


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dl", required=True, help="diffraction-limited TIFF")
    parser.add_argument("--locs", required=True, help="Picasso HDF5 localization table")
    parser.add_argument("--settings", default=None, help="GUI *_view.yaml (optional)")
    parser.add_argument("--zoom", type=float, default=None, help="oversampling override")
    parser.add_argument(
        "--dl-bnc",
        choices=("auto", "original"),
        default="auto",
        help="Auto BnC (0..99.5 pct) or original BnC (TIFF min/max)",
    )
    parser.add_argument(
        "--dl-min", type=float, default=None, help="DL display minimum"
    )
    parser.add_argument(
        "--dl-max", type=float, default=None, help="FIJI DL display maximum"
    )
    parser.add_argument("--out", required=True, help="output folder")
    parser.add_argument("--dx", type=float, default=0.0, help="x offset in camera px")
    parser.add_argument("--dy", type=float, default=0.0, help="y offset in camera px")
    parser.add_argument(
        "--dl-gain",
        type=float,
        default=DEFAULT_DL_GAIN,
        help="DL channel gain in the merge (0..1)",
    )
    parser.add_argument(
        "--dl-lut", choices=tuple(DL_LUTS), default=DEFAULT_DL_LUT,
        help="DL channel tint in the merge",
    )
    parser.add_argument(
        "--auto-align", action="store_true", help="measure (dx, dy) before export"
    )
    parser.add_argument("--version", action="version", version=__version__)
    args = parser.parse_args(argv)
    try:
        pair = load_pair(
            args.dl,
            args.locs,
            args.settings,
            args.zoom,
            args.dl_min,
            args.dl_max,
            args.dl_bnc,
        )
        dx, dy = args.dx, args.dy
        score = None
        if args.auto_align:
            result = auto_align(pair)
            dx, dy, score = result["dx"], result["dy"], result["score"]
            print(
                f"auto-align: dx={dx:+.2f} dy={dy:+.2f} camera px "
                f"(shift {result['shift_display_px']} display px, r={score:.3f})"
            )
        paths = export_triplet(
            pair, args.out, dx, dy, args.dl_gain, args.dl_lut, score
        )
    except (OSError, ValueError, KeyError) as error:
        print(f"ERROR: {error}", file=sys.stderr)
        return 1
    print(
        f"canvas: {pair.canvas_shape[1]} x {pair.canvas_shape[0]}  "
        f"zoom: {pair.oversampling:.4f}  blur: {pair.blur_method}  "
        f"contrast: {pair.contrast}"
    )
    print(f"offset: dx={dx:+.2f}  dy={dy:+.2f}  DL LUT: {args.dl_lut}")
    for key, path in paths.items():
        print(f"written [{key}]: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
