# OffsetShift — V2.0.0 (frozen)

Standalone whole-image **offset detector** between a diffraction-limited (DL)
TIFF and one Picasso localization table (`.hdf5`). Cross-platform Python
(Linux, Windows, macOS); runs **outside Picasso** and does not launch FIJI.
It belongs to `Extra-PAINT/Tools`, not to the seven ALWAYS-PAINT pipeline
modules.

The PAINT channel is rendered directly from the HDF5 table using Picasso
0.10.3's own routine with the reference view settings (`smooth` blur,
density `0.0..1.0`, `magma` LUT). The DL image is upscaled to the same display
grid, and `(dx, dy)` is measured by cross-correlation (or nudged manually).

## Install and run (uv)

```bash
uv sync
uv run offsetshift            # GUI: OffsetShift V2.0.0 — DL/PAINT Offset Detector
```

Headless equivalent (put your own DL TIFF and Picasso table in `reference/`,
or point to any path; data files are not committed):

```bash
uv run offsetshift-core \
    --dl reference/your_DL.tif \
    --locs reference/your_locs.hdf5 \
    --settings reference/your_view.yaml \
    --auto-align --out output/
```

`pyproject.toml` pins `picassosr==0.10.3` (PyQt6, numpy, scipy, tifffile and
PyYAML come transitively) plus `pillow`. Pinning Picasso is essential: this
tool uses the 0.10.3 render API. `uv.lock` pins the exact resolved dependencies
across devices. `offsetshift_core.py` and `offsetshift_gui.py` are thin
compatibility launchers for running directly from this folder without
installing the package.

## Controls

1. **Inputs** — DL `.tif`, DNA-PAINT `.hdf5`, optional Picasso `*_view.yaml`.
   Green `✓` marks an existing file; red `✗` means unset or missing.
2. **Output** — output folder.
3. **Picasso Render Settings** — Zoom (oversampling), Blur, Min/Max density,
   DNA-PAINT LUT.
4. **Diffraction Limited Settings** — DL LUT, DL gain, Min/Max (BnC),
   **Auto BnC** (default: 0 to 99.5th percentile) and
   **Reset to original BnC** (TIFF's own min/max, FIJI default).
5. **Align** — **Auto-align (seed offset)**, manual `dx`/`dy`, 1.0 / 0.1 / 0.01 px
   steps, and arrow nudges. `View → Fit Image to Window` (`Ctrl+W`) fits the
   canvas without changing zoom or alignment.
6. **FOV and ROI** — disabled placeholder, to be wired in the next version.
7. **Export Aligned Channels** — writes the outputs below.

## Outputs

| File | Content |
|---|---|
| `PAINT.png` | RGB8 test-field view, exact DNA-PAINT LUT |
| `DL.png` | RGB8 test-field view, DL LUT + gain at the active BnC range |
| `Merge.png` | Additive `PAINT.png` + `DL.png` |
| `PAINT_density_16bit.tif` | Reversible 16-bit grayscale raw density (no LUT) |
| `DL_raw_16bit.tif` | Reversible 16-bit grayscale original DL (unresampled) |
| `alignment_log.yaml` | Input hashes, render settings, BnC mode, `dx/dy` in px and nm, display shift, auto-align score |

Exports match the viewer pixel for pixel; the PNGs are offset-verification test
fields, not publication figures.

## Alignment convention

`dx` and `dy` are in **camera pixels**, so they are **zoom-invariant** (only the
on-screen display shift scales with zoom). Sign convention matches the earlier
Windows orchestrator: `viewport = ((dy, dx), (dy + H, dx + W))`, so `+dx` moves
the PAINT channel left and `+dy` moves it up against the fixed DL image.

## FIJI / ImageJ exchange

- **Min / Max (BnC)** use the same 16-bit intensity values as FIJI's
  Brightness/Contrast sliders; record these two numbers to reproduce a display.
- `DL_raw_16bit.tif` and `PAINT_density_16bit.tif` open in FIJI with full LUT
  freedom.
- The planned FOV/ROI section will exchange a Picasso FOV (`X, Y, W, H`) with a
  FIJI `.roi` rectangle. No FIJI executable is required.

## Known limits

- Translation-only registration; `auto_align` first checks flips/rotations and
  refuses non-translation cases rather than merging them silently.
- FOV/ROI export is not implemented yet (Section 6 is a disabled placeholder).

## Provenance — OffsetShift (Legacy) V1.0.0

`OffsetShift_Legacy_V1.0.0.py` in this folder is the original Windows-only
orchestrator (`Orchestrator_ROI_To_FOV_To_FIJI_and_Merge_V1.0.0.py`) from which
OffsetShift V2.0.0 grew. It drove Picasso:Render and FIJI by simulated
keystrokes (`pyautogui`) and a hardcoded Windows shortcut, using the same
viewport-shift `(dx, dy)` idea and 1.0 / 0.1 / 0.01 px nudges. It is kept here
for provenance and is not maintained; use the V2.0.0 uv package for all new
work.
