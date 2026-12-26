# Uploading OffsetShift to the public repository (webpage, no commands)

Upload the `OffsetShift/` folder (code, docs, `pyproject.toml`, `uv.lock`,
`src/`, and `OffsetShift_Legacy_V1.0.0.py`) by dragging it into your
repository's `Extra-PAINT/Tools/` folder. Both versions live in that one folder:
V2.0.0 is the active uv package; V1.0.0 is the historical Windows orchestrator
it grew from.

## What to upload

- `README.md`, `GITHUB_UPLOAD_MANUAL.md`, `reference/README.md`
- `pyproject.toml`, `uv.lock`
- `src/offsetshift/` (`__init__.py`, `core.py`, `viewer.py`)
- `offsetshift_core.py`, `offsetshift_gui.py` (compatibility launchers)
- `OffsetShift_Legacy_V1.0.0.py` (provenance; not maintained)

## What NOT to upload

- **All reference images and localization data** (`*.tif`, `*.TIF`, `*.hdf5`,
  `*.png` in `reference/` or `output/`) — those belong to other projects and
  are excluded by `.gitignore`.
- `output/` files, `__pycache__`, `.venv`, `.git`, and large datasets.

## Web upload

1. On GitHub, open the repository and navigate to
   `Codes/Extra-PAINT/Tools/OffsetShift/`.
2. Click **Add file → Upload files** and drag the files and `src/` folder above.
3. Commit message: `Add OffsetShift V2.0.0 with Legacy V1.0.0 provenance`.
4. Optionally create a Release tagged `v2.0.0`.

Git essentials (repository, commit, branch, tag, remote, push, `.gitignore`)
are explained in `notes/github-upload.md` in the main project. Web upload
creates the commit through your browser; no personal access token is needed.

## Version history

- **V1.0.0** — `OffsetShift_Legacy_V1.0.0.py`: Windows-only orchestrator that
  drove Picasso:Render and FIJI with simulated keystrokes. Kept for provenance.
- **V2.0.0** — this package: cross-platform uv package that renders directly
  from the HDF5 table with Picasso 0.10.3's own routine, detects the whole-image
  offset, and exports aligned test-field channels plus reversible 16-bit TIFFs.
  FOV/ROI section pending.
