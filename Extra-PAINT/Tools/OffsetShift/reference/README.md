# Reference files for OffsetShift V2 (local only, not committed)

Put your own reference pair here when testing locally:

- one diffraction-limited image: `*.tif` (original, un-upscaled whole frame)
- one Picasso localization table: `*.hdf5`, with its matching `*.yaml`

The DL image must have the same pixel grid as the camera frame recorded in the
HDF5 metadata (`Width`, `Height`), so `oversampling = 1.0`. Exports from the
viewer go to `../output/` by default (or to a folder you choose).

All image and table files in this folder are ignored by `.gitignore` and must
not be uploaded to GitHub.

Run the viewer from the package root with:

    uv sync
    uv run offsetshift

Or export headlessly with:

    uv run offsetshift-core --dl your_DL.tif \
        --locs your_locs.hdf5 --settings your_view.yaml \
        --out ../output --auto-align
