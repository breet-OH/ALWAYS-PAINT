# Extra-PAINT — Tools

Standalone utilities that support figure preparation and data inspection but
are **not** part of the seven ALWAYS-PAINT pipeline modules and are **not**
Picasso plugins. Each tool has its own folder, its own `pyproject.toml` and
`uv.lock`, and lives in the same public repository.

| Folder | What it contains |
|---|---|
| `OffsetShift/` | **OffsetShift V2.0.0** (uv package, `offsetshift` / `offsetshift-core`) plus `OffsetShift_Legacy_V1.0.0.py`, the Windows-only orchestrator it grew from — kept in the same folder for provenance |

Reference images and generated exports are **not committed**; see the
`.gitignore` entries and each tool's `README.md`.
