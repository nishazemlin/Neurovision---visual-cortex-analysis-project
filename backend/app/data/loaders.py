"""Locations of the datasets and static assets, configurable by environment.

Defaults assume the repository layout:

    neurovision/
      datasets/raw/         cell_metadata.csv, scene_response_matrix_naturalscenes_mean.csv,
                            image_properties.csv, natural_scenes_images/
      datasets/processed/   experiment_scene_matrix.csv, experiment_metadata.csv,
                            group_availability.json, image_properties.csv
      public/               models/, stimuli/
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class Settings:
    processed_dir: Path
    raw_dir: Path
    public_dir: Path
    frontend_dir: Path
    runs_dir: Path
    cell_metadata: Path | None
    cell_response: Path | None

    @property
    def exact_mode_available(self) -> bool:
        return bool(self.cell_response and self.cell_response.exists()
                    and self.cell_metadata and self.cell_metadata.exists())


def get_settings() -> Settings:
    raw = Path(os.environ.get("NV_RAW_DIR", ROOT / "datasets" / "raw"))
    cell_resp = os.environ.get("NV_CELL_RESPONSE",
                               str(raw / "scene_response_matrix_naturalscenes_mean.csv"))
    cell_meta = os.environ.get("NV_CELL_METADATA", str(raw / "cell_metadata.csv"))
    # NV_LIGHTWEIGHT=1 forces the matrix-backed mode even if the cell table exists.
    if os.environ.get("NV_LIGHTWEIGHT") == "1":
        cell_resp = cell_meta = ""
    return Settings(
        processed_dir=Path(os.environ.get("NV_PROCESSED_DIR",
                                          ROOT / "datasets" / "processed")),
        raw_dir=raw,
        public_dir=Path(os.environ.get("NV_PUBLIC_DIR", ROOT / "public")),
        frontend_dir=Path(os.environ.get("NV_FRONTEND_DIR", ROOT / "frontend")),
        runs_dir=Path(os.environ.get("NV_RUNS_DIR", ROOT / "runs")),
        cell_metadata=Path(cell_meta) if cell_meta else None,
        cell_response=Path(cell_resp) if cell_resp else None,
    )
