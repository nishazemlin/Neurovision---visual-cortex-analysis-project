"""
build_assets.py - build the static assets the site serves, from the source CSVs.

    python build_assets.py --data-dir /path/to/project --out-dir ./assets

Produces three files:

  experiment_scene_matrix.csv   211 x 118 mean response per experiment per scene
  experiment_metadata.csv       211 rows: area, cell line, depth, reporter,
                                indicator, cell count - the matrix's index sidecar
  group_availability.json       the 19 populated area x cell-line combinations
                                plus global vocabularies, for the UI selectors

Row order in the first two files is first appearance in the response CSV, not
sorted by id. That is deliberate: the permutation tests draw one random value
per experiment, so re-ordering them changes the p-value. Do not re-sort.
"""

import argparse
import json
import pathlib
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "backend" / "app" / "analysis"))
import core


def build(data_dir, out_dir):
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ds = core.load_dataset(data_dir=data_dir)
    print(f"loaded {ds.n_cells} cells, {ds.n_experiments} experiments")

    # The experiment-level assets are only valid if every metadata field really
    # is constant within an experiment. Assert it rather than trusting it.
    varying = [c for c in ("targeted_structure", "cre_line", "imaging_depth",
                           "reporter_line", "cell_class")
               if c in ds.cells.columns
               and ds.cells.groupby("ophys_experiment_id")[c].nunique().max() > 1]
    if varying:
        raise core.Sci10Error(
            f"these fields vary within an experiment, so experiment-level "
            f"assets would be wrong: {varying}"
        )

    matrix = core.precompute_experiment_matrix(ds)
    meta = core.precompute_experiment_metadata(ds)
    if list(matrix.index) != list(meta["ophys_experiment_id"]):
        raise core.Sci10Error("matrix and metadata rows are out of step")

    matrix_path = out_dir / "experiment_scene_matrix.csv"
    meta_path = out_dir / "experiment_metadata.csv"
    # Full precision, deliberately: rounding to 10 decimals shifted
    # experiment-level means by ~2e-12, which is 10,000x the ~2e-16 intrinsic
    # difference between the matrix and cell-level paths. The extra bytes are
    # worth it for an asset whose purpose is to reproduce the analysis.
    matrix.to_csv(matrix_path)
    meta.to_csv(meta_path, index=False)

    # Availability cube for the UI selectors.
    groups = []
    for (area, cre), rows in meta.groupby(["targeted_structure", "cre_line"],
                                          sort=True):
        depths = rows.groupby("imaging_depth").size()
        reporters = sorted(rows["reporter_line"].unique())
        groups.append({
            "area": area,
            "cre_line": cre,
            "cell_class": sorted(rows["cell_class"].unique())[0],
            "n_experiments": int(len(rows)),
            "n_cells": int(rows["number_of_cells"].sum()),
            "depths": {str(int(d)): int(n) for d, n in sorted(depths.items())},
            "reporter_lines": reporters,
            "indicators": sorted(rows["indicator"].unique()),
        })

    properties = [c for c in ds.image_properties.columns if c != "scene_id"]
    tied = [c for c in properties
            if ds.image_properties[c].nunique() < len(ds.image_properties)]

    availability = {
        "areas": sorted(meta["targeted_structure"].unique()),
        "cre_lines": sorted(meta["cre_line"].unique()),
        "depths": sorted(int(d) for d in meta["imaging_depth"].unique()),
        "n_scenes": core.N_SCENES,
        "n_experiments_total": int(len(meta)),
        "n_cells_total": int(meta["number_of_cells"].sum()),
        "properties": properties,
        "disabled_properties": sorted(
            set(core.DISABLED_PROPERTY_COLUMNS) | set(tied)),
        "max_number_of_scenes": core.MAX_SCENES_PER_GROUP,
        "response_measures": ["mean", "best"],
        "alternatives": list(core.ALTERNATIVES),
        "default_seed": core.DEFAULT_SEED,
        "default_permutations": core.DEFAULT_PERMUTATIONS,
        "groups": groups,
    }
    availability_path = out_dir / "group_availability.json"
    availability_path.write_text(json.dumps(availability, indent=1))

    # Copy image_properties.csv in so the asset directory is self-contained.
    import shutil
    shutil.copy(pathlib.Path(data_dir) / "image_properties.csv",
                out_dir / "image_properties.csv")

    # Prove the assets reproduce the cell-level pipeline before shipping them.
    column = core.resolve_property_column(ds.image_properties, "rms_contrast", False)
    low, high = core.low_high_scene_ids(ds.image_properties, column, 20)
    exact = core.low_high_experiment_summary(
        core.select_group(ds, "VISp", "Slc17a7-IRES2-Cre"), low, high)
    from_matrix = core.low_high_experiment_summary(
        core.select_experiment_group(matrix, meta, "VISp", "Slc17a7-IRES2-Cre"),
        low, high)
    if list(exact["ophys_experiment_id"]) != list(from_matrix["ophys_experiment_id"]):
        raise core.Sci10Error("matrix path returns experiments in a different "
                              "order; this would change p-values")
    err = float(np.max(np.abs(exact["difference_mean"].to_numpy()
                              - from_matrix["difference_mean"].to_numpy())))
    if not err < 1e-12:
        raise core.Sci10Error(f"matrix path disagrees with cell level by {err:.2e}")
    if list(exact["number_of_cells"]) != list(from_matrix["number_of_cells"]):
        raise core.Sci10Error("matrix path lost the real cell counts")

    for p in (matrix_path, meta_path, availability_path):
        print(f"  {p.name:32s} {p.stat().st_size / 1e3:8.1f} KB")
    print(f"self-check: matrix path agrees with cell level to {err:.2e}, "
          f"experiment order and cell counts preserved")
    return availability


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="assets")
    a = ap.parse_args()
    build(a.data_dir, a.out_dir)
