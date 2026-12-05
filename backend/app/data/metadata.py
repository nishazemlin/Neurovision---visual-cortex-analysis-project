"""Catalogues the UI selects from: neuron groups, image features, stimuli.

A "neuron" selection in NeuroVision is a recorded *neuron group*: one visual
area x one Cre line (optionally narrowed by imaging depth). That is the unit
every notebook analyses - cells are averaged within each imaging experiment,
and the experiment is the unit of the statistical test. No notebook analyses a
single cell, so the site does not offer single-cell statistics.
"""

from __future__ import annotations

import pandas as pd

GROUP_ID_SEP = "--"

AREA_NAMES = {
    "VISp": "Primary visual area",
    "VISl": "Lateral visual area",
    "VISal": "Anterolateral visual area",
}

# Wording from notebook 00, "What is in the table?" (cell 19) and Part 2.
FEATURE_DESCRIPTIONS = {
    "mean_luminance": ("Mean luminance", "Average brightness (0-255).", "gray level"),
    "rms_contrast": ("RMS contrast", "Variation in brightness: standard deviation of pixel values.", "gray level"),
    "edge_density": ("Edge density", "Fraction of pixels with a sharp change to a neighbour (threshold 20 gray levels). Targets the very finest detail.", "fraction"),
    "boundary_density": ("Boundary density", "Fraction of pixels on a strong boundary, relative to the strongest boundary in the same image.", "fraction"),
    "homogeneity": ("Homogeneity", "Average variation within 16 x 16 pixel blocks (lower = smoother).", "gray level"),
    "horizontal_features": ("Horizontal features", "Fraction of strong large-scale boundaries that are horizontal.", "fraction"),
    "vertical_features": ("Vertical features", "Fraction of strong large-scale boundaries that are vertical.", "fraction"),
    "diagonal_features": ("Diagonal features", "Fraction of strong large-scale boundaries that are diagonal.", "fraction"),
    "low_spatial_freq_fraction": ("Low spatial-frequency fraction", "Fraction of image power that is coarse.", "fraction"),
    "medium_spatial_freq_fraction": ("Medium spatial-frequency fraction", "Fraction of image power at medium scale.", "fraction"),
    "high_spatial_freq_fraction": ("High spatial-frequency fraction", "Fraction of image power that is fine detail.", "fraction"),
}

MOUSE_VISION_NOTE = ("Measured on the image blurred to approximate mouse acuity "
                     "(0.5 cycles/degree), as in notebook 00 Part 5.")


def group_id(area: str, cre_line: str) -> str:
    return f"{area}{GROUP_ID_SEP}{cre_line}"


def parse_group_id(gid: str) -> tuple[str, str]:
    if GROUP_ID_SEP not in gid:
        raise ValueError(f"neuron group id {gid!r} must look like 'VISp--Cux2-CreERT2'")
    area, cre = gid.split(GROUP_ID_SEP, 1)
    return area, cre


def neuron_groups(availability: dict, experiment_metadata: pd.DataFrame) -> list[dict]:
    out = []
    for g in availability["groups"]:
        gid = group_id(g["area"], g["cre_line"])
        exps = experiment_metadata[
            (experiment_metadata["targeted_structure"] == g["area"])
            & (experiment_metadata["cre_line"] == g["cre_line"])]
        out.append({
            "id": gid,
            "area": g["area"],
            "area_name": AREA_NAMES.get(g["area"], g["area"]),
            "cre_line": g["cre_line"],
            "cell_class": g.get("cell_class"),
            "n_experiments": g["n_experiments"],
            "n_cells": g["n_cells"],
            "depths_um": {int(k): v for k, v in g["depths"].items()},
            "reporter_lines": g["reporter_lines"],
            "indicators": g["indicators"],
            "experiment_ids": [int(e) for e in exps["ophys_experiment_id"]],
            "experiment_container_ids": sorted({int(c) for c in exps["experiment_container_id"]}),
            "session_type": "three_session_B",
            "small_group": g["n_experiments"] < 5,
            "model": {"kind": "brain_region", "node": g["area"],
                      "label": f"{g['area']} (Allen CCF v3 region mesh)",
                      "is_recorded_cell": False},
        })
    return out


def features(image_properties: pd.DataFrame, disabled: list[str]) -> list[dict]:
    out = []
    cols = [c for c in image_properties.columns if c != "scene_id"]
    for col in cols:
        mouse = col.endswith("_mouse")
        base = col[: -len("_mouse")] if mouse else col
        label, desc, unit = FEATURE_DESCRIPTIONS.get(base, (base, "", ""))
        values = image_properties[col]
        n_distinct = int(values.nunique())
        disabled_reason = None
        if col in disabled:
            disabled_reason = (f"{col} is identically 0 for every image, so a "
                               "low/high split on it is meaningless (notebook 00, Part 5).")
        elif n_distinct < len(values):
            disabled_reason = f"only {n_distinct} distinct values among {len(values)} images"
        out.append({
            "id": col,
            "property_name": base,
            "use_mouse_vision": mouse,
            "label": label + (" (mouse vision)" if mouse else ""),
            "description": desc + (" " + MOUSE_VISION_NOTE if mouse else ""),
            "unit": unit,
            "min": float(values.min()), "max": float(values.max()),
            "mean": float(values.mean()),
            "enabled": disabled_reason is None,
            "disabled_reason": disabled_reason,
            "source_notebook": "00_Image_Properties_Explorer",
        })
    return out


def stimuli(image_properties: pd.DataFrame) -> list[dict]:
    out = []
    for _, row in image_properties.iterrows():
        sid = int(row["scene_id"])
        out.append({
            "scene_id": sid,
            "file": f"scene_{sid:03d}.png",
            "image_url": f"/stimuli/full/scene_{sid:03d}.jpg",
            "thumb_url": f"/stimuli/thumb/scene_{sid:03d}.jpg",
            "properties": {c: float(row[c]) for c in image_properties.columns if c != "scene_id"},
        })
    return out
