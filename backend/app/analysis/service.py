"""
service.py - the five site operations, framework-free.

Each method takes plain arguments and returns a JSON-serialisable dict, so the
web layer in ``app.py`` is a thin adapter and the whole surface is testable
without starting a server.

Two modes
---------
``exact`` (a cell-level response table was supplied)
    Every endpoint is available and every number is bit-identical to the
    published notebook results.

``lightweight`` (only the static assets)
    Served from the 334 KB experiment x scene matrix instead of the 52 MB
    cell-level table. Notebooks 01, 02, 04 and 03-with-"mean" agree with the
    exact mode to ~2e-16; ``response_measure="best"`` and notebook 03's
    cell-level histogram are refused with an explanatory error, because a
    maximum over scenes is not linear and cannot be recovered from experiment
    means.

Which to deploy: a Python backend should prefer ``exact`` - the cell table is
only ~21 MB resident once parsed, and a full request costs ~0.2 s, almost all
of it the permutation test. The lightweight mode exists for static or
browser-side hosting where no cell-level table can be shipped.
"""

from __future__ import annotations

import json
import pathlib

import numpy as np
import pandas as pd

from . import core
from .core import Sci10Error

NULL_HISTOGRAM_BINS = 40   # matches the notebooks' plot_null_distribution


def _py(value):
    """Convert numpy scalars so the result survives json.dumps."""
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return [_py(v) for v in value.tolist()]
    if isinstance(value, dict):
        return {str(k): _py(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_py(v) for v in value]
    return value


def _records(frame: pd.DataFrame) -> list:
    return [{k: _py(v) for k, v in row.items()}
            for row in frame.to_dict(orient="records")]


def _null_histogram(values, bins=NULL_HISTOGRAM_BINS) -> dict:
    counts, edges = np.histogram(np.asarray(values, dtype=float), bins=bins)
    return {"bin_edges": [float(e) for e in edges],
            "counts": [int(c) for c in counts]}


def _test_payload(result: dict, include_null_distribution: bool) -> dict:
    """Common shape for both permutation tests."""
    out = {
        "test": result["test"],
        "observed": _py(result["observed"]),
        "alternative": result["alternative"],
        "num_permutations": result["num_permutations"],
        "seed": result["seed"],
        "p_value": _py(result["p_value"]),
        "p_value_is_floor": bool(result["p_value_is_floor"]),
        "p_value_label": (
            f"p <= {result['p_value']:.4f}" if result["p_value_is_floor"]
            else f"p = {result['p_value']:.4f}"),
        "null_histogram": _null_histogram(result["null_distribution"]),
        "warnings": list(result["warnings"]),
    }
    if include_null_distribution:
        out["null_distribution"] = [float(v) for v in result["null_distribution"]]
    return out


class Sci10Service:
    """Loads the assets once; every method below is stateless after that."""

    def __init__(self, assets_dir, cell_metadata_path=None,
                 cell_response_path=None, image_properties_path=None):
        assets = pathlib.Path(assets_dir)
        self.matrix = pd.read_csv(assets / "experiment_scene_matrix.csv",
                                  index_col="ophys_experiment_id")
        self.experiment_metadata = pd.read_csv(assets / "experiment_metadata.csv")
        self.availability = json.loads(
            (assets / "group_availability.json").read_text())
        self.image_properties = pd.read_csv(
            image_properties_path or assets / "image_properties.csv")

        self.dataset = None
        if cell_response_path is not None:
            self.dataset = core.load_dataset(
                cell_metadata_path=cell_metadata_path,
                response_path=cell_response_path,
                image_properties_path=(image_properties_path
                                       or assets / "image_properties.csv"))

        missing = [c for c in core.SCENE_COLUMNS if c not in self.matrix.columns]
        if missing:
            raise Sci10Error(
                f"matrix is missing {len(missing)} scene column(s): {missing[:5]}")
        if list(self.matrix.index) != list(
                self.experiment_metadata["ophys_experiment_id"]):
            raise Sci10Error(
                "experiment_scene_matrix.csv and experiment_metadata.csv are "
                "in different row orders; experiment order determines how the "
                "permutation tests consume the RNG, so they must agree")

    # -- plumbing ---------------------------------------------------------

    @property
    def mode(self) -> str:
        return "exact" if self.dataset is not None else "lightweight"

    def describe(self) -> dict:
        return {
            "mode": self.mode,
            "cell_level_table_loaded": self.dataset is not None,
            "n_experiments": int(len(self.experiment_metadata)),
            "n_cells": int(self.experiment_metadata["number_of_cells"].sum()),
            "n_scenes": core.N_SCENES,
            "unavailable_in_this_mode": (
                [] if self.dataset is not None
                else ["overall-response with response_measure='best'",
                      "overall-response cell_values histogram"]),
        }

    def _group(self, area, cre_line, min_depth=0, max_depth=1000, name=None):
        if self.dataset is not None:
            return core.select_group(self.dataset, area, cre_line,
                                     min_depth, max_depth, name)
        return core.select_experiment_group(
            self.matrix, self.experiment_metadata, area, cre_line,
            min_depth, max_depth, name)

    def _scene_groups(self, property_name=None, use_mouse_vision=False,
                      number_of_scenes=20, custom_first_scene_ids=None,
                      custom_second_scene_ids=None):
        """Resolve either a property split or hand-picked groups."""
        if custom_first_scene_ids is not None or custom_second_scene_ids is not None:
            low, high = core.validate_custom_scene_groups(
                custom_first_scene_ids or [], custom_second_scene_ids or [])
            return {"low_scene_ids": low, "high_scene_ids": high,
                    "low_label": "Group 1 scenes", "high_label": "Group 2 scenes",
                    "property_column": None, "custom": True}
        if property_name is None:
            raise Sci10Error(
                "give either property_name or both custom scene-group lists")
        column = core.resolve_property_column(
            self.image_properties, property_name, use_mouse_vision)
        low, high = core.low_high_scene_ids(
            self.image_properties, column, number_of_scenes)
        return {"low_scene_ids": low, "high_scene_ids": high,
                "low_label": f"Low {column}", "high_label": f"High {column}",
                "property_column": column, "custom": False}

    # -- endpoints --------------------------------------------------------

    def group_summary(self, area, cre_line, min_depth=0, max_depth=1000) -> dict:
        """describe_group, as values."""
        group = self._group(area, cre_line, min_depth, max_depth)
        return _py(core.describe_group(group))

    def image_effect(self, area, cre_line, min_depth=0, max_depth=1000,
                     property_name=None, use_mouse_vision=False,
                     number_of_scenes=20, custom_first_scene_ids=None,
                     custom_second_scene_ids=None, alternative="two-sided",
                     seed=core.DEFAULT_SEED,
                     num_permutations=core.DEFAULT_PERMUTATIONS,
                     include_null_distribution=False) -> dict:
        """Notebook 01 - does an image property change one group's responses?"""
        group = self._group(area, cre_line, min_depth, max_depth)
        group.require_cells()
        scenes = self._scene_groups(property_name, use_mouse_vision,
                                    number_of_scenes, custom_first_scene_ids,
                                    custom_second_scene_ids)
        summary = core.low_high_experiment_summary(
            group, scenes["low_scene_ids"], scenes["high_scene_ids"])
        differences = summary["difference_mean"]
        result = core.paired_permutation_test(
            differences, num_permutations, alternative, seed)
        described = core.describe_group(group)
        return {
            "notebook": "01_One_Group_High_vs_Low_Images",
            "group": _py(described),
            "scenes": _py(scenes),
            "experiments": _records(summary),
            "mean_difference_all_experiments": float(np.mean(differences)),
            "n_positive_differences": int((differences > 0).sum()),
            **_test_payload(result, include_null_distribution),
            "warnings": list(result["warnings"]) + list(described["warnings"]),
        }

    def group_difference(self, group_1, group_2, property_name=None,
                         use_mouse_vision=False, number_of_scenes=20,
                         custom_first_scene_ids=None,
                         custom_second_scene_ids=None,
                         alternative="two-sided", seed=core.DEFAULT_SEED,
                         num_permutations=core.DEFAULT_PERMUTATIONS,
                         include_paired_tests=True,
                         include_null_distribution=False) -> dict:
        """Notebook 02 - does the image effect differ between two groups?"""
        g1 = self._group(**{**group_1, "name": group_1.get("name")})
        g2 = self._group(**{**group_2, "name": group_2.get("name")})
        g1.require_cells()
        g2.require_cells()
        scenes = self._scene_groups(property_name, use_mouse_vision,
                                    number_of_scenes, custom_first_scene_ids,
                                    custom_second_scene_ids)
        s1 = core.low_high_experiment_summary(
            g1, scenes["low_scene_ids"], scenes["high_scene_ids"])
        s2 = core.low_high_experiment_summary(
            g2, scenes["low_scene_ids"], scenes["high_scene_ids"])
        result = core.independent_permutation_test(
            s1["difference_mean"], s2["difference_mean"],
            num_permutations, alternative, seed)

        d1, d2 = core.describe_group(g1), core.describe_group(g2)
        indicator_warnings = core.compare_indicators(g1, g2)
        payload = {
            "notebook": "02_Two_Groups_Image_Effect",
            "group_1": {"summary": _py(d1), "experiments": _records(s1),
                        "mean_difference": float(np.mean(s1["difference_mean"]))},
            "group_2": {"summary": _py(d2), "experiments": _records(s2),
                        "mean_difference": float(np.mean(s2["difference_mean"]))},
            "scenes": _py(scenes),
            **_test_payload(result, include_null_distribution),
            "indicator_warnings": indicator_warnings,
            "warnings": (list(result["warnings"]) + indicator_warnings
                         + d1["warnings"] + d2["warnings"]),
        }
        if include_paired_tests:
            # Each group against zero. Context only - this does NOT test whether
            # the two groups differ; the main test above does.
            # Reproduces notebook 02 exactly: paired_alternative is fixed to
            # "two-sided" whatever the main test's alternative, and ONE stream
            # seeded once serves group 1 then group 2 (random.seed(2026) at the
            # top of that cell). NeuroVision 3.0 validation found that the
            # earlier per-test seeding and inherited alternative diverged from
            # the notebook whenever a p-value was not at its floor.
            import random as _random
            stream = _random.Random(seed)
            paired_alternative = "two-sided"
            payload["paired_tests"] = {
                "note": ("each group against zero (two-sided), for context only; "
                         "the group comparison is the main test above"),
                "alternative": paired_alternative,
                "group_1": _test_payload(
                    core.paired_permutation_test(
                        s1["difference_mean"], num_permutations, paired_alternative,
                        seed, rng=stream),
                    include_null_distribution),
                "group_2": _test_payload(
                    core.paired_permutation_test(
                        s2["difference_mean"], num_permutations, paired_alternative,
                        seed, rng=stream),
                    include_null_distribution),
            }
        return payload

    def overall_response(self, group_1, group_2, scene_id_list=None,
                         response_measure="mean", alternative="two-sided",
                         seed=core.DEFAULT_SEED,
                         num_permutations=core.DEFAULT_PERMUTATIONS,
                         include_cell_values=False,
                         include_null_distribution=False) -> dict:
        """Notebook 03 - do two groups differ in overall response size?"""
        if response_measure == "best" and self.dataset is None:
            raise Sci10Error(
                "response_measure='best' needs the cell-level response table: "
                "it takes a maximum over scenes per cell, which is not linear "
                "and cannot be recovered from the experiment x scene matrix. "
                "Start the service with cell_response_path set, or use "
                "response_measure='mean'.")
        g1 = self._group(**group_1)
        g2 = self._group(**group_2)
        g1.require_cells()
        g2.require_cells()
        s1, cells_1 = core.overall_experiment_summary(
            g1, scene_id_list, response_measure)
        s2, cells_2 = core.overall_experiment_summary(
            g2, scene_id_list, response_measure)
        result = core.independent_permutation_test(
            s1["experiment_response"], s2["experiment_response"],
            num_permutations, alternative, seed)

        d1, d2 = core.describe_group(g1), core.describe_group(g2)
        indicator_warnings = core.compare_indicators(g1, g2)
        warnings = (list(result["warnings"]) + indicator_warnings
                    + d1["warnings"] + d2["warnings"])
        if response_measure == "best":
            warnings.append(
                "response_measure='best' takes each cell's maximum across "
                "scenes, so a few extreme cells can dominate an experiment's "
                "value; check the cell-level histogram before interpreting.")
        payload = {
            "notebook": "03_Two_Groups_Overall_Response",
            "response_measure": response_measure,
            "n_scenes_used": core.N_SCENES if scene_id_list is None else len(scene_id_list),
            "group_1": {"summary": _py(d1), "experiments": _records(s1),
                        "mean_response": float(np.mean(s1["experiment_response"]))},
            "group_2": {"summary": _py(d2), "experiments": _records(s2),
                        "mean_response": float(np.mean(s2["experiment_response"]))},
            **_test_payload(result, include_null_distribution),
            "indicator_warnings": indicator_warnings,
            "warnings": warnings,
        }
        if include_cell_values:
            if self.dataset is None:
                raise Sci10Error(
                    "the cell-level histogram needs the cell-level response "
                    "table; this service is running in lightweight mode")
            payload["cell_values"] = {
                "group_1": [float(v) for v in cells_1],
                "group_2": [float(v) for v in cells_2],
            }
        return payload

    def driving_images(self, area, cre_line, min_depth=0, max_depth=1000,
                       property_name=None, use_mouse_vision=False,
                       number_of_scenes=20, alternative="two-sided",
                       seed=core.DEFAULT_SEED,
                       num_permutations=core.DEFAULT_PERMUTATIONS,
                       include_null_distribution=False) -> dict:
        """Notebook 04 - do the images that drive the cells most differ?"""
        group = self._group(area, cre_line, min_depth, max_depth)
        group.require_cells()
        if property_name is None:
            raise Sci10Error("property_name is required for this analysis")
        column = core.resolve_property_column(
            self.image_properties, property_name, use_mouse_vision)
        # Ranking n and the scene-group n are the same control as in the
        # notebook; validate it against the number of scenes being ranked.
        core.low_high_scene_ids(self.image_properties, column, number_of_scenes)

        summary = core.top_bottom_property_summary(
            group, self.image_properties, column, number_of_scenes)
        differences = summary["difference"]
        result = core.paired_permutation_test(
            differences, num_permutations, alternative, seed)

        ranking = core.group_scene_table(group)
        bottom_ids, top_ids = core.low_high_scene_ids(
            ranking, "mean_response", number_of_scenes)
        described = core.describe_group(group)
        return {
            "notebook": "04_Which_Images_Drive_Cells",
            "group": _py(described),
            "property_column": column,
            "number_of_scenes": number_of_scenes,
            "experiments": _records(summary),
            "mean_difference_all_experiments": float(np.mean(differences)),
            "group_scene_ranking": _records(ranking),
            "top_scene_ids": top_ids,
            "bottom_scene_ids": bottom_ids,
            **_test_payload(result, include_null_distribution),
            "warnings": list(result["warnings"]) + list(described["warnings"]),
        }
