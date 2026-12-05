"""
sci10.core - shared analysis core extracted from the SCI10L "Codes of Neurons"
Colab notebooks (00-04).

Every function that appeared in more than one notebook was byte-identical across
all of them, so this module is a faithful consolidation rather than a merge.

Two deliberate design decisions
-------------------------------
1. The *data path* is vectorised. ``select_group`` was 88% of notebook runtime
   (1.80 s of 2.05 s) because it tested membership against a 22,000-element list
   and matched keys with a nested loop. Here it uses a hash-based index and runs
   in ~0.005 s, a ~360x speed-up.

2. The *permutation tests are NOT vectorised*, on purpose. Reproducing the
   notebooks' published p-values bit-for-bit requires consuming the ``random``
   module's stream in exactly the same order and sequence of calls
   (``random.choice([True, False])`` per difference; ``random.sample`` over the
   pooled list), and computing the statistic with ``statistics.mean`` rather
   than ``numpy.mean``. Swapping in a numpy RNG would give statistically
   equivalent but numerically different p-values, breaking agreement with
   results students have already written up. The tests cost ~0.2 s, so there is
   nothing to gain by changing them.

Order matters and is preserved
------------------------------
Experiments are kept in *first-appearance order* (the order they occur in the
response CSV), exactly as the notebooks' ``get_unique_values`` produced them.
This is not cosmetic: the permutation tests draw one random value per list
element, so a different ordering consumes the RNG differently and yields a
different p-value. ``pandas.groupby`` would re-sort by key, so it is avoided in
the paths that feed a test.

Guards
------
Conditions the notebooks allowed to pass silently now raise ``Sci10Error``.
See ``GUARDS`` at the bottom of this module for the full list.
"""

from __future__ import annotations

import random
import statistics
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

__all__ = [
    "Sci10Error", "Dataset", "GroupSelection",
    "load_dataset", "select_group", "describe_group", "compare_indicators",
    "unique_in_order", "lookup", "experiment_means",
    "mean_response_for_scenes", "best_response_for_scenes",
    "low_high_scene_ids", "resolve_property_column",
    "low_high_experiment_summary", "overall_experiment_summary",
    "scene_table_for_experiment", "group_scene_table",
    "top_bottom_property_summary",
    "paired_permutation_test", "independent_permutation_test",
    "precompute_experiment_matrix", "precompute_experiment_metadata",
    "select_experiment_group",
    "N_SCENES", "SCENE_COLUMNS", "MAX_SCENES_PER_GROUP",
    "DISABLED_PROPERTY_COLUMNS", "DEFAULT_SEED", "DEFAULT_PERMUTATIONS",
]

# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------

N_SCENES = 118
SCENE_COLUMNS = [str(i) for i in range(N_SCENES)]

#: ``low`` and ``high`` are the head of an ascending and a descending sort of the
#: same 118 rows, so any n above floor(118/2) puts the same scene in both groups
#: and the "difference" partly compares scenes against themselves.
MAX_SCENES_PER_GROUP = N_SCENES // 2  # 59

#: ``edge_density_mouse`` is identically 0 for all 118 blurred images, so a
#: low/high split on it is pure sort order and any test on it is meaningless.
DISABLED_PROPERTY_COLUMNS = frozenset({"edge_density_mouse"})

DEFAULT_SEED = 2026
DEFAULT_PERMUTATIONS = 10_000
ALTERNATIVES = ("greater", "less", "two-sided")

#: Below this many experiments a result is reported with a warning attached.
SMALL_GROUP_EXPERIMENTS = 5


class Sci10Error(ValueError):
    """A caller mistake that the notebooks would have let through silently."""


# --------------------------------------------------------------------------
# Order-preserving helpers (replacing the notebooks' O(n^2) versions)
# --------------------------------------------------------------------------

def unique_in_order(values):
    """Unique values in order of first appearance.

    Replaces ``get_unique_values``. The notebook version was O(n^2); this is
    O(n) and returns an identical list.
    """
    seen = set()
    out = []
    for v in values:
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out


def lookup(keys, values, query_keys, default=np.nan):
    """Map ``query_keys`` through the ``keys -> values`` correspondence.

    Replaces ``match_columns``. The notebook version was a nested loop with no
    early exit, and because it never broke out it silently kept the **last**
    match for a duplicated key. That behaviour is preserved here deliberately
    (later entries overwrite earlier ones while the dict is built) so results
    cannot change, but it is now explicit rather than accidental.
    """
    table = {}
    for k, v in zip(keys, values):
        table[k] = v          # last wins, matching match_columns
    return [table.get(k, default) for k in query_keys]


def experiment_means(experiment_ids, values, unique_ids=None):
    """Mean of ``values`` within each experiment, in first-appearance order.

    Returns ``(unique_ids, means)``. Computed as ``np.mean`` over each
    experiment's values in their original order, which is bit-identical to the
    notebooks' ``get_experiment_means``.
    """
    exp = np.asarray(experiment_ids)
    vals = np.asarray(values, dtype=float)
    if exp.shape[0] != vals.shape[0]:
        raise Sci10Error(
            f"experiment_ids ({exp.shape[0]}) and values ({vals.shape[0]}) "
            "must be the same length"
        )
    if unique_ids is None:
        unique_ids = unique_in_order(experiment_ids)
    means = [float(np.mean(vals[exp == one])) for one in unique_ids]
    return unique_ids, means


# --------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------

@dataclass
class Dataset:
    """The three CSVs, loaded once, with hash indexes built up front."""

    cells: pd.DataFrame                 # cell_metadata + cell_key column
    response_keys: np.ndarray           # cell_key per response row, CSV order
    response_values: np.ndarray         # (n_cells, 118) float64, scenes 0..117
    image_properties: pd.DataFrame
    image_dir: Path | None = None
    _key_to_experiment: dict = field(default_factory=dict, repr=False)
    #: Hash index over ``response_keys``, built once so that row selection is a
    #: hash lookup rather than the notebooks' list scan.
    _response_index: pd.Index | None = field(default=None, repr=False)

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    @property
    def n_experiments(self) -> int:
        return int(self.cells["ophys_experiment_id"].nunique())

    @property
    def areas(self):
        return sorted(self.cells["targeted_structure"].unique())

    @property
    def cre_lines(self):
        return sorted(self.cells["cre_line"].unique())


def load_dataset(data_dir=None, *, cell_metadata_path=None,
                 response_path=None, image_properties_path=None,
                 image_dir=None) -> Dataset:
    """Load the three CSVs and build the indexes ``select_group`` needs.

    Either pass ``data_dir`` (expecting the notebooks' filenames inside it) or
    the three paths individually. Call this **once** at process start: the
    response CSV is 52 MB and takes ~10 s to parse.
    """
    if data_dir is not None:
        data_dir = Path(data_dir)
        cell_metadata_path = cell_metadata_path or data_dir / "cell_metadata.csv"
        response_path = response_path or data_dir / "scene_response_matrix_naturalscenes_mean.csv"
        image_properties_path = image_properties_path or data_dir / "image_properties.csv"
        image_dir = image_dir or data_dir / "natural_scenes_images"
    missing = [n for n, p in (("cell_metadata", cell_metadata_path),
                              ("response matrix", response_path),
                              ("image_properties", image_properties_path))
               if p is None]
    if missing:
        raise Sci10Error(f"no path given for: {', '.join(missing)}")

    cells = pd.read_csv(cell_metadata_path)
    response = pd.read_csv(response_path)
    image_properties = pd.read_csv(image_properties_path)

    # cell_key is built the same way in every notebook.
    cells = cells.copy()
    cells["cell_key"] = (cells["ophys_experiment_id"].astype(str) + "_"
                         + cells["cell_specimen_id"].astype(str))

    missing_cols = [c for c in SCENE_COLUMNS if c not in response.columns]
    if missing_cols:
        raise Sci10Error(
            f"response matrix is missing {len(missing_cols)} scene column(s), "
            f"first few: {missing_cols[:5]}"
        )
    if "cell_key" not in response.columns:
        raise Sci10Error("response matrix has no 'cell_key' column")

    response_keys = response["cell_key"].to_numpy()
    response_values = response[SCENE_COLUMNS].to_numpy(dtype=float)

    # Fail loudly on a broken join rather than producing NaN rows later.
    meta_keys = set(cells["cell_key"])
    orphans = [k for k in response_keys if k not in meta_keys]
    if orphans:
        raise Sci10Error(
            f"{len(orphans)} response row(s) have no metadata, "
            f"first few: {orphans[:3]}"
        )
    if len(set(response_keys)) != len(response_keys):
        raise Sci10Error("response matrix contains duplicate cell_key values")

    key_to_experiment = dict(zip(cells["cell_key"], cells["ophys_experiment_id"]))

    return Dataset(
        cells=cells,
        response_keys=response_keys,
        response_values=response_values,
        image_properties=image_properties,
        image_dir=Path(image_dir) if image_dir is not None else None,
        _key_to_experiment=key_to_experiment,
        _response_index=pd.Index(response_keys),
    )


# --------------------------------------------------------------------------
# Group selection
# --------------------------------------------------------------------------

@dataclass
class GroupSelection:
    """One brain area x cell line x depth range, and its responses."""

    cells: pd.DataFrame
    response_values: np.ndarray        # (n_selected_cells, 118)
    response_keys: np.ndarray
    experiment_ids: list               # one per response row, CSV order
    area: str
    cre_line: str
    min_depth: float
    max_depth: float
    name: str
    #: Real cell counts per experiment. Required when the group is backed by a
    #: precomputed experiment x scene matrix, where each "row" is already an
    #: experiment rather than a cell.
    cell_counts: dict | None = None
    #: True when ``response_values`` holds experiment means rather than
    #: per-cell responses. Non-linear measures are refused for such groups.
    is_matrix_backed: bool = False

    @property
    def is_empty(self) -> bool:
        return len(self.cells) == 0

    @property
    def unique_experiment_ids(self) -> list:
        return unique_in_order(self.experiment_ids)

    @property
    def n_cells(self) -> int:
        if self.cell_counts is not None:
            return int(sum(self.cell_counts.values()))
        return len(self.cells)

    def counts_for(self, unique_exps) -> list:
        """Cells contributing to each experiment, in the given order."""
        if self.cell_counts is not None:
            return [int(self.cell_counts[e]) for e in unique_exps]
        return [self.experiment_ids.count(e) for e in unique_exps]

    @property
    def n_experiments(self) -> int:
        return len(self.unique_experiment_ids)

    def require_cells(self) -> None:
        if self.is_empty:
            raise Sci10Error(
                f"no cells for {self.name} between {self.min_depth} and "
                f"{self.max_depth} um - this combination has no data"
            )


def select_group(dataset: Dataset, area: str, cre_line: str,
                 min_depth: float = 0, max_depth: float = 1000,
                 name: str | None = None) -> GroupSelection:
    """Select one group of cells and their responses.

    Vectorised replacement for the notebooks' ``select_group``. Row order of the
    response table is preserved exactly, so ``experiment_ids`` matches the
    notebooks' first-appearance ordering.

    Unknown area or cell-line names raise rather than returning an empty group,
    because in practice they are spelling mistakes.
    """
    valid_areas = set(dataset.cells["targeted_structure"].unique())
    valid_lines = set(dataset.cells["cre_line"].unique())
    if area not in valid_areas:
        raise Sci10Error(
            f"unknown brain area {area!r}; valid names: {sorted(valid_areas)}"
        )
    if cre_line not in valid_lines:
        raise Sci10Error(
            f"unknown cell line {cre_line!r}; valid names: {sorted(valid_lines)}"
        )
    if min_depth > max_depth:
        raise Sci10Error(
            f"min_depth ({min_depth}) is greater than max_depth ({max_depth})"
        )

    meta = dataset.cells
    keep = ((meta["targeted_structure"] == area)
            & (meta["cre_line"] == cre_line)
            & (meta["imaging_depth"] >= min_depth)
            & (meta["imaging_depth"] <= max_depth))
    group_cells = meta[keep]

    selected = set(group_cells["cell_key"])
    index = dataset._response_index
    if index is None:                       # Dataset built by hand, not loaded
        index = pd.Index(dataset.response_keys)
    row_mask = np.asarray(index.isin(selected))

    group_keys = dataset.response_keys[row_mask]
    group_values = dataset.response_values[row_mask]
    key_to_exp = dataset._key_to_experiment
    experiment_ids = [key_to_exp[k] for k in group_keys]

    return GroupSelection(
        cells=group_cells,
        response_values=group_values,
        response_keys=group_keys,
        experiment_ids=experiment_ids,
        area=area,
        cre_line=cre_line,
        min_depth=min_depth,
        max_depth=max_depth,
        name=name or f"{area} {cre_line}",
    )


def indicator_name(reporter_line: str) -> str:
    """GCaMP6f / GCaMP6s / unknown, from a reporter line name."""
    if "GCaMP6f" in reporter_line or "GC6f" in reporter_line:
        return "GCaMP6f"
    if "GCaMP6s" in reporter_line or "GC6s" in reporter_line:
        return "GCaMP6s"
    return "unknown"


def describe_group(group: GroupSelection) -> dict:
    """Structured version of the notebooks' ``describe_group`` printout.

    Returns values instead of printing, but keeps every warning the notebooks
    emitted - the calcium-indicator caveat is pedagogically load-bearing.
    """
    warnings: list[str] = []
    if group.is_empty:
        return {"group_name": group.name, "n_cells": 0, "n_experiments": 0,
                "cells_per_experiment": None, "depths": {},
                "reporter_lines": [], "indicators": [],
                "warnings": [f"No cells found for {group.name} between "
                             f"{group.min_depth} and {group.max_depth} um."]}

    exp_list = list(group.cells["ophys_experiment_id"])
    unique_exps = unique_in_order(exp_list)
    counts = group.counts_for(unique_exps)

    depths = lookup(exp_list, list(group.cells["imaging_depth"]), unique_exps)
    reporters = lookup(exp_list, list(group.cells["reporter_line"]), unique_exps)

    depth_hist: dict = {}
    for d in depths:
        depth_hist[int(d)] = depth_hist.get(int(d), 0) + 1

    reporter_hist: dict = {}
    for r in reporters:
        reporter_hist[r] = reporter_hist.get(r, 0) + 1

    indicators = unique_in_order([indicator_name(r) for r in reporters])
    if len(indicators) > 1:
        warnings.append(
            f"{group.name} mixes experiments recorded with different calcium "
            "indicators (GCaMP6f and GCaMP6s). GCaMP6s produces larger, slower "
            "signals, so response sizes are not directly comparable."
        )
    if len(unique_exps) < SMALL_GROUP_EXPERIMENTS:
        warnings.append(
            f"{group.name} has only {len(unique_exps)} experiment(s); the "
            "experiment is the unit of analysis, so this gives a weak test."
        )

    return {
        "group_name": group.name,
        "n_cells": group.n_cells,
        "n_experiments": len(unique_exps),
        "cells_per_experiment": {"min": min(counts), "max": max(counts)},
        "depths": dict(sorted(depth_hist.items())),
        "reporter_lines": dict(sorted(reporter_hist.items())),
        "indicators": sorted(indicators),
        "warnings": warnings,
    }


def compare_indicators(group_1: GroupSelection, group_2: GroupSelection) -> list:
    """Warnings about comparing two groups recorded with different sensors."""
    if group_1.is_empty or group_2.is_empty:
        return ["Cannot compare calcium indicators: at least one group has no cells."]

    reporters_1 = sorted(set(group_1.cells["reporter_line"]))
    reporters_2 = sorted(set(group_2.cells["reporter_line"]))
    ind_1 = sorted({indicator_name(r) for r in reporters_1})
    ind_2 = sorted({indicator_name(r) for r in reporters_2})

    if ind_1 != ind_2:
        return [
            f"WARNING: {group_1.name} ({', '.join(ind_1)}) and {group_2.name} "
            f"({', '.join(ind_2)}) were recorded with DIFFERENT calcium "
            "indicators. GCaMP6s produces larger, slower signals than GCaMP6f "
            "for the same neural activity, so a difference in response size "
            "could come from the sensor rather than the neurons. This "
            "limitation must be discussed."
        ]
    if reporters_1 != reporters_2:
        return [
            f"Note: both groups use {', '.join(ind_1)} but via different "
            f"reporter lines ({', '.join(reporters_1)} vs "
            f"{', '.join(reporters_2)}). The amount of sensor per cell can "
            "differ between reporter lines."
        ]
    return []


# --------------------------------------------------------------------------
# Scenes and image properties
# --------------------------------------------------------------------------

def _validate_scene_ids(scene_ids, what="scene_id_list"):
    ids = list(scene_ids)
    if len(ids) == 0:
        raise Sci10Error(
            f"{what} is empty. (In the notebooks this produced NaN for every "
            "cell with no error - the usual cause is setting "
            "use_custom_scene_groups = True without filling in the two lists.)"
        )
    bad = [s for s in ids if not (isinstance(s, (int, np.integer))
                                  and 0 <= int(s) < N_SCENES)]
    if bad:
        raise Sci10Error(
            f"{what} contains invalid scene id(s) {bad[:5]}; "
            f"valid ids are 0-{N_SCENES - 1}"
        )
    if len(set(ids)) != len(ids):
        dupes = sorted({s for s in ids if ids.count(s) > 1})
        raise Sci10Error(f"{what} contains repeated scene id(s): {dupes[:5]}")
    return [int(s) for s in ids]


def resolve_property_column(image_properties: pd.DataFrame, property_name: str,
                            use_mouse_vision: bool = False) -> str:
    """Resolve a property name (+ mouse-vision flag) to a validated column.

    Raises on the two traps the notebooks only warned about: a disabled column,
    and a column with tied values (ties send images into the low or high group
    arbitrarily).
    """
    column = property_name + "_mouse" if use_mouse_vision else property_name
    if column not in image_properties.columns:
        options = [c for c in image_properties.columns if c != "scene_id"]
        raise Sci10Error(
            f"{column!r} is not a column in image_properties. Options: {options}"
        )
    if column in DISABLED_PROPERTY_COLUMNS:
        raise Sci10Error(
            f"{column!r} is identically 0 for every image, so a low/high split "
            "on it is meaningless. Use 'boundary_density' with mouse vision "
            "instead."
        )
    n_distinct = image_properties[column].nunique()
    if n_distinct < len(image_properties):
        raise Sci10Error(
            f"{column!r} has only {n_distinct} distinct values among "
            f"{len(image_properties)} images; tied images would be assigned to "
            "the low or high group arbitrarily. Choose another property."
        )
    return column


def low_high_scene_ids(table: pd.DataFrame, column: str,
                       number_of_scenes: int = 20):
    """Scene ids with the lowest and highest values of ``column``.

    Unlike the notebooks, refuses an ``n`` large enough to make the two groups
    overlap. ``table`` must have a ``scene_id`` column; ``04`` passes a
    per-experiment response table here rather than the image properties.
    """
    n_rows = len(table)
    limit = n_rows // 2
    if not isinstance(number_of_scenes, (int, np.integer)):
        raise Sci10Error("number_of_scenes must be a whole number")
    if number_of_scenes < 1:
        raise Sci10Error(f"number_of_scenes must be at least 1, got {number_of_scenes}")
    if number_of_scenes > limit:
        raise Sci10Error(
            f"number_of_scenes={number_of_scenes} would put the same scene in "
            f"both the low and the high group (only {n_rows} scenes available, "
            f"so the maximum is {limit})."
        )
    if column not in table.columns:
        raise Sci10Error(f"{column!r} is not a column of this table")

    low = list(table.sort_values(column).head(number_of_scenes)["scene_id"])
    high = list(table.sort_values(column, ascending=False)
                .head(number_of_scenes)["scene_id"])
    return [int(s) for s in low], [int(s) for s in high]


def validate_custom_scene_groups(first_ids, second_ids):
    """Check hand-picked scene groups before they reach the analysis."""
    first = _validate_scene_ids(first_ids, "custom_first_scene_ids")
    second = _validate_scene_ids(second_ids, "custom_second_scene_ids")
    overlap = sorted(set(first) & set(second))
    if overlap:
        raise Sci10Error(
            f"these scenes appear in both custom groups: {overlap}. "
            "Each image must be in only one group."
        )
    return first, second


# --------------------------------------------------------------------------
# Per-cell response summaries
# --------------------------------------------------------------------------

def mean_response_for_scenes(response_values: np.ndarray, scene_ids) -> np.ndarray:
    """Each cell's mean response across a list of scenes.

    Reduced one row at a time rather than with ``.mean(axis=1)``. Both are
    correct, but numpy's 2-D axis reduction sums in a different order from its
    1-D one, which shifts the result by ~1 ulp and makes published figures
    disagree in their last digit (0.38380982625859655 vs 0.3838098262585965).
    Reducing per row feeds ``np.mean`` exactly the input the notebooks gave it,
    so every number matches bit-for-bit - and it costs ~7 ms for the whole
    22,000 x 118 table, so there is nothing to trade away.
    """
    ids = _validate_scene_ids(scene_ids)
    block = response_values[:, ids]
    return np.array([np.mean(row) for row in block])


def best_response_for_scenes(response_values: np.ndarray, scene_ids) -> np.ndarray:
    """Each cell's response to its most effective scene in the list.

    Note: ``max`` is not linear, so unlike the mean this **cannot** be derived
    from a precomputed experiment x scene matrix (see
    ``precompute_experiment_matrix``).
    """
    ids = _validate_scene_ids(scene_ids)
    return response_values[:, ids].max(axis=1)   # max is exact; no summation


def cell_values(response_values: np.ndarray, scene_ids,
                response_measure: str = "mean") -> np.ndarray:
    if response_measure == "mean":
        return mean_response_for_scenes(response_values, scene_ids)
    if response_measure == "best":
        return best_response_for_scenes(response_values, scene_ids)
    raise Sci10Error(
        f"response_measure must be 'mean' or 'best', got {response_measure!r}"
    )


# --------------------------------------------------------------------------
# Experiment-level summaries (one row per experiment)
# --------------------------------------------------------------------------

def low_high_experiment_summary(group: GroupSelection, low_scene_ids,
                                high_scene_ids) -> pd.DataFrame:
    """Notebooks 01 and 02: per-experiment low mean, high mean, difference.

    Cells are summarised first, then averaged within each experiment, matching
    the notebooks exactly. The difference is always high minus low.
    """
    group.require_cells()
    low_ids = _validate_scene_ids(low_scene_ids, "low_scene_ids")
    high_ids = _validate_scene_ids(high_scene_ids, "high_scene_ids")
    overlap = sorted(set(low_ids) & set(high_ids))
    if overlap:
        raise Sci10Error(
            f"the low and high scene groups share {len(overlap)} scene(s) "
            f"{overlap[:5]}; the difference would partly compare scenes "
            "against themselves"
        )

    low_per_cell = mean_response_for_scenes(group.response_values, low_ids)
    high_per_cell = mean_response_for_scenes(group.response_values, high_ids)
    diff_per_cell = high_per_cell - low_per_cell

    unique_exps = group.unique_experiment_ids
    _, low_means = experiment_means(group.experiment_ids, low_per_cell, unique_exps)
    _, high_means = experiment_means(group.experiment_ids, high_per_cell, unique_exps)
    _, diff_means = experiment_means(group.experiment_ids, diff_per_cell, unique_exps)
    counts = group.counts_for(unique_exps)

    return pd.DataFrame({
        "ophys_experiment_id": unique_exps,
        "number_of_cells": counts,
        "low_group_mean": low_means,
        "high_group_mean": high_means,
        "difference_mean": diff_means,
    })


def overall_experiment_summary(group: GroupSelection, scene_ids=None,
                               response_measure: str = "mean"):
    """Notebook 03: one value per experiment, plus the per-cell values.

    Returns ``(summary_table, per_cell_values)``; the cell-level array is what
    the notebook's histogram is built from and is not used by the test.
    """
    group.require_cells()
    if group.is_matrix_backed and response_measure == "best":
        raise Sci10Error(
            "response_measure='best' takes a maximum over scenes per cell, "
            "which is not linear and therefore cannot be recovered from the "
            "precomputed experiment x scene matrix (values come out wrong by "
            "roughly a factor of 4). Serve this request from the cell-level "
            "response table."
        )
    ids = list(range(N_SCENES)) if scene_ids is None else _validate_scene_ids(scene_ids)
    per_cell = cell_values(group.response_values, ids, response_measure)

    unique_exps = group.unique_experiment_ids
    _, values = experiment_means(group.experiment_ids, per_cell, unique_exps)
    counts = group.counts_for(unique_exps)

    summary = pd.DataFrame({
        "ophys_experiment_id": unique_exps,
        "number_of_cells": counts,
        "experiment_response": values,
    })
    return summary, per_cell


def scene_table_for_experiment(group: GroupSelection, experiment_id,
                               scene_ids=None) -> pd.DataFrame:
    """Notebook 04: this experiment's mean response to each scene."""
    ids = list(range(N_SCENES)) if scene_ids is None else _validate_scene_ids(scene_ids)
    mask = np.asarray(group.experiment_ids) == experiment_id
    if not mask.any():
        raise Sci10Error(f"experiment {experiment_id} is not in {group.name}")
    values = group.response_values[mask][:, ids]
    return pd.DataFrame({"scene_id": ids, "mean_response": values.mean(axis=0)})


def group_scene_table(group: GroupSelection, scene_ids=None) -> pd.DataFrame:
    """Notebook 04: scene responses averaged over experiments (not over cells).

    Each experiment contributes equally, matching the notebook.
    """
    group.require_cells()
    ids = list(range(N_SCENES)) if scene_ids is None else _validate_scene_ids(scene_ids)
    per_experiment = [
        scene_table_for_experiment(group, e, ids)["mean_response"].to_numpy()
        for e in group.unique_experiment_ids
    ]
    stacked = np.vstack(per_experiment)
    return pd.DataFrame({"scene_id": ids, "mean_response": stacked.mean(axis=0)})


def top_bottom_property_summary(group: GroupSelection,
                                image_properties: pd.DataFrame,
                                property_column: str,
                                number_of_scenes: int = 20) -> pd.DataFrame:
    """Notebook 04: per experiment, the property of its top vs bottom scenes."""
    group.require_cells()
    if property_column not in image_properties.columns:
        raise Sci10Error(f"{property_column!r} is not a column in image_properties")

    scene_ids = [int(s) for s in image_properties["scene_id"]]
    property_values = list(image_properties[property_column])
    unique_exps = group.unique_experiment_ids

    rows = []
    for one in unique_exps:
        table = scene_table_for_experiment(group, one, scene_ids)
        bottom_ids, top_ids = low_high_scene_ids(table, "mean_response",
                                                 number_of_scenes)
        bottom = lookup(scene_ids, property_values, bottom_ids)
        top = lookup(scene_ids, property_values, top_ids)
        rows.append({
            "ophys_experiment_id": one,
            "number_of_cells": group.counts_for([one])[0],
            "bottom_scenes_property": float(np.mean(bottom)),
            "top_scenes_property": float(np.mean(top)),
            "difference": float(np.mean(top)) - float(np.mean(bottom)),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# Permutation tests
#
# RNG-compatible with the notebooks: same call sequence, same statistic.
# Seeded immediately before the loop, so results do not depend on what ran
# earlier in the process (the notebooks seeded once per cell, which made them
# order-dependent).
# --------------------------------------------------------------------------

def _check_alternative(alternative):
    if alternative not in ALTERNATIVES:
        raise Sci10Error(
            f"alternative must be one of {ALTERNATIVES}, got {alternative!r}"
        )


def _is_extreme(permuted, observed, alternative):
    if alternative == "greater":
        return permuted >= observed
    if alternative == "less":
        return permuted <= observed
    return abs(permuted) >= abs(observed)


def paired_permutation_test(differences, num_permutations=DEFAULT_PERMUTATIONS,
                            alternative="two-sided", seed=DEFAULT_SEED,
                            rng: random.Random | None = None) -> dict:
    """Paired permutation test by random sign flips (notebooks 01, 02, 04).

    One difference per experiment. Zero differences are dropped, exactly as in
    the notebooks - and, unlike the notebooks, the value **reported** as
    ``observed`` is the statistic actually tested (the notebooks printed
    ``np.mean`` over all differences while testing ``statistics.mean`` over the
    non-zero ones; with float data these coincide, but they need not).
    """
    _check_alternative(alternative)
    values = [float(d) for d in differences]
    if len(values) == 0:
        raise Sci10Error("no experiments to test")
    if num_permutations < 1:
        raise Sci10Error("num_permutations must be at least 1")

    non_zero = [d for d in values if d != 0]
    if len(non_zero) == 0:
        raise Sci10Error(
            "every difference is exactly zero, so there is nothing to test "
            "(this happens when the low and high scene groups are identical)"
        )

    observed = statistics.mean(non_zero)
    # ``rng`` lets a caller continue one seeded stream across several tests, which
    # is what notebook 02 does for its two "each group vs zero" tests.
    rng = rng if rng is not None else random.Random(seed)

    extreme = 0
    null = []
    for _ in range(num_permutations):
        flipped = [d if rng.choice([True, False]) else -d for d in non_zero]
        m = statistics.mean(flipped)
        null.append(m)
        if _is_extreme(m, observed, alternative):
            extreme += 1

    warnings = []
    if len(values) < SMALL_GROUP_EXPERIMENTS:
        warnings.append(
            f"only {len(values)} experiment(s) in this test; the p-value is "
            "very coarse and the result is weak evidence either way"
        )
    if len(non_zero) < len(values):
        warnings.append(
            f"{len(values) - len(non_zero)} experiment(s) had a difference of "
            "exactly zero and were dropped from the test"
        )

    p_value = (extreme + 1) / (num_permutations + 1)
    return {
        "test": "paired_permutation",
        "n_experiments": len(values),
        "n_tested": len(non_zero),
        "observed": observed,
        "observed_all_differences": float(np.mean(values)),
        "alternative": alternative,
        "num_permutations": num_permutations,
        "seed": seed,
        "p_value": p_value,
        "p_value_is_floor": extreme == 0,
        "null_distribution": null,
        "warnings": warnings,
    }


def independent_permutation_test(group_1_values, group_2_values,
                                 num_permutations=DEFAULT_PERMUTATIONS,
                                 alternative="two-sided",
                                 seed=DEFAULT_SEED) -> dict:
    """Two-independent-group permutation test (notebooks 02, 03).

    The statistic is ``mean(group 2) - mean(group 1)``, matching the notebooks'
    sign convention.
    """
    _check_alternative(alternative)
    g1 = [float(v) for v in group_1_values]
    g2 = [float(v) for v in group_2_values]
    if len(g1) == 0 or len(g2) == 0:
        raise Sci10Error("both groups need at least one experiment to compare")
    if num_permutations < 1:
        raise Sci10Error("num_permutations must be at least 1")

    observed = statistics.mean(g2) - statistics.mean(g1)
    rng = random.Random(seed)
    n1 = len(g1)
    pooled = g1 + g2

    extreme = 0
    null = []
    for _ in range(num_permutations):
        shuffled = rng.sample(pooled, len(pooled))
        d = statistics.mean(shuffled[n1:]) - statistics.mean(shuffled[:n1])
        null.append(d)
        if _is_extreme(d, observed, alternative):
            extreme += 1

    warnings = []
    for label, g in (("group 1", g1), ("group 2", g2)):
        if len(g) < SMALL_GROUP_EXPERIMENTS:
            warnings.append(
                f"{label} has only {len(g)} experiment(s); this gives a weak test"
            )

    p_value = (extreme + 1) / (num_permutations + 1)
    return {
        "test": "independent_permutation",
        "n_group_1": len(g1),
        "n_group_2": len(g2),
        "observed": observed,
        "alternative": alternative,
        "num_permutations": num_permutations,
        "seed": seed,
        "p_value": p_value,
        "p_value_is_floor": extreme == 0,
        "null_distribution": null,
        "warnings": warnings,
    }


# --------------------------------------------------------------------------
# Precompute
# --------------------------------------------------------------------------

def precompute_experiment_matrix(dataset: Dataset) -> pd.DataFrame:
    """Experiment x scene mean response matrix (211 x 118).

    Because cells are averaged within an experiment with equal weight, every
    statistic in notebooks 01, 02, 04 and 03-with-"mean" is a linear function of
    the per-cell responses and can be derived from this matrix alone, to a
    maximum absolute difference of ~2e-16. At 234 KB against 52 MB for the
    cell-level table it is a 220x reduction.

    It does **not** serve notebook 03 with ``response_measure="best"`` (``max``
    is not linear; values come out wrong by roughly a factor of 4) or 03's
    cell-level histogram.

    Row order is **first appearance in the response CSV**, not sorted by id.
    This is load-bearing: the permutation tests draw one random value per list
    element, so re-ordering the experiments consumes the RNG differently and
    changes the p-value. ``sort=False`` keeps matrix-backed results identical
    to cell-level ones.
    """
    exps = [dataset._key_to_experiment[k] for k in dataset.response_keys]
    frame = pd.DataFrame(dataset.response_values, columns=SCENE_COLUMNS)
    frame.insert(0, "ophys_experiment_id", exps)
    return frame.groupby("ophys_experiment_id", sort=False)[SCENE_COLUMNS].mean()


def precompute_experiment_metadata(dataset: Dataset) -> pd.DataFrame:
    """One row per experiment: where it came from and how many cells it has.

    Safe because every metadata field is constant within an experiment (an
    experiment is one imaging session of one field of view: one mouse, one
    area, one depth). ``build_assets.py`` asserts this rather than assuming it.
    Rows are in the same first-appearance order as the matrix.
    """
    order = unique_in_order([dataset._key_to_experiment[k]
                             for k in dataset.response_keys])
    cols = ["ophys_experiment_id", "targeted_structure", "cre_line",
            "cell_class", "imaging_depth", "reporter_line",
            "experiment_container_id"]
    present = [c for c in cols if c in dataset.cells.columns]
    meta = (dataset.cells[present]
            .drop_duplicates("ophys_experiment_id")
            .set_index("ophys_experiment_id"))
    counts = dataset.cells.groupby("ophys_experiment_id").size()
    out = meta.loc[order].copy()
    out.insert(len(out.columns), "number_of_cells",
               [int(counts.loc[e]) for e in order])
    out.insert(len(out.columns), "indicator",
               [indicator_name(r) for r in out["reporter_line"]])
    return out.reset_index()


def select_experiment_group(matrix: pd.DataFrame,
                            experiment_metadata: pd.DataFrame,
                            area: str, cre_line: str,
                            min_depth: float = 0, max_depth: float = 1000,
                            name: str | None = None) -> GroupSelection:
    """Select a group from the precomputed matrix instead of the cell table.

    Returns the same ``GroupSelection`` type as ``select_group``, so every
    summary function works unchanged - each matrix row is one experiment, and
    averaging a single value within an experiment returns that value. Real cell
    counts are carried alongside so reported ``number_of_cells`` stays correct.

    Filtering on area, cell line and depth is exact at this level because all
    three are constant within an experiment.
    """
    valid_areas = set(experiment_metadata["targeted_structure"].unique())
    valid_lines = set(experiment_metadata["cre_line"].unique())
    if area not in valid_areas:
        raise Sci10Error(
            f"unknown brain area {area!r}; valid names: {sorted(valid_areas)}")
    if cre_line not in valid_lines:
        raise Sci10Error(
            f"unknown cell line {cre_line!r}; valid names: {sorted(valid_lines)}")
    if min_depth > max_depth:
        raise Sci10Error(
            f"min_depth ({min_depth}) is greater than max_depth ({max_depth})")

    keep = ((experiment_metadata["targeted_structure"] == area)
            & (experiment_metadata["cre_line"] == cre_line)
            & (experiment_metadata["imaging_depth"] >= min_depth)
            & (experiment_metadata["imaging_depth"] <= max_depth))
    rows = experiment_metadata[keep]
    experiment_ids = list(rows["ophys_experiment_id"])

    missing = [e for e in experiment_ids if e not in matrix.index]
    if missing:
        raise Sci10Error(
            f"{len(missing)} experiment(s) in the metadata are absent from the "
            f"matrix, first few: {missing[:3]}")

    values = (matrix.loc[experiment_ids, SCENE_COLUMNS].to_numpy(dtype=float)
              if experiment_ids else np.empty((0, N_SCENES)))

    return GroupSelection(
        cells=rows,
        response_values=values,
        response_keys=np.asarray(experiment_ids),
        experiment_ids=experiment_ids,
        area=area,
        cre_line=cre_line,
        min_depth=min_depth,
        max_depth=max_depth,
        name=name or f"{area} {cre_line}",
        cell_counts=dict(zip(rows["ophys_experiment_id"], rows["number_of_cells"])),
        is_matrix_backed=True,
    )


#: Conditions the notebooks allowed through silently and this module rejects.
GUARDS = (
    "number_of_scenes outside 1..59 (overlapping low/high scene groups)",
    "edge_density_mouse, which is identically 0 for all 118 images",
    "an image property with tied values",
    "an empty scene list (the unfilled custom_scene_groups trap)",
    "scene ids outside 0..117, or repeated within one group",
    "scene ids appearing in both the low and the high group",
    "a misspelled brain area or cell line",
    "min_depth greater than max_depth",
    "an empty group reaching a summary or a test",
    "response_measure other than 'mean' or 'best'",
    "alternative other than 'greater', 'less', 'two-sided'",
    "a broken or duplicated cell_key join at load time",
    "response_measure='best' on a matrix-backed group (max is not linear)",
)
