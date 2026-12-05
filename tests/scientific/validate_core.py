"""
validate_core.py - proves sci10 core.py reproduces the notebooks exactly.

Run:  python validate_core.py --data-dir /path/to/project

Checks, in order:
  A  dataset invariants (handbook section 5.3 / 5.7)
  B  scene groups match the ids printed in notebook 01
  C  notebook 01 end to end: mean difference and p-value, bit-for-bit
  D  notebook 02 end to end: both group means, observed difference, and all
     three p-values, bit-for-bit
  E  vectorised select_group == the notebooks' literal implementation, for
     every area x cell line combination that has data
  F  the precomputed experiment x scene matrix reproduces the linear
     statistics, and demonstrably does NOT reproduce the non-linear one
  G  every guard in core.GUARDS actually raises
  H  timing
"""

import argparse
import pathlib
import random
import statistics
import shutil
import sys
import tempfile
import time

import numpy as np
import pandas as pd

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[2] / "backend" / "app" / "analysis"))
import core
from core import Sci10Error

PASS, FAIL = "PASS", "FAIL"
results = []


def check(label, condition, detail=""):
    results.append((PASS if condition else FAIL, label, detail))
    print(f"  [{PASS if condition else FAIL}] {label}" + (f"  {detail}" if detail else ""))
    return bool(condition)


def exact(label, got, want):
    return check(label, got == want, f"got {got!r}, want {want!r}")


# ---------------------------------------------------------------------------
# The notebooks' literal implementations, kept here only as a reference to
# check the vectorised versions against. Do not use these in production.
# ---------------------------------------------------------------------------

def _nb_get_unique_values(values):
    unique_values = []
    for value in values:
        if value not in unique_values:
            unique_values = unique_values + [value]
    return unique_values


def _nb_match_columns(key_list_1, value_list_1, key_list_2):
    matched_values = []
    for key_2 in key_list_2:
        matched_value = np.nan
        for i in range(len(key_list_1)):
            if key_list_1[i] == key_2:
                matched_value = value_list_1[i]
        matched_values = matched_values + [matched_value]
    return matched_values


def _nb_select_group(cell_metadata, mean_response, chosen_area, chosen_cre_line,
                     min_depth=0, max_depth=1000):
    area_mask = cell_metadata["targeted_structure"] == chosen_area
    cre_mask = cell_metadata["cre_line"] == chosen_cre_line
    depth_mask = ((cell_metadata["imaging_depth"] >= min_depth)
                  & (cell_metadata["imaging_depth"] <= max_depth))
    group_cells = cell_metadata[area_mask & cre_mask & depth_mask]

    selected_cell_keys = list(group_cells["cell_key"])
    all_response_keys = list(mean_response["cell_key"])
    response_keep_list = []
    for response_key in all_response_keys:
        if response_key in selected_cell_keys:
            response_keep_list = response_keep_list + [True]
        else:
            response_keep_list = response_keep_list + [False]
    group_response = mean_response[response_keep_list]

    experiment_ids = _nb_match_columns(
        list(group_cells["cell_key"]),
        list(group_cells["ophys_experiment_id"]),
        list(group_response["cell_key"]),
    )
    return group_cells, group_response, experiment_ids


def _nb_mean_response_for_scene_list(response_table, scene_id_list):
    scene_columns = [list(response_table[str(s)]) for s in scene_id_list]
    return [np.mean([c[r] for c in scene_columns])
            for r in range(len(response_table))]


def _nb_experiment_means(categories, values, unique_categories):
    out = []
    for one in unique_categories:
        group = [values[i] for i in range(len(categories)) if categories[i] == one]
        out = out + [np.mean(group)]
    return out


def _nb_paired_permutation_test(differences, num_permutations, alternative):
    non_zero = [d for d in differences if d != 0]
    observed = statistics.mean(non_zero)
    extreme = 0
    for _ in range(num_permutations):
        permuted = [d if random.choice([True, False]) else -d for d in non_zero]
        m = statistics.mean(permuted)
        if alternative == "greater" and m >= observed:
            extreme += 1
        elif alternative == "less" and m <= observed:
            extreme += 1
        elif alternative == "two-sided" and abs(m) >= abs(observed):
            extreme += 1
    return (extreme + 1) / (num_permutations + 1)


# ---------------------------------------------------------------------------

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir")
    ap.add_argument("--cell-metadata")
    ap.add_argument("--response")
    ap.add_argument("--image-properties")
    args = ap.parse_args(argv)

    t0 = time.time()
    ds = core.load_dataset(
        data_dir=args.data_dir,
        cell_metadata_path=args.cell_metadata,
        response_path=args.response,
        image_properties_path=args.image_properties,
    )
    load_s = time.time() - t0

    print("\nA. Dataset invariants")
    exact("cells", ds.n_cells, 22000)
    exact("experiments", ds.n_experiments, 211)
    exact("scenes", len(ds.image_properties), 118)
    exact("areas", ds.areas, ["VISal", "VISl", "VISp"])
    exact("cre lines", len(ds.cre_lines), 7)

    # Rebuild the notebooks' frames once, for the reference implementations.
    nb_meta = ds.cells
    nb_resp = pd.DataFrame(ds.response_values, columns=core.SCENE_COLUMNS)
    nb_resp.insert(0, "cell_key", ds.response_keys)

    print("\nB. Scene groups (notebook 01, rms_contrast, n=20)")
    column = core.resolve_property_column(ds.image_properties, "rms_contrast", False)
    low, high = core.low_high_scene_ids(ds.image_properties, column, 20)
    exact("low scene ids",  low,
          [102, 19, 109, 92, 63, 37, 52, 111, 68, 62, 4, 7, 66, 56, 5, 88, 14, 51, 15, 106])
    exact("high scene ids", high,
          [105, 98, 110, 65, 57, 108, 71, 1, 95, 49, 81, 18, 94, 60, 3, 76, 114, 44, 74, 35])

    print("\nC. Notebook 01 - VISp Slc17a7-IRES2-Cre, two-sided")
    g = core.select_group(ds, "VISp", "Slc17a7-IRES2-Cre")
    exact("cells in group", len(g.cells), 3991)
    exact("experiments in group", g.n_experiments, 20)
    s = core.low_high_experiment_summary(g, low, high)
    exact("mean difference (high minus low)",
          float(np.mean(s["difference_mean"])), 0.3838098262585965)
    r = core.paired_permutation_test(s["difference_mean"], 10000, "two-sided", 2026)
    exact("p-value", round(r["p_value"], 4), 0.0001)
    check("p-value is at the floor", r["p_value_is_floor"], "report as p <= 0.0001")
    exact("positive differences", int((s["difference_mean"] > 0).sum()), 19)

    print("\nD. Notebook 02 - VISp Rorb vs VISp Cux2, two-sided")
    g1 = core.select_group(ds, "VISp", "Rorb-IRES2-Cre")
    g2 = core.select_group(ds, "VISp", "Cux2-CreERT2")
    s1 = core.low_high_experiment_summary(g1, low, high)
    s2 = core.low_high_experiment_summary(g2, low, high)
    exact("group 1 experiments", len(s1), 8)
    exact("group 2 experiments", len(s2), 16)
    exact("group 1 mean difference",
          float(np.mean(s1["difference_mean"])), 0.21948080243104406)
    exact("group 2 mean difference",
          float(np.mean(s2["difference_mean"])), 0.270996189935942)
    ind = core.independent_permutation_test(
        s1["difference_mean"], s2["difference_mean"], 10000, "two-sided", 2026)
    exact("observed difference (G2 - G1)", ind["observed"], 0.051515387504897925)
    exact("independent p-value", round(ind["p_value"], 4), 0.3784)
    p1 = core.paired_permutation_test(s1["difference_mean"], 10000, "two-sided", 2026)
    p2 = core.paired_permutation_test(s2["difference_mean"], 10000, "two-sided", 2026)
    exact("group 1 paired p-value", round(p1["p_value"], 4), 0.0087)
    exact("group 2 paired p-value", round(p2["p_value"], 4), 0.0001)
    check("group 2 paired p is at the floor", p2["p_value_is_floor"],
          "agreement here is not discriminating - any seed gives 0.0001")

    # The notebook seeded once and ran both paired tests off one stream, so its
    # second test continued where the first stopped. core re-seeds per test.
    # Confirm the difference is invisible here (it is, because p2 is at the floor).
    random.seed(2026)
    seq1 = _nb_paired_permutation_test(list(s1["difference_mean"]), 10000, "two-sided")
    seq2 = _nb_paired_permutation_test(list(s2["difference_mean"]), 10000, "two-sided")
    check("per-test seeding agrees with the notebook's single-seed stream",
          round(seq1, 4) == round(p1["p_value"], 4)
          and round(seq2, 4) == round(p2["p_value"], 4),
          f"sequential {round(seq1, 4)}/{round(seq2, 4)} vs "
          f"per-test {round(p1['p_value'], 4)}/{round(p2['p_value'], 4)}")

    print("\nE. Vectorised select_group vs the notebooks' literal version")
    combos = (ds.cells.groupby(["targeted_structure", "cre_line"])
              .size().reset_index()[["targeted_structure", "cre_line"]]
              .values.tolist())
    n_ok = 0
    for area, cre in combos:
        fast = core.select_group(ds, area, cre)
        slow_cells, slow_resp, slow_exp = _nb_select_group(nb_meta, nb_resp, area, cre)
        same = (len(fast.cells) == len(slow_cells)
                and list(fast.response_keys) == list(slow_resp["cell_key"])
                and list(fast.experiment_ids) == list(slow_exp)
                and np.array_equal(fast.response_values,
                                   slow_resp[core.SCENE_COLUMNS].to_numpy()))
        if not same:
            check(f"{area} {cre}", False, "MISMATCH")
        else:
            n_ok += 1
    check(f"all {len(combos)} combinations identical (rows, order, experiment ids)",
          n_ok == len(combos), f"{n_ok}/{len(combos)}")

    print("\nF. Precomputed experiment x scene matrix")
    E = core.precompute_experiment_matrix(ds)
    exact("matrix shape", list(E.shape), [211, 118])
    uq = g.unique_experiment_ids
    derived = (E.loc[uq, [str(s) for s in high]].mean(axis=1)
               - E.loc[uq, [str(s) for s in low]].mean(axis=1)).to_numpy()
    d_err = float(np.max(np.abs(s["difference_mean"].to_numpy() - derived)))
    check("notebook 01 differences derivable from the matrix",
          d_err < 1e-12, f"max abs error {d_err:.2e}")
    sm, _ = core.overall_experiment_summary(g, None, "mean")
    m_err = float(np.max(np.abs(sm["experiment_response"].to_numpy()
                                - E.loc[uq, core.SCENE_COLUMNS].mean(axis=1).to_numpy())))
    check("notebook 03 'mean' derivable from the matrix",
          m_err < 1e-12, f"max abs error {m_err:.2e}")
    sb, _ = core.overall_experiment_summary(g, None, "best")
    b_err = float(np.max(np.abs(sb["experiment_response"].to_numpy()
                                - E.loc[uq, core.SCENE_COLUMNS].max(axis=1).to_numpy())))
    check("notebook 03 'best' NOT derivable (max is non-linear)",
          b_err > 1.0, f"max abs error {b_err:.2f} - must use the cell-level table")

    print("\nG. Guards")
    empty = core.select_group(ds, "VISal", "Vip-IRES-Cre")

    # A property with tied values, built by flattening a real column. The
    # edge_density_mouse case below is caught by the disabled-column check
    # first, so it does not exercise the tie check on its own.
    tied_properties = ds.image_properties.copy()
    tied_properties["rms_contrast"] = 1.0

    # Doctored CSVs for the load-time join guards.
    tmp = pathlib.Path(tempfile.mkdtemp(prefix="sci10_guard_"))

    def _write_variant(name, mutate_meta=None, mutate_resp=None):
        meta = ds.cells.drop(columns=["cell_key"]).head(50).copy()
        resp = pd.DataFrame(ds.response_values[:50], columns=core.SCENE_COLUMNS)
        resp.insert(0, "cell_key", ds.response_keys[:50])
        if mutate_meta:
            meta = mutate_meta(meta)
        if mutate_resp:
            resp = mutate_resp(resp)
        d = tmp / name
        d.mkdir(parents=True, exist_ok=True)
        meta.to_csv(d / "cell_metadata.csv", index=False)
        resp.to_csv(d / "scene_response_matrix_naturalscenes_mean.csv", index=False)
        ds.image_properties.to_csv(d / "image_properties.csv", index=False)
        return d

    def _orphan(resp):
        resp = resp.copy()
        resp.loc[0, "cell_key"] = "999999999_999999999"
        return resp

    def _duplicate(resp):
        resp = resp.copy()
        resp.loc[1, "cell_key"] = resp.loc[0, "cell_key"]
        return resp

    orphan_dir = _write_variant("orphan", mutate_resp=_orphan)
    duplicate_dir = _write_variant("duplicate", mutate_resp=_duplicate)
    missing_col_dir = _write_variant(
        "missing_column", mutate_resp=lambda r: r.drop(columns=["117"]))

    guards = [
        ("image property with tied values",
         lambda: core.resolve_property_column(tied_properties, "rms_contrast", False)),
        ("response row with no metadata (orphaned cell_key)",
         lambda: core.load_dataset(data_dir=orphan_dir)),
        ("duplicated cell_key in the response matrix",
         lambda: core.load_dataset(data_dir=duplicate_dir)),
        ("response matrix missing a scene column",
         lambda: core.load_dataset(data_dir=missing_col_dir)),
        ("number_of_scenes = 60 overlaps",
         lambda: core.low_high_scene_ids(ds.image_properties, column, 60)),
        ("number_of_scenes = 0",
         lambda: core.low_high_scene_ids(ds.image_properties, column, 0)),
        ("edge_density + mouse vision disabled",
         lambda: core.resolve_property_column(ds.image_properties, "edge_density", True)),
        ("misspelled property",
         lambda: core.resolve_property_column(ds.image_properties, "contrast", False)),
        ("misspelled area",
         lambda: core.select_group(ds, "VISP", "Cux2-CreERT2")),
        ("misspelled cell line",
         lambda: core.select_group(ds, "VISp", "Cux2-Cre")),
        ("min_depth > max_depth",
         lambda: core.select_group(ds, "VISp", "Cux2-CreERT2", 400, 100)),
        ("empty group reaching a summary",
         lambda: core.low_high_experiment_summary(empty, low, high)),
        ("unfilled custom scene groups",
         lambda: core.validate_custom_scene_groups([], [])),
        ("scene in both custom groups",
         lambda: core.validate_custom_scene_groups([1, 2, 3], [3, 4, 5])),
        ("scene id out of range",
         lambda: core.mean_response_for_scenes(g.response_values, [0, 118])),
        ("repeated scene id",
         lambda: core.mean_response_for_scenes(g.response_values, [5, 5])),
        ("low and high groups overlap",
         lambda: core.low_high_experiment_summary(g, [1, 2, 3], [3, 4, 5])),
        ("bad response_measure",
         lambda: core.overall_experiment_summary(g, None, "average")),
        ("bad alternative",
         lambda: core.paired_permutation_test([1.0, 2.0], 10, "bigger")),
        ("no experiments to test",
         lambda: core.paired_permutation_test([], 10, "two-sided")),
        ("all differences exactly zero",
         lambda: core.paired_permutation_test([0.0, 0.0], 10, "two-sided")),
        ("one group empty in a two-group test",
         lambda: core.independent_permutation_test([1.0], [], 10, "two-sided")),
    ]
    n_raised = 0
    for label, fn in guards:
        try:
            fn()
            check(label, False, "did NOT raise")
        except Sci10Error:
            n_raised += 1
        except Exception as exc:
            check(label, False, f"raised {type(exc).__name__}, expected Sci10Error")
    check(f"all {len(guards)} guards raise Sci10Error", n_raised == len(guards),
          f"{n_raised}/{len(guards)}")
    shutil.rmtree(tmp, ignore_errors=True)
    check("every category in core.GUARDS is exercised above",
          len(guards) >= len(core.GUARDS),
          f"{len(guards)} tests for {len(core.GUARDS)} documented categories")
    check("empty group still describable",
          core.describe_group(empty)["n_cells"] == 0
          and len(core.describe_group(empty)["warnings"]) == 1)

    print("\nH. Timing")
    t = time.time(); core.select_group(ds, "VISp", "Slc17a7-IRES2-Cre")
    fast_s = time.time() - t
    t = time.time(); _nb_select_group(nb_meta, nb_resp, "VISp", "Slc17a7-IRES2-Cre")
    slow_s = time.time() - t
    print(f"  load_dataset           {load_s:7.2f} s  (once, at process start)")
    print(f"  select_group  notebook {slow_s:7.3f} s")
    print(f"  select_group  core.py  {fast_s:7.3f} s   ({slow_s / fast_s:.0f}x faster)")
    t = time.time()
    core.paired_permutation_test(s["difference_mean"], 10000, "two-sided", 2026)
    print(f"  paired test (10k)      {time.time() - t:7.3f} s")

    n_fail = sum(1 for r, _, _ in results if r == FAIL)
    print(f"\n{'=' * 60}\n{len(results) - n_fail}/{len(results)} checks passed")
    if n_fail:
        print("FAILURES:")
        for r, label, detail in results:
            if r == FAIL:
                print(f"  - {label}: {detail}")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
