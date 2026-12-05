"""Scientific validation: original notebooks vs the NeuroVision backend.

    python tests/scientific/test_notebooks_vs_backend.py [--out docs/validation_results.json]

For every case, the ORIGINAL notebook is executed (tests/scientific/
notebook_runner.py) with the case's parameters, and the same configuration is
sent through the NeuroVision API in-process. Compared:

  * per-experiment tables (ids, order, cell counts, every numeric column)
  * scene groups / rankings
  * the observed statistic and the p-value
  * the null distribution (all 10,000 values)
  * notebook 00's correlation r for the two-feature configurations
  * the 3D activity values against notebook 04's group scene table

Tolerance: 0 (bit-identical) for ids, counts, p-values and null distributions;
1e-12 absolute for floating-point summaries, reported with the observed maximum.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from notebook_runner import run_notebook  # noqa: E402

NB = ROOT / "notebooks" / "original_notebooks"
DATA = ROOT / "datasets" / "raw"
TOL = 1e-12

rows = []


def record(case, label, ok, detail=""):
    rows.append({"case": case, "check": label, "pass": bool(ok), "detail": detail})
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


def maxdiff(a, b):
    a = np.asarray(a, dtype=float); b = np.asarray(b, dtype=float)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def close(case, label, nb, be, tol=TOL):
    d = maxdiff(nb, be)
    record(case, label, d <= tol, f"max |diff| = {d:.3g}")


def exact(case, label, nb, be):
    record(case, label, list(nb) == list(be),
           "" if list(nb) == list(be) else f"notebook {list(nb)[:6]} vs backend {list(be)[:6]}")


def gid(area, cre):
    return f"{area}--{cre}"


def api_run(client, cfg):
    r = client.post("/api/experiments/run", json=cfg)
    if r.status_code != 200:
        raise AssertionError(r.text)
    j = r.json()
    act = client.get(f"/api/experiments/{j['id']}/activity").json()
    return j["result"], act


def nb01(client, case, area, cre, prop, mouse=False, n=20, alt="two-sided", dmin=0, dmax=1000,
         result=None, act=None):
    ns = run_notebook(NB / "01_One_Group_High_vs_Low_Images.ipynb", DATA, {
        "chosen_area": area, "chosen_cre_line": cre, "chosen_min_depth": dmin,
        "chosen_max_depth": dmax, "property_name": prop, "use_mouse_vision": mouse,
        "number_of_scenes": n, "alternative": alt})
    if result is None:
        feat = prop + ("_mouse" if mouse else "")
        result, act = api_run(client, {"neuronCount": 1, "selectedNeuronIds": [gid(area, cre)],
                                       "featureCount": 1, "selectedFeatures": [feat],
                                       "analysisType": "image_effect",
                                       "depthRanges": [{"min": dmin, "max": dmax}],
                                       "parameters": {"numberOfScenes": n, "alternative": alt}})
    c = next(c for c in result["components"] if c["workflow"] == "image_effect"
             and c["feature"] == prop + ("_mouse" if mouse else ""))
    t = ns["experiment_summary_table"]
    exact(case, "scene groups (low, high)", ns["low_scene_ids"] + ns["high_scene_ids"],
          c["scenes"]["low_scene_ids"] + c["scenes"]["high_scene_ids"])
    exact(case, "experiment ids and order", t["ophys_experiment_id"], [e["ophys_experiment_id"] for e in c["experiments"]])
    exact(case, "cells per experiment", t["number_of_cells"], [e["number_of_cells"] for e in c["experiments"]])
    for col in ("low_group_mean", "high_group_mean", "difference_mean"):
        close(case, col, t[col], [e[col] for e in c["experiments"]])
    close(case, "observed mean difference", [np.mean(ns["experiment_differences"])], [c["observed"]])
    exact(case, "p-value (exact)", [ns["p_value"]], [c["p_value"]])
    exact(case, "null distribution (10,000 values, exact)", ns["null_means"], c["null_distribution"])
    return result, act


def nb04(client, case, area, cre, prop, mouse=False, n=20, alt="two-sided"):
    ns = run_notebook(NB / "04_Which_Images_Drive_Cells.ipynb", DATA, {
        "chosen_area": area, "chosen_cre_line": cre, "property_name": prop,
        "use_mouse_vision": mouse, "number_of_scenes": n, "alternative": alt})
    feat = prop + ("_mouse" if mouse else "")
    result, act = api_run(client, {"neuronCount": 1, "selectedNeuronIds": [gid(area, cre)],
                                   "featureCount": 1, "selectedFeatures": [feat],
                                   "analysisType": "driving_images",
                                   "parameters": {"numberOfScenes": n, "alternative": alt}})
    c = result["components"][0]
    t = ns["experiment_summary_table"]
    exact(case, "experiment ids and order", t["ophys_experiment_id"], [e["ophys_experiment_id"] for e in c["experiments"]])
    for col in ("bottom_scenes_property", "top_scenes_property", "difference"):
        close(case, col, t[col], [e[col] for e in c["experiments"]])
    close(case, "group scene table", ns["group_scene_table"]["mean_response"],
          [r["mean_response"] for r in c["group_scene_ranking"]])
    exact(case, "group top scenes", ns["group_top_ids"], c["top_scene_ids"])
    exact(case, "group bottom scenes", ns["group_bottom_ids"], c["bottom_scene_ids"])
    close(case, "observed mean difference", [np.mean(ns["experiment_differences"])], [c["observed"]])
    exact(case, "p-value (exact)", [ns["p_value"]], [c["p_value"]])
    exact(case, "null distribution (exact)", ns["null_means"], c["null_distribution"])
    # 3D illumination receives notebook 04's per-scene group response
    close(case, "3D activity values == notebook 04 group scene table",
          ns["group_scene_table"]["mean_response"], act["groups"][0]["values"])
    norm = np.asarray(act["groups"][0]["values"]) / act["scale"]["value"]
    close(case, "3D normalised values = value / shared scale", norm, act["groups"][0]["normalized"])


def nb02(client, case, g1, g2, prop, mouse=False, n=20, alt="two-sided", result=None):
    ns = run_notebook(NB / "02_Two_Groups_Image_Effect.ipynb", DATA, {
        "group_1_area": g1[0], "group_1_cre_line": g1[1], "group_2_area": g2[0],
        "group_2_cre_line": g2[1], "property_name": prop, "use_mouse_vision": mouse,
        "number_of_scenes": n, "alternative": alt})
    feat = prop + ("_mouse" if mouse else "")
    if result is None:
        result, _ = api_run(client, {"neuronCount": 2, "selectedNeuronIds": [gid(*g1), gid(*g2)],
                                     "featureCount": 1, "selectedFeatures": [feat],
                                     "analysisType": "group_difference",
                                     "parameters": {"numberOfScenes": n, "alternative": alt}})
    c = next(c for c in result["components"] if c["workflow"] == "group_difference" and c["feature"] == feat)
    for k, nk in (("group_1", "group_1_summary"), ("group_2", "group_2_summary")):
        t = ns[nk]
        exact(case, f"{k} experiment ids", t["ophys_experiment_id"], [e["ophys_experiment_id"] for e in c[k]["experiments"]])
        close(case, f"{k} differences", t["difference_mean"], [e["difference_mean"] for e in c[k]["experiments"]])
    close(case, "observed difference (G2 - G1)", [ns["observed_difference"]], [c["observed"]])
    exact(case, "independent p-value (exact)", [ns["p_value"]], [c["p_value"]])
    exact(case, "null distribution (exact)", ns["null_differences"], c["null_distribution"])
    # notebook 02's context tests: two-sided, one stream seeded once for both groups
    for k, nk, nn in (("group_1", "p_value_group_1", "null_means_group_1"),
                      ("group_2", "p_value_group_2", "null_means_group_2")):
        exact(case, f"{k} vs zero p-value (context test, exact)", [ns[nk]], [c["paired_tests"][k]["p_value"]])
        exact(case, f"{k} vs zero null distribution (exact)", ns[nn], c["paired_tests"][k]["null_distribution"])
    return result


def nb03(client, case, g1, g2, measure="mean", alt="two-sided"):
    ns = run_notebook(NB / "03_Two_Groups_Overall_Response.ipynb", DATA, {
        "group_1_area": g1[0], "group_1_cre_line": g1[1], "group_2_area": g2[0],
        "group_2_cre_line": g2[1], "response_measure": measure, "alternative": alt})
    result, _ = api_run(client, {"neuronCount": 2, "selectedNeuronIds": [gid(*g1), gid(*g2)],
                                 "featureCount": 1, "selectedFeatures": ["rms_contrast"],
                                 "analysisType": "overall_response",
                                 "parameters": {"responseMeasure": measure, "alternative": alt}})
    c = result["components"][0]
    close(case, "group 1 experiment values", ns["group_1_values"], [e["experiment_response"] for e in c["group_1"]["experiments"]])
    close(case, "group 2 experiment values", ns["group_2_values"], [e["experiment_response"] for e in c["group_2"]["experiments"]])
    close(case, "cell-level values (histogram)", list(ns["group_1_cell_values"]) + list(ns["group_2_cell_values"]),
          c["cell_values"]["group_1"] + c["cell_values"]["group_2"])
    close(case, "observed difference", [ns["observed_difference"]], [c["observed"]])
    exact(case, "p-value (exact)", [ns["p_value"]], [c["p_value"]])
    exact(case, "null distribution (exact)", ns["null_differences"], c["null_distribution"])


def nb00(case, fa, fb, result):
    ns = run_notebook(NB / "00_Image_Properties_Explorer.ipynb", DATA,
                      {"property_x": fa, "property_y": fb},
                      stop_after="np.corrcoef(x_values, y_values)",
                      skip_patterns=("title = \"All 118 natural scenes\"",))
    c = next(c for c in result["components"] if c["workflow"] == "feature_relationship")
    close(case, "notebook 00 Pearson r", [ns["r"]], [c["pearson_r"]])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    from fastapi.testclient import TestClient
    from backend.app.main import app, svc
    client = TestClient(app)
    if svc.mode != "exact":
        print("WARNING: backend is in lightweight mode; notebook 03 'best' cases will fail")
    t0 = time.time()

    print("\nA1  notebook 01 - published case (VISp Slc17a7, rms_contrast, n=20)")
    nb01(client, "A1", "VISp", "Slc17a7-IRES2-Cre", "rms_contrast")
    print("\nA2  notebook 01 - VISal Cux2, 0-200 um, high SF (mouse vision), n=15, greater")
    nb01(client, "A2", "VISal", "Cux2-CreERT2", "high_spatial_freq_fraction", True, 15, "greater", 0, 200)
    print("\nA3  notebook 04 - notebook default (VISal Cux2, high SF fraction)")
    nb04(client, "A3", "VISal", "Cux2-CreERT2", "high_spatial_freq_fraction")
    print("\nA4  notebook 04 - VISp Vip, boundary_density (mouse vision), n=10, less")
    nb04(client, "A4", "VISp", "Vip-IRES-Cre", "boundary_density", True, 10, "less")

    print("\nB1  configuration B - VISp Slc17a7, rms_contrast + high SF fraction")
    res, act = api_run(client, {"neuronCount": 1, "selectedNeuronIds": [gid("VISp", "Slc17a7-IRES2-Cre")],
                                "featureCount": 2, "selectedFeatures": ["rms_contrast", "high_spatial_freq_fraction"]})
    nb00("B1", "rms_contrast", "high_spatial_freq_fraction", res)
    nb01(client, "B1/rms_contrast", "VISp", "Slc17a7-IRES2-Cre", "rms_contrast", result=res, act=act)
    nb01(client, "B1/high_sf", "VISp", "Slc17a7-IRES2-Cre", "high_spatial_freq_fraction", result=res, act=act)

    print("\nC1  notebook 02 - published case (VISp Rorb vs VISp Cux2, rms_contrast)")
    nb02(client, "C1", ("VISp", "Rorb-IRES2-Cre"), ("VISp", "Cux2-CreERT2"), "rms_contrast")
    print("\nC2  notebook 02 - VISp Pvalb vs VISl Emx1, mean_luminance, n=30, greater")
    nb02(client, "C2", ("VISp", "Pvalb-IRES-Cre"), ("VISl", "Emx1-IRES-Cre"), "mean_luminance", False, 30, "greater")
    print("\nC3  notebook 03 - notebook default (VISp Sst vs VISp Vip, mean)")
    nb03(client, "C3", ("VISp", "Sst-IRES-Cre"), ("VISp", "Vip-IRES-Cre"))
    print("\nC4  notebook 03 - VISp Sst vs VISp Vip, 'best' (cell-level path), less")
    nb03(client, "C4", ("VISp", "Sst-IRES-Cre"), ("VISp", "Vip-IRES-Cre"), "best", "less")

    print("\nD1  configuration D - VISp Rorb vs VISp Cux2, rms_contrast + homogeneity (mouse)")
    res, _ = api_run(client, {"neuronCount": 2, "selectedNeuronIds": [gid("VISp", "Rorb-IRES2-Cre"), gid("VISp", "Cux2-CreERT2")],
                              "featureCount": 2, "selectedFeatures": ["rms_contrast", "homogeneity_mouse"]})
    nb00("D1", "rms_contrast", "homogeneity_mouse", res)
    nb02(client, "D1/rms_contrast", ("VISp", "Rorb-IRES2-Cre"), ("VISp", "Cux2-CreERT2"), "rms_contrast", result=res)
    nb02(client, "D1/homogeneity_mouse", ("VISp", "Rorb-IRES2-Cre"), ("VISp", "Cux2-CreERT2"), "homogeneity", True, result=res)

    n_fail = sum(1 for r in rows if not r["pass"])
    n = sum(1 for r in rows if not r.get("informational"))
    print(f"\n{'=' * 64}\n{n - n_fail}/{n} notebook-vs-backend checks passed  ({time.time() - t0:.0f} s)")
    if a.out:
        Path(a.out).write_text(json.dumps({"checks": rows, "n_checks": n, "n_failed": n_fail,
                                           "mode": svc.mode}, indent=1))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
