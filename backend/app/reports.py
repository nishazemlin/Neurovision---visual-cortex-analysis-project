"""Reproducible research report (Markdown)."""

from __future__ import annotations

import json


def _fmt(v, digits=6):
    if isinstance(v, float):
        return f"{v:.{digits}g}"
    return str(v)


def _component_md(c: dict, features: dict) -> list[str]:
    lab = lambda f: features.get(f, {}).get("label", f)
    w = c["workflow"]
    out = []
    if w == "feature_relationship":
        o = c["low_high_overlap"]
        out += [f"### Feature relationship - {lab(c['feature_a'])} vs {lab(c['feature_b'])}",
                f"*Source: {c['notebook']} (Part 4, 'Are two image properties related?')*", "",
                f"- Pearson r across {c['n_images']} images: **{c['pearson_r']:.4f}**",
                f"- Shared scenes in the high groups (n={o['number_of_scenes']}): "
                f"{o['high_a_and_high_b']}; in the low groups: {o['low_a_and_low_b']}; "
                f"high A & low B: {o['high_a_and_low_b']}; low A & high B: {o['low_a_and_high_b']}",
                f"- {c['interpretation']}", ""]
        return out
    title = {"image_effect": "Image effect (high vs low)",
             "driving_images": "Which images drive the cells",
             "group_difference": "Group difference in image effect",
             "overall_response": "Overall response"}[w]
    if c.get("feature"):
        title += f" - {lab(c['feature'])}"
    out += [f"### {title}", f"*Source notebook: {c['notebook']}*", ""]
    out += [f"- Test: {c['test'].replace('_', ' ')}, alternative = {c['alternative']}, "
            f"{c['num_permutations']:,} permutations, seed {c['seed']}",
            f"- Observed statistic: **{c['observed']!r}** (full precision)",
            f"- p-value: **{c['p_value_label']}**"]
    if w in ("image_effect", "driving_images"):
        g = c["group"]
        out.append(f"- Group: {g['group_name']} ({g['n_experiments']} experiments, "
                   f"{g['n_cells']} cells)")
        if "n_positive_differences" in c:
            out.append(f"- Experiments with a positive difference: "
                       f"{c['n_positive_differences']} of {g['n_experiments']}")
        if c.get("scenes"):
            out.append(f"- Low scenes: {c['scenes']['low_scene_ids']}")
            out.append(f"- High scenes: {c['scenes']['high_scene_ids']}")
        if w == "driving_images":
            out.append(f"- Group top scenes: {c['top_scene_ids']}")
            out.append(f"- Group bottom scenes: {c['bottom_scene_ids']}")
        cols = list(c["experiments"][0].keys())
        out += ["", "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        out.insert(len(out) - 3, "Table values rounded to 6 significant figures; the JSON export holds full precision.")
        for row in c["experiments"]:
            out.append("| " + " | ".join(_fmt(row[k]) for k in cols) + " |")
    else:
        for k in ("group_1", "group_2"):
            s = c[k]["summary"]
            m = c[k].get("mean_difference", c[k].get("mean_response"))
            out.append(f"- {k.replace('_', ' ').title()}: {s['group_name']} "
                       f"({s['n_experiments']} experiments, {s['n_cells']} cells), "
                       f"mean = {m!r}")
        if "paired_tests" in c:
            pt = c["paired_tests"]
            out.append(f"- Each group vs zero (context only): group 1 "
                       f"{pt['group_1']['p_value_label']}, group 2 {pt['group_2']['p_value_label']}")
    if c.get("warnings"):
        out += ["", "Warnings:"] + [f"- {w_}" for w_ in dict.fromkeys(c["warnings"])]
    out.append("")
    return out


def report_markdown(run: dict, hypothesis: dict | None, interp: dict, features: dict) -> str:
    res, cfg, prov = run["result"], run["configuration"], run["provenance"]
    lab = lambda f: features.get(f, {}).get("label", f)
    L = [f"# NeuroVision research report - {run['id']}", "",
         f"Generated from experiment run `{run['id']}` created {run['created']} "
         f"(NeuroVision {prov['neurovision_version']}, {prov['mode']} mode).", "",
         "## Configuration", "",
         f"- Configuration {res['configuration']}: {res['configuration_label']}",
         f"- Analysis type: `{res['analysisType']}`",
         f"- Dataset: {res['recordingDataset']} (session type three_session_B)"]
    for i, g in enumerate(res["groups"], 1):
        L.append(f"- Neuron group {i}: **{g['label']}** - {g['summary']['n_experiments']} "
                 f"experiments, {g['summary']['n_cells']} cells, indicators "
                 f"{', '.join(g['summary']['indicators'])}; experiment ids "
                 f"{', '.join(str(e) for e in g['experiment_ids'])}")
    L.append(f"- Image feature(s): {', '.join(lab(f) + f' (`{f}`)' for f in res['features'])}")
    L.append(f"- Parameters: `{json.dumps(res['parameters'])}`")
    L += ["", "## Hypothesis", ""]
    if hypothesis:
        if hypothesis.get("question"):
            L.append(f"**Question.** {hypothesis['question']}")
        for h in hypothesis.get("hypotheses", []):
            L.append(f"- H1: {h}")
        for h in hypothesis.get("null_hypotheses", []):
            L.append(f"- H0: {h}")
        for p in hypothesis.get("predictions", []):
            L.append(f"- Prediction: {p}")
        L.append(f"- Alternative used: {hypothesis.get('alternative')}")
    else:
        L.append("_No hypothesis was recorded for this run._")
    L += ["", "## Results", ""]
    for c in res["components"]:
        L += _component_md(c, features)
    L += ["## Interpretation", "", f"Threshold chosen by the investigator: alpha = {interp['alpha']}", ""]
    L += [f"- {p}" for p in interp["summary"]]
    L += ["", "### Caveats and limitations", ""]
    L += [f"- {c}" for c in dict.fromkeys(interp["caveats"] + interp["limitations"])]
    L += ["", "## Reproducibility", "",
          f"- Source notebooks: {', '.join(prov['source_notebooks'])}",
          f"- Python {prov['python']}, numpy {prov['numpy']}, pandas {prov['pandas']}",
          f"- Data fingerprints (sha256, first 16 hex): `{json.dumps(prov['data_fingerprint'])}`",
          "- Re-run: POST the configuration below to `/api/experiments/run`.", "",
          "```json", json.dumps(cfg, indent=2), "```", ""]
    return "\n".join(L)
