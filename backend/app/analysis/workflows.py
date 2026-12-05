"""Run a NeuroVision experiment configuration through the notebook workflows.

Every number returned here comes from ``service.Sci10Service`` (which wraps the
validated ``core`` port of notebooks 01-04) or from the notebook-00 correlation
check. Nothing in this module computes a new statistic.
"""

from __future__ import annotations

import numpy as np

from . import core, registry
from .core import Sci10Error
from .service import Sci10Service
from ..data import metadata

MIN_EXPERIMENTS_TO_TEST = 2   # n=1 can only give p = 1.0 or 0.5 (audit section 7.7)


def _split_feature(feature_id: str) -> tuple[str, bool]:
    if feature_id.endswith("_mouse"):
        return feature_id[: -len("_mouse")], True
    return feature_id, False


def _group_spec(gid: str, depth: dict | None) -> dict:
    area, cre = metadata.parse_group_id(gid)
    depth = depth or {}
    return {"area": area, "cre_line": cre,
            "min_depth": float(depth.get("min", 0)),
            "max_depth": float(depth.get("max", 1000))}


def _group_label(spec: dict) -> str:
    name = f"{spec['area']} {spec['cre_line']}"
    if spec["min_depth"] > 0 or spec["max_depth"] < 1000:
        name += f" {spec['min_depth']:g}-{spec['max_depth']:g}um"
    return name


# --------------------------------------------------------------------------
# Validation
# --------------------------------------------------------------------------

def validate(svc: Sci10Service, cfg: dict) -> dict:
    errors, warnings, limitations = [], [], []
    n_groups = cfg.get("neuronCount")
    n_feats = cfg.get("featureCount")
    gids = list(cfg.get("selectedNeuronIds") or [])
    feats = list(cfg.get("selectedFeatures") or [])
    depths = list(cfg.get("depthRanges") or [])
    params = cfg.get("parameters") or {}

    key = None
    if n_groups not in (1, 2):
        errors.append("neuronCount must be 1 or 2")
    if n_feats not in (1, 2):
        errors.append("featureCount must be 1 or 2")
    if not errors:
        key = registry.configuration_key(n_groups, n_feats)
    if len(gids) != n_groups:
        errors.append(f"select exactly {n_groups} neuron group(s); got {len(gids)}")
    if len(feats) != n_feats:
        errors.append(f"select exactly {n_feats} image feature(s); got {len(feats)}")
    if len(set(feats)) != len(feats):
        errors.append("the two image features must be different")
    ds = cfg.get("recordingDataset") or registry.DATASET
    if ds != registry.DATASET:
        errors.append(f"unknown recordingDataset {ds!r}; available: {registry.DATASET}")

    available_features = {f["id"]: f for f in
                          metadata.features(svc.image_properties,
                                            svc.availability["disabled_properties"])}
    for f in feats:
        if f not in available_features:
            errors.append(f"unknown image feature {f!r}")
        elif not available_features[f]["enabled"]:
            errors.append(f"{f}: {available_features[f]['disabled_reason']}")

    n_scenes = params.get("numberOfScenes", 20)
    if not isinstance(n_scenes, int) or not 1 <= n_scenes <= core.MAX_SCENES_PER_GROUP:
        errors.append(f"numberOfScenes must be a whole number from 1 to "
                      f"{core.MAX_SCENES_PER_GROUP} (above that the low and high "
                      "groups would share scenes)")
    alt = params.get("alternative", "two-sided")
    if alt not in core.ALTERNATIVES:
        errors.append(f"alternative must be one of {core.ALTERNATIVES}")

    analysis_type = cfg.get("analysisType")
    available_types = []
    if key:
        available_types = list(registry.CONFIGURATIONS[key]["analysis_types"])
        if analysis_type in (None, ""):
            analysis_type = registry.default_analysis_type(key)
        elif analysis_type not in available_types:
            errors.append(f"analysisType {analysis_type!r} is not available for "
                          f"configuration {key}; choose from {available_types}")
        if (analysis_type == "overall_response"
                and params.get("responseMeasure", "mean") == "best"
                and svc.dataset is None):
            errors.append("responseMeasure 'best' needs the cell-level response table, "
                          "which this server has not loaded")

    groups, session_ids = [], []
    specs = []
    for i, gid in enumerate(gids):
        try:
            spec = _group_spec(gid, depths[i] if i < len(depths) else None)
            summary = svc.group_summary(spec["area"], spec["cre_line"],
                                        spec["min_depth"], spec["max_depth"])
        except (ValueError, Sci10Error) as exc:
            errors.append(str(exc))
            continue
        specs.append(spec)
        grp = svc._group(spec["area"], spec["cre_line"], spec["min_depth"], spec["max_depth"])
        exp_ids = [int(e) for e in grp.unique_experiment_ids]
        session_ids.append(exp_ids)
        if summary["n_experiments"] == 0:
            errors.append(f"{_group_label(spec)} has no recorded cells in that depth range")
        elif summary["n_experiments"] < MIN_EXPERIMENTS_TO_TEST:
            errors.append(f"{_group_label(spec)} has only {summary['n_experiments']} "
                          "experiment; a permutation test on one experiment can only "
                          "return p = 1.0 or 0.5, so NeuroVision declines to run it")
        warnings.extend(summary["warnings"])
        groups.append({"id": gid, "label": _group_label(spec), **spec,
                       "summary": summary, "experiment_ids": exp_ids})

    if len(specs) == 2:
        overlap = set(session_ids[0]) & set(session_ids[1])
        if overlap:
            errors.append(f"the two groups share {len(overlap)} imaging experiment(s); "
                          "the two-group test assumes independent groups. Choose "
                          "non-overlapping depth ranges or different groups.")
        else:
            limitations.append(
                "The two groups were recorded in different imaging experiments "
                "(different mice / sessions, Cre lines or areas). The comparison is "
                "between independent populations, not a within-session comparison.")
        g1 = svc._group(**specs[0]); g2 = svc._group(**specs[1])
        if not g1.is_empty and not g2.is_empty:
            warnings.extend(core.compare_indicators(g1, g2))

    if n_feats == 2 and not errors:
        limitations.append(
            "The two features are measured on natural images and were not varied "
            "independently by the experiment. NeuroVision runs the notebook analysis "
            "once per feature and reports how the features are related (notebook 00); "
            "no notebook fits both features jointly or tests an interaction.")
    limitations.append(
        "Responses are one mean value per scene; there is no response time series.")
    if key:
        limitations.extend(u["missing"] for u in registry.UNSUPPORTED
                           if u["component"] == "multivariable_model" and key in u["requested_by"])

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": list(dict.fromkeys(warnings)),
        "limitations": list(dict.fromkeys(limitations)),
        "configuration": key,
        "configuration_label": registry.CONFIGURATIONS[key]["label"] if key else None,
        "analysisType": analysis_type,
        "available_analysis_types": available_types,
        "recordingDataset": registry.DATASET,
        "recordingSessionIds": session_ids,
        "selectedFeatures": feats,
        "groups": groups,
        "mode": svc.mode,
    }


# --------------------------------------------------------------------------
# Notebook 00: feature relationship
# --------------------------------------------------------------------------

def feature_relationship(svc: Sci10Service, feature_a: str, feature_b: str,
                         number_of_scenes: int = 20) -> dict:
    """Notebook 00 Part 4: r = np.corrcoef(x, y)[0, 1] across the 118 images."""
    props = svc.image_properties
    x = list(props[feature_a]); y = list(props[feature_b])
    r = float(np.corrcoef(x, y)[0, 1])
    col_a = core.resolve_property_column(props, *_split_feature(feature_a))
    col_b = core.resolve_property_column(props, *_split_feature(feature_b))
    low_a, high_a = core.low_high_scene_ids(props, col_a, number_of_scenes)
    low_b, high_b = core.low_high_scene_ids(props, col_b, number_of_scenes)
    strength = abs(r)
    note = ("strong" if strength >= 0.7 else "moderate" if strength >= 0.4
            else "weak" if strength >= 0.2 else "little")
    return {
        "workflow": "feature_relationship",
        "notebook": registry.NB00,
        "feature_a": feature_a, "feature_b": feature_b,
        "pearson_r": r,
        "n_images": len(x),
        "scatter": {"scene_id": [int(s) for s in props["scene_id"]], "x": x, "y": y},
        "low_high_overlap": {
            "number_of_scenes": number_of_scenes,
            "high_a_and_high_b": len(set(high_a) & set(high_b)),
            "low_a_and_low_b": len(set(low_a) & set(low_b)),
            "high_a_and_low_b": len(set(high_a) & set(low_b)),
            "low_a_and_high_b": len(set(low_a) & set(high_b)),
        },
        "interpretation": (
            f"r = {r:.2f}: {note} linear relationship across the 118 images. "
            "Notebook 00 treats a strong relationship as a possible confound: an "
            "effect attributed to one feature may be carried by the other."),
    }


# --------------------------------------------------------------------------
# Run
# --------------------------------------------------------------------------

def _run_step(svc, workflow, feature, specs, p):
    common = dict(alternative=p["alternative"], seed=p["seed"],
                  num_permutations=p["numPermutations"],
                  include_null_distribution=p.get("includeNullDistribution", True))
    if workflow == "image_effect":
        prop, mouse = _split_feature(feature)
        out = svc.image_effect(**specs[0], property_name=prop, use_mouse_vision=mouse,
                               number_of_scenes=p["numberOfScenes"], **common)
    elif workflow == "driving_images":
        prop, mouse = _split_feature(feature)
        out = svc.driving_images(**specs[0], property_name=prop, use_mouse_vision=mouse,
                                 number_of_scenes=p["numberOfScenes"], **common)
    elif workflow == "group_difference":
        prop, mouse = _split_feature(feature)
        g1 = {**specs[0], "name": _group_label(specs[0])}
        g2 = {**specs[1], "name": _group_label(specs[1])}
        out = svc.group_difference(g1, g2, property_name=prop, use_mouse_vision=mouse,
                                   number_of_scenes=p["numberOfScenes"], **common)
    elif workflow == "overall_response":
        g1 = {**specs[0], "name": _group_label(specs[0])}
        g2 = {**specs[1], "name": _group_label(specs[1])}
        out = svc.overall_response(
            g1, g2, scene_id_list=p.get("sceneIdList"),
            response_measure=p.get("responseMeasure", "mean"),
            include_cell_values=svc.dataset is not None, **common)
    else:
        raise Sci10Error(f"unknown workflow {workflow!r}")
    out["workflow"] = workflow
    out["feature"] = feature
    return out


def normalise_params(params: dict | None) -> dict:
    p = dict(params or {})
    p.setdefault("numberOfScenes", 20)
    p.setdefault("alternative", "two-sided")
    p.setdefault("seed", core.DEFAULT_SEED)
    p.setdefault("numPermutations", core.DEFAULT_PERMUTATIONS)
    p.setdefault("responseMeasure", "mean")
    if not 1 <= int(p["numPermutations"]) <= 200_000:
        raise Sci10Error("numPermutations must be between 1 and 200000")
    return p


def run(svc: Sci10Service, cfg: dict) -> dict:
    check = validate(svc, cfg)
    if not check["valid"]:
        raise Sci10Error("; ".join(check["errors"]))
    key, atype = check["configuration"], check["analysisType"]
    p = normalise_params(cfg.get("parameters"))
    specs = [{k: g[k] for k in ("area", "cre_line", "min_depth", "max_depth")}
             for g in check["groups"]]
    feats = list(cfg["selectedFeatures"])

    components = []
    for workflow, mode in registry.CONFIGURATIONS[key]["analysis_types"][atype]["steps"]:
        if workflow == "feature_relationship":
            components.append(feature_relationship(svc, feats[0], feats[1],
                                                   p["numberOfScenes"]))
        elif mode == "per_feature":
            for f in feats:
                components.append(_run_step(svc, workflow, f, specs, p))
        else:
            components.append(_run_step(svc, workflow, None, specs, p))

    tests = [c for c in components if "p_value" in c]
    notes = []
    if len(tests) > 1:
        notes.append(f"{len(tests)} permutation tests were run. The notebooks apply no "
                     "multiple-comparison correction; consider this when reading the "
                     "p-values together.")
    return {
        "configuration": key,
        "configuration_label": check["configuration_label"],
        "analysisType": atype,
        "parameters": p,
        "groups": check["groups"],
        "features": feats,
        "components": components,
        "warnings": check["warnings"],
        "limitations": check["limitations"],
        "notes": notes,
        "mode": svc.mode,
        "recordingDataset": check["recordingDataset"],
        "recordingSessionIds": check["recordingSessionIds"],
    }


# --------------------------------------------------------------------------
# Activity for the 3D encoding
# --------------------------------------------------------------------------

def activity(svc: Sci10Service, result: dict) -> dict:
    """Per-scene group response, on one shared scale, for the 3D illumination.

    The value for each scene is notebook 04's ``get_group_scene_table``: the
    scene's mean response within each experiment, averaged over experiments
    with equal weight. Values are normalised by the largest absolute value
    across *all* selected groups, so the two groups' brightness is comparable.
    """
    groups = []
    for g in result["groups"]:
        grp = svc._group(g["area"], g["cre_line"], g["min_depth"], g["max_depth"])
        table = core.group_scene_table(grp)
        groups.append({"group_id": g["id"], "label": g["label"], "area": g["area"],
                       "n_experiments": grp.n_experiments,
                       "values": [float(v) for v in table["mean_response"]]})
    scale = max(max(abs(v) for v in g["values"]) for g in groups) or 1.0
    for g in groups:
        g["normalized"] = [v / scale for v in g["values"]]

    props = svc.image_properties
    order, splits = {}, {}
    for f in result["features"]:
        order[f] = [int(s) for s in props.sort_values(f)["scene_id"]]
        try:
            col = core.resolve_property_column(props, *_split_feature(f))
            low, high = core.low_high_scene_ids(props, col,
                                                result["parameters"]["numberOfScenes"])
            splits[f] = {"low_scene_ids": low, "high_scene_ids": high}
        except Sci10Error:
            pass
    return {
        "encoding": "static_per_stimulus",
        "temporal": False,
        "scene_ids": [int(s) for s in props["scene_id"]],
        "value_definition": ("mean response to the scene within each experiment, averaged "
                             "across the group's experiments (notebook 04, "
                             "get_group_scene_table)"),
        "units": "mean response value from scene_response_matrix_naturalscenes_mean.csv",
        "scale": {"type": "common_max_abs", "value": scale,
                  "note": "normalized = value / max |value| across all selected groups"},
        "groups": groups,
        "scene_order_by_feature": order,
        "feature_splits": splits,
        "spatial_note": ("The illumination encodes a group-level response on the whole "
                         "area mesh. It does not show where in the area, or where along "
                         "any neuron, the activity occurred."),
        "model_note": ("Meshes are Allen CCF v3 region surfaces for the recorded areas, "
                       "not reconstructions of the recorded cells."),
    }
