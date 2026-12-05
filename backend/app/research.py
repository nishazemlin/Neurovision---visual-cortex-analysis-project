"""Research assistant: questions, hypotheses and interpretations.

Two engines
-----------
``grounded`` (always available)
    Deterministic text built only from the validated configuration, the
    analysis registry and the computed statistics. Every number it states is
    copied from the result payload. This is the default.

``claude`` (optional)
    If ANTHROPIC_API_KEY is set and the request asks for it, the same grounding
    JSON is sent to the Anthropic Messages API and the model is instructed to use
    only those facts. The grounded text is always returned alongside, and the
    numbers block is never taken from the model. The key stays server-side.
"""

from __future__ import annotations

import json
import os

import httpx

from .analysis import registry

ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
DEFAULT_MODEL = os.environ.get("NV_CLAUDE_MODEL", "claude-sonnet-5-5")

DIRECTION_WORDS = {
    "greater": ("higher", "more strongly"),
    "less": ("lower", "more weakly"),
    "two-sided": ("different", "differently"),
}


def _feat(features: dict, fid: str) -> str:
    return features.get(fid, {}).get("label", fid)


def _glabel(group: dict) -> str:
    return group.get("label") or group["id"].replace("--", " ")


# --------------------------------------------------------------------------
# Questions
# --------------------------------------------------------------------------

def questions(check: dict, features: dict) -> list[dict]:
    """Feasible questions for a validated configuration."""
    key = check["configuration"]
    groups = check["groups"]
    feats = [g for g in (check.get("selectedFeatures") or [])]
    out = []
    n_exp = [g["summary"]["n_experiments"] for g in groups]

    def q(text, atype, workflow, why):
        out.append({"question": text, "analysisType": atype,
                    "workflow": workflow,
                    "source_notebook": registry.WORKFLOWS[workflow]["source_notebook"],
                    "unit_of_analysis": "imaging experiment",
                    "n_experiments": n_exp, "rationale": why})

    if key in ("A", "B"):
        g = _glabel(groups[0])
        for f in feats:
            fl = _feat(features, f)
            q(f"Do {g} neurons respond differently to the images highest in {fl} "
              f"than to the images lowest in {fl}?",
              "image_effect", "image_effect",
              "Notebook 01 compares each experiment's mean response to the high- and "
              "low-feature scene groups and tests the differences with sign flips.")
            q(f"Are the images that drive {g} neurons most strongly higher (or lower) "
              f"in {fl} than the images that drive them least?",
              "driving_images", "driving_images",
              "Notebook 04 ranks scenes by each experiment's response and compares the "
              "feature value of the top and bottom scenes.")
        if key == "B":
            a, b = (_feat(features, f) for f in feats)
            q(f"Is any effect of {a} on {g} neurons distinguishable from the effect of "
              f"{b}, given how related the two features are across the 118 images?",
              "image_effect", "feature_relationship",
              "Notebook 00 measures the correlation between two properties as a "
              "confound check; notebook 01 is then run for each feature.")
    else:
        g1, g2 = (_glabel(g) for g in groups)
        for f in feats:
            fl = _feat(features, f)
            q(f"Is the effect of {fl} (high minus low images) larger in {g2} neurons "
              f"than in {g1} neurons?",
              "group_difference", "group_difference",
              "Notebook 02 computes the high-minus-low difference per experiment in each "
              "group and compares the groups with an independent permutation test.")
        q(f"Do {g1} and {g2} neurons differ in their overall response to natural scenes?",
          "overall_response", "overall_response",
          "Notebook 03 summarises each experiment's response across scenes and "
          "compares the two groups.")
        if key == "D":
            a, b = (_feat(features, f) for f in feats)
            q(f"Do {g1} and {g2} differ in their sensitivity to {a} and to {b}, and are "
              f"the two features confounded with each other?",
              "group_difference", "feature_relationship",
              "Notebook 02 is run for each feature; notebook 00 reports how related the "
              "features are. No notebook tests a feature x group interaction.")
    return out


# --------------------------------------------------------------------------
# Hypothesis
# --------------------------------------------------------------------------

def hypothesis(check: dict, features: dict, direction: str = "two-sided",
               question: str | None = None) -> dict:
    if direction not in DIRECTION_WORDS:
        direction = "two-sided"
    key = check["configuration"]; atype = check["analysisType"]
    groups = check["groups"]; feats = check.get("selectedFeatures") or []
    adj, adv = DIRECTION_WORDS[direction]
    flist = [_feat(features, f) for f in feats]

    if atype == "image_effect":
        g = _glabel(groups[0])
        h = [f"{g} neurons respond {adv} to the images highest in {fl} than to the "
             f"images lowest in {fl}." for fl in flist]
        h0 = [f"The mean high-minus-low difference across {g} experiments is zero for "
              f"{fl} (signs of the differences are exchangeable)." for fl in flist]
        dv = "mean response per experiment (high-scene mean minus low-scene mean)"
        iv = [f"scene group: highest vs lowest {fl}" for fl in flist]
        pred = [f"The observed mean difference for {fl} will be {adj} than zero"
                + ("" if direction == "two-sided" else f" ({'positive' if direction == 'greater' else 'negative'})")
                + "." for fl in flist]
        test = "paired permutation test (notebook 01)"
    elif atype == "driving_images":
        g = _glabel(groups[0])
        h = [f"The images that drive {g} neurons most strongly are {adj} in {fl} than "
             f"the images that drive them least." for fl in flist]
        h0 = [f"Across {g} experiments, the mean top-minus-bottom difference in {fl} is "
              "zero." for fl in flist]
        dv = "feature value of top-ranked minus bottom-ranked scenes, per experiment"
        iv = ["scene rank by the experiment's own response (top vs bottom)"]
        pred = [f"The mean top-minus-bottom {fl} will be {adj} than zero." for fl in flist]
        test = "paired permutation test (notebook 04)"
    elif atype == "group_difference":
        g1, g2 = (_glabel(g) for g in groups)
        h = [f"The {fl} effect (high minus low images) is {adj} in {g2} neurons than in "
             f"{g1} neurons." for fl in flist]
        h0 = [f"The {fl} effect has the same distribution in {g1} and {g2} experiments "
              "(group labels are exchangeable)." for fl in flist]
        dv = "per-experiment high-minus-low response difference"
        iv = [f"neuron group: {g1} vs {g2}"]
        pred = [f"Group 2 minus group 1 will be {adj} than zero for {fl}." for fl in flist]
        test = "independent permutation test (notebook 02)"
    else:  # overall_response
        g1, g2 = (_glabel(g) for g in groups)
        h = [f"{g2} neurons respond {adv} overall to natural scenes than {g1} neurons."]
        h0 = [f"Overall response has the same distribution in {g1} and {g2} experiments."]
        dv = "per-experiment mean response across scenes"
        iv = [f"neuron group: {g1} vs {g2}"]
        pred = [f"Group 2 minus group 1 will be {adj} than zero."]
        test = "independent permutation test (notebook 03)"

    controlled = ["same 118 natural scenes for every experiment",
                  "same session type (three_session_B)",
                  "cells averaged within each experiment before testing"]
    caveats = []
    if len(feats) == 2:
        caveats.append("The two features co-vary across natural images; a separate test "
                       "per feature cannot attribute an effect to one feature alone.")
    if len(groups) == 2:
        caveats.append("Groups come from different mice and sessions; differences in "
                       "calcium indicator or reporter line can affect response size.")
    return {
        "question": question,
        "hypotheses": h,
        "null_hypotheses": h0,
        "independent_variables": iv,
        "dependent_variable": dv,
        "controlled_variables": controlled,
        "predictions": pred,
        "alternative": direction,
        "test": test,
        "unit_of_analysis": "imaging experiment",
        "caveats": caveats,
        "editable": True,
    }


# --------------------------------------------------------------------------
# Interpretation
# --------------------------------------------------------------------------

def _component_facts(c: dict) -> dict | None:
    if "p_value" not in c:
        return None
    facts = {"workflow": c["workflow"], "notebook": c["notebook"],
             "feature": c.get("feature"), "observed": c["observed"],
             "p_value": c["p_value"], "p_value_label": c["p_value_label"],
             "p_value_is_floor": c["p_value_is_floor"],
             "alternative": c["alternative"],
             "num_permutations": c["num_permutations"], "seed": c["seed"]}
    if "group" in c:
        facts["n_experiments"] = c["group"]["n_experiments"]
    if "group_1" in c:
        facts["n_experiments"] = [c["group_1"]["summary"]["n_experiments"],
                                  c["group_2"]["summary"]["n_experiments"]]
    if "n_positive_differences" in c:
        facts["n_positive_differences"] = c["n_positive_differences"]
    return facts


def _sentence(f: dict, features: dict, alpha: float, hyp_alt: str | None) -> str:
    what = {
        "image_effect": "high-minus-low mean response difference",
        "driving_images": "top-minus-bottom feature difference",
        "group_difference": "difference between groups (group 2 minus group 1) in the "
                            "high-minus-low effect",
        "overall_response": "difference in overall response (group 2 minus group 1)",
    }[f["workflow"]]
    feat = f" for {_feat(features, f['feature'])}" if f.get("feature") else ""
    sign = "positive" if f["observed"] > 0 else "negative" if f["observed"] < 0 else "zero"
    below = f["p_value"] <= alpha
    s = (f"The observed {what}{feat} was {f['observed']:.4g} ({sign}); "
         f"{f['p_value_label']} ({f['alternative']}, {f['num_permutations']:,} permutations, "
         f"seed {f['seed']}). ")
    s += (f"This is at or below the chosen threshold of {alpha:g}, so the null hypothesis "
          "is rejected at that level." if below else
          f"This is above the chosen threshold of {alpha:g}, so the data do not reject the "
          "null hypothesis; that is not evidence that the effect is absent.")
    if f["p_value_is_floor"]:
        s += (" No permuted statistic was as extreme as the observed one, so p is at the "
              "smallest value this number of permutations can report.")
    if hyp_alt in ("greater", "less") and below:
        ok = (f["observed"] > 0) == (hyp_alt == "greater")
        s += (" The direction matches the prediction." if ok else
              " The direction is opposite to the prediction.")
    return s


def interpret(result: dict, features: dict, hypothesis_obj: dict | None = None,
              alpha: float = 0.05) -> dict:
    facts = [f for f in (_component_facts(c) for c in result["components"]) if f]
    hyp_alt = (hypothesis_obj or {}).get("alternative")
    paragraphs = [_sentence(f, features, alpha, hyp_alt) for f in facts]
    for c in result["components"]:
        if c["workflow"] == "feature_relationship":
            paragraphs.append(c["interpretation"])
    caveats = [
        "A permutation p-value measures how surprising the observed statistic is under "
        "exchangeability; it is not the probability that the hypothesis is true.",
        "These are observational comparisons of natural images; a significant difference "
        "does not show that the feature causes the response change.",
        "The unit of analysis is the imaging experiment; cell counts per experiment vary.",
    ]
    caveats += result.get("notes", []) + result.get("warnings", [])
    return {"engine": "grounded", "alpha": alpha, "facts": facts,
            "summary": paragraphs, "caveats": list(dict.fromkeys(caveats)),
            "limitations": result.get("limitations", [])}


# --------------------------------------------------------------------------
# Optional Claude engine
# --------------------------------------------------------------------------

SYSTEM = ("You are the research assistant in NeuroVision, a neuroscience analysis tool. "
          "Write for a scientist. Use ONLY the facts in the JSON you are given; do not "
          "introduce numbers, datasets, mechanisms or analyses that are not in it. Never "
          "describe a result as causal. Never call a result significant unless its p-value "
          "is at or below the stated alpha. State limitations plainly. Plain text, no "
          "markdown headings, at most 180 words.")


def claude_available() -> bool:
    return bool(os.environ.get("ANTHROPIC_API_KEY"))


def claude_text(task: str, grounding: dict, transport: httpx.BaseTransport | None = None,
                timeout: float = 30.0) -> str:
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("ANTHROPIC_API_KEY is not set on the server")
    body = {"model": DEFAULT_MODEL, "max_tokens": 600, "system": SYSTEM,
            "messages": [{"role": "user", "content":
                          f"Task: {task}\n\nFacts (JSON):\n{json.dumps(grounding)[:60000]}"}]}
    with httpx.Client(transport=transport, timeout=timeout) as client:
        r = client.post(ANTHROPIC_URL, json=body,
                        headers={"x-api-key": key, "anthropic-version": "2023-06-01",
                                 "content-type": "application/json"})
    r.raise_for_status()
    data = r.json()
    return "".join(b.get("text", "") for b in data.get("content", [])
                   if b.get("type") == "text").strip()
