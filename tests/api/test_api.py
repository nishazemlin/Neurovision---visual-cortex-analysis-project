"""API contract tests (in-process; no server needed).

    python tests/api/test_api.py                 # exact mode (cell table present)
    NV_LIGHTWEIGHT=1 python tests/api/test_api.py  # matrix-backed mode
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("NV_RUNS_DIR", tempfile.mkdtemp(prefix="nv_runs_"))

import httpx  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend.app import research  # noqa: E402
from backend.app.main import app, svc  # noqa: E402

c = TestClient(app)
res = []


def check(label, ok, detail=""):
    res.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}" + (f"  {detail}" if detail else ""))


A = {"neuronCount": 1, "selectedNeuronIds": ["VISp--Slc17a7-IRES2-Cre"], "featureCount": 1,
     "selectedFeatures": ["rms_contrast"]}
C = {"neuronCount": 2, "selectedNeuronIds": ["VISp--Rorb-IRES2-Cre", "VISp--Cux2-CreERT2"],
     "featureCount": 1, "selectedFeatures": ["rms_contrast"]}
LIGHT = svc.mode == "lightweight"
TOL = 1e-12 if LIGHT else 0.0

print(f"\nMode: {svc.mode}")
print("\nCatalogue")
h = c.get("/api/health").json()
check("health ok", h["status"] == "ok" and h["n_cells"] == 22000 and h["n_experiments"] == 211)
n = c.get("/api/neurons").json()["neurons"]
check("19 neuron groups", len(n) == 19)
check("group ids are area--cre", all("--" in g["id"] for g in n))
check("every group says its 3D model is not the recorded cell", all(g["model"]["is_recorded_cell"] is False for g in n))
g = c.get("/api/neurons/VISp--Rorb-IRES2-Cre").json()
check("group detail lists its experiments", len(g["experiments"]) == g["n_experiments"] == 8)
check("unknown group -> 404", c.get("/api/neurons/VISX--Nope").status_code == 404)
f = c.get("/api/features").json()["features"]
check("22 features, edge_density_mouse disabled",
      len(f) == 22 and [x["id"] for x in f if not x["enabled"]] == ["edge_density_mouse"])
s = c.get("/api/stimuli").json()
check("118 stimuli with image urls", s["n_scenes"] == 118 and s["stimuli"][46]["image_url"].endswith("scene_046.jpg"))
an = c.get("/api/analyses").json()
check("registry has A-D", sorted(an["configurations"]) == ["A", "B", "C", "D"])
check("B and D list the missing multivariable component",
      all(any(u["component"] == "multivariable_model" for u in an["configurations"][k]["unsupported"]) for k in "BD"))
m = c.get("/api/models").json()
check("models endpoint reports MICrONS access status honestly",
      m["neurons"]["access_status"]["n_resolved"] == 0 and all(x["status"] == "unavailable" for x in m["neurons"]["sources"]))

print("\nValidation")
v = c.post("/api/experiments/validate", json=A).json()
check("A valid, default analysis image_effect", v["valid"] and v["configuration"] == "A" and v["analysisType"] == "image_effect")
check("A recordingSessionIds filled", len(v["recordingSessionIds"][0]) == 20)
bad = c.post("/api/experiments/validate", json={**A, "selectedFeatures": ["edge_density_mouse"]}).json()
check("edge_density_mouse refused", not bad["valid"] and "identically 0" in bad["errors"][0])
bad = c.post("/api/experiments/validate", json={**A, "selectedNeuronIds": ["VISal--Sst-IRES-Cre"]}).json()
check("single-experiment group refused", not bad["valid"] and "only 1 experiment" in bad["errors"][0])
bad = c.post("/api/experiments/validate", json={**C, "selectedNeuronIds": ["VISp--Cux2-CreERT2"] * 2}).json()
check("overlapping groups refused", not bad["valid"] and "share" in bad["errors"][0])
bad = c.post("/api/experiments/validate", json={**A, "analysisType": "group_difference"}).json()
check("analysis type not offered for A refused", not bad["valid"])
check("numberOfScenes 60 rejected by schema",
      c.post("/api/experiments/validate", json={**A, "parameters": {"numberOfScenes": 60}}).status_code == 422)
check("neuronCount 3 rejected by schema", c.post("/api/experiments/validate", json={**A, "neuronCount": 3}).status_code == 422)
v = c.post("/api/experiments/validate", json=C).json()
check("C lists independent-recordings limitation", any("different imaging experiments" in l for l in v["limitations"]))
dv = c.post("/api/experiments/validate", json={**A, "depthRanges": [{"min": 400, "max": 100}]}).json()
check("inverted depth range refused", not dv["valid"])

print("\nRuns - published numbers")
r = c.post("/api/experiments/run", json=A).json()
comp = r["result"]["components"][0]
check("A observed == notebook 01 published", abs(comp["observed"] - 0.3838098262585965) <= TOL, repr(comp["observed"]))
check("A p-value label", comp["p_value_label"] == "p <= 0.0001")
rid = r["id"]
res_ = c.get(f"/api/experiments/{rid}/results").json()
check("results retrievable by id", res_["result"]["components"][0]["observed"] == comp["observed"])
act = c.get(f"/api/experiments/{rid}/activity").json()
check("activity is static per stimulus, 118 values", act["encoding"] == "static_per_stimulus"
      and not act["temporal"] and len(act["groups"][0]["values"]) == 118)
check("activity normalised to [-1, 1]", max(abs(x) for x in act["groups"][0]["normalized"]) <= 1 + 1e-12)
r = c.post("/api/experiments/run", json=C).json()
comp = r["result"]["components"][0]
check("C observed == notebook 02 published", abs(comp["observed"] - 0.051515387504897925) <= TOL)
check("C p == 0.3784", round(comp["p_value"], 4) == 0.3784)
check("C context tests == 0.0087 / 0.0001",
      round(comp["paired_tests"]["group_1"]["p_value"], 4) == 0.0087 and round(comp["paired_tests"]["group_2"]["p_value"], 4) == 0.0001)
act = c.get(f"/api/experiments/{r['id']}/activity").json()
sc = act["scale"]["value"]
check("two groups share one activity scale",
      abs(max(max(abs(x) for x in g_["values"]) for g_ in act["groups"]) - sc) < 1e-15)
best = c.post("/api/experiments/run", json={**C, "analysisType": "overall_response", "parameters": {"responseMeasure": "best"}})
if LIGHT:
    check("lightweight mode refuses 'best' with an explanation", best.status_code == 400 and "cell-level" in best.json()["detail"])
else:
    check("exact mode runs 'best'", best.status_code == 200 and "cell_values" in best.json()["result"]["components"][0])
check("unknown run id -> 404", c.get("/api/experiments/ffffffffffff/results").status_code == 404)
check("malformed run id -> 404", c.get("/api/experiments/..%2F..%2Fetc/results").status_code == 404)

print("\nResearch assistant")
q = c.post("/api/research/questions", json={"configuration": A}).json()
check("questions name their notebook and unit", all(x["source_notebook"] and x["unit_of_analysis"] == "imaging experiment" for x in q["questions"]))
hy = c.post("/api/research/hypothesis", json={"configuration": A, "direction": "greater"}).json()
check("hypothesis has H1, H0, predictions, alternative", hy["hypotheses"] and hy["null_hypotheses"] and hy["predictions"] and hy["alternative"] == "greater")
it = c.post("/api/research/interpret", json={"experimentId": rid, "hypothesis": hy, "alpha": 0.05}).json()
check("interpretation quotes the computed p-value", "p <= 0.0001" in it["summary"][0])
check("interpretation includes a non-causal caveat", any("does not show that the feature causes" in x for x in it["caveats"]))
it2 = c.post("/api/research/interpret", json={"experimentId": r["id"], "alpha": 0.05}).json()
check("non-significant result is not called significant", "do not reject" in it2["summary"][0])
cl = c.post("/api/research/questions", json={"configuration": A, "engine": "claude"}).json()
if not research.claude_available():
    check("claude engine without key reports unavailable", cl["claude"]["available"] is False)

# Claude engine against a mock transport (no network, no key needed)
seen = {}


def handler(request: httpx.Request):
    seen["headers"] = dict(request.headers); seen["body"] = json.loads(request.content)
    return httpx.Response(200, json={"content": [{"type": "text", "text": "Mock grounded text."}]})


os.environ["ANTHROPIC_API_KEY"] = "test-key"
txt = research.claude_text("task", {"x": 1}, transport=httpx.MockTransport(handler))
del os.environ["ANTHROPIC_API_KEY"]
check("claude_text parses the Messages API response", txt == "Mock grounded text.")
check("claude request carries key header server-side and grounding JSON",
      seen["headers"].get("x-api-key") == "test-key" and '"x": 1' in seen["body"]["messages"][0]["content"])
check("claude system prompt forbids new numbers and causal claims",
      "ONLY the facts" in seen["body"]["system"] and "causal" in seen["body"]["system"])

print("\nReports & investigations")
md = c.get(f"/api/experiments/{rid}/report", params={"format": "md", "hypothesis": json.dumps(hy)}).text
check("markdown report has config, hypothesis, results, reproducibility",
      all(k in md for k in ("## Configuration", "## Hypothesis", "## Results", "## Reproducibility", "0.3838098262")))
js = c.get(f"/api/experiments/{rid}/report", params={"format": "json"}).json()
check("json report includes provenance fingerprint", js["provenance"]["data_fingerprint"]["image_properties.csv"])
sv = c.post("/api/investigations", json={"title": "t", "state": {"stage": 3}}).json()
check("investigation saved and listed", any(i["id"] == sv["id"] for i in c.get("/api/investigations").json()["investigations"]))
check("investigation retrievable", c.get(f"/api/investigations/{sv['id']}").json()["state"]["stage"] == 3)

print(f"\n{sum(res)}/{len(res)} API checks passed")
sys.exit(0 if all(res) else 1)
