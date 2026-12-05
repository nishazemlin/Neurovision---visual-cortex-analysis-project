"""NeuroVision 3.0 API + static site.

    uvicorn backend.app.main:app --port 8000       (from the repository root)

Serves the API under /api, the frontend at /, and the stimuli and 3D models
under /stimuli and /models.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import platform
import re
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles

from . import research
from .analysis import core, registry, workflows
from .analysis.core import Sci10Error
from .analysis.service import Sci10Service
from .data import metadata
from .data.loaders import get_settings
from .reports import report_markdown
from .schemas import (ExperimentConfiguration, HypothesisRequest, InterpretRequest,
                      InvestigationSave, QuestionsRequest)

VERSION = "3.0.0"
settings = get_settings()

svc = Sci10Service(
    assets_dir=settings.processed_dir,
    cell_metadata_path=settings.cell_metadata if settings.exact_mode_available else None,
    cell_response_path=settings.cell_response if settings.exact_mode_available else None,
)
NEURON_GROUPS = metadata.neuron_groups(svc.availability, svc.experiment_metadata)
FEATURES = metadata.features(svc.image_properties, svc.availability["disabled_properties"])
FEATURES_BY_ID = {f["id"]: f for f in FEATURES}
STIMULI = metadata.stimuli(svc.image_properties)


def _sha(path: Path) -> str | None:
    if not path or not Path(path).exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


DATA_FINGERPRINT = {
    "experiment_scene_matrix.csv": _sha(settings.processed_dir / "experiment_scene_matrix.csv"),
    "image_properties.csv": _sha(settings.processed_dir / "image_properties.csv"),
    "scene_response_matrix_naturalscenes_mean.csv":
        _sha(settings.cell_response) if svc.dataset is not None else None,
}

RUNS: dict[str, dict] = {}
settings.runs_dir.mkdir(parents=True, exist_ok=True)
(settings.runs_dir / "investigations").mkdir(exist_ok=True)

app = FastAPI(title="NeuroVision 3.0", version=VERSION)


@app.exception_handler(Sci10Error)
async def _sci10_error(request: Request, exc: Sci10Error):
    return JSONResponse(status_code=400,
                        content={"error": "invalid_selection", "detail": str(exc)})


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return _jsonable(o.tolist())
    return o


def _load_run(rid: str) -> dict:
    if not re.fullmatch(r"[a-f0-9]{12}", rid or ""):
        raise HTTPException(404, "unknown experiment id")
    if rid not in RUNS:
        p = settings.runs_dir / f"{rid}.json"
        if not p.exists():
            raise HTTPException(404, "unknown experiment id")
        RUNS[rid] = json.loads(p.read_text())
    return RUNS[rid]


# --- catalogue ------------------------------------------------------------

@app.get("/api/health")
def health():
    return {**svc.describe(), "version": VERSION, "status": "ok",
            "claude_engine_available": research.claude_available(),
            "data_fingerprint": DATA_FINGERPRINT}


@app.get("/api/availability")
def availability():
    return svc.availability


@app.get("/api/neurons")
def neurons():
    return {"unit": "neuron group (visual area x Cre line)",
            "note": ("Each selectable 'neuron' is a recorded population. The notebooks "
                     "average cells within each imaging experiment and test across "
                     "experiments; no single-cell analysis exists in the source notebooks."),
            "neurons": NEURON_GROUPS}


@app.get("/api/neurons/{gid}")
def neuron(gid: str, min_depth: float = 0, max_depth: float = 1000):
    match = next((g for g in NEURON_GROUPS if g["id"] == gid), None)
    if match is None:
        raise HTTPException(404, f"unknown neuron group {gid!r}")
    area, cre = metadata.parse_group_id(gid)
    exps = svc.experiment_metadata[
        (svc.experiment_metadata["targeted_structure"] == area)
        & (svc.experiment_metadata["cre_line"] == cre)]
    return {**match,
            "summary": svc.group_summary(area, cre, min_depth, max_depth),
            "experiments": _jsonable(exps.to_dict(orient="records"))}


@app.get("/api/features")
def features():
    return {"features": FEATURES,
            "max_number_of_scenes": core.MAX_SCENES_PER_GROUP,
            "source": "image_properties.csv (built by notebook 00)"}


@app.get("/api/stimuli")
def stimuli():
    return {"n_scenes": len(STIMULI), "stimuli": STIMULI}


@app.get("/api/analyses")
def analyses():
    return registry.describe()


@app.get("/api/models")
def models():
    pub = settings.public_dir / "models"
    brain = json.loads((pub / "brain_manifest.json").read_text())
    neurons_m = json.loads((pub / "neurons_manifest.json").read_text())
    return {"brain": {"url": "/models/brain_regions.glb", "manifest": brain},
            "neurons": neurons_m}


@app.get("/api/groups/{gid}/scene-responses")
def scene_responses(gid: str, min_depth: float = 0, max_depth: float = 1000):
    """Per-scene response of one group (notebook 04 group scene table)."""
    area, cre = metadata.parse_group_id(gid)
    grp = svc._group(area, cre, min_depth, max_depth)
    grp.require_cells()
    t = core.group_scene_table(grp)
    return {"group_id": gid, "scene_id": [int(s) for s in t["scene_id"]],
            "mean_response": [float(v) for v in t["mean_response"]]}


# --- experiments ------------------------------------------------------------

@app.post("/api/experiments/validate")
def validate(cfg: ExperimentConfiguration):
    return _jsonable(workflows.validate(svc, cfg.as_dict()))


@app.post("/api/experiments/run")
def run(cfg: ExperimentConfiguration):
    d = cfg.as_dict()
    result = workflows.run(svc, d)
    act = workflows.activity(svc, result)
    rid = uuid.uuid4().hex[:12]
    rec = _jsonable({
        "id": rid,
        "created": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "configuration": {**d, "analysisType": result["analysisType"],
                          "recordingSessionIds": result["recordingSessionIds"]},
        "result": result,
        "activity": act,
        "provenance": {"neurovision_version": VERSION, "mode": svc.mode,
                       "python": platform.python_version(),
                       "numpy": np.__version__, "pandas": pd.__version__,
                       "data_fingerprint": DATA_FINGERPRINT,
                       "source_notebooks": sorted({c.get("notebook") for c in
                                                   result["components"]})},
    })
    RUNS[rid] = rec
    (settings.runs_dir / f"{rid}.json").write_text(json.dumps(rec))
    return {"id": rid, "created": rec["created"], "result": rec["result"],
            "configuration": rec["configuration"]}


@app.get("/api/experiments/{rid}/results")
def results(rid: str):
    r = _load_run(rid)
    return {"id": rid, "created": r["created"], "configuration": r["configuration"],
            "result": r["result"], "provenance": r["provenance"]}


@app.get("/api/experiments/{rid}/activity")
def activity(rid: str):
    return _load_run(rid)["activity"]


@app.get("/api/experiments/{rid}/report")
def report(rid: str, format: str = "md", hypothesis: str | None = None,
           alpha: float = 0.05):
    r = _load_run(rid)
    hyp = json.loads(hypothesis) if hypothesis else r.get("hypothesis")
    interp = research.interpret(r["result"], FEATURES_BY_ID, hyp, alpha)
    if format == "json":
        return {**r, "hypothesis": hyp, "interpretation": interp}
    if format == "md":
        return PlainTextResponse(report_markdown(r, hyp, interp, FEATURES_BY_ID),
                                 media_type="text/markdown")
    raise HTTPException(400, "format must be md or json")


# --- research assistant -------------------------------------------------------

def _checked(cfg: ExperimentConfiguration) -> dict:
    check = workflows.validate(svc, cfg.as_dict())
    if not check["valid"]:
        raise Sci10Error("; ".join(check["errors"]))
    return check


def _with_claude(engine: str, task: str, grounding: dict, payload: dict) -> dict:
    if engine != "claude":
        return payload
    if not research.claude_available():
        payload["claude"] = {"available": False,
                             "detail": "ANTHROPIC_API_KEY is not set on the server; "
                                       "showing the grounded engine only."}
        return payload
    try:
        payload["claude"] = {"available": True,
                             "text": research.claude_text(task, grounding)}
    except Exception as exc:  # surfaced, never silently replaced
        payload["claude"] = {"available": True, "error": f"{type(exc).__name__}: {exc}"}
    return payload


@app.post("/api/research/questions")
def research_questions(req: QuestionsRequest):
    check = _checked(req.configuration)
    qs = research.questions(check, FEATURES_BY_ID)
    payload = {"engine": "grounded", "configuration": check["configuration"],
               "questions": qs, "limitations": check["limitations"],
               "warnings": check["warnings"]}
    return _jsonable(_with_claude(req.engine, "Suggest up to 3 feasible research questions "
                                  "that these exact analyses can answer.",
                                  {"check": check, "questions": qs}, payload))


@app.post("/api/research/hypothesis")
def research_hypothesis(req: HypothesisRequest):
    cfg = req.configuration
    check = _checked(cfg)
    h = research.hypothesis(check, FEATURES_BY_ID, req.direction, req.question)
    return _jsonable(_with_claude(req.engine, "Rewrite this hypothesis, null hypothesis "
                                  "and predictions clearly without changing their meaning.",
                                  {"hypothesis": h}, {"engine": "grounded", **h}))


@app.post("/api/research/interpret")
def research_interpret(req: InterpretRequest):
    r = _load_run(req.experimentId)
    if req.hypothesis is not None:
        r["hypothesis"] = req.hypothesis
        (settings.runs_dir / f"{req.experimentId}.json").write_text(json.dumps(r))
    interp = research.interpret(r["result"], FEATURES_BY_ID, req.hypothesis, req.alpha)
    return _jsonable(_with_claude(req.engine, "Interpret these results against the "
                                  "hypothesis for a scientist.",
                                  {"hypothesis": req.hypothesis, "interpretation": interp},
                                  interp))


# --- saved investigations -------------------------------------------------------

@app.post("/api/investigations")
def save_investigation(body: InvestigationSave):
    iid = uuid.uuid4().hex[:12]
    rec = {"id": iid, "title": body.title[:200],
           "saved": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
           "state": body.state}
    (settings.runs_dir / "investigations" / f"{iid}.json").write_text(json.dumps(rec))
    return {"id": iid, "saved": rec["saved"]}


@app.get("/api/investigations")
def list_investigations():
    out = []
    for p in sorted((settings.runs_dir / "investigations").glob("*.json"),
                    key=lambda p: p.stat().st_mtime, reverse=True):
        rec = json.loads(p.read_text())
        out.append({"id": rec["id"], "title": rec["title"], "saved": rec["saved"]})
    return {"investigations": out}


@app.get("/api/investigations/{iid}")
def get_investigation(iid: str):
    if not re.fullmatch(r"[a-f0-9]{12}", iid):
        raise HTTPException(404, "unknown investigation")
    p = settings.runs_dir / "investigations" / f"{iid}.json"
    if not p.exists():
        raise HTTPException(404, "unknown investigation")
    return json.loads(p.read_text())


# --- static -------------------------------------------------------------------

app.mount("/stimuli", StaticFiles(directory=settings.public_dir / "stimuli"), name="stimuli")
app.mount("/models", StaticFiles(directory=settings.public_dir / "models"), name="models")
if settings.frontend_dir.exists():
    app.mount("/", StaticFiles(directory=settings.frontend_dir, html=True), name="frontend")
