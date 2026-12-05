# NeuroVision 3.0

User interface that allows for the experimentation of analyzing the activity of neurons throughout the different regions and layers of the visual cortex in response to visual stimuli in the form of images. The site uses the cell, mean response and image effects data that has been collected through the Allen Brain Institute in their study of mice.

An interactive research laboratory built on the SCI10L *Codes of Neurons* notebooks. You choose
recorded neuron groups from mouse visual cortex (Allen Brain Observatory, natural scenes), pick one
or two image features, generate a research question and hypothesis, run the **original notebook
analyses**, and explore the results in synchronised charts, the stimulus images and a 3D
brain-region view lit by the measured responses.

The notebooks are the source of scientific truth. The backend reproduces them bit for bit: same
p-values and the same 10,000-value null distributions (see `docs/scientific_validation.md`).

## Quick start

```bash
pip install -r requirements.txt

# exact mode needs the two raw CSVs (not shipped in the zip; copy them from your Drive project)
cp /path/to/cell_metadata.csv /path/to/scene_response_matrix_naturalscenes_mean.csv datasets/raw/

uvicorn backend.app.main:app --port 8000      # run from this folder
# open http://127.0.0.1:8000
```

Without the raw CSVs the server starts in **lightweight mode**, using the 234 KB experiment × scene
matrix in `datasets/processed/`. Every analysis works except notebook 03's `best` measure and its
cell histogram, which the UI explains when you try them.

| Environment variable | Purpose |
|---|---|
| `NV_RAW_DIR`, `NV_CELL_RESPONSE`, `NV_CELL_METADATA` | data locations (defaults: `datasets/raw/...`) |
| `NV_LIGHTWEIGHT=1` | force matrix-backed mode |
| `NV_RUNS_DIR` | where runs and saved investigations are stored (default `runs/`) |
| `ANTHROPIC_API_KEY`, `NV_CLAUDE_MODEL` | optional Claude phrasing in the research assistant (server-side only) |

## The journey

| Stage | What happens |
|---|---|
| 1 Neurons | One neuron group or two? A group is one visual area × one Cre line; the imaging experiment is the unit of every test. |
| 2 Select groups | The 19 recorded combinations, with experiment and cell counts, indicators and depths. An optional depth range per group. The area lights up in 3D as a selection highlight, not as activity. |
| 3 Image features | One or two of the 21 usable features (`edge_density_mouse` is disabled because it is identically zero). Choose the number of scenes per group (1–59) and the workflow. Live server validation shows errors, warnings and limitations. |
| 4 Research question | Questions generated from the configuration and the analysis registry, or your own. |
| 5 Hypothesis | H1, H0, variables and predictions, all editable. The predicted direction sets the test's alternative. Seed and permutation count. |
| 6 Run | The notebook-derived pipeline runs on the server. You get stats cards, interactive charts, data tables and a stimulus strip; clicking a scene anywhere updates the image, the highlighted points and the 3D glow. |
| 7 Analyze & export | Hypothesis vs computed results, an interpretation at an α you choose, a Markdown report, JSON, 3D snapshot, print to PDF, and saving the investigation. |

Configurations A–D map onto notebooks as described in `docs/analysis_mapping.md`:

| Config | Notebooks |
|---|---|
| A | 01 or 04 |
| B | 00 + (01 or 04) per feature |
| C | 02 or 03 |
| D | 00 + 02 per feature, or 03 |

## 3D view: what the glow means

- **Geometry.** Allen CCF v3 surfaces for VISp, VISl, VISal and the brain shell
  (`public/models/brain_regions.glb`, built by `tools/build_brain_meshes.py`).
- **Activity.** Glow = the group's mean response to the selected scene (notebook 04's group scene
  table), normalised on **one scale shared by both groups**. Teal glow means positive and dim blue
  means negative.
- **Static per stimulus.** The data hold one value per scene. The play control steps through
  *images* in feature order, not time.
- **Not spatially resolved.** The whole area is lit, which does not show where in the area, or in
  which neuron, the activity occurred.
- **Not the recorded cells.** The meshes are region surfaces. The six MICrONS reconstructions are
  listed with their Neuroglancer links but are not loaded (see `docs/blockers.md`).
- **Decorative vs experimental.** The landing-page rotation is decorative and labelled so.
  Selection highlights use identity colours. Only stage 6–7 glow encodes data.
- **Controls.** Rotate, zoom and pan; reset; focus; isolate an area; shell opacity, light and
  bloom; minimise, double-click to enlarge, full screen. Two groups get two camera-synced
  viewports.

## Layout

```text
backend/app/
  main.py                 FastAPI app: API + static site
  analysis/core.py        validated port of the notebook functions
  analysis/service.py     the five notebook operations, JSON in/out
  analysis/registry.py    configuration -> notebook workflow registry
  analysis/workflows.py   validate / run / feature relationship / 3D activity
  research.py             grounded question, hypothesis and interpretation engine (+ optional Claude)
  reports.py              reproducible Markdown report
  data/                   paths, catalogues (groups, features, stimuli)
frontend/                 index.html, css/, js/ (app, charts, viewer, api), vendor/ (three.js, plotly)
datasets/processed/       experiment matrix, metadata, availability, image properties
datasets/raw/             (you add) cell_metadata.csv, scene_response_matrix_naturalscenes_mean.csv
notebooks/original_notebooks/   the five Colab notebooks, unchanged
public/models/, public/stimuli/ brain GLB + manifests; 118 scenes (web JPEG + thumbnails)
tests/scientific/         validate_core.py, notebook_runner.py, test_notebooks_vs_backend.py
tests/api/test_api.py, tests/frontend/test_e2e.py
tools/                    build_assets.py, build_brain_meshes.py, fetch_microns_neurons.py
docs/                     notebook_audit.md, analysis_mapping.md, scientific_validation.md,
                          blockers.md, api.md, validation_results.json
```

## API

The endpoints are summarised in `docs/api.md`. Interactive docs are at `/docs` when the server is
running. The main ones:

- `GET /api/neurons`, `/api/features`, `/api/stimuli`, `/api/analyses`
- `POST /api/experiments/validate`, `POST /api/experiments/run`
- `GET /api/experiments/{id}/results`, `/activity`, `/report`
- `POST /api/research/questions`, `/hypothesis`, `/interpret`

## Tests

```bash
bash scripts/run_tests.sh          # all suites; starts a temporary server for the browser test
```

| Suite | Result |
|---|---|
| Notebooks vs backend | 118 / 118 |
| `core` validation | 31 / 31 |
| API (exact and lightweight) | 46 / 46 each |
| Browser E2E (A–D + mobile) | 53 / 53 |

The browser test needs Playwright and Chrome/Chromium (`pip install playwright`).

## Limitations

Covered in full in `docs/blockers.md`:

- no single-cell statistics or time series;
- no joint two-feature model;
- MICrONS meshes need a CAVE token and would only ever be representative;
- the NeuroVision 2.0 HTML reference was not supplied.
