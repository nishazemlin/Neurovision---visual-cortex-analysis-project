# Notebook audit: NeuroVision 3.0

This audit extends the earlier portability audit (`notebook_audit_original.md`, which stays the
reference for duplication, timings and guard rationale). It answers the brief's ten questions for
each notebook and records how each notebook connects to the application.

**Shared inputs.** All notebooks read the same files from Drive:

| File | Size | Contents |
|---|---|---|
| `cell_metadata.csv` | 22,000 cells × metadata | area, Cre line, depth, reporter, experiment, container |
| `scene_response_matrix_naturalscenes_mean.csv` | 22,000 × 118 | one mean response per cell per natural scene |
| `image_properties.csv` | 118 × 22 | built by notebook 00 |
| `natural_scenes_images/` | 118 PNGs, 1174 × 918 grayscale | the stimuli |

All recordings use session type `three_session_B` (Allen Brain Observatory Visual Coding).

## Per-notebook answers

| | 00 Image Properties Explorer | 01 One Group, High vs Low Images | 02 Two Groups, Image Effect | 03 Two Groups, Overall Response | 04 Which Images Drive Cells |
|---|---|---|---|---|---|
| **1. Question** | How are image properties measured, and are two properties related (confounds)? | Does one group respond differently to high- vs low-feature images? | Is that image effect different between two groups? | Do two groups differ in overall response size? | Are the images that drive a group most strongly higher or lower in a feature? |
| **2. Data loaded** | images; `image_properties.csv` | all three CSVs + images | all three CSVs + images | metadata + response | all three CSVs + images |
| **3. Parameters** | `property_column`, `property_x/y`, `rebuild_table` | area, line, depth range, property, mouse vision, n scenes, custom groups, alternative | as 01 for two groups; `paired_alternative` | two groups, `scene_id_list`, `response_measure` (mean/best), alternative | area, line, depth, property, mouse vision, n scenes, alternative |
| **4. Recordings** | none | one group's cells | two groups' cells | two groups' cells | one group's cells |
| **5. Features** | all 11 (+ mouse vision) | one | one | none | one |
| **6. Preprocessing** | grayscale; mouse-acuity blur (0.5 cpd, Allen monitor geometry) | per-cell mean over scene lists, then mean per experiment | as 01, per group | per-cell mean or max over scenes, then mean per experiment | per-experiment scene table, rank scenes, take top/bottom n |
| **7. Statistics** | Pearson *r* (`np.corrcoef`), correlation table | paired sign-flip permutation (10k, seed 2026) | independent permutation (G2 − G1); each group vs 0, two-sided | independent permutation | paired permutation (top − bottom) |
| **8. Figures** | scene grids, property histogram, property scatter, original vs mouse | paired means, difference histogram, boxplots, property-with-groups, null distribution | per-group boxplots, overview plot, null distribution | experiment values, two histograms, cell histogram, overview, null distribution | ranking, paired top/bottom, property-vs-response scatter, null distribution |
| **9. Numerical results** | *r*; property table | per-experiment table, mean difference, p-value | two tables, observed difference, three p-values | two value lists, cell values, observed difference, p-value | per-experiment table, group scene table, top/bottom IDs, *r*, p-value |
| **10. Reused in the app** | feature catalogue and descriptions; B/D relationship step; feature preview charts | `image_effect` workflow (A, B) | `group_difference` workflow (C, D) | `overall_response` workflow (C, D) | `driving_images` workflow (A, B); **3D activity values** |

## Colab-specific elements and how they were handled

| Element | Where | Handling |
|---|---|---|
| `from google.colab import drive; drive.mount(...)` | all five | removed; `project_dir` → configurable data root (`NV_RAW_DIR`) |
| hard-coded `/content/drive/MyDrive/SCI10/project` | all five | replaced by `backend/app/data/loaders.py` |
| bare `display()` | all five | replaced by structured return values |
| matplotlib-to-screen plots | all five | not ported; Plotly charts are drawn from the returned values |
| long-lived kernel state | all five | data loaded once at server start (about 2 s) |
| `rebuild_table = True` (≈30 min) | 00 | never exposed; `image_properties.csv` is a static asset |
| exercise / free-text cells | all five | omitted: educational content is out of scope per the brief |

## Execution-order findings

From the original audit, re-checked:

- **02 was never run top to bottom in one session**, but its stored outputs reproduce exactly.
- **01 defines a function after first using it** (execution counts 22 / 21). Its outputs still
  reproduce.
- **00 and 03 had no stored outputs.** NeuroVision now validates both by **executing** them
  (`tests/scientific/notebook_runner.py`): 03 under mean and best, and 00's *r* for two feature
  pairs. Both match the backend exactly.

## Expensive operations

| Operation | Notebook cost | Backend cost |
|---|---|---|
| `select_group` | 1.6–1.8 s | 0.012 s (vectorised, identical rows and order) |
| Permutation tests | ≈0.2–0.3 s | ≈0.2–0.3 s, deliberately unchanged so p-values are bit-identical |
| Full configuration D run via API | — | ≈1.7 s |

## Data provenance and limitations carried into the UI

- The unit of analysis is the imaging experiment. Cell counts are shown next to every result.
- Mixed GCaMP6f/6s groups and cross-indicator comparisons trigger the notebooks' own warnings,
  which are kept verbatim.
- 507 cells have |response| > 50. They dominate `best` (notebook 03). This is flagged with a
  warning and not altered, because the notebooks do not cap these cells.
- There are no CCF coordinates per cell, and no time series (see `blockers.md`).
