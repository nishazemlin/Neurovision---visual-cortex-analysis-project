# Notebook audit — SCI10L *Codes of Neurons* → web backend

**Scope.** Five Colab notebooks (`00`–`04`), audited for **portability to a site backend**:
Colab-only state, execution-order hazards, cross-notebook duplication, what the site must
precompute versus recompute, and the export schema the 3D brain viewer needs. The statistical
validity of the analyses was *not* the focus; where a statistical issue bears directly on what
the backend must enforce, it is flagged in §7.

**Method.** Every notebook was parsed as JSON (code and stored outputs separately), all function
bodies were compared by normalised AST, and the analysis path was **re-executed against the real
uploaded data** to confirm the committed outputs reproduce. Timings below are measured, not estimated.

---

## 1. Inventory

| Notebook | Cells (code) | LOC | Functions | Stored outputs | Execution counts |
|---|---|---|---|---|---|
| `00_Image_Properties_Explorer` | 45 (17) | 552 | 12 | **none** | all `null` |
| `01_One_Group_High_vs_Low_Images` | 66 (25) | 733 | 22 | 21 | 1–17, **22, 21, 19**, 23–27 |
| `02_Two_Groups_Image_Effect` | 75 (29) | 917 | 26 | 25 | 31–38, **9, 10**, 39–52, **22**, **26–30** |
| `03_Two_Groups_Overall_Response` | 61 (21) | 679 | 19 | **none** | all `null` |
| `04_Which_Images_Drive_Cells` | 66 (23) | 693 | 19 | 1 | 1, rest `null` |

**What each notebook consumes and emits**

All five read the same three CSVs plus the `natural_scenes_images/` folder from one Google Drive
path. None writes any file except `00`, which overwrites `image_properties.csv` when
`rebuild_table = True`. Everything else is emitted to the screen — `display()` tables, matplotlib
figures and `print()` warnings. **No notebook produces a machine-readable artifact.** Each one's
terminal product is a p-value and a null-distribution plot.

---

## 2. Colab-only dependencies

Smaller than usual, and that is good news: there are **no `!pip` or `!apt` cells, no `%` magics and
no `files.upload()` anywhere.** Every import (`pandas`, `numpy`, `matplotlib`, `scipy.ndimage`,
`PIL`, `pathlib`, `random`, `statistics`) is standard and already present in any server image.

The entire Colab coupling is three lines, identical in all five notebooks:

```python
from google.colab import drive
drive.mount('/content/drive', force_remount=True)
project_dir = Path('/content/drive/MyDrive/SCI10/project')
```

Replacing `project_dir` with a configured data root and deleting the mount cell removes 100% of the
Colab dependency. There is also one Colab-specific display call — bare `display(...)`, a builtin
injected by the Colab/IPython kernel, which raises `NameError` under plain Python. It appears in the
`.head()` and summary-table cells of every notebook.

A second coupling is implicit and matters more for a server: the notebooks assume **a long-lived
kernel holding `cell_metadata` and `mean_response` in memory**. The response CSV is 52 MB and takes
~10 s to parse; a request-scoped process that re-reads it per call will be unusable. Load once at
startup, or follow §5.

---

## 3. Execution-order hazards

These are the defects that travel invisibly into a port, because the notebook *looks* correct.

**`02` has never been run top-to-bottom in one session.** The cell that defines the two comparison
groups (`group_1_area`, `group_2_cre_line`, …) carries `execution_count = 9` and the cell that
selects them carries `10`, while every cell around them is in the 31–52 range and the final test
cells are 26–30. The displayed results therefore depend on variables set in a **different kernel
session** from the one that produced the surrounding output.

I re-ran the whole `02` path against the current source to find out whether that staleness had
corrupted anything. It has not — every committed number reproduces exactly:

| Quantity | Committed output | Re-run |
|---|---|---|
| Group 1 (VISp Rorb, n=8) mean difference | 0.21948080243104406 | 0.21948080243104406 |
| Group 2 (VISp Cux2, n=16) mean difference | 0.270996189935942 | 0.270996189935942 |
| Observed difference (G2 − G1) | 0.051515387504897925 | 0.051515387504897925 |
| Independent permutation *p* | 0.3784 | 0.3784 |
| Paired *p*, Group 1 / Group 2 | 0.0087 / 0.0001 | 0.0087 / 0.0001 |

So `02` is **latently** rather than actually wrong. The same check on `01` also reproduces exactly
(mean difference 0.3838098262585965, *p* = 0.0001).

**`01` defines a function after using it.** Cell 45, which defines
`get_low_high_experiment_summary`, ran at count 22; cell 46, which calls it, ran at count 21. The
summary table displayed in the notebook was produced by an *earlier* version of that function. It
happens to agree with the current one, but nothing in the file guarantees that.

**`00` and `03` have no stored outputs at all** and all-`null` execution counts, so neither has a
reproduction record. `03` is the notebook whose `"best"` response measure is most sensitive to the
outliers described in §7 — it is the one you have least evidence about.

*Implication for the port:* none of this survives into a backend, because a server function has no
cell order. But it does mean **the notebooks cannot be used as the reference implementation on
trust** — the port must be validated against re-executed numbers, which §3 and §5 provide.

---

## 4. Duplication

Of 42 distinct function definitions across the five notebooks, **every function that appears in more
than one notebook is byte-identical in all of them** (compared by normalised AST, not by eye). There
has been no divergence, which makes extraction mechanical and risk-free.

| Tier | Functions | In |
|---|---|---|
| Shared core (data + grouping) | `extract_group`, `get_unique_values`, `count_values`, `match_columns`, `get_experiment_means`, `get_indicator_name`, `select_group`, `describe_group`, `compare_indicators` | 01, 02, 03, 04 |
| Image helpers | `get_pixels_per_degree`, `mouse_filter_image`, `show_scenes` | 00, 01, 02, 04 |
| Scene grouping | `get_low_high_scene_ids` | 01, 02, 04 |
| Response summaries | `get_mean_response_for_scene_list` | 01, 02, 03 |
| Paired test | `permute_paired_differences`, `paired_permutation_test` | 01, 02, 04 |
| Independent test | `permute_groups`, `independent_permutation_test` | 02, 03 |
| Null plot | `plot_null_distribution` | 01, 02, 03, 04 |
| Experiment plots | `plot_experiment_values`, `plot_group_boxplots` | 02, 03 |
| Paired plots | `plot_experiment_group_means`, `plot_difference_histogram`, `plot_experiment_boxplots`, `plot_property_with_groups` | 01, 02 |

Genuinely notebook-specific logic is small: `03` contributes `get_best_response_for_scene_list`,
`get_cell_values`, `get_overall_experiment_summary`, `plot_two_histograms`; `04` contributes
`get_scene_table_for_experiment`, `get_group_scene_table`, `get_top_bottom_property_summary`; `00`
contributes the seven image-measurement functions and the two table builders.

**Recommendation.** One module — call it `sci10/core.py` — holding the shared core, the two
permutation tests and the scene-grouping helper. Four thin endpoint modules holding only the
notebook-specific summary functions. The plotting functions should *not* be ported: they are
matplotlib-to-screen, and the site needs values, not PNGs (§8).

---

## 5. Where the time goes, and what to precompute

Measured on the real data, the full `01` path for VISp Slc17a7 (3,991 cells, 20 experiments):

| Stage | Time | Share |
|---|---|---|
| `select_group` | 1.80 s | **88%** |
| per-cell scene means | 0.05 s | 2% |
| per-experiment means | 0.01 s | <1% |
| 10,000-shuffle paired permutation test | 0.20 s | 10% |
| **Total** | **2.05 s** | |

`select_group` dominates, and the cause is two pedagogical constructs: a membership test
`if response_key in selected_cell_keys` against a 22,000-element **list**, and `match_columns`,
a nested loop with no early exit (which also silently takes the *last* match rather than the
first). The vectorised equivalent — `isin` against a set, plus a dict `map` — returns identical
results in **0.005 s, a 360× speed-up**. The permutation test is already fast enough to run live.

### The precompute result

The notebooks average cells within an experiment with equal weight, and every statistic in `01`,
`02`, `04` and `03`-with-`"mean"` is a **linear** function of the per-cell responses. They can
therefore all be computed from a precomputed **experiment × scene mean matrix**, with no cell-level
data at all. I verified this numerically rather than assuming it:

- `01` experiment-level differences, cell-level pipeline vs matrix-derived: max absolute difference **2.2 × 10⁻¹⁶** (float epsilon)
- `03` with `response_measure = "mean"`: max absolute difference **1.7 × 10⁻¹⁶**

That matrix is **211 × 118 = 234 KB**, against 52 MB for the source response table — a **220×
reduction** — and is attached as [experiment_scene_matrix.csv]({{artifact:e043dc2b-0fab-488d-a786-493c13cd2191}}).

**What still needs cell-level data.** `max` is not linear, so this does *not* hold for:

- `03` with `response_measure = "best"` — matrix-derived values are wrong by roughly a factor of 4
  (10.64 vs 2.51 for the first experiment: averaging each cell's best scene is not the same as
  the best scene of the average cell)
- `03`'s cell-level histogram
- the cells-per-experiment counts printed by `describe_group`

So: serve `01`, `02`, `04` and `03`-`"mean"` from the 234 KB matrix; keep the 52 MB table loaded
once in the process (or in a columnar store) only for the `"best"` path and the cell histogram.

### Never recompute

`00`'s `rebuild_table = True` branch takes ~30 minutes because `get_edge_density` and
`get_boundary_density` are pure-Python double loops over every pixel of a 918 × 1174 image —
roughly 1.08 M iterations per function per image, across 118 images, twice (original and
mouse-blurred). The result is already committed as `image_properties.csv`. **The site must not
expose this path.** If image properties ever need regenerating, do it offline and vectorise the two
offenders first.

---

## 6. Data contract (verified against the handbook)

Everything the handbook asserts is true of the uploaded files; the site can rely on these invariants.

| Claim | Verified |
|---|---|
| 22,000 cells, 211 experiments | exact |
| 3 areas (VISp, VISl, VISal), 7 cre lines | exact |
| 118 scenes, columns `0`–`117` | exact |
| Experiments per line × area (handbook §5.7) | matches all 21 cells of the table |
| Join integrity `cell_key` ↔ response rows | 0 orphans in either direction |
| Missing values in the response matrix | 0 |
| `edge_density_mouse` is 0 for every image | confirmed — 0/118 non-zero |
| Only `edge_density_mouse` has tied values | confirmed (117 ties; all other properties fully distinct) |
| `session_type` | single-valued: `three_session_B` |

Two things the handbook simplifies that the UI must not:

- **Imaging depth is not three values.** The data contain 14 distinct depths — 175, 185, 195, 200,
  205, 225, 250, 265, 275, 276, 285, 350, 365, 375 µm. The handbook's "175 ≈ L2/3, 275 ≈ L4,
  375 ≈ L5" is a reading aid. A depth control should be a range filter over the real values, which
  is what `select_group` already implements.
- **19 of 21 area × line combinations have data**, not 21. Pvalb and Vip in VISal are empty, and
  three more are nearly so (Sst/VISal = 1 experiment, Slc17a7/VISal = 2, Pvalb/VISl = 5).

The full availability cube — per combination: experiment count, cell count, depth histogram,
reporter lines and calcium indicator — is attached as
[group_availability.json]({{artifact:02b920eb-4333-4451-88a1-c6deeaeeb3ac}}), ready to drive the UI's selectors.

### No CCF coordinates

Worth stating plainly, since it constrains the 3D viewer: `cell_metadata.csv` has no `x`/`y`/`z` or
CCF columns. Its spatial information is **area × imaging depth** only. The brain model can be
coloured by area (three regions) and sliced by depth, but it **cannot** place individual neurons in
the volume. Per-cell 3D positions would have to come from a separate Allen SDK pull, not from this
dataset.

---

## 7. Issues the backend must handle

Ranked by how likely each is to produce a wrong number on the site.

1. **`number_of_scenes > 59` silently overlaps the low and high groups.** `get_low_high_scene_ids`
   takes `head(n)` of an ascending and a descending sort of 118 rows; above 59 the same scene lands
   in both groups and the "difference" is partly a scene against itself. The notebooks only catch
   this in the custom-groups cell, which a student can skip. **Enforce `1 ≤ n ≤ 59` server-side.**
2. **`edge_density` + mouse vision must be disabled, not warned about.** The column is identically
   zero, so the low/high split is pure sort order and the test is meaningless. The notebook prints a
   warning and proceeds. The UI should grey out the combination.
3. **Extreme response values.** 507 of 22,000 cells carry at least one |ΔF/F| > 50, where the
   1st–99th percentile range is −3.2 to 7.8 and the extreme is −1165. These are 0.03% of entries but
   they dominate the `"best"` measure in `03`, which takes a per-cell maximum. Decide a policy —
   cap, winsorise, or display — and apply it consistently; do not leave it implicit.
4. **The reported "observed" value and the tested statistic can disagree.**
   `paired_permutation_test` drops zero differences and computes `statistics.mean` over what
   remains, but the notebook prints and plots `np.mean` over *all* differences. With float data an
   exact zero essentially never occurs, so this is latent — but in a backend it is two lines to make
   them the same number, and it should be the tested one.
5. **Seeding is positional.** `random.seed(2026)` is set once per test cell, so a second test in the
   same session consumes a different part of the stream. `02` runs three tests and gets reproducible
   numbers only because the cells run in a fixed order. A stateless endpoint must re-seed
   immediately before each test, or take the seed as a parameter.
6. **`match_columns` returns the last match, not the first.** Harmless here (keys are unique), but
   ported verbatim into a context with duplicate keys it will differ from the obvious
   implementation. Replace it with a dict lookup.
7. **Small groups.** Three combinations have ≤5 experiments — Sst/VISal (1), Slc17a7/VISal (2) and
   Pvalb/VISl (5); two more sit at 6 (Rorb in VISal and VISl). In the smallest, a paired
   permutation test over n=1 can only return *p* = 1.0 or 0.5. Surface the experiment count
   next to every result, and consider a floor below which the site declines to run a test.

---

## 8. Proposed export schema and API surface

**Static assets** (built offline, served as files — no AllenSDK, no 52 MB CSV in the request path):

| Asset | Shape | Size | Serves |
|---|---|---|---|
| `experiment_scene_matrix.csv` *(or `.parquet`)* | 211 × 118, indexed by `ophys_experiment_id` | 234 KB | `01`, `02`, `04`, `03`-`"mean"` |
| `group_availability.json` | 19 group records + global vocabularies | 6.6 KB | all UI selectors, validation, 3D brain colouring |
| `image_properties.csv` | 118 × 22 | 49 KB | property dropdowns, scene ranking |
| `natural_scenes_images/scene_###.png` | 118 files | ~30 MB | scene thumbnails |
| *cell-level response table* | 22,000 × 118 | 52 MB | **server-side only** — `03`-`"best"`, cell histogram |

`group_availability.json` is keyed `area` × `cre_line`, each record carrying `n_experiments`,
`n_cells`, `cell_class`, a `depths` histogram, `reporter_lines` and `indicators`, alongside global
`areas`, `cre_lines`, `depths`, `properties`, `disabled_properties` and `max_number_of_scenes`. The
UI can disable impossible selections without a round trip, and the brain model can be tinted by
experiment count per area straight from it.

**Endpoints**, one per notebook, all stateless and all returning values rather than images:

```
POST /api/group-summary      -> describe_group: n_cells, n_experiments, cells_per_experiment
                                {min,max}, depths, indicators, warnings
     body: area, cre_line, min_depth, max_depth

POST /api/image-effect       -> notebook 01: low_scene_ids, high_scene_ids, per-experiment
                                {id, n_cells, low_mean, high_mean, difference},
                                observed, p_value, null_distribution
     body: area, cre_line, depth range, property, mouse_vision,
           number_of_scenes or custom_scene_groups, alternative, seed

POST /api/group-difference   -> notebook 02: both group summaries, observed, p_value,
                                null_distribution, indicator_warning
     body: group_1, group_2, property, number_of_scenes, alternative, seed

POST /api/overall-response   -> notebook 03: as above plus cell_values for the histogram
     body: group_1, group_2, scene_id_list, response_measure, alternative, seed

POST /api/driving-images     -> notebook 04: per-experiment {bottom_property, top_property,
                                difference}, group_scene_ranking, top/bottom_scene_ids,
                                observed, p_value, null_distribution
     body: area, cre_line, property, number_of_scenes, alternative, seed
```

Returning `null_distribution` as an array lets the front end draw the histogram itself, which is
what replaces `plot_null_distribution` and the other seven plotting functions. Every response should
echo the `warnings` list that `describe_group` and `compare_indicators` currently `print` — the
calcium-indicator caveat is pedagogically load-bearing and must not be lost in the port.

**Suggested order of work.** (1) Extract `core.py` and swap `select_group`/`match_columns` for the
vectorised equivalents, checking against the reproduced numbers in §3. (2) Build the two static
assets. (3) Implement `/api/image-effect` end to end as the reference endpoint. (4) Add the
remaining three. (5) Keep the cell-level table behind `03` only.
