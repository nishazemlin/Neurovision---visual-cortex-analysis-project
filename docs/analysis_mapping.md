# Configuration → notebook mapping

How NeuroVision's four experimental configurations map onto the five Colab notebooks. The mapping
comes from reading the notebook cells, not their file names. The machine-readable version is
`backend/app/analysis/registry.py`, served at `GET /api/analyses`.

## What "neuron" means here

Every notebook selects a **group** (one visual area × one Cre line, optionally a depth range),
averages cells **within each imaging experiment**, and tests **across experiments**. No notebook
analyses a single cell. So in NeuroVision, "one or two neurons" means one or two **neuron groups**.
The 19 area × Cre-line combinations that contain recordings are the selectable IDs (for example
`VISp--Cux2-CreERT2`). VISal Sst-IRES-Cre has only one experiment and is disabled, because a
permutation test on one experiment can only return p = 1.0 or 0.5.

## The mapping

| Config | Selection | Analysis types offered | Workflow steps | Source |
|---|---|---|---|---|
| **A** | 1 group, 1 feature | `image_effect` *(default)* | high- vs low-feature scenes, paired sign-flip test | **01** |
| | | `driving_images` | per-experiment top- vs bottom-response scenes, compare feature, paired test | **04** |
| **B** | 1 group, 2 features | `image_effect` *(default)* | feature relationship (r) → `image_effect` once per feature | **00** + **01** ×2 |
| | | `driving_images` | feature relationship → `driving_images` once per feature | **00** + **04** ×2 |
| **C** | 2 groups, 1 feature | `group_difference` *(default)* | per-experiment high−low in each group → independent permutation test; each group vs 0 for context | **02** |
| | | `overall_response` | per-experiment mean (or best) response → independent test; no feature used | **03** |
| **D** | 2 groups, 2 features | `group_difference` *(default)* | feature relationship → `group_difference` once per feature | **00** + **02** ×2 |
| | | `overall_response` | as in C | **03** |

**The two-feature source.** Notebook 00, Part 4 ("Are two image properties related?") computes
`r = np.corrcoef(x, y)[0, 1]` across the 118 images and frames a strong relationship as a
possible **confound**. NeuroVision reproduces that calculation exactly and also reports how many
scenes the two features' low/high groups share. B and D therefore use only notebook computations,
with no new statistics.

## Shared functions (reused, not duplicated)

| Backend function | Replaces notebook function(s) | Used by |
|---|---|---|
| `core.select_group` (vectorised) | `select_group`, `match_columns`, `get_unique_values` | 01–04 |
| `core.low_high_scene_ids` | `get_low_high_scene_ids` | 01, 02, 04 |
| `core.low_high_experiment_summary` | `get_mean_response_for_scene_list`, `get_low_high_experiment_summary` | 01, 02 |
| `core.overall_experiment_summary` | `get_overall_experiment_summary`, `get_cell_values` | 03 |
| `core.group_scene_table`, `core.top_bottom_property_summary` | `get_group_scene_table`, `get_top_bottom_property_summary` | 04, 3D activity |
| `core.paired_permutation_test` | `paired_permutation_test`, `permute_paired_differences` | 01, 02, 04 |
| `core.independent_permutation_test` | `independent_permutation_test`, `permute_groups` | 02, 03 |
| `core.describe_group`, `core.compare_indicators` | same names (printouts → structured warnings) | all |
| `workflows.feature_relationship` | notebook 00 cell 34 `np.corrcoef` | B, D |

The plotting functions were not ported. The site draws the same figures from returned values.

| Notebook figure | Web chart |
|---|---|
| `plot_experiment_group_means` | paired line plot per experiment |
| `plot_null_distribution` | null histogram with the observed line (dotted mirror line for two-sided tests) |
| `plot_group_boxplots` / `plot_experiment_values` | strip + box plot |
| `plot_two_histograms` | overlaid cell histograms |
| nb04 property-vs-response scatter | feature–response scatter |
| nb04 group scene table | ranking bars |
| nb00 property scatter | feature scatter with *r* |

## 3D activity data

`GET /api/experiments/{id}/activity` returns, for each selected group, the notebook-04 group scene
table (each scene's mean response within each experiment, averaged over experiments). Values are
normalised by the largest absolute value across all selected groups, so both groups share one
scale.

## Not supported, and why

| Requested component | Missing piece |
|---|---|
| Multivariable model or interaction test (B, D) | No notebook fits both features jointly or tests feature × feature or feature × group interactions. Natural-image features co-vary and were not set independently. |
| Single-cell statistics | All tests use the experiment as the unit. A per-cell test would be a new analysis. |
| Response time series, spike rasters, PSTHs | `scene_response_matrix_naturalscenes_mean.csv` holds one mean value per cell per scene; there are no fluorescence traces. |
| Recorded-cell reconstructions | MICrONS states need a CAVE token, and MICrONS cells are a different dataset (see `blockers.md`). |
