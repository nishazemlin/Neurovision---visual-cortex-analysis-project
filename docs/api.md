# API summary

All bodies are JSON. Selection errors return **400** `{"error": "invalid_selection", "detail": "..."}`
with a message written for the person making the choice. Schema errors return **422**.

## ExperimentConfiguration

```json
{
  "neuronCount": 2,
  "selectedNeuronIds": ["VISp--Rorb-IRES2-Cre", "VISp--Cux2-CreERT2"],
  "featureCount": 2,
  "selectedFeatures": ["rms_contrast", "homogeneity_mouse"],
  "recordingDataset": "allen_brain_observatory_visual_coding_natural_scenes",
  "recordingSessionIds": [],
  "analysisType": "group_difference",
  "depthRanges": [{"min": 0, "max": 1000}, {"min": 0, "max": 1000}],
  "parameters": {"numberOfScenes": 20, "alternative": "two-sided", "seed": 2026,
                 "numPermutations": 10000, "responseMeasure": "mean"}
}
```

- `recordingSessionIds` is filled by the server with the ophys experiment IDs of each group.
- `analysisType` may be omitted; the configuration's default is used.

## Endpoints

| Method | Path | Returns |
|---|---|---|
| GET | `/api/health` | mode (exact / lightweight), counts, data fingerprints, whether Claude is available |
| GET | `/api/neurons` | the 19 neuron groups: area, line, cell class, experiment and cell counts, depths, reporters, indicators, experiment IDs, 3D model link |
| GET | `/api/neurons/{id}` | one group, its `describe_group` summary, its experiments (`?min_depth=&max_depth=`) |
| GET | `/api/features` | 22 feature columns with label, description, unit, range, enabled / disabled reason |
| GET | `/api/stimuli` | 118 scenes with image URLs and all property values |
| GET | `/api/analyses` | the registry: workflows (source notebook and functions, inputs, parameters, statistics, outputs, charts) and configurations A–D with unsupported components |
| GET | `/api/models` | brain GLB URL and manifest; MICrONS manifest with access status |
| GET | `/api/groups/{id}/scene-responses` | notebook-04 group scene table for one group |
| POST | `/api/experiments/validate` | `valid`, `errors`, `warnings`, `limitations`, configuration key, analysis types, resolved groups, `recordingSessionIds` |
| POST | `/api/experiments/run` | `id`, `result.components[]` (one per workflow step, notebook-derived), warnings, limitations, notes |
| GET | `/api/experiments/{id}/results` | stored result and provenance (versions, data fingerprints, source notebooks) |
| GET | `/api/experiments/{id}/activity` | per-group, per-scene values, normalised on a shared scale, plus scene order and low/high splits per feature |
| GET | `/api/experiments/{id}/report?format=md\|json&alpha=&hypothesis=` | reproducible report |
| POST | `/api/research/questions` | `{configuration, engine}` → feasible questions with workflow and notebook |
| POST | `/api/research/hypothesis` | `{configuration, question, direction}` → H1, H0, variables, predictions, alternative, test |
| POST | `/api/research/interpret` | `{experimentId, hypothesis, alpha}` → statements built only from computed statistics, plus caveats |
| POST / GET | `/api/investigations`, `/api/investigations/{id}` | save and restore journey state |

## Components in `result.components`

| `workflow` | Main fields |
|---|---|
| `image_effect` | `group`, `scenes`, `experiments[]` (low/high/difference), `observed`, `p_value`, `p_value_label`, `null_distribution`, `n_positive_differences` |
| `driving_images` | `experiments[]` (bottom/top property), `group_scene_ranking`, `top_scene_ids`, `bottom_scene_ids`, test fields |
| `group_difference` | `group_1`, `group_2` (summary, experiments, mean difference), test fields, `paired_tests` (each group vs 0, two-sided, context), `indicator_warnings` |
| `overall_response` | `group_1`, `group_2` (summary, experiments, mean response), `cell_values` (exact mode), test fields |
| `feature_relationship` | `pearson_r`, `scatter`, `low_high_overlap`, `interpretation` |
