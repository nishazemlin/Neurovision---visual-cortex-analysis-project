# Scientific validation

The application counts as correct only if it reproduces the notebooks. Three test layers check
this, and all three pass on the uploaded data.

| Suite | What it checks | Result |
|---|---|---|
| `tests/scientific/test_notebooks_vs_backend.py` | **Executes the original notebooks** and compares them with the API | **118 / 118** |
| `tests/scientific/validate_core.py` | `core.py` vs the notebooks' literal functions, data invariants, guards | **31 / 31** |
| `tests/api/test_api.py` | API contract, published numbers, validation errors, research engine, reports | **46 / 46** (exact), **46 / 46** (lightweight) |
| `tests/frontend/test_e2e.py` | Real browser, stages 1–7 for A–D, charts, 3D read-out, export, mobile | **53 / 53** |

Detailed per-check output is in `docs/validation_results.json`.

## How the notebooks are executed

`tests/scientific/notebook_runner.py` runs every code cell of the original `.ipynb` in order and
changes only three things:

1. It skips the Drive-mount cell.
2. It points `project_dir` at `datasets/raw`.
3. It stubs `display` and uses matplotlib's Agg backend.

Parameters are set by rewriting the right-hand side of the parameter-cell assignment (for example
`chosen_area = "VISal"`), which is what a person editing the notebook would do. The notebook's own
`random.seed(2026)` cells run as written.

## Cases (exact mode)

| Case | Config | Notebook(s) | Parameters | Backend result |
|---|---|---|---|---|
| A1 | A | 01 | VISp Slc17a7, rms_contrast, n=20, two-sided *(published)* | obs 0.3838098262585965, p ≤ 0.0001 |
| A2 | A | 01 | VISal Cux2, depth 0–200 µm, high SF (mouse vision), n=15, greater | obs −0.1159, p = 0.9062 |
| A3 | A | 04 | VISal Cux2, high SF fraction *(notebook default)* | obs −0.01525, p = 0.0026 |
| A4 | A | 04 | VISp Vip, boundary_density (mouse vision), n=10, less | obs 0.02157, p = 0.9729 |
| B1 | B | 00 + 01 ×2 | VISp Slc17a7, rms_contrast + high SF fraction | r = −0.2858; p ≤ 0.0001 and p ≤ 0.0001 |
| C1 | C | 02 | VISp Rorb vs VISp Cux2, rms_contrast *(published)* | obs 0.051515387504897925, p = 0.3784; context 0.0087 / 0.0001 |
| C2 | C | 02 | VISp Pvalb vs VISl Emx1, mean_luminance, n=30, greater | obs 0.02604, p = 0.4178 |
| C3 | C | 03 | VISp Sst vs VISp Vip, mean *(notebook default)* | obs 0.4166, p ≤ 0.0001 |
| C4 | C | 03 | VISp Sst vs VISp Vip, **best** (cell-level path), less | obs 0.007649, p = 0.5105 |
| D1 | D | 00 + 02 ×2 | VISp Rorb vs VISp Cux2, rms_contrast + homogeneity (mouse) | r = 0.2597; p = 0.3784 and p = 0.2500 |

For every case the suite compares:

| Quantity | Tolerance | Result |
|---|---|---|
| Scene groups and rankings | exact | identical |
| Experiment IDs and their order | exact | identical |
| Cells per experiment | exact | identical |
| Every per-experiment numeric column | ≤ 1e-12 | max \|diff\| = 0 |
| Cell-level values (notebook 03) | ≤ 1e-12 | max \|diff\| = 0 |
| Observed statistic | ≤ 1e-12 | max \|diff\| = 0 |
| p-value | exact | identical |
| All 10,000 null-distribution values | exact | identical |
| Notebook 00 *r* | ≤ 1e-12 | max \|diff\| = 0 |
| 3D activity values vs notebook 04 `group_scene_table` | ≤ 1e-12 | max \|diff\| = 0 |
| 3D normalised value = value / shared scale | ≤ 1e-12 | max \|diff\| = 0 |

Stimulus-to-response alignment is covered because scene IDs are compared exactly and the
response columns are indexed by scene ID. Group identifiers are covered by the exact experiment-ID
comparison.

## A deviation that validation caught and fixed

The backend in `artifacts.zip` ran notebook 02's "each group vs zero" context tests with the
user's alternative and re-seeded each test. Notebook 02 does something different:

```python
random.seed(2026)
paired_alternative = "two-sided"
p_value_group_1, ... = paired_permutation_test(group_1_differences, num_permutations, paired_alternative)
p_value_group_2, ... = paired_permutation_test(group_2_differences, num_permutations, paired_alternative)
```

The context tests are always two-sided and share one random stream. The published case could not
reveal the difference because group 2 sat at the p-value floor. Case C2 (alternative = greater)
did: notebook 0.0027 / 0.0070 vs backend 0.0008 / 0.0040.

**The fix (compatibility only, methodology unchanged).** `core.paired_permutation_test` gained an
optional `rng` argument. `service.group_difference` now runs both context tests two-sided from one
`random.Random(seed)` stream, in notebook order. All context p-values and null distributions now
match exactly.

## Intended differences from the notebooks

These are guards, and none of them changes a number the notebooks produce for valid input:

- Inputs the notebooks only warned about are refused. These include `number_of_scenes` > 59
  (overlapping groups), `edge_density_mouse` (identically 0), tied property values, overlapping
  custom scene groups, an empty group, a misspelled area or line, min depth > max depth, and
  `best` on matrix-backed data.
- A group with a single experiment is refused, because its p-value can only be 1.0 or 0.5.
- Two groups that share experiments are refused, because the independent test assumes independence.

## Lightweight mode

Without the 52 MB cell table, analyses run from the 211 × 118 experiment matrix:

- Notebooks 01, 02, 04 and 03-mean agree with exact mode to about 2e-16. The tests use a 1e-12
  tolerance and the published p-values are identical.
- `best` and the cell histogram are refused with an explanation, because a maximum is not linear.

Rebuilding `experiment_scene_matrix.csv` with `tools/build_assets.py` under the current pandas
version gives values within 1.8e-15 of the shipped file (last-digit summation-order differences).
The other three processed assets rebuild byte-identically.

## Re-running

```bash
python tests/scientific/validate_core.py --data-dir datasets/raw
python tests/scientific/test_notebooks_vs_backend.py --out docs/validation_results.json
python tests/api/test_api.py && NV_LIGHTWEIGHT=1 python tests/api/test_api.py
python tests/frontend/test_e2e.py --base-url http://127.0.0.1:8000     # server running
```
