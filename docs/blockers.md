# Remaining data and access blockers

## 1. MICrONS neuron reconstructions (6 Neuroglancer states): not resolved

**Status.** 0 of 6 resolved. No reconstruction meshes are included, and no stand-in geometry is
drawn.

**Cause.** The saved states (`global.daf-apis.com/nglstate/api/v1/<id>`) are not anonymously
readable. A request without a token redirects to a Google sign-in. The run recorded in
`public/models/neurons_manifest.json` was also blocked at that sign-in, and from this build
environment the host is unreachable.

**To resolve.**

1. Sign in at microns-explorer.org and create a CAVE token at
   `https://global.daf-apis.com/auth/api/v1/create_token`.
2. Run: `CAVE_TOKEN=... python tools/fetch_microns_neurons.py --out-dir public/models/neurons`
   - This needs `pip install cloud-volume trimesh`.
   - Alternatively, save the six states as JSON with `caveclient` and run with `--state-dir`.
3. The script writes one GLB per state plus a new `neurons_manifest.json`. The 3D panel already
   lists the six sources and their status. A loader for `status: "ok"` meshes is the remaining
   front-end step (see `tools/neuron_viewer.html` for a working per-mesh
   loader).

**Scientific limitation even after access.** MICrONS minnie65 cells come from a different mouse
and a different experiment than the Allen Brain Observatory Visual Coding cells analysed here.
They cannot be matched to any recorded cell and could only be shown labelled as **representative**
reconstructions. `cell_metadata.csv` has no CCF coordinates, so the recorded cells cannot be
placed individually in 3D either.

## 2. Response time series: not in the dataset

`scene_response_matrix_naturalscenes_mean.csv` holds one mean response per cell per scene. There
are no fluorescence traces, spike times or trial-by-trial data. As a result:

- the 3D encoding is **static per stimulus**, with no playback over time;
- the "play" control steps through stimuli in feature order and is labelled as such;
- calcium traces, rasters and peristimulus plots are not offered.

To add them, the Allen SDK `get_ophys_experiment_data(...).get_dff_traces()` for the 211
experiments, plus the natural-scenes stimulus table, would be needed. That is a new data pull and
new analyses outside the notebooks.

## 3. NeuroVision 2.0 HTML: not supplied

The visual reference named in the brief was not among the uploads. The 3.0 design follows the
written brief instead: dark navy, teal and purple accents, a persistent 3D panel and no
game mechanics.

## 4. Claude research engine: needs a server-side key

The grounded research assistant (questions, hypotheses, interpretations) works without any key.
The optional Claude phrasing is enabled by setting `ANTHROPIC_API_KEY` on the server. It is
covered by a mock-transport unit test but was **not exercised live**, because no key was available
in the build environment. The key is never sent to the browser.

## 5. Two-feature joint analysis: no notebook source

Configurations B and D run the per-feature notebook analyses plus notebook 00's correlation check.
A joint model or an interaction test would be a new analysis. It needs a documented method
decision before it is added.
