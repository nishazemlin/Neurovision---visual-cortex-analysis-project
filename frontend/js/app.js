// NeuroVision 3.0 - seven-stage research journey.
import { BrainViewer, IDENTITY } from './viewer.js';
import * as charts from './charts.js';
import { api } from './api.js';

const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const hex = n => '#' + n.toString(16).padStart(6, '0');
const GCOL = IDENTITY.map(hex);
const FCOL = ['#22b0a2', '#d08a2c'];
const STAGES = ['Neurons', 'Select groups', 'Image features', 'Research question', 'Hypothesis', 'Run experiment', 'Analyze & export'];
const STORE = 'nv3-state';

const CAT = {};            // catalogue from the API
let viewer = null, landingViewer = null, playTimer = null;

const fresh = () => ({
  stage: 1, neuronCount: null, groups: [], depth: [], featureCount: null, features: [],
  numberOfScenes: 20, analysisType: null, validation: null, questions: null, question: null,
  customQuestion: '', hypothesis: null, direction: 'two-sided', seed: 2026, numPermutations: 10000,
  runId: null, result: null, activity: null, interpretation: null, alpha: 0.05, selectedScene: null,
  engine: 'grounded', playFeature: null, areaFilter: 'all',
});
let S = fresh();

// ------------------------------------------------------------------ boot
async function boot() {
  const [health, neurons, features, stimuli, analyses, models] = await Promise.all([
    api.get('/api/health'), api.get('/api/neurons'), api.get('/api/features'),
    api.get('/api/stimuli'), api.get('/api/analyses'), api.get('/api/models')]);
  Object.assign(CAT, { health, neurons: neurons.neurons, neuronNote: neurons.note, features: features.features,
    maxScenes: features.max_number_of_scenes, stimuli: stimuli.stimuli, analyses, models });
  CAT.featureById = Object.fromEntries(CAT.features.map(f => [f.id, f]));
  CAT.groupById = Object.fromEntries(CAT.neurons.map(g => [g.id, g]));

  $('#landing-stats').innerHTML = [
    [health.n_cells.toLocaleString(), 'recorded cells'], [health.n_experiments, 'imaging experiments'],
    [CAT.neurons.length, 'neuron groups'], [health.n_scenes, 'natural scenes'],
    [CAT.features.filter(f => f.enabled).length, 'image features']].map(([b, s]) => `<div><b>${b}</b><span>${s}</span></div>`).join('');
  $('#mode-chip').textContent = `${health.mode} mode · v${health.version}`;
  $('#mode-chip').title = health.mode === 'exact' ? 'Cell-level table loaded: results are bit-identical to the notebooks'
    : 'Served from the experiment x scene matrix';

  landingViewer = new BrainViewer($('#landing-viewer'), { decorative: true });
  const saved = localStorage.getItem(STORE);
  if (saved) { $('#btn-resume').hidden = false; }
  $('#btn-begin').onclick = () => { S = fresh(); enterWorkspace(); };
  $('#btn-resume').onclick = () => { try { S = { ...fresh(), ...JSON.parse(saved) }; } catch { S = fresh(); } enterWorkspace(); };
  $('#btn-home').onclick = () => { stopPlay(); $('#workspace').hidden = true; $('#landing').hidden = false; refreshSaved(); };
  $('#btn-save').onclick = saveInvestigation;
  refreshSaved();
}

async function refreshSaved() {
  try {
    const { investigations } = await api.get('/api/investigations');
    $('#saved-list').innerHTML = investigations.length ? '<div class="section-label">Saved investigations</div>' +
      investigations.slice(0, 6).map(i => `<div class="item" data-id="${esc(i.id)}"><span>${esc(i.title)}</span><span style="color:var(--faint);font-family:var(--mono);font-size:11px">${esc(i.saved.slice(0, 16).replace('T', ' '))}</span></div>`).join('') : '';
    $('#saved-list').querySelectorAll('.item').forEach(el => el.onclick = async () => {
      const inv = await api.get('/api/investigations/' + el.dataset.id);
      S = { ...fresh(), ...inv.state }; enterWorkspace();
    });
  } catch { /* listing is optional */ }
}

function enterWorkspace() {
  $('#landing').hidden = true; $('#workspace').hidden = false;
  if (!viewer) { viewer = new BrainViewer($('#viewer-host')); bindViewerTools(); renderMicrons(); }
  viewer.ready.then(() => { syncViewer(); });
  if (S.runId && !S.result) reloadRun();
  go(S.stage);
}

function persist() {
  const { result, activity, ...rest } = S;  // results are re-fetched by id
  localStorage.setItem(STORE, JSON.stringify(rest));
}

// ------------------------------------------------------------------ navigation
function canEnter(k) {
  if (k <= 1) return true;
  if (k === 2) return !!S.neuronCount;
  if (k === 3) return S.groups.length === S.neuronCount;
  if (k === 4) return canEnter(3) && S.featureCount && S.features.length === S.featureCount && S.validation?.valid;
  if (k === 5) return canEnter(4) && !!(S.question || S.customQuestion.trim());
  if (k === 6) return canEnter(5) && !!S.hypothesis;
  if (k === 7) return !!S.result;
  return false;
}
function go(k) {
  if (!canEnter(k)) return;
  stopPlay(); S.stage = k; persist();
  $('#stepper').innerHTML = STAGES.map((t, i) => {
    const n = i + 1, cls = n === k ? 'active' : (canEnter(n + 1) || n < k) && n < k ? 'done' : '';
    return `<li class="${cls}"><button data-k="${n}" ${canEnter(n) ? '' : 'disabled'}><span class="n">${n}</span>${t}</button></li>`;
  }).join('');
  $('#stepper').querySelectorAll('button').forEach(b => b.onclick = () => go(+b.dataset.k));
  ({ 1: stage1, 2: stage2, 3: stage3, 4: stage4, 5: stage5, 6: stage6, 7: stage7 })[k]();
  renderStimuli(); syncViewer();
  $('#pane-center').scrollTop = 0;
}
const nav = (back, next, nextLabel = 'Continue', nextOk = true) => `<div class="nav-row">
  ${back ? `<button class="btn ghost" data-go="${back}">← Back</button>` : '<span></span>'}
  ${next ? `<button class="btn primary" data-go="${next}" ${nextOk ? '' : 'disabled'}>${nextLabel} →</button>` : ''}</div>`;
function bindNav(root = document) { root.querySelectorAll('[data-go]').forEach(b => b.onclick = () => go(+b.dataset.go)); }
const setMain = html => { $('#stage-main').innerHTML = `<div class="fade-in">${html}</div>`; bindNav($('#stage-main')); };
const setLeft = html => { $('#stage-controls').innerHTML = html; bindNav($('#stage-controls')); };

function invalidateFrom(stage) {
  if (stage <= 3) { S.validation = null; S.questions = null; S.question = null; S.analysisType = null; }
  if (stage <= 5) { S.hypothesis = null; }
  S.runId = null; S.result = null; S.activity = null; S.interpretation = null;
}

// ------------------------------------------------------------------ stage 1
function stage1() {
  setLeft(`<div class="section-label">Stage 1</div><h3>How many neuron groups?</h3>
    <p class="stage-sub" style="font-size:13px">${esc(CAT.neuronNote)}</p>`);
  setMain(`<h2 class="stage-title">Investigate one neuron group, or compare two?</h2>
    <p class="stage-sub">A neuron group is every recorded cell of one Cre line in one visual area. Each imaging experiment
    contributes one value to every test, as in the source notebooks.</p>
    <div class="choice-grid">
      <button class="choice ${S.neuronCount === 1 ? 'selected' : ''}" data-n="1"><div class="glyph"><i></i></div>
        <h3>One neuron group</h3><p>How does one population's response depend on image features? (Notebooks 01, 04.)</p></button>
      <button class="choice ${S.neuronCount === 2 ? 'selected' : ''}" data-n="2"><div class="glyph"><i></i><i class="b"></i></div>
        <h3>Two neuron groups</h3><p>Do two populations differ in their feature sensitivity or overall response? (Notebooks 02, 03.)</p></button>
    </div>${nav(null, 2, 'Choose groups', !!S.neuronCount)}`);
  document.querySelectorAll('.choice').forEach(b => b.onclick = () => {
    const n = +b.dataset.n; if (S.neuronCount !== n) { S.neuronCount = n; S.groups = S.groups.slice(0, n); S.depth = S.depth.slice(0, n); invalidateFrom(2); }
    syncViewer(); stage1(); persist();
  });
}

// ------------------------------------------------------------------ stage 2
function stage2() {
  const areas = ['all', 'VISp', 'VISl', 'VISal'];
  const list = CAT.neurons.filter(g => S.areaFilter === 'all' || g.area === S.areaFilter);
  setMain(`<h2 class="stage-title">Select ${S.neuronCount === 1 ? 'a neuron group' : 'two neuron groups'}</h2>
    <p class="stage-sub">The 19 area × Cre-line combinations that contain recordings. ${S.neuronCount === 2 ? 'The first pick is group A (teal), the second group B (purple).' : ''}
    Groups with a single experiment cannot be tested and are disabled.</p>
    <div class="area-filter">${areas.map(a => `<button class="pill ${S.areaFilter === a ? 'on' : ''}" data-a="${a}">${a === 'all' ? 'All areas' : a}</button>`).join('')}</div>
    <div class="group-grid">${list.map(g => {
      const idx = S.groups.indexOf(g.id); const off = g.n_experiments < 2;
      return `<button class="gcard ${idx >= 0 ? 'sel-' + idx : ''}" data-id="${esc(g.id)}" ${off ? 'disabled title="Only one experiment: no test is possible"' : ''}>
        ${idx >= 0 ? `<span class="tag ${idx ? 'b' : 'a'}">${idx ? 'B' : 'A'}</span>` : ''}
        <div class="area">${esc(g.area)} · ${esc(g.area_name)}</div><div class="cre">${esc(g.cre_line)}</div>
        <div class="meta"><span><b>${g.n_experiments}</b> exp</span><span><b>${g.n_cells.toLocaleString()}</b> cells</span><span>${esc(g.cell_class)}</span></div>
        <div class="meta" style="margin-top:4px"><span>${esc(g.indicators.join(', '))}</span>${g.small_group ? '<span class="badge">small group</span>' : ''}</div></button>`;
    }).join('')}</div>${nav(1, 3, 'Choose features', canEnter(3))}`);
  document.querySelectorAll('.pill').forEach(b => b.onclick = () => { S.areaFilter = b.dataset.a; stage2(); });
  document.querySelectorAll('.gcard').forEach(b => b.onclick = () => {
    const id = b.dataset.id; const i = S.groups.indexOf(id);
    if (i >= 0) { S.groups.splice(i, 1); S.depth.splice(i, 1); }
    else if (S.groups.length < S.neuronCount) { S.groups.push(id); S.depth.push({ min: 0, max: 1000 }); }
    else { S.groups[S.neuronCount - 1] = id; S.depth[S.neuronCount - 1] = { min: 0, max: 1000 }; }
    invalidateFrom(2); persist(); stage2(); renderGroupDetails(); syncViewer();
  });
  renderGroupDetails();
}
function renderGroupDetails() {
  if (!S.groups.length) { setLeft(`<div class="section-label">Stage 2</div><p class="stage-sub" style="font-size:13px">Pick from the cards. The selected area lights up in the 3D explorer (selection highlight, not activity).</p>`); return; }
  setLeft(`<div class="section-label">Stage 2 · selected</div>` + S.groups.map((gid, i) => {
    const g = CAT.groupById[gid]; const depths = Object.keys(g.depths_um).map(Number).sort((a, b) => a - b);
    const d = S.depth[i] || { min: 0, max: 1000 };
    const opt = (v, sel) => `<option value="${v}" ${v === sel ? 'selected' : ''}>${v === 0 ? 'any' : v === 1000 ? 'any' : v + ' µm'}</option>`;
    return `<div class="card" style="border-color:${GCOL[i]}"><h3 style="color:${GCOL[i]}">${i ? 'B' : 'A'} · ${esc(g.area)} ${esc(g.cre_line)}</h3>
      <dl class="kv"><dt>Experiments</dt><dd>${g.n_experiments}</dd><dt>Cells</dt><dd>${g.n_cells.toLocaleString()}</dd>
      <dt>Depths (µm: exps)</dt><dd>${Object.entries(g.depths_um).map(([k, v]) => `${k}:${v}`).join(' ')}</dd>
      <dt>Reporter</dt><dd>${esc(g.reporter_lines.join(', '))}</dd><dt>Containers</dt><dd>${g.experiment_container_ids.length}</dd>
      <dt>Session</dt><dd>${esc(g.session_type)}</dd></dl>
      <div class="row" style="margin-top:8px"><div class="field"><label>Min depth</label><select data-i="${i}" data-k="min">${[0, ...depths].map(v => opt(v, d.min)).join('')}</select></div>
      <div class="field"><label>Max depth</label><select data-i="${i}" data-k="max">${[...depths, 1000].map(v => opt(v, d.max)).join('')}</select></div></div>
      <div style="font-size:11px;color:var(--faint)">3D: ${esc(g.model.label)} — not the recorded cells.</div></div>`;
  }).join(''));
  document.querySelectorAll('#stage-controls select').forEach(s => s.onchange = () => {
    S.depth[+s.dataset.i][s.dataset.k] = +s.value; invalidateFrom(2); persist(); });
}

// ------------------------------------------------------------------ stage 3
function stage3() {
  const fc = S.featureCount;
  setLeft(`<div class="section-label">Stage 3</div><h3>Image features</h3>
    <div class="field" style="margin-top:10px"><label>How many features?</label>
      <div class="seg"><button data-fc="1" class="${fc === 1 ? 'on' : ''}">One feature</button><button data-fc="2" class="${fc === 2 ? 'on' : ''}">Two features</button></div></div>
    <div class="field"><label>Scenes per low/high group: <b id="nsv">${S.numberOfScenes}</b> of 118</label>
      <input type="range" id="nscenes" min="1" max="${CAT.maxScenes}" value="${S.numberOfScenes}">
      <span style="font-size:11px;color:var(--faint)">Capped at ${CAT.maxScenes} so the low and high groups never share a scene.</span></div>
    <div id="analysis-choice"></div><div id="validation"></div>`);
  document.querySelectorAll('[data-fc]').forEach(b => b.onclick = () => {
    const n = +b.dataset.fc; if (S.featureCount !== n) { S.featureCount = n; S.features = S.features.slice(0, n); invalidateFrom(3); } stage3(); });
  $('#nscenes').oninput = e => { $('#nsv').textContent = e.target.value; };
  $('#nscenes').onchange = e => { S.numberOfScenes = +e.target.value; invalidateFrom(3); validateNow(); renderStimuli(); };

  const orig = CAT.features.filter(f => !f.use_mouse_vision), mouse = CAT.features.filter(f => f.use_mouse_vision);
  const card = f => { const i = S.features.indexOf(f.id);
    return `<button class="fcard ${i >= 0 ? 'sel-' + i : ''}" data-f="${esc(f.id)}" ${f.enabled && fc ? '' : 'disabled'} title="${esc(f.disabled_reason || f.description)}">
      <div class="t">${i >= 0 ? `<span style="color:${FCOL[i]}">${i ? 'B' : 'A'} · </span>` : ''}${esc(f.label)}</div><div class="d">${esc(f.disabled_reason || f.description)}</div><code>${esc(f.id)}</code></button>`; };
  setMain(`<h2 class="stage-title">Which image feature${fc === 2 ? 's' : ''}?</h2>
    <p class="stage-sub">Properties of the 118 natural scenes, measured in notebook 00. ${fc ? '' : '<b>Choose one or two features on the left first.</b>'}
    ${fc === 2 ? 'With two features the analysis runs once per feature and reports how the features are related (notebook 00); natural images do not vary features independently.' : ''}</p>
    <div class="section-label">Original images</div><div class="feature-list">${orig.map(card).join('')}</div>
    <div class="section-label">Mouse vision (blurred to 0.5 cycles/degree)</div><div class="feature-list">${mouse.map(card).join('')}</div>
    <div class="charts" style="margin-top:16px" id="feature-preview"></div>
    ${nav(2, 4, 'Research questions', canEnter(4))}`);
  document.querySelectorAll('.fcard').forEach(b => b.onclick = () => {
    const id = b.dataset.f, i = S.features.indexOf(id);
    if (i >= 0) S.features.splice(i, 1); else if (S.features.length < fc) S.features.push(id); else S.features[fc - 1] = id;
    invalidateFrom(3); persist(); stage3();
  });
  featurePreview(); validateNow();
}
function featurePreview() {
  const host = $('#feature-preview'); if (!host || !S.features.length) return;
  const ids = CAT.stimuli.map(s => s.scene_id);
  if (S.features.length === 1) {
    host.innerHTML = '<div class="chart wide" id="fp1"></div>';
    const f = S.features[0]; const x = CAT.stimuli.map(s => s.properties[f]);
    Plotly.react($('#fp1'), [{ type: 'histogram', x, nbinsx: 20, marker: { color: FCOL[0], line: { color: '#0c1322', width: 1 } } }],
      { title: { text: `Distribution of ${CAT.featureById[f].label} across 118 images (notebook 00)`, font: { size: 13, color: '#e4e9f3' }, x: .02 },
        paper_bgcolor: '#0c1322', plot_bgcolor: '#0c1322', font: { color: '#8d9ab3', size: 11 }, margin: { l: 50, r: 10, t: 40, b: 44 },
        xaxis: { title: { text: f }, gridcolor: '#1c263b' }, yaxis: { title: { text: 'Number of images' }, gridcolor: '#1c263b' } }, { displaylogo: false, responsive: true });
  } else if (S.features.length === 2) {
    host.innerHTML = '<div class="chart wide" id="fp2"></div>';
    const [a, b] = S.features; const x = CAT.stimuli.map(s => s.properties[a]), y = CAT.stimuli.map(s => s.properties[b]);
    const r = pearson(x, y);
    charts.featureScatter($('#fp2'), { scatter: { x, y, scene_id: ids }, pearson_r: r, n_images: x.length },
      CAT.featureById[a].label, CAT.featureById[b].label, S.selectedScene, s => selectScene(s));
  }
}
function pearson(x, y) { // preview only; the run uses the backend's np.corrcoef value
  const mx = charts.mean(x), my = charts.mean(y); let sxy = 0, sx = 0, sy = 0;
  x.forEach((v, i) => { sxy += (v - mx) * (y[i] - my); sx += (v - mx) ** 2; sy += (y[i] - my) ** 2; });
  return sxy / Math.sqrt(sx * sy);
}
function configPayload(extra = {}) {
  return { neuronCount: S.neuronCount, selectedNeuronIds: S.groups, featureCount: S.featureCount, selectedFeatures: S.features,
    analysisType: S.analysisType, depthRanges: S.depth,
    parameters: { numberOfScenes: S.numberOfScenes, alternative: S.hypothesis?.alternative || S.direction,
      seed: S.seed, numPermutations: S.numPermutations }, ...extra };
}
async function validateNow() {
  const host = $('#validation'); if (!host) return;
  if (!S.featureCount || S.features.length !== S.featureCount) { host.innerHTML = ''; renderAnalysisChoice(); return; }
  host.innerHTML = '<div class="notice info"><span class="spinner"></span>Checking configuration…</div>';
  try {
    S.validation = await api.post('/api/experiments/validate', configPayload());
    if (!S.analysisType) S.analysisType = S.validation.analysisType;
  } catch (e) { S.validation = { valid: false, errors: [e.message], warnings: [], limitations: [] }; }
  persist(); renderValidation(); renderAnalysisChoice();
  const nb = $('#stage-main [data-go="4"]'); if (nb) nb.disabled = !canEnter(4);
}
function renderValidation() {
  const v = S.validation; const host = $('#validation'); if (!host || !v) return;
  host.innerHTML = (v.valid ? `<div class="notice ok"><b>Configuration ${esc(v.configuration)}</b> · ${esc(v.configuration_label)}<br>
      <span style="font-size:12px;color:var(--muted)">Sessions: ${v.recordingSessionIds.map(s => s.length + ' experiments').join(' / ')}</span></div>` :
      `<div class="notice err"><b>Cannot run</b><ul>${v.errors.map(e => `<li>${esc(e)}</li>`).join('')}</ul></div>`) +
    (v.warnings.length ? `<div class="notice warn"><b>Warnings</b><ul>${v.warnings.map(e => `<li>${esc(e)}</li>`).join('')}</ul></div>` : '') +
    (v.limitations.length ? `<details class="notice info"><summary><b>Limitations</b> (${v.limitations.length})</summary><ul>${v.limitations.map(e => `<li>${esc(e)}</li>`).join('')}</ul></details>` : '');
}
function renderAnalysisChoice() {
  const host = $('#analysis-choice'); if (!host) return;
  const v = S.validation; if (!v?.configuration) { host.innerHTML = ''; return; }
  const cfg = CAT.analyses.configurations[v.configuration];
  host.innerHTML = `<div class="field"><label>Analysis workflow</label><select id="atype">${Object.entries(cfg.analysis_types).map(([k, t]) =>
    `<option value="${k}" ${k === S.analysisType ? 'selected' : ''}>${esc(CAT.analyses.workflows[k].title)} — ${t.steps.map(s => s.source_notebook.slice(0, 2)).join(' + ')}</option>`).join('')}</select></div>`;
  $('#atype').onchange = e => { S.analysisType = e.target.value; invalidateFrom(4); S.analysisType = e.target.value; validateNow(); };
}

// ------------------------------------------------------------------ stage 4
async function stage4() {
  setLeft(`<div class="section-label">Stage 4</div><h3>Research question</h3>
    <p class="stage-sub" style="font-size:13px">Questions are generated from your configuration, the analysis registry and the dataset metadata — only questions the notebook analyses can answer.</p>
    ${CAT.health.claude_engine_available ? `<label style="font-size:12px"><input type="checkbox" id="use-claude" ${S.engine === 'claude' ? 'checked' : ''}> Also ask Claude to phrase suggestions</label>` : `<div class="notice info" style="font-size:12px">Claude engine off: set <code>ANTHROPIC_API_KEY</code> on the server to enable it. The grounded engine is used.</div>`}`);
  $('#use-claude') && ($('#use-claude').onchange = e => { S.engine = e.target.checked ? 'claude' : 'grounded'; S.questions = null; stage4(); });
  setMain(`<h2 class="stage-title">What will you ask?</h2><p class="stage-sub">Pick a question or write your own. The question decides which workflow runs.</p>
    <div id="qs"><div class="notice info"><span class="spinner"></span>Generating questions…</div></div>
    <div class="field" style="margin-top:12px"><label>Or write your own question (uses the workflow selected in stage 3: <b>${esc(S.analysisType)}</b>)</label>
      <textarea id="custom-q" placeholder="e.g. Do layer 4 neurons in VISp respond more to high-contrast scenes?">${esc(S.customQuestion)}</textarea></div>
    ${nav(3, 5, 'Formulate hypothesis', canEnter(5))}`);
  $('#custom-q').oninput = e => { S.customQuestion = e.target.value; if (e.target.value.trim()) S.question = null; persist();
    document.querySelectorAll('.q-card').forEach(c => c.classList.remove('selected')); $('#stage-main [data-go="5"]').disabled = !canEnter(5); };
  if (!S.questions) {
    try { S.questions = await api.post('/api/research/questions', { configuration: configPayload(), engine: S.engine }); }
    catch (e) { $('#qs').innerHTML = `<div class="notice err">${esc(e.message)}</div>`; return; }
    persist();
  }
  const Q = S.questions;
  $('#qs').innerHTML = Q.questions.map((q, i) => `<div class="q-card ${S.question?.question === q.question ? 'selected' : ''}" data-i="${i}">
      <div class="q">${esc(q.question)}</div><div class="why">${esc(q.rationale)}</div>
      <div class="src">${esc(q.source_notebook)} · workflow ${esc(q.analysisType)} · unit: ${esc(q.unit_of_analysis)} · n = ${q.n_experiments.join(' / ')} experiments</div></div>`).join('') +
    (Q.claude?.text ? `<div class="card"><h3>Claude's phrasing</h3><div class="src">engine: claude · grounded on the registry and configuration</div><p style="white-space:pre-wrap;margin:0">${esc(Q.claude.text)}</p></div>` : '') +
    (Q.claude?.error ? `<div class="notice err">Claude request failed: ${esc(Q.claude.error)}</div>` : '');
  document.querySelectorAll('.q-card').forEach(c => c.onclick = () => {
    const q = Q.questions[+c.dataset.i]; S.question = q; S.customQuestion = '';
    if (q.analysisType !== S.analysisType) { S.analysisType = q.analysisType; S.hypothesis = null; }
    persist(); stage4();
  });
}

// ------------------------------------------------------------------ stage 5
async function stage5() {
  const qtext = S.question?.question || S.customQuestion;
  const altHelp = { image_effect: '“greater” = high-feature images give larger responses than low', driving_images: '“greater” = top-driving images have a higher feature value',
    group_difference: '“greater” = group B’s effect is larger than group A’s', overall_response: '“greater” = group B responds more overall' }[S.analysisType] || '';
  setLeft(`<div class="section-label">Stage 5</div><h3>Hypothesis & test settings</h3>
    <div class="field" style="margin-top:10px"><label>Predicted direction</label><div class="seg">${['greater', 'less', 'two-sided'].map(d =>
      `<button data-d="${d}" class="${S.direction === d ? 'on' : ''}">${d}</button>`).join('')}</div><span style="font-size:11px;color:var(--faint)">${esc(altHelp)}</span></div>
    <div class="row"><div class="field"><label>Seed</label><input type="number" id="seed" value="${S.seed}"></div>
    <div class="field"><label>Permutations</label><input type="number" id="nperm" min="100" max="200000" step="1000" value="${S.numPermutations}"></div></div>
    <button class="btn" id="gen-h">Generate hypothesis</button>`);
  document.querySelectorAll('[data-d]').forEach(b => b.onclick = () => { S.direction = b.dataset.d; S.hypothesis = null; S.result = null; stage5(); genHyp(); });
  $('#seed').onchange = e => { S.seed = +e.target.value; S.result = null; persist(); };
  $('#nperm').onchange = e => { S.numPermutations = Math.max(1, Math.min(200000, +e.target.value)); S.result = null; persist(); };
  $('#gen-h').onclick = genHyp;
  setMain(`<h2 class="stage-title">Formulate a testable hypothesis</h2>
    <p class="stage-sub"><b>Question:</b> ${esc(qtext)}</p><div id="hyp"></div>${nav(4, 6, 'Run experiment', canEnter(6))}`);
  if (!S.hypothesis) await genHyp(); else renderHyp();
}
async function genHyp() {
  $('#hyp').innerHTML = '<div class="notice info"><span class="spinner"></span>Drafting hypothesis…</div>';
  try {
    const h = await api.post('/api/research/hypothesis', { configuration: configPayload({ parameters: { numberOfScenes: S.numberOfScenes } }),
      question: S.question?.question || S.customQuestion, direction: S.direction, engine: S.engine });
    S.hypothesis = h; persist(); renderHyp();
  } catch (e) { $('#hyp').innerHTML = `<div class="notice err">${esc(e.message)}</div>`; }
}
function renderHyp() {
  const h = S.hypothesis; const ta = (k, v, rows = 3) => `<div class="field"><label>${k}</label><textarea data-k="${k}" rows="${rows}">${esc(Array.isArray(v) ? v.join('\n') : v)}</textarea></div>`;
  $('#hyp').innerHTML = `<div class="card">
    ${ta('Hypothesis (H1)', h.hypotheses)}${ta('Null hypothesis (H0)', h.null_hypotheses)}
    <div class="compare">${ta('Independent variable(s)', h.independent_variables, 2)}${ta('Dependent variable', h.dependent_variable, 2)}</div>
    ${ta('Controlled variables', h.controlled_variables, 3)}${ta('Predictions', h.predictions)}
    <dl class="kv"><dt>Test</dt><dd>${esc(h.test)}</dd><dt>Alternative</dt><dd>${esc(h.alternative)}</dd><dt>Unit of analysis</dt><dd>${esc(h.unit_of_analysis)}</dd></dl>
    ${h.caveats.length ? `<div class="notice warn" style="margin-top:10px"><ul>${h.caveats.map(c => `<li>${esc(c)}</li>`).join('')}</ul></div>` : ''}
    ${h.claude?.text ? `<div class="notice info"><b>Claude's rewording</b><p style="white-space:pre-wrap;margin:4px 0 0">${esc(h.claude.text)}</p></div>` : ''}</div>`;
  const map = { 'Hypothesis (H1)': 'hypotheses', 'Null hypothesis (H0)': 'null_hypotheses', 'Independent variable(s)': 'independent_variables',
    'Dependent variable': 'dependent_variable', 'Controlled variables': 'controlled_variables', Predictions: 'predictions' };
  document.querySelectorAll('#hyp textarea').forEach(t => t.oninput = () => {
    const key = map[t.dataset.k]; S.hypothesis[key] = key === 'dependent_variable' ? t.value : t.value.split('\n').filter(Boolean); persist(); });
  const nb = $('#stage-main [data-go="6"]'); if (nb) nb.disabled = !canEnter(6);
}

// ------------------------------------------------------------------ stage 6
async function stage6() {
  setLeft(`<div class="section-label">Stage 6</div><h3>Run</h3>
    <dl class="kv" style="margin:10px 0"><dt>Configuration</dt><dd>${esc(S.validation?.configuration)} · ${esc(S.analysisType)}</dd>
      <dt>Groups</dt><dd>${S.groups.map(g => esc(g.replace('--', ' '))).join(' vs ')}</dd>
      <dt>Features</dt><dd>${S.features.map(esc).join(', ')}</dd><dt>Alternative</dt><dd>${esc(S.hypothesis?.alternative)}</dd>
      <dt>n scenes</dt><dd>${S.numberOfScenes}</dd><dt>Seed · perms</dt><dd>${S.seed} · ${S.numPermutations.toLocaleString()}</dd></dl>
    <button class="btn primary" id="run" style="width:100%">${S.result ? 'Re-run experiment' : 'Run experiment'}</button>`);
  $('#run').onclick = runExperiment;
  if (!S.result) { setMain(`<h2 class="stage-title">Run the experiment</h2><p class="stage-sub">This executes the notebook-derived pipeline on the server and returns the actual statistics, the per-experiment tables and the per-scene responses used for the 3D encoding.</p>
    <div class="notice info">Ready. Press <b>Run experiment</b>.</div>${nav(5, null)}`); return; }
  renderResults();
}
async function runExperiment() {
  $('#run').disabled = true; $('#run').innerHTML = '<span class="spinner"></span>Running…';
  try {
    const r = await api.post('/api/experiments/run', configPayload());
    S.runId = r.id; S.result = r.result; S.activity = await api.get(`/api/experiments/${r.id}/activity`);
    S.interpretation = null; S.playFeature = S.features[0];
    if (S.selectedScene == null) S.selectedScene = strongestScene();
    persist(); toast('Experiment complete · id ' + r.id); stage6(); syncViewer();
  } catch (e) { toast('Run failed: ' + e.message); $('#run').disabled = false; $('#run').textContent = 'Run experiment'; }
}
async function reloadRun() {
  try { const r = await api.get(`/api/experiments/${S.runId}/results`); S.result = r.result;
    S.activity = await api.get(`/api/experiments/${S.runId}/activity`); go(S.stage); syncViewer(); }
  catch { S.runId = null; }
}
function strongestScene() { const v = S.activity.groups[0].values; return S.activity.scene_ids[v.indexOf(Math.max(...v))]; }

function renderResults() {
  const R = S.result; const fl = f => CAT.featureById[f]?.label || f;
  const blocks = R.components.map((c, i) => componentBlock(c, i, fl)).join('');
  setMain(`<h2 class="stage-title">Results · configuration ${esc(R.configuration)}</h2>
    <p class="stage-sub">${esc(R.configuration_label)} · run <code>${esc(S.runId)}</code> · ${esc(R.mode)} mode. Click any scene in a chart to show it, update the other charts and set the 3D illumination.</p>
    ${R.notes.map(n => `<div class="notice warn">${esc(n)}</div>`).join('')}
    ${blocks}
    <details class="notice info"><summary><b>Warnings & limitations</b></summary><ul>${[...R.warnings, ...R.limitations].map(w => `<li>${esc(w)}</li>`).join('')}</ul></details>
    ${nav(5, 7, 'Analyze & export')}`);
  R.components.forEach((c, i) => drawComponent(c, i, fl));
  document.querySelectorAll('.show-table').forEach(b => b.onclick = () => { const t = $('#' + b.dataset.t); t.hidden = !t.hidden; });
}
function statBox(k, v, small = '') { return `<div class="stat"><div class="k">${k}</div><div class="v">${v} <small>${small}</small></div></div>`; }
function componentBlock(c, i, fl) {
  if (c.workflow === 'feature_relationship') {
    const o = c.low_high_overlap;
    return `<div class="card"><h3>Feature relationship · ${esc(fl(c.feature_a))} vs ${esc(fl(c.feature_b))}</h3><div class="src">${esc(c.notebook)} · Part 4 “Are two image properties related?” · np.corrcoef</div>
      <div class="stat-row">${statBox('Pearson r', c.pearson_r.toFixed(3))}${statBox('High A ∩ High B', o.high_a_and_high_b, 'of ' + o.number_of_scenes)}${statBox('Low A ∩ Low B', o.low_a_and_low_b, 'of ' + o.number_of_scenes)}${statBox('High A ∩ Low B', o.high_a_and_low_b)}</div>
      <p style="margin:0 0 10px;color:var(--muted)">${esc(c.interpretation)}</p><div class="charts"><div class="chart wide" id="c${i}a"></div></div></div>`;
  }
  const title = { image_effect: 'Image effect · high vs low', driving_images: 'Which images drive the group', group_difference: 'Group difference in image effect', overall_response: 'Overall response' }[c.workflow];
  const n = c.group ? c.group.n_experiments : `${c.group_1.summary.n_experiments} / ${c.group_2.summary.n_experiments}`;
  const cells = c.group ? c.group.n_cells.toLocaleString() : `${c.group_1.summary.n_cells.toLocaleString()} / ${c.group_2.summary.n_cells.toLocaleString()}`;
  const extra = c.n_positive_differences != null ? statBox('Positive', `${c.n_positive_differences}`, `of ${c.group.n_experiments}`)
    : c.paired_tests ? statBox('Each vs 0 (context)', `${c.paired_tests.group_1.p_value_label.replace('p ', '')} / ${c.paired_tests.group_2.p_value_label.replace('p ', '')}`) : '';
  const charts_ = { image_effect: ['a', 'b', 'c'], driving_images: ['a', 'b', 'c'], group_difference: ['a', 'b', 'c'], overall_response: ['a', 'b', 'c'] }[c.workflow];
  return `<div class="card"><h3>${title}${c.feature ? ' · ' + esc(fl(c.feature)) : ''}</h3>
    <div class="src">${esc(c.notebook)} · ${esc(c.test.replace('_', ' '))} · ${esc(c.alternative)} · ${c.num_permutations.toLocaleString()} permutations · seed ${c.seed}</div>
    <div class="stat-row">${statBox('Observed', charts.fmt(c.observed))}${statBox('p-value', c.p_value_label.replace('p ', ''))}${statBox('Experiments', n)}${statBox('Cells', cells)}${extra}</div>
    ${(c.warnings || []).length ? `<div class="notice warn" style="font-size:12px"><ul>${[...new Set(c.warnings)].map(w => `<li>${esc(w)}</li>`).join('')}</ul></div>` : ''}
    <div class="charts">${charts_.map((k, j) => `<div class="chart ${j === 2 && c.workflow !== 'overall_response' ? 'wide' : ''}" id="c${i}${k}"></div>`).join('')}</div>
    <button class="btn ghost sm show-table" data-t="t${i}" style="margin-top:8px">Show data table</button><div id="t${i}" hidden>${componentTable(c)}</div></div>`;
}
function componentTable(c) {
  if (c.experiments) return charts.table(c.experiments, Object.keys(c.experiments[0]));
  const rows = []; ['group_1', 'group_2'].forEach(g => c[g].experiments.forEach(r => rows.push({ group: c[g].summary.group_name, ...r })));
  return charts.table(rows, Object.keys(rows[0]));
}
function sceneGroupsFor(c) {
  if (c.scenes) return { low: c.scenes.low_scene_ids, high: c.scenes.high_scene_ids };
  if (c.workflow === 'driving_images') return { low: c.bottom_scene_ids, high: c.top_scene_ids };
  return S.activity.feature_splits[c.feature] ? { low: S.activity.feature_splits[c.feature].low_scene_ids, high: S.activity.feature_splits[c.feature].high_scene_ids } : { low: [], high: [] };
}
function frData(feature, c) {
  const A = S.activity; const props = Object.fromEntries(CAT.stimuli.map(s => [s.scene_id, s.properties[feature]]));
  const sg = sceneGroupsFor(c);
  return { x: A.scene_ids.map(s => props[s]), sceneIds: A.scene_ids, low: sg.low, high: sg.high, selected: S.selectedScene,
    featureLabel: CAT.featureById[feature]?.label || feature, groups: A.groups.map((g, i) => ({ label: g.label, values: g.values, color: GCOL[i] })) };
}
function drawComponent(c, i, fl) {
  const el = k => $(`#c${i}${k}`); const pick = s => selectScene(s);
  if (c.workflow === 'feature_relationship') { charts.featureScatter(el('a'), c, fl(c.feature_a), fl(c.feature_b), S.selectedScene, pick); return; }
  if (c.workflow === 'image_effect') {
    charts.pairedExperiments(el('a'), c.experiments, 'low_group_mean', 'high_group_mean', `Low ${fl(c.feature)}`, `High ${fl(c.feature)}`, 'Mean response per experiment', 'Mean response (one value per experiment)', GCOL[0]);
    charts.nullDistribution(el('b'), c, 'Mean difference, high minus low (shuffled)');
    charts.featureResponse(el('c'), frData(c.feature, c), pick);
  } else if (c.workflow === 'driving_images') {
    charts.pairedExperiments(el('a'), c.experiments, 'bottom_scenes_property', 'top_scenes_property', 'Bottom scenes', 'Top scenes', `Average ${fl(c.feature)} of each experiment's scenes`, `Average ${c.property_column}`, GCOL[0]);
    charts.nullDistribution(el('b'), c, 'Mean difference, top minus bottom (shuffled)');
    charts.sceneRanking(el('c'), c.group_scene_ranking, c.top_scene_ids, c.bottom_scene_ids, S.selectedScene, pick);
  } else if (c.workflow === 'group_difference') {
    charts.strip(el('a'), ['group_1', 'group_2'].map((g, j) => ({ name: c[g].summary.group_name, color: GCOL[j],
      values: c[g].experiments.map(r => r.difference_mean), ids: c[g].experiments.map(r => r.ophys_experiment_id) })), `High minus low response · ${fl(c.feature)}`, 'High minus low response');
    charts.nullDistribution(el('b'), c, 'Group 2 minus group 1 (shuffled)');
    charts.featureResponse(el('c'), frData(c.feature, c), pick);
  } else if (c.workflow === 'overall_response') {
    charts.strip(el('a'), ['group_1', 'group_2'].map((g, j) => ({ name: c[g].summary.group_name, color: GCOL[j],
      values: c[g].experiments.map(r => r.experiment_response), ids: c[g].experiments.map(r => r.ophys_experiment_id) })), `Experiment-level ${c.response_measure} response`, `${c.response_measure} response (${c.n_scenes_used} scenes)`, false);
    charts.nullDistribution(el('b'), c, 'Group 2 minus group 1 (shuffled)');
    if (c.cell_values) charts.twoHistograms(el('c'), c.cell_values.group_1, c.cell_values.group_2, c.group_1.summary.group_name, c.group_2.summary.group_name, `${c.response_measure} response per cell`);
    else el('c').innerHTML = '<div class="notice info" style="margin:12px">Cell-level histogram needs the cell-level table (exact mode).</div>';
  }
}
function redrawSceneCharts() {
  if (S.stage !== 6 || !S.result) return; const fl = f => CAT.featureById[f]?.label || f;
  S.result.components.forEach((c, i) => {
    if (c.workflow === 'feature_relationship') charts.featureScatter($(`#c${i}a`), c, fl(c.feature_a), fl(c.feature_b), S.selectedScene, s => selectScene(s));
    else if (c.workflow === 'image_effect' || c.workflow === 'group_difference') charts.featureResponse($(`#c${i}c`), frData(c.feature, c), s => selectScene(s));
    else if (c.workflow === 'driving_images') charts.sceneRanking($(`#c${i}c`), c.group_scene_ranking, c.top_scene_ids, c.bottom_scene_ids, S.selectedScene, s => selectScene(s));
  });
}

// ------------------------------------------------------------------ stage 7
async function stage7() {
  setLeft(`<div class="section-label">Stage 7</div><h3>Interpret & export</h3>
    <div class="field" style="margin-top:10px"><label>Significance threshold α (your choice)</label><input type="number" id="alpha" step="0.01" min="0.001" max="0.5" value="${S.alpha}"></div>
    <button class="btn" id="interp" style="width:100%;margin-bottom:8px">Interpret results</button>
    <div class="section-label">Export</div>
    <button class="btn" id="ex-md" style="width:100%;margin-bottom:6px">Research report (.md)</button>
    <button class="btn" id="ex-json" style="width:100%;margin-bottom:6px">Full results (.json)</button>
    <button class="btn" id="ex-png" style="width:100%;margin-bottom:6px">3D view snapshot (.png)</button>
    <button class="btn ghost" id="ex-print" style="width:100%;margin-bottom:6px">Print / save as PDF</button>
    <button class="btn ghost" id="ex-save" style="width:100%">Save investigation</button>`);
  $('#alpha').onchange = e => { S.alpha = Math.min(0.5, Math.max(0.001, +e.target.value)); S.interpretation = null; persist(); };
  $('#interp').onclick = interpret; $('#ex-md').onclick = () => exportReport('md'); $('#ex-json').onclick = () => exportReport('json');
  $('#ex-png').onclick = () => viewer.snapshot().forEach((u, i) => download(u, `neurovision_${S.runId}_3d_${'AB'[i]}.png`, true));
  $('#ex-print').onclick = () => window.print(); $('#ex-save').onclick = saveInvestigation;
  const h = S.hypothesis, facts = S.result.components.filter(c => 'p_value' in c);
  setMain(`<h2 class="stage-title">Hypothesis vs results</h2><p class="stage-sub">Run <code>${esc(S.runId)}</code>. Interpretations are built only from the computed statistics.</p>
    <div class="compare"><div class="card"><h3>Your hypothesis</h3><div class="src">alternative: ${esc(h.alternative)}</div>
      <p><b>H1.</b> ${h.hypotheses.map(esc).join('<br>')}</p><p><b>H0.</b> ${h.null_hypotheses.map(esc).join('<br>')}</p>
      <p style="margin:0"><b>Predictions.</b> ${h.predictions.map(esc).join('<br>')}</p></div>
    <div class="card"><h3>Computed results</h3><div class="src">from the notebook-derived pipeline</div>
      ${charts.table(facts.map(c => ({ analysis: c.workflow + (c.feature ? ' · ' + c.feature : ''), observed: c.observed, p: c.p_value_label, alt: c.alternative })), ['analysis', 'observed', 'p', 'alt'])}
      ${S.result.components.filter(c => c.workflow === 'feature_relationship').map(c => `<p style="margin:8px 0 0;font-size:12px">Feature relationship r = ${c.pearson_r.toFixed(3)}</p>`).join('')}</div></div>
    <div id="interp-out"></div>${nav(6, null)}`);
  if (S.interpretation) renderInterp(); else interpret();
}
async function interpret() {
  $('#interp-out').innerHTML = '<div class="notice info"><span class="spinner"></span>Interpreting…</div>';
  try { S.interpretation = await api.post('/api/research/interpret', { experimentId: S.runId, hypothesis: S.hypothesis, alpha: S.alpha, engine: S.engine }); persist(); renderInterp(); }
  catch (e) { $('#interp-out').innerHTML = `<div class="notice err">${esc(e.message)}</div>`; }
}
function renderInterp() {
  const I = S.interpretation;
  $('#interp-out').innerHTML = `<div class="card interp"><h3>Interpretation</h3><div class="src">engine: ${esc(I.engine)} · α = ${I.alpha}</div>
    ${I.summary.map(p => `<p>${esc(p)}</p>`).join('')}
    ${I.claude?.text ? `<div class="notice info"><b>Claude</b><p style="white-space:pre-wrap;margin:4px 0 0">${esc(I.claude.text)}</p></div>` : ''}
    <div class="section-label">Caveats & limitations</div><ul style="margin:0;padding-left:18px;color:var(--muted);font-size:13px">${[...new Set([...I.caveats, ...I.limitations])].map(c => `<li>${esc(c)}</li>`).join('')}</ul></div>`;
}
async function exportReport(fmt) {
  const q = new URLSearchParams({ format: fmt, alpha: S.alpha, hypothesis: JSON.stringify({ ...S.hypothesis, question: S.question?.question || S.customQuestion }) });
  const res = await fetch(`/api/experiments/${S.runId}/report?${q}`);
  if (!res.ok) { toast('Export failed'); return; }
  const blob = fmt === 'json' ? new Blob([JSON.stringify(await res.json(), null, 2)], { type: 'application/json' }) : await res.blob();
  download(URL.createObjectURL(blob), `neurovision_report_${S.runId}.${fmt}`);
}
function download(url, name) { const a = document.createElement('a'); a.href = url; a.download = name; document.body.appendChild(a); a.click(); a.remove(); }
async function saveInvestigation() {
  const { result, activity, ...state } = S;
  const title = `${S.groups.map(g => g.replace('--', ' ')).join(' vs ') || 'New'} · ${S.features.join(' + ') || 'no feature'}`;
  try { const r = await api.post('/api/investigations', { title, state }); toast('Saved investigation ' + r.id); } catch (e) { toast('Save failed: ' + e.message); }
}

// ------------------------------------------------------------------ stimuli & synchronisation
function selectScene(s) { S.selectedScene = s; persist(); renderStimuli(); redrawSceneCharts(); syncViewer(); if (S.stage === 3) featurePreview(); }
function renderStimuli() {
  const host = $('#stimulus-panel');
  if (S.stage < 3 || !S.features.length) { host.innerHTML = ''; return; }
  const f = S.playFeature && S.features.includes(S.playFeature) ? S.playFeature : S.features[0];
  const order = [...CAT.stimuli].sort((a, b) => a.properties[f] - b.properties[f]);
  const n = S.numberOfScenes; const low = new Set(order.slice(0, n).map(s => s.scene_id)), high = new Set(order.slice(-n).map(s => s.scene_id));
  if (S.selectedScene == null) S.selectedScene = order[order.length - 1].scene_id;
  const cur = CAT.stimuli[S.selectedScene]; const idx = order.findIndex(s => s.scene_id === S.selectedScene);
  const act = S.activity && S.stage >= 6 ? S.activity.groups.map((g, i) => `<span style="color:${GCOL[i]}">${esc(g.label)}: ${charts.fmt(g.values[S.selectedScene])}</span>`).join('<br>') : '';
  host.innerHTML = `<div class="section-label">Stimulus</div>
    <div class="stim-main"><img src="${cur.image_url}" alt="Natural scene ${cur.scene_id}"><div class="cap">scene ${cur.scene_id} · ${esc(f)} ${charts.fmt(cur.properties[f], 3)} · #${idx + 1}/118</div></div>
    ${act ? `<div style="font:12px var(--mono);margin-top:6px">Mean response<br>${act}</div>` : ''}
    ${S.features.length > 1 ? `<div class="seg" style="margin-top:8px">${S.features.map(x => `<button data-pf="${esc(x)}" class="${x === f ? 'on' : ''}">order by ${esc(x)}</button>`).join('')}</div>` : ''}
    ${S.stage >= 6 && S.activity ? `<div class="player"><button class="icon" id="play" aria-label="Play">${playTimer ? '❚❚' : '▶'}</button>
      <input type="range" id="scrub" min="0" max="117" value="${idx}" aria-label="Scene by feature rank"></div>
      <div class="player-note">Steps through the 118 stimuli in order of ${esc(f)}. Each step is a different image — not a time course (the data hold one mean response per scene).</div>` : ''}
    <div class="legend-inline"><span><i style="background:var(--slate)"></i>lowest ${n}</span><span><i style="background:var(--amber)"></i>highest ${n}</span><span>ordered by ${esc(f)}</span></div>
    <div class="stim-strip">${order.map(s => `<button class="${low.has(s.scene_id) ? 'low' : high.has(s.scene_id) ? 'high' : ''} ${s.scene_id === S.selectedScene ? 'cur' : ''}" data-s="${s.scene_id}" title="scene ${s.scene_id}: ${charts.fmt(s.properties[f])}"><img loading="lazy" src="${s.thumb_url}" alt=""><span>${s.scene_id}</span></button>`).join('')}</div>`;
  host.querySelectorAll('.stim-strip button').forEach(b => b.onclick = () => selectScene(+b.dataset.s));
  host.querySelectorAll('[data-pf]').forEach(b => b.onclick = () => { S.playFeature = b.dataset.pf; renderStimuli(); });
  const scrub = $('#scrub'); if (scrub) scrub.oninput = e => selectScene(order[+e.target.value].scene_id);
  const play = $('#play'); if (play) play.onclick = () => {
    if (playTimer) { stopPlay(); renderStimuli(); return; }
    playTimer = setInterval(() => { const i = order.findIndex(s => s.scene_id === S.selectedScene); selectScene(order[(i + 1) % order.length].scene_id); }, 900);
    renderStimuli();
  };
  host.querySelector('.cur')?.scrollIntoView({ block: 'nearest' });
}
function stopPlay() { if (playTimer) clearInterval(playTimer); playTimer = null; }

function syncViewer() {
  if (!viewer) return;
  const groups = S.groups.map(id => ({ area: CAT.groupById[id].area, label: `${CAT.groupById[id].area} ${CAT.groupById[id].cre_line}` }));
  viewer.setGroups(groups);
  const enc = $('#viewer-encoding');
  if (S.activity && S.stage >= 6 && S.selectedScene != null) {
    viewer.setActivity(S.activity.groups.map(g => ({ normalized: g.normalized[S.selectedScene], raw: g.values[S.selectedScene], scene: S.selectedScene })));
    viewer.setMode('activity');
    const sc = S.activity.scale.value;
    enc.innerHTML = `<b>Experimental encoding</b> · glow = group mean response to scene ${S.selectedScene}, on one scale shared by ${S.activity.groups.length > 1 ? 'both groups' : 'the group'}.
      <div class="scale"></div><div class="scale-lbl"><span>−${sc.toFixed(2)}</span><span>0</span><span>+${sc.toFixed(2)}</span></div>
      <div style="margin-top:4px;color:var(--faint);font-size:11px">${esc(S.activity.spatial_note)} ${esc(S.activity.model_note)}</div>`;
  } else {
    viewer.setActivity(null); viewer.setMode(groups.length ? 'selection' : 'idle');
    enc.innerHTML = groups.length ? '<b>Selection highlight</b> · identity colour only (A teal, B purple). Activity is shown after the experiment runs.'
      : 'Select neuron groups to highlight their recorded areas.';
  }
  $('#v-isolate').innerHTML = ['all', 'selected', 'VISp', 'VISl', 'VISal'].map(k => `<button class="pill ${viewer.isolate === k ? 'on' : ''}" data-iso="${k}">${k === 'all' ? 'All areas' : k === 'selected' ? 'Isolate selected' : k}</button>`).join('');
  document.querySelectorAll('[data-iso]').forEach(b => b.onclick = () => { viewer.setIsolate(b.dataset.iso); syncViewer(); });
}
function bindViewerTools() {
  $('#v-reset').onclick = () => viewer.reset(); $('#v-focus').onclick = () => viewer.focus();
  $('#v-min').onclick = () => { $('#panes').classList.remove('viewer-max'); $('#panes').classList.toggle('viewer-min'); setTimeout(() => viewer.viewports.forEach(v => v.resize()), 400); };
  $('#v-full').onclick = () => { if (document.fullscreenElement) document.exitFullscreen(); else $('#pane-right').requestFullscreen?.(); };
  $('#viewer-host').ondblclick = () => { $('#panes').classList.remove('viewer-min'); $('#panes').classList.toggle('viewer-max'); };
  $('#v-shell').oninput = e => viewer.setShellOpacity(+e.target.value);
  $('#v-light').oninput = e => viewer.setLight(+e.target.value);
  $('#v-bloom').onchange = e => viewer.setBloom(e.target.checked);
}
function renderMicrons() {
  const m = CAT.models.neurons;
  $('#microns-panel').innerHTML = `<div style="margin:6px 0">${m.access_status.n_resolved} of ${m.access_status.n_total} reconstructions resolved. The saved Neuroglancer states require an authenticated CAVE token, so no mesh was downloaded and no stand-in geometry is shown. MICrONS cells come from a different dataset than these recordings and could only ever be representative.</div>
    <div class="microns">${m.sources.map(s => `<div class="m"><span>${esc(s.label)} <span class="st">${esc(s.status)}</span></span><a href="${esc(s.neuroglancer_url)}" target="_blank" rel="noopener noreferrer">Neuroglancer ↗</a></div>`).join('')}</div>`;
}

function toast(msg) { const t = $('#toast'); t.textContent = msg; t.classList.add('show'); clearTimeout(t._h); t._h = setTimeout(() => t.classList.remove('show'), 3200); }

boot().catch(e => { document.body.insertAdjacentHTML('afterbegin', `<div class="notice err" style="margin:16px">NeuroVision could not reach its API: ${esc(e.message)}</div>`); });
