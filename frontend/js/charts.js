// Plotly renderers for notebook-derived results. Every trace is drawn from
// numbers returned by the backend; nothing is recomputed here except bin
// placement for histograms.

/* global Plotly */
export const C = { a: '#22b0a2', b: '#9d7bf0', high: '#d08a2c', low: '#7d8aa3', obs: '#d08a2c',
  text: '#e4e9f3', muted: '#8d9ab3', grid: '#1c263b', axis: '#2a3755', surface: '#0c1322' };

const CONFIG = { displaylogo: false, responsive: true,
  modeBarButtonsToRemove: ['select2d', 'lasso2d', 'autoScale2d', 'toggleSpikelines'],
  toImageButtonOptions: { format: 'png', scale: 2 } };

function layout(title, xTitle, yTitle, extra = {}) {
  return {
    title: { text: title, font: { size: 13, color: C.text }, x: 0.02, xanchor: 'left' },
    paper_bgcolor: C.surface, plot_bgcolor: C.surface,
    font: { family: 'Inter, system-ui, sans-serif', size: 11, color: C.muted },
    margin: { l: 58, r: 16, t: 40, b: 48 },
    xaxis: { title: { text: xTitle }, gridcolor: C.grid, zerolinecolor: C.axis, linecolor: C.axis },
    yaxis: { title: { text: yTitle }, gridcolor: C.grid, zerolinecolor: C.axis, linecolor: C.axis },
    hoverlabel: { bgcolor: '#141d31', bordercolor: '#2a3755', font: { color: C.text, family: 'ui-monospace, Menlo, monospace', size: 11 } },
    legend: { orientation: 'h', y: -0.2, font: { size: 11 } },
    ...extra,
  };
}
const plot = (el, data, lay) => Plotly.react(el, data, lay, CONFIG);

// Null distribution with the observed statistic (notebooks' plot_null_distribution).
export function nullDistribution(el, comp, xLabel) {
  const vals = comp.null_distribution || [];
  const shapes = [{ type: 'line', x0: comp.observed, x1: comp.observed, yref: 'paper', y0: 0, y1: 1,
    line: { color: C.obs, width: 2 } }];
  if (comp.alternative === 'two-sided') shapes.push({ type: 'line', x0: -comp.observed, x1: -comp.observed,
    yref: 'paper', y0: 0, y1: 1, line: { color: C.obs, width: 1.5, dash: 'dot' } });
  plot(el, [{ type: 'histogram', x: vals, nbinsx: 40, marker: { color: '#3b4a6b', line: { color: C.surface, width: 1 } },
    hovertemplate: '%{x}<br>%{y} shuffles<extra></extra>', name: 'Permuted statistic' }],
  layout(`Null distribution · observed ${fmt(comp.observed)} · ${comp.p_value_label}`, xLabel, 'Number of shuffles',
    { shapes, bargap: 0.04, showlegend: false,
      annotations: [{ x: comp.observed, yref: 'paper', y: 1.02, text: 'observed', showarrow: false, font: { color: C.obs, size: 10 } }] }));
}

// One line per experiment, low -> high (notebook 01 plot_experiment_group_means).
export function pairedExperiments(el, rows, aKey, bKey, aLabel, bLabel, title, yLabel, color = C.a) {
  const data = rows.map(r => ({ type: 'scatter', mode: 'lines+markers', x: [aLabel, bLabel], y: [r[aKey], r[bKey]],
    line: { color, width: 1.5 }, opacity: 0.75, marker: { size: 8, color: [C.low, C.high], line: { color: C.surface, width: 2 } },
    hovertemplate: `experiment ${r.ophys_experiment_id}<br>${r.number_of_cells} cells<br>%{x}: %{y:.4f}<extra></extra>`, showlegend: false }));
  const ma = mean(rows.map(r => r[aKey])), mb = mean(rows.map(r => r[bKey]));
  data.push({ type: 'scatter', mode: 'lines+markers', x: [aLabel, bLabel], y: [ma, mb], name: 'Mean across experiments',
    line: { color: C.text, width: 3 }, marker: { size: 11, color: C.text }, hovertemplate: 'mean %{y:.4f}<extra></extra>' });
  plot(el, data, layout(title, '', yLabel, { showlegend: true }));
}

// Strip plot of per-experiment values for one or two groups.
export function strip(el, groups, title, yLabel, zeroLine = true) {
  const data = groups.map((g, i) => ({ type: 'box', y: g.values, name: g.name, boxpoints: 'all', jitter: 0.45, pointpos: 0,
    marker: { color: g.color, size: 8, line: { color: C.surface, width: 2 } }, line: { color: g.color, width: 1.5 },
    fillcolor: 'rgba(0,0,0,0)', customdata: g.ids, hovertemplate: 'experiment %{customdata}<br>%{y:.4f}<extra>' + g.name + '</extra>' }));
  const shapes = zeroLine ? [{ type: 'line', xref: 'paper', x0: 0, x1: 1, y0: 0, y1: 0, line: { color: C.muted, dash: 'dot', width: 1 } }] : [];
  plot(el, data, layout(title, '', yLabel, { shapes, showlegend: groups.length > 1 }));
}

// Feature value vs group response per scene (notebook 04, cell 44), synced to the selected scene.
export function featureResponse(el, { x, sceneIds, groups, low = [], high = [], selected, featureLabel }, onPick) {
  const lowS = new Set(low), highS = new Set(high);
  const data = [];
  groups.forEach((g, gi) => {
    data.push({ type: 'scatter', mode: 'markers', x, y: g.values, name: g.label, customdata: sceneIds,
      marker: { size: 8, color: g.color, opacity: 0.85,
        line: { width: 2, color: sceneIds.map(s => highS.has(s) ? C.high : lowS.has(s) ? C.low : C.surface) } },
      hovertemplate: `scene %{customdata}<br>${featureLabel}: %{x:.4g}<br>response: %{y:.4f}<extra>${g.label}</extra>` });
  });
  if (selected != null) {
    const i = sceneIds.indexOf(selected);
    groups.forEach(g => data.push({ type: 'scatter', mode: 'markers', x: [x[i]], y: [g.values[i]], showlegend: false, hoverinfo: 'skip',
      marker: { size: 17, color: 'rgba(0,0,0,0)', line: { color: '#ffffff', width: 2 } } }));
  }
  plot(el, data, layout('Group response to each scene vs feature value', featureLabel, 'Mean response (per scene)', { showlegend: groups.length > 1 }));
  bindPick(el, onPick);
}

// Feature A vs feature B across the 118 images (notebook 00, Part 4).
export function featureScatter(el, comp, aLabel, bLabel, selected, onPick) {
  const s = comp.scatter; const data = [{ type: 'scatter', mode: 'markers', x: s.x, y: s.y, customdata: s.scene_id,
    marker: { size: 8, color: C.a, opacity: 0.8, line: { color: C.surface, width: 1.5 } }, name: 'image',
    hovertemplate: `scene %{customdata}<br>${aLabel}: %{x:.4g}<br>${bLabel}: %{y:.4g}<extra></extra>` }];
  if (selected != null) { const i = s.scene_id.indexOf(selected);
    data.push({ type: 'scatter', mode: 'markers', x: [s.x[i]], y: [s.y[i]], hoverinfo: 'skip', showlegend: false,
      marker: { size: 17, color: 'rgba(0,0,0,0)', line: { color: '#fff', width: 2 } } }); }
  plot(el, data, layout(`r = ${comp.pearson_r.toFixed(2)} across ${comp.n_images} images`, aLabel, bLabel, { showlegend: false }));
  bindPick(el, onPick);
}

// Group scene ranking (notebook 04).
export function sceneRanking(el, ranking, top, bottom, selected, onPick) {
  const rows = ranking.map(r => ({ ...r })).sort((a, b) => a.mean_response - b.mean_response);
  const topS = new Set(top), botS = new Set(bottom);
  plot(el, [{ type: 'bar', x: rows.map((_, i) => i + 1), y: rows.map(r => r.mean_response), customdata: rows.map(r => r.scene_id),
    marker: { color: rows.map(r => r.scene_id === selected ? '#ffffff' : topS.has(r.scene_id) ? C.high : botS.has(r.scene_id) ? C.low : '#3b4a6b'),
      line: { width: 0 } }, hovertemplate: 'scene %{customdata}<br>rank %{x}<br>%{y:.4f}<extra></extra>' }],
  layout(`Scenes ranked by group mean response · amber = group's top ${top.length}, slate = bottom ${bottom.length}`, 'Rank (weakest → strongest)', 'Mean response', { bargap: 0.15, showlegend: false }));
  bindPick(el, onPick);
}

// Overlaid cell-level histograms (notebook 03, plot_two_histograms).
export function twoHistograms(el, a, b, aName, bName, xLabel) {
  const clip = v => v; // values shown as computed; extreme cells kept (see warnings)
  plot(el, [
    { type: 'histogram', x: a.map(clip), name: aName, histnorm: 'probability', opacity: 0.6, marker: { color: C.a }, nbinsx: 60 },
    { type: 'histogram', x: b.map(clip), name: bName, histnorm: 'probability', opacity: 0.6, marker: { color: C.b }, nbinsx: 60 },
  ], layout('Cell-level values', xLabel, 'Fraction of cells', { barmode: 'overlay', showlegend: true }));
}

function bindPick(el, onPick) {
  if (!onPick) return;
  el.removeAllListeners?.('plotly_click');
  el.on?.('plotly_click', ev => { const p = ev.points?.[0]; if (p && p.customdata != null) onPick(Number(p.customdata)); });
}

export const mean = a => a.reduce((s, v) => s + v, 0) / (a.length || 1);
export function fmt(v, d = 4) {
  if (v == null || Number.isNaN(v)) return '—';
  const a = Math.abs(v); return (a !== 0 && (a < 1e-3 || a >= 1e5)) ? v.toExponential(2) : v.toFixed(d);
}
export function table(rows, cols, labels) {
  const head = cols.map((c, i) => `<th>${labels?.[i] ?? c}</th>`).join('');
  const body = rows.map(r => '<tr>' + cols.map(c => `<td>${typeof r[c] === 'number' && !Number.isInteger(r[c]) ? fmt(r[c], 5) : r[c]}</td>`).join('') + '</tr>').join('');
  return `<table class="data"><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}
