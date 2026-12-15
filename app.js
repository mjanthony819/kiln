// Kiln playground: edit a .kiln program, compile it, run it, read the report.
import { parse } from './parser.js';
import { check } from './checker.js';
import { generate } from './codegen.js';
import { KILN } from './runtime.js';
import { SAMPLES } from './samples.js';

const $ = (id) => document.getElementById(id);
const editor = $('editor');
const gutter = $('gutter');
const statusEl = $('status');
const sampleSelect = $('sample-select');

let lastRun = null;

function setStatus(text, kind) {
  statusEl.textContent = text;
  statusEl.className = 'status' + (kind ? ' ' + kind : '');
}

function syncGutter() {
  const lines = editor.value.split('\n').length;
  let out = '';
  for (let i = 1; i <= Math.max(lines, 1); i++) out += i + '\n';
  gutter.textContent = out.trimEnd();
  gutter.scrollTop = editor.scrollTop;
}

function setTab(name) {
  for (const tab of document.querySelectorAll('.tab')) tab.classList.toggle('active', tab.dataset.tab === name);
  for (const panel of document.querySelectorAll('.tab-panel')) panel.classList.toggle('active', panel.id === 'panel-' + name);
}

function renderDiagnostics(diagnostics) {
  const list = $('diagnostics');
  list.innerHTML = '';
  const badge = $('diag-count');
  badge.textContent = String(diagnostics.length);
  badge.classList.toggle('bad', diagnostics.some((d) => d.severity === 'error'));
  if (diagnostics.length === 0) {
    const li = document.createElement('li');
    li.className = 'warning';
    li.innerHTML = '<span class="where">ok</span>No errors and no warnings.';
    list.appendChild(li);
    return;
  }
  for (const d of diagnostics) {
    const li = document.createElement('li');
    if (d.severity === 'warning') li.className = 'warning';
    const where = document.createElement('span');
    where.className = 'where';
    where.textContent = (d.line === undefined ? '' : 'line ' + d.line + (d.col === undefined ? '' : ':' + d.col));
    li.appendChild(where);
    li.appendChild(document.createTextNode(d.message));
    if (d.line) {
      li.style.cursor = 'pointer';
      li.title = 'Jump to this line';
      li.addEventListener('click', () => focusLine(d.line));
    }
    list.appendChild(li);
  }
}

function focusLine(line) {
  const lines = editor.value.split('\n');
  let index = 0;
  for (let i = 0; i < line - 1 && i < lines.length; i++) index += lines[i].length + 1;
  editor.focus();
  editor.setSelectionRange(index, index + (lines[line - 1] || '').length);
}

function metric(label, value, plain) {
  const el = document.createElement('div');
  el.className = 'metric';
  const l = document.createElement('div');
  l.className = 'label';
  l.textContent = label;
  const v = document.createElement('div');
  v.className = 'value' + (plain ? ' plain' : '');
  v.textContent = value;
  el.appendChild(l);
  el.appendChild(v);
  return el;
}

function drawChart(history) {
  const canvas = $('chart');
  const dpr = window.devicePixelRatio || 1;
  const cssWidth = canvas.clientWidth || 720;
  const cssHeight = 260;
  canvas.width = cssWidth * dpr;
  canvas.height = cssHeight * dpr;
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssWidth, cssHeight);

  const pad = { l: 46, r: 16, t: 14, b: 28 };
  const w = cssWidth - pad.l - pad.r;
  const h = cssHeight - pad.t - pad.b;

  const losses = history.map((p) => p.loss);
  const maxLoss = Math.max(...losses, 1e-6);
  const minEpoch = history[0].epoch;
  const maxEpoch = history[history.length - 1].epoch;

  ctx.strokeStyle = '#26302a';
  ctx.lineWidth = 1;
  for (let i = 0; i <= 4; i++) {
    const y = pad.t + (h * i) / 4;
    ctx.beginPath();
    ctx.moveTo(pad.l, y);
    ctx.lineTo(pad.l + w, y);
    ctx.stroke();
    ctx.fillStyle = '#93a395';
    ctx.font = '11px ui-monospace, monospace';
    ctx.textAlign = 'right';
    ctx.fillText((maxLoss * (1 - i / 4)).toFixed(3), pad.l - 8, y + 4);
  }

  const xOf = (epoch) => pad.l + (maxEpoch === minEpoch ? 0 : ((epoch - minEpoch) / (maxEpoch - minEpoch)) * w);
  const yOfLoss = (v) => pad.t + h - (v / maxLoss) * h;
  const yOfAcc = (v) => pad.t + h - v * h;

  ctx.strokeStyle = '#c8f56a';
  ctx.lineWidth = 2;
  ctx.beginPath();
  history.forEach((p, i) => {
    const x = xOf(p.epoch);
    const y = yOfLoss(p.loss);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();

  ctx.strokeStyle = '#6ea8ff';
  ctx.lineWidth = 1.5;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  history.forEach((p, i) => {
    const x = xOf(p.epoch);
    const y = yOfAcc(p.trainAccuracy);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  });
  ctx.stroke();
  ctx.setLineDash([]);

  ctx.fillStyle = '#93a395';
  ctx.textAlign = 'left';
  ctx.fillText('epoch ' + minEpoch, pad.l, cssHeight - 8);
  ctx.textAlign = 'right';
  ctx.fillText('epoch ' + maxEpoch, pad.l + w, cssHeight - 8);
}

function renderConfusion(conf) {
  const host = $('confusion');
  host.innerHTML = '';
  if (!conf) { host.innerHTML = '<p class="muted small">Add report: confusion(top: 3) to the evaluate block.</p>'; return; }
  const table = document.createElement('table');
  const head = document.createElement('tr');
  head.appendChild(document.createElement('th'));
  for (const label of conf.labels) {
    const th = document.createElement('th');
    th.textContent = 'pred ' + label.replace('class ', '');
    head.appendChild(th);
  }
  table.appendChild(head);
  conf.matrix.forEach((row, i) => {
    const tr = document.createElement('tr');
    const th = document.createElement('th');
    th.textContent = 'true ' + i;
    tr.appendChild(th);
    row.forEach((v, j) => {
      const td = document.createElement('td');
      td.textContent = String(v);
      if (i === j) td.className = 'hit';
      tr.appendChild(td);
    });
    table.appendChild(tr);
  });
  const caption = document.createElement('caption');
  caption.textContent = 'Rows are the true class, columns are the prediction. Diagonal cells are correct.';
  table.appendChild(caption);
  host.appendChild(table);
}

function renderPlan(plan, res) {
  const dl = $('plan');
  dl.innerHTML = '';
  const rows = [
    ['dataset', plan.dataset.source + ' (' + plan.dataset.features + ' features, ' + plan.dataset.classes + ' classes)'],
    ['model', plan.model.kind + (plan.model.hidden ? ' hidden ' + plan.model.hidden : '')],
    ['optimizer', 'sgd rate ' + plan.train.rate + ', ' + plan.train.epochs + ' epochs'],
    ['loss', plan.train.loss],
    ['regularizer', plan.train.l2 ? 'l2 ' + plan.train.l2 : 'none'],
    ['seed', String(plan.dataset.seed)],
    ['split', plan.dataset.split + ' train / ' + (1 - plan.dataset.split).toFixed(2) + ' test'],
    ['test rows', String(res.metrics ? res.metrics.n : '-')],
  ];
  for (const [k, v] of rows) {
    const dt = document.createElement('dt');
    dt.textContent = k;
    const dd = document.createElement('dd');
    dd.textContent = v;
    dl.appendChild(dt);
    dl.appendChild(dd);
  }
}

function renderReport(res, plan, ms) {
  $('report-empty').hidden = true;
  $('report').hidden = false;
  const m = res.metrics;
  const metrics = $('metrics');
  metrics.innerHTML = '';
  if (m) {
    metrics.appendChild(metric('test accuracy', (m.accuracy * 100).toFixed(1) + '%'));
    metrics.appendChild(metric('majority baseline', (m.majorityBaseline * 100).toFixed(1) + '%', true));
    if (m.loss !== undefined) metrics.appendChild(metric('test loss', m.loss.toFixed(3), true));
    metrics.appendChild(metric('test rows', String(m.n), true));
  }
  metrics.appendChild(metric('compile + train', ms + ' ms', true));
  drawChart(res.history);
  $('chart-note').textContent = res.history.length + ' logged points, seed ' + plan.dataset.seed;
  renderConfusion(m && m.confusion);
  renderPlan(plan, res);
}

function run() {
  const src = editor.value;
  $('diagnostics').innerHTML = '';
  const started = performance.now();
  let ast;
  try {
    ast = parse(src);
  } catch (e) {
    renderDiagnostics([{ severity: 'error', message: e.message, line: e.line, col: e.col }]);
    setTab('diagnostics');
    setStatus('compile failed: ' + e.message, 'bad');
    return;
  }

  const { plan, diagnostics, ok } = check(ast);
  renderDiagnostics(diagnostics);
  if (!ok) {
    setTab('diagnostics');
    setStatus('compile failed: ' + diagnostics.filter((d) => d.severity === 'error').length + ' error(s)', 'bad');
    return;
  }

  const code = generate(plan);
  $('js-out').textContent = code;

  try {
    const fn = new Function('KILN', code);
    const res = fn(KILN);
    const ms = Math.round(performance.now() - started);
    lastRun = res;
    renderReport(res, plan, ms);
    setTab('report');
    setStatus('compiled and trained in ' + ms + ' ms', 'ok');
  } catch (e) {
    renderDiagnostics([{ severity: 'error', message: 'runtime error: ' + e.message }]);
    setTab('diagnostics');
    setStatus('runtime error: ' + e.message, 'bad');
  }
}

function loadSample(name) {
  editor.value = SAMPLES[name];
  syncGutter();
  setStatus('Loaded sample "' + name + '". Press Run.', '');
}

for (const name of Object.keys(SAMPLES)) {
  const opt = document.createElement('option');
  opt.value = name;
  opt.textContent = name;
  sampleSelect.appendChild(opt);
}

sampleSelect.addEventListener('change', () => loadSample(sampleSelect.value));
$('run').addEventListener('click', run);
editor.addEventListener('input', syncGutter);
editor.addEventListener('scroll', () => { gutter.scrollTop = editor.scrollTop; });
editor.addEventListener('keydown', (e) => {
  if (e.key === 'Tab') {
    e.preventDefault();
    const start = editor.selectionStart;
    editor.setRangeText('  ', start, editor.selectionEnd, 'end');
    syncGutter();
  }
  if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
    e.preventDefault();
    run();
  }
});
for (const tab of document.querySelectorAll('.tab')) {
  tab.addEventListener('click', () => setTab(tab.dataset.tab));
}

loadSample('blobs');
run();
