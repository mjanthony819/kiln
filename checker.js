// Kiln 0.1 semantic checker. Turns the AST into a validated plan, or a list of
// diagnostics that each point at the source position of the offending entry.

export const SOURCES = {
  blobs: 'gaussian clusters around a ring of class centres',
  moons: 'two interleaved half circles (needs a hidden layer)',
  spiral: 'three spirals (needs a hidden layer)',
  xor: 'four quadrants, two diagonal classes (needs a hidden layer)',
};

export const LOSSES = ['softmax_cross_entropy', 'hinge'];
export const MODEL_KINDS = ['softmax', 'mlp'];

function diag(severity, message, node) {
  return { severity, message, line: node && node.line, col: node && node.col };
}

function entriesOf(block) {
  return block ? block.entries : [];
}

function find(entries, key) {
  for (const e of entries) if (e.key === key) return e;
  return null;
}

function duplicated(entries) {
  const seen = new Map();
  const out = [];
  for (const e of entries) {
    if (seen.has(e.key)) out.push(e);
    seen.set(e.key, e);
  }
  return out;
}

function asNumber(entry, out, opts) {
  const v = entry.value;
  if (v.kind !== 'number') {
    out.push(diag('error', '"' + entry.key + '" must be a number', v));
    return null;
  }
  const n = v.value;
  if (opts.int && !Number.isInteger(n)) {
    out.push(diag('error', '"' + entry.key + '" must be a whole number, got ' + n, v));
    return null;
  }
  if (opts.min !== undefined && n < opts.min) {
    out.push(diag('error', '"' + entry.key + '" must be at least ' + opts.min + ', got ' + n, v));
    return null;
  }
  if (opts.max !== undefined && n > opts.max) {
    out.push(diag('error', '"' + entry.key + '" must be at most ' + opts.max + ', got ' + n, v));
    return null;
  }
  return n;
}

function asBool(entry, out) {
  if (entry.value.kind !== 'bool') {
    out.push(diag('error', '"' + entry.key + '" must be true or false', entry.value));
    return null;
  }
  return entry.value.value;
}

export function check(prog) {
  const out = [];
  const plan = { dataset: null, model: null, train: null, evaluate: null };

  if (prog.datasets.length === 0) out.push(diag('error', 'a program needs one dataset block', prog));
  if (prog.datasets.length > 1) {
    out.push(diag('error', 'only one dataset block is supported in Kiln 0.1', prog.datasets[1]));
  }
  if (prog.models.length === 0) out.push(diag('error', 'a program needs one model declaration', prog));
  if (prog.models.length > 1) {
    out.push(diag('error', 'only one model declaration is supported in Kiln 0.1', prog.models[1]));
  }
  if (!prog.train) out.push(diag('error', 'a program needs one train block', prog));

  // ---- dataset -----------------------------------------------------------
  const dsBlock = prog.datasets[0];
  const ds = {
    source: null, features: 2, classes: 2, samples: 600, split: 0.75, seed: 1, normalize: true,
  };
  if (dsBlock) {
    const entries = entriesOf(dsBlock);
    const allowed = ['source', 'features', 'classes', 'samples', 'split', 'seed', 'normalize'];
    for (const e of entries) {
      if (!allowed.includes(e.key)) {
        out.push(diag('error', 'unknown dataset setting "' + e.key + '"; allowed: ' + allowed.join(', '), e));
      }
    }
    for (const e of duplicated(entries)) {
      out.push(diag('error', 'dataset setting "' + e.key + '" is set more than once', e));
    }

    const sourceEntry = find(entries, 'source');
    if (!sourceEntry) {
      out.push(diag('error', 'dataset needs a source, for example source: inline("blobs")', dsBlock));
    } else if (sourceEntry.value.kind !== 'call' || sourceEntry.value.name !== 'inline') {
      out.push(diag('error', 'source must be inline("<name>"), one of: ' + Object.keys(SOURCES).join(', '), sourceEntry.value));
    } else {
      const arg = sourceEntry.value.args[0];
      if (!arg || arg.value.kind !== 'string') {
        out.push(diag('error', 'inline() takes one quoted dataset name', sourceEntry.value));
      } else if (!SOURCES[arg.value.value]) {
        out.push(diag('error', 'unknown built-in dataset "' + arg.value.value + '"; available: ' + Object.keys(SOURCES).join(', '), arg.value));
      } else {
        ds.source = arg.value.value;
      }
    }

    const f = find(entries, 'features');
    if (f) { const n = asNumber(f, out, { int: true, min: 2, max: 12 }); if (n !== null) ds.features = n; }
    const c = find(entries, 'classes');
    if (c) { const n = asNumber(c, out, { int: true, min: 2, max: 6 }); if (n !== null) ds.classes = n; }
    const s = find(entries, 'samples');
    if (s) { const n = asNumber(s, out, { int: true, min: 60, max: 20000 }); if (n !== null) ds.samples = n; }
    const sp = find(entries, 'split');
    if (sp) { const n = asNumber(sp, out, { min: 0.5, max: 0.95 }); if (n !== null) ds.split = n; }
    const sd = find(entries, 'seed');
    if (sd) { const n = asNumber(sd, out, { int: true, min: 0, max: 1000000 }); if (n !== null) ds.seed = n; }
    const nm = find(entries, 'normalize');
    if (nm) { const b = asBool(nm, out); if (b !== null) ds.normalize = b; }
  }

  // dataset shape must match the built-in generator's own constraints
  if (ds.source === 'moons' || ds.source === 'spiral' || ds.source === 'xor') {
    if (ds.features !== 2) {
      out.push(diag('error', 'dataset "' + ds.source + '" is generated in 2 dimensions; set features: 2', find(entriesOf(dsBlock), 'features') || dsBlock));
    }
    const fixedClasses = { moons: 2, xor: 2 };
    if (fixedClasses[ds.source] && ds.classes !== fixedClasses[ds.source]) {
      out.push(diag('error', 'dataset "' + ds.source + '" has exactly ' + fixedClasses[ds.source] + ' classes', find(entriesOf(dsBlock), 'classes') || dsBlock));
    }
    if (ds.source === 'spiral' && ds.classes < 3) {
      out.push(diag('error', 'dataset "spiral" needs at least 3 classes', find(entriesOf(dsBlock), 'classes') || dsBlock));
    }
  }
  plan.dataset = ds;

  // ---- model -------------------------------------------------------------
  const modelBlock = prog.models[0];
  const model = { kind: 'softmax', hidden: null };
  if (modelBlock) {
    if (!MODEL_KINDS.includes(modelBlock.name)) {
      out.push(diag('error', 'unknown model "' + modelBlock.name + '"; available: ' + MODEL_KINDS.join(', '), modelBlock));
    } else {
      model.kind = modelBlock.name;
    }
    const entries = entriesOf(modelBlock);
    for (const e of entries) {
      if (e.key !== 'hidden') out.push(diag('error', 'unknown model setting "' + e.key + '"; the only setting is hidden', e));
    }
    const h = find(entries, 'hidden');
    if (h) {
      if (model.kind !== 'mlp') {
        out.push(diag('warning', '"hidden" only affects an mlp model; softmax ignores it', h));
      }
      const n = asNumber(h, out, { int: true, min: 2, max: 64 });
      if (n !== null) model.hidden = n;
    }
    if (model.kind === 'mlp' && model.hidden === null) model.hidden = 16;
  }
  plan.model = model;

  // ---- train -------------------------------------------------------------
  const train = { rate: 0.1, epochs: 300, momentum: 0.9, loss: 'softmax_cross_entropy', l2: 0, logEvery: 50 };
  if (prog.train) {
    const entries = entriesOf(prog.train);
    const allowed = ['optimizer', 'loss', 'regularize', 'log'];
    for (const e of entries) {
      if (!allowed.includes(e.key)) {
        out.push(diag('error', 'unknown training setting "' + e.key + '"; allowed: ' + allowed.join(', '), e));
      }
    }
    for (const e of duplicated(entries)) {
      out.push(diag('error', 'training setting "' + e.key + '" is set more than once', e));
    }

    const opt = find(entries, 'optimizer');
    if (!opt) {
      out.push(diag('error', 'train needs an optimizer, for example optimizer: sgd(rate: 0.1, epochs: 300)', prog.train));
    } else if (opt.value.kind !== 'call' || opt.value.name !== 'sgd') {
      out.push(diag('error', 'Kiln 0.1 ships one optimizer: sgd(rate: ..., epochs: ...)', opt.value));
    } else {
      for (const a of opt.value.args) {
        if (a.key === 'rate') {
          const n = asNumber({ key: 'rate', value: a.value }, out, { min: 0.0001, max: 1 });
          if (n !== null) train.rate = n;
        } else if (a.key === 'epochs') {
          const n = asNumber({ key: 'epochs', value: a.value }, out, { int: true, min: 1, max: 5000 });
          if (n !== null) train.epochs = n;
        } else if (a.key === 'momentum') {
          const n = asNumber({ key: 'momentum', value: a.value }, out, { min: 0, max: 0.99 });
          if (n !== null) train.momentum = n;
        } else {
          out.push(diag('error', 'sgd does not take "' + (a.key || 'a positional argument') + '"; it takes rate, epochs and momentum', a));
        }
      }
    }

    const loss = find(entries, 'loss');
    if (loss) {
      if (loss.value.kind !== 'ident' || !LOSSES.includes(loss.value.name)) {
        out.push(diag('error', 'unknown loss; available: ' + LOSSES.join(', '), loss.value));
      } else {
        train.loss = loss.value.name;
      }
    }

    const reg = find(entries, 'regularize');
    if (reg) {
      const v = reg.value;
      if (v.kind === 'ident' && v.name === 'none') {
        train.l2 = 0;
      } else if (v.kind === 'call' && v.name === 'l2') {
        const a = v.args[0];
        if (!a || a.value.kind !== 'number') {
          out.push(diag('error', 'l2() takes one number, for example l2(0.001)', v));
        } else {
          const n = asNumber({ key: 'l2', value: a.value }, out, { min: 0, max: 1 });
          if (n !== null) train.l2 = n;
        }
      } else {
        out.push(diag('error', 'regularize takes l2(<strength>) or none', v));
      }
    }

    const log = find(entries, 'log');
    if (log) {
      const v = log.value;
      if (v.kind !== 'call' || v.name !== 'every' || !v.args[0] || v.args[0].value.kind !== 'number') {
        out.push(diag('error', 'log takes every(<epochs>), for example log: every(50)', v));
      } else {
        const n = asNumber({ key: 'logEvery', value: v.args[0].value }, out, { int: true, min: 1, max: 5000 });
        if (n !== null) train.logEvery = n;
      }
    }
  }
  plan.train = train;

  // ---- evaluate ----------------------------------------------------------
  if (prog.evaluate) {
    const ev = { split: prog.evaluate.split, reports: [] };
    if (ev.split !== 'test' && ev.split !== 'train') {
      out.push(diag('error', 'evaluate runs on "test" or "train", not "' + ev.split + '"', prog.evaluate));
    }
    for (const e of entriesOf(prog.evaluate)) {
      if (e.key !== 'report') {
        out.push(diag('error', 'unknown evaluate setting "' + e.key + '"; the only setting is report', e));
        continue;
      }
      const v = e.value;
      if (v.kind === 'ident' && (v.name === 'accuracy' || v.name === 'loss')) {
        ev.reports.push({ kind: v.name });
      } else if (v.kind === 'call' && v.name === 'confusion') {
        let top = 6;
        for (const a of v.args) {
          if (a.key !== 'top') out.push(diag('error', 'confusion takes top: <classes to show>', a));
          else {
            const n = asNumber({ key: 'top', value: a.value }, out, { int: true, min: 2, max: 6 });
            if (n !== null) top = n;
          }
        }
        ev.reports.push({ kind: 'confusion', top });
      } else {
        out.push(diag('error', 'report takes accuracy, loss or confusion(top: n)', v));
      }
    }
    if (ev.reports.length === 0) {
      out.push(diag('warning', 'evaluate block reports nothing; add report: accuracy', prog.evaluate));
    }
    plan.evaluate = ev;
  }

  const errors = out.filter((d) => d.severity === 'error');
  return { plan, diagnostics: out, ok: errors.length === 0 };
}
