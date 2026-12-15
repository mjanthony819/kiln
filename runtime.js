// Kiln 0.1 runtime. Small, dependency-free numeric core that the generated
// JavaScript calls: datasets, model, SGD trainer, evaluation.
// Everything is seeded, so the same source and seed always produce the same report.

export function rngFrom(seed) {
  let a = (seed >>> 0) + 0x6d2b79f5;
  return function rand() {
    a |= 0; a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rand) {
  let u = 0;
  let v = 0;
  while (u === 0) u = rand();
  while (v === 0) v = rand();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function buildBlobs(cfg, rand) {
  const { features, classes, samples } = cfg;
  const centers = [];
  for (let c = 0; c < classes; c++) {
    const angle = (2 * Math.PI * c) / classes;
    const center = new Float64Array(features);
    center[0] = Math.cos(angle) * 1.4;
    center[1] = Math.sin(angle) * 1.4;
    for (let d = 2; d < features; d++) center[d] = Math.sin(angle * (d + 1)) * 0.8;
    centers.push(center);
  }
  const X = new Float64Array(samples * features);
  const y = new Int32Array(samples);
  for (let i = 0; i < samples; i++) {
    const c = i % classes;
    for (let d = 0; d < features; d++) X[i * features + d] = centers[c][d] + gauss(rand) * 0.62;
    y[i] = c;
  }
  return { X, y, features, classes };
}

function buildMoons(cfg, rand) {
  const { samples } = cfg;
  const features = 2;
  const X = new Float64Array(samples * features);
  const y = new Int32Array(samples);
  for (let i = 0; i < samples; i++) {
    const c = i % 2;
    const t = rand() * Math.PI;
    if (c === 0) {
      X[i * 2] = Math.cos(t);
      X[i * 2 + 1] = Math.sin(t);
    } else {
      X[i * 2] = 1 - Math.cos(t);
      X[i * 2 + 1] = 0.5 - Math.sin(t);
    }
    X[i * 2] += gauss(rand) * 0.12;
    X[i * 2 + 1] += gauss(rand) * 0.12;
    y[i] = c;
  }
  return { X, y, features, classes: 2 };
}

function buildSpiral(cfg, rand) {
  const { samples, classes } = cfg;
  const features = 2;
  const X = new Float64Array(samples * features);
  const y = new Int32Array(samples);
  for (let i = 0; i < samples; i++) {
    const c = i % classes;
    const r = 0.15 + (rand() * 0.85);
    const theta = (c * 2 * Math.PI) / classes + r * 4.2 + gauss(rand) * 0.12;
    X[i * 2] = r * Math.cos(theta);
    X[i * 2 + 1] = r * Math.sin(theta);
    y[i] = c;
  }
  return { X, y, features, classes };
}

function buildXor(cfg, rand) {
  const { samples } = cfg;
  const features = 2;
  const X = new Float64Array(samples * features);
  const y = new Int32Array(samples);
  for (let i = 0; i < samples; i++) {
    const a = rand() * 2 - 1;
    const b = rand() * 2 - 1;
    X[i * 2] = a;
    X[i * 2 + 1] = b;
    y[i] = (a > 0) === (b > 0) ? 0 : 1;
  }
  return { X, y, features, classes: 2 };
}

const BUILDERS = { blobs: buildBlobs, moons: buildMoons, spiral: buildSpiral, xor: buildXor };

function dataset(cfg) {
  const rand = rngFrom(cfg.seed);
  const built = BUILDERS[cfg.source](cfg, rand);
  const n = built.y.length;
  const order = new Int32Array(n);
  for (let i = 0; i < n; i++) order[i] = i;
  for (let i = n - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    const tmp = order[i]; order[i] = order[j]; order[j] = tmp;
  }
  const cut = Math.round(n * cfg.split);
  const trainIdx = Array.from(order.slice(0, cut));
  const testIdx = Array.from(order.slice(cut));

  if (cfg.normalize) {
    const mean = new Float64Array(built.features);
    const sd = new Float64Array(built.features);
    for (const i of trainIdx) for (let d = 0; d < built.features; d++) mean[d] += built.X[i * built.features + d];
    for (let d = 0; d < built.features; d++) mean[d] /= trainIdx.length;
    for (const i of trainIdx) {
      for (let d = 0; d < built.features; d++) {
        const v = built.X[i * built.features + d] - mean[d];
        sd[d] += v * v;
      }
    }
    for (let d = 0; d < built.features; d++) {
      sd[d] = Math.sqrt(sd[d] / trainIdx.length) || 1;
    }
    for (let i = 0; i < n; i++) {
      for (let d = 0; d < built.features; d++) {
        built.X[i * built.features + d] = (built.X[i * built.features + d] - mean[d]) / sd[d];
      }
    }
  }

  return {
    X: built.X,
    y: built.y,
    features: built.features,
    classes: built.classes,
    trainIdx,
    testIdx,
    source: cfg.source,
    seed: cfg.seed,
    samples: n,
    split: cfg.split,
    normalize: cfg.normalize,
  };
}

function model(cfg) {
  const rand = rngFrom((cfg.seed || 0) + 977);
  const feat = cfg.features;
  const classes = cfg.classes;
  const m = { kind: cfg.kind, features: feat, classes, hidden: cfg.hidden || null };

  if (cfg.kind === 'mlp') {
    const h = cfg.hidden;
    m.W1 = new Float64Array(h * (feat + 1));
    m.W2 = new Float64Array(classes * (h + 1));
    const s1 = Math.sqrt(2 / feat);
    for (let i = 0; i < m.W1.length; i++) m.W1[i] = gauss(rand) * s1;
    const s2 = Math.sqrt(2 / h);
    for (let i = 0; i < m.W2.length; i++) m.W2[i] = gauss(rand) * s2;
  } else {
    m.W = new Float64Array(classes * (feat + 1));
    const s = Math.sqrt(1 / feat);
    for (let i = 0; i < m.W.length; i++) m.W[i] = gauss(rand) * s;
  }
  return m;
}

function forward(m, x) {
  const f = m.features;
  if (m.kind === 'mlp') {
    const h = m.hidden;
    const hid = new Float64Array(h);
    for (let j = 0; j < h; j++) {
      let z = m.W1[j * (f + 1) + f];
      for (let d = 0; d < f; d++) z += m.W1[j * (f + 1) + d] * x[d];
      hid[j] = Math.tanh(z);
    }
    const logits = new Float64Array(m.classes);
    for (let c = 0; c < m.classes; c++) {
      let z = m.W2[c * (h + 1) + h];
      for (let j = 0; j < h; j++) z += m.W2[c * (h + 1) + j] * hid[j];
      logits[c] = z;
    }
    return { hid, logits };
  }
  const logits = new Float64Array(m.classes);
  for (let c = 0; c < m.classes; c++) {
    let z = m.W[c * (f + 1) + f];
    for (let d = 0; d < f; d++) z += m.W[c * (f + 1) + d] * x[d];
    logits[c] = z;
  }
  return { hid: null, logits };
}

function softmax(logits) {
  let max = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > max) max = logits[i];
  const p = new Float64Array(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) { p[i] = Math.exp(logits[i] - max); sum += p[i]; }
  for (let i = 0; i < logits.length; i++) p[i] /= sum;
  return p;
}

function argmax(v) {
  let best = 0;
  for (let i = 1; i < v.length; i++) if (v[i] > v[best]) best = i;
  return best;
}

function sampleLoss(p, y, lossName) {
  if (lossName === 'hinge') {
    let worst = 0;
    for (let c = 0; c < p.length; c++) {
      if (c === y) continue;
      const margin = 1 - (p[y] - p[c]);
      if (margin > worst) worst = margin;
    }
    return worst;
  }
  return -Math.log(Math.max(p[y], 1e-12));
}

function train(m, data, opt) {
  const f = m.features;
  const classes = m.classes;
  const rand = rngFrom((data.seed || 0) + 31);
  const history = [];
  const order = data.trainIdx.slice();
  const n = order.length;
  const lossName = opt.loss || 'softmax_cross_entropy';
  const lr = opt.rate;
  const mom = opt.momentum || 0;
  const l2 = opt.l2 || 0;

  const vW = m.kind === 'mlp' ? new Float64Array(m.W1.length) : new Float64Array(m.W.length);
  const vW2 = m.kind === 'mlp' ? new Float64Array(m.W2.length) : null;

  const x = new Float64Array(f);

  for (let epoch = 1; epoch <= opt.epochs; epoch++) {
    for (let i = n - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1));
      const t = order[i]; order[i] = order[j]; order[j] = t;
    }
    let epochLoss = 0;
    let correct = 0;

    for (let s = 0; s < n; s++) {
      const idx = order[s];
      for (let d = 0; d < f; d++) x[d] = data.X[idx * f + d];
      const y = data.y[idx];
      const { hid, logits } = forward(m, x);
      const p = softmax(logits);
      epochLoss += sampleLoss(p, y, lossName);
      if (argmax(logits) === y) correct++;

      const dlog = new Float64Array(classes);
      if (lossName === 'hinge') {
        const scores = Float64Array.from(logits);
        let worstC = -1;
        let worstMargin = 0;
        for (let c = 0; c < classes; c++) {
          if (c === y) continue;
          const margin = 1 - (scores[y] - scores[c]);
          if (margin > worstMargin) { worstMargin = margin; worstC = c; }
        }
        if (worstC >= 0) { dlog[y] -= 1; dlog[worstC] += 1; }
      } else {
        for (let c = 0; c < classes; c++) dlog[c] = p[c];
        dlog[y] -= 1;
      }

      if (m.kind === 'mlp') {
        const h = m.hidden;
        const dhid = new Float64Array(h);
        for (let c = 0; c < classes; c++) {
          const g = dlog[c];
          if (g === 0) continue;
          for (let j = 0; j < h; j++) dhid[j] += g * m.W2[c * (h + 1) + j];
        }
        for (let c = 0; c < classes; c++) {
          const g = dlog[c];
          for (let j = 0; j < h; j++) {
            const gi = g * hid[j] + l2 * m.W2[c * (h + 1) + j];
            vW2[c * (h + 1) + j] = mom * vW2[c * (h + 1) + j] - lr * gi;
            m.W2[c * (h + 1) + j] += vW2[c * (h + 1) + j];
          }
          const gb = g + l2 * m.W2[c * (h + 1) + h];
          vW2[c * (h + 1) + h] = mom * vW2[c * (h + 1) + h] - lr * gb;
          m.W2[c * (h + 1) + h] += vW2[c * (h + 1) + h];
        }
        for (let j = 0; j < h; j++) {
          const dz = dhid[j] * (1 - hid[j] * hid[j]);
          for (let d = 0; d < f; d++) {
            const gi = dz * x[d] + l2 * m.W1[j * (f + 1) + d];
            vW[j * (f + 1) + d] = mom * vW[j * (f + 1) + d] - lr * gi;
            m.W1[j * (f + 1) + d] += vW[j * (f + 1) + d];
          }
          const gb = dz + l2 * m.W1[j * (f + 1) + f];
          vW[j * (f + 1) + f] = mom * vW[j * (f + 1) + f] - lr * gb;
          m.W1[j * (f + 1) + f] += vW[j * (f + 1) + f];
        }
      } else {
        for (let c = 0; c < classes; c++) {
          const g = dlog[c];
          for (let d = 0; d < f; d++) {
            const gi = g * x[d] + l2 * m.W[c * (f + 1) + d];
            vW[c * (f + 1) + d] = mom * vW[c * (f + 1) + d] - lr * gi;
            m.W[c * (f + 1) + d] += vW[c * (f + 1) + d];
          }
          const gb = g + l2 * m.W[c * (f + 1) + f];
          vW[c * (f + 1) + f] = mom * vW[c * (f + 1) + f] - lr * gb;
          m.W[c * (f + 1) + f] += vW[c * (f + 1) + f];
        }
      }
    }

    if (epoch === 1 || epoch % opt.logEvery === 0 || epoch === opt.epochs) {
      history.push({
        epoch,
        loss: Number((epochLoss / n).toFixed(5)),
        trainAccuracy: Number((correct / n).toFixed(4)),
      });
    }
  }

  return history;
}

function evaluate(m, data, split, reports) {
  const idx = split === 'train' ? data.trainIdx : data.testIdx;
  const f = m.features;
  const classes = m.classes;
  const confusion = [];
  for (let c = 0; c < classes; c++) confusion.push(new Array(classes).fill(0));
  let correct = 0;
  let lossSum = 0;
  const x = new Float64Array(f);

  for (const i of idx) {
    for (let d = 0; d < f; d++) x[d] = data.X[i * f + d];
    const { logits } = forward(m, x);
    const p = softmax(logits);
    const pred = argmax(logits);
    lossSum += -Math.log(Math.max(p[data.y[i]], 1e-12));
    confusion[data.y[i]][pred] += 1;
    if (pred === data.y[i]) correct++;
  }

  const out = { split, n: idx.length, classNames: Array.from({ length: classes }, (_, c) => 'class ' + c) };
  for (const r of reports || []) {
    if (r.kind === 'accuracy') out.accuracy = Number((correct / idx.length).toFixed(4));
    if (r.kind === 'loss') out.loss = Number((lossSum / idx.length).toFixed(4));
    if (r.kind === 'confusion') {
      const top = Math.min(r.top || classes, classes);
      out.confusion = { labels: out.classNames.slice(0, top), matrix: confusion.slice(0, top).map((row) => row.slice(0, top)) };
    }
  }
  const trueCounts = new Array(classes).fill(0);
  for (const i of idx) trueCounts[data.y[i]] += 1;
  out.majorityBaseline = Number((Math.max(...trueCounts) / idx.length).toFixed(4));
  out.classBalance = trueCounts.map((v) => Number((v / idx.length).toFixed(3)));
  return out;
}

export const KILN = {
  dataset,
  model,
  train,
  evaluate,
  accuracy: () => ({ kind: 'accuracy' }),
  loss: () => ({ kind: 'loss' }),
  confusion: (top) => ({ kind: 'confusion', top }),
};
