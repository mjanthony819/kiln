#!/usr/bin/env node
// kiln run <file.kiln>   - compile and run a Kiln program from the command line.
// kiln check <file.kiln> - compile only, print diagnostics.
import { readFileSync } from 'node:fs';
import { parse } from './parser.js';
import { check } from './checker.js';
import { generate } from './codegen.js';
import { KILN } from './runtime.js';

const [cmd, file] = process.argv.slice(2);
if (!cmd || !file) {
  console.error('usage: node kiln.mjs <run|check> <file.kiln>');
  process.exit(2);
}

let src;
try {
  src = readFileSync(file, 'utf8');
} catch (e) {
  console.error('cannot read ' + file + ': ' + e.message);
  process.exit(2);
}

function report(diagnostics) {
  for (const d of diagnostics) {
    console.error((d.severity === 'warning' ? 'warning' : 'error') + ' line ' + d.line + ':' + d.col + ': ' + d.message);
  }
}

let ast;
try {
  ast = parse(src);
} catch (e) {
  report([{ severity: 'error', message: e.message, line: e.line, col: e.col }]);
  process.exit(1);
}

const { plan, diagnostics, ok } = check(ast);
report(diagnostics);
if (!ok) process.exit(1);
if (cmd === 'check') { console.log('ok'); process.exit(0); }

const code = generate(plan);
const started = Date.now();
const res = new Function('KILN', code)(KILN);
const ms = Date.now() - started;

console.log('# ' + file);
console.log('dataset   ' + plan.dataset.source + '  features ' + plan.dataset.features + '  classes ' + plan.dataset.classes + '  seed ' + plan.dataset.seed);
console.log('model     ' + plan.model.kind + (plan.model.hidden ? ' hidden ' + plan.model.hidden : ''));
console.log('training  ' + plan.train.epochs + ' epochs, sgd rate ' + plan.train.rate + ', loss ' + plan.train.loss + ', l2 ' + plan.train.l2);
if (res.metrics) {
  const m = res.metrics;
  console.log('split     ' + m.split + ' (' + m.n + ' rows)');
  console.log('accuracy  ' + (m.accuracy * 100).toFixed(2) + '%   majority baseline ' + (m.majorityBaseline * 100).toFixed(2) + '%');
  if (m.loss !== undefined) console.log('loss      ' + m.loss.toFixed(4));
  if (m.confusion) {
    console.log('confusion (rows = true, columns = predicted)');
    for (let i = 0; i < m.confusion.matrix.length; i++) {
      console.log('  ' + m.confusion.labels[i].padEnd(9) + m.confusion.matrix[i].map((v) => String(v).padStart(6)).join(''));
    }
  }
}
console.log('ran in ' + ms + ' ms');
