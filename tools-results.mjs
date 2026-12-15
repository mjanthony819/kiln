// Produce the measured results table in README.md from the shipped samples.
import { readFileSync } from 'node:fs';
import { parse } from './parser.js';
import { check } from './checker.js';
import { generate } from './codegen.js';
import { KILN } from './runtime.js';

const names = ['blobs', 'moons', 'spiral', 'xor'];
const rows = [];
for (const name of names) {
  const src = readFileSync(new URL('./' + name + '.kiln', import.meta.url), 'utf8');
  const { plan, ok } = check(parse(src));
  if (!ok) throw new Error(name + ' does not compile');
  const started = Date.now();
  const res = new Function('KILN', generate(plan))(KILN);
  const ms = Date.now() - started;
  const m = res.metrics;
  rows.push('| ' + name + ' | ' + plan.model.kind + (plan.model.hidden ? ' (' + plan.model.hidden + ' hidden)' : '') + ' | ' + plan.train.epochs + ' | ' + (m.accuracy * 100).toFixed(1) + '% | ' + (m.majorityBaseline * 100).toFixed(1) + '% | ' + m.n + ' | ' + ms + ' ms |');
}
console.log('| sample | model | epochs | test accuracy | majority baseline | test rows | run time |');
console.log('| --- | --- | --- | --- | --- | --- | --- |');
for (const r of rows) console.log(r);
