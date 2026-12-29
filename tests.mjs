// Kiln test suite. No dependencies: node tests.mjs
import { readFileSync } from 'node:fs';
import { parse } from './parser.js';
import { check } from './checker.js';
import { generate } from './codegen.js';
import { KILN } from './runtime.js';

let passed = 0;
const failures = [];

function test(name, fn) {
  try {
    fn();
    passed++;
  } catch (e) {
    failures.push(name + ': ' + e.message);
  }
}

function assert(cond, message) {
  if (!cond) throw new Error(message);
}

function assertThrows(fn, pattern, label) {
  try {
    fn();
  } catch (e) {
    assert(pattern.test(e.message), label + ' threw the wrong message: ' + e.message);
    return;
  }
  throw new Error(label + ' did not throw');
}

const read = (p) => readFileSync(new URL(p, import.meta.url), 'utf8');
const sample = (name) => read('./' + name + '.kiln');

function compile(src) {
  const ast = parse(src);
  const result = check(ast);
  return { ...result, code: result.ok ? generate(result.plan) : null };
}

function runSource(src) {
  const c = compile(src);
  assert(c.ok, 'expected a clean compile, got: ' + JSON.stringify(c.diagnostics));
  return new Function('KILN', c.code)(KILN);
}

test('whole-program diagnostics carry a position', () => {
  // The checker reports a missing block on the program node itself; before the
  // node had a position the CLI printed "line undefined:undefined" and the page
  // showed the message with no line to jump to.
  const c = compile('');
  assert(!c.ok, 'an empty program compiled');
  assert(c.diagnostics.length === 3, 'expected three missing-block diagnostics, got ' + c.diagnostics.length);
  for (const d of c.diagnostics) {
    assert(d.line === 1 && d.col === 1, 'diagnostic has no position: ' + JSON.stringify(d));
  }
  assert(/dataset/.test(c.diagnostics[0].message), 'first diagnostic should be about the dataset block');

  const noTrain = compile('dataset d {\n  source: inline("blobs")\n}\n\nmodel softmax\n');
  assert(!noTrain.ok, 'a program without a train block compiled');
  assert(noTrain.diagnostics.some((d) => /train block/.test(d.message) && d.line === 1 && d.col === 1),
    'the missing train block should be reported at the start of the program');
});

test('every diagnostic points at a line and column', () => {
  const broken = [
    '',
    'model softmax',
    'dataset d { source: inline("blobs") }',
    'dataset d { source: inline("blobs") samples: "many" }',
    'dataset d { source: inline("blobs") source: inline("moons") }\nmodel softmax\n',
    'dataset d { source: inline("nope") }\nmodel softmax\n',
    'dataset d { source: inline("blobs") }\nmodel nope\n',
  ];
  for (const src of broken) {
    const c = compile(src);
    assert(!c.ok, 'expected a refusal for: ' + src);
    for (const d of c.diagnostics) {
      assert(Number.isInteger(d.line) && d.line >= 1, 'no line for "' + d.message + '" in: ' + src);
      assert(Number.isInteger(d.col) && d.col >= 1, 'no column for "' + d.message + '" in: ' + src);
    }
  }
});

test('lexer rejects an unterminated string', () => {
  assertThrows(() => parse('dataset d { source: inline("blobs) }'), /unterminated string/, 'unterminated string');
});

test('lexer rejects a malformed number', () => {
  assertThrows(() => parse('dataset d { samples: 1.2.3 }'), /malformed number/, 'malformed number');
});

test('lexer rejects unknown characters', () => {
  assertThrows(() => parse('dataset d { samples: 12 $ }'), /unexpected character/, 'unexpected character');
});

test('comments are ignored', () => {
  const ast = parse('# leading comment\ndataset d { source: inline("blobs") } # trailing\n');
  assert(ast.datasets.length === 1, 'comment handling broke the parse');
});

test('parser reports a missing closing brace', () => {
  assertThrows(() => parse('dataset d { source: inline("blobs")'), /missing/, 'missing brace');
});

test('parser rejects an unknown top-level word', () => {
  assertThrows(() => parse('flatten everything'), /expected "dataset"/, 'top-level word');
});

test('parser rejects a keyword used as a name', () => {
  assertThrows(() => parse('dataset train { }'), /keyword/, 'keyword as name');
});

test('parser accepts a model without a block', () => {
  const ast = parse('model softmax');
  assert(ast.models.length === 1 && ast.models[0].entries.length === 0, 'bare model declaration failed');
});

test('parser keeps call arguments with names', () => {
  const ast = parse('train { optimizer: sgd(rate: 0.1, epochs: 5) }');
  const args = ast.train.entries[0].value.args;
  assert(args[0].key === 'rate' && args[1].key === 'epochs', 'named arguments were not preserved');
});

test('all four samples compile without errors', () => {
  for (const name of ['blobs', 'moons', 'spiral', 'xor']) {
    const c = compile(sample(name));
    assert(c.ok, name + ' did not compile: ' + JSON.stringify(c.diagnostics));
  }
});

test('checker rejects an unknown dataset setting', () => {
  const c = compile('dataset d { source: inline("blobs") colour: 3 } model softmax train { optimizer: sgd(rate: 0.1, epochs: 5) }');
  assert(!c.ok && /unknown dataset setting/.test(c.diagnostics[0].message), 'unknown setting was accepted');
});

test('checker rejects a duplicated setting', () => {
  const c = compile('dataset d { source: inline("blobs") split: 0.7 split: 0.8 } model softmax train { optimizer: sgd(rate: 0.1, epochs: 5) }');
  assert(!c.ok && /more than once/.test(JSON.stringify(c.diagnostics)), 'duplicate setting was accepted');
});

test('checker rejects a split outside its range', () => {
  const c = compile('dataset d { source: inline("blobs") split: 1.4 } model softmax train { optimizer: sgd(rate: 0.1, epochs: 5) }');
  assert(!c.ok && /at most 0.95/.test(JSON.stringify(c.diagnostics)), 'out-of-range split was accepted');
});

test('checker rejects a non-integer epoch count', () => {
  const c = compile('dataset d { source: inline("blobs") } model softmax train { optimizer: sgd(rate: 0.1, epochs: 5.5) }');
  assert(!c.ok && /whole number/.test(JSON.stringify(c.diagnostics)), 'fractional epochs were accepted');
});

test('checker rejects an unknown loss', () => {
  const c = compile('dataset d { source: inline("blobs") } model softmax train { optimizer: sgd(rate: 0.1, epochs: 5) loss: cross_entropy }');
  assert(!c.ok && /unknown loss/.test(JSON.stringify(c.diagnostics)), 'unknown loss was accepted');
});

test('checker rejects a dataset shape the generator cannot build', () => {
  const c = compile('dataset d { source: inline("moons") features: 5 } model softmax train { optimizer: sgd(rate: 0.1, epochs: 5) }');
  assert(!c.ok && /2 dimensions/.test(JSON.stringify(c.diagnostics)), 'moons accepted 5 features');
});

test('checker rejects a missing optimizer', () => {
  const c = compile('dataset d { source: inline("blobs") } model softmax train { loss: hinge }');
  assert(!c.ok && /needs an optimizer/.test(JSON.stringify(c.diagnostics)), 'missing optimizer was accepted');
});

test('checker rejects an unknown model', () => {
  const c = compile('dataset d { source: inline("blobs") } model transformer train { optimizer: sgd(rate: 0.1, epochs: 5) }');
  assert(!c.ok && /unknown model/.test(JSON.stringify(c.diagnostics)), 'unknown model was accepted');
});

test('checker points at the line of the problem', () => {
  const src = 'dataset d {\n  source: inline("blobs")\n  split: 2\n}\nmodel softmax\ntrain { optimizer: sgd(rate: 0.1, epochs: 5) }';
  const c = compile(src);
  const error = c.diagnostics.find((d) => d.severity === 'error');
  assert(error && error.line === 3, 'expected the split error on line 3, got ' + JSON.stringify(error));
});

test('codegen is deterministic', () => {
  const a = compile(sample('blobs')).code;
  const b = compile(sample('blobs')).code;
  assert(a === b, 'two compiles of the same source produced different code');
});

test('generated code carries the settings through', () => {
  const code = compile(sample('moons')).code;
  assert(/hidden: 32/.test(code), 'hidden layer size missing from generated code');
  assert(/rate: 0.15/.test(code), 'learning rate missing from generated code');
  assert(/KILN\.train\(/.test(code), 'generated code does not call the trainer');
});

test('training is reproducible for a fixed seed', () => {
  const src = sample('blobs');
  const a = runSource(src).metrics;
  const b = runSource(src).metrics;
  assert(JSON.stringify(a) === JSON.stringify(b), 'two runs with the same seed disagreed');
});

test('blobs is learned well above the majority baseline', () => {
  const m = runSource(sample('blobs')).metrics;
  assert(m.accuracy > 0.9, 'blobs accuracy was only ' + m.accuracy);
  assert(m.accuracy > m.majorityBaseline + 0.3, 'blobs barely beat the majority baseline');
});

test('a hidden layer is what makes xor learnable', () => {
  const mlp = runSource(sample('xor')).metrics;
  const linearSrc = sample('xor').replace(/model mlp \{[^}]*\}/, 'model softmax');
  const linear = runSource(linearSrc).metrics;
  assert(mlp.accuracy > 0.9, 'mlp accuracy on xor was only ' + mlp.accuracy);
  assert(linear.accuracy < 0.75, 'a linear model should not solve xor, but scored ' + linear.accuracy);
});

test('xor is learned by the mlp model', () => {
  const m = runSource(sample('xor')).metrics;
  assert(m.accuracy > 0.85, 'xor accuracy was only ' + m.accuracy);
});

test('confusion matrix rows sum to the class counts', () => {
  const m = runSource(sample('spiral')).metrics;
  assert(m.confusion, 'no confusion matrix was produced');
  const total = m.confusion.matrix.reduce((sum, row) => sum + row.reduce((a, b) => a + b, 0), 0);
  assert(total === m.n, 'confusion matrix counted ' + total + ' rows but the split has ' + m.n);
});

test('history logs the requested epochs', () => {
  const res = runSource(sample('blobs'));
  const epochs = res.history.map((p) => p.epoch);
  assert(epochs.includes(1) && epochs.includes(300), 'history did not log epoch 1 and the final epoch: ' + epochs.join(','));
});

test('an evaluate block without reports still trains', () => {
  const src = 'dataset d { source: inline("blobs") samples: 200 } model softmax train { optimizer: sgd(rate: 0.1, epochs: 20) }';
  const res = runSource(src);
  assert(res.metrics === null, 'expected no metrics without an evaluate block');
  assert(res.history.length >= 1, 'training history was empty');
});

if (failures.length) {
  console.error('FAIL ' + failures.length + ' of ' + (passed + failures.length) + ' tests');
  for (const f of failures) console.error('  - ' + f);
  process.exit(1);
}
console.log('PASS ' + passed + ' of ' + passed + ' tests');
