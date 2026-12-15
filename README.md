# Kiln

A small language for describing model training. You write the experiment as a
specification, the compiler checks it before anything runs, and it emits the
JavaScript that actually trains the model. The report you read is the output of
that generated code, not of a hidden notebook.

```
dataset blobs {
  source: inline("blobs")
  features: 4
  classes: 3
  split: 0.75
  seed: 7
}

model softmax

train {
  optimizer: sgd(rate: 0.15, epochs: 300, momentum: 0.9)
  loss: softmax_cross_entropy
  regularize: l2(0.0005)
  log: every(50)
}

evaluate on test {
  report: accuracy
  report: confusion(top: 3)
}
```

That is a complete program: eleven settings, no boilerplate, and the compiler
will refuse it with a line and column if any of those settings is wrong.

## Why a language instead of a script

Training scripts bury the experiment in plumbing: data loading, weight
initialisation, the optimiser loop, metric bookkeeping. Two scripts that differ
by one hyperparameter can differ by two hundred lines. Kiln makes the experiment
the whole program, so a diff between two experiments is a diff of the
experiment.

Making it a language rather than a config file buys three things a config file
cannot:

- **Errors before compute.** A misspelled setting, a split of 1.4, an epoch
  count of 5.5, a dataset shape the generator cannot build: each is reported at
  its line and column before a single weight is initialised.
- **A compiler, not a loader.** The settings are lowered into an explicit plan
  and then into JavaScript you can read, diff and keep next to the results.
- **Determinism as a property of the language.** The seed is part of the
  program, so the same source always produces the same numbers.

## Quick start

Browser playground: open `index.html` (or the GitHub Pages build). Pick a
sample, press **Run**, read the report, then open the **Generated JS** tab to see
the code that produced it.

Command line, no dependencies:

```
node kiln.mjs run blobs.kiln
node kiln.mjs check moons.kiln     # compile only
node tests.mjs                             # the test suite
```

## How it is built

| Stage | File | What it does |
| --- | --- | --- |
| Lexer | `lexer.js` | characters to tokens, with line and column on every token |
| Parser | `parser.js` | recursive descent to an AST; errors carry the position of the offending token |
| Checker | `checker.js` | settings, ranges, whole numbers, dataset shape, model and loss names; produces the plan |
| Code generator | `codegen.js` | plan to readable JavaScript |
| Runtime | `runtime.js` | datasets, model, SGD with momentum, evaluation; no dependencies |

The playground executes the generated JavaScript through `new Function`, so the
**Generated JS** tab is exactly the program that ran. There is no second code
path that could disagree with it.

## The language

```
program    := (dataset | model | train | evaluate)*
dataset    := "dataset" name "{" settings "}"
model      := "model" name ("{" settings "}")?
train      := "train" "{" settings "}"
evaluate   := "evaluate" ("on" ("test" | "train"))? "{" reports "}"
settings   := (name ":" value)*
reports    := ("report" ":" report)*
value      := number | string | "true" | "false" | name | list | call | block
call       := name "(" (name ":" value ("," name ":" value)*)? ")"
list       := "[" (value ("," value)*)? "]"
```

Newlines are whitespace. A setting ends where the next `name ":"` begins, so a
program can be written on one line or spread out without changing its meaning.
`#` starts a comment that runs to the end of the line.

### Settings

| Block | Setting | Type | Range | Default |
| --- | --- | --- | --- | --- |
| dataset | `source` | `inline("name")` | `blobs`, `moons`, `spiral`, `xor` | required |
| dataset | `features` | whole number | 2-12 | 2 |
| dataset | `classes` | whole number | 2-6 | 2 |
| dataset | `samples` | whole number | 60-20000 | 600 |
| dataset | `split` | number | 0.5-0.95 (train fraction) | 0.75 |
| dataset | `seed` | whole number | 0-1000000 | 1 |
| dataset | `normalize` | `true`/`false` | | `true` |
| model | name | `softmax` or `mlp` | | required |
| model | `hidden` | whole number | 2-64 | 16 for `mlp` |
| train | `optimizer` | `sgd(rate:, epochs:, momentum:)` | rate 0.0001-1, epochs 1-5000, momentum 0-0.99 | required |
| train | `loss` | `softmax_cross_entropy` or `hinge` | | `softmax_cross_entropy` |
| train | `regularize` | `l2(strength)` or `none` | 0-1 | none |
| train | `log` | `every(epochs)` | 1-5000 | every 50 |
| evaluate | `report` | `accuracy`, `loss`, `confusion(top:)` | top 2-6 | none |

### Diagnostics

Every stage reports the position of the problem, and the checker lists the
allowed values rather than only saying no:

```
$ node kiln.mjs check broken.kiln
error line 3:3: "split" must be at most 0.95, got 1.4
error line 7:20: unknown loss; available: softmax_cross_entropy, hinge
```

## Generated code

`blobs.kiln` compiles to this, which is what runs:

```js
const data = KILN.dataset({
  source: "blobs",
  features: 4,
  classes: 3,
  samples: 600,
  split: 0.75,
  seed: 7,
  normalize: true,
});

const model = KILN.model({
  kind: "softmax",
  features: data.features,
  classes: data.classes,
  hidden: null,
});

const history = KILN.train(model, data, {
  optimizer: "sgd",
  rate: 0.15,
  epochs: 300,
  momentum: 0.9,
  loss: "softmax_cross_entropy",
  l2: 0.0005,
  logEvery: 50,
});

const metrics = KILN.evaluate(model, data, "test", [KILN.accuracy(), KILN.confusion(3)]);
```

## Measured results

These are the numbers the shipped samples produce, run through the shipped code
on the held-out test split. Reproduce them with `node tools-results.mjs`.

| sample | model | epochs | test accuracy | majority baseline | test rows |
| --- | --- | --- | --- | --- | --- |
| blobs | softmax | 300 | 98.0% | 34.7% | 150 |
| moons | mlp (32 hidden) | 800 | 89.3% | 50.7% | 140 |
| spiral | mlp (32 hidden) | 500 | 70.0% | 33.9% | 180 |
| xor | mlp (16 hidden) | 1000 | 93.1% | 54.4% | 160 |

Those are measured in the deployed playground. The majority baseline is the score
of always predicting the most common class in that split. It is in the table
because a single accuracy number says little on its own.

The same programs with `model softmax` instead of `model mlp` score 61.9% on xor
and 58.3% on spiral, so the hidden layer earns its place on xor in particular.

One honest caveat about reproducibility: within one JavaScript engine the seed
makes a run exactly repeatable, but two engines can land on slightly different
numbers on the harder samples. The spiral sample trains to 70.0% in the
playground and 81.7% under Node on the same seed, because stochastic gradient
descent on that data is sensitive to last-bit differences in the transcendental
functions. The seed removes run-to-run variation, not engine-to-engine variation.
That is a real limit of this runtime, not something to round away.

## Tests

`node tests.mjs` runs 28 tests over every stage: lexer errors, parser errors
with positions, checker rejections, code generation determinism, training
determinism for a fixed seed, and accuracy thresholds for the samples. Current
state: `PASS 28 of 28`.

## Limits

Stated plainly, because the language is small on purpose:

- Four synthetic datasets, generated in-process. No CSV loading, no external
  data, so no licence questions and no data pipeline.
- One optimiser (SGD with momentum), one regulariser (L2), two model kinds
  (multinomial softmax and a single hidden layer).
- Whole-batch-per-epoch SGD on the CPU, single threaded. The largest sample here
  trains in under three seconds; this is not a framework for large models.
- The checker validates settings and shapes. It is not a type system for
  arbitrary expressions, because the language has no user-defined expressions
  beyond setting values.
- Accuracy on synthetic data says nothing about real datasets. The numbers above
  are evidence that the compiler and trainer work, not evidence about any real
  problem.

## Licence and provenance

Code: MIT. No third-party runtime dependencies. The datasets are generated by
`runtime.js` from a seeded PRNG, so there is no external data to license.

Built with AI assistance: the language, compiler, runtime, tests, documentation
and this file were produced by an AI agent working under the account holder's
direction, and every number in this file was produced by running the shipped code.
