# Kiln - Syntax Summit submission

**Event:** Syntax Summit: Invent. Compile. Inspire. (Devpost event 30764)
**Deadline:** January 14, 2027, 5:00pm PKT

## What it is

Kiln is a domain-specific language for describing model training. A program is a
`dataset` block, a `model` declaration, a `train` block and an `evaluate` block.
The compiler lexes it, parses it, checks every setting against the language's
rules, and generates the JavaScript that actually trains the model.

The domain is machine learning experiments. The problem it solves is that a
training script buries the experiment in plumbing, so two experiments that differ
by one hyperparameter differ by two hundred lines. In Kiln the experiment is the
whole program, and an invalid experiment is refused before any compute is spent.

## Why it is a language and not a config file

- Errors arrive with a line and a column, before a weight is initialised.
- The settings are lowered to a plan and then to readable JavaScript, which the
  playground shows in a tab and executes through `new Function`. The code on
  screen is the code that ran.
- The seed is part of the program, so the report is reproducible.

## What is included

- `lexer.js`, `parser.js`, `checker.js`, `codegen.js`, `runtime.js`: the language, in five modules with no dependencies.
- `index.html`, `styles.css`, `app.js`: the playground, with an editor, a sample
  picker, and Report / Generated JS / Diagnostics tabs.
- `*.kiln` samples: four programs from a linear baseline to a hidden-layer model.
- `kiln.mjs`: command-line runner (`run` and `check`).
- `tests.mjs`: 28 tests over every stage; `PASS 28 of 28`.
- `DESIGN.md`: the design decisions behind the language.
- `README.md`: the grammar, the settings table, generated code, measured results
  and the limits.

## Measured results

Run through the shipped code on held-out test splits:

| sample | model | test accuracy | majority baseline |
| --- | --- | --- | --- |
| blobs | softmax | 98.0% | 34.7% |
| moons | mlp (32 hidden) | 89.3% | 50.7% |
| spiral | mlp (32 hidden) | 70.0% | 33.9% |
| xor | mlp (16 hidden) | 93.1% | 54.4% |

Measured in the deployed playground. The same xor and spiral programs with a
linear model score 61.9% and 58.3%, which is the evidence that the hidden layer
is doing the work. Within one engine a seed makes a run exactly repeatable; two
engines can differ on the harder samples (spiral is 70.0% in the playground and
81.7% under Node), and the README states that rather than rounding it away.

## Limits

Four synthetic datasets, one optimiser, two model kinds, CPU only. The checker
validates settings and shapes, not arbitrary expressions, because the language
has none. Accuracy on synthetic data shows the compiler and trainer work; it
says nothing about a real dataset. The README states all of this in the same
words.

## Provenance

Code MIT, no runtime dependencies, no external data. Built with AI assistance:
the language, compiler, runtime, tests and documentation were produced by an AI
agent on the account holder's behalf, and every number reported here was produced
by running the shipped code.
