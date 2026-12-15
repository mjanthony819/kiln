# Design notes

Kiln is deliberately small: a complete language in about a thousand lines, with
no dependencies. These notes record the decisions that shaped it.

## Pipeline

```
source text
  -> lexer      tokens with line and column
  -> parser     AST of blocks, settings and values
  -> checker    a validated plan, or diagnostics
  -> codegen    JavaScript source
  -> runtime    datasets, model, SGD, evaluation
```

Each stage is a separate module with one job, and the boundary between them is a
plain data structure. That is what makes the stages testable on their own: the
test suite feeds hand-written source to the lexer, the parser, and the checker
without ever training a model.

## Why newlines are not significant

Most block-structured languages need newlines or semicolons to separate
settings. Kiln does not, because every setting has the shape `name ":" value`,
so the parser always knows where a value ends: the next token pair that looks
like a setting starts a new one. The gain is that the same program can be
written across fifteen lines or on one, which matters when a specification is
pasted into a bug report or a chat message.

The cost is that a missing `:` produces an error at the following name rather
than at the omission. The checker's messages carry both the line and the column,
so the report still points at the right place.

## The plan is the intermediate representation

`check()` does not return the AST. It returns a plan: a flat object with every
default applied, every range validated, and every name resolved. Code
generation never looks at the AST, so it cannot be fooled by an unusual spelling
or an omitted setting. This is the same reason compilers lower to an IR before
emitting code.

## Generated code is the executed code

The playground does not interpret the AST. It generates JavaScript and runs it
with `new Function('KILN', code)`, passing the runtime in. Two consequences:

- The **Generated JS** tab cannot drift from what ran, because it is what ran.
- The runtime is a normal module with normal functions, so the command line and
  the browser share exactly one implementation.

`new Function` on generated code is safe here because the code generator emits
only literals taken from a validated plan. It never interpolates raw source
text, so a `.kiln` file cannot inject JavaScript. That is a deliberate boundary:
the language's values are numbers, strings, booleans and names, and each one is
serialised through `JSON.stringify` or `Number()`.

## Determinism

Every source of randomness is seeded from the program: the dataset from
`seed`, the weight initialisation from `seed + 977`, the shuffle order from
`seed + 31`. Two runs of the same source therefore produce identical numbers,
which is what lets the test suite assert on accuracy thresholds and what lets a
reader trust that the reported table came from the program above it.

## Diagnostics

The checker collects every problem it can find rather than stopping at the first
one, and each message names the allowed values:

```
unknown dataset setting "colour"; allowed: source, features, classes, samples, split, seed, normalize
unknown loss; available: softmax_cross_entropy, hinge
```

A language this small can afford to be exhaustive about what it accepts, and a
user who is told the allowed list does not have to go and read the docs.

## What was left out, and why

- **No user-defined functions or variables.** The domain is a training run, not
  general computation. Adding expressions would mean adding a type system, and
  the language would stop being checkable in one pass.
- **No file or network input.** Datasets are generated in-process. This keeps
  the language hermetic: a program cannot depend on a file that is not there,
  and there is no data licensing question in a submission.
- **One optimiser.** SGD with momentum covers the datasets here. A second
  optimiser would be a second code path to test without teaching the language
  anything new.
- **No autodiff.** Two model shapes with hand-written backward passes are easier
  to verify than a general graph engine, and the point of the project is the
  language, not the tensor library.

## Where it would go next

A `data` block that reads a declared schema (with the same checking applied to
columns), an `ensemble` block that composes two models, and a `--emit` flag that
writes the generated JavaScript to a file so a Kiln program can be committed
next to the run it produced.
