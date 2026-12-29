// Kiln 0.1 parser: recursive descent over the token stream, producing a plain AST.
import { lex, TT } from './lexer.js';

export class ParseError extends Error {
  constructor(message, line, col) {
    super(message);
    this.name = 'ParseError';
    this.line = line;
    this.col = col;
  }
}

const KEYWORDS = new Set(['dataset', 'model', 'train', 'evaluate', 'on', 'true', 'false']);

function describe(t) {
  if (t.type === TT.EOF) return 'end of file';
  if (t.type === TT.STRING) return 'string "' + t.value + '"';
  if (t.type === TT.NUMBER) return 'number ' + (t.raw === undefined ? t.value : t.raw);
  return '"' + t.value + '"';
}

export function parse(src) {
  const tokens = lex(src);
  let p = 0;
  const peek = (k = 0) => tokens[Math.min(p + k, tokens.length - 1)];
  const advance = () => tokens[p++];
  const isPunct = (v, k = 0) => peek(k).type === TT.PUNCT && peek(k).value === v;
  const isWord = (v, k = 0) => peek(k).type === TT.IDENT && peek(k).value === v;
  const fail = (t, msg) => { throw new ParseError(msg, t.line, t.col); };

  function expectPunct(v) {
    const t = peek();
    if (!(t.type === TT.PUNCT && t.value === v)) fail(t, 'expected "' + v + '" but found ' + describe(t));
    return advance();
  }

  function expectName() {
    const t = peek();
    if (t.type !== TT.IDENT) fail(t, 'expected a name but found ' + describe(t));
    if (KEYWORDS.has(t.value)) fail(t, '"' + t.value + '" is a keyword and cannot be used as a name');
    return advance();
  }

  function parseValue() {
    const t = peek();

    if (t.type === TT.NUMBER) {
      advance();
      return { kind: 'number', value: t.value, raw: t.raw, line: t.line, col: t.col };
    }
    if (t.type === TT.STRING) {
      advance();
      return { kind: 'string', value: t.value, line: t.line, col: t.col };
    }
    if (t.type === TT.PUNCT && t.value === '[') {
      advance();
      const items = [];
      while (!isPunct(']')) {
        items.push(parseValue());
        if (isPunct(',')) { advance(); continue; }
        break;
      }
      expectPunct(']');
      return { kind: 'list', items, line: t.line, col: t.col };
    }
    if (t.type === TT.IDENT) {
      if (t.value === 'true' || t.value === 'false') {
        advance();
        return { kind: 'bool', value: t.value === 'true', line: t.line, col: t.col };
      }
      advance();
      if (isPunct('(')) {
        advance();
        const args = [];
        while (!isPunct(')')) {
          if (peek().type === TT.IDENT && isPunct(':', 1)) {
            const k = advance();
            expectPunct(':');
            args.push({ key: k.value, value: parseValue(), line: k.line, col: k.col });
          } else {
            const v = parseValue();
            args.push({ key: null, value: v, line: v.line, col: v.col });
          }
          if (isPunct(',')) { advance(); continue; }
          break;
        }
        expectPunct(')');
        return { kind: 'call', name: t.value, args, line: t.line, col: t.col };
      }
      if (isPunct('{')) {
        return { kind: 'block', entries: parseEntries(), line: t.line, col: t.col };
      }
      return { kind: 'ident', name: t.value, line: t.line, col: t.col };
    }

    fail(t, 'expected a value but found ' + describe(t));
  }

  function parseEntries() {
    expectPunct('{');
    const entries = [];
    while (!isPunct('}')) {
      if (peek().type === TT.EOF) fail(peek(), 'unexpected end of file: a "}" is missing');
      const k = expectName();
      expectPunct(':');
      const value = parseValue();
      entries.push({ key: k.value, value, line: k.line, col: k.col });
    }
    expectPunct('}');
    return entries;
  }

  function parseProgram() {
    // The program node carries the start of the file so the checker's
    // whole-program diagnostics ("a program needs one train block") have a
    // position to point at instead of rendering as "line undefined".
    const prog = { datasets: [], models: [], train: null, evaluate: null, line: 1, col: 1 };

    while (peek().type !== TT.EOF) {
      const t = peek();
      if (isWord('dataset')) {
        advance();
        const name = expectName();
        const entries = parseEntries();
        prog.datasets.push({ kind: 'dataset', name: name.value, entries, line: t.line, col: t.col });
        continue;
      }
      if (isWord('model')) {
        advance();
        const name = expectName();
        const entries = isPunct('{') ? parseEntries() : [];
        prog.models.push({ kind: 'model', name: name.value, entries, line: t.line, col: t.col });
        continue;
      }
      if (isWord('train')) {
        advance();
        if (prog.train) fail(t, 'only one train block is allowed');
        prog.train = { kind: 'train', entries: parseEntries(), line: t.line, col: t.col };
        continue;
      }
      if (isWord('evaluate')) {
        advance();
        if (prog.evaluate) fail(t, 'only one evaluate block is allowed');
        let split = 'test';
        if (isWord('on')) {
          advance();
          split = expectName().value;
        }
        prog.evaluate = { kind: 'evaluate', split, entries: parseEntries(), line: t.line, col: t.col };
        continue;
      }
      fail(t, 'unexpected ' + describe(t) + ' at the top level; expected "dataset", "model", "train" or "evaluate"');
    }

    return prog;
  }

  return parseProgram();
}
