// Kiln 0.1 lexer. Tokens carry line/col so every later stage can point at source.
export const TT = Object.freeze({
  IDENT: 'ident',
  NUMBER: 'number',
  STRING: 'string',
  PUNCT: 'punct',
  EOF: 'eof',
});

const PUNCT = new Set(['{', '}', '(', ')', '[', ']', ':', ',']);

export class LexError extends Error {
  constructor(message, line, col) {
    super(message);
    this.name = 'LexError';
    this.line = line;
    this.col = col;
  }
}

export function lex(src) {
  const tokens = [];
  let i = 0;
  let line = 1;
  let col = 1;
  const at = (k = 0) => src[i + k];

  while (i < src.length) {
    const c = src[i];

    if (c === '\n') { i++; line++; col = 1; continue; }
    if (c === ' ' || c === '\t' || c === '\r') { i++; col++; continue; }
    if (c === '#') {
      while (i < src.length && src[i] !== '\n') { i++; col++; }
      continue;
    }

    if (/[A-Za-z_]/.test(c)) {
      const startLine = line, startCol = col, s = i;
      while (i < src.length && /[A-Za-z0-9_]/.test(src[i])) { i++; col++; }
      tokens.push({ type: TT.IDENT, value: src.slice(s, i), line: startLine, col: startCol });
      continue;
    }

    if (/[0-9]/.test(c) || (c === '.' && /[0-9]/.test(at(1) || ''))) {
      const startLine = line, startCol = col, s = i;
      let dots = 0;
      while (i < src.length && /[0-9.]/.test(src[i])) {
        if (src[i] === '.') dots++;
        i++; col++;
      }
      const text = src.slice(s, i);
      if (dots > 1) throw new LexError('malformed number "' + text + '": only one decimal point is allowed', startLine, startCol);
      if (text.endsWith('.')) throw new LexError('malformed number "' + text + '": no digits after the decimal point', startLine, startCol);
      tokens.push({ type: TT.NUMBER, value: Number(text), raw: text, line: startLine, col: startCol });
      continue;
    }

    if (c === '"') {
      const startLine = line, startCol = col;
      i++; col++;
      let out = '';
      while (i < src.length && src[i] !== '"') {
        if (src[i] === '\\') {
          const e = src[i + 1];
          if (e === '"' || e === '\\') { out += e; i += 2; col += 2; continue; }
          throw new LexError('unknown escape "\\' + (e === undefined ? '' : e) + '" in string literal', line, col);
        }
        if (src[i] === '\n') throw new LexError('unterminated string literal', startLine, startCol);
        out += src[i]; i++; col++;
      }
      if (i >= src.length) throw new LexError('unterminated string literal', startLine, startCol);
      i++; col++;
      tokens.push({ type: TT.STRING, value: out, line: startLine, col: startCol });
      continue;
    }

    if (PUNCT.has(c)) {
      tokens.push({ type: TT.PUNCT, value: c, line, col });
      i++; col++;
      continue;
    }

    throw new LexError('unexpected character "' + c + '"', line, col);
  }

  tokens.push({ type: TT.EOF, value: '', line, col });
  return tokens;
}
