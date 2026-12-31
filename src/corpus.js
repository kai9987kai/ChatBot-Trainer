// All learned feature coordinates live in a corpus snapshot. Only neural batches
// need dense vectors. Retrieval uses inverted lists of [document, weight, ...].
const Corpus = (() => {
  'use strict';
  const inputs = ['input', 'prompt', 'user', 'question', 'query', 'instruction'];
  const outputs = ['output', 'response', 'bot', 'answer', 'completion', 'assistant'];
  const containers = [
    'rawData',
    'pairs',
    'dataset',
    'conversationalRawData',
    'conversations',
    'messages',
    'turns',
    'data',
    'examples',
  ];

  function fold(text) {
    return String(text ?? '')
      .normalize('NFKC')
      .toLowerCase()
      .replace(/[’‘]/g, "'")
      .replace(/[“”]/g, '"')
      .replace(/[‐‑–—]/g, '-')
      .replace(/\s+/gu, ' ')
      .trim();
  }

  function key(text) {
    const value = fold(text);
    let end = value.length;
    while (end && '?!.。؟'.includes(value[end - 1])) end--;
    return value.slice(0, end).trimEnd() || value;
  }

  function field(obj, names) {
    for (const name of names) {
      const v = obj?.[name];
      if (typeof v === 'string' || typeof v === 'number' || typeof v === 'boolean') {
        const text = String(v).trim();
        if (text) return text;
      }
    }
    return '';
  }

  function clean(pairs) {
    const seen = new Set(),
      result = [];
    for (const row of pairs || []) {
      const tuple = Array.isArray(row);
      const input = field(row, tuple ? [0] : inputs);
      const output = field(row, tuple ? [1] : outputs);
      if (!input || !output) continue;
      // Structured keys keep separators in the data unambiguous. Different
      // answers to the same prompt remain visible for conflict resolution.
      const id = JSON.stringify([key(input), fold(output)]);
      if (seen.has(id)) continue;
      seen.add(id);
      result.push({ input, output });
    }
    return result;
  }

  function extract(data) {
    const result = [];
    const role = (obj) => field(obj, ['role', 'speaker', 'from']).toLowerCase();
    const message = (obj) => field(obj, ['text', 'content', 'value', 'message']);
    function walk(node, depth) {
      if (!node || typeof node !== 'object') return;
      if (depth > 64) throw Error('Dataset nesting exceeds 64 levels.');
      if (Array.isArray(node)) {
        if (node.length === 2 && field(node, [0]) && field(node, [1])) {
          result.push(node);
          return;
        }
        for (let i = 0; i < node.length; i++) {
          const a = node[i],
            b = node[i + 1];
          if (['user', 'human'].includes(role(a)) && ['bot', 'assistant', 'gpt', 'model'].includes(role(b))) {
            result.push({ input: message(a), output: message(b) });
          }
          walk(a, depth + 1);
        }
      } else {
        if (field(node, inputs) && field(node, outputs)) result.push(node);
        for (const name of containers) if (node[name]) walk(node[name], depth + 1);
      }
    }
    walk(data, 0);
    return result;
  }

  // Count delimiters only outside the first record's quoted cells.
  function delimiter(text) {
    let quoted = false,
      tabs = 0,
      commas = 0;
    for (const c of text) {
      if (c === '"') quoted = !quoted;
      if (quoted) continue;
      if (c === '\r' || c === '\n') break;
      if (c === '\t') tabs++;
      if (c === ',') commas++;
    }
    return tabs ? '\t' : commas ? ',' : '';
  }

  function table(text) {
    const sep = delimiter(text);
    if (!sep) throw Error('Expected JSON, JSONL or two columns separated by commas or tabs.');
    const result = [];
    let colA = 0,
      colB = 1,
      width = 2,
      first = true;
    let cell = '',
      row = [],
      quoted = false,
      closed = false,
      record = 0;
    function pushRow() {
      record++;
      if (!row.some((x) => x.trim())) return;
      if (first) {
        first = false;
        const names = row.map(fold);
        const a = names.findIndex((x) => inputs.includes(x));
        const b = names.findIndex((x) => outputs.includes(x));
        if (a !== -1 && b !== -1) {
          colA = a;
          colB = b;
          width = row.length;
          return;
        }
      }
      if (row.length !== width) {
        throw Error('Invalid columns in record ' + record + '. Quote fields containing delimiters.');
      }
      result.push({ input: row[colA], output: row[colB] });
    }
    for (let i = 0; i <= text.length; i++) {
      const c = i === text.length ? '\n' : text[i];
      if (quoted) {
        if (c !== '"') cell += c;
        else if (text[i + 1] === '"') {
          cell += '"';
          i++;
        } else {
          quoted = false;
          closed = true;
        }
      } else if (c === sep || c === '\r' || c === '\n') {
        row.push(cell);
        cell = '';
        closed = false;
        if (c !== sep) {
          pushRow();
          row = [];
          if (c === '\r' && text[i + 1] === '\n') i++;
        }
      } else if (closed) {
        if (!/\s/.test(c))
          throw Error('Unexpected text after a closing quote in record ' + (record + 1) + '.');
      } else if (c === '"' && !cell.trim()) {
        cell = '';
        quoted = true;
      } else cell += c;
    }
    if (quoted) throw Error('Missing closing quote in record ' + (record + 1) + '.');
    return result;
  }

  function parse(text) {
    text = String(text ?? '').trim();
    if (!text) return [];
    if (!/^[\[{]/.test(text)) return clean(table(text));
    let payload;
    try {
      payload = JSON.parse(text);
    } catch {
      payload = text
        .split(/\r\n?|\n/)
        .map((line, i) => {
          if (!line.trim()) return null;
          try {
            return JSON.parse(line);
          } catch {
            throw Error('Invalid JSON document or JSONL record on line ' + (i + 1) + '.');
          }
        })
        .filter(Boolean);
    }
    return clean(extract(payload));
  }

  // Match v2.5's training tokenizer exactly when loading its weights.
  function legacyWords(text) {
    return String(text || '')
      .toLowerCase()
      .replace(/[’‘]/g, "'")
      .replace(/[“”]/g, '"')
      .replace(/[^a-z0-9_+\-.'?\s]/g, ' ')
      .replace(/\s+/g, ' ')
      .trim()
      .split(/\s+/);
  }
  function stem(word) {
    if (word.length < 4) return word;
    return word
      .replace(/(ingly|edly)$/, '')
      .replace(/(ing|ers|ies|ied|ed|ly|es|s)$/, '')
      .replace(/(ation)$/, 'ate');
  }
  function unicodeWords(text) {
    return fold(text).match(/[\p{L}\p{N}\p{M}_]+(?:['.\-][\p{L}\p{N}\p{M}_]+)*(?:\+{1,2}|#)?|\p{S}/gu) || [];
  }
  function counts(tokens) {
    const tally = Object.create(null);
    for (const t of tokens) tally[t] = (tally[t] || 0) + 1;
    return tally;
  }
  function charCounts(words) {
    const tally = Object.create(null);
    for (const w of words) {
      // Hyphenation variants such as TF-IDF / TFIDF share the character
      // channel, while their word tokens and exact keys stay distinct.
      const chars = ['\x02', ...w.replace(/-/g, ''), '\x03'];
      for (let i = 0; i < chars.length - 1; i++) {
        const two = chars[i] + chars[i + 1];
        tally[two] = (tally[two] || 0) + 1;
        if (i + 2 < chars.length) {
          const three = two + chars[i + 2];
          tally[three] = (tally[three] || 0) + 1;
        }
      }
    }
    return tally;
  }
  const bound = (x) => Math.min(1, Math.max(0, x));
  function build(pairs, cfg = {}, meta = null) {
    const legacy = !!meta && (Number(meta.version) === 2 || meta.tokenizer === 'legacy');
    const tokenizer = legacy ? 'legacy' : 'unicode';
    const ngram = Math.max(1, Math.min(8, Math.trunc(meta?.cfg?.ngram ?? cfg.ngram) || 2));
    const minLength = Math.max(1, Math.trunc(meta?.cfg?.minTokenLength ?? cfg.minTokenLength) || 1);
    const vocab = Object.assign(Object.create(null), meta?.vocab);
    const idf = Object.assign(Object.create(null), meta?.idf);
    const outputList = meta ? meta.outputList.slice() : Array.from(new Set(pairs.map((p) => p.output)));
    let width = Object.keys(vocab).length;
    const docs = pairs.map(({ input, output }) => ({ input, output }));
    const wordPost = new Map(),
      charPost = new Map(),
      exactPost = new Map();
    const inverse = (n) => Math.log((docs.length + 1) / (n + 1)) + 1;
    function tokenize(text) {
      const words = (legacy ? legacyWords(text) : unicodeWords(text)).filter((w) => w.length >= minLength);
      const roots = words.map((w) => {
        if (legacy) return stem(w);
        return /^[a-z]+$/.test(w) && !/(ss|us|is)$/.test(w) ? stem(w) || w : w;
      });
      const tokens = roots.slice();
      for (let n = 2; n <= ngram; n++) {
        for (let i = 0; i + n <= roots.length; i++) {
          tokens.push(roots.slice(i, i + n).join(legacy ? '_' : ' '));
        }
      }
      return { words, roots, tokens };
    }
    function append(index, term, i, weight) {
      let list = index.get(term);
      if (!list) index.set(term, (list = []));
      list.push(i, weight);
    }
    docs.forEach(({ input }, i) => {
      const { words, tokens } = tokenize(input);
      append(exactPost, key(input), i, 1);
      for (const t of new Set(tokens)) {
        if (!meta && vocab[t] == null) vocab[t] = width++;
      }
      const tf = counts(tokens);
      for (const t of Object.keys(tf)) if (vocab[t] != null) append(wordPost, t, i, tf[t] / tokens.length);
      const chars = charCounts(words);
      for (const g of Object.keys(chars)) append(charPost, g, i, Math.sqrt(chars[g]));
    });
    if (!meta) for (const [t, list] of wordPost) idf[t] = inverse(list.length / 2);
    const charIDF = Object.create(null);
    for (const [g, list] of charPost) charIDF[g] = inverse(list.length / 2);
    function normalizePost(index, weights) {
      const norms = new Float64Array(docs.length);
      for (const [t, list] of index) {
        for (let i = 0; i < list.length; i += 2) {
          const weight = (list[i + 1] *= weights[t]);
          norms[list[i]] += weight * weight;
        }
      }
      for (let i = 0; i < norms.length; i++) norms[i] = Math.sqrt(norms[i]) || 1;
      for (const list of index.values()) {
        for (let i = 0; i < list.length; i += 2) list[i + 1] /= norms[list[i]];
      }
    }
    normalizePost(wordPost, idf);
    normalizePost(charPost, charIDF);

    function wordWeights(tokens) {
      const tf = counts(tokens);
      let norm = 0;
      for (const t of Object.keys(tf)) {
        if (vocab[t] == null) {
          delete tf[t];
          continue;
        }
        const weight = (tf[t] = (tf[t] / tokens.length) * (idf[t] || 1));
        norm += weight * weight;
      }
      return { tf, norm: Math.sqrt(norm) || 1 };
    }
    function vector(text) {
      const { tf, norm } = wordWeights(tokenize(text).tokens);
      const result = new Float32Array(width);
      // Preserve v2's float32 rounding before normalization as well as after.
      for (const t of Object.keys(tf)) result[vocab[t]] = Math.fround(tf[t]) / norm;
      return result;
    }
    // Optional English question framing is weak evidence. Give technical
    // terms a second retrieval pass while retaining the full-query cosine.
    const framing =
      /^(?:(?:please|can you|could you|would you|tell me about|tell me|what does|what is|what are|why use|how do|how does|define|explain|describe|a|an|the)\s+)+/i;
    function search(text, k = 5, fuzzy = true) {
      if (!fuzzy || !k) return rawSearch(text, k, fuzzy);
      const prompt = key(text),
        focus = prompt.replace(framing, '').replace(/\s+(mean|work)$/, '');
      const take = Math.max(k, 10);
      const main = rawSearch(text, take, true);
      if (main[0]?.exact) return main.slice(0, k);
      if (focus && focus !== prompt) {
        const ranked = new Map(main.map((m) => [m.index, m]));
        for (const m of rawSearch(focus, take, true)) {
          if (m.score < 0.34) continue;
          let candidate = ranked.get(m.index);
          if (!candidate) {
            const a = wordWeights(tokenize(text).tokens),
              b = wordWeights(tokenize(m.input).tokens);
            const dot = Object.keys(a.tf).reduce((t, x) => t + a.tf[x] * (b.tf[x] || 0), 0);
            candidate = { ...m, score: 0, cosine: bound(dot / (a.norm * b.norm)), exact: false };
            main.push(candidate);
            ranked.set(m.index, candidate);
          }
          const ref = key(m.input).replace(framing, '');
          const score = ref.replace(/[\s-]/g, '') === focus.replace(/[\s-]/g, '') ? 0.94 : m.score * 0.88;
          if (score > candidate.score) {
            candidate.score = score;
            candidate.focus = focus;
          }
        }
      }
      // Treat a substituted term in an otherwise identical template cautiously.
      // E.g. a different place or product can flip the correct reply.
      const words = unicodeWords(prompt);
      for (const m of main) {
        if (m.score < 0.14 || words.length < 3) continue;
        const ref = unicodeWords(m.input);
        if (ref.length !== words.length) continue;
        const diff = words.filter((w, i) => w !== ref[i]);
        if (diff.length !== 1) continue;
        const j = words.findIndex((w, i) => w !== ref[i]);
        const a = new Set(Object.keys(charCounts([words[j]]))),
          b = Object.keys(charCounts([ref[j]]));
        const overlap = (2 * b.filter((x) => a.has(x)).length) / (a.size + b.length || 1);
        if (
          overlap < 0.28 &&
          !m.focus &&
          !['u', 'you', 'a', 'an', 'the', 'this', 'that', 'your', 'my', 'is', 'are'].includes(words[j])
        ) {
          m.substitution = [ref[j], words[j]];
          m.score *= 0.3;
        }
      }
      return main.sort((a, b) => b.score - a.score || a.index - b.index).slice(0, k);
    }
    function rawSearch(text, k = 5, fuzzy = true) {
      const limit = Math.min(docs.length, Math.max(0, Math.trunc(k) || 0));
      if (!limit) return [];
      const { words, roots, tokens } = tokenize(text);
      const { tf, norm } = wordWeights(tokens);
      const coverage = roots.filter((t) => vocab[t] != null).length / (roots.length || 1);
      const matches = new Map();
      function add(list, weight, channel) {
        if (!list) return;
        for (let j = 0; j < list.length; j += 2) {
          const index = list[j];
          let row = matches.get(index);
          if (!row) matches.set(index, (row = { index, cosine: 0, char: 0, exact: 0 }));
          row[channel] += weight * list[j + 1];
        }
      }
      add(exactPost.get(key(text)), 1, 'exact');
      for (const t of Object.keys(tf)) add(wordPost.get(t), tf[t] / norm, 'cosine');
      if (fuzzy) {
        const chars = charCounts(words);
        let sum = 0;
        for (const g of Object.keys(chars)) {
          // Include unknown grams in the query norm. A single overlapping
          // substring cannot yield a perfect match on an unrelated sentence.
          const weight = (chars[g] = Math.sqrt(chars[g]) * (charIDF[g] || inverse(1)));
          sum += weight * weight;
        }
        const length = Math.sqrt(sum) || 1;
        for (const g of Object.keys(chars)) add(charPost.get(g), chars[g] / length, 'char');
      }
      const ranked = [];
      const compare = (a, b) => b.score - a.score || b.exact - a.exact || a.index - b.index;
      for (const row of matches.values()) {
        row.cosine = bound(row.cosine);
        // A query with just one familiar word can have cosine 1 when
        // projected onto the vocabulary. Discount its unknown words. The
        // character channel can rescue typos if there is strong overlap.
        const lexical = row.cosine * coverage ** 2;
        const character = bound(row.char) ** 1.4;
        row.score = row.exact
          ? 1
          : fuzzy
            ? bound(Math.max(0.76 * lexical + 0.24 * character, 0.11 * lexical + 0.89 * character))
            : lexical;
        // Bounded insertion avoids sorting the entire candidate set for small k.
        if (limit > 32) ranked.push(row);
        else {
          let i = ranked.length;
          while (i && compare(row, ranked[i - 1]) < 0) i--;
          if (i < limit) ranked.splice(i, 0, row);
          if (ranked.length > limit) ranked.pop();
        }
      }
      if (limit > 32) {
        ranked.sort(compare);
        if (ranked.length > limit) ranked.length = limit;
      }
      for (let i = 0; ranked.length < limit && i < docs.length; i++) {
        if (!matches.has(i)) ranked.push({ index: i, exact: 0, score: 0, cosine: 0 });
      }
      return ranked.map(({ index, exact, score, cosine }) => ({
        index,
        ...docs[index],
        exact: !!exact,
        score,
        cosine,
      }));
    }
    return { vocab, idf, outputList, tokenizer, vector, search };
  }
  return { key, clean, parse, build };
})();
