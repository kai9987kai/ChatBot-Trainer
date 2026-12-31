'use strict';
// Run with: node --test tests/corpus.test.cjs
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const code = ['corpus', 'data'].map(name =>
  fs.readFileSync(path.join(__dirname, '../src/', name + '.js'), 'utf8')).join('\n');
const {Corpus, starterPairs} = Function(code + '\nreturn {Corpus, starterPairs};')();
const index = Corpus.build(starterPairs, {ngram: 2, minTokenLength: 1});
const pair = (input, output) => ({input, output});

test('All 43 starter prompts resolve correctly before training', () => {
  assert.equal(starterPairs.length, 43);
  for (const p of starterPairs) {
    const [r] = index.search(' ' + p.input.toUpperCase() + '?', 1);
    assert.equal(r.output, p.output);
    assert.equal(r.exact, true);
    assert.equal(r.score, 1);
    assert.ok(Math.abs(r.cosine - 1) < 1e-10);
  }
});

test('Parsing preserves nested v2 conversations, aliases and role-based chat', () => {
  const text = JSON.stringify({
    rawData: [pair('A', 'First')],
    pairs: [{prompt: 'B', response: 'Second'}, ['C', 'Third']],
    dataset: [{user: 'D', bot: 'Fourth'}],
    conversationalRawData: [[{speaker: 'user', text: 'E'}, {speaker: 'bot', text: 'Fifth'}]],
    conversations: [{messages: [{role: 'system', content: 'context'},
      {role: 'user', content: 'F'}, {role: 'assistant', content: 'Sixth'}]}]
  });
  assert.deepEqual(Corpus.parse(text), [pair('A', 'First'), pair('B', 'Second'), pair('C', 'Third'),
    pair('D', 'Fourth'), pair('E', 'Fifth'), pair('F', 'Sixth')]);
  assert.deepEqual(Corpus.parse('\uFEFF{"input":"one","output":"1"}\n\n{"question":"two","answer":2}'),
    [pair('one', '1'), pair('two', '2')]);
});

test('CSV and TSV accept quoted multiline fields, embedded quotes and column aliases', () => {
  assert.deepEqual(Corpus.parse('response,ID,prompt\r\n"He said ""hi"",\nagain",1,Hello\r\n'),
    [pair('Hello', 'He said "hi",\nagain')]);
  assert.deepEqual(Corpus.parse('user\tbot\nQ\t"One, two\tand three"'), [pair('Q', 'One, two\tand three')]);
  assert.deepEqual(Corpus.parse('a,b\nc,d'), [pair('a', 'b'), pair('c', 'd')]);
  assert.throws(() => Corpus.parse('input,output\n"oops,no'), /quote/);
  assert.throws(() => Corpus.parse('input,output\na,b,c'), /columns/);
  assert.throws(() => Corpus.parse('{"input":"oops","output":}'), /JSON/);
});

test('Duplicate cleanup keeps conflicting answers, punctuation and Unicode distinct', () => {
  const pairs = Corpus.clean([
    null, {}, pair([], 'answer'), pair('blank', '  '), pair('  Hello  ', 'Here'),
    pair('HELLO!', 'here'), pair('hello', 'Elsewhere'), pair('C#','Language'), pair('C++', 'Language'),
    pair('नमस्ते', 'Hi'), pair('你好', 'Hi'), pair('👋', 'Hi'), pair('café', 'Coffee'),
    pair('cafe\u0301', 'coffee'), pair('__proto__', 'constructor'), pair('constructor', '__proto__')
  ]);
  assert.equal(pairs.length, 10);
  const c = Corpus.build(pairs);
  assert.equal(c.tokenizer, 'unicode');
  assert.deepEqual(c.search('hello', 2).map(x => x.output), ['Here', 'Elsewhere']);
  for (const p of pairs.slice(2)) {
    assert.equal(c.search(p.input, 1)[0].input, p.input);
    assert.ok(c.vector(p.input).some(x => x > 0));
  }
});

test('Character fallback supports unseen spellings without inflating TF-IDF cosine', () => {
  for (const [query, target] of [['helo', 'hello'], ['TF-IDF', 'what is tfidf'],
    ['what is distilation?', 'what is distillation'], ['how are u', 'how are you']]) {
    const [r] = index.search(query, 1);
    assert.equal(r.input, target);
    assert.ok(r.score > 0.5 && !r.exact);
  }
  assert.equal(index.search('helo', 1)[0].cosine, 0);
  assert.equal(index.search('helo', 1, false)[0].score, 0);
  const [noisy] = index.search('hello xxxxx yyyyy zzzzz', 1);
  assert.equal(noisy.cosine, 1);
  assert.ok(noisy.score < 0.35);
  assert.ok(index.search('what is the weather today', 1)[0].score < 0.35);
});

test('Sparse retrieval agrees with dense cosine for all documents and keeps stable ordering', () => {
  for (const q of ['how are you', 'word embeddings', 'hello world', 'what is', 'unseen', '']) {
    const results = index.search(q, starterPairs.length);
    assert.deepEqual(index.search(q, 5), results.slice(0, 5));
    assert.equal(new Set(results.map(x => x.index)).size, starterPairs.length);
    let last = 1;
    const v = index.vector(q);
    for (const r of results) {
      const u = index.vector(r.input);
      const dot = u.reduce((sum, x, j) => sum + x * v[j], 0);
      assert.ok(Math.abs(r.cosine - dot) < 1e-6);
      assert.ok(r.score >= 0 && r.score <= last);
      last = r.score;
    }
  }
  assert.deepEqual(Corpus.build([]).search('x'), []);
  assert.deepEqual(index.search('x', 0), []);
});

test('V2.5 tokenizer preserves original feature order and exact float32 values', () => {
  // Fixture obtained from the original buildVocab and tfidfVec with the three
  // prompts "words? I’m 2", "explaining, “it”" and "2 words?" in that order.
  const a = 1.2876820724517808, b = 1.6931471805599454;
  const meta = {
    version: 2, cfg: {ngram: 2, minTokenLength: 1}, outputList: ['0','1','2'],
    vocab: {'2': 2, 'words?': 0, "i'm": 1, "words?_i'm": 3, "i'm_2": 4,
      explain: 5, it: 6, explain_it: 7, '2_words?': 8},
    idf: {'2': a, 'words?': a, "i'm": b, "words?_i'm": b, "i'm_2": b,
      explain: b, it: b, explain_it: b, '2_words?': b}
  };
  const saved = Corpus.build([pair('Unrelated new prompt', 'Other reply')], {ngram: 1}, meta);
  assert.equal(saved.tokenizer, 'legacy');
  assert.deepEqual(saved.outputList, meta.outputList);
  assert.deepEqual([...saved.vector('i’m 2 words? and explaining.')], [
    0.3730219602584839, 0.49047908186912537, 0.3730219602584839, 0,
    0.49047908186912537, 0, 0, 0, 0.49047908186912537
  ]);
});

test('Corpus snapshots preserve predictions across a metadata round-trip and later edits', () => {
  const pairs = starterPairs.map(p => ({...p}));
  const original = Corpus.build(pairs);
  const meta = JSON.parse(JSON.stringify({...original, version: 3}));
  pairs[0].input = 'changed prompt';
  pairs[0].output = 'changed reply';
  const model = Corpus.build(pairs, {}, meta);
  assert.equal(original.search('hello', 1)[0].input, 'hello');
  assert.deepEqual(model.vector('hello'), original.vector('hello'));
  assert.deepEqual(model.outputList, original.outputList);
  assert.equal(model.vector('changed prompt').length, Object.keys(original.vocab).length);
});

test('Question framing preserves evidence and discounts changed template terms', () => {
  for(const text of ['What is the capital of Portugal?', 'what is the capital of japan']){
    const [r]=index.search(text);
    assert.ok(r.score<.35);
  }
  const [q]=index.search('Can you explain n-grams?');
  assert.equal(q.input,'what are n grams');
  assert.equal(q.focus,'n-grams');
  assert.equal(index.search('Define gradient descent')[0].output,starterPairs[24].output);
  const synthetic=Corpus.build([pair('price for product 123','a'),pair('unrelated','b')]);
  assert.ok(synthetic.search('price for product 999')[0].score<.35);
});
