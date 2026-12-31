'use strict';
// Run with node tests/neural.cjs. Uses the exact browser bundle, no network.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const test = require('node:test');
const tf = require('../vendor/tf.min.js');
const source = fs.readFileSync(path.resolve(__dirname, '../src/neural.js'), 'utf8');
const Neural = Function('tf', source + '\nreturn Neural;')(tf);
const cfg = Object.freeze({seed: 42, lr: .003, l2: .00001, dropout: .3, softWeight: .65,
  epochsLarge: 3, epochsSmall: 3, batchSize: 24, validationSplit: .25, patience: 14});
const X = [[1, 0], [1, .05], [0, 1], [.05, 1]].map(row => Float32Array.from(row));
const Y = [0, 0, 1, 1];
const data = {X, Y, nOut: 2, cfg};

test('Stratification never excludes a response from training', () => {
  for (let n = 2; n < 80; n++) {
    for (const classes of [2, 5, 15, n]) {
      const labels = Array.from({length: n}, (_, i) => i % classes);
      const a = Neural.split(labels, cfg);
      assert.deepEqual(a, Neural.split(labels, cfg));
      const all = a.trainIndices.concat(a.valIndices);
      assert.equal(new Set(all).size, n);
      assert.equal(all.length, n);
      assert.ok(a.trainIndices.length >= 2);
      assert.deepEqual(new Set(a.trainIndices.map(i => labels[i])), new Set(labels));
      if (classes >= n) assert.equal(a.valIndices.length, 0);
    }
  }
  assert.equal(Neural.split(Y, {...cfg, validationSplit: 0}).valIndices.length, 0);
});

test('Seeded CPU runs match, best weights are restored, students inherit the split', async () => {
  await tf.setBackend('cpu');
  const count = tf.memory().numTensors;
  const trace = [];
  const a = await Neural.fit({...data, onEpoch: row => trace.push(row)});
  assert.equal(trace.length, cfg.epochsLarge);
  assert.equal(a.valCount, 1);
  assert.equal(a.trainCount, 3);
  const scores = Neural.predict(a.model, X);
  const v = a.valIndices[0];
  const best = trace[a.bestEpoch - 1].valLoss;
  assert.ok(Math.abs(best + Math.log(scores[v][Y[v]])) < 1e-6);
  assert.ok(best <= Math.min(...trace.map(row => row.valLoss)) + 1e-6);
  const b = await Neural.fit(data);
  assert.deepEqual(scores, Neural.predict(b.model, X));
  Neural.dispose(b.model);
  const c = await Neural.fit({...data, teacher: a.model, cfg: {...cfg, validationSplit: 0, seed: 30}});
  assert.deepEqual(a.valIndices, c.valIndices);
  assert.deepEqual(a.trainIndices, c.trainIndices);
  assert.ok(c.model.countParams() < a.model.countParams());
  assert.deepEqual(Neural.predict(a.model, X), scores);
  const afterTraining = tf.memory().numTensors;
  for (let i = 0; i < 20; i++) {
    for (const row of Neural.predict(c.model, X)) assert.ok(Math.abs(row[0] + row[1] - 1) < 1e-5);
  }
  assert.equal(tf.memory().numTensors, afterTraining);
  Neural.dispose(a.model);
  Neural.dispose(c.model);
  Neural.dispose(c.model);
  assert.equal(tf.memory().numTensors, count);
});

test('Stop works during both fits, failed callbacks leave no tensors behind', async () => {
  await tf.setBackend('cpu');
  const count = tf.memory().numTensors;
  let stop = false;
  const interrupt = {...data, onEpoch() { stop = true; }, shouldStop: () => stop};
  const a = await Neural.fit(interrupt);
  assert.equal(a.epochs, 1);
  assert.equal(a.stopped, true);
  stop = false;
  const b = await Neural.fit({...interrupt, teacher: a.model});
  assert.equal(b.epochs, 1);
  assert.equal(b.stopped, true);
  Neural.dispose(a.model);
  Neural.dispose(b.model);
  await assert.rejects(Neural.fit({...data, onEpoch(){ throw Error('test failure'); }}), /test failure/);
  await assert.rejects(Neural.fit({...data, split: {trainIndices: [0,1,2], valIndices: [2]}}), /indices/);
  assert.equal(tf.memory().numTensors, count);
});

test('Embedded student checkpoint recognises all 43 training examples and matches the feature map', async () => {
  await tf.setBackend('cpu');
  const start = tf.memory().numTensors;
  const combined = ['data', 'corpus', 'storage'].map(name =>
    fs.readFileSync(path.resolve(__dirname, '../src/' + name + '.js'), 'utf8')).join('\n');
  const {Corpus, ModelIO, starterPairs} = Function('tf', 'module', combined +
    '\nreturn {Corpus, ModelIO, starterPairs};')(tf, undefined);
  const blob = new Blob([fs.readFileSync(path.resolve(__dirname, '../vendor/starter.json'))]);
  const {model, meta} = await ModelIO.fromBundle(blob);
  try {
    assert.equal(starterPairs.length, 43);
    assert.deepEqual(meta.trainingData, starterPairs);
    assert.equal(meta.trainingSplit.valIndices.length, 0);
    assert.equal(model.countParams(), 24139);
    const corpus = Corpus.build(starterPairs, meta.cfg);
    assert.deepEqual({...corpus.vocab}, meta.vocab);
    assert.deepEqual({...corpus.idf}, meta.idf);
    assert.deepEqual(corpus.outputList, meta.outputList);
    const scores = Neural.predict(model, starterPairs.map(p => corpus.vector(p.input)));
    const decoded = scores.map(row => meta.outputList[row.indexOf(Math.max(...row))]);
    assert.deepEqual(decoded, starterPairs.map(p => p.output));
  } finally {
    Neural.dispose(model);
  }
  assert.equal(tf.memory().numTensors, start);
});
