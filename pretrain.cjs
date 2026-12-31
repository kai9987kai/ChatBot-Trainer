'use strict';
// Run node pretrain.cjs with Node 18+ to rebuild the local starter checkpoint.
// Set SOURCE_DATE_EPOCH (Unix seconds) to reproduce a creation timestamp.
const fs = require('node:fs');
const path = require('node:path');
const {createHash} = require('node:crypto');
const assert = require('node:assert/strict');
const tf = require('./vendor/tf.min.js');
const modules = ['data', 'corpus', 'neural', 'storage']
  .map(name => fs.readFileSync(path.join(__dirname, 'src', name + '.js'), 'utf8')).join('\n');
const {starterPairs, Corpus, Neural, ModelIO} =
  Function('tf', 'module', modules + '\nreturn {starterPairs,Corpus,Neural,ModelIO};')(tf, undefined);

const cfg = Object.freeze({
  seed: 42, ngram: 2, minTokenLength: 1, lr: .003, l2: .00001, dropout: .30,
  softWeight: .65, epochsLarge: 55, epochsSmall: 65, batchSize: 24, validationSplit: .15, patience: 14
});

async function main() {
  await tf.setBackend('cpu');
  await tf.ready();
  const start = tf.memory().numTensors;
  const labels = new Map();
  for (const pair of starterPairs) if (!labels.has(pair.output)) labels.set(pair.output, labels.size);
  const split = Neural.split(starterPairs.map(p => labels.get(p.output)), cfg);
  const corpus = Corpus.build(split.trainIndices.map(i => starterPairs[i]), cfg);
  const {vocab, idf, outputList, tokenizer} = corpus;
  const indexes = new Map(outputList.map((label, i) => [label, i]));
  const X = starterPairs.map(p => corpus.vector(p.input));
  const Y = starterPairs.map(p => indexes.get(p.output));
  const data = {X, Y, nOut: outputList.length, cfg, split};
  console.log('TensorFlow.js', tf.version.tfjs, tf.getBackend(), 'features', X[0].length, 'classes', data.nOut);
  const metrics = run => {
    const predictions = Neural.predict(run.model, X);
    const hits = rows => rows.filter(i => predictions[i].indexOf(Math.max(...predictions[i])) === Y[i]).length;
    const trainHits = hits(run.trainIndices);
    console.log(JSON.stringify({
      params: run.model.countParams(), epochs: run.epochs, bestEpoch: run.bestEpoch,
      trainHits, trainCount: run.trainCount, valHits: run.valCount ? hits(run.valIndices) : null,
      valCount: run.valCount, minimumTrainingTopScore: Math.min(...run.trainIndices.map(i => Math.max(...predictions[i])))
    }));
    return trainHits / run.trainCount;
  };

  let teacher, student, reloaded;
  try {
    teacher = await Neural.fit(data);
    console.log('Teacher'); metrics(teacher);
    student = await Neural.fit({...data, teacher: teacher.model});
    console.log('Student');
    const trainAccuracy = metrics(student);
    const timestamp = process.env.SOURCE_DATE_EPOCH;
    const createdAt = new Date((timestamp ? Number(timestamp) : Math.floor(Date.now()/1000)) * 1000).toISOString();
    const meta = {version: 3, createdAt, cfg, vocab, idf, outputList, dataset: starterPairs, trainingData: starterPairs,
      trainingSplit: split, kind: 'small', tokenizer, trainAccuracy};
    const bundle = await ModelIO.encode(student.model, meta);
    const bytes = JSON.stringify(bundle);
    reloaded = await ModelIO.fromBundle(new Blob([bytes]));
    assert.deepEqual(Neural.predict(reloaded.model, X), Neural.predict(student.model, X));
    const sha256 = data => createHash('sha256').update(data).digest('hex');
    console.log('Round-trip predictions identical. SOURCE_DATE_EPOCH=' + Date.parse(createdAt) / 1000);
    console.log('Weight SHA-256', sha256(Buffer.from(bundle.weightsBase64, 'base64')));
    console.log('Bundle SHA-256', sha256(bytes));
    fs.writeFileSync(path.join(__dirname, 'vendor', 'starter.json'), bytes);
  } finally {
    Neural.dispose(reloaded?.model);
    Neural.dispose(student?.model);
    Neural.dispose(teacher?.model);
    assert.equal(tf.memory().numTensors, start);
  }
}
main().catch(error => { console.error(error); process.exitCode = 1; });
