/* The dataset and feature map are immutable for the duration of a fit. */
const Neural = (() => {
  'use strict';

  const splits = new WeakMap();
  const disposed = new WeakSet();

  // Keep initialisation, sampling and dropout on independent deterministic streams.
  function random(seed) {
    let state = seed >>> 0;
    return () => {
      let z = (state = (state + 0x6d2b79f5) >>> 0);
      z = Math.imul(z ^ (z >>> 15), z | 1);
      z ^= z + Math.imul(z ^ (z >>> 7), z | 61);
      return ((z ^ (z >>> 14)) >>> 0) / 4294967296;
    };
  }
  function shuffle(rows, rng) {
    for (let i = rows.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [rows[i], rows[j]] = [rows[j], rows[i]];
    }
    return rows;
  }

  // Keep at least one training example per response. A corpus with only
  // singleton classes has no meaningful validation split for this classifier.
  function split(Y, cfg) {
    const rng = random(cfg.seed);
    const fraction = Math.min(0.95, Math.max(0, +cfg.validationSplit || 0));
    const grouped = new Map();
    Y.forEach((label, i) => {
      if (!grouped.has(label)) grouped.set(label, []);
      grouped.get(label).push(i);
    });
    const target = fraction
      ? Math.min(
          Math.max(0, Y.length - 2),
          Y.length - grouped.size,
          Math.max(1, Math.round(Y.length * fraction)),
        )
      : 0;
    const holdout = new Set();
    if (target > 0) {
      // Allocate the next sample to the class with the largest quota deficit.
      // Randomise before sorting so equal quotas do not favour the first class.
      const choices = [];
      for (const rows of grouped.values()) {
        shuffle(rows, rng);
        for (let i = 0; i < rows.length - 1; i++) {
          choices.push({ index: rows[i], deficit: rows.length * fraction - i });
        }
      }
      shuffle(choices, rng).sort((a, b) => b.deficit - a.deficit);
      for (let i = 0; i < target; i++) holdout.add(choices[i].index);
    }
    const trainIndices = [],
      valIndices = [];
    Y.forEach((_, i) => (holdout.has(i) ? valIndices : trainIndices).push(i));
    return { trainIndices, valIndices };
  }

  function dispose(model) {
    if (!model || disposed.has(model)) return;
    const optimizer = model.optimizer;
    model.dispose();
    // Custom Adam instances are owned by the caller in TensorFlow.js.
    if (optimizer && !model.isOptimizerOwned) optimizer.dispose();
    disposed.add(model);
  }

  function network(nIn, nOut, cfg, small) {
    const m = tf.sequential();
    const rng = random(cfg.seed ^ (small ? 0xd17511 : 0x7eac));
    const seed = () => 1 + Math.floor(rng() * 2147483646);
    function dense(units, input = false, final = false) {
      const options = {
        units,
        activation: final ? 'softmax' : 'relu',
        kernelInitializer: tf.initializers.glorotUniform({ seed: seed() }),
      };
      if (input) options.inputShape = [nIn];
      if (!small && !final && cfg.l2 > 0) {
        options.kernelRegularizer = tf.regularizers.l2({ l2: cfg.l2 });
      }
      m.add(tf.layers.dense(options));
    }
    try {
      if (small) {
        dense(96, true);
        m.add(tf.layers.dropout({ rate: 0.15, seed: seed() }));
        dense(48);
      } else {
        dense(384, true);
        m.add(tf.layers.batchNormalization({ momentum: 0.9 }));
        m.add(tf.layers.dropout({ rate: cfg.dropout, seed: seed() }));
        dense(192);
        m.add(tf.layers.dropout({ rate: cfg.dropout, seed: seed() }));
        dense(96);
      }
      dense(nOut, false, true);
      m.compile({ optimizer: tf.train.adam(cfg.lr), loss: 'categoricalCrossentropy', metrics: ['accuracy'] });
      return m;
    } catch (error) {
      if (m.built) dispose(m);
      throw error;
    }
  }

  function predict(model, X) {
    if (!X.length) return [];
    return tf.tidy(() => model.predict(tf.tensor2d(X)).arraySync());
  }

  async function fit({
    X,
    Y,
    nOut,
    cfg,
    teacher = null,
    onEpoch,
    shouldStop = () => false,
    split: provided,
  }) {
    const nIn = X[0]?.length;
    if (
      X.length < 2 ||
      X.length !== Y.length ||
      !nIn ||
      !Number.isInteger(nOut) ||
      nOut < 2 ||
      X.some((row) => row.length !== nIn) ||
      Y.some((y) => !Number.isInteger(y) || y < 0 || y >= nOut)
    ) {
      throw new Error('Training needs consistent input features and at least two response classes.');
    }
    if (teacher && (teacher.inputs[0].shape[1] !== nIn || teacher.outputs[0].shape[1] !== nOut)) {
      throw new Error('Teacher shape mismatch. Retrain the teacher on the current dataset.');
    }
    const partition = provided || splits.get(teacher) || split(Y, cfg);
    const trainIndices = [...partition.trainIndices],
      valIndices = [...partition.valIndices];
    const trainCount = trainIndices.length,
      valCount = valIndices.length;
    const all = [...trainIndices, ...valIndices];
    if (
      trainCount < 2 ||
      all.length !== Y.length ||
      new Set(all).size !== Y.length ||
      all.some((i) => !Number.isInteger(i) || i < 0 || i >= Y.length)
    ) {
      throw new Error('Invalid training and validation indices.');
    }
    const epochsMax = teacher ? cfg.epochsSmall : cfg.epochsLarge;
    const alpha = teacher ? Math.min(1, Math.max(0, cfg.softWeight ?? 0.65)) : 0;
    const batchSize = Math.min(trainCount, Math.max(2, Math.floor(cfg.batchSize)));
    if (!Number.isInteger(epochsMax) || epochsMax < 1 || !batchSize || !(cfg.lr > 0)) {
      throw new Error('Check epochs, batch size and learning rate.');
    }
    const orderRng = random(cfg.seed ^ 0xf00d),
      maskRng = random(cfg.seed ^ 0xd0);
    const model = network(nIn, nOut, cfg, !!teacher);
    const dropouts = model.layers.filter((l) => l.getClassName() === 'Dropout');
    let weights = [],
      bestLoss = Infinity,
      bestEpoch = 0,
      epochs = 0;
    let stopped = false,
      success = false;
    // Cache teacher probabilities only where bounded. Larger sets are streamed.
    const soft = alpha && trainCount * nOut <= 2e6 ? new Map() : null;
    let lastFrame = Date.now();
    async function checkpoint() {
      if (Date.now() - lastFrame >= 38) {
        await tf.nextFrame();
        lastFrame = Date.now();
      }
      if (shouldStop()) stopped = true;
      return stopped;
    }

    async function trainBatch(rows) {
      const [xs, ys] = tf.tidy(() => {
        const x = tf.tensor2d(rows.map((i) => X[i]));
        const hard = tf.oneHot(
          tf.tensor1d(
            rows.map((i) => Y[i]),
            'int32',
          ),
          nOut,
        );
        if (!alpha) return [x, hard];
        let probs;
        if (soft && soft.has(rows[0])) {
          probs = tf.tensor2d(rows.map((i) => soft.get(i)));
        } else {
          probs = teacher.predict(x);
          if (soft) {
            const values = probs.dataSync();
            rows.forEach((i, j) => soft.set(i, values.slice(j * nOut, (j + 1) * nOut)));
          }
        }
        return [x, probs.mul(alpha).add(hard.mul(1 - alpha))];
      });
      try {
        for (const layer of dropouts) layer.seed = 1 + Math.floor(maskRng() * 2147483646);
        const result = await model.trainOnBatch(xs, ys);
        if (!Number.isFinite(result[0])) throw new Error('Loss diverged. Try a lower learning rate.');
      } finally {
        xs.dispose();
        ys.dispose();
      }
    }

    // Report comparable hard-label cross-entropy and accuracy for both models.
    // This pass uses inference mode, with dropout off and no L2 penalty.
    async function measure(indices) {
      let loss = 0,
        hits = 0;
      const size = Math.max(batchSize, Math.min(128, trainCount));
      for (let i = 0; i < indices.length; i += size) {
        const rows = indices.slice(i, i + size);
        const p = tf.tidy(() => model.predict(tf.tensor2d(rows.map((k) => X[k]))).dataSync());
        for (let j = 0; j < rows.length; j++) {
          const start = j * nOut,
            truth = Y[rows[j]];
          let max = 0;
          for (let k = 1; k < nOut; k++) if (p[start + k] > p[start + max]) max = k;
          if (max === truth) hits++;
          loss -= Math.log(Math.max(1e-7, p[start + truth]));
        }
        if (await checkpoint()) return null;
      }
      if (!Number.isFinite(loss)) throw new Error('Non-finite predictions. Try a lower learning rate.');
      return { loss: loss / indices.length, accuracy: hits / indices.length };
    }

    try {
      for (let epoch = 1; epoch <= epochsMax; epoch++) {
        const order = shuffle(trainIndices.slice(), orderRng);
        for (let i = 0; i < trainCount;) {
          if (await checkpoint()) break;
          // Include a lone remainder in the previous minibatch for BatchNorm.
          const end = trainCount - i === batchSize + 1 ? trainCount : i + batchSize;
          await trainBatch(order.slice(i, end));
          i = end;
        }
        if (stopped) break;
        const train = await measure(trainIndices);
        if (stopped) break;
        const val = valCount ? await measure(valIndices) : null;
        if (stopped) break;
        epochs = epoch;
        const score = (val || train).loss;
        if (score < bestLoss - 1e-6) {
          bestLoss = score;
          bestEpoch = epoch;
          tf.dispose(weights);
          weights = tf.tidy(() => model.getWeights().map((t) => t.clone()));
        }
        if (onEpoch)
          await onEpoch({
            epoch,
            ...train,
            valLoss: val?.loss ?? null,
            valAccuracy: val?.accuracy ?? null,
            trainCount,
            valCount,
          });
        if ((await checkpoint()) || epoch - bestEpoch >= Math.max(1, cfg.patience || 14)) break;
      }
      if (weights.length) model.setWeights(weights);
      splits.set(model, { trainIndices: trainIndices.slice(), valIndices: valIndices.slice() });
      success = true;
      return { model, epochs, stopped, bestEpoch, trainCount, valCount, trainIndices, valIndices };
    } finally {
      tf.dispose(weights);
      soft?.clear();
      if (!success) dispose(model);
    }
  }
  return Object.freeze({ fit, split, predict, dispose });
})();
