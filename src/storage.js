/* Portable and browser-local model checkpoints. No datasets or settings are
   applied until a caller has received a fully validated, usable model. */
const ModelIO = (() => {
  'use strict';
  const MIB = 1024 * 1024;
  const FORMAT = 'lexi-model-v3';
  const STORE = 'checkpoints';
  const LEGACY_META = 'advanced_chatbot_meta_v2';
  const LEGACY_URL = 'indexeddb://advanced_chatbot_small_v2';
  const isMap = (x) => x !== null && typeof x === 'object' && !Array.isArray(x);
  const isText = (s) => typeof s === 'string' && s.trim().length > 0;
  const isPair = (p) => isMap(p) && isText(p.input) && isText(p.output);
  function check(condition, message) {
    if (!condition) throw new Error(message);
  }
  function checkFile(file, maxMB, label) {
    check(file && file.size > 0, 'Select a non-empty ' + label + ' file.');
    check(file.size <= maxMB * MIB, label + ' exceeds ' + maxMB + ' MiB.');
  }

  // CRC-32 binds the ordered vocabulary, labels, topology and weight bytes.
  // It detects accidental corruption and mismatched files, not authenticity.
  const crcTable = Uint32Array.from({ length: 256 }, (_, n) => {
    for (let i = 0; i < 8; i++) n = (n >>> 1) ^ (n & 1 ? 0xedb88320 : 0);
    return n;
  });
  function checksum({ modelTopology, weightSpecs, weightData }, meta) {
    const head = new TextEncoder().encode(JSON.stringify([modelTopology, weightSpecs, meta]));
    let crc = -1;
    for (const bytes of [head, new Uint8Array(weightData)]) {
      for (let i = 0; i < bytes.length; i++) crc = crcTable[(crc ^ bytes[i]) & 255] ^ (crc >>> 8);
    }
    return ((crc ^ -1) >>> 0).toString(16).padStart(8, '0');
  }

  function metadata(raw, kind) {
    check(isMap(raw), 'Missing model metadata.');
    const meta = { ...raw };
    meta.version ??= 2;
    check([2, 3].includes(meta.version), 'Unsupported model metadata version.');
    meta.kind ??= kind;
    meta.tokenizer ??= meta.version === 2 ? 'legacy' : 'unicode';
    check(['small', 'large'].includes(meta.kind), 'Unknown model size.');
    check(['legacy', 'unicode'].includes(meta.tokenizer), 'Unknown model tokenizer.');
    meta.cfg ??= {};
    check(isMap(meta.cfg), 'Invalid model settings.');
    for (const key of ['__proto__', 'constructor', 'prototype']) {
      check(!Object.prototype.hasOwnProperty.call(meta.cfg, key), 'Invalid setting name.');
    }
    const { vocab, idf, outputList, dataset, trainingData, trainingSplit } = meta;
    check(isMap(vocab) && isMap(idf), 'Missing vocabulary or IDF values.');
    const tokens = Object.keys(vocab);
    check(
      tokens.length > 0 && tokens.length === Object.keys(idf).length,
      'Vocabulary and IDF sizes differ or are empty.',
    );
    const used = new Uint8Array(tokens.length);
    for (const token of tokens) {
      const i = vocab[token];
      check(
        Number.isInteger(i) && i >= 0 && i < tokens.length && !used[i],
        'Vocabulary indices must be a permutation of 0 through N−1.',
      );
      used[i] = 1;
      check(Number.isFinite(idf[token]) && idf[token] > 0, 'Invalid inverse document frequency.');
    }
    check(
      Array.isArray(outputList) && outputList.length && outputList.every(isText),
      'Invalid output labels.',
    );
    const labels = new Set(outputList);
    check(labels.size === outputList.length, 'Duplicate output labels.');
    check(Array.isArray(dataset) && dataset.every(isPair), 'Invalid dataset in model metadata.');
    if (trainingData != null) {
      check(
        Array.isArray(trainingData) && trainingData.every((p) => isPair(p) && labels.has(p.output)),
        'Training examples do not match the frozen labels.',
      );
    }
    if (trainingSplit != null) {
      const { trainIndices, valIndices } = trainingSplit;
      const count = (trainingData || dataset).length;
      check(
        Array.isArray(trainIndices) &&
          Array.isArray(valIndices) &&
          trainIndices.length > 0 &&
          trainIndices.length + valIndices.length === count,
        'Invalid training split size.',
      );
      const seen = new Uint8Array(count);
      for (const group of [trainIndices, valIndices]) {
        for (const i of group) {
          check(
            Number.isInteger(i) && i >= 0 && i < count && !seen[i],
            'Invalid or repeated training split index.',
          );
          seen[i] = 1;
        }
      }
    }
    return meta;
  }

  // Only build the numeric layers used by this app. Never instantiate
  // arbitrary classes or optimizers named in a user-provided file.
  function inspect({ modelTopology, weightSpecs, weightData }, raw) {
    const layers = modelTopology?.config?.layers;
    check(
      modelTopology?.class_name === 'Sequential' &&
        Array.isArray(layers) &&
        layers.length &&
        layers.length <= 32 &&
        layers[0]?.class_name === 'Dense' &&
        layers.at(-1)?.class_name === 'Dense',
      'Expected a sequential dense classifier.',
    );
    const meta = metadata(raw, layers[0].config?.units === 384 ? 'large' : 'small');
    const hidden = layers[0].config?.units;
    if (hidden === 384 || hidden === 96) {
      check(meta.kind === (hidden === 384 ? 'large' : 'small'), 'Metadata identifies the wrong model size.');
    }
    const width = Object.keys(meta.vocab).length;
    const shape = layers[0].config?.batch_input_shape;
    check(
      Array.isArray(shape) && shape.length === 2 && shape[0] == null && shape[1] === width,
      'Vocabulary size does not match the neural input.',
    );
    check(
      Array.isArray(weightSpecs) &&
        weightSpecs.length <= 128 &&
        weightData instanceof ArrayBuffer &&
        weightData.byteLength <= 64 * MIB &&
        weightData.byteLength % 4 === 0,
      'Invalid or oversized model weights.',
    );
    const bytes = new Float32Array(weightData);
    const expected = new Map();
    let pos = 0;
    for (const spec of weightSpecs) {
      check(
        spec?.dtype === 'float32' &&
          !spec.quantization &&
          isText(spec.name) &&
          !expected.has(spec.name) &&
          Array.isArray(spec.shape) &&
          [1, 2].includes(spec.shape.length) &&
          spec.shape.every((n) => Number.isSafeInteger(n) && n > 0),
        'Invalid weight specification.',
      );
      const count = spec.shape.reduce((n, k) => n * k, 1);
      check(pos + count <= bytes.length, 'Incomplete weight data.');
      expected.set(spec.name, { shape: spec.shape, data: bytes.subarray(pos, pos + count) });
      pos += count;
    }
    check(pos === bytes.length, 'Weight file length does not match the manifest.');
    for (let i = 0; i < bytes.length; i++) check(Number.isFinite(bytes[i]), 'Non-finite model weight.');
    let input = width;
    const plan = layers.map(({ class_name: type, config: c }, i) => {
      check(isMap(c) && isText(c.name), 'Invalid layer configuration.');
      const params = [];
      function take(suffix, shape) {
        const key = c.name + '/' + suffix;
        const w = expected.get(key);
        check(
          w && w.shape.length === shape.length && w.shape.every((n, j) => n === shape[j]),
          'Weight shape or name does not match ' + key + '.',
        );
        params.push(w);
        expected.delete(key);
      }
      let build;
      if (type === 'Dense') {
        const last = i === layers.length - 1;
        check(
          Number.isSafeInteger(c.units) &&
            c.units > 0 &&
            c.use_bias !== false &&
            c.activation === (last ? 'softmax' : 'relu'),
          'Unsupported dense layer.',
        );
        if (last)
          check(c.units === meta.outputList.length, 'Output labels do not match the neural classifier.');
        take('kernel', [input, c.units]);
        take('bias', [c.units]);
        input = c.units;
        build = () =>
          tf.layers.dense({
            ...(i ? {} : { inputShape: [width] }),
            units: c.units,
            activation: c.activation,
            kernelInitializer: 'zeros',
          });
      } else if (type === 'BatchNormalization') {
        check(
          [-1, 1].includes(c.axis) &&
            c.center === true &&
            c.scale === true &&
            Number.isFinite(c.epsilon) &&
            c.epsilon > 0 &&
            Number.isFinite(c.momentum) &&
            c.momentum >= 0 &&
            c.momentum <= 1,
          'Unsupported batch normalization.',
        );
        for (const name of ['gamma', 'beta', 'moving_mean', 'moving_variance']) take(name, [input]);
        check(
          params[3].data.every((v) => v >= 0),
          'Invalid running variance.',
        );
        build = () => tf.layers.batchNormalization({ epsilon: c.epsilon, momentum: c.momentum });
      } else if (type === 'Dropout') {
        check(Number.isFinite(c.rate) && c.rate >= 0 && c.rate < 1, 'Invalid dropout rate.');
        build = () => tf.layers.dropout({ rate: c.rate });
      } else {
        throw new Error('Unsupported model layer.');
      }
      return { build, params };
    });
    check(!expected.size, 'Unexpected weights in model.');
    return { meta, width, plan };
  }

  function restore(artifacts, raw) {
    check(isMap(raw), 'Missing metadata.');
    const { checkpointCRC32, ...content } = raw;
    if (checkpointCRC32 != null || content.version === 3) {
      check(
        checkpointCRC32 === checksum(artifacts, content),
        'Checkpoint checksum mismatch. Check that all files belong together.',
      );
    }
    const { meta, width, plan } = inspect(artifacts, content);
    const model = tf.sequential();
    try {
      for (const { build, params } of plan) {
        const layer = build();
        model.add(layer);
        if (params.length) tf.tidy(() => layer.setWeights(params.map((w) => tf.tensor(w.data, w.shape))));
      }
      const valid = tf.tidy(() => {
        const p = model.predict(tf.zeros([1, width])).dataSync();
        return p.length === meta.outputList.length && p.every(Number.isFinite);
      });
      check(valid, 'Loaded model failed the prediction check.');
      return { model, meta };
    } catch (error) {
      model.dispose();
      throw error;
    }
  }

  async function capture(model, raw) {
    check(model && model.countParams() <= (64 * MIB) / 4, 'Select a model with up to 64 MiB of weights.');
    check(isMap(raw), 'Missing model metadata.');
    const copy = JSON.stringify(raw);
    check(copy && new Blob([copy]).size <= 32 * MIB, 'Metadata is missing or exceeds 32 MiB.');
    const meta = JSON.parse(copy);
    delete meta.checkpointCRC32;
    let artifacts;
    await model.save(
      tf.io.withSaveHandler(async (data) => {
        artifacts = data;
        return { modelArtifactsInfo: tf.io.getModelArtifactsInfoForJSON(data) };
      }),
    );
    const normalized = inspect(artifacts, meta).meta;
    return { artifacts, meta: { ...normalized, checkpointCRC32: checksum(artifacts, normalized) } };
  }
  function portable({ artifacts, meta }) {
    const { modelTopology, weightSpecs, weightData } = artifacts;
    const bytes = new Uint8Array(weightData);
    const chunks = [];
    // Multiples of three ensure padding appears only in the final chunk.
    const step = 24 * 1024;
    for (let i = 0; i < bytes.length; i += step)
      chunks.push(btoa(String.fromCharCode(...bytes.subarray(i, i + step))));
    return { format: FORMAT, meta, modelTopology, weightSpecs, weightsBase64: chunks.join('') };
  }
  async function encode(model, meta) {
    return portable(await capture(model, meta));
  }
  async function fromBundle(file) {
    checkFile(file, 128, 'model bundle');
    const bundle = JSON.parse(await file.text());
    const text = bundle?.weightsBase64;
    check(
      bundle?.format === FORMAT &&
        typeof text === 'string' &&
        text.length <= Math.ceil((64 * MIB) / 3) * 4 &&
        text.length % 4 === 0,
      'Expected a Lexi model bundle.',
    );
    const size = (text.length / 4) * 3 - (text.endsWith('==') ? 2 : text.endsWith('=') ? 1 : 0);
    check(size > 0 && size <= 64 * MIB, 'Invalid bundle size.');
    const data = new Uint8Array(size);
    let pos = 0;
    for (let i = 0; i < text.length; i += 32768) {
      const decoded = atob(text.slice(i, i + 32768));
      for (let j = 0; j < decoded.length; j++) data[pos++] = decoded.charCodeAt(j);
    }
    check(pos === size, 'Truncated model bundle.');
    return restore(
      { modelTopology: bundle.modelTopology, weightSpecs: bundle.weightSpecs, weightData: data.buffer },
      bundle.meta,
    );
  }
  async function fromFiles(jsonFile, binFile, metaFile) {
    checkFile(jsonFile, 4, 'TensorFlow.js JSON');
    checkFile(binFile, 64, 'weights BIN');
    checkFile(metaFile, 32, 'metadata JSON');
    const json = JSON.parse(await jsonFile.text());
    const meta = JSON.parse(await metaFile.text());
    check(
      json?.weightsManifest?.length === 1 && json.weightsManifest[0]?.paths?.length === 1,
      'Expected one TensorFlow.js manifest and weight file.',
    );
    return restore(
      {
        modelTopology: json.modelTopology,
        weightSpecs: json.weightsManifest[0].weights,
        weightData: await binFile.arrayBuffer(),
      },
      meta,
    );
  }
  function emit(filename, content, type = 'application/json') {
    const href = URL.createObjectURL(new Blob([content], { type }));
    const link = document.createElement('a');
    link.download = filename;
    link.href = href;
    link.click();
    setTimeout(() => URL.revokeObjectURL(href), 15000);
  }
  async function download(model, meta, format = 'bundle') {
    check(['bundle', 'trio'].includes(format), 'Choose bundle or trio.');
    const record = await capture(model, meta);
    const name = 'lexi_' + record.meta.kind;
    if (format === 'bundle') {
      emit(name + '.json', JSON.stringify(portable(record)));
    } else {
      const { modelTopology, weightSpecs, weightData, generatedBy } = record.artifacts;
      const file = 'chatbot_' + record.meta.kind + '_v2';
      const bin = file + '.weights.bin';
      emit(
        file + '.json',
        JSON.stringify({
          format: 'layers-model',
          generatedBy,
          modelTopology,
          weightsManifest: [{ paths: [bin], weights: weightSpecs }],
        }),
      );
      emit(bin, weightData, 'application/octet-stream');
      emit('chatbot_meta_v2.json', JSON.stringify(record.meta));
    }
  }

  // One record and one transaction per save. A partial write can never
  // pair an old vocabulary with a newly saved set of weights.
  function transaction(mode, operation) {
    return new Promise((resolve, reject) => {
      const open = indexedDB.open('lexi-research-checkpoints', 1);
      let blocked = false;
      open.onupgradeneeded = () => open.result.createObjectStore(STORE);
      open.onblocked = () => {
        blocked = true;
        reject(new Error('Close other tabs using this database and try again.'));
      };
      open.onerror = () => reject(open.error);
      open.onsuccess = () => {
        const db = open.result;
        try {
          if (blocked) return;
          const tx = db.transaction(STORE, mode);
          const request = operation(tx.objectStore(STORE));
          tx.oncomplete = () => resolve(request.result);
          tx.onabort = () => reject(tx.error || new Error('Checkpoint operation cancelled.'));
        } catch (error) {
          reject(error);
        } finally {
          db.close();
        }
      };
    });
  }
  function nameOf(slot) {
    check(isText(slot) && slot.trim().length <= 80, 'Use a checkpoint name of 1 to 80 characters.');
    return slot.trim();
  }
  async function save(slot, model, meta) {
    const key = nameOf(slot);
    check(key !== 'legacy', 'The legacy slot is read-only. Choose a new name.');
    const record = await capture(model, meta);
    await transaction('readwrite', (store) => store.put(record, key));
  }
  async function load(slot) {
    const key = nameOf(slot);
    if (key === 'legacy') {
      const raw = JSON.parse(localStorage.getItem(LEGACY_META) || 'null');
      const handler = tf.io.getLoadHandlers(LEGACY_URL)[0];
      check(raw && handler, 'No v2 model metadata or IndexedDB support.');
      return restore(await handler.load(), raw);
    }
    const record = await transaction('readonly', (store) => store.get(key));
    check(record, 'No saved checkpoint with that name.');
    return restore(record.artifacts, record.meta);
  }
  async function list() {
    const slots = await transaction('readonly', (store) => store.getAllKeys());
    try {
      if (localStorage.getItem(LEGACY_META)) slots.push('legacy');
    } catch {}
    return slots;
  }
  async function remove(slot) {
    const key = nameOf(slot);
    check(key !== 'legacy', 'The legacy slot is read-only.');
    await transaction('readwrite', (store) => store.delete(key));
  }
  return Object.freeze({ download, encode, fromBundle, fromFiles, save, load, list, remove });
})();
if (typeof module !== 'undefined' && module.exports) module.exports = ModelIO;
