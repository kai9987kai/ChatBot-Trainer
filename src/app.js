(() => {
  const $ = (id) => document.getElementById(id);
  const root = document.documentElement;
  const esc = (v) =>
    String(v ?? '').replace(
      /[&<>"']/g,
      (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' })[c],
    );
  function icon(name) {
    return (
      '<svg class="ico" aria-hidden="true" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round">' +
      icons[name] +
      '</svg>'
    );
  }
  const brand = () => '<svg class="mark" viewBox="-20 -20 40 40" aria-hidden="true">' + mark() + '</svg>';
  function btn(action, label, name = '', cls = '', attrs = '') {
    return (
      '<button type="button" data-action="' +
      action +
      '" class="' +
      cls +
      '" ' +
      attrs +
      ' aria-label="' +
      esc(label) +
      '" title="' +
      esc(label) +
      '">' +
      (name ? icon(name) : '') +
      (cls.split(' ').includes('icon') ? '' : '<span>' + esc(label) + '</span>') +
      '</button>'
    );
  }
  const ico = (action, label, name, attrs = '') => btn(action, label, name, 'icon', attrs);
  const val = (v) => ' data-value="' + esc(v) + '"';
  const disabled = (v) => (v ? ' disabled' : '');
  const num = (n) => Number(n).toLocaleString('en-GB');
  const pct = (n) => (n == null ? '—' : (100 * n).toFixed(1) + '%');
  const dec = (n) => (n == null ? '—' : Number(n).toFixed(3));
  const bar = (n) =>
    '<div class="bar"><i style="width:' + Math.min(100, Math.max(0, (n || 0) * 100)) + '%"></i></div>';
  const kv = (label, value, id = '') =>
    '<div class="kv"><span>' +
    esc(label) +
    '</span><b' +
    (id ? ' id="' + id + '"' : '') +
    '>' +
    esc(value) +
    '</b></div>';
  const stat = (label, value, name) =>
    '<div class="stat"><div class="row spread label">' +
    esc(label) +
    icon(name) +
    '</div><b>' +
    esc(value) +
    '</b></div>';
  const row = (content, cls = '') => '<div class="row ' + cls + '">' + content + '</div>';
  const opts = (items, sel) =>
    items
      .map(
        ([k, l]) =>
          '<option value="' + esc(k) + '"' + (sel === k ? ' selected' : '') + '>' + esc(l) + '</option>',
      )
      .join('');
  const field = (name, body) => '<label class="field">' + esc(name) + body + '</label>';
  const fileInput = (id, accept = '.json') => '<input type="file" id="' + id + '" accept="' + accept + '">';
  const buttonBar = (body) => row(body, 'buttons wrap');
  const DATA_KEY = 'advanced_chatbot_dataset_v2';
  const defaults = {
    neuralWeight: 0.65,
    confidence: 0.35,
    topK: 5,
    confidenceGateOn: true,
    retrievalOn: true,
    explainOn: true,
    chatMode: 'hybrid',
    maxHistory: 3,
    fuzzy: true,
    joinHistory: false,
  };
  const trainDefaults = {
    lr: 0.003,
    l2: 0.00001,
    dropout: 0.3,
    patience: 14,
    epochsLarge: 55,
    epochsSmall: 65,
    batchSize: 24,
    validationSplit: 0.15,
    seed: 42,
    softWeight: 0.65,
    ngram: 2,
    minTokenLength: 1,
  };
  const trainFields = [
    ['epochsLarge', 'Teacher epochs', 1, 1000, 1],
    ['epochsSmall', 'Student epochs', 1, 1000, 1],
    ['batchSize', 'Batch size', 2, 512, 1],
    ['lr', 'Learning rate', 0.000001, 0.1, 'any'],
    ['validationSplit', 'Validation fraction', 0, 0.9, 'any'],
    ['seed', 'Random seed', 0, 2147483647, 1],
    ['softWeight', 'Teacher target weight', 0, 1, 'any'],
    ['patience', 'Early stopping patience', 1, 500, 1],
    ['dropout', 'Teacher dropout', 0, 0.9, 'any'],
    ['l2', 'L2 regularisation', 0, 0.1, 'any'],
    ['ngram', 'Maximum n-gram', 1, 4, 1],
    ['minTokenLength', 'Minimum token length', 1, 30, 1],
  ];
  const logs = [];
  let toastTimer;
  function toast(message) {
    clearTimeout(toastTimer);
    $('toast').textContent = message;
    $('toast').hidden = false;
    toastTimer = setTimeout(() => ($('toast').hidden = true), 3750);
  }
  function log(message) {
    logs.push('[' + new Date().toLocaleTimeString() + '] ' + message);
    if (logs.length > 500) logs.shift();
    if ($('log')) $('log').textContent = logs.join('\n');
  }
  function error(err) {
    const text = err?.message || String(err);
    log('Error · ' + text);
    if ($('dialog').open) {
      $('dialogError').hidden = false;
      $('dialogError').textContent = text;
      $('dialogError').scrollIntoView({ block: 'nearest' });
    } else toast(text);
  }
  function get(key, fallback) {
    try {
      return JSON.parse(localStorage.getItem(key)) ?? fallback;
    } catch {
      return fallback;
    }
  }
  function put(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
      return true;
    } catch {
      log('Local storage unavailable or full. Export to keep changes.');
      return false;
    }
  }
  function download(file, obj, plain = false) {
    const blob = new Blob([plain ? obj : JSON.stringify(obj, null, 2)], {
      type: plain ? 'text/plain' : 'application/json',
    });
    const a = document.createElement('a');
    a.href = URL.createObjectURL(blob);
    a.download = file;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 4000);
  }
  function modal(title, body, big = false) {
    dismissPanels();
    const d = $('dialog');
    d.className = big ? 'big' : '';
    d.innerHTML =
      row('<h2 id="dialogtitle">' + esc(title) + '</h2>' + ico('close', 'Close', 'x'), 'dialogHead spread') +
      '<div class="dialogBody stack">' +
      body +
      '<p class="danger" id="dialogError" role="alert" hidden></p></div>';
    if (!d.open) d.showModal();
    else (d.querySelector('[autofocus]') || d.querySelector('button')).focus();
    d.scrollTop = 0;
  }
  const close = () => $('dialog').close();
  function settings(raw, init = defaults) {
    const copy = { ...init };
    for (const key of Object.keys(copy)) if (typeof raw?.[key] === typeof copy[key]) copy[key] = raw[key];
    for (const [key, min, max, step] of [
      ['topK', 1, 10, 1],
      ['maxHistory', 1, 8, 1],
      ['neuralWeight', 0, 1],
      ['confidence', 0, 1],
      ...trainFields.map(([k, , a, b, c]) => [k, a, b, c]),
    ]) {
      if (
        key in copy &&
        (!Number.isFinite(copy[key]) ||
          copy[key] < min ||
          copy[key] > max ||
          (step === 1 && !Number.isInteger(copy[key])))
      )
        copy[key] = init[key];
    }
    if ('chatMode' in copy && !['hybrid', 'model'].includes(copy.chatMode)) copy.chatMode = 'hybrid';
    return copy;
  }
  let cfg = settings(get('lexi.inference', {})),
    train = settings(get('lexi.training', {}), trainDefaults);
  const storedData = get(DATA_KEY, starterPairs);
  let dataset = Corpus.clean(Array.isArray(storedData) ? storedData : starterPairs),
    corpus,
    undoData = null,
    saved = true;
  if (!dataset.length) dataset = Corpus.clean(starterPairs);
  let historyOn = get('lexi.keepChats', true),
    chats = historyOn ? get('lexi.chats', []) : [],
    chat = null;
  if (!Array.isArray(chats)) chats = [];
  chats = chats.filter(
    (c) =>
      typeof c?.title === 'string' &&
      Array.isArray(c.turns) &&
      c.turns.every(
        (t) =>
          typeof t?.input === 'string' &&
          typeof t.result?.response === 'string' &&
          Array.isArray(t.result?.retrieval) &&
          Array.isArray(t.result?.neural) &&
          Number.isFinite(t.result?.ms),
      ),
  );
  let models = { small: null, large: null },
    active = '',
    ready = false,
    pending = '',
    job = null,
    view = 'play',
    last = null;
  const modelNames = { small: 'Lexi Small', large: 'Lexi Large', '': 'Retrieval only' };
  const shell = [
    ['play', 'Playground', 'message-square-text'],
    ['data', 'Dataset', 'database'],
    ['train', 'Training', 'network'],
    ['eval', 'Evaluation', 'chart-no-axes-combined'],
    ['models', 'Models', 'boxes'],
  ];
  const current = () => models[active];
  const snapshotMatch = (m) =>
    m &&
    m.rows.length === dataset.length &&
    m.rows.every((r, i) => dataset[i].input === r.input && dataset[i].output === r.output);
  function runtime() {
    $('pillBackend').textContent = ready
      ? 'TensorFlow.js · ' + (tf.getBackend() === 'webgl' ? 'WebGL' : 'CPU')
      : 'Retrieval only';
    document.querySelector('.led').classList.toggle('off', !ready);
  }
  function saveSettings() {
    put('lexi.inference', cfg);
    put('lexi.training', train);
  }
  function setTheme(dark) {
    root.classList.toggle('dark', dark);
    $('theme').innerHTML = icon(dark ? 'sun' : 'moon');
    drawKnot();
    if (view === 'train') drawChart();
  }
  function dismissPanels() {
    root.classList.remove('showNav', 'showInspect');
    $('shade').hidden = true;
    $('main').inert = false;
    $('sidebar').inert = false;
    $('chatWrap').inert = false;
  }
  function panel(which) {
    dismissPanels();
    root.classList.add(which);
    $('shade').hidden = false;
    if (which === 'showNav') {
      $('main').inert = true;
      $('sidebar').querySelector('.mobile').focus();
    } else {
      $('sidebar').inert = true;
      $('chatWrap').inert = true;
      document.querySelector('.closeInspect').focus();
    }
  }
  function nav() {
    $('nav').innerHTML = shell
      .map(
        ([k, l, i]) =>
          '<button data-action="view"' +
          val(k) +
          (view === k ? ' class="current" aria-current="page"' : '') +
          '>' +
          icon(i) +
          l +
          (k === 'data' ? '<span id="pillData">' + num(dataset.length) + '</span>' : '') +
          (k === 'train' && job ? '<i class="led"></i>' : '') +
          '</button>',
      )
      .join('');
    $('viewTitle').textContent = shell.find(([k]) => k === view)[1];
    $('headerActions').innerHTML = {
      play:
        (chat?.turns.length ? ico('chatMenu', 'Conversation actions', 'ellipsis') : '') +
        btn('new', 'New chat', 'plus') +
        btn('trainNav', job ? 'Training…' : 'Train model', job ? 'activity' : 'play', 'primary'),
      data: btn('import', 'Import', 'upload') + btn('add', 'Add example', 'plus', 'primary'),
      train: btn('view', 'Playground', 'message-square', '', val('play')),
      eval: btn('exportEval', 'Export report', 'download', '', disabled(!report)),
      models: btn('loadFile', 'Load model', 'upload', 'primary', disabled(!!job || !!pending || !ready)),
    }[view];
    recents();
  }
  function navigate(key) {
    if (!shell.some((x) => x[0] === key)) return;
    dismissPanels();
    view = key;
    root.classList.toggle('playing', key === 'play');
    $('play').hidden = key !== 'play';
    $('page').hidden = key === 'play';
    $('page').scrollTop = 0;
    $('page').innerHTML = '';
    nav();
    ({ play: showPlay, data: showData, train: showTraining, eval: showEval, models: showModels })[key]();
  }
  function refresh() {
    nav();
    ({ play: showPlay, data: showData, train: showTraining, eval: showEval, models: showModels })[view]();
  }
  function recents() {
    $('recent').innerHTML =
      (!chat
        ? '<button class="current" data-action="view" data-value="play">' +
          icon('message-square') +
          'New chat</button>'
        : '') +
      chats
        .map(
          (c, i) =>
            '<button data-action="resume"' +
            val(i) +
            ' class="' +
            (c === chat ? 'current' : '') +
            '" title="' +
            esc(c.title) +
            '">' +
            icon('message-square') +
            '<span class="trim">' +
            esc(c.title) +
            '</span></button>',
        )
        .join('');
  }
  function saveChats() {
    if (historyOn && !put('lexi.chats', chats))
      toast('Chat history is in memory only. Export this conversation to keep it.');
  }
  function newChat(c = null) {
    chat = c;
    last = chat?.turns.at(-1)?.result || null;
    $('userInput').value = '';
    resizeInput();
    navigate('play');
  }
  function recalc() {
    corpus = Corpus.build(dataset, train);
  }
  function showPlay() {
    const m = current();
    $('pillModel').textContent = modelNames[active];
    $('whichModel').innerHTML = opts(
      ['small', 'large', ''].filter((k) => models[k] || !k).map((k) => [k, modelNames[k]]),
      active,
    );
    $('statusReply').textContent =
      m && !snapshotMatch(m) ? 'Dataset changed · Neural weights still use their training snapshot.' : '';
    $('btnSend').disabled = !m && (cfg.chatMode === 'model' || !cfg.retrievalOn);
    if ($('btnSend').disabled)
      $('statusReply').textContent = 'Select a model or enable retrieval in Hybrid mode.';
    const examples = ['what is tfidf', 'what is distillation', 'tell me a joke'];
    const isStarter = examples.every((x) => dataset.some((p) => p.input === x));
    const samples = isStarter ? examples : dataset.slice(0, 3).map((p) => p.input);
    $('suggestions').innerHTML = samples
      .map((p, i) =>
        btn(
          'sample',
          isStarter ? ['What is TF-IDF?', 'What is distillation?', 'Tell me a joke'][i] : p.slice(0, 38),
          ['book-open', 'brain', 'smile'][i],
          '',
          val(p),
        ),
      )
      .join('');
    renderControls();
    renderChat();
    insight();
  }
  const switcher = (key, label, pressed, off = false) =>
    '<button data-action="toggle"' +
    val(key) +
    ' class="switch" role="switch" aria-checked="' +
    pressed +
    '" aria-pressed="' +
    pressed +
    '"' +
    disabled(off) +
    '>' +
    label +
    '</button>';
  function range(id, name, min, max, step) {
    return (
      '<label class="range" for="' +
      id +
      '">' +
      row('<span>' + name + '</span><output id="' + id + 'Val"></output>', 'spread') +
      '<input type="range" min="' +
      min +
      '" max="' +
      max +
      '" value="' +
      cfg[id] +
      '" step="' +
      step +
      '" id="' +
      id +
      '"></label>'
    );
  }
  function updateRange(key) {
    const el = $(key);
    $(key + 'Val').textContent = key === 'topK' ? cfg[key] : cfg[key].toFixed(2);
    el.style.setProperty(
      '--pct',
      (cfg[key] * 100) / el.max - (+el.min ? ((1 - cfg[key] / el.max) * 100) / (el.max - el.min) : 0) + '%',
    );
  }
  function renderControls() {
    const direct = cfg.chatMode === 'model';
    $('controls').innerHTML =
      '<div class="segment" role="group" aria-label="Chat mode">' +
      btn('mode', 'Hybrid', '', '', val('hybrid') + ' aria-pressed="' + !direct + '"') +
      btn(
        'mode',
        'Model only',
        '',
        '',
        val('model') + ' aria-pressed="' + direct + '"' + disabled(!current()),
      ) +
      '</div>' +
      '<div class="ranges">' +
      range('neuralWeight', 'Neural weight', 0, 1, 0.05) +
      range('confidence', 'Confidence threshold', 0, 1, 0.05) +
      range('topK', 'Top-k matches', 1, 10, 1) +
      '</div>' +
      switcher('retrievalOn', 'Retrieval', cfg.retrievalOn, direct) +
      switcher('confidenceGateOn', 'Confidence gate', cfg.confidenceGateOn) +
      switcher('explainOn', 'Explain replies', cfg.explainOn) +
      '<button class="advanced" data-action="advanced">Advanced settings' +
      icon('chevron-right') +
      '</button>';
    ['neuralWeight', 'confidence', 'topK'].forEach(updateRange);
    $('neuralWeight').disabled = direct || !cfg.retrievalOn || !current();
    $('neuralWeight').parentElement.style.opacity = $('neuralWeight').disabled ? '.52' : '1';
  }
  function insight() {
    $('insight').innerHTML =
      row(icon('activity') + '<h2>Last prediction</h2>', 'sectiontitle') +
      kv('Confidence', dec(last?.confidence), 'metricConf') +
      bar(last?.confidence) +
      kv('Retrieval cosine', dec(last?.retrieval?.[0]?.cosine), 'metricCos') +
      kv('Decision', last?.path || '—', 'metricPath') +
      kv('Latency', last ? last.ms.toFixed(1) + ' ms' : '—') +
      btn('matches', 'Inspect matches', 'scan-search', 'wide', disabled(!last));
  }
  function renderChat() {
    const turns = chat?.turns || [];
    $('welcome').hidden = !!turns.length;
    $('chatbox').innerHTML = turns
      .map(
        ({ input, result: r, explain }, i) =>
          '<article class="turn"><div class="ask">' +
          esc(input) +
          '</div><div class="answer">' +
          brand() +
          '<div>' +
          row('<b>Lexi</b><span class="dim">' + esc(r.model) + '</span>') +
          '<div class="message">' +
          esc(r.response) +
          '</div>' +
          (explain
            ? '<div class="explain">' +
              esc(r.path) +
              ' · ' +
              dec(r.confidence) +
              ' score' +
              (r.retrieval.length ? ' · Nearest “' + esc(r.retrieval[0].input.slice(0, 80)) + '”' : '') +
              '</div>'
            : '') +
          row(
            ico('copy', 'Copy reply', 'copy', val(i)) +
              btn('correct', r.abstain ? 'Teach answer' : 'Correct', 'pencil-line', 'plain', val(i)) +
              btn('matches', 'Inspect', 'scan-search', 'plain', val(i)) +
              (i === turns.length - 1 ? ico('retry', 'Retry with current settings', 'rotate-ccw') : ''),
            'wrap',
          ) +
          '</div></div></article>',
      )
      .join('');
    $('chatbox').scrollTop = $('chatbox').scrollHeight;
  }
  // Keep retrieval tied to the live dataset. Never reinterpret weights under a new vocabulary.
  function predict(input, previous = [], m = current(), options = cfg) {
    const start = performance.now(),
      k = options.topK,
      direct = options.chatMode === 'model';
    const useRetrieval = !direct && options.retrievalOn;
    const context = previous.slice(Math.max(0, previous.length - options.maxHistory + 1));
    const joined = [...context, input].join(' <|> ');
    const useHistory =
      context.length &&
      (options.joinHistory ||
        /^(and|also|then|what about|how about|why|tell me more|explain that)\b/i.test(input));
    const query = useHistory ? joined : input;
    let retrieval = useRetrieval ? corpus.search(query, k, options.fuzzy) : [];
    if (useRetrieval && useHistory && !options.joinHistory) {
      const single = corpus.search(input, k, options.fuzzy);
      if (single[0]?.score >= retrieval[0]?.score) retrieval = single;
    }
    const v = m?.features.vector(query);
    const known = v?.some((x) => x !== 0);
    const probs = m ? Neural.predict(m.model, [v])[0] : [];
    const neural = probs
      .map((prob, i) => ({ prob, output: m.features.outputList[i] }))
      .sort((a, b) => b.prob - a.prob)
      .slice(0, k);
    const n = neural[0],
      r = retrieval[0];
    let response = '',
      confidence = 0,
      path = 'No evidence';
    if (direct || !useRetrieval) {
      if (n) {
        response = n.output;
        confidence = n.prob;
        path = 'Neural';
      }
    } else if (r?.exact) {
      response = r.output;
      confidence = 1;
      path = 'Exact match';
    } else if (!n || !known || options.neuralWeight === 0) {
      if (r?.score > 0) {
        response = r.output;
        confidence = r.score;
        path = 'Retrieval';
      }
    } else if (options.neuralWeight === 1) {
      response = n.output;
      confidence = n.prob;
      path = 'Neural';
    } else {
      const w = options.neuralWeight;
      // Rank decay, max pooling per answer, bounded weighted sum.
      const scores = new Map(probs.map((p, i) => [m.features.outputList[i], p * w]));
      const seen = new Set();
      retrieval.forEach((match, i) => {
        if (!seen.has(match.output))
          scores.set(match.output, (scores.get(match.output) || 0) + ((1 - w) * match.score) / (1 + i));
        seen.add(match.output);
      });
      for (const [out, score] of scores)
        if (score > confidence) {
          confidence = score;
          response = out;
        }
      path = 'Hybrid';
      if (r?.score >= 0.84 && r.output !== n.output) {
        response = r.output;
        confidence = r.score;
        path = 'Retrieval';
      } else if (n.prob >= 0.88 && r?.score >= 0.22) {
        response = n.output;
        confidence = n.prob;
        path = 'Neural';
      } else if (r?.score >= 0.4 && n.prob < 0.55) {
        response = r.output;
        confidence = r.score;
        path = 'Retrieval';
      }
      if (!useHistory && r?.score < 0.3) confidence = Math.min(confidence, r.score);
    }
    if (useRetrieval && r?.substitution && options.neuralWeight < 1)
      confidence = Math.min(confidence, r.score);
    const weak = confidence < options.confidence;
    const candidate = response || null;
    const abstain = !response || (options.confidenceGateOn && weak);
    if (abstain) {
      response = 'I don’t have a reliable match for that yet. You can teach me an answer below.';
      path = 'Abstained';
    } else if (weak) path += ' · low';
    return {
      response,
      candidate,
      path,
      confidence,
      abstain,
      neural,
      retrieval,
      model: modelNames[m?.kind || ''],
      ms: performance.now() - start,
      query,
      mode: direct ? 'Model only' : useRetrieval ? (m ? 'Hybrid' : 'Retrieval only') : 'Neural',
      threshold: options.confidence,
      gate: options.confidenceGateOn,
      weight: options.neuralWeight,
    };
  }
  function send(input = $('userInput').value, retry = false) {
    if ($('btnSend').disabled) return;
    if (!input.trim()) {
      $('userInput').focus();
      return;
    }
    input = input.trim();
    const turns = chat?.turns || [],
      previous = (retry ? turns.slice(0, -1) : turns).map((t) => t.input);
    const result = predict(input, previous);
    if (!chat) chat = { title: input.slice(0, 75), turns: [] };
    if (retry) chat.turns.pop();
    chat.turns.push({ input, result, explain: cfg.explainOn });
    chats = [chat, ...chats.filter((c) => c !== chat)];
    last = result;
    saveChats();
    if (!retry) $('userInput').value = '';
    resizeInput();
    nav();
    renderChat();
    insight();
    $('userInput').focus();
  }
  function resizeInput() {
    const e = $('userInput');
    e.style.height = 'auto';
    if (e.scrollHeight) e.style.height = Math.min(170, e.scrollHeight) + 'px';
  }
  function inspect(i) {
    const r = i == null ? last : chat?.turns[i]?.result;
    if (!r) return;
    const matches = r.retrieval
      .map(
        (a) =>
          '<div class="match">' +
          row('<b>' + esc(a.input) + '</b><span class="chip mono">' + dec(a.score) + '</span>', 'spread') +
          bar(a.score) +
          '<p>' +
          esc(a.output) +
          '</p><small>Cosine ' +
          dec(a.cosine) +
          (a.exact
            ? ' · Exact'
            : a.substitution
              ? ' · Different term, ' + esc(a.substitution.join(' → '))
              : a.focus
                ? ' · Also matched “' + esc(a.focus) + '”'
                : '') +
          '</small></div>',
      )
      .join('');
    const neural = r.neural
      .map(
        (a) =>
          '<div class="match">' +
          row('<span>' + esc(a.output) + '</span><b class="mono">' + pct(a.prob) + '</b>', 'spread') +
          bar(a.prob) +
          '</div>',
      )
      .join('');
    modal(
      'Prediction details',
      '<div><b>' +
        esc(r.query) +
        '</b><p>' +
        esc(r.model) +
        ' · ' +
        esc(r.mode) +
        ' · ' +
        esc(r.path) +
        '</p></div>' +
        '<div class="stats">' +
        stat('Score', dec(r.confidence), 'gauge') +
        stat('Threshold', r.gate ? dec(r.threshold) : 'Off', 'sliders-horizontal') +
        stat('Latency', r.ms.toFixed(1) + ' ms', 'timer') +
        '</div>' +
        '<p>Hybrid scores rank candidate replies. They are not probabilities of correctness. Neural weight was ' +
        dec(r.weight) +
        '.</p><div id="topMatches" class="stack"><h3>Retrieval matches</h3>' +
        (matches || '<p>Retrieval was bypassed.</p>') +
        '<h3>Neural outputs</h3>' +
        (neural || '<p>No neural model selected.</p>') +
        '</div>',
      true,
    );
  }
  function advanced() {
    modal(
      'Advanced inference',
      field(
        'Conversation window',
        '<select id="maxHistory">' +
          opts(
            Array.from({ length: 8 }, (_, i) => [i + 1, i ? i + 1 + ' prompts' : 'Current prompt only']),
            cfg.maxHistory,
          ) +
          '</select>',
      ) +
        switcher('joinHistory', 'Always join recent prompts', !!cfg.joinHistory) +
        '<p>Default context applies to follow-ups like “what about…” and “tell me more”. Always join reproduces the original history format.</p>' +
        switcher('fuzzy', 'Typo-tolerant matching', cfg.fuzzy) +
        '<p>Combine word TF-IDF with character pairs and triples. Exact dataset matches take priority in Hybrid mode when retrieval is on.</p>' +
        buttonBar(btn('close', 'Done', 'check', 'primary')),
    );
  }
  let filter = '',
    conflictsOnly = false,
    pageNo = 0,
    editIndex = -1,
    imported = null;
  function conflicts() {
    const counts = new Map();
    for (const p of dataset) {
      const k = Corpus.key(p.input);
      counts.set(k, (counts.get(k) || 0) + 1);
    }
    return new Set([...counts.keys()].filter((k) => counts.get(k) > 1));
  }
  function replaceData(rows, message, undo = true) {
    const next = Corpus.clean(rows);
    if (!next.length) throw Error('Keep at least one example in the dataset.');
    const nextIndex = Corpus.build(next, train);
    undoData = undo ? dataset : null;
    dataset = next;
    corpus = nextIndex;
    saved = put(DATA_KEY, dataset);
    filter = '';
    conflictsOnly = false;
    pageNo = 0;
    report = null;
    close();
    refresh();
    log(message);
    toast(saved ? message : 'Changes are in memory only. Export the dataset to keep them.');
  }
  function showData() {
    const issues = conflicts();
    $('page').innerHTML =
      '<div class="content"><div class="stats">' +
      stat('Examples', num(dataset.length), 'database') +
      stat('Unique replies', num(corpus.outputList.length), 'message-square') +
      stat('Vocabulary', num(Object.keys(corpus.vocab).length), 'binary') +
      stat('Conflicts', issues.size, 'triangle-alert') +
      '</div>' +
      (!saved
        ? '<div class="banner">Browser storage is full or blocked. Export your changes before closing.</div>'
        : '') +
      '<section class="stack card">' +
      row(
        '<h2>Training examples</h2><span class="spacer"></span>' +
          btn('undo', 'Undo', 'undo-2', 'small', disabled(!undoData)) +
          btn('exportData', 'Export JSON', 'download', 'small'),
        'wrap',
      ) +
      row(
        '<input aria-label="Search examples" type="search" id="searchData" placeholder="Search prompts and replies…" style="flex:1;min-width:150px" value="' +
          esc(filter) +
          '">' +
          btn(
            'conflicts',
            'Conflicts only',
            'list-filter',
            conflictsOnly ? 'primary' : '',
            'aria-pressed="' + conflictsOnly + '"',
          ),
        'wrap',
      ) +
      '<div id="dataRows"></div>' +
      row(
        btn('clean', 'Clean & deduplicate', 'wand-sparkles', 'plain') +
          '<div class="spacer"></div>' +
          btn('restore', 'Restore starter data', 'rotate-ccw', 'plain'),
        'wrap',
      ) +
      '</section></div>';
    dataRows();
  }
  function dataRows() {
    const issues = conflicts(),
      term = filter.trim().toLowerCase();
    const ids = dataset
      .map((_, i) => i)
      .filter(
        (i) =>
          (!conflictsOnly || issues.has(Corpus.key(dataset[i].input))) &&
          (!term ||
            dataset[i].input.toLowerCase().includes(term) ||
            dataset[i].output.toLowerCase().includes(term)),
      );
    const total = Math.ceil(ids.length / 12);
    pageNo = Math.max(0, Math.min(pageNo, total - 1));
    $('dataRows').innerHTML = ids.length
      ? '<div class="tableWrap" id="datasetTable"><table><thead><tr><th style="width:30%">Prompt</th><th>Reply</th><th aria-label="Actions" style="width:115px"></th></tr></thead><tbody>' +
        ids
          .slice(12 * pageNo, 12 * (pageNo + 1))
          .map(
            (i) =>
              '<tr><td>' +
              esc(dataset[i].input) +
              (issues.has(Corpus.key(dataset[i].input)) ? ' <span class="chip on">Conflict</span>' : '') +
              '</td><td>' +
              esc(dataset[i].output) +
              '</td><td>' +
              row(
                ico('testRow', 'Try in chat', 'message-square', val(i)) +
                  ico('edit', 'Edit example', 'pencil', val(i)) +
                  ico('delete', 'Delete example', 'trash-2', val(i)),
              ) +
              '</td></tr>',
          )
          .join('') +
        '</tbody></table></div><div style="margin-top:12px">' +
        row(
          '<small>' +
            num(ids.length) +
            ' examples · Page ' +
            (pageNo + 1) +
            ' of ' +
            total +
            '</small><span class="spacer"></span>' +
            ico('prev', 'Previous page', 'chevron-left', disabled(!pageNo)) +
            ico('next', 'Next page', 'chevron-right', disabled(pageNo >= total - 1)),
        ) +
        '</div>'
      : '<p>No matching examples.</p>';
  }
  function editor(index = -1, initial = null, correct = false) {
    editIndex = index;
    const p = index >= 0 ? dataset[index] : initial || { input: '', output: '' };
    modal(
      index >= 0 ? 'Edit example' : correct ? 'Correct this reply' : 'Teach Lexi',
      field('User prompt', '<textarea id="newInput" rows="3" autofocus>' + esc(p.input) + '</textarea>') +
        field('Expected reply', '<textarea id="newOutput" rows="4">' + esc(p.output) + '</textarea>') +
        (index < 0
          ? '<label class="row note"><input type="checkbox" id="overwrite" ' +
            (correct ? 'checked' : '') +
            '> Replace existing replies to this prompt</label>'
          : '') +
        '<p>Retrieval can use this immediately. Train again to update the neural model.</p>' +
        buttonBar(
          btn('close', 'Cancel') +
            btn(
              'commitEdit',
              index >= 0 ? 'Save changes' : 'Save example',
              'check',
              'primary',
              'id="btnAddExample"',
            ),
        ),
    );
  }
  function commitEdit() {
    const input = $('newInput').value.trim(),
      output = $('newOutput').value.trim();
    if (!input || !output) throw Error('Fill in both fields first.');
    let next = dataset.slice();
    if (editIndex >= 0) next[editIndex] = { input, output };
    else {
      if ($('overwrite').checked) next = next.filter((p) => Corpus.key(p.input) !== Corpus.key(input));
      if (Corpus.clean([...next, { input, output }]).length === next.length)
        throw Error('That example already exists.');
      next.push({ input, output });
    }
    replaceData(next, 'Example saved. Retrieval updated.');
  }
  function importDialog() {
    imported = null;
    modal(
      'Import dataset',
      field('Dataset file', fileInput('fileDATA', '.json,.jsonl,.ndjson,.csv,.tsv,.txt')) +
        '<p>Use input and output columns, JSON pairs or conversations with user and assistant turns. CSV, TSV and JSONL are supported too.</p>' +
        field(
          'Import mode',
          '<select id="merge"><option value="merge">Merge and skip duplicates</option><option value="replace">Replace current dataset</option></select>',
        ) +
        '<div id="previewData" class="note"></div>' +
        buttonBar(
          btn('close', 'Cancel') +
            btn('applyImport', 'Import examples', 'upload', 'primary', 'id="btnImportData" disabled'),
        ),
    );
  }
  async function readPairs(file) {
    if (!file || file.size > 32 * 1024 * 1024) throw Error('Choose a dataset file up to 32 MiB.');
    const rows = Corpus.parse(await file.text());
    if (!rows.length) throw Error('No usable prompt and reply pairs found.');
    return rows;
  }
  async function previewImport() {
    const file = $('fileDATA').files[0];
    imported = null;
    $('btnImportData').disabled = true;
    $('previewData').textContent = '';
    const pairs = await readPairs(file);
    if ($('fileDATA')?.files[0] !== file) return;
    $('dialogError').hidden = true;
    imported = pairs;
    const added = Corpus.clean([...dataset, ...pairs]).length - dataset.length;
    $('previewData').textContent = num(pairs.length) + ' unique examples · ' + num(added) + ' new if merged';
    $('btnImportData').disabled = false;
  }
  let run = null,
    runs = [];
  function freezeModel({ model, meta }) {
    const kind = meta.kind,
      rows = meta.trainingData || meta.dataset;
    const safeCfg = settings(meta.cfg, trainDefaults);
    const features = Corpus.build([], safeCfg, { ...meta, cfg: safeCfg });
    return {
      kind,
      model,
      features,
      rows,
      split: meta.trainingSplit,
      trainedWith: safeCfg,
      accuracy: typeof meta.trainAccuracy === 'number' ? meta.trainAccuracy : null,
      createdAt: meta.createdAt,
    };
  }
  function activate(m) {
    if (models[m.kind]) Neural.dispose(models[m.kind].model);
    models[m.kind] = m;
    active = m.kind;
    report = null;
  }
  function makeMeta(m) {
    const { vocab, idf, outputList, tokenizer } = m.features;
    return {
      version: 3,
      createdAt: m.createdAt,
      cfg: { ...m.trainedWith, ...cfg },
      vocab,
      idf,
      outputList,
      tokenizer,
      kind: m.kind,
      dataset,
      trainingData: m.rows,
      trainingSplit: m.split,
      trainAccuracy: m.accuracy,
    };
  }
  function selectModel(key) {
    if (key && !models[key]) throw Error('Load a model first.');
    active = key;
    if (!key) {
      cfg.retrievalOn = true;
      cfg.chatMode = 'hybrid';
    }
    saveSettings();
    report = null;
    refresh();
  }
  function discard() {
    for (const m of Object.values(models)) if (m) Neural.dispose(m.model);
    models = { small: null, large: null };
    run = null;
    log('Disposed models. ' + tf.memory().numTensors + ' tensors remain.');
    selectModel('');
  }
  const blocked = () => !!job || !!pending || !ready;
  function showTraining() {
    const stale = models.large && !snapshotMatch(models.large);
    const labels = dataset.map((r) => r.output);
    const nVal = Neural.split(labels, train).valIndices.length;
    $('page').innerHTML =
      '<div class="content">' +
      '<section class="card stack">' +
      row(
        '<div><h2>Train & distil</h2><p>Learn from ' +
          num(dataset.length) +
          ' examples and ' +
          num(corpus.outputList.length) +
          ' distinct replies.</p></div><span class="spacer"></span>' +
          btn('params', 'Training settings', 'settings-2', '', disabled(!!job)),
        'wrap',
      ) +
      row(
        btn('fit', 'Train large model', 'play', 'primary', 'id="btnTrain"' + disabled(blocked())) +
          btn(
            'distill',
            'Distil to small model',
            'layers-3',
            '',
            'id="btnDistill"' + disabled(blocked() || !models.large || stale),
          ) +
          btn('stop', 'Stop', 'square', 'danger', 'id="btnStop"' + disabled(!job || job.stop)),
        'wrap',
      ) +
      (stale
        ? '<div class="banner">The dataset has changed. Retrain the teacher before distilling.</div>'
        : '') +
      '<div class="note" id="statusTrain">' +
      (nVal
        ? num(nVal) + ' validation examples reserved. Every reply stays represented in training.'
        : train.validationSplit
          ? 'No eligible validation rows. Add different prompts with identical replies to test a held-out split.'
          : 'Validation is off.') +
      '</div></section>' +
      '<section class="card stack"><div id="runState"></div><canvas id="lossChart" width="1600" height="450" aria-label="Training and validation cross-entropy loss by epoch" role="img"></canvas><div class="row wrap"><span class="chip on">Train loss</span><span class="chip" style="color:var(--blue)">Validation loss</span><span class="spacer"></span>' +
      btn('view', 'Evaluate', 'chart-no-axes-combined', 'small', val('eval')) +
      btn('view', 'Save model', 'save', 'small', val('models')) +
      '</div></section>' +
      '<section class="card stack">' +
      row(
        '<h2>Run history</h2><span class="spacer"></span>' +
          btn('exportRuns', 'Export metrics', 'download', 'small', disabled(!runs.length)),
      ) +
      (runs.length
        ? '<div class="tableWrap"><table><thead><tr><th>Model</th><th>Epochs</th><th>Best epoch</th><th>Train accuracy</th><th>Validation</th><th>Status</th></tr></thead><tbody>' +
          runs
            .slice()
            .reverse()
            .map((r) => {
              const x = r.points[r.best - 1];
              return (
                '<tr><td>' +
                esc(r.name) +
                '</td><td>' +
                r.points.length +
                '</td><td>' +
                (r.best || '—') +
                '</td><td>' +
                pct(x?.accuracy) +
                '</td><td>' +
                pct(x?.valAccuracy) +
                '</td><td>' +
                esc(r.status) +
                '</td></tr>'
              );
            })
            .join('') +
          '</tbody></table></div>'
        : '<p>Run a training session to see its metrics here. The bundled student is already available in the Playground.</p>') +
      '<p>Teacher · 384 → 192 → 96 hidden units with batch normalisation and dropout. Student · 96 → 48 hidden units. Distillation blends teacher probabilities with the correct labels.</p></section></div>';
    trainingStatus();
  }
  function params() {
    modal(
      'Training settings',
      '<p>Set the next run’s parameters. A student inherits its teacher’s input vocabulary, split and labels.</p><form id="trainForm" class="grid2">' +
        trainFields
          .map(([k, label, min, max, step]) =>
            field(
              label,
              '<input required type="number" id="p_' +
                k +
                '" value="' +
                train[k] +
                '" min="' +
                min +
                '" max="' +
                max +
                '" step="' +
                step +
                '">',
            ),
          )
          .join('') +
        '</form><p>Early stopping restores the lowest validation loss, or training loss if no validation split is possible. A teacher target weight of 1 uses only soft labels.</p>' +
        buttonBar(
          btn('trainDefaults', 'Defaults', 'rotate-ccw', 'plain') +
            btn('commitParams', 'Apply settings', 'check', 'primary'),
        ),
      true,
    );
  }
  function trainingStatus() {
    if (!$('runState')) return;
    const t = run?.points.at(-1),
      best = run?.points[run.best - 1],
      s = job ? t : best || t;
    $('runState').innerHTML =
      row(
        '<h2>' +
          esc(run?.name || 'Learning curve') +
          '</h2><span class="chip">' +
          esc(run?.status || 'Ready') +
          '</span>',
        'spread',
      ) +
      '<div style="height:14px"></div><div class="stats">' +
      stat('Epoch', (t?.epoch || 0) + ' / ' + (run?.max || train.epochsLarge), 'timer') +
      stat('Train loss', dec(s?.loss), 'chart-line') +
      stat('Train accuracy', pct(s?.accuracy), 'target') +
      stat('Validation loss', dec(s?.valLoss), 'activity') +
      '</div>' +
      '<div class="note" id="statusDistill" style="margin-top:12px">' +
      esc(
        job
          ? 'Training on a fixed snapshot. Stop keeps the previous model.'
          : run?.message || 'Loss and accuracy will update after each epoch.',
      ) +
      '</div>';
    drawChart();
  }
  function drawChart() {
    const canvas = $('lossChart');
    if (!canvas) return;
    const w = canvas.clientWidth || 600,
      h = canvas.clientHeight || 245;
    canvas.width = 2 * w;
    canvas.height = 2 * h;
    const c = canvas.getContext('2d'),
      style = getComputedStyle(root);
    c.scale(2, 2);
    const pts = run?.points || [],
      max = Math.max(1, ...pts.map((t) => Math.max(t.loss, t.valLoss || 0))) * 1.06;
    const X = (i) => 42 + (i * (w - 59)) / Math.max(1, pts.length - 1),
      Y = (v) => h - 27 - ((h - 47) * v) / max;
    c.font = '11px Inter';
    c.fillStyle = style.getPropertyValue('--muted');
    for (let i = 0; i < 5; i++) {
      const v = (max * i) / 4;
      c.strokeStyle = style.getPropertyValue('--line');
      c.beginPath();
      c.moveTo(40, Y(v));
      c.lineTo(w - 12, Y(v));
      c.stroke();
      c.fillText(v.toFixed(1), 4, Y(v) + 3);
    }
    if (!pts.length) {
      c.textAlign = 'center';
      c.fillText('Start training to plot loss', w / 2, h * 0.45);
      return;
    }
    for (const [key, color] of [
      ['loss', '--accent'],
      ['valLoss', '--blue'],
    ]) {
      if (pts[0][key] == null) continue;
      c.lineWidth = 2.2;
      c.strokeStyle = style.getPropertyValue(color);
      c.beginPath();
      pts.forEach((t, i) => c.lineTo(X(i), Y(t[key])));
      c.stroke();
      c.fillStyle = c.strokeStyle;
      c.beginPath();
      c.arc(X(pts.length - 1), Y(pts.at(-1)[key]), 3.5, 0, 2 * Math.PI);
      c.fill();
    }
    c.fillStyle = style.getPropertyValue('--muted');
    c.textAlign = 'center';
    const interval = Math.max(1, Math.ceil(pts.length / Math.floor(w / 55)));
    for (let i = 0; i < pts.length; i += interval) c.fillText(i + 1, X(i), h - 6);
  }
  async function fit(small) {
    if (blocked()) return;
    const teacher = small ? models.large : null;
    if (small && !snapshotMatch(teacher)) throw Error('Train a teacher on this dataset first.');
    const rows = dataset.slice(),
      options = { ...train };
    if (corpus.outputList.length < 2) throw Error('Training needs at least two different replies.');
    const split =
      teacher?.split ||
      Neural.split(
        rows.map((p) => p.output),
        options,
      );
    const features =
      teacher?.features ||
      Corpus.build(
        split.trainIndices.map((i) => rows[i]),
        options,
      );
    const width = Object.keys(features.vocab).length,
      nOut = features.outputList.length;
    if (!width) throw Error('Empty vocabulary. Check the examples and token settings.');
    if (width * rows.length > 32000000 || width * 384 + nOut * 96 > 15000000)
      throw Error(
        'Dense training exceeds the browser memory budget. Reduce the dataset or n-gram size. Retrieval remains available.',
      );
    const labels = new Map(features.outputList.map((o, i) => [o, i]));
    const X = rows.map((p) => features.vector(p.input)),
      Y = rows.map((p) => labels.get(p.output));
    job = { stop: false };
    run = {
      name: small ? 'Student distillation' : 'Teacher training',
      points: [],
      max: small ? options.epochsSmall : options.epochsLarge,
      settings: options,
      status: 'Running',
      started: new Date().toISOString(),
      size: rows.length,
    };
    runs.push(run);
    refresh();
    log(run.name + ' started · ' + rows.length + ' examples, ' + width + ' features, ' + nOut + ' labels.');
    try {
      const result = await Neural.fit({
        X,
        Y,
        nOut,
        cfg: options,
        split,
        teacher: teacher?.model,
        onEpoch: (t) => {
          run.points.push(t);
          trainingStatus();
        },
        shouldStop: () => job.stop,
      });
      if (result.stopped || job.stop) {
        Neural.dispose(result.model);
        run.status = 'Stopped';
        run.message = 'Stopped. Previous models are unchanged.';
      } else {
        run.best = result.bestEpoch;
        run.status = 'Completed';
        const t = run.points[run.best - 1];
        if (teacher) {
          options.ngram = teacher.trainedWith.ngram;
          options.minTokenLength = teacher.trainedWith.minTokenLength;
        }
        activate({
          kind: small ? 'small' : 'large',
          model: result.model,
          rows,
          features,
          split,
          accuracy: t.accuracy,
          trainedWith: options,
          createdAt: new Date().toISOString(),
        });
        run.message =
          modelNames[active] +
          ' active · Best epoch ' +
          result.bestEpoch +
          ' · ' +
          result.trainCount +
          ' training and ' +
          result.valCount +
          ' validation rows.';
      }
      toast(run.message);
      log(run.message);
    } catch (e) {
      run.status = 'Failed';
      run.message = e.message;
      error(e);
    } finally {
      job = null;
      run.ended = new Date().toISOString();
      if (view === 'train' || view === 'models' || view === 'play' || view === 'eval') refresh();
      else nav();
    }
  }
  // The probe set is never added to the training corpus. Null denotes an expected abstention.
  const probes = [
    ['What does TF-IDF mean?', 5],
    ['Why use stemming?', 6],
    ['Can you explain n-grams?', 7],
    ['Define transfer learning', 8],
    ['What is distilation?', 9],
    ['Tell me about deep learning', 11],
    ['Explain bag of words', 12],
    ['Define word embeddings', 13],
    ['How do transformers work?', 14],
    ['Could you explain RAG?', 15],
    ['Please tell me a joke', 20],
    ['Explain your limitations', 23],
    ['Define gradient descent', 24],
    ['What does cross-validation mean?', 25],
    ['Explain Markov chains', 30],
    ['What are neural networks?', 31],
    ['How to center a div with CSS?', 33],
    ['Capital of France?', 39],
    ['What is the weather today?', null],
    ['Where can I find an umbrella?', null],
    ['What is the capital of Portugal?', null],
    ['zzqxv', null],
  ].map(([input, i]) => ({ input, output: i === null ? null : starterPairs[i].output }));
  let suite = 'probe',
    custom = [],
    report = null,
    evaluating = false;
  function evalSets() {
    const m = current();
    return [
      ['probe', 'Starter paraphrases + unknowns'],
      ['challenge', '43 new phrasings · challenge'],
      ['all', 'Live dataset · self-check'],
      ...(m ? [['snapshot', 'Neural snapshot · self-check']] : []),
      ...(m?.split?.valIndices.length ? [['held', 'Validation rows · neural only']] : []),
      ...(custom.length ? [['custom', 'Imported test set']] : []),
    ];
  }
  function evalRows() {
    if (suite === 'challenge') return challengePairs;
    const m = current();
    return suite === 'held'
      ? m.split.valIndices.map((i) => m.rows[i])
      : suite === 'snapshot'
        ? m.rows
        : suite === 'custom'
          ? custom
          : suite === 'all'
            ? dataset
            : probes;
  }
  function showEval() {
    if (!evalSets().some(([key]) => key === suite)) suite = 'probe';
    $('page').innerHTML =
      '<div class="content"><section class="card stack"><h2>Compare response paths</h2><p>Run the same prompts through each path with a fresh context. The neural column uses the raw top prediction. Retrieval and hybrid use your current confidence gate.</p>' +
      row(
        '<select id="suite" aria-label="Test set">' +
          opts(evalSets(), suite) +
          '</select>' +
          btn('customEval', 'Import test set', 'upload') +
          '<span class="spacer"></span>' +
          btn(
            'evaluate',
            evaluating ? 'Running…' : 'Run evaluation',
            'play',
            'primary',
            'id="btnEval"' + disabled(evaluating || !!job || !!pending),
          ),
        'wrap',
      ) +
      '<div class="note">' +
      esc(
        {
          challenge: 'One new phrasing per starter reply. Compare exact answers and coverage. A reasonable alternative greeting can still count as a miss.',
          probe:
            '18 reworded questions and four prompts expected to get no answer. These prompts were used to refine retrieval during development.',
          all: 'Retrieval can see these prompts. This measures recall on existing examples.',
          snapshot:
            'Includes every example in the selected model’s snapshot. Training and validation rows are both included.',
          held: 'These examples were held out of fitting and used to select the best epoch. Retrieval is excluded to avoid leakage.',
          custom: 'Test pairs stay separate from your training data. Overlap is reported after scoring.',
        }[suite],
      ) +
      '</div><div class="row wrap"><span class="chip on">' +
      esc(modelNames[active]) +
      '</span><span class="chip">' +
      num(evalRows().length) +
      ' prompts</span><span class="chip">' +
      (cfg.confidenceGateOn ? 'Gate ' + dec(cfg.confidence) : 'Gate off') +
      '</span></div></section><div id="evalResults" class="stack"></div></div>';
    renderReport();
  }
  function renderReport() {
    if (!$('evalResults')) return;
    if (!report) {
      $('evalResults').innerHTML =
        '<section class="card stack"><h3>How to read the results</h3><p>Accuracy counts exact reply text and correct abstentions. Coverage is the fraction of questions that received a reply. Inspect misses before adding corrected examples.</p><p>For a stricter comparison, import separate question and reply pairs that use the same output labels as training.</p></section>';
      return;
    }
    const { rows, summary, overlap } = report;
    const cards = Object.entries(summary)
      .map(
        ([path, metrics]) =>
          '<div class="card stack"><h3>' +
          esc(path) +
          '</h3><h2 style="font-size:27px">' +
          pct(metrics.accuracy) +
          '</h2>' +
          bar(metrics.accuracy) +
          '<div>' +
          kv('Correct', metrics.correct + ' / ' + rows.length) +
          kv('Coverage', pct(metrics.coverage)) +
          kv('Abstentions', metrics.abstained) +
          '</div></div>',
      )
      .join('');
    $('evalResults').innerHTML =
      '<div class="grid3">' +
      cards +
      '</div>' +
      thresholdPanel() +
      '<section class="card stack">' +
      row(
        '<h2>Prompt review</h2><span class="spacer"></span><label class="row note"><input type="checkbox" id="misses"> Only misses</label>',
        'wrap',
      ) +
      '<p>' +
      overlap.train +
      ' prompts overlap the model’s training rows and ' +
      overlap.live +
      ' overlap the current dataset. ' +
      (report.suite === 'held'
        ? 'This is a validation estimate.'
        : 'Overlapping prompts can inflate accuracy.') +
      '</p><div id="evalTable"></div><small>Review shows up to 100 rows. Export the report for all prompts, outputs and settings.</small></section>';
    renderReview();
    thresholdPreview();
  }
  function summariseThreshold(rows, key, threshold) {
    let answered = 0,
      correct = 0,
      correctAnswered = 0;
    for (const r of rows) {
      const x = r[key],
        output = x.score >= threshold ? x.candidate : null;
      if (output !== null) {
        answered++;
        if (output === r.expected) correctAnswered++;
      }
      if (output === r.expected) correct++;
    }
    return {
      threshold,
      answered,
      correct,
      abstained: rows.length - answered,
      coverage: answered / rows.length,
      accuracy: correct / rows.length,
      answerAccuracy: answered ? correctAnswered / answered : null,
    };
  }
  function thresholdPanel() {
    const keys = Object.keys(report.summary),
      start = keys.at(-1);
    return (
      '<section class="card stack">' +
      row(
        '<h2>Confidence preview</h2><span class="spacer"></span><select id="previewPath" aria-label="Preview path">' +
          opts(
            keys.map((k) => [k, k]),
            start,
          ) +
          '</select>',
        'wrap',
      ) +
      '<p>Move the threshold to replay these scores with a gate. Check the trade-off between wrong answers and skipped questions.</p>' +
      '<label class="range" for="previewGate">' +
      row('Threshold<output id="previewNumber"></output>', 'spread') +
      '<input id="previewGate" type="range" min="0" max="1" step="0.05" value="' +
      report.options.confidence +
      '"></label>' +
      '<div class="stats" id="previewMetrics" aria-live="polite"></div>' +
      row(
        '<small style="flex:1;min-width:190px">Preview only. Applying a threshold enables the gate for all chat modes. Test on fresh prompts after tuning.</small>' +
          btn('applyGate', 'Apply threshold', 'check'),
        'wrap',
      ) +
      '</section>'
    );
  }
  function thresholdPreview() {
    const k = $('previewPath').value,
      threshold = Number($('previewGate').value);
    const r = report.thresholdSweep[k][Math.round(threshold * 20)];
    $('previewGate').style.setProperty('--pct', 100 * threshold + '%');
    $('previewNumber').textContent = threshold.toFixed(2);
    $('previewMetrics').innerHTML =
      stat('Answered', r.answered + ' / ' + report.rows.length, 'message-square') +
      stat('Abstained', r.abstained, 'shield-check') +
      stat('Correct overall', pct(r.accuracy), 'target') +
      stat('Correct if answered', pct(r.answerAccuracy), 'check-check');
  }
  function renderReview() {
    const paths = Object.keys(report.summary);
    const rows = report.rows
      .filter((r) => !$('misses').checked || paths.some((k) => !r[k].correct))
      .slice(0, 100);
    $('evalTable').innerHTML = !rows.length
      ? '<p>No misses.</p>'
      : '<div class="tableWrap"><table><thead><tr><th>Prompt</th>' +
        paths.map((k) => '<th>' + k + '</th>').join('') +
        '<th></th></tr></thead><tbody>' +
        rows
          .map(
            (r) =>
              '<tr><td style="width:42%">' +
              esc(r.input) +
              '</td>' +
              paths
                .map(
                  (k) =>
                    '<td class="' +
                    (r[k].correct ? 'good' : 'danger') +
                    '">' +
                    (r[k].correct ? 'Correct' : 'Miss') +
                    '</td>',
                )
                .join('') +
              '<td>' +
              ico('review', 'Review prompt', 'scan-search', val(r.i)) +
              '</td></tr>',
          )
          .join('') +
        '</tbody></table></div>';
  }
  async function evaluate() {
    if (evaluating || job || pending) return;
    const m = current(),
      tests = evalRows(),
      mode = suite,
      options = { ...cfg };
    const trainSet = new Set(
      (m?.split ? m.split.trainIndices.map((i) => m.rows[i]) : m?.rows || []).map((p) => Corpus.key(p.input)),
    );
    const liveSet = new Set(dataset.map((p) => Corpus.key(p.input)));
    const rows = [],
      paths = mode === 'held' ? ['Neural'] : m ? ['Neural', 'Retrieval', 'Hybrid'] : ['Retrieval'];
    evaluating = true;
    report = null;
    showEval();
    nav();
    const start = performance.now();
    try {
      for (let i = 0; i < tests.length; i++) {
        if (i % 20 === 0) {
          if ($('btnEval')) $('btnEval').textContent = 'Running ' + i + ' / ' + tests.length;
          await new Promise((resolve) => setTimeout(resolve, 0));
        }
        if (view !== 'eval' || mode !== suite || m !== current()) return;
        const { input, output } = tests[i],
          entry = { i, input, expected: output };
        for (const path of paths) {
          const pred = predict(input, [], path === 'Retrieval' ? null : m, {
            ...options,
            chatMode: path === 'Neural' ? 'model' : 'hybrid',
            confidenceGateOn: path === 'Neural' ? false : options.confidenceGateOn,
            retrievalOn: true,
          });
          const answer = pred.abstain ? null : pred.response;
          entry[path] = {
            answer,
            candidate: pred.candidate,
            score: pred.confidence,
            correct: answer === output,
            path: pred.path,
          };
        }
        rows.push(entry);
      }
      const summary = {};
      for (const p of paths) {
        const correct = rows.filter((r) => r[p].correct).length,
          abstained = rows.filter((r) => r[p].answer === null).length;
        summary[p] = {
          correct,
          accuracy: correct / rows.length,
          abstained,
          coverage: (rows.length - abstained) / rows.length,
        };
      }
      const thresholdSweep = Object.fromEntries(
        paths.map((k) => [k, Array.from({ length: 21 }, (_, i) => summariseThreshold(rows, k, i / 20))]),
      );
      const overlap = {
        train: tests.filter((r) => trainSet.has(Corpus.key(r.input))).length,
        live: tests.filter((r) => liveSet.has(Corpus.key(r.input))).length,
      };
      report = {
        suite: mode,
        model: modelNames[active],
        createdAt: new Date().toISOString(),
        modelCreatedAt: m?.createdAt,
        elapsedMs: performance.now() - start,
        options,
        overlap,
        summary,
        thresholdSweep,
        rows,
      };
      log(
        'Evaluated ' +
          rows.length +
          ' prompts · ' +
          paths.map((k) => k + ' ' + pct(summary[k].accuracy)).join(' · '),
      );
    } finally {
      evaluating = false;
      if (view === 'eval') {
        showEval();
        nav();
      }
    }
  }
  let slots = [];
  function showModels() {
    const cards = ['large', 'small']
      .map((k) => {
        const m = models[k];
        return (
          '<section class="card stack ' +
          (active === k ? 'active' : '') +
          '">' +
          row(
            '<span class="tile">' +
              icon(k === 'large' ? 'network' : 'layers-3') +
              '</span><h2>' +
              modelNames[k] +
              '</h2><span class="spacer"></span>' +
              (m
                ? '<span class="chip ' +
                  (active === k ? 'on' : '') +
                  '">' +
                  (active === k ? 'Active' : 'Ready') +
                  '</span>'
                : ''),
          ) +
          (m
            ? '<div>' +
              kv('Parameters', num(m.model.countParams())) +
              kv('Neural features', num(Object.keys(m.features.vocab).length)) +
              kv('Output classes', num(m.features.outputList.length)) +
              kv('Training accuracy', pct(m.accuracy)) +
              kv('Float32 weights', (m.model.countParams() / 256).toFixed(1) + ' KiB') +
              '</div>' +
              '<p>' +
              (snapshotMatch(m)
                ? 'In sync with the dataset.'
                : 'The live dataset differs from the training snapshot.') +
              '</p>' +
              row(
                btn('select', 'Use in chat', 'message-square', '', val(k)) +
                  btn('save', 'Save model', 'save', 'primary', val(k) + disabled(blocked())),
                'wrap',
              )
            : '<p>' +
              (k === 'large'
                ? 'Train the large teacher on your current dataset before distilling a student.'
                : 'Distil a teacher, load a checkpoint or restore the bundled student.') +
              '</p>' +
              btn('view', 'Go to training', 'arrow-right', '', val('train'))) +
          '</section>'
        );
      })
      .join('');
    $('page').innerHTML =
      '<div class="content"><div class="grid2">' +
      cards +
      '</div><section class="card stack"><h2>Saved checkpoints</h2><p>Named models stored in this browser’s IndexedDB. Download a portable bundle to transfer a model to another device.</p><div id="slots" class="stack">Checking storage…</div></section>' +
      '<section class="card stack"><h2>In-memory models</h2><p>Restoring the starter student keeps your current dataset. Reset clears both models from memory and leaves saved checkpoints intact.</p>' +
      row(
        btn('starter', 'Restore starter model', 'rotate-ccw', '', disabled(blocked())) +
          btn(
            'reset',
            'Reset models',
            'trash-2',
            'danger',
            'id="btnResetModel"' + disabled(blocked() || !(models.small || models.large)),
          ),
        'wrap',
      ) +
      '</section></div>';
    listSlots();
  }
  async function listSlots() {
    const container = $('slots');
    if (!container) return;
    try {
      slots = await ModelIO.list();
      container.innerHTML = slots.length
        ? slots
            .map((k, i) =>
              row(
                icon('hard-drive') +
                  '<span class="trim">' +
                  esc(k === 'legacy' ? 'Original v2 checkpoint' : k) +
                  '</span><span class="spacer"></span>' +
                  btn('loadSlot', 'Load', 'folder-open', 'small', val(i) + disabled(blocked())) +
                  (k === 'legacy'
                    ? ''
                    : ico('removeSlot', 'Delete checkpoint', 'trash-2', val(i) + disabled(blocked()))),
              ),
            )
            .join('')
        : '<p>No saved checkpoints in this browser.</p>';
    } catch (e) {
      container.textContent = 'Local database unavailable. File export and import are still available.';
    }
  }
  let saveKind;
  function saveDialog(k) {
    saveKind = k;
    modal(
      'Save ' + modelNames[k],
      '<p>Includes weights, settings, the training snapshot and your current dataset. Conversation history stays out of exports.</p>' +
        btn('bundle', 'Download single bundle', 'download', 'primary') +
        btn('trio', 'Download JSON + BIN + metadata', 'file-down') +
        '<small>Your browser may ask to allow three downloads.</small><hr>' +
        field(
          'Local checkpoint name',
          '<input id="slotName" maxlength="80" value="' +
            modelNames[k] +
            ' ' +
            new Date().toISOString().slice(0, 16).replace('T', ' ') +
            '">',
        ) +
        btn('saveSlot', 'Save to IndexedDB', 'hard-drive'),
    );
  }
  function loadDialog() {
    modal(
      'Load model',
      '<p>Load the matching data and settings with your model. This replaces the current dataset and the same-size model in memory.</p>' +
        field('Single model bundle', fileInput('fileBundle')) +
        btn('loadBundle', 'Load bundle', 'upload', 'primary') +
        '<details><summary>Three-file import · v2 or v3</summary><div class="stack">' +
        field('Model JSON', fileInput('fileJSON')) +
        field('Weights BIN', fileInput('fileBIN', '.bin')) +
        field('Metadata JSON', fileInput('fileMETA')) +
        btn('loadTrio', 'Load three files', 'upload') +
        '</div></details>',
    );
  }
  async function modelOp(action, k, confirmReplace = false) {
    if (blocked()) return;
    let m = null;
    pending = action;
    try {
      if (['saveSlot', 'bundle', 'trio'].includes(action)) {
        const x = models[saveKind];
        if (!x) throw Error('Please select a model.');
        if (action === 'saveSlot') {
          const key = $('slotName').value.trim();
          if ((await ModelIO.list()).includes(key) && !confirm('Replace the saved checkpoint “' + key + '”?'))
            return;
          await ModelIO.save(key, x.model, makeMeta(x));
        } else await ModelIO.download(x.model, makeMeta(x), action);
        close();
        log('Model saved · ' + action);
        toast(action === 'saveSlot' ? 'Checkpoint saved.' : 'Download started.');
        refresh();
        return;
      }
      if (action === 'starter') {
        m = await ModelIO.fromBundle(new Blob([$('starter').textContent]));
      } else if (action === 'loadBundle') {
        m = await ModelIO.fromBundle($('fileBundle').files[0]);
      } else if (action === 'loadTrio') {
        m = await ModelIO.fromFiles($('fileJSON').files[0], $('fileBIN').files[0], $('fileMETA').files[0]);
      } else if (action === 'loadSlot') {
        if (
          !confirm(
            'Load this checkpoint and its dataset? This replaces the current dataset and same-size model.',
          )
        )
          return;
        m = await ModelIO.load(slots[k]);
      }
      const next = freezeModel(m);
      if (action !== 'starter') {
        const newData = Corpus.clean(m.meta.dataset);
        if (!newData.length) throw Error('A non-empty dataset is required.');
        const index = Corpus.build(newData, next.trainedWith);
        cfg = settings(m.meta.cfg);
        if (m.meta.version === 2) cfg.joinHistory = true;
        train = next.trainedWith;
        undoData = dataset;
        dataset = newData;
        corpus = index;
        saved = put(DATA_KEY, dataset);
        saveSettings();
      }
      activate(next);
      m = null;
      close();
      log(modelNames[active] + ' loaded.');
      if (!confirmReplace) toast(modelNames[active] + ' loaded.');
    } finally {
      if (m) Neural.dispose(m.model);
      pending = '';
      if (!$('dialog').open) refresh();
    }
  }
  function guide() {
    modal(
      'Lexi Studio · Quick guide',
      '<p>Lexi is a local reply classifier. It chooses from the responses in a dataset or model snapshot and does not generate free-form text.</p>' +
        '<h3>1. Try a prompt</h3><p>The included student learned all 43 starter pairs. Hybrid combines its prediction with matching examples. Model only bypasses retrieval. Inspect individual replies to see the top results.</p>' +
        '<h3>2. Teach or correct</h3><p>Add a new pair, edit a reply or import a dataset. Use the conflicts filter to find prompts with competing replies. Neural weights stay frozen until you train again.</p>' +
        '<h3>3. Train and compare</h3><p>Train the large teacher, then distil its knowledge into a smaller student. Use several prompts per reply to enable validation. Switch between models in the composer. Test both on unseen prompts in Evaluation.</p>' +
        '<h3>4. Keep your work</h3><p>Open Models to save a checkpoint or download a bundle before closing. Browser storage is specific to your browser and file location. Use the runtime panel to manage chat history and compute settings.</p>' +
        '<hr><h3>Changes since v2.5</h3><p>Offline runtime and student, sparse Unicode search, correction tools, independent model snapshots, validation-aware training, reproducible seeds, comparative tests, named saves and v2 import.</p>' +
        buttonBar(
          btn('licenses', 'Licences', 'file-json', 'plain') + btn('close', 'Got it', 'check', 'primary'),
        ),
      true,
    );
  }
  function runtimeDialog() {
    modal(
      'Local runtime',
      '<p>Everything runs in this browser. No API keys or network connections are required.</p><div>' +
        kv('TensorFlow.js', window.tf ? tf.version.tfjs : 'Unavailable') +
        kv('Compute', ready ? tf.getBackend() : 'Retrieval only') +
        kv('Live tensors', ready ? tf.memory().numTensors : '—') +
        kv('Vocabulary', num(Object.keys(corpus.vocab).length)) +
        kv('Training accuracy', pct(current()?.accuracy)) +
        '</div>' +
        field(
          'Compute backend',
          '<select id="backend"' +
            disabled(blocked()) +
            '>' +
            opts(
              [
                ['cpu', 'CPU'],
                ['webgl', 'WebGL'],
              ],
              ready ? tf.getBackend() : 'cpu',
            ) +
            '</select>',
        ) +
        '<p>CPU is the default for small datasets. WebGL availability and speed depend on your graphics driver.</p><hr>' +
        switcher('remember', 'Save conversations on this device', historyOn) +
        row(
          btn('theme', 'Toggle theme', 'moon') + btn('eraseHistory', 'Clear all chats', 'trash-2', 'danger'),
          'wrap',
        ),
    );
  }
  async function changeBackend(requested) {
    if (blocked()) return;
    const old = tf.getBackend();
    pending = 'backend';
    try {
      if (!(await tf.setBackend(requested))) throw Error('Backend not available.');
      await tf.ready();
      if (current()) Neural.predict(current().model, [current().features.vector('hello')]);
      put('lexi.backend', requested);
      log('Compute backend · ' + requested);
    } catch (e) {
      await tf.setBackend(old);
      await tf.ready();
      log(e.message);
      toast('Backend unavailable. Kept ' + old + '.');
      close();
    } finally {
      pending = '';
      runtime();
      if ($('dialog').open) runtimeDialog();
      refresh();
    }
  }
  async function copyReply(text) {
    try {
      await navigator.clipboard.writeText(text);
      toast('Reply copied.');
    } catch {
      modal(
        'Copy reply',
        '<textarea id="copyText" rows="5" readonly>' +
          esc(text) +
          '</textarea><p>Use your device’s copy shortcut.</p>',
      );
      $('copyText').select();
    }
  }
  async function action(a, v, el) {
    switch (a) {
      case 'view':
        return navigate(v);
      case 'trainNav':
        return navigate('train');
      case 'close':
        dismissPanels();
        close();
        return;
      case 'sidebar':
        if (matchMedia('(max-width:1000px)').matches) panel('showNav');
        else root.classList.toggle('collapsed');
        return;
      case 'tune':
        return panel('showInspect');
      case 'theme':
        setTheme(!root.classList.contains('dark'));
        put('lexi.dark', root.classList.contains('dark'));
        return;
      case 'guide':
        return guide();
      case 'licenses':
        return modal('Open source licences', '<pre>' + esc($('licenses').textContent) + '</pre>', true);
      case 'runtime':
        return runtimeDialog();
      case 'log':
        modal(
          'System log',
          '<pre id="log">' +
            esc(logs.join('\n')) +
            '</pre>' +
            buttonBar(btn('exportLog', 'Export log', 'download')),
          true,
        );
        $('log').scrollTop = $('log').scrollHeight;
        return;
      case 'exportLog':
        return download('lexi-log.txt', logs.join('\n'), true);
      case 'new':
        newChat();
        $('userInput').focus();
        return;
      case 'resume':
        return newChat(chats[v]);
      case 'chatMenu':
        return modal(
          'Conversation',
          field('Title', '<input id="chatTitle" value="' + esc(chat.title) + '" maxlength="75">') +
            btn('rename', 'Rename chat', 'pencil') +
            btn('exportChat', 'Export conversation', 'download') +
            btn('clear', 'Clear chat', 'trash-2', 'danger', 'id="btnClearChat"'),
        );
      case 'rename':
        chat.title = $('chatTitle').value.trim() || chat.title;
        saveChats();
        close();
        recents();
        return;
      case 'exportChat':
        download('lexi-chat.json', {
          ...chat,
          messages: chat.turns.flatMap((t) => [
            { role: 'user', content: t.input },
            { role: 'assistant', content: t.result.response },
          ]),
        });
        close();
        return;
      case 'clear':
        if (confirm('Delete this conversation?')) {
          chats = chats.filter((c) => c !== chat);
          saveChats();
          close();
          newChat();
        }
        return;
      case 'eraseHistory':
        if (confirm('Delete all conversations?')) {
          chats = [];
          put('lexi.chats', []);
          close();
          newChat();
        }
        return;
      case 'send':
        return send();
      case 'sample':
        return send(v === 'what is tfidf' ? 'What is TF-IDF?' : v);
      case 'retry':
        return send(chat.turns.at(-1).input, true);
      case 'copy':
        return copyReply(chat.turns[v].result.response);
      case 'correct': {
        const t = chat.turns[v];
        return editor(-1, { input: t.input, output: t.result.abstain ? '' : t.result.response }, true);
      }
      case 'matches':
        return inspect(v);
      case 'advanced':
        return advanced();
      case 'defaults':
        report = null;
        cfg = { ...defaults };
        saveSettings();
        showPlay();
        return;
      case 'mode':
        report = null;
        cfg.chatMode = v;
        saveSettings();
        showPlay();
        return;
      case 'toggle':
        if (v === 'remember') {
          if (
            historyOn &&
            !confirm(
              'Remove saved chats from this browser? Open chats stay in memory until this page closes.',
            )
          )
            return;
          historyOn = !historyOn;
          put('lexi.keepChats', historyOn);
          put('lexi.chats', historyOn ? chats : []);
          runtimeDialog();
          return;
        }
        cfg[v] = !cfg[v];
        report = null;
        saveSettings();
        if (['fuzzy', 'joinHistory'].includes(v)) {
          el.setAttribute('aria-pressed', cfg[v]);
          el.setAttribute('aria-checked', cfg[v]);
          return;
        }
        showPlay();
        $('controls')
          .querySelector('[data-value="' + v + '"]')
          ?.focus();
        return;
      case 'teach': {
        const t = chat?.turns.at(-1);
        return editor(-1, {
          input: $('userInput').value.trim() || t?.input || '',
          output: !$('userInput').value.trim() && t && !t.result.abstain ? t.result.response : '',
        });
      }
      case 'add':
        return editor();
      case 'edit':
        return editor(+v);
      case 'commitEdit':
        return commitEdit();
      case 'delete':
        if (confirm('Remove this example from the current dataset?'))
          replaceData(
            dataset.filter((_, i) => i !== +v),
            'Example deleted.',
          );
        return;
      case 'testRow': {
        const p = dataset[v].input;
        newChat();
        $('userInput').value = p;
        resizeInput();
        $('userInput').focus();
        return;
      }
      case 'prev':
        pageNo--;
        dataRows();
        $('page').scrollTop = 0;
        return;
      case 'next':
        pageNo++;
        dataRows();
        $('page').scrollTop = 0;
        return;
      case 'conflicts':
        conflictsOnly = !conflictsOnly;
        pageNo = 0;
        return showData();
      case 'undo':
        if (undoData) replaceData(undoData, 'Last dataset change undone.', false);
        return;
      case 'clean': {
        const rows = Corpus.clean(dataset);
        if (rows.length === dataset.length) toast('Dataset is clean. No duplicate pairs found.');
        else
          replaceData(rows, 'Removed ' + (dataset.length - rows.length) + ' duplicate or invalid examples.');
        return;
      }
      case 'restore':
        if (confirm('Replace the current dataset with all 43 starter examples?'))
          replaceData(starterPairs, 'Starter dataset restored.');
        return;
      case 'import':
        return importDialog();
      case 'applyImport':
        if (imported)
          replaceData(
            $('merge').value === 'merge' ? [...dataset, ...imported] : imported,
            'Dataset imported.',
          );
        return;
      case 'exportData':
        return download('chatbot_dataset_v2.json', dataset);
      case 'params':
        return params();
      case 'trainDefaults':
        for (const [k] of trainFields) $('p_' + k).value = trainDefaults[k];
        return;
      case 'commitParams':
        if (!$('trainForm').reportValidity()) return;
        report = null;
        train = Object.fromEntries(trainFields.map(([k]) => [k, Number($('p_' + k).value)]));
        saveSettings();
        recalc();
        close();
        refresh();
        return;
      case 'fit':
        return fit(false);
      case 'distill':
        return fit(true);
      case 'stop':
        if (job) {
          job.stop = true;
          el.disabled = true;
          el.textContent = 'Stopping…';
        }
        return;
      case 'exportRuns':
        return download('lexi-training.json', runs);
      case 'evaluate':
        return evaluate();
      case 'applyGate':
        cfg.confidenceGateOn = true;
        cfg.confidence = Number($('previewGate').value);
        saveSettings();
        toast('Chat threshold set to ' + cfg.confidence.toFixed(2) + '. Evaluation refreshed.');
        return evaluate();
      case 'customEval':
        return modal(
          'Import a test set',
          field('Test pairs', fileInput('testFile', '.json,.jsonl,.csv,.tsv,.ndjson,.txt')) +
            '<p>Use the same prompt and reply format as the dataset. The file stays separate from training.</p>' +
            btn('readTests', 'Use test set', 'file-up', 'primary'),
        );
      case 'readTests':
        custom = await readPairs($('testFile').files[0]);
        suite = 'custom';
        report = null;
        close();
        refresh();
        return;
      case 'exportEval':
        if (report) download('lexi-evaluation.json', report);
        return;
      case 'review': {
        const r = report.rows[v];
        return modal(
          'Review prompt',
          '<h3>' +
            esc(r.input) +
            '</h3><p>Expected · ' +
            esc(r.expected ?? 'Abstain') +
            '</p>' +
            Object.keys(report.summary)
              .map(
                (k) =>
                  '<hr><h3 class="' +
                  (r[k].correct ? 'good' : 'danger') +
                  '">' +
                  k +
                  ' · ' +
                  dec(r[k].score) +
                  '</h3><p>' +
                  esc(r[k].answer ?? 'Abstained') +
                  '</p>',
              )
              .join('') +
            (r.expected ? btn('teachProbe', 'Teach this example', 'plus') : '') +
            '<small>Teaching a test example changes the dataset and makes this prompt unsuitable for independent evaluation.</small>' +
            '<input type="hidden" id="reviewID" value="' +
            r.i +
            '">',
        );
      }
      case 'teachProbe': {
        const r = report.rows[$('reviewID').value];
        return editor(-1, { input: r.input, output: r.expected }, true);
      }
      case 'select':
        selectModel(v);
        navigate('play');
        return;
      case 'save':
        return saveDialog(v);
      case 'reset':
        if (!blocked() && confirm('Reset all models in memory? Save first to keep any unsaved weights.'))
          discard();
        return;
      case 'loadFile':
        return loadDialog();
      case 'starter':
        if (models.small && !confirm('Replace the current student with the starter model?')) return;
        return modelOp('starter');
      case 'bundle':
      case 'trio':
      case 'saveSlot':
      case 'loadSlot':
      case 'loadBundle':
      case 'loadTrio':
        return modelOp(a, v);
      case 'removeSlot':
        if (!blocked() && confirm('Permanently delete checkpoint “' + slots[v] + '”?')) {
          await ModelIO.remove(slots[v]);
          await listSlots();
        }
        return;
    }
  }
  function bind() {
    document.addEventListener('click', (e) => {
      const el = e.target.closest('[data-action]');
      if (!el || el.disabled) return;
      action(el.dataset.action, el.dataset.value, el).catch(error);
    });
    document.addEventListener('keydown', (e) => {
      if (e.key === 'Escape' && !$('dialog').open) dismissPanels();
      if (e.target === $('userInput') && e.key === 'Enter' && !e.shiftKey && !e.isComposing) {
        e.preventDefault();
        try {
          send();
        } catch (err) {
          error(err);
        }
      }
    });
    $('shade').onclick = dismissPanels;
    $('userInput').oninput = resizeInput;
    document.addEventListener('input', (e) => {
      const id = e.target.id;
      if (id === 'previewGate') thresholdPreview();
      if (['neuralWeight', 'confidence', 'topK'].includes(id)) {
        report = null;
        cfg[id] = Number(e.target.value);
        updateRange(id);
        saveSettings();
      } else if (id === 'searchData') {
        filter = e.target.value;
        pageNo = 0;
        dataRows();
      }
    });
    document.addEventListener('change', (e) => {
      const { id, value } = e.target;
      if (id === 'whichModel') selectModel(value);
      if (id === 'maxHistory') {
        cfg.maxHistory = Number(value);
        saveSettings();
      }
      if (id === 'fileDATA') previewImport().catch(error);
      if (id === 'suite') {
        suite = value;
        report = null;
        refresh();
      }
      if (id === 'previewPath') thresholdPreview();
      if (id === 'misses') renderReview();
      if (id === 'backend') changeBackend(value).catch(error);
    });
    window.addEventListener('resize', () => {
      if (view === 'train') drawChart();
      if (
        (innerWidth > 815 && root.classList.contains('showInspect')) ||
        (innerWidth > 1000 && root.classList.contains('showNav'))
      )
        dismissPanels();
    });
  }
  async function boot() {
    document
      .querySelectorAll('[data-icon]')
      .forEach((el) => el.insertAdjacentHTML('afterbegin', icon(el.dataset.icon)));
    document.querySelector('.mark').innerHTML = mark();
    bind();
    setTheme(get('lexi.dark', false));
    recalc();
    navigate('play');
    try {
      if (!window.tf) throw Error('TensorFlow unavailable.');
      let backend = get('lexi.backend', 'cpu');
      try {
        if (!(await tf.setBackend(backend))) throw Error();
      } catch {
        await tf.setBackend('cpu');
      }
      await tf.ready();
      ready = true;
      log('TensorFlow.js ' + tf.version.tfjs + ' · ' + tf.getBackend());
      // A custom corpus should never silently get replies from an unrelated starter model.
      if (JSON.stringify(dataset) === JSON.stringify(starterPairs)) {
        await modelOp('starter', null, true);
      }
    } catch (e) {
      log('Startup · ' + e.message);
      toast('Neural startup failed. Retrieval is available.');
    }
    if (!current()) {
      cfg.chatMode = 'hybrid';
      cfg.retrievalOn = true;
    }
    runtime();
    refresh();
    log(dataset.length + ' examples ready · ' + Object.keys(corpus.vocab).length + ' retrieval features.');
  }
  boot().catch(error);
})();
