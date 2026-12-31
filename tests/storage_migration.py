"""Compare v2.5 native predictions against a v3 reload of the same weights.

Run with python tests/storage_migration.py PATH_TO_ORIGINAL_HTML
Requires Playwright and Chromium. Set CHROMIUM_PATH for a custom binary.
"""
from argparse import ArgumentParser
from hashlib import sha256
from os import environ
from pathlib import Path
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
parser = ArgumentParser(description=__doc__)
parser.add_argument('original', type=Path)
args = parser.parse_args()
original = args.original.read_text(encoding='utf-8')
if sha256(original.encode()).hexdigest() != 'c049a85991c5eb1217fc14c5f49cc9354b90bca50377e426a54b1f67f3c16f20':
    parser.error('Supply the original, unmodified v2.5 source. Newlines are normalized.')
# Expose the original closures to the scoped test instead of starting the UI.
body, inline = original.split('<body>')[1].split('<script>')
script = inline.split('</script>')[0].replace('  boot();', '''
  globalThis.original = {
    makeLarge, makeSmall, tfidfVec, saveIndexedDB, prepData,
    init: () => { loadDatasetLocal(); return buildVocab(); },
    set: m => { activeModel = m; }
  };
''')
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path=environ.get('CHROMIUM_PATH'))
    page = browser.new_page()
    page.route('**/*', lambda route: route.fulfill(content_type='text/html',body='<!doctype html><body>'+body+'</body>'))
    page.goto('http://localhost/')
    for name in ['vendor/tf.min.js','src/storage.js','src/corpus.js','src/neural.js']:
        page.add_script_tag(path=ROOT/name)
    page.add_script_tag(content=script)
    results = page.evaluate('''async () => {
      await tf.setBackend('cpu');
      const start = tf.memory().numTensors;
      const {nIn,nOut} = original.init();
      const results = {nIn,nOut};
      const {X,Y} = original.prepData();
      const xs = tf.tensor2d(X), ys = tf.tidy(() => tf.oneHot(tf.tensor1d(Y,'int32'),nOut));
      for (const [kind,maker] of [['small',original.makeSmall],['large',original.makeLarge]]) {
        const m = maker(nIn,nOut);
        // The task is migration parity. A short fit gives non-default weights
        // and BatchNorm statistics, independent of the accuracy achieved.
        await m.fit(xs,ys,{epochs:2,batchSize:24,validationSplit:.15});
        original.set(m);
        await original.saveIndexedDB();
        const {model,meta} = await ModelIO.load('legacy');
        const corpus = Corpus.build(meta.dataset,meta.cfg,meta);
        const probes = [...meta.dataset.map(p=>p.input),'How are you?','unknown <|> test','über','tf-idf'];
        const old = probes.map(p=>original.tfidfVec(p)), current = probes.map(p=>corpus.vector(p));
        const expected = Neural.predict(m,old), observed = Neural.predict(model,current);
        const exact = (a,b) => a.filter((v,j)=>v.length===b[j].length && v.every((z,i)=>z===b[j][i])).length;
        const exactVectors = exact(current,old), exactOutputs = exact(observed,expected);
        results[kind] = {correctKind:meta.kind===kind, probes:probes.length, exactVectors, exactOutputs};
        Neural.dispose(m);
        Neural.dispose(model);
      }
      xs.dispose();
      ys.dispose();
      results.tensorDelta = tf.memory().numTensors - start;
      return results;
    }''')
    browser.close()

print(results)
for kind in ['small','large']:
    result = results[kind]
    assert result['correctKind']
    assert result['probes'] == result['exactVectors'] == result['exactOutputs'] == 47
assert results['tensorDelta'] == 0
