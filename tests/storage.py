"""Run with python tests/storage.py (Playwright + installed Chromium or set CHROMIUM_PATH)."""
from pathlib import Path
from os import environ
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
with sync_playwright() as playwright:
    browser = playwright.chromium.launch(executable_path=environ.get("CHROMIUM_PATH"))
    page = browser.new_page()
    page.route("http://localhost/**", lambda route: route.fulfill(content_type="text/html",body="<!doctype html><title>Local storage integration</title>"))
    page.goto("http://localhost/")
    for script in ["vendor/tf.min.js","src/neural.js","src/storage.js"]:
        page.add_script_tag(path=ROOT/script)
    print(page.evaluate("""async () => {
      await tf.setBackend('cpu');
      const result = [];
      function check(p, name) { if (!p) throw Error(name); result.push(name); }
      async function fails(op, name, match) {
        try { await op(); } catch (e) { check(match.test(e.message), name + ' (' + e.message + ')'); return; }
        throw Error('Unexpected success: ' + name);
      }
      const start = tf.memory().numTensors;
      const X = [[1,0],[0,1],[0.8,0],[0,0.75]], Y = [0,1,0,1];
      const cfg = {seed:42, epochsSmall:2, epochsLarge:2, batchSize:4, validationSplit:.25, dropout:.3, l2:.001, lr:.005, softWeight:.5};
      const data = ['a','b','a a','b b'].map((input,i)=>({input, output:['α','β'][Y[i]]}));
      const legacy = {version:2,cfg,vocab:{a:0,b:1},idf:{a:1.4,b:1.4},outputList:['α','β'],dataset:data};
      const run = await Neural.fit({X,Y,nOut:2,cfg});
      const student = await Neural.fit({X,Y,nOut:2,cfg,teacher:run.model});
      const file = obj => new File([JSON.stringify(obj)],'checkpoint.json');
      for (const [kind,model] of [['large',run.model],['small',student.model]]) {
        const {trainIndices,valIndices} = run;
        const meta = {...legacy,version:3,kind,tokenizer:'unicode',trainingSplit:{trainIndices,valIndices},trainingData:data,
          dataset:[...data,{input:'c',output:'γ'}]};
        const p = JSON.stringify(Neural.predict(model,X));
        const test = (loaded,name,old=false) => {
          check(p === JSON.stringify(Neural.predict(loaded.model,X)) && loaded.meta.kind === kind &&
            (old ? loaded.meta.tokenizer === 'legacy' : JSON.stringify(loaded.meta) === JSON.stringify(meta)), kind + ' ' + name);
          Neural.dispose(loaded.model);
        };
        await ModelIO.save(' slot α ',model,meta);
        check((await ModelIO.list()).includes('slot α'),'IndexedDB list');
        test(await ModelIO.load('slot α'),'IndexedDB');
        await fails(()=>ModelIO.save('slot α',model,{...meta, vocab:{a:0,b:0}}),'reject invalid indices',/Vocabulary indices/);
        test(await ModelIO.load('slot α'),'retained prior record');
        await ModelIO.remove('slot α');
        check(!(await ModelIO.list()).includes('slot α'),'IndexedDB remove');
        await model.save('indexeddb://advanced_chatbot_small_v2');
        localStorage.setItem('advanced_chatbot_meta_v2',JSON.stringify(legacy));
        check((await ModelIO.list()).includes('legacy'),'legacy slot');
        test(await ModelIO.load('legacy'),'legacy IndexedDB',true);
        await fails(()=>ModelIO.remove('legacy'),'protect legacy',/read-only/);

        const blobs = [];
        const click = HTMLAnchorElement.prototype.click;
        HTMLAnchorElement.prototype.click = function(){blobs.push(fetch(this.href).then(r=>r.blob()));};
        try {
          await ModelIO.download(model,meta,'trio');
          await ModelIO.download(model,meta,'bundle');
        } finally { HTMLAnchorElement.prototype.click = click; }
        const [json,bin,metadata,bundle] = await Promise.all(blobs);
        test(await ModelIO.fromBundle(bundle),'bundle');
        test(await ModelIO.fromFiles(json,bin,metadata),'trio');
        test(await ModelIO.fromFiles(json,bin,file(legacy)),'legacy trio',true);
        const manifest = JSON.parse(await json.text());
        const standard = await tf.loadLayersModel(tf.io.browserFiles([
          new File([json],'graph.json',{type:'application/json'}),
          new File([bin],manifest.weightsManifest[0].paths[0])
        ]));
        check(p === JSON.stringify(Neural.predict(standard,X)), kind + ' standard TFJS import');
        Neural.dispose(standard);
        const packed = JSON.parse(await bundle.text());
        packed.meta.outputList.reverse();
        await fails(()=>ModelIO.fromBundle(file(packed)),'reject mixed metadata',/checksum/);
        await fails(()=>ModelIO.fromFiles(json,bin.slice(4),metadata),'reject truncated weights',/checksum/);
        await fails(()=>ModelIO.fromFiles(json,bin,file({...legacy,outputList:['bad']})),'reject incompatible labels',/labels/);
        const badWeights = new Float32Array(await bin.arrayBuffer());
        badWeights[2] = NaN;
        await fails(()=>ModelIO.fromFiles(json,new Blob([badWeights]),file(legacy)),'reject non-finite weights',/Non-finite/);
        const badModel = JSON.parse(await json.text());
        badModel.modelTopology.config.layers[1].class_name = 'Unsupported';
        await fails(()=>ModelIO.fromFiles(file(badModel),bin,file(legacy)),'reject unsupported architecture',/Unsupported/);
      }
      Neural.dispose(run.model); Neural.dispose(student.model);
      check(start === tf.memory().numTensors,'tensor count returned to baseline');
      return {passed:result.length, checks:result};
    }"""))
    browser.close()
