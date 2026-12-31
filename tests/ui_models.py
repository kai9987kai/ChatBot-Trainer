"""Offline, end-to-end model workflows through the standalone HTML's actual UI.
Run python tests/ui_models.py after build.py. Set CHROMIUM_PATH if necessary.
"""
from base64 import b64decode
from json import loads, dumps
from os import environ
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from playwright.sync_api import sync_playwright, expect

APP = Path(__file__).resolve().parents[1] / 'dist' / 'LexiStudio.html'
slot = 'Frozen features α <test>'
question = 'Local checkpoint question'
answer = 'The new example survives a checkpoint.'
checks = []


def passed(label):
    checks.append(label)
    print('PASS', label, flush=True)


with sync_playwright() as p, TemporaryDirectory() as tmp:
    browser = p.chromium.launch(executable_path=environ.get('CHROMIUM_PATH'))
    ctx = browser.new_context(offline=True, accept_downloads=True, viewport={'width': 1440, 'height': 960})
    page = ctx.new_page()
    page.set_default_timeout(10000)
    downloads, errors, network = [], [], []
    page.on('pageerror', lambda error: errors.append(str(error)))
    page.on('request', lambda req: network.append(req.url) if req.url.startswith(('http:', 'https:')) else None)
    page.on('download', lambda d: downloads.append(d))
    page.on('dialog', lambda d: d.accept() if d.type == 'confirm' else d.dismiss())
    loc = page.locator

    def click(action):
        loc(f'[data-action="{action}"]:visible').click()

    def nav(view):
        loc(f'#nav [data-value="{view}"]').click()

    def active():
        expect(loc('#page .card.active h2')).to_have_text('Lexi Small')
        expect(loc('#page .card.active .chip')).to_have_text('Active')
        expect(loc('#page .card.active')).to_contain_text('Output classes')
        expect(loc('#page .card.active [data-action="save"]')).to_be_enabled()

    def reset():
        click('reset')
        expect(loc('#page .card.active')).to_have_count(0)
        expect(loc('#btnResetModel')).to_be_disabled()

    def export(action, count):
        start = len(downloads)
        click('save')
        click(action)
        expect(loc('#dialog')).not_to_be_visible()
        deadline = monotonic() + 10
        while len(downloads) < start+count and monotonic() < deadline:
            page.wait_for_timeout(50)
        batch = downloads[start:]
        assert len(batch) == count, (action,[d.suggested_filename for d in batch])
        files = {}
        for d in batch:
            dest = Path(tmp) / d.suggested_filename
            d.save_as(dest)
            assert dest.stat().st_size
            files[dest.name] = dest
        return files

    def send(prompt, reply):
        loc('#userInput').fill(prompt)
        loc('#btnSend').click()
        expect(loc('.answer .message').last).to_have_text(reply)

    page.goto(APP.as_uri())
    expect(loc('#pillModel')).to_have_text('Lexi Small')
    expect(loc('#pillData')).to_have_text('43')
    nav('models')
    active()
    passed('Bundled small model active at offline startup')

    bundle_file, = export('bundle',1).values()
    bundle = loads(bundle_file.read_text(encoding='utf-8'))
    assert bundle['meta']['kind'] == 'small'
    assert len(bundle['meta']['dataset']) == len(bundle['meta']['trainingData']) == 43
    passed('Single JSON download includes model, training snapshot and live data')

    trio = export('trio',3)
    graph = trio['chatbot_small_v2.json']
    binary = trio['chatbot_small_v2.weights.bin']
    meta = trio['chatbot_meta_v2.json']
    assert loads(graph.read_text(encoding='utf-8'))['weightsManifest'][0]['paths'] == [binary.name]
    assert binary.read_bytes() == b64decode(bundle['weightsBase64'])
    assert loads(meta.read_text(encoding='utf-8')) == bundle['meta']
    passed('Three separate downloads match the bundle byte for byte for weights and agree on metadata')

    reset()
    nav('play')
    expect(loc('#pillModel')).to_have_text('Retrieval only')
    expect(loc('[data-action="mode"][data-value="model"]')).to_be_disabled()
    send('hello', 'Hi there! How can I help you today?')
    expect(loc('.answer .dim').last).to_have_text('Retrieval only')
    passed('Reset clears model availability and leaves retrieval usable')

    nav('models')
    click('loadFile')
    loc('#fileBundle').set_input_files(bundle_file)
    click('loadBundle')
    active()
    click('select')
    loc('[data-action="mode"][data-value="model"]').click()
    send('hello', 'Hi there! How can I help you today?')
    expect(loc('#metricPath')).to_have_text('Neural')
    score = loc('#metricConf').inner_text()
    passed('Loading the bundle restores neural-only predictions')

    loc('[data-action="mode"][data-value="hybrid"]').click()
    click('teach')
    loc('#newInput').fill(question)
    loc('#newOutput').fill(answer)
    click('commitEdit')
    expect(loc('#pillData')).to_have_text('44')
    nav('models')
    active()
    expect(loc('#page .card.active')).to_contain_text('live dataset differs')
    click('save')
    loc('#slotName').fill(slot)
    click('saveSlot')
    expect(loc('#slots')).to_contain_text(slot)
    passed('Named IndexedDB save accepts Unicode and literal angle brackets')

    corrupt = loads(bundle_file.read_text(encoding='utf-8'))
    corrupt['meta']['outputList'].reverse()
    click('loadFile')
    loc('#fileBundle').set_input_files(dict(name='bad.json', mimeType='application/json', buffer=dumps(corrupt).encode()))
    click('loadBundle')
    expect(loc('#dialogError')).to_contain_text('checksum mismatch')
    loc('#dialog [data-action="close"]').click()
    active()
    expect(loc('#pillData')).to_have_text('44')
    click('select')
    send(question, answer)
    loc('[data-action="mode"][data-value="model"]').click()
    send('hello', 'Hi there! How can I help you today?')
    expect(loc('#metricPath')).to_have_text('Neural')
    expect(loc('#metricConf')).to_have_text(score)
    passed('A corrupt import preserves the active model, score and newly taught reply')

    nav('models')
    reset()
    click('loadFile')
    loc('#dialog summary').click()
    for field, file in zip(('fileJSON','fileBIN','fileMETA'),(graph,binary,meta)):
        loc('#'+field).set_input_files(file)
    click('loadTrio')
    active()
    expect(loc('#pillData')).to_have_text('43')
    expect(loc('#page .card.active')).to_contain_text('In sync')
    passed('Three-file import loads the saved model and replaces the live dataset as stated')

    page.reload()
    expect(loc('#pillModel')).to_have_text('Lexi Small')
    nav('models')
    expect(loc('#slots')).to_contain_text(slot)
    reset()
    click('loadSlot')
    active()
    expect(loc('#pillData')).to_have_text('44')
    expect(loc('#page .card.active')).to_contain_text('live dataset differs')
    click('select')
    send(question, answer)
    passed('Named checkpoint survives a reload and restores its distinct live and training data')

    nav('models')
    reset()
    click('starter')
    active()
    expect(loc('#pillData')).to_have_text('44')
    click('select')
    send(question,answer)
    passed('Restoring the bundled student keeps the live dataset')

    nav('models')
    click('removeSlot')
    expect(loc('#slots')).to_contain_text('No saved checkpoints')
    active()
    passed('Deleting a saved checkpoint preserves in-memory weights')
    assert not errors, errors
    assert not network, network
    passed('No browser exceptions or HTTP(S) requests')
    browser.close()

print(f'Passed {len(checks)} offline model UI scenarios')
