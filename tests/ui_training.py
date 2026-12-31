"""Offline end-to-end test. Run python tests/ui_training.py after python build.py.
Requires Python Playwright and Chromium. Set CHROMIUM_PATH for a system browser.
"""
import json
import math
import os
import re
from pathlib import Path

from playwright.sync_api import expect, sync_playwright

APP = Path(__file__).resolve().parents[1] / 'dist' / 'LexiStudio.html'
PAIRS = [{'input': f'{colour} {thing}', 'output': answer}
         for colour, answer in [('red', 'Warm'), ('blue', 'Cool')]
         for thing in ['star', 'tile', 'sea', 'paint']]


def check_training(page):
    js_errors = []
    requests = []
    page.on('pageerror', lambda err: js_errors.append(str(err)))
    page.on('request', lambda request: requests.append(request.url))
    page.set_default_timeout(12000)
    page.goto(APP.as_uri())
    element = page.locator

    def action(key):
        return element(f'button[data-action="{key}"]')

    def visit(key):
        element(f'#nav button[data-value="{key}"]').click()

    def configure(**values):
        action('params').click()
        for key, val in values.items():
            element('#p_' + key).fill(str(val))
        action('commitParams').click()
        expect(element('#dialog')).not_to_be_visible()

    def download(key):
        with page.expect_download() as downloaded:
            action(key).click()
        item = downloaded.value
        result = json.loads(item.path().read_text('utf-8'))
        item.delete()
        return result

    def fit(button, model, epochs):
        element(button).click()
        expect(element('#runState .chip')).to_have_text('Completed', timeout=60000)
        expect(element('#statusDistill')).to_contain_text(f'Lexi {model} active')
        expect(element('#statusDistill')).to_contain_text('6 training and 2 validation rows')
        expect(element('#runState')).to_contain_text(f'{epochs} / {epochs}')
        expect(element('#btnStop')).to_be_disabled()

    def evaluate(suite, name):
        visit('eval')
        element('#suite').select_option(suite)
        element('#btnEval').click()
        expect(element('#evalTable')).to_be_visible()
        report = download('exportEval')
        assert report['suite'] == suite and report['model'] == name
        return report

    expect(element('#pillModel')).to_have_text('Lexi Small')
    expect(element('#pillBackend')).to_contain_text('CPU')
    action('trainNav').click()
    expect(element('#btnDistill')).to_be_disabled()
    expect(element('#statusTrain')).to_contain_text('No eligible validation')
    visit('data')
    action('import').click()
    element('#fileDATA').set_input_files({
        'name': 'toy.json', 'mimeType': 'application/json', 'buffer': json.dumps(PAIRS).encode()})
    element('#merge').select_option('replace')
    element('#btnImportData').click()
    expect(element('#pillData')).to_have_text('8')
    visit('train')
    action('params').click()
    element('#p_epochsLarge').fill('0')
    action('commitParams').click()
    expect(element('#dialog')).to_be_visible()
    action('trainDefaults').click()
    expect(element('#p_epochsLarge')).to_have_value('55')
    action('commitParams').click()
    configure(epochsLarge=4, epochsSmall=5, validationSplit=0.25,
              batchSize=4, seed=1729, softWeight=0.55)
    expect(element('#statusTrain')).to_contain_text('2 validation examples')
    print('PASS  Offline starter, dataset replacement, validation and training settings', flush=True)

    fit('#btnTrain', 'Large', 4)
    teacher = evaluate('held', 'Lexi Large')
    assert list(teacher['summary']) == ['Neural']
    assert teacher['overlap'] == {'train': 0, 'live': 2}
    assert len(teacher['rows']) == 2
    visit('train')
    fit('#btnDistill', 'Small', 5)
    student = evaluate('held', 'Lexi Small')
    assert list(student['summary']) == ['Neural']
    assert student['overlap'] == {'train': 0, 'live': 2}
    assert [r['input'] for r in student['rows']] == [r['input'] for r in teacher['rows']]
    full = evaluate('all', 'Lexi Small')
    assert set(full['summary']) == {'Neural', 'Retrieval', 'Hybrid'}
    assert full['summary']['Retrieval']['correct'] == full['summary']['Hybrid']['correct'] == 8
    assert full['overlap'] == {'train': 6, 'live': 8}
    visit('train')
    history = download('exportRuns')
    assert len(history) == 2
    for run, epochs, report in zip(history, (4, 5), (teacher, student)):
        assert run['status'] == 'Completed' and len(run['points']) == epochs
        assert run['settings']['seed'] == 1729 and run['settings']['softWeight'] == 0.55
        assert 1 <= run['best'] <= epochs
        best = run['points'][run['best'] - 1]
        assert best['valAccuracy'] == report['summary']['Neural']['accuracy']
        for t in run['points']:
            assert t['trainCount'] == 6 and t['valCount'] == 2
            assert math.isfinite(t['loss']) and math.isfinite(t['valLoss'])
    print('PASS  Teacher, student, shared validation-only scoring, three-path scoring and JSON exports', flush=True)

    configure(epochsLarge=500, epochsSmall=500, patience=500)
    for button in ('#btnTrain', '#btnDistill'):
        element(button).click()
        expect(element('#btnTrain')).to_be_disabled()
        expect(element('#btnDistill')).to_be_disabled()
        expect(action('params')).to_be_disabled()
        element('#btnStop').click()
        expect(element('#runState .chip')).to_have_text('Stopped')
        expect(element('#statusDistill')).to_contain_text('Previous models are unchanged')
        expect(element('#btnDistill')).to_be_enabled()
    history = download('exportRuns')
    assert [r['status'] for r in history] == ['Completed', 'Completed', 'Stopped', 'Stopped']
    visit('models')
    element('button[data-action="select"][data-value="large"]').click()
    expect(element('#whichModel')).to_have_value('large')
    for key, label, previous in [('large', 'Lexi Large', teacher), ('small', 'Lexi Small', student)]:
        visit('play')
        element('#whichModel').select_option(key)
        expect(element('#pillModel')).to_have_text(label)
        new = evaluate('held', label)
        assert new['modelCreatedAt'] == previous['modelCreatedAt']
        assert new['rows'] == previous['rows']
    print('PASS  Both stop paths preserve exact predictions, timestamps and model switching', flush=True)

    visit('data')
    action('add').click()
    element('#newInput').fill('ultraviolet galaxy')
    element('#newOutput').fill('Novel reply')
    element('#btnAddExample').click()
    visit('train')
    expect(element('#btnDistill')).to_be_disabled()
    expect(element('#page')).to_contain_text('Retrain the teacher')
    visit('play')
    expect(element('#statusReply')).to_contain_text('Dataset changed')
    element('#userInput').fill('ultraviolet galaxy')
    element('#btnSend').click()
    expect(element('#chatbox .message').last).to_have_text('Novel reply')
    expect(element('#metricPath')).to_have_text('Exact match')
    snapshot = evaluate('snapshot', 'Lexi Small')
    assert len(snapshot['rows']) == 8
    assert [row['Neural'] for row in snapshot['rows']] == [row['Neural'] for row in full['rows']]
    visit('data')
    action('undo').click()
    visit('train')
    expect(element('#btnDistill')).to_be_enabled()
    print('PASS  Live teaching, frozen neural snapshot, distillation guard and undo', flush=True)

    configure(epochsLarge=8)
    element('#btnTrain').click()
    visit('eval')
    expect(element('#btnEval')).to_be_enabled(timeout=60000)
    expect(element('#page .chip.on').first).to_have_text('Lexi Large')
    assert not js_errors, js_errors
    assert not [x for x in requests if re.match(r'https?://', x)], requests
    print('PASS  Evaluation refresh after background training, no page errors or HTTP requests', flush=True)


if __name__ == '__main__':
    with sync_playwright() as playwright:
        chromium = playwright.chromium.launch(executable_path=os.getenv('CHROMIUM_PATH'))
        try:
            check_training(chromium.new_page(viewport={'width': 1440, 'height': 960}, offline=True))
        finally:
            chromium.close()
