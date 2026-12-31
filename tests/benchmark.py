"""Run the separate paraphrase set on the unmodified, offline HTML."""
import os,json
from pathlib import Path
from playwright.sync_api import sync_playwright,expect
ROOT=Path(__file__).resolve().parents[1]
with sync_playwright() as p:
    browser=p.chromium.launch(executable_path=os.environ.get('CHROMIUM_PATH'))
    page=browser.new_page(offline=True,viewport={'width':1300,'height':870})
    page.goto((ROOT/'dist/LexiStudio.html').as_uri())
    el=page.locator
    expect(el('#pillModel')).to_have_text('Lexi Small')
    el('nav [data-value=eval]').click()
    el('[data-action=customEval]').click()
    el('#testFile').set_input_files(ROOT/'tests/fixtures/paraphrases.json')
    el('[data-action=readTests]').click()
    el('#btnEval').click()
    expect(el('#evalTable')).to_be_visible(timeout=30000)
    with page.expect_download() as download:
        el('[data-action=exportEval]').click()
    report=json.loads(download.value.path().read_text('utf-8'))
    assert len(report['rows'])==43 and report['overlap']=={'train':0,'live':0}
    el('#suite').select_option('challenge')
    el('#btnEval').click()
    expect(el('#evalTable')).to_be_visible(timeout=30000)
    with page.expect_download() as download:
        el('[data-action=exportEval]').click()
    builtin=json.loads(download.value.path().read_text('utf-8'))
    assert builtin['rows']==report['rows'] and builtin['thresholdSweep']==report['thresholdSweep']
    print('Built-in challenge and custom import agree on all 43 examples.')
    print(report['summary'])
    if os.environ.get('QA_REPORT'):
        Path(os.environ['QA_REPORT']).write_text(json.dumps(report,indent=2,ensure_ascii=False))
    browser.close()
