"""Assemble the standalone app without downloads."""
from pathlib import Path
from base64 import b64encode
import json, re
base=Path(__file__).resolve().parent
def read(name):
    return (base/name).read_text(encoding="utf-8")
def encode(name):
    return b64encode((base/name).read_bytes()).decode()
html=read('src/shell.html')
css=read('src/style.css').replace('@INTER@',encode('vendor/inter.woff2'))
tf=read('vendor/tf.min.js').split('//# sourceMappingURL=')[0]
code='\n'.join(read(f'src/{part}.js') for part in ('icons','data','corpus','neural','storage','art','app'))
# Keep evaluation prompts separate from the learning corpus, including in the distribution.
challenge = json.loads(read('tests/fixtures/paraphrases.json'))
code = 'const challengePairs = ' + json.dumps(challenge,ensure_ascii=False).replace('<',r'\u003c') + ';\n' + code
assert not re.search('</script',tf+code,re.I)
licenses='\n\n'.join(read(p) for p in sorted((base/'vendor').glob('LICENSE-*.txt')))
starter=read('vendor/starter.json') if (base/'vendor/starter.json').exists() else 'null'
html=html.replace('@@CSS@@',css).replace('@@LICENSES@@',licenses.replace('<','&lt;')).replace('@@TF@@',tf).replace('@@MODEL@@',starter.replace('<',r'\u003c')).replace('@@CODE@@',code)
target=base/'dist/LexiStudio.html'
target.parent.mkdir(exist_ok=True)
target.write_bytes(html.encode('utf-8'))
# The root page is the default GitHub Pages entry point. Keep the offline build identical.
(base/'index.html').write_bytes(target.read_bytes())
print(f'Built {target.name}, {target.stat().st_size:,} bytes')
