"""Freeze primary SGL sources for a read-only implementation review."""
import datetime
import hashlib
import json
from pathlib import Path
import urllib.request
import uuid

root = Path(__file__).resolve().parents[1]
stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
tag = stamp + '_' + uuid.uuid4().hex[:8]
target = root.parent / ('sgl_primary_' + tag)
target.mkdir()
def get(url):
    req = urllib.request.Request(url, headers={'User-Agent': 'MAG-primary-source-review'})
    with urllib.request.urlopen(req, timeout=40) as response:
        return response.read()
commit = json.loads(get('https://api.github.com/repos/wujcan/SGL-Torch/commits/main'))['sha']
tree = json.loads(get('https://api.github.com/repos/wujcan/SGL-Torch/git/trees/' + commit + '?recursive=1'))
paths = [x['path'] for x in tree['tree'] if x['type'] == 'blob' and
         (x['path'].endswith('.py') and any(v in x['path'] for v in ('SGL', 'sampler', 'loss', 'init', 'torch'))
          or x['path'] in ('README.md', 'conf/SGL.ini'))]
files = []
for path in paths:
    url = 'https://raw.githubusercontent.com/wujcan/SGL-Torch/' + commit + '/' + path
    data = get(url)
    local = target / path
    local.parent.mkdir(parents=True, exist_ok=True)
    local.write_bytes(data)
    files.append({'path': path, 'url': url, 'sha256': hashlib.sha256(data).hexdigest(), 'bytes': len(data)})
    print('SOURCE', path, len(data), files[-1]['sha256'])
report = {'purpose': 'Read-only primary source freeze for approved SGL-ED', 'commit': commit,
          'snapshot': str(target), 'files': files,
          'paper': 'https://arxiv.org/html/2010.10783v4',
          'code_executed': False, 'scientific_numeric_settings_approved': False}
out = root / 'logs' / ('sgl_primary_' + tag + '.json')
out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
print('SOURCE_COMMIT', commit)
print('SNAPSHOT', target)
print('RECEIPT', out.relative_to(root))
