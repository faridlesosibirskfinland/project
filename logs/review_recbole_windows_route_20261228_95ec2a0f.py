#!/usr/bin/env python3
"""Check official wheels and the selected RecBole route, without installation."""
import argparse
import concurrent.futures
import datetime
import email.parser
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import stat
import urllib.request
import uuid
import zipfile

from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.specifiers import SpecifierSet
from packaging.tags import compatible_tags, cpython_tags
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version


SELECTED = {
    'recbole': '1.2.1', 'pandas': '2.2.3', 'scikit-learn': '1.8.0',
    'pyyaml': '6.0.3', 'tqdm': '4.67.1', 'colorlog': '4.7.2',
    'colorama': '0.4.4', 'tensorboard': '2.20.0', 'texttable': '1.7.0',
    'absl-py': '2.3.1', 'grpcio': '1.76.0', 'markdown': '3.9',
    'protobuf': '6.33.0', 'tensorboard-data-server': '0.7.2',
    'werkzeug': '3.1.3', 'packaging': '26.4', 'pillow': '13.0.0',
    'joblib': '1.5.3', 'threadpoolctl': '3.6.0',
    'python-dateutil': '4.0.0', 'pytz': '2026.6', 'tzdata': '2026.6',
}
REQUIRED_RECBOLE = {
    'torch', 'numpy', 'scipy', 'pandas', 'tqdm', 'colorlog', 'colorama',
    'scikit-learn', 'pyyaml', 'tensorboard', 'texttable',
}
EXCLUDED_RECBOLE = {
    'ray': 'quick_start and distributed launch are not used; declared version range has no target wheel',
    'thop': 'get_flops is not called by the four-route adapter',
    'tabulate': 'tabular/LaTeX output is not called by the four-route adapter',
    'plotly': 'visualization entry points are not called by the four-route adapter',
    'psutil': 'get_environment is not called by the four-route adapter',
}
SOURCES = [
    'recbole/config/configurator.py', 'recbole/utils/__init__.py',
    'recbole/utils/utils.py', 'recbole/utils/logger.py',
    'recbole/utils/wandblogger.py', 'recbole/data/__init__.py',
    'recbole/data/utils.py', 'recbole/data/dataset/dataset.py',
    'recbole/evaluator/metrics.py', 'recbole/trainer/__init__.py',
    'recbole/trainer/hyper_tuning.py', 'recbole/trainer/trainer.py',
    'recbole/quick_start/quick_start.py',
    'recbole/model/general_recommender/neumf.py',
    'recbole/model/general_recommender/recvae.py',
    'recbole/model/general_recommender/diffrec.py',
    'recbole/model/general_recommender/ngcf.py',
]
TARGET_TAGS = set(cpython_tags((3, 13), abis=['cp313'], platforms=['win_amd64']))
TARGET_TAGS.update(compatible_tags((3, 13), interpreter='cp313', platforms=['win_amd64']))
TARGET_ENV = default_environment() | {
    'implementation_name': 'cpython', 'implementation_version': '3.13.17',
    'os_name': 'nt', 'platform_machine': 'AMD64', 'platform_python_implementation': 'CPython',
    'platform_release': '11', 'platform_system': 'Windows', 'platform_version': '',
    'python_full_version': '3.13.17', 'python_version': '3.13', 'sys_platform': 'win32',
    'extra': '',
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def need(condition, reason):
    if not condition:
        raise RuntimeError(reason)


def installed_name(info):
    p = PurePosixPath(info.filename)
    info.filename.encode('utf-8', 'strict')
    need(p.parts and not p.is_absolute() and '..' not in p.parts
         and '\\' not in info.filename and ':' not in info.filename,
         'UNSAFE_MEMBER:' + info.filename)
    need(stat.S_IFMT(info.external_attr >> 16) != stat.S_IFLNK, 'SYMLINK_MEMBER')
    if p.parts[0].endswith('.data'):
        if len(p.parts) < 3 or p.parts[1] not in ('purelib', 'platlib'):
            return None
        p = PurePosixPath(*p.parts[2:])
    if info.is_dir():
        return None
    for part in p.parts:
        need(part == part.rstrip(' .'), 'WINDOWS_TRAILING_PATH')
        need(part.split('.')[0].upper() not in {'CON', 'PRN', 'AUX', 'NUL',
             *('COM' + str(i) for i in range(1, 10)),
             *('LPT' + str(i) for i in range(1, 10))}, 'WINDOWS_RESERVED_PATH')
    return str(p)


class RemoteWheel(io.RawIOBase):
    """Only central-directory/metadata ranges; never download an old 241 MB wheel again."""
    def __init__(self, item):
        self.item = item
        self.pos = 0
        self.transferred = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else (self.pos if whence == 1 else self.item['size']) + offset
        need(self.pos >= 0, 'NEGATIVE_SEEK')
        return self.pos

    def read(self, size=-1):
        if size < 0:
            size = self.item['size'] - self.pos
        size = min(size, self.item['size'] - self.pos)
        if not size:
            return b''
        need(0 < size <= 8 * 1024 * 1024, 'REMOTE_RANGE_BOUND')
        start, end = self.pos, self.pos + size - 1
        request = urllib.request.Request(self.item['url'], headers={
            'Range': f'bytes={start}-{end}', 'User-Agent': 'MAG-read-only-wheel-audit/1'})
        with urllib.request.urlopen(request, timeout=40) as response:
            need(response.status == 206, 'REMOTE_RANGE_UNSUPPORTED')
            need(response.url.split('/')[2] == 'files.pythonhosted.org', 'REMOTE_RANGE_HOST')
            need(response.headers.get('Content-Range') == f'bytes {start}-{end}/{self.item["size"]}', 'REMOTE_RANGE_SIZE')
            data = response.read(size + 1)
        need(len(data) == size, 'REMOTE_RANGE_TRUNCATED')
        self.pos += size
        self.transferred += size
        return data


def parse_metadata(data):
    m = email.parser.BytesParser().parsebytes(data)
    return {'name': canonicalize_name(m['Name']), 'version': str(Version(m['Version'])),
            'requires_python': m.get('Requires-Python'),
            'requires_dist': m.get_all('Requires-Dist', []), 'metadata_sha256': sha(data)}


def base_inventory(work, item):
    cached = work / (item['name'] + '.layout.json')
    if cached.is_file():
        value = json.loads(cached.read_text())
        need(value['wheel'] == item, 'BASE_LAYOUT_CACHE_BINDING')
        return value
    remote = RemoteWheel(item)
    with zipfile.ZipFile(remote) as z:
        entries = []
        for info in z.infolist():
            name = installed_name(info)
            if name is not None:
                entries.append(name)
        meta = [x.filename for x in z.infolist() if x.filename.endswith('.dist-info/METADATA')
                and len(PurePosixPath(x.filename).parts) == 2]
        need(len(meta) == 1, 'BASE_METADATA_COUNT')
        metadata = parse_metadata(z.read(meta[0]))
    result = {'wheel': item, 'metadata': metadata, 'paths': entries,
            'central_directory_paths_sha256': sha(json.dumps(sorted(entries), separators=(',', ':')).encode()),
            'range_bytes_read': remote.transferred,
            'full_old_wheel_digest_repeated': False}
    with cached.open('x', encoding='utf-8') as f:
        json.dump(result, f)
        f.write('\n')
    return result


def download_selected(work, record):
    options = record['compatible_windows_wheels']
    need(options, 'MISSING_WHEEL:' + record['name'])
    # Prefer the official native ABI3 protobuf wheel to its separate pure-Python implementation.
    item = sorted(options, key=lambda x: ('none-any' in x['filename'], x['filename']))[0]
    name = item['filename']
    need(item['url'].startswith('https://files.pythonhosted.org/')
         and item['url'].endswith('/' + name), 'UNTRUSTED_ORIGIN')
    target = work / name
    digest = hashlib.sha256()
    count = 0
    if target.is_file():
        with target.open('rb') as f:
            while chunk := f.read(1024 * 1024):
                count += len(chunk)
                digest.update(chunk)
    else:
        with urllib.request.urlopen(item['url'], timeout=40) as response, target.open('xb') as f:
            need(response.status == 200 and response.url.split('/')[2] == 'files.pythonhosted.org', 'WHEEL_HTTP')
            while chunk := response.read(1024 * 1024):
                count += len(chunk)
                need(count <= item['size'], 'WHEEL_OVERSIZE')
                digest.update(chunk)
                f.write(chunk)
    need(count == item['size'] and digest.hexdigest() == item['sha256'], 'WHEEL_HASH:' + name)
    parsed = parse_wheel_filename(name)
    need(parsed[3] & TARGET_TAGS, 'WRONG_TARGET_TAG')
    with zipfile.ZipFile(target) as z:
        need(z.testzip() is None, 'WHEEL_CRC')
        need(len(z.namelist()) == len(set(z.namelist())), 'DUPLICATE_MEMBER')
        paths = []
        skipped = []
        for info in z.infolist():
            installed = installed_name(info)
            if installed is not None:
                paths.append(installed)
            elif not info.is_dir():
                skipped.append(info.filename)
        metadata_paths = [n for n in z.namelist() if n.endswith('.dist-info/METADATA')
                          and len(PurePosixPath(n).parts) == 2]
        need(len(metadata_paths) == 1, 'WHEEL_METADATA_COUNT')
        metadata = parse_metadata(z.read(metadata_paths[0]))
        need(metadata['name'] == canonicalize_name(record['name'])
             and metadata['version'] == record['version'], 'METADATA_IDENTITY')
        if metadata['requires_python']:
            need(Version('3.13.17') in SpecifierSet(metadata['requires_python']), 'PYTHON_RANGE')
        sources = {n: sha(z.read(n)) for n in SOURCES if n in z.namelist()}
        unpacked = sum(i.file_size for i in z.infolist())
    print('WHEEL_VERIFIED', name, count, 'FILES', len(paths), flush=True)
    return {'wheel': {'name': name, 'url': item['url'], 'size': item['size'], 'sha256': item['sha256']},
            'metadata': metadata, 'paths': paths, 'skipped_nonlibrary_data_members': skipped,
            'uncompressed_bytes': unpacked, 'source_files': sources,
            'official_metadata_url': record['url'], 'official_metadata_sha256': record['metadata_sha256']}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metadata', required=True)
    parser.add_argument('--work', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    work = Path(args.work).resolve()
    work.mkdir(parents=True, exist_ok=True)
    start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    source = json.loads(Path(args.metadata).read_text())
    records = {canonicalize_name(x['name']): x for x in source['records']
               if SELECTED.get(canonicalize_name(x['name'])) == x['version']}
    need(set(records) == set(SELECTED), 'MISSING_SELECTED_METADATA')
    base_file = root / 'MAG_REAL/scripts/wheels.json'
    base_bytes = base_file.read_bytes()
    base_items = json.loads(base_bytes)
    new, base = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:
        tasks = [pool.submit(download_selected, work, record) for record in records.values()]
        for task in concurrent.futures.as_completed(tasks):
            new.append(task.result())
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(base_inventory, work, item) for item in base_items]
        for task in concurrent.futures.as_completed(tasks):
            result = task.result()
            base.append(result)
            print('BASE_LAYOUT_READ', result['wheel']['name'], 'FILES', len(result['paths']),
                  'RANGE_BYTES', result['range_bytes_read'], flush=True)
    new.sort(key=lambda x: x['metadata']['name'])
    base.sort(key=lambda x: x['metadata']['name'])
    all_wheels = base + new
    versions = {x['metadata']['name']: Version(x['metadata']['version']) for x in all_wheels}
    need(len(versions) == len(all_wheels), 'DUPLICATE_DISTRIBUTION')
    installed = {}
    for item in all_wheels:
        for path in item['paths']:
            key = path.casefold()
            need(key not in installed, 'INSTALL_PATH_COLLISION:' + path)
            installed[key] = item['wheel']['name']
    requirements = []
    omitted = []
    for item in all_wheels:
        name = item['metadata']['name']
        for text in item['metadata']['requires_dist']:
            req = Requirement(text)
            if req.marker and not req.marker.evaluate(TARGET_ENV):
                continue
            dependency = canonicalize_name(req.name)
            if name == 'recbole' and dependency not in REQUIRED_RECBOLE:
                need(dependency in EXCLUDED_RECBOLE, 'UNREVIEWED_RECBOLE_REQUIREMENT:' + dependency)
                omitted.append({'requirement': str(req), 'reason': EXCLUDED_RECBOLE[dependency]})
                continue
            need(dependency in versions, 'MISSING_DEPENDENCY:' + name + '->' + str(req))
            need(versions[dependency] in req.specifier, 'UNSATISFIED_DEPENDENCY:' + name + '->' + str(req))
            requirements.append({'parent': name, 'requirement': str(req), 'version': str(versions[dependency])})
    need(base_file.read_bytes() == base_bytes, 'BASE_MANIFEST_CHANGED_DURING_AUDIT')
    label = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid.uuid4().hex[:8]
    output = root / 'logs' / ('recbole_windows_route_' + label)
    addition_path = output.with_name(output.name + '_wheels_added.json')
    with addition_path.open('x', encoding='utf-8') as f:
        json.dump([x['wheel'] for x in new], f, indent=2)
        f.write('\n')
    compact = []
    for item in new:
        compact.append({k: v for k, v in item.items() if k != 'paths'}
                       | {'installed_file_count': len(item['paths'])})
    result = {
        'schema': 1, 'status': 'PASS_SELECTED_ROUTE_ARTIFACT_AND_METADATA_CHECKS',
        'purpose': 'Read-only Windows CPython 3.13 candidate wheel composition for four registered R01 RecBole routes',
        'started_utc': start, 'finished_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        'models': ['NeuMF', 'RecVAE', 'DiffRec', 'NGCF'],
        'target': TARGET_ENV, 'unchanged_core_versions': {'python': '3.13.17', 'torch': '2.8.0+cpu', 'numpy': '2.2.6', 'scipy': '1.15.3'},
        'existing_wheels': len(base), 'added_wheels': len(new), 'combined_wheels': len(all_wheels),
        'added_download_bytes': sum(x['wheel']['size'] for x in new),
        'added_uncompressed_bytes': sum(x['uncompressed_bytes'] for x in new),
        'combined_casefold_install_paths': len(installed), 'path_collisions': [],
        'decoded_member_names_are_utf8_encodable': True,
        'source_bindings': {'wheels_json_sha256': sha(base_bytes),
                            'boot_py_sha256': sha((root / 'MAG_REAL/scripts/boot.py').read_bytes()),
                            'metadata_receipt_sha256': sha(Path(args.metadata).read_bytes()),
                            'audit_script_sha256': sha(Path(__file__).read_bytes())},
        'new_wheels': compact,
        'existing_layout_evidence': [{k: v for k, v in x.items() if k not in ('paths', 'metadata')} for x in base],
        'active_target_requirements_satisfied': requirements,
        'explicitly_omitted_recbole_requirements': omitted,
        'disabled_or_unsupported_entrypoints': ['recbole.quick_start', 'recbole.trainer.HyperTuning.run',
            'Ray/distributed runners', 'get_flops', 'get_environment', 'Plotly/LaTeX reporting', 'WandB logging'],
        'full_recbole_declared_installation': 'BLOCKED_NOT_PROVIDED',
        'ray_blocker': {'requires': source['ray_declared_constraint'], 'source': source['ray_source'],
                        'examined_releases': source['ray_allowed_releases'],
                        'compatible_cp313_win_amd64_wheels': 0},
        'runtime_builder': {'entrypoint': 'MAG_REAL/scripts/boot.py:unpack',
            'dependency_resolution': 'NONE_EXPLICIT_WHEEL_LIST_ONLY',
            'signature_includes': ['wheels.json bytes SHA256', 'pinned runtime file map'],
            'environment_change_when_adopted': 'NEW env313_<signature>; existing environment not modified',
            'pip_or_sdist_execution': False,
            'base_wheel_layout_read_via': 'Official immutable URL HTTP ranges; old full SHA verification not repeated'},
        'new_wheel_list': str(addition_path.relative_to(root)),
        'limits': {'native_windows_execution': 'NOT_PERFORMED',
            'python_imports_or_training': 'NOT_PERFORMED_BY_THIS_AUDIT',
            'existing_production_files_modified': False, 'main_wheels_json_modified': False,
            'new_runtime_installed': False, 'scientific_admission': 'UNCHANGED',
            'owner_acceptance': 'NOT_RECORDED_BY_THIS_AUDIT'},
    }
    json_path = output.with_suffix('.json')
    with json_path.open('x', encoding='utf-8') as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print('NEW_WHEELS', addition_path.relative_to(root), 'SHA256', sha(addition_path.read_bytes()), flush=True)
    print('RECEIPT', json_path.relative_to(root), 'SHA256', sha(json_path.read_bytes()), flush=True)
    print('SUMMARY', json.dumps({k: result[k] for k in ('status', 'existing_wheels', 'added_wheels',
          'added_download_bytes', 'added_uncompressed_bytes', 'combined_casefold_install_paths')}, ensure_ascii=False), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
