#!/usr/bin/env python3
"""MAG 8H. Три точечные технические пробы на исходном выпуске, без сети и установки."""
import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import time
import traceback
import uuid
import zipfile

RELEASE = '1897eb93b0cd67ec6429d1d5d9287fad771c6c0846a288eeb4462e083a43a992'
SAMPLE = '08b84f12a22438fb534e989a5e4fa245726b2bda001983556bc2aea2f094f724'
CASES = {('R20', 'LambdaMART'), ('X05', 'LightGBM')}


def now():
    return dt.datetime.now().astimezone().isoformat(timespec='seconds')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def write(path, data):
    with path.open('xb') as f:
        f.write(data if isinstance(data, bytes) else data.encode('utf-8'))


def report_clock():
    status = Path('mag8/STATUS.json')
    if not status.is_file() or status.is_symlink():
        return
    try:
        s = json.loads(status.read_text(encoding='utf-8'))
        if s['code_sha256'] != RELEASE:
            return
        print('MAIN_SNAPSHOT', s['updated'], s['stage'], 'ROUNDS_RECORDED', s['rounds'],
              'REAL_METHODS', s['methods_real'], '/122 CELLS', s['io_ok'], '/538')
        if s['stage'] not in ('FINISHED', 'STOPPED', 'TIME_LIMIT', 'ERROR'):
            clock = time.time()
            print('CLOCK', now(), 'SINCE_START', dt.timedelta(seconds=max(0, int(clock - s['started']))),
                  'UNTIL_LIMIT', dt.timedelta(seconds=max(0, int(s['deadline'] - clock))))
    except (ValueError, KeyError, OSError, TypeError, OverflowError) as err:
        print('MAIN_SNAPSHOT_UNAVAILABLE', type(err).__name__)


def stage(home, out):
    src = Path('scripts') / ('mag8_' + RELEASE[:12]) / 'MAG_8H.zip'
    for f in (src, Path.home() / 'Downloads/MAG_8H.zip'):
        if f.is_file() and not f.is_symlink() and f.stat().st_size < 500000:
            package = f.read_bytes()
            if sha(package) == RELEASE:
                break
    else:
        raise RuntimeError('MAG_8H.zip required in project or Downloads. Expected SHA256 ' + RELEASE)
    print('SOURCE_SHA256', RELEASE)
    with zipfile.ZipFile(io.BytesIO(package)) as z:
        (home / 'scripts').mkdir()
        for name in ('contracts', 'extra_ctr', 'probe', 'core', 'neural', 'special'):
            path = 'scripts/' + name + '.py'
            write(home / path, z.read(path))
        # Select only the failed checks in this throwaway copy. The checker code is unchanged.
        scope = json.loads(z.read('scope.json'))
        rows = [r for r in scope['cells'] if (r['task'], r['method']) in CASES]
        if {(r['task'], r['method']) for r in rows} != CASES or 'LightGBM' not in scope['groups']['F32']['methods']:
            raise ValueError('Unexpected release manifest')
        plan = dict(cells=rows, groups={'F32': {'methods': ['LightGBM']}})
        write(home / 'scope.json', json.dumps(plan, ensure_ascii=False))
    for f in (Path('mag8/cache/demoCR.txt'), Path('data/mag_verified_cache/demoCR.txt')):
        if f.is_file() and not f.is_symlink() and f.stat().st_size == 52518:
            data = f.read_bytes()
            if sha(data) == SAMPLE:
                write(out / 'demoCR.txt', data)
                print('DEEPCTR_200_SHA256', SAMPLE)
                return
    print('NO_VERIFIED_EXAMPLE. Will run both unit checks. No download.')


class NumericOnly:
    """Optional integrations are unavailable solely during this worker's LightGBM import."""
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split('.')[0] in ('dask', 'distributed', 'sklearn', 'pandas', 'pyarrow'):
            raise ModuleNotFoundError('Numeric worker excludes ' + fullname, name=fullname)
        return None


def worker(home, out):
    from importlib.metadata import version, PackageNotFoundError
    versions = {'python': sys.version.split()[0]}
    for pkg in ('numpy', 'scipy', 'lightgbm', 'torch', 'pandas', 'dask', 'scikit-learn'):
        try:
            versions[pkg] = version(pkg)
        except PackageNotFoundError:
            versions[pkg] = None
    print('VERSIONS', json.dumps(versions))
    write(out / 'versions.json', json.dumps(versions, indent=2))
    guard = NumericOnly()
    sys.meta_path.insert(0, guard)
    try:
        import lightgbm
    finally:
        sys.meta_path.remove(guard)
    print('LIGHTGBM_NATIVE', lightgbm.__version__, 'INPUT=NumPy CPU=1')
    scripts = home / 'scripts'
    for key, args in [('contracts', []), ('extra_ctr', [out / 'demoCR.txt'])]:
        if args and not args[0].is_file():
            continue
        path = scripts / (key + '.py')
        sys.argv = [str(path), *map(str, args), str(out / (key + '.jsonl'))]
        try:
            runpy.run_path(str(path), run_name='__main__')
        except Exception:
            traceback.print_exc()
            return 1
    return 0


def valid(r, shape, state):
    return (r.get('status') == state and r.get('dimensions') == shape and
            r.get('queries', 0) > 0 and r.get('distinct', 0) > 1 and
            all(re.fullmatch('[0-9a-f]{64}', r.get(k, '')) for k in ('output', 'scores')))


def review(out, code):
    def records(key):
        p = out / (key + '.jsonl')
        if not p.is_file():
            return []
        return [json.loads(line) for line in p.read_text(encoding='utf-8').splitlines()]
    units, examples = records('contracts'), records('extra_ctr')
    results = {}
    for task, method in sorted(CASES):
        rows = [r for r in units if (r.get('task'), r.get('method')) == (task, method)]
        results[task + '_' + method + '_UNIT'] = bool(len(rows) == 1 and
            rows[0].get('input') == 'ARTIFICIAL' and valid(rows[0], [12, 24], 'UNIT_ONLY'))
    results['X05_LightGBM_EXAMPLE'] = bool(len(examples) == 1 and
        examples[0].get('method') == 'LightGBM' and examples[0].get('source') == 'DeepCTR example 200'
        and valid(examples[0], [10, 20], 'EXAMPLE_ONLY'))
    for name, ok in results.items():
        print('CHECK', name, 'PASS' if ok else 'NOT_PASSED')
    rc = 1 if code else 0 if all(results.values()) and len(units) == 2 else 2
    print('PASSED', sum(results.values()), '/3', 'REAL_CELLS_ADDED=0')
    summary = dict(source_sha256=RELEASE, sample_sha256=SAMPLE if (out/'demoCR.txt').is_file() else None,
                   checks=results, exit_code=rc, worker_exit=code, official_profiles_tested=[],
                   mode='TECHNICAL_ONLY', real_cells_added=0, baseline_modified=False)
    write(out / 'retest.json', json.dumps(summary, indent=2))
    return rc


def run(home, out):
    report_clock()
    stage(home, out)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1', MPLCONFIGDIR=str(out.resolve()/'mpl'))
    cmd = [sys.executable, '-I', '-B', '-u', str(home / 'mag8_retest.py'), '--worker', str(out)]
    print('TASK=NUMERIC_WORKER START=' + now(), 'TIMEOUT_S=120')
    try:
        code = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, timeout=120).returncode
    except subprocess.TimeoutExpired:
        code = 124
        print('WORKER_TIMEOUT')
    print('TASK=NUMERIC_WORKER END=' + now(), 'EXIT=' + str(code))
    return review(out, code)


def main():
    os.umask(0o077)
    for folder in ('logs', 'scripts', 'mag8'):
        if Path(folder).is_symlink():
            sys.exit('Unsafe directory ' + folder)
    if not Path('mag8').is_dir() or not Path('scripts').is_dir():
        sys.exit('Запустите из корня проекта MAG с уже запущенным или завершённым MAG_8H.')
    Path('logs').mkdir(exist_ok=True)
    tag = dt.datetime.now().strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8]
    home = Path('scripts') / ('mag8_retest_' + tag)
    out = Path('mag8') / ('retest_' + tag)
    archive = Path('mag8') / ('MAG_RETEST_' + tag + '.zip')
    log = Path('logs') / ('mag8_retest_' + tag + '.log')
    home.mkdir()
    out.mkdir()
    # Capture stdout and stderr together, including native library messages.
    with log.open('x', encoding='utf-8') as f:
        def say(line):
            print(line, flush=True)
            print(line, file=f, flush=True)
        say('TASK=MAG8_RETEST START=' + now() + ' LOG=' + str(log))
        rc = 1
        try:
            app = home / 'mag8_retest.py'
            write(app, Path(__file__).read_bytes())
            cmd = [sys.executable, '-I', '-B', '-u', str(app), '--run', str(out)]
            with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, encoding='utf-8', errors='replace') as p:
                for line in p.stdout:
                    say(line.rstrip('\r\n'))
                rc = p.wait()
            rc = rc if rc in (0, 1, 2) else 1
            say('CHECKS_END=' + now() + ' EXIT=' + str(rc))
            with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED) as z:
                z.write(log, 'logs/' + log.name)
                z.write(app, 'scripts/mag8_retest.py')
                for file in sorted(out.glob('*.json*')):
                    z.write(file, 'checks/' + file.name)
                z.writestr('README_RU.txt', 'MAG. Отдельная проверка исходного MAG_8H.zip.\n'
                    'Для повтора из корня MAG выполните python3 -I scripts/mag8_retest.py после распаковки.\n'
                    'Нужны исходный выпуск, локальный demoCR.txt из кэша и установленные NumPy, SciPy, Torch, LightGBM.\n'
                    'Две синтетические пробы и пример DeepCTR на 200 строках. Официальные MI, CR, AV не проверялись.\n'
                    'Использована изоляция необязательных импортов при загрузке LightGBM в дочернем процессе.\n'
                    'Основная сессия, окружение и MAG_RESULT.zip остаются без изменений.\n')
            with zipfile.ZipFile(archive) as z:
                if z.testzip() is not None:
                    raise RuntimeError('ZIP integrity')
            say('REPORT=' + str(archive) + ' SHA256=' + sha(archive.read_bytes()))
        except KeyboardInterrupt:
            rc = 130
        except Exception:
            rc = 1
            say(traceback.format_exc())
        status = {0:'PASS', 2:'PARTIAL', 130:'STOPPED'}.get(rc, 'ERROR')
        say('END=' + now() + ' STATUS=' + status + ' EXIT=' + str(rc))
        return rc


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] in ('--worker', '--run'):
        entry = worker if sys.argv[1] == '--worker' else run
        sys.exit(entry(Path(__file__).parent, Path(sys.argv[2])))
    sys.exit(main())
