"""Maintainer command. Refresh only explicitly shipped inputs after inspecting the diff."""
from pathlib import Path
import hashlib, json
root = Path(__file__).resolve().parents[1]
real = root/'MAG_REAL'
ext = real/'scripts'
def signature(path):
    if not path.is_file() or path.is_symlink():
        raise ValueError(str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()
def update(path, base, names):
    records={n:signature(base/n) for n in sorted(names)}
    path.write_text(json.dumps(records,ensure_ascii=False,indent=2)+'\n', encoding='utf8')
    print(path.name, len(records))
original=set(json.loads((ext/'original.json').read_text(encoding='utf8')))
original.update(['scripts/repair_checkout.py','scripts/pinned_crit.py','scripts/start_mag.py'])
update(ext/'original.json',root,original)
files={p.relative_to(real).as_posix() for folder in ('web','scripts','tests','science') for p in (real/folder).iterdir() if p.is_file()}
files.update(p.name for p in real.iterdir() if p.suffix.lower() in ('.md','.cmd'))
update(ext/'extension.json',real,files-{'scripts/extension.json'})
manifest=root/'SHA256SUMS'
names={r[66:] for r in manifest.read_text(encoding='utf8').splitlines() if not r[66:].startswith("MAG_REAL/")}
names.update("MAG_REAL/"+n for n in files)
names.update(p.relative_to(root).as_posix() for p in (root/'scripts').iterdir() if p.suffix in ('.py','.sh','.cjs'))
names.update(['README.md','VERIFY_SAVED.cmd','MAG_REAL/resume_compat.json','CHECK_Q10.cmd','CHECK_R01.cmd','CHECK_R01_LIBRARY.cmd','PREPARE_STUDY.cmd',
              'scripts/pilot_queue_compat.json','scripts/pilot_code_compat.json'])
names.update('project/'+name for name in ('SCIENTIFIC_MATRIX.json','START_DECISIONS_20261229.md',
                                        'RELEASE_A1_REVIEW.md','RELEASE_A2_REVIEW.md','RELEASE_A3_REVIEW.md','SCIENTIFIC_BLOCKERS.md','FIRST_RUN.md','TODO.md','CURRENT_STATE.md',
                                        'PROJECT_CONTEXT.md','README_PROJECT_HISTORY.md',
                                        'PILOT_WINDOWS_IO_FIX.md','SECOND_PILOT_REVIEW.md',
                                        'THIRD_PILOT_REVIEW.md','PILOT_ROUTE_RU.md',
                                        'RUN_FULL_STUDY_RU.md','FULL_STUDY_DELIVERY_STATUS.md',
                                        'R01_EXECUTION_UPDATE.md','R01_METHOD_CHOICES_DRAFT.md',
                                        'R01_WINDOWS_SQLITE_FIX.md','R01_WINDOWS_ACCEPTANCE.md',
                                        'R01_LIBRARY_DELIVERY.md','FULL_STUDY_READINESS.md',
                                        'FULL_STUDY_MATRIX.json','STUDY_PROPOSAL.json',
                                        'SCIENTIFIC_DECISIONS_REQUIRED.md','DECISIONS_20261229.md',
                                        'RANKING_SOURCE_PINS.json','STUDY_PROPOSAL_ORIGINAL.json'))
manifest.write_bytes(''.join(signature(root/n)+'  '+n+'\n' for n in sorted(names)).encode())
print('SHA256SUMS',len(names))
