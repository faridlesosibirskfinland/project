#!/usr/bin/env bash
# Maintainer only. Run via scripts/log_task.sh. Temporary Wine, no training or production server.
set -euo pipefail
export WINEDEBUG=-all WINEDLLOVERRIDES='mscoree,mshtml='
if [[ "${1:-}" != --isolated ]]; then
    python3 - "$0" <<'PY_TEMP'
import subprocess,sys,tempfile
with tempfile.TemporaryDirectory() as sandbox:
    subprocess.run(["bash",sys.argv[1],"--isolated",sandbox],check=True)
PY_TEMP
    exit
fi
sandbox=${2:?}
export WINEPREFIX="$sandbox/prefix"
server=$(command -v wineserver || echo /usr/lib/x86_64-linux-gnu/wine/wineserver)
trap '"$server" -w' EXIT
mkdir -p "$sandbox/MAG/MAG_REAL/scripts"
cp -r runtime START_MAG.cmd "$sandbox/MAG/"
cp MAG_REAL/START_REAL.cmd "$sandbox/MAG/MAG_REAL/"
cp MAG_REAL/scripts/{windows_isolation,worker_guard,native_diagnostics}.py "$sandbox/MAG/MAG_REAL/scripts/"
cp MAG_REAL/scripts/boot.py "$sandbox/MAG/MAG_REAL/scripts/shipped_boot.py"
cat > "$sandbox/MAG/MAG_REAL/scripts/boot.py" <<'PY'
import os,sys,inspect,ctypes,subprocess
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from shipped_boot import need,sha,now
if __name__=="__main__":
    from windows_isolation import ContainerProcess,Startup
    from windows_isolation import system_folder, child_environment, environment_block, check
    base=system_folder("GetSystemWindowsDirectoryW")
    system=system_folder("GetSystemDirectoryW")
    local=Path.cwd()/"Тест_学生"/"AC"
    ctypes.set_last_error(203)
    check(1,"success")
    block=environment_block(child_environment(base, system, local, Path.cwd())).raw.decode("utf-16-le")
    assert "LOCALAPPDATA="+str(local) in block and block.endswith("\0\0")
    print("PASS Wine Win32 directory API and Unicode child block, stale last-error ignored")
    assert sys.version_info[:2]==(3,13) and sys.flags.isolated and sys.flags.dont_write_bytecode
    assert Path.cwd().name=="MAG_REAL" and Path(sys.executable).parent.name=="runtime"
    assert ctypes.sizeof(Startup)==112 and hasattr(subprocess,"Handle")
    primary=list(inspect.signature(subprocess.Popen._execute_child).parameters)
    overridden=list(inspect.signature(ContainerProcess._execute_child).parameters)[:-1]
    print("SHIPPED_EXECUTE_CHILD",primary)
    assert primary[:len(overridden)]==overridden
    print("PASS CMD_CHAIN_ABI",sys.version.split()[0],ctypes.sizeof(Startup))
PY
cd "$sandbox/MAG"
echo "Wine command routing and embedded interpreter ABI only. AppContainer and native execution unverified."
timeout 90 xvfb-run -a wine cmd.exe /c START_MAG.cmd < /dev/null | tee "$sandbox/receipt"
grep -q 'PASS CMD_CHAIN_ABI' "$sandbox/receipt"
