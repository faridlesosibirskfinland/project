"""Adapter for the archived CPU entry point on Windows. The original source stays intact."""
import hashlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import zipfile


class Utf8Children:
    PIPE = subprocess.PIPE
    STDOUT = subprocess.STDOUT

    @staticmethod
    def Popen(cmd, **kwargs):
        if cmd[:2] != [sys.executable, '-I']:
            raise ValueError('Unexpected command in archived CPU checker')
        return subprocess.Popen([cmd[0], '-X', 'utf8', *cmd[1:]], **kwargs)


def main():
    home = Path(__file__).resolve().parents[1] / 'evidence'
    archive = home / 'MAG_PROGRAMMER_CHECKED.zip'
    source = home / 'checked_main.py'
    if hashlib.sha256(archive.read_bytes()).hexdigest() != '39754fd65841548b91635753dac45225a77db2bcd86d222794351d3428544ce5':
        raise ValueError('CPU archive checksum mismatch')
    with zipfile.ZipFile(archive) as z:
        if source.read_bytes() != z.read('__main__.py'):
            raise ValueError('Unexpected CPU entry point')
    spec = importlib.util.spec_from_file_location('checked_main', source)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    checker.subprocess = Utf8Children
    sys.argv[0] = str(archive)
    print('MAG_ADAPTER=checked_utf8 CHILD_UTF8=1', flush=True)
    return checker.main()


if __name__ == '__main__':
    sys.exit(main())
