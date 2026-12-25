# Run inside the selected project. Respect an explicit choice, then the active environment.
select_mag_python() {
    local cmd
    local -a candidates
    if [[ -n ${MAG_PYTHON:-} ]]; then
        candidates=("$MAG_PYTHON")
    else
        candidates=(python3 /usr/bin/python3 python3.14 python3.13 python3.12 python3.11 python3.10 python3.9)
    fi
    for cmd in "${candidates[@]}"; do
        command -v "$cmd" >/dev/null 2>&1 || continue
        if "$cmd" -I -B -c 'import sys,sqlite3,fcntl,ssl,zipfile;sys.exit(0 if sys.version_info[:2]>=(3,9) else 1)' >/dev/null 2>&1; then
            MAG_BIN=$cmd
            export MAG_BIN
            return 0
        fi
    done
    echo 'Нужен Python 3.9+ с модулями sqlite3, ssl, fcntl и zipfile.' >&2
    return 127
}
