@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
"runtime\python.exe" -I -B -X utf8 "scripts\verify_saved_rankings.py"
set "rc=%errorlevel%"
popd
if not defined MAG_AUDIT_NO_PAUSE pause
exit /b %rc%
