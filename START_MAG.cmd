@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
call "MAG_REAL\START_REAL.cmd" %*
set "rc=%errorlevel%"
popd
exit /b %rc%
