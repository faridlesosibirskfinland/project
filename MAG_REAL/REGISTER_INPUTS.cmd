@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
chcp 65001 >nul
if not exist "..\runtime\python.exe" goto missing
"..\runtime\python.exe" -I -B -X utf8 -u "scripts\register.py" %*
set "rc=%errorlevel%"
popd
if not "%rc%"=="0" pause
exit /b %rc%
:missing
echo Missing embedded Python. Check the full Git checkout.
popd
pause
exit /b 1
