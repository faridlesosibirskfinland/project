@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || goto badfolder
if not exist "scripts\mag_windows.cmd" goto incomplete
call "scripts\mag_windows.cmd" check
set "result=%errorlevel%"
popd
if not "%result%"=="0" goto waituser
goto waituser
exit /b %result%
:incomplete
popd
:badfolder
echo ERROR: Extract ALL of MAG_WINDOWS.zip to a new local folder before running.
echo Do not open the CMD from inside the ZIP.
set "result=1"
:waituser
pause
exit /b %result%
