@echo off
setlocal EnableExtensions DisableDelayedExpansion
set "PY=runtime\python.exe"
if defined MAG_PYTHON set "PY=%MAG_PYTHON%"
set "ACTION="
if "%~1"=="check" set "ACTION=--check"
set "LOGDIR=logs"
if not exist "logs\" mkdir "logs" 2>nul
if not exist "logs\" set "LOGDIR=%TEMP%"
:makelog
set "BOOT=%LOGDIR%\mag_boot_%RANDOM%_%RANDOM%_%RANDOM%.log"
if exist "%BOOT%" goto makelog
>"%BOOT%" echo TASK=MAG_BOOT START=%DATE% %TIME% MODE=%~1
if errorlevel 1 goto unwritable
if not exist "%PY%" goto missing
if not exist "scripts\start_mag.py" goto missing
"%PY%" -I -B -X utf8 -c "import sys,sqlite3,ssl,msvcrt;print('Python',sys.version.split()[0]);sys.exit(0 if sys.version_info[:2]>=(3,9) else 1)" >>"%BOOT%" 2>&1
if errorlevel 1 goto broken
>>"%BOOT%" echo END=%DATE% %TIME% STATUS=PASS EXIT=0
"%PY%" -I -X utf8 -B -u "scripts\start_mag.py" %ACTION%
exit /b %errorlevel%
:missing
>>"%BOOT%" echo ERROR: Missing EXE or script. Extract the complete ZIP first.
:broken
>>"%BOOT%" echo ERROR: Use the included 64-bit Windows runtime or set MAG_PYTHON to a valid python.exe.
>>"%BOOT%" echo END=%DATE% %TIME% STATUS=FAILED EXIT=1
type "%BOOT%"
echo SEND_LOG="%BOOT%"
exit /b 1
:unwritable
echo ERROR: Use a new local folder where you can write files.
exit /b 1
