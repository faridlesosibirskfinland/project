@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1
chcp 65001 >nul
powershell.exe -NoLogo -NoProfile -Command "$ErrorActionPreference='Continue'; $rc=1; $log=$null; function Emit([string]$s) { [Console]::WriteLine($s); if($log) { Add-Content -LiteralPath $log -Value $s -Encoding UTF8 -ErrorAction Stop } }; try { if(-not(Test-Path -LiteralPath 'logs' -PathType Container)) { New-Item -ItemType Directory -Path 'logs' -ErrorAction Stop | Out-Null }; $name='q10_boot_'+(Get-Date -Format 'yyyyMMdd_HHmmss')+'_'+[guid]::NewGuid().ToString('N')+'.log'; $path=Join-Path 'logs' $name; New-Item -ItemType File -Path $path -ErrorAction Stop | Out-Null; $log=$path; Emit ('TASK=Q10_BOOT START='+(Get-Date -Format o)+' LOG='+$log); Emit 'PURPOSE: start isolated Q10 check and capture runtime failures'; if(-not(Test-Path -LiteralPath 'runtime\python.exe' -PathType Leaf)) { throw 'Missing embedded Python. Use the complete Git working copy.' }; if(-not(Test-Path -LiteralPath 'scripts\check_q10_windows.py' -PathType Leaf)) { throw 'Missing Q10 checker. Complete git pull first.' }; & '.\runtime\python.exe' -I -X utf8 -B -u 'scripts\check_q10_windows.py' 2>&1 | ForEach-Object { Emit ([string]$_) }; $rc=$LASTEXITCODE; if($null -eq $rc) { $rc=1 } } catch { $rc=1; Emit ('ERROR: '+$_.Exception.Message) } finally { $status='FAIL'; if($rc -eq 0) { $status='PASS_TECHNICAL' }; if($rc -eq 2) { $status='BLOCKED' }; if($rc -eq 130) { $status='INTERRUPTED' }; Emit ('END='+(Get-Date -Format o)+' STATUS='+$status+' EXIT='+$rc); if($log) { Emit ('BOOT_LOG='+$log) } }; exit $rc"
set "rc=%errorlevel%"
popd
if not defined MAG_Q10_NO_PAUSE pause
exit /b %rc%
