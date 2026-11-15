@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_coordination_ablation.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
  echo.
  echo Coordination ablation failed with exit code %EXIT_CODE%.
)
exit /b %EXIT_CODE%
