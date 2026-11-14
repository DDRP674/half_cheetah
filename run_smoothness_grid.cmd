@echo off
setlocal
powershell.exe -NoProfile -ExecutionPolicy Bypass -File "%~dp0run_smoothness_grid.ps1" %*
set "EXIT_CODE=%ERRORLEVEL%"
if not "%EXIT_CODE%"=="0" (
  echo.
  echo Action-smoothness grid failed with exit code %EXIT_CODE%.
)
exit /b %EXIT_CODE%
