@echo off
setlocal EnableExtensions
title Mirror Move XP — rebuild desktop app

REM Always run relative to this script (project root: Mirror Move XP\).
cd /d "%~dp0"

if not exist "App\package.json" (
  echo ERROR: Cannot find App\package.json — run this from the Mirror Move XP project folder.
  powershell -NoProfile -Command "Write-Host 'Update Failed!' -ForegroundColor Red"
  pause
  exit /b 1
)

where npm >nul 2>&1
if errorlevel 1 (
  echo ERROR: npm not found. Install Node.js and ensure it is on your PATH, then try again.
  powershell -NoProfile -Command "Write-Host 'Update Failed!' -ForegroundColor Red"
  pause
  exit /b 1
)

echo.
echo === Mirror Move XP — installing deps and building release ===
echo Close the Mirror Move XP app before updating so the new exe can be copied.
echo.

pushd "App"
call npm install
if errorlevel 1 (
  echo.
  echo ERROR: npm install failed.
  popd
  powershell -NoProfile -Command "Write-Host 'Update Failed!' -ForegroundColor Red"
  pause
  exit /b 1
)

call npm run tauri build
if errorlevel 1 (
  echo.
  echo ERROR: tauri build failed.
  popd
  powershell -NoProfile -Command "Write-Host 'Update Failed!' -ForegroundColor Red"
  pause
  exit /b 1
)
popd

set "RELEASE_EXE=%~dp0App\src-tauri\target\release\app.exe"
set "OUT_EXE=%~dp0Mirror Move XP.exe"

if not exist "%RELEASE_EXE%" (
  echo ERROR: Build reported success but exe not found:
  echo   %RELEASE_EXE%
  powershell -NoProfile -Command "Write-Host 'Update Failed!' -ForegroundColor Red"
  pause
  exit /b 1
)

copy /Y "%RELEASE_EXE%" "%OUT_EXE%" >nul
if errorlevel 1 (
  echo WARNING: Could not copy to "%OUT_EXE%" ^(file may be in use^).
  echo You can still run: %RELEASE_EXE%
  powershell -NoProfile -Command "Write-Host 'Update Failed!' -ForegroundColor Red"
  pause
  exit /b 1
)

echo.
echo Done. Updated: %OUT_EXE%
echo.
powershell -NoProfile -Command "Write-Host 'Update Successful!' -ForegroundColor Green"
pause
exit /b 0
