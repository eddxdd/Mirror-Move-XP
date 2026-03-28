Set-StrictMode -Version Latest
$ErrorActionPreference = "Stop"

Write-Host "Installing frontend dependencies..."
Push-Location "app"
npm install

Write-Host "Building frontend..."
npm run build

Write-Host "Building desktop bundle..."
npm run tauri build
Pop-Location

Write-Host "Build complete."

