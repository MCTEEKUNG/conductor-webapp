<#
.SYNOPSIS
  Start Conductor (FastAPI Backend + Bun Frontend) with one command.
.EXAMPLE
  .\start.ps1
#>
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Error "Virtualenv Python not found at $Python"
    exit 1
}

$Bun = (Get-Command bun -ErrorAction SilentlyContinue)
if (-not $Bun) {
    Write-Error "Bun is not installed or not on PATH. Install from https://bun.sh"
    exit 1
}

Write-Host "=== Starting Conductor (วาทยากร) ===" -ForegroundColor Cyan

# Free stale processes on ports 8000 / 5173 if left over from an earlier run
foreach ($port in @(8000, 5173)) {
    $conns = Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue
    foreach ($c in $conns) {
        if ($c.OwningProcess -gt 0) {
            Write-Host "Stopping existing process on port $port (PID $($c.OwningProcess))..." -ForegroundColor DarkYellow
            Stop-Process -Id $c.OwningProcess -Force -ErrorAction SilentlyContinue
        }
    }
}

Write-Host "Backend  : http://127.0.0.1:8000" -ForegroundColor Green
Write-Host "Frontend : http://localhost:5173" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop both servers." -ForegroundColor DarkGray
Write-Host ""

$env:PYTHONPATH = "backend;."
$env:CONDUCTOR_BACKEND_URL = "http://127.0.0.1:8000"
if (-not $env:CONDUCTOR_ADAPTER) {
    $env:CONDUCTOR_ADAPTER = "research.sentence_v2_adapter:SentenceV2Adapter"
}

# Start Backend (FastAPI / Uvicorn) in background job process
$backendProc = Start-Process -FilePath $Python `
    -ArgumentList @("-m", "uvicorn", "conductor.app:app", "--host", "127.0.0.1", "--port", "8000") `
    -WorkingDirectory $Root `
    -PassThru -NoNewWindow

# Start Frontend (Bun + Vite) in background job process
$frontendDir = Join-Path $Root "frontend"
$frontendProc = Start-Process -FilePath $Bun.Source `
    -ArgumentList @("run", "dev") `
    -WorkingDirectory $frontendDir `
    -PassThru -NoNewWindow

try {
    while (-not $backendProc.HasExited -and -not $frontendProc.HasExited) {
        Start-Sleep -Milliseconds 500
    }
} finally {
    Write-Host "`nStopping Conductor servers..." -ForegroundColor Yellow
    if ($frontendProc -and -not $frontendProc.HasExited) {
        Stop-Process -Id $frontendProc.Id -Force -ErrorAction SilentlyContinue
    }
    if ($backendProc -and -not $backendProc.HasExited) {
        Stop-Process -Id $backendProc.Id -Force -ErrorAction SilentlyContinue
    }
}
