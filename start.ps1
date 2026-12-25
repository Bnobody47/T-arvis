# One-command launcher for T-arvis (PostgreSQL + Ollama + FastAPI + Next.js)
# Runs FastAPI and Next.js right in this terminal (no extra PowerShell windows).
param(
    [switch]$NoBrowser
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$PgBin = "C:\Program Files\PostgreSQL\18\bin"
$PgData = Join-Path $Root ".pgdata"
$PgLog = Join-Path $Root "pg.log"
$env:PYTHONUNBUFFERED = "1"

function Stop-ProcessTree {
    param([int]$ProcessId)
    if (Get-Process -Id $ProcessId -ErrorAction SilentlyContinue) {
        & taskkill.exe /PID $ProcessId /T /F *> $null
    }
}

Write-Host "Starting T-arvis..." -ForegroundColor Cyan

# 1. PostgreSQL (port 5433, detached/hidden)
$pgUp = Get-NetTCPConnection -State Listen -LocalPort 5433 -ErrorAction SilentlyContinue
if (-not $pgUp) {
    $pidFile = Join-Path $PgData "postmaster.pid"
    if (Test-Path $pidFile) {
        $stalePid = Get-Content $pidFile -First 1 -ErrorAction SilentlyContinue
        $alive = $false
        if ($stalePid -match '^\d+$') {
            $proc = Get-Process -Id ([int]$stalePid) -ErrorAction SilentlyContinue
            if ($proc -and $proc.ProcessName -eq "postgres") { $alive = $true }
        }
        if (-not $alive) {
            Remove-Item -Force $pidFile -ErrorAction SilentlyContinue
        }
    }
    Write-Host "  [1/4] Starting PostgreSQL on 127.0.0.1:5433..." -ForegroundColor Gray
    Start-Process -FilePath "$PgBin\pg_ctl.exe" `
        -ArgumentList "-D", "`"$PgData`"", "-l", "`"$PgLog`"", "start" `
        -WindowStyle Hidden
    $pgReady = $false
    for ($i = 0; $i -lt 40; $i++) {
        & "$PgBin\pg_isready.exe" -q -h 127.0.0.1 -p 5433 -d pdf_search
        if ($LASTEXITCODE -eq 0) {
            $pgReady = $true
            break
        }
        Start-Sleep -Milliseconds 350
    }
    if (-not $pgReady) {
        Write-Host "  [1/4] PostgreSQL did not become ready on port 5433. Check $PgLog" -ForegroundColor Red
        exit 1
    }
    Write-Host "  [1/4] PostgreSQL ready on 5433." -ForegroundColor Green
} else {
    Write-Host "  [1/4] PostgreSQL already running on 5433." -ForegroundColor Green
}

# 2. Ollama (port 11434, detached/hidden)
$ollamaUp = Get-NetTCPConnection -State Listen -LocalPort 11434 -ErrorAction SilentlyContinue
if (-not $ollamaUp) {
    $ollamaExe = "$env:LOCALAPPDATA\Programs\Ollama\ollama.exe"
    if (Test-Path $ollamaExe) {
        Write-Host "  [2/4] Starting Ollama on 127.0.0.1:11434..." -ForegroundColor Gray
        Start-Process -FilePath $ollamaExe -ArgumentList "serve" -WindowStyle Hidden
    } else {
        Write-Host "  [2/4] Ollama not installed (exact keyword search still works)." -ForegroundColor Yellow
    }
} else {
    Write-Host "  [2/4] Ollama already running on 11434." -ForegroundColor Green
}

$children = @()
try {
    # 3. FastAPI Backend (port 8000, in this terminal)
    $apiUp = Get-NetTCPConnection -State Listen -LocalPort 8000 -ErrorAction SilentlyContinue
    if (-not $apiUp) {
        $pythonExe = (Get-Command python -ErrorAction Stop).Source
        Write-Host "  [3/4] Starting FastAPI backend in this terminal (port 8000)..." -ForegroundColor Gray
        $apiProc = Start-Process -FilePath $pythonExe `
            -WorkingDirectory (Join-Path $Root "backend") `
            -ArgumentList "-m", "uvicorn", "main:app", "--reload", "--host", "127.0.0.1", "--port", "8000" `
            -NoNewWindow -PassThru
        $children += $apiProc
    } else {
        Write-Host "  [3/4] FastAPI already running on 8000." -ForegroundColor Green
    }

    # 4. Next.js Frontend (port 3000, in this terminal)
    $uiUp = Get-NetTCPConnection -State Listen -LocalPort 3000 -ErrorAction SilentlyContinue
    if (-not $uiUp) {
        $npmCmd = (Get-Command npm.cmd -ErrorAction Stop).Source
        Write-Host "  [4/4] Starting Next.js frontend in this terminal (port 3000)..." -ForegroundColor Gray
        $uiProc = Start-Process -FilePath $npmCmd `
            -WorkingDirectory (Join-Path $Root "frontend") `
            -ArgumentList "run", "dev" `
            -NoNewWindow -PassThru
        $children += $uiProc
    } else {
        Write-Host "  [4/4] Next.js already running on 3000." -ForegroundColor Green
    }

    Write-Host ""
    Write-Host "T-arvis URL: http://127.0.0.1:3000" -ForegroundColor Green

    if ($children.Count -eq 0) {
        if (-not $NoBrowser) {
            Start-Process "http://127.0.0.1:3000"
        }
        return
    }

    Write-Host "Running in this terminal. Press Ctrl+C to stop FastAPI and Next.js." -ForegroundColor DarkGray
    Write-Host ""

    $browserOpened = $NoBrowser.IsPresent
    $waitTicks = 0
    while ($true) {
        $alive = @($children | Where-Object { -not $_.HasExited })
        if ($alive.Count -eq 0) {
            break
        }
        if (-not $browserOpened -and $waitTicks -lt 60) {
            $ready = Get-NetTCPConnection -State Listen -LocalPort 3000 -ErrorAction SilentlyContinue
            if ($ready) {
                $browserOpened = $true
                Start-Process "http://127.0.0.1:3000"
            }
        }
        $waitTicks++
        Start-Sleep -Milliseconds 500
    }
} finally {
    if ($children.Count -gt 0) {
        Write-Host ""
        Write-Host "Stopping FastAPI and Next.js..." -ForegroundColor Yellow
        foreach ($proc in $children) {
            if ($proc -and -not $proc.HasExited) {
                Stop-ProcessTree -ProcessId $proc.Id
            }
        }
        Write-Host "Stopped. (PostgreSQL and Ollama remain running in the background.)" -ForegroundColor DarkGray
    }
}
