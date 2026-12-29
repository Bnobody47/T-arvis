# Starts T-arvis with Docker. Creates .env with random passwords the first time.
param([switch]$NoBrowser)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function New-Secret {
    $bytes = New-Object byte[] 18
    $rng = [Security.Cryptography.RandomNumberGenerator]::Create()
    $rng.GetBytes($bytes)
    $rng.Dispose()
    -join ($bytes | ForEach-Object { $_.ToString("x2") })
}

# Docker writes progress to stderr, which Windows PowerShell can mistake for a failure.
# From here on only exit codes count.
$ErrorActionPreference = "Continue"
docker info --format "{{.ServerVersion}}" | Out-Null
if ($LASTEXITCODE -ne 0) { Write-Host "Docker is not running. Start Docker Desktop and try again." -ForegroundColor Red; exit 1 }

if (-not (Test-Path .env)) {
    $ErrorActionPreference = "Stop"
    $text = (Get-Content .env.example -Raw) `
        -replace "(?m)^POSTGRES_PASSWORD=\s*$", "POSTGRES_PASSWORD=$(New-Secret)" `
        -replace "(?m)^ADMIN_PASSWORD=\s*$", "ADMIN_PASSWORD=$(New-Secret)"
    [IO.File]::WriteAllText((Join-Path $PSScriptRoot ".env"), $text)
    Write-Host "Created .env. Your first sign-in name and password are in it (ADMIN_USERNAME, ADMIN_PASSWORD)." -ForegroundColor Yellow
    $ErrorActionPreference = "Continue"
}

docker compose up -d --build --wait
if ($LASTEXITCODE -ne 0) { Write-Host "Start failed. See: docker compose logs" -ForegroundColor Red; exit 1 }

$port = "8088"
if ((Get-Content .env -Raw) -match "(?m)^HTTP_PORT=(\d+)") { $port = $Matches[1] }
Write-Host "T-arvis is ready: http://localhost:$port" -ForegroundColor Green
if (-not $NoBrowser) { Start-Process "http://localhost:$port" }
