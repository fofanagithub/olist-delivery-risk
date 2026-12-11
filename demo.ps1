# Lance la démo du projet (Windows / PowerShell).
#
#   .\demo.ps1           démarre PostgreSQL, MLflow et l'API, puis ouvre http://localhost:8000/demo
#   .\demo.ps1 -Docs     ouvre aussi la documentation dbt (graphe de lignage) sur http://localhost:8081
#   .\demo.ps1 -Stop     arrête tout (les données sont conservées)
#
# Si Windows bloque le script : powershell -ExecutionPolicy Bypass -File .\demo.ps1
param([switch]$Docs, [switch]$Stop)

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot

if ($Stop) {
    docker rm -f olist-dbt-docs 2>$null | Out-Null
    docker compose stop
    Write-Host "Démo arrêtée. Les données restent dans le volume Docker." -ForegroundColor Green
    return
}

docker info *> $null
if ($LASTEXITCODE -ne 0) {
    Write-Host "Docker Desktop n'est pas démarré : lancez-le, attendez qu'il soit prêt, puis relancez ce script." -ForegroundColor Red
    return
}

if (-not (Test-Path .env)) { Copy-Item .env.example .env }

Write-Host "Démarrage de PostgreSQL, MLflow et de l'API..." -ForegroundColor Cyan
docker compose up -d --build postgres mlflow api

Write-Host "Attente de l'API (chargement du modèle depuis MLflow)..." -ForegroundColor Cyan
$ok = $false
for ($i = 0; $i -lt 60; $i++) {
    try {
        $h = Invoke-RestMethod -Uri http://localhost:8000/health -TimeoutSec 3
        if ($h.status -eq "ok") { $ok = $true; break }
    } catch { }
    Start-Sleep -Seconds 3
}
if (-not $ok) {
    Write-Host "L'API ne répond pas encore. Diagnostic : docker compose logs api --tail 50" -ForegroundColor Yellow
} else {
    Write-Host "API prête : modèle version $($h.model_version)." -ForegroundColor Green
}

if ($Docs) {
    Write-Host "Génération de la documentation dbt (environ 1 minute)..." -ForegroundColor Cyan
    docker rm -f olist-dbt-docs 2>$null | Out-Null
    docker compose run -d --rm -p 8081:8081 --name olist-dbt-docs pipeline bash -c "cd transform && dbt docs generate && dbt docs serve --port 8081 --host 0.0.0.0 --no-browser" | Out-Null
    for ($i = 0; $i -lt 60; $i++) {
        try { Invoke-WebRequest -Uri http://localhost:8081 -UseBasicParsing -TimeoutSec 3 | Out-Null; break } catch { Start-Sleep -Seconds 3 }
    }
    Start-Process "http://localhost:8081"
}

Start-Process "http://localhost:8000/demo"
Write-Host ""
Write-Host "Démo      : http://localhost:8000/demo"
Write-Host "API       : http://localhost:8000/docs"
Write-Host "MLflow    : http://localhost:5000"
if ($Docs) { Write-Host "dbt docs  : http://localhost:8081" }
Write-Host "PostgreSQL: localhost:5433, base warehouse, utilisateur olist (voir docs/DEMO.fr.md pour pgAdmin)"
Write-Host "Arrêter   : .\demo.ps1 -Stop"
