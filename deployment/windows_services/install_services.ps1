#Requires -RunAsAdministrator
<#
.SYNOPSIS
    Register both Windshear MCP servers as Windows services using NSSM.

.DESCRIPTION
    Run this script once from PowerShell (Administrator) after installing NSSM.
    It registers windshear-extraction (port 8100) and windshear-alignment (port 8101)
    as auto-start Windows services that restart on failure.

.NOTES
    Prerequisites:
      - NSSM on PATH (https://nssm.cc/download)
      - .venv built: pip install -r requirements.txt
      - .env configured (copy .env.example and fill in values)
#>

# ------------------------------------------------------------------
# Configuration — edit these if your paths differ
# ------------------------------------------------------------------
$Repo   = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$Python = Join-Path $Repo ".venv\Scripts\python.exe"
$Logs   = Join-Path $Repo "logs"

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------
function Register-McpService {
    param(
        [string]$Name,
        [string]$Module,
        [string]$DisplayName,
        [string]$Description,
        [string]$StdoutLog,
        [string]$StderrLog
    )

    Write-Host "`nRegistering service: $Name" -ForegroundColor Cyan

    if (Get-Service $Name -ErrorAction SilentlyContinue) {
        Write-Host "  Service already exists — stopping and removing first." -ForegroundColor Yellow
        Stop-Service $Name -Force -ErrorAction SilentlyContinue
        nssm remove $Name confirm
        Start-Sleep -Seconds 2
    }

    nssm install $Name $Python
    nssm set $Name AppParameters   "-m $Module"
    nssm set $Name AppDirectory    $Repo
    nssm set $Name DisplayName     $DisplayName
    nssm set $Name Description     $Description
    nssm set $Name Start           SERVICE_AUTO_START
    nssm set $Name AppStdout       $StdoutLog
    nssm set $Name AppStderr       $StderrLog
    nssm set $Name AppRotateFiles  1
    nssm set $Name AppRotateBytes  10485760   # 10 MB
    nssm set $Name AppThrottle     5000       # 5 s before restart
    nssm set $Name AppExit         Default Restart

    Start-Service $Name
    $svc = Get-Service $Name
    Write-Host "  Status: $($svc.Status)" -ForegroundColor $(if ($svc.Status -eq 'Running') { 'Green' } else { 'Red' })
}

# ------------------------------------------------------------------
# Guard
# ------------------------------------------------------------------
if (-not (Test-Path $Python)) {
    Write-Error "Python not found at: $Python`nBuild the venv first: python -m venv .venv && .venv\Scripts\pip install -r requirements.txt"
    exit 1
}

if (-not (Get-Command nssm -ErrorAction SilentlyContinue)) {
    Write-Error "NSSM not found on PATH.`nDownload from https://nssm.cc/download and add to PATH."
    exit 1
}

if (-not (Test-Path (Join-Path $Repo ".env"))) {
    Write-Warning ".env not found — the servers will start with defaults.`nCopy .env.example to .env and fill in OAUTH_* and LLM_* values."
}

New-Item -ItemType Directory -Force -Path $Logs | Out-Null

# ------------------------------------------------------------------
# Register services
# ------------------------------------------------------------------
Register-McpService `
    -Name        "windshear-extraction" `
    -Module      "mcp_extraction" `
    -DisplayName "Windshear Extraction MCP Server" `
    -Description "Windshear literature extraction MCP server (Streamable HTTP, port 8100)" `
    -StdoutLog   (Join-Path $Logs "extraction_service.log") `
    -StderrLog   (Join-Path $Logs "extraction_service_err.log")

Register-McpService `
    -Name        "windshear-alignment" `
    -Module      "mcp_seq_alignment" `
    -DisplayName "Windshear Alignment MCP Server" `
    -Description "Windshear sequence alignment MCP server (Streamable HTTP, port 8101)" `
    -StdoutLog   (Join-Path $Logs "alignment_service.log") `
    -StderrLog   (Join-Path $Logs "alignment_service_err.log")

# ------------------------------------------------------------------
# Summary
# ------------------------------------------------------------------
Write-Host "`n=== Service status ===" -ForegroundColor Cyan
Get-Service windshear-extraction, windshear-alignment | Format-Table Name, Status, StartType -AutoSize

Write-Host "Done.  To verify:" -ForegroundColor Green
Write-Host "  Invoke-WebRequest http://127.0.0.1:8100/health -UseBasicParsing"
Write-Host "  Invoke-WebRequest http://127.0.0.1:8101/health -UseBasicParsing"
