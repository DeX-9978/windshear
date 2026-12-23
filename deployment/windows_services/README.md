# Windows Services — Setup Guide

Both MCP servers must run continuously and restart automatically after a
reboot or crash.  This guide uses **NSSM** (Non-Sucking Service Manager) to
wrap the Python processes as Windows services.

---

## Prerequisites

- PowerShell 5.1 running as **Administrator**.
- NSSM installed (see Step 1).
- The `.venv` virtual environment built (`pip install -r requirements.txt`).
- `.env` configured with correct values.

---

## Step 1 — Install NSSM

Download from https://nssm.cc/download and extract to a permanent location,
e.g. `C:\tools\nssm\`.  Add that folder to `PATH`, or use the full path in
commands below.

Verify:

```powershell
nssm version
```

---

## Step 2 — Determine paths

Replace `<REPO>` with the full path to this repository in every command below.
Example: `C:\Users\dineshd\Documents\2026\AI-Pipeline\windshear`

The Python executable is at `<REPO>\.venv\Scripts\python.exe`.

---

## Step 3 — Register the extraction server

Run as **Administrator**:

```powershell
$repo = "C:\Users\dineshd\Documents\2026\AI-Pipeline\windshear"
$python = "$repo\.venv\Scripts\python.exe"

nssm install windshear-extraction "$python"
nssm set windshear-extraction AppParameters "-m mcp_extraction"
nssm set windshear-extraction AppDirectory "$repo"
nssm set windshear-extraction DisplayName "Windshear Extraction MCP Server"
nssm set windshear-extraction Description "Windshear literature extraction MCP server (port 8100)"
nssm set windshear-extraction Start SERVICE_AUTO_START

# Redirect stdout and stderr to log files
nssm set windshear-extraction AppStdout "$repo\logs\extraction_service.log"
nssm set windshear-extraction AppStderr "$repo\logs\extraction_service_err.log"
nssm set windshear-extraction AppRotateFiles 1
nssm set windshear-extraction AppRotateBytes 10485760

# Restart on failure, with 5 s delay
nssm set windshear-extraction AppThrottle 5000
nssm set windshear-extraction AppExit Default Restart

Start-Service windshear-extraction
Get-Service windshear-extraction
```

---

## Step 4 — Register the alignment server

```powershell
$repo = "C:\Users\dineshd\Documents\2026\AI-Pipeline\windshear"
$python = "$repo\.venv\Scripts\python.exe"

nssm install windshear-alignment "$python"
nssm set windshear-alignment AppParameters "-m mcp_seq_alignment"
nssm set windshear-alignment AppDirectory "$repo"
nssm set windshear-alignment DisplayName "Windshear Alignment MCP Server"
nssm set windshear-alignment Description "Windshear sequence alignment MCP server (port 8101)"
nssm set windshear-alignment Start SERVICE_AUTO_START

nssm set windshear-alignment AppStdout "$repo\logs\alignment_service.log"
nssm set windshear-alignment AppStderr "$repo\logs\alignment_service_err.log"
nssm set windshear-alignment AppRotateFiles 1
nssm set windshear-alignment AppRotateBytes 10485760

nssm set windshear-alignment AppThrottle 5000
nssm set windshear-alignment AppExit Default Restart

Start-Service windshear-alignment
Get-Service windshear-alignment
```

---

## Step 5 — Verify all three services

After completing the Cloudflare Tunnel setup ([`../cloudflare/README.md`](../cloudflare/README.md)):

```powershell
Get-Service windshear-extraction, windshear-alignment, Cloudflared
```

All three should show `Status: Running`.

---

## Managing services

```powershell
# Check status
Get-Service windshear-extraction
Get-Service windshear-alignment

# Start / stop / restart
Restart-Service windshear-extraction
Restart-Service windshear-alignment

# View live logs
Get-Content C:\Users\dineshd\Documents\2026\AI-Pipeline\windshear\logs\extraction_service.log -Wait -Tail 50
Get-Content C:\Users\dineshd\Documents\2026\AI-Pipeline\windshear\logs\alignment_service.log  -Wait -Tail 50

# Remove a service (if needed)
Stop-Service windshear-extraction
nssm remove windshear-extraction confirm
```

---

## Health checks

Both servers expose a `/health` endpoint (FastMCP built-in).  You can poll it
with a scheduled task or any monitoring tool:

```powershell
# Quick local health check
Invoke-WebRequest http://127.0.0.1:8100/health -UseBasicParsing | Select-Object StatusCode
Invoke-WebRequest http://127.0.0.1:8101/health -UseBasicParsing | Select-Object StatusCode
```

A `200` response means the server is accepting requests.

### Optional: scheduled health-check task

```powershell
# Run health check every 5 minutes; write failures to Event Log
$action  = New-ScheduledTaskAction -Execute "powershell.exe" -Argument @"
-NonInteractive -Command "
  try { Invoke-WebRequest http://127.0.0.1:8100/health -UseBasicParsing -TimeoutSec 10 | Out-Null }
  catch { Write-EventLog -LogName Application -Source 'Windshear' -EventId 1001 -EntryType Error -Message 'Extraction server health check failed' }
  try { Invoke-WebRequest http://127.0.0.1:8101/health -UseBasicParsing -TimeoutSec 10 | Out-Null }
  catch { Write-EventLog -LogName Application -Source 'Windshear' -EventId 1002 -EntryType Error -Message 'Alignment server health check failed' }
"
"@
$trigger = New-ScheduledTaskTrigger -RepetitionInterval (New-TimeSpan -Minutes 5) -Once -At (Get-Date)
Register-ScheduledTask -TaskName "Windshear Health Check" -Action $action -Trigger $trigger -RunLevel Highest
```

---

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| Service fails to start | Python path wrong or `.env` missing | Check `AppDirectory` and that `.env` exists |
| Service starts then stops immediately | Python error at startup | Check `logs\*_service_err.log` for the traceback |
| Port already in use | Previous instance still running | `Stop-Service windshear-extraction` then start again |
| Service runs but MCP Inspector can't connect | EXTRACTION_PORT or ALIGNMENT_PORT wrong | Check `.env` matches 8100 / 8101 |
