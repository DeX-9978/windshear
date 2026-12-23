# Cloudflare Tunnel — Setup Guide

Cloudflare Tunnel creates a secure outbound-only connection from this machine
to Cloudflare's network, so both MCP servers become reachable at permanent
HTTPS URLs without opening inbound firewall ports or exposing a public IP.

**Authentication is handled by the MCP application, not by Cloudflare.**
Every request still requires a valid OAuth bearer token; the tunnel is
connectivity only.

---

## Prerequisites

- A Cloudflare account with a domain whose DNS is managed by Cloudflare.
- PowerShell 5.1 running as **Administrator** (required for service install).
- Python virtual environment activated (`windshear\.venv\Scripts\activate`).
- `.env` configured with `OAUTH_ENABLED=true` and all `OAUTH_*` values set.

---

## Step 1 — Install cloudflared

Download the latest Windows amd64 MSI from the [cloudflared releases page](https://github.com/cloudflare/cloudflared/releases/latest)
and run the installer, **or** use winget:

```powershell
winget install --id Cloudflare.cloudflared
```

Verify:

```powershell
cloudflared --version
```

---

## Step 2 — Authenticate with Cloudflare

```powershell
cloudflared tunnel login
```

This opens a browser window.  Select the domain you want to use.
A certificate is saved to `%USERPROFILE%\.cloudflared\cert.pem`.

---

## Step 3 — Create the tunnel

```powershell
cloudflared tunnel create windshear
```

Note the **Tunnel ID** (a UUID) printed in the output.
The credentials JSON is written to:
```
%USERPROFILE%\.cloudflared\<TUNNEL_ID>.json
```

---

## Step 4 — Edit config.yml

Open `deployment\cloudflare\config.yml` and replace every placeholder:

| Placeholder | Value |
|-------------|-------|
| `<TUNNEL_ID>` | UUID from Step 3 |
| `<CREDENTIALS_PATH>` | Full path to `%USERPROFILE%\.cloudflared\<TUNNEL_ID>.json` |
| `<YOUR_DOMAIN>` | Your domain, e.g. `example.com` |

Example after editing:

```yaml
tunnel: a1b2c3d4-e5f6-7890-abcd-ef1234567890
credentials-file: C:\Users\dineshd\.cloudflared\a1b2c3d4-e5f6-7890-abcd-ef1234567890.json

ingress:
  - hostname: extraction.example.com
    service: http://127.0.0.1:8100
    ...
  - hostname: alignment.example.com
    service: http://127.0.0.1:8101
    ...
  - service: http_status:404
```

---

## Step 5 — Create DNS routes

```powershell
cloudflared tunnel route dns windshear extraction.<YOUR_DOMAIN>
cloudflared tunnel route dns windshear alignment.<YOUR_DOMAIN>
```

This creates CNAME records in Cloudflare DNS that point both subdomains to the
tunnel.  Verify in the Cloudflare dashboard under **DNS → Records**.

---

## Step 6 — Test locally

Start both MCP servers in separate terminals (see root `README.md`), then:

```powershell
cloudflared tunnel --config deployment\cloudflare\config.yml run
```

From another machine (or using a mobile hotspot to confirm it goes via
Cloudflare) test without a token — expect 401:

```powershell
curl -i https://extraction.<YOUR_DOMAIN>/mcp
# Expected: HTTP/2 401
```

Test with a valid token:

```powershell
curl -i -H "Authorization: Bearer <TOKEN>" https://extraction.<YOUR_DOMAIN>/mcp
# Expected: HTTP/2 200  (or 406 for a bare GET — that is correct MCP behaviour)
```

Stop the test run with Ctrl+C before proceeding to the service install.

---

## Step 7 — Install Cloudflare Tunnel as a Windows service

Run as **Administrator**:

```powershell
cloudflared service install --config "C:\Users\dineshd\Documents\2026\AI-Pipeline\windshear\deployment\cloudflare\config.yml"
```

cloudflared registers itself as the `Cloudflared` Windows service with
automatic start.

Manage it:

```powershell
# Check status
Get-Service Cloudflared

# Start / stop
Start-Service Cloudflared
Stop-Service Cloudflared

# View recent logs (Windows Event Log)
Get-EventLog -LogName Application -Source cloudflared -Newest 50
```

---

## Step 8 — Update .env with public URLs

Add the public URLs to `.env` for reference (they are not read by server code,
but document the deployment):

```dotenv
EXTRACTION_PUBLIC_URL=https://extraction.<YOUR_DOMAIN>
ALIGNMENT_PUBLIC_URL=https://alignment.<YOUR_DOMAIN>
```

---

## Health monitoring

### Cloudflare dashboard

The Cloudflare dashboard (zero-trust → tunnels) shows tunnel connectivity
status in real time.  An alert can be configured under **Notifications →
Tunnel Health Alert**.

### Local health check

Both MCP servers expose `/health` via FastMCP.  Poll it from a monitoring
script or Windows Task Scheduler:

```powershell
Invoke-WebRequest -Uri http://127.0.0.1:8100/health -UseBasicParsing
Invoke-WebRequest -Uri http://127.0.0.1:8101/health -UseBasicParsing
```

A `200 OK` response confirms the server is alive.

### Tunnel connectivity check

```powershell
curl -s -o /dev/null -w "%{http_code}" https://extraction.<YOUR_DOMAIN>/health
# Should return 200 (or 401 when OAuth is on and no token is supplied)
```

---

## Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| `curl` returns connection refused | MCP server not running | Start or restart `windshear-extraction` / `windshear-alignment` service |
| Tunnel shows "unhealthy" in dashboard | cloudflared service not running or no network | `Start-Service Cloudflared`; check Windows firewall |
| 404 from tunnel for all paths | Config `hostname` does not match the requested host | Confirm DNS CNAME and `config.yml` hostname match exactly |
| 401 on every request | OAuth enabled but no token | Supply `Authorization: Bearer <token>` header |
| 406 on bare GET to `/mcp` | Correct — MCP protocol requires specific Accept header | Use MCP Inspector or an MCP client, not plain curl |
