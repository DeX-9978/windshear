# Windshear — Deployment Overview

## Topology

```
  External researchers
        │  HTTPS (OAuth bearer token required)
        ▼
  Cloudflare Tunnel  ◄── cloudflared.exe (Windows service)
  ┌──────────────────────────────────────────────────────┐
  │  extraction.<YOUR_DOMAIN>  →  127.0.0.1:8100         │
  │  alignment.<YOUR_DOMAIN>   →  127.0.0.1:8101         │
  │  all other hostnames       →  HTTP 404               │
  └──────────────────────────────────────────────────────┘
        │  HTTP (loopback only)
        ▼
  ┌──────────────────────┐   ┌────────────────────────────┐
  │  mcp-extraction      │   │  mcp-seq-alignment         │
  │  python -m           │   │  python -m                 │
  │  mcp_extraction      │   │  mcp_seq_alignment         │
  │  port 8100           │   │  port 8101                 │
  │  (Windows service)   │   │  (Windows service)         │
  └──────────────────────┘   └────────────────────────────┘
                                        │
  ┌─────────────────────────────────────┘
  │  NOT ROUTED — private only
  ▼
  vLLM inference
  port 8000  (127.0.0.1 only — never exposed via tunnel)
```

## Security model

**Cloudflare Tunnel provides connectivity only.**  It does not authenticate requests.
Every request is authenticated at the application layer by the MCP servers themselves:

1. The researcher's MCP client sends an `Authorization: Bearer <token>` header.
2. The extraction / alignment server verifies the JWT against the OAuth provider's
   JWKS endpoint (`OAUTH_ISSUER`).
3. All resources (runs, datasets, alignment jobs, exports) are scoped to the
   verified `sub` claim — no user can access another's data.

Disabling OAuth (`OAUTH_ENABLED=false`) is only safe for local development.

## Components and their files

| Component | Config | Logs |
|-----------|--------|------|
| Extraction MCP server | `.env` | `logs/` |
| Alignment MCP server | `.env` | `logs/sequence_alignment/` |
| Cloudflare Tunnel | `deployment/cloudflare/config.yml` | Windows Event Log + `%USERPROFILE%\.cloudflared\` |
| Windows services | `deployment/windows_services/` | NSSM stdout/stderr redirected to `logs/` |

## Deployment order

1. Configure `.env` (copy `.env.example`, fill in `OAUTH_*` and `LLM_*` values).
2. Set up Cloudflare Tunnel: see [`cloudflare/README.md`](cloudflare/README.md).
3. Register Windows services: see [`windows_services/README.md`](windows_services/README.md).
4. Verify: connect MCP Inspector to the public URLs.

## Operational note

This machine must remain **powered on and online** for the servers to be reachable.
Cloudflare Tunnel does not host or keep the application running independently —
it only proxies traffic to the local processes. The Windows services ensure the
servers restart automatically after a reboot or crash, but the machine itself must
be running.
