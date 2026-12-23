# MCP Registry Entries

Each `server.json` follows the [MCP Registry schema](https://static.modelcontextprotocol.io/schemas/2025-12-11/server.schema.json).

## Before publishing

1. Replace `YOUR_ORG` with your GitHub organisation or username.
2. Replace `YOUR_DOMAIN` with the domain used in `deployment/cloudflare/config.yml`
   (e.g. `extraction.example.com`).
3. Update `version` when the tool interface changes.
4. Submit via the [MCP Registry](https://registry.modelcontextprotocol.io) — the
   Registry publishes metadata only; it does not host the servers. OAuth 2.1
   authentication is enforced by the application (see `security/`).

## Files

| File | Server |
|------|--------|
| `extraction/server.json` | Windshear Literature Extraction (port 8100) |
| `alignment/server.json`  | Windshear Sequence Alignment (port 8101) |
