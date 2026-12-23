"""User identity helpers for Windshear MCP tools.

Call get_user_id() at the top of every tool to obtain the caller's identity.
When OAuth is disabled (no OAUTH_ISSUER), returns _LOCAL_USER so local dev
works without a token.
"""
from __future__ import annotations

from mcp.server.auth.middleware.auth_context import get_access_token

# Sentinel used for all requests when auth is disabled.
LOCAL_USER = "_local"


def get_user_id() -> str:
    """Return the authenticated user's subject claim, or LOCAL_USER if no token.

    The subject comes from the verified JWT ``sub`` claim; we fall back to
    ``client_id`` for client-credential flows that omit ``sub``.
    Never returns a user-supplied value — the token is verified before this runs.
    """
    token = get_access_token()
    if token is None:
        return LOCAL_USER
    return token.subject or token.client_id or LOCAL_USER
