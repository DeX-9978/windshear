"""JWT token verifier for Windshear MCP servers.

Validates Bearer tokens issued by any OAuth 2.1 / OIDC provider using JWKS.
Implements the mcp.server.auth.provider.TokenVerifier protocol.
"""
from __future__ import annotations

import logging

import jwt as pyjwt
from jwt import PyJWKClient, PyJWKClientError

from mcp.server.auth.provider import AccessToken

log = logging.getLogger("windshear.security")


class JWTTokenVerifier:
    """Verify RS256/ES256 JWTs from an OIDC provider using its JWKS endpoint."""

    def __init__(self, issuer: str, audience: str, jwks_uri: str) -> None:
        self._issuer = issuer
        self._audience = audience
        # cache_jwk_set=True caches the key set so we don't re-fetch on every request.
        self._jwks_client = PyJWKClient(jwks_uri, cache_jwk_set=True, cache_keys=True)

    async def verify_token(self, token: str) -> AccessToken | None:
        try:
            signing_key = self._jwks_client.get_signing_key_from_jwt(token)
        except PyJWKClientError as exc:
            log.debug("JWKS key fetch failed: %s", exc)
            return None

        try:
            decoded: dict = pyjwt.decode(
                token,
                signing_key.key,
                algorithms=["RS256", "ES256", "RS384", "ES384"],
                audience=self._audience,
                issuer=self._issuer,
            )
        except pyjwt.ExpiredSignatureError:
            log.debug("token expired")
            return None
        except pyjwt.InvalidTokenError as exc:
            log.debug("token invalid: %s", exc)
            return None

        # `azp` (authorized party) is the client_id in Auth0/Entra; fall back to `sub`.
        client_id: str = (
            decoded.get("azp")
            or decoded.get("client_id")
            or decoded.get("sub")
            or ""
        )
        scope_str: str = decoded.get("scope") or ""
        scopes = [s for s in scope_str.split() if s]

        return AccessToken(
            token=token,
            client_id=client_id,
            scopes=scopes,
            expires_at=decoded.get("exp"),
            subject=decoded.get("sub"),
            claims=decoded,
        )
