"""Signed, expiring bearer tokens (HS256 JWT). The role is never taken from the token or client.

The token carries only the username (`sub`) and user id. On every request the user is looked up
in the server's user table, so the role always comes from the server.
"""
from __future__ import annotations

import time
import uuid

import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import get_settings
from app.security.access import User
from app.security.users import AuthenticationError, login

ALGORITHM = "HS256"
MIN_SECRET_LEN = 32
_bearer = HTTPBearer(auto_error=False)


def _secret() -> str:
    secret = get_settings().auth_secret
    if len(secret) < MIN_SECRET_LEN:
        raise RuntimeError(f"AUTH_SECRET must be set in .env (at least {MIN_SECRET_LEN} characters)")
    return secret


def create_token(username: str, user: User) -> tuple[str, int]:
    ttl = get_settings().auth_token_ttl_s
    now = int(time.time())
    payload = {"sub": username, "uid": user.user_id, "iat": now, "exp": now + ttl, "jti": uuid.uuid4().hex}
    return jwt.encode(payload, _secret(), algorithm=ALGORITHM), ttl


def user_from_token(token: str) -> User:
    """Verify signature and expiry, then load the user from the server table."""
    try:
        payload = jwt.decode(token, _secret(), algorithms=[ALGORITHM], options={"require": ["exp", "sub"]})
        user = login(payload["sub"])
    except (jwt.PyJWTError, AuthenticationError, KeyError) as exc:
        raise ValueError("invalid token") from exc
    if payload.get("uid") != user.user_id:
        raise ValueError("invalid token")
    return user


async def current_user(creds: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> User:
    if creds is None or creds.scheme.lower() != "bearer":
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Please log in.",
                            headers={"WWW-Authenticate": "Bearer"})
    try:
        return user_from_token(creds.credentials)
    except ValueError:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Your session is invalid or has expired. "
                            "Please log in again.", headers={"WWW-Authenticate": "Bearer"}) from None
