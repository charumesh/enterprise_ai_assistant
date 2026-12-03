"""FastAPI backend.

    uvicorn app.api.main:app --port 8000

Endpoints: POST /auth/login, GET /me, POST /chat (server-sent events), GET /sessions/{id}/history,
GET /health. Every endpoint except login and health needs a bearer token; the user and role are
always loaded from the server-side user table.

/chat event stream (text/event-stream), each `data:` is JSON and carries the request_id:
  start         {session_id}
  activity      {type, data, ts}      node, agent_state, tool_call, retrieval, RLM, memory, validation
  answer_chunk  {text}                the VALIDATED answer, in pieces (sent only after validation)
  final         {outcome, route, coverage, citations, research, validation, errors}
  error         {message}             safe message; the stream still ends cleanly
"""
from __future__ import annotations

import json
import re
import uuid
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app.api.auth import create_token, current_user
from app.api.ratelimit import TokenBucketLimiter
from app.core.config import get_settings
from app.core.llm import LLMClient
from app.core.logging import configure_logging, get_logger, log_event
from app.graph.runner import get_history, stream_turn, thread_owner
from app.security.access import User
from app.security.users import ROLE_DESCRIPTIONS, ROLE_TOOLS, AuthenticationError, authenticate, can_research
from app.tools.gateway import ToolGateway, gateway as default_gateway

logger = get_logger("api")
SESSION_ID = r"^[A-Za-z0-9_-]{1,64}$"


@dataclass
class Services:
    """Swappable dependencies (tests inject a fake LLM and gateway)."""

    gateway: ToolGateway
    limiter: TokenBucketLimiter
    checkpoint_path: Path
    llm: LLMClient | None = None  # None -> the runner builds the configured client


class LoginRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")  # a client-supplied "role" is silently ignored
    username: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=256)


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")  # role/user fields from the client are ignored
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, pattern=SESSION_ID)


def _sse(event: str, data: dict[str, Any], seq: int) -> str:
    return f"event: {event}\nid: {seq}\ndata: {json.dumps(data, default=str)}\n\n"


def _chunks(text: str, size: int = 60) -> list[str]:
    """Split on word boundaries so the UI can render the answer progressively."""
    out, current = [], ""
    for word in re.split(r"(\s+)", text):
        if len(current) + len(word) > size and current:
            out.append(current)
            current = ""
        current += word
    return out + ([current] if current else [])


def create_app(services: Services | None = None) -> FastAPI:
    s = get_settings()
    app = FastAPI(title="Enterprise Assistant API", version="0.5")
    app.state.services = services or Services(
        gateway=default_gateway, limiter=TokenBucketLimiter(s.rate_capacity, s.rate_refill_per_s),
        checkpoint_path=s.checkpoint_path)

    def svc() -> Services:
        return app.state.services

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/auth/login")
    async def auth_login(body: LoginRequest) -> dict[str, Any]:
        try:
            user = authenticate(body.username, body.password)
        except AuthenticationError:
            raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Incorrect username or password.") from None
        token, ttl = create_token(body.username, user)
        log_event(logger, "auth.login", user_id=user.user_id, role=user.role)
        return {"access_token": token, "token_type": "bearer", "expires_in": ttl,
                "user_id": user.user_id, "role": user.role}

    @app.get("/me")
    async def me(user: User = Depends(current_user)) -> dict[str, Any]:
        return {"user_id": user.user_id, "role": user.role, "can": ROLE_DESCRIPTIONS.get(user.role, ""),
                "tools": sorted(ROLE_TOOLS.get(user.role, [])), "research": can_research(user),
                "rate_tokens_left": svc().limiter.remaining(user.user_id)}

    @app.get("/audit")
    async def audit_log(limit: int = 50, user: User = Depends(current_user)) -> dict[str, Any]:
        """Admin only, enforced by the tool gateway (the same check agents go through)."""
        result = await svc().gateway.call("view_audit_log", {"limit": max(1, min(limit, 200))}, user)
        if result.status == "denied":
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Only administrators can view the audit log.")
        if not result.ok:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The audit log is unavailable.")
        return result.data or {}

    @app.get("/sessions/{session_id}/history")
    async def history(session_id: str, user: User = Depends(current_user)) -> dict[str, Any]:
        if not re.match(SESSION_ID, session_id):
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found.")
        messages = await get_history(user, session_id, svc().checkpoint_path)
        if messages is None:  # missing OR another user's: same answer, so ids can't be probed
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found.")
        return {"session_id": session_id, "messages": messages}

    @app.post("/chat")
    async def chat(body: ChatRequest, request: Request, user: User = Depends(current_user)):
        services = svc()
        request_id = uuid.uuid4().hex[:12]
        allowed, retry_after = services.limiter.try_consume(user.user_id, 1)
        if not allowed:
            log_event(logger, "ratelimit.denied", user_id=user.user_id, retry_after=round(retry_after, 1))
            return JSONResponse(
                {"detail": f"You're sending requests too quickly. Please wait {int(retry_after) + 1} seconds."},
                status_code=status.HTTP_429_TOO_MANY_REQUESTS, headers={"Retry-After": str(int(retry_after) + 1)})
        session_id = body.session_id or uuid.uuid4().hex
        owner = await thread_owner(session_id, services.checkpoint_path)
        if owner is not None and owner != user.user_id:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Session not found.")
        log_event(logger, "chat.start", request_id=request_id, user_id=user.user_id, role=user.role)
        return StreamingResponse(_stream(services, user, session_id, body.message, request_id),
                                 media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Request-ID": request_id})

    return app


def _charge(services: Services, user: User) -> Callable[[float], bool]:
    return lambda cost: services.limiter.try_consume(user.user_id, cost)[0]


async def _stream(services: Services, user: User, session_id: str, message: str,
                  request_id: str) -> AsyncIterator[str]:
    seq = 0

    def nxt() -> int:
        nonlocal seq
        seq += 1
        return seq

    yield _sse("start", {"request_id": request_id, "session_id": session_id}, nxt())
    final: dict[str, Any] = {}
    try:
        async for event in stream_turn(user, session_id, message, llm=services.llm, gateway=services.gateway,
                                       checkpoint_path=services.checkpoint_path, request_id=request_id,
                                       charge_extra=_charge(services, user)):
            if event.type == "answer":
                final = event.data
            else:
                yield _sse("activity", {"request_id": request_id, **event.to_dict()}, nxt())
    except Exception as exc:  # noqa: BLE001 - never leak internals; never break the stream
        log_event(logger, "chat.failed", 40, request_id=request_id, error=type(exc).__name__)
        yield _sse("error", {"request_id": request_id,
                             "message": "Something went wrong while answering. Please try again."}, nxt())
        return
    for piece in _chunks(final.get("answer", "")):
        yield _sse("answer_chunk", {"request_id": request_id, "text": piece}, nxt())
    meta = {k: v for k, v in final.items() if k != "answer"}
    yield _sse("final", {"request_id": request_id, "session_id": session_id, **meta}, nxt())


configure_logging()
app = create_app()
