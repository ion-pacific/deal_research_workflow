"""AI tool usage log -> Neon ``logs`` schema (migration 007).

Records WHO used which AI surface, WHICH tool, WHEN, and whether it worked:

* ``mcp``  -- Ion Deal Research connector calls (via the claude_enterprise_utils
  ``on_tool_call`` hook; the OAuth broker supplies the caller's Entra identity)
* ``todd`` -- Todd the Walrus in Slack
* ``web``  -- the deal-research web chat

Tool arguments and outputs are NEVER recorded: they can carry sensitive text
(search terms, document bodies, email snippets). A usage log only needs
who / what / when / ok.

Logging must never break or slow a tool: every writer swallows its own
errors (logged as a warning) and the callers run it off the event loop.
Kill switch: USAGE_LOG_DISABLED=1.
"""
from __future__ import annotations

import logging
import os
from typing import Any

from ..db import get_conn
from .chat_lib.loop import set_usage_hooks

log = logging.getLogger(__name__)

_SERVICE = os.getenv("RENDER_SERVICE_NAME") or None


def _disabled() -> bool:
    return os.getenv("USAGE_LOG_DISABLED", "").strip() in ("1", "true", "yes")


def _insert(sql: str, params: tuple) -> None:
    if _disabled():
        return
    try:
        with get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(sql, params)
    except Exception:  # noqa: BLE001 -- a usage log must never break a tool
        log.warning("usage_log: insert failed", exc_info=True)


def _clip(text: str | None, n: int = 500) -> str | None:
    return text[:n] if text else None


def record_tool_call(
    *,
    surface: str,
    tool_name: str,
    ok: bool,
    duration_ms: int | None = None,
    user_email: str | None = None,
    user_name: str | None = None,
    error: str | None = None,
    client_name: str | None = None,
    conversation_ref: str | None = None,
) -> None:
    _insert(
        """
        INSERT INTO logs.ai_tool_call
            (surface, user_email, user_name, tool_name, ok, duration_ms,
             error, client_name, conversation_ref, service)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (surface, user_email, user_name, tool_name, ok, duration_ms,
         _clip(error), client_name, conversation_ref, _SERVICE),
    )


def record_turn(
    *,
    surface: str,
    ok: bool,
    duration_ms: int | None,
    tool_calls: int,
    user_email: str | None = None,
    error: str | None = None,
    conversation_ref: str | None = None,
) -> None:
    _insert(
        """
        INSERT INTO logs.ai_chat_turn
            (surface, user_email, ok, duration_ms, tool_calls, error,
             conversation_ref, service)
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
        """,
        (surface, user_email, ok, duration_ms, tool_calls, _clip(error),
         conversation_ref, _SERVICE),
    )


# ---- MCP (claude_enterprise_utils on_tool_call hook) -----------------------

def mcp_on_tool_call(event: Any) -> None:
    """Hook for claude_enterprise_utils.mcp.build_server(on_tool_call=...).
    ``event`` is a ToolCallEvent; identity comes from the broker's token."""
    identity = getattr(event, "identity", None) or {}
    email = (identity.get("email") or identity.get("preferred_username")
             or identity.get("upn"))
    record_tool_call(
        surface="mcp",
        tool_name=event.tool_name,
        ok=event.ok,
        duration_ms=event.duration_ms,
        user_email=email.lower() if isinstance(email, str) else None,
        user_name=identity.get("name"),
        error=event.error,
        client_name=getattr(event, "client_name", None),
    )


# ---- Todd + web chat (chat_lib loop hooks) ---------------------------------

def _ctx_user(ctx: dict) -> str | None:
    # Todd: ctx["user_email"] (str). Web chat: ctx["user"] (auth.UserCtx).
    user = ctx.get("user_email") or ctx.get("user")
    if user is not None and not isinstance(user, str):
        user = getattr(user, "email", None)
    return user.lower() if isinstance(user, str) and user else None


def _ctx_conv(ctx: dict) -> str | None:
    ref = ctx.get("conversation_ref") or ctx.get("session_id")
    return str(ref) if ref else None


def _chat_tool_hook(ctx: dict, tool_name: str, ok: bool,
                    duration_ms: int, error: str | None) -> None:
    record_tool_call(
        surface=ctx.get("surface") or "web",
        tool_name=tool_name, ok=ok, duration_ms=duration_ms,
        user_email=_ctx_user(ctx), error=error,
        conversation_ref=_ctx_conv(ctx),
    )


def _chat_turn_hook(ctx: dict, ok: bool, duration_ms: int,
                    tool_calls: int, error: str | None) -> None:
    record_turn(
        surface=ctx.get("surface") or "web",
        ok=ok, duration_ms=duration_ms, tool_calls=tool_calls,
        user_email=_ctx_user(ctx), error=error,
        conversation_ref=_ctx_conv(ctx),
    )


def install() -> None:
    """Register the chat_lib hooks. Idempotent; call at import time from the
    Todd and web-chat orchestrators."""
    set_usage_hooks(on_tool_call=_chat_tool_hook, on_turn=_chat_turn_hook)
