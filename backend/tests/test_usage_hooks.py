"""chat_lib usage hooks: every tool call and every turn is reported, with
the turn ctx but never tool inputs; a broken hook never breaks a turn."""

import asyncio
from types import SimpleNamespace

import os

os.environ.setdefault("DATABASE_URL", "postgresql://unused")

from pydantic import BaseModel

from app.services.chat_lib import Tool, ToolRegistry, ToolResult, run_chat_turn
from app.services.chat_lib import loop as chat_loop


class _In(BaseModel):
    q: str


class _Block(SimpleNamespace):
    def model_dump(self, **_):
        return {k: v for k, v in vars(self).items()}


class _Stream:
    def __init__(self, msg):
        self._msg = msg

    async def __aenter__(self):
        return self

    async def __aexit__(self, *a):
        return False

    def __aiter__(self):
        return self

    async def __anext__(self):
        raise StopAsyncIteration

    async def get_final_message(self):
        return self._msg


class _Client:
    """Scripted model: first asks for tools, then ends the turn."""

    def __init__(self, turns):
        self._turns = list(turns)
        self.messages = self

    def stream(self, **_):
        return _Stream(self._turns.pop(0))


_USAGE = SimpleNamespace(input_tokens=1, output_tokens=1,
                         cache_creation_input_tokens=0, cache_read_input_tokens=0)


def _msg(stop, blocks):
    return SimpleNamespace(id="m", stop_reason=stop, model="x", usage=_USAGE,
                           content=blocks)


def _tool_use(i, name):
    return _Block(type="tool_use", id=f"t{i}", name=name, input={"q": "secret"})


def _good(inp, ctx) -> ToolResult:
    return ToolResult(output={"ok": True})


def _bad(inp, ctx) -> ToolResult:
    raise RuntimeError("db down")


def _registry():
    reg = ToolRegistry()
    reg.register(Tool(name="good", description="ok", input_model=_In,
                      handler=_good))

    reg.register(Tool(name="bad", description="fails", input_model=_In,
                      handler=_bad))
    return reg


async def _noop(ev):
    return None


def _run(client, ctx):
    return asyncio.run(run_chat_turn(
        client=client, model="x", system="s", registry=_registry(),
        history=[], user_message="hi", ctx=ctx, on_event=_noop,
    ))


def test_hooks_report_tool_calls_and_turn():
    calls, turns = [], []
    chat_loop.set_usage_hooks(
        on_tool_call=lambda *a: calls.append(a),
        on_turn=lambda *a: turns.append(a),
    )
    try:
        client = _Client([
            _msg("tool_use", [_tool_use(1, "good"), _tool_use(2, "bad")]),
            _msg("end_turn", [_Block(type="text", text="done")]),
        ])
        ctx = {"surface": "todd", "user_email": "a@b.com"}
        _run(client, ctx)
    finally:
        chat_loop.set_usage_hooks()

    by_name = {c[1]: c for c in calls}
    assert set(by_name) == {"good", "bad"}
    assert by_name["good"][2] is True and by_name["good"][4] is None
    assert by_name["bad"][2] is False and "db down" in by_name["bad"][4]
    assert all(c[0] is ctx for c in calls)
    assert "secret" not in repr(calls)  # tool inputs are never reported
    assert len(turns) == 1
    _, ok, duration_ms, n_tools, error = turns[0]
    assert ok is True and n_tools == 2 and error is None and duration_ms >= 0


def test_max_iters_turn_is_reported_failed():
    turns = []
    chat_loop.set_usage_hooks(on_turn=lambda *a: turns.append(a))
    try:
        client = _Client([_msg("tool_use", [_tool_use(i, "good")])
                          for i in range(8)])
        _run(client, {"surface": "web"})
    finally:
        chat_loop.set_usage_hooks()
    assert turns[0][1] is False and turns[0][4] == "max_iters exceeded"


def test_broken_hook_never_breaks_the_turn():
    def boom(*a):
        raise RuntimeError("log table missing")

    chat_loop.set_usage_hooks(on_tool_call=boom, on_turn=boom)
    try:
        client = _Client([
            _msg("tool_use", [_tool_use(1, "good")]),
            _msg("end_turn", [_Block(type="text", text="done")]),
        ])
        out = _run(client, {})
    finally:
        chat_loop.set_usage_hooks()
    assert out[-1]["role"] == "assistant"


def test_usage_log_ctx_user_handles_web_userctx():
    from app.auth import UserCtx
    from app.services import usage_log
    assert usage_log._ctx_user({"user": UserCtx(email="X@Ion.com")}) == "x@ion.com"
    assert usage_log._ctx_user({"user_email": "Y@ion.com"}) == "y@ion.com"
    assert usage_log._ctx_user({}) is None
