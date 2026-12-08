"""deal_research_workflow's MCP server — a thin entrypoint.

The reusable framework (registry -> MCP server, stdio + HTTP transports)
lives in the shared ``claude_enterprise_utils`` library. This module just
wires *our* read-only registry to it. See ``README.md`` in this package.
"""
from __future__ import annotations

from claude_enterprise_utils.mcp import build_server
from claude_enterprise_utils.mcp import build_http_app as _build_http_app
from claude_enterprise_utils.mcp import oauth_config_from_env
from claude_enterprise_utils.mcp import run_stdio as _run_stdio
from claude_enterprise_utils.scrubber import make_response_filter

SERVER_NAME = "deal-research-workflow"


def build_default_server():
    """Build the MCP server from our tool registry: Todd's read-only
    Slack/dossier tools, two DealCloud-write tools (draft_research_activity /
    create_research_activity), the modeling-session tools
    (get_modeling_session_options / start_modeling_session — ALWAYS the
    first step of any scenario-agent conversation, see
    chat_modeling_session_tools.py), the interactive strategy-agreement
    agent's tools (list_org_recent_documents / get_company_strategy_context /
    save_strategy_draft / finalize_strategy_agreement), the interactive
    base-value agent's tools (get_base_value_context / set_base_value), and
    the interactive eventuality-mapping agent's tools
    (get_eventuality_context / set_strategy_eventualities), and the
    plain-English rewrite tool (rewrite_via_openai) — none of which
    exist on slack_registry itself, so Todd's Slack bot never gains write
    access, scenario-agent exposure, or an outbound path to OpenAI. See
    chat_mcp_tools.py, chat_modeling_session_tools.py,
    chat_scenario_tools.py, chat_base_value_tools.py,
    chat_eventuality_tools.py, and chat_rewrite_tools.py.

    Every tool's text output is run through the PII scrubber, which masks
    high-harm structured identifiers (SSNs, bank/account/routing numbers,
    payment cards, IBANs, tax IDs) that could appear in a document body or
    email snippet. Business contact names/emails are intentionally NOT
    redacted — they're the product of the dossier tools. On Team plans
    (no audit logs) this scrubber is the primary technical control.

    Note the direction: ``response_filter`` only sees text coming BACK
    from a tool. ``rewrite_via_openai`` sends text OUT to OpenAI, so
    the filter would mask an identifier only after the third party had
    already received it — that tool scrubs its own input instead. Any
    future tool with third-party egress must do the same.

    Imported lazily so that merely importing this module (e.g. for a
    quick CLI ``--help``) doesn't force a settings load / DB pool
    creation.
    """
    from ..services.chat_mcp_tools import mcp_registry
    from ..services import chat_modeling_session_tools  # noqa: F401 -- registers onto mcp_registry
    from ..services import chat_scenario_tools  # noqa: F401 -- registers onto mcp_registry
    from ..services import chat_base_value_tools  # noqa: F401 -- registers onto mcp_registry
    from ..services import chat_eventuality_tools  # noqa: F401 -- registers onto mcp_registry
    from ..services import chat_simulation_tools  # noqa: F401 -- registers onto mcp_registry
    from ..services import chat_rewrite_tools  # noqa: F401 -- registers onto mcp_registry
    from ..services import chat_nda_mcp_tools  # noqa: F401 -- registers onto mcp_registry
    from ..services import chat_my_mail_tools  # noqa: F401 -- registers onto mcp_registry (caller's own mailbox)

    kwargs = {}
    # Usage log (logs.ai_tool_call). Guarded so an older pinned
    # claude_enterprise_utils without the hook still starts.
    import inspect
    if "on_tool_call" in inspect.signature(build_server).parameters:
        from ..services.usage_log import mcp_on_tool_call
        kwargs["on_tool_call"] = mcp_on_tool_call
    return build_server(
        mcp_registry, SERVER_NAME, response_filter=make_response_filter(),
        **kwargs,
    )


async def run_stdio() -> None:
    """Serve over stdio (Claude Code / local clients)."""
    await _run_stdio(build_default_server())


def build_http_app(json_response: bool = True):
    """Starlette ASGI app exposing the server over streamable HTTP.

    Auth posture is chosen from the environment, in priority order:
      1. **Broker** — if MCP_ENTRA_CLIENT_ID/SECRET (+ MCP_PUBLIC_URL +
         tenant) are set, run as our own OAuth Authorization Server that
         federates sign-in to Entra (the posture that works with Claude's
         custom-connector flow). Tokens + clients persist in Neon.
      2. **Resource Server** — if MCP_OAUTH_* are set, validate
         Entra-issued JWTs directly (works only where the client doesn't
         send an RFC 8707 resource indicator).
      3. **Bearer / open** — interim MCP_BEARER_TOKEN gate (or open dev).
    """
    from claude_enterprise_utils.broker import (
        broker_config_from_env,
        build_broker_http_app,
    )

    broker_cfg = broker_config_from_env()
    if broker_cfg is not None:
        return build_broker_http_app(build_default_server(), broker_cfg)

    return _build_http_app(
        build_default_server(),
        json_response=json_response,
        auth=oauth_config_from_env(),
    )
