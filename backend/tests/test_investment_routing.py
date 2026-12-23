"""Money questions must be routed to get_org_investment_summary (task a0710026
fix 5). On 2026-12-17 Claude answered "how much have we invested in Moove?"
from DealCloud money fields and got about half the real figure. The MCP
connector has no server instructions, so tool descriptions are the only
routing signal Claude sees; Todd also gets its system prompt."""

import os

os.environ.setdefault("DATABASE_URL", "postgresql://unused")

import pytest

from app.services.chat_mcp_tools import mcp_registry
from app.services.chat_slack.orchestrator import SYSTEM_PROMPT
from app.services.chat_slack.tools import slack_registry

TARGET = "get_org_investment_summary"
# The entry point Claude starts from, the org tools that answer "do we hold
# it", and every tool that returns DealCloud deal money fields.
ROUTING_TOOLS = ["find_organizations", "get_org_portfolio_status",
                 "get_org_dossier", "deal_underlying_companies",
                 "list_funds", "get_fund_status"]


def _desc(registry, name):
    return next(t["description"] for t in registry.as_anthropic_tools()
                if t["name"] == name)


@pytest.mark.parametrize("name", ROUTING_TOOLS)
def test_tool_description_routes_money_questions(name):
    assert TARGET in _desc(slack_registry, name)


@pytest.mark.parametrize("name", ROUTING_TOOLS + [TARGET])
def test_mcp_connector_exposes_routing(name):
    assert name in mcp_registry.names()
    assert TARGET in _desc(mcp_registry, name) or name == TARGET


def test_target_says_not_to_use_dealcloud_money_fields():
    assert "Never replace these figures with DealCloud" in _desc(slack_registry, TARGET)


def test_todd_lists_the_tool_and_the_rule():
    assert f"`{TARGET}(org_ids)`" in SYSTEM_PROMPT
    assert "never DealCloud money fields" in SYSTEM_PROMPT
