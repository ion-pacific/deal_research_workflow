"""MCP versions of the NDA analyzer tools (see chat_nda_tools.py).

Both are MCP_REIMPLEMENTED in chat_mcp_tools: same logic, but
  * no uploaded_file_* inputs -- an MCP caller has no Slack conversation to
    scope a file lookup to (a name lookup would search every channel);
    claude.ai attachments are passed as nda_text instead;
  * create_nda_redline returns a sign-in-protected download link (dce,
    24h) instead of posting into a Slack channel the caller doesn't have.
"""
from __future__ import annotations

from .chat_lib import ToolResult
from .chat_mcp_tools import mcp_registry
from .chat_nda_tools import ANALYZE_DESC, NdaRedlineInput, NdaSourceInput, _summary, run_analyze, run_redline


@mcp_registry.tool("analyze_nda", ANALYZE_DESC, NdaSourceInput)
def analyze_nda_mcp(inp: NdaSourceInput, ctx: dict) -> ToolResult:
    return run_analyze(inp, ctx)


@mcp_registry.tool(
    "create_nda_redline",
    ("Produce the NDA with the AGREED edits as Word tracked changes (author 'Ion Pacific') and return a "
     "download link (Ion Pacific sign-in required, expires in 24h) -- give the user the link. Same source "
     "as analyze_nda; with a SharePoint .docx the original file is redlined, otherwise a new .docx is built "
     "from the text. Only call after the user agreed to the edits. Reports any edit whose text couldn't be "
     "found, so you can fix and retry."),
    NdaRedlineInput,
)
def create_nda_redline_mcp(inp: NdaRedlineInput, ctx: dict) -> ToolResult:
    res, err = run_redline(inp, ctx)
    if err:
        return ToolResult(output={"ok": False, "error": err})
    return ToolResult(output={"ok": True, **_summary(res), "download_url": res["download_url"],
                              "download_expires": res["expires_at"]})
