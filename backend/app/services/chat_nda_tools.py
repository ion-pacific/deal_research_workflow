"""NDA analyzer tools: analyze_nda + create_nda_redline (memory: nda_analyzer).

Slack (Todd) versions live here, on slack_registry. They also accept a file
someone dropped into the Slack conversation. The MCP versions
(chat_nda_mcp_tools.py) take the same inputs minus the Slack-upload fields
(an MCP caller has no conversation to scope a file lookup to -- same reason
read_uploaded_file is withheld there), and return a download link instead of
posting the .docx into a channel.

Heavy lifting is in dce: term extraction with the playbook's own schema
(/internal/nda/extract-terms) and the tracked-change redline
(/internal/nda/redline). The comparison against signed NDAs is
services/nda_analyzer.py.
"""
from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from .chat_lib import ToolResult
from .chat_slack.tools import slack_registry
from .document_body import _resolve_document_id
from .nda_analyzer import NdaError, analyze, dce_post, file_source


class NdaSourceInput(BaseModel):
    document_id: Optional[int] = Field(
        None, description="dealcloud.document.id of the NDA on SharePoint (from search_documents / "
                          "find_documents_by_name). Preferred when the NDA is on SharePoint.")
    document_name: Optional[str] = Field(
        None, description="Partial SharePoint filename; the most recently modified match is used.")
    web_url: Optional[str] = Field(None, description="The NDA's SharePoint web_url.")
    nda_text: Optional[str] = Field(
        None, max_length=200_000,
        description="The NDA's full text, when the user pasted it or attached it to this chat. Paste it "
                    "in full, unedited. (A redline from text comes back as a new .docx; with a SharePoint "
                    ".docx the redline is applied to the original file.)")


class SlackNdaSourceInput(NdaSourceInput):
    uploaded_file_id: Optional[str] = Field(
        None, description="Slack file id of an NDA uploaded to this conversation (see list_uploaded_files). "
                          "Preferred over nda_text for uploads: the redline is then applied to the original .docx.")
    uploaded_file_name: Optional[str] = Field(None, description="Partial name of a file uploaded to this conversation.")


class Edit(BaseModel):
    find: Optional[str] = Field(
        None, description="Exact text copied from the NDA, within ONE paragraph, to replace. Include enough "
                          "words to be unique. Quotes/whitespace differences are tolerated; anything else must match.")
    replace: Optional[str] = Field(None, description="Replacement for `find`; empty string deletes it.")
    insert_after: Optional[str] = Field(
        None, description="Exact text in the paragraph AFTER which a new paragraph is added (e.g. a new carve-out).")
    text: Optional[str] = Field(None, description="The new paragraph, with insert_after.")


class _RedlineFields(BaseModel):
    edits: list[Edit] = Field(..., min_length=1, max_length=60,
                              description="The edits the user AGREED to, in document order.")


class NdaRedlineInput(NdaSourceInput, _RedlineFields):
    pass


class SlackNdaRedlineInput(SlackNdaSourceInput, _RedlineFields):
    pass


ANALYZE_DESC = (
    "Review an NDA someone sent Ion against the ~840 NDAs Ion has actually signed and the redlines Ion "
    "made in past negotiations. Extracts the NDA's key terms and returns flags (e.g. confidentiality term "
    "longer than our usual 24 months, a non-compete or standstill we almost never accept, missing "
    "portfolio-company or retention carve-outs, unusual governing law, Representatives that leave out our "
    "investors/LPs), each with the norm, Ion's track record on that point (how often we asked and how often "
    "it was accepted), wording from signed NDAs and from Ion's template, plus Ion's standard asks to check "
    "by eye. Give exactly one source. Takes ~30-60s. Then: walk the user through the flags, propose concrete "
    "edits, and only after they agree call create_nda_redline."
)
REDLINE_DESC_SLACK = (
    "Produce the NDA with the AGREED edits as Word tracked changes (author 'Ion Pacific') and post the .docx "
    "in this Slack thread. Same source as analyze_nda. Only call after the user agreed to the edits. Reports "
    "any edit whose text couldn't be found, so you can fix and retry."
)


def resolve_source(inp: NdaSourceInput, ctx: Optional[dict] = None) -> tuple[dict, Optional[str]]:
    """-> (dce source dict, error). Slack uploads are re-downloaded so dce gets the original bytes."""
    up_id = getattr(inp, "uploaded_file_id", None)
    up_name = getattr(inp, "uploaded_file_name", None)
    if up_id or up_name:
        return _slack_upload_source(up_id, up_name, ctx or {})
    if inp.document_id or inp.document_name or inp.web_url:
        did = _resolve_document_id(inp.document_id, inp.document_name, inp.web_url)
        if did is None:
            return {}, "No SharePoint document matched that id / name / link."
        return {"document_id": did}, None
    if inp.nda_text and inp.nda_text.strip():
        return {"text": inp.nda_text}, None
    return {}, "Give the NDA: a SharePoint document, an uploaded file, or its text."


def _slack_upload_source(file_id, name, ctx) -> tuple[dict, Optional[str]]:
    from ..slack.client import client as slack_client
    from .chat_slack.uploads import UploadError, _download_to_temp, _unlink, lookup_uploaded_file

    if not ctx.get("channel_id"):
        return {}, "No Slack conversation context, so I can't look up uploaded files."
    row = lookup_uploaded_file(slack_file_id=file_id, name=name,
                               team_id=ctx.get("team_id"), channel_id=ctx.get("channel_id"))
    if row is None:
        return {}, f"No uploaded file matching {file_id or name!r} in this conversation."
    if slack_client is None:
        return {}, "Slack isn't configured on this deployment."
    try:
        info = slack_client.files_info(file=row["slack_file_id"]).data["file"]
        url = info.get("url_private_download") or info.get("url_private")
        path, _ = _download_to_temp(url, 30 * 1024 * 1024)
    except UploadError as e:
        return {}, str(e)
    except Exception as e:  # noqa: BLE001
        return {}, f"Couldn't re-download {row['name']} from Slack: {e}"
    try:
        with open(path, "rb") as f:
            return file_source(f.read(), row["name"]), None
    finally:
        _unlink(path)


def run_analyze(inp: NdaSourceInput, ctx: Optional[dict]) -> ToolResult:
    src, err = resolve_source(inp, ctx)
    if err:
        return ToolResult(output={"ok": False, "error": err})
    try:
        return ToolResult(output=analyze(src))
    except NdaError as e:
        return ToolResult(output={"ok": False, "error": str(e)})


def run_redline(inp, ctx: Optional[dict]) -> tuple[Optional[dict], Optional[str]]:
    src, err = resolve_source(inp, ctx)
    if err:
        return None, err
    try:
        res = dce_post("/internal/nda/redline", {
            **src, "edits": [e.model_dump(exclude_none=True) for e in inp.edits],
            "requested_by": (ctx or {}).get("user_email")})
    except NdaError as e:
        return None, str(e)
    if not res.get("ok"):
        return None, res.get("error") or "redline failed"
    return res, None


def _summary(res: dict) -> dict:
    failed = [r for r in res["results"] if not r["ok"]]
    return {"filename": res["filename"], "applied": res["applied"], "failed": res["failed"],
            "failed_edits": failed,
            "edited_original_docx": res["edited_original_docx"],
            "note": None if res["edited_original_docx"] else
                    "The source wasn't a .docx, so this is a new Word document rebuilt from the text, "
                    "with the edits tracked. Formatting won't match the original."}


@slack_registry.tool("analyze_nda", ANALYZE_DESC, SlackNdaSourceInput)
def analyze_nda(inp: SlackNdaSourceInput, ctx: dict) -> ToolResult:
    return run_analyze(inp, ctx)


@slack_registry.tool("create_nda_redline", REDLINE_DESC_SLACK, SlackNdaRedlineInput)
def create_nda_redline(inp: SlackNdaRedlineInput, ctx: dict) -> ToolResult:
    import base64

    from .chat_slack.spreadsheet import upload_to_slack

    res, err = run_redline(inp, ctx)
    if err:
        return ToolResult(output={"ok": False, "error": err})
    out = _summary(res)
    up = upload_to_slack(content=base64.b64decode(res["docx_b64"]), filename=res["filename"],
                         channel_id=ctx.get("channel_id") or "", thread_ts=ctx.get("thread_ts"),
                         title=res["filename"])
    if up.get("ok"):
        out.update(ok=True, posted_to_slack=True, permalink=up.get("permalink"))
    else:  # still give them the file
        out.update(ok=True, posted_to_slack=False, slack_error=up.get("error"),
                   download_url=res["download_url"], download_expires=res["expires_at"])
    return ToolResult(output=out)


# Exposed for chat_nda_mcp_tools.
__all__ = ["NdaSourceInput", "NdaRedlineInput", "ANALYZE_DESC", "run_analyze", "run_redline", "_summary"]
