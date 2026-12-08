"""Per-user mailbox MCP tools: caller gate, waiting logic, safe draft bodies,
and the Graph calls each tool makes (against a mock Graph)."""

import json
import os
from datetime import datetime, timezone

os.environ.setdefault("DATABASE_URL", "postgresql://unused")

import httpx
import pytest

from app.services import chat_my_mail_tools as mm

ME = "ady@ionpacific.com"
CTX = {"identity": {"email": "Ady@ionpacific.com"}, "access_token": "ours-1"}


@pytest.fixture(autouse=True)
def _pilot(monkeypatch):
    monkeypatch.setattr(mm.settings, "my_mail_allowed_users", "ady@ionpacific.com, gili@ionpacific.com", raising=False)


def _mock_graph(monkeypatch, handler):
    calls = []
    monkeypatch.setattr(mm, "_graph_token", lambda ctx: "graph-tok")

    def init(self, token):
        def h(req):
            calls.append(req)
            assert req.headers["Authorization"] == "Bearer graph-tok"
            return handler(req)
        self.c = httpx.Client(transport=httpx.MockTransport(h), headers={"Authorization": f"Bearer {token}"})
    monkeypatch.setattr(mm._Graph, "__init__", init)
    return calls


# ---- caller gate -------------------------------------------------------------

def test_no_broker_caller_is_refused_before_any_token(monkeypatch):
    monkeypatch.setattr(mm, "_graph_token", lambda ctx: pytest.fail("token minted"))
    out = mm.get_my_mail_digest(mm.DigestInput(), {}).output
    assert out["ok"] is False and out["error"] == "not_signed_in"


def test_user_outside_pilot_is_refused(monkeypatch):
    monkeypatch.setattr(mm, "_graph_token", lambda ctx: pytest.fail("token minted"))
    ctx = {"identity": {"email": "someone@ionpacific.com"}, "access_token": "x"}
    out = mm.mark_my_mail_read(mm.MarkReadInput(message_ids=["AAA"]), ctx).output
    assert out["error"] == "not_in_pilot"


def test_empty_allow_list_means_nobody(monkeypatch):
    monkeypatch.setattr(mm.settings, "my_mail_allowed_users", "", raising=False)
    monkeypatch.setattr(mm, "_graph_token", lambda ctx: pytest.fail("token minted"))
    assert mm.get_my_mail_digest(mm.DigestInput(), CTX).output["error"] == "not_in_pilot"


# ---- pure logic ----------------------------------------------------------------

def _m(id, conv, frm, to, when, field="receivedDateTime"):
    return {"id": id, "conversationId": conv, "subject": "s",
            "from": {"emailAddress": {"address": frm}},
            "toRecipients": [{"emailAddress": {"address": t}} for t in to],
            field: when, "bodyPreview": "p"}


def test_compute_waiting():
    now = datetime(2026, 12, 8, 12, tzinfo=timezone.utc)
    inbound = [
        _m("a", "c1", "kevin@x.com", [ME], "2026-12-08T08:00:00Z"),   # unanswered -> awaiting_me
        _m("b", "c2", "lp@y.com", [ME], "2026-12-08T07:00:00Z"),      # I answered later
        _m("c", "c3", "list@z.com", ["all@ionpacific.com"], "2026-12-08T07:00:00Z"),  # not To me
        _m("d", "c4", "old@x.com", [ME], "2026-12-01T07:00:00Z"),     # outside inbox window
    ]
    sent = [
        _m("s2", "c2", ME, ["lp@y.com"], "2026-12-08T09:00:00Z", "sentDateTime"),
        _m("s5", "c5", ME, ["vendor@v.com"], "2026-12-03T09:00:00Z", "sentDateTime"),  # no answer
    ]
    me_wait, others = mm.compute_waiting(inbound, sent, ME, "2026-12-07T12:00:00Z", now)
    assert [d["id"] for d in me_wait] == ["a"]
    # I sent last in c5 and c2 with no answer since; oldest first
    assert [d["conversation_id"] for d in others] == ["c5", "c2"]
    assert others[0]["days_since_sent"] == 5 and others[0]["last_message_id"] == "s5"


def test_draft_body_is_escaped_text():
    out = mm.body_text_to_html('Hi <b>Kevin</b>,\n\n<a href="http://evil">click</a>\nthanks')
    assert "<b>" not in out and "<a " not in out
    assert out == ("<p>Hi &lt;b&gt;Kevin&lt;/b&gt;,</p>"
                   "<p>&lt;a href=&quot;http://evil&quot;&gt;click&lt;/a&gt;<br>thanks</p>")


# ---- Graph calls -----------------------------------------------------------------

def test_mark_read_patches_only_me_messages(monkeypatch):
    calls = _mock_graph(monkeypatch, lambda req: httpx.Response(200, json={}))
    out = mm.mark_my_mail_read(mm.MarkReadInput(message_ids=["AA/1=", "AA/1=", "BB"]), CTX).output
    assert out == {"ok": True, "marked_read": 2, "failed": [], "failed_count": 0}
    assert [c.method for c in calls] == ["PATCH", "PATCH"]
    assert all(c.url.path.startswith("/v1.0/me/messages/") for c in calls)
    assert calls[0].url.raw_path.endswith(b"/me/messages/AA%2F1%3D")
    assert json.loads(calls[0].content) == {"isRead": True}


def test_draft_reply_never_sends_and_escapes(monkeypatch):
    def h(req):
        p = req.url.path
        if req.method == "GET" and p.endswith("/me/messages/M1"):
            return httpx.Response(200, json={"id": "M1", "conversationId": "C1", "isDraft": False})
        if req.method == "GET" and p.endswith("/me/messages"):
            return httpx.Response(200, json={"value": [{"id": "M1", "isDraft": False}]})
        if req.method == "POST" and p.endswith("/M1/createReplyAll"):
            return httpx.Response(201, json={"id": "D1", "body": {"content": "<quoted>"}})
        if req.method == "PATCH" and p.endswith("/me/messages/D1"):
            return httpx.Response(200, json={"subject": "RE: s", "webLink": "https://outlook/D1",
                                             "toRecipients": [{"emailAddress": {"address": "kevin@x.com"}}]})
        return httpx.Response(404)
    calls = _mock_graph(monkeypatch, h)
    out = mm.create_my_reply_draft(
        mm.DraftInput(message_id="M1", body_text="Sounds good <script>", reply_all=True), CTX).output
    assert out["ok"] and out["sent"] is False and out["to"] == ["kevin@x.com"]
    assert not any("/send" in c.url.path for c in calls)
    body = json.loads(calls[-1].content)["body"]["content"]
    assert body.startswith("<p>Sounds good &lt;script&gt;</p>") and body.endswith("<quoted>")


def test_draft_refused_when_one_exists(monkeypatch):
    def h(req):
        if req.method == "GET" and req.url.path.endswith("/me/messages/M1"):
            return httpx.Response(200, json={"id": "M1", "conversationId": "C1", "isDraft": False})
        if req.method == "GET":
            return httpx.Response(200, json={"value": [{"id": "D0", "isDraft": True, "webLink": "L"}]})
        return pytest.fail(f"unexpected {req.method} {req.url}")
    _mock_graph(monkeypatch, h)
    out = mm.create_my_reply_draft(mm.DraftInput(message_id="M1", body_text="x"), CTX).output
    assert out["error"] == "draft_exists" and out["web_link"] == "L"


def test_tools_registered_on_mcp_registry_only():
    from app.services.chat_mcp_tools import mcp_registry
    from app.services.chat_slack.tools import slack_registry
    names = {"get_my_mail_digest", "read_my_mail_thread", "mark_my_mail_read", "create_my_reply_draft"}
    mcp_names = {t["name"] for t in mcp_registry.as_anthropic_tools()}
    slack_names = {t["name"] for t in slack_registry.as_anthropic_tools()}
    assert names <= mcp_names
    assert not names & slack_names


def test_domain_entry_admits_domain_only(monkeypatch):
    allowed = {"@ionpacific.com", "partner@other.com"}
    assert mm._is_allowed("anyone@ionpacific.com", allowed)
    assert mm._is_allowed("partner@other.com", allowed)
    assert not mm._is_allowed("x@other.com", allowed)
    assert not mm._is_allowed("x@evil-ionpacific.com", allowed)
    assert not mm._is_allowed("x@ionpacific.com.evil.com", allowed)
    assert not mm._is_allowed("guest_x.com#ext#@ionpacific.onmicrosoft.com", allowed)
    assert not mm._is_allowed("@ionpacific.com", allowed)


def test_domain_allow_list_via_settings(monkeypatch):
    monkeypatch.setattr(mm.settings, "my_mail_allowed_users", "@ionpacific.com", raising=False)
    ctx = {"identity": {"email": "New.Person@IonPacific.com"}, "access_token": "x"}
    assert mm._caller_email(ctx) == "new.person@ionpacific.com"
