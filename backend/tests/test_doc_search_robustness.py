"""Todd's document search on long legal docs (the 2026-12-15 "Todd froze"
incident): quote/line-break tolerant matching, searching inside given
documents, reading past the first window, and a partial answer instead of
nothing when the tool-call cap is hit."""

import asyncio
import os
import re

os.environ.setdefault("DATABASE_URL", "postgresql://unused")

from app.services import document_body as db_mod
from app.services.chat_lib import loop as chat_loop
from app.services.chat_slack import tools as slack_tools
from app.services.text_match import compile_tolerant, tolerant_pattern

from test_usage_hooks import _Block, _Client, _msg, _registry, _tool_use

LPA = (
    "Article I\n“Investment” means any investment made by the Partnership "
    "(including follow-on investments and Temporary Investments). \n"
    "“Temporary Investment” means, with respect to any Investment (whether "
    "in the \nform of debt or equity), the portion that is repaid – "
    "or otherwise recouped."
)


# ---- tolerant matching -----------------------------------------------------

def test_straight_quotes_match_curly_quotes():
    assert compile_tolerant('"Temporary Investment" means').search(LPA)


def test_space_matches_line_break_and_dash_styles():
    assert compile_tolerant("whether in the form of debt").search(LPA)
    assert compile_tolerant("repaid - or otherwise").search(LPA)


def test_still_literal_otherwise():
    # A plural that is not in the text still misses: tolerance is about
    # typesetting, not wording.
    assert not compile_tolerant('"Temporary Investments" means').search(LPA)
    # Regex metacharacters are literal.
    assert compile_tolerant("3.55").search("total 3.55bn")
    assert not compile_tolerant("3.55").search("total 3x55bn")
    assert compile_tolerant("(a) $1,000*").search("see (a) $1,000* here")


def test_pattern_is_valid_for_postgres_style_engines():
    # Every non-alphanumeric outside a character class is backslash-escaped
    # and no escape uses a letter (an ARE class shorthand), except \s.
    pat = tolerant_pattern('Section 3.1(d) "recallable"')
    stripped = re.sub(r"\[[^\]]*\]", "", pat).replace(r"\s+", "")
    assert not re.search(r"\\[A-Za-z0-9]", stripped)
    assert re.search(pat, 'section 3.1(d) “recallable”', re.I)


# ---- read_document: query + offset ------------------------------------------

def _fake_row(monkeypatch, body):
    monkeypatch.setattr(db_mod, "_read_cached_row", lambda doc_id: {
        "name": "LPA.pdf", "path": "/LPA.pdf", "web_url": "u",
        "modified_at": None, "body": body, "body_extraction_error": None,
    })


def test_query_finds_curly_quoted_definition(monkeypatch):
    _fake_row(monkeypatch, "x" * 50_000 + LPA)
    r = db_mod.get_document_body(document_id=1, query='"Temporary Investment"')
    assert r.error is None and "means, with respect to any" in r.body


def test_offset_reads_past_the_first_window(monkeypatch):
    body = "".join(str(i % 10) for i in range(45_000))
    _fake_row(monkeypatch, body)
    first = db_mod.get_document_body(document_id=1, max_chars=20_000)
    assert first.truncated and first.next_offset == 20_000
    out = db_mod.to_tool_output(first)
    assert out["next_offset"] == 20_000 and "offset=20000" in out["hint"]

    second = db_mod.get_document_body(document_id=1, max_chars=20_000,
                                      offset=first.next_offset)
    assert second.body == body[20_000:40_000] and second.next_offset == 40_000

    last = db_mod.get_document_body(document_id=1, max_chars=20_000,
                                    offset=40_000)
    assert last.body == body[40_000:] and last.next_offset is None
    assert not last.truncated and "hint" not in db_mod.to_tool_output(last)


def test_short_doc_has_no_hint(monkeypatch):
    _fake_row(monkeypatch, "short body")
    out = db_mod.to_tool_output(db_mod.get_document_body(document_id=1))
    assert out["body"] == "short body" and "next_offset" not in out


# ---- find_in_documents: document_ids scope ------------------------------------

def _capture_search(monkeypatch):
    seen = {}

    def fake(text, doc_ids=None):
        seen["doc_ids"] = doc_ids
        return [], {"total": len(doc_ids or [1]), "with_body": len(doc_ids or [1])}

    monkeypatch.setattr(slack_tools, "_find_text_in_bodies", fake)
    monkeypatch.setattr(slack_tools, "_missing_body_docs", lambda ids: [])
    return seen


def test_document_ids_scope_the_search(monkeypatch):
    seen = _capture_search(monkeypatch)
    out = slack_tools.find_in_documents(
        slack_tools.FindInDocumentsInput(text="recallable",
                                         document_ids=[102343, 102343]),
        {},
    ).output
    assert seen["doc_ids"] == [102343]
    assert "document 102343" in out and "SHORTER fragment" in out


def test_document_id_passed_as_job_id_gets_a_pointer(monkeypatch):
    from app.services import data_room_build

    def missing(job_id):
        raise ValueError(f"data_room_build_job {job_id} not found")

    monkeypatch.setattr(data_room_build, "get_build_job", missing)
    out = slack_tools.find_in_documents(
        slack_tools.FindInDocumentsInput(text="recallable", job_id=102343), {},
    ).output
    assert "document_ids=[102343]" in out


# ---- max_iters wrap-up ---------------------------------------------------------

class _RecordingClient(_Client):
    def __init__(self, turns):
        super().__init__(turns)
        self.requests = []

    def stream(self, **kw):
        self.requests.append(kw)
        return super().stream(**kw)


def _run(client, wrap_up, events, turns_log):
    async def on_event(ev):
        events.append(ev)

    chat_loop.set_usage_hooks(on_turn=lambda *a: turns_log.append(a))
    try:
        return asyncio.run(chat_loop.run_chat_turn(
            client=client, model="x", system="s", registry=_registry(),
            history=[], user_message="recycling in SC III?", ctx={},
            on_event=on_event, max_iters=2, wrap_up_on_max_iters=wrap_up,
        ))
    finally:
        chat_loop.set_usage_hooks()


def test_cap_hit_gives_a_partial_answer():
    client = _RecordingClient([
        _msg("tool_use", [_tool_use(1, "good")]),
        _msg("tool_use", [_tool_use(2, "good")]),
        _msg("end_turn", [_Block(type="text", text="Partial: found X.")]),
    ])
    events, turns = [], []
    msgs = _run(client, True, events, turns)

    wrap = client.requests[-1]
    assert wrap["tool_choice"] == {"type": "none"}
    note = wrap["messages"][-1]["content"][-1]
    assert note["type"] == "text" and "cannot call any more tools" in note["text"]
    assert wrap["messages"][-1]["content"][0]["type"] == "tool_result"

    assert msgs[-1] == {"role": "assistant",
                        "content": [{"type": "text", "text": "Partial: found X."}]}
    types = [e["type"] for e in events]
    assert "turn_failed" not in types and types[-1] == "turn_complete"
    assert turns[0][1] is False and "partial" in turns[0][4]


def test_wrap_up_failure_falls_back_to_turn_failed():
    client = _RecordingClient([
        _msg("tool_use", [_tool_use(1, "good")]),
        _msg("tool_use", [_tool_use(2, "good")]),
        # Model ignores tool_choice and returns only a tool call.
        _msg("tool_use", [_tool_use(3, "good")]),
    ])
    events, turns = [], []
    msgs = _run(client, True, events, turns)
    assert [e["type"] for e in events][-1] == "turn_failed"
    # Persisted shape is a plain max_iters failure: tool results, no note.
    assert all(b["type"] == "tool_result" for b in msgs[-1]["content"])
    assert turns[0][4] == "max_iters exceeded"


def test_wrap_up_is_off_by_default():
    client = _RecordingClient([
        _msg("tool_use", [_tool_use(1, "good")]),
        _msg("tool_use", [_tool_use(2, "good")]),
    ])
    events, turns = [], []
    _run(client, False, events, turns)
    assert len(client.requests) == 2
    assert all("tool_choice" not in r for r in client.requests)
    assert events[-1]["type"] == "turn_failed"


# ---- search_documents semantic leg: scoped vs global SQL ---------------------

def test_org_semantic_leg_filters_first_and_inlines_the_vector(monkeypatch):
    from app.services import document_search as ds

    executed = []

    class _Cur:
        def execute(self, sql, args=None):
            executed.append((sql, args))

        def fetchall(self):
            return []

    class _Conn:
        def cursor(self, **_):
            return _Cur()

    class _Ctx:
        def __enter__(self):
            return _Conn()

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(ds, "get_conn", lambda: _Ctx())
    monkeypatch.setattr(ds, "embed_query", lambda q: [0.0, 1.0])

    ds._semantic_rows_org([12173, 240562], "Vsquared", 30)
    sql, args = executed[-1]
    assert sql is ds._SEMANTIC_SQL_ORG_SCOPED and args["orgs"] == [12173, 240562]
    assert "MATERIALIZED" in sql

    executed.clear()
    ds._semantic_rows_org([], "Vsquared", 30)
    assert executed[0][0].startswith("SET LOCAL hnsw.ef_search")
    sql, _ = executed[1]
    assert sql is ds._SEMANTIC_SQL_ORG_GLOBAL

    # The ORDER BY operand must be the inline parameter, never a sub-select:
    # a sub-select hides the vector from the planner and forces a full scan.
    for q in (ds._SEMANTIC_SQL_ORG_SCOPED, ds._SEMANTIC_SQL_ORG_GLOBAL):
        order_by = q[q.index("ORDER BY"):]
        assert "%(qvec)s::public.vector" in order_by and "SELECT" not in order_by


# ---- leaked tool-call markup in Todd's prose -----------------------------------

def test_leaked_parameter_url_becomes_a_slack_link():
    url = ("https://ionpacific.sharepoint.com/sites/IONPacificShare/Shared%20Documents/"
           "SCIII%20Docs/LPA/Ion%20Pacific%20Stonecutter%20III%20(Cayman)%20-%20"
           "Limited%20Partnership%20Agreement.pdf")
    text = f'Here\'s what the <parameter name="web_url">{url}</parameter> says on recycling:'
    out = slack_tools._md_to_slack(text)
    assert out == (f"Here's what the <{url}|Ion Pacific Stonecutter III (Cayman) - "
                   f"Limited Partnership Agreement> says on recycling:")


def test_leaked_markup_variants():
    md = slack_tools._md_to_slack
    # Unclosed tag around a URL.
    assert md('see <parameter name="web_url">https://x.com/a/Deck.pptx and more') == \
        "see <https://x.com/a/Deck.pptx|Deck> and more"
    # Non-URL value is kept as text; stray tags are dropped.
    assert md('<invoke name="read_document">doc <parameter name="query">fees</parameter></invoke>') == \
        "doc fees"
    # Normal Slack links and markdown links are untouched.
    assert md("<https://x.com|X> and [Y](https://y.com)") == \
        "<https://x.com|X> and <https://y.com|Y>"


# ---- find_in_documents: extract before a scoped search, name what's left ------

def _scoped_env(monkeypatch, missing, extract_result, hits=()):
    """missing: docs without text before extraction; extract_result:
    {doc_id: None | error} from dce; after extraction the successes have
    text."""
    from app.services import document_body

    state = {"missing": {m["id"]: m for m in missing}, "calls": []}

    def missing_docs(ids):
        return [state["missing"][i] for i in ids if i in state["missing"]]

    def trigger(doc_id):
        state["calls"].append(doc_id)
        err = extract_result.get(doc_id, "boom")
        if err is None:
            state["missing"].pop(doc_id, None)
            return {"ok": True, "body": "x"}
        return {"ok": False, "error": err}

    def search(text, doc_ids=None):
        n = len(doc_ids or [])
        return list(hits), {"total": n, "with_body": n - len(state["missing"])}

    monkeypatch.setattr(slack_tools, "_missing_body_docs", missing_docs)
    monkeypatch.setattr(document_body, "_trigger_extraction_via_dce", trigger)
    monkeypatch.setattr(slack_tools, "_find_text_in_bodies", search)
    return state


def test_scoped_search_extracts_missing_text_first(monkeypatch):
    missing = [{"id": i, "path": f"/Primepulse/{i}.pdf",
                "body_extraction_error": None} for i in (1, 2, 3)]
    state = _scoped_env(monkeypatch, missing, {1: None, 2: None, 3: "pdf_encrypted"})
    out = slack_tools.find_in_documents(
        slack_tools.FindInDocumentsInput(text="management fee",
                                         document_ids=[1, 2, 3, 4]), {},
    ).output
    assert sorted(state["calls"]) == [1, 2, 3]
    assert "Searched the extracted text of 3 of 4" in out
    assert "2 extracted just now" in out
    assert "NOT SEARCHED -- 1 document(s)" in out
    assert "[3] /Primepulse/3.pdf  (pdf_encrypted)" in out
    assert "Do not tell the user these documents lack the text" in out


def test_known_extraction_failures_are_not_retried(monkeypatch):
    missing = [{"id": 9, "path": "/scan.pdf",
                "body_extraction_error": "too_large"}]
    state = _scoped_env(monkeypatch, missing, {})
    out = slack_tools.find_in_documents(
        slack_tools.FindInDocumentsInput(text="fee", document_ids=[9]), {},
    ).output
    assert state["calls"] == []
    assert "[9] /scan.pdf  (too_large)" in out


def test_extraction_is_capped(monkeypatch):
    n = slack_tools._EXTRACT_ON_SEARCH_MAX + 5
    missing = [{"id": i, "path": f"/{i}", "body_extraction_error": None}
               for i in range(n)]
    state = _scoped_env(monkeypatch, missing, {i: None for i in range(n)})
    out = slack_tools.find_in_documents(
        slack_tools.FindInDocumentsInput(text="fee", document_ids=list(range(n))), {},
    ).output
    assert len(state["calls"]) == slack_tools._EXTRACT_ON_SEARCH_MAX
    assert "NOT SEARCHED -- 5 document(s)" in out


def test_unscoped_search_does_not_extract(monkeypatch):
    state = _scoped_env(monkeypatch, [], {})
    called = []
    monkeypatch.setattr(slack_tools, "_missing_body_docs",
                        lambda ids: called.append(ids) or [])
    slack_tools.find_in_documents(
        slack_tools.FindInDocumentsInput(text="fee"), {})
    assert called == [] and state["calls"] == []
