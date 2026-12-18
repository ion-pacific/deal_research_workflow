"""Todd's Slack rendering must flag lists the dossier SQL cut short
(2026-12-18 Moove miss: 6 deals counted, 5 returned, nothing said)."""

import os

os.environ.setdefault("DATABASE_URL", "postgresql://unused")

from app.services.todd.slack_blocks import render_q1, render_q2


def _text(blocks):
    return "\n".join(b.get("text", {}).get("text", "") for b in blocks
                     if isinstance(b.get("text"), dict))


def _deal(i):
    return {"name": f"Deal {i}", "status": "Portfolio Company",
            "date": "2025-01-01T00:00:00Z"}


def test_q1_complete_list_has_no_note():
    data = {"in_portfolio": True,
            "as_counterparty": {"count": 6, "returned": 6, "truncated": False,
                                "deals": [_deal(i) for i in range(6)]}}
    text = _text(render_q1(data, "Moove")[1])
    assert "Deal 5" in text  # all six shown (cap is 10)
    assert "not returned" not in text


def test_q1_truncated_list_says_how_many_are_missing():
    data = {"in_portfolio": True,
            "as_counterparty": {"count": 230, "returned": 200, "truncated": True,
                                "deals": [_deal(i) for i in range(200)]}}
    text = _text(render_q1(data, "Big")[1])
    assert "30 more not returned by the lookup" in text


def test_q2_truncated_history_is_flagged():
    data = {"assessed": True, "deals_total": 130, "by_status": {},
            "as_counterparty": [_deal(i) for i in range(100)],
            "as_counterparty_count": 130, "as_counterparty_truncated": True,
            "as_underlying": []}
    text = _text(render_q2(data, "Big")[1])
    assert "30 older deals not returned by the lookup" in text
