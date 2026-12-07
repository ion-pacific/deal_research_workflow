"""Flag rules for analyze_nda (pure functions; no DB / dce)."""
from app.services.nda_analyzer import _core_name, build_flags


def _clause(present=True, months=None, perpetual=False, quote="q"):
    return {"present": present, "months": months, "perpetual": perpetual, "quote": quote}


STATS = {
    "n": 100,
    "clauses": {
        "confidentiality_term": {"present_pct": 100, "perpetual_pct": 7, "months": [12] * 10 + [24] * 80 + [36] * 8 + [60] * 2},
        "agreement_term": {"present_pct": 96, "perpetual_pct": 2, "months": [24] * 90},
        **{c: {"present_pct": p, "perpetual_pct": 0, "months": [12, 24]} for c, p in [
            ("non_compete", 3), ("standstill", 2), ("no_hire", 5), ("non_circumvention", 11),
            ("non_solicit", 19), ("no_contact", 27), ("residuals", 5), ("indemnity_or_liquidated_damages", 17)]},
        **{c: {"present_pct": p, "perpetual_pct": 0, "months": []} for c, p in [
            ("affiliates_and_portfolio_companies", 75), ("retention_exceptions", 77), ("compelled_disclosure", 95)]},
    },
    "law": {"England & Wales": 40, "New York": 15, "Hong Kong": 15, "Delaware": 6, "Lebanon": 1},
}


def _terms(**over):
    base = {
        "confidentiality_term": _clause(months=24), "agreement_term": _clause(months=24),
        **{c: _clause(present=False) for c in ["non_compete", "standstill", "no_hire", "non_circumvention",
                                                 "non_solicit", "no_contact", "residuals",
                                                 "indemnity_or_liquidated_damages"]},
        "affiliates_and_portfolio_companies": _clause(), "retention_exceptions": _clause(),
        "compelled_disclosure": _clause(),
        "governing_law": "laws of England", "representatives_scope": "affiliates, investors and advisers",
        "other_unusual": [],
    }
    base.update(over)
    return base


def _topics(flags):
    return {f["topic"]: f["severity"] for f in flags}


def test_market_nda_has_no_flags():
    assert build_flags(_terms(), "England & Wales", STATS) == []


def test_long_term_and_perpetual():
    assert _topics(build_flags(_terms(confidentiality_term=_clause(months=36)), "England & Wales", STATS)) == \
        {"confidentiality_term": "medium"}
    assert _topics(build_flags(_terms(confidentiality_term=_clause(months=60)), "England & Wales", STATS)) == \
        {"confidentiality_term": "high"}
    assert _topics(build_flags(_terms(confidentiality_term=_clause(perpetual=True)), "England & Wales", STATS)) == \
        {"confidentiality_term": "high"}


def test_rare_restrictions_and_missing_carveouts():
    t = _topics(build_flags(_terms(non_compete=_clause(months=24), no_contact=_clause(months=24),
                                   affiliates_and_portfolio_companies=_clause(present=False)),
                            "England & Wales", STATS))
    assert t == {"non_compete": "high", "no_contact": "medium", "affiliates_and_portfolio_companies": "high"}


def test_law_and_representatives():
    t = _topics(build_flags(_terms(representatives_scope="directors, officers, advisers and financing sources"),
                            "Lebanon", STATS))
    assert t == {"governing_law": "medium", "representatives_scope": "high"}


def test_severity_order():
    flags = build_flags(_terms(confidentiality_term=_clause(months=36), standstill=_clause()), "England & Wales", STATS)
    assert [f["severity"] for f in flags] == ["high", "medium"]


def test_core_name():
    assert _core_name("Uniphore Technologies Inc.") == "Uniphore Technologies"
    assert _core_name("Sequoia Capital Management LLC") == "Sequoia"


def test_same_term_in_both_durations_is_one_flag():
    flags = build_flags(_terms(confidentiality_term=_clause(months=60), agreement_term=_clause(months=60)),
                        "England & Wales", STATS)
    dur = [f for f in flags if f["topic"] in ("confidentiality_term", "agreement_term")]
    assert len(dur) == 1
    assert dur[0]["severity"] == "high"
    assert dur[0]["finding"].startswith("Confidentiality and agreement term is 60 months")
    assert set(dur[0]["_history_topics"]) == {"confidentiality_term", "agreement_term"}


def test_different_durations_stay_separate():
    flags = build_flags(_terms(confidentiality_term=_clause(months=60), agreement_term=_clause(months=36)),
                        "England & Wales", STATS)
    assert {"confidentiality_term", "agreement_term"} <= set(_topics(flags))


def test_model_notes_fold_into_existing_flag():
    flags = build_flags(_terms(
        non_compete=_clause(months=24),
        other_unusual=[
            {"topic": "non_compete", "title": "Broad non-compete", "why_unusual": "blocks investing", "quote": "x"},
            {"topic": "other", "title": "Odd clause", "why_unusual": "rare", "quote": "y"},
            {"topic": "fees_and_costs", "title": "Fee shifting", "why_unusual": "one-way", "quote": "z"}]),
        "England & Wales", STATS)
    topics = [f["topic"] for f in flags]
    assert topics.count("non_compete") == 1
    nc = next(f for f in flags if f["topic"] == "non_compete")
    assert nc["severity"] == "high" and nc["also_noted"] == ["Broad non-compete: blocks investing"]
    assert "other" in topics and "fees_and_costs" in topics
