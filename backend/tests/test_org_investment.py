"""get_org_investment_summary's assembly logic (no DB).

The 2026-12-17 Moove miss: the answer covered part of the position and did
not say so. These pin the contract: basis + source in every answer, a split
by exposure type, look-through kept out of the direct total with its
calculation, and anything not covered listed under `gaps`."""

import os
from datetime import date, datetime
from decimal import Decimal

os.environ.setdefault("DATABASE_URL", "postgresql://unused")

from app.services.org_investment import build_summary

AS_OF = date(2026, 6, 30)


def _snap():
    return {"id": 3, "as_of_date": AS_OF, "quarter_label": "2026Q2", "revision": "FINAL",
            "parsed_at": datetime(2026, 12, 18, 21, 2),
            "document_name": "Perf Summary Q2 2026 FINAL.xlsx", "document_path": "x/y"}


def _deal(i, name, link="counterparty", status="Portfolio Company", tt="Single Asset",
          n_und=0, cp="Acme"):
    return {"deal_id": i, "link": link, "deal_name": name, "status": status,
            "transaction_type": tt, "counterparty_name": cp,
            "dealcloud_invested_capital": None, "dealcloud_valuation_date": None,
            "n_underlying": n_und}


def _line(deal_id, fund_id, level, vehicle, invested, realized=None):
    return {"deal_id": deal_id, "fund_id": fund_id, "level": level, "vehicle": vehicle,
            "ledger_vehicle": vehicle, "ledger_project": vehicle,
            "invested": Decimal(str(invested)),
            "realized": Decimal(str(realized)) if realized is not None else None,
            "first_investment": date(2024, 1, 1), "last_investment": date(2025, 1, 1)}


def _mark(deal_id, fund_id, level, amount, as_of=AS_OF, kind="fair_value"):
    return {"deal_id": deal_id, "fund_id": fund_id, "level": level, "mark_type": kind,
            "amount": Decimal(str(amount)), "as_of_date": as_of}


def _raw(**kw):
    base = {"snapshot": _snap(), "orgs": [{"id": 1, "name": "Acme"}], "deals": [],
            "lines": [], "marks": [], "attributions": []}
    base.update(kw)
    return base


def test_direct_totals_split_by_exposure_type_and_state_basis():
    r = build_summary(_raw(
        deals=[_deal(10, "Project A"), _deal(11, "Project B")],
        lines=[_line(10, 100, "investment", "Project A SPV", 1_000_000),
               _line(10, 200, "fund_investment", "Fund X", 3_000_000),
               _line(11, 101, "investment", "Project B SPV", 6_000_000, realized=500_000)],
        marks=[_mark(10, 100, "investment", 2_000_000), _mark(10, 200, "fund_investment", 4_000_000),
               _mark(11, 101, "investment", 7_000_000)],
    ))
    t = r["totals"]
    assert t["direct_invested_capital"] == 10_000_000
    assert t["by_exposure_type"]["deal_spv"]["invested_capital"] == 7_000_000
    assert t["by_exposure_type"]["ion_fund_slice"]["invested_capital"] == 3_000_000
    assert t["by_exposure_type"]["deal_spv"]["share_of_direct_invested_pct"] == 70.0
    assert t["direct_fair_value"] == 13_000_000
    assert t["direct_realized_capital"] == 500_000
    assert "$10.00M" in r["headline"] and "2026-06-30" in r["headline"]
    assert "Investment Capital" in r["basis"]
    assert r["complete"] is True and r["gaps"] == []


def test_look_through_uses_cost_and_fv_shares_and_is_not_in_direct_total():
    r = build_summary(_raw(
        deals=[_deal(10, "Project A"),
               _deal(20, "Project FoF", link="underlying", tt="GP Deal", n_und=8, cp="Manager")],
        lines=[_line(10, 100, "investment", "A SPV", 1_000_000),
               _line(20, 300, "fund_investment", "Fund Y", 10_000_000)],
        marks=[_mark(10, 100, "investment", 1_000_000), _mark(20, 300, "fund_investment", 20_000_000)],
        attributions=[
            {"deal_id": 20, "method": "reported_cost_share", "weight_pct": Decimal("15"),
             "as_of_date": AS_OF, "company_amount": Decimal("15"), "portfolio_amount": Decimal("100"),
             "amount_currency": "EUR", "source_label": "manager report", "basis": "transcribed",
             "confidence": "medium", "source_document_id": 1},
            {"deal_id": 20, "method": "reported_fair_value_share", "weight_pct": Decimal("20"),
             "as_of_date": AS_OF, "company_amount": Decimal("20"), "portfolio_amount": Decimal("100"),
             "amount_currency": "EUR", "source_label": "manager report", "basis": "transcribed",
             "confidence": "medium", "source_document_id": 1},
        ],
    ))
    assert r["totals"]["direct_invested_capital"] == 1_000_000
    lt = r["look_through"][0]
    assert lt["attributed_invested_capital"] == 1_500_000
    assert lt["attributed_fair_value"] == 4_000_000
    assert "15.00%" in lt["calculation"] and "manager report" in lt["calculation"]
    assert "transcribed" in lt["calculation"]
    assert r["totals"]["by_exposure_type"]["look_through"]["invested_capital"] == 1_500_000
    assert "NOT included" in r["headline"]
    assert r["complete"] is True


def test_look_through_without_recorded_share_is_a_gap_not_a_number():
    r = build_summary(_raw(
        deals=[_deal(20, "Project FoF", link="underlying", tt="GP Deal", n_und=8, cp="Manager")],
        lines=[_line(20, 300, "fund_investment", "Fund Y", 10_000_000)],
        marks=[_mark(20, 300, "fund_investment", 20_000_000)],
    ))
    lt = r["look_through"][0]
    assert lt["attributed_invested_capital"] is None
    assert "UNKNOWN" in lt["calculation"]
    assert r["complete"] is False and "share is not recorded" in r["gaps"][0]
    assert r["totals"]["by_exposure_type"]["look_through"]["invested_capital"] == 0


def test_portfolio_deal_missing_from_ledger_makes_answer_incomplete():
    r = build_summary(_raw(
        deals=[_deal(10, "Project A"), _deal(12, "Project C"),
               _deal(13, "Project D", status="Passed/Dead")],
        lines=[_line(10, 100, "investment", "A SPV", 1_000_000)],
        marks=[_mark(10, 100, "investment", 1_000_000)],
    ))
    assert r["complete"] is False
    assert any("Project C" in g and "NOT in the total" in g for g in r["gaps"])
    assert r["deals_not_invested"] == [{"deal": "Project D", "status": "Passed/Dead"}]


def test_stale_mark_and_unmatched_vehicle_are_data_quality_not_gaps():
    r = build_summary(_raw(
        deals=[_deal(10, "Project A")],
        lines=[_line(10, None, "investment", "A Turbo", 1_000_000)],
        marks=[_mark(10, None, "investment", 1_000_000, as_of=date(2026, 3, 31))],
    ))
    assert r["complete"] is True
    assert any("not matched" in d for d in r["data_quality"])
    assert any("2026-03-31" in d for d in r["data_quality"])


def test_single_asset_deal_with_org_as_only_underlying_counts_as_direct():
    r = build_summary(_raw(
        deals=[_deal(30, "GP co-invest", link="underlying", tt="Single Asset", n_und=1, cp="GP")],
        lines=[_line(30, 100, "investment", "SPV", 2_000_000)],
        marks=[_mark(30, 100, "investment", 2_000_000)],
    ))
    assert r["totals"]["direct_invested_capital"] == 2_000_000
    assert r["look_through"] == []


def test_no_snapshot_says_so():
    r = build_summary(_raw(snapshot=None))
    assert r["complete"] is False and "no current snapshot" in r["note"]


def test_org_with_no_linked_deals_is_not_reported_as_zero_and_offers_code_name_deals():
    r = build_summary(_raw(
        orgs=[{"id": 5, "name": "Radish"}],
        name_matches=[{"deal_id": 997, "deal_name": "Project Radish", "status": "Portfolio Company",
                       "counterparty_org_id": 9550, "counterparty_name": "Redesign Health"}],
    ))
    assert r["complete"] is False
    assert "$0" not in r["headline"] and "does NOT show" in r["headline"]
    assert r["possible_deal_matches"][0]["counterparty_org_id"] == 9550
    assert "totals" not in r
