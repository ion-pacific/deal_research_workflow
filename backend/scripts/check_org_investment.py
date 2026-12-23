"""Acceptance check for get_org_investment_summary against the LIVE ledger.

Run after every Performance Summary load (and before telling anyone the
"how much have we invested in X" answer is right):

    cd backend && python -m scripts.check_org_investment

Exit code 0 = every case passed, 1 = at least one failed.

Built after the 2026-12-17 Moove miss (task a0710026, fix 4). The expected
totals are NOT hard-coded -- they change every quarter. Instead each case
re-adds the raw ledger flows for the deals it should cover, straight from
portfolio.position_flow, and checks the tool reproduces that figure and
covers exactly those deals. On top of that, each case checks the shape that
broke before:

  Moove (7851)          every Ostrich deal (I-VI), the IV Turbo vehicle that
                        has no DealCloud fund, and the Succession look-through
                        kept OUT of the direct total
  Redesign Health (9550) Project Radish's own SPV + its four Ion fund slices
                        (the org is the counterparty; "Radish" is a code name)
  BukuWarung (2049)     a deal held ONLY through Ion fund slices (no SPV)
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

import psycopg2.extras

from app.db import get_conn
from app.services.org_investment import get_org_investment_summary

TOLERANCE = 1.0  # dollars; rounding only


@dataclass
class Case:
    name: str
    org_id: int
    deal_ids: set[int]
    vehicles: dict[int, int] = field(default_factory=dict)  # deal_id -> min positions
    must_have_vehicle: str | None = None
    look_through_deal_ids: set[int] = field(default_factory=set)
    fund_only: bool = False
    must_be_complete: bool = False


CASES = [
    Case("Moove", 7851, {926, 927, 928, 929, 930, 931},
         must_have_vehicle="Ostrich IV Turbo",
         look_through_deal_ids={1093}, must_be_complete=True),
    Case("Redesign Health (Project Radish)", 9550, {997}, vehicles={997: 5}),
    Case("BukuWarung (fund-only)", 2049, {513}, fund_only=True),
]


def ledger_total(cur, deal_ids: set[int]) -> float:
    """Independent re-add of the current snapshot's invested capital."""
    cur.execute("""
        SELECT COALESCE(-SUM(f.amount), 0) AS invested
          FROM portfolio.position_flow f
          JOIN portfolio.valuation_snapshot s ON s.id = f.snapshot_id AND s.is_current
         WHERE f.deal_id = ANY(%s)
           AND f.level IN ('investment', 'fund_investment')
           AND f.flow_type = 'investment_capital'
    """, (list(deal_ids),))
    return float(cur.fetchone()["invested"])


def check(case: Case, cur) -> list[str]:
    out = get_org_investment_summary([case.org_id])
    fails: list[str] = []
    if "totals" not in out:
        return [f"no totals returned: {str(out)[:200]}"]

    direct = {d["deal_id"]: d for d in out.get("direct", [])}
    if set(direct) != case.deal_ids:
        fails.append(f"direct deals {sorted(direct)} != expected {sorted(case.deal_ids)}")

    expected = ledger_total(cur, case.deal_ids)
    got = out["totals"]["direct_invested_capital"]
    if expected <= 0:
        fails.append("ledger has no invested capital for the expected deals")
    if abs(got - expected) > TOLERANCE:
        fails.append(f"direct invested {got:,.2f} != ledger re-add {expected:,.2f}")

    by_type = out["totals"]["by_exposure_type"]
    split = by_type["deal_spv"]["invested_capital"] + by_type["ion_fund_slice"]["invested_capital"]
    if abs(split - got) > TOLERANCE:
        fails.append(f"exposure split {split:,.2f} does not add up to direct {got:,.2f}")

    for deal_id, n in case.vehicles.items():
        have = len(direct.get(deal_id, {}).get("positions", []))
        if have < n:
            fails.append(f"deal {deal_id}: {have} positions, expected >= {n}")

    if case.must_have_vehicle:
        names = {p["vehicle"] for d in direct.values() for p in d["positions"]}
        if case.must_have_vehicle not in names:
            fails.append(f"vehicle {case.must_have_vehicle!r} missing")

    lt = {e["deal_id"]: e for e in out.get("look_through", [])}
    for deal_id in case.look_through_deal_ids:
        e = lt.get(deal_id)
        if not e:
            fails.append(f"look-through deal {deal_id} missing")
        elif not e.get("calculation"):
            fails.append(f"look-through deal {deal_id} has no calculation")
    if set(lt) & set(direct):
        fails.append("a look-through deal is also counted as direct")

    if case.fund_only:
        if by_type["deal_spv"]["invested_capital"] != 0:
            fails.append("fund-only case shows SPV capital")
        if by_type["ion_fund_slice"]["invested_capital"] <= 0:
            fails.append("fund-only case shows no Ion fund slice capital")

    if case.must_be_complete and not out.get("complete"):
        fails.append(f"complete=false, gaps: {out.get('gaps')}")

    src = out.get("source") or {}
    if not src.get("as_of_date") or src["as_of_date"] not in out.get("headline", ""):
        fails.append("headline does not state the as-of date")
    if not out.get("basis"):
        fails.append("no basis line")
    return fails


def main() -> int:
    failed = 0
    with get_conn() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        for case in CASES:
            fails = check(case, cur)
            print(f"{'PASS' if not fails else 'FAIL'}  {case.name}")
            for f in fails:
                print(f"      - {f}")
            failed += bool(fails)
    print(f"\n{len(CASES) - failed}/{len(CASES)} cases passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
