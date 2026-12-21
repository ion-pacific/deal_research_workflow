"""How much has Ion invested in an organization? -- one complete, sourced answer.

Built after the 2026-12-17 Moove miss: Claude answered from DealCloud money
fields (stale, hand-keyed, one deal dropped by a LIMIT) and reported about
half the real figure. This reads the portfolio ledger instead -- the
quarterly Performance Summary workbook (Finance's book of record), loaded
into `portfolio.*` by deal_cloud_enhancer's portfolio-ledger-ingest cron.

Basis (Rom, 2026-12-18), stated in every answer:
  cumulative gross Investment Capital across Ion's funds plus the deals'
  own SPVs -- ledger levels `fund_investment` (an Ion fund's slice of a
  deal) + `investment` (the deal's own SPV). The `fund` level (LP-side
  calls) is never added: it is the same money seen from the LP side.

Exposure types, each with its own subtotal:
  deal_spv         the deal's own SPV (ledger level `investment`)
  ion_fund_slice   an Ion blind-pool fund's slice of the deal (`fund_investment`)
  look_through     through a multi-company position (e.g. Moove via
                   Speedinvest / Project Succession) = Ion's capital in that
                   position x the company's share of it per the manager's
                   report (Rom, 2026-12-21). Cost share scales invested
                   capital, fair-value share scales FV. NEVER added to the
                   direct total; every figure carries its calculation.

Everything the ledger cannot answer is listed under `gaps`, so a partial
answer can never be mistaken for a complete one.
"""
from __future__ import annotations

import re
from collections import defaultdict
from datetime import date
from typing import Any

import psycopg2.extras

from ..db import get_conn

BASIS = ("Gross Investment Capital, cumulative, across Ion's funds plus the "
         "deals' own SPVs (Performance Summary ledger: an Ion fund's slice of a "
         "deal + the deal's own SPV). Cash returned is reported separately and "
         "NOT netted off. LP-side capital calls are not added (same money).")

LEVEL_EXPOSURE = {"investment": "deal_spv", "fund_investment": "ion_fund_slice"}
EXPOSURE_LABEL = {
    "deal_spv": "via the deal's own SPV",
    "ion_fund_slice": "via an Ion fund's slice of the deal",
    "look_through": "look-through via a multi-company position",
}
INVESTED_STATUSES = ("Portfolio Company", "Partnership")


def _m(x: float | None) -> str | None:
    """$ in millions, the way the deal team talks about it."""
    if x is None:
        return None
    return f"${x / 1e6:,.2f}M"


def _r(x) -> float | None:
    return None if x is None else round(float(x), 2)


# ---------------------------------------------------------------------------
# DB fetch -- everything the summary needs, nothing computed here
# ---------------------------------------------------------------------------

def fetch(cur, org_ids: list[int]) -> dict[str, Any]:
    cur.execute("""
        SELECT s.id, s.as_of_date, s.quarter_label, s.revision, s.parsed_at,
               d.name AS document_name, d.path AS document_path
          FROM portfolio.valuation_snapshot s
          LEFT JOIN dealcloud.document d ON d.id = s.source_document_id
         WHERE s.is_current
         ORDER BY s.as_of_date DESC LIMIT 1
    """)
    snapshot = cur.fetchone()

    cur.execute("SELECT id, name FROM dealcloud.organization WHERE id = ANY(%s)",
                (org_ids,))
    orgs = [dict(r) for r in cur.fetchall()]

    # Deals linked to the org: as counterparty, or as an underlying company
    # (with how many underlying companies that deal has, to tell a
    # single-asset holding from a multi-company one).
    cur.execute("""
        WITH cp AS (
            SELECT d.id AS deal_id, 'counterparty' AS link
              FROM dealcloud.deal d WHERE d.organization_id = ANY(%(ids)s)
        ), und AS (
            SELECT u.deal_id, 'underlying' AS link
              FROM dealcloud.deal_underlying_company u
             WHERE u.organization_id = ANY(%(ids)s)
               AND (u.is_underlying OR u.is_value_driver)
               AND u.deal_id NOT IN (SELECT deal_id FROM cp)
        )
        SELECT l.deal_id, l.link, d.name AS deal_name, d.status,
               d.transaction_type, cpo.name AS counterparty_name,
               d.invested_capital AS dealcloud_invested_capital,
               d.valuation_date AS dealcloud_valuation_date,
               (SELECT COUNT(*) FROM dealcloud.deal_underlying_company u2
                 WHERE u2.deal_id = l.deal_id
                   AND (u2.is_underlying OR u2.is_value_driver)) AS n_underlying
          FROM (SELECT * FROM cp UNION ALL SELECT * FROM und) l
          JOIN dealcloud.deal d ON d.id = l.deal_id
          LEFT JOIN dealcloud.organization cpo ON cpo.id = d.organization_id
         ORDER BY d.name
    """, {"ids": org_ids})
    deals = [dict(r) for r in cur.fetchall()]
    deal_ids = [d["deal_id"] for d in deals]

    # Nothing links to this org record: the name is often a deal CODE NAME
    # ("Radish" = Project Radish, counterparty Redesign Health), so offer
    # deals whose name contains it instead of letting "$0" stand.
    name_matches: list[dict] = []
    if not deals and orgs:
        cur.execute("""
            SELECT d.id AS deal_id, d.name AS deal_name, d.status,
                   d.organization_id AS counterparty_org_id,
                   o.name AS counterparty_name
              FROM dealcloud.deal d
              LEFT JOIN dealcloud.organization o ON o.id = d.organization_id
             WHERE d.name ~* ANY(%s)
             ORDER BY (d.status IN ('Portfolio Company','Partnership')) DESC, d.name
             LIMIT 10
        """, ([r"\m" + re.escape(o["name"]) + r"\M" for o in orgs],))
        name_matches = [dict(r) for r in cur.fetchall()]

    lines, marks, attributions = [], [], []
    if snapshot and deal_ids:
        cur.execute("""
            SELECT f.deal_id, f.fund_id, f.level,
                   COALESCE(fu.name, f.ledger_vehicle) AS vehicle,
                   f.ledger_vehicle, f.ledger_project,
                   -SUM(f.amount) FILTER (WHERE f.flow_type = 'investment_capital') AS invested,
                   SUM(f.amount) FILTER (WHERE f.flow_type = 'realized_capital') AS realized,
                   MIN(f.flow_date) FILTER (WHERE f.flow_type = 'investment_capital') AS first_investment,
                   MAX(f.flow_date) FILTER (WHERE f.flow_type = 'investment_capital') AS last_investment
              FROM portfolio.position_flow f
              LEFT JOIN dealcloud.fund fu ON fu.id = f.fund_id
             WHERE f.snapshot_id = %s AND f.deal_id = ANY(%s)
               AND f.level IN ('investment', 'fund_investment')
             GROUP BY 1, 2, 3, 4, 5, 6
        """, (snapshot["id"], deal_ids))
        lines = [dict(r) for r in cur.fetchall()]
        cur.execute("""
            SELECT deal_id, fund_id, level, mark_type, amount, as_of_date
              FROM portfolio.position_mark
             WHERE snapshot_id = %s AND deal_id = ANY(%s)
               AND level IN ('investment', 'fund_investment')
        """, (snapshot["id"], deal_ids))
        marks = [dict(r) for r in cur.fetchall()]
        cur.execute("""
            SELECT DISTINCT ON (deal_id, method)
                   deal_id, method, weight_pct, as_of_date, company_amount,
                   portfolio_amount, amount_currency, source_label, basis,
                   confidence, source_document_id
              FROM portfolio.org_attribution
             WHERE organization_id = ANY(%s) AND deal_id = ANY(%s)
             ORDER BY deal_id, method, as_of_date DESC
        """, (org_ids, deal_ids))
        attributions = [dict(r) for r in cur.fetchall()]

    return {"snapshot": dict(snapshot) if snapshot else None, "orgs": orgs,
            "deals": deals, "lines": lines, "marks": marks,
            "attributions": attributions, "name_matches": name_matches}


# ---------------------------------------------------------------------------
# Pure assembly -- unit-tested without a DB
# ---------------------------------------------------------------------------

def _is_direct(deal: dict) -> bool:
    if deal["link"] == "counterparty":
        return True
    # A single-asset deal whose ONE underlying company is this org is a
    # direct holding held through a GP/SPV, not a slice of a portfolio.
    return (deal.get("transaction_type") == "Single Asset"
            and (deal.get("n_underlying") or 0) <= 1)


def build_summary(raw: dict[str, Any]) -> dict[str, Any]:
    snap = raw["snapshot"]
    org_name = " / ".join(o["name"] for o in raw["orgs"]) or "this organization"
    if not snap:
        return {"organization": org_name, "complete": False,
                "note": ("The portfolio ledger has no current snapshot, so no "
                         "invested-capital figure can be given. Do NOT fall back "
                         "to DealCloud money fields as if they were complete.")}
    as_of: date = snap["as_of_date"]

    if not raw["deals"]:
        matches = raw.get("name_matches") or []
        out = {
            "organization": org_name, "complete": False,
            "headline": (
                f"No DealCloud deal links {org_name} (this organization record) as "
                "counterparty or underlying company, so no invested capital is "
                "recorded against it. That does NOT show Ion has no exposure: the "
                "name may be a deal code name or another organization record."),
            "basis": BASIS,
            "gaps": ["No deals linked to this organization record."],
        }
        if matches:
            out["possible_deal_matches"] = matches
            out["next_step"] = (
                "Deals whose name contains this name are listed in "
                "`possible_deal_matches`. If one is what the user means, call "
                "get_org_investment_summary again with its counterparty_org_id "
                "and say which company that deal is with.")
        return out

    mark_by_key: dict[tuple, dict] = defaultdict(dict)
    for mk in raw["marks"]:
        mark_by_key[(mk["deal_id"], mk["fund_id"], mk["level"])][mk["mark_type"]] = mk

    lines_by_deal: dict[int, list] = defaultdict(list)
    for ln in raw["lines"]:
        lines_by_deal[ln["deal_id"]].append(ln)

    attr_by_deal: dict[int, dict] = defaultdict(dict)
    for a in raw["attributions"]:
        attr_by_deal[a["deal_id"]][a["method"]] = a

    def position_lines(deal_id: int) -> list[dict]:
        out = []
        for ln in sorted(lines_by_deal.get(deal_id, []),
                         key=lambda x: (x["level"] != "investment", x["vehicle"] or "")):
            m = mark_by_key.get((deal_id, ln["fund_id"], ln["level"]), {})
            fv, nav = m.get("fair_value"), m.get("nav")
            mark_date = (fv or nav or {}).get("as_of_date")
            out.append({
                "vehicle": ln["vehicle"],
                "exposure_type": LEVEL_EXPOSURE[ln["level"]],
                "invested_capital": _r(ln["invested"] or 0),
                "realized_capital": _r(ln["realized"] or 0),
                "fair_value": _r(fv["amount"]) if fv else None,
                "nav": _r(nav["amount"]) if nav else None,
                "valuation_as_of": mark_date.isoformat() if mark_date else None,
                "first_investment": ln["first_investment"].isoformat() if ln["first_investment"] else None,
                "last_investment": ln["last_investment"].isoformat() if ln["last_investment"] else None,
                "_vehicle_unmatched": ln["fund_id"] is None,
                "_stale": bool(mark_date and mark_date < as_of),
            })
        return out

    # gaps: capital or exposure the totals do NOT cover -> answer incomplete.
    # data_quality: counted, but a reader should know (old marks, names).
    direct, look_through, gaps, data_quality, not_invested = [], [], [], [], []
    by_type = {"deal_spv": 0.0, "ion_fund_slice": 0.0}
    fv_by_type = {"deal_spv": 0.0, "ion_fund_slice": 0.0}
    tot_inv = tot_real = tot_fv = 0.0
    lt_inv = lt_fv = 0.0

    for d in raw["deals"]:
        pls = position_lines(d["deal_id"])
        dc_inv = d.get("dealcloud_invested_capital")
        if not pls:
            if d["status"] in INVESTED_STATUSES and _is_direct(d):
                gaps.append(f"{d['deal_name']} is a {d['status']} in DealCloud but has "
                            f"no rows in the {snap['quarter_label']} ledger -- its capital "
                            "is NOT in the total (check the ledger crosswalk).")
            elif d["status"] in INVESTED_STATUSES:
                gaps.append(f"{d['deal_name']} (counterparty {d['counterparty_name']}) "
                            f"links {org_name} as an underlying company but has no "
                            "ledger rows -- possible exposure not quantified.")
            else:
                not_invested.append({"deal": d["deal_name"], "status": d["status"]})
            continue

        for p in pls:
            if p.pop("_vehicle_unmatched"):
                data_quality.append(f"{d['deal_name']}: ledger vehicle '{p['vehicle']}' is not "
                            "matched to a DealCloud fund (its capital IS counted).")
            if p.pop("_stale"):
                data_quality.append(f"{d['deal_name']} / {p['vehicle']}: valuation is as of "
                            f"{p['valuation_as_of']}, older than the "
                            f"{as_of.isoformat()} snapshot.")
            if p["fair_value"] is None:
                data_quality.append(f"{d['deal_name']} / {p['vehicle']}: no fair value in "
                                    "the ledger (fair-value totals understate).")

        deal_inv = sum(p["invested_capital"] for p in pls)
        deal_real = sum(p["realized_capital"] for p in pls)
        deal_fv = sum(p["fair_value"] or 0 for p in pls)

        if _is_direct(d):
            for p in pls:
                by_type[p["exposure_type"]] += p["invested_capital"]
                fv_by_type[p["exposure_type"]] += p["fair_value"] or 0
            tot_inv += deal_inv
            tot_real += deal_real
            tot_fv += deal_fv
            direct.append({
                "deal": d["deal_name"], "deal_id": d["deal_id"], "status": d["status"],
                "invested_capital": _r(deal_inv), "realized_capital": _r(deal_real),
                "fair_value": _r(deal_fv), "positions": pls,
                "dealcloud_invested_capital_for_reference": (
                    _r(abs(dc_inv)) if dc_inv is not None else None),
            })
            continue

        # Multi-company position -> look-through.
        a = attr_by_deal.get(d["deal_id"], {})
        cost_a = a.get("reported_cost_share") or a.get("stated_allocation") or a.get("direct_single_asset")
        fv_a = a.get("reported_fair_value_share") or cost_a
        entry = {
            "deal": d["deal_name"], "deal_id": d["deal_id"],
            "held_via": d["counterparty_name"],
            "ion_invested_capital_in_position": _r(deal_inv),
            "ion_fair_value_of_position": _r(deal_fv),
            "positions": pls,
        }
        if not cost_a:
            entry.update({"attributed_invested_capital": None,
                          "attributed_fair_value": None,
                          "calculation": (
                              f"{org_name} is one of {d['n_underlying']} companies in "
                              f"{d['deal_name']}, but its share of that portfolio is not "
                              "recorded, so the look-through amount is UNKNOWN. Ion's whole "
                              f"position is {_m(deal_inv)} invested / {_m(deal_fv)} fair "
                              "value -- do not present that as exposure to this company.")})
            gaps.append(f"Look-through via {d['deal_name']}: {org_name}'s share is not "
                        "recorded (portfolio.org_attribution).")
        else:
            att_inv = deal_inv * float(cost_a["weight_pct"]) / 100.0
            att_fv = deal_fv * float(fv_a["weight_pct"]) / 100.0
            lt_inv += att_inv
            lt_fv += att_fv

            def share(x: dict, what: str) -> str:
                if x.get("company_amount") is not None:
                    return (f"{org_name}'s share of {what} {float(x['weight_pct']):.2f}% "
                            f"({x['amount_currency']} {float(x['company_amount']):,.0f} / "
                            f"{float(x['portfolio_amount']):,.0f}, as of "
                            f"{x['as_of_date'].isoformat()})")
                return f"{org_name}'s share {float(x['weight_pct']):.2f}% ({x['method']})"

            calc = (f"Invested: Ion's investment capital in {d['deal_name']} "
                    f"{_m(deal_inv)} (ledger {snap['quarter_label']} {snap['revision']}, "
                    f"{len(pls)} vehicle(s)) x {share(cost_a, 'portfolio cost')} = "
                    f"{_m(att_inv)}. Fair value: {_m(deal_fv)} x "
                    f"{share(fv_a, 'portfolio fair value')} = {_m(att_fv)}. "
                    f"Source: {cost_a.get('source_label') or 'not recorded'}.")
            if cost_a.get("basis"):
                calc += f" Caveats: {cost_a['basis']}"
            entry.update({"attributed_invested_capital": _r(att_inv),
                          "attributed_fair_value": _r(att_fv),
                          "confidence": cost_a.get("confidence"),
                          "calculation": calc})
        look_through.append(entry)

    n_positions = sum(len(x["positions"]) for x in direct)
    headline = (
        f"Ion has invested {_m(tot_inv)} of gross investment capital in {org_name} "
        f"across {len(direct)} deal(s) / {n_positions} position(s): "
        f"{_m(by_type['deal_spv'])} via the deals' own SPVs and "
        f"{_m(by_type['ion_fund_slice'])} via Ion funds' slices. "
        f"Fair value {_m(tot_fv)}; cash returned {_m(tot_real)}. "
        f"Source: {snap['document_name'] or 'Performance Summary'} "
        f"({snap['revision']}, as of {as_of.isoformat()})."
    )
    if look_through:
        known = [x for x in look_through if x["attributed_invested_capital"] is not None]
        if known:
            headline += (f" Separately, look-through exposure of {_m(lt_inv)} invested "
                         f"({_m(lt_fv)} fair value) via "
                         + ", ".join(x["deal"] for x in known)
                         + " -- NOT included in the total above.")
        unknown = [x["deal"] for x in look_through if x["attributed_invested_capital"] is None]
        if unknown:
            headline += (" Further indirect exposure of unknown size via "
                         + ", ".join(unknown) + ".")

    return {
        "organization": org_name,
        "headline": headline,
        "basis": BASIS,
        "source": {
            "document": snap["document_name"], "path": snap["document_path"],
            "quarter": snap["quarter_label"], "revision": snap["revision"],
            "as_of_date": as_of.isoformat(),
            "loaded_at": snap["parsed_at"].isoformat() if snap.get("parsed_at") else None,
            "currency": "USD",
        },
        "totals": {
            "direct_invested_capital": _r(tot_inv),
            "direct_fair_value": _r(tot_fv),
            "direct_realized_capital": _r(tot_real),
            "by_exposure_type": {
                k: {"label": EXPOSURE_LABEL[k], "invested_capital": _r(v),
                    "fair_value": _r(fv_by_type[k]),
                    "share_of_direct_invested_pct": (
                        round(100 * v / tot_inv, 1) if tot_inv else None)}
                for k, v in by_type.items()
            } | {"look_through": {
                "label": EXPOSURE_LABEL["look_through"],
                "invested_capital": _r(lt_inv), "fair_value": _r(lt_fv),
                "note": "Not included in the direct totals."}},
        },
        "direct": direct,
        "look_through": look_through,
        "gaps": gaps,
        "complete": not gaps,
        "data_quality": data_quality,
        "deals_not_invested": not_invested,
        "notes": [
            "Figures are from Finance's quarterly Performance Summary ledger. "
            "`dealcloud_invested_capital_for_reference` is DealCloud's own field, "
            "often stale or blank -- never use it in place of the ledger figure.",
            "Report the basis line with the number, plus the split by exposure "
            "type and the look-through calculation; if `complete` is false, say "
            "what the total leaves out (`gaps`).",
        ],
    }


def get_org_investment_summary(org_ids: list[int]) -> dict[str, Any]:
    with get_conn() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
        return build_summary(fetch(cur, org_ids))
