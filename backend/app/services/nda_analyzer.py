"""NDA analyzer: compare an incoming NDA against what Ion has actually signed.

Data comes from dce's offline NDA playbook (memory: nda_analyzer), refreshed
weekly by the `nda-playbook-refresh` cron:
    research.nda_counterparty  ~850 counterparties: executed NDA terms (jsonb)
    research.nda_change        every redline seen in draft->executed history
    research.nda_template      Ion's current standard templates

The incoming NDA's terms are extracted by dce (/internal/nda/extract-terms)
with the SAME schema the playbook was built with, so each clause is compared
like for like. Flags are deterministic (prevalence / percentiles over the
signed corpus); the calling model explains them and drafts the edits.
"""
from __future__ import annotations

import base64
import json
import re
import urllib.error
import urllib.request
from typing import Any, Optional

import psycopg2.extras

from ..config import settings
from ..db import get_conn

DCE_TIMEOUT = 170  # dce gunicorn kills at 180s; a Gemini read of a long PDF takes ~30-60s

# Clauses that restrict Ion; rare in what we sign -> flag when present.
RESTRICTIVE = ["non_compete", "standstill", "no_hire", "non_circumvention", "non_solicit",
               "no_contact", "residuals", "indemnity_or_liquidated_damages"]
# Clauses that protect Ion; usual in what we sign -> flag when missing.
PROTECTIVE = {
    "affiliates_and_portfolio_companies": "high",   # we're an investor: must not restrict portfolio cos / investing
    "retention_exceptions": "medium",
    "compelled_disclosure": "medium",
}
DURATIONS = ["confidentiality_term", "agreement_term"]
# Ion's #1 redline is adding its investors / LPs / co-investors; "financing sources" alone isn't enough.
REPS_OK = re.compile(r"investor|limited partner|\bLPs?\b|co-?invest", re.I)
_ORG_SUFFIX = re.compile(
    r"\b(ltd|limited|llc|l\.l\.c|inc|corp(oration)?|plc|lp|llp|gmbh|ag|sa|sas|bv|nv|ab|pte|pty|co|"
    r"company|holdings?|group|capital|partners|ventures?|management|investments?|fund|advisors?|"
    r"advisers|asset|the)\b\.?", re.I)


class NdaError(Exception):
    pass


# ── dce calls ────────────────────────────────────────────────────────────────

def dce_post(path: str, payload: dict, timeout: int = DCE_TIMEOUT) -> dict:
    if not settings.dce_internal_url or not settings.dce_internal_secret:
        raise NdaError("The NDA analyzer isn't configured on this deployment (DCE_INTERNAL_URL/SECRET).")
    req = urllib.request.Request(
        f"{settings.dce_internal_url.rstrip('/')}{path}", method="POST",
        data=json.dumps(payload).encode(),
        headers={"X-Internal-Secret": settings.dce_internal_secret,
                 "Content-Type": "application/json", "Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        try:
            body = json.loads(e.read().decode())
        except Exception:  # noqa: BLE001
            body = {}
        raise NdaError(body.get("error") or f"dce returned HTTP {e.code}") from e
    except (urllib.error.URLError, TimeoutError, OSError) as e:
        raise NdaError(f"couldn't reach the document service: {type(e).__name__}: {e}") from e


def file_source(content: bytes, filename: str) -> dict:
    return {"file_b64": base64.b64encode(content).decode(), "filename": filename}


# ── corpus statistics ───────────────────────────────────────────────────────

def _stats(cur) -> dict:
    cur.execute("""SELECT terms FROM research.nda_counterparty WHERE is_nda AND terms IS NOT NULL""")
    rows = [r[0] for r in cur.fetchall()]
    n = len(rows)
    out: dict[str, Any] = {"n": n, "clauses": {}}
    for c in DURATIONS + RESTRICTIVE + list(PROTECTIVE):
        present = [t[c] for t in rows if (t.get(c) or {}).get("present")]
        months = sorted(v["months"] for v in present if v.get("months"))
        out["clauses"][c] = {
            "present_pct": round(100 * len(present) / max(n, 1)),
            "perpetual_pct": round(100 * sum(1 for v in present if v.get("perpetual")) / max(n, 1)),
            "months": months,
        }
    cur.execute("""SELECT governing_law, count(*) FROM research.nda_counterparty
                    WHERE is_nda GROUP BY 1 ORDER BY 2 DESC""")
    out["law"] = {k or "unknown": v for k, v in cur.fetchall()}
    return out


def _pct_at_or_above(months: list[float], x: float) -> int:
    return round(100 * sum(1 for m in months if m >= x) / max(len(months), 1))


def _median(xs: list[float]) -> Optional[float]:
    if not xs:
        return None
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else (xs[m - 1] + xs[m]) / 2


def _history(cur, topics: list[str], limit: int = 3) -> dict:
    """Ion's own redlines on these topics: outcome counts + accepted examples with wording."""
    cur.execute("""SELECT topic, outcome, count(*) FROM research.nda_change
                    WHERE proposed_by = 'ion_pacific' AND topic = ANY(%s) GROUP BY 1, 2""", (topics,))
    hist: dict[str, dict] = {}
    for t, o, k in cur.fetchall():
        hist.setdefault(t, {"proposed": 0})
        hist[t]["proposed"] += k
        hist[t][o or "unclear"] = k
    cur.execute("""
        SELECT topic, counterparty_folder, change_summary, draft_quote, executed_quote, outcome FROM (
            SELECT c.*, row_number() OVER (PARTITION BY topic ORDER BY
                     (outcome = 'accepted') DESC, (executed_quote IS NOT NULL) DESC,
                     length(coalesce(executed_quote, '')) BETWEEN 40 AND 600 DESC, id DESC) rn
              FROM research.nda_change c
             WHERE proposed_by = 'ion_pacific' AND topic = ANY(%s) AND outcome IN ('accepted', 'compromised')
        ) x WHERE rn <= %s""", (topics, limit))
    for t, cp, summ, dq, eq, o in cur.fetchall():
        hist.setdefault(t, {"proposed": 0}).setdefault("examples", []).append(
            {"counterparty": cp, "change": summ, "outcome": o,
             "their_draft": (dq or "")[:400] or None, "signed_wording": (eq or "")[:500] or None})
    return hist


def _template(cur, direction: str, law: str) -> Optional[dict]:
    kind = {"ion_receives": "Receiving", "mutual": "Mutual", "ion_discloses": "Distributing"}.get(direction, "Mutual")
    region = {"England & Wales": "EU", "Hong Kong": "HK"}.get(law, "US")
    cur.execute("""SELECT template_file, terms FROM research.nda_template
                    WHERE is_current AND template_file ILIKE %s
                    ORDER BY (template_file ILIKE %s) DESC, (template_file ILIKE '%%multi%%') ASC LIMIT 1""",
                (f"%{kind}%", f"%{region}%"))
    r = cur.fetchone()
    return {"file": r[0].rsplit("/", 1)[-1], "terms": r[1]} if r else None


def _core_name(name: str) -> str:
    s = _ORG_SUFFIX.sub(" ", re.sub(r"[^\w\s&]", " ", name or ""))
    return " ".join(s.split())


def _prior_with_counterparty(cur, counterparty: Optional[str]) -> list[dict]:
    core = _core_name(counterparty or "")
    if len(core) < 3:
        return []
    cur.execute("""SELECT counterparty_folder, executed_file, governing_law, confidentiality_months,
                          confidentiality_perpetual, paper, signed_date,
                          (SELECT count(*) FROM research.nda_change c
                            WHERE c.counterparty_folder = n.counterparty_folder AND c.proposed_by = 'ion_pacific')
                     FROM research.nda_counterparty n
                    WHERE is_nda AND (counterparty_folder ILIKE %s OR terms->>'counterparty' ILIKE %s)
                    LIMIT 3""", (f"%{core}%", f"%{core}%"))
    return [{"folder": r[0], "signed_file": (r[1] or "").rsplit("/", 1)[-1], "governing_law": r[2],
             "confidentiality_months": float(r[3]) if r[3] is not None else None, "perpetual": r[4],
             "paper": r[5], "signed_date": r[6], "ion_redlines_in_that_negotiation": r[7]} for r in cur.fetchall()]


# ── flags ───────────────────────────────────────────────────────────────────

def _flag(topic, severity, finding, clause=None, norm=None, history_topics=None):
    return {"topic": topic, "severity": severity, "finding": finding,
            "incoming_quote": (clause or {}).get("quote"), "norm": norm,
            "_history_topics": history_topics or [topic]}


def _same_duration(a: dict, b: dict) -> bool:
    if a.get("perpetual") or b.get("perpetual"):
        return bool(a.get("perpetual") and b.get("perpetual"))
    return bool(a.get("months")) and a.get("months") == b.get("months")


def _merge_durations(flags: list[dict], terms: dict) -> list[dict]:
    """One clause often sets both terms ("obligations survive 5 years") -> one flag, not two."""
    ct, at = (terms.get(c) or {} for c in DURATIONS)
    dur = [f for f in flags if f["topic"] in DURATIONS]
    if len(dur) != 2 or not _same_duration(ct, at):
        return flags
    keep = dict(dur[0])
    keep["severity"] = "high" if "high" in (dur[0]["severity"], dur[1]["severity"]) else dur[0]["severity"]
    keep["finding"] = keep["finding"].replace("confidentiality term", "confidentiality and agreement term", 1)
    keep["finding"] = keep["finding"][0].upper() + keep["finding"][1:]
    keep["incoming_quote"] = keep["incoming_quote"] or dur[1]["incoming_quote"]
    keep["_history_topics"] = list(DURATIONS)
    return [keep if f is dur[0] else f for f in flags if f is not dur[1]]


def _merge_model_notes(flags: list[dict], unusual: list[dict]) -> list[dict]:
    """Gemini's own 'other_unusual' notes: fold any on a topic we already flagged into that flag
    (as `also_noted`), so each topic appears once; keep the rest as their own flags."""
    by_topic = {f["topic"]: f for f in flags}
    for u in unusual or []:
        topic = u.get("topic") or "other"
        note = f"{u.get('title')}: {u.get('why_unusual')}"
        if topic in by_topic and topic != "other":
            f = by_topic[topic]
            f.setdefault("also_noted", []).append(note)
            f["incoming_quote"] = f["incoming_quote"] or u.get("quote")
        else:
            flags.append(_flag(topic, "medium", note, {"quote": u.get("quote")}))
    return flags


def build_flags(terms: dict, law_norm: str, st: dict) -> list[dict]:
    flags = []
    n = st["n"]
    for c in DURATIONS:
        v = terms.get(c) or {}
        cs = st["clauses"][c]
        med = _median(cs["months"])
        if not v.get("present"):
            continue
        if v.get("perpetual"):
            flags.append(_flag(c, "high", f"{c.replace('_', ' ')} never expires (perpetual).", v,
                               f"Only {cs['perpetual_pct']}% of the {n} NDAs we signed are perpetual; median {med:g} months."))
        elif v.get("months") and med and v["months"] > med:
            pct = _pct_at_or_above(cs["months"], v["months"])
            sev = "high" if pct < 5 else "medium"  # rare to sign this long or longer
            flags.append(_flag(c, sev, f"{c.replace('_', ' ')} is {v['months']:g} months.", v,
                               f"Median in signed NDAs is {med:g} months; only {pct}% of signed NDAs "
                               f"ran {v['months']:g} months or longer."))
    for c in RESTRICTIVE:
        v = terms.get(c) or {}
        if not v.get("present"):
            continue
        cs = st["clauses"][c]
        sev = "high" if cs["present_pct"] < 10 else "medium"
        dur = f" ({v['months']:g} months)" if v.get("months") else ""
        flags.append(_flag(c, sev, f"Contains a {c.replace('_', ' ')} clause{dur}.", v,
                           f"Present in only {cs['present_pct']}% of the {n} NDAs we signed."
                           + (f" When present, median {_median(cs['months']):g} months." if cs["months"] else "")))
    for c, sev in PROTECTIVE.items():
        v = terms.get(c) or {}
        if v.get("present"):
            continue
        cs = st["clauses"][c]
        flags.append(_flag(c, sev, f"No {c.replace('_', ' ')} carve-out.", None,
                           f"{cs['present_pct']}% of the NDAs we signed include one."))
    law_share = round(100 * st["law"].get(law_norm, 0) / max(n, 1))
    if law_norm == "unknown":
        flags.append(_flag("governing_law", "low", "No governing law found.", None, None,
                           ["governing_law", "jurisdiction_or_arbitration"]))
    elif law_share < 3:
        top = ", ".join(f"{k} ({v})" for k, v in list(st["law"].items())[:4])
        flags.append(_flag("governing_law", "medium", f"Governing law is {law_norm}.",
                           {"quote": terms.get("governing_law")},
                           f"Only {law_share}% of signed NDAs use it. Most common: {top}.",
                           ["governing_law", "jurisdiction_or_arbitration"]))
    reps = terms.get("representatives_scope") or ""
    if not REPS_OK.search(reps):
        flags.append(_flag("representatives_scope", "high",
                           "Representatives don't clearly include Ion's investors / LPs / co-investors / financing sources.",
                           {"quote": reps or None},
                           "Ion's single most frequent redline: adding investors/LPs/co-investors to Representatives."))
    flags = _merge_durations(flags, terms)
    flags = _merge_model_notes(flags, terms.get("other_unusual"))
    order = {"high": 0, "medium": 1, "low": 2}
    return sorted(flags, key=lambda f: order[f["severity"]])


def analyze(source: dict) -> dict:
    ext = dce_post("/internal/nda/extract-terms", source)
    if not ext.get("ok"):
        raise NdaError(ext.get("error") or "term extraction failed")
    terms, law = ext["terms"], ext.get("governing_law_normalized") or "unknown"
    if not terms.get("is_nda"):
        return {"ok": False, "source": ext.get("source_name"),
                "error": f"This doesn't look like an NDA (read as: {terms.get('doc_type')})."}
    with get_conn() as conn:
        cur = conn.cursor(cursor_factory=psycopg2.extras.DictCursor)
        st = _stats(cur)
        flags = build_flags(terms, law, st)
        topics = sorted({t for f in flags for t in f["_history_topics"]})
        hist = _history(cur, topics)
        tpl = _template(cur, terms.get("direction"), law)
        asks = _history(cur, ["representatives_scope", "return_or_destroy", "agreement_term", "remedies_injunctive_relief",
                              "retention_exceptions", "compelled_disclosure", "clickthrough_supersede", "notices",
                              "indemnity_or_liquidated_damages", "fees_and_costs", "standard_of_care",
                              "representatives_liability"], limit=1)
        prior = _prior_with_counterparty(cur, terms.get("counterparty"))
    for f in flags:
        f["ion_history"] = {t: hist[t] for t in f.pop("_history_topics") if t in hist}
        tq = ((tpl or {}).get("terms") or {}).get(f["topic"]) or {}
        if isinstance(tq, dict) and tq.get("quote"):
            f["ion_template_wording"] = tq["quote"]
    return {
        "ok": True,
        "source": ext.get("source_name"),
        "nda": {k: terms.get(k) for k in ("counterparty", "ion_entity", "paper", "direction", "scope", "signed_date")}
               | {"governing_law": law,
                  "confidentiality_term": (terms.get("confidentiality_term") or {}).get("summary"),
                  "representatives_scope": terms.get("representatives_scope")},
        "flags": flags,
        "ion_standard_asks": {t: {k: v for k, v in h.items() if k != "examples"}
                              | {"example": (h.get("examples") or [{}])[0].get("change")}
                              for t, h in asks.items()},
        "previous_ndas_with_this_counterparty": prior,
        "ion_template": (tpl or {}).get("file"),
        "corpus": f"{st['n']} NDAs Ion signed (SharePoint 'NDAs and Mandate Letters'), refreshed weekly",
        "how_to_use": (
            "Present the flags highest-severity first, each with the incoming wording, the norm, and Ion's "
            "track record (how often Ion asked and how often it was accepted); `also_noted` on a flag is the "
            "reviewing model's extra reasoning on the same point -- fold it in, don't list it separately. ion_standard_asks are Ion's "
            "usual redlines that the term extraction can't detect (e.g. return->destroy, standard of care, data-room "
            "clickthrough, notices, bond waiver in remedies): check the NDA text for those yourself. Propose "
            "concrete edits, each as {find: exact text copied from the NDA (within one paragraph), replace: "
            "new text} or {insert_after: exact text, text: new paragraph}, prefer Ion's signed_wording / "
            "ion_template_wording, and ask the user to agree before calling create_nda_redline."),
    }
