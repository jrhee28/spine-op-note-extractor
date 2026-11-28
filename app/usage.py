"""Spend and caps for the course LLM.

Two sources of truth, in this order:
  1. The course proxy's own count: GET /key/info -> spend (all uses of the key). The app's spend is
     that number minus a baseline recorded the first time the app sees it.
  2. The app's ledger: tokens of every call it made, priced at an estimate. Used to split spend by
     tester, and as the fallback when the proxy cannot be reached.

The cloud reader stops when the app's spend reaches APP_BUDGET_USD. If the proxy cannot confirm
spend, the ledger estimate decides, so an outage never lifts the cap.
"""

import json
import os
import time
import urllib.request

from . import store
from .config import settings

PROXY_INFO_URL = "https://cs221-proxy-stanford.northcentralus.cloudapp.azure.com/key/info"
_cache = {"at": 0.0, "value": None}


class LimitReached(Exception):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind, self.message = kind, message


def fetch_proxy_info():
    """{'spend': float, 'max_budget': float} from the course proxy, or None if it cannot be read."""
    key = os.environ.get("CS221_API_KEY", "")
    if os.environ.get("LLM_PROVIDER", "").strip().lower() != "cs221" or not key:
        return None
    try:
        req = urllib.request.Request(PROXY_INFO_URL, headers={"Authorization": f"Bearer {key}"})
        with urllib.request.urlopen(req, timeout=8) as res:
            info = json.load(res)
        info = info.get("info", info)
        return {"spend": float(info["spend"]), "max_budget": float(info.get("max_budget") or 0)}
    except Exception:
        return None


def proxy_info(max_age: float = 60.0):
    if time.time() - _cache["at"] > max_age:
        _cache.update(at=time.time(), value=fetch_proxy_info())
    return _cache["value"]


def estimate_usd(tokens_in: int, tokens_out: int) -> float:
    s = settings()
    return (tokens_in * s.price_in + tokens_out * s.price_out) / 1_000_000


def spend() -> dict:
    """The app's spend against its budget, and where the number comes from."""
    s = settings()
    info = proxy_info()
    estimate = float(store.estimated_spend())
    if info is not None:
        baseline = store.get_meta("spend_baseline")
        if baseline is None:
            store.set_meta("spend_baseline", info["spend"])
            store.set_meta("spend_baseline_at", store.now())
            baseline = info["spend"]
        spent, source = max(0.0, info["spend"] - float(baseline)), "proxy"
    else:
        spent, source = estimate, "estimate"
    return {
        "spent": round(spent, 4), "budget": s.budget_usd, "left": round(max(0.0, s.budget_usd - spent), 4),
        "percent": round(100 * spent / s.budget_usd, 1) if s.budget_usd else 100.0, "source": source,
        "estimate": round(estimate, 4), "since": store.get_meta("spend_baseline_at", ""),
        "key_spend": info["spend"] if info else None, "key_budget": info["max_budget"] if info else None,
    }


def check_cloud(user: dict) -> None:
    """Raise LimitReached if this tester may not use the course LLM right now."""
    s = settings()
    today = store.cloud_notes(user["id"], store.today())
    if today >= user["daily_cap"]:
        raise LimitReached("daily", f"You have used all {user['daily_cap']} course LLM notes for today. "
                                    "They reset at midnight UTC.")
    if store.cloud_notes(user["id"]) >= user["total_cap"]:
        raise LimitReached("total", f"This access code has used all {user['total_cap']} of its course LLM notes.")
    if store.cloud_notes(day=store.today()) >= s.global_daily_cap:
        raise LimitReached("global", "The tool has reached today's limit across all testers. It resets at midnight UTC.")
    if spend()["spent"] >= s.budget_usd:
        raise LimitReached("budget", "The tool has used its whole course LLM budget.")
    _warn_if_needed()


def _warn_if_needed() -> None:
    """Post once to USAGE_WEBHOOK_URL when spend crosses 50%, 80% and 100% (off unless the URL is set)."""
    s = settings()
    if not s.webhook:
        return
    pct, sent = spend()["percent"], int(store.get_meta("warned_at", "0"))
    for level in (100, 80, 50):
        if pct >= level > sent:
            store.set_meta("warned_at", level)
            try:
                body = json.dumps({"text": f"Spine Coder has used {pct:.0f}% of its ${s.budget_usd:.0f} course LLM budget."}).encode()
                urllib.request.urlopen(urllib.request.Request(s.webhook, data=body, headers={"Content-Type": "application/json"}), timeout=5)
            except Exception:
                pass
            break


def summary() -> dict:
    s = settings()
    today = store.today()
    codes = store.rows("""
        SELECT c.id, c.label, c.hint, c.daily_cap, c.total_cap, c.active, c.is_admin, c.last_used,
               (SELECT COUNT(*) FROM notes n WHERE n.code_id = c.id AND n.reader = 'cloud' AND n.day = ?) AS today,
               (SELECT COUNT(*) FROM notes n WHERE n.code_id = c.id AND n.reader = 'cloud') AS total,
               (SELECT COUNT(*) FROM notes n WHERE n.code_id = c.id AND n.reader = 'local') AS local_total,
               (SELECT COALESCE(SUM(est_usd), 0) FROM llm_calls l WHERE l.code_id = c.id) AS est_usd
        FROM access_codes c ORDER BY c.is_admin DESC, c.created""", (today,))
    events = store.rows("""
        SELECT * FROM (
            SELECT n.ts, c.label, 'Coded a note' AS event, n.reader, n.status || ': ' || n.suggested AS detail, n.seconds
            FROM notes n JOIN access_codes c ON c.id = n.code_id
            UNION ALL
            SELECT r.ts, c.label, 'Submitted codes', '', r.final_codes || CASE r.edited WHEN 1 THEN ' (edited)' ELSE '' END, r.seconds
            FROM reviews r JOIN access_codes c ON c.id = r.code_id) AS e
        ORDER BY ts DESC LIMIT 50""")
    feedback = []
    for r in store.rows("SELECT r.ts, c.label, r.final_codes, r.detail FROM reviews r JOIN access_codes c ON c.id = r.code_id ORDER BY r.ts DESC LIMIT 200"):
        fb = json.loads(r["detail"] or "{}").get("feedback")
        if fb:
            feedback.append({"ts": r["ts"], "label": r["label"], "codes": r["final_codes"], "evidence": fb.get("evidence", ""), "comment": fb.get("comment", "")})
    return {
        "spend": spend(), "feedback": feedback[:50],
        "today": {"notes": store.cloud_notes(day=today), "cap": s.global_daily_cap},
        "totals": {"notes": store.cloud_notes(), "local_notes": store.scalar("SELECT COUNT(*) FROM notes WHERE reader = 'local'") or 0,
                   "reviews": store.scalar("SELECT COUNT(*) FROM reviews") or 0},
        "codes": codes, "events": events,
    }
