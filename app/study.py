"""User study: each tester codes the same few labeled notes, half with Spine Coder and half on their own.

The notes and their saved extractor runs are in data/study_set.csv and data/study_extractions.csv
(scripts/build_study_set.py). Conditions alternate note by note, and testers with odd and even access
code ids start with different conditions, so every note is coded both ways across testers. Time is
counted from the note opening to Submit; accuracy is exact match against the gold codes, which testers
see only once they finish.
"""

from functools import lru_cache
from statistics import median

import pandas as pd

from spinecode.codes import parse_codes

from . import store
from .config import ROOT

CONDITIONS = ("tool", "manual")
LABEL = {"tool": "With Spine Coder", "manual": "On your own"}


@lru_cache(maxsize=1)
def notes() -> list:
    path = ROOT / "data" / "study_set.csv"
    return pd.read_csv(path, dtype=str).fillna("").to_dict("records") if path.exists() else []


@lru_cache(maxsize=1)
def runs_by_uid() -> dict:
    path = ROOT / "data" / "study_extractions.csv"
    if not path.exists():
        return {}
    df = pd.read_csv(path).astype(object).fillna("")
    return {uid: g.sort_values("run").to_dict("records") for uid, g in df.groupby("uid", sort=False)}


def condition(code_id: int, index: int) -> str:
    first = code_id % 2
    return CONDITIONS[(first + index) % 2]


def done(code_id: int) -> dict:
    return {r["idx"]: r for r in store.rows("SELECT * FROM study WHERE code_id = ? ORDER BY idx", (code_id,))}


def record(code_id: int, index: int, cond: str, seconds: float, final: str, review_id: int) -> bool:
    """Save one study answer; False if this note was already answered (a resubmit doesn't count twice)."""
    if index in done(code_id):
        return False
    gold = notes()[index]["gold_codes"]
    store.run("INSERT INTO study (code_id, idx, uid, condition, ts, seconds, final_codes, gold_codes, exact, review_id) "
              "VALUES (?,?,?,?,?,?,?,?,?,?)",
              (code_id, index, notes()[index]["uid"], cond, store.now(), round(seconds, 1), final, gold,
               int(parse_codes(final) == parse_codes(gold)), review_id))
    return True


def _stats(rows: list) -> dict:
    secs = [float(r["seconds"]) for r in rows]
    return {"n": len(rows), "exact": sum(int(r["exact"]) for r in rows),
            "median_seconds": round(median(secs), 1) if secs else None,
            "mean_seconds": round(sum(secs) / len(secs), 1) if secs else None}


def summary_for(code_id: int) -> dict:
    rows = list(done(code_id).values())
    return {
        "conditions": [{"condition": c, "label": LABEL[c], **_stats([r for r in rows if r["condition"] == c])} for c in CONDITIONS],
        "notes": [{"index": r["idx"], "title": notes()[r["idx"]]["title"], "condition": LABEL[r["condition"]],
                   "seconds": r["seconds"], "yours": r["final_codes"], "reference": r["gold_codes"], "exact": bool(r["exact"])}
                  for r in rows],
    }


def admin_summary() -> dict:
    rows = store.rows("SELECT s.*, c.label FROM study s JOIN access_codes c ON c.id = s.code_id ORDER BY c.label, s.idx")
    testers = []
    for label in sorted({r["label"] for r in rows}):
        mine = [r for r in rows if r["label"] == label]
        testers.append({"label": label, "done": len(mine),
                        **{c: _stats([r for r in mine if r["condition"] == c]) for c in CONDITIONS}})
    return {"total_notes": len(notes()), "testers": testers,
            "overall": {c: _stats([r for r in rows if r["condition"] == c]) for c in CONDITIONS},
            "per_note": [{"title": n["title"], **{c: _stats([r for r in rows if r["idx"] == i and r["condition"] == c]) for c in CONDITIONS}}
                         for i, n in enumerate(notes())],
            }
