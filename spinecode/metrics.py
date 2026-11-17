"""Evaluation metrics: code-set exact match, micro P/R/F1 over code units, fact set P/R/F1, rule violations."""

from collections import Counter

import pandas as pd

from .codes import parse_codes, rule_violations
from .facts import FACT_COLUMNS, INTERSPACE_FACTS, parse_interspaces
from .levels import parse_levels


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 1.0
    r = tp / (tp + fn) if tp + fn else 1.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def code_counts(pred: Counter, gold: Counter):
    """True positives / false positives / false negatives over code units (22853 x2 counts as 2)."""
    tp = sum((pred & gold).values())
    return tp, sum(pred.values()) - tp, sum(gold.values()) - tp


def evaluate(pred: pd.DataFrame, gold: pd.DataFrame, key: str = "uid", pred_codes: str = "codes",
             gold_codes: str = "gold_codes") -> tuple[dict, pd.DataFrame]:
    """Compare predictions to gold labels on the rows present in both (and labeled with gold codes)."""
    gold = gold[gold[gold_codes].fillna("").astype(str).str.strip() != ""]
    merged = gold.merge(pred, on=key, how="inner", suffixes=("_gold", "_pred"))
    rows = []
    totals = Counter()
    fact_totals = {c: Counter() for c in FACT_COLUMNS}
    for _, r in merged.iterrows():
        g = parse_codes(r[gold_codes])
        p = parse_codes(r[pred_codes])
        tp, fp, fn = code_counts(p, g)
        totals.update(tp=tp, fp=fp, fn=fn, exact=int(p == g), violations=int(bool(rule_violations(p))))
        row = {key: r[key], "exact": p == g, "pred": r[pred_codes], "gold": r[gold_codes],
               "missing": "; ".join(sorted((g - p).elements())), "extra": "; ".join(sorted((p - g).elements())),
               "violations": "; ".join(rule_violations(p))}
        for c in FACT_COLUMNS:
            gc, pc = f"{c}_gold", f"{c}_pred"
            if gc not in r or pc not in r:
                continue
            parse = parse_interspaces if c in INTERSPACE_FACTS else parse_levels
            gs, ps = parse(r[gc]), parse(r[pc])
            fact_totals[c].update(tp=len(gs & ps), fp=len(ps - gs), fn=len(gs - ps), exact=int(gs == ps), n=1)
            row[f"{c}_ok"] = gs == ps
        if "flagged" in r:
            row["flagged"] = bool(r["flagged"])
        rows.append(row)

    n = len(merged)
    p, rcl, f = _prf(totals["tp"], totals["fp"], totals["fn"])
    summary = {
        "notes": n,
        "code_set_exact_match": totals["exact"] / n if n else float("nan"),
        "code_precision": p, "code_recall": rcl, "code_f1": f,
        "notes_with_rule_violations": totals["violations"] / n if n else float("nan"),
    }
    for c, t in fact_totals.items():
        if t["n"]:
            summary[f"fact_{c}_exact"] = t["exact"] / t["n"]
            summary[f"fact_{c}_f1"] = _prf(t["tp"], t["fp"], t["fn"])[2]
    per_note = pd.DataFrame(rows)
    if "flagged" in per_note and per_note["flagged"].any():
        kept = per_note[~per_note["flagged"]]
        summary["flagged_rate"] = per_note["flagged"].mean()
        summary["exact_match_on_unflagged"] = kept["exact"].mean() if len(kept) else float("nan")
    return summary, per_note
