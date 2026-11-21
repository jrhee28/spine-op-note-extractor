"""Make a review sheet for the draft labels, hardest notes first.

    python scripts/make_review_sheet.py            # -> outputs/label_review.html (open in a browser)

The labels in data/labels.csv are drafts (labeler = claude-draft). Every note needs a human check
before the numbers count. This page shows, for each note, the procedure section of the note, the
draft facts and codes, and what the methods predicted. Notes where the methods disagree with the
draft come first: those are where a label error would change a result.

To review: open data/labels.csv, fix any wrong fact or code, and change `labeler` to
`claude-draft, reviewed <initials>` (or your initials if you relabeled it from scratch).
"""

import html
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from spinecode.codes import parse_codes  # noqa: E402
from spinecode.facts import FACT_COLUMNS  # noqa: E402
from spinecode.keywords import procedure_section  # noqa: E402

PREDICTIONS = {"LLM pipeline": "outputs/pipeline.csv", "LLM codes + list": "results/predictions/llm_codes_candidates_gptoss120b.csv",
               "keyword": "outputs/keyword.csv", "small extractor": "outputs/pipeline_small.csv"}


def main():
    labels = pd.read_csv(ROOT / "data" / "labels.csv", dtype=str).fillna("")
    notes = pd.read_csv(ROOT / "data" / "test_set.csv", dtype=str).fillna("").set_index("uid")["op_note"]
    preds = {}
    for name, path in PREDICTIONS.items():
        p = ROOT / path
        if p.exists():
            preds[name] = pd.read_csv(p, dtype=str).fillna("").set_index("uid")["codes"]

    rows = []
    for _, r in labels.iterrows():
        gold = parse_codes(r["gold_codes"])
        disagree = [n for n, s in preds.items() if r["uid"] in s.index and parse_codes(s[r["uid"]]) != gold]
        rows.append((len(disagree), r, disagree))
    rows.sort(key=lambda t: (-t[0], t[1]["uid"]))

    parts = ["<!doctype html><meta charset=utf-8><title>Label review</title>",
             "<style>body{font:14px/1.45 system-ui;margin:24px;max-width:1100px}pre{white-space:pre-wrap;background:#f6f6f4;padding:8px}"
             "table{border-collapse:collapse}td,th{border:1px solid #ddd;padding:3px 6px;text-align:left}.d{color:#b42318}</style>",
             f"<h1>Label review ({len(rows)} notes)</h1><p>Notes where more methods disagree with the draft come first. "
             "Fix data/labels.csv and set labeler to <code>claude-draft, reviewed &lt;initials&gt;</code>.</p>"]
    for n, r, disagree in rows:
        reviewed = "reviewed" in r["labeler"] or (r["labeler"] and "claude" not in r["labeler"])
        parts.append(f"<h2>{html.escape(r['uid'])}: {html.escape(r['sample_name'])} "
                     f"{'(reviewed)' if reviewed else ''}</h2>")
        parts.append(f"<pre>{html.escape(procedure_section(notes.get(r['uid'], ''))[:2500])}</pre>")
        facts = "".join(f"<tr><th>{c}</th><td>{html.escape(r.get(c, ''))}</td></tr>" for c in FACT_COLUMNS if r.get(c, ""))
        parts.append(f"<table>{facts}<tr><th>draft codes</th><td><b>{html.escape(r['gold_codes'])}</b></td></tr>")
        for name, s in preds.items():
            if r["uid"] in s.index:
                cls = " class=d" if name in disagree else ""
                parts.append(f"<tr><th>{name}</th><td{cls}>{html.escape(s[r['uid']])}</td></tr>")
        parts.append(f"<tr><th>label notes</th><td>{html.escape(r['notes'])}</td></tr></table>")
    out = ROOT / "outputs" / "label_review.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts))
    done = sum(1 for _, r, _ in rows if "reviewed" in r["labeler"] or (r["labeler"] and "claude" not in r["labeler"]))
    print(f"{done} of {len(rows)} labels reviewed -> {out}")


if __name__ == "__main__":
    main()
