"""Score predictions against hand labels.

Usage:
    python evaluate.py --pred outputs/pipeline.csv --gold data/labels.csv
    python evaluate.py --pred outputs/oracle_expert.csv --gold data/expert_cases.csv --key case_id

--pred needs a key column, a `codes` column ('22633; 22853 x2') and optionally the fact columns
(posterior_interbody, posterolateral, ...) and `flagged`. --gold needs the key, `gold_codes`, and
optionally the same fact columns. Writes a per-note CSV next to --pred.
"""

import argparse
from pathlib import Path

import pandas as pd

from spinecode.metrics import evaluate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--key", default="uid")
    ap.add_argument("--pred-codes", default="codes")
    args = ap.parse_args()

    pred = pd.read_csv(args.pred, dtype=str).fillna("")
    if "flagged" in pred:
        pred["flagged"] = pred["flagged"].str.lower().eq("true")
    gold = pd.read_csv(args.gold, dtype=str).fillna("")
    summary, per_note = evaluate(pred, gold, key=args.key, pred_codes=args.pred_codes)

    width = max(len(k) for k in summary)
    for k, v in summary.items():
        print(f"{k:<{width}}  {v:.3f}" if isinstance(v, float) else f"{k:<{width}}  {v}")
    out = Path(args.pred).with_name(Path(args.pred).stem + "_eval.csv")
    per_note.to_csv(out, index=False)
    print(f"\nper-note results -> {out}")


if __name__ == "__main__":
    main()
