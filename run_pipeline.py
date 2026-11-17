"""Run the reasoning pipeline (repair CSP -> Bayes net -> coding CSP) on extractor output.

Usage:
    python extract_spine_levels.py --input data/test_set.csv --runs 5 --output outputs/extractions.xlsx
    python run_pipeline.py --extractions outputs/extractions.xlsx --out outputs/pipeline.csv
    python evaluate.py --pred outputs/pipeline.csv --gold data/labels.csv

Ablations:
    --no-repair          skip the consistency CSP
    --soft-rules 5       coding rules become soft (cost 5 nats) instead of hard
    --first-run-only     use one extractor run per note (no agreement-based confidence)
    --flag-margin 1.0    flag a note when the best and second-best code sets are this close
    --no-bill-decompression-at-plf   do not bill decompressions at posterolateral-only fusion levels

The output also has `rules_codes`: codes from the MAP facts with no coding CSP.
"""

import argparse
import math
from pathlib import Path

import pandas as pd

from spinecode.codes import CodingConfig, format_codes
from spinecode.pipeline import PipelineConfig, run_note


def load(path: str) -> pd.DataFrame:
    df = pd.read_excel(path) if path.endswith((".xlsx", ".xls")) else pd.read_csv(path)
    df = df.fillna("")
    if "error" in df:
        failed = df["error"].astype(str).str.strip() != ""
        if failed.any():
            print(f"skipping {int(failed.sum())} failed extractor rows")
        df = df[~failed]
    if "run" not in df:
        df["run"] = 0
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extractions", required=True, help="extractor sheet (.xlsx or .csv), one row per run")
    ap.add_argument("--out", default="outputs/pipeline.csv")
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--soft-rules", type=float, default=None)
    ap.add_argument("--first-run-only", action="store_true")
    ap.add_argument("--flag-margin", type=float, default=1.0)
    ap.add_argument("--no-bill-decompression-at-plf", action="store_true")
    args = ap.parse_args()

    config = PipelineConfig(
        use_repair=not args.no_repair,
        rule_weight=args.soft_rules if args.soft_rules is not None else math.inf,
        flag_margin=args.flag_margin,
        coding=CodingConfig(bill_decompression_at_posterolateral_levels=not args.no_bill_decompression_at_plf),
    )
    df = load(args.extractions)
    rows = []
    for uid, group in df.groupby("uid", sort=False):
        runs = group.sort_values("run").to_dict("records")
        if args.first_run_only:
            runs = runs[:1]
        result = run_note(str(uid), runs, config)
        row = {"uid": uid, **result.facts.to_row()}
        row.update(
            codes=format_codes(result.codes),
            rules_codes=format_codes(result.rules_codes),
            margin=round(result.margin, 3) if math.isfinite(result.margin) else "inf",
            flagged=result.flagged,
            n_runs=result.n_runs,
            n_edits=result.n_edits,
            edits=" / ".join(result.edits[:20]),
        )
        rows.append(row)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    flagged = sum(r["flagged"] for r in rows)
    print(f"{len(rows)} notes -> {out}   flagged for review: {flagged}")


if __name__ == "__main__":
    main()
