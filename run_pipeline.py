"""Run the reasoning pipeline (repair CSP -> Bayes net -> coding CSP) on extractor output.

Usage:
    python extract_spine_levels.py --input data/test_set.csv --runs 5 --output outputs/extractions.xlsx
    python run_pipeline.py --extractions outputs/extractions.xlsx --out outputs/pipeline.csv
    python evaluate.py --pred outputs/pipeline.csv --gold data/labels.csv

Ablations:
    --no-repair          skip the consistency CSP
    --no-bayes-net       deterministic vertebra -> interspace reading instead of the Bayes net
    --learn-params data/labels.csv   learn the Bayes net's parameters from labeled notes; a labeled note
                         is always processed with parameters learned from the OTHER notes (leave-one-out)
    --front-decompressions   also count decompressions at levels reached only from the front (first version)
    --soft-rules 5       coding rules become soft (cost 5 nats) instead of hard
    --first-run-only     use one extractor run per note (no agreement-based confidence)
    --flag-margin 1.0    flag a note when the best and second-best code sets are this close
    --no-bill-decompression-at-plf   do not bill decompressions at posterolateral-only fusion levels

The output also has `rules_codes`: codes from the MAP facts with no coding CSP.
"""

import argparse
import json
import math
from dataclasses import replace
from pathlib import Path

import pandas as pd

from spinecode.codes import CodingConfig, format_codes
from spinecode.learn import add, fit, note_statistics
from spinecode.pipeline import PipelineConfig, run_note


def load(path: str) -> pd.DataFrame:
    df = pd.read_excel(path) if path.endswith((".xlsx", ".xls")) else pd.read_csv(path)
    df = df.astype(object).fillna("")
    if "error" in df:
        failed = df["error"].astype(str).str.strip() != ""
        if failed.any():
            print(f"skipping {int(failed.sum())} failed extractor rows")
        df = df[~failed]
    if "run" not in df:
        df["run"] = 0
    return df


NOTE_TEXT = {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extractions", required=True, help="extractor sheet (.xlsx or .csv), one row per run")
    ap.add_argument("--out", default="outputs/pipeline.csv")
    ap.add_argument("--no-repair", action="store_true")
    ap.add_argument("--no-bayes-net", action="store_true")
    ap.add_argument("--learn-params", default=None, metavar="LABELS_CSV")
    ap.add_argument("--learn-extractions", help="extractions of the labeled notes, when --extractions is a different set")
    ap.add_argument("--front-decompressions", action="store_true")
    ap.add_argument("--soft-rules", type=float, default=None)
    ap.add_argument("--first-run-only", action="store_true")
    ap.add_argument("--flag-margin", type=float, default=1.0)
    ap.add_argument("--no-bill-decompression-at-plf", action="store_true")
    ap.add_argument("--no-material-check", action="store_true", help="ablation: trust the extractor on device vs bone graft")
    ap.add_argument("--notes", nargs="*", default=["data/test_set.csv", "data/stress_test.csv", "data/heldout_set.csv"],
                    help="note text by uid, for the material check")
    args = ap.parse_args()

    config = PipelineConfig(
        use_repair=not args.no_repair,
        use_bayes_net=not args.no_bayes_net,
        use_material_check=not args.no_material_check,
        posterior_decompression_only=not args.front_decompressions,
        rule_weight=args.soft_rules if args.soft_rules is not None else math.inf,
        flag_margin=args.flag_margin,
        coding=CodingConfig(bill_decompression_at_posterolateral_levels=not args.no_bill_decompression_at_plf),
    )
    df = load(args.extractions)
    if not args.no_material_check:
        for path in args.notes:
            if Path(path).exists():
                t = pd.read_csv(path, dtype=str).fillna("")
                NOTE_TEXT.update(zip(t["uid"], t["op_note"]))
    notes = {}
    for uid, group in df.groupby("uid", sort=False):
        runs = group.sort_values("run").to_dict("records")
        notes[uid] = runs[:1] if args.first_run_only else runs

    stats, total = {}, None
    if args.learn_params:
        gold = pd.read_csv(args.learn_params, dtype=str).fillna("")
        gold = gold[gold["gold_codes"].str.strip() != ""].set_index("uid")
        # Learn from the labeled notes' own extractions. For a new set (stress, held-out) these are
        # the test-set extractions, and every new note gets the parameters fit on all labeled notes.
        train_notes = notes
        if args.learn_extractions:
            train_df = load(args.learn_extractions)
            train_notes = {uid: g.sort_values("run").to_dict("records") for uid, g in train_df.groupby("uid", sort=False)}
        stats = {uid: note_statistics(train_notes[uid], gold.loc[uid], config) for uid in train_notes if uid in gold.index}
        if not stats:
            raise SystemExit(f"no note in the extractions has a label in {args.learn_params}; "
                             "pass --learn-extractions with the labeled notes' extractions")
        for s in stats.values():
            total = s if total is None else add(total, s)
        fusion, decompression = fit(total)
        print(f"learned from {len(stats)} labeled notes (each note is scored with the other notes' parameters):")
        print(f"  fusion         {fusion}")
        print(f"  decompression  {decompression}")

    rows = []
    for uid, runs in notes.items():
        if total is not None:
            held_out = add(total, stats[uid], sign=-1) if uid in stats else total
            config = replace(config, **dict(zip(("fusion_params", "decompression_params"), fit(held_out))))
        result = run_note(str(uid), runs, config, NOTE_TEXT.get(str(uid), ""))
        row = {"uid": uid, **result.facts.to_row()}
        row.update(
            codes=format_codes(result.codes),
            rules_codes=format_codes(result.rules_codes),
            margin=round(result.margin, 3) if math.isfinite(result.margin) else "inf",
            fact_probs=json.dumps({k: {s: round(p, 3) for s, p in v.items()} for k, v in result.fact_probs.items()}),
            flagged=result.flagged,
            flag_reason=result.flag_reason,
            runner_up=format_codes(result.runner_up),
            run_agreement=round(result.run_agreement, 3),
            n_uncertain=len(result.uncertain),
            uncertain=" / ".join(result.uncertain[:10]),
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
