"""Simulate asking a coder up to K yes/no questions on the notes the pipeline is unsure about.

    python scripts/simulate_questions.py --extractions results/extractions_gptoss120b.csv --gold data/labels.csv

The answers come from the gold facts (a perfect coder). Reports exact match after 0, 1, ... K
questions, on the flagged notes and on all notes, and writes the question asked for each note.
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from run_pipeline import load  # noqa: E402
from spinecode.codes import format_codes, parse_codes  # noqa: E402
from spinecode.facts import Facts  # noqa: E402
from spinecode.pipeline import PipelineConfig, run_note  # noqa: E402
from spinecode.questions import apply_answer, best_question, decide, question_text  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--extractions", required=True)
    ap.add_argument("--gold", default="data/labels.csv")
    ap.add_argument("--k", type=int, default=2)
    ap.add_argument("--out", default="outputs/questions.csv")
    args = ap.parse_args()

    gold = pd.read_csv(args.gold, dtype=str).fillna("").set_index("uid")
    text = {}
    for path in ("data/test_set.csv", "data/stress_test.csv", "data/heldout_set.csv"):
        t = pd.read_csv(path, dtype=str).fillna("")
        text.update(zip(t["uid"], t["op_note"]))
    df = load(args.extractions)
    rows = []
    for uid, group in df.groupby("uid", sort=False):
        if uid not in gold.index:
            continue
        result = run_note(str(uid), group.sort_values("run").to_dict("records"), PipelineConfig(), text.get(str(uid), ""))
        truth = Facts.from_row(gold.loc[uid])
        target = parse_codes(gold.loc[uid, "gold_codes"])
        worlds, codes = result.worlds, result.codes
        row = {"uid": uid, "flagged": result.flagged, "correct_0": codes == target, "codes_0": format_codes(codes)}
        for k in range(1, args.k + 1):
            q, value = best_question(worlds)
            if q is not None:
                answer = q[1] in getattr(truth, q[0])
                worlds = apply_answer(worlds, q, answer)
                codes, _ = decide(worlds)
                row[f"question_{k}"] = f"{question_text(q)} -> {'yes' if answer else 'no'}"
            row[f"correct_{k}"] = codes == target
            row[f"codes_{k}"] = format_codes(codes)
        rows.append(row)

    out = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    flagged = out[out["flagged"]]
    print(f"{len(out)} notes, {len(flagged)} flagged")
    for k in range(args.k + 1):
        print(f"after {k} question(s): exact match {out[f'correct_{k}'].mean():.1%} on all notes, "
              f"{flagged[f'correct_{k}'].mean() if len(flagged) else float('nan'):.1%} on flagged notes")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
