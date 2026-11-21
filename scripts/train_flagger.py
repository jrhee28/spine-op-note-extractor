"""Learn the review flag and compare it with the margin-only flag.

    python scripts/train_flagger.py --pipeline outputs/pipeline.csv --notes data/test_set.csv --gold data/labels.csv
    # train on the stress test, score the real notes (needs the LLM run on the stress test)
    python scripts/train_flagger.py --pipeline outputs/pipeline.csv \
        --train-pipeline outputs/pipeline_stress.csv --train-notes data/stress_test.csv --train-gold data/stress_labels.csv

Every note's risk score comes from a model that never saw that note: leave-one-note-out by default,
or a model trained on a separate labeled set (--train-*). Writes:
    outputs/<pipeline>_flagged.csv   risk, learned flag, rule trigger, and the reason for every note
    results/flag_comparison.csv      AUROC, area under the accuracy-coverage curve, and accuracy on
                                     unflagged notes at a fixed review budget, for each flag
    results/flag_curve.png           accuracy vs. coverage: margin only vs. learned (+ rule trigger)
"""

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from spinecode.codes import parse_codes  # noqa: E402
from spinecode.flagging import (FEATURES, LogisticFlagger, area_under_curve, auroc, coverage_curve,  # noqa: E402
                                leave_one_out, note_features)


def load(pipeline_csv, notes_csv, gold_csv):
    pipe = pd.read_csv(pipeline_csv, dtype=str).fillna("")
    notes = pd.read_csv(notes_csv, dtype=str).fillna("").set_index("uid")["op_note"]
    gold = pd.read_csv(gold_csv, dtype=str).fillna("").set_index("uid")["gold_codes"]
    pipe = pipe[pipe["uid"].isin(gold.index)].reset_index(drop=True)
    feats = [note_features(r, notes.get(r["uid"], "")) for r in pipe.to_dict("records")]
    X = [[f[k] for k in FEATURES] for f in feats]
    correct = [parse_codes(c) == parse_codes(gold[u]) for c, u in zip(pipe["codes"], pipe["uid"])]
    return pipe, X, feats, correct


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pipeline", default="outputs/pipeline.csv")
    ap.add_argument("--notes", default="data/test_set.csv")
    ap.add_argument("--gold", default="data/labels.csv")
    ap.add_argument("--budget", type=float, default=0.2, help="share of notes a human reviews")
    ap.add_argument("--results", default="results")
    ap.add_argument("--train-pipeline", default=None)
    ap.add_argument("--train-notes", default=None)
    ap.add_argument("--train-gold", default=None)
    args = ap.parse_args()

    pipe, X, feats, correct = load(args.pipeline, args.notes, args.gold)
    wrong = [not c for c in correct]
    if args.train_pipeline:
        _, X_train, _, correct_train = load(args.train_pipeline, args.train_notes, args.train_gold)
        model = LogisticFlagger().fit(X_train, [float(not c) for c in correct_train])
        learned = [model.risk(x) for x in X]
        print(f"flag trained on {len(X_train)} notes from {args.train_pipeline} ({sum(not c for c in correct_train)} wrong)")
    else:
        learned = leave_one_out(X, [float(w) for w in wrong])
    trigger = [f["out_of_set_terms"] > 0 for f in feats]
    with_trigger = [r + 1.0 if t else r for r, t in zip(learned, trigger)]  # triggered notes go first
    margin_risk = [f["neg_margin"] for f in feats]
    margin_trigger = [m + 100.0 if t else m for m, t in zip(margin_risk, trigger)]

    n_flag = max(1, round(args.budget * len(X)))
    rows = []
    for name, risk in (("margin only (first flag)", margin_risk), ("margin + out-of-set trigger", margin_trigger),
                       ("learned", learned), ("learned + out-of-set trigger", with_trigger)):
        curve = coverage_curve(risk, correct)
        flagged = set(sorted(range(len(risk)), key=lambda i: -risk[i])[:n_flag])
        kept = [correct[i] for i in range(len(risk)) if i not in flagged]
        caught = sum(wrong[i] for i in flagged)
        rows.append({"flag": name, "AUROC (errors ranked first)": round(auroc(risk, wrong), 3),
                     "area under accuracy-coverage curve": round(area_under_curve(curve), 3),
                     f"accuracy on unflagged at {int(args.budget * 100)}% review": round(sum(kept) / len(kept), 3),
                     f"errors caught at {int(args.budget * 100)}% review": f"{caught} of {sum(wrong)}"})
        if name.startswith("learned + "):
            best_curve = curve
        if name.startswith("margin"):
            margin_curve = curve
    table = pd.DataFrame(rows)
    print(f"{len(X)} notes, {sum(wrong)} wrong, review budget {n_flag} notes\n")
    print(table.to_string(index=False))
    print("\nweights of the model trained on all notes:", LogisticFlagger().fit(X, [float(w) for w in wrong]).weights())

    out_dir = Path(args.results)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(out_dir / "flag_comparison.csv", index=False)
    order = sorted(range(len(X)), key=lambda i: -with_trigger[i])
    flag_set = set(order[:n_flag])
    pipe["risk"] = [round(r, 3) for r in learned]
    pipe["out_of_set_trigger"] = trigger
    pipe["learned_flag"] = [i in flag_set for i in range(len(X))]
    pipe["correct"] = correct
    out = Path(args.pipeline).with_name(Path(args.pipeline).stem + "_flagged.csv")
    pipe.to_csv(out, index=False)
    print(f"\n-> {out}, {out_dir / 'flag_comparison.csv'}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(6.4, 4))
        for curve, label, color in ((margin_curve, "Margin only (first flag)", "#9a9893"), (best_curve, "Learned flag + out-of-set trigger", "#2a78d6")):
            ax.plot([c for c, _ in curve], [a for _, a in curve], label=label, color=color, lw=2)
        ax.set_xlabel("Coverage (share of notes coded automatically)")
        ax.set_ylabel("Exact match on those notes")
        ax.set_xlim(1.0, 0.3)
        ax.legend(frameon=False)
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_title("Sending the riskiest notes to review", loc="left")
        fig.tight_layout()
        fig.savefig(out_dir / "flag_curve.png", dpi=160)
        print(f"-> {out_dir / 'flag_curve.png'}")
    except ImportError:
        pass


if __name__ == "__main__":
    main()
