"""Walk one note through the whole pipeline and print every step (for the video and for debugging).

    python demo.py --uid mts-0277                                     # saved LLM runs, no API needed
    python demo.py --uid stress-0005 --extractions outputs/extractions_small_stress.csv --notes data/stress_test.csv
    python demo.py --note my_note.txt --small                         # small local model, no API
    python demo.py --note my_note.txt --live --runs 3                 # LLM from .env (costs a few cents)

Prints: the procedure section of the note, what each extractor run read, the repairs the
consistency CSP made, the interspace probabilities from the Bayes net, the final codes with their
meaning, the rule check, the margin and flag reason, and the one question it would ask.
"""

import argparse
import textwrap
from pathlib import Path

import pandas as pd

from spinecode.codes import CODE_TABLE, format_codes, rule_violations
from spinecode.keywords import procedure_section
from spinecode.pipeline import PipelineConfig, run_note
from spinecode.questions import best_question, question_text

SHOWN_FIELDS = ["TLIF", "PLIF", "PosterolateralFusion", "ALIF", "XLIF", "ACDF", "CDA", "InterbodyDevice",
                "InstrumentedFusion", "AnteriorPlate", "AnyDecompression", "PartialDecompression",
                "TranspedicularDecompression", "RevisionDecompression", "AnteriorHardwareRemoval"]


def heading(text):
    print(f"\n=== {text} " + "=" * max(0, 70 - len(text)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--uid")
    ap.add_argument("--extractions", default="results/extractions_gptoss120b.csv")
    ap.add_argument("--notes", default="data/test_set.csv")
    ap.add_argument("--note", help="a text file with one op note")
    ap.add_argument("--small", action="store_true", help="read the note with the small local model")
    ap.add_argument("--live", action="store_true", help="read the note with the LLM in .env")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    if args.note:
        uid, text = Path(args.note).stem, Path(args.note).read_text()
        if args.small:
            from spinecode.small_extractor import SmallExtractor, training_examples
            from spinecode.synthetic import generate
            model_path = Path("outputs/small_extractor.json")
            model = (SmallExtractor.load(model_path) if model_path.exists()
                     else SmallExtractor().fit(training_examples(generate(1500, 7, "train"))))
            runs = [model.extract(text)]
        elif args.live:
            import extract_spine_levels as ex
            ex.CLIENT = ex._make_client()
            runs = [ex.to_row(ex.call_llm(text)[0]) for _ in range(args.runs)]
        else:
            ap.error("--note needs --small or --live")
    else:
        if not args.uid:
            ap.error("give --uid (saved runs) or --note")
        from run_pipeline import load
        df = load(args.extractions)
        runs = df[df["uid"] == args.uid].sort_values("run").to_dict("records")
        if not runs:
            ap.error(f"no extractor rows for {args.uid} in {args.extractions}")
        notes = pd.read_csv(args.notes, dtype=str).fillna("").set_index("uid")["op_note"]
        uid, text = args.uid, notes.get(args.uid, "")

    heading(f"Note {uid}: procedure section")
    print(textwrap.indent(procedure_section(text).strip()[:1500], "  "))

    heading(f"What the extractor read ({len(runs)} run{'s' if len(runs) > 1 else ''})")
    for i, run in enumerate(runs):
        read = {f: run.get(f, "") for f in SHOWN_FIELDS if str(run.get(f, "")).strip() not in ("", "nan")}
        print(f"  run {i}: " + ("; ".join(f"{k}={v}" for k, v in read.items()) or "(nothing)"))

    result = run_note(uid, runs, PipelineConfig(), text)

    heading("Consistency CSP repairs")
    print(textwrap.indent("\n".join(result.edits) or "none needed", "  "))

    heading("Bayes net: interspace probabilities")
    for fact, probs in result.fact_probs.items():
        if probs:
            print(f"  {fact:<28} " + ", ".join(f"{s} {p:.2f}" for s, p in sorted(probs.items())))

    heading("Codes (coding CSP)")
    for code, n in sorted(result.codes.items()):
        print(f"  {code}{' x' + str(n) if n > 1 else ''}  {CODE_TABLE.get(code, '?')}")
    problems = rule_violations(result.codes)
    print(f"  rule check: {'clean' if not problems else '; '.join(problems)}")
    print(f"  margin to runner-up: {result.margin:.2f} nats" + (f" (runner-up: {format_codes(result.runner_up)})" if result.runner_up else ""))
    print(f"  extractor runs agreeing: {result.run_agreement:.0%}")

    heading("Decision")
    if result.flagged:
        print(f"  FLAG FOR REVIEW: {result.flag_reason}")
        q, value = best_question(result.worlds)
        if q:
            print(f"  question to ask the coder: {question_text(q)}  (expected confidence gain {value:.2f})")
    else:
        print(f"  submit: {format_codes(result.codes) or '(no codes)'}")


if __name__ == "__main__":
    main()
