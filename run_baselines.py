"""Non-LLM baselines and the oracle.

    keyword  regex/keyword rules on the note's procedure list -> facts -> codes
    oracle   hand-labeled facts -> codes (the ceiling if extraction were perfect)

Usage:
    python run_baselines.py keyword --input data/test_set.csv --out outputs/keyword.csv
    python run_baselines.py oracle  --labels data/labels.csv --out outputs/oracle.csv
    python run_baselines.py oracle  --labels data/expert_cases.csv --key case_id --out outputs/oracle_expert.csv
"""

import argparse
from pathlib import Path

import pandas as pd

from spinecode.codes import CodingConfig, format_codes, facts_to_codes
from spinecode.facts import Facts
from spinecode.keywords import extract


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("method", choices=["keyword", "oracle"])
    ap.add_argument("--input", default="data/test_set.csv", help="notes CSV (keyword): uid, op_note")
    ap.add_argument("--labels", default="data/labels.csv", help="labeled facts CSV (oracle)")
    ap.add_argument("--key", default="uid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-bill-decompression-at-plf", action="store_true")
    args = ap.parse_args()
    config = CodingConfig(bill_decompression_at_posterolateral_levels=not args.no_bill_decompression_at_plf)

    rows = []
    if args.method == "keyword":
        notes = pd.read_csv(args.input)
        for uid, note in zip(notes.iloc[:, 0], notes.iloc[:, 1]):
            facts = extract(str(note))
            rows.append({args.key: uid, **facts.to_row(), "codes": format_codes(facts_to_codes(facts, config))})
    else:
        labels = pd.read_csv(args.labels, dtype=str).fillna("")
        for _, r in labels.iterrows():
            facts = Facts.from_row(r)
            rows.append({args.key: r[args.key], **facts.to_row(), "codes": format_codes(facts_to_codes(facts, config))})

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
