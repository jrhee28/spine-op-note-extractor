"""Inter-annotator agreement between two label files (e.g. the draft labels and James's blind labels).

    python scripts/label_agreement.py data/labels.csv data/labels_double_JR.csv

Only notes with gold codes in BOTH files count. Reports:
  - exact agreement on the full code set (with units)
  - Cohen's kappa on code presence (per note x code in either file), which corrects for chance
  - exact agreement per fact column
and lists every disagreement so the two labelers can settle it.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from spinecode.codes import parse_codes  # noqa: E402
from spinecode.facts import FACT_COLUMNS, INTERSPACE_FACTS, parse_interspaces  # noqa: E402
from spinecode.levels import parse_levels  # noqa: E402


def cohens_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def agreement(first: pd.DataFrame, second: pd.DataFrame) -> tuple[dict, list]:
    a = first[first["gold_codes"].str.strip() != ""].set_index("uid")
    b = second[second["gold_codes"].str.strip() != ""].set_index("uid")
    shared = [u for u in a.index if u in b.index]
    exact, pres_a, pres_b, diffs = 0, [], [], []
    facts_ok = {c: 0 for c in FACT_COLUMNS}
    for u in shared:
        ca, cb = parse_codes(a.loc[u, "gold_codes"]), parse_codes(b.loc[u, "gold_codes"])
        exact += ca == cb
        for code in sorted(set(ca) | set(cb)):
            pres_a.append(code in ca)
            pres_b.append(code in cb)
        if ca != cb:
            diffs.append(f"{u}: codes {a.loc[u, 'gold_codes']}  vs  {b.loc[u, 'gold_codes']}")
        for c in FACT_COLUMNS:
            parse = parse_interspaces if c in INTERSPACE_FACTS else parse_levels
            fa, fb = parse(a.loc[u].get(c, "")), parse(b.loc[u].get(c, ""))
            facts_ok[c] += fa == fb
            if fa != fb:
                diffs.append(f"{u}: {c} {a.loc[u].get(c, '') or '-'}  vs  {b.loc[u].get(c, '') or '-'}")
    n = len(shared)
    summary = {"notes labeled by both": n,
               "code set exact agreement": exact / n if n else float("nan"),
               "Cohen's kappa (code presence)": cohens_kappa(pres_a, pres_b)}
    summary.update({f"fact {c} agreement": facts_ok[c] / n for c in FACT_COLUMNS if n})
    return summary, diffs


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    first, second = (pd.read_csv(p, dtype=str).fillna("") for p in sys.argv[1:3])
    summary, diffs = agreement(first, second)
    if not summary["notes labeled by both"]:
        sys.exit("No note has gold codes in both files yet. Fill in the second file first.")
    for k, v in summary.items():
        print(f"{k:<45} {v:.3f}" if isinstance(v, float) else f"{k:<45} {v}")
    print("\nDisagreements to settle:" if diffs else "\nNo disagreements.")
    for d in diffs:
        print("  " + d)


if __name__ == "__main__":
    main()
