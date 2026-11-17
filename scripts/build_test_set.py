"""Build the CS221 test set and its label template from data/mtsamples_spine.csv.

Keeps the lumbar and subaxial cervical operative notes our code set covers and writes:
  data/test_set.csv   uid, op_note, sample_name, description, region   (extractor input format)
  data/labels.csv     one row per test note with blank fact / code columns to fill in by hand
                      (only created if it does not exist, so labels are never overwritten)

Usage:
    python scripts/build_test_set.py
"""

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from spinecode.facts import FACT_COLUMNS  # noqa: E402

SOURCE = ROOT / "data" / "mtsamples_spine.csv"
TEST_SET = ROOT / "data" / "test_set.csv"
LABELS = ROOT / "data" / "labels.csv"

# Out of scope for our code set, with the reason (kept explicit so the report can list them)
EXCLUDED = {
    "mts-0190": "vertebroplasty (thoracic)",
    "mts-0288": "thoracic discectomy",
    "mts-0331": "scoliosis fusion T2-L2 (deformity codes)",
    "mts-0332": "scoliosis fusion T3-L5 (deformity codes)",
    "mts-0488": "C1-C3 fusion after C2 fracture (atlantoaxial codes)",
    "mts-0660": "foreign body retrieval",
    "mts-0661": "kyphoplasty / vertebroplasty",
    "mts-0668": "kyphoplasty",
    "mts-0851": "epidural hematoma evacuation",
    "mts-0921": "thoracic laminectomy",
}


def region(note: str) -> str:
    cervical = bool(re.search(r"\bC[2-7]\b|\bC[2-7]\s*-\s*\d", note))
    lumbar = bool(re.search(r"\bL[1-5]\b|\bL[1-5]\s*-\s*\d|\bS1\b", note))
    return "cervical+lumbar" if cervical and lumbar else "cervical" if cervical else "lumbar" if lumbar else "other"


def main():
    df = pd.read_csv(SOURCE)
    keep = df[~df["uid"].isin(EXCLUDED)].copy()
    keep["region"] = keep["op_note"].map(region)
    keep[["uid", "op_note", "sample_name", "description", "region"]].to_csv(TEST_SET, index=False)
    print(f"{len(keep)} of {len(df)} notes in scope -> {TEST_SET.relative_to(ROOT)}")
    for uid, why in EXCLUDED.items():
        print(f"  excluded {uid}: {why}")

    if LABELS.exists():
        print(f"{LABELS.relative_to(ROOT)} already exists; not overwritten")
        return
    labels = keep[["uid", "sample_name"]].copy()
    for col in FACT_COLUMNS + ["gold_codes", "labeler", "confidence", "notes"]:
        labels[col] = ""
    labels.to_csv(LABELS, index=False)
    print(f"label template -> {LABELS.relative_to(ROOT)} (fill in by hand; see LABELING.md)")


if __name__ == "__main__":
    main()
