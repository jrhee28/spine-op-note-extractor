"""Build the held-out set: notes no design decision was ever tuned on.

All 44 MTSamples test notes were used during error analysis after the first run, so their score is
partly tuned. This set is only for the FROZEN pipeline (run it once, report it, do not change the
code because of it):

  - the 8 expert-coded cases (data/expert_cases.csv), written as short procedure-list notes; their
    gold codes come from coding educators, not from us. Their text is our summary of each source's
    scenario (see the URLs); they test the reasoning on expert answers, not reading long notes.
  - the 2 remaining MTSamples spine operations the subset filter missed (both discharge summaries:
    mts-2306 L5-S1 360 fusion, mts-2341 three-level ACDF). Labels are drafts until reviewed.

Writes data/heldout_set.csv (extractor input) and data/heldout_labels.csv.

    python scripts/build_heldout_set.py
    python extract_spine_levels.py --input data/heldout_set.csv --runs 5 --output outputs/extractions_heldout.xlsx
    python run_pipeline.py --extractions outputs/extractions_heldout.xlsx --out outputs/pipeline_heldout.csv --learn-params data/labels.csv
    python evaluate.py --pred outputs/pipeline_heldout.csv --gold data/heldout_labels.csv
"""

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from spinecode.facts import FACT_COLUMNS  # noqa: E402

MTSAMPLES_EXTRA = {
    "mts-2306": {
        "posterior_interbody": "L5-S1", "posterolateral": "L5-S1", "interbody_device": "L5-S1",
        "posterior_instrumented": "L5 | S1", "decompression_full": "L5-S1",
        "gold_codes": "22633; 22840; 22853", "confidence": "low",
        "notes": "draft: L5 Gill procedure (63012) treated as bundled with the L5-S1 interbody fusion; 'cages' counted as "
                 "the device; pedicle fixation across one interspace = 22840. Verify.",
    },
    "mts-2341": {
        "acdf": "C4-C5 | C5-C6 | C6-C7", "interbody_device": "C4-C5 | C5-C6 | C6-C7", "anterior_plate": "C4 | C5 | C6 | C7",
        "gold_codes": "22551; 22552 x2; 22846; 22853 x3", "confidence": "high",
        "notes": "draft: three-level ACDF with Bengal cages and a C4-C7 plate (4 vertebrae = 22846). Verify.",
    },
}


def clean(text: str) -> str:
    text = re.sub(r":\s*,\s*", ":\n", text)
    text = re.sub(r"\.,(?=[A-Z0-9])", ".\n", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def main():
    expert = pd.read_csv(ROOT / "data" / "expert_cases.csv", dtype=str).fillna("")
    raw = pd.read_csv(ROOT / "data" / "mtsamples.csv", index_col=0).fillna("")

    notes, labels = [], []
    for _, r in expert.iterrows():
        items = [s.strip() for s in r["scenario"].split(";") if s.strip()]
        text = "PROCEDURES PERFORMED:\n" + "\n".join(f"{i}. {item}." for i, item in enumerate(items, 1))
        notes.append({"uid": r["case_id"], "op_note": text, "source": r["source"]})
        labels.append({"uid": r["case_id"], "sample_name": f"expert case ({r['source']})",
                       **{c: r.get(c, "") for c in FACT_COLUMNS}, "gold_codes": r["gold_codes"],
                       "labeler": "expert source", "confidence": "high", "notes": r["notes"]})
    for uid, label in MTSAMPLES_EXTRA.items():
        row = raw.loc[int(uid.split("-")[1])]
        notes.append({"uid": uid, "op_note": clean(row["transcription"]), "source": "MTSamples"})
        labels.append({"uid": uid, "sample_name": row["sample_name"].strip(),
                       **{c: label.get(c, "") for c in FACT_COLUMNS}, "gold_codes": label["gold_codes"],
                       "labeler": "team-reviewed", "confidence": label["confidence"], "notes": label["notes"]})

    pd.DataFrame(notes).to_csv(ROOT / "data" / "heldout_set.csv", index=False)
    pd.DataFrame(labels).to_csv(ROOT / "data" / "heldout_labels.csv", index=False)
    print(f"{len(notes)} held-out notes -> data/heldout_set.csv, data/heldout_labels.csv")


if __name__ == "__main__":
    main()
