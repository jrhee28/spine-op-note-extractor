"""Build the user-study set: a few labeled test notes and their saved extractor runs.

    python scripts/build_study_set.py            # writes data/study_set.csv and data/study_extractions.csv

Testers code each note once, half with Spine Coder and half on their own, so the app can measure time
and accuracy in both conditions against the gold codes. Notes are drawn at random (fixed seed) from the
44 labeled test notes: 3 cervical and 3 lumbar, each under 6,000 characters so the study takes about
15 minutes. The "with Spine Coder" notes use the saved gpt-oss-120b runs (outputs/extractions_v2.xlsx),
as if the notes had been coded in the background before the coder opened them; the live site reads a
new note in about 18 seconds, which the report states separately.
"""

import random
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from run_pipeline import load  # noqa: E402

SEED, PER_REGION, MAX_CHARS = 221, 3, 6000


def main():
    notes = pd.read_csv(ROOT / "data/test_set.csv", dtype=str).fillna("")
    labels = pd.read_csv(ROOT / "data/labels.csv", dtype=str).fillna("").set_index("uid")
    notes = notes[notes["op_note"].str.len() < MAX_CHARS]
    rng = random.Random(SEED)
    picked = []
    for region in ("cervical", "lumbar"):
        uids = sorted(notes.loc[notes["region"] == region, "uid"])
        picked += rng.sample(uids, PER_REGION)
    rng.shuffle(picked)

    rows = []
    for uid in picked:
        n = notes.set_index("uid").loc[uid]
        rows.append({"uid": uid, "title": n["sample_name"], "region": n["region"], "op_note": n["op_note"],
                     "gold_codes": labels.loc[uid, "gold_codes"]})
    pd.DataFrame(rows).to_csv(ROOT / "data/study_set.csv", index=False)

    runs = load(str(ROOT / "outputs/extractions_v2.xlsx"))
    runs = runs[runs["uid"].isin(picked)]
    runs.to_csv(ROOT / "data/study_extractions.csv", index=False)
    print(f"{len(rows)} notes -> data/study_set.csv; {len(runs)} runs -> data/study_extractions.csv")
    for r in rows:
        print(f"  {r['uid']}  {r['region']:<9} {len(r['op_note']):>5} chars  gold {r['gold_codes']}")


if __name__ == "__main__":
    main()
