"""Write the messy-notes stress test: data/stress_test.csv (notes) and data/stress_labels.csv (labels).

108 synthetic notes, 12 per messiness type (see spinecode/synthetic.py), test phrase pool, fixed seed,
so the file is identical on every machine. Labels are exact by construction (labeler = generator).

    python scripts/build_stress_test.py
    python extract_spine_levels.py --input data/stress_test.csv --runs 5 --output outputs/extractions_stress.xlsx
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from spinecode.synthetic import MESSINESS, generate, to_frames  # noqa: E402

PER_TYPE = 12
SEED = 2026


def main():
    notes = generate(PER_TYPE * len(MESSINESS), SEED, "test", MESSINESS, prefix="stress")
    notes_df, labels_df = to_frames(notes)
    notes_df.drop(columns=["line_tags"]).to_csv(ROOT / "data" / "stress_test.csv", index=False)
    labels_df.to_csv(ROOT / "data" / "stress_labels.csv", index=False)
    print(f"{len(notes)} notes -> data/stress_test.csv, data/stress_labels.csv")
    print(notes_df["messiness"].value_counts().to_string())


if __name__ == "__main__":
    main()
