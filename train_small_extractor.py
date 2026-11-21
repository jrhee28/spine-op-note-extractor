"""Train the small local extractor on synthetic notes and apply it to any notes file.

    python train_small_extractor.py --apply data/test_set.csv --out outputs/extractions_small.csv
    python train_small_extractor.py --apply data/stress_test.csv --out outputs/extractions_small_stress.csv
    python run_pipeline.py --extractions outputs/extractions_small.csv --out outputs/pipeline_small.csv

Training data: --n synthetic notes from the TRAIN phrase pool (the stress test uses the disjoint
test pool). Training takes well under a minute on a laptop and needs no API key. The output is an
extraction sheet (one row per note, run = 0) that run_pipeline.py reads like the LLM's.
"""

import argparse
import time
from pathlib import Path

import pandas as pd

from spinecode.small_extractor import SmallExtractor, training_examples
from spinecode.synthetic import generate


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=1500, help="number of synthetic training notes")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--model", default="outputs/small_extractor.json")
    ap.add_argument("--apply", nargs="*", default=[], help="notes CSV(s): uid, op_note")
    ap.add_argument("--out", nargs="*", default=[], help="one output CSV per --apply file")
    args = ap.parse_args()

    start = time.time()
    notes = generate(args.n, args.seed, "train", prefix="train")
    examples = training_examples(notes)
    model = SmallExtractor().fit(examples, epochs=args.epochs)
    Path(args.model).parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model)
    print(f"trained on {len(examples)} segments from {len(notes)} synthetic notes in {time.time() - start:.1f}s -> {args.model}")

    for src, dst in zip(args.apply, args.out):
        df = pd.read_csv(src)
        rows = [{"uid": uid, "run": 0, **model.extract(str(note)), "error": "", "provider": "small", "model": "logreg"}
                for uid, note in zip(df.iloc[:, 0], df.iloc[:, 1])]
        Path(dst).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(dst, index=False)
        print(f"{len(rows)} notes from {src} -> {dst}")


if __name__ == "__main__":
    main()
