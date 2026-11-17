"""Build data/mtsamples_spine.csv from the public MTSamples corpus.

MTSamples (mtsamples.com) is a public collection of ~5,000 sample medical
transcription reports, released on Kaggle as CC0 (tboyle10/medicaltranscriptions).
This script downloads it to data/mtsamples.csv if it isn't there yet, keeps the
operative reports for spine surgery, and writes them in the extractor's input
format (uid, op_note, plus reference columns).

Usage:
    python scripts/build_mtsamples_spine.py
    python extract_spine_levels.py --input data/mtsamples_spine.csv --limit 5
"""

import re
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "mtsamples.csv"
OUT = ROOT / "data" / "mtsamples_spine.csv"
SOURCE_URL = "https://huggingface.co/datasets/harishnair04/mtsamples/resolve/main/mtsamples.csv"

SPECIALTIES = {"Surgery", "Orthopedic", "Neurosurgery"}

# Must look like an operative report (MTSamples uses many header styles)
OP_REPORT = re.compile(
    r"\b(?:PROCEDURES?|OPERATIONS?)(?: PERFORMED| IN DETAIL)?\s*:"
    r"|\bOPERATIVE (?:PROCEDURES?|TECHNIQUE|REPORT|NOTE)\s*:"
    r"|\bSUMMARY OF SURGERY|\bTECHNIQUE\s*:|\bESTIMATED BLOOD LOSS\b"
)

# The report's title/description must name a spine operation. Matching the title
# rather than the whole text skips notes that only mention a past spine surgery
# in the history (e.g. a carpal tunnel release in a post-discectomy patient).
SPINE_SURGERY = re.compile(
    r"lamin(?:ectomy|otomy|oplasty)|hemilaminotomy|discectomy|diskectomy|foraminotomy|facetectomy|corpectomy"
    r"|(?:spinal|spine|lumbar|cervical|thoracic|interbody|posterolateral) (?:fusion|arthrodesis|decompression|instrumentation)"
    r"|transpedicular|\b(?:ACDF|TLIF|PLIF|ALIF|XLIF|LLIF)\b|kyphoplasty|vertebroplasty|pedicle screw"
    r"|dis[ck] arthroplasty|dis[ck] replacement|epidural hematoma|re-?exploration",
    re.I,
)

# Consults and discharge summaries describe surgery but aren't op reports
NOT_OP_REPORT = re.compile(r"discharge summary|consult", re.I)

# Must name at least one vertebral level, e.g. L4-L5, C5-6, T12, S1
LEVEL = re.compile(r"\b[CTLS]\d{1,2}\b|\b[CTL]\d{1,2}\s*-\s*\d{1,2}\b")


def clean(text: str) -> str:
    """Undo the scrape's comma-for-newline artifacts ("DIAGNOSIS:,  ..." -> newline)."""
    text = re.sub(r":\s*,\s*", ":\n", text)
    text = re.sub(r"\.,(?=[A-Z0-9])", ".\n", text)
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def main():
    if not RAW.exists():
        RAW.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading MTSamples -> {RAW}")
        urllib.request.urlretrieve(SOURCE_URL, RAW)

    df = pd.read_csv(RAW, index_col=0)
    for col in ["description", "medical_specialty", "sample_name", "transcription", "keywords"]:
        df[col] = df[col].fillna("").astype(str).str.strip()
    print(f"MTSamples: {len(df)} reports")

    title = df["sample_name"] + " | " + df["description"]
    spine = df[
        df["medical_specialty"].isin(SPECIALTIES)
        & title.str.contains(SPINE_SURGERY)
        & ~df["sample_name"].str.contains(NOT_OP_REPORT)
        & df["transcription"].str.contains(OP_REPORT)
        & df["transcription"].str.contains(LEVEL)
    ]
    # The same report is often listed under several specialties; keep one copy
    spine = spine.drop_duplicates(subset="transcription")

    out = pd.DataFrame({
        "uid": [f"mts-{i:04d}" for i in spine.index],
        "op_note": spine["transcription"].map(clean),
        "sample_name": spine["sample_name"],
        "description": spine["description"],
        "medical_specialty": spine["medical_specialty"],
    })
    out.to_csv(OUT, index=False)
    print(f"Spine operative reports: {len(out)} -> {OUT}")


if __name__ == "__main__":
    main()
