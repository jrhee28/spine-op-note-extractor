"""Baseline 2: ask the LLM for the CPT codes directly (no facts, no rules).

Uses the same provider / model / .env settings as extract_spine_levels.py.

    python baseline_llm_codes.py --input data/test_set.csv --out outputs/llm_codes.csv
    python baseline_llm_codes.py --input data/test_set.csv --out outputs/llm_codes_cand.csv --candidates

--candidates gives the model the list of allowed codes (closest to prior work, Zaidat et al.).
Score with: python evaluate.py --pred outputs/llm_codes.csv --gold data/labels.csv
"""

import argparse
from collections import Counter
from pathlib import Path

import pandas as pd
from pydantic import BaseModel, Field

import extract_spine_levels as ex
from spinecode.codes import CODE_TABLE, format_codes


class CodeLine(BaseModel):
    code: str = Field(description="5-digit CPT code, no modifiers")
    units: int = Field(description="number of units (e.g. 2 for two interbody devices)")


class CodeSet(BaseModel):
    codes: list[CodeLine]


BASE_PROMPT = (
    "You are a certified spine surgery coder. Read the operative report and list the CPT codes the surgeon "
    "should bill for arthrodesis, interbody devices, spinal instrumentation and posterior decompression. "
    "Do not include bone graft codes, modifiers, or codes for anything else. Give units for codes reported "
    "more than once."
)


def prompt(candidates: bool) -> str:
    if not candidates:
        return BASE_PROMPT
    table = "\n".join(f"{c}: {d}" for c, d in CODE_TABLE.items())
    return BASE_PROMPT + "\n\nOnly use codes from this list:\n" + table


def ask(note: str, system: str) -> CodeSet:
    if ex.PROVIDER == "anthropic":
        response = ex.CLIENT.beta.messages.parse(
            model=ex.MODEL,
            max_tokens=8000,
            system=system,
            messages=[{"role": "user", "content": note}],
            output_format=CodeSet,
        )
        return response.parsed_output
    completion = ex.CLIENT.chat.completions.parse(
        model=ex.MODEL,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": note}],
        response_format=CodeSet,
        # cap output so a runaway generation can't eat the course budget
        **({"max_tokens": 8000} if ex.PROVIDER == "cs221" else {}),
    )
    return completion.choices[0].message.parsed


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", default="data/test_set.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--candidates", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=1, help="send this many requests at once")
    args = ap.parse_args()

    ex.CLIENT = ex._make_client()
    notes = pd.read_csv(args.input)
    if args.limit:
        notes = notes.head(args.limit)
    system = prompt(args.candidates)

    def run_job(job):
        i, (uid, note) = job
        print(f"[{i}/{len(notes)}] {uid}", flush=True)
        try:
            result = ask(str(note), system)
            codes = Counter()
            for line in result.codes:
                codes[line.code.strip()[:5]] += max(1, line.units)
            return {"uid": uid, "codes": format_codes(codes), "error": ""}
        except Exception as e:  # keep going; record the failure
            return {"uid": uid, "codes": "", "error": f"{type(e).__name__}: {e}"}

    jobs = list(enumerate(zip(notes.iloc[:, 0], notes.iloc[:, 1]), start=1))
    if args.workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run_job, jobs))  # map keeps the input order
    else:
        rows = [run_job(job) for job in jobs]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"{len(rows)} rows -> {out}  (provider={ex.PROVIDER}, model={ex.MODEL})")


if __name__ == "__main__":
    main()
