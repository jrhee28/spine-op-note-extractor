"""Extract spine levels and procedure details from operative notes with an LLM.

Reads op notes from a CSV (column 1 = uid, column 2 = note text), sends each
note to the configured LLM with a structured-output schema, and writes one row
per note to an Excel sheet.

Provider and keys come from .env (copy .env.example -> .env):
    LLM_PROVIDER = anthropic | openai | local | cs221

Usage:
    python extract_spine_levels.py                          # sample_op_notes.csv
    python extract_spine_levels.py --input my_notes.csv --output outputs/run1.xlsx
"""

import argparse
import os
import time
from datetime import date, datetime
from pathlib import Path
from typing import Annotated, Literal, Optional

import pandas as pd
from dotenv import load_dotenv
from pydantic import BaseModel, BeforeValidator, Field, create_model

HERE = Path(__file__).resolve().parent
load_dotenv(HERE / ".env")

PROVIDER = os.getenv("LLM_PROVIDER", "anthropic").strip().lower()
DEFAULT_MODELS = {
    "anthropic": "claude-opus-5-5",
    "openai": "gpt-5",
    "local": "openai/gpt-oss-20b",  # whatever model is loaded in LM Studio
    "cs221": "openai/gpt-oss-120b",  # CS221 course proxy (Together AI models, $60 group cap)
}
CS221_BASE_URL = "https://cs221-proxy-stanford.northcentralus.cloudapp.azure.com/v1"
MODEL = os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(PROVIDER, "")


# ---------------------------------------------------------------- schema ----
# Field descriptions and the system prompt live in prompts.xlsx
# (columns: Variable, Prompt), so prompt edits never require code changes.
PROMPTS = (
    pd.read_excel(HERE / "prompts.xlsx")
    .set_index("Variable")["Prompt"]
    .astype(str)
    .to_dict()
)
SYSTEM_PROMPT = PROMPTS["llm_prompt"]

YesNo = Literal["NO", "YES"]
SpineLevel = Literal[
    "Occiput", "C1", "C2", "C3", "C4", "C5", "C6", "C7",
    "T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12",
    "L1", "L2", "L3", "L4", "L5", "L6",
    "S1", "S2", "S3", "S4", "S5",
    "Co1", "Co2", "Co3", "Co4",
    "Pelvis",
]
Levels = list[SpineLevel]


def _lenient_date(value):
    """Missing-date placeholders become None instead of failing the whole note.

    Open models asked for an optional date sometimes fill '0000-01-01' or today's date
    when the note has none. The date is not used for coding, so a bad one should not
    cost us the other 34 fields.
    """
    if value in (None, ""):
        return None
    try:
        d = value if isinstance(value, date) else date.fromisoformat(str(value)[:10])
    except ValueError:
        return None
    return d if date(1950, 1, 1) <= d < date.today() else None


OperationDate = Annotated[Optional[date], BeforeValidator(_lenient_date)]

# (output field, type, prompt variable) -- order here = column order in the sheet
FIELDS = [
    ("DateOfOperation", OperationDate, "operation_date_desc"),
    ("UnplannedTakeback", YesNo, "unplanned_takeback_desc"),
    ("DxInfection", YesNo, "dx_infection_desc"),
    ("DxTumor", YesNo, "dx_tumor_desc"),
    ("DxTrauma", YesNo, "dx_trauma_desc"),
    ("DxSpinalCordInjury", YesNo, "dx_spinal_cord_injury_desc"),
    ("AnyFusion", Levels, "any_fusion_desc"),
    ("AnyDecompression", Levels, "any_decompression_desc"),
    ("AnyOsteotomy", Levels, "any_osteotomy_desc"),
    ("AnyRevision", Levels, "any_revision_desc"),
    ("AnyNavigation", YesNo, "any_navigation_desc"),
    ("PatientPositionProne", YesNo, "patient_position_prone_desc"),
    ("PatientPositionLateral", YesNo, "patient_position_lateral_desc"),
    ("PatientPositionSupine", YesNo, "patient_position_supine_desc"),
    ("SurgicalApproachPosterior", Levels, "surgical_approach_posterior_desc"),
    ("SurgicalApproachLateral", Levels, "surgical_approach_lateral_desc"),
    ("SurgicalApproachAnterior", Levels, "surgical_approach_anterior_desc"),
    ("SpineLevels", Levels, "spine_levels_desc"),
    ("Laminoplasty", Levels, "laminoplasty_desc"),
    ("TLIF", Levels, "tlif_desc"),
    ("PLIF", Levels, "plif_desc"),
    ("ALIF", Levels, "alif_desc"),
    ("XLIF", Levels, "xlif_desc"),
    ("ACDF", Levels, "acdf_desc"),
    ("CDA", Levels, "cda_desc"),
    ("LDA", Levels, "lda_desc"),
    ("Kyphoplasty", Levels, "kyphoplasty_desc"),
    ("SacroiliacFusion", Levels, "sacroiliac_fusion_desc"),
    ("InstrumentedFusion", Levels, "instrumented_fusion_desc"),
    # Added for CPT coding (CS221): techniques and hardware the codes depend on
    ("PosterolateralFusion", Levels, "posterolateral_fusion_desc"),
    ("InterbodyDevice", Levels, "interbody_device_desc"),
    ("AnteriorPlate", Levels, "anterior_plate_desc"),
    ("PartialDecompression", Levels, "partial_decompression_desc"),
    # Added after the first full run, for the codes the first code set could not express
    ("TranspedicularDecompression", Levels, "transpedicular_decompression_desc"),
    ("RevisionDecompression", Levels, "revision_decompression_desc"),
    ("AnteriorHardwareRemoval", Levels, "anterior_hardware_removal_desc"),
    ("IrrigationAndDebridement", Levels, "irrigation_debridement_desc"),
    ("Durotomy", Levels, "durotomy_desc"),
]

# Every field is required (no defaults) so the schema is valid under the
# strict structured-output modes of both Anthropic and OpenAI.
SpineProcedures: type[BaseModel] = create_model(
    "SpineProcedures",
    **{name: (typ, Field(description=PROMPTS[var])) for name, typ, var in FIELDS},
)


# ------------------------------------------------------------- LLM calls ----
def _require_key(var: str):
    key = os.getenv(var, "")
    if not key or key.startswith("your-"):
        raise SystemExit(
            f"{var} is missing or still the placeholder. Put your real key in "
            f"{HERE / '.env'} (see README > Setup), or set LLM_PROVIDER=local."
        )


def _make_client():
    if PROVIDER == "anthropic":
        _require_key("ANTHROPIC_API_KEY")
        import anthropic
        return anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
    if PROVIDER == "openai":
        _require_key("OPENAI_API_KEY")
        from openai import OpenAI
        return OpenAI()  # reads OPENAI_API_KEY
    if PROVIDER == "cs221":
        _require_key("CS221_API_KEY")
        from openai import OpenAI
        return OpenAI(base_url=CS221_BASE_URL, api_key=os.environ["CS221_API_KEY"], timeout=600)
    if PROVIDER == "local":
        from openai import OpenAI
        return OpenAI(
            base_url=os.getenv("LOCAL_BASE_URL", "http://localhost:1234/v1"),
            api_key="lm-studio",  # LM Studio ignores the key
            timeout=600,
        )
    raise SystemExit(f"Unknown LLM_PROVIDER={PROVIDER!r}; use anthropic, openai, local, or cs221.")


CLIENT = None  # created in main(), after --help has had a chance to run


def _field_definitions() -> str:
    """Field name -> description, spelled out in the prompt.

    Anthropic and OpenAI show the schema's field descriptions to the model. OpenAI-compatible
    servers like the CS221 proxy (Together) and LM Studio only constrain the JSON shape, so the
    model would see bare field names and guess what TLIF, CDA or Durotomy should hold.
    """
    lines = [f"- {name}: {PROMPTS[var]}" for name, _, var in FIELDS]
    return (
        "\n\nFIELD DEFINITIONS. Fill every field by its definition below. A level list holds only "
        "levels where that specific procedure was done, as stated in the note; leave it empty "
        "([]) when the procedure was not done. Never copy one field's levels into another field "
        "without evidence for that procedure.\n" + "\n".join(lines)
    )


def _system_prompt() -> str:
    return SYSTEM_PROMPT + (_field_definitions() if PROVIDER in ("cs221", "local") else "")


def call_llm(op_note: str) -> tuple[BaseModel, int, int]:
    """Return (parsed SpineProcedures, input tokens, output tokens)."""
    if PROVIDER == "anthropic":
        response = CLIENT.beta.messages.parse(
            model=MODEL,
            max_tokens=16000,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": op_note}],
            output_format=SpineProcedures,
            output_config={"effort": os.getenv("ANTHROPIC_EFFORT", "medium")},
            # If a safety classifier declines a note, rerun it on a fallback model.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
        if response.stop_reason == "refusal":
            raise RuntimeError(f"model refused: {response.stop_details}")
        if response.stop_reason == "max_tokens":
            raise RuntimeError("hit max_tokens before finishing the JSON")
        return response.parsed_output, response.usage.input_tokens, response.usage.output_tokens

    # openai / local (OpenAI-compatible) -- retries help local models that loop
    from openai import LengthFinishReasonError
    for attempt in range(3):
        try:
            completion = CLIENT.chat.completions.parse(
                model=MODEL,
                messages=[
                    {"role": "system", "content": _system_prompt()},
                    {"role": "user", "content": op_note},
                ],
                response_format=SpineProcedures,
                **({"temperature": 0.0 if attempt == 0 else 0.5, "seed": 8 + attempt,
                    "max_tokens": 4096} if PROVIDER == "local" else {}),
                # cap output so a runaway generation can't eat the course budget
                **({"max_tokens": 4096} if PROVIDER == "cs221" else {}),
            )
            break
        except LengthFinishReasonError:
            if attempt == 2:
                raise
            print(f"    hit the token cap (repetition loop?); retry {attempt + 1}/2")
    message = completion.choices[0].message
    if message.refusal:
        raise RuntimeError(f"model refused: {message.refusal}")
    usage = completion.usage
    return message.parsed, (usage.prompt_tokens if usage else 0), (usage.completion_tokens if usage else 0)


def to_row(result: BaseModel) -> dict:
    """Flatten one result: level lists -> 'L4 | L5', dates -> 'YYYY-MM-DD'."""
    row = {}
    for name, _, _ in FIELDS:
        value = getattr(result, name)
        if isinstance(value, list):
            value = " | ".join(dict.fromkeys(value))  # de-dup, keep order
        elif value is None:
            value = ""
        row[name] = str(value)
    return row


# ------------------------------------------------------------------ main ----
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", default=str(HERE / "sample_op_notes.csv"),
                        help="CSV with uid in column 1 and op-note text in column 2")
    parser.add_argument("--output", default=None,
                        help="Excel file to write (default: outputs/extractions_<timestamp>.xlsx)")
    parser.add_argument("--limit", type=int, default=None, help="only process the first N notes")
    parser.add_argument("--runs", type=int, default=1,
                        help="extract each note N times (one row per run); agreement across runs is "
                             "used as a confidence signal by run_pipeline.py")
    parser.add_argument("--workers", type=int, default=1,
                        help="send this many requests at once (default 1); the sheet keeps the same row order")
    args = parser.parse_args()

    global CLIENT
    CLIENT = _make_client()

    notes = pd.read_csv(args.input)
    if args.limit:
        notes = notes.head(args.limit)
    output = Path(args.output or HERE / "outputs" / f"extractions_{datetime.now():%Y%m%d_%H%M%S}.xlsx")
    output.parent.mkdir(parents=True, exist_ok=True)

    print(f"Provider: {PROVIDER}   Model: {MODEL}   Notes: {len(notes)}   Runs per note: {args.runs}")
    jobs = [(uid, op_note, run) for uid, op_note in zip(notes.iloc[:, 0], notes.iloc[:, 1]) for run in range(args.runs)]

    def run_job(job):
        i, (uid, op_note, run) = job
        print(f"[{i}/{len(jobs)}] uid={uid} run={run}", flush=True)
        row = {"uid": uid, "run": run}
        start = time.time()
        try:
            result, tokens_in, tokens_out = call_llm(str(op_note))
            row.update(to_row(result))
            row.update(error="", tokens_in=tokens_in, tokens_out=tokens_out)
        except Exception as e:  # keep going; the failure is recorded in the sheet
            print(f"    FAILED uid={uid} run={run}: {type(e).__name__}: {str(e)[:200]}", flush=True)
            row.update(error=f"{type(e).__name__}: {e}")
        row.update(seconds=round(time.time() - start, 2), provider=PROVIDER, model=MODEL)
        return row

    numbered = list(enumerate(jobs, start=1))
    if args.workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(run_job, numbered))  # map keeps the input order
    else:
        rows = [run_job(job) for job in numbered]

    columns = ["uid", "run"] + [name for name, _, _ in FIELDS] + ["error", "seconds", "tokens_in", "tokens_out", "provider", "model"]
    df = pd.DataFrame(rows).reindex(columns=columns)
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="extractions", index=False)
        writer.sheets["extractions"].freeze_panes = "B2"

    failed = int((df["error"].fillna("") != "").sum())
    print(f"\nWrote {len(df)} rows ({failed} failed) -> {output}")


if __name__ == "__main__":
    main()
