# Spine Op-Note Extractor

Reads spinal operative notes and uses an LLM with a structured-output schema to extract
the spine levels operated on (overall and per procedure: fusion, decompression, TLIF, ACDF, ...),
diagnoses, positioning, and approach. Results go to an Excel sheet, one row per note.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then set LLM_PROVIDER and that provider's API key
```

Providers (`LLM_PROVIDER` in `.env`):

| Value       | Uses                                   | Key needed          |
|-------------|----------------------------------------|---------------------|
| `anthropic` | Claude (`claude-opus-5-5` by default)  | `ANTHROPIC_API_KEY` |
| `openai`    | OpenAI (`gpt-5` by default)            | `OPENAI_API_KEY`    |
| `local`     | LM Studio at `localhost:1234` (e.g. gpt-oss-20b) | none      |

## Run

```bash
python extract_spine_levels.py                                   # runs the synthetic sample note
python extract_spine_levels.py --input notes.csv --limit 10
python extract_spine_levels.py --input notes.csv --output outputs/run1.xlsx
```

Input CSV: column 1 = note ID, column 2 = op-note text. Output: `outputs/extractions_<timestamp>.xlsx`
with the extracted fields plus `error`, `seconds`, and token counts per note.

## Editing prompts

The system prompt and every field description live in `prompts.xlsx` (columns `Variable`, `Prompt`).
Edit the spreadsheet; no code changes are needed.

## Data safety

Real operative notes contain PHI. Do **not** commit them (`.gitignore` blocks `*.csv` except the
synthetic sample, plus `outputs/` and `.env`). Only send real notes to a cloud API covered by your
institution's approvals (e.g. a BAA); otherwise use `LLM_PROVIDER=local`.
