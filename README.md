# Spine Op-Note Extractor

Reads spinal operative notes and uses an LLM to extract the spine levels operated on
(overall and per procedure: fusion, decompression, TLIF, ALIF, XLIF, ACDF, CDA, LDA, kyphoplasty, ...),
plus diagnoses, patient position, and surgical approach. Output is an Excel sheet with one row per note.

The LLM is forced to answer in a fixed JSON schema (structured outputs), so every level is one of
`Occiput, C1–C7, T1–T12, L1–L6, S1–S5, Co1–Co4, Pelvis` and every yes/no field is `YES` or `NO`.

---

## AI-generated vs. human-written code

The CS221 project guidelines ask which files were fully or partially AI-generated. We wrote this
codebase with Claude Code (Claude Opus 5.5 and Claude Fable 5.2). We decided what to build, chose the
methods, reviewed each change, ran the experiments and decided what to keep. Commits Claude helped
write end with a `Co-Authored-By: Claude` line, so `git log` is the record. 27 of the 29 commits on
this branch have one; the other two (`2936e6e`, the first coding pipeline, and `a36efa7`, the course
API provider) were also written with Claude Code but were committed without the line.

**Partially AI-generated (written with Claude Code under our direction):** every code and
documentation file in the repo, including:
- `app/`: the Spine Coder web app (server, auth, usage caps, study mode, pages and styles)
- `spinecode/`: the whole pipeline package
- `extract_spine_levels.py`, `run_pipeline.py`, `run_baselines.py`, `baseline_llm_codes.py`,
  `evaluate.py`, `demo.py`, `train_small_extractor.py`
- `scripts/` and `tests/`
- `README.md`, `LABELING.md`, `data/README.md`, `Dockerfile`, `render.yaml`, `prompts.xlsx`

**Data:**
- `data/mtsamples.csv`: the public MTSamples corpus (CC0). The spine subset was built with
  `scripts/build_mtsamples_spine.py`.
- `data/labels.csv`: gold facts and codes for the 44 test notes. Claude drafted them from the note
  text following `LABELING.md`, and we reviewed them before using them as gold labels.
- `data/stress_test.csv`, `data/stress_labels.csv`: generated from templates by our own code
  (`spinecode/synthetic.py`). No LLM wrote them.
- `data/study_extractions.csv`: saved outputs of the gpt-oss-120b reader on the six study notes.
- `app/static/fonts/`: Public Sans and JetBrains Mono, third-party fonts under the SIL Open Font License.

---

## 1. Requirements

- **Python 3.10 or newer.** Check with `python3 --version`.
  - macOS: `brew install python` or install from <https://www.python.org/downloads/>
  - Windows: install from python.org and tick **"Add Python to PATH"**
- **One LLM to call**, any of:
  - a **Claude API key** from <https://console.anthropic.com/> (Settings → API Keys), or
  - an **OpenAI API key** from <https://platform.openai.com/api-keys>, or
  - **LM Studio** (free, runs on your own computer, no key) from <https://lmstudio.ai/>, needed if
    your notes contain patient data you can't send to a cloud API (see [Data safety](#7-data-safety))

The cloud APIs bill per use. One note is roughly 1–3K input tokens and 1–3K output tokens.

---

## 2. Setup (one time)

```bash
# 1. Get the code
git clone https://github.com/jrhee28/spine-op-note-extractor.git
cd spine-op-note-extractor

# 2. Create a virtual environment and install the dependencies
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 3. Create your settings file from the template
cp .env.example .env               # Windows: copy .env.example .env
```

Then open `.env` in any text editor and set **one** provider:

**Claude**
```
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...your real key...
```

**OpenAI**
```
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...your real key...
```

**Local (LM Studio)**
```
LLM_PROVIDER=local
```
For local, also: open LM Studio → download a model (e.g. `openai/gpt-oss-20b`) → load it →
**Developer** tab → **Start Server** (default `http://localhost:1234`). If you load a different model,
set `LLM_MODEL=` to its exact name as shown in LM Studio.

`.env` is gitignored, so your key never gets committed.

### All `.env` settings

| Setting | Required | Default | Meaning |
|---|---|---|---|
| `LLM_PROVIDER` | yes | `anthropic` | `anthropic`, `openai`, or `local` |
| `ANTHROPIC_API_KEY` | if `anthropic` | none | Claude API key |
| `OPENAI_API_KEY` | if `openai` | none | OpenAI API key |
| `LLM_MODEL` | no | `claude-opus-5-5` / `gpt-5` / `openai/gpt-oss-20b` | Model name for the chosen provider |
| `ANTHROPIC_EFFORT` | no | `medium` | Claude reasoning effort: `low`, `medium`, `high` |
| `LOCAL_BASE_URL` | no | `http://localhost:1234/v1` | LM Studio server address |

---

## 3. Run

Activate the environment first (`source .venv/bin/activate`) in every new terminal.

```bash
# Try it on the included synthetic note
python extract_spine_levels.py

# Your own notes
python extract_spine_levels.py --input path/to/notes.csv

# Only the first 5 notes (good for a quick test before a big run)
python extract_spine_levels.py --input path/to/notes.csv --limit 5

# Choose where the spreadsheet goes
python extract_spine_levels.py --input path/to/notes.csv --output outputs/run1.xlsx
```

| Option | Default | Meaning |
|---|---|---|
| `--input` | `sample_op_notes.csv` | CSV of notes to process |
| `--output` | `outputs/extractions_<timestamp>.xlsx` | Excel file to write |
| `--limit N` | all rows | Process only the first N notes |

Progress prints as it goes (`[3/100] uid=...`). A note that fails is recorded in the sheet's `error`
column and the run continues.

---

## 4. Input format

A CSV where **column 1 is a note ID** and **column 2 is the full op-note text**. Header names don't
matter, only the column order. Notes containing line breaks or commas must be in double quotes (Excel
and REDCap exports already do this). See `sample_op_notes.csv`:

```csv
uid,op_note
demo-001,"Date: June 3, 2014
PROCEDURE: 1. C3-4 anterior cervical discectomy ..."
```

### Public test data: MTSamples

`data/mtsamples_spine.csv` has **54 spine operative reports** from MTSamples, a public (CC0) collection
of sample transcriptions with no real patients, already in this input format:

```bash
python extract_spine_levels.py --input data/mtsamples_spine.csv --limit 5
```

The full corpus (4,999 reports) is in `data/mtsamples.csv`. See [`data/README.md`](data/README.md) for the
source and how the spine subset is built (`python scripts/build_mtsamples_spine.py` rebuilds it).

---

## 5. Output

One Excel sheet named `extractions`, one row per note:

| Column(s) | Values |
|---|---|
| `uid` | Note ID from the input |
| `DateOfOperation` | `YYYY-MM-DD`, blank if not stated |
| `UnplannedTakeback`, `DxInfection`, `DxTumor`, `DxTrauma`, `DxSpinalCordInjury`, `AnyNavigation`, `PatientPositionProne/Lateral/Supine` | `YES` / `NO` |
| `SpineLevels` (all levels operated on) and per-procedure levels: `AnyFusion`, `AnyDecompression`, `AnyOsteotomy`, `AnyRevision`, `SurgicalApproachPosterior/Lateral/Anterior`, `Laminoplasty`, `TLIF`, `ALIF`, `XLIF`, `ACDF`, `CDA`, `LDA`, `Kyphoplasty`, `SacroiliacFusion`, `InstrumentedFusion`, `IrrigationAndDebridement`, `Durotomy` | Levels joined by ` \| `, e.g. `L4 \| L5`; blank if none |
| `error` | Blank on success, otherwise why the note failed |
| `seconds`, `tokens_in`, `tokens_out` | Time and token usage per note |
| `provider`, `model` | Which LLM produced the row |

---

## 6. Editing the prompts

The system prompt and each field's instruction live in **`prompts.xlsx`** (columns `Variable`,
`Notes`, `Prompt`). Edit a `Prompt` cell and rerun; no code changes needed. Don't rename the
`Variable` values (the script looks them up by name), and keep `prompts.xlsx` in the same folder
as the script.

---

## 7. Data safety

Real operative notes contain PHI.
- **Never commit them.** `.gitignore` blocks every `.csv`/`.xlsx` except `sample_op_notes.csv`,
  `prompts.xlsx`, and the public MTSamples files in `data/`, plus `outputs/` and `.env`. Keep real
  data outside this folder when possible.
- **Only send real notes to Claude/OpenAI if your institution has approved it** (e.g. a BAA covering
  that API). Otherwise use `LLM_PROVIDER=local`, which keeps everything on your computer.

---

## 8. Troubleshooting

| Message | Fix |
|---|---|
| `ANTHROPIC_API_KEY is missing or still the placeholder` (or `OPENAI_...`) | Put your real key in `.env` (step 2). |
| `AuthenticationError` / `401` in the `error` column | The key is wrong or revoked; create a new one. |
| `APIConnectionError: Connection error` with `local` | LM Studio's server isn't running or no model is loaded (step 2, Local). |
| `NotFoundError` / model not found | `LLM_MODEL` doesn't match a model your account or LM Studio has. |
| `RateLimitError` | Too many requests; wait a minute or use `--limit` for smaller batches. |
| `LengthFinishReasonError` with `local` | The local model got stuck repeating itself; the script already retries twice. Try another model if it persists. |
| `ModuleNotFoundError` | The virtual environment isn't active: `source .venv/bin/activate`, then `pip install -r requirements.txt`. |
| `FileNotFoundError: prompts.xlsx` | Use a full copy of the repo; `prompts.xlsx` must sit next to the script. |
| `PermissionError` when saving | The output file is open in Excel; close it or pass a different `--output`. |

---

## Web app: Spine Coder

Paste a spine operative note and get its CPT codes. Each code has a color, and the same color marks
the words in the note it comes from (linked evidence). When the note is unclear the app asks one yes/no
question instead of guessing. The coder can keep or remove codes, change units or add a code, with
a live check against the coding rules, then submit.

```bash
pip install -r requirements.txt
# in .env: APP_SECRET=<long random string>  and  ADMIN_CODE=<8+ characters>
uvicorn app.server:app --port 8221          # then open http://localhost:8221
python -m app.admin add "Tester A"          # prints an access code once (stored hashed)
python -m app.admin usage                   # spend, notes and codes at a glance
```

**Access and caps.** Everyone signs in with an access code. The course LLM is limited per code
(25 notes a day, 150 in total), across all codes (300 a day) and by a dollar budget
(`APP_BUDGET_USD`, default $10). The budget uses the course proxy's own spend figure for the key,
counted from the first time the app runs (`python -m app.admin baseline` restarts the count), and
falls back to the app's own token ledger if the proxy cannot be reached, so an outage never lifts
the cap. When a cap is hit the local model still works. One note at a time per code.

**Usage page.** Sign in with `ADMIN_CODE` and open `/admin`: budget used, notes today, a row per
access code (today, all time, estimated cost, last used, on/off), recent activity, new codes, and
the study log as CSV.

**Privacy.** Use de-identified notes only. Note text is never stored: the database
(`$DATA_DIR/app.db`, SQLite) holds a fingerprint and length of each note, the suggested and final
codes, the coder's edits and answers, and timings.

**Study mode.** `/study` gives each tester the same 6 labeled notes (`data/study_set.csv`, from
`scripts/build_study_set.py`), half with Spine Coder and half on their own, alternating, with odd and
even access codes starting differently. It records seconds per note and exact match against the gold
codes, shows testers their results at the end, and the usage page shows Study results with a CSV.
The with-tool notes use saved runs (`data/study_extractions.csv`), so the study costs nothing.

**Readers.** The course LLM reads the note 3 times (about $0.004 a note). The local model
(logistic regression trained on synthetic notes) runs in the app and sends the note nowhere, but is
much less accurate and never reports high confidence.

**Deploy for free (Render).** `render.yaml` describes a free web service built from the
`Dockerfile` and a free Postgres database. In the Render dashboard choose New, then Blueprint, pick
the repo, and enter `ADMIN_CODE` (your choice, 8+ characters) and `CS221_API_KEY` when asked.
`APP_SECRET` is generated and `DATABASE_URL` is wired automatically. Then sign in with the admin
code, open `/admin`, and create one access code per tester.
Free-tier limits to know: the service sleeps after 15 idle minutes and takes about a minute to
wake; it has no disk, so all state is in Postgres; the free database expires 30 days after it is
created (download the study log from `/admin` before then). Storage is SQLite locally and Postgres
whenever `DATABASE_URL` is set. Any other Docker host works the same way.

Code: `app/server.py` (routes), `app/explain.py` (evidence in the note, plain-language results),
`app/auth.py` (codes and sessions), `app/usage.py` (caps, spend), `app/store.py` (SQLite),
`app/admin.py` (command line), `app/static/` (pages). Tests: `tests/test_app.py`.
Fonts in `app/static/fonts/` are Public Sans and JetBrains Mono (SIL Open Font License).

## CS221 project: from extracted levels to CPT codes

Everything below sits on top of the extractor and runs without an API key once you have an
extraction sheet. Code is in `spinecode/`; tests run with `python -m unittest discover tests`.

```
op note --extract_spine_levels.py --runs 5--> 5 extractions per note
        --run_pipeline.py--> (1) consistency CSP: fix contradictions between fields in each run
                             (2) Bayes net: vertebra lists -> interspace probabilities, across runs
                             (3) coding CSP: best rule-respecting code set + margin -> flag for review
        --evaluate.py--> exact match, code P/R/F1, fact accuracy, rule violations
        --scripts/analyze_results.py--> results table, figures, calibration, error analysis
```


| File | What it does |
|---|---|
| `extract_spine_levels.py` | Now also extracts PLIF, posterolateral fusion, interbody device, anterior plate, partial decompression; `--runs N` extracts each note N times |
| `scripts/build_test_set.py` | Builds `data/test_set.csv` (44 lumbar/cervical notes) and the `data/labels.csv` template |
| `data/expert_cases.csv` | 8 published coding examples with expert answers, as facts + codes |
| `run_baselines.py keyword` | Baseline: regex/keywords on the procedure list, no LLM |
| `baseline_llm_codes.py` | Baseline: ask the LLM for codes directly (`--candidates` gives it the code list) |
| `run_baselines.py oracle` | Oracle: hand-labeled facts -> codes |
| `run_pipeline.py` | The full method; `--learn-params data/labels.csv` learns the Bayes net parameters leave-one-note-out; flags for ablations (`--no-repair`, `--no-bayes-net`, `--soft-rules`, `--first-run-only`, `--front-decompressions`) |
| `spinecode/learn.py` | Maximum-likelihood estimates of the Bayes net parameters from labeled notes |
| `scripts/analyze_results.py` | Builds the results table, figures, calibration and error analysis in `results/` (local, gitignored) |
| `evaluate.py` | Scores any of the above against `data/labels.csv` or `data/expert_cases.csv` |
| `LABELING.md` | How to fill in `data/labels.csv` |
| `data/stress_test.csv`, `data/stress_labels.csv` | 108 synthetic messy notes (9 failure modes x 12) with exact labels; `scripts/build_stress_test.py` |
| `data/heldout_set.csv`, `data/heldout_labels.csv` | 10 notes nothing was tuned on (8 expert cases + 2 MTSamples discharge summaries); for the frozen pipeline only; `scripts/build_heldout_set.py` |
| `train_small_extractor.py` | Small local extractor (logistic regression, trained on synthetic notes in seconds, no API); writes an extraction sheet the pipeline reads |
| `scripts/train_flagger.py` | Learned review flag vs. the margin flag (leave-one-out, or train on the stress test and test on real notes) |
| `scripts/simulate_questions.py` | Ask the coder up to K yes/no questions chosen by value of information, instead of only flagging |
| `scripts/analyze_robustness.py` | Extractor comparison, stress test by failure mode (with ablations), held-out set, questions -> `results/robustness.md` |
| `scripts/make_review_sheet.py` | `outputs/label_review.html`: every draft label next to every method's answer, disagreements first |
| `scripts/label_agreement.py` | Agreement between two label files (exact match, Cohen's kappa, per fact) |
| `scripts/run_llm_experiments.sh` | Every experiment that needs the course API, resumable (about $4 on the course key) |
| `demo.py` | One note through every stage, printed step by step (saved runs, the small model, or live) |

Typical run:

```bash
python extract_spine_levels.py --input data/test_set.csv --runs 5 --workers 6 --output outputs/extractions.xlsx
python run_pipeline.py --extractions outputs/extractions.xlsx --out outputs/pipeline.csv --learn-params data/labels.csv
python run_baselines.py keyword --out outputs/keyword.csv
python baseline_llm_codes.py --workers 8 --out outputs/llm_codes.csv
for f in pipeline keyword llm_codes; do python evaluate.py --pred outputs/$f.csv --gold data/labels.csv; done
```

To redo the analysis without new API calls, reuse a saved extraction sheet:
`python run_pipeline.py --extractions outputs/extractions.xlsx --out outputs/pipeline.csv --learn-params data/labels.csv`, then `python scripts/analyze_results.py`.

Robustness experiments (after the first full run):

```bash
bash scripts/final_eval.sh                     # every final-report number and figure from saved runs (no API)
bash scripts/run_llm_experiments.sh            # needs the course API; resumable
python scripts/analyze_robustness.py           # no API; reads whatever runs exist
python demo.py --uid mts-1239                  # one note, step by step
```

The labels in `data/labels.csv` were drafted with an LLM following `LABELING.md` and then reviewed by us
(labeler `team-reviewed`). `python scripts/make_review_sheet.py` shows every label next to every method's
answer, disagreements first.

The CPT descriptors in `spinecode/codes.py` are short paraphrases; verify codes against a current CPT
reference. Bone graft codes and modifiers are out of scope. The code set covers lumbar and cervical
arthrodesis, interbody devices, posterior and anterior instrumentation, posterior decompressions
(including transpedicular and redo), cervical disc arthroplasty, and removal of anterior instrumentation.
