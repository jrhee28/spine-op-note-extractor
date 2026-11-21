"""Web app: paste a spine op note, get the CPT codes with the reason for each, or one question to answer.

    uvicorn app.server:app --port 8221          # then open http://localhost:8221

Readers:
    cloud  the course LLM from .env (LLM_PROVIDER, key), read 3 times in parallel
    local  the small model trained on synthetic notes; nothing leaves this computer

Review times for the user study are appended to outputs/study_log.csv.
"""

import csv
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from spinecode.pipeline import PipelineConfig, run_note
from spinecode.questions import apply_answer, best_question, question_text

from . import explain

ROOT = Path(__file__).resolve().parent.parent
STATIC = Path(__file__).resolve().parent / "static"
LOG = ROOT / "outputs" / "study_log.csv"
CONFIG = PipelineConfig()
CLOUD_RUNS = 3
MAX_CHARS = 30000

app = FastAPI(title="Spine op note coder", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

SESSIONS: dict = {}   # session id -> state needed to answer the question (kept in memory only)
_small_model = None
_llm = None


def _read_local(text: str) -> list:
    global _small_model
    if _small_model is None:
        from spinecode.small_extractor import SmallExtractor, training_examples
        from spinecode.synthetic import generate
        path = ROOT / "outputs" / "small_extractor.json"
        _small_model = (SmallExtractor.load(path) if path.exists()
                        else SmallExtractor().fit(training_examples(generate(1500, 7, "train"))))
    return [_small_model.extract(text)]


def _read_cloud(text: str) -> list:
    global _llm
    if _llm is None:
        import extract_spine_levels as ex
        ex.CLIENT = ex._make_client()
        _llm = ex
    with ThreadPoolExecutor(CLOUD_RUNS) as pool:
        results = list(pool.map(lambda _: _llm.call_llm(text)[0], range(CLOUD_RUNS)))
    return [_llm.to_row(r) for r in results]


def _question_for(worlds):
    q, value = best_question(worlds)
    return (q, {"text": question_text(q)}) if q and value > 0.05 else (None, None)


class CodeRequest(BaseModel):
    note: str = Field(min_length=40, max_length=MAX_CHARS)
    reader: str = "cloud"


class AnswerRequest(BaseModel):
    session: str
    answer: bool


class LogRequest(BaseModel):
    session: str
    final_codes: str
    seconds_to_decision: float
    edited: bool
    tester: str = ""
    comment: str = ""


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/api/examples")
def examples():
    notes = pd.read_csv(ROOT / "data" / "test_set.csv", dtype=str).fillna("")
    picks = ["mts-0277", "mts-1253", "mts-1234", "mts-0569"]
    out = []
    for uid in picks:
        row = notes[notes["uid"] == uid]
        if len(row):
            r = row.iloc[0]
            out.append({"id": uid, "title": r.get("sample_name", uid), "note": r["op_note"]})
    return out


@app.post("/api/code")
def code(req: CodeRequest):
    started = time.time()
    try:
        runs = _read_local(req.note) if req.reader == "local" else _read_cloud(req.note)
    except Exception as exc:  # network, key or model errors: say so plainly
        raise HTTPException(502, f"Could not read the note with the {req.reader} reader: {exc}")
    result = run_note("note", runs, CONFIG)
    question_key, question = _question_for(result.worlds) if result.flagged else (None, None)
    session = uuid.uuid4().hex
    SESSIONS[session] = {"worlds": result.worlds, "note": req.note, "question": question_key,
                         "n_runs": result.n_runs, "agreement": result.run_agreement, "reader": req.reader}
    body = explain.build_response(result.codes, result.runner_up, result.margin, result.flagged,
                                  result.run_agreement, result.n_runs, result.facts, req.note, question)
    body.update(session=session, reader=req.reader, seconds=round(time.time() - started, 1))
    return body


@app.post("/api/answer")
def answer(req: AnswerRequest):
    state = SESSIONS.get(req.session)
    if not state or not state["question"]:
        raise HTTPException(404, "This note has no open question. Code it again.")
    worlds = apply_answer(state["worlds"], state["question"], req.answer, CONFIG.coding)
    codes, runner_up, margin = explain.decide_from_worlds(worlds)
    flagged = margin < CONFIG.flag_margin
    state.update(worlds=worlds)
    question_key, question = _question_for(worlds) if flagged else (None, None)
    state["question"] = question_key
    body = explain.build_response(codes, runner_up, margin, flagged, state["agreement"], state["n_runs"],
                                  explain.map_facts_from_worlds(worlds), state["note"], question, answered=True)
    body.update(session=req.session, reader=state["reader"], answered=True)
    return body


@app.post("/api/log")
def log(req: LogRequest):
    state = SESSIONS.get(req.session, {})
    LOG.parent.mkdir(exist_ok=True)
    new = not LOG.exists()
    with LOG.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time_utc", "session", "tester", "reader", "final_codes", "edited", "seconds_to_decision", "comment"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"), req.session, req.tester,
                    state.get("reader", ""), req.final_codes, req.edited, round(req.seconds_to_decision, 1), req.comment])
    return {"ok": True}
