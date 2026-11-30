"""Spine Coder web app: paste a spine op note, get the CPT codes with the evidence for each.

    uvicorn app.server:app --port 8221          # then open http://localhost:8221

Needs APP_SECRET and ADMIN_CODE in .env (see README, "Web app"). Testers sign in with an access code.
The course LLM is capped per code, per day and by a dollar budget (app/usage.py); the local model is
never capped. Note text is never stored.
"""

import csv
import hashlib
import io
import json
import threading
import time
import uuid
from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from spinecode.codes import CODE_TABLE, rule_violations
from spinecode.pipeline import PipelineConfig, run_note
from spinecode.questions import apply_answer, best_question

from . import auth, codeinfo, explain, store, study, usage
from .config import ROOT, settings

STATIC = ROOT / "app" / "static"
PIPELINE = PipelineConfig()

settings().check()
auth.ensure_admin()

app = FastAPI(title="Spine Coder", docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/static", StaticFiles(directory=STATIC), name="static")

SESSIONS: OrderedDict = OrderedDict()      # note session id -> state for questions and review (memory only)
MAX_SESSIONS = 300
_busy = {}                                 # access code id -> when its note started (cleared after 3 minutes)
_busy_lock = threading.Lock()
_slots = threading.Semaphore(settings().max_in_flight)
_small_model = None
_llm = None


@app.middleware("http")
async def headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Robots-Tag"] = "noindex, nofollow"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    path = request.url.path
    if path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    elif not path.startswith("/static/fonts/"):
        response.headers["Cache-Control"] = "no-cache"      # pages, styles and scripts: always revalidate
    return response


# ------------------------------------------------------------------ readers ----
def _read_local(text: str) -> list:
    global _small_model
    if _small_model is None:
        from spinecode.small_extractor import SmallExtractor, training_examples
        from spinecode.synthetic import generate
        path = ROOT / "outputs" / "small_extractor.json"
        _small_model = (SmallExtractor.load(path) if path.exists()
                        else SmallExtractor().fit(training_examples(generate(1500, 7, "train"))))
    return [_small_model.extract(text)]


def _llm_module():
    global _llm
    if _llm is None:
        import extract_spine_levels as ex
        ex.CLIENT = ex._make_client()
        _llm = ex
    return _llm


def _read_once(text: str):
    """One reading by the course LLM: (extractor row, model name, tokens in, tokens out)."""
    llm = _llm_module()
    parsed, tokens_in, tokens_out = llm.call_llm(text)
    return llm.to_row(parsed), llm.MODEL, tokens_in, tokens_out


GRAFT_NOTICE = ("The interbody spacer in this note is bone graft, so no device code (22853) is suggested. "
                "Bone graft codes (20930 to 20939) are not in this tool's code set.")


def _notice(edits) -> str:
    return GRAFT_NOTICE if any("bone graft spacer" in e for e in edits) else ""


def _question(worlds):
    q, value = best_question(worlds)
    return q if q and value > 0.05 else None


def _remember(state: dict) -> str:
    session = uuid.uuid4().hex
    SESSIONS[session] = state
    while len(SESSIONS) > MAX_SESSIONS:
        SESSIONS.popitem(last=False)
    return session


def _state(session: str, user: dict) -> dict:
    state = SESSIONS.get(session)
    if not state or state["code_id"] != user["id"]:
        raise HTTPException(404, "This note is no longer open. Code it again.")
    return state


# ------------------------------------------------------------------ pages ----
def _signed_in(request: Request):
    code_id = auth.read_token(request.cookies.get(auth.COOKIE, ""))
    row = store.code_by_id(code_id) if code_id else None
    return row if row and row["active"] else None


@app.get("/")
def index(request: Request):
    return FileResponse(STATIC / "index.html") if _signed_in(request) else RedirectResponse("/signin", 303)


@app.get("/study")
def study_page(request: Request):
    return FileResponse(STATIC / "index.html") if _signed_in(request) else RedirectResponse("/signin", 303)


@app.get("/healthz")
def healthz():
    return {"ok": True}


@app.get("/signin")
def signin_page():
    return FileResponse(STATIC / "gate.html")


@app.get("/admin")
def admin_page(request: Request):
    user = _signed_in(request)
    return FileResponse(STATIC / "admin.html") if user and user["is_admin"] else RedirectResponse("/signin?next=admin", 303)


# ------------------------------------------------------------------ sign in ----
class Login(BaseModel):
    code: str = Field(max_length=64)


@app.post("/api/login")
def login(body: Login, request: Request):
    address = request.client.host if request.client else "unknown"
    if not auth.allow_login_try(address):
        raise HTTPException(429, "Too many tries. Wait 10 minutes and try again.")
    user = auth.login(body.code)
    if not user:
        raise HTTPException(401, "That access code is not recognized. Check it and try again.")
    s = settings()
    response = JSONResponse({"ok": True, "admin": bool(user["is_admin"])})
    response.set_cookie(auth.COOKIE, auth.make_token(user["id"]), max_age=s.session_hours * 3600,
                        httponly=True, samesite="lax", secure=s.secure_cookie)
    return response


@app.post("/api/logout")
def logout():
    response = JSONResponse({"ok": True})
    response.delete_cookie(auth.COOKIE)
    return response


@app.get("/api/me")
def me(user: dict = Depends(auth.current_user)):
    return {"label": user["label"], "admin": bool(user["is_admin"]),
            "today": store.cloud_notes(user["id"], store.today()), "daily_cap": user["daily_cap"]}


# ------------------------------------------------------------------ coding ----
class CodeRequest(BaseModel):
    note: str
    reader: str = "cloud"


@app.get("/api/examples")
def examples(user: dict = Depends(auth.current_user)):
    notes = pd.read_csv(ROOT / "data" / "test_set.csv", dtype=str).fillna("")
    out = []
    for uid in ["mts-1253", "mts-0277", "mts-1234", "mts-0569"]:
        row = notes[notes["uid"] == uid]
        if len(row):
            out.append({"id": uid, "title": row.iloc[0].get("sample_name", uid), "note": row.iloc[0]["op_note"]})
    return out


@app.get("/api/codeset")
def codeset(user: dict = Depends(auth.current_user)):
    return [{"code": c, "description": explain.describe(c), "plain": codeinfo.plain_name(c), "words": codeinfo.search_words(c)}
            for c in sorted(CODE_TABLE)]


@app.post("/api/code")
def code(req: CodeRequest, user: dict = Depends(auth.current_user)):
    s = settings()
    note = req.note.strip()
    if len(note) < 40:
        raise HTTPException(422, "Paste a full operative note first.")
    if len(note) > s.max_chars:
        raise HTTPException(422, f"This note is {len(note):,} characters. The limit is {s.max_chars:,}.")
    reader = "local" if req.reader == "local" else "cloud"
    if reader == "cloud":
        try:
            usage.check_cloud(user)
        except usage.LimitReached as limit:
            return JSONResponse({"detail": limit.message, "limit": limit.kind}, status_code=429)
    with _busy_lock:
        if time.time() - _busy.get(user["id"], 0) < 180:
            raise HTTPException(409, "A note is already being read for this access code. Wait for it to finish.")
        _busy[user["id"]] = time.time()

    note_id = store.start_note(user["id"], reader, len(note), hashlib.sha256(note.encode()).hexdigest())
    event = lambda **kw: json.dumps(kw) + "\n"

    def stream():
        started = time.time()
        try:
            if reader == "local":
                yield event(step="reading", done=0, of=1)
                runs = _read_local(note)
            else:
                n = s.cloud_runs
                yield event(step="reading", done=0, of=n)
                runs = []
                with _slots, ThreadPoolExecutor(n) as pool:
                    for done, future in enumerate(as_completed([pool.submit(_read_once, note) for _ in range(n)]), 1):
                        row, model, tokens_in, tokens_out = future.result()
                        runs.append(row)
                        store.add_call(user["id"], note_id, model, tokens_in, tokens_out, usage.estimate_usd(tokens_in, tokens_out))
                        yield event(step="reading", done=done, of=n)
            yield event(step="deciding")
            result = run_note("note", runs, PIPELINE, note)
            question = _question(result.worlds) if result.flagged else None
            body = explain.build_response(result.codes, result.runner_up, result.margin, result.flagged,
                                          result.run_agreement, result.n_runs, result.facts, note, question)
            seconds = time.time() - started
            body.update(session=_remember({
                "code_id": user["id"], "note_id": note_id, "note": note, "worlds": result.worlds, "question": question,
                "n_runs": result.n_runs, "agreement": result.run_agreement, "suggested": body["code_string"], "answers": [],
                "notice": _notice(result.edits)}),
                reader=reader, seconds=round(seconds, 1), notice=_notice(result.edits))
            store.finish_note(note_id, body["status"], body["code_string"], seconds)
            yield event(step="result", result=body)
        except Exception as exc:   # network, key or model trouble: say so plainly
            store.finish_note(note_id, "failed", "", time.time() - started)
            yield event(step="error", message=f"The note could not be read ({type(exc).__name__}). Try again, or use the local model.")
        finally:
            with _busy_lock:
                _busy.pop(user["id"], None)

    return StreamingResponse(stream(), media_type="application/x-ndjson")


class Answer(BaseModel):
    session: str
    answer: bool


@app.post("/api/answer")
def answer(req: Answer, user: dict = Depends(auth.current_user)):
    state = _state(req.session, user)
    if not state["question"]:
        raise HTTPException(404, "This note has no open question.")
    worlds = apply_answer(state["worlds"], state["question"], req.answer, PIPELINE.coding)
    codes, runner_up, margin = explain.decide_from_worlds(worlds)
    flagged = margin < PIPELINE.flag_margin
    state["answers"].append({"question": list(state["question"]), "answer": req.answer})
    question = _question(worlds) if flagged else None
    state.update(worlds=worlds, question=question)
    body = explain.build_response(codes, runner_up, margin, flagged, state["agreement"], state["n_runs"],
                                  explain.map_facts_from_worlds(worlds), state["note"], question, answered=True)
    body.update(session=req.session, notice=state.get("notice", ""))
    return body


class Check(BaseModel):
    codes: dict[str, int]


@app.post("/api/check")
def check(req: Check, user: dict = Depends(auth.current_user)):
    codes = Counter({c: n for c, n in req.codes.items() if c in CODE_TABLE and 0 < n < 20})
    return {"problems": rule_violations(codes), "code_string": explain.format_code_string(codes)}


class Review(BaseModel):
    session: str
    codes: dict[str, int]
    seconds: float = Field(ge=0, le=86400)
    actions: list = Field(default_factory=list, max_length=200)


@app.post("/api/review")
def review(req: Review, user: dict = Depends(auth.current_user)):
    state = _state(req.session, user)
    final = explain.format_code_string(Counter({c: n for c, n in req.codes.items() if c in CODE_TABLE and 0 < n < 20}))
    detail = {"suggested": state["suggested"], "answers": state["answers"], "actions": req.actions}
    if "study" in state:
        detail["study"] = state["study"]
    review_id = store.add_review(state["note_id"], user["id"], final, final != state["suggested"], req.seconds, detail)
    SESSIONS.pop(req.session, None)
    if "study" in state:
        st = state["study"]
        study.record(user["id"], st["index"], st["condition"], req.seconds, final, review_id)
    return {"ok": True, "final": final, "review": review_id}


@app.get("/api/study")
def study_next(user: dict = Depends(auth.current_user)):
    """The tester's next study note (with Spine Coder's result, or blank to code on their own), or their summary."""
    notes, answered = study.notes(), study.done(user["id"])
    if not notes:
        raise HTTPException(404, "There is no study set on this server.")
    left = [i for i in range(len(notes)) if i not in answered]
    if not left:
        return {"finished": True, "total": len(notes), "summary": study.summary_for(user["id"])}
    index = left[0]
    n, cond = notes[index], study.condition(user["id"], index)
    note_id = store.start_note(user["id"], "study-" + cond, len(n["op_note"]), hashlib.sha256(n["op_note"].encode()).hexdigest())
    state = {"code_id": user["id"], "note_id": note_id, "note": n["op_note"], "worlds": [], "question": None,
             "n_runs": 0, "agreement": 0.0, "suggested": "", "answers": [], "notice": "",
             "study": {"index": index, "uid": n["uid"], "condition": cond}}
    body = {"finished": False, "index": index, "position": len(answered) + 1, "total": len(notes),
            "condition": cond, "condition_label": study.LABEL[cond], "title": n["title"], "note": n["op_note"]}
    if cond == "tool":
        result = run_note(n["uid"], study.runs_by_uid().get(n["uid"], []), PIPELINE, n["op_note"])
        question = _question(result.worlds) if result.flagged else None
        res = explain.build_response(result.codes, result.runner_up, result.margin, result.flagged, result.run_agreement,
                                     result.n_runs, result.facts, n["op_note"], question)
        state.update(worlds=result.worlds, question=question, n_runs=result.n_runs, agreement=result.run_agreement,
                     suggested=res["code_string"], notice=_notice(result.edits))
        res.update(reader="cloud", notice=state["notice"])
        body["result"] = res
        store.finish_note(note_id, res["status"], res["code_string"], 0)
    else:
        store.finish_note(note_id, "manual", "", 0)
    session = _remember(state)
    body["session"] = session
    if "result" in body:
        body["result"]["session"] = session
    return body


class Feedback(BaseModel):
    review: int
    evidence: str = Field(default="", pattern="^(yes|partly|no|)$")     # was the evidence enough to confirm the codes?
    comment: str = Field(default="", max_length=1500)


@app.post("/api/feedback")
def feedback(req: Feedback, user: dict = Depends(auth.current_user)):
    if not req.evidence and not req.comment.strip():
        raise HTTPException(422, "Choose an answer or write a comment first.")
    if not store.add_feedback(req.review, user["id"], {"evidence": req.evidence, "comment": req.comment.strip(), "ts": store.now()}):
        raise HTTPException(404, "That review was not found.")
    return {"ok": True}


# ------------------------------------------------------------------ usage page ----
@app.get("/api/admin/summary")
def admin_summary(admin: dict = Depends(auth.current_admin)):
    return usage.summary()


class NewCode(BaseModel):
    label: str = Field(min_length=1, max_length=60)
    daily_cap: int = Field(default=0, ge=0, le=1000)
    total_cap: int = Field(default=0, ge=0, le=100000)


@app.post("/api/admin/codes")
def admin_new_code(req: NewCode, admin: dict = Depends(auth.current_admin)):
    code_id, clear = auth.create_code(req.label, req.daily_cap or None, req.total_cap or None)
    return {"id": code_id, "code": clear, "label": req.label}


class Toggle(BaseModel):
    active: bool


@app.post("/api/admin/codes/{code_id}")
def admin_toggle(code_id: int, req: Toggle, admin: dict = Depends(auth.current_admin)):
    store.set_code_active(code_id, req.active)
    return {"ok": True}


@app.get("/api/admin/study_results")
def admin_study_results(admin: dict = Depends(auth.current_admin)):
    return study.admin_summary()


@app.get("/api/admin/study_results.csv")
def admin_study_results_csv(admin: dict = Depends(auth.current_admin)):
    rows = store.rows("SELECT s.ts, c.label AS tester, s.idx, s.uid, s.condition, s.seconds, s.final_codes, s.gold_codes, s.exact "
                      "FROM study s JOIN access_codes c ON c.id = s.code_id ORDER BY s.ts")
    out = io.StringIO()
    writer = csv.writer(out)
    cols = ["ts", "tester", "idx", "uid", "condition", "seconds", "final_codes", "gold_codes", "exact"]
    writer.writerow(cols)
    writer.writerows([[r[c] for c in cols] for r in rows])
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="spine_coder_study_results.csv"'})


@app.get("/api/admin/study.csv")
def admin_study_log(admin: dict = Depends(auth.current_admin)):
    rows = store.rows("""
        SELECT r.ts AS submitted_utc, c.label AS tester, n.reader, n.note_len, substr(n.note_hash, 1, 12) AS note_fingerprint,
               n.status AS system_status, n.suggested AS suggested_codes, r.final_codes, r.edited,
               n.seconds AS seconds_to_code, r.seconds AS seconds_to_decision, r.detail
        FROM reviews r JOIN notes n ON n.id = r.note_id JOIN access_codes c ON c.id = r.code_id ORDER BY r.ts""")
    for r in rows:
        fb = json.loads(r["detail"] or "{}").get("feedback", {})
        r["evidence_enough"], r["comment"] = fb.get("evidence", ""), fb.get("comment", "")
    out = io.StringIO()
    writer = csv.writer(out)
    cols = ["submitted_utc", "tester", "reader", "note_len", "note_fingerprint", "system_status", "suggested_codes",
            "final_codes", "edited", "seconds_to_code", "seconds_to_decision", "evidence_enough", "comment", "detail"]
    writer.writerow(cols)
    writer.writerows([[r[c] for c in cols] for r in rows])
    return Response(out.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="spine_coder_study_log.csv"'})
