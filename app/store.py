"""Storage (SQLite, or Postgres when DATABASE_URL is set) for access codes, the LLM call ledger, coded notes and reviews.

Note text is never stored: a note is recorded by its length and a SHA-256 fingerprint only.
"""

import json
import sqlite3
import threading
from datetime import datetime, timezone

from .config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS access_codes (
    id INTEGER PRIMARY KEY, code_hash TEXT UNIQUE NOT NULL, hint TEXT NOT NULL, label TEXT NOT NULL,
    daily_cap INTEGER NOT NULL, total_cap INTEGER NOT NULL, active INTEGER NOT NULL DEFAULT 1,
    is_admin INTEGER NOT NULL DEFAULT 0, created TEXT NOT NULL, last_used TEXT);
CREATE TABLE IF NOT EXISTS notes (
    id INTEGER PRIMARY KEY, code_id INTEGER NOT NULL, ts TEXT NOT NULL, day TEXT NOT NULL, reader TEXT NOT NULL,
    note_len INTEGER NOT NULL, note_hash TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'started',
    suggested TEXT NOT NULL DEFAULT '', seconds REAL);
CREATE TABLE IF NOT EXISTS llm_calls (
    id INTEGER PRIMARY KEY, code_id INTEGER NOT NULL, note_id INTEGER, ts TEXT NOT NULL, model TEXT NOT NULL,
    tokens_in INTEGER NOT NULL, tokens_out INTEGER NOT NULL, est_usd REAL NOT NULL);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY, note_id INTEGER NOT NULL, code_id INTEGER NOT NULL, ts TEXT NOT NULL,
    final_codes TEXT NOT NULL, edited INTEGER NOT NULL, seconds REAL NOT NULL, detail TEXT NOT NULL DEFAULT '{}');
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS study (
    id INTEGER PRIMARY KEY, code_id INTEGER NOT NULL, idx INTEGER NOT NULL, uid TEXT NOT NULL, condition TEXT NOT NULL,
    ts TEXT NOT NULL, seconds REAL NOT NULL, final_codes TEXT NOT NULL, gold_codes TEXT NOT NULL, exact INTEGER NOT NULL,
    review_id INTEGER);
CREATE INDEX IF NOT EXISTS notes_code_day ON notes (code_id, day, reader);
"""

_lock = threading.Lock()
_db = None
_db_key = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def is_postgres() -> bool:
    return bool(settings().database_url)


def _connect():
    """SQLite file in DATA_DIR by default; Postgres when DATABASE_URL is set (hosts with no disk)."""
    s = settings()
    if s.database_url:
        import psycopg
        conn = psycopg.connect(s.database_url, autocommit=True, connect_timeout=10)
        for statement in SCHEMA.replace("INTEGER PRIMARY KEY", "SERIAL PRIMARY KEY").split(";"):
            if statement.strip():
                conn.execute(statement)
        return conn
    path = s.data_dir / "app.db"
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
    conn.executescript(SCHEMA)
    return conn


def db():
    global _db, _db_key
    s = settings()
    key = s.database_url or str(s.data_dir)
    if _db is None or _db_key != key:
        _db, _db_key = _connect(), key
    return _db


def _execute(sql: str, args=()):
    """Run one statement; returns (rows as dicts, or None if the statement returns nothing)."""
    global _db
    if is_postgres():
        sql = sql.replace("?", "%s")
    with _lock:
        for attempt in (0, 1):
            try:
                cur = db().execute(sql, tuple(args))
                break
            except Exception as exc:
                # a hosted database drops idle connections: reconnect once, then give up
                if attempt or not is_postgres() or type(exc).__name__ not in ("OperationalError", "InterfaceError"):
                    raise
                _db = None
        if cur.description is None:
            return None
        names = [d[0] for d in cur.description]
        return [dict(zip(names, row)) for row in cur.fetchall()]


def run(sql: str, args=()) -> None:
    _execute(sql, args)


def insert(sql: str, args=()) -> int:
    """Run an INSERT and return the new row's id."""
    return _execute(sql + " RETURNING id", args)[0]["id"]


def rows(sql: str, args=()) -> list:
    return _execute(sql, args) or []


def one(sql: str, args=()):
    found = rows(sql, args)
    return found[0] if found else None


def scalar(sql: str, args=()):
    found = rows(sql, args)
    return next(iter(found[0].values())) if found else None


# ---- meta ----
def get_meta(key: str, default=None):
    v = scalar("SELECT value FROM meta WHERE key = ?", (key,))
    return default if v is None else v


def set_meta(key: str, value) -> None:
    run("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, str(value)))


# ---- access codes ----
def add_code(code_hash: str, hint: str, label: str, daily_cap: int, total_cap: int, is_admin: bool = False) -> int:
    return insert("INSERT INTO access_codes (code_hash, hint, label, daily_cap, total_cap, is_admin, created) VALUES (?,?,?,?,?,?,?)",
                  (code_hash, hint, label, daily_cap, total_cap, int(is_admin), now()))


def code_by_hash(code_hash: str):
    return one("SELECT * FROM access_codes WHERE code_hash = ?", (code_hash,))


def code_by_id(code_id: int):
    return one("SELECT * FROM access_codes WHERE id = ?", (code_id,))


def touch_code(code_id: int) -> None:
    run("UPDATE access_codes SET last_used = ? WHERE id = ?", (now(), code_id))


def set_code_active(code_id: int, active: bool) -> None:
    run("UPDATE access_codes SET active = ? WHERE id = ? AND is_admin = 0", (int(active), code_id))


# ---- notes, calls, reviews ----
def start_note(code_id: int, reader: str, note_len: int, note_hash: str) -> int:
    note_id = insert("INSERT INTO notes (code_id, ts, day, reader, note_len, note_hash) VALUES (?,?,?,?,?,?)",
                     (code_id, now(), today(), reader, note_len, note_hash))
    touch_code(code_id)
    return note_id


def finish_note(note_id: int, status: str, suggested: str, seconds: float) -> None:
    run("UPDATE notes SET status = ?, suggested = ?, seconds = ? WHERE id = ?", (status, suggested, round(seconds, 1), note_id))


def add_call(code_id: int, note_id: int, model: str, tokens_in: int, tokens_out: int, est_usd: float) -> None:
    run("INSERT INTO llm_calls (code_id, note_id, ts, model, tokens_in, tokens_out, est_usd) VALUES (?,?,?,?,?,?,?)",
        (code_id, note_id, now(), model, tokens_in, tokens_out, est_usd))


def add_review(note_id: int, code_id: int, final_codes: str, edited: bool, seconds: float, detail: dict) -> int:
    return insert("INSERT INTO reviews (note_id, code_id, ts, final_codes, edited, seconds, detail) VALUES (?,?,?,?,?,?,?)",
                  (note_id, code_id, now(), final_codes, int(edited), round(seconds, 1), json.dumps(detail)))


def add_feedback(review_id: int, code_id: int, feedback: dict) -> bool:
    """Attach a tester's feedback to their own review. False if the review is not theirs."""
    row = one("SELECT detail FROM reviews WHERE id = ? AND code_id = ?", (review_id, code_id))
    if not row:
        return False
    detail = json.loads(row["detail"] or "{}")
    detail["feedback"] = feedback
    run("UPDATE reviews SET detail = ? WHERE id = ?", (json.dumps(detail), review_id))
    return True


def cloud_notes(code_id: int = None, day: str = None) -> int:
    sql, args = "SELECT COUNT(*) FROM notes WHERE reader = 'cloud'", []
    if code_id is not None:
        sql += " AND code_id = ?"; args.append(code_id)
    if day is not None:
        sql += " AND day = ?"; args.append(day)
    return scalar(sql, args) or 0


def estimated_spend() -> float:
    return scalar("SELECT COALESCE(SUM(est_usd), 0) FROM llm_calls") or 0.0
