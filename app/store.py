"""SQLite storage for access codes, the LLM call ledger, coded notes and reviews.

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
CREATE INDEX IF NOT EXISTS notes_code_day ON notes (code_id, day, reader);
"""

_lock = threading.Lock()
_db = None
_db_path = None


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def today() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def db() -> sqlite3.Connection:
    global _db, _db_path
    path = settings().data_dir / "app.db"
    if _db is None or _db_path != path:
        path.parent.mkdir(parents=True, exist_ok=True)
        _db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        _db.row_factory = sqlite3.Row
        _db.executescript(SCHEMA)
        _db_path = path
    return _db


def run(sql: str, args=()) -> sqlite3.Cursor:
    with _lock:
        return db().execute(sql, args)


def rows(sql: str, args=()) -> list:
    with _lock:
        return [dict(r) for r in db().execute(sql, args).fetchall()]


def one(sql: str, args=()):
    found = rows(sql, args)
    return found[0] if found else None


def scalar(sql: str, args=()):
    with _lock:
        r = db().execute(sql, args).fetchone()
    return r[0] if r else None


# ---- meta ----
def get_meta(key: str, default=None):
    v = scalar("SELECT value FROM meta WHERE key = ?", (key,))
    return default if v is None else v


def set_meta(key: str, value) -> None:
    run("INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value", (key, str(value)))


# ---- access codes ----
def add_code(code_hash: str, hint: str, label: str, daily_cap: int, total_cap: int, is_admin: bool = False) -> int:
    cur = run("INSERT INTO access_codes (code_hash, hint, label, daily_cap, total_cap, is_admin, created) VALUES (?,?,?,?,?,?,?)",
              (code_hash, hint, label, daily_cap, total_cap, int(is_admin), now()))
    return cur.lastrowid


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
    cur = run("INSERT INTO notes (code_id, ts, day, reader, note_len, note_hash) VALUES (?,?,?,?,?,?)",
              (code_id, now(), today(), reader, note_len, note_hash))
    touch_code(code_id)
    return cur.lastrowid


def finish_note(note_id: int, status: str, suggested: str, seconds: float) -> None:
    run("UPDATE notes SET status = ?, suggested = ?, seconds = ? WHERE id = ?", (status, suggested, round(seconds, 1), note_id))


def add_call(code_id: int, note_id: int, model: str, tokens_in: int, tokens_out: int, est_usd: float) -> None:
    run("INSERT INTO llm_calls (code_id, note_id, ts, model, tokens_in, tokens_out, est_usd) VALUES (?,?,?,?,?,?,?)",
        (code_id, note_id, now(), model, tokens_in, tokens_out, est_usd))


def add_review(note_id: int, code_id: int, final_codes: str, edited: bool, seconds: float, detail: dict) -> None:
    run("INSERT INTO reviews (note_id, code_id, ts, final_codes, edited, seconds, detail) VALUES (?,?,?,?,?,?,?)",
        (note_id, code_id, now(), final_codes, int(edited), round(seconds, 1), json.dumps(detail)))


def cloud_notes(code_id: int = None, day: str = None) -> int:
    sql, args = "SELECT COUNT(*) FROM notes WHERE reader = 'cloud'", []
    if code_id is not None:
        sql += " AND code_id = ?"; args.append(code_id)
    if day is not None:
        sql += " AND day = ?"; args.append(day)
    return scalar(sql, args) or 0


def estimated_spend() -> float:
    return scalar("SELECT COALESCE(SUM(est_usd), 0) FROM llm_calls") or 0.0
