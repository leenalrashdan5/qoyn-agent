"""SQLite store: student pool, skills catalog, runs, steps, tool calls and audit log.

SQLite ships with Python, so the app needs no database server.
"""
from __future__ import annotations

import csv
import functools
import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from typing import Any, Iterator

from ..config import DATA_DIR, DB_PATH

_lock = threading.RLock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS skills (
    skill_id TEXT PRIMARY KEY, label TEXT, label_ar TEXT, aliases TEXT, category TEXT, role TEXT
);
CREATE TABLE IF NOT EXISTS students (
    id TEXT PRIMARY KEY, name TEXT, email TEXT, major TEXT, year INTEGER,
    roles TEXT, available_hours INTEGER, active_project TEXT
);
CREATE TABLE IF NOT EXISTS student_skills (
    student_id TEXT, skill_id TEXT, level INTEGER, evidence TEXT, evidence_ref TEXT,
    PRIMARY KEY (student_id, skill_id)
);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY, created_at TEXT, updated_at TEXT, brief TEXT, status TEXT,
    status_detail TEXT, plan_versions TEXT, state TEXT
);
CREATE TABLE IF NOT EXISTS steps (
    run_id TEXT, idx INTEGER, action TEXT, reason TEXT, status TEXT, started_at TEXT,
    ended_at TEXT, output TEXT, error TEXT, plan_version INTEGER,
    PRIMARY KEY (run_id, idx)
);
CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, tool TEXT, operation TEXT,
    status TEXT, latency_ms INTEGER, summary TEXT, tokens_in INTEGER DEFAULT 0, tokens_out INTEGER DEFAULT 0
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT, ts TEXT, actor TEXT, event TEXT, detail TEXT
);
CREATE TABLE IF NOT EXISTS i18n (src TEXT PRIMARY KEY, en TEXT);
CREATE TABLE IF NOT EXISTS history (
    student_id TEXT, run_id TEXT, ts TEXT, outcome TEXT, detail TEXT
);
CREATE TABLE IF NOT EXISTS assignments (
    student_id TEXT, run_id TEXT, created_at TEXT, PRIMARY KEY (student_id, run_id)
);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect() -> Iterator[sqlite3.Connection]:
    with _lock:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(DB_PATH, timeout=30)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


def init_db() -> None:
    with connect() as c:
        c.executescript(SCHEMA)
        cols = {r["name"] for r in c.execute("PRAGMA table_info(tool_calls)")}
        for col in ("tokens_in", "tokens_out"):  # databases created before these columns existed
            if col not in cols:
                c.execute(f"ALTER TABLE tool_calls ADD COLUMN {col} INTEGER DEFAULT 0")


def ensure_history() -> None:
    """Databases seeded before the history table existed get the synthetic history too."""
    with connect() as c:
        if c.execute("SELECT COUNT(*) FROM history").fetchone()[0]:
            return
    students = json.loads((DATA_DIR / "students.json").read_text(encoding="utf-8"))["students"]
    with connect() as c:
        c.executemany("INSERT INTO history VALUES (?,?,?,?,?)", _synthetic_history(students))


def is_seeded() -> bool:
    with connect() as c:
        return c.execute("SELECT COUNT(*) FROM students").fetchone()[0] > 0


@functools.lru_cache(maxsize=1)
def esco_map() -> dict[str, list[str]]:
    """skill_id -> official ESCO concept URIs (empty list where the catalog skill has no clean ESCO equivalent)."""
    with open(DATA_DIR / "esco_skills.csv", encoding="utf-8", newline="") as f:
        return {r["skill_id"]: [u for u in (r.get("esco_uri") or "").split("|") if u] for r in csv.DictReader(f)}


@functools.lru_cache(maxsize=1)
def onet_map() -> dict[str, dict]:
    """skill_id -> O*NET 30.0 Technology Skills entry {name, code (UNSPSC commodity), hot, occupations}."""
    out = {}
    with open(DATA_DIR / "esco_skills.csv", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("onet_tech"):
                name, code, hot, n = (r["onet_tech"].split("|") + ["", "", "", "0"])[:4]
                out[r["skill_id"]] = {"name": name, "code": code, "hot": hot == "hot", "occupations": int(n or 0)}
    return out


def seed(force: bool = False) -> dict[str, int]:
    """Load data/students.json and data/esco_skills.csv into SQLite."""
    init_db()
    students = json.loads((DATA_DIR / "students.json").read_text(encoding="utf-8"))["students"]
    with open(DATA_DIR / "esco_skills.csv", encoding="utf-8", newline="") as f:
        skills = list(csv.DictReader(f))
    with connect() as c:
        if force:
            for t in ("skills", "students", "student_skills", "assignments"):
                c.execute(f"DELETE FROM {t}")
        c.executemany(
            "INSERT OR REPLACE INTO skills VALUES (:skill_id,:label,:label_ar,:aliases,:category,:role)", skills)
        for s in students:
            c.execute("INSERT OR REPLACE INTO students VALUES (?,?,?,?,?,?,?,?)",
                      (s["id"], s["name"], s["email"], s["major"], s["year"], json.dumps(s["roles"]),
                       s["available_hours"], s["active_project"]))
            for k in s["skills"]:
                c.execute("INSERT OR REPLACE INTO student_skills VALUES (?,?,?,?,?)",
                          (s["id"], k["skill"], k["level"], k["evidence"], k.get("evidence_ref")))
        if force:
            c.execute("DELETE FROM history")
        if not c.execute("SELECT COUNT(*) FROM history").fetchone()[0]:
            c.executemany("INSERT INTO history VALUES (?,?,?,?,?)", _synthetic_history(students))
    return {"students": len(students), "skills": len(skills)}


def _synthetic_history(students: list[dict]) -> list[tuple]:
    """Past outcomes on the platform for some synthetic students (labelled synthetic), so the memory has
    something to read on a fresh database. Real runs add to it (weekly tracking and delivery acceptance)."""
    import random
    rng = random.Random(2026)
    rows = []
    for s in students:
        r = rng.random()
        if r < 0.10:
            for k in range(rng.choice((1, 2))):
                rows.append((s["id"], f"synthetic-{rng.randint(100, 999)}", "2026-10-01T00:00:00+00:00", "late",
                             "مرحلة متأخرة في مشروع سابق (بيانات تجريبية)"))
        elif r < 0.25:
            for k in range(rng.choice((1, 2))):
                rows.append((s["id"], f"synthetic-{rng.randint(100, 999)}", "2026-10-01T00:00:00+00:00", "delivered",
                             "سلّم مشروعًا سابقًا وقُبل (بيانات تجريبية)"))
    return rows


# ---------- catalog & students ----------

def skill_catalog() -> list[dict]:
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM skills ORDER BY skill_id")]


def load_students() -> list[dict]:
    """All students with their skills and their current active assignment, if any."""
    with connect() as c:
        rows = [dict(r) for r in c.execute("SELECT * FROM students ORDER BY id")]
        skills: dict[str, list[dict]] = {}
        for r in c.execute("SELECT * FROM student_skills"):
            skills.setdefault(r["student_id"], []).append(dict(r))
        assigned = {r["student_id"]: r["run_id"] for r in c.execute("SELECT * FROM assignments")}
        hist: dict[str, dict] = {}
        for h in c.execute("SELECT student_id, outcome, COUNT(DISTINCT run_id) n FROM history GROUP BY 1, 2"):
            hist.setdefault(h["student_id"], {})[h["outcome"]] = h["n"]
    for r in rows:
        r["history"] = hist.get(r["id"], {})
        r["roles"] = json.loads(r["roles"])
        r["skills"] = {k["skill_id"]: k for k in skills.get(r["id"], [])}
        if not r["active_project"] and r["id"] in assigned:
            r["active_project"] = f"run {assigned[r['id']]}"
    return rows


def pool_stats() -> dict[str, int]:
    with connect() as c:
        return {
            "students": c.execute("SELECT COUNT(*) FROM students").fetchone()[0],
            "skills": c.execute("SELECT COUNT(*) FROM skills").fetchone()[0],
            "busy": c.execute("SELECT COUNT(*) FROM students WHERE active_project IS NOT NULL").fetchone()[0]
            + c.execute("SELECT COUNT(DISTINCT student_id) FROM assignments").fetchone()[0],
        }


def record_assignments(run_id: str, student_ids: list[str]) -> None:
    with connect() as c:
        for sid in student_ids:
            c.execute("INSERT OR IGNORE INTO assignments VALUES (?,?,?)", (sid, run_id, now_iso()))


def assigned_elsewhere(student_ids: list[str], run_id: str) -> list[str]:
    """Students in this list who are already committed to a different approved project."""
    with connect() as c:
        rows = c.execute("SELECT student_id FROM assignments WHERE run_id != ?", (run_id,)).fetchall()
        busy = {r[0] for r in rows} | {r[0] for r in c.execute(
            "SELECT id FROM students WHERE active_project IS NOT NULL")}
    return [s for s in student_ids if s in busy]


def add_evidence(student_id: str, skill_ids: list[str], evidence_ref: str) -> int:
    """Record an accepted project as evidence for these skills (the strongest evidence type). Returns how many
    skills were upgraded from a weaker evidence type."""
    n = 0
    with connect() as c:
        for sk in skill_ids:
            row = c.execute("SELECT evidence FROM student_skills WHERE student_id=? AND skill_id=?",
                            (student_id, sk)).fetchone()
            if row is None:
                continue
            if row["evidence"] != "accepted_project":
                n += 1
            c.execute("UPDATE student_skills SET evidence='accepted_project', evidence_ref=? "
                      "WHERE student_id=? AND skill_id=?", (evidence_ref, student_id, sk))
    return n


def add_history(student_ids: list[str], run_id: str, outcome: str, detail: str) -> int:
    """Remember an outcome (delivered | late) once per student and run; the matcher reads it next time."""
    n = 0
    with connect() as c:
        for sid in student_ids:
            if c.execute("SELECT 1 FROM history WHERE student_id=? AND run_id=? AND outcome=?",
                         (sid, run_id, outcome)).fetchone():
                continue
            c.execute("INSERT INTO history VALUES (?,?,?,?,?)", (sid, run_id, now_iso(), outcome, detail))
            n += 1
    return n


def upsert_person(sid: str, name: str, major: str, roles: list[str], hours: int, skills: list[dict]) -> None:
    """Register an individual who applied through the join page as a member of the talent pool."""
    with connect() as c:
        c.execute("INSERT OR REPLACE INTO students VALUES (?,?,?,?,?,?,?,?)",
                  (sid, name, f"{sid.lower()}@people.example.com", major, 0, json.dumps(roles), hours, None))
        c.execute("DELETE FROM student_skills WHERE student_id=?", (sid,))
        for k in skills:
            c.execute("INSERT OR REPLACE INTO student_skills VALUES (?,?,?,?,?)",
                      (sid, k["skill_id"], k["level"], k["evidence"], k.get("evidence_ref")))


def release_assignments(run_id: str) -> None:
    with connect() as c:
        c.execute("DELETE FROM assignments WHERE run_id=?", (run_id,))


# ---------- runs ----------

def create_run(run_id: str, brief: str) -> None:
    ts = now_iso()
    with connect() as c:
        c.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?)",
                  (run_id, ts, ts, brief, "planning", "", "[]", "{}"))


def purge_contacts(older_than_min: int) -> int:
    """Erase typed tester emails from runs older than the limit; keep only a masked copy for the result page."""
    since = (datetime.now(timezone.utc) - timedelta(minutes=older_than_min)).isoformat(timespec="seconds")
    n = 0
    with connect() as c:
        rows = c.execute("SELECT id, state FROM runs WHERE created_at < ? AND state LIKE '%notify_email\"%'",
                         (since,)).fetchall()
        for r in rows:
            st = json.loads(r["state"] or "{}")
            addr = st.pop("notify_email", None)
            if not addr:
                continue
            local, _, domain = addr.partition("@")
            st["notify_email_masked"] = (local[:2] + "***@" + domain) if domain else ""
            st["contact_erased"] = True
            c.execute("UPDATE runs SET state=? WHERE id=?", (json.dumps(st, ensure_ascii=False), r["id"]))
            n += 1
    return n


def runs_last_hour() -> int:
    since = (datetime.now(timezone.utc) - timedelta(hours=1)).isoformat(timespec="seconds")
    with connect() as c:
        return c.execute("SELECT COUNT(*) FROM runs WHERE created_at >= ?", (since,)).fetchone()[0]


def get_run(run_id: str) -> dict | None:
    with connect() as c:
        r = c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
    if not r:
        return None
    d = dict(r)
    d["plan_versions"] = json.loads(d["plan_versions"] or "[]")
    d["state"] = json.loads(d["state"] or "{}")
    return d


def i18n_get(keys: list[str]) -> dict[str, str]:
    if not keys:
        return {}
    out = {}
    with connect() as c:
        for i in range(0, len(keys), 400):
            chunk = keys[i:i + 400]
            q = f"SELECT src, en FROM i18n WHERE src IN ({','.join('?' * len(chunk))})"
            out.update({r["src"]: r["en"] for r in c.execute(q, chunk)})
    return out


def i18n_put(pairs: dict[str, str]) -> None:
    if pairs:
        with connect() as c:
            c.executemany("INSERT OR REPLACE INTO i18n VALUES (?, ?)", list(pairs.items()))


def list_runs(limit: int = 12) -> list[dict]:
    with connect() as c:
        rows = c.execute("SELECT id, created_at, brief, status FROM runs ORDER BY created_at DESC LIMIT ?",
                         (limit,)).fetchall()
    return [dict(r) for r in rows]


def update_run(run_id: str, **fields: Any) -> None:
    sets, vals = [], []
    for k, v in fields.items():
        if k in ("plan_versions", "state"):
            v = json.dumps(v, ensure_ascii=False)
        sets.append(f"{k}=?")
        vals.append(v)
    sets.append("updated_at=?")
    vals.append(now_iso())
    with connect() as c:
        c.execute(f"UPDATE runs SET {', '.join(sets)} WHERE id=?", (*vals, run_id))


# ---------- steps ----------

def replace_pending_steps(run_id: str, steps: list[dict], plan_version: int) -> None:
    """Drop not-yet-started steps and write the new remaining plan after the finished ones."""
    with connect() as c:
        c.execute("DELETE FROM steps WHERE run_id=? AND status='pending'", (run_id,))
        start = c.execute("SELECT COALESCE(MAX(idx)+1, 0) FROM steps WHERE run_id=?", (run_id,)).fetchone()[0]
        for i, s in enumerate(steps):
            c.execute("INSERT INTO steps (run_id, idx, action, reason, status, plan_version) VALUES (?,?,?,?,?,?)",
                      (run_id, start + i, s["action"], s.get("reason", ""), "pending", plan_version))


def get_steps(run_id: str) -> list[dict]:
    with connect() as c:
        rows = c.execute("SELECT * FROM steps WHERE run_id=? ORDER BY idx", (run_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["output"] = json.loads(d["output"]) if d["output"] else None
        out.append(d)
    return out


def update_step(run_id: str, idx: int, **fields: Any) -> None:
    if "output" in fields:
        fields["output"] = json.dumps(fields["output"], ensure_ascii=False)
    sets = ", ".join(f"{k}=?" for k in fields)
    with connect() as c:
        c.execute(f"UPDATE steps SET {sets} WHERE run_id=? AND idx=?", (*fields.values(), run_id, idx))


# ---------- tool calls & audit ----------

def log_tool_call(run_id: str | None, tool: str, operation: str, status: str, latency_ms: int,
                  summary: str = "", tokens_in: int = 0, tokens_out: int = 0) -> None:
    with connect() as c:
        c.execute("INSERT INTO tool_calls (run_id, ts, tool, operation, status, latency_ms, summary, tokens_in, "
                  "tokens_out) VALUES (?,?,?,?,?,?,?,?,?)",
                  (run_id, now_iso(), tool, operation, status, latency_ms, summary[:500], tokens_in, tokens_out))


def get_tool_calls(run_id: str) -> list[dict]:
    with connect() as c:
        return [dict(r) for r in c.execute("SELECT * FROM tool_calls WHERE run_id=? ORDER BY id", (run_id,))]


def run_metrics(run_id: str, price_in: float, price_out: float) -> dict:
    """Totals for one run: tool calls, LLM tokens, time spent in tools and an estimated LLM cost (USD)."""
    calls = get_tool_calls(run_id)
    tin = sum(c["tokens_in"] or 0 for c in calls)
    tout = sum(c["tokens_out"] or 0 for c in calls)
    by_tool: dict[str, int] = {}
    for c in calls:
        by_tool[c["tool"]] = by_tool.get(c["tool"], 0) + 1
    return {
        "calls": len(calls), "by_tool": by_tool, "tokens_in": tin, "tokens_out": tout,
        "tool_seconds": round(sum(c["latency_ms"] or 0 for c in calls) / 1000, 1),
        "llm_cost_usd": round(tin / 1e6 * price_in + tout / 1e6 * price_out, 4),
    }
