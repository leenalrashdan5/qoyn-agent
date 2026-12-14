"""Append-only audit log. Every plan, guardrail, tool action and human decision lands here."""
from __future__ import annotations

import json
from typing import Any

from .tools.store import connect, now_iso


def log(run_id: str, actor: str, event: str, detail: Any = None) -> None:
    """actor: 'agent', 'system', or 'human:<name>'."""
    with connect() as c:
        c.execute("INSERT INTO audit (run_id, ts, actor, event, detail) VALUES (?,?,?,?,?)",
                  (run_id, now_iso(), actor, event,
                   json.dumps(detail, ensure_ascii=False) if detail is not None else None))


def entries(run_id: str) -> list[dict]:
    with connect() as c:
        rows = c.execute("SELECT * FROM audit WHERE run_id=? ORDER BY id", (run_id,)).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["detail"] = json.loads(d["detail"]) if d["detail"] else None
        out.append(d)
    return out
