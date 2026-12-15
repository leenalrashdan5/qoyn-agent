"""Arabic / English interface.

Screens are written once, in Arabic. When the visitor picks English, the rendered page is translated on the way
out: fixed interface text comes from a reviewed dictionary (data/i18n/en.json); text the agent generated during a
run (summaries, reasons, questions) is translated by Gemini once and cached, so the whole flow reads in English
without a second set of templates. Personal names are transliterated; user input inside text boxes is left as typed.
"""
from __future__ import annotations

import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

from .config import DATA_DIR
from .tools import store
from .tools.llm import LLMError, generate_json

AR = re.compile(r"[؀-ۿ]")
TAG = re.compile(r"(<[^>]+>)")
ATTR = re.compile(r'\b(placeholder|title|aria-label|alt|data-confirm)="([^"]*)"')
SKIP_OPEN = re.compile(r"<(script|style|textarea|pre|code)\b", re.I)
SKIP_CLOSE = re.compile(r"</(script|style|textarea|pre|code)\s*>", re.I)

SYSTEM = """You translate the Arabic interface of QOYN, a product that turns a small business's project brief into a
selected student team and a real GitHub project, and connects students and graduates to real company projects.
Translate each item into clear, natural product English (short, confident, plain words; sentence case).
Keep numbers, percentages, code, file names, URLs, e-mail addresses, GitHub, ESCO, O*NET, PDF, QOYN as they are.
Transliterate Arabic personal names (e.g. «حمزة الحداد» -> "Hamza Al-Haddad"). Keep leading/trailing symbols
(✓ ✋ ↻ • ·). An arrow «←» at the end of a button means "go forward": write it as "→".
Return JSON: {"t": ["...", "..."]} with exactly one translation per input item, in the same order."""

_lock = threading.Lock()
_pending: set[str] = set()


@lru_cache(maxsize=1)
def _static() -> dict[str, str]:
    try:
        return json.loads((DATA_DIR / "i18n" / "en.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def _lookup(keys: list[str]) -> dict[str, str]:
    st = _static()
    found = {k: st[k] for k in keys if k in st}
    rest = [k for k in keys if k not in found]
    if rest:
        found.update(store.i18n_get(rest))
    return found


CHUNK = 25


def _translate_chunk(chunk: list[str]) -> dict[str, str]:
    d = generate_json(json.dumps({"items": chunk}, ensure_ascii=False), system=SYSTEM, run_id=None,
                      operation="translate_ui",
                      validate=lambda d, n=len(chunk): d if isinstance(d.get("t"), list) and len(d["t"]) == n
                      else (_ for _ in ()).throw(ValueError(f"expected {n} items")))
    pairs = {a: str(b) for a, b in zip(chunk, d["t"]) if b}
    store.i18n_put(pairs)
    return pairs


def translate_batch(texts: list[str]) -> dict[str, str]:
    """Gemini, in small chunks sent in parallel (a page's new text is ready in one model round-trip);
    results go to the cache. Raises LLMError only if every chunk failed."""
    chunks = [texts[i:i + CHUNK] for i in range(0, len(texts), CHUNK)]
    out: dict[str, str] = {}
    errors = []
    with ThreadPoolExecutor(max_workers=min(4, len(chunks) or 1)) as pool:
        for fut in [pool.submit(_translate_chunk, c) for c in chunks]:
            try:
                out.update(fut.result())
            except LLMError as e:
                errors.append(e)
    if errors and not out:
        raise errors[0]
    return out


def _background(texts: list[str]) -> None:
    with _lock:
        todo = [t for t in texts if t not in _pending]
        _pending.update(todo)
    if not todo:
        return

    def work():
        try:
            translate_batch(todo)
        except LLMError:
            pass
        finally:
            with _lock:
                _pending.difference_update(todo)
    threading.Thread(target=work, daemon=True).start()


def _segments(html: str) -> list[tuple[int, str]]:
    """(index into the split list, text) for every translatable text node."""
    parts = TAG.split(html)
    out, skip = [], 0
    for i, p in enumerate(parts):
        if i % 2:  # a tag
            if SKIP_OPEN.match(p):
                skip += 1
            elif SKIP_CLOSE.match(p):
                skip = max(0, skip - 1)
            continue
        if not skip and AR.search(p) and (len(_norm(p)) > 2 or _norm(p) == "س"):
            out.append((i, p))  # 1-2 letter nodes are avatar initials: left as they are
    return out


def to_english(html: str, wait_s: float = 8.0) -> str:
    """Translate a rendered page. Unknown strings are translated now (up to wait_s), the rest in the background."""
    parts = TAG.split(html)
    nodes = _segments(html)
    attrs = {m.group(2) for i in range(1, len(parts), 2) for m in ATTR.finditer(parts[i]) if AR.search(m.group(2))}
    keys = sorted({_norm(t) for _, t in nodes} | {_norm(a) for a in attrs})
    known = _lookup(keys)
    missing = [k for k in keys if k not in known]
    if missing:
        result: dict[str, str] = {}

        def sync():
            try:
                result.update(translate_batch(missing))
            except LLMError:
                pass
        t = threading.Thread(target=sync, daemon=True)
        t.start()
        t.join(wait_s)
        known.update(result)
        if t.is_alive():
            _background([k for k in missing if k not in result])

    def tr(text: str) -> str:
        k = _norm(text)
        if k not in known:
            return text
        lead = text[:len(text) - len(text.lstrip())]
        trail = text[len(text.rstrip()):]
        return lead + known[k] + trail

    for i, text in nodes:
        parts[i] = tr(text)
    for i in range(0, len(parts), 2):
        if parts[i].strip() == "؟":  # the question badge
            parts[i] = parts[i].replace("؟", "?")
        elif "٪" in parts[i] and re.fullmatch(r"[\s\d.,/+٪-]+", parts[i]):  # bare numbers like 96٪
            parts[i] = parts[i].replace("٪", "%")
    for i in range(1, len(parts), 2):
        if AR.search(parts[i]) and ATTR.search(parts[i]):
            parts[i] = ATTR.sub(lambda m: f'{m.group(1)}="{tr(m.group(2)).replace(chr(34), "&quot;")}"', parts[i])
    out = "".join(parts)
    return re.sub(r'<html lang="ar" dir="rtl">', '<html lang="en" dir="ltr">', out, count=1)
