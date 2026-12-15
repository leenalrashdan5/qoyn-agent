"""Google Gemini client (REST generateContent) that returns validated JSON.

Every call is a real HTTPS request to the Gemini API. There is no offline
or mock mode: if the key is missing or the API fails, the caller gets an
LLMError with a message that can be shown to the user.
"""
from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Callable

import requests

from ..config import settings
from . import store

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
# Tried in order when the main model is overloaded (503/429), times out or is not available.
FALLBACK_MODELS = [m.strip() for m in os.getenv(
    "GEMINI_FALLBACK_MODELS", "gemini-3.5-flash-lite,gemini-flash-lite-latest,gemini-3.8-flash").split(",")
    if m.strip()]
# Gemini 3 "thinking" depth. Low keeps a planning call to a few seconds.
THINKING_LEVEL = os.getenv("GEMINI_THINKING_LEVEL", "low").strip().lower()
TIMEOUT = 35
PASSES = 2  # cycle through all models twice before giving up (Gemini overload is usually brief)


class LLMError(Exception):
    """A Gemini failure explained in Arabic for the UI."""


def _extract_json(text: str) -> Any:
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = min([i for i in (text.find("{"), text.find("[")) if i >= 0], default=-1)
        if start < 0:
            raise
        end = max(text.rfind("}"), text.rfind("]"))
        return json.loads(text[start:end + 1])


def _post(model: str, body: dict) -> requests.Response:
    return requests.post(API.format(model=model), json=body, timeout=TIMEOUT,
                         headers={"x-goog-api-key": settings.gemini_api_key})


def _call(prompt: str, system: str, temperature: float, run_id: str | None, operation: str,
          extra_parts: list[dict] | None = None) -> str:
    if not settings.tool_status()["gemini"]["ok"]:
        raise LLMError("مفتاح Gemini غير مضبوط. أضيفي GEMINI_API_KEY في ملف .env ثم أعيدي تشغيل الخادم.")
    body = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": prompt}] + (extra_parts or [])}],
        "generationConfig": {"temperature": temperature, "responseMimeType": "application/json"},
    }
    models = [settings.gemini_model] + [m for m in FALLBACK_MODELS if m != settings.gemini_model]
    last = "unknown error"
    for model in models * PASSES:
        if model == models[0] and last != "unknown error":
            time.sleep(4.0)  # second pass: give the service a moment
        cfg = dict(body["generationConfig"])
        if THINKING_LEVEL and model.startswith("gemini-3"):
            cfg["thinkingConfig"] = {"thinkingLevel": THINKING_LEVEL}
        model_body = {**body, "generationConfig": cfg}
        for attempt in range(2):
            t0 = time.monotonic()
            try:
                r = _post(model, model_body)
            except requests.RequestException as e:
                ms = int((time.monotonic() - t0) * 1000)
                store.log_tool_call(run_id, "gemini", f"{operation} · {model}", "network-error", ms, str(e))
                last = f"تعذّر الاتصال بـ Gemini: {e.__class__.__name__}"
                if isinstance(e, requests.Timeout):
                    break  # a slow model: move on to the next one
                time.sleep(1.5)
                continue
            ms = int((time.monotonic() - t0) * 1000)
            if r.status_code == 200:
                data = r.json()
                usage = data.get("usageMetadata", {})
                try:
                    text = "".join(p.get("text", "") for p in data["candidates"][0]["content"]["parts"]
                                   if not p.get("thought"))
                except (KeyError, IndexError):
                    reason = (data.get("promptFeedback") or {}).get("blockReason") or \
                        (data.get("candidates") or [{}])[0].get("finishReason", "EMPTY")
                    store.log_tool_call(run_id, "gemini", f"{operation} · {model}", f"200 empty ({reason})", ms)
                    raise LLMError(f"Gemini لم ترجع نصًا (السبب: {reason}).")
                tin = int(usage.get("promptTokenCount") or 0)
                tout = int(usage.get("candidatesTokenCount") or 0) + int(usage.get("thoughtsTokenCount") or 0)
                store.log_tool_call(run_id, "gemini", f"{operation} · {model}", "200", ms,
                                    f"tokens in={tin} out={tout}", tokens_in=tin, tokens_out=tout)
                return text
            store.log_tool_call(run_id, "gemini", f"{operation} · {model}", str(r.status_code), ms, r.text[:300])
            if r.status_code == 400 and "thinking" in r.text.lower() and "thinkingConfig" in model_body["generationConfig"]:
                model_body = {**body}  # this model does not accept that thinking level: retry without it
                continue
            if r.status_code == 404:
                last = f"النموذج {model} غير متاح"
                break  # try fallback model
            if r.status_code in (400, 401, 403):
                msg = _error_message(r)
                raise LLMError(f"رفضت Gemini الطلب ({r.status_code}): {msg}. تحققي من المفتاح GEMINI_API_KEY.")
            last = f"Gemini أعادت {r.status_code} ({model})"
            if r.status_code == 503:
                break  # model overloaded: go straight to the next model
            time.sleep(2.0)  # 429 / other 5xx: one short retry, then the next model
    raise LLMError(f"فشل الاتصال بـ Gemini بعد عدة محاولات ({last}). حاولي مرة أخرى بعد قليل.")


def _error_message(r: requests.Response) -> str:
    try:
        return r.json()["error"]["message"][:200]
    except Exception:
        return r.text[:200]


def generate_json(prompt: str, *, system: str, run_id: str | None, operation: str,
                  validate: Callable[[Any], Any] | None = None, temperature: float = 0.2) -> Any:
    """Ask Gemini for JSON. If the reply is malformed or fails validation, ask it once to repair."""
    text = _call(prompt, system, temperature, run_id, operation)
    for attempt in range(2):
        try:
            data = _extract_json(text)
            return validate(data) if validate else data
        except (json.JSONDecodeError, ValueError, KeyError, TypeError) as e:
            store.log_tool_call(run_id, "gemini", f"{operation} · validate", "invalid-json", 0, str(e)[:200])
            if attempt == 1:
                raise LLMError("أعادت Gemini ردًا غير صالح مرتين متتاليتين؛ لم يُتخذ أي إجراء. أعيدي المحاولة.") from e
            repair = (f"{prompt}\n\nYour previous reply was invalid: {str(e)[:300]}\n"
                      f"Previous reply:\n{text[:3000]}\n\nReturn ONLY corrected JSON that follows the schema exactly.")
            text = _call(repair, system, 0.0, run_id, f"{operation} · repair")
    raise LLMError("unreachable")


TRANSCRIBE_SYSTEM = """You transcribe a short voice note for a form. The speaker is describing either a software project
their business needs, or themselves as a student/graduate looking for work. Write exactly what was said, in the
language and dialect it was spoken (Jordanian or other Arabic dialect stays dialect, Modern Standard Arabic stays MSA,
English stays English, mixed speech stays mixed; technical terms like React or Flutter in Latin letters). Do not
translate, summarise, answer or add anything. Light punctuation only. If there is no intelligible speech, return an
empty text.
Return JSON: {"text": "..."}"""


def transcribe(audio: bytes, mime: str) -> str:
    """Gemini audio understanding: a recorded voice note to text, keeping the speaker's dialect."""
    import base64
    part = {"inline_data": {"mime_type": mime, "data": base64.b64encode(audio).decode("ascii")}}
    text = _call("Transcribe this voice note.", TRANSCRIBE_SYSTEM, 0.0, None, "transcribe_voice", [part])
    try:
        return str(_extract_json(text).get("text", "")).strip()
    except (json.JSONDecodeError, ValueError, AttributeError):
        return text.strip().strip('"')
