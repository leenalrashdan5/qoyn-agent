"""Rlly agent — web app entry point.

    pip install -r requirements.txt
    python -m app.main          # then open http://127.0.0.1:8000
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from urllib.parse import quote
from datetime import datetime
from zoneinfo import ZoneInfo

import uvicorn
from fastapi import FastAPI, File, Form, Request, UploadFile
from starlette.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import actions, audit, executor, i18n, planner, tracking, ui
from .config import DATA_DIR, ROOT, settings
from .matching import EVIDENCE_AR
from .tools import github as github_tool
from .tools import llm, mailer, store

app = FastAPI(title="Rlly Agent", docs_url=None, redoc_url=None)
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
templates = Jinja2Templates(directory=ROOT / "templates")

MIN_BRIEF, MAX_BRIEF = 20, 6000
STATUS_AR = {
    "planning": ("الوكيل يخطط", "info"), "running": ("قيد التنفيذ", "info"),
    "waiting_clarification": ("بانتظار إجابة الشركة", "warn"), "waiting_confirmation": ("بانتظار تأكيد المتطلبات", "warn"), "waiting_approval": ("بانتظار الموافقة البشرية", "warn"),
    "done": ("اكتمل", "ok"), "failed": ("توقف بسبب خطأ", "danger"), "rejected": ("رُفض المقترح", "danger"),
    "invalid_input": ("مدخل غير صالح", "danger"),
}
STEP_STATUS_AR = {"pending": "بالانتظار", "running": "يعمل الآن", "done": "تم", "failed": "فشل", "waiting": "متوقف",
                  "edited": "عُدِّل", "rejected": "رُفض", "skipped": "أُلغي", "blocked": "حُجب"}
EVENT_AR = {
    "team_conflict": "طالب انضم لمشروع آخر أثناء الانتظار: أُعيد الاختيار", "brief_submitted": "استلام وصف المشروع", "plan_created": "الوكيل أنشأ الخطة", "replanned": "الوكيل أعاد التخطيط",
    "clarification_requested": "سؤال توضيحي للشركة", "clarification_answered": "إجابة الشركة",
    "paused_for_clarification": "توقف بانتظار الإجابة", "paused_for_confirmation": "توقف بانتظار تأكيد المتطلبات",
    "requirements_confirmed": "✅ تأكيد المتطلبات (موافقة 1)",
    "weekly_check_requested": "طلب متابعة أسبوعية", "weekly_check_failed": "تعذّرت المتابعة الأسبوعية التلقائية",
    "workshop_scheduled": "جدولة جلسات أسبوع التجهيز", "weekly_check_done": "الوكيل أنهى المتابعة الأسبوعية",
    "delivery_accepted": "✅ قبول التسليم (موافقة 3)", "work_evidence_added": "إضافة دليل العمل لملفات الطلاب", "paused_for_approval": "توقف بانتظار الموافقة",
    "profile_submitted": "تقديم شخص لنفسه (بوابة الأفراد)", "github_evidence_read": "قراءة GitHub العام والتحقق من المهارات",
    "added_to_pool": "إضافة لمجمّع المواهب", "placement_approved": "✅ موافقة صاحب المشروع على الضم",
    "placement_declined": "اعتذار صاحب المشروع عن الضم", "member_joined": "انضمام عضو من بوابة الأفراد",
    "approval_granted": "✅ موافقة بشرية", "approval_rejected": "❌ رفض بشري", "approval_edit_requested": "✏️ طلب تعديل",
    "github_repo_created": "إنشاء مستودع GitHub", "invitations_sent": "إرسال الدعوات", "run_completed": "اكتمل المسار",
    "step_failed": "فشل خطوة", "retry_requested": "طلب إعادة المحاولة", "planning_failed": "فشل التخطيط",
    "input_rejected": "رفض المدخل", "external_action_blocked": "حُجب إجراء خارجي", "replan_failed": "فشل إعادة التخطيط",
    "unexpected_error": "خطأ غير متوقع", "replan_skipped": "تخطي إعادة التخطيط",
}


def localtime(ts: str | None, fmt: str = "%H:%M:%S") -> str:
    if not ts:
        return ""
    try:
        return datetime.fromisoformat(ts).astimezone(ZoneInfo(settings.timezone)).strftime(fmt)
    except Exception:
        return ts


def event_ar(e: str) -> str:
    if e.startswith("step_done:"):
        return "✓ " + planner.LABELS_AR.get(e.split(":", 1)[1], e)
    return EVENT_AR.get(e, e)


templates.env.filters["localtime"] = localtime
templates.env.filters["mask"] = mailer.mask
templates.env.filters["memory_sentence"] = actions.memory_sentence
templates.env.filters["event_ar"] = event_ar
templates.env.filters["tojson_pretty"] = lambda v: json.dumps(v, ensure_ascii=False, indent=2)
templates.env.filters["jcompact"] = lambda v: json.dumps(v, ensure_ascii=False)
templates.env.filters["initials"] = ui.initials
templates.env.filters["n"] = ui.count
templates.env.filters["roles_ar"] = lambda rs: "، ".join(ui.ROLE_AR.get(r, r) for r in rs or [])
templates.env.globals.update(LABELS=planner.LABELS_AR, ACTIONS={**planner.ACTIONS, **planner.ACTIONS_C}, TOOL_AR=planner.TOOL_AR,
                             STATUS_AR=STATUS_AR, STEP_STATUS_AR=STEP_STATUS_AR, EVIDENCE_AR=EVIDENCE_AR,
                             STEP_AR=ui.STEP_AR, ROLE_AR=ui.ROLE_AR, STATUS=ui.STATUS)


def measured() -> dict:
    """Headline numbers from the last evaluation run (docs/RESULTS.md), shown on the home and result screens."""
    try:
        s = json.loads((DATA_DIR / "eval" / "results.json").read_text(encoding="utf-8"))["summary"]
        return {"projects": s["reached_approval"], "coverage": round(s["avg_coverage"]),
                "random": round(s["avg_random"]), "fcfs": round(s["avg_fcfs"]),
                "seconds": round(s["avg_seconds"]), "total": s["projects"],
                "asked": s["clarification_when_incomplete"], "incomplete": s["incomplete"],
                "asked_complete": s["clarification_when_complete"], "complete": s["complete"],
                "unsafe": s["external_without_approval"],
                "early": round(s["early_warning"]["recall_pct"])}
    except (OSError, KeyError, ValueError, TypeError):
        return {}


def sample_briefs() -> list[dict]:
    out = []
    for p in sorted((DATA_DIR / "briefs").glob("*.json")):
        try:
            out.append(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            continue
    return out


def _page(request: Request, name: str, **ctx) -> HTMLResponse:
    return templates.TemplateResponse(request, name, {"settings": settings, "tools": settings.tool_status(),
                                                         "measured": measured(), "nav_runs": store.list_runs(8), **ctx})


def _run_or_404(request: Request, run_id: str):
    run = store.get_run(run_id)
    if not run:
        resp = _page(request, "error.html", title="هذا الطلب لم يعد متاحًا",
                     message="ربما انتهت صلاحيته أو أُعيد تشغيل الخادم التجريبي فمُسحت الطلبات القديمة. "
                             "ابدأ طلبًا جديدًا وسيعمل الوكيل من البداية خلال دقيقة.", screen=0)
        resp.status_code = 404
        return None, resp
    return run, None


# ------------------------------------------------------------------ pages

@app.exception_handler(StarletteHTTPException)
async def http_error(request: Request, exc: StarletteHTTPException):
    """Unknown addresses get the same friendly page instead of a bare JSON error."""
    if exc.status_code == 404 and not request.url.path.startswith(("/api/", "/static/")):
        resp = _page(request, "error.html", title="الصفحة غير موجودة",
                     message="الرابط غير صحيح أو لم يعد متاحًا.", screen=0)
        resp.status_code = 404
        return resp
    return JSONResponse({"error": exc.detail}, status_code=exc.status_code)


@app.middleware("http")
async def english(request: Request, call_next):
    """Arabic by default; with the 'lang=en' cookie the HTML is translated on the way out (app/i18n.py)."""
    response = await call_next(request)
    if request.cookies.get("lang") != "en" or "text/html" not in response.headers.get("content-type", ""):
        return response
    body = b"".join([chunk async for chunk in response.body_iterator])
    html = await run_in_threadpool(i18n.to_english, body.decode("utf-8"))
    headers = {k: v for k, v in response.headers.items() if k.lower() not in ("content-length", "content-type")}
    return HTMLResponse(html, status_code=response.status_code, headers=headers)


@app.get("/lang/{code}")
def set_lang(code: str, next: str = "/"):
    nxt = next if next.startswith("/") and not next.startswith("//") else "/"
    r = RedirectResponse(nxt, status_code=303)
    r.set_cookie("lang", "en" if code == "en" else "ar", max_age=60 * 60 * 24 * 180, samesite="lax")
    return r


@app.get("/", response_class=HTMLResponse)
def index(request: Request, error: str = "", brief: str = ""):
    return _page(request, "index.html", briefs=sample_briefs(), runs=store.list_runs(), stats=store.pool_stats(),
                 error=error, brief=brief, notify_email="", screen=1)


VOICE_MAX_BYTES = 4 * 1024 * 1024      # ~2 minutes of 16 kHz mono WAV
VOICE_TYPES = {"audio/wav", "audio/x-wav", "audio/webm", "audio/ogg", "audio/mp4", "audio/mpeg", "audio/aac"}
_voice_times: list[float] = []


@app.post("/voice")
async def voice(audio: UploadFile = File(...)):
    """Voice input: the browser records, Gemini transcribes (dialect kept), the text goes back into the box
    for the person to read and edit before sending. The audio is not stored."""
    now = time.time()
    _voice_times[:] = [t for t in _voice_times if now - t < 3600]
    if len(_voice_times) >= settings.runs_per_hour * 3:
        return JSONResponse({"error": "وصلنا الحد المسموح للتسجيلات في هذه الساعة. اكتب النص بدل ذلك."}, status_code=429)
    mime = (audio.content_type or "").split(";")[0].strip().lower()
    if mime not in VOICE_TYPES:
        return JSONResponse({"error": "صيغة الصوت غير مدعومة."}, status_code=415)
    data = await audio.read(VOICE_MAX_BYTES + 1)
    if len(data) > VOICE_MAX_BYTES:
        return JSONResponse({"error": "التسجيل أطول من المسموح (دقيقتان)."}, status_code=413)
    if len(data) < 2000:
        return JSONResponse({"error": "التسجيل قصير جدًا، الرجاء المحاولة مرة أخرى."}, status_code=400)
    _voice_times.append(now)
    try:
        text = await run_in_threadpool(llm.transcribe, data, "audio/wav" if mime == "audio/x-wav" else mime)
    except llm.LLMError as e:
        return JSONResponse({"error": str(e)}, status_code=502)
    if not text:
        return JSONResponse({"error": "لم نسمع كلامًا واضحًا، الرجاء المحاولة مرة أخرى بصوت أقرب للميكروفون."}, status_code=422)
    return {"text": text[:4000]}


@app.post("/runs")
def create_run(request: Request, brief: str = Form(""), notify_email: str = Form("")):
    text = (brief or "").strip()
    mail = (notify_email or "").strip()
    error = ""
    letters = re.findall(r"[^\W\d_]", text)
    if not text:
        error = "الرجاء كتابة وصف المشروع أو اختيار أحد الأمثلة الجاهزة."
    elif len(text) < MIN_BRIEF or len(letters) < 10:
        error = f"الوصف قصير جدًا. اكتب جملة أو جملتين على الأقل عن المشروع ({MIN_BRIEF} حرفًا على الأقل)."
    elif len(text) > MAX_BRIEF:
        error = f"الوصف طويل جدًا ({len(text)} حرفًا). الحد الأقصى {MAX_BRIEF} حرف."
    elif mail and not mailer.valid_email(mail):
        error = "البريد الإلكتروني غير صحيح. اكتبه كاملًا مثل name@example.com أو اترك الحقل فارغًا."
    elif store.runs_last_hour() >= settings.runs_per_hour:
        error = "تم الوصول للحد الأقصى من التشغيلات في الساعة لهذا العرض التجريبي. الرجاء المحاولة بعد قليل."
    elif not settings.tool_status()["gemini"]["ok"]:
        error = "مفتاح Gemini غير مضبوط في ملف .env؛ لا يمكن للوكيل التخطيط بدونه."
    if error:
        return _page(request, "index.html", briefs=sample_briefs(), runs=store.list_runs(), stats=store.pool_stats(),
                     error=error, brief=text, notify_email=mail, screen=1)
    run_id = executor.new_run(text, extra={"notify_email": mail} if mail else None)
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


# ------------------------------------------------------------------ individuals (second entry point, same track)

JOIN_EXAMPLES = [  # synthetic people written for testing
    {"title": "مطوّرة عقود ذكية", "text": "اسمي سلمى، خريجة أنظمة معلومات، بكتب عقود ذكية بـ Solidity من سنة، وعملت مشروع توثيق "
                                         "شهادات على Ethereum، وبعرف JavaScript وNode.js. فاضية حوالي 12 ساعة بالأسبوع."},
    {"title": "Frontend graduate", "text": "I'm Omar, a fresh CS graduate. I build websites with React and Tailwind, did two freelance "
                                           "landing pages and a small booking site. About 15 hours a week."},
    {"title": "طالب Flutter (خليجي)", "text": "أنا خالد طالب سنة رابعة، أسوي تطبيقات Flutter وعندي تطبيق منشور على المتجر "
                                            "مربوط مع Firebase، أبي مشروع حقيقي أشتغل عليه، وقتي 10 ساعات بالأسبوع."},
    {"title": "وصف غامض", "text": "بدي اشتغل بأي اشي بالبرمجة، تعبت وأنا أقدم."},
]


@app.get("/join", response_class=HTMLResponse)
def join_page(request: Request):
    return _page(request, "join.html", examples=JOIN_EXAMPLES, about="", github="", consent=False, error="",
                 notify_email="", screen=0, gh_demo=settings.github_allowed())


@app.post("/join")
def join(request: Request, about: str = Form(""), github: str = Form(""), consent: str = Form(""),
         notify_email: str = Form("")):
    text, user = (about or "").strip(), (github or "").strip().lstrip("@")
    mail = (notify_email or "").strip()
    user = re.sub(r"^https?://(www\.)?github\.com/", "", user).strip("/")
    error = ""
    if len(text) < 15 or len(re.findall(r"[^\W\d_]", text)) < 10:
        error = "اكتب جملة أو جملتين على الأقل عن نفسك: شو بتعرف تعمل، وشو عملت قبل."
    elif len(text) > MAX_BRIEF:
        error = f"النص طويل جدًا. الحد الأقصى {MAX_BRIEF} حرف."
    elif user and not re.match(github_tool.USERNAME_RE, user):
        error = "اسم مستخدم GitHub غير صالح."
    elif mail and not mailer.valid_email(mail):
        error = "البريد الإلكتروني غير صحيح. اكتبه كاملًا مثل name@example.com أو اترك الحقل فارغًا."
    elif user and settings.github_allowed() is not None and user.lower() not in settings.github_allowed():
        demo = "، ".join(settings.github_allowed())
        error = ("النسخة التجريبية تقبل الحسابات التجريبية فقط" + (f" ({demo})" if demo else "") +
                 "، حتى لا يقرأ العرض العام حساب شخص حقيقي. اترك الحقل فارغًا أو استخدم الحساب التجريبي، "
                 "ولقراءة أي حساب شغّل النسخة المحلية.")
    elif user and not consent:
        error = "لقراءة حسابك على GitHub نحتاج موافقتك (المربع تحت الحقل). أو اترك الحقل فارغًا."
    elif store.runs_last_hour() >= settings.runs_per_hour:
        error = "تم الوصول للحد الأقصى من التشغيلات في الساعة لهذا العرض التجريبي. الرجاء المحاولة بعد قليل."
    elif not settings.tool_status()["gemini"]["ok"]:
        error = "مفتاح Gemini غير مضبوط؛ لا يمكن للوكيل التخطيط بدونه."
    if error:
        return _page(request, "join.html", examples=JOIN_EXAMPLES, about=text, github=user, consent=bool(consent),
                     error=error, notify_email=mail, screen=0, gh_demo=settings.github_allowed())
    run_id = executor.new_run(text, kind="person", extra={"github_user": user or None, "consent": bool(consent and user),
                                                          **({"notify_email": mail} if mail else {})})
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


@app.post("/runs/{run_id}/placement")
def placement(run_id: str, decision: str = Form(""), by: str = Form(""), note: str = Form("")):
    if store.get_run(run_id) and by.strip() and decision in ("approve", "decline"):
        try:
            executor.decide_placement(run_id, "approve" if decision == "approve" else "reject", by.strip()[:80],
                                      note.strip()[:300])
        except executor.ActionError:
            pass
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


@app.get("/runs/{run_id}", response_class=HTMLResponse)
def run_page(request: Request, run_id: str):
    run, err = _run_or_404(request, run_id)
    if err:
        return err
    return _page(request, "run.html", run=run, **_run_view(run_id),
                 screen=0 if run["state"].get("kind") == "person" else 2)


@app.get("/runs/{run_id}/live", response_class=HTMLResponse)
def run_live(request: Request, run_id: str):
    """Server-rendered fragment that the run screen polls (no front-end build needed)."""
    run, err = _run_or_404(request, run_id)
    if err:
        return HTMLResponse('<div data-status="gone" class="note warn"><span class="ic">!</span><div>هذا الطلب لم يعد متاحًا. '
                            '<a href="/">ابدأ طلبًا جديدًا</a></div></div>', status_code=404)
    return _page(request, "_live_person.html" if run["state"].get("kind") == "person" else "_live.html",
                 run=run, **_run_view(run_id))


def _run_view(run_id: str) -> dict:
    """What the customer-facing run screen needs: the steps and, in words, how the plan changed."""
    run = store.get_run(run_id)
    steps = store.get_steps(run_id)
    versions = run["plan_versions"] if run else []
    return {"steps": steps, "current": ui.current_step(steps), "changes": ui.plan_changes(versions)}


def _details_view(run_id: str) -> dict:
    """Everything an auditor or judge needs: plan versions, raw outputs, tool calls, metrics, audit log."""
    run = store.get_run(run_id)
    return {"steps": store.get_steps(run_id), "calls": store.get_tool_calls(run_id),
            "metrics": _metrics(run_id), "plan_diffs": _plan_diffs(run["plan_versions"] if run else []),
            "audit_rows": audit.entries(run_id)}


def _metrics(run_id: str) -> dict:
    return store.run_metrics(run_id, settings.gemini_price_in, settings.gemini_price_out)


def _plan_diffs(versions: list[dict]) -> dict[int, dict]:
    """For each plan version: which steps were added or dropped compared with the version before it."""
    diffs = {}
    for prev, cur in zip(versions, versions[1:]):
        before, after = set(prev["steps"]), set(cur["steps"])
        finished = set(cur.get("done_before", []))  # executed steps are not "removed", they are done
        diffs[cur["version"]] = {"added": sorted(after - before),
                                 "removed": sorted(before - after - finished),
                                 "done": len(cur.get("done_before", []))}
    return diffs


@app.get("/runs/{run_id}/details", response_class=HTMLResponse)
def details_page(request: Request, run_id: str):
    run, err = _run_or_404(request, run_id)
    if err:
        return err
    return _page(request, "details.html", run=run, **_details_view(run_id), screen=0)


@app.get("/api/runs/{run_id}")
def run_json(run_id: str):
    run = store.get_run(run_id)
    if not run:
        return JSONResponse({"error": "not found"}, status_code=404)
    return {"id": run_id, "status": run["status"], "status_detail": run["status_detail"],
            "plan_versions": run["plan_versions"], "steps": store.get_steps(run_id),
            "tool_calls": store.get_tool_calls(run_id)}


@app.post("/runs/{run_id}/clarify")
def clarify(request: Request, run_id: str, answer: str = Form(""), by: str = Form("")):
    if not store.get_run(run_id):
        return RedirectResponse(f"/runs/{run_id}", status_code=303)
    answer, by = answer.strip(), (by.strip() or "صاحب الشركة")
    if len(answer) < 2:
        return RedirectResponse(f"/runs/{run_id}?err=answer", status_code=303)
    try:
        executor.answer_clarification(run_id, answer[:2000], by[:80])
    except executor.ActionError:
        pass
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


@app.post("/runs/{run_id}/confirm")
def confirm(run_id: str, by: str = Form(""), team_size: str = Form(""), duration_weeks: str = Form(""),
            hours_per_week: str = Form(""), note: str = Form("")):
    if store.get_run(run_id):
        num = lambda v: int(v) if v.strip().isdigit() else None
        try:
            executor.confirm_requirements(run_id, (by.strip() or "صاحب الشركة")[:80], num(team_size),
                                          num(duration_weeks), num(hours_per_week), note.strip()[:500])
        except executor.ActionError:
            pass
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


@app.get("/runs/{run_id}/approval", response_class=HTMLResponse)
def approval_page(request: Request, run_id: str):
    run, err = _run_or_404(request, run_id)
    if err:
        return err
    if not run["state"].get("team") or not run["state"].get("task_plan"):
        return RedirectResponse(f"/runs/{run_id}", status_code=303)  # not at the approval step yet
    waiting = run["status"] == "waiting_approval"
    team = run["state"]["team"]
    members = team["team"]
    cap = {m["id"]: m["available_hours"] * run["state"]["requirements"]["duration_weeks"] for m in members}
    tasks = {m["id"]: [] for m in members}
    for ms in (run["state"].get("task_plan") or {}).get("milestones", []):
        for i in ms["issues"]:
            tasks.setdefault(i["assignee_id"], []).append(i)
    return _page(request, "approval.html", run=run, s=run["state"], waiting=waiting, cap=cap, tasks=tasks,
                 names={m["id"]: m["name"] for m in members}, screen=3)


@app.post("/runs/{run_id}/decision")
async def decision(request: Request, run_id: str):
    if not store.get_run(run_id):
        return RedirectResponse(f"/runs/{run_id}", status_code=303)
    form = await request.form()
    d = form.get("decision", "")
    by = (form.get("approver") or "").strip()[:80]
    role = str(form.get("role") or "company")
    note = (form.get("note") or "").strip()[:1000]
    exclude = [x for x in form.getlist("exclude") if isinstance(x, str)]
    size = form.get("team_size") or None
    if not by:
        return RedirectResponse(f"/runs/{run_id}/approval?err=name", status_code=303)
    if d == "edit" and not exclude and not size:
        return RedirectResponse(f"/runs/{run_id}/approval?err=edit", status_code=303)
    try:
        executor.decide(run_id, d, by, note, exclude, int(size) if size else None, role)
    except (executor.ActionError, ValueError):
        return RedirectResponse(f"/runs/{run_id}/approval?err=state", status_code=303)
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


@app.post("/runs/{run_id}/retry")
def retry(run_id: str):
    if store.get_run(run_id):
        executor.retry(run_id)
    return RedirectResponse(f"/runs/{run_id}", status_code=303)


@app.get("/runs/{run_id}/result", response_class=HTMLResponse)
def result_page(request: Request, run_id: str):
    run, err = _run_or_404(request, run_id)
    if err:
        return err
    if run["state"].get("kind") == "person":
        return RedirectResponse(f"/runs/{run_id}", status_code=303)
    return _page(request, "result.html", run=run, s=run["state"], story=ui.story(audit.entries(run_id)), measured=measured(),
                 week_now=tracking.current_week(run["state"]), screen=4)


@app.post("/runs/{run_id}/weekly")
def weekly(run_id: str, week: str = Form("1"), by: str = Form("")):
    if store.get_run(run_id):
        try:
            tracking.run_weekly(run_id, int(week) if week.isdigit() else 1, (by.strip() or "المشرف")[:80])
        except executor.ActionError as e:
            return RedirectResponse(f"/runs/{run_id}/result?track_err={quote(str(e))}#tracking", status_code=303)
    return RedirectResponse(f"/runs/{run_id}/result#tracking", status_code=303)


@app.post("/runs/{run_id}/accept")
def accept(run_id: str, by: str = Form(""), note: str = Form("")):
    if not by.strip():
        return RedirectResponse(f"/runs/{run_id}/result?acc_err=name#accept", status_code=303)
    if store.get_run(run_id):
        try:
            tracking.accept_delivery(run_id, by.strip()[:80], note.strip()[:500])
        except executor.ActionError as e:
            return RedirectResponse(f"/runs/{run_id}/result?acc_err={quote(str(e))}#accept", status_code=303)
    return RedirectResponse(f"/runs/{run_id}/result#accept", status_code=303)


@app.get("/runs/{run_id}/weekly/{n}.pdf")
def weekly_pdf(request: Request, run_id: str, n: int):
    run = store.get_run(run_id)
    reports = (run or {}).get("state", {}).get("tracking", []) if run else []
    rel = reports[n].get("report_path") if 0 <= n < len(reports) else None
    if not rel or not (ROOT / rel).exists():
        resp = _page(request, "error.html", title="التقرير غير متوفر", message="لم يعد هذا التقرير متاحًا.", screen=0)
        resp.status_code = 404
        return resp
    return FileResponse(ROOT / rel, media_type="application/pdf", filename=Path(rel).name)


@app.get("/runs/{run_id}/report.pdf")
def report_pdf(request: Request, run_id: str):
    run = store.get_run(run_id)
    rel = run and run["state"].get("report_path")
    if not rel or not (ROOT / rel).exists():
        resp = _page(request, "error.html", title="التقرير غير متوفر",
                     message="لم يُجهَّز تقرير لهذا الطلب بعد، أو لم يعد الطلب متاحًا.", screen=0)
        resp.status_code = 404
        return resp
    return FileResponse(ROOT / rel, media_type="application/pdf", filename=f"rlly-kickoff-{run_id}.pdf")


@app.get("/runs/{run_id}/audit.json")
def audit_json(run_id: str):
    if not store.get_run(run_id):
        return JSONResponse({"error": "هذا الطلب غير موجود."}, status_code=404)
    return JSONResponse(audit.entries(run_id))


@app.get("/health")
def health():
    return {"ok": True, "tools": {k: v["ok"] for k, v in settings.tool_status().items()}, **store.pool_stats()}


# ------------------------------------------------------------------ startup

def prepare() -> None:
    store.init_db()
    if not store.is_seeded():
        counts = store.seed()
        print(f"[rlly] seeded database: {counts['students']} synthetic students, {counts['skills']} skills")
    store.ensure_history()


_scheduler_started = False


@app.on_event("startup")
def start_scheduler() -> None:
    """Weekly follow-up without a button: a daemon thread checks every AUTO_WEEKLY_MINUTES."""
    global _scheduler_started
    if settings.auto_weekly_minutes > 0 and not _scheduler_started:
        import threading
        _scheduler_started = True
        threading.Thread(target=tracking.scheduler_loop, args=(settings.auto_weekly_minutes * 60,),
                         daemon=True, name="weekly-scheduler").start()
    if not _purger_started:
        _start_purger()


_purger_started = False


def _start_purger() -> None:
    """Privacy: a typed tester email is kept only CONTACT_TTL_MINUTES, then erased (masked copy stays)."""
    global _purger_started
    import threading
    import time as _t
    _purger_started = True

    def loop() -> None:
        while True:
            try:
                n = store.purge_contacts(settings.contact_ttl_minutes)
                if n:
                    print(f"[rlly] erased {n} tester email(s) older than {settings.contact_ttl_minutes} min")
            except Exception as e:  # never let the privacy sweep crash the app
                print(f"[rlly] contact purge failed: {e}")
            _t.sleep(300)
    threading.Thread(target=loop, daemon=True, name="contact-purger").start()


def main() -> None:
    prepare()
    print("\n  Rlly agent")
    for t in settings.tool_status().values():
        print(f"   {'✓' if t['ok'] else '✗'} {t['label']:<14} {'' if t['ok'] else '→ set ' + t['env'] + ' in .env'}")
    print(f"\n  Open http://127.0.0.1:{settings.port}\n")
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning")


prepare()

if __name__ == "__main__":
    main()
