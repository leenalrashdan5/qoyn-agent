"""ReportLab PDF: the project kickoff report (team, coverage, plan, actions, audit trail).

Arabic text is shaped with arabic-reshaper and reordered with python-bidi, and set in
IBM Plex Sans Arabic (bundled under static/fonts, SIL Open Font License).
"""
from __future__ import annotations

import time
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape
from zoneinfo import ZoneInfo

import arabic_reshaper
from bidi.algorithm import get_display
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from ..config import FONT_DIR, OUTPUT_DIR, settings
from . import store

_fonts_ready = False
INK = colors.HexColor("#1b2230")
MUTED = colors.HexColor("#5b6475")
ACCENT = colors.HexColor("#0f9d8a")
LINE = colors.HexColor("#d9dee7")


def _fonts() -> None:
    global _fonts_ready
    if not _fonts_ready:
        pdfmetrics.registerFont(TTFont("Plex", str(FONT_DIR / "IBMPlexSansArabic-Regular.ttf")))
        pdfmetrics.registerFont(TTFont("PlexBold", str(FONT_DIR / "IBMPlexSansArabic-Bold.ttf")))
        _fonts_ready = True


def ar(text) -> str:
    """Shape + reorder for RTL, then escape for ReportLab's mini-markup."""
    return escape(get_display(arabic_reshaper.reshape(str(text if text is not None else ""))))


def _styles() -> dict[str, ParagraphStyle]:
    base = dict(fontName="Plex", alignment=TA_RIGHT, textColor=INK, leading=15, fontSize=9.5)
    return {
        "title": ParagraphStyle("t", **{**base, "fontName": "PlexBold", "fontSize": 18, "leading": 26}),
        "h": ParagraphStyle("h", **{**base, "fontName": "PlexBold", "fontSize": 12.5, "leading": 20,
                                    "textColor": ACCENT, "spaceBefore": 10, "spaceAfter": 4}),
        "p": ParagraphStyle("p", **base),
        "muted": ParagraphStyle("m", **{**base, "textColor": MUTED, "fontSize": 8.5}),
        "cell": ParagraphStyle("c", **{**base, "fontSize": 8.5, "leading": 12}),
        "cellb": ParagraphStyle("cb", **{**base, "fontName": "PlexBold", "fontSize": 8.5, "leading": 12}),
    }


def _table(rows: list[list], st: dict, widths: list[float]) -> Table:
    # RTL: reverse column order so the first logical column sits on the right.
    data = [[Paragraph(ar(c), st["cellb" if i == 0 else "cell"]) for c in reversed(r)] for i, r in enumerate(rows)]
    t = Table(data, colWidths=list(reversed(widths)), repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#eef2f6")),
        ("LINEBELOW", (0, 0), (-1, -1), 0.4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def _local(ts: str) -> str:
    try:
        return datetime.fromisoformat(ts).astimezone(ZoneInfo(settings.timezone)).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return ts


def build(run_id: str, state: dict, audit_rows: list[dict]) -> Path:
    t0 = time.monotonic()
    _fonts()
    st = _styles()
    out_dir = OUTPUT_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"rlly-kickoff-{run_id}.pdf"
    req = state.get("requirements", {})
    team = state.get("team", {})
    plan = state.get("task_plan", {})
    repo = state.get("repo", {})
    emails = state.get("emails", [])

    W = A4[0] - 30 * mm
    story = [
        Paragraph(ar("Rlly — تقرير انطلاق المشروع"), st["title"]),
        Paragraph(ar(f"رقم التشغيل {run_id} · صدر في {_local(store.now_iso())} ({settings.timezone})"), st["muted"]),
        Spacer(1, 6),
        Paragraph(ar("المشروع"), st["h"]),
        Paragraph(ar(req.get("project_title", "")), st["cellb"]),
        Paragraph(ar(req.get("summary", "")), st["p"]),
        Paragraph(ar(f"المدة: {req.get('duration_weeks', '?')} أسابيع · حجم الفريق: {req.get('team_size', '?')} · "
                     f"ساعات أسبوعية لكل عضو: {req.get('hours_per_week', '?')}"), st["muted"]),
    ]
    if state.get("rescope"):
        story += [Paragraph(ar("تعديل النطاق الذي اقترحه الوكيل"), st["h"]),
                  Paragraph(ar(state["rescope"].get("summary", "")), st["p"])]
    if state.get("workshop"):
        w = state["workshop"]
        note = w.get("customer_note") or "أُضيف أسبوع في البداية يجهّز فيه الفريق جزءًا يحتاج خبرة غير متوفرة حاليًا."
        story += [Paragraph(ar("تعديل على المدة"), st["h"]),
                  Paragraph(ar(f"{note} المدة الآن {w.get('weeks_after', '')} أسابيع."), st["p"])]

    story.append(Paragraph(ar("الفريق المعتمد"), st["h"]))
    rows = [["الطالب", "التخصص", "سبب الاختيار", "الساعات"]]
    for m in team.get("team", []):
        rows.append([f"{m['name']} ({m['id']})", m["major"], m["reason"], f"{m['available_hours']}"])
    story.append(_table(rows, st, [W * .22, W * .18, W * .5, W * .1]))
    story.append(Spacer(1, 4))
    b = team.get("baselines", {})
    story.append(Paragraph(ar(
        f"تغطية المهارات الحرجة: {team.get('critical_coverage', 0)}٪ · اختيار عشوائي: "
        f"{b.get('random_avg_critical_coverage', '?')}٪ · الأسبق فالأسبق: {b.get('fcfs_critical_coverage', '?')}٪"),
        st["muted"]))
    if team.get("gaps"):
        story.append(Paragraph(ar("فجوات غير مغطاة: " + "، ".join(team["gaps"])), st["p"]))

    story.append(Paragraph(ar("خطة التسليم"), st["h"]))
    rows = [["المرحلة", "الأسبوع", "المهام"]]
    names = {m["id"]: m["name"] for m in team.get("team", [])}
    for ms in plan.get("milestones", []):
        tasks = " | ".join(f"{i['title']} ← {names.get(i['assignee_id'], i['assignee_id'])}" for i in ms["issues"])
        rows.append([ms["title"], str(ms["due_week"]), tasks])
    story.append(_table(rows, st, [W * .25, W * .08, W * .67]))

    story.append(Paragraph(ar("الإجراءات المنفَّذة"), st["h"]))
    if repo:
        story.append(Paragraph(ar("مستودع GitHub: ") + escape(repo.get("html_url", "")), st["p"]))
        story.append(Paragraph(ar(f"المراحل: {len(state.get('milestones', []))} · المهام: {len(state.get('issues', []))}"),
                               st["muted"]))
    ver = state.get("verification")
    if ver:
        story.append(Paragraph(ar(f"تحقق الوكيل من GitHub بعد التنفيذ: {ver['passed']} من {ver['total']} فحوصات ناجحة"),
                               st["muted"]))
    sent = sum(1 for e in emails if e.get("ok"))
    if emails:
        story.append(Paragraph(ar(f"الدعوات المرسلة بالبريد: {sent} من {len(emails)}"), st["p"]))

    story.append(Paragraph(ar("سجل التدقيق"), st["h"]))
    rows = [["الوقت", "الفاعل", "الحدث"]]
    for a in audit_rows:
        rows.append([_local(a["ts"]), a["actor"], a["event"]])
    story.append(_table(rows, st, [W * .2, W * .22, W * .58]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(ar("جميع بيانات الطلاب في هذا التقرير وهمية ومولّدة لأغراض الاختبار."), st["muted"]))

    doc = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=15 * mm, leftMargin=15 * mm,
                            topMargin=15 * mm, bottomMargin=15 * mm, title=f"Rlly kickoff {run_id}")
    doc.build(story)
    store.log_tool_call(run_id, "reportlab", "build kickoff PDF", "ok", int((time.monotonic() - t0) * 1000),
                        f"{path.name} ({path.stat().st_size // 1024} KB)")
    return path


def build_weekly(run_id: str, state: dict, a: dict) -> Path:
    """Weekly progress report for the company: progress per milestone, risks, reminders, recommendation."""
    t0 = time.monotonic()
    _fonts()
    st = _styles()
    out_dir = OUTPUT_DIR / run_id
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(state.get("tracking", [])) + 1
    path = out_dir / f"rlly-week{a['week']}-{run_id}-{n}.pdf"
    req = state.get("requirements", {})
    names = {m["id"]: m["name"] for m in state.get("team", {}).get("team", [])}
    W = A4[0] - 30 * mm
    story = [
        Paragraph(ar(f"Rlly — تقرير المتابعة الأسبوعي · الأسبوع {a['week']} من {req.get('duration_weeks', '?')}"),
                  st["title"]),
        Paragraph(ar(f"{req.get('project_title', '')} · صدر في {_local(store.now_iso())} ({settings.timezone})"
                     + (" · أسبوع محاكى للعرض" if a.get("simulated") else "")), st["muted"]),
        Spacer(1, 6),
        Paragraph(ar("الخلاصة"), st["h"]),
        Paragraph(ar(a.get("summary", "")), st["p"]),
        Paragraph(ar(f"نسبة الإنجاز الكلية: {a['overall_pct']}٪ ({a['closed']} من {a['total']} مهمة مغلقة على GitHub)"),
                  st["cellb"]),
    ]
    if a.get("recommendation"):
        story += [Paragraph(ar("توصية للمشرف"), st["h"]), Paragraph(ar(a["recommendation"]), st["p"])]
    story.append(Paragraph(ar("المراحل"), st["h"]))
    rows = [["المرحلة", "الأسبوع المستحق", "المغلق", "الحالة"]]
    for r in a["milestones"]:
        rows.append([r["title"], str(r["due_week"]), f"{r['closed']} / {r['total']} ({r['pct']}٪)", r["status_ar"]])
    story.append(_table(rows, st, [W * .46, W * .16, W * .2, W * .18]))
    story.append(Paragraph(ar("القاعدة: المرحلة «في خطر» إذا بقي لها أسبوع أو أقل وأقل من نصف مهامها مغلق، "
                              "و«متأخرة» إذا فات أسبوعها ولم تكتمل."), st["muted"]))
    if a["reminders_for"]:
        story.append(Paragraph(ar("التذكيرات المرسلة"), st["h"]))
        rows = [["الطالب", "المهام المفتوحة في مراحل الخطر"]]
        for sid, tasks in a["reminders_for"].items():
            rows.append([names.get(sid, sid), " | ".join(t["title"] for t in tasks)])
        story.append(_table(rows, st, [W * .25, W * .75]))
    story.append(Spacer(1, 8))
    story.append(Paragraph(ar("مستودع المشروع: ") + escape(state.get("repo", {}).get("html_url", "")), st["muted"]))
    story.append(Paragraph(ar("جميع بيانات الطلاب في هذا التقرير وهمية ومولّدة لأغراض الاختبار."), st["muted"]))
    doc = SimpleDocTemplate(str(path), pagesize=A4, rightMargin=15 * mm, leftMargin=15 * mm,
                            topMargin=15 * mm, bottomMargin=15 * mm, title=f"Rlly week {a['week']} {run_id}")
    doc.build(story)
    store.log_tool_call(run_id, "reportlab", "build weekly PDF", "ok", int((time.monotonic() - t0) * 1000),
                        f"{path.name} ({path.stat().st_size // 1024} KB)")
    return path
