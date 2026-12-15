"""E-mails the agent sends after approval: one invitation per student and one summary to the company.

Plain table layout with inline styles so they render the same in Gmail, Outlook and phone mail apps.
Every message answers: what is this, what do I do now, and where do I go.
"""
from __future__ import annotations

from html import escape

from .ui import count as _n
from .ui import ROLE_AR

BRAND, INK, MUTED, LINE, SOFT = "#0f766e", "#111827", "#6b7280", "#e6e8ec", "#f6f7f9"
FONT = "Tahoma,'Segoe UI',Arial,sans-serif"


def _wrap(preheader: str, body: str) -> str:
    return f"""<!doctype html><html lang="ar" dir="rtl"><body style="margin:0;padding:0;background:{SOFT}">
<span style="display:none;max-height:0;overflow:hidden;opacity:0">{escape(preheader)}</span>
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="background:{SOFT};padding:28px 12px">
<tr><td align="center">
<table role="presentation" width="100%" cellpadding="0" cellspacing="0" style="max-width:600px;background:#fff;border:1px solid {LINE};border-radius:14px;overflow:hidden;font-family:{FONT};color:{INK};direction:rtl;text-align:right">
<tr><td style="padding:18px 28px;border-bottom:1px solid {LINE}">
  <span style="display:inline-block;width:26px;height:26px;line-height:26px;text-align:center;border-radius:7px;background:{BRAND};color:#fff;font-weight:bold;font-size:14px">Q</span>
  <b style="font-size:16px;vertical-align:middle;margin-right:8px">Rlly</b>
</td></tr>
{body}
<tr><td style="padding:18px 28px;background:{SOFT};border-top:1px solid {LINE};font-size:12px;color:{MUTED};line-height:1.7">
  رسالة من وكيل Rlly لتشكيل فرق المشاريع. هذا نموذج تجريبي: أسماء الطلاب والشركات فيه وهمية.
</td></tr>
</table></td></tr></table></body></html>"""


def _h(text: str, sub: str = "") -> str:
    s = f'<p style="margin:6px 0 0;font-size:14px;color:{MUTED};line-height:1.8">{escape(sub)}</p>' if sub else ""
    return f'<tr><td style="padding:26px 28px 8px"><h1 style="margin:0;font-size:21px;line-height:1.5">{escape(text)}</h1>{s}</td></tr>'


def _p(text: str) -> str:
    return f'<tr><td style="padding:8px 28px;font-size:15px;line-height:1.9">{escape(text)}</td></tr>'


def _facts(rows: list[tuple[str, str]]) -> str:
    cells = "".join(
        f'<td style="padding:12px 14px;border-left:1px solid {LINE};vertical-align:top">'
        f'<div style="font-size:12px;color:{MUTED}">{escape(k)}</div><div style="font-size:15px;font-weight:bold;margin-top:2px">{escape(v)}</div></td>'
        for k, v in rows)
    return (f'<tr><td style="padding:12px 28px"><table role="presentation" width="100%" cellpadding="0" cellspacing="0" '
            f'style="border:1px solid {LINE};border-radius:10px;background:{SOFT}"><tr>{cells}</tr></table></td></tr>')


def _section(title: str, inner: str) -> str:
    return (f'<tr><td style="padding:16px 28px 4px"><div style="font-size:13px;font-weight:bold;color:{BRAND};margin-bottom:8px">'
            f'{escape(title)}</div>{inner}</td></tr>')


def _list(items: list[tuple[str, str]]) -> str:
    rows = "".join(f'<tr><td style="padding:9px 0;border-bottom:1px solid {LINE};font-size:14.5px">{escape(a)}</td>'
                   f'<td style="padding:9px 0;border-bottom:1px solid {LINE};font-size:13px;color:{MUTED};text-align:left;white-space:nowrap">{escape(b)}</td></tr>'
                   for a, b in items)
    return f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0">{rows}</table>'


def _steps(items: list[str]) -> str:
    rows = "".join(f'<tr><td style="width:28px;vertical-align:top;padding:5px 0"><span style="display:inline-block;width:22px;height:22px;'
                   f'line-height:22px;text-align:center;border-radius:50%;background:#e7f5f3;color:{BRAND};font-size:12px;font-weight:bold">{i}</span></td>'
                   f'<td style="padding:5px 0;font-size:14.5px;line-height:1.8">{escape(t)}</td></tr>' for i, t in enumerate([t for t in items if t], 1))
    return f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0">{rows}</table>'


def _button(label: str, url: str | None) -> str:
    if not url:
        return ""
    return (f'<tr><td style="padding:20px 28px 26px"><a href="{escape(url)}" style="display:inline-block;background:{BRAND};color:#fff;'
            f'text-decoration:none;font-weight:bold;font-size:15px;padding:12px 22px;border-radius:10px">{escape(label)}</a></td></tr>')


def _roles(m: dict) -> str:
    return "، ".join(ROLE_AR.get(r, r) for r in m.get("roles", [])) or "عضو فريق"


DAYS_AR = ["الاثنين", "الثلاثاء", "الأربعاء", "الخميس", "الجمعة", "السبت", "الأحد"]


def _when(x: dict) -> str:
    """'الأحد 21/12 · 17:00 · 2 س' for a scheduled session, '2 س' otherwise."""
    if not x.get("start"):
        return f"{x.get('hours', '')} س"
    from datetime import datetime
    d = datetime.fromisoformat(x["start"])
    return f"{DAYS_AR[d.weekday()]} {d.day}/{d.month} · {d:%H:%M} · {x.get('hours', '')} س"


def invitation(req: dict, member: dict, team: list[dict], plan: dict, repo: dict, prep: dict | None = None) -> dict:
    """Invitation to one student: why them, what they will do and when, who they work with, what to do now."""
    first = member["name"].split()[0]
    mine = [(i["title"], f"الأسبوع {ms['due_week']} · {i['estimate_hours']} س")
            for ms in plan["milestones"] for i in ms["issues"] if i["assignee_id"] == member["id"]]
    hours = sum(i["estimate_hours"] for ms in plan["milestones"] for i in ms["issues"] if i["assignee_id"] == member["id"])
    mates = [(m["name"], _roles(m)) for m in team if m["id"] != member["id"]]
    strengths = "، ".join(c["label"] for c in member["covers"][:3])
    url = repo.get("html_url")
    body = (
        _h(f"{first}، تم ترشيحك لمشروع جديد", f"«{req['project_title']}»")
        + _p(req.get("summary", ""))
        + _facts([("المدة", f"{_n(req['duration_weeks'], 'أسبوع')}"), ("الالتزام", f"{req['hours_per_week']} س/أسبوع"),
                  ("مهامك", f"{_n(len(mine), 'مهمة')} · {hours} س")])
        + _section("لماذا أنت؟", f'<div style="font-size:14.5px;line-height:1.9">رشّحك الوكيل لأن أعمالك السابقة تُثبت مهارتك في: '
                                 f'<b>{escape(strengths)}</b>.</div>')
        + _section("مهامك", _list(mine) if mine else f'<div style="font-size:14px;color:{MUTED}">تُوزَّع مهامك في أول اجتماع.</div>')
        + (_section("زملاؤك في الفريق", _list(mates)) if mates else "")
        + (_section("الأسبوع الأول: تجهيز", _p(prep.get("summary", "")) + _list(
            [(x.get("topic", ""), _when(x)) for x in (prep.get("schedule") or prep.get("sessions", []))
             if isinstance(x, dict)])
            + (_p("المواعيد مرفقة بملف تقويم (prep-week.ics)؛ افتحه لتُضاف الجلسات إلى تقويمك.") if prep.get("schedule") else ""))
           if prep else "")
        + _section("المطلوب منك الآن", _steps([
            "ردّ على هذه الرسالة بكلمة «موافق» خلال يومين لتأكيد انضمامك.",
            "افتح مساحة عمل المشروع على GitHub واطّلع على المهام المسندة لك.",
            "ابدأ بأول مهمة في المرحلة الأولى؛ تُغلق كل مهمة عند إنجازها."]))
        + _button("افتح مساحة العمل", url)
    )
    text = "\n".join([
        f"{first}، تم ترشيحك لمشروع «{req['project_title']}».", req.get("summary", ""), "",
        f"المدة: {_n(req['duration_weeks'], 'أسبوع')} · {req['hours_per_week']} س/أسبوع", f"لماذا أنت: {strengths}", "", "مهامك:",
        *[f"- {a} ({b})" for a, b in mine], "", "زملاؤك: " + "، ".join(n for n, _ in mates), "",
        "المطلوب الآن: ردّ بكلمة «موافق» خلال يومين، ثم افتح مساحة العمل:", url or ""])
    return {"subject": f"ترشيح للانضمام إلى مشروع «{req['project_title']}»", "text": text,
            "html": _wrap(f"تم ترشيحك لمشروع {req['project_title']} لمدة {_n(req['duration_weeks'], 'أسبوع')}", body)}


def company_summary(req: dict, team_view: dict, plan: dict, repo: dict, approval: dict | None,
                    verification: dict | None) -> dict:
    """Summary to the company: what was set up, who is on the team and why, what happens when."""
    team = team_view["team"]
    url = repo.get("html_url")
    members = "".join(
        f'<tr><td style="padding:10px 0;border-bottom:1px solid {LINE};vertical-align:top">'
        f'<div style="font-size:14.5px;font-weight:bold">{escape(m["name"])}</div>'
        f'<div style="font-size:12.5px;color:{MUTED}">{escape(m["major"])} · {escape(_roles(m))}</div>'
        f'<div style="font-size:13.5px;margin-top:4px;line-height:1.8">{escape(m["reason"])}</div></td></tr>' for m in team)
    roadmap = [(ms["title"], f"حتى الأسبوع {ms['due_week']} · {_n(len(ms['issues']), 'مهمة')}") for ms in plan["milestones"]]
    checked = (f"تحقّق الوكيل بعد الإنشاء: {verification['passed']} من {verification['total']} فحوصات ناجحة."
               if verification else "")
    approved = f"وافق عليه {approval['by']}." if approval else ""
    body = (
        _h("انطلق مشروعك", f"«{req['project_title']}» · {approved}")
        + _p("جهّز الوكيل كل ما يلزم ليبدأ الفريق العمل. التقرير الكامل مرفق بهذه الرسالة (PDF).")
        + _facts([("الفريق", f"{_n(len(team), 'طالب')}"), ("تغطية المهارات الأساسية", f"{int(team_view['critical_coverage'])}٪"),
                  ("المدة", f"{_n(req['duration_weeks'], 'أسبوع')}")])
        + _section("الفريق ولماذا اخترناه", f'<table role="presentation" width="100%" cellpadding="0" cellspacing="0">{members}</table>')
        + _section("خطة العمل", _list(roadmap))
        + _section("ماذا بعد؟", _steps([
            "يؤكد الطلاب انضمامهم خلال يومين (وصلت لكل واحد دعوة بمهامه).",
            f"أول مرحلة «{plan['milestones'][0]['title']}» تنتهي في الأسبوع {plan['milestones'][0]['due_week']}." if plan["milestones"] else "",
            "تتابع التقدم من صفحة المهام على GitHub؛ كل مهمة مُسندة لطالب ومرتبطة بمرحلتها."]))
        + (_p(checked) if checked else "")
        + _button("تابع المشروع على GitHub", url)
    )
    text = "\n".join([
        f"انطلق مشروع «{req['project_title']}». {approved}", "", "الفريق:",
        *[f"- {m['name']} ({m['major']}): {m['reason']}" for m in team], "", "خطة العمل:",
        *[f"- {a} ({b})" for a, b in roadmap], "", checked, url or "", "التقرير الكامل مرفق (PDF)."])
    return {"subject": f"انطلق مشروعك: {req['project_title']}", "text": text,
            "html": _wrap(f"الفريق جاهز: {_n(len(team), 'طالب')} و{_n(len(plan['milestones']), 'مرحلة')}", body)}


def reminder(req: dict, member: dict, tasks: list[dict], week: int, repo: dict) -> dict:
    first = member["name"].split()[0]
    items = [(t["title"], f"مرحلة «{t['milestone']}» · الأسبوع {t['due_week']}") for t in tasks]
    body = (
        _h(f"{first}، تذكير بمهامك هذا الأسبوع", f"«{req['project_title']}» · الأسبوع {week}")
        + _p("مهامك التالية ضمن مرحلة اقترب موعدها، وبالسرعة الحالية قد لا تكتمل في وقتها. إذا كان هناك ما يعيقك، ردّ على هذه "
             "الرسالة أو اكتب تعليقًا على المهمة في GitHub ليتدخل المشرف مبكرًا.")
        + _section("مهامك المفتوحة", _list(items))
        + _button("افتح مهامك", (repo.get("html_url") or "") + "/issues" if repo.get("html_url") else None))
    text = "\n".join([f"{first}، تذكير بمهامك في «{req['project_title']}» (الأسبوع {week}):",
                      *[f"- {a} ({b})" for a, b in items], (repo.get("html_url") or "") + "/issues"])
    return {"subject": f"تذكير: مهامك في «{req['project_title']}» (الأسبوع {week})", "text": text,
            "html": _wrap(f"{_n(len(items), 'مهمة')} تحتاج انتباهك هذا الأسبوع", body)}


def supervisor_alert(req: dict, a: dict, team: dict, repo: dict) -> dict:
    risky = [(r["title"], f"{r['status_ar']} · {r['closed']}/{r['total']} · الأسبوع {r['due_week']}")
             for r in a["milestones"] if r["status"] in ("at_risk", "late")]
    who = [(team[sid]["name"] if sid in team else sid, f"{_n(len(t), 'مهمة')} مفتوحة") for sid, t in a["reminders_for"].items()]
    body = (
        _h("تنبيه: مراحل تحتاج تدخلك", f"«{req['project_title']}» · الأسبوع {a['week']}")
        + _p(a.get("summary", ""))
        + _section("المراحل", _list(risky))
        + (_section("طلاب وصلهم تذكير", _list(who)) if who else "")
        + (_section("التوصية", f'<div style="font-size:14.5px;line-height:1.9">{escape(a["recommendation"])}</div>')
           if a.get("recommendation") else "")
        + _button("افتح المشروع", repo.get("html_url")))
    text = "\n".join([f"تنبيه للمشرف: «{req['project_title']}» الأسبوع {a['week']}", a.get("summary", ""),
                      *[f"- {x} ({y})" for x, y in risky], a.get("recommendation", "")])
    return {"subject": f"تنبيه للمشرف: مراحل في خطر في «{req['project_title']}»", "text": text,
            "html": _wrap("مراحل تحتاج تدخلك هذا الأسبوع", body)}


def weekly_company(req: dict, a: dict, repo: dict) -> dict:
    rows = [(r["title"], f"{r['status_ar']} · {r['closed']}/{r['total']}") for r in a["milestones"]]
    body = (
        _h(f"تقرير الأسبوع {a['week']}", f"«{req['project_title']}»")
        + _facts([("الإنجاز", f"{a['overall_pct']}٪"), ("مهام منجزة", f"{a['closed']} من {a['total']}"),
                  ("مراحل في خطر", str(len(a["at_risk"]) + len(a["late"])))])
        + _p(a.get("summary", ""))
        + _section("المراحل", _list(rows))
        + _p("التقرير الكامل مرفق (PDF).")
        + _button("تابع على GitHub", repo.get("html_url")))
    text = "\n".join([f"تقرير الأسبوع {a['week']}: «{req['project_title']}»", f"الإنجاز {a['overall_pct']}٪",
                      a.get("summary", ""), *[f"- {x} ({y})" for x, y in rows]])
    return {"subject": f"تقرير الأسبوع {a['week']}: {req['project_title']}", "text": text,
            "html": _wrap(f"الإنجاز {a['overall_pct']}٪ حتى الأسبوع {a['week']}", body)}


def person_outcome(state: dict) -> dict:
    """To an individual who applied: placed on a project, or in the pool with the exact gap and a plan."""
    p = state.get("profile", {})
    first = p.get("display_name") or "أهلًا"
    gh = state.get("github") or {}
    appr = state.get("approval") or {}
    placed = appr.get("decision") == "approve" and state.get("placement_issue")
    m = (state.get("matches") or [{}])[0]
    confirmed = [(c["label"], f"موثّقة من «{c['repo']}»") for c in gh.get("claims", []) if c["verdict"] == "confirmed"]
    declared = [(c["label"], "لم نجد لها مستودعًا عامًا بعد") for c in gh.get("claims", []) if c["verdict"] != "confirmed"]
    if not gh.get("claims"):
        declared = [(s["label"], f"مستوى {s['level']}/5 حسب وصفك") for s in p.get("skills", [])]
    body = _h(f"{first}، هذه نتيجة طلبك", p.get("summary", ""))
    if placed:
        body += (_section("انضممت إلى مشروع", _p(f"«{m.get('title', '')}» يحتاج تحديدًا ما تجيده: "
                                               + "، ".join(c["label"] for c in m.get("closes", []))
                                               + ". وافق صاحب المشروع على ضمّك."))
                 + _section("المطلوب منك الآن", _steps([
                     "افتح مستودع المشروع واقرأ المهمة التعريفية التي فُتحت باسمك.",
                     "عرّف بنفسك للفريق في تعليق على تلك المهمة.",
                     "ابدأ بأول مهمة تخص مهارتك؛ تُغلق كل مهمة عند إنجازها."]))
                 + _button("افتح مساحة عمل المشروع", m.get("repo_url")))
    else:
        lp = state.get("learning_path") or {}
        body += _section("أين أنت الآن", _p("أنت في مجمّع المواهب. كل شركة تكتب وصف مشروع من الآن تُفحص مهاراتك "
                                            "معها تلقائيًا، ولن تحتاج للتقديم مرة أخرى."))
        if lp:
            body += _section("ما الذي يفتح لك مشاريع أكثر", _p(lp.get("why", "")) + _list(
                [(f"الأسبوع {x.get('week', '')}", x.get("do", "")) for x in lp.get("steps", []) if isinstance(x, dict)]))
            if lp.get("then"):
                body += _p(lp["then"])
    if confirmed or declared:
        body += _section("مهاراتك كما رأيناها", _list(confirmed + declared))
    text = "\n".join([f"{first}، هذه نتيجة طلبك.", p.get("summary", ""), "",
                      ("انضممت إلى مشروع «" + m.get("title", "") + "»: " + (m.get("repo_url") or "")) if placed
                      else "أنت في مجمّع المواهب وستُرشَّح تلقائيًا مع أول مشروع مناسب."])
    subject = f"انضممت إلى مشروع «{m.get('title', '')}»" if placed else "طلبك في Rlly: أنت في مجمّع المواهب"
    return {"subject": subject, "text": text, "html": _wrap(subject, body)}
