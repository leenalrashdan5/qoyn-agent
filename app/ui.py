"""Plain-language wording for the customer-facing screens.

The agent's internals (action ids, tool names, raw outputs) stay in the technical log page;
the customer screens use the sentences below.
"""
from __future__ import annotations

from . import planner

# What each step means for the company owner, in everyday words.
STEP_AR = {
    "analyze_requirements": "فهم فكرة مشروعك",
    "ask_clarification": "سؤال لك لتوضيح نقطة ناقصة",
    "confirm_requirements": "تأكيدك أن الوكيل فهم مشروعك صح",
    "map_skills": "تحديد المهارات التي يحتاجها المشروع",
    "gap_analysis": "فحص توفّر هذه المهارات بين الطلاب",
    "rescope": "تعديل النطاق ليناسب المهارات المتاحة",
    "propose_workshop": "حلّ لمهارة غير متوفرة عند الطلاب",
    "analyze_profile": "فهم ما تجيده من كلامك", "ask_person": "سؤال قصير لك",
    "verify_github": "التحقق من أعمالك على GitHub", "add_to_pool": "إضافتك لمجمّع المواهب",
    "match_open_projects": "البحث عن مشروع جارٍ يحتاجك", "learning_path": "تحديد ما يفتح لك مشاريع أكثر",
    "approve_placement": "موافقة صاحب المشروع على ضمّك", "notify_project": "إبلاغ فريق المشروع على GitHub",
    "send_person_email": "إرسال النتيجة لك بالبريد",
    "build_team": "اختيار أنسب فريق من الطلاب",
    "plan_tasks": "تقسيم العمل إلى مراحل ومهام",
    "human_approval": "مراجعتك وموافقتك",
    "create_github_repo": "إنشاء مساحة عمل المشروع على GitHub",
    "create_milestones_issues": "إضافة المراحل والمهام إلى مساحة العمل",
    "verify_delivery": "التأكد أن كل شيء أُنشئ بشكل صحيح",
    "send_invitations": "إرسال دعوات الانضمام للطلاب",
    "generate_report": "تجهيز تقرير الانطلاق (PDF)",
    "notify_company": "إرسال ملخص المشروع إلى بريدك",
}
assert set(STEP_AR) == set(planner.ACTIONS) | set(planner.ACTIONS_C)

ROLE_AR = {"frontend": "واجهات أمامية", "backend": "خوادم وقواعد بيانات", "mobile": "تطبيقات موبايل",
           "data": "تحليل بيانات", "ai": "ذكاء اصطناعي", "design": "تصميم", "devops": "تشغيل ونشر",
           "qa": "اختبار جودة"}

# Short status badge per run status: (text, tone).
STATUS = {
    "planning": ("يخطط الآن", "info"), "running": ("يعمل الآن", "info"),
    "waiting_clarification": ("بانتظار إجابتك", "warn"), "waiting_confirmation": ("بانتظار تأكيدك", "warn"), "waiting_approval": ("بانتظار موافقتك", "warn"),
    "done": ("اكتمل", "ok"), "failed": ("متوقف", "danger"), "rejected": ("مرفوض", "neutral"),
    "invalid_input": ("لم يبدأ", "neutral"),
}


# Arabic counted nouns: (one, two, plural for 3-10, singular accusative for 11+)
_COUNT = {
    "مهمة": ("مهمة واحدة", "مهمتان", "مهام", "مهمة"),
    "مرحلة": ("مرحلة واحدة", "مرحلتان", "مراحل", "مرحلة"),
    "طالب": ("طالب واحد", "طالبان", "طلاب", "طالبًا"),
    "مرة": ("مرة واحدة", "مرتين", "مرات", "مرة"),
    "أسبوع": ("أسبوع واحد", "أسبوعان", "أسابيع", "أسبوعًا"),
    "مهارة": ("مهارة واحدة", "مهارتان", "مهارات", "مهارة"),
    "ساعة": ("ساعة واحدة", "ساعتان", "ساعات", "ساعة"),
    "خطوة": ("خطوة واحدة", "خطوتان", "خطوات", "خطوة"),
    "معلومة": ("معلومة واحدة", "معلومتان", "معلومات", "معلومة"),
    "ميزة": ("ميزة واحدة", "ميزتان", "ميزات", "ميزة"),
    "رسالة": ("رسالة واحدة", "رسالتان", "رسائل", "رسالة"),
}


def count(n, word: str) -> str:
    """'3 مهام', 'مهمتان', '12 مهمة' — Arabic number agreement for the UI."""
    try:
        n = int(n)
    except (TypeError, ValueError):
        return f"{n} {word}"
    one, two, few, many = _COUNT.get(word, (word, word, word, word))
    if n == 1:
        return one
    if n == 2:
        return two
    if 3 <= n % 100 <= 10:
        return f"{n} {few}"
    return f"{n} {many}"


def initials(name: str) -> str:
    parts = [p for p in (name or "").split() if p]
    return "".join(p[0] for p in parts[:2]) or "؟"


def current_step(steps: list[dict]) -> dict | None:
    for s in steps:
        if s["status"] in ("running", "waiting"):
            return s
    return next((s for s in steps if s["status"] == "pending"), None)


def plan_changes(versions: list[dict]) -> dict[int, dict]:
    """For every plan version after the first: why it changed and what was added or dropped, in words."""
    out = {}
    for prev, cur in zip(versions, versions[1:]):
        finished = set(cur.get("done_before", []))
        added = [a for a in cur["steps"] if a not in prev["steps"]]
        removed = [a for a in prev["steps"] if a not in cur["steps"] and a not in finished]
        out[cur["version"]] = {
            "why": cur.get("rationale") or cur.get("trigger", ""),
            "trigger": cur.get("trigger", ""),
            "by_human": cur.get("trigger", "").startswith("تعديل بشري"),
            "added": [STEP_AR.get(a, a) for a in added],
            "removed": [STEP_AR.get(a, a) for a in removed],
        }
    return out


def story(entries: list[dict]) -> list[dict]:
    """Turn the audit log into short sentences a company owner can read. Internal events are skipped."""
    out = []
    for e in entries:
        ev, d, actor = e["event"], e.get("detail") or {}, e["actor"]
        who = actor[6:] if actor.startswith("human:") else ""
        text = None
        if ev == "brief_submitted":
            text = "استلمنا وصف مشروعك."
        elif ev == "plan_created":
            text = f"بنى الوكيل خطة من {count(len(d.get('steps', [])), 'خطوة')} تناسب وصفك."
        elif ev == "replanned":
            text = "اكتشف الوكيل معلومة جديدة فعدّل خطته."
        elif ev == "clarification_requested":
            text = "سأل الوكيل سؤالًا لتوضيح نقطة ناقصة."
        elif ev == "clarification_answered":
            text = f"أجاب {who} على السؤال، وتابع الوكيل." if who != "company" else "وصلت إجابتك، وتابع الوكيل."
        elif ev == "requirements_confirmed":
            text = f"أكّد {who} أن الوكيل فهم المشروع صح" + ("، مع تعديلات." if d.get("changes") or d.get("note") else ".")
        elif ev == "paused_for_approval":
            text = "توقف الوكيل وعرض الفريق والخطة للمراجعة. لم يُنفَّذ شيء خارجي قبل الموافقة."
        elif ev == "approval_granted":
            text = f"وافق {who}" + (f" ({d['role_ar']})" if d.get("role_ar") else "") + " على الفريق والخطة."
        elif ev == "approval_rejected":
            text = f"رفض {who}" + (f" ({d['role_ar']})" if d.get("role_ar") else "") + " المقترح، فأوقف الوكيل كل شيء."
        elif ev == "team_conflict":
            text = "انضم أحد الطلاب المقترحين لمشروع آخر أثناء انتظار موافقتك، فأعاد الوكيل الاختيار بدونه وعرضه عليك من جديد."
        elif ev == "approval_edit_requested":
            text = f"طلب {who} تعديل الفريق، فأعاد الوكيل الاختيار."
        elif ev == "github_repo_created":
            text = "أُنشئت مساحة عمل المشروع على GitHub."
        elif ev == "step_done:create_milestones_issues":
            text = "أُضيفت المراحل والمهام إلى مساحة العمل."
        elif ev == "step_done:verify_delivery":
            text = "راجع الوكيل مساحة العمل بنفسه وتأكد أن كل شيء موجود."
        elif ev == "invitations_sent":
            text = f"أُرسلت دعوات الانضمام إلى {count(d.get('sent', ''), 'طالب')}."
        elif ev == "step_done:generate_report":
            text = "جُهّز تقرير الانطلاق."
        elif ev == "step_done:notify_company":
            text = "أُرسل ملخص المشروع مع التقرير إلى بريد الشركة."
        elif ev == "weekly_check_done":
            risky = len(d.get("at_risk", [])) + len(d.get("late", []))
            text = (f"متابعة الأسبوع {d.get('week')}: أُنجز {d.get('overall_pct')}٪"
                    + (f"، و{count(risky, 'مرحلة')} في خطر فأُرسلت تذكيرات وتنبيه للمشرف." if risky else "، ولا مراحل في خطر."))
        elif ev == "delivery_accepted":
            text = f"قبل {who} التسليم."
        elif ev == "work_evidence_added":
            text = f"أُضيف المشروع كدليل عمل في ملفات {count(len(d.get('students', [])), 'طالب')}."
        elif ev == "run_completed":
            text = "انطلق المشروع."
        elif ev in ("step_failed", "planning_failed", "unexpected_error"):
            text = "واجه الوكيل مشكلة وتوقف بأمان دون أن يكرر أي إجراء."
        elif ev == "input_rejected":
            text = "لم يبدأ الوكيل لأن النص لا يبدو وصف مشروع يمكن تنفيذه."
        elif ev == "retry_requested":
            text = "طُلبت إعادة المحاولة من الخطوة التي توقفت."
        if text:
            out.append({"ts": e["ts"], "text": text, "human": bool(who), "event": ev})
    return out
