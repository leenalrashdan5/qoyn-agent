"""After kickoff: the weekly delivery tracker (Phase One "delivery tracker") and the delivery acceptance
checkpoint (human checkpoint 3 of 3) that adds work evidence to the students' profiles.

Weekly check, in order:
1. GitHub: read the real state of every issue in the project repository.
2. Rule (explicit, explainable): a milestone is AT RISK when at most one week is left and fewer than half of
   its tasks are closed; LATE when its week has passed and it is not finished.
3. Actions: a reminder to each student who has open tasks in an at-risk or late milestone (e-mail + a comment
   on the GitHub issue), an alert to the supervisor when anything is at risk, and a weekly PDF report e-mailed
   to the company. Gemini only writes the short summary; the rule decides.
"""
from __future__ import annotations

from datetime import datetime, timezone

from . import audit, emails
from .actions import ActionError
from .config import ROOT
from .tools import github, mailer, report, store
from .tools.github import GitHubError
from .tools.llm import LLMError, generate_json
from .tools.mailer import MailError

RISK_WEEKS_LEFT = 1      # "one week left ..."
RISK_DONE_RATIO = 0.5    # "... and fewer than half of its tasks closed"
STATUS_AR = {"done": "مكتملة", "on_track": "على المسار", "watch": "تحتاج متابعة", "at_risk": "في خطر", "late": "متأخرة",
             "upcoming": "لم تبدأ"}


# ---------------------------------------------------------------- the rule (pure, also used by the evaluation)

def milestone_status(total: int, closed: int, due_week: int, week: int, ratio: float = RISK_DONE_RATIO,
                     start_week: int | None = None) -> str:
    """Two signals, two responses.
    at_risk: the proposal's rule (one week left and fewer than half closed) -> reminders + supervisor alert.
    watch:   the pace so far (closed per week since the milestone started) does not reach the total by the due
             week -> a gentle reminder to the students only, so the supervisor is not alerted on weak signals."""
    if total and closed >= total:
        return "done"
    left = due_week - week
    if left < 0:
        return "late"
    if left <= RISK_WEEKS_LEFT and closed / max(total, 1) < ratio:
        return "at_risk"
    if start_week is not None and left <= RISK_WEEKS_LEFT:
        pace = closed / max(week - start_week, 1)
        if closed + pace * left < total:
            return "watch"
    return "on_track"


def assess(plan_milestones: list[dict], issues: list[dict], states: dict[int, dict], week: int) -> dict:
    """plan_milestones: the approved plan; issues: the created issues (number, key, assignee_id, milestone)."""
    rows, open_risky, start = [], {}, 0
    for ms in sorted(plan_milestones, key=lambda m: m["due_week"]):
        mine = [i for i in issues if i.get("milestone") == ms["title"]]
        closed = [i for i in mine if states.get(i["number"], {}).get("state") == "closed"]
        status = milestone_status(len(mine), len(closed), ms["due_week"], week, start_week=start)
        start = ms["due_week"]
        rows.append({"title": ms["title"], "due_week": ms["due_week"], "total": len(mine), "closed": len(closed),
                     "pct": round(100 * len(closed) / max(len(mine), 1)), "status": status,
                     "status_ar": STATUS_AR[status]})
        if status in ("watch", "at_risk", "late"):
            for i in mine:
                if states.get(i["number"], {}).get("state") != "closed":
                    open_risky.setdefault(i["assignee_id"], []).append(
                        {"number": i["number"], "title": i.get("title", ""), "milestone": ms["title"],
                         "due_week": ms["due_week"], "html_url": i.get("html_url", "")})
    total = sum(r["total"] for r in rows)
    closed = sum(r["closed"] for r in rows)
    return {"week": week, "milestones": rows, "overall_pct": round(100 * closed / max(total, 1)),
            "closed": closed, "total": total, "at_risk": [r["title"] for r in rows if r["status"] == "at_risk"],
            "late": [r["title"] for r in rows if r["status"] == "late"],
            "watch": [r["title"] for r in rows if r["status"] == "watch"], "reminders_for": open_risky}


def current_week(state: dict) -> int:
    start = (state.get("approval") or {}).get("ts")
    dur = (state.get("requirements") or {}).get("duration_weeks", 1)
    if not start:
        return 1
    days = (datetime.now(timezone.utc) - datetime.fromisoformat(start)).days
    return max(1, min(dur, days // 7 + 1))


# ---------------------------------------------------------------- weekly run

def _check_summary(d):
    if not isinstance(d, dict) or not d.get("summary"):
        raise ValueError("'summary' is required")
    return d


def _summary(run_id: str, req: dict, a: dict) -> dict:
    facts = {"project": req.get("project_title"), "week": a["week"], "of_weeks": req.get("duration_weeks"),
             "overall_done_pct": a["overall_pct"],
             "milestones": [{k: r[k] for k in ("title", "due_week", "total", "closed", "status")} for r in a["milestones"]]}
    prompt = (f"Weekly delivery facts (computed from GitHub, do not change numbers): {facts}\n"
              'Return JSON: {"summary": "Arabic, 2 short sentences for the company owner, plain words", '
              '"recommendation": "Arabic, 1 concrete action for the supervisor this week"}')
    try:
        d = generate_json(prompt, system="You are Rlly's delivery tracker. Reply with JSON only.",
                          run_id=run_id, operation="weekly_summary", validate=_check_summary)
        return {"summary": str(d["summary"])[:600], "recommendation": str(d.get("recommendation", ""))[:400],
                "by": "gemini"}
    except LLMError:
        # The numbers and the rule do not depend on Gemini; only the wording does.
        risky = a["at_risk"] + a["late"]
        return {"summary": f"أُنجز {a['overall_pct']}٪ من المهام حتى الأسبوع {a['week']}."
                           + (f" مراحل تحتاج انتباهًا: {'، '.join(risky)}." if risky else " لا توجد مراحل في خطر."),
                "recommendation": "", "by": "rule"}


def run_weekly(run_id: str, week: int, by: str) -> dict:
    run = store.get_run(run_id)
    if not run:
        raise ActionError("الطلب غير موجود.")
    state = run["state"]
    if (state.get("approval") or {}).get("decision") != "approve" or not state.get("repo"):
        raise ActionError("المتابعة تبدأ بعد الموافقة وإنشاء مساحة العمل.")
    req, repo = state["requirements"], state["repo"]
    week = max(1, min(int(week), req["duration_weeks"]))
    team = {m["id"]: m for m in state["team"]["team"]}
    try:
        states = github.issue_states(run_id, repo["full_name"])
    except GitHubError as e:
        raise ActionError(str(e)) from e
    a = assess(state["task_plan"]["milestones"], state.get("issues", []), states, week)
    a.update(_summary(run_id, req, a))
    a.update({"ts": store.now_iso(), "by": by, "simulated": week != current_week(state)})

    # Reminders: e-mail + a comment on each open issue of an at-risk or late milestone.
    msgs, comments = [], 0
    for sid, tasks in a["reminders_for"].items():
        m = team.get(sid)
        if not m:
            continue
        msgs.append({"tag": sid, "to_name": m["name"], **emails.reminder(req, m, tasks, week, repo)})
        for t in tasks[:5]:
            try:
                github.comment_issue(run_id, repo["full_name"], t["number"],
                                     f"⏰ تذكير من وكيل Rlly (الأسبوع {week}): هذه المهمة ضمن مرحلة «{t['milestone']}» "
                                     f"المستحقة في الأسبوع {t['due_week']}. المسؤول: {m['name']}.")
                comments += 1
            except GitHubError:
                pass
    if a["at_risk"] or a["late"]:
        msgs.append({"tag": "supervisor", "to_name": "المشرف", **emails.supervisor_alert(req, a, team, repo)})
    path = report.build_weekly(run_id, state, a)
    a["report_path"] = str(path.relative_to(ROOT))
    msgs.append({"tag": "company", "to_name": "الشركة", **emails.weekly_company(req, a, repo),
                 "attachment": str(path)})
    try:
        sent = mailer.send_batch(run_id, msgs)
    except MailError as e:
        sent = [{"tag": m["tag"], "to_name": m["to_name"], "ok": False, "status": str(e)} for m in msgs]
    a["emails"] = [{"tag": s["tag"], "to_name": s["to_name"], "ok": s["ok"]} for s in sent]
    a["comments"] = comments

    # Memory: students with open tasks in a LATE milestone are remembered; the matcher reads this next time.
    late_ids = sorted({sid for sid, tasks in a["reminders_for"].items()
                       if any(t["milestone"] in a["late"] for t in tasks)})
    if late_ids:
        a["remembered_late"] = store.add_history(late_ids, run_id, "late",
                                                 f"مرحلة متأخرة في «{req.get('project_title', '')}»")
    state.setdefault("tracking", []).append(a)
    store.update_run(run_id, state=state)
    audit.log(run_id, f"human:{by}", "weekly_check_requested", {"week": week, "simulated": a["simulated"]})
    audit.log(run_id, "agent", "weekly_check_done",
              {"week": week, "overall_pct": a["overall_pct"], "at_risk": a["at_risk"], "late": a["late"],
               "reminders": len(a["reminders_for"]), "issue_comments": comments,
               "emails_ok": sum(1 for s in sent if s["ok"])})
    return a


# ---------------------------------------------------------------- checkpoint 3: delivery acceptance

def accept_delivery(run_id: str, by: str, note: str) -> dict:
    """Human checkpoint 3: the company accepts the delivery. Only then is work evidence added to profiles."""
    run = store.get_run(run_id)
    if not run:
        raise ActionError("الطلب غير موجود.")
    state = run["state"]
    if (state.get("approval") or {}).get("decision") != "approve" or not state.get("repo"):
        raise ActionError("لا يوجد مشروع منطلق لقبول تسليمه.")
    if state.get("acceptance"):
        raise ActionError("تم قبول هذا التسليم مسبقًا.")
    try:
        states = github.issue_states(run_id, state["repo"]["full_name"])
    except GitHubError as e:
        raise ActionError(str(e)) from e
    issues = state.get("issues", [])
    closed = sum(1 for i in issues if states.get(i["number"], {}).get("state") == "closed")
    state["acceptance"] = {"by": by, "ts": store.now_iso(), "note": note, "closed": closed, "total": len(issues)}
    audit.log(run_id, f"human:{by}", "delivery_accepted", {"closed": closed, "total": len(issues), "note": note})
    evidence = add_work_evidence(run_id, state)
    state["work_evidence"] = evidence
    store.update_run(run_id, state=state)
    return state["acceptance"]


def add_work_evidence(run_id: str, state: dict) -> list[dict]:
    """Boundary: never add evidence before the company has accepted the delivery (enforced here, not only in docs)."""
    if not state.get("acceptance"):
        raise ActionError("لا يُضاف دليل عمل قبل قبول الشركة للتسليم.")
    url = state["repo"]["html_url"]
    added = []
    for m in state["team"]["team"]:
        skills = [c["skill_id"] for c in m["covers"]]
        n = store.add_evidence(m["id"], skills, url)
        added.append({"id": m["id"], "name": m["name"], "skills": [c["label"] for c in m["covers"]], "upgraded": n})
    store.add_history([m["id"] for m in state["team"]["team"]], run_id, "delivered",
                      f"سلّم «{state['requirements'].get('project_title', '')}» وقبلته الشركة")
    store.release_assignments(run_id)
    audit.log(run_id, "agent", "work_evidence_added",
              {"students": [a["id"] for a in added], "evidence_ref": url})
    return added


# ---------------------------------------------------------------- automatic weekly follow-up

def due_runs() -> list[tuple[str, int]]:
    """Running projects whose current week (from the approval date) has not been checked yet.
    Week 1 is skipped: nothing can be at risk on the first day."""
    out = []
    for row in store.list_runs(limit=500):
        if row.get("status") != "done":
            continue
        r = store.get_run(row["id"]) or {}
        st = r.get("state") or {}
        if r.get("status") != "done" or not st.get("repo") or st.get("acceptance") or st.get("kind") == "person":
            continue
        week = current_week(st)
        done = {t.get("week") for t in st.get("tracking", []) if not t.get("simulated")}
        if week >= 2 and week not in done:
            out.append((r["id"], week))
    return out


def scheduler_loop(interval_s: int) -> None:
    """Background loop: every interval, run the weekly check for projects that reached a new week."""
    import time as _t
    while True:
        _t.sleep(interval_s)
        for run_id, week in due_runs():
            try:
                run_weekly(run_id, week, "الجدولة التلقائية")
            except Exception as e:  # one failing project must not stop the others
                audit.log(run_id, "agent", "weekly_check_failed", {"week": week, "error": str(e)[:300]})
