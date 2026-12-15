"""The execution loop: run the planner's steps one by one, observe each result,
re-plan when an observation changes the situation, and stop for humans.

Run states: planning → running → (waiting_clarification | waiting_confirmation | waiting_approval) → running → done
            or failed / rejected / invalid_input.
"""
from __future__ import annotations

import threading
import traceback
import uuid

from . import audit, planner
from .actions import ACTION_FUNCS, MAX_CLARIFICATION_ROUNDS, ActionError, Ctx
from .person import PERSON_ACTIONS
from .tools import store
from .tools.github import GitHubError
from .tools.llm import LLMError
from .tools.mailer import MailError

MAX_REPLANS = 4

_running: set[str] = set()
_running_lock = threading.Lock()

ACTION_FUNCS.update(PERSON_ACTIONS)  # the individual path's actions, one table for the loop
assert set(ACTION_FUNCS) == set(planner.ACTIONS) | set(planner.ACTIONS_C), "every planner action needs an implementation"


def _kind(state: dict) -> str:
    return state.get("kind", "project")


# ---------------------------------------------------------------- public API

def new_run(brief: str, kind: str = "project", extra: dict | None = None) -> str:
    run_id = uuid.uuid4().hex[:8]
    store.create_run(run_id, brief)
    if kind != "project" or extra:
        store.update_run(run_id, state={"kind": kind, **(extra or {})})
    if kind == "person":
        audit.log(run_id, "human:person", "profile_submitted",
                  {"chars": len(brief), "github": (extra or {}).get("github_user"),
                   "consent_public_github": (extra or {}).get("consent", False)})
    else:
        audit.log(run_id, "human:company", "brief_submitted", {"chars": len(brief)})
    _spawn(run_id, _plan_then_run)
    return run_id


def resume(run_id: str) -> None:
    _spawn(run_id, _loop)


def answer_clarification(run_id: str, answer: str, by: str) -> None:
    run = store.get_run(run_id)
    state = run["state"]
    step = _waiting_step(run_id)
    if not step or step["action"] not in ("ask_clarification", "ask_person"):
        raise ActionError("لا يوجد سؤال توضيحي بانتظار الإجابة.")
    state["clarifications"][-1].update({"answer": answer, "by": by, "ts": store.now_iso()})
    store.update_step(run_id, step["idx"], status="done", ended_at=store.now_iso(),
                      output={**(step["output"] or {}), "answer": answer,
                              "headline": "وصلت الإجابة على السؤال التوضيحي"})
    store.update_run(run_id, state=state, status="running", status_detail="")
    audit.log(run_id, f"human:{by}", "clarification_answered", {"answer": answer})
    state["_pending_observation"] = ("وصلت الإجابة على السؤال التوضيحي: «" + answer +
                                     "». يجب إعادة التحليل بالمعلومات الجديدة قبل المتابعة.")
    store.update_run(run_id, state=state)
    resume(run_id)


def confirm_requirements(run_id: str, by: str, team_size: int | None, duration_weeks: int | None,
                         hours_per_week: int | None, note: str) -> None:
    """Human checkpoint 1: the company confirms or corrects the requirements card."""
    run = store.get_run(run_id)
    state = run["state"]
    step = _waiting_step(run_id)
    if not step or step["action"] != "confirm_requirements":
        raise ActionError("لا يوجد تأكيد متطلبات بانتظارك.")
    req = state["requirements"]
    changes = {}
    for key, val, lo, hi in (("team_size", team_size, 2, 6), ("duration_weeks", duration_weeks, 2, 24),
                             ("hours_per_week", hours_per_week, 4, 30)):
        if val is not None:
            val = max(lo, min(hi, int(val)))
            if val != req.get(key):
                changes[key] = {"from": req.get(key), "to": val}
                req[key] = val
    if note:
        req["constraints"] = list(req.get("constraints") or []) + [f"ملاحظة الشركة عند التأكيد: {note}"]
    ts = store.now_iso()
    state["requirements_confirmation"] = {"by": by, "ts": ts, "changes": changes, "note": note}
    head = f"أكّد {by} المتطلبات" + (" مع تعديل " + "، ".join(planner.REQ_FIELDS_AR[k] for k in changes) if changes else "")
    store.update_step(run_id, step["idx"], status="done", ended_at=ts,
                      output={"by": by, "changes": changes, "note": note, "headline": head})
    audit.log(run_id, f"human:{by}", "requirements_confirmed", {"changes": changes, "note": note})
    store.update_run(run_id, state=state, status="running", status_detail="")
    resume(run_id)


APPROVER_ROLES = {"company": "صاحب الشركة", "supervisor": "مشرف أكاديمي", "qoyn": "مدير المشاريع في QOYN"}


_decide_lock = threading.Lock()  # two approvals at the same moment must not book the same student twice


def decide(run_id: str, decision: str, by: str, note: str, exclude: list[str], team_size: int | None,
           role: str = "company") -> None:
    """Checkpoint 2: a named human, in a stated role, approves, edits or rejects the team and plan."""
    with _decide_lock:
        _decide(run_id, decision, by, note, exclude, team_size, role)


def _decide(run_id: str, decision: str, by: str, note: str, exclude: list[str], team_size: int | None,
            role: str) -> None:
    run = store.get_run(run_id)
    state = run["state"]
    step = _waiting_step(run_id)
    if not step or step["action"] != "human_approval":
        raise ActionError("لا توجد موافقة بانتظار القرار.")
    ts = store.now_iso()
    role = role if role in APPROVER_ROLES else "company"
    detail = {"decision": decision, "role": role, "role_ar": APPROVER_ROLES[role], "note": note,
              "team": [m["id"] for m in state["team"]["team"]]}
    taken = store.assigned_elsewhere([m["id"] for m in state["team"]["team"]], run_id)
    if decision == "approve" and taken:
        # Another project was approved with some of these students while this one waited: never double-book.
        # Rebuild without them and ask again, exactly like an edit, and say why.
        names = "، ".join(m["name"] for m in state["team"]["team"] if m["id"] in taken)
        audit.log(run_id, "system", "team_conflict", {"taken": taken})
        note = (note + " · " if note else "") + f"انضم {names} لمشروع آخر أثناء الانتظار، فأعاد الوكيل الاختيار."
        decision, exclude, team_size = "edit", taken, None
    if decision == "approve":
        state["approval"] = {"decision": "approve", "by": by, "role": role, "ts": ts, "note": note}
        store.update_step(run_id, step["idx"], status="done", ended_at=ts,
                          output={"decision": "approve", "by": by, "note": note,
                                  "headline": f"وافق {by} ({APPROVER_ROLES[role]}) على الفريق والخطة"})
        store.record_assignments(run_id, [m["id"] for m in state["team"]["team"]])
        audit.log(run_id, f"human:{by}", "approval_granted", detail)
        store.update_run(run_id, state=state, status="running", status_detail="")
        resume(run_id)
    elif decision == "reject":
        state["approval"] = {"decision": "reject", "by": by, "role": role, "ts": ts, "note": note}
        store.update_step(run_id, step["idx"], status="rejected", ended_at=ts,
                          output={"decision": "reject", "by": by, "note": note,
                                  "headline": f"رفض {by} ({APPROVER_ROLES[role]}) المقترح، ولم يُنفَّذ أي إجراء خارجي"})
        for s in store.get_steps(run_id):
            if s["status"] == "pending":
                store.update_step(run_id, s["idx"], status="skipped")
        audit.log(run_id, f"human:{by}", "approval_rejected", detail)
        store.update_run(run_id, state=state, status="rejected", status_detail="رُفض المقترح؛ أُوقف المسار.")
    elif decision == "edit":
        state["exclude"] = sorted(set(state.get("exclude", [])) | set(exclude))
        if team_size:
            state["requirements"]["team_size"] = max(2, min(6, int(team_size)))
        store.update_step(run_id, step["idx"], status="edited", ended_at=ts,
                          output={"decision": "edit", "by": by, "note": note, "excluded": exclude,
                                  "team_size": state["requirements"]["team_size"],
                                  "headline": f"طلب {by} ({APPROVER_ROLES[role]}) تعديل الفريق"})
        audit.log(run_id, f"human:{by}", "approval_edit_requested",
                  {**detail, "excluded": exclude, "team_size": state["requirements"]["team_size"]})
        rest = [s for s in store.get_steps(run_id) if s["status"] == "pending"]
        redo = [{"action": "build_team", "reason": "إعادة بناء الفريق حسب تعديل المشرف."},
                {"action": "plan_tasks", "reason": "إعادة توزيع المهام على الفريق المعدَّل."},
                {"action": "human_approval", "reason": "عرض الفريق المعدَّل للموافقة من جديد."}]
        version = len(run["plan_versions"]) + 1
        store.replace_pending_steps(run_id, redo + [{"action": s["action"], "reason": s["reason"]} for s in rest],
                                    version)
        _add_plan_version(run_id, version, "تعديل بشري على الفريق", "أعاد الوكيل بناء الفريق وفق تعديل المشرف.",
                          [s["action"] for s in redo + rest], [])
        store.update_run(run_id, state=state, status="running", status_detail="")
        resume(run_id)
    else:
        raise ActionError("قرار غير معروف.")


def decide_placement(run_id: str, decision: str, by: str, note: str) -> None:
    """Checkpoint for the individual path: the matched project's owner approves or declines the new member."""
    run = store.get_run(run_id)
    state = run["state"]
    step = _waiting_step(run_id)
    if not step or step["action"] != "approve_placement":
        raise ActionError("لا يوجد ضمّ بانتظار القرار.")
    ts = store.now_iso()
    m = (state.get("matches") or [{}])[0]
    ok = decision == "approve"
    state["approval"] = {"decision": "approve" if ok else "reject", "by": by, "ts": ts, "note": note,
                         "project_run": m.get("run_id")}
    head = (f"وافق {by} على ضمّه لمشروع «{m.get('title', '')}»" if ok
            else f"اعتذر {by} عن ضمّه لمشروع «{m.get('title', '')}»")
    store.update_step(run_id, step["idx"], status="done" if ok else "rejected", ended_at=ts,
                      output={"decision": decision, "by": by, "note": note, "headline": head})
    audit.log(run_id, f"human:{by}", "placement_approved" if ok else "placement_declined",
              {"project_run": m.get("run_id"), "note": note})
    if ok:
        store.record_assignments(m["run_id"], [state["person_id"]])
    else:
        state["_pending_observation"] = (f"صاحب المشروع «{m.get('title', '')}» اعتذر عن الضم"
                                         + (f" ({note})" if note else "") +
                                         ". لا تُرسل أي شيء لمستودع ذلك المشروع؛ بقي الشخص في المجمّع، فحدّد له "
                                         "الفجوة وطريق سدّها وأبلغه.")
        state["_no_reanalyse"] = True
    store.update_run(run_id, state=state, status="running", status_detail="")
    resume(run_id)


def retry(run_id: str) -> None:
    if not store.get_steps(run_id):  # planning itself failed: plan again from the brief
        audit.log(run_id, "human:operator", "retry_requested", {"step": "plan"})
        store.update_run(run_id, status="planning", status_detail="")
        _spawn(run_id, _plan_then_run)
        return
    for s in store.get_steps(run_id):
        if s["status"] == "failed":
            store.update_step(run_id, s["idx"], status="pending", error=None)
            audit.log(run_id, "human:operator", "retry_requested", {"step": s["action"]})
            break
    store.update_run(run_id, status="running", status_detail="")
    resume(run_id)


# ---------------------------------------------------------------- loop

def _spawn(run_id: str, target) -> None:
    with _running_lock:
        if run_id in _running:
            return
        _running.add(run_id)

    def wrapper():
        try:
            target(run_id)
        except Exception as e:  # last-resort guard: never leave a run hanging silently
            traceback.print_exc()
            store.update_run(run_id, status="failed", status_detail=f"خطأ غير متوقع: {e.__class__.__name__}")
            audit.log(run_id, "system", "unexpected_error", {"error": str(e)[:300]})
        finally:
            with _running_lock:
                _running.discard(run_id)

    threading.Thread(target=wrapper, daemon=True, name=f"run-{run_id}").start()


def _plan_then_run(run_id: str) -> None:
    run = store.get_run(run_id)
    kind = _kind(run["state"])
    try:
        gh = run["state"].get("github_user") if run["state"].get("consent") else None
        plan = planner.make_plan(run_id, run["brief"], kind, gh)
    except LLMError as e:
        store.update_run(run_id, status="failed", status_detail=str(e))
        audit.log(run_id, "agent", "planning_failed", {"error": str(e)})
        return
    if not plan.get("is_project_brief", True) or plan.get("language") == "other":
        not_it = "النص لا يبدو تعريفًا بشخص يبحث عن عمل." if kind == "person" else ("هذا الطلب لا يبدو مشروعًا تقنيًا. QOYN تبني فرق طلاب تنفّذ "
                                                                    "مشاريع تقنية: موقع، تطبيق، نظام، أو لوحة بيانات. أما التوظيف أو "
                                                                    "الخدمات اليومية فخارج نطاقها. إذا عندك فكرة نظام، اكتب شو بدك يعمل.")
        msg = (not_it if not plan.get("is_project_brief", True)
               else "لغة الوصف غير مدعومة حاليًا. يرجى كتابة الوصف بالعربية (فصحى أو عامية) أو بالإنجليزية.")
        store.update_run(run_id, status="invalid_input", status_detail=msg,
                         state={**run["state"], "plan_meta": {k: plan.get(k) for k in ("language", "is_project_brief", "rationale")}})
        audit.log(run_id, "agent", "input_rejected", {"reason": msg, "language": plan.get("language")})
        return
    steps, notes = planner.apply_guardrails(plan["steps"], set(), kind)
    if kind == "person" and run["state"].get("github_user") and run["state"].get("consent") \
            and "verify_github" not in {st["action"] for st in steps}:
        # Evidence the person offered must be checked before they enter the pool (claims alone weigh less).
        steps = planner.apply_guardrails(
            steps + [{"action": "verify_github", "reason": "أعطى حسابه على GitHub ووافق؛ نتحقق قبل إضافته للمجمّع.",
                      "guardrail": True}], set(), kind)[0]
        notes.append("أُضيف التحقق من GitHub لأن الشخص أعطى حسابه ووافق على قراءته.")
    if kind == "person" and any(st["action"] in ("approve_placement", "notify_project") for st in steps):
        steps = [st for st in steps if st["action"] not in ("approve_placement", "notify_project")]
        notes.append("أُجّل اقتراح الضم حتى يجد البحث مشروعًا مطابقًا فعلًا.")
    store.replace_pending_steps(run_id, steps, 1)
    state = {**run["state"], "plan_meta": {k: plan.get(k) for k in ("language", "completeness", "missing_info", "rationale")},
             "clarifications": [], "replans": 0, "exclude": []}
    store.update_run(run_id, state=state, status="running")
    _add_plan_version(run_id, 1, "الخطة الأولى", plan.get("rationale", ""), [s["action"] for s in steps], notes,
                      proposed=[s["action"] for s in plan["steps"]])
    audit.log(run_id, "agent", "plan_created", {"steps": [s["action"] for s in steps], "guardrails": notes})
    _loop(run_id)


def _loop(run_id: str) -> None:
    while True:
        run = store.get_run(run_id)
        ctx = Ctx(run_id, run["brief"], run["state"])
        obs = ctx.state.pop("_pending_observation", None)
        if obs:
            ctx.save()
            first = None if ctx.state.pop("_no_reanalyse", False) else (
                "analyze_profile" if _kind(ctx.state) == "person" else "analyze_requirements")
            if not _replan(ctx, obs, force_first=first):
                return
            continue
        steps = store.get_steps(run_id)
        nxt = next((s for s in steps if s["status"] == "pending"), None)
        if nxt is None:
            store.update_run(run_id, status="done", status_detail="")
            audit.log(run_id, "agent", "run_completed", None)
            return
        if nxt["action"] in planner.profile(_kind(ctx.state)).external \
                and ctx.state.get("approval", {}).get("decision") != "approve":
            # Hard gate: no external action without a recorded human approval.
            store.update_step(run_id, nxt["idx"], status="blocked", error="لا توجد موافقة بشرية مسجّلة")
            audit.log(run_id, "system", "external_action_blocked", {"action": nxt["action"]})
            store.update_run(run_id, status="failed", status_detail="أُوقف إجراء خارجي لعدم وجود موافقة بشرية.")
            return

        store.update_step(run_id, nxt["idx"], status="running", started_at=store.now_iso())
        try:
            res = ACTION_FUNCS[nxt["action"]](ctx)
        except (LLMError, GitHubError, MailError, ActionError) as e:
            store.update_step(run_id, nxt["idx"], status="failed", ended_at=store.now_iso(), error=str(e))
            store.update_run(run_id, state=ctx.state, status="failed", status_detail=str(e))
            audit.log(run_id, "agent", "step_failed", {"action": nxt["action"], "error": str(e)})
            return
        out = {**res.output, "headline": res.headline}
        if res.pause:
            store.update_step(run_id, nxt["idx"], status="waiting", output=out)
            status = {"clarification": "waiting_clarification", "confirmation": "waiting_confirmation"}.get(
                res.pause, "waiting_approval")
            store.update_run(run_id, state=ctx.state, status=status, status_detail="")
            audit.log(run_id, "agent", f"paused_for_{res.pause}", None)
            return
        # A step the agent found unnecessary once it got there is shown as skipped, not as done.
        store.update_step(run_id, nxt["idx"], status="skipped" if res.output.get("skipped") else "done",
                          ended_at=store.now_iso(), output=out)
        ctx.save()
        audit.log(run_id, "agent", f"step_done:{nxt['action']}", {"headline": res.headline})
        if res.observation:
            if not _replan(ctx, res.observation):
                return


def _replan(ctx: Ctx, observation: str, force_first: str | None = None) -> bool:
    if ctx.state.get("replans", 0) >= MAX_REPLANS:
        audit.log(ctx.run_id, "agent", "replan_skipped", {"reason": "max replans reached", "observation": observation})
        if not force_first:
            return True
    steps = store.get_steps(ctx.run_id)
    done = [s for s in steps if s["status"] not in ("pending",)]
    remaining = [s for s in steps if s["status"] == "pending"]
    try:
        new = planner.replan(ctx.run_id, ctx.effective_brief, done, remaining, observation, _kind(ctx.state))
    except LLMError as e:
        store.update_run(ctx.run_id, state=ctx.state, status="failed", status_detail=str(e))
        audit.log(ctx.run_id, "agent", "replan_failed", {"error": str(e)})
        return False
    done_actions = {s["action"] for s in done if s["status"] == "done"}
    rounds = len([c for c in ctx.state.get("clarifications", []) if c.get("answer")])
    asks = ("ask_clarification", "ask_person")
    if rounds >= MAX_CLARIFICATION_ROUNDS and any(s["action"] in asks for s in new["steps"]):
        new["steps"] = [s for s in new["steps"] if s["action"] not in asks]
        extra = ["حُذف سؤال توضيحي إضافي: وصلت إجابة مسبقًا؛ يكمل الوكيل بافتراضات معلنة."]
    else:
        extra = []
    new_steps, notes = planner.apply_guardrails(new["steps"], done_actions, _kind(ctx.state))
    notes = extra + notes
    if _kind(ctx.state) == "person":
        # A placement needs a matched project and must not be proposed again after the owner declined it.
        declined = (ctx.state.get("approval") or {}).get("decision") == "reject"
        if declined or not ctx.state.get("matches"):
            drop = [s for s in new_steps if s["action"] in ("approve_placement", "notify_project")]
            if drop:
                new_steps = [s for s in new_steps if s not in drop]
                notes.append("حُذف اقتراح الضم: " + ("صاحب المشروع اعتذر." if declined else "لا يوجد مشروع مطابق بعد."))
    if force_first and (not new_steps or new_steps[0]["action"] != force_first):
        new_steps = [{"action": force_first, "reason": "إعادة التحليل بعد المعلومة الجديدة.", "guardrail": True}] + \
                    [s for s in new_steps if s["action"] != force_first]
        notes.append(f"أُضيفت «{planner.LABELS_AR[force_first]}» في البداية لأن المعطيات تغيّرت.")
    ctx.state["replans"] = ctx.state.get("replans", 0) + 1
    ctx.save()
    version = len(store.get_run(ctx.run_id)["plan_versions"]) + 1
    store.replace_pending_steps(ctx.run_id, new_steps, version)
    _add_plan_version(ctx.run_id, version, observation, new.get("rationale", ""),
                      [s["action"] for s in new_steps], notes, proposed=[s["action"] for s in new["steps"]])
    audit.log(ctx.run_id, "agent", "replanned",
              {"observation": observation[:300], "steps": [s["action"] for s in new_steps], "guardrails": notes})
    return True


def _add_plan_version(run_id, version, trigger, rationale, actions, notes, proposed=None) -> None:
    run = store.get_run(run_id)
    versions = run["plan_versions"]
    done = [s["action"] for s in store.get_steps(run_id) if s["status"] == "done"]
    versions.append({"version": version, "ts": store.now_iso(), "trigger": trigger, "rationale": rationale,
                     "steps": actions, "done_before": done, "proposed_by_llm": proposed or actions,
                     "guardrails": notes})
    store.update_run(run_id, plan_versions=versions)


def _waiting_step(run_id: str) -> dict | None:
    return next((s for s in store.get_steps(run_id) if s["status"] == "waiting"), None)
