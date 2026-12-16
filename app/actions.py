"""Every action the planner can choose, one function each.

An action receives the run context, calls its tool (Gemini, SQLite, GitHub, SMTP, ReportLab),
stores what it learned in the run state and returns a Result. A Result may carry an
*observation* (a fact that should make the planner re-plan) or a *pause* (wait for a human).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from .ui import count as _n
from . import audit, emails, matching
from .config import ROOT
from .tools import github, ics, mailer, report, store
from .tools.llm import generate_json
from .tools.mailer import MailError

MAX_CLARIFICATION_ROUNDS = 1
ROLES = ["frontend", "backend", "mobile", "data", "ai", "design", "devops", "qa"]


class ActionError(Exception):
    """An action could not complete; the message is shown to the user."""


@dataclass
class Result:
    output: dict
    observation: str | None = None
    pause: str | None = None  # "clarification" | "confirmation" | "approval"
    headline: str = ""


@dataclass
class Ctx:
    """The run being executed: its id, the original brief and the mutable state shared by all actions."""
    run_id: str
    brief: str
    state: dict = field(default_factory=dict)

    def save(self) -> None:
        store.update_run(self.run_id, state=self.state)

    @property
    def effective_brief(self) -> str:
        """The brief plus every clarification the company has answered."""
        text = self.brief
        for c in self.state.get("clarifications", []):
            if c.get("answer"):
                text += "\n\nسؤال توضيحي: " + " / ".join(c["questions"]) + "\nالإجابة: " + c["answer"]
        return text


def pending_actions(run_id: str) -> set[str]:
    """Actions still waiting in the current plan (used to decide whether an observation needs a re-plan)."""
    return {s["action"] for s in store.get_steps(run_id) if s["status"] == "pending"}


def _clamp(v, lo, hi, default):
    try:
        return max(lo, min(hi, int(v)))
    except (TypeError, ValueError):
        return default


def estimate_size(req: dict) -> tuple[int, int]:
    """Team size and weeks from the scope alone (deterministic): one student per role, one more for a large
    scope; about one week per must-have feature and half a week per other feature, plus set-up and testing."""
    feats = [f for f in (req.get("features") or []) if isinstance(f, dict)]
    must = sum(1 for f in feats if f.get("priority") == "must")
    other = len(feats) - must
    roles = {r for r in (req.get("roles_needed") or []) if r in ROLES}
    build = len(roles - {"design", "qa"})  # one developer per building role; design and testing share one seat
    team = max(2, min(6, build + (1 if roles & {"design", "qa"} else 0) + (1 if len(feats) >= 8 else 0)))
    weeks = max(4, min(16, round(2 + must + other / 2)))
    return team, weeks


def act_analyze_requirements(ctx: Ctx) -> Result:
    """Gemini: extract features, constraints, team size and duration; flag missing information."""
    prompt = f"""Analyse this company brief for a student-built software project.
Brief (plus any clarifications):
<<<
{ctx.effective_brief}
>>>
Return JSON:
{{
 "project_title": "short Arabic title",
 "repo_slug": "short english kebab-case name for a code repository, max 35 chars",
 "summary": "Arabic, 2-3 sentences",
 "business_type": "Arabic",
 "features": [{{"name": "Arabic", "priority": "must|should|could"}}],
 "deliverables": ["Arabic"],
 "constraints": ["Arabic"],
 "roles_needed": ["frontend|backend|mobile|data|ai|design|devops|qa"],
 "team_size": integer or null, "duration_weeks": integer or null, "hours_per_week": integer or null,
   (these three ONLY when the brief or an answer states them explicitly; otherwise null: the system estimates them)
 "is_complete": true|false,
 "missing_info": [{{"item": "Arabic", "why": "Arabic: how it changes skills/scope/team"}}],
 "assumptions": ["Arabic"]
}}
is_complete=false only when a missing decision would change WHICH SKILLS are required or the core scope
(e.g. web vs mobile app is unknown, payment method for a shop is unknown, which data a dashboard uses is unknown).
A brief is INCOMPLETE when it is only one or two short sentences that name a product type without listing
its concrete features (e.g. "a simple site for my shop where customers order", "an app for our gym", "an online
store", "a system to organise work"), or when an ordering/shop site does not say how customers pay or receive
their orders. A brief that states what to build AND lists its main features is complete. Weekly hours, budget, hosting, design style,
exact user numbers, timeline details or nice-to-have integrations are NEVER reasons to ask, and neither is an unrealistic team size or
duration (the system adjusts those itself; never ask about the team's members, majors or skills): put them in
"assumptions" or leave them null. Do not invent facts the brief does not state.
If the company has ALREADY answered a clarification, set is_complete=true unless something essential is still
completely unknown; fill remaining small gaps as "assumptions" instead of asking again."""

    def validate(d):
        if not isinstance(d, dict) or not d.get("project_title") or not isinstance(d.get("features"), list):
            raise ValueError("project_title and features are required")
        return d
    req = generate_json(prompt, system="You are Rlly's requirements analyst. Reply with JSON only.",
                        run_id=ctx.run_id, operation="analyze_requirements", validate=validate)
    asked = {k: req.get(k) for k in ("team_size", "duration_weeks")}
    req["roles_needed"] = [r for r in req.get("roles_needed", []) if r in ROLES]
    # Not stated by the company: estimated in code from the scope, so the same project always gets the same
    # proposal whatever language it was written in (the company can change it at checkpoint 1).
    est_team, est_weeks = estimate_size(req)
    defaults = [k for k in ("team_size", "duration_weeks", "hours_per_week") if not isinstance(req.get(k), (int, float))]
    req["team_size"] = _clamp(req.get("team_size"), 2, 6, est_team)
    req["duration_weeks"] = _clamp(req.get("duration_weeks"), 2, 16, est_weeks)
    req["hours_per_week"] = _clamp(req.get("hours_per_week"), 4, 20, 8)
    if {"team_size", "duration_weeks"} & set(defaults):
        req["assumptions"] = [f"قدّرنا الفريق ({req['team_size']}) والمدة ({_n(req['duration_weeks'], 'أسبوع')}) من حجم المشروع: "
                              f"{_n(len(req.get('features') or []), 'ميزة')} و{max(1, len(req['roles_needed']))} تخصصات."] \
            + list(req.get("assumptions") or [])
    # Unrealistic numbers are adjusted, not asked about; the company sees why and can change them at checkpoint 1.
    adjusted = []
    if isinstance(asked["team_size"], (int, float)) and asked["team_size"] != req["team_size"]:
        adjusted.append(f"طُلب فريق من {int(asked['team_size'])}؛ فرق الطلاب في المنصة من 2 إلى 6، فاقترحنا {req['team_size']}.")
    aw = asked["duration_weeks"]
    if isinstance(aw, (int, float)) and aw < est_weeks / 2:
        # Far too short for this scope (e.g. "a full ride-hailing app in 3 days"): propose a realistic duration.
        req["duration_weeks"] = est_weeks
        adjusted.append(("طُلبت مدة أقل من أسبوع" if aw < 1 else f"طُلبت مدة {_n(int(aw), 'أسبوع')}") +
                        f"؛ هذا النطاق ({_n(len(req.get('features') or []), 'ميزة')}) يحتاج قرابة {_n(est_weeks, 'أسبوع')} لفريق طلاب، فاقترحناها.")
    elif isinstance(aw, (int, float)) and aw != req["duration_weeks"]:
        adjusted.append(f"طُلبت مدة {int(aw)} أسبوع؛ المشاريع الطلابية بين 2 و16 أسبوعًا، فاقترحنا {req['duration_weeks']}.")
    if adjusted:
        req["assumptions"] = adjusted + list(req.get("assumptions") or [])
    slug = re.sub(r"[^a-z0-9-]+", "-", str(req.get("repo_slug", "")).lower()).strip("-")[:35]
    req["repo_slug"] = slug or "sme-project"
    req["missing_info"] = [m for m in req.get("missing_info", []) if isinstance(m, dict)]
    ctx.state["requirements"] = req
    rounds = len([c for c in ctx.state.get("clarifications", []) if c.get("answer")])
    obs = None
    pending = pending_actions(ctx.run_id)
    if not req.get("is_complete", True) and req["missing_info"]:
        if rounds < MAX_CLARIFICATION_ROUNDS and "ask_clarification" not in pending:
            obs = ("تحليل المتطلبات وجد معلومات ناقصة تغيّر المهارات أو النطاق: " +
                   "؛ ".join(m.get("item", "") for m in req["missing_info"]) + ". لا توجد خطوة استيضاح في الخطة.")
        elif rounds >= MAX_CLARIFICATION_ROUNDS:
            req["assumptions"] = req.get("assumptions", []) + ["تم استنفاد جولات الاستيضاح؛ المتابعة بافتراضات معقولة."]
    elif req.get("is_complete", True) and "ask_clarification" in pending:
        obs = "تحليل المتطلبات وجد أن البريف مكتمل، بينما الخطة تحتوي خطوة استيضاح قد لا تلزم."
    head = f"{req['project_title']}: {_n(len(req['features']), 'ميزة')} أساسية" + \
           ("" if req.get("is_complete", True) else f"، وتنقصه {_n(len(req['missing_info']), 'معلومة')}")
    return Result({"requirements": req, "defaults_used": defaults, "is_complete": req.get("is_complete", True)},
                  obs, headline=head)


def act_ask_clarification(ctx: Ctx) -> Result:
    """Gemini writes questions in the brief's own dialect, then the run pauses for the company's answer."""
    req = ctx.state.get("requirements", {})
    missing = req.get("missing_info") or [{"item": m} for m in ctx.state.get("plan_meta", {}).get("missing_info", [])]
    prompt = f"""The company brief below is missing information: {json.dumps(missing, ensure_ascii=False)}
Brief:
<<<
{ctx.effective_brief}
>>>
Write at most 3 short clarifying questions to the company owner, in the SAME language and dialect as the brief
(Jordanian dialect if the brief is in dialect, English if English). Ask only what changes skills, scope or team size.
Return JSON: {{"questions": ["..."], "why": "Arabic: why these answers matter"}}"""

    def validate(d):
        qs = d.get("questions") if isinstance(d, dict) else None
        if not qs or not all(isinstance(q, str) for q in qs):
            raise ValueError("questions must be a list of strings")
        d["questions"] = qs[:3]
        return d
    q = generate_json(prompt, system="You are Rlly's requirements analyst. Reply with JSON only.",
                      run_id=ctx.run_id, operation="ask_clarification", validate=validate)
    ctx.state.setdefault("clarifications", []).append({"questions": q["questions"], "why": q.get("why", "")})
    audit.log(ctx.run_id, "agent", "clarification_requested", {"questions": q["questions"]})
    return Result({"questions": q["questions"], "why": q.get("why", "")}, pause="clarification",
                  headline="بانتظار إجابة الشركة على سؤال توضيحي")


def _needs(ctx: Ctx) -> list[matching.Need]:
    return [matching.Need(s["skill_id"], s["importance"], s["label"]) for s in ctx.state.get("skills", [])]


def act_map_skills(ctx: Ctx) -> Result:
    """Gemini maps the requirements onto the skills catalog; ids not in the catalog are rejected."""
    catalog = store.skill_catalog()
    ids = {c["skill_id"]: c for c in catalog}
    lines = "\n".join(f"{c['skill_id']} | {c['label']} | {c['label_ar']} | {c['aliases']}" for c in catalog)
    req = ctx.state["requirements"]
    prompt = f"""Map this project's requirements to skills from the catalog.
Requirements: {json.dumps({k: req.get(k) for k in ("summary", "features", "deliverables", "constraints", "roles_needed")}, ensure_ascii=False)}
Clarifications: {json.dumps([c.get("answer") for c in ctx.state.get("clarifications", []) if c.get("answer")], ensure_ascii=False)}

Catalog (skill_id | label | Arabic label | aliases):
{lines}

Rules: choose 4 to 12 skills. "critical" = the project cannot be delivered without it; "nice" = helps.
If a need has no matching skill in the catalog, list it in "unmapped". Use ONLY skill_ids from the catalog.
Return JSON: {{"skills": [{{"skill_id": "...", "importance": "critical|nice", "reason": "Arabic"}}],
"unmapped": [{{"need": "Arabic", "note": "Arabic"}}]}}"""

    def validate(d):
        if not isinstance(d, dict) or not isinstance(d.get("skills"), list):
            raise ValueError("skills list required")
        return d
    d = generate_json(prompt, system="You are Rlly's skills analyst. Reply with JSON only.",
                      run_id=ctx.run_id, operation="map_skills", validate=validate)
    skills, dropped, seen = [], [], set()
    for s in d["skills"]:
        sid = str(s.get("skill_id", "")).strip()
        if sid not in ids:
            dropped.append(sid)
            continue
        if sid in seen:
            continue
        seen.add(sid)
        imp = "critical" if s.get("importance") == "critical" else "nice"
        skills.append({"skill_id": sid, "importance": imp, "label": ids[sid]["label_ar"],
                       "label_en": ids[sid]["label"], "reason": str(s.get("reason", ""))[:200],
                       "esco": store.esco_map().get(sid, []), "onet": store.onet_map().get(sid)})
    if not skills:
        raise ActionError("لم يتمكن الوكيل من ربط المتطلبات بأي مهارة من الكتالوج.")
    if not any(s["importance"] == "critical" for s in skills):
        skills[0]["importance"] = "critical"
    unmapped = d.get("unmapped", []) + [{"need": x, "note": "ليست في الكتالوج"} for x in dropped if x]
    ctx.state["skills"] = skills
    ctx.state["unmapped"] = unmapped
    crit = sum(1 for s in skills if s["importance"] == "critical")
    return Result({"skills": skills, "unmapped": unmapped},
                  headline=f"{len(skills)} مهارات، منها {crit} أساسية")


def act_gap_analysis(ctx: Ctx) -> Result:
    """SQLite: how many eligible students cover each required skill; finds skills nobody covers."""
    req = ctx.state["requirements"]
    students = store.load_students()
    gap = matching.gap_analysis(students, _needs(ctx), req["roles_needed"], req["hours_per_week"])
    ctx.state["gap"] = gap
    unc = gap["uncovered_critical"]
    obs = None
    pending = pending_actions(ctx.run_id)
    if unc and not ({"rescope", "propose_workshop"} & pending):
        labels = [s["label"] for s in ctx.state["skills"] if s["skill_id"] in unc]
        obs = (f"تحليل الفجوة: مهارات حرجة لا يغطيها أي طالب مؤهل في المجمع: {', '.join(unc)} ({'، '.join(labels)}). "
               "الخطة الحالية لا تعالج ذلك (لا إعادة نطاق ولا ورشة).")
    missing = "، ".join(s["label"] for s in ctx.state["skills"] if s["skill_id"] in unc)
    head = f"المتاحون والمناسبون: {gap['eligible_students']} من أصل {_n(gap['pool_size'], 'طالب')}" + \
           (f"، لكن لا أحد منهم يتقن: {missing}" if unc else "، والمهارات الأساسية كلها متوفرة")
    return Result({"gap": gap, "uncovered_critical": unc}, obs, headline=head)


def act_rescope(ctx: Ctx) -> Result:
    """Gemini proposes replacing or deferring uncovered skills with ones the pool knows."""
    gap = ctx.state.get("gap") or {}
    unc = gap.get("uncovered_critical", []) + gap.get("uncovered_nice", [])
    catalog = store.skill_catalog()
    ids = {c["skill_id"]: c for c in catalog}
    available = [r["skill_id"] for r in gap.get("skills", []) if r["status"] != "uncovered"]
    prompt = f"""Some required skills are not available in the student pool: {unc}.
Project: {json.dumps({k: ctx.state['requirements'].get(k) for k in ('summary', 'features')}, ensure_ascii=False)}
Skills the pool does cover for this project: {available}
Full catalog ids: {list(ids)}
Propose a realistic re-scope that a student team can deliver: replace the uncovered technology with an alternative
the pool knows (e.g. a tamper-evident signed log in a normal database instead of a blockchain), or defer the feature.
Return JSON: {{"summary": "Arabic, 2 sentences", "changes": ["Arabic"], "drop_skills": ["skill_id"],
"add_skills": [{{"skill_id": "...", "importance": "critical|nice", "reason": "Arabic"}}], "deferred_features": ["Arabic"]}}"""
    d = generate_json(prompt, system="You are Rlly's delivery planner. Reply with JSON only.",
                      run_id=ctx.run_id, operation="rescope")
    drop = {s for s in d.get("drop_skills", []) if s in unc}
    skills = [s for s in ctx.state["skills"] if s["skill_id"] not in drop]
    have = {s["skill_id"] for s in skills}
    for a in d.get("add_skills", []):
        sid = a.get("skill_id")
        if sid in ids and sid not in have:
            skills.append({"skill_id": sid, "importance": "critical" if a.get("importance") == "critical" else "nice",
                           "label": ids[sid]["label_ar"], "label_en": ids[sid]["label"],
                           "reason": "(إعادة نطاق) " + str(a.get("reason", ""))[:180]})
            have.add(sid)
    ctx.state["skills"] = skills
    ctx.state["rescope"] = {"summary": d.get("summary", ""), "changes": (lambda c: [c] if isinstance(c, str) else list(c or []))(d.get("changes")),
                            "dropped": sorted(drop), "deferred_features": d.get("deferred_features", [])}
    return Result({"rescope": ctx.state["rescope"], "skills_after": [s["skill_id"] for s in skills]},
                  headline=f"استُبدلت {_n(len(drop), 'مهارة')} غير متوفرة ببديل يتقنه الطلاب المتاحون")


def act_propose_workshop(ctx: Ctx) -> Result:
    """Gemini designs a short company-student workshop for a skill nobody has."""
    gap = ctx.state.get("gap") or {}
    current = {s["skill_id"] for s in ctx.state["skills"]}
    unc = [s for s in gap.get("uncovered_critical", []) if s in current]  # a re-scope may have removed them
    if not unc:
        return Result({"skipped": True}, headline="لم يعد أسبوع التجهيز ضروريًا: كل المهارات الأساسية صار لها طالب")
    catalog = {c["skill_id"]: c for c in store.skill_catalog()}
    cats = {catalog[s]["category"] for s in unc if s in catalog}
    near = []
    for st in store.load_students():
        if st.get("active_project"):
            continue
        adj = [k for k in st["skills"].values() if catalog.get(k["skill_id"], {}).get("category") in cats]
        if adj:
            near.append((max(a["level"] for a in adj), st["id"], st["name"]))
    near.sort(reverse=True)
    prompt = f"""No student in the pool has these skills: {[catalog[s]['label'] for s in unc if s in catalog]}.
Project: {ctx.state['requirements'].get('summary')}
Design a short internal preparation plan (one prep week, led by the supervisor, using free learning material)
so the student team can deliver that part anyway. The training details are for the students and supervisor only.
Return JSON: {{"title": "Arabic", "summary": "Arabic, 2 sentences, addressed to the students",
"sessions": [{{"topic": "Arabic", "hours": 2}}], "participants": "Arabic", "prerequisites": ["Arabic"],
"risk_if_skipped": "Arabic",
"customer_note": "Arabic, ONE sentence to the company about the effect on THEIR project only (one extra week
at the start; delivery quality unchanged). Do not mention training, courses, workshops or teaching."}}"""
    d = generate_json(prompt, system="You are Rlly's gap analyst. Reply with JSON only.",
                      run_id=ctx.run_id, operation="propose_workshop")
    d["skills"] = unc
    d["skill_labels"] = [catalog[s]["label"] for s in unc if s in catalog]
    d["closest_students"] = [{"id": i, "name": n, "level": lv} for lv, i, n in near[:5]]
    # The company sees only the effect on its project: one preparation week added before delivery starts.
    req = ctx.state["requirements"]
    d["weeks_before"] = req["duration_weeks"]
    req["duration_weeks"] = min(req["duration_weeks"] + 1, 17)
    d["weeks_after"] = req["duration_weeks"]
    ctx.state["workshop"] = d
    return Result({"workshop": d}, headline=f"لا يوجد طالب جاهز في {'، '.join(d['skill_labels'])}: "
                                            f"أُضيف أسبوع تجهيز للفريق، فالمدة {_n(d['weeks_after'], 'أسبوع')}")


def memory_sentence(me: dict) -> str:
    """'X instead of Y, because ...' built from the people the memory swapped, naming only real history."""
    reasons = [f"{p['name']}: {p['history']}" for p in me["in"] + me["out"] if p.get("history")]
    return ("، ".join(p["name"] for p in me["in"]) + " بدلًا من " + "، ".join(p["name"] for p in me["out"])
            + (" (السجل السابق — " + "؛ ".join(reasons) + ")" if reasons else ""))


def act_build_team(ctx: Ctx) -> Result:
    """Deterministic matcher (see matching.py) selects the team, a fallback team and baselines."""
    req = ctx.state["requirements"]
    res = matching.build_team(store.load_students(), _needs(ctx), req["roles_needed"], req["hours_per_week"],
                              req["team_size"], set(ctx.state.get("exclude", [])))
    if not res.get("team"):
        raise ActionError(res.get("error", "تعذّر بناء فريق."))
    ctx.state["team"] = res
    crit_gaps = [g for g in res["gaps"] if any(s["skill_id"] == g and s["importance"] == "critical"
                                               for s in ctx.state["skills"])]
    handled = set((ctx.state.get("workshop") or {}).get("skills", []))
    obs = None
    pending = pending_actions(ctx.run_id)
    if crit_gaps and not set(crit_gaps) <= handled and not ({"rescope", "propose_workshop"} & pending):
        obs = (f"الفريق المختار لا يغطي مهارات حرجة: {crit_gaps}. " "قيّم إعادة النطاق أو ورشة قبل الموافقة.")
    head = f"فريق من {_n(len(res['team']), 'طالب')} يغطي {res['critical_coverage']:g}٪ من المهارات الأساسية " \
           f"(الاختيار العشوائي يغطي {res['baselines']['random_avg_critical_coverage']:g}٪)"
    me = res.get("memory_effect") or {}
    if me.get("out"):
        head += "؛ غيّرت ذاكرة المشاريع السابقة الاختيار: " + memory_sentence(me)
    joined = [m["name"] for m in res["team"] if m.get("via_join")]
    if joined:
        head += "؛ من بوابة الأفراد: " + "، ".join(joined)
    return Result({"team_ids": [m["id"] for m in res["team"]], "critical_coverage": res["critical_coverage"],
                   "gaps": res["gaps"]}, obs, headline=head)


def act_plan_tasks(ctx: Ctx) -> Result:
    """Gemini writes milestones and issues; assignees are checked against the team."""
    req = ctx.state["requirements"]
    team = ctx.state["team"]["team"]
    members = [{"id": m["id"], "name": m["name"], "skills": [c["skill_id"] for c in m["covers"]]} for m in team]
    prompt = f"""Plan the delivery of this project for the selected student team.
Project: {json.dumps({k: req.get(k) for k in ('project_title', 'summary', 'features', 'deliverables')}, ensure_ascii=False)}
Re-scope (if any): {json.dumps(ctx.state.get('rescope'), ensure_ascii=False)}
Workshop (if any): {json.dumps((ctx.state.get('workshop') or {}).get('title'), ensure_ascii=False)}
Duration: {req['duration_weeks']} weeks. Each member has about {req['hours_per_week']} hours/week.
Team: {json.dumps(members, ensure_ascii=False)}
Return JSON: {{"milestones": [{{"title": "Arabic", "description": "Arabic", "due_week": int,
 "issues": [{{"title": "Arabic task title", "body": "Arabic: what to do + acceptance criteria",
   "skill_id": "one of the member skills", "assignee_id": "member id", "estimate_hours": int}}]}}]}}
3 to 5 milestones, 2 to 5 issues each. Assign each issue to the member whose skills fit; balance workload."""

    def validate(d):
        ms = d.get("milestones") if isinstance(d, dict) else None
        if not ms or not isinstance(ms, list):
            raise ValueError("milestones list required")
        for m in ms:
            if not m.get("title") or not isinstance(m.get("issues"), list) or not m["issues"]:
                raise ValueError("each milestone needs a title and issues")
        return d
    d = generate_json(prompt, system="You are Rlly's delivery planner. Reply with JSON only.",
                      run_id=ctx.run_id, operation="plan_tasks", validate=validate)
    ids = {m["id"] for m in team}
    by_skill = {}
    for m in team:
        for c in m["covers"]:
            by_skill.setdefault(c["skill_id"], []).append((c["score"], m["id"]))
    load = {m["id"]: 0 for m in team}
    fixes = 0
    milestones = []
    for mi, m in enumerate(d["milestones"][:6]):
        issues = []
        for it in m["issues"][:6]:
            a = it.get("assignee_id")
            if a not in ids:
                cands = sorted(by_skill.get(it.get("skill_id"), []), reverse=True)
                # Gemini gave no valid assignee: pick, among those who hold the skill, whoever has the least work so far.
                a = min(cands, key=lambda c: (load[c[1]], -c[0]))[1] if cands else min(load, key=load.get)
                fixes += 1
            est = _clamp(it.get("estimate_hours"), 1, 80, 8)
            load[a] += est
            issues.append({"title": str(it.get("title", ""))[:200], "body": str(it.get("body", ""))[:3000],
                           "skill_id": it.get("skill_id") or "", "assignee_id": a, "estimate_hours": est})
        milestones.append({"title": str(m["title"])[:200], "description": str(m.get("description", ""))[:1000],
                           "due_week": _clamp(m.get("due_week"), 1, req["duration_weeks"], min(mi + 1, req["duration_weeks"])),
                           "issues": issues})
    ctx.state["task_plan"] = {"milestones": milestones, "workload_hours": load, "assignee_fixes": fixes}
    n = sum(len(m["issues"]) for m in milestones)
    return Result({"milestones": len(milestones), "issues": n, "workload_hours": load},
                  headline=f"{_n(len(milestones), 'مرحلة')} و{_n(n, 'مهمة')} موزعة على {_n(len(team), 'طالب')}")


def act_confirm_requirements(ctx: Ctx) -> Result:
    """Stops the run until the company confirms (or corrects) what the agent understood. Checkpoint 1 of 3."""
    req = ctx.state["requirements"]
    return Result({"waiting": True, "shown": {k: req.get(k) for k in ("team_size", "duration_weeks", "hours_per_week")}},
                  pause="confirmation", headline="بانتظار تأكيدك لما فهمه الوكيل")


def act_human_approval(ctx: Ctx) -> Result:
    """Stops the run. Only a human decision on the approval screen can continue it."""
    return Result({"waiting": True}, pause="approval", headline="⛔ المسار متوقف بانتظار الموافقة البشرية")


def _readme(ctx: Ctx) -> str:
    req, team, plan = ctx.state["requirements"], ctx.state["team"]["team"], ctx.state["task_plan"]
    ap = ctx.state["approval"]
    lines = [f"# {req['project_title']}", "", req["summary"], "",
             "> Created by the Rlly agent after human approval "
             f"(approved by **{ap['by']}** at `{ap['ts']}` UTC, run `{ctx.run_id}`).",
             "> All student profiles are synthetic test data.", "", "## الميزات", ""]
    lines += [f"- **[{f.get('priority', 'must')}]** {f.get('name', '')}" for f in req.get("features", [])]
    lines += ["", "## الفريق", "", "| ID | الطالب | يغطي |", "|---|---|---|"]
    for m in team:
        lines.append(f"| {m['id']} | {m['name']} | {', '.join(c['label'] for c in m['covers'][:4])} |")
    lines += ["", "## المراحل", ""]
    for ms in plan["milestones"]:
        lines.append(f"- **{ms['title']}** — الأسبوع {ms['due_week']} ({_n(len(ms['issues']), 'مهمة')})")
    if ctx.state.get("rescope"):
        lines += ["", "## تعديل النطاق", "", ctx.state["rescope"]["summary"]]
    if ctx.state.get("workshop"):
        w = ctx.state["workshop"]
        lines += ["", "## أسبوع التجهيز (الأسبوع الأول)", "", f"{w.get('title')}: {w.get('summary')}", ""]
        lines += [f"- {x.get('topic')} ({x.get('hours')} س)" for x in w.get("sessions", []) if isinstance(x, dict)]
    return "\n".join(lines) + "\n"


def act_create_github_repo(ctx: Ctx) -> Result:
    """GitHub: create the repository and its README (skipped if it already exists)."""
    if ctx.state.get("repo"):
        return Result({"repo": ctx.state["repo"], "reused": True}, headline=f"المستودع موجود: {ctx.state['repo']['html_url']}")
    req = ctx.state["requirements"]
    name = f"rlly-{req['repo_slug']}-{ctx.run_id[:5]}"
    repo = github.create_repo(ctx.run_id, name, f"Rlly · {req['project_title']} — student team project (synthetic data)")
    ctx.state["repo"] = repo
    ctx.save()
    readme_url = github.put_file(ctx.run_id, repo["full_name"], "README.md", _readme(ctx), "Rlly: project kickoff README")
    repo["readme_url"] = readme_url
    ctx.state["repo"] = repo
    audit.log(ctx.run_id, "agent", "github_repo_created", {"url": repo["html_url"]})
    return Result({"repo": repo}, headline=f"أُنشئت مساحة العمل: {repo['full_name']}")


def act_create_milestones_issues(ctx: Ctx) -> Result:
    """GitHub: create milestones and issues; idempotent, so a retry never duplicates."""
    repo = ctx.state.get("repo")
    if not repo:
        raise ActionError("لا يوجد مستودع بعد؛ يجب إنشاء المستودع أولًا.")
    names = {m["id"]: m["name"] for m in ctx.state["team"]["team"]}
    done_ms = {m["title"]: m for m in ctx.state.setdefault("milestones", [])}
    done_is = {i["key"] for i in ctx.state.setdefault("issues", [])}
    for mi, ms in enumerate(ctx.state["task_plan"]["milestones"]):
        m = done_ms.get(ms["title"])
        if not m:
            m = github.create_milestone(ctx.run_id, repo["full_name"], ms["title"], ms["description"], ms["due_week"])
            ctx.state["milestones"].append(m)
            done_ms[ms["title"]] = m
            ctx.save()
        for ii, it in enumerate(ms["issues"]):
            key = f"{mi}-{ii}"
            if key in done_is:
                continue
            body = (f"{it['body']}\n\n---\n**المسؤول:** {names.get(it['assignee_id'], '')} (`{it['assignee_id']}`)\n"
                    f"**المهارة:** `{it['skill_id']}` · **التقدير:** {_n(it['estimate_hours'], 'ساعة')}\n\n"
                    f"_Created by the Rlly agent (run `{ctx.run_id}`). Student names are synthetic._")
            labels = ["rlly"] + ([it["skill_id"]] if it["skill_id"] else [])
            issue = github.create_issue(ctx.run_id, repo["full_name"], it["title"], body, m["number"], labels)
            issue.update({"key": key, "assignee_id": it["assignee_id"], "milestone": ms["title"]})
            ctx.state["issues"].append(issue)
            ctx.save()
    return Result({"milestones": len(ctx.state["milestones"]), "issues": len(ctx.state["issues"]),
                   "issues_url": repo["html_url"] + "/issues", "milestones_url": repo["html_url"] + "/milestones"},
                  headline=f"أُضيفت {_n(len(ctx.state['milestones']), 'مرحلة')} و{_n(len(ctx.state['issues']), 'مهمة')}")


def act_verify_delivery(ctx: Ctx) -> Result:
    """GitHub: read the repository back and compare what exists with what was planned."""
    repo = ctx.state.get("repo")
    if not repo:
        raise ActionError("لا يوجد مستودع للتحقق منه.")
    expected_ms = len(ctx.state["task_plan"]["milestones"])
    expected_is = sum(len(m["issues"]) for m in ctx.state["task_plan"]["milestones"])
    found = github.verify_repo(ctx.run_id, repo["full_name"])
    checks = [
        {"check": "المستودع موجود على GitHub", "expected": "نعم", "actual": "نعم", "ok": True},
        {"check": "ملف README", "expected": "موجود", "actual": "موجود" if found["readme_exists"] else "غير موجود",
         "ok": found["readme_exists"]},
        {"check": "عدد المراحل (milestones)", "expected": expected_ms, "actual": found["milestones"],
         "ok": found["milestones"] >= expected_ms},
        {"check": "عدد المهام (issues)", "expected": expected_is, "actual": found["issues"],
         "ok": found["issues"] >= expected_is},
        {"check": "كل مهمة مربوطة بمرحلة", "expected": expected_is, "actual": found["issues_with_milestone"],
         "ok": found["issues_with_milestone"] >= expected_is},
    ]
    passed = sum(c["ok"] for c in checks)
    ctx.state["verification"] = {"checks": checks, "found": found, "passed": passed, "total": len(checks),
                                 "ts": store.now_iso()}
    obs = None
    if passed < len(checks):
        obs = ("التحقق بعد التنفيذ وجد نقصًا على GitHub: " +
               "؛ ".join(f"{c['check']} (متوقع {c['expected']}، موجود {c['actual']})" for c in checks if not c["ok"]))
    return Result({"checks": checks, "found": found}, obs,
                  headline=f"راجع الوكيل GitHub بنفسه: {passed} من {len(checks)} فحوصات سليمة")


def act_send_invitations(ctx: Ctx) -> Result:
    """SMTP: one invitation per student (routed to the test inbox); successful sends are not repeated."""
    req, team = ctx.state["requirements"], ctx.state["team"]["team"]
    w = ctx.state.get("workshop") or {}
    prep = w if w.get("sessions") and not w.get("skipped") else None
    repo = ctx.state.get("repo", {})
    already = {e["tag"].lower() for e in ctx.state.get("emails", []) if e.get("ok")}
    cal = None
    if prep:
        # The joint preparation sessions are scheduled now, after approval: concrete dates + a calendar file.
        if not w.get("schedule"):
            w["schedule"] = ics.schedule([x for x in w["sessions"] if isinstance(x, dict)])
            audit.log(ctx.run_id, "agent", "workshop_scheduled",
                      {"sessions": [{"topic": x["topic"], "start": x["start"]} for x in w["schedule"]]})
        cal = ics.write(ctx.run_id, w.get("title") or "أسبوع التجهيز", req.get("project_title", ""),
                        w["schedule"], repo.get("html_url", ""))
        ctx.state["workshop"] = w
    msgs = []
    for m in team:
        if m["id"].lower() in already:
            continue
        mail = emails.invitation(req, m, team, ctx.state["task_plan"], repo, prep)
        msgs.append({"tag": m["id"], "to_name": m["name"], **mail, "attachments": [cal] if cal else []})
    results = mailer.send_batch(ctx.run_id, msgs) if msgs else []
    ctx.state.setdefault("emails", [])
    ctx.state["emails"] = [e for e in ctx.state["emails"] if e.get("ok")] + results
    ok = sum(1 for e in ctx.state["emails"] if e["ok"])
    if ok == 0:
        raise MailError("لم تُرسل أي دعوة. الرجاء مراجعة إعدادات SMTP.")
    audit.log(ctx.run_id, "agent", "invitations_sent", {"sent": ok, "total": len(team)})
    return Result({"emails": ctx.state["emails"]}, headline=f"وصلت الدعوة إلى {ok} من {_n(len(team), 'طالب')}")


def act_generate_report(ctx: Ctx) -> Result:
    """ReportLab: kickoff PDF with team, coverage, plan, actions and the audit trail."""
    path = report.build(ctx.run_id, ctx.state, audit.entries(ctx.run_id))
    ctx.state["report_path"] = str(path.relative_to(ROOT))
    return Result({"report": ctx.state["report_path"]}, headline="التقرير جاهز للتحميل")


def act_notify_company(ctx: Ctx) -> Result:
    """SMTP: summary to the company with the PDF report attached."""
    req, repo = ctx.state["requirements"], ctx.state.get("repo", {})
    mail = emails.company_summary(req, ctx.state["team"], ctx.state["task_plan"], repo, ctx.state.get("approval"),
                                  ctx.state.get("verification"))
    att = ROOT / ctx.state["report_path"] if ctx.state.get("report_path") else None
    res = mailer.send_batch(ctx.run_id, [{"tag": "company", "to_name": "الشركة", **mail,
                                          "attachment": str(att) if att else None}])
    ctx.state["company_email"] = res[0]
    if not res[0]["ok"]:
        raise MailError(f"تعذّر إرسال بريد الشركة: {res[0]['status']}")
    return Result({"email": res[0]}, headline="أُرسل لك ملخص المشروع مع التقرير")


ACTION_FUNCS = {
    "analyze_requirements": act_analyze_requirements, "ask_clarification": act_ask_clarification,
    "confirm_requirements": act_confirm_requirements, "map_skills": act_map_skills, "gap_analysis": act_gap_analysis, "rescope": act_rescope,
    "propose_workshop": act_propose_workshop, "build_team": act_build_team, "plan_tasks": act_plan_tasks,
    "human_approval": act_human_approval, "create_github_repo": act_create_github_repo,
    "create_milestones_issues": act_create_milestones_issues, "verify_delivery": act_verify_delivery,
    "send_invitations": act_send_invitations, "generate_report": act_generate_report,
    "notify_company": act_notify_company,
}
