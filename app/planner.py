"""The planner: Gemini decomposes the goal into its own list of steps, and re-plans
when an observation changes the situation.

The plan is NOT a fixed sequence in code. Gemini chooses which actions to use from
the catalog below and why; a complete brief gets fewer steps, an incomplete one
gets a clarification step, a skill no student has gets a re-scope or workshop step.

Code only enforces safety guardrails on whatever Gemini returns (every correction
is written to the audit log and shown in the UI):
  * only actions from the catalog,
  * dependency order (e.g. a team cannot be built before skills are mapped),
  * the human approval step must come before any external action.
"""
from __future__ import annotations

import json

from .tools.llm import generate_json

GOAL = ("Deliver this company's project with a suitable team of students, within the stated time frame: "
        "understand the need, form the best-matched team from the student pool, plan the work, get human "
        "approval, then create the real GitHub repository with milestones and issues, e-mail the "
        "invitations and issue a kickoff report.")

# action -> (tool used, phase for dependency order, description for the planner)
ACTIONS: dict[str, tuple[str, int, str]] = {
    "analyze_requirements": ("gemini", 10, "Read the brief; extract deliverables, features, constraints, team size, "
                             "duration, and decide whether critical information is missing."),
    "ask_clarification": ("gemini+human", 12, "Generate a clarifying question in the brief's own language/dialect and "
                          "PAUSE until the company answers. Use only when information that changes the skills, scope "
                          "or team size is missing."),
    "confirm_requirements": ("human", 15, "STOP and show the company what the agent understood (requirements card: "
                             "features, team size, duration, weekly hours) so they confirm or correct it before "
                             "skills are mapped. Human checkpoint 1 of 3."),
    "map_skills": ("gemini+catalog", 20, "Map the requirements to skills in the ESCO-based skills catalog, marking each "
                   "as critical or nice-to-have."),
    "gap_analysis": ("sqlite", 30, "Query the student pool: how many eligible students cover each required skill, "
                     "with evidence; find skills nobody can cover."),
    "rescope": ("gemini", 35, "Propose a reduced or alternative scope that avoids uncovered skills (e.g. a simpler "
                "technology the pool knows). Use when a critical skill is uncovered and can reasonably be replaced."),
    "propose_workshop": ("gemini+sqlite", 36, "Propose a joint company-student preparatory workshop for an uncovered "
                         "skill that cannot be removed from scope."),
    "build_team": ("sqlite+matcher", 40, "Select the team: weighted, evidence-based skill coverage under size, hours, "
                   "role and one-active-project constraints; also a fallback team."),
    "plan_tasks": ("gemini", 50, "Write milestones and tasks, each assigned to the member whose skills fit."),
    "human_approval": ("human", 60, "STOP and wait for the supervisor/company to approve, edit or reject the team "
                       "and plan. Mandatory before any external action. Human checkpoint 2 of 3."),
    "create_github_repo": ("github", 70, "Create the real project repository with a README."),
    "create_milestones_issues": ("github", 71, "Create the milestones and assigned issues in the repository."),
    "verify_delivery": ("github", 75, "Read the repository back from GitHub and check that the README, every "
                        "milestone and every issue really exist; report any mismatch."),
    "send_invitations": ("smtp", 80, "E-mail each selected student an invitation with their tasks and the repo link."),
    "generate_report": ("reportlab", 85, "Produce the kickoff PDF report with team, coverage, plan and audit log."),
    "notify_company": ("smtp", 90, "E-mail the company a summary with the repo link and the PDF report attached."),
}
EXTERNAL = {"create_github_repo", "create_milestones_issues", "send_invitations", "notify_company"}
# Actions the goal itself cannot be reached without.
GOAL_REQUIRED = ["analyze_requirements", "confirm_requirements", "map_skills", "build_team", "plan_tasks", "human_approval",
                 "create_github_repo", "create_milestones_issues", "verify_delivery", "send_invitations",
                 "generate_report"]
DEPENDS = {"map_skills": ["confirm_requirements"], "gap_analysis": ["map_skills"], "build_team": ["map_skills"], "plan_tasks": ["build_team"],
           "create_milestones_issues": ["create_github_repo"], "verify_delivery": ["create_milestones_issues"],
           "rescope": ["gap_analysis"],
           "propose_workshop": ["gap_analysis"]}

LABELS_AR = {
    "analyze_requirements": "تحليل المتطلبات", "ask_clarification": "سؤال توضيحي للشركة",
    "confirm_requirements": "تأكيد المتطلبات (موافقة 1)",
    "map_skills": "ربط المتطلبات بالمهارات", "gap_analysis": "تحليل الفجوة في المهارات",
    "rescope": "إعادة تحديد النطاق", "propose_workshop": "أسبوع تجهيز لمهارة غير متوفرة", "build_team": "بناء الفريق",
    "plan_tasks": "تخطيط المراحل والمهام", "human_approval": "موافقة بشرية على الفريق (موافقة 2)",
    "create_github_repo": "إنشاء مستودع GitHub", "create_milestones_issues": "إنشاء المراحل والمهام على GitHub",
    "verify_delivery": "التحقق من النتيجة على GitHub", "send_invitations": "إرسال الدعوات بالبريد", "generate_report": "توليد تقرير PDF",
    "notify_company": "إبلاغ الشركة بالبريد",
}
REQ_FIELDS_AR = {"team_size": "حجم الفريق", "duration_weeks": "المدة", "hours_per_week": "الساعات الأسبوعية"}
TOOL_AR = {"catalog": "كتالوج ESCO", "matcher": "خوارزمية المطابقة", "gemini": "Gemini", "gemini+human": "Gemini + إنسان", "gemini+catalog": "Gemini + كتالوج المهارات",
           "sqlite": "SQLite", "gemini+sqlite": "Gemini + SQLite", "sqlite+matcher": "SQLite + خوارزمية المطابقة",
           "human": "إنسان", "github": "GitHub REST", "smtp": "SMTP", "reportlab": "ReportLab"}

# ---------------------------------------------------------------- second goal: an individual who wants work
# Same problem and track as the company path (small businesses get matched student/graduate teams): this goal
# fills the SAME pool from the other side, so a person is placed on an SME project instead of chasing one.
GOAL_C = ("Get this person onto a real small-business project without them having to chase it: understand what "
          "they can do, check it against their public work, then either propose them for an open project that needs "
          "exactly what they have (the project's owner approves), or register them in the talent pool with the "
          "exact gap to close, so they are matched automatically when a fitting company brief arrives.")
ACTIONS_C: dict[str, tuple[str, int, str]] = {
    "analyze_profile": ("gemini+catalog", 10, "Read the person's own words; extract skills (mapped to the catalog) with "
                        "claimed levels, weekly hours, preferred roles; decide if it is enough to place them."),
    "ask_person": ("gemini+human", 12, "Ask the person at most 3 short questions in their own dialect and PAUSE. Use "
                   "only when no concrete skill or no availability can be understood."),
    "verify_github": ("github", 20, "Read the person's PUBLIC GitHub live (repositories, languages, own commits) and "
                      "mark each claimed skill as confirmed or not found, citing the repository. Only if they gave a "
                      "username."),
    "add_to_pool": ("sqlite", 25, "Register the person in the talent pool with evidence-weighted skills (confirmed on "
                    "GitHub = code evidence, otherwise self-declared). From now on every company brief considers them."),
    "match_open_projects": ("sqlite+matcher", 30, "Look for running projects where this person covers a skill the team "
                            "is missing or fills an empty seat; rank them."),
    "learning_path": ("gemini+sqlite", 35, "If nothing fits now: name the exact skills that companies on the platform "
                      "ask for and the pool lacks, and the shortest path to them for THIS person."),
    "approve_placement": ("human", 40, "STOP: the owner of the matched project approves or declines adding this "
                          "person. Mandatory before touching that project's repository."),
    "notify_project": ("github", 50, "Open an issue in the matched project's real repository introducing the new "
                       "member, the gap they close and their evidence."),
    "send_person_email": ("smtp", 60, "E-mail the person the outcome: placed (with the repository) or in the pool "
                          "(with the gap and the learning path)."),
}
EXTERNAL_C = {"notify_project"}
GOAL_REQUIRED_C = ["analyze_profile", "add_to_pool", "match_open_projects", "send_person_email"]
DEPENDS_C = {"verify_github": ["analyze_profile"], "add_to_pool": ["analyze_profile"],
             "match_open_projects": ["add_to_pool"], "learning_path": ["match_open_projects"],
             "approve_placement": ["match_open_projects"], "notify_project": ["approve_placement"]}
LABELS_AR.update({
    "analyze_profile": "فهم ما يجيده الشخص", "ask_person": "سؤال توضيحي للشخص",
    "verify_github": "التحقق من أعماله على GitHub", "add_to_pool": "إضافته لمجمّع المواهب",
    "match_open_projects": "البحث عن مشروع مفتوح يناسبه", "learning_path": "تحديد الفجوة وطريق سدّها",
    "approve_placement": "موافقة صاحب المشروع على ضمّه", "notify_project": "إبلاغ فريق المشروع على GitHub",
    "send_person_email": "إرسال النتيجة له بالبريد",
})
SYSTEM_C = f"""You are the orchestrator agent of Rlly, a system that connects small and medium companies with
students and fresh graduates who build their projects.

GOAL (this run): {GOAL_C}

You plan; tools execute. Available actions (use the exact ids):
""" + "\n".join(f"- {k} [{v[0]}]: {v[2]}" for k, v in ACTIONS_C.items()) + """

Planning rules:
- Plan the whole path. Choose ONLY the actions this person's situation needs. verify_github only when a GitHub
  username is given. Do not plan approve_placement/notify_project before match_open_projects has found a project;
  add them in a re-plan when it does. If nothing matches, plan learning_path.
- Write each "reason" in Arabic, one short specific sentence about THIS person. Use correct Modern Standard Arabic with careful spelling and gender agreement; no dialect, no typos.
- Reply with JSON only."""


class Profile:
    def __init__(self, actions, external, required, depends, gate, system, subject):
        self.actions, self.external, self.required, self.depends = actions, external, required, depends
        self.gate, self.system, self.subject = gate, system, subject


def profile(kind: str = "project") -> Profile:
    if kind == "person":
        return Profile(ACTIONS_C, EXTERNAL_C, GOAL_REQUIRED_C, DEPENDS_C, "approve_placement", SYSTEM_C,
                       "Person's own description")
    return Profile(ACTIONS, EXTERNAL, GOAL_REQUIRED, DEPENDS, "human_approval", SYSTEM, "Company brief")


SYSTEM = f"""You are the orchestrator agent of Rlly, a system that turns a small or medium company's project
brief into a matched student team and a real, tracked project.

GOAL: {GOAL}

You plan; tools execute. Available actions (use the exact ids):
""" + "\n".join(f"- {k} [{v[0]}]: {v[2]}" for k, v in ACTIONS.items()) + """

Planning rules:
- Plan the WHOLE path to the goal, from the first analysis to the final report, even if a pause for a human
  comes early. Choose ONLY the actions this situation needs, in a sensible order. Do not add steps "just in case".
- If the brief lacks information that changes skills, scope or team size, include ask_clarification right after
  analyze_requirements. If the brief is already clear, do not.
- The company confirms the requirements (confirm_requirements) after analysis/clarification and before skills are
  mapped, and human_approval must come before any external action (GitHub, e-mail).
- Write each "reason" in Arabic, one short specific sentence that refers to THIS brief. Use correct Modern Standard Arabic with careful spelling and gender agreement; no dialect, no typos.
- Reply with JSON only."""


def _validate_steps(data: dict) -> list[dict]:
    steps = data.get("steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError("'steps' must be a non-empty list")
    out = []
    for s in steps:
        if not isinstance(s, dict) or "action" not in s:
            raise ValueError("each step needs an 'action'")
        out.append({"action": str(s["action"]).strip(), "reason": str(s.get("reason", "")).strip()[:300]})
    return out


def apply_guardrails(steps: list[dict], done: set[str], kind: str = "project") -> tuple[list[dict], list[str]]:
    """Enforce catalog, dependencies and the approval gate. Returns (steps, notes)."""
    p = profile(kind)
    ACTIONS, GOAL_REQUIRED, DEPENDS, gate = p.actions, p.required, p.depends, p.gate  # noqa: N806
    notes: list[str] = []
    clean, seen = [], set()
    for s in steps:
        a = s["action"]
        if a not in ACTIONS:
            notes.append(f"حُذفت خطوة غير معروفة: {a}")
            continue
        if a in seen and a not in ("analyze_requirements", "analyze_profile"):
            continue
        seen.add(a)
        clean.append(s)

    if gate in done:
        # After the team and plan are approved, a re-plan may only continue the delivery. Rebuilding the team or the
        # plan would need a new approval, so those steps are dropped here instead of silently re-opening the gate.
        late = [s for s in clean if ACTIONS[s["action"]][1] <= ACTIONS[gate][1]]
        if late:
            clean = [s for s in clean if s not in late]
            notes.append("بعد الموافقة لا يُعاد بناء الفريق أو الخطة دون موافقة جديدة؛ حُذفت: "
                         + "، ".join(LABELS_AR[s["action"]] for s in late))

    have = {s["action"] for s in clean} | done | (seen if gate not in done else set())
    # Add whatever the goal cannot be reached without.
    for a in GOAL_REQUIRED:
        if a not in have:
            clean.append({"action": a, "reason": "أُضيفت تلقائيًا لأن الهدف لا يكتمل بدونها.", "guardrail": True})
            have.add(a)
            notes.append(f"أُضيفت الخطوة المطلوبة للهدف: {LABELS_AR[a]}")
    # Dependencies.
    for a, deps in DEPENDS.items():
        if a in {s["action"] for s in clean}:
            for d in deps:
                if d not in have:
                    clean.append({"action": d, "reason": f"لازمة قبل خطوة «{LABELS_AR[a]}».", "guardrail": True})
                    have.add(d)
                    notes.append(f"أُضيفت خطوة تابعة: {LABELS_AR[d]} قبل {LABELS_AR[a]}")
    # Order by dependency phase (stable, so the planner's own order is kept within a phase).
    ordered = sorted(clean, key=lambda s: ACTIONS[s["action"]][1])
    if [s["action"] for s in ordered] != [s["action"] for s in clean]:
        notes.append("أُعيد ترتيب بعض الخطوات لاحترام تسلسل الاعتماديات وبوابة الموافقة.")
    # The approval gate itself is guaranteed twice: human_approval is in GOAL_REQUIRED and sorts before every
    # external action (phase 60 < 70), and the executor refuses any external action without a recorded approval.
    return ordered, notes


def make_plan(run_id: str, brief: str, kind: str = "project", github_user: str | None = None) -> dict:
    if kind == "person":
        return _make_plan_person(run_id, brief, github_user)
    prompt = f"""Company brief (may be Modern Standard Arabic, Jordanian dialect, or English):
<<<
{brief}
>>>

Return JSON:
{{
  "is_project_brief": true|false,        // false if this is not a request for a software/digital project
  "language": "ar-msa" | "ar-jordanian" | "en" | "other",
  "completeness": "complete" | "incomplete",
  "missing_info": ["..."],               // in Arabic; empty if complete
  "rationale": "Arabic, 1-2 sentences: how you decomposed the goal for THIS brief",
  "steps": [{{"action": "<action id>", "reason": "Arabic, specific to this brief"}}]
}}"""
    def validate(d: dict) -> dict:
        if not isinstance(d, dict):
            raise ValueError("expected an object")
        d["steps"] = _validate_steps(d) if d.get("is_project_brief", True) else []
        return d
    return generate_json(prompt, system=SYSTEM, run_id=run_id, operation="plan", validate=validate)


def _make_plan_person(run_id: str, text: str, github_user: str | None = None) -> dict:
    gh = (f"They gave the GitHub username '{github_user}' and consented to reading their public profile."
          if github_user else "They did not give a GitHub username.")
    prompt = f"""A person describes themselves because they want work (may be Arabic dialect, MSA or English):
<<<
{text}
>>>
{gh}

Return JSON:
{{
  "is_person_profile": true|false,       // false if this is not someone describing what they can do / wanting work
  "language": "ar-msa" | "ar-jordanian" | "ar-gulf" | "en" | "other",
  "completeness": "complete" | "incomplete",
  "rationale": "Arabic, 1-2 sentences: how you decomposed the goal for THIS person",
  "steps": [{{"action": "<action id>", "reason": "Arabic, specific to this person"}}]
}}"""
    def validate(d: dict) -> dict:
        if not isinstance(d, dict):
            raise ValueError("expected an object")
        d["is_project_brief"] = d.get("is_person_profile", True)
        d["steps"] = _validate_steps(d) if d["is_project_brief"] else []
        return d
    return generate_json(prompt, system=SYSTEM_C, run_id=run_id, operation="plan", validate=validate)


def replan(run_id: str, brief: str, done_steps: list[dict], remaining: list[dict], observation: str,
           kind: str = "project") -> dict:
    p = profile(kind)
    history = [{"action": s["action"], "status": s["status"], "result": _short(s.get("output"))} for s in done_steps]
    prompt = f"""{p.subject}:
<<<
{brief}
>>>

Steps executed so far (with short results):
{json.dumps(history, ensure_ascii=False, indent=1)}

Current remaining plan:
{json.dumps([s["action"] for s in remaining], ensure_ascii=False)}

NEW OBSERVATION that may require changing the plan:
{observation}

Decide the new REMAINING steps (do not repeat completed steps unless they must be redone, e.g.
analyze_requirements / analyze_profile after a clarification was answered). Return JSON:
{{"rationale": "Arabic, ONE sentence in the first person, you thinking aloud: what you noticed and why it makes you change course (e.g. «لاحظتُ أن لا أحد من الطلاب يعرف Solidity، لذلك سأقترح إعادة النطاق قبل اختيار الفريق.»). Speak about this case, not about «the plan» or «the system». Use correct Modern Standard Arabic with careful spelling and gender agreement; no dialect, no typos.", "steps": [{{"action": "...", "reason": "Arabic"}}]}}"""
    def validate(d: dict) -> dict:
        if not isinstance(d, dict):
            raise ValueError("expected an object")
        d["steps"] = _validate_steps(d)
        return d
    return generate_json(prompt, system=p.system, run_id=run_id, operation="replan", validate=validate)


def _short(output) -> str:
    if not output:
        return ""
    if isinstance(output, dict):
        keep = {k: output[k] for k in ("headline", "is_complete", "uncovered_critical", "critical_coverage",
                                       "gaps", "answer", "decision", "matches", "confirmed", "not_found") if k in output}
        return json.dumps(keep, ensure_ascii=False)[:400]
    return str(output)[:400]
