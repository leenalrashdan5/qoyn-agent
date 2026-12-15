"""Actions for the second goal: an individual (student or fresh graduate) who wants work.

Same problem and track as the company path. The company path pulls a team out of the talent pool; this path
puts a person INTO the pool with checked evidence, and places them on a running small-business project when one
needs exactly what they have. The planner chooses among these actions just like on the company path.
"""
from __future__ import annotations

import json

from .ui import count as _n
from . import audit, emails, matching
from .actions import ROLES, ActionError, Ctx, Result, _clamp, pending_actions
from .tools import github, mailer, store
from .tools.github import GitHubError
from .tools.llm import generate_json
from .tools.mailer import MailError

# GitHub language -> catalog skills it proves on its own (bytes of code written in a repository the person commits to).
LANGUAGE_SKILLS = {
    "HTML": ["html_css"], "CSS": ["html_css"], "SCSS": ["html_css"], "JavaScript": ["javascript"],
    "TypeScript": ["typescript", "javascript"], "Vue": ["vue", "javascript"], "PHP": ["php"], "Python": ["python"],
    "Java": ["java"], "Kotlin": ["android_kotlin"], "Swift": ["ios_swift"], "C#": ["csharp_dotnet"],
    "Dart": ["flutter"], "Solidity": ["solidity"], "Dockerfile": ["docker"], "Shell": ["linux_admin"],
    "Jupyter Notebook": ["python", "data_analysis"], "PLpgSQL": ["sql", "postgresql"], "TSQL": ["sql"],
    "Blade": ["laravel", "php"],
}
MIN_LANGUAGE_BYTES = 2000  # a few lines are not evidence
# Skills that ARE a language: only the byte count can confirm them (frameworks like Laravel may also be shown by
# a description, so they are not in this set).
LANGUAGE_ONLY = {"html_css", "javascript", "typescript", "php", "python", "java", "csharp_dotnet", "solidity",
                 "android_kotlin", "ios_swift"}


def person_id(run_id: str) -> str:
    return "P" + run_id[:5].upper()


def _catalog() -> dict[str, dict]:
    return {c["skill_id"]: c for c in store.skill_catalog()}


# ---------------------------------------------------------------- understand

def act_analyze_profile(ctx: Ctx) -> Result:
    """Gemini: what can this person do (mapped to the skills catalog), how many hours, which roles."""
    cat = _catalog()
    prompt = f"""A person wrote this about themselves because they want work on real projects:
<<<
{ctx.effective_brief}
>>>
Skills catalog (use ONLY these ids): {json.dumps({k: v["label"] for k, v in cat.items()}, ensure_ascii=False)}
Return JSON:
{{
 "display_name": "first name if they gave one, else \\"\\"",
 "summary": "Arabic, 1-2 sentences about what they can do",
 "background": "Arabic, e.g. خريج هندسة برمجيات / طالب سنة ثالثة / تعلّم ذاتي",
 "skills": [{{"skill_id": "catalog id", "level": 1-5, "said": "the words they used"}}],
 "roles": ["frontend|backend|mobile|data|ai|design|devops|qa"],
 "hours_per_week": integer or null,
 "is_complete": true|false,
 "missing": ["Arabic"]
}}
Level: 1 just started, 3 built something real, 5 professional. Be conservative; do not invent skills they did
not mention. is_complete=false only if you cannot find ANY concrete skill, or they give no idea of availability
AND no skill. Weekly hours unknown is NOT a reason (assume 10)."""

    def validate(d):
        if not isinstance(d, dict) or not isinstance(d.get("skills"), list):
            raise ValueError("skills list required")
        return d
    p = generate_json(prompt, system="You are Rlly's talent analyst. Reply with JSON only.",
                      run_id=ctx.run_id, operation="analyze_profile", validate=validate)
    seen, skills = set(), []
    for k in p["skills"]:
        if isinstance(k, dict) and k.get("skill_id") in cat and k["skill_id"] not in seen:
            seen.add(k["skill_id"])
            skills.append({"skill_id": k["skill_id"], "label": cat[k["skill_id"]]["label_ar"] or cat[k["skill_id"]]["label"],
                           "level": _clamp(k.get("level"), 1, 5, 2), "said": str(k.get("said", ""))[:80]})
    p["skills"] = skills
    p["roles"] = [r for r in p.get("roles", []) if r in ROLES] or sorted({cat[s["skill_id"]]["role"] for s in skills
                                                                        if cat[s["skill_id"]]["role"] in ROLES})
    p["hours_per_week"] = _clamp(p.get("hours_per_week"), 4, 30, 10)
    p["display_name"] = str(p.get("display_name") or "").strip()[:30]
    ctx.state["profile"] = p
    obs = None
    answered = any(c.get("answer") for c in ctx.state.get("clarifications", []))
    if not skills and not answered and "ask_person" not in pending_actions(ctx.run_id):
        obs = "لم يُفهم أي مهارة محددة من كلام الشخص؛ " + "، ".join(p.get("missing") or []) + ". اسأله قبل المتابعة."
    if not skills and answered:
        raise ActionError("لم نستطع تحديد مهارات تقنية من الوصف حتى بعد الإجابة. جرّب كتابة ما بنيته أو تعلّمته بأمثلة.")
    head = (f"فهمنا {_n(len(skills), 'مهارة')}: " + "، ".join(s["label"] for s in skills[:5])
            + f" · {_n(p['hours_per_week'], 'ساعة')} أسبوعيًا") if skills else "لم تتضح المهارات بعد"
    return Result({"skills": skills, "roles": p["roles"], "hours_per_week": p["hours_per_week"]}, obs, headline=head)


def act_ask_person(ctx: Ctx) -> Result:
    """Gemini asks the person up to 3 short questions in their own dialect, then the run pauses."""
    if (ctx.state.get("profile") or {}).get("skills"):
        return Result({"skipped": True}, headline="كلامك كان واضحًا؛ لا داعي للسؤال")
    missing = (ctx.state.get("profile") or {}).get("missing") or []
    prompt = f"""This person wants work but their description is too vague to place them: {json.dumps(missing, ensure_ascii=False)}
<<<
{ctx.effective_brief}
>>>
Write at most 3 short, friendly questions in the SAME language and dialect they used (Jordanian/Gulf dialect if they
used it, English if English): what they have built or studied, which tools they use, how many hours a week.
Return JSON: {{"questions": ["..."], "why": "Arabic"}}"""

    def validate(d):
        qs = d.get("questions") if isinstance(d, dict) else None
        if not qs or not all(isinstance(q, str) for q in qs):
            raise ValueError("questions must be a list of strings")
        d["questions"] = qs[:3]
        return d
    q = generate_json(prompt, system="You are Rlly's talent analyst. Reply with JSON only.",
                      run_id=ctx.run_id, operation="ask_person", validate=validate)
    ctx.state.setdefault("clarifications", []).append({"questions": q["questions"], "why": q.get("why", "")})
    audit.log(ctx.run_id, "agent", "clarification_requested", {"questions": q["questions"]})
    return Result({"questions": q["questions"], "why": q.get("why", "")}, pause="clarification",
                  headline="بانتظار إجابتك على سؤال قصير")


# ---------------------------------------------------------------- verify (live GitHub)

def verify_claims(profile: dict, ev: dict, run_id: str | None = None) -> dict:
    """Decide, per claimed skill, whether the public repositories back it up. Language evidence is computed in
    code; framework/tool evidence comes from Gemini but only counts when it cites a repository that really exists
    in the data read from GitHub and that the person has commits in."""
    cat = _catalog()
    repos = {r["name"]: r for r in ev["repos"]}
    own = {n: r for n, r in repos.items() if r["own_commits"] > 0}
    by_lang: dict[str, list[dict]] = {}
    for r in own.values():
        for lang, size in r["languages"].items():
            if size >= MIN_LANGUAGE_BYTES:
                for sk in LANGUAGE_SKILLS.get(lang, []):
                    by_lang.setdefault(sk, []).append({"repo": r["name"], "url": r["url"], "lang": lang, "bytes": size,
                                                       "commits": r["own_commits"]})
    llm = {}
    if own:
        brief = [{"repo": r["name"], "description": r["description"], "topics": r["topics"],
                  "languages": list(r["languages"])[:6], "own_commits": r["own_commits"]} for r in own.values()]
        prompt = f"""Public repositories of a person (read live from GitHub): {json.dumps(brief, ensure_ascii=False)}
Claimed skills: {json.dumps([{"skill_id": s["skill_id"], "label": s["label"]} for s in profile["skills"]], ensure_ascii=False)}
Other catalog skills: {json.dumps({k: v["label"] for k, v in cat.items()}, ensure_ascii=False)}
For each claimed skill say whether a repository above shows it (by its name, description, topics or languages).
Also list up to 3 catalog skills clearly shown but NOT claimed. Cite the exact repo name. Never guess.
Return JSON: {{"claims": [{{"skill_id": "...", "verdict": "confirmed|not_found", "repo": "name or empty", "why": "Arabic, short"}}],
"extra": [{{"skill_id": "...", "repo": "...", "why": "Arabic"}}]}}"""
        try:
            d = generate_json(prompt, system="You are Rlly's evidence checker. Reply with JSON only.",
                              run_id=run_id, operation="verify_claims")
            llm = {c["skill_id"]: c for c in d.get("claims", []) if isinstance(c, dict) and c.get("skill_id")}
            extra_llm = [e for e in d.get("extra", []) if isinstance(e, dict)]
        except Exception:  # noqa: BLE001 — the language evidence alone still stands
            extra_llm = []
    else:
        extra_llm = []
    results = []
    for s in profile["skills"]:
        sk = s["skill_id"]
        if by_lang.get(sk):
            best = max(by_lang[sk], key=lambda x: x["bytes"])
            results.append({**s, "verdict": "confirmed", "method": "language", "repo": best["repo"], "url": best["url"],
                            "why": f"{best['lang']} في «{best['repo']}» ({best['bytes'] // 1000} ك.ب، {best['commits']} commit له)"})
            continue
        c = llm.get(sk) or {}
        repo = own.get(c.get("repo", ""))
        if sk in LANGUAGE_ONLY:
            # A programming language is proven by the code itself, never by a description: below the size
            # threshold it stays unconfirmed whatever the model says.
            results.append({**s, "verdict": "not_found", "method": "", "repo": "", "url": "",
                            "why": "لا يوجد كود كافٍ بهذه اللغة في مستودع له فيه مساهمات"})
            continue
        if c.get("verdict") == "confirmed" and repo:
            results.append({**s, "verdict": "confirmed", "method": "description", "repo": repo["name"],
                            "url": repo["url"], "why": str(c.get("why", ""))[:160]})
        else:
            note = "" if not c.get("repo") or repo else " (المستودع المذكور غير موجود في بياناته؛ رُفض الاستشهاد)"
            results.append({**s, "verdict": "not_found", "method": "", "repo": "", "url": "",
                            "why": (str(c.get("why", "")) or "لا يوجد مستودع عام يُظهرها")[:160] + note})
    claimed = {s["skill_id"] for s in profile["skills"]}
    extra = []
    for sk, items in by_lang.items():
        if sk not in claimed and sk in cat:
            best = max(items, key=lambda x: x["bytes"])
            extra.append({"skill_id": sk, "label": cat[sk]["label_ar"], "repo": best["repo"], "url": best["url"],
                          "why": f"{best['lang']} في «{best['repo']}»"})
    for e in extra_llm:
        if e.get("skill_id") in cat and e["skill_id"] not in claimed and e.get("repo") in own \
                and e["skill_id"] not in {x["skill_id"] for x in extra}:
            extra.append({"skill_id": e["skill_id"], "label": cat[e["skill_id"]]["label_ar"], "repo": e["repo"],
                          "url": own[e["repo"]]["url"], "why": str(e.get("why", ""))[:160]})
    return {"claims": results, "extra": extra[:5]}


def act_verify_github(ctx: Ctx) -> Result:
    """GitHub REST (live, public data only, with the person's consent): confirm or contradict each claimed skill."""
    user = ctx.state.get("github_user")
    if not user:
        return Result({"skipped": True}, headline="لم يُعطَ حساب GitHub؛ تبقى المهارات مصرّحًا بها فقط")
    if not ctx.state.get("consent"):
        return Result({"skipped": True}, headline="لم تُعطَ الموافقة على قراءة GitHub؛ لم نقرأ شيئًا")
    try:
        ev = github.public_evidence(ctx.run_id, user)
    except GitHubError as e:
        ctx.state["github"] = {"error": str(e), "username": user}
        return Result({"error": str(e)}, headline=f"تعذّر التحقق من GitHub: {e}")
    res = verify_claims(ctx.state["profile"], ev, ctx.run_id)
    ctx.state["github"] = {**ev, **res}
    ok = [c for c in res["claims"] if c["verdict"] == "confirmed"]
    no = [c for c in res["claims"] if c["verdict"] != "confirmed"]
    audit.log(ctx.run_id, "agent", "github_evidence_read",
              {"username": user, "repos_read": len(ev["repos"]), "confirmed": [c["skill_id"] for c in ok],
               "not_found": [c["skill_id"] for c in no]})
    head = f"قرأ الوكيل {len(ev['repos'])} مستودعات له: تأكدت {len(ok)} من {_n(len(res['claims']), 'مهارة')}"
    if res["extra"]:
        head += f"، ووجد {len(res['extra'])} لم يذكرها"
    return Result({"confirmed": [c["label"] for c in ok], "not_found": [c["label"] for c in no],
                   "repos_read": len(ev["repos"])}, headline=head)


# ---------------------------------------------------------------- pool & matching

def act_add_to_pool(ctx: Ctx) -> Result:
    """SQLite: register the person with evidence-weighted skills; every future company brief now considers them."""
    p = ctx.state["profile"]
    gh = ctx.state.get("github") or {}
    verdict = {c["skill_id"]: c for c in gh.get("claims", [])}
    skills = []
    for s in p["skills"]:
        c = verdict.get(s["skill_id"])
        if c and c["verdict"] == "confirmed":
            skills.append({"skill_id": s["skill_id"], "level": s["level"], "evidence": "repo", "evidence_ref": c["url"]})
        else:
            skills.append({"skill_id": s["skill_id"], "level": s["level"], "evidence": "declared",
                           "evidence_ref": "مصرّح به في طلب الانضمام"})
    for e in gh.get("extra", []):
        skills.append({"skill_id": e["skill_id"], "level": 2, "evidence": "repo", "evidence_ref": e["url"]})
    sid = person_id(ctx.run_id)
    name = p.get("display_name") or f"منضم {sid}"
    store.upsert_person(sid, name, p.get("background") or "منضم من بوابة الأفراد", p["roles"], p["hours_per_week"], skills)
    ctx.state["person_id"] = sid
    ctx.state["pool_skills"] = skills
    audit.log(ctx.run_id, "agent", "added_to_pool", {"id": sid, "skills": len(skills),
                                                     "evidence_repo": sum(1 for s in skills if s["evidence"] == "repo")})
    strong = sum(1 for s in skills if s["evidence"] == "repo")
    return Result({"id": sid, "skills": len(skills)},
                  headline=f"انضم لمجمّع المواهب بـ {_n(len(skills), 'مهارة')} ({strong} موثّقة بالكود)")


def _project_runs() -> list[dict]:
    with store.connect() as c:
        ids = [r["id"] for r in c.execute("SELECT id FROM runs ORDER BY created_at DESC LIMIT 200")]
    out = []
    for rid in ids:
        r = store.get_run(rid)
        st = r["state"] if r else {}
        if st.get("kind", "project") == "project" and st.get("skills"):
            out.append(r)
    return out


def act_match_open_projects(ctx: Ctx) -> Result:
    """SQLite + matcher: running projects (repository created) where this person closes a skill gap or fills a
    seat. The same scoring as team selection, so the reason is explainable."""
    sid = ctx.state["person_id"]
    me = next((s for s in store.load_students() if s["id"] == sid), None)
    if not me:
        raise ActionError("لم يُسجَّل الشخص في المجمّع.")
    matches = []
    for r in _project_runs():
        st = r["state"]
        if r["status"] != "done" or not st.get("repo") or st.get("acceptance"):
            continue
        needs = [matching.Need(s["skill_id"], s["importance"], s["label"]) for s in st["skills"]]
        team = st.get("team", {}).get("team", [])
        joined = {j["id"] for j in st.get("joined_members", [])}
        if sid in joined:
            continue
        covered_by_team = {c["skill_id"] for m in team for c in m["covers"]}
        prep = set((st.get("workshop") or {}).get("skills", []))
        gaps = [n for n in needs if n.importance == "critical" and (n.skill_id not in covered_by_team or n.skill_id in prep)]
        mine = [n for n in needs if matching.skill_score(me, n.skill_id) >= matching.COVER_THRESHOLD]
        closes = [n for n in gaps if n in mine]
        seats = max(0, st["requirements"].get("team_size", 0) - len(team) - len(joined))
        if not closes and not (seats and len(mine) >= 2):
            continue
        ev = {k["skill_id"]: k for k in ctx.state.get("pool_skills", [])}
        matches.append({
            "run_id": r["id"], "title": st["requirements"].get("project_title", ""),
            "repo": st["repo"].get("full_name"), "repo_url": st["repo"].get("html_url"),
            "closes": [{"skill_id": n.skill_id, "label": n.label,
                        "evidence": ev.get(n.skill_id, {}).get("evidence", "declared")} for n in closes],
            "also": [n.label for n in mine if n not in closes][:4], "seats": seats,
            "hours_needed": st["requirements"].get("hours_per_week"), "hours": me["available_hours"],
            "score": round(sum(3 if ev.get(n.skill_id, {}).get("evidence") == "repo" else 2 for n in closes)
                           + 0.5 * len(mine), 2)})
    matches.sort(key=lambda m: -m["score"])
    ctx.state["matches"] = matches[:3]
    if matches:
        m = matches[0]
        what = "، ".join(c["label"] for c in m["closes"]) or "مقعد شاغر"
        obs = (f"وُجد مشروع جارٍ يحتاجه: «{m['title']}» ينقصه {what}، وهو يغطيها. "
               "اقترح ضمّه بموافقة صاحب المشروع، ثم أبلغ فريق المشروع على GitHub، ثم أبلغه بالبريد.")
        head = f"وجد الوكيل {len(matches)} مشروع يحتاجه؛ الأنسب «{m['title']}» لأنه يسدّ: {what}"
    else:
        obs = ("لا يوجد مشروع جارٍ يحتاج مهاراته الآن. بقي في المجمّع وسيُرشَّح تلقائيًا مع أول وصف شركة مناسب؛ "
               "حدّد له الفجوة المطلوبة في السوق وطريق سدّها ثم أبلغه.")
        head = "لا يوجد مشروع جارٍ يحتاجه الآن؛ بقي في المجمّع للمطابقة التلقائية"
    return Result({"matches": [{"title": x["title"], "closes": [c["label"] for c in x["closes"]]} for x in matches[:3]]},
                  obs, headline=head)


_BRIEF_DEMAND: dict[str, int] | None = None


def _brief_demand() -> dict[str, int]:
    """How many company briefs in the platform's sample set mention each skill (by its catalog aliases)."""
    global _BRIEF_DEMAND
    if _BRIEF_DEMAND is None:
        import re
        from .config import DATA_DIR
        texts = [json.loads(p.read_text(encoding="utf-8")).get("text", "").lower()
                 for p in sorted((DATA_DIR / "briefs").glob("*.json"))]
        out = {}
        for c in store.skill_catalog():
            words = [w.strip().lower() for w in (c.get("aliases") or "").split("|") if len(w.strip()) > 2]
            words += [c["label"].lower()]
            n = sum(1 for t in texts if any(re.search(r"(?<![\w])" + re.escape(w) + r"(?![\w])", t) for w in words))
            if n:
                out[c["skill_id"]] = n
        _BRIEF_DEMAND = out
    return _BRIEF_DEMAND


def demand(exclude_skills: set[str]) -> list[dict]:
    """Skills companies on the platform asked for, weighted by how scarce they are in the pool."""
    cat = _catalog()
    asked: dict[str, int] = dict(_brief_demand())
    for r in _project_runs():
        for s in r["state"].get("skills", []):
            asked[s["skill_id"]] = asked.get(s["skill_id"], 0) + (2 if s["importance"] == "critical" else 1)
    holders: dict[str, int] = {}
    for st in store.load_students():
        for k in st["skills"].values():
            if matching.skill_score(st, k["skill_id"]) >= matching.COVER_THRESHOLD:
                holders[k["skill_id"]] = holders.get(k["skill_id"], 0) + 1
    rows = []
    for sk, c in cat.items():
        if sk in exclude_skills:
            continue
        rows.append({"skill_id": sk, "label": c["label_ar"] or c["label"], "label_en": c["label"], "asked": asked.get(sk, 0), "holders": holders.get(sk, 0),
                     "score": asked.get(sk, 0) * 3 + 10 / (1 + holders.get(sk, 0))})
    rows.sort(key=lambda r: -r["score"])
    return rows


def act_learning_path(ctx: Ctx) -> Result:
    """Gemini + SQLite: the exact skills the market on the platform needs and the pool lacks, close to what this
    person already does, and the shortest path to them."""
    p = ctx.state["profile"]
    have = {s["skill_id"] for s in p["skills"]}
    cat = _catalog()
    roles = set(p["roles"])
    near = [d for d in demand(have) if cat[d["skill_id"]]["role"] in roles] or demand(have)
    top = near[:6]
    prompt = f"""A person who wants work on small-business projects can do: {json.dumps([s['label'] for s in p['skills']], ensure_ascii=False)}
({p.get('background', '')}, {p['hours_per_week']} h/week).
Skills that companies on the platform ask for and the talent pool lacks (asked = demand count, holders = people who
have it): {json.dumps(top, ensure_ascii=False)}
Pick the 1-2 skills from that list that are closest to what this person already does, and write a short plan.
Write it in the same language/dialect as their own text:
<<<
{ctx.brief[:600]}
>>>
Return JSON: {{"skills": ["skill_id"], "why": "one sentence", "steps": [{{"week": 1, "do": "concrete task, e.g. build X and push it to GitHub"}}],
"then": "one sentence: what happens when they push it (the agent re-checks GitHub and matches them)"}}"""

    def validate(d):
        if not isinstance(d, dict) or not isinstance(d.get("steps"), list):
            raise ValueError("steps required")
        d["skills"] = [s for s in d.get("skills", []) if s in cat][:2] or [top[0]["skill_id"]]
        return d
    lp = generate_json(prompt, system="You are Rlly's career coach. Reply with JSON only.",
                       run_id=ctx.run_id, operation="learning_path", validate=validate)
    lp["skill_labels"] = [cat[s]["label_ar"] or cat[s]["label"] for s in lp["skills"]]
    lp["market"] = [d for d in top if d["skill_id"] in lp["skills"]]
    ctx.state["learning_path"] = lp
    return Result({"gap": lp["skill_labels"]}, headline="الفجوة التي لو سدّها يدخل مشاريع: " + "، ".join(lp["skill_labels"]))


# ---------------------------------------------------------------- placement (checkpoint) and delivery

def act_approve_placement(ctx: Ctx) -> Result:
    """Human checkpoint: the owner of the matched project approves adding this person."""
    if not ctx.state.get("matches"):
        return Result({"skipped": True}, headline="لا يوجد مشروع مطابق؛ لا حاجة لموافقة")
    m = ctx.state["matches"][0]
    return Result({"waiting": True, "project": m["title"]}, pause="approval",
                  headline=f"بانتظار موافقة صاحب مشروع «{m['title']}» على ضمّه")


def act_notify_project(ctx: Ctx) -> Result:
    """GitHub REST: open an issue in the matched project's real repository introducing the new member."""
    appr = ctx.state.get("approval") or {}
    if appr.get("decision") != "approve":
        raise ActionError("لا توجد موافقة على الضم.")
    m = ctx.state["matches"][0]
    p, gh = ctx.state["profile"], ctx.state.get("github") or {}
    name = p.get("display_name") or f"منضم جديد ({ctx.state['person_id']})"
    lines = [f"انضم **{name}** ({ctx.state['person_id']}) إلى الفريق بموافقة {appr.get('by')}.", "",
             "**الفجوة التي يسدّها:** " + ("، ".join(c["label"] for c in m["closes"]) or "مقعد شاغر"), ""]
    confirmed = [c for c in gh.get("claims", []) if c["verdict"] == "confirmed"]
    if confirmed:
        lines += ["**الدليل (قرأه الوكيل من GitHub العام بموافقته):**"]
        lines += [f"- {c['label']}: {c['why']} — {c['url']}" for c in confirmed[:5]]
    lines += ["", "_أُنشئت هذه المهمة تلقائيًا من وكيل Rlly بعد موافقة صاحب المشروع._"]
    user = ctx.state.get("github_user") if confirmed else None
    invited = False
    if user:
        try:
            invited = github.invite_collaborator(ctx.run_id, m["repo"], user)
        except GitHubError:
            invited = False
    try:
        issue = github.create_issue(ctx.run_id, m["repo"], f"عضو جديد: {name} يسدّ {', '.join(c['label'] for c in m['closes'])[:60]}",
                                    "\n".join(lines), None, [], assignees=[user] if user else None)
    except GitHubError as e:
        raise ActionError(str(e)) from e
    ctx.state["placement_github"] = {"user": user, "invited": invited, "assigned": bool(issue.get("assignees"))}
    ctx.state["placement_issue"] = {"number": issue.get("number"), "html_url": issue.get("html_url")}
    # The project run remembers who joined it (shown on its result page; used to avoid double placement).
    target = store.get_run(m["run_id"])
    if target:
        tst = target["state"]
        tst.setdefault("joined_members", []).append({"id": ctx.state["person_id"], "name": name,
                                                     "closes": [c["label"] for c in m["closes"]],
                                                     "closes_ids": [c["skill_id"] for c in m["closes"]],
                                                     "issue": issue.get("html_url"), "via_run": ctx.run_id,
                                                     "ts": store.now_iso()})
        crit = [k["skill_id"] for k in tst.get("skills", []) if k["importance"] == "critical"]
        prep = set((tst.get("workshop") or {}).get("skills", []))
        have = {c["skill_id"] for mb in tst.get("team", {}).get("team", []) for c in mb["covers"]} - prep
        have |= {x for j in tst["joined_members"] for x in j.get("closes_ids", [])}
        if crit:
            tst["coverage_after_join"] = round(100 * sum(1 for k in crit if k in have) / len(crit), 1)
        store.update_run(m["run_id"], state=tst)
        audit.log(m["run_id"], "agent", "member_joined", {"id": ctx.state["person_id"], "via_run": ctx.run_id})
    extra = ""
    if user:
        extra = (" ودُعي حسابه على GitHub للمستودع" if invited else "") + \
                ("، والمهمة مُسندة لحسابه" if issue.get("assignees") else "")
    return Result({"issue": issue.get("html_url"), "github": ctx.state["placement_github"]},
                  headline=f"فُتحت مهمة تعريفية في مستودع المشروع: #{issue.get('number')}{extra}")


def act_send_person_email(ctx: Ctx) -> Result:
    """SMTP: tell the person the outcome (routed to the test inbox; nobody real is e-mailed in the demo)."""
    mail = emails.person_outcome(ctx.state)
    try:
        res = mailer.send_batch(ctx.run_id, [{"tag": ctx.state.get("person_id", "person"), "to_name":
                                              ctx.state.get("profile", {}).get("display_name") or "المتقدّم", **mail}])
    except MailError as e:
        raise ActionError(str(e)) from e
    ctx.state["person_email"] = res[0]
    if not res[0]["ok"]:
        raise ActionError(f"تعذّر إرسال البريد: {res[0]['status']}")
    return Result({"email": res[0]}, headline="أُرسلت له النتيجة بالبريد")


PERSON_ACTIONS = {
    "analyze_profile": act_analyze_profile, "ask_person": act_ask_person, "verify_github": act_verify_github,
    "add_to_pool": act_add_to_pool, "match_open_projects": act_match_open_projects,
    "learning_path": act_learning_path, "approve_placement": act_approve_placement,
    "notify_project": act_notify_project, "send_person_email": act_send_person_email,
}
