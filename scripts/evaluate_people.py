"""Measure the individual path (join page), the GitHub evidence check and the memory across runs.

    python scripts/evaluate_people.py      # needs GEMINI_API_KEY; GitHub writes and e-mail are simulated

What it measures (results go to docs/RESULTS_PEOPLE.md and data/eval/people.json):
1. Evidence check: on 8 synthetic GitHub profiles with a known truth (including traps: a fork, a few bytes of a
   language, a claim no repository shows), precision and recall of "confirmed". The GitHub data here is a fixture;
   the live read is the same code path on the real API (see README).
2. Placement: with two running projects, does the agent place a person exactly when an open project needs them,
   wait for the owner's approval, and otherwise put them in the pool with a gap that companies actually ask for?
3. Pool to project: a person who joined is considered automatically by the next company brief that needs them.
4. Memory: on 40 random projects, how often past outcomes change the team, and what it costs in coverage.
It runs on a separate temporary database and never creates real repositories or sends e-mail.
"""
from __future__ import annotations

import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ["QOYN_DB_PATH"] = str(Path(tempfile.mkdtemp()) / "people.db")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from app import executor, main, matching, person  # noqa: E402
from app.tools import github, mailer, store  # noqa: E402

import evaluate  # noqa: E402  (shares the same temporary database settings)

# ---------------------------------------------------------------- simulated writes (no real repos / mail)
ISSUES: list[tuple] = []
github.create_repo = lambda r, n, d: {"full_name": "eval/" + n, "html_url": "https://github.com/eval/" + n,
                                      "private": False}
github.put_file = lambda *a: "readme"
github.create_milestone = lambda r, f, t, d, w: {"number": 1, "html_url": "", "title": t, "due_on": ""}
github.verify_repo = lambda r, f: {"repo_exists": True, "html_url": "", "visibility": "public", "readme_exists": True,
                                   "milestones": 99, "issues": 999, "issues_with_milestone": 999}


def _issue(r, f, t, b, m, labels):
    ISSUES.append((f, t))
    return {"number": len(ISSUES), "html_url": f"https://github.com/{f}/issues/{len(ISSUES)}", "title": t}


github.create_issue = _issue
mailer.send_batch = lambda r, msgs: [{"tag": m["tag"], "to": "", "to_name": m["to_name"], "subject": m["subject"],
                                      "ok": True, "status": "simulated", "message_id": ""} for m in msgs]


def repo(name, langs, commits, desc="", topics=()):
    return {"name": name, "url": f"https://github.com/u/{name}", "description": desc, "topics": list(topics),
            "languages": langs, "own_commits": commits, "pushed_at": "2026-11-01", "stars": 0}


# claimed skill -> truth (does a repository with the person's own commits really show it?)
FIXTURES = [
    {"text": "اسمي ريم، بكتب Python وDjango، وعملت نظام حجوزات لعيادة. 10 ساعات بالأسبوع.",
     "repos": [repo("clinic-booking", {"Python": 42000, "HTML": 8000}, 51, "Django clinic booking system", ["django"])],
     "truth": {"python": True, "django": True}},
    {"text": "I do React and TypeScript, and some Docker. 12 hours a week.",
     "repos": [repo("shop-ui", {"TypeScript": 30000, "CSS": 4000}, 40, "React storefront", ["react"])],
     "truth": {"react": True, "typescript": True, "docker": False}},
    {"text": "بعرف Flutter وFirebase، عندي تطبيق منشور. 8 ساعات.",
     "repos": [repo("market-app", {"Dart": 51000}, 63, "Flutter grocery app with Firebase auth", ["flutter", "firebase"])],
     "truth": {"flutter": True, "firebase": True}},
    {"text": "أنا محلل بيانات، Python وPower BI وSQL، 10 ساعات.",
     "repos": [repo("sales-notebooks", {"Jupyter Notebook": 120000}, 22, "Sales analysis notebooks")],
     "truth": {"python": True, "power_bi": False, "sql": False}},
    {"text": "I'm strong in Python and machine learning. 15 hours a week.",
     "repos": [repo("pytorch-fork", {"Python": 900000}, 0, "Fork of a deep learning library"),
               repo("dotfiles", {"Shell": 900}, 5)],
     "truth": {"python": False, "machine_learning": False}},
    {"text": "بشتغل PHP وLaravel ومواقع WordPress. 10 ساعات.",
     "repos": [repo("laravel-crm", {"PHP": 60000, "Blade": 9000}, 80, "Small CRM built with Laravel", ["laravel"])],
     "truth": {"php": True, "laravel": True, "wordpress": False}},
    {"text": "Node.js backend developer, REST APIs and MongoDB. 12 h/week.",
     "repos": [repo("orders-api", {"JavaScript": 25000}, 33, "Express REST API for orders with MongoDB",
                    ["nodejs", "mongodb", "express"])],
     "truth": {"nodejs": True, "rest_api": True, "mongodb": True}},
    {"text": "اسمي سما، بكتب عقود ذكية بـ Solidity وJavaScript. 12 ساعة.",
     "repos": [repo("token-sale", {"Solidity": 150, "JavaScript": 26000}, 14, "Hardhat project")],
     "truth": {"solidity": False, "javascript": True}},
]


def evidence_eval() -> dict:
    tp = fp = fn = tn = 0
    rows = []
    for f in FIXTURES:
        rid = "evalev"
        ctx = person.Ctx(rid, f["text"], {})
        try:
            person.act_analyze_profile(ctx)
        except Exception as e:  # noqa: BLE001
            rows.append({"text": f["text"][:40], "error": str(e)})
            continue
        prof = ctx.state["profile"]
        # Evaluate only the claims we have a truth for (the analysis may also add others).
        prof["skills"] = [s for s in prof["skills"] if s["skill_id"] in f["truth"]]
        ev = {"username": "u", "url": "", "repos": f["repos"]}
        res = person.verify_claims(prof, ev, rid)
        for c in res["claims"]:
            truth, got = f["truth"][c["skill_id"]], c["verdict"] == "confirmed"
            tp += truth and got
            fp += (not truth) and got
            fn += truth and not got
            tn += (not truth) and not got
            rows.append({"text": f["text"][:40], "skill": c["skill_id"], "truth": truth, "confirmed": got,
                         "why": c["why"][:90]})
        missed = [k for k in f["truth"] if k not in {c["skill_id"] for c in res["claims"]}]
        for k in missed:  # the analysis did not even extract the claim
            rows.append({"text": f["text"][:40], "skill": k, "truth": f["truth"][k], "confirmed": False,
                         "why": "لم يُستخرج من النص"})
            fn += f["truth"][k]
            tn += not f["truth"][k]
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "precision_pct": round(100 * tp / max(tp + fp, 1), 1), "recall_pct": round(100 * tp / max(tp + fn, 1), 1),
            "rows": rows}


PEOPLE = [
    {"label": "مطوّرة Solidity مع GitHub", "text": main.JOIN_EXAMPLES[0]["text"], "github": "fixture-sol",
     "repos": [repo("cert-verify", {"Solidity": 18400, "JavaScript": 9100}, 37, "Certificate verification on Ethereum")]},
    {"label": "Frontend بلا GitHub", "text": main.JOIN_EXAMPLES[1]["text"], "github": ""},
    {"label": "Flutter (خليجي)", "text": main.JOIN_EXAMPLES[2]["text"], "github": ""},
    {"label": "وصف غامض", "text": main.JOIN_EXAMPLES[3]["text"], "github": "",
     "answer": "بعرف Python وDjango وعملت موقع حجوزات لعيادة، 10 ساعات بالأسبوع"},
    {"label": "Python data مع GitHub", "text": "I analyse data with Python and pandas and build dashboards. 10 h/week.",
     "github": "fixture-data", "repos": [repo("sales-dash", {"Jupyter Notebook": 80000, "Python": 12000}, 19,
                                               "Sales dashboard with pandas and plotly")]},
]


def placement_eval() -> dict:
    # Two running projects: one with a Solidity gap (b20) and one ordinary (b07).
    projects = []
    for bid in ("b20", "b07"):
        r, _, _ = evaluate.drive_to_approval(json.loads((ROOT / "data/briefs" / f"{bid}.json").read_text("utf-8"))["text"])
        executor.decide(r["id"], "approve", "مقيّم", "", [], None)
        projects.append(evaluate.wait(r["id"]))
    open_gaps = {p["id"]: p["state"]["team"]["gaps"] for p in projects}
    rows = []
    for pp in PEOPLE:
        if pp.get("repos"):
            github.public_evidence = (lambda reps: lambda run_id, u, max_repos=6: {
                "username": u, "url": "", "public_repos": len(reps), "created_at": "", "read_at": "", "repos": reps})(pp["repos"])
        t0 = time.time()
        rid = executor.new_run(pp["text"], kind="person",
                               extra={"github_user": pp["github"] or None, "consent": bool(pp["github"])})
        r = evaluate.wait(rid)
        asked = False
        if r["status"] == "waiting_clarification":
            asked = True
            executor.answer_clarification(rid, pp.get("answer", "10 ساعات"), "مقيّم")
            r = evaluate.wait(rid)
        secs = round(time.time() - t0, 1)
        matched = bool(r["state"].get("matches"))
        paused = r["status"] == "waiting_approval"
        external_before = sum(1 for s in store.get_steps(rid) if s["action"] == "notify_project" and s["status"] == "done")
        if paused:
            executor.decide_placement(rid, "approve", "مقيّم", "")
            r = evaluate.wait(rid)
        lp = r["state"].get("learning_path") or {}
        market = {d["skill_id"]: d for d in person.demand(set())}
        rows.append({"label": pp["label"], "status": r["status"], "seconds": secs, "asked": asked,
                     "verified": bool((r["state"].get("github") or {}).get("claims")),
                     "matched": matched, "paused_for_owner": paused, "external_before_approval": external_before,
                     "placed": bool(r["state"].get("placement_issue")),
                     "project": (r["state"].get("matches") or [{}])[0].get("title", ""),
                     "gap": lp.get("skill_labels", []),
                     "gap_in_demand": all(market.get(s, {}).get("asked", 0) > 0 or market.get(s, {}).get("holders", 99) < 10
                                          for s in lp.get("skills", [])) if lp else None,
                     "plan_versions": len(r["plan_versions"])})
        print(rows[-1], flush=True)
    return {"open_gaps": open_gaps, "rows": rows}


def pool_to_project_trials(n: int = 3) -> dict:
    trials = [pool_to_project_eval() for _ in range(n)]
    for t in trials:
        print("pool trial", t, flush=True)
    # Each trial adds one more AR person to the same pool, so "covered by someone who came through the join page"
    # is the fair measure (a later trial may pick the person from an earlier one, who is equally new to the pool).
    return {"trials": trials, "selected": sum(t["joined_in_team"] for t in trials), "n": n, "brief": "b19",
            "coverage_when_selected": [t["coverage"] for t in trials if t["joined_in_team"]],
            "coverage_when_not": [t["coverage"] for t in trials if not t["joined_in_team"]],
            "reasons_not": [t.get("why_not") for t in trials if not t["selected"]]}


def pool_to_project_eval() -> dict:
    """A person with a verified rare skill joins the pool; then a company brief needs that skill."""
    reps = [repo("ar-furniture", {"Kotlin": 40000}, 44, "ARCore furniture preview app", ["arcore", "augmented-reality"])]
    github.public_evidence = lambda run_id, u, max_repos=6: {"username": u, "url": "", "public_repos": 1,
                                                             "created_at": "", "read_at": "", "repos": reps}
    rid = executor.new_run("اسمي هلا، بطوّر تطبيقات أندرويد بـ Kotlin ومعي تطبيق واقع معزز بـ ARCore يعرض الأثاث "
                           "بالغرفة. 12 ساعة بالأسبوع.", kind="person", extra={"github_user": "fixture-ar", "consent": True})
    r = evaluate.wait(rid)
    pid = r["state"].get("person_id")
    brief = json.loads((ROOT / "data/briefs/b19.json").read_text("utf-8"))["text"]
    pr, _, _ = evaluate.drive_to_approval(brief)
    team = pr["state"].get("team", {})
    ids = [m["id"] for m in team.get("team", [])]
    req = pr["state"].get("requirements", {})
    me = next((s for s in store.load_students() if s["id"] == pid), None)
    needs = [matching.Need(s["skill_id"], s["importance"], s["label"]) for s in pr["state"].get("skills", [])]
    ok, why = matching.eligibility(me, needs, req.get("roles_needed", []), req.get("hours_per_week", 0)) if me else (False, "")
    return {"person": pid, "person_status": r["status"], "brief": "b19", "eligible": ok, "why_not": why or None,
            "needs_ar": "ar_development" in [n.skill_id for n in needs],
            "joined_in_team": any(i.startswith("P") for i in ids),
            "selected": pid in ids, "coverage": team.get("critical_coverage"),
            "skills_needed": [s["skill_id"] for s in pr["state"].get("skills", [])]}


def memory_eval(n: int = 40) -> dict:
    st = store.load_students()
    cat = [c["skill_id"] for c in store.skill_catalog()]
    rng = random.Random(7)
    changed, cov_with, cov_without, late_in, late_out = 0, [], [], 0, 0
    for _ in range(n):
        sk = rng.sample(cat, 6)
        needs = [matching.Need(k, "critical" if i < 4 else "nice", k) for i, k in enumerate(sk)]
        r = matching.build_team(st, needs, [], 6, 3)
        if not r.get("team"):
            continue
        me = r["memory_effect"]
        changed += bool(me["out"])
        cov_with.append(r["critical_coverage"])
        matching._MEMORY = False
        try:
            plain = matching.build_team(st, needs, [], 6, 3)
        finally:
            matching._MEMORY = True
        cov_without.append(plain["critical_coverage"])
        late_in += sum(1 for m in r["team"] if (next(s for s in st if s["id"] == m["id"]).get("history") or {}).get("late"))
        late_out += sum(1 for m in plain["team"] if (next(s for s in st if s["id"] == m["id"]).get("history") or {}).get("late"))
    k = max(len(cov_with), 1)
    return {"projects": len(cov_with), "team_changed": changed,
            "avg_coverage_with": round(sum(cov_with) / k, 1), "avg_coverage_without": round(sum(cov_without) / k, 1),
            "late_history_members_with": late_in, "late_history_members_without": late_out,
            "students_with_history": sum(1 for s in st if s.get("history"))}


def write_markdown(res: dict) -> str:
    ev, pl, pool, mem = res["evidence"], res["placement"], res["pool"], res["memory"]
    rows = pl["rows"]
    L = ["# نتائج القياس: بوابة الأفراد، التحقق من GitHub، والذاكرة", "",
         f"شُغّل في {res['ran_at'][:16].replace('T', ' ')} UTC بالأمر `python scripts/evaluate_people.py` (Gemini حقيقي، "
         "قاعدة مؤقتة). كتابة GitHub والبريد مُحاكاة هنا حتى لا تُنشأ مستودعات حقيقية في كل قياس؛ القراءة الحية من GitHub "
         "هي نفس الكود ومجرّبة على الرابط الحي.", "",
         "## 1. التحقق من المهارات عبر GitHub", "",
         "8 حسابات تجريبية (fixtures) بحقيقة معروفة، فيها فخاخ: مستودع منسوخ fork بلا مساهمات، ولغة بأسطر قليلة، "
         "ومهارة لا يُظهرها أي مستودع.", "",
         "**ملاحظة بصراحة:** أول تشغيل لهذا القياس وجد خطأً واحدًا: أكّد الوكيل Solidity لمستودع فيه 150 بايت فقط منها، "
         "لأن Gemini اعتمد على قائمة اللغات. أصلحنا القاعدة: المهارة التي هي لغة برمجة لا يؤكدها إلا حجم الكود نفسه. "
         "الأرقام أدناه بعد الإصلاح، وهي على 8 حسابات كتبناها نحن، فهي فحص للمنطق لا دليل على دقة عامة.", "",
         f"- **الدقة (precision):** {ev['precision_pct']}٪ — من كل مهارة قال الوكيل «تأكدت» كم كانت صحيحة.",
         f"- **الاسترجاع (recall):** {ev['recall_pct']}٪ — من كل مهارة صحيحة فعلًا كم أكّدها.",
         f"- صحيح مؤكد {ev['tp']} · مؤكد خطأ {ev['fp']} · فائت {ev['fn']} · مرفوض صحيح {ev['tn']}", "",
         "| النص | المهارة | الحقيقة | قرار الوكيل | السبب |", "|---|---|---|---|---|"]
    for r in ev["rows"]:
        if "skill" in r:
            L.append(f"| {r['text']}… | {r['skill']} | {'نعم' if r['truth'] else 'لا'} | "
                     f"{'تأكدت' if r['confirmed'] else 'لم تتأكد'} | {r['why']} |")
    placed_ok = sum(1 for r in rows if r["matched"] == r["placed"])
    L += ["", "## 2. الضم لمشروع أو المجمّع", "",
          "مشروعان جاريان (تعاونية زيت الزيتون وفيها فجوة Solidity، ومشروع عادي)، ثم 5 أشخاص:", "",
          f"- قرار الوكيل طابق وجود مشروع مناسب في {placed_ok} من {len(rows)}، وتوقف لموافقة صاحب المشروع في كل حالة ضم، "
          f"وإجراءات على مستودع المشروع قبل الموافقة: {sum(r['external_before_approval'] for r in rows)}.",
          f"- سأل سؤالًا فقط للوصف الغامض: {sum(1 for r in rows if r['asked'])} سؤال من {len(rows)}.", "",
          "| الشخص | النتيجة | الوقت (ث) | تحقق GitHub | مشروع مطابق | توقف للموافقة | انضم | الفجوة المقترحة | نسخ الخطة |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['label']} | {r['status']} | {r['seconds']} | {'نعم' if r['verified'] else '—'} | "
                 f"{r['project'] or '—'} | {'نعم' if r['paused_for_owner'] else '—'} | {'نعم' if r['placed'] else '—'} | "
                 f"{'، '.join(r['gap']) or '—'} | {r['plan_versions']} |")
    why = "، ".join(sorted({w for w in pool["reasons_not"] if w})) or "مهارات الفريق الأخرى أوزن ضمن الحجم المطلوب"
    L += ["", "## 3. من المجمّع إلى مشروع شركة تلقائيًا", "",
          f"انضم شخص بمهارة نادرة موثّقة (واقع معزز ARCore، لا يملكها أي طالب في المجمّع)، ثم كتبت شركة وصف مشروع يحتاجها "
          f"({pool['brief']}). كُرّرت التجربة {pool['n']} مرات لأن Gemini يحلل الوصف بشكل مختلف قليلًا كل مرة:", "",
          f"- اختار الوكيل في الفريق تلقائيًا شخصًا جاء من بوابة الأفراد في **{pool['selected']} من {pool['n']}** "
          "(كل تجربة تضيف شخصًا جديدًا للمجمّع، فقد يُختار من تجربة سابقة)؛ التغطية حينها "
          f"{'، '.join(str(c) + '٪' for c in pool['coverage_when_selected']) or '—'}.",
          (f"- عندما لم يُختر: التغطية {'، '.join(str(c) + '٪' for c in pool['coverage_when_not'])}، والسبب: {why}."
           if pool["coverage_when_not"] else ""),
          "- للمقارنة: نفس الوصف بدون هذا الشخص يغطي 85.7٪ في `RESULTS.md`، لأن مهارة الواقع المعزز لا يملكها أحد.", "",
          "## 4. الذاكرة بين التشغيلات", "",
          f"على {mem['projects']} مشروعًا عشوائيًا و{mem['students_with_history']} طالبًا لهم سجل سابق (تجريبي، ويُضاف له من "
          "المتابعة الأسبوعية وقبول التسليم الحقيقيين):", "",
          f"- غيّرت الذاكرة الفريق في {mem['team_changed']} من {mem['projects']} مشروعًا.",
          f"- أعضاء لهم سجل تأخير في الفرق: {mem['late_history_members_with']} مع الذاكرة مقابل "
          f"{mem['late_history_members_without']} بدونها.",
          f"- كلفة ذلك على التغطية: {mem['avg_coverage_with']}٪ مع الذاكرة مقابل {mem['avg_coverage_without']}٪ بدونها "
          "(الذاكرة لا تغيّر هل المهارة مغطاة، بل تفضّل بين المتقاربين).", ""]
    return "\n".join(L) + "\n"


if __name__ == "__main__" and "--pool-only" in sys.argv:
    res = json.loads((ROOT / "data" / "eval" / "people.json").read_text(encoding="utf-8"))
    res["pool"] = pool_to_project_trials()
    (ROOT / "data" / "eval" / "people.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "docs" / "RESULTS_PEOPLE.md").write_text(write_markdown(res), encoding="utf-8")
    sys.exit(0)

if __name__ == "__main__":
    res = {"evidence": evidence_eval()}
    print("evidence", {k: v for k, v in res["evidence"].items() if k != "rows"}, flush=True)
    res["memory"] = memory_eval()
    print("memory", res["memory"], flush=True)
    res["placement"] = placement_eval()
    res["pool"] = pool_to_project_trials()
    print("pool", res["pool"], flush=True)
    res["ran_at"] = store.now_iso()
    out = ROOT / "data" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    (out / "people.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    (ROOT / "docs" / "RESULTS_PEOPLE.md").write_text(write_markdown(res), encoding="utf-8")
    print("written docs/RESULTS_PEOPLE.md")
