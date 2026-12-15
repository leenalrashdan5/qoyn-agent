"""Deterministic, explainable team matching (no LLM involved).

Scoring
- A student's score on a skill = (level / 5) x evidence weight.
  Evidence weights: accepted project 1.0, public repository 0.85, self-declared 0.55.
  So a skill proven by evidence counts more than the same level only declared.
- A skill counts as "covered" by a student when that score >= COVER_THRESHOLD.

Hard constraints (a student who fails any of them is not eligible)
- not on another active project,
- has at least the weekly hours the project needs,
- passes the role-compatibility gate: holds one of the roles the project needs,
  or already covers two or more of its required skills.

Team selection
- Greedy: repeatedly add the eligible student with the largest marginal gain in
  weighted coverage (critical skills weigh 3, nice-to-have 1), up to the team size.
  Once everything is covered, the remaining seats go to the strongest individual
  students on the same skills (depth and a backup), so the team reaches its size.
- Then a swap pass: replace a member by an outsider whenever that raises the score.
- Ties are broken by evidence strength, then by student id, so reruns give the same team.

Memory across runs
- Every student carries the outcomes of past projects (history table): deliveries the company accepted and
  milestones that went late under the weekly tracking. reliability() turns them into a factor between 0.7 and
  1.1 that scales the value a student brings (never whether a skill counts as covered). build_team also builds the
  team WITHOUT memory and reports who was swapped because of it, so the effect is visible, not hidden.
"""
from __future__ import annotations

import random
from dataclasses import dataclass

EVIDENCE_WEIGHT = {"accepted_project": 1.0, "repo": 0.85, "declared": 0.55}
EVIDENCE_AR = {"accepted_project": "مشروع مقبول", "repo": "مستودع كود", "declared": "مصرَّح بها"}
IMPORTANCE_WEIGHT = {"critical": 3.0, "nice": 1.0}
COVER_THRESHOLD = 0.33
_MEMORY = True  # switched off only inside build_team to compute the "without memory" comparison


@dataclass
class Need:
    skill_id: str
    importance: str  # critical | nice
    label: str


def skill_score(student: dict, skill_id: str) -> float:
    s = student["skills"].get(skill_id)
    if not s:
        return 0.0
    return round(s["level"] / 5 * EVIDENCE_WEIGHT.get(s["evidence"], 0.5), 3)


def reliability(student: dict) -> float:
    h = student.get("history") or {}
    return round(max(0.7, min(1.1, 1 + 0.05 * min(h.get("delivered", 0), 2) - 0.12 * h.get("late", 0))), 3)


def history_text(student: dict) -> str:
    h = student.get("history") or {}
    parts = []
    n_ar = lambda n: "مشروعًا سابقًا" if n == 1 else ("مشروعين سابقين" if n == 2 else f"{n} مشاريع سابقة")  # noqa: E731
    if h.get("delivered"):
        parts.append(f"سلّم {n_ar(h['delivered'])} بنجاح")
    if h.get("late"):
        parts.append(f"تأخّر في {n_ar(h['late'])}")
    return "، ".join(parts)


def eligibility(student: dict, needs: list[Need], roles: list[str], hours: int) -> tuple[bool, str]:
    if student.get("active_project"):
        return False, f"مشغول بمشروع نشط ({student['active_project']})"
    if student["available_hours"] < hours:
        return False, f"ساعاته المتاحة {student['available_hours']} أقل من المطلوب {hours}"
    covered = sum(1 for n in needs if skill_score(student, n.skill_id) >= COVER_THRESHOLD)
    if covered == 0:
        return False, "لا يغطي أي مهارة مطلوبة"
    if roles and not (set(student["roles"]) & set(roles)) and covered < 2:
        return False, "لا يجتاز بوابة توافق الدور"
    return True, ""


def team_value(team: list[dict], needs: list[Need]) -> float:
    total = 0.0
    for n in needs:
        best = max((skill_score(s, n.skill_id) * (reliability(s) if _MEMORY else 1.0) for s in team), default=0.0)
        total += IMPORTANCE_WEIGHT[n.importance] * best
    # Small bonus for covering a skill at all, so breadth beats one deep expert.
    total += sum(0.5 * IMPORTANCE_WEIGHT[n.importance] for n in needs
                 if any(skill_score(s, n.skill_id) >= COVER_THRESHOLD for s in team))
    return round(total, 4)


def _evidence_strength(student: dict, needs: list[Need]) -> float:
    return sum(EVIDENCE_WEIGHT[student["skills"][n.skill_id]["evidence"]]
               for n in needs if n.skill_id in student["skills"])


def _greedy(cands: list[dict], needs: list[Need], size: int) -> list[dict]:
    team: list[dict] = []
    while len(team) < size:
        base = team_value(team, needs)
        best, best_key = None, None
        for c in cands:
            if c in team:
                continue
            gain = team_value(team + [c], needs) - base
            key = (round(gain, 4), round(_evidence_strength(c, needs), 3), [-ord(ch) for ch in c["id"]])
            if best_key is None or key > best_key:
                best, best_key = c, key
        if best is None:
            break
        if best_key[0] <= 0:
            # Every required skill is already covered: fill the requested size with the student who
            # adds the most depth (a second person on the same skills shares the workload and is a backup).
            best = max((c for c in cands if c not in team),
                       key=lambda c: (round(team_value([c], needs), 4), round(_evidence_strength(c, needs), 3),
                                      [-ord(ch) for ch in c["id"]]))
        team.append(best)
    return team


def _improve(team: list[dict], cands: list[dict], needs: list[Need]) -> list[dict]:
    improved = True
    rounds = 0
    while improved and rounds < 4:
        improved, rounds = False, rounds + 1
        cur = team_value(team, needs)
        for i in range(len(team)):
            for c in cands:
                if c in team:
                    continue
                trial = team[:i] + [c] + team[i + 1:]
                v = team_value(trial, needs)
                if v > cur + 1e-6:
                    team, cur, improved = trial, v, True
    return team


def coverage_pct(team: list[dict], needs: list[Need], importance: str = "critical") -> float:
    ns = [n for n in needs if n.importance == importance] or needs
    if not ns:
        return 100.0
    hit = sum(1 for n in ns if any(skill_score(s, n.skill_id) >= COVER_THRESHOLD for s in team))
    return round(100 * hit / len(ns), 1)


def gap_analysis(students: list[dict], needs: list[Need], roles: list[str], hours: int) -> dict:
    eligible = [s for s in students if eligibility(s, needs, roles, hours)[0]]
    rows = []
    for n in needs:
        holders = [s for s in eligible if skill_score(s, n.skill_id) >= COVER_THRESHOLD]
        evidenced = [s for s in holders if s["skills"][n.skill_id]["evidence"] != "declared"]
        anyone = [s for s in students if n.skill_id in s["skills"]]
        status = "covered" if len(holders) >= 3 else "scarce" if holders else "uncovered"
        rows.append({"skill_id": n.skill_id, "label": n.label, "importance": n.importance,
                     "eligible_holders": len(holders), "with_evidence": len(evidenced),
                     "in_whole_pool": len(anyone), "status": status})
    return {
        "pool_size": len(students),
        "eligible_students": len(eligible),
        "excluded": {
            "busy": sum(1 for s in students if s.get("active_project")),
            "not_enough_hours": sum(1 for s in students if not s.get("active_project") and s["available_hours"] < hours),
        },
        "skills": rows,
        "uncovered_critical": [r["skill_id"] for r in rows if r["status"] == "uncovered" and r["importance"] == "critical"],
        "uncovered_nice": [r["skill_id"] for r in rows if r["status"] == "uncovered" and r["importance"] == "nice"],
    }


def build_team(students: list[dict], needs: list[Need], roles: list[str], hours: int, size: int,
               exclude: set[str] | None = None) -> dict:
    exclude = exclude or set()
    cands = [s for s in students if s["id"] not in exclude and eligibility(s, needs, roles, hours)[0]]
    if not cands:
        return {"team": [], "error": "لا يوجد طلاب مؤهلون ضمن القيود الحالية."}

    team = _improve(_greedy(cands, needs, size), cands, needs)
    team.sort(key=lambda s: s["id"])

    # The same selection without memory: who did past outcomes swap in or out?
    global _MEMORY
    _MEMORY = False
    try:
        plain = _improve(_greedy(cands, needs, size), cands, needs)
    finally:
        _MEMORY = True
    ids, plain_ids = {s["id"] for s in team}, {s["id"] for s in plain}
    memory_effect = {
        "out": [{"id": s["id"], "name": s["name"], "history": history_text(s)} for s in plain if s["id"] not in ids],
        "in": [{"id": s["id"], "name": s["name"], "history": history_text(s)} for s in team if s["id"] not in plain_ids],
        "with_history": sum(1 for s in cands if s.get("history")),
    }

    # Fallback option: best team that does not use the primary team's strongest contributor.
    contrib = {s["id"]: team_value(team, needs) - team_value([t for t in team if t is not s], needs) for s in team}
    key_member = max(contrib, key=contrib.get) if contrib else None
    alt_cands = [c for c in cands if c["id"] != key_member]
    alt = _improve(_greedy(alt_cands, needs, size), alt_cands, needs) if alt_cands else []
    alt.sort(key=lambda s: s["id"])

    # Baselines on the same data: random eligible team (avg of 30 draws) and first-come-first-served.
    rng = random.Random(42)
    k = min(len(team), len(cands))
    rand = [coverage_pct(rng.sample(cands, k), needs) for _ in range(30)] if k else [0]
    fcfs_pool = [s for s in students if s["id"] not in exclude and not s.get("active_project")]
    fcfs = fcfs_pool[:k]

    return {
        "team": [_member_view(s, team, needs, hours) for s in team],
        "near_misses": near_misses(students, team, needs, roles, hours, exclude),
        "matrix": _matrix(team, needs),
        "gaps": [n.skill_id for n in needs
                 if not any(skill_score(s, n.skill_id) >= COVER_THRESHOLD for s in team)],
        "critical_coverage": coverage_pct(team, needs),
        "overall_coverage": round(100 * sum(1 for n in needs if any(
            skill_score(s, n.skill_id) >= COVER_THRESHOLD for s in team)) / max(len(needs), 1), 1),
        "score": team_value(team, needs),
        "fallback": {
            "without": key_member,
            "team": [{"id": s["id"], "name": s["name"]} for s in alt],
            "critical_coverage": coverage_pct(alt, needs),
            "score": team_value(alt, needs),
        },
        # Upper bound: what every eligible student together could cover (no team of this size can beat it).
        "feasible_critical_coverage": coverage_pct(cands, needs),
        "baselines": {
            "random_avg_critical_coverage": round(sum(rand) / len(rand), 1),
            "fcfs_critical_coverage": coverage_pct(fcfs, needs),
        },
        "eligible_count": len(cands),
        "memory_effect": memory_effect,
    }


def near_misses(students: list[dict], team: list[dict], needs: list[Need], roles: list[str], hours: int,
                exclude: set[str], limit: int = 3) -> list[dict]:
    """The strongest students who were NOT selected, and why (explainability)."""
    team_ids = {t["id"] for t in team}
    ranked = sorted((s for s in students if s["id"] not in team_ids),
                    key=lambda s: (-team_value([s], needs), s["id"]))
    out = []
    for s in ranked[:limit]:
        ok, why = eligibility(s, needs, roles, hours)
        if s["id"] in exclude:
            why = "استبعده المشرف في تعديل سابق"
        elif ok:
            covered = [n for n in needs if skill_score(s, n.skill_id) >= COVER_THRESHOLD]
            stronger = []
            for n in covered:
                best = max(team, key=lambda t: skill_score(t, n.skill_id))
                if skill_score(best, n.skill_id) >= skill_score(s, n.skill_id):
                    stronger.append(f"{n.label}: {best['name']} أقوى")
            why = ("مهاراته مغطاة في الفريق بعضو أقوى أو مساوٍ — " + "، ".join(stronger[:2])) if stronger else \
                "إضافته لا ترفع التغطية بقدر الأعضاء المختارين ضمن حجم الفريق"
        if ok and reliability(s) < 1 and history_text(s):
            why = f"{why} — وسجله السابق: {history_text(s)}"
        out.append({"id": s["id"], "name": s["name"], "solo_score": team_value([s], needs), "reason": why})
    return out


def _member_view(s: dict, team: list[dict], needs: list[Need], hours: int) -> dict:
    covers = []
    for n in needs:
        sc = skill_score(s, n.skill_id)
        if sc >= COVER_THRESHOLD:
            k = s["skills"][n.skill_id]
            best = sc >= max(skill_score(t, n.skill_id) for t in team)
            covers.append({"skill_id": n.skill_id, "label": n.label, "level": k["level"], "evidence": k["evidence"],
                           "evidence_ar": EVIDENCE_AR[k["evidence"]], "evidence_ref": k.get("evidence_ref"),
                           "score": sc, "best_in_team": best, "importance": n.importance})
    covers.sort(key=lambda c: (-IMPORTANCE_WEIGHT[c["importance"]], -c["score"]))
    lead = [c for c in covers if c["best_in_team"]][:3]
    fmt = lambda cs: "، ".join(f"{c['label']} (مستوى {c['level']}/5، {c['evidence_ar']})" for c in cs)
    if lead:
        reason = "الأقوى في الفريق في: " + fmt(lead)
    elif covers:
        reason = "يشارك ويدعم الفريق في: " + fmt(covers[:3])
    else:
        reason = "يدعم الفريق في التنفيذ"
    return {"id": s["id"], "name": s["name"], "email": s["email"], "major": s["major"], "year": s["year"],
            "history": history_text(s), "reliability": reliability(s), "via_join": s["id"].startswith("P"),
            "roles": s["roles"], "available_hours": s["available_hours"], "hours_needed": hours,
            "covers": covers, "reason": reason}


def _matrix(team: list[dict], needs: list[Need]) -> list[dict]:
    return [{"skill_id": n.skill_id, "label": n.label, "importance": n.importance,
             "cells": {s["id"]: skill_score(s, n.skill_id) for s in team},
             "covered": any(skill_score(s, n.skill_id) >= COVER_THRESHOLD for s in team)} for n in needs]
