"""Team matching is deterministic and explainable: evidence weights, coverage threshold, hard constraints."""
from app import matching
from app.matching import Need


def student(sid, skills, roles=("frontend",), hours=10, active=None, history=None):
    return {"id": sid, "name": sid, "email": f"{sid}@example.com", "major": "CS", "year": 4, "roles": list(roles), "available_hours": hours, "active_project": active,
            "history": history or {},
            "skills": {k: {"level": lvl, "evidence": ev, "evidence_ref": None} for k, (lvl, ev) in skills.items()}}


NEEDS = [Need("react", "critical", "React"), Need("nodejs", "critical", "Node.js"), Need("figma", "nice", "Figma")]


def test_evidence_weights_order():
    lvl = {"react": (4, "accepted_project")}
    a = matching.skill_score(student("A", lvl), "react")
    b = matching.skill_score(student("B", {"react": (4, "repo")}), "react")
    c = matching.skill_score(student("C", {"react": (4, "declared")}), "react")
    assert a > b > c
    assert a == round(4 / 5 * 1.0, 3)


def test_cover_threshold():
    weak = student("W", {"react": (1, "declared")})       # 0.2 x 0.55 = 0.11 < 0.33
    ok = student("O", {"react": (3, "declared")})         # 0.6 x 0.55 = 0.33
    assert matching.skill_score(weak, "react") < matching.COVER_THRESHOLD
    assert matching.skill_score(ok, "react") >= matching.COVER_THRESHOLD


def test_hard_constraints():
    busy = student("B", {"react": (5, "repo")}, active="P1")
    short = student("S", {"react": (5, "repo")}, hours=3)
    wrong_role = student("R", {"react": (5, "repo")}, roles=("design",))
    assert not matching.eligibility(busy, NEEDS, ["frontend"], 8)[0]
    assert not matching.eligibility(short, NEEDS, ["frontend"], 8)[0]
    assert not matching.eligibility(wrong_role, NEEDS, ["frontend"], 8)[0]


def test_role_gate_passes_with_two_covered_skills():
    multi = student("M", {"react": (4, "repo"), "nodejs": (4, "repo")}, roles=("design",))
    assert matching.eligibility(multi, NEEDS, ["frontend"], 8)[0]


def pool():
    return [student("S1", {"react": (5, "repo")}), student("S2", {"nodejs": (5, "repo")}, roles=("backend",)),
            student("S3", {"react": (3, "declared"), "figma": (4, "declared")}),
            student("S4", {"nodejs": (2, "declared")}, roles=("backend",)),
            student("S5", {"figma": (5, "accepted_project")}, roles=("design",), hours=12)]


def test_team_covers_all_critical_skills_and_is_deterministic():
    t1 = matching.build_team(pool(), NEEDS, ["frontend", "backend"], 8, 2)
    t2 = matching.build_team(list(reversed(pool())), NEEDS, ["frontend", "backend"], 8, 2)
    ids1 = [m["id"] for m in t1["team"]]
    assert ids1 == [m["id"] for m in t2["team"]]                    # same team whatever the input order
    assert set(ids1) == {"S1", "S2"}                                # the two strongest evidence holders
    team = [s for s in pool() if s["id"] in ids1]
    assert matching.coverage_pct(team, NEEDS) == 100


def test_excluded_student_is_never_chosen():
    t = matching.build_team(pool(), NEEDS, ["frontend", "backend"], 8, 2, exclude={"S1"})
    assert "S1" not in [m["id"] for m in t["team"]]


def test_memory_reliability_is_bounded():
    good = student("G", {}, history={"delivered": 9})
    bad = student("B", {}, history={"late": 9})
    assert matching.reliability(good) == 1.1
    assert matching.reliability(bad) == 0.7
