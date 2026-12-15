"""The planner's output is never trusted as is: catalog, dependencies and the approval gate are enforced in code."""
from app import executor, planner, audit
from app.tools import store


def actions(steps):
    return [s["action"] for s in steps]


def test_unknown_action_is_dropped():
    steps, notes = planner.apply_guardrails([{"action": "delete_database", "reason": "x"},
                                             {"action": "analyze_requirements", "reason": "x"}], set())
    assert "delete_database" not in actions(steps)
    assert any("delete_database" in n for n in notes)


def test_missing_goal_steps_are_added():
    steps, _ = planner.apply_guardrails([{"action": "analyze_requirements", "reason": "x"}], set())
    for a in planner.GOAL_REQUIRED:
        assert a in actions(steps)


def test_approval_comes_before_every_external_action():
    # A plan that tries to create the repository and send e-mails first.
    bad = [{"action": a, "reason": "x"} for a in
           ["create_github_repo", "send_invitations", "analyze_requirements", "build_team", "human_approval"]]
    steps, notes = planner.apply_guardrails(bad, set())
    order = actions(steps)
    gate = order.index("human_approval")
    assert all(order.index(a) > gate for a in planner.EXTERNAL if a in order)
    assert any("ترتيب" in n for n in notes)


def test_after_approval_team_cannot_be_rebuilt_silently():
    done = {"analyze_requirements", "confirm_requirements", "map_skills", "build_team", "plan_tasks", "human_approval"}
    steps, notes = planner.apply_guardrails([{"action": "build_team", "reason": "x"},
                                             {"action": "create_github_repo", "reason": "x"}], done)
    assert "build_team" not in actions(steps)
    assert "create_github_repo" in actions(steps)
    assert notes


def test_person_path_has_its_own_catalog_and_gate():
    steps, _ = planner.apply_guardrails([{"action": "create_github_repo", "reason": "x"},
                                         {"action": "notify_project", "reason": "x"}], set(), kind="person")
    order = actions(steps)
    assert "create_github_repo" not in order                   # not in the person catalog
    assert order.index("approve_placement") < order.index("notify_project")  # placement approval added first


def test_executor_blocks_external_action_without_recorded_approval():
    rid = "gatetest"
    store.create_run(rid, "forced plan test")
    store.update_run(rid, state={"clarifications": [], "replans": 0, "exclude": []}, status="running")
    store.replace_pending_steps(rid, [{"action": "create_github_repo", "reason": "forced"}], 1)
    executor._loop(rid)  # requests is patched to fail: any real GitHub call would raise
    run = store.get_run(rid)
    assert run["status"] == "failed"
    assert any(e["event"] == "external_action_blocked" for e in audit.entries(rid))
