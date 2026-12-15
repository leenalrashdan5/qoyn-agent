"""Public-demo privacy: tester e-mails are masked and erased; send limits hold; GitHub reads follow the allowlist."""
from dataclasses import replace

from app.config import settings
from app.tools import mailer, store


def test_mask_hides_the_address():
    assert mailer.mask("judge.name@example.org") == "ju***@example.org"


def test_invalid_emails_rejected():
    for bad in ["", "a@b", "x@@y.com", "a..b@example.com", "no spaces@example.com"]:
        assert not mailer.valid_email(bad)
    assert mailer.valid_email("name@example.com")


def test_tester_email_is_erased_after_ttl():
    store.create_run("privacy1", "x")
    store.update_run("privacy1", state={"notify_email": "judge.zz@example.org"})
    with store.connect() as c:
        c.execute("UPDATE runs SET created_at='2020-01-01T00:00:00+00:00' WHERE id='privacy1'")
    assert store.purge_contacts(120) >= 1
    st = store.get_run("privacy1")["state"]
    assert "notify_email" not in st and st["contact_erased"] and st["notify_email_masked"] == "ju***@example.org"
    with store.connect() as c:
        assert "judge.zz" not in str([tuple(r) for r in c.execute("SELECT * FROM runs")])


def test_per_run_send_limit():
    sent = [mailer._quota_ok("limit-run") for _ in range(mailer.MAX_PER_RUN + 5)]
    assert sent.count(True) == mailer.MAX_PER_RUN


def test_github_allowlist_rules():
    hosted = replace(settings, hosted=True)
    assert replace(hosted, demo_github_allowlist="").github_allowed() == []            # hosted, unset: none
    assert replace(hosted, demo_github_allowlist="Demo-Dev, @x").github_allowed() == ["demo-dev", "x"]
    assert replace(hosted, demo_github_allowlist="*").github_allowed() is None         # explicitly any
    assert replace(settings, hosted=False, demo_github_allowlist="").github_allowed() is None  # local: any
