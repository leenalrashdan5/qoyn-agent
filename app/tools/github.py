"""GitHub REST API: create the project repository, README, milestones and issues.

Real calls to https://api.github.com. Each call is logged with its HTTP status.
"""
from __future__ import annotations

import base64
import time
from datetime import datetime, timedelta, timezone

import requests

from ..config import settings
from . import store

API = "https://api.github.com"


class GitHubError(Exception):
    """A GitHub failure explained in Arabic for the UI."""


def _headers() -> dict:
    return {"Authorization": f"Bearer {settings.github_token}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "qoyn-agent"}


def _req(method: str, path: str, run_id: str | None, op: str, **kw) -> requests.Response:
    if not settings.tool_status()["github"]["ok"]:
        raise GitHubError("توكن GitHub غير مضبوط. الرجاء إضافة GITHUB_TOKEN في ملف .env ثم إعادة تشغيل الخادم.")
    last_exc = None
    for attempt in range(3):
        t0 = time.monotonic()
        try:
            r = requests.request(method, API + path, headers=_headers(), timeout=30, **kw)
        except requests.RequestException as e:
            last_exc = e
            store.log_tool_call(run_id, "github", f"{op} · {method} {path}", "network-error",
                                int((time.monotonic() - t0) * 1000), str(e))
            time.sleep(1.5 * (attempt + 1))
            continue
        ms = int((time.monotonic() - t0) * 1000)
        summary = ""
        if r.ok:
            try:
                body = r.json()
                summary = body.get("html_url", "") if isinstance(body, dict) else ""
            except ValueError:
                pass
        else:
            summary = r.text[:300]
        store.log_tool_call(run_id, "github", f"{op} · {method} {path}", str(r.status_code), ms, summary)
        if r.status_code >= 500 or (r.status_code == 403 and "rate limit" in r.text.lower()):
            time.sleep(2.0 * (attempt + 1))
            continue
        return r
    if last_exc:
        raise GitHubError(f"تعذّر الاتصال بـ GitHub: {last_exc.__class__.__name__}")
    return r


def _fail(r: requests.Response, what: str) -> GitHubError:
    try:
        msg = r.json().get("message", "")
        errs = r.json().get("errors")
        if errs:
            msg += " — " + "; ".join(str(e.get("message", e)) if isinstance(e, dict) else str(e) for e in errs)
    except ValueError:
        msg = r.text[:200]
    hint = {401: "التوكن غير صالح أو منتهي.", 403: "التوكن لا يملك الصلاحية الكافية.",
            404: "الحساب أو المنظمة غير موجودة أو لا يملك التوكن وصولًا إليها."}.get(r.status_code, "")
    return GitHubError(f"فشل {what} على GitHub ({r.status_code}): {msg} {hint}".strip())


def whoami(run_id: str | None = None) -> str:
    r = _req("GET", "/user", run_id, "whoami")
    if not r.ok:
        raise _fail(r, "التحقق من التوكن")
    return r.json()["login"]


def create_repo(run_id: str, name: str, description: str) -> dict:
    owner_path = f"/orgs/{settings.github_org}/repos" if settings.github_org else "/user/repos"
    payload = {"name": name, "description": description[:340], "private": settings.github_repo_private,
               "has_issues": True, "auto_init": False}
    for suffix in ("", "-2", "-3"):
        payload["name"] = name + suffix
        r = _req("POST", owner_path, run_id, "create repository", json=payload)
        if r.status_code == 201:
            d = r.json()
            return {"full_name": d["full_name"], "html_url": d["html_url"], "private": d["private"]}
        if r.status_code == 422 and "name already exists" in r.text:
            continue
        raise _fail(r, "إنشاء المستودع")
    raise GitHubError("اسم المستودع مستخدم مسبقًا؛ تعذّر إيجاد اسم بديل.")


def put_file(run_id: str, full_name: str, path: str, content: str, message: str) -> str:
    r = _req("PUT", f"/repos/{full_name}/contents/{path}", run_id, f"write {path}",
             json={"message": message, "content": base64.b64encode(content.encode("utf-8")).decode("ascii")})
    if r.status_code not in (200, 201):
        raise _fail(r, f"كتابة الملف {path}")
    return r.json()["content"]["html_url"]


def create_milestone(run_id: str, full_name: str, title: str, description: str, due_week: int) -> dict:
    due = (datetime.now(timezone.utc) + timedelta(weeks=max(1, due_week))).strftime("%Y-%m-%dT23:59:00Z")
    r = _req("POST", f"/repos/{full_name}/milestones", run_id, "create milestone",
             json={"title": title[:250], "description": description[:2000], "due_on": due})
    if r.status_code == 422 and "already_exists" in r.text:
        lst = _req("GET", f"/repos/{full_name}/milestones?state=all&per_page=100", run_id, "list milestones")
        for m in lst.json() if lst.ok else []:
            if m["title"] == title[:250]:
                return {"number": m["number"], "html_url": m["html_url"], "title": m["title"], "due_on": m["due_on"]}
    if r.status_code != 201:
        raise _fail(r, "إنشاء المرحلة (milestone)")
    d = r.json()
    return {"number": d["number"], "html_url": d["html_url"], "title": d["title"], "due_on": d["due_on"]}


def create_issue(run_id: str, full_name: str, title: str, body: str, milestone: int | None,
                 labels: list[str], assignees: list[str] | None = None) -> dict:
    payload = {"title": title[:250], "body": body[:60000], "labels": labels[:5]}
    if assignees:
        payload["assignees"] = assignees[:10]
    if milestone:
        payload["milestone"] = milestone
    r = _req("POST", f"/repos/{full_name}/issues", run_id, "create issue", json=payload)
    if r.status_code != 201:
        raise _fail(r, "إنشاء المهمة (issue)")
    d = r.json()
    time.sleep(0.4)  # stay well below GitHub's secondary rate limit for content creation
    return {"number": d["number"], "html_url": d["html_url"], "title": d["title"],
            "assignees": [a["login"] for a in d.get("assignees") or []]}


def invite_collaborator(run_id: str, full_name: str, username: str) -> bool:
    """Invite a member to the project repository (push access). GitHub sends them the invitation itself."""
    r = _req("PUT", f"/repos/{full_name}/collaborators/{username}", run_id, "invite collaborator",
             json={"permission": "push"})
    return r.status_code in (201, 204)


def verify_repo(run_id: str, full_name: str) -> dict:
    """Read the repository back from GitHub and report what actually exists there."""
    repo = _req("GET", f"/repos/{full_name}", run_id, "verify repository")
    if not repo.ok:
        raise _fail(repo, "التحقق من المستودع")
    readme = _req("GET", f"/repos/{full_name}/readme", run_id, "verify README")
    milestones = _req("GET", f"/repos/{full_name}/milestones?state=all&per_page=100", run_id, "verify milestones")
    issues = _req("GET", f"/repos/{full_name}/issues?state=all&per_page=100", run_id, "verify issues")
    issue_list = [i for i in (issues.json() if issues.ok else []) if "pull_request" not in i]
    return {
        "repo_exists": True,
        "html_url": repo.json()["html_url"],
        "visibility": "private" if repo.json().get("private") else "public",
        "readme_exists": readme.ok,
        "milestones": len(milestones.json()) if milestones.ok else 0,
        "issues": len(issue_list),
        "issues_with_milestone": sum(1 for i in issue_list if i.get("milestone")),
    }


def issue_states(run_id: str, full_name: str) -> dict[int, dict]:
    """Current state of every issue in the repository: {number: {state, closed_at, title}}."""
    out: dict[int, dict] = {}
    for page in range(1, 6):
        r = _req("GET", f"/repos/{full_name}/issues?state=all&per_page=100&page={page}", run_id, "read issue states")
        if not r.ok:
            raise _fail(r, "قراءة حالة المهام")
        items = [i for i in r.json() if "pull_request" not in i]
        for i in items:
            out[i["number"]] = {"state": i["state"], "closed_at": i.get("closed_at"), "title": i["title"]}
        if len(r.json()) < 100:
            break
    return out


def comment_issue(run_id: str, full_name: str, number: int, body: str) -> dict:
    r = _req("POST", f"/repos/{full_name}/issues/{number}/comments", run_id, "reminder comment",
             json={"body": body[:60000]})
    if r.status_code != 201:
        raise _fail(r, "إضافة تعليق تذكير")
    return {"html_url": r.json()["html_url"]}


# ---------------------------------------------------------------- public evidence for the individual path

USERNAME_RE = r"^[A-Za-z0-9](?:[A-Za-z0-9]|-(?=[A-Za-z0-9])){0,38}$"


def _public_get(path: str, run_id: str | None, op: str, params: dict | None = None) -> requests.Response:
    """Read-only GET of public data. Uses the token when one is set (higher rate limit), otherwise anonymous."""
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
               "User-Agent": "qoyn-agent"}
    if settings.tool_status()["github"]["ok"]:
        headers["Authorization"] = f"Bearer {settings.github_token}"
    t0 = time.monotonic()
    try:
        r = requests.get(API + path, headers=headers, params=params, timeout=20)
    except requests.RequestException as e:
        store.log_tool_call(run_id, "github", f"{op} · GET {path}", "network-error",
                            int((time.monotonic() - t0) * 1000), str(e))
        raise GitHubError(f"تعذّر الاتصال بـ GitHub: {e.__class__.__name__}") from e
    store.log_tool_call(run_id, "github", f"{op} · GET {path}", str(r.status_code),
                        int((time.monotonic() - t0) * 1000), "" if r.ok else r.text[:200])
    return r


def _count_from_link(r: requests.Response, fallback: int) -> int:
    """With per_page=1 the 'last' page number in the Link header is the total count."""
    import re
    m = re.search(r'[?&]page=(\d+)>; rel="last"', r.headers.get("Link", ""))
    return int(m.group(1)) if m else fallback


def public_evidence(run_id: str | None, username: str, max_repos: int = 6) -> dict:
    """Live read of a person's PUBLIC GitHub: profile, own (non-fork) repositories, languages per repository and
    how many commits in each were authored by the person. Nothing private is requested."""
    import re
    if not re.match(USERNAME_RE, username or ""):
        raise GitHubError("اسم مستخدم GitHub غير صالح.")
    r = _public_get(f"/users/{username}", run_id, "public_profile")
    if r.status_code == 404:
        raise GitHubError(f"لا يوجد حساب GitHub عام باسم «{username}».")
    if not r.ok:
        raise GitHubError(f"تعذّرت قراءة حساب GitHub (HTTP {r.status_code}).")
    prof = r.json()
    r = _public_get(f"/users/{username}/repos", run_id, "public_repos",
                    {"sort": "pushed", "per_page": 30, "type": "owner"})
    repos_raw = [x for x in (r.json() if r.ok else []) if not x.get("fork") and not x.get("archived")]
    repos = []
    for x in repos_raw[:max_repos]:
        name = x["name"]
        lr = _public_get(f"/repos/{username}/{name}/languages", run_id, "repo_languages")
        langs = lr.json() if lr.ok else {}
        cr = _public_get(f"/repos/{username}/{name}/commits", run_id, "own_commits",
                         {"author": username, "per_page": 1})
        own = _count_from_link(cr, len(cr.json()) if cr.ok and isinstance(cr.json(), list) else 0) if cr.ok else 0
        repos.append({"name": name, "url": x["html_url"], "description": (x.get("description") or "")[:200],
                      "topics": x.get("topics", [])[:8], "languages": langs, "own_commits": own,
                      "pushed_at": (x.get("pushed_at") or "")[:10], "stars": x.get("stargazers_count", 0)})
    return {"username": username, "url": prof.get("html_url"), "public_repos": prof.get("public_repos", 0),
            "created_at": (prof.get("created_at") or "")[:10], "repos": repos,
            "read_at": store.now_iso()}
