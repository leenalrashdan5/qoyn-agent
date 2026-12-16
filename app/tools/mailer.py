"""SMTP e-mail: real messages sent through the configured SMTP server.

The student pool is synthetic, so nobody real can receive a student's invitation. Two modes:
* Tester mode: whoever starts a run on the demo may type their own address. Every e-mail of that run
  (invitations, company summary, weekly reminders, the person's result) is delivered to that one address,
  with a banner at the top saying who would receive it in production. Capped per run and per hour.
* Otherwise: mapped to the team's test inbox with plus-addressing (inbox+s0042@domain).
Either way the message really leaves the server and can be opened in a real inbox.
"""
from __future__ import annotations

import smtplib
import ssl
import time
from email.message import EmailMessage
from email.utils import formataddr, make_msgid
import re
import threading
from collections import deque
from pathlib import Path

from ..config import settings
from . import store


class MailError(Exception):
    pass


EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]{1,64}@[A-Za-z0-9.-]{1,190}\.[A-Za-z]{2,24}$")
MAX_PER_RUN = 30          # one run: invitations + company + a few weekly checks
MAX_PER_HOUR = 120        # all tester addresses together
_sent_lock = threading.Lock()
_sent_hour: deque = deque()
_sent_run: dict[str, int] = {}


def valid_email(addr: str) -> bool:
    return bool(EMAIL_RE.match(addr or "")) and ".." not in addr


def mask(addr: str) -> str:
    local, _, domain = (addr or "").partition("@")
    return (local[:2] + "***@" + domain) if domain else ""


def tester_address(run_id: str) -> str | None:
    """The address the person who started this run typed, if any (never one read from a brief or a model)."""
    run = store.get_run(run_id) if run_id else None
    addr = ((run or {}).get("state") or {}).get("notify_email")
    return addr if addr and valid_email(addr) else None


def _quota_ok(run_id: str) -> bool:
    with _sent_lock:
        now = time.time()
        while _sent_hour and now - _sent_hour[0] > 3600:
            _sent_hour.popleft()
        if len(_sent_hour) >= MAX_PER_HOUR or _sent_run.get(run_id, 0) >= MAX_PER_RUN:
            return False
        _sent_hour.append(now)
        _sent_run[run_id] = _sent_run.get(run_id, 0) + 1
        return True


def real_recipient(tag: str, to_name: str) -> str:
    t = tag.lower()
    if t == "company":
        return "صاحب الشركة"
    if t == "supervisor":
        return "المشرف الأكاديمي"
    if t.startswith("p"):
        return f"المتقدّم نفسه ({to_name})"
    return f"الطالب {to_name} ({tag.upper()})"


def _banner(tag: str, to_name: str) -> tuple[str, str]:
    who = real_recipient(tag, to_name)
    html = ('<div dir="rtl" style="max-width:600px;margin:16px auto 0;padding:12px 16px;background:#fffbeb;'
            'border:1px solid #fcd34d;border-radius:10px;font-family:Tahoma,Arial,sans-serif;font-size:13px;'
            'line-height:1.8;color:#78350f;text-align:right">'
            f'<b>نسخة تجريبية من Rlly.</b> في التشغيل الحقيقي تُرسل هذه الرسالة إلى: <b>{who}</b>. '
            'وصلتك أنت لأنك كتبت بريدك عند تجربة النموذج، وكل الأسماء فيها وهمية.</div>')
    text = f"[نسخة تجريبية من Rlly] في التشغيل الحقيقي تُرسل هذه الرسالة إلى: {who}. وصلتك لأنك كتبت بريدك عند التجربة.\n\n"
    return html, text


def route_addresses(tag: str) -> list[str]:
    """Map a synthetic recipient to the real test inbox(es) using plus-addressing."""
    out = []
    for inbox in settings.invite_inbox.split(","):
        local, _, domain = inbox.strip().partition("@")
        if local and domain:
            out.append(f"{local}+{tag.lower()}@{domain}")
    return out


def _connect() -> smtplib.SMTP:
    ctx = ssl.create_default_context()
    if settings.smtp_port == 465:
        s = smtplib.SMTP_SSL(settings.smtp_host, settings.smtp_port, timeout=30, context=ctx)
    else:
        s = smtplib.SMTP(settings.smtp_host, settings.smtp_port, timeout=30)
        s.ehlo()
        if s.has_extn("starttls"):
            s.starttls(context=ctx)
            s.ehlo()
    s.login(settings.smtp_user, settings.smtp_password)
    return s


def send_batch(run_id: str, messages: list[dict]) -> list[dict]:
    """messages: [{tag, to_name, subject, text, html, attachment?}] -> per-message result."""
    if not settings.tool_status()["smtp"]["ok"]:
        raise MailError("إعدادات SMTP غير مكتملة. الرجاء إضافة SMTP_HOST وSMTP_USER وSMTP_PASSWORD وINVITE_INBOX في ملف .env.")
    t0 = time.monotonic()
    try:
        server = _connect()
    except (smtplib.SMTPException, OSError) as e:
        store.log_tool_call(run_id, "smtp", f"connect {settings.smtp_host}:{settings.smtp_port}", "error",
                            int((time.monotonic() - t0) * 1000), str(e))
        hint = " (الرجاء التحقق من كلمة مرور التطبيق)" if isinstance(e, smtplib.SMTPAuthenticationError) else ""
        raise MailError(f"تعذّر الاتصال بخادم البريد: {e.__class__.__name__}{hint}") from e
    store.log_tool_call(run_id, "smtp", f"connect+login {settings.smtp_host}:{settings.smtp_port}", "ok",
                        int((time.monotonic() - t0) * 1000))
    results = []
    tester = tester_address(run_id)
    try:
        for m in messages:
            html, text = m["html"], m["text"]
            if tester:
                if not _quota_ok(run_id):
                    store.log_tool_call(run_id, "smtp", f"send → {mask(tester)}", "limit", 0, "تجاوز حد الرسائل")
                    results.append({"tag": m["tag"], "to": mask(tester), "to_name": m["to_name"], "subject": m["subject"],
                                    "ok": False, "status": "تجاوز حد الرسائل التجريبية", "message_id": ""})
                    continue
                rcpts, shown = [tester], mask(tester)
                b_html, b_text = _banner(m["tag"], m["to_name"])
                i = html.find(">", html.find("<body")) + 1 if "<body" in html else 0
                html, text = html[:i] + b_html + html[i:], b_text + text
            else:
                rcpts = route_addresses(m["tag"])
                shown = ", ".join(rcpts)
            to = shown
            msg = EmailMessage()
            sender = settings.smtp_from or settings.smtp_user
            msg["From"] = sender if "<" in sender else formataddr(("Rlly", sender))
            msg["To"] = ", ".join(rcpts)
            msg["Subject"] = m["subject"]
            msg["Message-ID"] = make_msgid(domain="rlly.agent")
            msg.set_content(text)
            msg.add_alternative(html, subtype="html")
            for att in [m.get("attachment"), *(m.get("attachments") or [])]:
                if att and Path(att).exists():
                    kind = ("text", "calendar") if att.endswith(".ics") else ("application", "pdf")
                    msg.add_attachment(Path(att).read_bytes(), maintype=kind[0], subtype=kind[1],
                                       filename=Path(att).name)
            t1 = time.monotonic()
            try:
                refused = server.send_message(msg)
                ok = not refused
                status = "sent" if ok else f"refused: {refused}"
            except smtplib.SMTPException as e:
                ok, status = False, f"error: {e}"
            store.log_tool_call(run_id, "smtp", f"send → {to}", "250" if ok else "error",
                                int((time.monotonic() - t1) * 1000), msg["Message-ID"])
            results.append({"tag": m["tag"], "to": to, "to_name": m["to_name"], "subject": m["subject"],
                            "ok": ok, "status": status, "message_id": msg["Message-ID"]})
    finally:
        try:
            server.quit()
        except smtplib.SMTPException:
            pass
    return results
