"""SMTP e-mail: real messages sent through the configured SMTP server.

The student pool is synthetic, so a student's address is mapped to the team's real
test inbox with plus-addressing (inbox+s0042@domain). The message really leaves the
server and can be opened in that inbox.
"""
from __future__ import annotations

import smtplib
import ssl
import time
from email.message import EmailMessage
from email.utils import make_msgid
from pathlib import Path

from ..config import settings
from . import store


class MailError(Exception):
    pass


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
        raise MailError("إعدادات SMTP غير مكتملة. أضيفي SMTP_HOST وSMTP_USER وSMTP_PASSWORD وINVITE_INBOX في ملف .env.")
    t0 = time.monotonic()
    try:
        server = _connect()
    except (smtplib.SMTPException, OSError) as e:
        store.log_tool_call(run_id, "smtp", f"connect {settings.smtp_host}:{settings.smtp_port}", "error",
                            int((time.monotonic() - t0) * 1000), str(e))
        hint = " (تحققي من كلمة مرور التطبيق)" if isinstance(e, smtplib.SMTPAuthenticationError) else ""
        raise MailError(f"تعذّر الاتصال بخادم البريد: {e.__class__.__name__}{hint}") from e
    store.log_tool_call(run_id, "smtp", f"connect+login {settings.smtp_host}:{settings.smtp_port}", "ok",
                        int((time.monotonic() - t0) * 1000))
    results = []
    try:
        for m in messages:
            rcpts = route_addresses(m["tag"])
            to = ", ".join(rcpts)
            msg = EmailMessage()
            msg["From"] = settings.smtp_from or settings.smtp_user
            msg["To"] = ", ".join(rcpts)
            msg["Subject"] = m["subject"]
            msg["Message-ID"] = make_msgid(domain="qoyn.agent")
            msg.set_content(m["text"])
            msg.add_alternative(m["html"], subtype="html")
            att = m.get("attachment")
            if att and Path(att).exists():
                msg.add_attachment(Path(att).read_bytes(), maintype="application", subtype="pdf",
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
