"""Calendar invitations (.ics, RFC 5545) for the preparation-week sessions. Attached to the e-mails, so the
sessions land in the company's and the students' calendars once the team is approved."""
from __future__ import annotations

from datetime import datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from ..config import OUTPUT_DIR, settings

SESSION_HOUR = 17          # local time; one session per working day from the next Sunday
FIRST_DAY = 6              # Python weekday of Sunday (start of the working week in Jordan)


def schedule(sessions: list[dict], start_from: datetime | None = None) -> list[dict]:
    """Concrete local start/end for each session: consecutive days from the next Sunday, 17:00."""
    tz = ZoneInfo(settings.timezone)
    now = (start_from or datetime.now(timezone.utc)).astimezone(tz)
    day = now.date() + timedelta(days=((FIRST_DAY - now.weekday()) % 7) or 7)
    out = []
    for s in sessions:
        if day.weekday() in (4, 5):  # skip Friday and Saturday
            day += timedelta(days=(6 - day.weekday()) or 1)
        hours = max(1, min(int(s.get("hours") or 2), 4))
        start = datetime.combine(day, time(SESSION_HOUR), tz)
        out.append({"topic": str(s.get("topic", ""))[:120], "hours": hours,
                    "start": start.isoformat(), "end": (start + timedelta(hours=hours)).isoformat()})
        day += timedelta(days=1)
    return out


def _esc(t: str) -> str:
    for a, b in (("\\", "\\\\"), (";", "\\;"), (",", "\\,"), ("\n", "\\n")):
        t = t.replace(a, b)
    return t


def _utc(iso: str) -> str:
    return datetime.fromisoformat(iso).astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def write(run_id: str, title: str, project: str, slots: list[dict], repo_url: str = "") -> str:
    """One .ics with an event per session; returns its path."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//QOYN//agent//AR", "CALSCALE:GREGORIAN", "METHOD:PUBLISH"]
    for i, s in enumerate(slots, 1):
        desc = f"أسبوع التجهيز لمشروع «{project}» ({i} من {len(slots)})."
        if repo_url:
            desc += f" مساحة العمل: {repo_url}"
        lines += ["BEGIN:VEVENT", f"UID:{run_id}-prep-{i}@qoyn.agent", f"DTSTAMP:{stamp}",
                  f"DTSTART:{_utc(s['start'])}", f"DTEND:{_utc(s['end'])}",
                  f"SUMMARY:{_esc(title + ' — ' + s['topic'])}", f"DESCRIPTION:{_esc(desc)}",
                  "BEGIN:VALARM", "TRIGGER:-PT1H", "ACTION:DISPLAY", f"DESCRIPTION:{_esc(s['topic'])}", "END:VALARM",
                  "END:VEVENT"]
    lines.append("END:VCALENDAR")
    out = OUTPUT_DIR / run_id
    out.mkdir(parents=True, exist_ok=True)
    path = out / "prep-week.ics"
    # RFC 5545: CRLF line endings; long lines are allowed by every mainstream calendar client.
    path.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    return str(path)
