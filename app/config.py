"""Configuration, read from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "output"
DB_PATH = Path(os.getenv("RLLY_DB_PATH") or os.getenv("QOYN_DB_PATH") or str(DATA_DIR / "rlly.db"))
FONT_DIR = ROOT / "static" / "fonts"


def _env(name: str, default: str = "") -> str:
    return (os.getenv(name) or default).strip()


# Dummy values shipped in .env.example; treated as "not configured".
_PLACEHOLDERS = {"your-gemini-api-key-here", "ghp_placeholder_token", "you@example.com", "app-password-here"}


def _placeholder(value: str) -> bool:
    return (not value) or value.strip().lower() in _PLACEHOLDERS


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = _env("GEMINI_API_KEY")
    gemini_model: str = _env("GEMINI_MODEL", "gemini-3.1-flash-lite")
    # USD per 1M tokens, for the per-run cost estimate (gemini-3.1-flash-lite list price; adjust if the model changes).
    gemini_price_in: float = float(_env("GEMINI_PRICE_IN", "0.25") or 0.25)
    gemini_price_out: float = float(_env("GEMINI_PRICE_OUT", "1.50") or 1.5)
    github_token: str = _env("GITHUB_TOKEN")
    github_org: str = _env("GITHUB_ORG")
    github_repo_private: bool = _env("GITHUB_REPO_PRIVATE", "false").lower() in ("1", "true", "yes")
    smtp_host: str = _env("SMTP_HOST")
    smtp_port: int = int(_env("SMTP_PORT", "587") or 587)
    smtp_user: str = _env("SMTP_USER")
    smtp_password: str = _env("SMTP_PASSWORD")
    smtp_from: str = _env("SMTP_FROM")
    invite_inbox: str = _env("INVITE_INBOX")  # one or more test inboxes, comma-separated
    port: int = int(_env("PORT", "8000") or 8000)
    host: str = _env("HOST", "127.0.0.1")  # set 0.0.0.0 when hosting (e.g. Render)
    runs_per_hour: int = int(_env("RUNS_PER_HOUR", "30") or 30)  # protects a public demo from abuse
    timezone: str = _env("APP_TIMEZONE", "Asia/Amman")
    # Automatic weekly follow-up: how often the scheduler looks for projects that reached a new week (0 = off).
    auto_weekly_minutes: int = int(_env("AUTO_WEEKLY_MINUTES", "60") or 0)
    # Public-demo privacy: which GitHub accounts the join page may read ("*" = any). Empty on a hosted copy = none;
    # empty when running locally = any (the person running it owns the machine and the data).
    demo_github_allowlist: str = _env("DEMO_GITHUB_ALLOWLIST")
    hosted: bool = bool(os.getenv("RENDER"))
    # Minutes after which a typed tester email is erased from the run (it is only used to deliver that run's emails).
    contact_ttl_minutes: int = int(_env("CONTACT_TTL_MINUTES", "120") or 120)

    def github_allowed(self) -> list[str] | None:
        """None = any account may be read; otherwise the lower-cased accounts allowed on this copy."""
        names = [n.strip().lstrip("@").lower() for n in self.demo_github_allowlist.split(",") if n.strip()]
        if "*" in names or (not names and not self.hosted):
            return None
        return names

    def tool_status(self) -> dict[str, dict]:
        """Which external tools are configured (never exposes the secret values)."""
        return {
            "gemini": {"ok": not _placeholder(self.gemini_api_key), "label": "Gemini (LLM)",
                       "detail": self.gemini_model, "env": "GEMINI_API_KEY"},
            "github": {"ok": not _placeholder(self.github_token), "label": "GitHub REST",
                       "detail": self.github_org or "حساب صاحب التوكن", "env": "GITHUB_TOKEN"},
            "smtp": {"ok": not (_placeholder(self.smtp_password) or _placeholder(self.smtp_user)
                                or not self.smtp_host or _placeholder(self.invite_inbox)),
                     "label": "SMTP (بريد)", "detail": self.smtp_host or "—",
                     "env": "SMTP_HOST / SMTP_USER / SMTP_PASSWORD / INVITE_INBOX"},
        }


settings = Settings()
