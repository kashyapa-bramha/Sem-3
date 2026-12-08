"""Runtime settings, read from environment variables (and an optional .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


@dataclass
class Settings:
    db_path: str
    log_path: str
    today_override: str | None = None
    max_message_chars: int = 500
    admin_token: str | None = None
    registry_force_down: bool = False
    cancel_approval_window_days: int = 3

    def today(self) -> date:
        """Reference date; overridable so tests and demos are reproducible."""
        if self.today_override:
            return date.fromisoformat(self.today_override)
        return date.today()


def load_settings(load_env_file: bool = True) -> Settings:
    if load_env_file:
        _load_dotenv(ROOT / ".env")
    return Settings(
        db_path=os.environ.get("FILM_DB_PATH", str(ROOT / "data" / "film_assistant.db")),
        log_path=os.environ.get("FILM_LOG_PATH", str(ROOT / "logs" / "assistant.log")),
        today_override=os.environ.get("ASSISTANT_TODAY") or None,
        max_message_chars=int(os.environ.get("MAX_MESSAGE_CHARS", "500")),
        admin_token=os.environ.get("ADMIN_TOKEN") or None,
        registry_force_down=os.environ.get("PERMIT_REGISTRY_FORCE_DOWN", "0") == "1",
    )
