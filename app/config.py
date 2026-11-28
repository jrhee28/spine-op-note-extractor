"""Settings for the web app, read from the environment (see README, "Web app")."""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")   # local runs; a host sets real environment variables, which win


class Settings:
    def __init__(self):
        env = os.environ.get
        self.data_dir = Path(env("DATA_DIR") or ROOT / "outputs" / "app_data")
        self.database_url = env("DATABASE_URL", "")   # Postgres instead of the SQLite file (hosts with no disk)
        self.secret = env("APP_SECRET", "")            # signs cookies and hashes access codes
        self.admin_code = env("ADMIN_CODE", "")        # opens the usage page
        self.daily_cap = int(env("CAP_NOTES_PER_CODE_PER_DAY", "25"))
        self.total_cap = int(env("CAP_NOTES_PER_CODE_TOTAL", "150"))
        self.global_daily_cap = int(env("CAP_NOTES_PER_DAY", "300"))
        self.budget_usd = float(env("APP_BUDGET_USD", "10"))
        self.max_chars = int(env("MAX_NOTE_CHARS", "30000"))
        self.cloud_runs = int(env("CLOUD_RUNS", "3"))
        self.max_in_flight = int(env("MAX_IN_FLIGHT", "4"))
        self.session_hours = int(env("SESSION_HOURS", "12"))
        self.secure_cookie = env("COOKIE_SECURE", "0") == "1"   # set to 1 behind HTTPS
        # Used only to split spend by tester. Assumption: list price of gpt-oss-120b, USD per million tokens.
        self.price_in = float(env("EST_USD_PER_MTOK_IN", "0.15"))
        self.price_out = float(env("EST_USD_PER_MTOK_OUT", "0.60"))
        self.webhook = env("USAGE_WEBHOOK_URL", "")

    def check(self):
        missing = [n for n, v in (("APP_SECRET", self.secret), ("ADMIN_CODE", self.admin_code)) if len(v) < 8]
        if missing:
            raise SystemExit("Set " + " and ".join(missing) + " (8+ characters each) in .env or the host's "
                             "environment before starting the web app. See README, 'Web app'.")


_settings = None


def settings() -> Settings:
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reload() -> Settings:
    """Re-read the environment (tests)."""
    global _settings
    _settings = Settings()
    return _settings
