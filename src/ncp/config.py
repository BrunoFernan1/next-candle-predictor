import tomllib
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.toml"


@lru_cache
def get_settings() -> dict:
    """Lê config/settings.toml e carrega o .env (ex.: MLFLOW_TRACKING_URI)."""
    load_dotenv(PROJECT_ROOT / ".env")
    with open(SETTINGS_PATH, "rb") as f:
        return tomllib.load(f)


def sqlite_url() -> str:
    path = PROJECT_ROOT / get_settings()["storage"]["sqlite_path"]
    return f"sqlite:///{path.as_posix()}"
