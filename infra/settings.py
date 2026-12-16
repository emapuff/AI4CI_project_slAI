"""Connection settings shared by every service.

Values come from environment variables, then from the repo's ``.env`` file
(copy ``.env.example``), then from the defaults below, which match
``docker-compose.yml``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import os
from pathlib import Path

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Settings:
    postgres_host: str = "localhost"
    postgres_port: int = 5432
    postgres_db: str = "slai"
    postgres_user: str = "slai"
    postgres_password: str = "slai"
    kafka_bootstrap_servers: str = "localhost:19092"
    lake_uri: str = "data/lake"


# Settings field -> environment variable
_ENV_VARS = {
    "postgres_host": "POSTGRES_HOST",
    "postgres_port": "POSTGRES_PORT",
    "postgres_db": "POSTGRES_DB",
    "postgres_user": "POSTGRES_USER",
    "postgres_password": "POSTGRES_PASSWORD",
    "kafka_bootstrap_servers": "KAFKA_BOOTSTRAP_SERVERS",
    "lake_uri": "LAKE_URI",
}


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build settings from ``env``, or from ``os.environ`` plus the repo ``.env`` file.

    Variables already set in the environment win over ``.env``. Unset or empty
    variables fall back to the defaults in :class:`Settings`.
    """
    if env is None:
        load_dotenv(REPO_ROOT / ".env", override=False)
        env = os.environ
    values: dict[str, object] = {
        field: env[var] for field, var in _ENV_VARS.items() if env.get(var)
    }
    if "postgres_port" in values:
        values["postgres_port"] = int(str(values["postgres_port"]))
    return Settings(**values)
