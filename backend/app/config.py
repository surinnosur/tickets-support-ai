"""Runtime paths and MySQL settings.

Defaults match docker-compose.yml so a host-run API can talk to the
containerized database without extra configuration.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from .env import load_env

load_env()


def _repo_root() -> Path:
    env = os.getenv("REPO_ROOT")
    if env:
        return Path(env)
    # backend/app/config.py -> repo root
    return Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    repo_root: Path = _repo_root()
    mysql_host: str = os.getenv("MYSQL_HOST", "127.0.0.1")
    mysql_port: int = int(os.getenv("MYSQL_PORT", "3306"))
    mysql_user: str = os.getenv("MYSQL_USER", "tickets")
    mysql_password: str = os.getenv("MYSQL_PASSWORD", "tickets")
    mysql_database: str = os.getenv("MYSQL_DATABASE", "support_tickets")
    data_path: str = os.getenv("DATA_PATH", "")
    ticket_utils_path: str = os.getenv("TICKET_UTILS", "")
    chroma_path: str = os.getenv("CHROMA_PATH", "")

    @property
    def tickets_json(self) -> Path:
        if self.data_path:
            return Path(self.data_path)
        return self.repo_root / "data" / "tickets.json"

    @property
    def examples_json(self) -> Path:
        return self.repo_root / "data" / "new_tickets_example.json"

    @property
    def ticket_utils(self) -> Path:
        if self.ticket_utils_path:
            return Path(self.ticket_utils_path)
        return self.repo_root / "v1" / "ticket_utils.py"

    @property
    def chroma_dir(self) -> Path:
        """On-disk Chroma directory. The Python client writes this itself.

        Host default is backend/data/chroma under the repo. Set CHROMA_PATH
        to move it. MySQL still holds the ticket rows. This directory holds
        the embedding index only, and it is rebuilt from those rows on startup.
        """
        if self.chroma_path:
            return Path(self.chroma_path)
        return self.repo_root / "backend" / "data" / "chroma"

    @property
    def sqlalchemy_url(self) -> str:
        return (
            f"mysql+pymysql://{self.mysql_user}:{self.mysql_password}"
            f"@{self.mysql_host}:{self.mysql_port}/{self.mysql_database}"
            "?charset=utf8mb4"
        )


settings = Settings()
