"""Loads config/settings.yaml and the .env file, and resolves data paths."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

try:
    from dotenv import load_dotenv
except ImportError:  # dotenv is optional for tests
    load_dotenv = None

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass
class Settings:
    raw: dict
    data_root: Path

    def __getitem__(self, key):
        return self.raw[key]

    def path(self, *parts: str) -> Path:
        p = self.data_root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p


def load_settings(path: str | Path | None = None) -> Settings:
    if load_dotenv:
        load_dotenv(REPO_ROOT / ".env")
    path = Path(path or REPO_ROOT / "config" / "settings.yaml")
    raw = yaml.safe_load(path.read_text())
    root = Path(os.environ.get("TRADEAI_DATA", REPO_ROOT / "data")).expanduser()
    return Settings(raw=raw, data_root=root)
