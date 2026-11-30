"""Load config/study.toml into plain dicts plus a cwsim ScpConfig."""
from __future__ import annotations

import copy
import tomllib
from dataclasses import fields
from pathlib import Path

from cwsim.scp import ScpConfig

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PATH = ROOT / "config" / "study.toml"


def load(path: Path | str | None = None) -> dict:
    """Return the parsed config with resolved paths under cfg['paths']."""
    path = Path(path) if path else DEFAULT_PATH
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    cfg["paths"] = {"root": ROOT, "config": path,
                    "results": ROOT / cfg["meta"]["results_dir"]}
    return cfg


def scp_config(cfg: dict, **overrides) -> ScpConfig:
    """ScpConfig from the [planner] table, with optional overrides."""
    names = {f.name for f in fields(ScpConfig)}
    kw = {k: v for k, v in cfg["planner"].items() if k in names}
    kw.update(overrides)
    return ScpConfig(**kw)


def results_dir(cfg: dict, step: str) -> Path:
    out = cfg["paths"]["results"] / step
    out.mkdir(parents=True, exist_ok=True)
    return out


def with_overrides(cfg: dict, section: str, **kw) -> dict:
    """Deep copy of cfg with cfg[section] updated (handy in tests)."""
    new = copy.deepcopy(cfg)
    new[section].update(kw)
    return new
