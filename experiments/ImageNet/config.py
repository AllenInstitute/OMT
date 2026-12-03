"""Paths and data locations for the experiments in this folder.

Values are read from ``config.toml`` (shared, committed) and then overridden by
``config.local.toml`` (your machine only, gitignored) if that file exists.
Relative entries under ``[paths]`` are resolved against this folder, not the
current working directory. Entries that are URLs (``s3://``, ``gs://``,
``az://``, ``https://``, ...) are kept as is; ``[storage]`` holds the options
used to open them (see config.toml).

Usage::

    from config import CONFIG, PATHS, add_code_dirs
    add_code_dirs()                    # put PATHS["code_dirs"] on sys.path
    emb = PATHS["embeddings"]          # absolute path as a str
"""
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11
    import tomli as tomllib

HERE = Path(__file__).resolve().parent


def _merge(base, override):
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def is_url(value):
    """True for remote locations such as s3://..., gs://..., az://..., https://..."""
    return isinstance(value, str) and "://" in value


def _resolve(value):
    if isinstance(value, list):
        return [_resolve(v) for v in value]
    if is_url(value):                    # remote storage: leave untouched
        return value
    if isinstance(value, str):
        p = Path(value).expanduser()
        return str(p if p.is_absolute() else (HERE / p).resolve())
    return value


def load_config():
    with open(HERE / "config.toml", "rb") as f:
        cfg = tomllib.load(f)
    local = HERE / "config.local.toml"
    if local.exists():
        with open(local, "rb") as f:
            _merge(cfg, tomllib.load(f))
    cfg["paths"] = {k: _resolve(v) for k, v in cfg.get("paths", {}).items()}
    return cfg


CONFIG = load_config()
PATHS = CONFIG["paths"]


def add_code_dirs():
    """Add every directory in PATHS["code_dirs"] to sys.path (in order).

    They go right after this folder, so the scripts here (e.g. omt.py) always take
    precedence over same-named modules or packages in a code directory.
    """
    here = str(HERE)
    pos = sys.path.index(here) + 1 if here in sys.path else 0
    for d in reversed(PATHS.get("code_dirs", [])):
        if d not in sys.path:
            sys.path.insert(pos, d)
