"""Manifeste de traçabilité : relie chaque run à son code (commit git), sa config, sa seed et ses données."""
import hashlib
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_DIR = ROOT / "data" / "snapshot"
PACKAGES = ("torch", "stable-baselines3", "sb3-contrib", "gymnasium", "numpy", "pandas")


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):  # git absent ou hors dépôt : on n'interrompt pas le run
        return None


def _version(pkg):
    try:
        return version(pkg)
    except PackageNotFoundError:
        return None


def data_hashes():
    """SHA-256 de chaque fichier du snapshot hors-ligne (tous lus potentiellement selon univers / features)."""
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(SNAPSHOT_DIR.glob("*.csv.gz"))}


def base_info():
    status = _git("status", "--porcelain")
    return {"git_sha": _git("rev-parse", "HEAD"), "git_dirty": None if status is None else bool(status),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "hostname": platform.node(), "python": sys.version.split()[0],
            "versions": {p: _version(p) for p in PACKAGES}, "data_sha256": data_hashes()}


def _jsonable(o):
    try:
        return o.item()  # scalaires numpy -> float/int
    except (AttributeError, ValueError):
        return str(o)  # le reste (callables, tableaux...) -> chaîne


def write_manifest(path, **fields):
    """Écrit base_info() + fields en JSON ; les objets non sérialisables sont convertis en chaîne."""
    Path(path).write_text(json.dumps({**base_info(), **fields}, indent=2, default=_jsonable, ensure_ascii=False))
