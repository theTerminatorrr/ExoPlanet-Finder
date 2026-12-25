"""Run records shared by the Phase 3 scripts."""
from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def git_state(root: Path) -> dict:
    """Call this BEFORE writing any output, or the run's own files look like changes."""
    def git(*args):
        try:
            return subprocess.run(["git", *args], cwd=root, capture_output=True,
                                  text=True, check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    commit, status = git("rev-parse", "HEAD"), git("status", "--porcelain")
    return {"git_commit": commit or "unknown",
            "uncommitted_changes": "unknown" if status is None else bool(status)}


def environment() -> dict:
    env = {"python": platform.python_version(), "os": platform.platform()}
    for name in ("numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "PyYAML"):
        try:
            env[name] = version(name)
        except PackageNotFoundError:
            env[name] = None
    return env


def new_run(output_root: Path, prefix: str) -> tuple[str, str, Path]:
    now = datetime.now(timezone.utc)
    run_id = now.strftime(f"{prefix}-%Y%m%dT%H%M%S%fZ")
    out = output_root / run_id
    out.mkdir(parents=True, exist_ok=False)  # never overwrite an earlier run
    return run_id, now.isoformat(), out


def save_record(root: Path, out: Path, record: dict) -> None:
    (out / "run_record.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    keys = ("experiment_id", "utc_time", "git_commit", "sha256")
    with (root / "Reports" / "Phase3" / "experiment_log.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps({k: record[k] for k in keys}) + "\n")
