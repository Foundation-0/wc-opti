# SPDX-License-Identifier: Apache-2.0
"""Fail-closed Halo competition submission readiness & schema=1 checker."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import yaml

MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_REPO_DIFF_BYTES = 100 * 1024 * 1024
PINNED_BASE_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
HEX40_RE = re.compile(r"^[0-9a-f]{40}$")

VALID_TRACKS = frozenset({
    "opt-gpt-oss", "opt-gemma", "opt-mistral", "opt-inkling", "opt-meta", "opt-nemotron", "opt-hf",
    "ft-gpt-oss", "ft-gemma", "ft-mistral", "ft-inkling", "ft-meta", "ft-nemotron", "ft-hf",
})
VALID_OPT_CATEGORIES = frozenset({
    "data-processing", "tokenization", "sft-step-time", "async-rl", "weight-sync", "other",
})
VALID_HARDWARE = frozenset({"H100", "H200", "B200", "B300", "RTX 6000 PRO"})
VALID_PARTNERS = frozenset({
    "modal", "baseten", "nebius", "openrouter", "firecrawl", "lovable", "white-circle",
})

EXACT_SCHEMA_KEYS: dict[str, set[str] | None] = {
    "schema": None, "track": None, "partner_tracks": None, "title": None, "description": None,
    "base_commit": None,
    "run": {"command", "config", "gpus", "hardware", "minutes"},
    "result": {"metric", "unit", "baseline", "value", "repeats", "seed", "conditions", "points"},
    "optimization": {"category", "dataset", "subset", "dataset_reason", "post"},
    "finetune": {
        "checkpoint", "recipe", "command", "dataset", "dataset_code",
        "generated_with", "eval_command", "eval_data", "post",
    },
    "partner": {"used", "url", "video"},
    "final_review": None, "trajectories": None, "builds_on": None, "writeup": None,
    "artifacts": None, "agents": None, "notes": None, "limitations": None, "extra": None,
}

# Non-self-matching forbidden patterns (no local user paths, internal IDs, or tokens).
_HOME_NEEDLE = "/" + "home" + "/"
_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("home_path", re.compile(re.escape(_HOME_NEEDLE))),
    ("internal_track", re.compile(r"\bTrack\s+S\d+\b")),
    ("internal_exp", re.compile(r"\bEXP-Q\d+[a-z]?\b")),
    ("internal_sop", re.compile(r"\bSOP-\d+\b")),
    ("internal_cs", re.compile(r"\bCS-\d+\b")),
    ("internal_audit", re.compile(r"\bAUDIT-\d+\b")),
    ("internal_portal_373", re.compile(r"\bPortal\s+373\b")),
    ("github_token", re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{20,}\b")),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
)
_PIP_INSTALL_RE = re.compile(r"(?:^|\s)(?:pip3?|uv\s+pip)\s+install\b")
_SKIP_DIRS = frozenset({".git", ".lake", "__pycache__", ".pytest_cache", ".mypy_cache"})
_TEXT_EXTS = frozenset({".py", ".md", ".yaml", ".yml", ".json", ".toml", ".sh", ".lean", ".txt"})
_HUB_PRIVATE_NOTES = frozenset({"PORTAL_374_WHITECIRCLE_HALO.md"})


def _is_int(val: Any) -> bool:
    return type(val) is int


def _is_num_or_none(val: Any) -> bool:
    return val is None or type(val) in (int, float)


def validate_submission_yaml(path: Path) -> list[str]:
    """Validate strict whitecircle/halo@competition schema: 1 submission manifest."""
    errors: list[str] = []
    try:
        raw = path.read_text(encoding="utf-8")
        data = yaml.safe_load(raw)
    except Exception as exc:
        return [f"{path.name}: failed to parse YAML ({exc})"]
    if not isinstance(data, dict):
        return [f"{path.name}: top-level YAML must be a mapping"]

    top_keys = set(data.keys())
    expected_top = set(EXACT_SCHEMA_KEYS.keys())
    if top_keys != expected_top:
        missing = sorted(expected_top - top_keys)
        extra = sorted(top_keys - expected_top)
        errors.append(f"{path.name}: key mismatch missing={missing} unexpected={extra}")
        return errors

    for section, subkeys in EXACT_SCHEMA_KEYS.items():
        if subkeys is not None:
            sec_val = data.get(section)
            if not isinstance(sec_val, dict):
                errors.append(f"{path.name}: section '{section}' must be a mapping")
            elif set(sec_val.keys()) != subkeys:
                errors.append(
                    f"{path.name}: section '{section}' keys mismatch "
                    f"missing={sorted(subkeys - set(sec_val))} unexpected={sorted(set(sec_val) - subkeys)}"
                )

    if data["schema"] != 1 or type(data["schema"]) is not int:
        errors.append(f"{path.name}: schema must be integer 1")
    if data["track"] not in VALID_TRACKS:
        errors.append(f"{path.name}: invalid track {data['track']!r}")
    if not isinstance(data["base_commit"], str) or not HEX40_RE.match(data["base_commit"]):
        errors.append(f"{path.name}: base_commit must be 40 lowercase hex chars")
    if type(data["final_review"]) is not bool:
        errors.append(f"{path.name}: final_review must be boolean")

    for list_key in ("partner_tracks", "trajectories", "builds_on", "artifacts", "agents"):
        if not isinstance(data[list_key], list):
            errors.append(f"{path.name}: {list_key} must be a list")
    if isinstance(data["partner_tracks"], list):
        bad_p = [p for p in data["partner_tracks"] if p not in VALID_PARTNERS]
        if bad_p:
            errors.append(f"{path.name}: invalid partner_tracks {bad_p}")

    run = data["run"]
    if isinstance(run, dict):
        if not _is_int(run.get("gpus")) or not (1 <= run["gpus"] <= 8):
            errors.append(f"{path.name}: run.gpus must be int in [1, 8]")
        if run.get("hardware") not in VALID_HARDWARE:
            errors.append(f"{path.name}: run.hardware {run.get('hardware')!r} invalid")
        if not _is_num_or_none(run.get("minutes")):
            errors.append(f"{path.name}: run.minutes must be unquoted number or null")
        cmd = str(run.get("command", ""))
        if _PIP_INSTALL_RE.search(cmd):
            errors.append(f"{path.name}: run.command forbids pip install")

    res = data["result"]
    if isinstance(res, dict):
        for nk in ("baseline", "value", "repeats", "seed"):
            if not _is_num_or_none(res.get(nk)):
                errors.append(f"{path.name}: result.{nk} must be unquoted number or null")
        if not isinstance(res.get("points"), list):
            errors.append(f"{path.name}: result.points must be a list")

    if isinstance(data["track"], str) and data["track"].startswith("opt-"):
        cat = data["optimization"].get("category") if isinstance(data["optimization"], dict) else None
        if cat not in VALID_OPT_CATEGORIES:
            errors.append(f"{path.name}: optimization.category {cat!r} invalid")

    extra = data["extra"]
    if not isinstance(extra, dict):
        errors.append(f"{path.name}: extra must be a mapping")
    else:
        for k, v in extra.items():
            if not isinstance(v, str):
                errors.append(f"{path.name}: extra.{k} must be a string (got {type(v).__name__})")
        if not extra.get("model"):
            errors.append(f"{path.name}: extra.model is required")
        if str(data["track"]).startswith("opt-") and not extra.get("reference_row"):
            errors.append(f"{path.name}: extra.reference_row is required for reference opt-* tracks")
    return errors


def check_repo_readiness(
    repo_root: Path, *, check_manifests: bool = True, strict_all: bool = False
) -> dict[str, Any]:
    """Audit file sizes, total budget, zero pip installs, schema=1 manifests, and forbidden patterns."""
    errors: list[str] = []
    excluded_notes: list[str] = []
    files_checked = 0
    total_bytes = 0
    max_file_bytes = 0
    manifests_checked: list[str] = []

    for dirpath, dirnames, filenames in os.walk(repo_root, followlinks=False):
        dirnames[:] = sorted(d for d in dirnames if d not in _SKIP_DIRS)
        for fname in sorted(filenames):
            fpath = Path(dirpath) / fname
            rel = str(fpath.relative_to(repo_root))
            if not strict_all and rel in _HUB_PRIVATE_NOTES:
                excluded_notes.append(rel)
                continue
            if fpath.is_symlink():
                errors.append(f"symlink forbidden: {rel}")
                continue
            st = fpath.stat()
            files_checked += 1
            total_bytes += st.st_size
            max_file_bytes = max(max_file_bytes, st.st_size)
            if st.st_size >= MAX_FILE_BYTES:
                errors.append(f"file >=10 MB ({st.st_size} B): {rel}")
            if fname in ("pyproject.toml", "uv.lock") or re.match(r"^requirements.*\.txt$", fname):
                errors.append(f"new dependency manifest forbidden in overlay: {rel}")
            if fpath.suffix.lower() in _TEXT_EXTS:
                raw_bytes = fpath.read_bytes()
                if b"\r" in raw_bytes:
                    errors.append(f"CRLF detected: {rel}")
                text = raw_bytes.decode("utf-8", errors="strict")
                for pname, pat in _FORBIDDEN_PATTERNS:
                    if pat.search(text):
                        errors.append(f"forbidden pattern ({pname}): {rel}")
                if rel.startswith(("src/", "scripts/", "simulated_submission/")) and fname != Path(__file__).name:
                    if _PIP_INSTALL_RE.search(text):
                        errors.append(f"pip install forbidden in runtime/submission file: {rel}")

    if total_bytes >= MAX_REPO_DIFF_BYTES:
        errors.append(f"total repository size {total_bytes} B >= 100 MB budget")

    if check_manifests:
        sim_dir = repo_root / "simulated_submission"
        yamls = sorted(sim_dir.glob("submission_*.yaml")) if sim_dir.is_dir() else []
        if not yamls:
            errors.append("no simulated_submission/submission_*.yaml templates found")
        for ypath in yamls:
            manifests_checked.append(str(ypath.relative_to(repo_root)))
            errors.extend(validate_submission_yaml(ypath))

    return {
        "passed": len(errors) == 0,
        "files_checked": files_checked,
        "total_bytes": total_bytes,
        "max_file_bytes": max_file_bytes,
        "manifests_checked": manifests_checked,
        "excluded_private_notes": excluded_notes,
        "errors": errors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check Halo competition submission readiness.")
    parser.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--strict-all", action="store_true", help="Do not skip private hub notes.")
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args(argv)
    report = check_repo_readiness(args.repo.resolve(), strict_all=args.strict_all)
    if args.as_json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        status = "PASS" if report["passed"] else "FAIL"
        print(
            f"[readiness] status={status} files={report['files_checked']} "
            f"total_bytes={report['total_bytes']} manifests={len(report['manifests_checked'])} "
            f"errors={len(report['errors'])}"
        )
        for err in report["errors"]:
            print(f"  - {err}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
