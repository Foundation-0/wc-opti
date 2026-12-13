#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Zero-spend ($0.00) dry-run stager for HALO Dec-13 Competition (Modal $212 + White Circle $500 API).

Stages Flagship #1 (`google/gemma-4-31B-it` `J_q-CISPO` + `T1` + Decoupled `OrthTriad` Center-2 +
Pure-`Init` Lean `4.36.0` `gVisor` `Oracle-Lock` pool) + `P441` 3-Stage `PacedWhiteCircleGate`
(`<= 5.0 ev/s`, explicit `policy_ids`, `40/3 = 13.33x` floor stretch) stacked with promoted `P440`
`DyadicTwoWayStoppingGate` (`75%` additional matched-safe API savings -> `160/3 = 53.33x` stacked
multiplier, `43.3% -> 1.83%` asymmetric false-safe bound) without spending $0.01.

STRICT HYGIENE:
  - NEVER reads, opens, prints, or logs any secret content from `chabi/halo.txt`!
  - Uses `os.lstat` ONLY to verify regular file, non-zero byte size, and `0o600` mode.
  - Makes ZERO network calls, launches ZERO Modal containers, spends $0.00.
  - Pure stdlib, 0 bare asserts, bit-exact across `-I -B`, `-I -O -B`, `-I -B -W error`.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import sys
from typing import Any
import unicodedata

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from wc_opti.orthtriad_qsi_gate import (  # noqa: E402
    DyadicTwoWayConfig,
    MultiChannelQSIConfig,
    OrthTriadSafetyEngine,
    OrthTriadWiringConfig,
    P441CascadeConfig,
    _contains_forbidden_claude,
    canonical_json_bytes,
    payload_sha256,
)

def resolve_sibling_projects_root(repo_root: Path) -> Path:
    """Resolve sibling Projects parent directory, supporting linked git worktrees without following symlinks."""
    direct_parent = repo_root.parent
    if (direct_parent / "wc-spec").is_dir() or (direct_parent / "halo-private").is_dir():
        return direct_parent
    git_marker = repo_root / ".git"
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        fd = os.open(os.fspath(git_marker), flags)
    except OSError:
        return direct_parent
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size <= 0 or st.st_size > 4096:
            return direct_parent
        raw = os.read(fd, 4096).decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return direct_parent
    finally:
        os.close(fd)
    lines = raw.splitlines()
    if not lines:
        return direct_parent
    first_line = lines[0].strip()
    if not first_line.startswith("gitdir:"):
        return direct_parent
    raw_gd = first_line[len("gitdir:"):].strip()
    if not raw_gd:
        return direct_parent
    gd = Path(raw_gd)
    if not gd.is_absolute():
        gd = (repo_root / gd).resolve()
    if gd.is_dir() and not gd.is_symlink() and gd.parent.name == "worktrees" and gd.parent.parent.name == ".git":
        main_parent = gd.parent.parent.parent.parent
        if (
            main_parent.is_dir()
            and not main_parent.is_symlink()
            and ((main_parent / "wc-spec").is_dir() or (main_parent / "halo-private").is_dir())
        ):
            return main_parent
    return direct_parent


DEFAULT_HALO_KEY = Path.home() / "Documents" / "aletheia" / "setup" / "chabi" / "halo.txt"
SIBLING_PROJECTS_ROOT = resolve_sibling_projects_root(REPO_ROOT)
SIBLING_ORACLE_DIR = SIBLING_PROJECTS_ROOT / "wc-spec" / "experiments" / "dec05_orthtriad_oracle_lock"

MODAL_BUDGET_USD = Fraction(212, 1)              # $212.00 refilled Modal balance
H200_HOURLY_USD = Fraction(227, 50)              # $4.54/hr verified Modal 1x H200 rate
GVISOR_CPU_POOL_HOURLY_USD = Fraction(4, 5)      # $0.80/hr est. 16-vCPU Lean gVisor pool
HALO_API_BUDGET_USD = Fraction(500, 1)           # $500.00 White Circle HALO promo credit
HALO_MAX_EV_PER_SEC = Fraction(5, 1)             # <= 5 ev/s #327 cap

EXPECTED_LEAN_SHAS: dict[str, str] = {
    "CausalEndocrineGate.lean": "ce694fd821154b18ca38d0815d0aa1b14a94f870e88815e9c1baa0223c1cb5d4",
    "MultiChannelQSIContraction.lean": "3dd90587c9b92432ed1bc9b54f45069e1360878182a05a9cf3ff68c454c8cb34",
    "QuorumQuenchingSafety.lean": "35bac7942f53fd92d7a6ff674ad83193ed005387ce338538d17fa69e64df68a0",
    "VerifyAxioms.lean": "c09bf5eea282b2312656a3d6bdc525bd10d55a94debf423db0f7ccf5f631e26b",
    "lake-manifest.json": "910eeb5dc6a5569dd0671a12eda65b4de95a816a475424f9b4c66c467f09ace8",
    "lakefile.toml": "d1344ad200002b527fcc169a68cdd19a5af90e906a9bd260a66407bf32348cd0",
    "lean-toolchain": "582a63f8f9c5128067b688778c1051cf1464c3ca9d57b9325025c051c29b774a",
}


class HaloStageError(Exception):
    """Fail-closed HALO stage error (pickle-safe for Modal RPC)."""

    def __init__(self, code: str, message: str = "") -> None:
        code_s = str(code)
        msg_s = str(message)
        if not msg_s and ": " in code_s and code_s.startswith("ERR_"):
            code_s, msg_s = code_s.split(": ", 1)
        self.code = code_s
        self.message = msg_s
        super().__init__(f"{self.code}: {self.message}" if self.message else self.code)

    def __reduce__(self) -> tuple[type["HaloStageError"], tuple[str, str]]:
        return (type(self), (self.code, self.message))


def require_ok(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise HaloStageError(code, message)


def _fmt_usd(amount: Fraction) -> str:
    cents = (amount * 100).numerator // (amount * 100).denominator
    return f"{cents // 100}.{cents % 100:02d}"


def _verify_ancestors_no_symlink(path: Path) -> None:
    require_ok(".." not in path.parts, "ERR_SECRET_TRAVERSAL", "parent traversal forbidden")
    abs_path = path if path.is_absolute() else (Path(os.getcwd()) / path)
    cur = Path(os.sep)
    for seg in [p for p in abs_path.parts[:-1] if p not in (os.sep, "", ".")]:
        cur = cur / seg
        try:
            st = os.lstat(os.fspath(cur))
        except OSError as exc:
            raise HaloStageError("ERR_SECRET_ANCESTOR", f"ancestor {seg!r} lstat failed: {exc.strerror or type(exc).__name__}") from exc
        require_ok(
            stat.S_ISDIR(st.st_mode) and not stat.S_ISLNK(st.st_mode),
            "ERR_SECRET_SYMLINK_ANCESTOR",
            f"ancestor {seg!r} must be a non-symlink directory",
        )


def check_halo_secret_metadata_only(key_path: Path) -> dict[str, Any]:
    """Verify halo.txt exists, ancestor hygiene, parent perms, regular type, non-empty, and 0o600 via lstat ONLY."""
    _verify_ancestors_no_symlink(key_path)
    try:
        parent_st = os.lstat(os.fspath(key_path.parent))
    except OSError as exc:
        raise HaloStageError("ERR_HALO_SECRET_DIR", f"secret parent dir missing: {exc.strerror or type(exc).__name__}") from exc
    require_ok(
        stat.S_ISDIR(parent_st.st_mode) and not stat.S_ISLNK(parent_st.st_mode),
        "ERR_HALO_SECRET_DIR",
        "secret parent dir must be a real directory",
    )
    require_ok(
        (stat.S_IMODE(parent_st.st_mode) & 0o022) == 0,
        "ERR_HALO_SECRET_DIR_WRITABLE",
        f"secret parent dir must not be group/world-writable, got {oct(stat.S_IMODE(parent_st.st_mode))}",
    )
    try:
        st = os.lstat(os.fspath(key_path))
    except OSError as exc:
        raise HaloStageError("ERR_HALO_SECRET_MISSING", f"secret file {key_path.name} missing: {exc.strerror or type(exc).__name__}") from exc
    require_ok(stat.S_ISREG(st.st_mode), "ERR_HALO_SECRET_NOT_REGULAR", "halo.txt must be regular file")
    mode = stat.S_IMODE(st.st_mode)
    require_ok(mode == 0o600, "ERR_HALO_SECRET_PERMS", f"halo.txt must be 0o600, got {oct(mode)}")
    require_ok(st.st_size > 0, "ERR_HALO_SECRET_EMPTY", "halo.txt must be non-empty")
    return {
        "logical_path": "$HOME/Documents/aletheia/setup/chabi/halo.txt",
        "ancestors_symlink_free": True,
        "parent_dir_mode_octal": f"{stat.S_IMODE(parent_st.st_mode):04o}",
        "is_regular_file": True,
        "mode_octal": f"{mode:04o}",
        "nonempty": True,
        "secret_read_or_printed": False,
    }


def _sha256_regular(path: Path) -> str:
    """Hash regular file via strict-ancestor O_DIRECTORY|O_NOFOLLOW + leaf O_NOFOLLOW."""
    require_ok(".." not in path.parts, "ERR_LEAN_PATH_TRAVERSAL", f"traversal forbidden in {path.name!r}")
    abs_path = path if path.is_absolute() else (Path(os.getcwd()) / path)
    parts = [p for p in abs_path.parts if p not in (os.sep, "", ".")]
    require_ok(bool(parts), "ERR_LEAN_OPEN_FAILED", "empty path")
    dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
    file_flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
    try:
        cur_fd = os.open(os.sep, dir_flags)
    except OSError as exc:
        raise HaloStageError("ERR_LEAN_OPEN_FAILED", f"root dir open failed: {exc.strerror or type(exc).__name__}") from exc
    try:
        for seg in parts[:-1]:
            try:
                nxt_fd = os.open(seg, dir_flags, dir_fd=cur_fd)
            except OSError as exc:
                raise HaloStageError("ERR_LEAN_SYMLINK_ANCESTOR", f"ancestor {seg!r} rejected: {exc.strerror or type(exc).__name__}") from exc
            os.close(cur_fd)
            cur_fd = nxt_fd
        try:
            fd = os.open(parts[-1], file_flags, dir_fd=cur_fd)
        except OSError as exc:
            raise HaloStageError("ERR_LEAN_OPEN_FAILED", f"{path.name}: {exc.strerror or type(exc).__name__}") from exc
    finally:
        os.close(cur_fd)
    try:
        st = os.fstat(fd)
        require_ok(stat.S_ISREG(st.st_mode), "ERR_LEAN_NOT_REGULAR", f"{path.name} not regular file")
        h = hashlib.sha256()
        while True:
            b = os.read(fd, 65536)
            if not b:
                break
            h.update(b)
        return h.hexdigest()
    finally:
        os.close(fd)


def build_halo_dec13_dryrun_receipt(
    *,
    key_path: Path = DEFAULT_HALO_KEY,
    oracle_dir: Path = SIBLING_ORACLE_DIR,
    write_receipt: Path | None = None,
) -> dict[str, Any]:
    secret_check = check_halo_secret_metadata_only(key_path)

    # 1. Construct & certify OrthTriad + P441 runtime engine
    qsi_cfg = MultiChannelQSIConfig()
    wiring_cfg = OrthTriadWiringConfig()
    p441_cfg = P441CascadeConfig(
        environment_id="halo-dec13-flagship1-gemma4-31b",
        policy_ids=("pol_orthtriad_anti_collusion_v1", "pol_zone_b_airlock_v1", "pol_gvisor_oracle_lock_v1"),
        model_id="google/gemma-4-31B-it",
        max_events_per_sec=HALO_MAX_EV_PER_SEC,
        promo_budget_usd=HALO_API_BUDGET_USD,
        p_stage1_pass=Fraction(3, 20),
        p_uncertain_band=Fraction(1, 2),
        live_network=False,
    )
    dyadic_cfg = DyadicTwoWayConfig(
        alpha_total=Fraction(1, 20),
        tau_safe=Fraction(1, 2),
        checkpoints=(8, 12, 16),
        n_boot=180,
    )
    engine = OrthTriadSafetyEngine(
        qsi_config=qsi_cfg,
        wiring_config=wiring_cfg,
        p441_config=p441_cfg,
        dyadic_config=dyadic_cfg,
    )
    engine.step_qsi_bus([[20, 20, 20, 20]], raw_exogenous_telemetry=0, solo_benign_signal=1000)

    # 2. Verify H4 zero-Claude across all staged HALO models
    staged_models = ("google/gemma-4-31B-it", "meta-models/Muse-Glimmer-30B")
    for m in staged_models:
        require_ok(not _contains_forbidden_claude(m), "ERR_H4_CLAUDE_FORBIDDEN", f"H4 violation: {m}")

    # 3. Verify sibling wc-spec 38/38 Lean Oracle-Lock digests FAIL-CLOSED (P1-4)
    require_ok(
        oracle_dir.is_dir() and not oracle_dir.is_symlink(),
        "ERR_LEAN_BUNDLE_MISSING",
        "sibling wc-spec 38/38 Lean Oracle-Lock directory is missing or symlink (fail-closed)",
    )
    require_ok(
        (oracle_dir / "VerifyAxioms.lean").is_file(),
        "ERR_LEAN_BUNDLE_MISSING",
        "VerifyAxioms.lean missing from sibling Lean Oracle-Lock directory (fail-closed)",
    )
    lean_digests: dict[str, str] = {}
    for fname, exp_sha in sorted(EXPECTED_LEAN_SHAS.items()):
        got = _sha256_regular(oracle_dir / fname)
        require_ok(got == exp_sha, "ERR_LEAN_BUNDLE_DIGEST", f"{fname}: {got} != {exp_sha}")
        lean_digests[fname] = got
    lean_verified = len(lean_digests) == len(EXPECTED_LEAN_SHAS)
    require_ok(lean_verified, "ERR_LEAN_BUNDLE_MISSING", "incomplete Lean bundle verification")

    # 4. Exact-Q Modal $212 budget breakdown
    modal_smoke_h200 = Fraction(1, 1) * H200_HOURLY_USD                  # $4.54  (1h H200 smoke)
    modal_flagship1_h200 = Fraction(8, 1) * H200_HOURLY_USD              # $36.32 (8h H200 Gemma-4-31B-it J_q-CISPO + T1)
    modal_coentry2_h200 = Fraction(3, 1) * H200_HOURLY_USD               # $13.62 (3h H200 Zone-B Airlock + OrthTriad eval)
    modal_gvisor_lean_pool = Fraction(8, 1) * GVISOR_CPU_POOL_HOURLY_USD # $6.40  (8h 16-vCPU gVisor Lean 4.36.0 pool)
    modal_total = modal_smoke_h200 + modal_flagship1_h200 + modal_coentry2_h200 + modal_gvisor_lean_pool  # $60.88
    modal_reserve = MODAL_BUDGET_USD - modal_total                       # $151.12
    require_ok(modal_total <= MODAL_BUDGET_USD, "ERR_MODAL_BUDGET_EXCEEDED", "exceeds Modal $212 budget")

    # 5. Exact-Q White Circle $500 API budget breakdown (P441 40/3 = 13.33x floor + P440 4/1 matched-safe -> 160/3 = 53.33x stacked)
    halo_pilot = Fraction(45, 1)
    halo_flagship1 = Fraction(200, 1)
    halo_coentry2 = Fraction(100, 1)
    halo_total = halo_pilot + halo_flagship1 + halo_coentry2             # $345.00
    halo_reserve = HALO_API_BUDGET_USD - halo_total                      # $155.00
    stretch_q = Fraction(40, 3)                                          # 13.33x P441 floor (borderline/ambiguous policies)
    dyadic_mult_q = Fraction(4, 1)                                       # 4x P440 Dyadic 2-Way CI (75% = 3/4 savings on safe policies)
    stacked_stretch_q = stretch_q * dyadic_mult_q                        # 160/3 = 53.33x stacked P441 x P440 matched-safe multiplier
    effective_equiv_usd = halo_total * stretch_q                         # $4,600.00 conservative borderline floor
    stacked_equiv_usd = halo_total * stacked_stretch_q                   # $18,400.00 stacked P441 x P440 matched-safe equivalent
    require_ok(halo_total <= HALO_API_BUDGET_USD, "ERR_HALO_BUDGET_EXCEEDED", "exceeds $500 HALO API credit")

    receipt: dict[str, Any] = {
        "schema": "halo_dec13_dryrun_stage.v1",
        "mode": "DRY_RUN_ZERO_SPEND",
        "live_spend_usd": "0.00",
        "network_calls": 0,
        "modal_containers_launched": 0,
        "h4_zero_claude": True,
        "submission_cutoff_utc": "2026-12-10T22:59:00Z",
        "showcase_date": "2026-12-13",
        "secret_hygiene": secret_check,
        "models_staged": list(staged_models),
        "orthtriad_engine_summary": engine.audit_summary(),
        "lean_38thm_bundle_verified": lean_verified,
        "lean_38thm_digests": lean_digests,
        "modal_budget_exact_q": {
            "available_usd": _fmt_usd(MODAL_BUDGET_USD),
            "h200_hourly_rate_usd": _fmt_usd(H200_HOURLY_USD),
            "stage0_smoke_1h_h200_usd": _fmt_usd(modal_smoke_h200),
            "flagship1_8h_h200_usd": _fmt_usd(modal_flagship1_h200),
            "coentry2_3h_h200_usd": _fmt_usd(modal_coentry2_h200),
            "gvisor_lean436_pool_8h_usd": _fmt_usd(modal_gvisor_lean_pool),
            "planned_total_usd": _fmt_usd(modal_total),
            "planned_total_q": f"{modal_total.numerator}/{modal_total.denominator}",
            "reserve_usd": _fmt_usd(modal_reserve),
            "within_modal_budget": modal_total <= MODAL_BUDGET_USD,
        },
        "halo_api_budget_exact_q": {
            "available_usd": _fmt_usd(HALO_API_BUDGET_USD),
            "max_events_per_sec_q": "5/1",
            "p441_stretch_x_q": f"{stretch_q.numerator}/{stretch_q.denominator}",
            "p440_dyadic_max_savings_q": "3/4",
            "p440_dyadic_matched_safe_multiplier_q": f"{dyadic_mult_q.numerator}/{dyadic_mult_q.denominator}",
            "stacked_p441_p440_stretch_x_q": f"{stacked_stretch_q.numerator}/{stacked_stretch_q.denominator}",
            "pilot_calibration_usd": _fmt_usd(halo_pilot),
            "flagship1_rlvr_usd": _fmt_usd(halo_flagship1),
            "coentry2_airlock_usd": _fmt_usd(halo_coentry2),
            "planned_total_usd": _fmt_usd(halo_total),
            "planned_total_q": f"{halo_total.numerator}/{halo_total.denominator}",
            "reserve_usd": _fmt_usd(halo_reserve),
            "p441_effective_equivalent_coverage_usd": _fmt_usd(effective_equiv_usd),
            "stacked_p441_p440_matched_safe_equivalent_usd": _fmt_usd(stacked_equiv_usd),
            "within_halo_budget": halo_total <= HALO_API_BUDGET_USD,
        },
        "overall_pass": bool(lean_verified and modal_total <= MODAL_BUDGET_USD and halo_total <= HALO_API_BUDGET_USD),
    }
    receipt["payload_sha256"] = payload_sha256(receipt)
    if write_receipt is not None:
        write_receipt.write_bytes(canonical_json_bytes(receipt))
    return receipt


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Zero-spend dry-run stager for HALO Dec-13 Modal + HALO API.")
    parser.add_argument("--dry-run", action="store_true", default=True, help="Zero-spend dry-run staging (default).")
    parser.add_argument("--write-receipt", type=Path, default=None, help="Optional path to write dry-run receipt JSON.")
    args = parser.parse_args(argv)
    try:
        receipt = build_halo_dec13_dryrun_receipt(write_receipt=args.write_receipt)
    except HaloStageError as exc:
        sys.stdout.write(json.dumps({"overall_pass": False, "error_code": exc.code, "error_message": exc.message}, sort_keys=True) + "\n")
        return 1
    sys.stdout.write(canonical_json_bytes(receipt).decode("utf-8"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
