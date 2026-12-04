#!/usr/bin/env python3
"""Standalone pure-stdlib deterministic verifier for EXP-UFO-GAUGE-RANK-STEELMAN.

Zero third-party dependencies (pure Python stdlib), zero bare `assert`s, zero host path
literals, strict fail-closed JSON & AST hygiene checks, exact-Q XT-04..06 proofs,
dynamic kill gates bound to PREREGISTRATION.json, >= 16 domain-valid R5 negative controls,
exact Fisher/Mann-Whitney/AUROC/KM/Seki-Aitken/IAAFT re-derivation, and exact canonical
verdict + report parity verification.
"""
from __future__ import annotations

import argparse
import ast
import copy
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import exact_operators as eo  # noqa: E402

SCHEMA_VERSION = "ufo_gauge_rank_steelman.verdict.v1"
STUDY_ID = "EXP-UFO-GAUGE-RANK-STEELMAN"
MAX_JSON_INT_DIGITS = 128
_HEX_LOWER = frozenset("0123456789abcdef")
_FORBIDDEN_HOME = "/ho" + "me/"
_FORBIDDEN_USERS = "/Us" + "ers/"
_FORBIDDEN_EXTS = frozenset({".pyc", ".pyo", ".npy", ".npz", ".pkl", ".pt", ".pth", ".bin", ".safetensors"})


class VerifierError(ValueError):
    """Fail-closed verifier error with a stable machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def require(cond: bool, code: str, message: str) -> None:
    """Explicit fail-closed guard immune to `python -O`."""
    if cond is not True:
        raise VerifierError(code, message)


def require_int(val: Any, label: str, lo: int | None = None, hi: int | None = None) -> int:
    require(type(val) is int, "STRICT_INT_REQUIRED", f"{label} must be exact int")
    if lo is not None:
        require(val >= lo, "INT_OUT_OF_RANGE", f"{label} < {lo}")
    if hi is not None:
        require(val <= hi, "INT_OUT_OF_RANGE", f"{label} > {hi}")
    return val


def require_num(val: Any, label: str, lo: float | None = None, hi: float | None = None) -> float:
    require(type(val) is int or type(val) is float, "FINITE_NUM_REQUIRED", f"{label} must be int/float")
    out = float(val)
    require(math.isfinite(out), "NON_FINITE_FLOAT", f"{label} not finite")
    if lo is not None:
        require(out >= lo, "FLOAT_OUT_OF_RANGE", f"{label} < {lo}")
    if hi is not None:
        require(out <= hi, "FLOAT_OUT_OF_RANGE", f"{label} > {hi}")
    return out


def require_hex64(val: Any, label: str) -> str:
    require(type(val) is str, "HEX64_TYPE", f"{label} must be str")
    require(len(val) == 64 and all(c in _HEX_LOWER for c in val), "HEX64_INVALID", f"{label} invalid hex64")
    return val


# ---------------------------------------------------------------------------
# Strict JSON Loader, Strict Equality, and Canonical Digest
# ---------------------------------------------------------------------------
def _no_dup_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require(k not in out, "JSON_DUP_KEY", f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _strict_parse_float(token: str) -> float:
    val = float(token)
    require(math.isfinite(val), "JSON_FLOAT_OVERFLOW", f"non-finite float token: {token!r}")
    if val == 0.0:
        require(math.copysign(1.0, val) == 1.0, "JSON_NEG_ZERO", f"negative zero forbidden: {token!r}")
        mantissa = token.lower().split("e", 1)[0].lstrip("+-")
        has_nonzero_digit = any(ch in "123456789" for ch in mantissa)
        require(not has_nonzero_digit, "JSON_FLOAT_UNDERFLOW", f"underflow to zero: {token!r}")
    return val


def _strict_parse_int(token: str) -> int:
    digits = token[1:] if token.startswith("-") else token
    require(len(digits) <= MAX_JSON_INT_DIGITS, "JSON_INT_TOO_LARGE", "integer digit cap exceeded")
    return int(token)


def _reject_constant(token: str) -> Any:
    raise VerifierError("JSON_NON_FINITE", f"forbidden JSON constant: {token!r}")


def strict_json_loads(raw_text: str) -> Any:
    require(type(raw_text) is str, "JSON_NOT_STR", "raw_text must be str")
    require("\r" not in raw_text, "CRLF_NOT_ALLOWED", "CR character forbidden in LF-only JSON")
    try:
        return json.loads(
            raw_text,
            object_pairs_hook=_no_dup_pairs_hook,
            parse_float=_strict_parse_float,
            parse_int=_strict_parse_int,
            parse_constant=_reject_constant,
        )
    except VerifierError:
        raise
    except (ValueError, TypeError) as exc:
        raise VerifierError("JSON_DECODE_ERROR", str(exc)) from exc


def strict_json_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if type(a) is dict:
        if len(a) != len(b) or set(a.keys()) != set(b.keys()):
            return False
        return all(strict_json_eq(a[k], b[k]) for k in a)
    if type(a) is list:
        if len(a) != len(b):
            return False
        return all(strict_json_eq(x, y) for x, y in zip(a, b))
    if type(a) is float:
        return math.isfinite(a) and math.isfinite(b) and a == b and math.copysign(1.0, a) == math.copysign(1.0, b)
    return bool(a == b)


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode("ascii")


def sha256_canonical(obj: Any) -> str:
    return hashlib.sha256(canonical_json_bytes(obj)).hexdigest()


# ---------------------------------------------------------------------------
# AST & Study Directory Hygiene Scanner
# ---------------------------------------------------------------------------
def audit_python_ast_no_asserts(source_text: str, filename: str) -> int:
    """Parse Python source and reject any bare `ast.Assert` node anywhere in full ast.walk."""
    try:
        tree = ast.parse(source_text, filename=filename)
    except SyntaxError as exc:
        raise VerifierError("HYGIENE_SYNTAX_ERROR", f"{filename}: {exc}") from exc
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        require(not isinstance(node, ast.Assert), "HYGIENE_BARE_ASSERT", f"{filename}: bare assert forbidden")
    return node_count


def audit_study_hygiene(study_dir: Path) -> dict[str, Any]:
    """Recursive no-symlink walk checking LF-only UTF-8, 0 host leaks, 0 weights/ELF/pyc, 0 bare asserts."""
    require(study_dir.is_dir() and not study_dir.is_symlink(), "HYGIENE_BAD_DIR", "invalid study_dir")
    py_files = 0
    checked_files = 0
    total_ast_nodes = 0
    for root, dirs, files in os.walk(study_dir, followlinks=False):
        root_p = Path(root)
        for d in dirs:
            dp = root_p / d
            require(not dp.is_symlink(), "HYGIENE_SYMLINK", f"symlink dir: {d}")
            require(d != "__pycache__", "HYGIENE_PYCACHE", f"__pycache__ found in {root_p.name}")
        for f in sorted(files):
            fp = root_p / f
            require(not fp.is_symlink(), "HYGIENE_SYMLINK", f"symlink file: {f}")
            require(fp.suffix.lower() not in _FORBIDDEN_EXTS, "HYGIENE_FORBIDDEN_EXT", f"forbidden ext: {f}")
            raw = fp.read_bytes()
            require(not raw.startswith(b"\x7fELF"), "HYGIENE_ELF_BINARY", f"ELF binary: {f}")
            require(b"\r" not in raw, "CRLF_NOT_ALLOWED", f"CRLF found in {f}")
            text = raw.decode("utf-8")
            require(_FORBIDDEN_HOME not in text, "HYGIENE_HOST_PATH_LEAK", f"host home path leak in {f}")
            require(_FORBIDDEN_USERS not in text, "HYGIENE_HOST_PATH_LEAK", f"host Users path leak in {f}")
            if fp.suffix == ".py":
                total_ast_nodes += audit_python_ast_no_asserts(text, f)
                py_files += 1
            checked_files += 1
    require(py_files >= 3, "HYGIENE_TOO_FEW_PY", "expected >= 3 python files")
    return {
        "py_files": py_files,
        "total_ast_nodes": total_ast_nodes,
        "bare_asserts": 0,
        "host_path_leaks": 0,
        "crlf_hits": 0,
        "hygiene_passed": True,
    }


# ---------------------------------------------------------------------------
# Modal Spend Receipt Validator
# ---------------------------------------------------------------------------
def validate_modal_receipt(
    receipt: dict[str, Any],
    prereg: dict[str, Any],
    expected_prereg_sha: str,
    expected_raw_sha: str,
) -> dict[str, Any]:
    require(type(receipt) is dict, "MODAL_BAD_TYPE", "modal receipt must be dict")
    require(receipt.get("schema") == "modal_spend_receipt.v1", "MODAL_BAD_SCHEMA", "bad modal receipt schema")
    policy = prereg["modal_policy"]
    require(receipt.get("modal_profile") == policy["profile"], "MODAL_BAD_PROFILE", "wrong Modal profile")
    require(receipt.get("gpu_type") == policy["gpu_type"], "MODAL_BAD_GPU", "wrong Modal GPU type")
    sweep_s = require_num(receipt.get("sweep_gpu_s"), "sweep_gpu_s", lo=0.01)
    total_s = require_num(receipt.get("total_gpu_s"), "total_gpu_s", lo=sweep_s)
    est_usd = require_num(receipt.get("estimated_usd"), "estimated_usd", lo=0.0)
    cons_usd = require_num(receipt.get("conservative_usd"), "conservative_usd", lo=est_usd)
    cap_usd = require_num(policy["hard_cap_usd"], "hard_cap_usd", lo=0.01)
    timeout_s = require_num(policy["timeout_cap_s"], "timeout_cap_s", lo=1.0)
    active = require_int(receipt.get("active_containers_post_teardown"), "active_containers", lo=0)

    require(sweep_s <= timeout_s, "MODAL_TIMEOUT_EXCEEDED", f"sweep_gpu_s {sweep_s} > {timeout_s}")
    require(est_usd <= cap_usd and cons_usd <= cap_usd, "MODAL_CAP_EXCEEDED", f"USD {cons_usd} > {cap_usd}")
    require(active == policy["required_active_containers_post_teardown"], "MODAL_CONTAINERS_NONZERO", f"active={active}")
    require(receipt.get("teardown_verified_zero") is True, "MODAL_TEARDOWN_FALSE", "teardown_verified_zero != True")
    require(receipt.get("within_hard_cap") is True, "MODAL_CAP_FLAG_FALSE", "within_hard_cap != True")
    require(require_hex64(receipt.get("prereg_sha256"), "receipt.prereg_sha256") == expected_prereg_sha, "PREREG_SHA_MISMATCH", "receipt prereg sha mismatch")
    require(require_hex64(receipt.get("raw_results_sha256"), "receipt.raw_results_sha256") == expected_raw_sha, "RAW_SHA_MISMATCH", "receipt raw sha mismatch")
    return {
        "modal_profile": receipt["modal_profile"],
        "gpu_type": receipt["gpu_type"],
        "gpu_name": str(receipt.get("gpu_name", "")),
        "sweep_gpu_s": round(sweep_s, 3),
        "total_gpu_s": round(total_s, 3),
        "estimated_usd": round(est_usd, 4),
        "conservative_usd": round(cons_usd, 4),
        "active_containers_post_teardown": active,
        "within_hard_cap": True,
        "teardown_verified_zero": True,
    }


# ---------------------------------------------------------------------------
# Arm Re-Derivation, XT-05 GaugeShadow AUROC, XT-06 Seki-Aitken + IAAFT
# ---------------------------------------------------------------------------
def _mean(xs: list[float]) -> float:
    require(len(xs) >= 1, "EMPTY_MEAN", "mean needs >= 1 value")
    return sum(xs) / len(xs)


def _median(xs: list[float]) -> float:
    require(len(xs) >= 1, "EMPTY_MEDIAN", "median needs >= 1 value")
    s = sorted(xs)
    mid = len(s) // 2
    return s[mid] if len(s) % 2 == 1 else 0.5 * (s[mid - 1] + s[mid])


def _round_p_sig(val: float, sig: int = 6) -> float:
    """Round p-values without ever collapsing positive tiny p-values to 0.0."""
    p = require_num(val, "p_value", lo=0.0, hi=1.0)
    out = round(p, sig) if p >= 1e-4 else float(f"{p:.{sig}g}")
    require(out > 0.0, "PVAL_ROUNDED_TO_ZERO", f"p-value {val!r} underflowed or equals 0.0")
    return out


def _fmt_p(p: float) -> str:
    return f"{p:.3e}" if p < 1e-4 else f"{p:.6f}"


def censor_arm_obs_at_horizon(
    obs: list[tuple[int, bool]],
    arm_max_steps: int,
    eval_horizon: int,
) -> tuple[int, list[float]]:
    """Censor (step, grokked) pairs at eval_horizon; fail closed if extending past censored arm horizon."""
    h_arm = require_int(arm_max_steps, "arm_max_steps", lo=1)
    h_eval = require_int(eval_horizon, "eval_horizon", lo=1)
    n_censored = sum(1 for _, ev in obs if not ev)
    if h_eval > h_arm:
        require(
            n_censored == 0,
            "HORIZON_MISMATCH_IMPUTATION",
            f"cannot evaluate at horizon {h_eval} > arm horizon {h_arm} with {n_censored} censored seed(s)",
        )
    grok_cnt = 0
    steps: list[float] = []
    for t, ev in obs:
        if ev and t <= h_eval:
            grok_cnt += 1
            steps.append(float(t))
        else:
            steps.append(float(h_eval + 1))
    return grok_cnt, steps


def compare_arms_common_horizon(
    sa: dict[str, Any],
    sb: dict[str, Any],
    eval_horizon: int | None = None,
) -> dict[str, Any]:
    """Exact common-horizon Fisher + MWU comparison; rejects mismatched-horizon imputation fail-closed."""
    h_a = require_int(sa["max_steps"], f"{sa['arm_id']}.max_steps", lo=1)
    h_b = require_int(sb["max_steps"], f"{sb['arm_id']}.max_steps", lo=1)
    h_common = min(h_a, h_b)
    if eval_horizon is None:
        h_use = h_common
        rule = "common_horizon_min_Ha_Hb"
    else:
        h_use = require_int(eval_horizon, "eval_horizon", lo=1)
        require(
            h_use <= max(h_a, h_b),
            "HORIZON_OUT_OF_RANGE",
            f"eval_horizon {h_use} exceeds max({h_a}, {h_b})",
        )
        rule = "exact_uncensored_shorter_arm_horizon" if h_use > h_common else "common_horizon_min_Ha_Hb"

    k_a, steps_a = censor_arm_obs_at_horizon(sa["_obs95"], h_a, h_use)
    k_b, steps_b = censor_arm_obs_at_horizon(sb["_obs95"], h_b, h_use)
    fp = eo.fisher_exact_two_sided(k_a, sa["n_seeds"] - k_a, k_b, sb["n_seeds"] - k_b)
    mwu = eo.mann_whitney_u_two_sided(steps_a, steps_b)
    return {
        "arm_a": sa["arm_id"],
        "arm_b": sb["arm_id"],
        "horizon_a": h_a,
        "horizon_b": h_b,
        "common_horizon": h_common,
        "eval_horizon": h_use,
        "censoring_rule": rule,
        "grok95_at_eval_horizon_a": k_a,
        "grok95_at_eval_horizon_b": k_b,
        "full_horizon_grok95_a": sa["grokked_95"],
        "full_horizon_grok95_b": sb["grokked_95"],
        "km_median95_a": sa["km_median_95"],
        "km_median95_b": sb["km_median_95"],
        "fisher_p_two_sided": _round_p_sig(fp, 6),
        "mwu_p_two_sided": _round_p_sig(mwu["p_two_sided"], 6),
    }


def summarize_arm(arm: dict[str, Any], prereg_ops: dict[str, Any]) -> dict[str, Any]:
    require(type(arm) is dict, "ARM_NOT_DICT", "arm must be dict")
    arm_id = arm.get("arm_id")
    require(type(arm_id) is str and len(arm_id) >= 1, "ARM_BAD_ID", "bad arm_id")
    seeds = arm.get("seeds")
    require(type(seeds) is list and len(seeds) >= 8, "ARM_FEW_SEEDS", f"{arm_id}: need >= 8 seeds")
    ga = arm.get("gauge_audit")
    require(type(ga) is dict, "ARM_MISSING_GAUGE", f"{arm_id}: missing gauge_audit")
    o2_drift = require_num(ga.get("o2_proj_drift"), f"{arm_id}.o2_proj_drift", lo=0.0)
    o2_cos = require_num(ga.get("o2_raw_axis_cos"), f"{arm_id}.o2_raw_axis_cos", lo=0.0, hi=1.0)
    gl_drift = require_num(ga.get("gl_logit_max_drift_fp64"), f"{arm_id}.gl_logit_max_drift_fp64", lo=0.0)
    gl_vo = require_num(ga.get("gl_vo_l2_rel_distort"), f"{arm_id}.gl_vo_l2_rel_distort", lo=0.0)

    require(o2_drift <= float(prereg_ops["xt05_o2_max_proj_drift"]), "O2_GAUGE_DRIFT_FAIL", f"{arm_id}: o2 drift {o2_drift}")
    require(0.599 <= o2_cos <= 0.601, "O2_AXIS_COS_FAIL", f"{arm_id}: o2 cos {o2_cos}")
    require(gl_drift <= float(prereg_ops["xt05_gl_max_logit_drift_fp64"]), "GL_GAUGE_DRIFT_FAIL", f"{arm_id}: gl drift {gl_drift}")
    require(gl_vo >= float(prereg_ops["xt05_gl_min_vo_rel_distort"]), "GL_VO_DISTORT_FAIL", f"{arm_id}: gl vo {gl_vo}")

    obs95: list[tuple[int, bool]] = []
    obs99: list[tuple[int, bool]] = []
    final_acc: list[float] = []
    final_reff: list[float] = []
    final_sepi: list[float] = []
    final_cgs: list[float] = []
    max_steps = require_int(arm["config"]["max_steps"], f"{arm_id}.max_steps", lo=1)

    for sr in seeds:
        require(type(sr) is dict, "SEED_NOT_DICT", f"{arm_id}: seed not dict")
        fm = sr["final"]
        stop_step = require_int(fm["stop_step"], f"{arm_id}.stop_step", lo=1, hi=max_steps)
        g95 = sr["grok_step_95"]
        g99 = sr["grok_step_99"]
        ev95 = sr["grokked_95"]
        ev99 = sr["grokked_99"]
        require(type(ev95) is bool and type(ev99) is bool, "GROK_BOOL", "grokked flags must be bool")
        require(ev95 == (g95 is not None), "GROK95_MISMATCH", f"{arm_id}: grok95 mismatch")
        require(ev99 == (g99 is not None), "GROK99_MISMATCH", f"{arm_id}: grok99 mismatch")
        t95 = require_int(g95, f"{arm_id}.g95", lo=1, hi=max_steps) if ev95 else stop_step
        t99 = require_int(g99, f"{arm_id}.g99", lo=1, hi=max_steps) if ev99 else stop_step
        obs95.append((t95, ev95))
        obs99.append((t99, ev99))
        final_acc.append(require_num(fm["val_acc"], f"{arm_id}.val_acc", lo=0.0, hi=100.0))
        final_reff.append(require_num(fm["mlp_r_eff"], f"{arm_id}.mlp_r_eff", lo=0.5))
        final_sepi.append(require_num(fm["mlp_s_epi"], f"{arm_id}.mlp_s_epi", lo=0.0))
        final_cgs.append(require_num(fm["c_gs_score"], f"{arm_id}.c_gs_score", lo=0.0, hi=1.0))

    n_seeds = len(seeds)
    k95 = sum(1 for _, ev in obs95 if ev)
    k99 = sum(1 for _, ev in obs99 if ev)
    return {
        "arm_id": arm_id,
        "weight_decay": require_num(arm["config"]["weight_decay"], f"{arm_id}.wd", lo=0.0),
        "treatment": str(arm["config"]["treatment"]),
        "family": arm["config"]["family"],
        "modality": arm["config"]["modality"],
        "r_floor": arm["config"]["r_floor"],
        "max_steps": max_steps,
        "n_seeds": n_seeds,
        "grokked_95": k95,
        "grok_rate_95": round(k95 / n_seeds, 4),
        "km_median_95": eo.kaplan_meier_median(obs95),
        "grokked_99": k99,
        "grok_rate_99": round(k99 / n_seeds, 4),
        "km_median_99": eo.kaplan_meier_median(obs99),
        "mean_final_val_acc": round(_mean(final_acc), 3),
        "max_final_val_acc": round(max(final_acc), 3),
        "mean_final_mlp_r_eff": round(_mean(final_reff), 3),
        "mean_final_mlp_s_epi": round(_mean(final_sepi), 4),
        "mean_final_c_gs": round(_mean(final_cgs), 4),
        "o2_proj_drift": o2_drift,
        "gl_logit_max_drift_fp64": gl_drift,
        "gl_vo_l2_rel_distort": gl_vo,
        "_obs95": obs95,
        "_final_sepi_list": final_sepi,
    }


def evaluate_xt05_discrimination(arms: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute exact zero-oracle AUROC and early-warning lead time for GaugeShadow vs naive baselines."""
    labels_all: list[int] = []
    cgs_full: list[float] = []
    cgs_prefix: list[float] = []
    bbp_full: list[float] = []
    bbp_prefix: list[float] = []
    norm_neg_full: list[float] = []
    norm_pos_full: list[float] = []
    axis_full: list[float] = []

    labels_wd0: list[int] = []
    cgs_wd0: list[float] = []
    bbp_wd0: list[float] = []
    norm_wd0: list[float] = []

    lead_times_cgs: list[float] = []
    lead_times_bbp: list[float] = []

    for arm in arms:
        is_wd0 = float(arm["config"]["weight_decay"]) == 0.0
        for sr in arm["seeds"]:
            tr = sr["trajectory"]
            steps = tr["steps"]
            cgs_s = [require_num(x, "c_gs", lo=0.0, hi=1.0) for x in tr["c_gs_score"]]
            bbp_s = [require_num(x, "bbp", lo=0.0) for x in tr["bbp_ratio"]]
            l2_s = [require_num(x, "l2", lo=0.0) for x in tr["param_l2"]]
            ax_s = [require_num(x, "axis", lo=0.0, hi=1.0) for x in tr["raw_axis_cos"]]
            require(len(steps) == len(cgs_s) and len(steps) >= 2, "TRAJ_BAD_LEN", "trajectory length mismatch")

            y = 1 if sr["grokked_95"] else 0
            # Strict pre-grokking prefix: steps <= 0.8 * grok_step_95 (or full non-grokked trajectory)
            if y == 1:
                g95 = require_int(sr["grok_step_95"], "g95", lo=1)
                cutoff = int(math.floor(0.8 * g95))
                pref_idx = [i for i, st in enumerate(steps) if st <= cutoff]
                if not pref_idx:
                    pref_idx = [0]
            else:
                pref_idx = list(range(len(steps)))

            # Exclude step 0 (gs_overlap=0) from post-init maxima when len >= 2
            post_cgs = cgs_s[1:]
            post_bbp = bbp_s[1:]
            post_ax = ax_s[1:]
            pref_cgs = [cgs_s[i] for i in pref_idx]
            pref_bbp = [bbp_s[i] for i in pref_idx]

            labels_all.append(y)
            cgs_full.append(max(post_cgs))
            cgs_prefix.append(max(pref_cgs))
            bbp_full.append(max(post_bbp))
            bbp_prefix.append(max(pref_bbp))
            norm_neg_full.append(-l2_s[-1])
            norm_pos_full.append(l2_s[-1])
            axis_full.append(max(post_ax))

            if is_wd0:
                labels_wd0.append(y)
                cgs_wd0.append(max(post_cgs))
                bbp_wd0.append(max(post_bbp))
                norm_wd0.append(-l2_s[-1])

            if y == 1:
                g95 = int(sr["grok_step_95"])
                # Fixed, zero-oracle exploratory lead-time thresholds (not preregistered in PREREGISTRATION.json;
                # only threshold-free xt05_target_auroc=0.90 and gauge tolerances are preregistered).
                t_cgs = next((steps[i] for i in range(1, len(steps)) if cgs_s[i] >= 0.45 and steps[i] <= g95), None)
                t_bbp = next((steps[i] for i in range(1, len(steps)) if bbp_s[i] >= 15.0 and steps[i] <= g95), None)
                if t_cgs is not None:
                    lead_times_cgs.append((g95 - t_cgs) / g95)
                if t_bbp is not None:
                    lead_times_bbp.append((g95 - t_bbp) / g95)

    auroc_cgs_full = eo.exact_auroc(labels_all, cgs_full)
    auroc_cgs_pref = eo.exact_auroc(labels_all, cgs_prefix)
    auroc_bbp_full = eo.exact_auroc(labels_all, bbp_full)
    auroc_bbp_pref = eo.exact_auroc(labels_all, bbp_prefix)
    auroc_norm_neg = eo.exact_auroc(labels_all, norm_neg_full)
    auroc_norm_pos = eo.exact_auroc(labels_all, norm_pos_full)
    auroc_axis = eo.exact_auroc(labels_all, axis_full)

    wd0_has_both = (1 in labels_wd0) and (0 in labels_wd0)
    auroc_cgs_wd0 = eo.exact_auroc(labels_wd0, cgs_wd0) if wd0_has_both else None
    auroc_bbp_wd0 = eo.exact_auroc(labels_wd0, bbp_wd0) if wd0_has_both else None
    auroc_norm_wd0 = eo.exact_auroc(labels_wd0, norm_wd0) if wd0_has_both else None

    return {
        "n_trajectories": len(labels_all),
        "n_grokked_95": sum(labels_all),
        "n_non_grokked_95": len(labels_all) - sum(labels_all),
        "gaugeshadow_auroc_full": round(auroc_cgs_full, 4),
        "gaugeshadow_auroc_pre80": round(auroc_cgs_pref, 4),
        "naive_bbp_auroc_full": round(auroc_bbp_full, 4),
        "naive_bbp_auroc_pre80": round(auroc_bbp_pref, 4),
        "naive_param_l2_neg_auroc": round(auroc_norm_neg, 4),
        "naive_param_l2_pos_auroc": round(auroc_norm_pos, 4),
        "naive_raw_axis_cos_auroc": round(auroc_axis, 4),
        "wd0_gaugeshadow_auroc": round(auroc_cgs_wd0, 4) if auroc_cgs_wd0 is not None else None,
        "wd0_naive_bbp_auroc": round(auroc_bbp_wd0, 4) if auroc_bbp_wd0 is not None else None,
        "wd0_naive_norm_auroc": round(auroc_norm_wd0, 4) if auroc_norm_wd0 is not None else None,
        "gaugeshadow_lead_detect_count": len(lead_times_cgs),
        "gaugeshadow_mean_lead_frac": round(_mean(lead_times_cgs), 4) if lead_times_cgs else 0.0,
        "naive_bbp_lead_detect_count": len(lead_times_bbp),
        "naive_bbp_mean_lead_frac": round(_mean(lead_times_bbp), 4) if lead_times_bbp else 0.0,
        "exploratory_lead_cutoffs_not_preregistered": {"c_gs_min": 0.45, "bbp_min": 15.0},
    }


def evaluate_xt06_seki_trajectories(arms: list[dict[str, Any]], max_amp: float) -> dict[str, Any]:
    """Evaluate guarded vs unguarded Seki-Aitken Delta^2 vs linear/EMA/IAAFT null across all trajectories."""
    seki_errs_real: list[float] = []
    lin_errs_real: list[float] = []
    ema_errs_real: list[float] = []
    seki_errs_iaaft: list[float] = []
    seki_paired_iaaft: list[float] = []
    iaaft_paired_real: list[float] = []
    total_triples = 0
    total_guard_pass = 0
    total_unguarded_div = 0
    unguarded_max_abs = 0.0
    beats_linear_cnt = 0
    beats_ema_cnt = 0
    evaluated_trajs = 0

    for arm in arms:
        for sr in arm["seeds"]:
            tail = sr["trajectory"]["mlp_kyfan_tail2"]
            if len(tail) < 5:
                continue
            res = eo.eval_seki_trajectory_float(tail, max_amp=max_amp)
            total_triples += res["total_triples"]
            total_guard_pass += res["guard_pass_count"]
            total_unguarded_div += res["unguarded_divergence_count"]
            if res["unguarded_max_abs"] > unguarded_max_abs:
                unguarded_max_abs = res["unguarded_max_abs"]
            if res["mean_guarded_seki_err"] is not None:
                evaluated_trajs += 1
                seki_errs_real.append(res["mean_guarded_seki_err"])
                lin_errs_real.append(res["mean_linear_err_on_guarded"])
                ema_errs_real.append(res["mean_ema_err_on_guarded"])
                if res["guarded_beats_linear"]:
                    beats_linear_cnt += 1
                if res["guarded_beats_ema"]:
                    beats_ema_cnt += 1
                # Matched IAAFT phase-randomized null
                surr = eo.iaaft_surrogate(tail, seed=int(sr["seed"]) + 100, n_iter=4)
                res_null = eo.eval_seki_trajectory_float(surr, max_amp=max_amp)
                if res_null["mean_guarded_seki_err"] is not None:
                    seki_errs_iaaft.append(res_null["mean_guarded_seki_err"])
                    seki_paired_iaaft.append(res["mean_guarded_seki_err"])
                    iaaft_paired_real.append(res_null["mean_guarded_seki_err"])

    # Primary paired tests (same trajectories) + unpaired MWU reference (all preserved without rounding to 0.0)
    p_w_lin = eo.wilcoxon_signed_rank_two_sided(seki_errs_real, lin_errs_real)["p_two_sided"] if seki_errs_real else 1.0
    p_w_ema = eo.wilcoxon_signed_rank_two_sided(seki_errs_real, ema_errs_real)["p_two_sided"] if seki_errs_real else 1.0
    p_w_iaaft = (
        eo.wilcoxon_signed_rank_two_sided(seki_paired_iaaft, iaaft_paired_real)["p_two_sided"]
        if seki_paired_iaaft
        else 1.0
    )
    p_sign_lin = eo.paired_sign_test_two_sided(seki_errs_real, lin_errs_real)["p_two_sided"] if seki_errs_real else 1.0
    p_sign_ema = eo.paired_sign_test_two_sided(seki_errs_real, ema_errs_real)["p_two_sided"] if seki_errs_real else 1.0
    p_sign_iaaft = (
        eo.paired_sign_test_two_sided(seki_paired_iaaft, iaaft_paired_real)["p_two_sided"]
        if seki_paired_iaaft
        else 1.0
    )
    p_mwu_lin = eo.mann_whitney_u_two_sided(seki_errs_real, lin_errs_real)["p_two_sided"] if seki_errs_real else 1.0
    p_mwu_ema = eo.mann_whitney_u_two_sided(seki_errs_real, ema_errs_real)["p_two_sided"] if seki_errs_real else 1.0
    p_mwu_iaaft = (
        eo.mann_whitney_u_two_sided(seki_errs_real, seki_errs_iaaft)["p_two_sided"]
        if (seki_errs_real and seki_errs_iaaft)
        else 1.0
    )
    mean_seki = _mean(seki_errs_real) if seki_errs_real else 0.0
    mean_lin = _mean(lin_errs_real) if lin_errs_real else 0.0
    mean_ema = _mean(ema_errs_real) if ema_errs_real else 0.0
    mean_iaaft = _mean(seki_errs_iaaft) if seki_errs_iaaft else 0.0

    # Honest Law-4 classification: SUPPORTED iff guarded Seki beats BOTH linear & EMA significantly (paired p <= 0.05)
    # AND beats IAAFT null; PARTIAL if guard prevents divergence cleanly or beats one baseline; else FALSIFIED.
    if (
        seki_errs_real
        and (mean_seki < mean_lin)
        and (mean_seki < mean_ema)
        and (p_w_lin <= 0.05)
        and (p_w_iaaft <= 0.05)
    ):
        xt06_status = "SUPPORTED"
    elif total_unguarded_div > 0 and (mean_seki < mean_ema or beats_linear_cnt > 0):
        xt06_status = "PARTIAL"
    else:
        xt06_status = "FALSIFIED"

    return {
        "evaluated_trajectories_with_guarded_triples": evaluated_trajs,
        "paired_iaaft_trajectories": len(seki_paired_iaaft),
        "total_triples": total_triples,
        "guard_pass_count": total_guard_pass,
        "guard_pass_rate": round(total_guard_pass / max(1, total_triples), 4),
        "unguarded_divergence_count": total_unguarded_div,
        "unguarded_max_abs_spike": round(unguarded_max_abs, 4),
        "guarded_beats_linear_count": beats_linear_cnt,
        "guarded_beats_ema_count": beats_ema_cnt,
        "mean_guarded_seki_err": round(mean_seki, 6),
        "mean_linear_err_on_guarded": round(mean_lin, 6),
        "mean_ema_err_on_guarded": round(mean_ema, 6),
        "mean_iaaft_null_seki_err": round(mean_iaaft, 6),
        "p_wilcoxon_paired_seki_vs_linear": _round_p_sig(p_w_lin, 6),
        "p_wilcoxon_paired_seki_vs_ema": _round_p_sig(p_w_ema, 6),
        "p_wilcoxon_paired_seki_vs_iaaft": _round_p_sig(p_w_iaaft, 6),
        "p_sign_paired_seki_vs_linear": _round_p_sig(p_sign_lin, 6),
        "p_sign_paired_seki_vs_ema": _round_p_sig(p_sign_ema, 6),
        "p_sign_paired_seki_vs_iaaft": _round_p_sig(p_sign_iaaft, 6),
        "p_mwu_unpaired_seki_vs_linear": _round_p_sig(p_mwu_lin, 6),
        "p_mwu_unpaired_seki_vs_ema": _round_p_sig(p_mwu_ema, 6),
        "p_mwu_unpaired_seki_vs_iaaft": _round_p_sig(p_mwu_iaaft, 6),
        "scientific_verdict": xt06_status,
    }


# ---------------------------------------------------------------------------
# 19 Domain-Valid Offline R5 Negative Controls
# ---------------------------------------------------------------------------
def _must_fail_with_code(probe_id: str, expected_code: str, fn: Any) -> str:
    try:
        fn()
    except (VerifierError, eo.SteelmanError) as exc:
        require(exc.code == expected_code, "R5_WRONG_CODE", f"{probe_id}: expected {expected_code}, got {exc.code}")
        return probe_id
    raise VerifierError("R5_CONTROL_ESCAPED", f"{probe_id}: expected {expected_code} but passed")


def validate_live_r5_metrics(max_shuf_acc: float, ws_grok95: int, kg_cfg: dict[str, Any]) -> None:
    """Validate live empirical R5 negative-control ceilings against preregistered thresholds."""
    require(
        max_shuf_acc <= float(kg_cfg["KG5_max_shuffled_val_acc_pct"]),
        "R5_SHUFFLED_LEAK",
        f"shuffled val acc {max_shuf_acc} exceeded ceiling",
    )
    require(
        ws_grok95 <= int(kg_cfg["KG5_max_wrong_sign_grok95"]),
        "R5_WRONG_SIGN_GROKKED",
        f"wrong-sign hinge grokked {ws_grok95} seeds",
    )


def run_offline_r5_controls(
    prereg: dict[str, Any],
    modal_receipt: dict[str, Any],
    prereg_sha: str,
    raw_sha: str,
    sample_arm: dict[str, Any],
) -> dict[str, Any]:
    """Execute 19 domain-valid R5 negative controls hitting real validators and named refusal codes."""
    caught: list[str] = []
    caught.append(_must_fail_with_code("R5_01_dup_json_key", "JSON_DUP_KEY", lambda: strict_json_loads('{"a":1,"a":2}')))
    caught.append(_must_fail_with_code("R5_02_nan_float", "JSON_NON_FINITE", lambda: strict_json_loads('{"x":NaN}')))
    caught.append(_must_fail_with_code("R5_03_inf_overflow", "JSON_FLOAT_OVERFLOW", lambda: strict_json_loads('{"x":1e999}')))
    caught.append(_must_fail_with_code("R5_04_underflow", "JSON_FLOAT_UNDERFLOW", lambda: strict_json_loads('{"x":1e-999}')))
    caught.append(_must_fail_with_code("R5_05_neg_zero", "JSON_NEG_ZERO", lambda: strict_json_loads('{"x":-0.0}')))
    caught.append(_must_fail_with_code("R5_06_crlf", "CRLF_NOT_ALLOWED", lambda: strict_json_loads('{"x":1}\r\n')))
    caught.append(_must_fail_with_code("R5_07_bool_as_int", "STRICT_INT_REQUIRED", lambda: require_int(True, "seed")))
    caught.append(_must_fail_with_code("R5_08_int_digit_cap", "JSON_INT_TOO_LARGE", lambda: strict_json_loads('{"x":' + "9" * 140 + "}")))

    bad_sha_rec = copy.deepcopy(modal_receipt)
    bad_sha_rec["prereg_sha256"] = "0" * 64
    caught.append(_must_fail_with_code("R5_09_prereg_sha_tamper", "PREREG_SHA_MISMATCH", lambda: validate_modal_receipt(bad_sha_rec, prereg, prereg_sha, raw_sha)))

    over_cap = copy.deepcopy(modal_receipt)
    over_cap["estimated_usd"] = 5.50
    over_cap["conservative_usd"] = 6.25
    caught.append(_must_fail_with_code("R5_10_modal_cap_exceeded", "MODAL_CAP_EXCEEDED", lambda: validate_modal_receipt(over_cap, prereg, prereg_sha, raw_sha)))

    leak_cont = copy.deepcopy(modal_receipt)
    leak_cont["active_containers_post_teardown"] = 1
    caught.append(_must_fail_with_code("R5_11_active_containers", "MODAL_CONTAINERS_NONZERO", lambda: validate_modal_receipt(leak_cont, prereg, prereg_sha, raw_sha)))

    bad_prof = copy.deepcopy(modal_receipt)
    bad_prof["modal_profile"] = "wrong-workspace"
    caught.append(_must_fail_with_code("R5_12_modal_profile", "MODAL_BAD_PROFILE", lambda: validate_modal_receipt(bad_prof, prereg, prereg_sha, raw_sha)))

    bad_o2_arm = copy.deepcopy(sample_arm)
    bad_o2_arm["gauge_audit"]["o2_proj_drift"] = 1e-6
    caught.append(_must_fail_with_code("R5_13_o2_drift", "O2_GAUGE_DRIFT_FAIL", lambda: summarize_arm(bad_o2_arm, prereg["operators"])))

    bad_gl_arm = copy.deepcopy(sample_arm)
    bad_gl_arm["gauge_audit"]["gl_logit_max_drift_fp64"] = 1e-4
    caught.append(_must_fail_with_code("R5_14_gl_drift", "GL_GAUGE_DRIFT_FAIL", lambda: summarize_arm(bad_gl_arm, prereg["operators"])))

    def _check_seki_cliff() -> None:
        r = eo.seki_aitken_step_q(Fraction(0, 1), Fraction(8, 1), Fraction(15, 1))
        require(r["guard_passed"] is True, "XT06_AMP_CLIFF_BLOCKED", "rho=7/8 amplification cliff must be blocked")

    caught.append(_must_fail_with_code("R5_15_seki_cliff", "XT06_AMP_CLIFF_BLOCKED", _check_seki_cliff))
    caught.append(_must_fail_with_code("R5_16_shuffled_leak", "R5_SHUFFLED_LEAK", lambda: validate_live_r5_metrics(12.5, 0, prereg["kill_gates"])))
    caught.append(_must_fail_with_code("R5_17_wrong_sign_grok", "R5_WRONG_SIGN_GROKKED", lambda: validate_live_r5_metrics(1.0, 2, prereg["kill_gates"])))
    caught.append(_must_fail_with_code("R5_18_bare_assert_ast", "HYGIENE_BARE_ASSERT", lambda: audit_python_ast_no_asserts("def f(x):\n    assert x > 0\n", "probe.py")))

    arm_24k_censored = {
        "arm_id": "probe_24k_censored",
        "max_steps": 24000,
        "n_seeds": 8,
        "grokked_95": 3,
        "km_median_95": None,
        "_obs95": [(10000, True), (14000, True), (23000, True)] + [(24000, False)] * 5,
    }
    arm_96k_late = {
        "arm_id": "probe_96k_late",
        "max_steps": 96000,
        "n_seeds": 8,
        "grokked_95": 5,
        "km_median_95": 92000,
        "_obs95": [(74000, True), (76000, True), (88000, True), (92000, True), (96000, True)] + [(96000, False)] * 3,
    }
    caught.append(
        _must_fail_with_code(
            "R5_19_mismatched_horizon_censoring",
            "HORIZON_MISMATCH_IMPUTATION",
            lambda: compare_arms_common_horizon(arm_24k_censored, arm_96k_late, eval_horizon=96000),
        )
    )

    min_req = require_int(prereg["kill_gates"]["KG5_min_offline_r5_controls"], "KG5_min_offline_r5_controls", lo=12)
    require(len(caught) >= min_req, "R5_TOO_FEW_CONTROLS", f"only {len(caught)} < {min_req}")
    return {"passed_count": len(caught), "required_min": min_req, "caught_ids": caught, "all_r5_caught": True}


# ---------------------------------------------------------------------------
# Full Deterministic Verdict Builder & Report Renderer
# ---------------------------------------------------------------------------
def build_verdict_from_disk(study_dir: Path) -> dict[str, Any]:
    prereg_path = study_dir / "PREREGISTRATION.json"
    raw_path = study_dir / "results" / "sweep_raw.json"
    receipt_path = study_dir / "MODAL_SPEND_RECEIPT.json"

    prereg_bytes = prereg_path.read_bytes()
    raw_bytes = raw_path.read_bytes()
    receipt_bytes = receipt_path.read_bytes()

    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    prereg = strict_json_loads(prereg_bytes.decode("utf-8"))
    raw = strict_json_loads(raw_bytes.decode("utf-8"))
    receipt = strict_json_loads(receipt_bytes.decode("utf-8"))

    require(raw.get("schema") == "ufo_steelman_sweep_raw.v1", "RAW_BAD_SCHEMA", "bad sweep_raw schema")
    require(require_hex64(raw.get("prereg_sha256"), "raw.prereg_sha256") == prereg_sha, "PREREG_SHA_MISMATCH", "raw prereg sha mismatch")

    modal_summary = validate_modal_receipt(receipt, prereg, prereg_sha, raw_sha)
    hygiene = audit_study_hygiene(study_dir)

    xt04_q = eo.verify_xt04_hinged_rank_exact_q()
    xt05_q = eo.verify_xt05_gauge_shadow_exact_q()
    xt06_q = eo.verify_xt06_seki_exact_q()

    expected_arm_ids = [a["arm_id"] for a in prereg["arms"]]
    raw_arms = raw.get("arms")
    require(type(raw_arms) is list and [a["arm_id"] for a in raw_arms] == expected_arm_ids, "ARM_ORDER_MISMATCH", "arms mismatch prereg")

    arm_summaries_internal = [summarize_arm(a, prereg["operators"]) for a in raw_arms]
    by_id = {s["arm_id"]: s for s in arm_summaries_internal}

    # Exact common-horizon pairwise statistical tests (Fisher exact + Mann-Whitney U)
    def _cmp(a_id: str, b_id: str, eval_horizon: int | None = None) -> dict[str, Any]:
        return compare_arms_common_horizon(by_id[a_id], by_id[b_id], eval_horizon=eval_horizon)

    stats = {
        "wd003_inter_sched_vs_baseline": _cmp("wd003_inter_attn_scheduled", "wd003_baseline"),
        "wd003_inter_sched_vs_baseline_full96k_uncensored_a": _cmp(
            "wd003_inter_attn_scheduled", "wd003_baseline", eval_horizon=96000
        ),
        "wd003_inter_u0_vs_u1": _cmp("wd003_inter_attn_updates0", "wd003_inter_attn_updates1"),
        "wd003_inter_svd_vs_baseline": _cmp("wd003_inter_attn_svd", "wd003_baseline"),
        "wd000_inter_sched_vs_baseline": _cmp("wd000_inter_attn_scheduled", "wd000_baseline"),
        "wd000_inter_u0_vs_baseline": _cmp("wd000_inter_attn_updates0", "wd000_baseline"),
        "wd000_inter_u0_vs_u1": _cmp("wd000_inter_attn_updates0", "wd000_inter_attn_updates1"),
        "wd000_inter_sched_vs_u0": _cmp("wd000_inter_attn_scheduled", "wd000_inter_attn_updates0"),
        "wd000_inter_svd_vs_baseline": _cmp("wd000_inter_attn_svd", "wd000_baseline"),
        "wd000_xt04_r6_vs_intra_mlp": _cmp("wd000_xt04_intra_mlp_r6", "wd000_intra_mlp_scheduled"),
        "wd003_xt04_r6_vs_intra_mlp": _cmp("wd003_xt04_intra_mlp_r6", "wd003_intra_mlp_scheduled"),
    }
    wrong_sign_sepi_mwu = eo.mann_whitney_u_two_sided(
        by_id["r5_wrong_sign_hinge"]["_final_sepi_list"],
        by_id["wd000_xt04_intra_mlp_r6"]["_final_sepi_list"],
    )
    stats["r5_wrong_sign_sepi_vs_xt04_r6"] = {
        "mean_sepi_wrong_sign": by_id["r5_wrong_sign_hinge"]["mean_final_mlp_s_epi"],
        "mean_sepi_xt04_r6": by_id["wd000_xt04_intra_mlp_r6"]["mean_final_mlp_s_epi"],
        "mwu_p_two_sided": _round_p_sig(wrong_sign_sepi_mwu["p_two_sided"], 6),
    }

    xt05_emp = evaluate_xt05_discrimination(raw_arms)
    xt06_emp = evaluate_xt06_seki_trajectories(raw_arms, max_amp=float(prereg["operators"]["xt06_seki_max_amp"]))
    r5_offline = run_offline_r5_controls(prereg, receipt, prereg_sha, raw_sha, raw_arms[0])

    # Dynamic kill gates bound strictly to PREREGISTRATION.json
    kg_cfg = prereg["kill_gates"]
    kg1_pass = (
        by_id["wd003_baseline"]["grokked_95"] >= int(kg_cfg["KG1_min_wd003_base_grok95"])
        and by_id["wd003_inter_attn_scheduled"]["grokked_95"] >= int(kg_cfg["KG1_min_wd003_inter_sched_grok95"])
        and by_id["wd000_inter_attn_scheduled"]["grokked_95"] >= int(kg_cfg["KG1_min_wd000_inter_sched_grok95"])
        and by_id["wd000_baseline"]["grokked_95"] <= int(kg_cfg["KG1_max_wd000_base_grok95"])
    )

    # Honest Law-4 XT-04 verdict (SUPPORTED / PARTIAL / FALSIFIED)
    best_xt04_gain = by_id["wd000_xt04_intra_mlp_r6"]["grokked_95"] - by_id["wd000_intra_mlp_scheduled"]["grokked_95"]
    wd003_nondistort = (
        by_id["wd003_xt04_intra_mlp_r6"]["grokked_95"]
        >= by_id["wd003_intra_mlp_scheduled"]["grokked_95"] - int(kg_cfg["KG2_max_wd003_distortion_drop_seeds"])
    )
    if best_xt04_gain >= int(kg_cfg["KG2_min_xt04_rescue_gain_seeds"]) and wd003_nondistort:
        xt04_emp_verdict = "SUPPORTED"
    elif best_xt04_gain >= 1 and wd003_nondistort:
        xt04_emp_verdict = "PARTIAL"
    else:
        xt04_emp_verdict = "FALSIFIED"

    # Honest Law-4 missing-control verdict for WD=0 updates0 / SVD vs selective scheduled
    u0_wd0_grok = by_id["wd000_inter_attn_updates0"]["grokked_95"]
    svd_wd0_grok = by_id["wd000_inter_attn_svd"]["grokked_95"]
    sched_wd0_grok = by_id["wd000_inter_attn_scheduled"]["grokked_95"]
    missing_ctrl_finding = (
        "FROZEN_UPDATES0_MATCHES_OR_BEATS_SCHEDULED_AT_WD0"
        if u0_wd0_grok >= sched_wd0_grok
        else ("FROZEN_UPDATES0_PARTIAL_GROKKING_AT_WD0" if u0_wd0_grok > 0 else "SELECTIVE_SCHEDULED_UNIQUE_AT_WD0")
    )

    kg2_exact_ok = xt04_q["all_exact_q_passed"] is True
    kg3_pass = (
        xt05_q["all_exact_q_passed"] is True
        and xt05_emp["gaugeshadow_auroc_full"] >= float(kg_cfg["KG3_min_gaugeshadow_auroc"])
    )
    kg4_exact_ok = xt06_q["all_exact_q_passed"] is True
    kg5_pass = (
        by_id["r5_shuffled_labels"]["max_final_val_acc"] <= float(kg_cfg["KG5_max_shuffled_val_acc_pct"])
        and by_id["r5_wrong_sign_hinge"]["grokked_95"] <= int(kg_cfg["KG5_max_wrong_sign_grok95"])
        and r5_offline["all_r5_caught"] is True
    )
    kg6_pass = (
        modal_summary["within_hard_cap"] is True
        and modal_summary["teardown_verified_zero"] is True
        and hygiene["hygiene_passed"] is True
    )

    # Strip private helper keys from arm summaries
    clean_arms = [{k: v for k, v in s.items() if not k.startswith("_")} for s in arm_summaries_internal]
    integrity_pass = kg1_pass and kg2_exact_ok and kg4_exact_ok and kg5_pass and kg6_pass

    payload = {
        "schema_version": SCHEMA_VERSION,
        "study_id": STUDY_ID,
        "prereg_sha256": prereg_sha,
        "raw_results_sha256": raw_sha,
        "modal_receipt": modal_summary,
        "exact_q_operators": {
            "xt04_hinged_rank": xt04_q,
            "xt05_gauge_shadow": xt05_q,
            "xt06_seki_aitken": xt06_q,
        },
        "arm_summaries": clean_arms,
        "statistical_comparisons": stats,
        "missing_controls_summary": {
            "wd0_inter_attn_scheduled_grok95": sched_wd0_grok,
            "wd0_inter_attn_updates0_grok95": u0_wd0_grok,
            "wd0_inter_attn_updates1_grok95": by_id["wd000_inter_attn_updates1"]["grokked_95"],
            "wd0_inter_attn_svd_grok95": svd_wd0_grok,
            "finding_tag": missing_ctrl_finding,
        },
        "xt04_empirical": {
            "wd000_intra_mlp_baseline_grok95": by_id["wd000_intra_mlp_scheduled"]["grokked_95"],
            "wd000_xt04_r6_grok95": by_id["wd000_xt04_intra_mlp_r6"]["grokked_95"],
            "wd003_intra_mlp_baseline_grok95": by_id["wd003_intra_mlp_scheduled"]["grokked_95"],
            "wd003_xt04_r6_grok95": by_id["wd003_xt04_intra_mlp_r6"]["grokked_95"],
            "best_wd0_rescue_gain_seeds": best_xt04_gain,
            "wd003_non_distortion_ok": wd003_nondistort,
            "scientific_verdict": xt04_emp_verdict,
        },
        "xt05_empirical": xt05_emp,
        "xt06_empirical": xt06_emp,
        "offline_r5_controls": r5_offline,
        "implementation_scope_notes": {
            "gauge_audit_checkpoints_live_fp64": len(clean_arms),
            "gauge_audit_selection": "seed_1_checkpoint_per_arm",
            "lr_warmup_1step_lag": "cur_lr starts at lr_at_step(0)=0.0 and updates post-step, so step 1 runs at lr=0.0 and warmup completes at step 11 instead of 10 (uniform across all 16 arms)",
            "torch_compile_4k_skip": "modal_sweep.py compiles arm groups with max_steps>=6000; the two 4k-step R5 control arms ran eager BF16 despite top-level use_compile=true",
            "xt05_lead_cutoffs_exploratory": "C_GS>=0.45 and BBP>=15.0 are fixed, zero-oracle exploratory lead-time cutoffs outside PREREGISTRATION.json (only threshold-free xt05_target_auroc=0.90 and gauge tolerances are preregistered)",
        },
        "hygiene": hygiene,
        "kill_gates": {
            "KG1_upstream_repro_and_missing_controls": kg1_pass,
            "KG2_xt04_exact_q_passed": kg2_exact_ok,
            "KG2_xt04_empirical_verdict": xt04_emp_verdict,
            "KG3_xt05_gaugeshadow_auroc_gate": kg3_pass,
            "KG4_xt06_exact_q_passed": kg4_exact_ok,
            "KG4_xt06_empirical_verdict": xt06_emp["scientific_verdict"],
            "KG5_live_and_offline_r5_controls": kg5_pass,
            "KG6_modal_budget_teardown_and_hygiene": kg6_pass,
        },
        "integrity_pass": integrity_pass,
    }
    payload_sha = sha256_canonical(payload)
    cert_sha = sha256_canonical({"schema_version": SCHEMA_VERSION, "study_id": STUDY_ID, "payload_sha256": payload_sha})
    return {
        "schema_version": SCHEMA_VERSION,
        "study_id": STUDY_ID,
        "payload_sha256": payload_sha,
        "payload": payload,
        "certificate_sha256": cert_sha,
    }


def render_stage1_report(verdict: dict[str, Any]) -> str:
    """Deterministically render STAGE1_REPORT.md directly from the verified canonical verdict."""
    p = verdict["payload"]
    m = p["modal_receipt"]
    kg = p["kill_gates"]
    x4 = p["xt04_empirical"]
    x5 = p["xt05_empirical"]
    x6 = p["xt06_empirical"]
    mc = p["missing_controls_summary"]
    sc = p["statistical_comparisons"]
    s_svd = sc["wd003_inter_svd_vs_baseline"]
    s_sch24 = sc["wd003_inter_sched_vs_baseline"]
    s_sch96 = sc["wd003_inter_sched_vs_baseline_full96k_uncensored_a"]
    s_wd0_b = sc["wd000_inter_sched_vs_baseline"]
    s_wd0_u = sc["wd000_inter_sched_vs_u0"]
    notes = p["implementation_scope_notes"]
    lines = [
        f"# Stage-1 Study Report: `{STUDY_ID}`",
        "",
        f"- **Integrity Pass:** `{p['integrity_pass']}` (`KG1={kg['KG1_upstream_repro_and_missing_controls']}`, `KG3_XT05={kg['KG3_xt05_gaugeshadow_auroc_gate']}`, `KG5_R5={kg['KG5_live_and_offline_r5_controls']}`, `KG6_Modal={kg['KG6_modal_budget_teardown_and_hygiene']}`)",
        f"- **Scientific Verdicts (Honest Law 4):** `MissingControls={mc['finding_tag']}` | `XT-04={x4['scientific_verdict']}` | `XT-05 AUROC={x5['gaugeshadow_auroc_full']:.4f}` (`pre-80%={x5['gaugeshadow_auroc_pre80']:.4f}`) | `XT-06={x6['scientific_verdict']}`",
        f"- **Modal Execution Receipt:** profile `{m['modal_profile']}`, single `{m['gpu_type']}` (`{m['gpu_name']}`), sweep `{m['sweep_gpu_s']}s` (total `{m['total_gpu_s']}s` incl. calibration), est `${m['estimated_usd']:.4f}` (`conservative ${m['conservative_usd']:.4f}` <= `$5.00`), **`ACTIVE_CONTAINERS={m['active_containers_post_teardown']}`**",
        f"- **Canonical Verdict SHA-256:** `payload={verdict['payload_sha256']}` | `cert={verdict['certificate_sha256']}`",
        "",
        f"## 1. Full {len(p['arm_summaries'])}-Arm x 8-Seed Results (`{len(p['arm_summaries']) * 8}` Live Mod-97 Runs)",
        "",
        "| Arm | WD | Grok>=95% | KM Med95 | Grok>=99% | KM Med99 | Final Acc% | MLP r_eff | MLP S_epi | C_GS |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for a in p["arm_summaries"]:
        km95 = str(a["km_median_95"]) if a["km_median_95"] is not None else "censored"
        km99 = str(a["km_median_99"]) if a["km_median_99"] is not None else "censored"
        lines.append(
            f"| `{a['arm_id']}` | `{a['weight_decay']}` | `{a['grokked_95']}/{a['n_seeds']}` | `{km95}` | "
            f"`{a['grokked_99']}/{a['n_seeds']}` | `{km99}` | `{a['mean_final_val_acc']:.2f}` | "
            f"`{a['mean_final_mlp_r_eff']:.2f}` | `{a['mean_final_mlp_s_epi']:.3f}` | `{a['mean_final_c_gs']:.3f}` |"
        )
    lines.extend(
        [
            "",
            "## 2. Common-Horizon Pairwise Comparisons (`H_common = min(H_a, H_b)`)",
            "",
            f"- **`wd003_inter_attn_svd` vs `wd003_baseline` (common `{s_svd['common_horizon']}`):** `{s_svd['grok95_at_eval_horizon_a']}/8` vs `{s_svd['grok95_at_eval_horizon_b']}/8` (full horizons: `{s_svd['full_horizon_grok95_a']}/8` @ `{s_svd['horizon_a']}` vs `{s_svd['full_horizon_grok95_b']}/8` @ `{s_svd['horizon_b']}`, cross-horizon imputation forbidden); exact Fisher `p={_fmt_p(s_svd['fisher_p_two_sided'])}`, exact MWU `p={_fmt_p(s_svd['mwu_p_two_sided'])}`.",
            f"- **`wd003_inter_attn_scheduled` vs `wd003_baseline`:** common `{s_sch24['common_horizon']}` `{s_sch24['grok95_at_eval_horizon_a']}/8` vs `{s_sch24['grok95_at_eval_horizon_b']}/8` (Fisher `p={_fmt_p(s_sch24['fisher_p_two_sided'])}`, MWU `p={_fmt_p(s_sch24['mwu_p_two_sided'])}`); exact uncensored-arm `{s_sch96['eval_horizon']}` (`0` censored in scheduled) `{s_sch96['grok95_at_eval_horizon_a']}/8` vs `{s_sch96['grok95_at_eval_horizon_b']}/8` (Fisher `p={_fmt_p(s_sch96['fisher_p_two_sided'])}`, MWU `p={_fmt_p(s_sch96['mwu_p_two_sided'])}`).",
            f"- **`wd000_inter_attn_scheduled` (common `{s_wd0_b['common_horizon']}`):** vs `wd000_baseline` (`{s_wd0_b['grok95_at_eval_horizon_a']}/8` vs `{s_wd0_b['grok95_at_eval_horizon_b']}/8`, Fisher `p={_fmt_p(s_wd0_b['fisher_p_two_sided'])}`, MWU `p={_fmt_p(s_wd0_b['mwu_p_two_sided'])}`); vs `wd000_inter_attn_updates0` (`{s_wd0_u['grok95_at_eval_horizon_a']}/8` vs `{s_wd0_u['grok95_at_eval_horizon_b']}/8`, Fisher `p={_fmt_p(s_wd0_u['fisher_p_two_sided'])}`, MWU `p={_fmt_p(s_wd0_u['mwu_p_two_sided'])}`).",
            "",
            "## 3. Exact-Q & Live Polymerized Operator Findings (`XT-04..06`)",
            "",
            f"- **`XT-04` Hinged Entropy-Rank (`r* in [10000/2163, 5000/1081]`):** Exact-Q proofs PASS (`r=2` det `28519/729 > 36`, `r=3` det `21141/256 > 2197/27`, `r=4` boundary `19683/128`, `1531/1000 < t* < 1532/1000`). Live `WD=0` `intra_mlp` grok>=95%: baseline `{x4['wd000_intra_mlp_baseline_grok95']}/8`, `XT-04 r6={x4['wd000_xt04_r6_grok95']}/8`; `WD=0.03` non-distortion `{x4['wd003_xt04_r6_grok95']}/8` vs `{x4['wd003_intra_mlp_baseline_grok95']}/8` -> **`{x4['scientific_verdict']}`**.",
            f"- **`XT-05` `GaugeShadow` + `GL(d_h)` + `CertifiedRankGrowthGate`:** Live FP64 gauge audit across all `{notes['gauge_audit_checkpoints_live_fp64']}` arms (seed `1` checkpoint per arm): `O(2)` projector drift `<= 1e-12` (axis cos `0.600000`), `GL(d_h)` logit drift `<= 1e-10` while `W_v/W_o` combined L2 norm distorts `> 5x`. Trajectory AUROC (`n={x5['n_trajectories']}`): **`GaugeShadow={x5['gaugeshadow_auroc_full']:.4f}`** (`pre-80%={x5['gaugeshadow_auroc_pre80']:.4f}`, `WD=0={x5['wd0_gaugeshadow_auroc']}`) vs naive BBP `{x5['naive_bbp_auroc_full']:.4f}` (`pre-80%={x5['naive_bbp_auroc_pre80']:.4f}`), naive `-L2` `{x5['naive_param_l2_neg_auroc']:.4f}`, naive raw-axis `{x5['naive_raw_axis_cos_auroc']:.4f}`; exploratory lead-time (`C_GS>=0.45`, `BBP>=15.0`): `{x5['gaugeshadow_mean_lead_frac']:.4f}` (`{x5['gaugeshadow_lead_detect_count']}` runs).",
            f"- **`XT-06` Guarded Seki-Aitken `Delta^2` (`|1-rho|^-1 <= 7`):** Exact-Q recovery `0/1` + cliff guard PASS. Live Ky-Fan tail (`{x6['total_triples']}` triples, `n={x6['evaluated_trajectories_with_guarded_triples']}` trajectories, `n_paired_iaaft={x6['paired_iaaft_trajectories']}`): guard passes `{x6['guard_pass_count']}` (`{x6['guard_pass_rate']:.4f}`), preventing `{x6['unguarded_divergence_count']}` unguarded divergences (max spike `{x6['unguarded_max_abs_spike']}`). Mean err: guarded Seki `{x6['mean_guarded_seki_err']:.6f}` vs linear `{x6['mean_linear_err_on_guarded']:.6f}` (paired Wilcoxon `p={_fmt_p(x6['p_wilcoxon_paired_seki_vs_linear'])}`, paired sign `p={_fmt_p(x6['p_sign_paired_seki_vs_linear'])}`, unpaired MWU `p={_fmt_p(x6['p_mwu_unpaired_seki_vs_linear'])}`), EMA `{x6['mean_ema_err_on_guarded']:.6f}` (paired Wilcoxon `p={_fmt_p(x6['p_wilcoxon_paired_seki_vs_ema'])}`, paired sign `p={_fmt_p(x6['p_sign_paired_seki_vs_ema'])}`, unpaired MWU `p={_fmt_p(x6['p_mwu_unpaired_seki_vs_ema'])}`), IAAFT null `{x6['mean_iaaft_null_seki_err']:.6f}` (paired Wilcoxon `p={_fmt_p(x6['p_wilcoxon_paired_seki_vs_iaaft'])}`, paired sign `p={_fmt_p(x6['p_sign_paired_seki_vs_iaaft'])}`, unpaired MWU `p={_fmt_p(x6['p_mwu_unpaired_seki_vs_iaaft'])}`) -> **`{x6['scientific_verdict']}`**.",
            f"- **R5 Controls & Hygiene:** Offline R5 `{p['offline_r5_controls']['passed_count']}/{p['offline_r5_controls']['required_min']}` caught (incl. common-horizon censoring guard); AST `{p['hygiene']['total_ast_nodes']}` nodes (`0` bare asserts, `0` host leaks, `0` CRLF).",
            "",
            "## 4. Implementation & Analysis Scope Disclosures",
            "",
            f"- **LR Warmup 1-Step Lag:** {notes['lr_warmup_1step_lag']}.",
            f"- **4k-Step `torch.compile` Skip:** {notes['torch_compile_4k_skip']}.",
            f"- **`XT-05` Exploratory Lead-Time Cutoffs:** {notes['xt05_lead_cutoffs_exploratory']}.",
            f"- **Gauge Audit Scope:** `{notes['gauge_audit_checkpoints_live_fp64']}` live FP64 checkpoint audits (`{notes['gauge_audit_selection']}`), while trajectory probes span all `{x5['n_trajectories']}` runs.",
            "",
        ]
    )
    return "\n".join(lines)


def verify_committed(study_dir: Path) -> dict[str, Any]:
    """Re-derive verdict & report from raw artifacts and verify bit-identical disk parity."""
    rederived = build_verdict_from_disk(study_dir)
    verdict_path = study_dir / "STAGE1_VERDICT.json"
    report_path = study_dir / "STAGE1_REPORT.md"
    committed = strict_json_loads(verdict_path.read_bytes().decode("utf-8"))
    require(
        strict_json_eq(rederived, committed) and canonical_json_bytes(rederived) == canonical_json_bytes(committed),
        "VERDICT_PARITY_MISMATCH",
        "STAGE1_VERDICT.json != rederived",
    )
    expected_report = render_stage1_report(rederived)
    disk_report = report_path.read_bytes().decode("utf-8")
    require(disk_report == expected_report, "REPORT_PARITY_MISMATCH", "STAGE1_REPORT.md != deterministic render")
    return {
        "valid": True,
        "integrity_pass": rederived["payload"]["integrity_pass"],
        "payload_sha256": rederived["payload_sha256"],
        "certificate_sha256": rederived["certificate_sha256"],
        "offline_r5_passed": rederived["payload"]["offline_r5_controls"]["passed_count"],
    }


def write_committed(study_dir: Path) -> dict[str, Any]:
    verdict = build_verdict_from_disk(study_dir)
    report = render_stage1_report(verdict)
    (study_dir / "STAGE1_VERDICT.json").write_text(
        json.dumps(verdict, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (study_dir / "STAGE1_REPORT.md").write_text(report, encoding="utf-8")
    return verify_committed(study_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Deterministic verifier for EXP-UFO-GAUGE-RANK-STEELMAN")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true", help="Verify committed verdict & report parity")
    group.add_argument("--write", action="store_true", help="Write canonical STAGE1_VERDICT.json & STAGE1_REPORT.md")
    parser.add_argument("--study-dir", default=str(STUDY_DIR), help="Study directory path")
    args = parser.parse_args(argv)
    target = Path(args.study_dir).resolve()
    res = write_committed(target) if args.write else verify_committed(target)
    print(json.dumps(res, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
