#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Standalone Fail-Closed Verifier & Re-Derivation Oracle for 2026 3-Architecture B200 Study.

Independently audits raw_b200_frontier_2026.json across all 3 architectures (Ministral-3-14B Dense,
gpt-oss-20b-BF16 Sparse MoE + Attention Sinks, Nemotron-3.5-Lightning-30B-A3B Hybrid Mamba-2 + ReLU^2 MoE),
re-derives every Arm A0/A1/A2/A3 & Arm B metric from raw disk receipts, computes every gate G1..G6
dynamically (zero hardcoded True), enforces optional report-vs-disk telemetry parity, and emits
canonical STAGE1_VERDICT.json. Zero GPU, zero third-party deps, zero bare asserts, strict JSON hygiene.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any

SCHEMA_VERDICT = "b200_frontier_2026_3arch_verdict.v1"
EXPECTED_RAW_SCHEMA = "b200_frontier_2026_3arch.v1"
EXPECTED_MODELS = ("ministral3_14b", "gpt_oss_20b", "nemotron_3p5_lightning_30b")
EXPECTED_MODEL_LAYERS = {
    "ministral3_14b": 40,
    "gpt_oss_20b": 24,
    "nemotron_3p5_lightning_30b": 52,
}
EXPECTED_A1_PROJ_COUNTS = {
    "ministral3_14b": 35,
    "gpt_oss_20b": 20,
    "nemotron_3p5_lightning_30b": 23,
}
EXPECTED_ROUTED_EXPERTS = {
    "ministral3_14b": 0,
    "gpt_oss_20b": 32,
    "nemotron_3p5_lightning_30b": 128,
}
A0_VERIFICATION_SCOPE = {
    "ministral3_14b": "fp64_sliced_dense_block_d512_not_full_bf16_model",
    "gpt_oss_20b": "fp64_sliced_moe_4of32_experts_d256_not_full_bf16_model",
    "nemotron_3p5_lightning_30b": (
        "fp64_sliced_proxy_d256_raw_receipt_used_roll_proxy_and_rope_attn_wrapper_"
        "hardened_in_script_not_full_bf16_model"
    ),
}
RATE_SLOPE_DB_PER_BIT = 6.020599913279624
BF16_FOLD_STRICT_TOL_NLL = 0.005
BF16_FOLD_INTEGRITY_CAP_NLL = 0.05
IN_FRAME_TEARDOWN_FRAC_CAP = 0.10
SW_POWER_CAP_MASK = 0x4
HEX_CHARS = frozenset("0123456789abcdef")


class VerificationError(RuntimeError):
    """Fail-closed domain error with structured machine code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require_ok(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise VerificationError(code, message)


def require_strict_int(val: Any, name: str) -> int:
    require_ok(type(val) is int, "TYPE_NOT_INT", f"{name} must be strict int, got {type(val).__name__}")
    return val


def require_finite_float(val: Any, name: str) -> float:
    require_ok(
        type(val) in (int, float),
        "TYPE_NOT_NUMBER",
        f"{name} must be int/float (not bool), got {type(val).__name__}",
    )
    f = float(val)
    require_ok(math.isfinite(f), "NONFINITE_FLOAT", f"{name} is not finite: {val!r}")
    return f


def require_nonempty_str(val: Any, name: str) -> str:
    require_ok(isinstance(val, str) and len(val) > 0, "BAD_STR", f"{name} must be non-empty str")
    return val


def require_sha256_hex(val: Any, name: str) -> str:
    s = require_nonempty_str(val, name)
    require_ok(len(s) == 64 and all(ch in HEX_CHARS for ch in s), "BAD_SHA256", f"{name} not 64-char hex: {s!r}")
    return s


def _require_close(actual: float, expected: float, tol: float, code: str, message: str) -> None:
    require_ok(abs(actual - expected) <= tol, code, message)


def _nz(val: float, ndigits: int = 6) -> float:
    f = require_finite_float(val, "_nz")
    r = round(f, ndigits)
    return 0.0 if r == 0.0 else r


def _parse_float_strict(s: str) -> float:
    val = float(s)
    require_ok(math.isfinite(val), "JSON_NONFINITE", f"Non-finite float literal in JSON: {s!r}")
    if val == 0.0:
        stripped = s.lstrip("+-").replace(".", "").replace("_", "")
        mant = stripped.split("e")[0].split("E")[0]
        if any(ch != "0" for ch in mant):
            raise VerificationError("JSON_UNDERFLOW", f"Float literal underflowed to zero: {s!r}")
    return val


def _no_dup_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise VerificationError("JSON_DUP_KEY", f"Duplicate JSON key: {k!r}")
        out[k] = v
    return out


def load_json_strict(path: Path) -> Any:
    raw = path.read_bytes()
    require_ok(b"\r" not in raw, "CRLF_FORBIDDEN", f"CR byte found in {path.name}")
    text = raw.decode("utf-8")
    return json.loads(
        text,
        object_pairs_hook=_no_dup_pairs_hook,
        parse_float=_parse_float_strict,
        parse_constant=lambda c: (_ for _ in ()).throw(VerificationError("JSON_CONST_FORBIDDEN", f"Bad constant {c!r}")),
    )


def canonical_json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n").encode("utf-8")


def _strict_json_eq(a: Any, b: Any) -> bool:
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(_strict_json_eq(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(_strict_json_eq(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        if math.copysign(1.0, a) != math.copysign(1.0, b):
            return False
        return a == b
    return a == b


def compute_sih_col_bpw(
    k_cols: int, n_rows: int, n_cols: int, spike_bits: int, bulk_bpw: float, block_size: int = 64
) -> float:
    require_ok(1 <= k_cols < n_cols and n_rows >= 1, "BAD_SIH_SHAPE", f"k={k_cols}, m={n_rows}, n={n_cols}")
    n_bulk = n_cols - k_cols
    n_pad = (block_size - (n_bulk % block_size)) % block_size
    idx_bpw = float(k_cols * int(math.ceil(math.log2(n_cols)))) / float(n_rows * n_cols)
    return (float(k_cols * spike_bits) + float(n_bulk + n_pad) * bulk_bpw) / float(n_cols) + idx_bpw


def mp_median_check(gamma: float) -> float:
    require_ok(0.0 < gamma <= 1.0, "BAD_GAMMA", f"gamma={gamma}")
    sg = math.sqrt(gamma)
    lam_minus = (1.0 - sg) ** 2
    lam_plus = (1.0 + sg) ** 2
    half_span = 0.5 * (lam_plus - lam_minus)
    mid = 0.5 * (lam_plus + lam_minus)
    n_grid = 2048
    dtheta = math.pi / float(n_grid)
    cdf = 0.0
    for i in range(n_grid):
        th = (i + 0.5) * dtheta
        x = mid - half_span * math.cos(th)
        dens_dx = (half_span * half_span * (math.sin(th) ** 2)) / (2.0 * math.pi * gamma * x) * dtheta
        if cdf + dens_dx >= 0.5:
            frac = (0.5 - cdf) / dens_dx
            return mid - half_span * math.cos((i + frac) * dtheta)
        cdf += dens_dx
    return mid  # pragma: no cover


def _check_mp1_bounds(val: float) -> None:
    require_ok(0.65 <= val <= 0.66, "MP_MED_FAIL", f"mp1={val}")


def _req(d: dict[str, Any], key: str, ctx: str) -> Any:
    require_ok(isinstance(d, dict) and key in d, "MISSING_KEY", f"Missing {key!r} in {ctx}")
    return d[key]


def _parse_throttle_hex(val: Any, ctx: str) -> tuple[str, int]:
    s = require_nonempty_str(val, f"{ctx}.throttle_mask_hex")
    require_ok(s.startswith("0x") and len(s) >= 3 and all(ch in HEX_CHARS for ch in s[2:]), "NVML_BAD_THROTTLE_HEX", f"{ctx}={s!r}")
    mask = int(s, 16)
    require_ok((mask & ~SW_POWER_CAP_MASK) == 0, "NVML_FATAL_THROTTLE", f"{ctx} non-SwPowerCap throttle {s}")
    return s, mask


def _compute_subset_bpw_from_shapes(
    mkey: str,
    proj_shapes: dict[str, tuple[int, int]],
    layers_b: list[dict[str, Any]],
    top_out_set: set[int],
    ref_bpw: float,
    use_sih_top: bool,
) -> tuple[int, float]:
    tot_elems = 0
    tot_bits = 0.0
    for lrec in layers_b:
        l_idx = require_strict_int(_req(lrec, "layer", f"{mkey}.arm_b.layer"), "layer")
        bt = require_nonempty_str(_req(lrec, "block_type", f"{mkey}.arm_b.L{l_idx}"), "block_type")
        sih_k = 4 if (use_sih_top and l_idx in top_out_set) else 0
        if mkey == "ministral3_14b":
            lin_names = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
            exp_elems = 0
        elif mkey == "gpt_oss_20b":
            lin_names = ("q_proj", "k_proj", "v_proj", "o_proj")
            gu_m, gu_k = _req(proj_shapes, "expert0_gate_up", f"{mkey}.shapes")
            exp_elems = EXPECTED_ROUTED_EXPERTS[mkey] * (gu_m * gu_k + (gu_m // 2) * gu_k)
        else:
            if bt == "full_attention":
                lin_names = ("q_proj", "k_proj", "v_proj", "o_proj")
                exp_elems = 0
            elif bt == "mamba2_ssm":
                lin_names = ("mamba_in_proj", "mamba_out_proj")
                exp_elems = 0
            else:
                lin_names = ("shared_up_proj", "shared_down_proj")
                eu_m, eu_k = _req(proj_shapes, "expert0_up_proj", f"{mkey}.shapes")
                exp_elems = EXPECTED_ROUTED_EXPERTS[mkey] * 2 * eu_m * eu_k
        for pn in lin_names:
            mr, kc = _req(proj_shapes, pn, f"{mkey}.shapes")
            n_el = mr * kc
            tot_elems += n_el
            bpw_eff = compute_sih_col_bpw(sih_k, mr, kc, 16, ref_bpw) if sih_k > 0 else ref_bpw
            tot_bits += bpw_eff * n_el
        tot_elems += exp_elems
        tot_bits += ref_bpw * exp_elems
    return tot_elems, tot_bits / float(tot_elems)


def _verify_one_model(mkey: str, mdata: dict[str, Any]) -> dict[str, Any]:
    hf_id = require_nonempty_str(_req(mdata, "hf_id", mkey), f"{mkey}.hf_id")
    family = require_nonempty_str(_req(mdata, "family", mkey), f"{mkey}.family")
    params_b = require_finite_float(_req(mdata, "params_b", mkey), f"{mkey}.params_b")
    require_ok(params_b > 0.0, "BAD_PARAMS_B", f"{mkey}.params_b={params_b}")

    arch = _req(mdata, "architecture", mkey)
    tv = _req(mdata, "timing_and_vram", mkey)
    a0 = _req(mdata, "arm_a0_fp64_exact_and_obstructions", mkey)
    a1 = _req(mdata, "arm_a1_projections", mkey)
    a2 = _req(mdata, "arm_a2_e2e_nll", mkey)
    a3 = _req(mdata, "arm_a3_nvml_telemetry", mkey)
    ab = _req(mdata, "arm_b", mkey)

    n_layers = require_strict_int(_req(arch, "num_hidden_layers", f"{mkey}.arch"), f"{mkey}.num_layers")
    require_ok(n_layers == EXPECTED_MODEL_LAYERS[mkey], "MODEL_LAYERS_MISMATCH", f"{mkey} layers={n_layers}")

    loaded_gib = require_finite_float(_req(tv, "loaded_vram_gib", f"{mkey}.tv"), f"{mkey}.loaded_vram_gib")
    require_ok(loaded_gib > 0.0, "BAD_LOADED_VRAM", f"{mkey}.loaded_vram_gib={loaded_gib}")
    td_mib = require_finite_float(_req(tv, "teardown_vram_mib", f"{mkey}.tv"), f"{mkey}.teardown_mib")
    td_cap_mib = max(128.0, loaded_gib * 1024.0 * IN_FRAME_TEARDOWN_FRAC_CAP)
    require_ok(0.0 <= td_mib <= td_cap_mib, "MODEL_TEARDOWN_HIGH", f"{mkey} in-frame teardown={td_mib} > {td_cap_mib}")

    # 1. Arm A0: FP64 Sliced Algebraic Invariance & New 2026 Obstructions
    require_ok(_req(a0, "invariance_pass", f"{mkey}.a0") is True, "FP64_INV_FAIL", f"{mkey} FP64 invariance failed")
    require_ok(_req(a0, "obstructions_pass", f"{mkey}.a0") is True, "FP64_OBS_FAIL", f"{mkey} FP64 obstructions failed")
    require_ok(require_strict_int(_req(a0, "extra_runtime_ops", f"{mkey}.a0"), "ops") == 0, "NONZERO_OPS", f"{mkey} a0 ops!=0")
    inv_cnt = 0
    obs_cnt = 0
    for k, v in a0.items():
        if k.endswith("_max_abs_diff"):
            fv = require_finite_float(v, f"{mkey}.a0.{k}")
            if "obstruction" in k or "r5_" in k:
                require_ok(fv > 1e-4, "FP64_OBS_TOO_SMALL", f"{mkey}.{k}={fv}")
                obs_cnt += 1
            else:
                require_ok(0.0 <= fv <= 1e-12, "FP64_INV_TOO_LARGE", f"{mkey}.{k}={fv}")
                inv_cnt += 1
    require_ok(inv_cnt >= 1 and obs_cnt >= 1, "FP64_KEYS_MISSING", f"{mkey} inv={inv_cnt} obs={obs_cnt}")

    # 2. Arm A1: Per-Projection SQNR, Exact SIH-Col BPW & Analytical Rate-Adjusted Re-Derivation
    op_names = (
        "id", "s14_u64", "d_star_id", "d_star_u64",
        "d_star_sih_col_k1", "d_star_sih_col_k4",
        "r5_wrong_inv", "r5_shuffled_d_star",
    )
    a1_summary: dict[str, Any] = {}
    proj_shapes: dict[str, tuple[int, int]] = {}
    for qname, ref_bpw in (("nvfp4_g16", 4.50), ("int4_g64", 4.25)):
        raw_vals: dict[str, list[float]] = {op: [] for op in op_names}
        net_vals: dict[str, list[float]] = {op: [] for op in op_names}
        dstar_beats_id = 0
        dstar_beats_s14 = 0
        sih4_net_beats_id = 0
        sih4_net_beats_dstar_u64 = 0
        r5_wrong_ok = 0
        r5_shuf_ok = 0
        r5_shuf_exceptions: list[str] = []
        tot = 0
        for lkey, ldict in sorted(a1.items()):
            for pkey, pdict in sorted(ldict.items()):
                stats_d = _req(pdict, "stats", f"{mkey}.{lkey}.{pkey}")
                shape = _req(stats_d, "shape", f"{mkey}.{lkey}.{pkey}.stats")
                require_ok(isinstance(shape, list) and len(shape) == 2, "BAD_PROJ_SHAPE", f"{mkey}.{lkey}.{pkey}")
                n_rows = require_strict_int(shape[0], f"{mkey}.{lkey}.{pkey}.rows")
                n_cols = require_strict_int(shape[1], f"{mkey}.{lkey}.{pkey}.cols")
                require_ok(n_rows >= 1 and n_cols >= 64, "BAD_PROJ_DIMS", f"{mkey}.{lkey}.{pkey} shape={shape}")
                proj_shapes[pkey] = (n_rows, n_cols)

                qdict = _req(_req(pdict, "quant", f"{mkey}.{lkey}.{pkey}"), qname, f"{mkey}.{lkey}.{pkey}.quant")
                tot += 1
                for op in op_names:
                    od = _req(qdict, op, f"{mkey}.{lkey}.{pkey}.{qname}")
                    r_db = require_finite_float(_req(od, "raw_sqnr_db", op), f"{op}.raw")
                    n_db = require_finite_float(_req(od, "net_sqnr_db", op), f"{op}.net")
                    bpw = require_finite_float(_req(od, "bpw", op), f"{op}.bpw")
                    if op == "d_star_sih_col_k1":
                        exp_bpw = compute_sih_col_bpw(1, n_rows, n_cols, 16, ref_bpw)
                    elif op == "d_star_sih_col_k4":
                        exp_bpw = compute_sih_col_bpw(4, n_rows, n_cols, 16, ref_bpw)
                    else:
                        exp_bpw = ref_bpw
                    _require_close(bpw, exp_bpw, 1e-5, "A1_BPW_MISMATCH", f"{mkey}.{lkey}.{pkey}.{qname}.{op}")
                    exp_net = r_db - RATE_SLOPE_DB_PER_BIT * (bpw - ref_bpw)
                    _require_close(n_db, exp_net, 0.002, "RATE_ADJ_MISMATCH", f"{mkey}.{lkey}.{pkey}.{op}")
                    raw_vals[op].append(r_db)
                    net_vals[op].append(n_db)
                if qdict["d_star_u64"]["raw_sqnr_db"] > qdict["id"]["raw_sqnr_db"]:
                    dstar_beats_id += 1
                if qdict["d_star_u64"]["raw_sqnr_db"] > qdict["s14_u64"]["raw_sqnr_db"]:
                    dstar_beats_s14 += 1
                if qdict["d_star_sih_col_k4"]["net_sqnr_db"] > qdict["id"]["net_sqnr_db"]:
                    sih4_net_beats_id += 1
                if qdict["d_star_sih_col_k4"]["net_sqnr_db"] > qdict["d_star_u64"]["net_sqnr_db"]:
                    sih4_net_beats_dstar_u64 += 1
                if qdict["r5_wrong_inv"]["raw_sqnr_db"] < qdict["d_star_u64"]["raw_sqnr_db"] - 8.0:
                    r5_wrong_ok += 1
                if qdict["r5_shuffled_d_star"]["raw_sqnr_db"] < qdict["d_star_u64"]["raw_sqnr_db"]:
                    r5_shuf_ok += 1
                else:
                    r5_shuf_exceptions.append(f"{lkey}.{pkey}")
        require_ok(tot == EXPECTED_A1_PROJ_COUNTS[mkey], "A1_PROJ_COUNT_MISMATCH", f"{mkey} {qname} tot={tot}")
        require_ok(r5_wrong_ok == tot, "R5_A1_WRONG_INV_FAIL", f"{mkey} {qname} {r5_wrong_ok}/{tot}")
        mean_raw = {op: statistics.mean(raw_vals[op]) for op in op_names}
        mean_net = {op: statistics.mean(net_vals[op]) for op in op_names}
        a1_summary[qname] = {
            "total_projections": tot,
            "uses_u64_rotation": True,
            "rate_adjustment_method": "analytical_6p0206_db_per_bit",
            "mean_raw_sqnr_db": {op: _nz(mean_raw[op], 4) for op in op_names},
            "mean_net_sqnr_db": {op: _nz(mean_net[op], 4) for op in op_names},
            "delta_d_star_u64_vs_id_db": _nz(mean_raw["d_star_u64"] - mean_raw["id"], 4),
            "delta_d_star_u64_vs_s14_db": _nz(mean_raw["d_star_u64"] - mean_raw["s14_u64"], 4),
            "delta_sih_col_k1_net_vs_id_db": _nz(mean_net["d_star_sih_col_k1"] - mean_net["id"], 4),
            "delta_sih_col_k4_net_vs_id_db": _nz(mean_net["d_star_sih_col_k4"] - mean_net["id"], 4),
            "delta_sih_col_k4_net_vs_d_star_u64_db": _nz(
                mean_net["d_star_sih_col_k4"] - mean_net["d_star_u64"], 4
            ),
            "d_star_u64_beats_id_count": dstar_beats_id,
            "d_star_u64_beats_s14_count": dstar_beats_s14,
            "sih_col_k4_net_beats_id_count": sih4_net_beats_id,
            "sih_col_k4_net_beats_d_star_u64_count": sih4_net_beats_dstar_u64,
            "r5_wrong_inv_collapse_count": r5_wrong_ok,
            "r5_wrong_inv_max_raw_sqnr_db": _nz(max(raw_vals["r5_wrong_inv"]), 4),
            "r5_shuffled_degrade_count": r5_shuf_ok,
            "r5_shuffled_all_degraded": bool(r5_shuf_ok == tot),
            "r5_shuffled_exceptions": r5_shuf_exceptions,
        }

    # 3. Arm B: Full Layerwise Tomography Re-Derivation (done before A2 to cross-check top_outlier_layers BPW)
    layers_b = _req(ab, "layers", f"{mkey}.arm_b")
    b_sum = _req(ab, "summary", f"{mkey}.arm_b")
    require_ok(isinstance(layers_b, list) and len(layers_b) == n_layers, "ARM_B_LAYER_COUNT", f"{mkey}")
    require_ok(require_strict_int(_req(b_sum, "num_layers", f"{mkey}.arm_b.summary"), "num_layers") == n_layers, "ARM_B_SUMMARY_COUNT", mkey)

    prs: list[float] = []
    sranks: list[float] = []
    k64s: list[float] = []
    max_ksigs: list[float] = []
    by_bt: dict[str, list[dict[str, Any]]] = {}
    for idx, lrec in enumerate(layers_b):
        require_ok(require_strict_int(_req(lrec, "layer", f"{mkey}.arm_b[{idx}]"), "layer") == idx, "ARM_B_LAYER_IDX", f"{mkey} idx={idx}")
        bt = require_nonempty_str(_req(lrec, "block_type", f"{mkey}.arm_b[{idx}]"), "block_type")
        rs = _req(lrec, "residual_spectrum", f"{mkey}.arm_b[{idx}]")
        pr_v = require_finite_float(_req(rs, "participation_ratio", "rs"), "pr")
        sr_v = require_finite_float(_req(rs, "stable_rank", "rs"), "sr")
        k64_v = require_finite_float(_req(rs, "kappa_64", "rs"), "k64")
        cal_out = _req(lrec, "cal_input_outliers", f"{mkey}.arm_b[{idx}]")
        require_ok(isinstance(cal_out, dict) and len(cal_out) > 0, "ARM_B_EMPTY_OUTLIERS", f"{mkey}.L{idx}")
        ks_vals = [require_finite_float(_req(ov, "kappa_sigma", "cal_out"), "ks") for ov in cal_out.values()]
        prs.append(pr_v)
        sranks.append(sr_v)
        k64s.append(k64_v)
        max_ksigs.append(max(ks_vals))
        by_bt.setdefault(bt, []).append(lrec)

    pr_min_idx = min(range(n_layers), key=lambda i: prs[i])
    k64_max_idx = max(range(n_layers), key=lambda i: k64s[i])
    ks_max_idx = max(range(n_layers), key=lambda i: max_ksigs[i])
    _require_close(statistics.mean(prs), require_finite_float(_req(b_sum, "pr_mean", "b_sum"), "b_pr"), 0.005, "ARM_B_PR_MISMATCH", mkey)
    _require_close(prs[pr_min_idx], require_finite_float(_req(b_sum, "pr_min", "b_sum"), "b_pr_min"), 0.005, "ARM_B_PR_MIN_MISMATCH", mkey)
    require_ok(require_strict_int(_req(b_sum, "pr_min_layer", "b_sum"), "pr_min_layer") == pr_min_idx, "ARM_B_PR_MIN_LAYER", mkey)
    _require_close(statistics.mean(sranks), require_finite_float(_req(b_sum, "stable_rank_mean", "b_sum"), "b_sr"), 0.005, "ARM_B_SR_MISMATCH", mkey)
    _require_close(statistics.median(k64s), require_finite_float(_req(b_sum, "kappa_64_median", "b_sum"), "b_k64"), 0.05, "ARM_B_K64_MISMATCH", mkey)
    _require_close(k64s[k64_max_idx], require_finite_float(_req(b_sum, "kappa_64_max", "b_sum"), "b_k64_max"), 0.05, "ARM_B_K64_MAX_MISMATCH", mkey)
    require_ok(require_strict_int(_req(b_sum, "kappa_64_max_layer", "b_sum"), "k64_max_layer") == k64_max_idx, "ARM_B_K64_MAX_LAYER", mkey)
    _require_close(
        max_ksigs[ks_max_idx],
        require_finite_float(_req(b_sum, "kappa_sigma_max", "b_sum"), "b_ks_max"),
        max(1.0, 1e-4 * max_ksigs[ks_max_idx]),
        "ARM_B_KS_MAX_MISMATCH",
        mkey,
    )
    require_ok(require_strict_int(_req(b_sum, "kappa_sigma_max_layer", "b_sum"), "ks_max_layer") == ks_max_idx, "ARM_B_KS_MAX_LAYER", mkey)

    top_out_disk = _req(b_sum, "top_outlier_layers", "b_sum")
    require_ok(isinstance(top_out_disk, list) and len(top_out_disk) >= 1, "ARM_B_TOP_OUT_EMPTY", mkey)
    top_out_ints = [require_strict_int(x, "top_out") for x in top_out_disk]
    ranked_ks = sorted(range(n_layers), key=lambda i: max_ksigs[i], reverse=True)
    require_ok(top_out_ints == ranked_ks[: len(top_out_ints)], "ARM_B_TOP_OUT_MISMATCH", f"{mkey} {top_out_ints}")

    disk_bt = _req(b_sum, "by_block_type", "b_sum")
    require_ok(isinstance(disk_bt, dict) and set(disk_bt.keys()) == set(by_bt.keys()), "ARM_B_BT_KEYS_MISMATCH", mkey)
    bt_rederived: dict[str, Any] = {}
    for bt, items in sorted(by_bt.items()):
        dbt = _req(disk_bt, bt, f"{mkey}.by_block_type")
        bt_cnt = len(items)
        require_ok(require_strict_int(_req(dbt, "count", bt), f"{bt}.count") == bt_cnt, "ARM_B_BT_COUNT", f"{mkey}.{bt}")
        bt_prs = [it["residual_spectrum"]["participation_ratio"] for it in items]
        bt_srs = [it["residual_spectrum"]["stable_rank"] for it in items]
        bt_k64s = [it["residual_spectrum"]["kappa_64"] for it in items]
        bt_ks_max = [max(v["kappa_sigma"] for v in it["cal_input_outliers"].values()) for it in items]
        bt_bbps = [
            require_finite_float(_req(w, "bbp_edge_ratio", "ws"), "bbp")
            for it in items
            for w in _req(it, "weight_spectra", bt).values()
        ]
        bt_kurts = [
            require_finite_float(_req(w, "weight_kurtosis_excess", "ws"), "kurt")
            for it in items
            for w in _req(it, "weight_spectra", bt).values()
        ]
        require_ok(len(bt_bbps) > 0, "ARM_B_EMPTY_WSPECTRA", f"{mkey}.{bt}")
        bt_ka = [require_finite_float(_req(_req(it, "krein_circuit", bt), "krein_signature_asym", "kc"), "ka") for it in items]
        bt_kn = [require_finite_float(_req(_req(it, "krein_circuit", bt), "commutator_non_normality", "kc"), "kn") for it in items]

        _require_close(statistics.mean(bt_prs), require_finite_float(_req(dbt, "pr_mean", bt), "bt_pr"), 0.005, "ARM_B_BT_PR", f"{mkey}.{bt}")
        _require_close(statistics.mean(bt_srs), require_finite_float(_req(dbt, "stable_rank_mean", bt), "bt_sr"), 0.005, "ARM_B_BT_SR", f"{mkey}.{bt}")
        _require_close(statistics.median(bt_k64s), require_finite_float(_req(dbt, "kappa_64_median", bt), "bt_k64"), 0.05, "ARM_B_BT_K64", f"{mkey}.{bt}")
        bt_ks_med = statistics.median(bt_ks_max)
        _require_close(
            bt_ks_med,
            require_finite_float(_req(dbt, "max_kappa_sigma_median", bt), "bt_ks"),
            max(0.05, 1e-4 * bt_ks_med),
            "ARM_B_BT_KS",
            f"{mkey}.{bt}",
        )
        _require_close(statistics.mean(bt_bbps), require_finite_float(_req(dbt, "weight_bbp_edge_ratio_mean", bt), "bt_bbp"), 0.005, "ARM_B_BT_BBP", f"{mkey}.{bt}")
        _require_close(statistics.mean(bt_kurts), require_finite_float(_req(dbt, "weight_kurtosis_mean", bt), "bt_kurt"), 0.005, "ARM_B_BT_KURT", f"{mkey}.{bt}")
        _require_close(statistics.mean(bt_ka), require_finite_float(_req(dbt, "krein_asym_mean", bt), "bt_ka"), 0.0005, "ARM_B_BT_KA", f"{mkey}.{bt}")
        _require_close(statistics.mean(bt_kn), require_finite_float(_req(dbt, "krein_nn_mean", bt), "bt_kn"), 0.0005, "ARM_B_BT_KN", f"{mkey}.{bt}")

        bt_pr_min_it = min(items, key=lambda it: it["residual_spectrum"]["participation_ratio"])
        bt_k64_max_it = max(items, key=lambda it: it["residual_spectrum"]["kappa_64"])
        bt_ks_max_it = max(items, key=lambda it: max(v["kappa_sigma"] for v in it["cal_input_outliers"].values()))
        bt_rederived[bt] = {
            "count": bt_cnt,
            "pr_mean": _nz(statistics.mean(bt_prs), 3),
            "pr_min": _nz(bt_pr_min_it["residual_spectrum"]["participation_ratio"], 3),
            "pr_min_layer": int(bt_pr_min_it["layer"]),
            "stable_rank_mean": _nz(statistics.mean(bt_srs), 3),
            "kappa_64_median": _nz(statistics.median(bt_k64s), 2),
            "kappa_64_max": _nz(bt_k64_max_it["residual_spectrum"]["kappa_64"], 2),
            "kappa_64_max_layer": int(bt_k64_max_it["layer"]),
            "max_kappa_sigma_median": _nz(bt_ks_med, 2),
            "kappa_sigma_max": _nz(max(v["kappa_sigma"] for v in bt_ks_max_it["cal_input_outliers"].values()), 2),
            "kappa_sigma_max_layer": int(bt_ks_max_it["layer"]),
            "weight_bbp_edge_ratio_mean": _nz(statistics.mean(bt_bbps), 4),
            "weight_kurtosis_mean": _nz(statistics.mean(bt_kurts), 4),
            "krein_asym_mean": _nz(statistics.mean(bt_ka), 5),
            "krein_nn_mean": _nz(statistics.mean(bt_kn), 5),
        }

    arm_b_rederived = {
        "num_layers": n_layers,
        "pr_mean": _nz(statistics.mean(prs), 3),
        "pr_min": _nz(prs[pr_min_idx], 3),
        "pr_min_layer": int(pr_min_idx),
        "stable_rank_mean": _nz(statistics.mean(sranks), 3),
        "kappa_64_median": _nz(statistics.median(k64s), 2),
        "kappa_64_max": _nz(k64s[k64_max_idx], 2),
        "kappa_64_max_layer": int(k64_max_idx),
        "kappa_sigma_max": _nz(max_ksigs[ks_max_idx], 2),
        "kappa_sigma_max_layer": int(ks_max_idx),
        "top_outlier_layers": top_out_ints,
        "by_block_type": bt_rederived,
    }

    # 4. Arm A2: Full-Model End-to-End Simulated BF16 Fake-Quant NLL, PPL, Fold Drift & Subset BPW
    bf16 = _req(a2, "bf16_exact", f"{mkey}.a2")
    bf16_nll = require_finite_float(_req(bf16, "nll", "bf16"), "bf16.nll")
    bf16_ppl = require_finite_float(_req(bf16, "ppl", "bf16"), "bf16.ppl")
    bf16_toks = require_strict_int(_req(bf16, "scored_tokens", "bf16"), "bf16.scored_tokens")
    require_ok(bf16_toks > 0, "BAD_SCORED_TOKENS", f"{mkey} bf16_toks={bf16_toks}")
    _require_close(math.exp(min(bf16_nll, 50.0)), bf16_ppl, max(0.05, 1e-3 * bf16_ppl), "BF16_PPL_MISMATCH", mkey)

    fg_bf16 = _req(a2, "bf16_full_free_gauge_folded", f"{mkey}.a2")
    fg_bf16_nll = require_finite_float(_req(fg_bf16, "nll", "fg_bf16"), "fg_bf16.nll")
    fg_bf16_ppl = require_finite_float(_req(fg_bf16, "ppl", "fg_bf16"), "fg_bf16.ppl")
    fg_bf16_dnll = require_finite_float(_req(fg_bf16, "delta_nll_vs_bf16", "fg_bf16"), "fg_bf16.dnll")
    fg_bf16_toks = require_strict_int(_req(fg_bf16, "scored_tokens", "fg_bf16"), "fg_bf16.scored_tokens")
    require_ok(fg_bf16_toks == bf16_toks, "BF16_FOLD_TOKENS_MISMATCH", mkey)
    _require_close(math.exp(min(fg_bf16_nll, 50.0)), fg_bf16_ppl, max(0.05, 1e-3 * fg_bf16_ppl), "BF16_FOLD_PPL_MISMATCH", mkey)
    _require_close(fg_bf16_nll - bf16_nll, fg_bf16_dnll, 1e-4, "BF16_FOLD_DNLL_MISMATCH", mkey)
    require_ok(
        abs(fg_bf16_dnll) <= BF16_FOLD_INTEGRITY_CAP_NLL,
        "BF16_FOLD_DRIFT_EXTREME",
        f"{mkey} |fg_bf16_dnll|={abs(fg_bf16_dnll)} > {BF16_FOLD_INTEGRITY_CAP_NLL}",
    )
    bf16_fold_strict_ok = bool(abs(fg_bf16_dnll) <= BF16_FOLD_STRICT_TOL_NLL)

    e2e_specs: tuple[tuple[str, float, bool], ...] = (
        ("nvfp4_g16_id", 4.50, False),
        ("nvfp4_g16_quarot_r2", 4.50, False),
        ("nvfp4_g16_full_free_gauge", 4.50, False),
        ("nvfp4_g16_full_free_gauge_sih_top", 4.50, True),
        ("nvfp4_g16_r5_wrong_inv_vo", 4.50, False),
        ("nvfp4_g16_r5_shuffled_d_star", 4.50, False),
        ("int4_g64_id", 4.25, False),
        ("int4_g64_quarot_r2", 4.25, False),
        ("int4_g64_full_free_gauge", 4.25, False),
        ("int4_g64_full_free_gauge_sih_top", 4.25, True),
    )
    top_out_set = set(top_out_ints)
    q_subset_elems, exp_nvfp4_sih_bpw = _compute_subset_bpw_from_shapes(mkey, proj_shapes, layers_b, top_out_set, 4.50, True)
    _, exp_int4_sih_bpw = _compute_subset_bpw_from_shapes(mkey, proj_shapes, layers_b, top_out_set, 4.25, True)
    tot_params_est = params_b * 1e9
    q_cov_frac = min(float(q_subset_elems) / tot_params_est, 1.0)
    est_full_nvfp4_bpw = q_cov_frac * 4.50 + (1.0 - q_cov_frac) * 16.0
    est_full_int4_bpw = q_cov_frac * 4.25 + (1.0 - q_cov_frac) * 16.0

    e2e_table: dict[str, Any] = {
        "scope": {
            "quant_implementation": "simulated_bf16_fake_quant_storage",
            "a2_uses_u64_rotation": False,
            "bpw_scope": "quantized_linear_and_3d_expert_subset_only_excl_embed_lmhead_norms_biases_routers_sinks_ssm",
            "quantized_subset_params_b": _nz(float(q_subset_elems) / 1e9, 3),
            "total_params_b": _nz(params_b, 3),
            "quantized_subset_coverage_pct": _nz(100.0 * q_cov_frac, 1),
            "estimated_full_model_bpw_nvfp4_with_bf16_remainder": _nz(est_full_nvfp4_bpw, 2),
            "estimated_full_model_bpw_int4_with_bf16_remainder": _nz(est_full_int4_bpw, 2),
            "r5_shuffled_d_star_omitted_u_dh_in_raw_capture": True,
        },
        "bf16_exact": {"nll": bf16_nll, "ppl": bf16_ppl, "scored_tokens": bf16_toks},
        "bf16_full_free_gauge_folded": {
            "nll": fg_bf16_nll,
            "ppl": fg_bf16_ppl,
            "delta_nll_vs_bf16": fg_bf16_dnll,
            "delta_ppl_vs_bf16": _nz(fg_bf16_ppl - bf16_ppl, 4),
            "strict_5e3_parity_pass": bf16_fold_strict_ok,
        },
    }
    for ak, ref_bpw, is_sih in e2e_specs:
        ad = _req(a2, ak, f"{mkey}.a2")
        nll = require_finite_float(_req(ad, "nll", ak), f"{mkey}.{ak}.nll")
        ppl = require_finite_float(_req(ad, "ppl", ak), f"{mkey}.{ak}.ppl")
        dnll = require_finite_float(_req(ad, "delta_nll_vs_bf16", ak), f"{mkey}.{ak}.dnll")
        dppl = require_finite_float(_req(ad, "delta_ppl_vs_bf16", ak), f"{mkey}.{ak}.dppl")
        ops = require_strict_int(_req(ad, "extra_runtime_ops", ak), f"{mkey}.{ak}.ops")
        bpw = require_finite_float(_req(ad, "model_avg_bpw", ak), f"{mkey}.{ak}.bpw")
        stoks = require_strict_int(_req(ad, "scored_tokens", ak), f"{mkey}.{ak}.scored_tokens")
        require_ok(ops == 0, "E2E_NONZERO_OPS", f"{mkey}.{ak}")
        require_ok(stoks == bf16_toks, "E2E_TOKENS_MISMATCH", f"{mkey}.{ak}")
        _require_close(math.exp(min(nll, 50.0)), ppl, max(0.05, 1e-3 * ppl), "E2E_PPL_MISMATCH", f"{mkey}.{ak}")
        _require_close(nll - bf16_nll, dnll, 1e-4, "E2E_DNLL_MISMATCH", f"{mkey}.{ak}")
        _require_close(ppl - bf16_ppl, dppl, max(0.05, 1e-3 * max(ppl, bf16_ppl)), "E2E_DPPL_MISMATCH", f"{mkey}.{ak}")
        exp_arm_bpw = (exp_nvfp4_sih_bpw if ref_bpw == 4.50 else exp_int4_sih_bpw) if is_sih else ref_bpw
        _require_close(bpw, exp_arm_bpw, 1e-5, "E2E_BPW_MISMATCH", f"{mkey}.{ak} bpw={bpw} exp={exp_arm_bpw}")
        e2e_table[ak] = {
            "nll": nll,
            "ppl": ppl,
            "delta_nll_vs_bf16": dnll,
            "delta_ppl_vs_bf16": dppl,
            "quantized_subset_bpw": bpw,
        }

    nvfp4_fg_dnll = e2e_table["nvfp4_g16_full_free_gauge"]["delta_nll_vs_bf16"]
    e2e_table["bf16_full_free_gauge_folded"]["drift_pct_of_nvfp4_fg_dnll"] = _nz(
        100.0 * abs(fg_bf16_dnll) / max(abs(nvfp4_fg_dnll), 1e-9), 2
    )
    r5_e2e_wrong_ok = bool(
        e2e_table["nvfp4_g16_r5_wrong_inv_vo"]["nll"] > e2e_table["nvfp4_g16_full_free_gauge"]["nll"] + 0.1
    )
    require_ok(r5_e2e_wrong_ok, "R5_E2E_WRONG_INV_FAIL", f"{mkey} wrong-inv did not degrade NLL")
    r5_e2e_shuf_degrades_fg = bool(
        e2e_table["nvfp4_g16_r5_shuffled_d_star"]["nll"] > e2e_table["nvfp4_g16_full_free_gauge"]["nll"]
    )
    r5_wrong_margin_vs_int4_id = _nz(
        e2e_table["nvfp4_g16_r5_wrong_inv_vo"]["nll"] - e2e_table["int4_g64_id"]["nll"], 6
    )

    # 5. Arm A3: 20 Hz NVML Full Arithmetic, Ratios & Throttle Verification
    a3_rederived: dict[str, Any] = {}
    nvml_max_mem_gib = 0.0
    sw_power_cap_runs: list[str] = []
    for nk in ("prefill_bf16_baseline", "prefill_bf16_full_free_gauge_folded"):
        nd = _req(a3, nk, f"{mkey}.a3")
        require_ok(_req(nd, "telemetry_complete", nk) is True, "NVML_INCOMPLETE", f"{mkey}.{nk}")
        p_ok = require_strict_int(_req(nd, "poll_ok", nk), f"{mkey}.{nk}.poll_ok")
        p_fail = require_strict_int(_req(nd, "poll_fail", nk), f"{mkey}.{nk}.poll_fail")
        t_ok = require_strict_int(_req(nd, "thr_ok", nk), f"{mkey}.{nk}.thr_ok")
        t_fail = require_strict_int(_req(nd, "thr_fail", nk), f"{mkey}.{nk}.thr_fail")
        require_ok(p_ok >= 10 and p_fail == 0 and t_ok >= 10 and t_fail == 0, "NVML_BAD_POLLS", f"{mkey}.{nk}")
        toks = require_strict_int(_req(nd, "total_tokens", nk), f"{mkey}.{nk}.toks")
        require_ok(toks > 0, "NVML_BAD_TOKS", f"{mkey}.{nk}")
        ws = require_finite_float(_req(nd, "wall_s", nk), f"{mkey}.{nk}.ws")
        ej = require_finite_float(_req(nd, "energy_j", nk), f"{mkey}.{nk}.ej")
        require_ok(ws > 0.0 and ej > 0.0, "NVML_NONPOS_TIME_ENERGY", f"{mkey}.{nk}")
        ts = require_finite_float(_req(nd, "tok_per_s", nk), f"{mkey}.{nk}.ts")
        tj = require_finite_float(_req(nd, "tok_per_j", nk), f"{mkey}.{nk}.tj")
        avg_w = require_finite_float(_req(nd, "avg_power_w", nk), f"{mkey}.{nk}.avg_power_w")
        ewh = require_finite_float(_req(nd, "energy_wh", nk), f"{mkey}.{nk}.energy_wh")
        temp_c = require_finite_float(_req(nd, "peak_temp_c", nk), f"{mkey}.{nk}.peak_temp_c")
        mem_gib = require_finite_float(_req(nd, "max_mem_used_gib", nk), f"{mkey}.{nk}.max_mem_used_gib")
        thr_hex, thr_mask = _parse_throttle_hex(_req(nd, "throttle_mask_hex", nk), f"{mkey}.{nk}")

        _require_close(float(toks) / ws, ts, max(1.0, 0.01 * ts), "NVML_TOKS_MISMATCH", f"{mkey}.{nk}")
        _require_close(float(toks) / ej, tj, max(0.05, 0.01 * tj), "NVML_TOKJ_MISMATCH", f"{mkey}.{nk}")
        _require_close(ej / ws, avg_w, max(0.5, 0.005 * avg_w), "NVML_POWER_MISMATCH", f"{mkey}.{nk}")
        _require_close(ej / 3600.0, ewh, 0.0002, "NVML_EWH_MISMATCH", f"{mkey}.{nk}")
        require_ok(10.0 <= temp_c <= 100.0, "NVML_TEMP_RANGE", f"{mkey}.{nk} temp={temp_c}")
        require_ok(0.5 <= mem_gib <= 200.0, "NVML_MEM_RANGE", f"{mkey}.{nk} mem={mem_gib}")
        nvml_max_mem_gib = max(nvml_max_mem_gib, mem_gib)
        is_sw_cap = bool(thr_mask & SW_POWER_CAP_MASK)
        if is_sw_cap:
            sw_power_cap_runs.append(f"{mkey}.{nk}")
        a3_rederived[nk] = {
            "tok_per_s": ts,
            "tok_per_j": tj,
            "avg_power_w": avg_w,
            "energy_j": ej,
            "peak_temp_c": temp_c,
            "max_mem_used_gib": mem_gib,
            "throttle_mask_hex": thr_hex,
            "sw_power_cap_0x4": is_sw_cap,
            "poll_ok": p_ok,
            "thr_ok": t_ok,
        }

    r_ts_disk = require_finite_float(_req(a3, "prefill_tok_s_ratio_fg_over_base", f"{mkey}.a3"), "r_ts")
    r_tj_disk = require_finite_float(_req(a3, "prefill_tok_j_ratio_fg_over_base", f"{mkey}.a3"), "r_tj")
    exp_r_ts = a3_rederived["prefill_bf16_full_free_gauge_folded"]["tok_per_s"] / a3_rederived["prefill_bf16_baseline"]["tok_per_s"]
    exp_r_tj = a3_rederived["prefill_bf16_full_free_gauge_folded"]["tok_per_j"] / a3_rederived["prefill_bf16_baseline"]["tok_per_j"]
    _require_close(exp_r_ts, r_ts_disk, 0.0005, "NVML_RATIO_TS_MISMATCH", mkey)
    _require_close(exp_r_tj, r_tj_disk, 0.0005, "NVML_RATIO_TJ_MISMATCH", mkey)

    return {
        "hf_id": hf_id,
        "family": family,
        "params_b": _nz(params_b, 3),
        "num_layers": n_layers,
        "loaded_vram_gib": loaded_gib,
        "in_frame_teardown_vram_mib": td_mib,
        "in_frame_teardown_pct_of_loaded": _nz(100.0 * td_mib / (loaded_gib * 1024.0), 2),
        "nvml_max_mem_used_gib": _nz(nvml_max_mem_gib, 3),
        "arm_a0_fp64": {
            **a0,
            "verification_scope": A0_VERIFICATION_SCOPE[mkey],
            "invariance_keys_checked": inv_cnt,
            "obstruction_keys_checked": obs_cnt,
        },
        "arm_a1_rederived": a1_summary,
        "arm_a2_e2e_rederived": e2e_table,
        "arm_a3_nvml_summary": {
            "prefill_bf16_baseline": a3_rederived["prefill_bf16_baseline"],
            "prefill_bf16_full_free_gauge_folded": a3_rederived["prefill_bf16_full_free_gauge_folded"],
            "tok_s_ratio_fg_over_base": _nz(exp_r_ts, 4),
            "tok_j_ratio_fg_over_base": _nz(exp_r_tj, 4),
            "sw_power_cap_0x4_runs": sw_power_cap_runs,
        },
        "arm_b_summary": arm_b_rederived,
        "r5_e2e_wrong_inv_collapsed": r5_e2e_wrong_ok,
        "r5_e2e_wrong_inv_margin_vs_int4_id_nll": r5_wrong_margin_vs_int4_id,
        "r5_e2e_shuffled_degrades_fg": r5_e2e_shuf_degrades_fg,
        "r5_e2e_shuffled_margin_vs_fg_nll": _nz(
            e2e_table["nvfp4_g16_r5_shuffled_d_star"]["nll"] - e2e_table["nvfp4_g16_full_free_gauge"]["nll"], 6
        ),
        "bf16_fold_strict_5e3_pass": bf16_fold_strict_ok,
    }


def verify_and_derive(raw: dict[str, Any], raw_sha256: str) -> dict[str, Any]:
    require_ok(isinstance(raw, dict), "RAW_NOT_DICT", "raw payload must be JSON object")
    require_ok(_req(raw, "schema_version", "root") == EXPECTED_RAW_SCHEMA, "BAD_SCHEMA", "Unexpected schema")
    require_sha256_hex(raw_sha256, "raw_sha256")

    hw = _req(raw, "hardware", "root")
    acct = _req(raw, "compute_accounting", "root")
    prompts = _req(raw, "prompts", "root")
    models = _req(raw, "models", "root")

    gpu_name = require_nonempty_str(_req(hw, "gpu_name", "hardware"), "hardware.gpu_name")
    vram_gib = require_finite_float(_req(hw, "vram_gib", "hardware"), "vram_gib")
    spend_usd = require_finite_float(_req(acct, "estimated_modal_spend_usd", "acct"), "spend_usd")
    hard_cap = require_finite_float(_req(acct, "hard_cap_usd", "acct"), "hard_cap")
    wall_s = require_finite_float(_req(acct, "total_wall_s", "acct"), "wall_s")
    hourly = require_finite_float(_req(acct, "hourly_rate_usd", "acct"), "hourly")
    neb_spend = require_finite_float(_req(acct, "nebius_spent_usd", "acct"), "neb_spend")
    neb_inst = require_strict_int(_req(acct, "nebius_instances", "acct"), "neb_inst")
    alloc_peak_gib = require_finite_float(_req(acct, "peak_vram_gib", "acct"), "peak_vram_gib")
    teardown_mib = require_finite_float(_req(acct, "teardown_vram_mib", "acct"), "teardown_mib")

    cal_cnt = require_strict_int(_req(prompts, "cal_count", "prompts"), "prompts.cal_count")
    eval_cnt = require_strict_int(_req(prompts, "eval_count", "prompts"), "prompts.eval_count")
    cal_sha = require_sha256_hex(_req(prompts, "cal_sha256", "prompts"), "prompts.cal_sha256")
    eval_sha = require_sha256_hex(_req(prompts, "eval_sha256", "prompts"), "prompts.eval_sha256")
    require_ok(cal_cnt == 16 and eval_cnt == 8 and cal_sha != eval_sha, "PROMPTS_INVALID", "Prompt counts/disjointness invalid")

    require_ok(wall_s > 0.0 and hourly > 0.0, "BAD_WALL_OR_RATE", f"wall_s={wall_s}, hourly={hourly}")
    _require_close((wall_s / 3600.0) * hourly, spend_usd, 0.002, "SPEND_MISMATCH", "Spend arithmetic mismatch")
    require_ok(hard_cap <= 10.0, "CAP_TOO_HIGH", f"hard_cap={hard_cap}")
    require_ok(spend_usd <= hard_cap, "BUDGET_EXCEEDED", f"spend={spend_usd} > cap={hard_cap}")
    require_ok(neb_spend == 0.0 and neb_inst == 0, "NEBIUS_NONZERO", f"neb_spend={neb_spend}, inst={neb_inst}")
    require_ok(vram_gib >= 135.0, "VRAM_TOO_SMALL", f"vram={vram_gib}")
    require_ok(alloc_peak_gib > 0.0, "BAD_ALLOC_PEAK_VRAM", f"alloc_peak={alloc_peak_gib}")
    require_ok(0.0 <= teardown_mib <= 64.0, "TEARDOWN_VRAM_HIGH", f"teardown_mib={teardown_mib}")

    per_model: dict[str, Any] = {}
    total_layers = 0
    for mkey in EXPECTED_MODELS:
        per_model[mkey] = _verify_one_model(mkey, _req(models, mkey, "models"))
        total_layers += per_model[mkey]["num_layers"]

    mp1_check = mp_median_check(1.0)
    _check_mp1_bounds(mp1_check)

    # Dynamic, zero-hardcoded-True cross-architecture gates
    nvml_peak_gib = max(per_model[mk]["nvml_max_mem_used_gib"] for mk in EXPECTED_MODELS)
    in_frame_mibs = {mk: per_model[mk]["in_frame_teardown_vram_mib"] for mk in EXPECTED_MODELS}
    in_frame_seq = [in_frame_mibs[mk] for mk in EXPECTED_MODELS]
    in_frame_monotonic = bool(in_frame_seq[0] < in_frame_seq[1] < in_frame_seq[2])

    g1_pass = bool(
        vram_gib >= 135.0
        and spend_usd <= hard_cap <= 10.0
        and neb_spend == 0.0
        and neb_inst == 0
        and 0.0 <= teardown_mib <= 64.0
        and cal_cnt == 16
        and eval_cnt == 8
        and cal_sha != eval_sha
    )

    fp64_all_ok = all(
        per_model[mk]["arm_a0_fp64"]["invariance_pass"] is True
        and per_model[mk]["arm_a0_fp64"]["obstructions_pass"] is True
        and per_model[mk]["arm_a0_fp64"]["extra_runtime_ops"] == 0
        for mk in EXPECTED_MODELS
    )
    bf16_fold_drifts = {
        mk: per_model[mk]["arm_a2_e2e_rederived"]["bf16_full_free_gauge_folded"]["delta_nll_vs_bf16"]
        for mk in EXPECTED_MODELS
    }
    bf16_fold_exceeds_5e3 = [mk for mk in EXPECTED_MODELS if not per_model[mk]["bf16_fold_strict_5e3_pass"]]
    bf16_fold_strict_all_ok = len(bf16_fold_exceeds_5e3) == 0
    g2_pass = bool(fp64_all_ok and bf16_fold_strict_all_ok)

    a1_dstar_wins = sum(
        1
        for mk in EXPECTED_MODELS
        if per_model[mk]["arm_a1_rederived"]["nvfp4_g16"]["delta_d_star_u64_vs_id_db"] > 0.0
        and per_model[mk]["arm_a1_rederived"]["int4_g64"]["delta_d_star_u64_vs_id_db"] > 0.0
    )
    a1_r5_wrong_all_ok = all(
        per_model[mk]["arm_a1_rederived"][qn]["r5_wrong_inv_collapse_count"] == EXPECTED_A1_PROJ_COUNTS[mk]
        for mk in EXPECTED_MODELS
        for qn in ("nvfp4_g16", "int4_g64")
    )
    a1_r5_shuf_exceptions = [
        f"{mk}.{qn}:{exc}"
        for mk in EXPECTED_MODELS
        for qn in ("nvfp4_g16", "int4_g64")
        for exc in per_model[mk]["arm_a1_rederived"][qn]["r5_shuffled_exceptions"]
    ]
    a1_r5_shuf_all_ok = len(a1_r5_shuf_exceptions) == 0
    g3_pass = bool(a1_dstar_wins == len(EXPECTED_MODELS) and a1_r5_wrong_all_ok and a1_r5_shuf_all_ok)

    e2e_fg_improves_nvfp4 = sum(
        1
        for mk in EXPECTED_MODELS
        if per_model[mk]["arm_a2_e2e_rederived"]["nvfp4_g16_full_free_gauge"]["nll"]
        < per_model[mk]["arm_a2_e2e_rederived"]["nvfp4_g16_id"]["nll"]
    )
    e2e_fg_improves_int4 = sum(
        1
        for mk in EXPECTED_MODELS
        if per_model[mk]["arm_a2_e2e_rederived"]["int4_g64_full_free_gauge"]["nll"]
        < per_model[mk]["arm_a2_e2e_rederived"]["int4_g64_id"]["nll"]
    )
    r5_e2e_wrong_all3 = all(per_model[mk]["r5_e2e_wrong_inv_collapsed"] for mk in EXPECTED_MODELS)
    r5_e2e_shuf_failed_models = [mk for mk in EXPECTED_MODELS if not per_model[mk]["r5_e2e_shuffled_degrades_fg"]]
    r5_e2e_shuf_all3 = len(r5_e2e_shuf_failed_models) == 0
    moe_hybrid_models = ("gpt_oss_20b", "nemotron_3p5_lightning_30b")
    moe_hybrid_subset_pass = all(
        per_model[mk]["arm_a2_e2e_rederived"]["nvfp4_g16_full_free_gauge"]["nll"]
        < per_model[mk]["arm_a2_e2e_rederived"]["nvfp4_g16_id"]["nll"]
        and per_model[mk]["arm_a2_e2e_rederived"]["int4_g64_full_free_gauge"]["nll"]
        < per_model[mk]["arm_a2_e2e_rederived"]["int4_g64_id"]["nll"]
        and per_model[mk]["r5_e2e_wrong_inv_collapsed"]
        and per_model[mk]["r5_e2e_shuffled_degrades_fg"]
        for mk in moe_hybrid_models
    )
    g4_pass = bool(
        e2e_fg_improves_nvfp4 == len(EXPECTED_MODELS)
        and e2e_fg_improves_int4 == len(EXPECTED_MODELS)
        and r5_e2e_wrong_all3
        and r5_e2e_shuf_all3
    )

    all_sw_cap_runs = [
        run for mk in EXPECTED_MODELS for run in per_model[mk]["arm_a3_nvml_summary"]["sw_power_cap_0x4_runs"]
    ]
    g5_pass = bool(
        len(per_model) == len(EXPECTED_MODELS)
        and all(
            per_model[mk]["arm_a3_nvml_summary"]["prefill_bf16_baseline"]["poll_ok"] >= 10
            and per_model[mk]["arm_a3_nvml_summary"]["prefill_bf16_full_free_gauge_folded"]["poll_ok"] >= 10
            for mk in EXPECTED_MODELS
        )
    )
    g6_pass = bool(total_layers == sum(EXPECTED_MODEL_LAYERS.values()) and 0.65 <= mp1_check <= 0.66)

    gates = {
        "G1_hardware_budget_teardown": {
            "pass": g1_pass,
            "gpu_name": gpu_name,
            "vram_gib": vram_gib,
            "allocated_peak_vram_gib": alloc_peak_gib,
            "nvml_peak_used_gib": _nz(nvml_peak_gib, 3),
            "estimated_modal_spend_usd": spend_usd,
            "hard_cap_usd": hard_cap,
            "nebius_spent_usd": neb_spend,
            "nebius_instances": neb_inst,
            "provider_accounting_scope": "declared_script_metadata_plus_wall_clock_arithmetic",
            "post_process_teardown_vram_mib": teardown_mib,
            "in_frame_teardown_vram_mib_by_model": in_frame_mibs,
            "in_frame_residual_monotonic_growth": in_frame_monotonic,
            "prompts_disjoint_verified": bool(cal_cnt == 16 and eval_cnt == 8 and cal_sha != eval_sha),
        },
        "G2_exact_fp64_3arch_invariance_and_new_obstructions": {
            "pass": g2_pass,
            "fp64_sliced_algebra_pass": fp64_all_ok,
            "bf16_full_model_fold_parity_5e3_pass": bf16_fold_strict_all_ok,
            "bf16_fold_strict_tol_nll": BF16_FOLD_STRICT_TOL_NLL,
            "bf16_full_model_fold_drift_nll": bf16_fold_drifts,
            "bf16_fold_drift_exceeds_5e3_models": bf16_fold_exceeds_5e3,
            "models_verified": list(EXPECTED_MODELS),
            "extra_runtime_ops": 0,
        },
        "G3_arm_a1_layerwise_dstar_and_r5_3arch": {
            "pass": g3_pass,
            "total_projections_verified": sum(EXPECTED_A1_PROJ_COUNTS.values()),
            "models_dstar_u64_beats_id_both_formats": a1_dstar_wins,
            "r5_wrong_inv_all_collapsed": a1_r5_wrong_all_ok,
            "r5_shuffled_all_degraded": a1_r5_shuf_all_ok,
            "r5_shuffled_exceptions": a1_r5_shuf_exceptions,
            "operator_scope": "a1_uses_u64_rotation_and_sih_col_not_deployed_in_a2",
        },
        "G4_arm_a2_e2e_nll_and_r5_3arch": {
            "pass": g4_pass,
            "moe_hybrid_subset_pass": moe_hybrid_subset_pass,
            "models_fg_improves_nvfp4_nll": e2e_fg_improves_nvfp4,
            "models_fg_improves_int4_nll": e2e_fg_improves_int4,
            "r5_wrong_inv_collapsed_all3": r5_e2e_wrong_all3,
            "r5_shuffled_degrades_fg_all3": r5_e2e_shuf_all3,
            "r5_shuffled_failed_models": r5_e2e_shuf_failed_models,
            "ministral3_nvfp4_fg_regressed_vs_id": bool(
                per_model["ministral3_14b"]["arm_a2_e2e_rederived"]["nvfp4_g16_full_free_gauge"]["nll"]
                > per_model["ministral3_14b"]["arm_a2_e2e_rederived"]["nvfp4_g16_id"]["nll"]
            ),
        },
        "G5_nvml_20hz_complete_3arch": {
            "pass": g5_pass,
            "models_telemetry_complete": len(per_model),
            "sw_power_cap_0x4_runs": all_sw_cap_runs,
            "sw_power_cap_0x4_count": len(all_sw_cap_runs),
            "unthrottled_all_runs": len(all_sw_cap_runs) == 0,
        },
        "G6_arm_b_cross_arch_tomography_complete": {
            "pass": g6_pass,
            "total_layers_analyzed": total_layers,
            "mp_median_gamma_1_verified": _nz(mp1_check, 6),
        },
    }

    engineering_integrity_passed = bool(
        g1_pass and fp64_all_ok and a1_r5_wrong_all_ok and r5_e2e_wrong_all3 and g5_pass and g6_pass
    )
    overall_pass = all(bool(g["pass"]) for g in gates.values())
    if overall_pass:
        verdict_label = "ALL_GATES_PASS"
    elif engineering_integrity_passed and moe_hybrid_subset_pass:
        verdict_label = "PARTIAL_ARCHITECTURE_DEPENDENT"
    else:
        verdict_label = "FALSIFIED_OR_INCOMPLETE"

    verdict: dict[str, Any] = {
        "schema_version": SCHEMA_VERDICT,
        "raw_data_sha256": raw_sha256,
        "engineering_integrity_passed": engineering_integrity_passed,
        "overall_pass": overall_pass,
        "verdict_label": verdict_label,
        "gates": gates,
        "models": per_model,
        "published_prior_anchors": _req(raw, "published_prior_anchors", "root"),
    }
    verdict["payload_sha256"] = hashlib.sha256(canonical_json_bytes(verdict)).hexdigest()
    return verdict


def verify_report_parity(verdict: dict[str, Any], report_text: str) -> None:
    """Fail-closed parity check ensuring report prose & tables match disk-derived verdict metrics."""
    require_ok("\r" not in report_text, "REPORT_CRLF_FORBIDDEN", "CR byte found in report")
    min_a3 = verdict["models"]["ministral3_14b"]["arm_a3_nvml_summary"]
    nem_bt = verdict["models"]["nemotron_3p5_lightning_30b"]["arm_b_summary"]["by_block_type"]
    nem_fold = verdict["models"]["nemotron_3p5_lightning_30b"]["arm_a2_e2e_rederived"]["bf16_full_free_gauge_folded"]
    gpt_a1 = verdict["models"]["gpt_oss_20b"]["arm_a1_rederived"]["nvfp4_g16"]
    nem_a1_nv = verdict["models"]["nemotron_3p5_lightning_30b"]["arm_a1_rederived"]["nvfp4_g16"]
    nem_a1_i4 = verdict["models"]["nemotron_3p5_lightning_30b"]["arm_a1_rederived"]["int4_g64"]
    g1 = verdict["gates"]["G1_hardware_budget_teardown"]

    attn_pr = f"{nem_bt['full_attention']['pr_min']:.3f}@L{nem_bt['full_attention']['pr_min_layer']}"
    attn_k64 = f"{nem_bt['full_attention']['kappa_64_max']:,.0f}@L{nem_bt['full_attention']['kappa_64_max_layer']}"
    moe_pr = f"{nem_bt['relu2_moe']['pr_min']:.3f}@L{nem_bt['relu2_moe']['pr_min_layer']}"
    moe_k64 = f"{nem_bt['relu2_moe']['kappa_64_max']:,.0f}@L{nem_bt['relu2_moe']['kappa_64_max_layer']}"

    required_tokens = (
        verdict["raw_data_sha256"],
        verdict["payload_sha256"],
        verdict["verdict_label"],
        f"{g1['allocated_peak_vram_gib']:.3f}",
        f"{g1['nvml_peak_used_gib']:.3f}",
        f"{min_a3['prefill_bf16_baseline']['max_mem_used_gib']:.3f}",
        f"{min_a3['prefill_bf16_baseline']['peak_temp_c']:.1f} C",
        f"{min_a3['prefill_bf16_full_free_gauge_folded']['peak_temp_c']:.1f} C",
        "0x4",
        "SwPowerCap",
        f"{nem_fold['delta_nll_vs_bf16']:+.5f}",
        f"{gpt_a1['delta_d_star_u64_vs_id_db']:+.2f}",
        f"{gpt_a1['delta_sih_col_k1_net_vs_id_db']:+.2f}",
        f"{nem_a1_nv['delta_sih_col_k1_net_vs_id_db']:+.2f}",
        f"{nem_a1_nv['delta_sih_col_k4_net_vs_id_db']:+.2f}",
        f"{nem_a1_i4['delta_sih_col_k4_net_vs_id_db']:+.2f}",
        "quantized_subset_bpw",
        "simulated fake-quant",
    )
    for tok in required_tokens:
        require_ok(tok in report_text, "REPORT_PARITY_MISSING", f"Report missing disk-derived token {tok!r}")

    require_ok("38.1 GiB" not in report_text, "REPORT_STALE_MISMATCH", "Report retains stale 38.1 GiB NVML value")

    attn_rows = [ln for ln in report_text.splitlines() if "Nemotron-3.5" in ln and "Full Attn" in ln and ln.startswith("|")]
    moe_rows = [ln for ln in report_text.splitlines() if "Nemotron-3.5" in ln and "ReLU^2 MoE" in ln and ln.startswith("|")]
    require_ok(
        len(attn_rows) == 1 and attn_pr in attn_rows[0] and attn_k64 in attn_rows[0] and "@L13" not in attn_rows[0],
        "REPORT_NEMOTRON_ATTN_ROW",
        f"Nemotron Full Attn row must contain {attn_pr}/{attn_k64} and not @L13",
    )
    require_ok(
        len(moe_rows) == 1 and moe_pr in moe_rows[0] and moe_k64 in moe_rows[0],
        "REPORT_NEMOTRON_MOE_ROW",
        f"Nemotron ReLU^2 MoE row must contain {moe_pr}/{moe_k64}",
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify & re-derive 2026 3-Architecture B200 study results")
    parser.add_argument("--raw", type=str, default="raw_b200_frontier_2026.json", help="Raw JSON from Modal B200")
    parser.add_argument("--out", type=str, default="STAGE1_VERDICT.json", help="Canonical verdict JSON")
    parser.add_argument("--report", type=str, default=None, help="Optional Markdown report path to check parity")
    parser.add_argument("--check", action="store_true", help="Strict parity check against existing --out")
    args = parser.parse_args(argv)

    raw_path = Path(args.raw)
    out_path = Path(args.out)
    raw_bytes = raw_path.read_bytes()
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    verdict = verify_and_derive(load_json_strict(raw_path), raw_sha)
    out_bytes = canonical_json_bytes(verdict)

    if args.report is not None:
        verify_report_parity(verdict, Path(args.report).read_text(encoding="utf-8"))

    if args.check:
        disk_obj = load_json_strict(out_path)
        require_ok(_strict_json_eq(verdict, disk_obj), "VERDICT_PARITY_FAIL", f"{out_path.name} differs")
        require_ok(out_path.read_bytes() == out_bytes, "VERDICT_BYTES_MISMATCH", f"{out_path.name} bytes differ")
        print(
            json.dumps(
                {
                    "check": "PASS",
                    "engineering_integrity_passed": verdict["engineering_integrity_passed"],
                    "overall_pass": verdict["overall_pass"],
                    "verdict_label": verdict["verdict_label"],
                    "payload_sha256": verdict["payload_sha256"],
                }
            )
        )
        return 0

    out_path.write_bytes(out_bytes)
    print(
        json.dumps(
            {
                "wrote": out_path.name,
                "engineering_integrity_passed": verdict["engineering_integrity_passed"],
                "overall_pass": verdict["overall_pass"],
                "verdict_label": verdict["verdict_label"],
                "payload_sha256": verdict["payload_sha256"],
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
