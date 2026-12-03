"""Comprehensive test suite and R5 adversarial control battery for EXP-SINKHORN-JVP-EXACT.

Execution hygiene:
- ZERO bare assert statements (uses TestFailure + check())
- Safe under python3 -I -B, -I -O -B, and -I -B -W error (bit-identical canonical JSON stdout)
- Covers all 18 preregistered R5 controls (R5-01..R5-18), exact-Q oracle, two-sided Power-Sinkhorn,
  TangentOnly forward-mode JVP, and full 5-seed locked SwiGLU benchmark.
"""

from __future__ import annotations

import copy
from fractions import Fraction
import importlib.util
import json
import math
from pathlib import Path
import sys
from typing import Any, Callable

import numpy as np


class TestFailure(RuntimeError):
    """Explicit non-assert test failure exception (unaffected by python -O)."""


def check(cond: bool, message: str) -> None:
    if not cond:
        raise TestFailure(message)


def expect_error(fn: Callable[[], Any], exc_cls: type[Exception], expected_code: str, label: str) -> None:
    try:
        fn()
    except exc_cls as exc:
        code = getattr(exc, "code", None)
        check(code == expected_code, f"{label}: expected error code {expected_code}, got {code}")
        return
    raise TestFailure(f"{label}: expected {exc_cls.__name__}({expected_code}), but succeeded")


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    check(spec is not None and spec.loader is not None, f"failed to load module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ROOT = Path(__file__).resolve().parents[1]
EQ = _load_module("exact_q_sinkhorn_jvp", ROOT / "src" / "exact_q_sinkhorn_jvp.py")
SJ = _load_module("sinkhorn_jvp_scale", ROOT / "src" / "sinkhorn_jvp_scale.py")


def test_exact_q_oracle_and_guards() -> dict[str, Any]:
    """Verify exact-Q oracle witnesses, AST audit, and every trust-path guard & boundary."""
    # strict_int guards (R5-11)
    check(EQ.strict_int(7, "x") == 7, "strict_int valid int")
    expect_error(lambda: EQ.strict_int(True, "x"), EQ.OracleError, "STRICT_INT_BOOL_REJECTED", "eq strict_int bool")
    expect_error(lambda: EQ.strict_int("7", "x"), EQ.OracleError, "STRICT_INT_TYPE_REJECTED", "eq strict_int str")

    # as_exact_q / as_pos_q guards (R5-15)
    check(EQ.as_exact_q(3, "q") == Fraction(3, 1), "as_exact_q int")
    check(EQ.as_exact_q(Fraction(2, 5), "q") == Fraction(2, 5), "as_exact_q Fraction")
    expect_error(lambda: EQ.as_exact_q(False, "q"), EQ.OracleError, "STRICT_INT_BOOL_REJECTED", "as_exact_q bool")
    expect_error(lambda: EQ.as_exact_q(1.5, "q"), EQ.OracleError, "EXACT_Q_FLOAT_REJECTED", "R5-15 float rejected")
    expect_error(lambda: EQ.as_exact_q("1/2", "q"), EQ.OracleError, "EXACT_Q_TYPE_REJECTED", "as_exact_q str")
    check(EQ.as_pos_q(Fraction(1, 3), "q") == Fraction(1, 3), "as_pos_q positive")
    expect_error(lambda: EQ.as_pos_q(0, "q"), EQ.OracleError, "NONPOSITIVE_Q", "as_pos_q boundary zero")
    expect_error(lambda: EQ.as_pos_q(-2, "q"), EQ.OracleError, "NONPOSITIVE_Q", "as_pos_q negative")

    # strict_json_loads guards (R5-18)
    check(EQ.strict_json_loads('{"a": 1, "b": 2}') == {"a": 1, "b": 2}, "eq strict_json valid")
    expect_error(lambda: EQ.strict_json_loads('{"a": 1, "a": 2}'), EQ.OracleError, "JSON_DUPLICATE_KEY", "R5-18 eq dup key")
    expect_error(lambda: EQ.strict_json_loads('{"a": NaN}'), EQ.OracleError, "JSON_NONFINITE", "eq nonfinite json")

    # audit_zero_float_source guards
    expect_error(lambda: EQ.audit_zero_float_source("x = 1.5\n"), EQ.OracleError, "ORACLE_FLOAT_LITERAL", "ast float lit")
    expect_error(lambda: EQ.audit_zero_float_source("assert True\n"), EQ.OracleError, "ORACLE_BARE_ASSERT", "ast bare assert")
    expect_error(lambda: EQ.audit_zero_float_source("import math\n"), EQ.OracleError, "ORACLE_FORBIDDEN_IMPORT", "ast import math")
    expect_error(lambda: EQ.audit_zero_float_source("from numpy import array\n"), EQ.OracleError, "ORACLE_FORBIDDEN_IMPORT", "ast from numpy")
    expect_error(lambda: EQ.audit_zero_float_source("x = float(1)\n"), EQ.OracleError, "ORACLE_FORBIDDEN_CALL", "ast float call")
    expect_error(lambda: EQ.audit_zero_float_source("x = y.sqrt()\n"), EQ.OracleError, "ORACLE_FORBIDDEN_CALL", "ast attr sqrt")

    # phi2_objective guards and exact boundary (aij == 0 allowed, aij < 0 rejected)
    check(EQ.phi2_objective([[0, 1], [1, 0]], [1, 1], [1, 1], [1, 1], [1, 1]) == Fraction(8, 1), "phi2 zero boundary entry")
    expect_error(lambda: EQ.phi2_objective([], [], [], [], []), EQ.OracleError, "EMPTY_MATRIX", "phi2 empty A")
    expect_error(lambda: EQ.phi2_objective([[]], [1], [], [1], []), EQ.OracleError, "EMPTY_MATRIX", "phi2 empty cols")
    expect_error(lambda: EQ.phi2_objective([[1]], [1, 2], [1], [1], [1]), EQ.OracleError, "SHAPE_MISMATCH", "phi2 row len")
    expect_error(lambda: EQ.phi2_objective([[1]], [1], [1, 2], [1], [1]), EQ.OracleError, "SHAPE_MISMATCH", "phi2 col len")
    expect_error(lambda: EQ.phi2_objective([[1, 2], [3]], [1, 1], [1, 1], [1, 1], [1, 1]), EQ.OracleError, "SHAPE_MISMATCH", "phi2 ragged")
    expect_error(lambda: EQ.phi2_objective([[-1]], [1], [1], [1], [1]), EQ.OracleError, "NEGATIVE_ENERGY", "phi2 neg A")

    # certify_power_sinkhorn_equilibrium guards (R5-16)
    expect_error(lambda: EQ.certify_power_sinkhorn_equilibrium([], [], [], [], []), EQ.OracleError, "EMPTY_MATRIX", "cert empty A")
    expect_error(lambda: EQ.certify_power_sinkhorn_equilibrium([[]], [1], [], [1], []), EQ.OracleError, "EMPTY_MATRIX", "cert empty cols")
    expect_error(lambda: EQ.certify_power_sinkhorn_equilibrium([[1]], [], [1], [1], [1]), EQ.OracleError, "SHAPE_MISMATCH", "cert row len short")
    expect_error(lambda: EQ.certify_power_sinkhorn_equilibrium([[1]], [1], [], [1], [1]), EQ.OracleError, "SHAPE_MISMATCH", "cert col len short")
    expect_error(
        lambda: EQ.certify_power_sinkhorn_equilibrium([[0, 0], [0, 0]], [1, 1], [1, 1], [1, 1], [1, 1]),
        EQ.OracleError,
        "SINKHORN_STATIONARITY_MISMATCH",
        "cert zero constants",
    )
    expect_error(
        lambda: EQ.certify_power_sinkhorn_equilibrium([[1, 1], [1, 1]], [1, 2], [1, 1], [1, 1], [1, 1]),
        EQ.OracleError,
        "SINKHORN_STATIONARITY_MISMATCH",
        "R5-16 row-only stationarity mismatch",
    )
    expect_error(
        lambda: EQ.certify_power_sinkhorn_equilibrium([[1, 1], [1, 1]], [1, 1], [1, 2], [1, 1], [1, 1]),
        EQ.OracleError,
        "SINKHORN_STATIONARITY_MISMATCH",
        "R5-16 col-only stationarity mismatch",
    )

    # check_cross_ratio_equal guards (R5-17)
    expect_error(lambda: EQ.check_cross_ratio_equal([[1]], [[1, 1], [1, 1]]), EQ.OracleError, "SHAPE_MISMATCH", "cr shape before")
    expect_error(lambda: EQ.check_cross_ratio_equal([[1, 1], [1, 1]], [[1]]), EQ.OracleError, "SHAPE_MISMATCH", "cr shape after")
    expect_error(
        lambda: EQ.check_cross_ratio_equal([[4, 1], [1, 1]], [[3, 1], [1, 1]]),
        EQ.OracleError,
        "SINKHORN_CROSS_RATIO_MISMATCH",
        "R5-17 cross-ratio drifted",
    )

    # sinkhorn_exact_q_trace guards and boundary steps == 1
    tr1 = EQ.sinkhorn_exact_q_trace([[4, 1], [1, 1]], [6, 6], [6, 6], 1)
    check(len(tr1) == 2, "sinkhorn trace steps==1 boundary")
    expect_error(lambda: EQ.sinkhorn_exact_q_trace([[4, 1], [1, 1]], [6, 6], [6, 6], 0), EQ.OracleError, "INVALID_STEPS", "sinkhorn steps=0")
    expect_error(lambda: EQ.sinkhorn_exact_q_trace([], [], [], 1), EQ.OracleError, "EMPTY_MATRIX", "sinkhorn empty A")
    expect_error(lambda: EQ.sinkhorn_exact_q_trace([[1, 1], [1, 1]], [2], [1, 1], 1), EQ.OracleError, "SHAPE_MISMATCH", "sinkhorn target len")
    expect_error(
        lambda: EQ.sinkhorn_exact_q_trace([[1, 1], [1, 1]], [2, 2], [1, 1], 1),
        EQ.OracleError,
        "MARGINAL_MASS_MISMATCH",
        "sinkhorn marginal mass mismatch",
    )

    # Full oracle execution + single-field corruption battery on verify_oracle_report (M049..M058)
    report = EQ.run_exact_q_oracle()
    corruptions = [
        ("dipole_rank2", "det_W", 6, "DIPOLE_EQUILIBRIUM_MISMATCH"),
        ("dipole_rank2", "phi2_opt", "3268", "DIPOLE_DOMINANCE_MISMATCH"),
        ("dipole_rank2", "gauge_invariant", False, "DIPOLE_OPTIMALITY_FAIL"),
        ("dipole_rank2", "reduction_1sided_cL", "7", "REDUCTION_1SIDED_FAIL"),
        ("sinkhorn_contraction", "contraction_2x2_exact", "1/8", "SINKHORN_2X2_FAIL"),
        ("sinkhorn_contraction", "monotone_3x3", False, "SINKHORN_3X3_INVARIANT_FAIL"),
        ("swiglu_gauge_silu", "bilinear_gauge_exact_zero", False, "GAUGE_INVARIANCE_FAIL"),
        ("swiglu_gauge_silu", "phi_quad_defect_L2_z1", "0", "SILU_OBSTRUCTION_FAIL"),
        ("u64_dipole_smearing", "u64_orthog_64x64", False, "U64_SMEARING_FAIL"),
        ("tangent_only_jvp", "hadamard4_zero_variance_exact", False, "TANGENT_JVP_FAIL"),
    ]
    for sec, key, bad_val, err_code in corruptions:
        tampered = copy.deepcopy(report)
        tampered[sec][key] = bad_val
        expect_error(lambda t=tampered: EQ.verify_oracle_report(t), EQ.OracleError, err_code, f"tamper {sec}.{key}")

    return report


def test_sinkhorn_jvp_scale_guards_and_math() -> dict[str, Any]:
    """Verify every guard, boundary, R5 control (R5-01..R5-18), and mathematical invariant in sinkhorn_jvp_scale."""
    # strict_int & strict_json_loads (R5-11, R5-18)
    check(SJ.strict_int(5, "n") == 5, "sj strict_int valid")
    expect_error(lambda: SJ.strict_int(True, "n"), SJ.ScaleError, "STRICT_INT_BOOL_REJECTED", "R5-11 sj bool")
    expect_error(lambda: SJ.strict_int(3.0, "n"), SJ.ScaleError, "STRICT_INT_TYPE_REJECTED", "sj float as int")
    check(SJ.strict_json_loads('{"k": 1}') == {"k": 1}, "sj json valid")
    expect_error(lambda: SJ.strict_json_loads('{"k": 1, "k": 2}'), SJ.ScaleError, "JSON_DUPLICATE_KEY", "R5-18 sj dup key")
    expect_error(lambda: SJ.strict_json_loads('{"k": Infinity}'), SJ.ScaleError, "JSON_NONFINITE", "sj nonfinite json")

    # Exact-Q parity on rank-2 dipole W = [[3, 1], [2, 3]]
    W2 = np.array([[3.0, 1.0], [2.0, 3.0]], dtype=np.float64)
    s2 = np.array([10.0, 13.0], dtype=np.float64)
    h2 = np.array([8.0, 1.0], dtype=np.float64)
    res_ep = SJ.compute_two_sided_sinkhorn_scales(W2, s2, h2, mode="epilogue_dequant", iters=20)
    res_bf = SJ.compute_two_sided_sinkhorn_scales(W2, s2, h2, mode="gauge_free_bilinear", iters=1)  # boundary iters==1
    check(abs(res_ep["phi2_final"] - 3267.0) < 1e-9, f"rank-2 dipole Phi_2 != 3267: {res_ep['phi2_final']}")
    check(res_ep["stationarity_spread_final"] < 1.0 + 1e-10, "stationarity did not converge")
    check(res_ep["epilogue_dequant_needed"] is True and res_ep["runtime_extra_ops"] == 2, "epilogue metadata")
    check(res_bf["epilogue_dequant_needed"] is False and res_bf["runtime_extra_ops"] == 0, "bilinear metadata")
    for idx in range(len(res_ep["phi2_trace"]) - 1):
        check(res_ep["phi2_trace"][idx + 1] <= res_ep["phi2_trace"][idx] + 1e-11, "phi2 trace not monotone")

    # Input validation guards R5-06..R5-12
    expect_error(lambda: SJ.compute_two_sided_sinkhorn_scales(W2, s2, h2, mode="bad_mode"), SJ.ScaleError, "INVALID_SCALING_MODE", "R5-10 mode")
    expect_error(lambda: SJ.compute_two_sided_sinkhorn_scales(W2, s2, h2, iters=0), SJ.ScaleError, "INVALID_ITERS", "R5-11 iters=0")
    expect_error(lambda: SJ.compute_two_sided_sinkhorn_scales(W2, s2, h2, iters=True), SJ.ScaleError, "STRICT_INT_BOOL_REJECTED", "R5-11 iters=True")
    expect_error(lambda: SJ.compute_two_sided_sinkhorn_scales([1.0, 2.0], s2, h2), SJ.ScaleError, "SHAPE_MISMATCH", "W 1D")
    expect_error(lambda: SJ.compute_two_sided_sinkhorn_scales([[math.nan, 1.0], [1.0, 1.0]], s2, h2), SJ.ScaleError, "NONFINITE_INPUT", "R5-08 W NaN")
    expect_error(lambda: SJ.compute_two_sided_sinkhorn_scales(W2, [1.0], h2), SJ.ScaleError, "SHAPE_MISMATCH", "R5-09 sigma len")
    expect_error(lambda: SJ.compute_two_sided_sinkhorn_scales(W2, [math.inf, 1.0], h2), SJ.ScaleError, "NONFINITE_INPUT", "R5-08 sigma Inf")
    expect_error(lambda: SJ.compute_two_sided_sinkhorn_scales(W2, [0.0, 1.0], h2), SJ.ScaleError, "NONPOSITIVE_SIGMA_IN", "R5-07 sigma <= 0")
    expect_error(lambda: SJ.compute_two_sided_sinkhorn_scales(W2, s2, [0.0, 1.0]), SJ.ScaleError, "NONPOSITIVE_H_OUT", "R5-06 h <= 0")
    expect_error(lambda: SJ.compute_two_sided_sinkhorn_scales([[0.0, 0.0], [1.0, 2.0]], s2, h2), SJ.ScaleError, "ZERO_ENERGY_SLICE", "R5-12 zero row")
    expect_error(lambda: SJ.compute_two_sided_sinkhorn_scales([[0.0, 1.0], [0.0, 2.0]], s2, h2), SJ.ScaleError, "ZERO_ENERGY_SLICE", "R5-12 zero col")
    expect_error(lambda: SJ.compute_one_sided_d_star([[0.0, 1.0], [0.0, 2.0]], s2), SJ.ScaleError, "ZERO_ENERGY_SLICE", "dstar zero col")

    # TangentOnly JVP guards (R5-13, R5-14) + 2D/3D exact & U-stat tests
    rng = np.random.default_rng(777)
    tiny_params = {
        "W_gate": rng.standard_normal((4, 4)),
        "W_up": rng.standard_normal((4, 4)),
        "W_down": rng.standard_normal((3, 4)),
    }
    x_tiny = rng.standard_normal((6, 4))
    H4 = SJ.build_sylvester_hadamard(4)
    h_exact = SJ.analytical_gate_row_sensitivity(tiny_params, x_tiny)
    had_out = SJ.tangent_only_row_sensitivity(SJ.swiglu_gate_jvp_forward, tiny_params, x_tiny, H4)
    check(float(np.max(np.abs(had_out["h_out"] - h_exact) / h_exact)) < 1e-12, "tiny H4 JVP exactness")
    check(had_out["backward_cache_bytes"] == 0 and had_out["estimator_mode"] == "orthogonal_hadamard_exact", "H4 metadata")

    # Boundary K==2 stochastic 2D & 3D probes (kills K >= 2 -> K > 2)
    p2_2d = np.array([[1.0, -1.0, 1.0, -1.0], [1.0, 1.0, -1.0, -1.0]], dtype=np.float64)
    out_2d = SJ.tangent_only_row_sensitivity(SJ.swiglu_gate_jvp_forward, tiny_params, x_tiny, p2_2d)
    check(out_2d["estimator_mode"] == "rademacher_u_statistic" and out_2d["backward_cache_bytes"] == 0, "2D K=2 U-stat")
    p2_3d = rng.choice(np.array([-1.0, 1.0]), size=(2, 6, 4))
    out_3d = SJ.tangent_only_row_sensitivity(SJ.swiglu_gate_jvp_forward, tiny_params, x_tiny, p2_3d)
    check(out_3d["estimator_mode"] == "rademacher_u_statistic" and out_3d["backward_cache_bytes"] == 0, "3D K=2 U-stat")

    expect_error(
        lambda: SJ.tangent_only_row_sensitivity(SJ.swiglu_gate_jvp_forward, tiny_params, x_tiny, [1.0, -1.0, 1.0, -1.0]),
        SJ.ScaleError,
        "INVALID_PROBE_SHAPE",
        "R5-14 1D probes",
    )
    expect_error(
        lambda: SJ.tangent_only_row_sensitivity(SJ.swiglu_gate_jvp_forward, tiny_params, x_tiny, np.array([[math.nan, 1.0, 1.0, 1.0]])),
        SJ.ScaleError,
        "NONFINITE_INPUT",
        "probes NaN",
    )
    expect_error(
        lambda: SJ.tangent_only_row_sensitivity(SJ.swiglu_gate_jvp_forward, tiny_params, x_tiny, np.empty((0, 4))),
        SJ.ScaleError,
        "INVALID_PROBE_SHAPE",
        "R5-14 empty probes",
    )
    expect_error(
        lambda: SJ.tangent_only_row_sensitivity(SJ.swiglu_gate_jvp_forward, tiny_params, x_tiny, np.ones((2, 5, 4))),
        SJ.ScaleError,
        "INVALID_PROBE_SHAPE",
        "R5-14 3D token mismatch",
    )
    expect_error(
        lambda: SJ.tangent_only_row_sensitivity(SJ.swiglu_gate_jvp_forward, tiny_params, x_tiny, np.array([[1.0, 0.5, -1.0, 1.0]])),
        SJ.ScaleError,
        "INVALID_RADEMACHER_PROBE",
        "R5-13 non-Rademacher",
    )
    expect_error(
        lambda: SJ.tangent_only_row_sensitivity(lambda _p, _x, _v: np.zeros((2, 3)), tiny_params, x_tiny, H4),
        SJ.ScaleError,
        "INVALID_PROBE_SHAPE",
        "bad forward_fn shape",
    )
    expect_error(
        lambda: SJ.tangent_only_row_sensitivity(SJ.swiglu_gate_jvp_forward, tiny_params, x_tiny, np.ones((1, 4))),
        SJ.ScaleError,
        "INVALID_PROBE_SHAPE",
        "K=1 stochastic rejected",
    )

    # Hadamard, U_64, quantizer guards & exact orthogonality
    expect_error(lambda: SJ.build_sylvester_hadamard(3), SJ.ScaleError, "INVALID_HADAMARD_SIZE", "hadamard non-pow2")
    expect_error(lambda: SJ.build_u64_block_rotation(32), SJ.ScaleError, "SHAPE_MISMATCH", "u64 < 64")
    U64 = SJ.build_u64_block_rotation(64)
    check(float(np.max(np.abs(U64 @ U64.T - np.eye(64)))) == 0.0, "U64 exact orthogonality")

    expect_error(lambda: SJ.quantize_two_level(np.ones((2, 16)), "FP2_g16"), SJ.ScaleError, "INVALID_QUANT_FORMAT", "bad quant fmt")
    expect_error(lambda: SJ.quantize_two_level(np.ones((2, 18)), "NVFP4_g16"), SJ.ScaleError, "SHAPE_MISMATCH", "bad group divisibility")
    check(float(np.max(np.abs(SJ.quantize_two_level(np.zeros((2, 16)), "NVFP4_g16")))) == 0.0, "zero matrix quant")

    # Full 5-seed locked benchmark & R5-01..R5-05 adversarial scaling/gauge controls
    bench = SJ.run_locked_benchmark()
    r5 = bench["r5_adversarial_demo"]
    check(r5["R5_01"]["code"] == "PERMUTED_H_OUT_DEGRADATION", "R5-01 failed")
    check(r5["R5_02"]["code"] == "INVERTED_L_EPILOGUE", "R5-02 failed")
    check(r5["R5_03"]["code"] == "WRONG_SIDE_SCALING", "R5-03 failed")
    check(r5["R5_04"]["code"] == "SILU_GAUGE_FOLD_OBSTRUCTION", "R5-04 failed")
    check(r5["R5_05"]["code"] == "SILU_SIGN_FLIP_BUG", "R5-05 failed")

    gs = bench["gate_summary"]
    check(gs["C3_NVFP4_g64_pass_count"] == 5 and gs["C3_INT4_g64_pass_count"] == 5, "C3 gates must be 5/5")
    check(gs["C4_hadamard_pass_count"] == 5, "C4 Hadamard must be 5/5")
    check(gs["C5_pass_count"] == 5, "C5 gauge_free_bilinear must be 5/5")
    check(bench["means"]["gate_phi2_reduction_vs_dstar_pct"] < -70.0, "Phi_2 reduction must exceed 70%")
    return bench


def main() -> int:
    oracle_report = test_exact_q_oracle_and_guards()
    bench_report = test_sinkhorn_jvp_scale_guards_and_math()
    summary = {
        "study": "EXP-SINKHORN-JVP-EXACT",
        "test_suite_status": "PASS",
        "r5_controls_verified": 18,
        "oracle_ast_audit": oracle_report["ast_audit"],
        "oracle_dipole_rank2": oracle_report["dipole_rank2"],
        "benchmark_gate_summary": bench_report["gate_summary"],
        "benchmark_means": bench_report["means"],
        "r5_adversarial_demo": bench_report["r5_adversarial_demo"],
    }
    sys.stdout.write(json.dumps(summary, sort_keys=True, allow_nan=False, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
