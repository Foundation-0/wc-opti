"""Comprehensive unit and mutation-killing test suite for verify_p400.py & bbp_early_stop.py.

Zero bare `assert` statements; uses explicit TestFailure checks so every mutant
in `verify_p400.py` is killed fast (< 1s per mutant under `aletheia mutate`).
"""

from __future__ import annotations

from fractions import Fraction
import importlib.util
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable


STUDY_DIR = Path(__file__).resolve().parent


def _load_local(name: str, filename: str) -> Any:
    if name in sys.modules:
        return sys.modules[name]
    path = STUDY_DIR / filename
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


bbp = _load_local("bbp_early_stop", "bbp_early_stop.py")
vp = _load_local("verify_p400", "verify_p400.py")


class TestFailure(RuntimeError):
    """Explicit test failure exception (replaces bare `assert`)."""


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise TestFailure(msg)


def check_raises(
    fn: Callable[[], Any],
    expected_exc: type[BaseException],
    expected_code: str | None = None,
    msg_substr: str | None = None,
) -> None:
    try:
        fn()
    except expected_exc as exc:
        if expected_code is not None:
            actual = getattr(exc, "code", None)
            check(
                actual == expected_code,
                f"expected code {expected_code!r}, got {actual!r}",
            )
        if msg_substr is not None:
            msg = getattr(exc, "message", str(exc))
            check(
                msg_substr in msg,
                f"expected substring {msg_substr!r} in error message {msg!r}",
            )
        return
    raise TestFailure(f"expected {expected_exc.__name__} ({expected_code}), but succeeded")


def test_strict_int_and_json() -> None:
    check(vp.require_strict_int(0, "x") == 0, "int 0 failed")
    check(vp.require_strict_int(-7, "x") == -7, "int -7 failed")
    for bad in (True, False, 1.5, "3", None):
        check_raises(
            lambda b=bad: vp.require_strict_int(b, "x"),
            vp.VerificationError,
            "STRICT_INT_BOOL_REJECTED",
        )

    parsed = vp.loads_strict_json('{"b": 2, "a": [1, 3], "z": 0.0, "f": 1.5, "n": -0.0}')
    check(parsed == {"a": [1, 3], "b": 2, "z": 0.0, "f": 1.5, "n": 0.0}, "valid json parse mismatch")
    check_raises(
        lambda: vp.loads_strict_json('{"k": 1, "k": 2}'),
        vp.VerificationError,
        "JSON_DUPLICATE_KEY",
    )
    for bad_const in (
        '{"x": NaN}',
        '{"x": Infinity}',
        '{"x": -Infinity}',
        '{"x": 1e999}',
        '{"x": -1e999}',
        '{"x": 1e-999}',
        '{"x": -1e-999}',
    ):
        check_raises(
            lambda s=bad_const: vp.loads_strict_json(s),
            vp.VerificationError,
            "JSON_NONFINITE_FLOAT",
        )

    raw = vp.canonical_json_bytes({"z": 1, "a": 2})
    check(raw.endswith(b"\n") and b'"a": 2' in raw, "canonical json invalid")
    check_raises(lambda: vp.canonical_json_bytes({"x": float("nan")}), ValueError)


def test_prereg_and_subprocess_guards() -> None:
    prereg = STUDY_DIR / "PREREGISTRATION.md"
    sha = vp.verify_prereg_sha256(prereg, vp.PREREG_LOCKED_SHA256)
    check(sha == vp.PREREG_LOCKED_SHA256, "prereg sha mismatch")
    check_raises(
        lambda: vp.verify_prereg_sha256(prereg, "f" * 64),
        vp.VerificationError,
        "PREREG_SHA_MISMATCH",
    )

    vp.check_subprocess_rc(0, "SUB_FAIL", "ok")
    check_raises(
        lambda: vp.check_subprocess_rc(1, "SUB_FAIL", "failed"),
        vp.VerificationError,
        "SUB_FAIL",
    )
    env = vp._sanitized_lean_env()
    check(env.get("GIT_CONFIG_NOSYSTEM") == "1", "sanitized env missing GIT_CONFIG_NOSYSTEM")
    check("GIT_DIR" not in env and "GIT_WORK_TREE" not in env, "sanitized env kept GIT_*")
    check_raises(
        lambda: vp._run_lean_subprocess(
            ["definitely_missing_binary_p400_xyz"], STUDY_DIR, "LEAN_BUILD_FAILED", timeout_s=5.0
        ),
        vp.VerificationError,
        "LEAN_BUILD_FAILED",
    )
    check_raises(
        lambda: vp._run_lean_subprocess(
            [sys.executable, "-I", "-B", "-c", "raise SystemExit(2)"],
            STUDY_DIR,
            "LEAN_BUILD_FAILED",
            timeout_s=5.0,
        ),
        vp.VerificationError,
        "LEAN_BUILD_FAILED",
    )
    check_raises(
        lambda: vp._load_bbp_module(STUDY_DIR / "not_a_python_module.txt"),
        RuntimeError,
    )


def test_part_a_exact_q_and_boundaries() -> None:
    F = Fraction
    # Exact boundary tests: grad_uv == +1, grad_uv == -1, and inactive edge f == 0 with grad == 0
    res_pos = vp.verify_beckmann_primal_dual(
        [0, 1, 2],
        [(0, 1), (2, 1), (0, 2)],
        {0: F(1), 2: F(0)},
        {1: F(1)},
        [F(1), F(0), F(0)],
        {0: F(1), 1: F(0), 2: F(1)},
    )
    check(res_pos["duality_gap_q"] == "0" and res_pos["active_edges"] == 1, "pos flow failed")

    # Negative-flux boundary: grad_uv == -1 with flux == -1/2
    res_neg = vp.verify_beckmann_primal_dual(
        [0, 1],
        [(0, 1)],
        {1: F(1, 2)},
        {0: F(1, 2)},
        [F(-1, 2)],
        {0: F(0), 1: F(1)},
    )
    check(res_neg["primal_cost_q"] == "1/2" and res_neg["duality_gap_q"] == "0", "neg flow failed")

    # Refusal sites for Part A
    check_raises(
        lambda: vp.verify_beckmann_primal_dual(
            [0, 1], [(0, 1)], {0: F(2)}, {1: F(1)}, [F(1)], {0: F(1), 1: F(0)}
        ),
        vp.VerificationError,
        "BECKMANN_MASS_IMBALANCE",
    )
    check_raises(
        lambda: vp.verify_beckmann_primal_dual(
            [0, 1], [(0, 1)], {0: F(1)}, {1: F(1)}, [F(1, 3)], {0: F(1), 1: F(0)}
        ),
        vp.VerificationError,
        "BECKMANN_DIV_MISMATCH",
    )
    # Upper Lipschitz boundary > +1 AND lower Lipschitz boundary < -1
    check_raises(
        lambda: vp.verify_beckmann_primal_dual(
            [0, 1], [(0, 1)], {0: F(1)}, {1: F(1)}, [F(1)], {0: F(2), 1: F(0)}
        ),
        vp.VerificationError,
        "BECKMANN_LIPSCHITZ_VIOLATION",
    )
    check_raises(
        lambda: vp.verify_beckmann_primal_dual(
            [0, 1], [(0, 1)], {1: F(1)}, {0: F(1)}, [F(-1)], {0: F(0), 1: F(2)}
        ),
        vp.VerificationError,
        "BECKMANN_LIPSCHITZ_VIOLATION",
    )
    check_raises(
        lambda: vp.verify_beckmann_primal_dual(
            [0, 1, 2],
            [(0, 1), (1, 2), (0, 2)],
            {0: F(1)},
            {2: F(1)},
            [F(1), F(1), F(0)],
            {0: F(1), 1: F(0), 2: F(0)},
        ),
        vp.VerificationError,
        "BECKMANN_DUALITY_GAP_NONZERO",
    )
    check_raises(
        lambda: vp.verify_complementary_slackness([(0, 1)], [F(1)], {0: F(1, 2), 1: F(0)}),
        vp.VerificationError,
        "BECKMANN_SLACKNESS_VIOLATION",
    )
    check_raises(
        lambda: vp.verify_complementary_slackness([(0, 1)], [F(-1)], {0: F(0), 1: F(1, 2)}),
        vp.VerificationError,
        "BECKMANN_SLACKNESS_VIOLATION",
    )

    # Graph validation, length, missing-potential & conductance refusal sites (P2-8)
    check_raises(
        lambda: vp.compute_divergence([], [], []),
        vp.VerificationError,
        "BECKMANN_INVALID_GRAPH",
    )
    check_raises(
        lambda: vp.compute_divergence([0, 0, 1], [(0, 1)], [F(1)]),
        vp.VerificationError,
        "BECKMANN_INVALID_GRAPH",
        msg_substr="duplicate vertex",
    )
    check_raises(
        lambda: vp.compute_divergence([0, 1], [(0, 2)], [F(1)]),
        vp.VerificationError,
        "BECKMANN_INVALID_GRAPH",
    )
    check_raises(
        lambda: vp.compute_divergence([0, 1], [(0, 0)], [F(1)]),
        vp.VerificationError,
        "BECKMANN_INVALID_GRAPH",
    )
    check_raises(
        lambda: vp.compute_divergence([0, 1], [(0, 1)], [F(1), F(2)]),
        vp.VerificationError,
        "BECKMANN_LENGTH_MISMATCH",
    )
    check_raises(
        lambda: vp.verify_complementary_slackness([(0, 1)], [F(1), F(0)], {0: F(1), 1: F(0)}),
        vp.VerificationError,
        "BECKMANN_LENGTH_MISMATCH",
    )
    check_raises(
        lambda: vp.verify_complementary_slackness([(0, 1)], [F(1)], {0: F(1)}),
        vp.VerificationError,
        "BECKMANN_MISSING_POTENTIAL",
    )
    check_raises(
        lambda: vp.verify_beckmann_primal_dual(
            [0, 1], [(0, 1)], {0: F(1)}, {1: F(1)}, [F(1), F(0)], {0: F(1), 1: F(0)}
        ),
        vp.VerificationError,
        "BECKMANN_LENGTH_MISMATCH",
    )
    check_raises(
        lambda: vp.verify_beckmann_primal_dual(
            [0, 1], [(0, 1)], {9: F(1)}, {1: F(1)}, [F(1)], {0: F(1), 1: F(0)}
        ),
        vp.VerificationError,
        "BECKMANN_INVALID_GRAPH",
    )
    check_raises(
        lambda: vp.verify_beckmann_primal_dual(
            [0, 1], [(0, 1)], {0: F(1)}, {9: F(1)}, [F(1)], {0: F(1), 1: F(0)}
        ),
        vp.VerificationError,
        "BECKMANN_INVALID_GRAPH",
    )
    check_raises(
        lambda: vp.verify_beckmann_primal_dual(
            [0, 1], [(0, 1)], {0: F(1)}, {1: F(1)}, [F(1)], {0: F(1)}
        ),
        vp.VerificationError,
        "BECKMANN_MISSING_POTENTIAL",
    )

    # Hodge identities & cycle subtraction refusal sites (P1-1, P2-8)
    check_raises(
        lambda: vp.verify_hodge_identities([(0, 1)], {0: F(1), 1: F(0)}, [F(1), F(0)], [F(1)]),
        vp.VerificationError,
        "BECKMANN_LENGTH_MISMATCH",
    )
    check_raises(
        lambda: vp.verify_hodge_identities([(0, 1)], {0: F(1), 1: F(0)}, [F(1)], [F(1), F(1)]),
        vp.VerificationError,
        "BECKMANN_LENGTH_MISMATCH",
    )
    check_raises(
        lambda: vp.verify_hodge_identities([(0, 1)], {0: F(1), 1: F(0)}, [F(0)], [F(0)]),
        vp.VerificationError,
        "HODGE_NONPOSITIVE_CONDUCTANCE",
    )
    check_raises(
        lambda: vp.verify_hodge_identities([(0, 1)], {0: F(1), 1: F(0)}, [F(0)], [F(-1)]),
        vp.VerificationError,
        "HODGE_NONPOSITIVE_CONDUCTANCE",
    )
    check_raises(
        lambda: vp.verify_hodge_identities([(0, 1)], {0: F(1), 1: F(0)}, [F(1)], [F(1)]),
        vp.VerificationError,
        "HODGE_NONORTHOGONAL",
    )
    vp.verify_dirichlet_pythagoras(F(5), F(2), F(3))
    check_raises(
        lambda: vp.verify_dirichlet_pythagoras(F(5), F(2), F(2)),
        vp.VerificationError,
        "HODGE_PYTHAGORAS_MISMATCH",
    )
    check_raises(
        lambda: vp.verify_hodge_cycle_subtraction(
            [0, 1], [(0, 1)], [F(1), F(0)], {0: F(1), 1: F(0)}, [F(0)], [F(1)]
        ),
        vp.VerificationError,
        "BECKMANN_LENGTH_MISMATCH",
    )
    check_raises(
        lambda: vp.verify_hodge_cycle_subtraction(
            [0, 1], [(0, 1)], [F(1)], {0: F(1), 1: F(0)}, [F(0), F(0)], [F(1)]
        ),
        vp.VerificationError,
        "BECKMANN_LENGTH_MISMATCH",
    )
    check_raises(
        lambda: vp.verify_hodge_cycle_subtraction(
            [0, 1], [(0, 1)], [F(1)], {0: F(1), 1: F(0)}, [F(0)], [F(1), F(1)]
        ),
        vp.VerificationError,
        "BECKMANN_LENGTH_MISMATCH",
    )
    check_raises(
        lambda: vp.verify_hodge_cycle_subtraction(
            [0, 1], [(0, 1)], [F(1)], {0: F(1)}, [F(0)], [F(1)]
        ),
        vp.VerificationError,
        "BECKMANN_MISSING_POTENTIAL",
    )
    check_raises(
        lambda: vp.verify_hodge_cycle_subtraction(
            [0, 1], [(0, 1)], [F(1)], {0: F(1), 1: F(0)}, [F(1)], [F(1)]
        ),
        vp.VerificationError,
        "HODGE_NOT_A_CYCLE",
    )
    # Boundary opt_cost == curl_cost (zero cycle) AND non-positive conductance
    check_raises(
        lambda: vp.verify_hodge_cycle_subtraction(
            [0, 1, 2],
            [(0, 1), (1, 2), (2, 0)],
            [F(1), F(0), F(0)],
            {0: F(1), 1: F(0), 2: F(0)},
            [F(0), F(0), F(0)],
            [F(1), F(1), F(1)],
        ),
        vp.VerificationError,
        "BECKMANN_CYCLE_NO_IMPROVEMENT",
    )
    check_raises(
        lambda: vp.verify_hodge_cycle_subtraction(
            [0, 1, 2],
            [(0, 1), (1, 2), (2, 0)],
            [F(1), F(0), F(0)],
            {0: F(1), 1: F(0), 2: F(0)},
            [F(1), F(1), F(1)],
            [F(1), F(0), F(1)],
        ),
        vp.VerificationError,
        "HODGE_NONPOSITIVE_CONDUCTANCE",
    )

    part_a = vp.run_part_a_instances()
    check(part_a["instance_count"] == 5, "expected 5 Part A instances")
    check(part_a["cyclic_instance_count"] == 4, "expected 4 cyclic instances")
    check(part_a["all_zero_duality_gap"] is True, "nonzero duality gap")
    check(part_a["all_hodge_orthogonal"] is True, "nonzero Hodge pairing")
    check(part_a["all_dirichlet_pythagoras_exact"] is True, "Dirichlet Pythagoras failed")
    check(part_a["all_cycle_cost_drop_positive"] is True, "cycle cost drop failed")
    check(part_a["kg_a_exact_q_pass"] is True, "KG-A exact Q failed")
    for name, inst in part_a["instances"].items():
        if inst["hodge_cycle_subtraction"] is not None:
            hc = inst["hodge_cycle_subtraction"]
            check(hc["hodge_pairing_q"] == "0", f"{name} nonzero Hodge pairing")
            check(hc["dirichlet_pythagoras_exact"] is True, f"{name} Pythagoras failed")

    # Mutate every KG-A gate clause in evaluate_kg_a (P1-1)
    def _clone_part_a() -> dict[str, Any]:
        return {
            **part_a,
            "instances": {
                k: {
                    **v,
                    "hodge_cycle_subtraction": (
                        dict(v["hodge_cycle_subtraction"])
                        if v["hodge_cycle_subtraction"] is not None
                        else None
                    ),
                }
                for k, v in part_a["instances"].items()
            },
        }

    bad_kga_count = _clone_part_a()
    bad_kga_count["instance_count"] = 4
    check_raises(lambda: vp.evaluate_kg_a(bad_kga_count), vp.VerificationError, "KG_A_INSTANCE_COUNT_FAILED")
    bad_kga_cyc = _clone_part_a()
    bad_kga_cyc["cyclic_instance_count"] = 3
    check_raises(lambda: vp.evaluate_kg_a(bad_kga_cyc), vp.VerificationError, "KG_A_INSTANCE_COUNT_FAILED")
    bad_kga_gap = _clone_part_a()
    bad_kga_gap["all_zero_duality_gap"] = False
    check_raises(lambda: vp.evaluate_kg_a(bad_kga_gap), vp.VerificationError, "KG_A_DUALITY_GAP_FAILED")
    bad_kga_gap2 = _clone_part_a()
    bad_kga_gap2["instances"]["path_6"]["duality_gap_q"] = "1"
    check_raises(lambda: vp.evaluate_kg_a(bad_kga_gap2), vp.VerificationError, "KG_A_DUALITY_GAP_FAILED")
    bad_kga_sl = _clone_part_a()
    bad_kga_sl["all_b_dot_grad_tau_eq_neg1"] = False
    check_raises(lambda: vp.evaluate_kg_a(bad_kga_sl), vp.VerificationError, "KG_A_SLACKNESS_FAILED")
    bad_kga_sl2 = _clone_part_a()
    bad_kga_sl2["instances"]["path_6"]["b_dot_grad_tau_eq_neg1"] = False
    check_raises(lambda: vp.evaluate_kg_a(bad_kga_sl2), vp.VerificationError, "KG_A_SLACKNESS_FAILED")
    bad_kga_ho = _clone_part_a()
    bad_kga_ho["all_hodge_orthogonal"] = False
    check_raises(lambda: vp.evaluate_kg_a(bad_kga_ho), vp.VerificationError, "KG_A_HODGE_ORTHOGONALITY_FAILED")
    bad_kga_ho2 = _clone_part_a()
    bad_kga_ho2["instances"]["cycle_6"]["hodge_cycle_subtraction"]["hodge_pairing_q"] = "1"
    check_raises(lambda: vp.evaluate_kg_a(bad_kga_ho2), vp.VerificationError, "KG_A_HODGE_ORTHOGONALITY_FAILED")
    bad_kga_py = _clone_part_a()
    bad_kga_py["all_dirichlet_pythagoras_exact"] = False
    check_raises(lambda: vp.evaluate_kg_a(bad_kga_py), vp.VerificationError, "KG_A_DIRICHLET_PYTHAGORAS_FAILED")
    bad_kga_py2 = _clone_part_a()
    bad_kga_py2["instances"]["cycle_6"]["hodge_cycle_subtraction"]["dirichlet_pythagoras_exact"] = False
    check_raises(lambda: vp.evaluate_kg_a(bad_kga_py2), vp.VerificationError, "KG_A_DIRICHLET_PYTHAGORAS_FAILED")
    bad_kga_dr = _clone_part_a()
    bad_kga_dr["all_cycle_cost_drop_positive"] = False
    check_raises(lambda: vp.evaluate_kg_a(bad_kga_dr), vp.VerificationError, "KG_A_CYCLE_DROP_FAILED")
    bad_kga_dr2 = _clone_part_a()
    bad_kga_dr2["instances"]["cycle_6"]["hodge_cycle_subtraction"]["cost_drop_q"] = "0"
    check_raises(lambda: vp.evaluate_kg_a(bad_kga_dr2), vp.VerificationError, "KG_A_CYCLE_DROP_FAILED")


def test_part_b_exact_q_and_kg_b_guards() -> None:
    # Exact-Q BBP trajectory boundaries
    check_raises(
        lambda: vp.verify_exact_q_bbp_trajectory(9),
        vp.VerificationError,
        "BBP_INVALID_SHAPE",
    )
    # steps=10 passes n_steps >= 10, then hits BBP_TRAJECTORY_NO_REABSORPTION!
    check_raises(
        lambda: vp.verify_exact_q_bbp_trajectory(10),
        vp.VerificationError,
        "BBP_TRAJECTORY_NO_REABSORPTION",
    )
    # Faulty exact-Q oracles kill gap/overlap guard mutants in verify_exact_q_bbp_trajectory (P1-3)
    check_raises(
        lambda: vp.verify_exact_q_bbp_trajectory(
            150,
            oracle=lambda th, s: {**bbp.bbp_exact_q(th, s), "gap_branch": Fraction(0)},
        ),
        vp.VerificationError,
        "BBP_GAP_IDENTITY_MISMATCH",
    )
    check_raises(
        lambda: vp.verify_exact_q_bbp_trajectory(
            150,
            oracle=lambda th, s: {**bbp.bbp_exact_q(th, s), "left_overlap": Fraction(2)},
        ),
        vp.VerificationError,
        "BBP_OVERLAP_OUT_OF_BOUNDS",
    )
    traj = vp.verify_exact_q_bbp_trajectory(150)
    check(traj["all_gap_identity_exact"] is True, "gap identity mismatch")
    check(traj["all_supercritical_overlaps_in_0_1"] is True, "overlap out of (0,1)")
    check(traj["peak_step"] < traj["reabsorption_step"] < 150, "bad peak/reabsorb order")
    check(vp.evaluate_kg_b_exact_q(traj) is True, "evaluate_kg_b_exact_q failed")

    # Mutate every KG-B exact-Q trajectory clause (P1-3)
    for bad_traj, code in (
        ({**traj, "all_gap_identity_exact": False}, "KG_B_EXACT_Q_GAP_FAILED"),
        ({**traj, "all_supercritical_overlaps_in_0_1": False}, "KG_B_EXACT_Q_OVERLAP_FAILED"),
        ({**traj, "peak_step": 0}, "KG_B_EXACT_Q_TRAJECTORY_FAILED"),
        ({**traj, "peak_step": traj["reabsorption_step"]}, "KG_B_EXACT_Q_TRAJECTORY_FAILED"),
        ({**traj, "reabsorption_step": traj["steps"]}, "KG_B_EXACT_Q_TRAJECTORY_FAILED"),
        ({**traj, "supercritical_steps": 0, "subcritical_steps": 150}, "KG_B_EXACT_Q_TRAJECTORY_FAILED"),
        ({**traj, "supercritical_steps": 150, "subcritical_steps": 0}, "KG_B_EXACT_Q_TRAJECTORY_FAILED"),
        ({**traj, "supercritical_steps": 80, "subcritical_steps": 69}, "KG_B_EXACT_Q_TRAJECTORY_FAILED"),
    ):
        check_raises(
            lambda t=bad_traj: vp.evaluate_kg_b_exact_q(t),
            vp.VerificationError,
            code,
        )

    # compute_kill_gates & --live-lean gating (P1-1, P1-3, P2-12)
    base_pa = {
        "all_zero_duality_gap": True,
        "all_b_dot_grad_tau_eq_neg1": True,
        "all_hodge_orthogonal": True,
        "all_dirichlet_pythagoras_exact": True,
        "all_cycle_cost_drop_positive": True,
        "kg_a_exact_q_pass": True,
    }
    base_bench = {"gate_eval": {"kg_b_benchmark_pass": True}}
    base_r5 = {"all_passed": True, "controls_passed": 18}
    live_ok = {
        "mode": "live_lean_4_36_0",
        "lake_build_rc": 0,
        "leanchecker_spec_rc": 0,
        "leanchecker_verify_axioms_rc": 0,
        "forbidden_axioms_found": 0,
        "theorems_audited": vp.EXPECTED_LEAN_THEOREM_COUNT,
    }
    static_lean = {"mode": "static_reference_only"}

    kg_s, ov_s = vp.compute_kill_gates(base_pa, traj, base_bench, base_r5, static_lean, live_lean=False)
    check(ov_s is True and kg_s["KG_LEAN_LIVE"] is False and kg_s["KG_B_EXACT_Q"] is True, "static kill gates failed")
    kg_l, ov_l = vp.compute_kill_gates(base_pa, traj, base_bench, base_r5, live_ok, live_lean=True)
    check(ov_l is True and kg_l["KG_LEAN_LIVE"] is True, "live kill gates failed")
    # live_lean=True MUST fail overall_pass when KG_LEAN_LIVE is False!
    _, ov_l_bad = vp.compute_kill_gates(base_pa, traj, base_bench, base_r5, static_lean, live_lean=True)
    check(ov_l_bad is False, "live_lean=True failed to gate on KG_LEAN_LIVE")
    for field, bad_val in (
        ("lake_build_rc", 1),
        ("leanchecker_spec_rc", 1),
        ("leanchecker_verify_axioms_rc", 1),
        ("forbidden_axioms_found", 1),
        ("theorems_audited", vp.EXPECTED_LEAN_THEOREM_COUNT - 1),
    ):
        kg_f, ov_f = vp.compute_kill_gates(
            base_pa, traj, base_bench, base_r5, {**live_ok, field: bad_val}, live_lean=True
        )
        check(kg_f["KG_LEAN_LIVE"] is False and ov_f is False, f"live gate missed {field}")
    for field in (
        "all_zero_duality_gap",
        "all_b_dot_grad_tau_eq_neg1",
        "all_hodge_orthogonal",
        "all_dirichlet_pythagoras_exact",
        "all_cycle_cost_drop_positive",
        "kg_a_exact_q_pass",
    ):
        kg_a_f, ov_a_f = vp.compute_kill_gates(
            {**base_pa, field: False}, traj, base_bench, base_r5, static_lean, live_lean=False
        )
        check(kg_a_f["KG_A_EXACT_Q"] is False and ov_a_f is False, f"KG_A missed {field}")
    for field in ("all_gap_identity_exact", "all_supercritical_overlaps_in_0_1"):
        kg_b_f, ov_b_f = vp.compute_kill_gates(
            base_pa, {**traj, field: False}, base_bench, base_r5, static_lean, live_lean=False
        )
        check(kg_b_f["KG_B_BENCHMARK"] is False and ov_b_f is False, f"KG_B missed {field}")
    kg_r5_f, ov_r5_f = vp.compute_kill_gates(
        base_pa, traj, base_bench, {"all_passed": True, "controls_passed": 17}, static_lean, live_lean=False
    )
    check(kg_r5_f["KG_R5_CONTROLS"] is False and ov_r5_f is False, "KG_R5 missed < 18")

    # Unit-level KG-B gate threshold & boundary checks (kills every mutation in evaluate_kg_b_arms!)
    base_overfit = {
        "arm": "synthetic_overfit",
        "train_loss_strictly_decreasing": True,
        "train_loss_step149": 0.08,  # exact boundary <= 0.08
        "armed": True,
        "stopped": True,
        "stop_step": 119,  # exact boundary < 120
        "peak_step": 55,
        "best_val_step": 30,  # exact boundary abs(55 - 30) == 25 <= 25
        "peak_to_step149_ratio": 0.499,  # just below < 0.50
    }
    base_null = {"arm": "synthetic_null", "armed": False, "stopped": False}
    ev = vp.evaluate_kg_b_arms([base_overfit], [base_null])
    check(ev["kg_b_benchmark_pass"] is True, "boundary KG-B should pass")

    # Mutate each KG-B failure clause & boundary
    bad_cases: list[tuple[dict[str, Any], dict[str, Any], str]] = [
        ({**base_overfit, "train_loss_strictly_decreasing": False}, base_null, "KG_B_TRAIN_LOSS_NOT_OVERFITTING"),
        ({**base_overfit, "train_loss_step149": 0.081}, base_null, "KG_B_TRAIN_LOSS_NOT_OVERFITTING"),
        ({**base_overfit, "armed": False}, base_null, "KG_B_OVERFIT_NOT_STOPPED"),
        ({**base_overfit, "stopped": False}, base_null, "KG_B_OVERFIT_NOT_STOPPED"),
        ({**base_overfit, "stop_step": None}, base_null, "KG_B_OVERFIT_NOT_STOPPED"),
        ({**base_overfit, "stop_step": 120}, base_null, "KG_B_OVERFIT_NOT_STOPPED"),
        ({**base_overfit, "peak_step": None}, base_null, "KG_B_PEAK_QUALITY_FAILED"),
        ({**base_overfit, "peak_to_step149_ratio": None}, base_null, "KG_B_PEAK_QUALITY_FAILED"),
        ({**base_overfit, "peak_to_step149_ratio": 0.50}, base_null, "KG_B_PEAK_QUALITY_FAILED"),
        ({**base_overfit, "peak_step": 56}, base_null, "KG_B_PEAK_QUALITY_FAILED"),
        (base_overfit, {**base_null, "armed": True}, "KG_B_NULL_FALSE_TRIGGER"),
        (base_overfit, {**base_null, "stopped": True}, "KG_B_NULL_FALSE_TRIGGER"),
    ]
    for ov, nu, code in bad_cases:
        check_raises(
            lambda o=ov, n=nu: vp.evaluate_kg_b_arms([o], [n]),
            vp.VerificationError,
            code,
        )


def test_lean_axiom_auditor_and_r5() -> None:
    # Lean lexer: nested comments, line comments, raw/std strings, char literals & primed names
    lean_sample = (
        "/- outer /- theorem fake_nested -/ theorem fake_block -/\n"
        "-- theorem fake_line\n"
        'def s := "theorem fake_str \\"esc\\""\n'
        'def rs := r#"theorem fake_raw"#\n'
        "def c1 := 'a'\n"
        "def c2 := '\\''\n"
        "/-! ### Section 1: -/\n"
        "theorem alpha' : True := trivial\n"
        "/-! ### Section 2: -/\n"
        "theorem beta : True := trivial\n"
        "/-! ### Section 3: -/\n"
        "theorem gamma : True := trivial\n"
    )
    cleaned = vp._strip_lean_comments_and_strings(lean_sample)
    check(len(cleaned) == len(lean_sample), "Lean lexer did not preserve length")
    check("fake_" not in cleaned and "alpha'" in cleaned, "Lean lexer strip failed")
    check_raises(
        lambda: vp._strip_lean_comments_and_strings("/- unclosed /- nested -/"),
        vp.VerificationError,
        "LEAN_UNCLOSED_COMMENT",
    )
    with tempfile.TemporaryDirectory(prefix="p400_test_lean_") as tmp:
        p_ok = Path(tmp) / "Mini.lean"
        p_ok.write_text(lean_sample, encoding="utf-8")
        sec_mini = vp.extract_lean_theorem_sections(p_ok)
        check(
            sec_mini["theorems"] == ["Spec.alpha'", "Spec.beta", "Spec.gamma"]
            and sec_mini["core"] == 1
            and sec_mini["part_a"] == 1
            and sec_mini["part_b"] == 1,
            f"mini Lean section extract wrong: {sec_mini}",
        )
        p_dup = Path(tmp) / "Dup.lean"
        p_dup.write_text(lean_sample + "theorem beta : True := trivial\n", encoding="utf-8")
        check_raises(
            lambda: vp.extract_lean_theorem_sections(p_dup),
            vp.VerificationError,
            "LEAN_DUPLICATE_THEOREM",
        )
        p_nosec = Path(tmp) / "NoSec.lean"
        p_nosec.write_text("theorem x : True := trivial\n", encoding="utf-8")
        check_raises(
            lambda: vp.extract_lean_theorem_sections(p_nosec),
            vp.VerificationError,
            "LEAN_SECTION_MARKERS_MISSING",
        )
        # Section 1 starting at exact char index 0 (kills 0 <= s1 -> 0 < s1)
        p_zero = Path(tmp) / "ZeroIdx.lean"
        p_zero.write_text(
            "### Section 1:\ntheorem a : True := trivial\n"
            "### Section 2:\ntheorem b : True := trivial\n"
            "### Section 3:\ntheorem c : True := trivial\n",
            encoding="utf-8",
        )
        sec_zero = vp.extract_lean_theorem_sections(p_zero)
        check(sec_zero["total"] == 3, "zero-index section extract failed")
        # Out-of-order sections must fail closed
        p_rev = Path(tmp) / "RevSec.lean"
        p_rev.write_text(
            "### Section 2:\n### Section 1:\n### Section 3:\n",
            encoding="utf-8",
        )
        check_raises(
            lambda: vp.extract_lean_theorem_sections(p_rev),
            vp.VerificationError,
            "LEAN_SECTION_MARKERS_MISSING",
        )

    real_sec = vp.verify_spec_theorem_count(STUDY_DIR / "Spec.lean", vp.EXPECTED_LEAN_THEOREM_COUNT)
    check_raises(
        lambda: vp.verify_spec_theorem_count(STUDY_DIR / "Spec.lean", vp.EXPECTED_LEAN_THEOREM_COUNT - 1),
        vp.VerificationError,
        "LEAN_THEOREM_COUNT_MISMATCH",
    )
    check(
        real_sec["total"] == vp.EXPECTED_LEAN_THEOREM_COUNT
        and real_sec["core"] == 31
        and real_sec["part_a"] == 30
        and real_sec["part_b"] == 21
        and "Spec.mul_le_mul_of_nonneg_right'" in real_sec["theorems"],
        f"real Spec.lean sections unexpected: {real_sec['core']}/{real_sec['part_a']}/{real_sec['part_b']}",
    )

    good_log = (
        "'Spec.a' does not depend on any axioms\n"
        "info: VerifyAxioms.lean:2:0: 'Spec.b'' depends on axioms: [propext, Quot.sound]\n"
    )
    res = vp.audit_lean_axiom_output(
        good_log, expected_count=2, expected_theorems=["Spec.a", "Spec.b'"]
    )
    check(res["theorems_audited"] == 2 and res["zero_axiom_theorems"] == 1, "good axiom log failed")

    # Dropping trailing prime must fail 1:1 theorem-set check (P2-3)
    check_raises(
        lambda: vp.audit_lean_axiom_output(
            good_log, expected_count=2, expected_theorems=["Spec.a", "Spec.b"]
        ),
        vp.VerificationError,
        "LEAN_THEOREM_SET_MISMATCH",
    )
    check_raises(
        lambda: vp.audit_lean_axiom_output(
            "'Spec.a' does not depend on any axioms\n'Spec.a' does not depend on any axioms\n",
            expected_count=2,
        ),
        vp.VerificationError,
        "LEAN_DUPLICATE_AXIOM_LINE",
    )
    check_raises(
        lambda: vp.audit_lean_axiom_output(
            "'Spec.b' depends on axioms: [propext]\n'Spec.b' depends on axioms: [propext]\n",
            expected_count=2,
        ),
        vp.VerificationError,
        "LEAN_DUPLICATE_AXIOM_LINE",
    )

    for bad_ax in ("Classical.choice", "sorryAx", "Lean.ofReduceBool", "Lean.trustCompiler"):
        bad_log = f"'Spec.bad' depends on axioms: [propext, {bad_ax}]\n"
        check_raises(
            lambda log=bad_log: vp.audit_lean_axiom_output(log, expected_count=1),
            vp.VerificationError,
            "LEAN_FORBIDDEN_AXIOM",
        )
    check_raises(
        lambda: vp.audit_lean_axiom_output(good_log, expected_count=3),
        vp.VerificationError,
        "LEAN_THEOREM_COUNT_MISMATCH",
    )

    # _expect_refusal self-tests (kills wrong-code, unexpected-Exception & no-exception mutants)
    check_raises(
        lambda: vp._expect_refusal("T1", "EXPECTED", lambda: vp.require_strict_int(True, "x")),
        vp.VerificationError,
        "R5_WRONG_REFUSAL_CODE",
    )
    check_raises(
        lambda: vp._expect_refusal("T2", "EXPECTED", lambda: vp.require_strict_int(1, "x")),
        vp.VerificationError,
        "R5_CONTROL_NOT_REJECTED",
    )
    check_raises(
        lambda: vp._expect_refusal("T3", "EXPECTED", lambda: {}["missing_key"]),
        vp.VerificationError,
        "R5_WRONG_REFUSAL_CODE",
    )

    r5 = vp.run_r5_negative_controls(STUDY_DIR / "PREREGISTRATION.md")
    check(r5["all_passed"] is True and r5["controls_passed"] == 24, "24 R5 controls failed")

    # verify_report_parity unit test in isolated temp file (P2-7)
    part_a = vp.run_part_a_instances()
    traj = vp.verify_exact_q_bbp_trajectory(150)
    mock_payload = {
        "preregistration_sha256": vp.PREREG_LOCKED_SHA256,
        "part_a_beckmann_hodge_farkas": part_a,
        "part_b_exact_q_bbp_trajectory": traj,
        "part_b_lora_benchmark": {
            "overfit_arms": [
                {
                    "arm": "lora_overfit_gaussian",
                    "seed": 40001,
                    "armed": True,
                    "stopped": True,
                    "stop_step": 40,
                    "peak_step": 35,
                    "best_val_step": 30,
                    "peak_val_err": 0.258010,
                    "step149_val_err": 11.755098,
                    "peak_to_step149_ratio": 0.021949,
                    "max_supercritical_count": 3,
                }
            ],
            "null_arms": [
                {
                    "arm": "null_pure_mp_seed1",
                    "seed": 40101,
                    "armed": False,
                    "stopped": False,
                    "stop_step": None,
                    "peak_step": None,
                    "best_val_step": 127,
                    "peak_val_err": None,
                    "step149_val_err": 1.0,
                    "peak_to_step149_ratio": None,
                    "max_supercritical_count": 0,
                }
            ],
        },
        "r5_negative_controls": r5,
    }
    mini_report_lines = [
        f"sha256: `{vp.PREREG_LOCKED_SHA256}`",
        "`30` Part A Lean theorems + `31` core sum/order lemmas",
        "`21` Part B",
        "`82/82` **`82 / 82`** `24/24`",
        "`T = 150` `s = 1/2` `gamma = 1/4` `lambda_+ = 9/4`",
        "`150 / 150` steps `81 / 81` supercritical steps",
        "**step `9`** (`theta = 300/77`, `lambda_bbp = 481429/92400`)",
        "**step `82`** (`81` supercritical steps, `69` subcritical steps)",
    ]
    for name, inst in part_a["instances"].items():
        hc = inst["hodge_cycle_subtraction"]
        if hc is None:
            mini_report_lines.append(
                f"| `{name}` | `{inst['vertices']}` | `{inst['edges']}` | `{inst['active_edges']}` "
                f"| `{inst['total_mass_q']}` | `{inst['primal_cost_q']}` | `{inst['dual_value_q']}` "
                f"| **`{inst['duality_gap_q']}`** | N/A | N/A | N/A |"
            )
        else:
            mini_report_lines.append(
                f"| `{name}` | `{inst['vertices']}` | `{inst['edges']}` | `{inst['active_edges']}` "
                f"| `{inst['total_mass_q']}` | `{inst['primal_cost_q']}` | `{inst['dual_value_q']}` "
                f"| **`{inst['duality_gap_q']}`** | **`{hc['hodge_pairing_q']}`** "
                f"| `{hc['curl_cost_q']} -> {hc['opt_cost_q']}` (`-{hc['cost_drop_q']}`) "
                f"| `{hc['dirichlet_grad_q']} + {hc['dirichlet_rot_q']} = {hc['dirichlet_total_q']}` |"
            )
    mini_report_lines.extend([
        "| `lora_overfit_gaussian` | `40001` | **True / True** | **`40`** | **`35`** (`30`) "
        "| `0.258010` vs `11.755098` | **`0.021949`** | `3` |",
        "| `null_pure_mp_seed1` | `40101` | **False / False** | `None` | `None` (`127`) | N/A | N/A | `0` |",
    ])
    mini_report = "\n".join(mini_report_lines) + "\n"
    with tempfile.TemporaryDirectory(prefix="p400_test_rep_") as tmp:
        rep_p = Path(tmp) / "REPORT.md"
        rep_p.write_text(mini_report, encoding="utf-8")
        pr = vp.verify_report_parity(rep_p, mock_payload, STUDY_DIR / "Spec.lean")
        check(pr["parity_passed"] is True and pr["lean_theorems_checked"] == 82, "report parity ok failed")
        # Drift in theorem count must fail closed
        rep_p.write_text(mini_report.replace("`31` core", "`30` core"), encoding="utf-8")
        check_raises(
            lambda: vp.verify_report_parity(rep_p, mock_payload, STUDY_DIR / "Spec.lean"),
            vp.VerificationError,
            "REPORT_PARITY_MISMATCH",
        )
        # Drift in Part A table row must fail closed
        rep_p.write_text(mini_report.replace("`15/4`", "`16/4`"), encoding="utf-8")
        check_raises(
            lambda: vp.verify_report_parity(rep_p, mock_payload, STUDY_DIR / "Spec.lean"),
            vp.VerificationError,
            "REPORT_PARITY_MISMATCH",
        )
        # Drift in Part B arm row must fail closed
        rep_p.write_text(mini_report.replace("`40001`", "`49999`"), encoding="utf-8")
        check_raises(
            lambda: vp.verify_report_parity(rep_p, mock_payload, STUDY_DIR / "Spec.lean"),
            vp.VerificationError,
            "REPORT_PARITY_MISMATCH",
        )
        # Duplicate Part A row and duplicate Part B row must fail closed (kills len(row_matches) == 1)
        pa_row = [ln for ln in mini_report_lines if ln.startswith("| `path_6` |")][0]
        rep_p.write_text(mini_report + pa_row + "\n", encoding="utf-8")
        check_raises(
            lambda: vp.verify_report_parity(rep_p, mock_payload, STUDY_DIR / "Spec.lean"),
            vp.VerificationError,
            "REPORT_PARITY_MISMATCH",
        )
        pb_row = [ln for ln in mini_report_lines if ln.startswith("| `lora_overfit_gaussian`")][0]
        rep_p.write_text(mini_report + pb_row + "\n", encoding="utf-8")
        check_raises(
            lambda: vp.verify_report_parity(rep_p, mock_payload, STUDY_DIR / "Spec.lean"),
            vp.VerificationError,
            "REPORT_PARITY_MISMATCH",
        )


def test_bbp_module_api() -> None:
    # Strict int & finite number guards (incl. OverflowError on 10**400 — P2-9, P2-11)
    check(bbp.require_strict_int(0, "k") == 0 and bbp.require_strict_int(-3, "k") == -3, "bbp int ok failed")
    for bad_i in (True, False, 1.0, "2", None):
        check_raises(
            lambda b=bad_i: bbp.require_strict_int(b, "k"),
            bbp.BBPGateError,
            "STRICT_INT_BOOL_REJECTED",
        )
    check(bbp._require_finite_number(3, "x", "C") == 3.0, "finite int failed")
    check(bbp._require_finite_number(-2.5, "x", "C") == -2.5, "finite float failed")
    for bad_f in (True, False, "1.0", float("nan"), float("inf"), float("-inf"), 10**400, -(10**400)):
        check_raises(
            lambda b=bad_f: bbp._require_finite_number(b, "x", "BBP_INVALID_SPECTRUM"),
            bbp.BBPGateError,
            "BBP_INVALID_SPECTRUM",
        )

    # Exact-Q BBP oracle & boundaries
    check_raises(lambda: bbp.bbp_exact_q(1.0, Fraction(1, 2)), bbp.BBPGateError, "BBP_NONPOSITIVE_PARAM")  # type: ignore[arg-type]
    check_raises(lambda: bbp.bbp_exact_q(Fraction(1), 0.5), bbp.BBPGateError, "BBP_NONPOSITIVE_PARAM")  # type: ignore[arg-type]
    check_raises(lambda: bbp.bbp_exact_q(Fraction(0), Fraction(1, 2)), bbp.BBPGateError, "BBP_NONPOSITIVE_PARAM")
    check_raises(lambda: bbp.bbp_exact_q(Fraction(1), Fraction(0)), bbp.BBPGateError, "BBP_NONPOSITIVE_PARAM")
    check_raises(lambda: bbp.bbp_exact_q(Fraction(-1), Fraction(1, 2)), bbp.BBPGateError, "BBP_NONPOSITIVE_PARAM")
    boundary = bbp.bbp_exact_q(Fraction(1, 2), Fraction(1, 2))
    check(
        boundary["is_supercritical"] is False
        and boundary["lambda_bbp"] == Fraction(9, 4)
        and boundary["left_overlap"] == 0
        and boundary["right_overlap"] == 0,
        "theta==s boundary failed",
    )
    check_raises(
        lambda: bbp.bbp_exact_q_supercritical(Fraction(1, 2), Fraction(1, 2)),
        bbp.BBPGateError,
        "BBP_NOT_SUPERCRITICAL",
    )

    # Exact removable-singularity MP CDF & median boundaries
    check(bbp._mp_cdf_angle(0.0, 0.5, math.sqrt(0.5)) == 0.0, "cdf(0) != 0")
    check(bbp._mp_cdf_angle(math.pi, 0.5, math.sqrt(0.5)) == 1.0, "cdf(pi) != 1")
    c_odd = bbp._mp_cdf_angle(1.0, 0.5, math.sqrt(0.5), panels=17)
    check(0.0 < c_odd < 1.0, "odd panels cdf failed")
    check(bbp.mp_median(1e-13) == 1.0, "tiny gamma median failed")
    med1 = bbp.mp_median(1.0)
    check(abs(med1 - 0.652776) < 5e-4, f"mp_median(1.0) off: {med1}")
    med05 = bbp.mp_median(0.5)
    check(abs(med05 - 0.8305) < 5e-3, f"mp_median(0.5) off: {med05}")
    for bad_g in (0.0, -0.5, 1.0001):
        check_raises(lambda g=bad_g: bbp.mp_median(g), bbp.BBPGateError, "BBP_NONPOSITIVE_PARAM")

    # Inverse SNR round-trip & subcritical boundary
    s = Fraction(1, 2)
    theta = Fraction(3, 1)
    rec = bbp.bbp_exact_q_supercritical(theta, s)
    th_hat, ov_hat = bbp.bbp_inverse_snr(float(rec["lambda_bbp"]), float(s * s))
    check(abs(th_hat - 3.0) < 1e-10, f"inverse snr mismatch: {th_hat}")
    check(abs(ov_hat - float(rec["left_overlap"])) < 1e-10, f"inverse overlap mismatch: {ov_hat}")
    check(bbp.bbp_inverse_snr(2.25, 0.25) == (0.0, 0.0), "inverse snr exact edge failed")
    check(bbp.bbp_inverse_snr(1.0, 0.25) == (0.0, 0.0), "inverse snr subcritical failed")
    check_raises(lambda: bbp.bbp_inverse_snr(3.0, 0.0), bbp.BBPGateError, "BBP_NONPOSITIVE_PARAM")
    check_raises(lambda: bbp.bbp_inverse_snr(3.0, -0.1), bbp.BBPGateError, "BBP_NONPOSITIVE_PARAM")

    # symmetric_eigenvalues guards, symmetry, tau<0 / tau>=0, and convergence (P2-4, P2-11)
    check_raises(lambda: bbp.symmetric_eigenvalues([]), bbp.BBPGateError, "BBP_INVALID_SHAPE")
    check_raises(lambda: bbp.symmetric_eigenvalues([[1.0, 0.0]]), bbp.BBPGateError, "BBP_INVALID_SHAPE")
    check_raises(
        lambda: bbp.symmetric_eigenvalues([[1.0]], max_sweeps=0),
        bbp.BBPGateError,
        "BBP_INVALID_GATE_CONFIG",
    )
    check_raises(
        lambda: bbp.symmetric_eigenvalues([[1.0]], max_sweeps=True),
        bbp.BBPGateError,
        "STRICT_INT_BOOL_REJECTED",
    )
    check_raises(
        lambda: bbp.symmetric_eigenvalues([[1.0]], tol=0.0),
        bbp.BBPGateError,
        "BBP_INVALID_GATE_CONFIG",
    )
    check_raises(
        lambda: bbp.symmetric_eigenvalues([[1.0, 2.0], [0.0, 1.0]]),
        bbp.BBPGateError,
        "BBP_ASYMMETRIC_MATRIX",
    )
    # Exact symmetry tolerance boundary abs(a[0][1] - a[1][0]) == sym_tol = 1e-9 (kills <= -> <)
    e_sym_edge = bbp.symmetric_eigenvalues([[1.0, 0.0], [1e-9, 1.0]])
    check(len(e_sym_edge) == 2 and abs(e_sym_edge[0] - 1.0) < 1e-8, "sym edge boundary failed")
    check(bbp.symmetric_eigenvalues([[0.0, 0.0], [0.0, 0.0]]) == [0.0, 0.0], "zero mat failed")
    # tau >= 0 (aqq >= app with apq > 0) AND tau < 0 (aqq < app with apq > 0)
    e_pos = bbp.symmetric_eigenvalues([[1.0, 2.0], [2.0, 4.0]])
    check(abs(e_pos[0] - 5.0) < 1e-9 and abs(e_pos[1] - 0.0) < 1e-9, f"tau>=0 eig wrong: {e_pos}")
    e_neg = bbp.symmetric_eigenvalues([[4.0, 2.0], [2.0, 1.0]])
    check(abs(e_neg[0] - 5.0) < 1e-9 and abs(e_neg[1] - 0.0) < 1e-9, f"tau<0 eig wrong: {e_neg}")
    # Exact Jacobi convergence boundary final_max_off == eps (kills <= -> <)
    edge3 = [[1.0, 0.3, 0.2], [0.3, 0.8, 0.4], [0.2, 0.4, 0.5]]
    exact_r = 0.07450528485740007
    e_conv_edge = bbp.symmetric_eigenvalues(edge3, max_sweeps=1, tol=exact_r)
    check(len(e_conv_edge) == 3, "exact Jacobi tol edge failed")
    check_raises(
        lambda: bbp.symmetric_eigenvalues(edge3, max_sweeps=1, tol=math.nextafter(exact_r, 0.0)),
        bbp.BBPGateError,
        "BBP_JACOBI_NOT_CONVERGED",
    )
    # Dense 4x4 with max_sweeps=1 must fail convergence check cleanly
    dense4 = [
        [4.0, 1.0, 2.0, 1.5],
        [1.0, 3.0, 1.5, 2.0],
        [2.0, 1.5, 5.0, 1.0],
        [1.5, 2.0, 1.0, 2.0],
    ]
    check_raises(
        lambda: bbp.symmetric_eigenvalues(dense4, max_sweeps=1, tol=1e-14),
        bbp.BBPGateError,
        "BBP_JACOBI_NOT_CONVERGED",
    )
    e4 = bbp.symmetric_eigenvalues(dense4)
    check(abs(sum(e4) - 14.0) < 1e-9, f"dense4 trace mismatch: {sum(e4)}")

    # gram_eigenvalues guards, transpose, and spectral-scale negative clamp (P2-11)
    check_raises(lambda: bbp.gram_eigenvalues([]), bbp.BBPGateError, "BBP_INVALID_SHAPE", msg_substr="row")
    check_raises(lambda: bbp.gram_eigenvalues([[]]), bbp.BBPGateError, "BBP_INVALID_SHAPE", msg_substr="col")
    check_raises(lambda: bbp.gram_eigenvalues([[1.0, 2.0], [3.0]]), bbp.BBPGateError, "BBP_INVALID_SHAPE")
    tall = [[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
    eigs, m_c, n_c = bbp.gram_eigenvalues(tall)
    check(m_c == 3 and n_c == 6 and abs(eigs[0] - 9.0 / 6.0) < 1e-9, "tall gram transpose failed")
    # Large-scale rank-1 matrix (tests scaled tiny-negative clamp)
    big_rank1 = [[1e6, 2e6, 3e6], [2e6, 4e6, 6e6]]
    e_big, m_b, n_b = bbp.gram_eigenvalues(big_rank1)
    check(m_b == 2 and n_b == 3 and e_big[0] > 1e12 and e_big[1] == 0.0, f"scaled clamp failed: {e_big}")

    # BBPGateConfig exact boundaries (P2-11)
    ok_cfg = bbp.BBPGateConfig(
        z_tw=0.0,
        arm_min_signal_fraction=0.01,
        arm_min_bulk_edge_ratio=1.01,
        arm_patience=1,
        stop_rel_drop=0.01,
        stop_patience=1,
    )
    check(ok_cfg.z_tw == 0.0 and ok_cfg.arm_patience == 1, "boundary config failed")
    for kwargs, code in (
        ({"z_tw": -0.01}, "BBP_INVALID_GATE_CONFIG"),
        ({"arm_min_signal_fraction": 0.0}, "BBP_INVALID_GATE_CONFIG"),
        ({"arm_min_signal_fraction": 1.0}, "BBP_INVALID_GATE_CONFIG"),
        ({"arm_min_bulk_edge_ratio": 1.0}, "BBP_INVALID_GATE_CONFIG"),
        ({"stop_rel_drop": 0.0}, "BBP_INVALID_GATE_CONFIG"),
        ({"stop_rel_drop": 1.0}, "BBP_INVALID_GATE_CONFIG"),
        ({"arm_patience": 0}, "BBP_INVALID_GATE_CONFIG"),
        ({"stop_patience": 0}, "BBP_INVALID_GATE_CONFIG"),
        ({"arm_patience": True}, "STRICT_INT_BOOL_REJECTED"),
        ({"stop_patience": False}, "STRICT_INT_BOOL_REJECTED"),
    ):
        check_raises(lambda kw=kwargs: bbp.BBPGateConfig(**kw), bbp.BBPGateError, code)

    # _sorted_median odd/even + analyze_spectrum guards & branches
    check(bbp._sorted_median([5.0, 2.0, 1.0]) == 2.0, "odd median failed")
    check(bbp._sorted_median([5.0, 3.0, 1.0, 0.0]) == 2.0, "even median failed")
    check_raises(lambda: bbp.analyze_spectrum([1.0], 0, 1), bbp.BBPGateError, "BBP_INVALID_SHAPE")
    check_raises(lambda: bbp.analyze_spectrum([1.0, 0.5], 2, 1), bbp.BBPGateError, "BBP_INVALID_SHAPE")
    check_raises(lambda: bbp.analyze_spectrum([1.0], 2, 4), bbp.BBPGateError, "BBP_INVALID_SHAPE")
    check_raises(lambda: bbp.analyze_spectrum([1.0, -1e-6], 2, 4), bbp.BBPGateError, "BBP_INVALID_SPECTRUM")
    check_raises(
        lambda: bbp.analyze_spectrum([0.5, 1.0], 2, 4, require_sorted=True),
        bbp.BBPGateError,
        "BBP_UNSORTED_SPECTRUM",
    )
    tel_unsorted = bbp.analyze_spectrum([0.5, 1.0], 2, 4, require_sorted=False)
    check(tel_unsorted.lambda_max == 1.0, "unsorted auto-sort failed")
    tel_zero = bbp.analyze_spectrum([0.0, 0.0, 0.0], 3, 6, require_sorted=True)
    check(
        tel_zero.sigma2_hat == 0.0
        and tel_zero.supercritical_count == 0
        and tel_zero.signal_fraction == 0.0
        and tel_zero.bulk_edge_ratio == 0.0,
        "all-zero spectrum failed",
    )
    tel_sub = bbp.analyze_spectrum([1.2, 1.1, 1.0, 0.9], 4, 8, require_sorted=True)
    check(tel_sub.supercritical_count == 0 and tel_sub.top_snr_hat == 0.0, "subcritical spectrum failed")

    # BBPEarlyStoppingGate full state machine + update_from_singular_values + update_from_matrix
    gate = bbp.BBPEarlyStoppingGate(
        bbp.BBPGateConfig(
            z_tw=1.0,
            arm_min_signal_fraction=0.10,
            arm_min_bulk_edge_ratio=1.5,
            arm_patience=2,
            stop_rel_drop=0.10,
            stop_patience=2,
        )
    )
    sv_sig = [20.0, 2.0, 1.8, 1.5, 1.2, 1.0, 0.8, 0.5]
    sv_noise = [2.0, 1.8, 1.6, 1.4, 1.2, 1.0, 0.8, 0.6]
    # 1 signal step then 1 noise step resets arm_streak to 0
    t1 = gate.update_from_singular_values(1, sv_sig, 8, 16, require_sorted=True)
    check(not t1.armed and gate.arm_streak == 1, "arm streak 1 failed")
    t2 = gate.update_from_singular_values(2, sv_noise, 8, 16, require_sorted=True)
    check(not t2.armed and gate.arm_streak == 0, "arm streak reset failed")
    # 2 consecutive signal steps arm the gate
    gate.update_from_singular_values(3, sv_sig, 8, 16, require_sorted=True)
    t4 = gate.update_from_singular_values(4, sv_sig, 8, 16, require_sorted=True)
    check(t4.armed and not t4.should_stop and t4.peak_step == 4, "arming at patience=2 failed")
    # Stronger signal updates peak and resets stop_streak
    sv_peak = [28.0, 2.0, 1.8, 1.5, 1.2, 1.0, 0.8, 0.5]
    t5 = gate.update_from_singular_values(5, sv_peak, 8, 16, require_sorted=True)
    check(t5.peak_step == 5 and not t5.should_stop, "peak update failed")
    # Bulk noise inflation (lower signal_fraction, lower rho, higher sigma2_hat) -> 1 step, reset, then 2 steps -> STOP!
    sv_infl = [18.0, 4.0, 3.8, 3.5, 3.2, 3.0, 2.8, 2.5]
    t6 = gate.update_from_singular_values(6, sv_infl, 8, 16, require_sorted=True)
    check(not t6.should_stop and gate.stop_streak == 1, "stop streak 1 failed")
    # Slight drop WITHOUT bulk inflation (same low sigma2_hat) resets stop_streak
    sv_low_noise = [27.0, 1.8, 1.6, 1.4, 1.1, 0.9, 0.7, 0.4]
    t7 = gate.update_from_singular_values(7, sv_low_noise, 8, 16, require_sorted=True)
    check(not t7.should_stop and gate.stop_streak == 0, "stop streak reset failed")
    gate.update_from_singular_values(8, sv_infl, 8, 16, require_sorted=True)
    t9 = gate.update_from_singular_values(9, sv_infl, 8, 16, require_sorted=True)
    check(t9.should_stop and gate.stop_step == 9, "stop at patience=2 failed")

    # update_from_singular_values exact boundaries (0.0 & equal tied svs) + refusal guards
    t_eq_zero = gate.update_from_singular_values(10, [2.0, 2.0, 0.0, 0.0], 4, 8, require_sorted=True)
    check(t_eq_zero.m == 4 and t_eq_zero.n == 8, "zero/tied singular values failed")
    check_raises(
        lambda: gate.update_from_singular_values(10, [], 0, 0),
        bbp.BBPGateError,
        "BBP_INVALID_SHAPE",
    )
    check_raises(
        lambda: gate.update_from_singular_values(10, [1.0], 0, 1),
        bbp.BBPGateError,
        "BBP_INVALID_SHAPE",
    )
    check_raises(
        lambda: gate.update_from_singular_values(10, [1.0, 0.5], 2, 1),
        bbp.BBPGateError,
        "BBP_INVALID_SHAPE",
    )
    check_raises(
        lambda: gate.update_from_singular_values(10, [1.0], 2, 4),
        bbp.BBPGateError,
        "BBP_INVALID_SHAPE",
        msg_substr="singular_values",
    )
    check_raises(
        lambda: gate.update_from_singular_values(10, [1.0, -0.1], 2, 4),
        bbp.BBPGateError,
        "BBP_INVALID_SPECTRUM",
        msg_substr="singular_values",
    )
    check_raises(
        lambda: gate.update_from_singular_values(10, [0.5, 1.0], 2, 4, require_sorted=True),
        bbp.BBPGateError,
        "BBP_UNSORTED_SPECTRUM",
        msg_substr="singular_values",
    )
    # update_from_matrix end-to-end
    mat_gate = bbp.BBPEarlyStoppingGate()
    tm = mat_gate.update_from_matrix(1, tall)
    check(tm.m == 3 and tm.n == 6 and tm.step == 1, "update_from_matrix failed")


def main() -> int:
    test_strict_int_and_json()
    test_prereg_and_subprocess_guards()
    test_part_a_exact_q_and_boundaries()
    test_part_b_exact_q_and_kg_b_guards()
    test_lean_axiom_auditor_and_r5()
    test_bbp_module_api()
    print("ALL_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
