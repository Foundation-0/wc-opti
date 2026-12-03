"""Comprehensive unit, R5 negative-control, and boundary mutation-killing test suite
for `verify_sigma_quarter.py` (`EXP-SIGMA-QUARTER-OPTIMALITY`).

Zero bare `assert` statements; runs cleanly under `-I -B`, `-I -O -B`, and `-I -B -W error`
with bit-identical deterministic stdout.
"""

from __future__ import annotations

import copy
from fractions import Fraction
import importlib.util
import json
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Callable

import numpy as np


STUDY_DIR = Path(__file__).resolve().parent


class TestFailure(AssertionError):
    """Explicit test failure exception (replaces bare `assert`)."""


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise TestFailure(msg)


def _load_verifier() -> Any:
    mod_name = "verify_sigma_quarter"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = STUDY_DIR / "verify_sigma_quarter.py"
    spec = importlib.util.spec_from_file_location(mod_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def expect_verif_error(vmod: Any, fn: Callable[[], Any], expected_code: str, label: str) -> None:
    try:
        fn()
    except vmod.VerificationError as exc:
        check(
            exc.code == expected_code,
            f"{label}: expected refusal code {expected_code}, got {exc.code}",
        )
        return
    raise TestFailure(f"{label}: expected VerificationError({expected_code}), but succeeded")


def _make_valid_sim_fixture(n_seeds: int = 2) -> dict[str, Any]:
    """Minimal synthetic 4-regime simulation fixture satisfying all KG-B-SIM gates."""
    ih = {
        "NVFP4_g16": {
            "seed_wins": {"S14_Id": n_seeds, "S14_Had163": 0, "S14_U64": 0, "Id": 0, "S12_U64": 0},
            "per_seed_mse": {"S14_U64": [0.0040] * n_seeds, "S12_U64": [0.0100] * n_seeds},
            "mean_mse": {"S14_Id": 0.0038, "S14_U64": 0.0040, "S12_U64": 0.0100},
        },
        "INT4_g16": {
            "seed_wins": {"S14_Had163": n_seeds, "S14_U64": 0, "S14_Id": 0, "Id": 0, "S12_U64": 0},
            "per_seed_mse": {"S14_U64": [0.0026] * n_seeds, "S12_U64": [0.0042] * n_seeds},
            "mean_mse": {"S14_Had163": 0.0023, "S14_U64": 0.0026, "S12_U64": 0.0042},
        },
        "NVFP4_g64": {
            "seed_wins": {"S14_U64": n_seeds, "S14_Had163": 0, "S14_Id": 0, "Id": 0, "S12_U64": 0},
            "per_seed_mse": {"S14_U64": [0.0050] * n_seeds, "S12_U64": [0.0119] * n_seeds},
            "mean_mse": {"S14_U64": 0.0050, "S12_U64": 0.0119},
        },
        "INT4_g64": {
            "seed_wins": {"S14_U64": n_seeds, "S14_Had163": 0, "S14_Id": 0, "Id": 0, "S12_U64": 0},
            "per_seed_mse": {"S14_U64": [0.0041] * n_seeds, "S12_U64": [0.0073] * n_seeds},
            "mean_mse": {"S14_U64": 0.0041, "S12_U64": 0.0073},
        },
    }
    sg = {
        "NVFP4_g16": {
            "seed_wins": {"S14_Had163": n_seeds, "S14_U64": 0, "S14_Id": 0, "Id": 0, "S12_U64": 0},
            "per_seed_mse": {"S14_Had163": [0.0083] * n_seeds},
            "mean_mse": {"S14_Had163": 0.0083},
        },
    }
    het = {
        "NVFP4_g16": {
            "seed_wins": {"S14_U64": n_seeds, "S14_Had163": 0, "S14_Id": 0, "Id": 0, "S12_U64": 0},
            "mean_mse": {"Id": 1.0, "S14_U64": 0.50, "S14_Had163": 0.99},
        },
        "INT4_g16": {"seed_wins": {"S14_U64": n_seeds}},
        "NVFP4_g64": {"seed_wins": {"S14_U64": n_seeds}},
        "INT4_g64": {"seed_wins": {"S14_U64": n_seeds}},
    }
    co = {
        "NVFP4_g64": {
            "per_seed_mse": {
                "Dopt_U64": [0.0067] * n_seeds,
                "S14_U64": [0.0069] * n_seeds,
                "Id": [0.0100] * n_seeds,
                "S12_U64": [0.0113] * n_seeds,
            }
        },
        "INT4_g64": {
            "per_seed_mse": {
                "Dopt_U64": [0.0067] * n_seeds,
                "S14_U64": [0.0068] * n_seeds,
                "Id": [0.0092] * n_seeds,
                "S12_U64": [0.0102] * n_seeds,
            }
        },
    }
    return {
        "regime_intra_heavy": ih,
        "regime_intra_subgauss": sg,
        "regime_inter_het": het,
        "regime_corr_overshoot": co,
    }


def test_strict_type_and_json(vmod: Any) -> None:
    check(vmod.validate_strict_int(0) == 0, "int 0 accepted")
    check(vmod.validate_strict_int(-7) == -7, "negative int accepted")
    expect_verif_error(vmod, lambda: vmod.validate_strict_int(True), "STRICT_TYPE_BOOL_REJECTED", "R5-17 True")
    expect_verif_error(vmod, lambda: vmod.validate_strict_int(False), "STRICT_TYPE_BOOL_REJECTED", "R5-17 False")
    expect_verif_error(vmod, lambda: vmod.validate_strict_int(1.0), "STRICT_TYPE_INT_REQUIRED", "float rejected")
    expect_verif_error(vmod, lambda: vmod.validate_strict_int("1"), "STRICT_TYPE_INT_REQUIRED", "str rejected")

    parsed = vmod.load_strict_json_text('{"a": 1, "b": [2, 3.5]}')
    check(parsed == {"a": 1, "b": [2, 3.5]}, "valid strict json parsed")
    expect_verif_error(
        vmod,
        lambda: vmod.load_strict_json_text('{"a": 1, "a": 2}'),
        "STRICT_JSON_NONFINITE_OR_DUPKEY",
        "R5-18 dup key",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.load_strict_json_text('{"a": NaN}'),
        "STRICT_JSON_NONFINITE_OR_DUPKEY",
        "R5-18 NaN",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.load_strict_json_text('{"a": Infinity}'),
        "STRICT_JSON_NONFINITE_OR_DUPKEY",
        "R5-18 Infinity",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.load_strict_json_text("{bad json"),
        "STRICT_JSON_NONFINITE_OR_DUPKEY",
        "R5-18 malformed json",
    )
    dumped = vmod.dump_strict_json({"x": 1.25, "y": [1, (2, 3.0)]})
    check(json.loads(dumped)["x"] == 1.25, "dump_strict_json roundtrip")
    expect_verif_error(
        vmod,
        lambda: vmod.dump_strict_json({"x": math.nan}),
        "STRICT_JSON_NONFINITE_OR_DUPKEY",
        "dump NaN rejected",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.dump_strict_json([1.0, math.inf]),
        "STRICT_JSON_NONFINITE_OR_DUPKEY",
        "dump Inf rejected",
    )


def test_part_a_exact_and_boundaries(vmod: Any) -> None:
    # Channel validation boundaries (0 and negative, empty, length mismatch)
    expect_verif_error(vmod, lambda: vmod.validate_channels([], [], []), "SIGMA_EMPTY_CHANNELS", "R5-04 empty")
    expect_verif_error(
        vmod,
        lambda: vmod.validate_channels([Fraction(1)], [Fraction(1), Fraction(2)], [Fraction(1)]),
        "SIGMA_LENGTH_MISMATCH",
        "scales length mismatch",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.validate_channels([Fraction(1)], [Fraction(1)], [Fraction(1), Fraction(2)]),
        "SIGMA_LENGTH_MISMATCH",
        "preconds length mismatch",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.validate_channels([Fraction(0)], [Fraction(1)], [Fraction(1)]),
        "SIGMA_NONPOSITIVE_WEIGHT",
        "R5-01 w==0 boundary",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.validate_channels([Fraction(-1)], [Fraction(1)], [Fraction(1)]),
        "SIGMA_NONPOSITIVE_WEIGHT",
        "R5-01 w<0",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.validate_channels([Fraction(1)], [Fraction(0)], [Fraction(1)]),
        "SIGMA_NONPOSITIVE_SCALE",
        "R5-02 s==0 boundary",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.validate_channels([Fraction(1)], [Fraction(-2)], [Fraction(1)]),
        "SIGMA_NONPOSITIVE_SCALE",
        "R5-02 s<0",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.validate_channels([Fraction(1)], [Fraction(1)], [Fraction(0)]),
        "SIGMA_NONPOSITIVE_PRECOND",
        "R5-03 u==0 boundary",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.validate_channels([Fraction(1)], [Fraction(1)], [Fraction(-3)]),
        "SIGMA_NONPOSITIVE_PRECOND",
        "R5-03 u<0",
    )

    # Exact Lagrange identity & optimality
    res = vmod.compute_phi_exact(
        [Fraction(1), Fraction(2)],
        [Fraction(1), Fraction(10)],
        [Fraction(1), Fraction(1)],
    )
    check(res["Phi"] == Fraction(505) and res["min_bound"] == Fraction(441), "2ch exact Phi=505 min=441")
    check(res["Phi"] - res["min_bound"] == res["lagrange_resid"], "Lagrange identity holds")
    opt = vmod.verify_optimality_claim(
        [Fraction(1), Fraction(2)],
        [Fraction(1), Fraction(10)],
        [Fraction(3), Fraction(15)],
    )
    check(opt["Phi"] == Fraction(441) and opt["lagrange_resid"] == Fraction(0), "proportional u attains 441")
    expect_verif_error(
        vmod,
        lambda: vmod.verify_optimality_claim([Fraction(1), Fraction(1)], [Fraction(1), Fraction(10)], [Fraction(1), Fraction(1)]),
        "SIGMA_SUBOPTIMAL_PRECOND",
        "R5-05 suboptimal",
    )

    # 2-scale ratio (exact kappa=100 -> 121/202, boundary r==1, R5-09 121/200)
    r10 = vmod.verify_two_scale_ratio_claim(Fraction(10), Fraction(121, 202))
    check(r10["ratio"] == "121/202" and r10["reduction"] == "81/202", "kappa=100 exact 121/202")
    expect_verif_error(
        vmod,
        lambda: vmod.verify_two_scale_ratio_claim(Fraction(1), Fraction(1)),
        "SIGMA_NONPOSITIVE_SCALE",
        "r==1 boundary rejected",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.verify_two_scale_ratio_claim(Fraction(10), Fraction(121, 200)),
        "SIGMA_TWO_SCALE_RATIO_MISMATCH",
        "R5-09 121/200 rejected",
    )

    # Correlated overshoot & boundaries
    co = vmod.verify_correlated_overshoot([Fraction(1), Fraction(2)], [Fraction(1), Fraction(10)])
    check(
        co["phi_opt"] == "441/1"
        and co["phi_quarter"] == "451/1"
        and co["phi_id"] == "505/1"
        and co["phi_half"] == "802/1"
        and co["chebyshev_gap"] == "297/1",
        "exact 441 < 451 < 505 < 802 witness",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.verify_correlated_overshoot([Fraction(1), Fraction(2)], [Fraction(1), Fraction(10)], claim_half_beats_id=True),
        "SIGMA_HALF_OVERSHOOT_VIOLATION",
        "R5-06 claim half beats id rejected",
    )
    # Boundary phi_half == phi_id (isotropic weights w=[1,1]) rejected in both modes
    expect_verif_error(
        vmod,
        lambda: vmod.verify_correlated_overshoot([Fraction(1), Fraction(1)], [Fraction(1), Fraction(10)], claim_half_beats_id=False),
        "SIGMA_HALF_OVERSHOOT_VIOLATION",
        "phi_half == phi_id boundary rejected (default)",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.verify_correlated_overshoot([Fraction(1), Fraction(1)], [Fraction(1), Fraction(10)], claim_half_beats_id=True),
        "SIGMA_HALF_OVERSHOOT_VIOLATION",
        "phi_half == phi_id boundary rejected (claim_half_beats_id)",
    )
    # Boundary phi_quarter == phi_half (anti-correlated weights where phi_half < phi_id, constant scale s=[1,1] -> tie)
    # Anti-correlated w=[2, 1], s=[1, 2] gives phi_half = (4*1 + 1*4)*(1 + 1) = 16, phi_id = (4+1)*(1+4) = 25,
    # phi_quarter = (4*1 + 1*2)*(1+2) = 18 > phi_half = 16! Kills phi_quarter < phi_half!
    expect_verif_error(
        vmod,
        lambda: vmod.verify_correlated_overshoot([Fraction(2), Fraction(1)], [Fraction(1), Fraction(2)], claim_half_beats_id=True),
        "SIGMA_HALF_OVERSHOOT_VIOLATION",
        "phi_quarter >= phi_half rejected",
    )
    # Boundary exact equality phi_quarter == phi_half: w=[2, 1], s=[1, 4] ->
    # phi_quarter = (4*1 + 1*4)*(1+4) = 40; phi_half = (4*1 + 1*16)*(1+1) = 40; phi_id = (4+1)*(1+16) = 85!
    expect_verif_error(
        vmod,
        lambda: vmod.verify_correlated_overshoot([Fraction(2), Fraction(1)], [Fraction(1), Fraction(4)], claim_half_beats_id=True),
        "SIGMA_HALF_OVERSHOOT_VIOLATION",
        "phi_quarter == phi_half boundary rejected",
    )

    # Power family: q==0 boundary, alpha=1/4 opt, R5-07 alpha=1/3, R5-08 symmetry, unimodality boundary
    t_vals = [Fraction(1), Fraction(2), Fraction(3)]
    expect_verif_error(vmod, lambda: vmod.phi_power_exact(t_vals, 1, 0), "SIGMA_NONPOSITIVE_SCALE", "q==0 rejected")
    po = vmod.verify_power_exponent_optimum(t_vals, 1, 4)
    check(po["phi"] == po["min_bound"], "alpha=1/4 attains min_bound")
    expect_verif_error(
        vmod,
        lambda: vmod.verify_power_exponent_optimum([Fraction(1), Fraction(2)], 1, 3),
        "SIGMA_EXPONENT_NOT_QUARTER",
        "R5-07 alpha=1/3 rejected",
    )
    ps = vmod.verify_power_symmetry(t_vals, 1, 8)
    check(ps["phi_minus"] == ps["phi_plus"], "exact reflection symmetry at delta=1/8")
    expect_verif_error(
        vmod,
        lambda: vmod.verify_power_symmetry(t_vals, 1, 0),
        "SIGMA_NONPOSITIVE_SCALE",
        "delta_den==0 boundary rejected",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.verify_power_symmetry(t_vals, 1, 8, tampered_rhs=Fraction(0)),
        "SIGMA_SYMMETRY_MISMATCH",
        "R5-08 tampered symmetry rejected",
    )
    uni = vmod.verify_power_strict_unimodality(t_vals, (2, 3, 4, 6), 8)
    check(len(uni) == 4, "strict unimodality pass")
    expect_verif_error(
        vmod,
        lambda: vmod.verify_power_strict_unimodality(t_vals, (2, 2), 8),
        "SIGMA_UNIMODALITY_VIOLATED",
        "unimodality equality boundary rejected",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.verify_power_strict_unimodality(t_vals, (4, 2), 8),
        "SIGMA_UNIMODALITY_VIOLATED",
        "unimodality reversed rejected",
    )


def test_part_b_exact_and_boundaries(vmod: Any) -> None:
    h4 = vmod.build_h4_int()
    h16 = vmod.build_h16_int()
    had163 = vmod.build_had163_int()
    i4 = [[1 if r == c else 0 for c in range(4)] for r in range(4)]
    i16 = [[1 if r == c else 0 for c in range(16)] for r in range(16)]
    b16_8 = [[2 * v for v in row] for row in vmod.kron_int(i4, had163)]
    u64_8 = vmod.kron_int(h4, had163)
    h4_mix = vmod.kron_int(h4, i16)

    # Orthogonality + R5-10 (both right and left failure!)
    check(vmod.verify_orthogonality_int(had163, 16)["scale"] == 16, "Had.16.3 orthog")
    bad_had = [list(r) for r in had163]
    bad_had[0][0] = -bad_had[0][0]
    expect_verif_error(
        vmod,
        lambda: vmod.verify_orthogonality_int(bad_had, 16),
        "BLOCK_ORTHOGONALITY_FAILURE",
        "R5-10 corrupted Had.16.3",
    )
    # Non-square-like asymmetry: verify non-symmetric & non-involutive
    st = vmod.verify_non_symmetric_non_involutive_int(had163, 16)
    check(st["sq_diag_1_1"] == 8, "Had.16.3^2[1,1] == 8")
    expect_verif_error(
        vmod,
        lambda: vmod.verify_non_symmetric_non_involutive_int(h16, 16),
        "BLOCK_SYMMETRY_UNEXPECTED",
        "symmetric H16 rejected",
    )
    # Non-symmetric but involutive 2x2 matrix [[1, 1], [0, -1]]^2 = I_2 (scale 1)
    nonsym_inv = [[1, 1], [0, -1]]
    expect_verif_error(
        vmod,
        lambda: vmod.verify_non_symmetric_non_involutive_int(nonsym_inv, 1),
        "BLOCK_INVOLUTIVE_UNEXPECTED",
        "involutive matrix rejected",
    )

    # Kronecker factorization + R5-11
    check(vmod.verify_kronecker_factorization_int(h4_mix, b16_8, u64_8), "factorization exact")
    bad_mix = [list(r) for r in h4_mix]
    bad_mix[0], bad_mix[16] = bad_mix[16], bad_mix[0]
    expect_verif_error(
        vmod,
        lambda: vmod.verify_kronecker_factorization_int(bad_mix, b16_8, u64_8),
        "BLOCK_FACTORIZATION_MISMATCH",
        "R5-11 swapped factor",
    )

    # Walsh coherence (exact boundary val == 8 on Had.16.3, R5-12 H16 exceeds 8)
    wc = vmod.verify_walsh_coherence_bound(had163, h16, max_allowed=8)
    check(wc["max_abs_rows_9_to_15"] == 8, "Had.16.3 hits exact bound 8")
    expect_verif_error(
        vmod,
        lambda: vmod.verify_walsh_coherence_bound(had163, h16, max_allowed=7),
        "BLOCK_WALSH_COHERENCE_EXCEEDED",
        "boundary max_allowed=7 rejected",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.verify_walsh_coherence_bound(h16, h16, max_allowed=8),
        "BLOCK_WALSH_COHERENCE_EXCEEDED",
        "R5-12 H16 exceeds 8",
    )

    # Single-spike all 64 + tampered failures (both S16 and S64 guards)
    check(vmod.verify_single_spike_all(b16_8, u64_8, m_val=8) == 64, "64 spikes verified")
    bad_b16_s16 = [list(r) for r in b16_8]
    # Add leakage into block 1 for k=0 (max stays 16 -> S64 unchanged, S16 doubles!)
    bad_b16_s16[16][0] = 2
    expect_verif_error(
        vmod,
        lambda: vmod.verify_single_spike_all(bad_b16_s16, u64_8, m_val=8),
        "BLOCK_SPIKE_MISMATCH",
        "S64-preserving leakage kills S16 spike guard",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.verify_single_spike_all(u64_8, b16_8, m_val=8),
        "BLOCK_SPIKE_MISMATCH",
        "swapped B16/U64 fails S64 spike check",
    )

    # xParam separation + boundaries R5-13 (M==4*b), R5-14 (b==0), tampered operators
    xp = vmod.verify_xparam_separation(8, 1, b16_8, u64_8, had163, h4)
    check(xp["S16_gap"] == 36864 and xp["S64_gap"] == 36864, "xParam(8,1) exact gaps")
    expect_verif_error(
        vmod,
        lambda: vmod.verify_xparam_separation(8, 0, b16_8, u64_8, had163, h4),
        "BLOCK_G16_NO_STRICT_DILUTION",
        "R5-14 b==0 boundary",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.verify_xparam_separation(4, 1, b16_8, u64_8, had163, h4),
        "BLOCK_G64_THRESHOLD_VIOLATED",
        "R5-13 M==4*b boundary",
    )
    # Tampered U64 breaking S16 gap identity (zeroing U64 makes S16_U64 = 0 != target)
    zero64 = [[0] * 64 for _ in range(64)]
    expect_verif_error(
        vmod,
        lambda: vmod.verify_xparam_separation(8, 1, b16_8, zero64, had163, h4),
        "BLOCK_G16_NO_STRICT_DILUTION",
        "tampered U64 S16 identity rejected",
    )
    # Keep S16 gap matching? Even simpler: scale B16_8 block 1..3 so S16_B16 unchanged? No,
    # look: for xParam(8, 1), yb has blk0 max = 16*8+32=160, blk1..3 max = 32; yu has all 4 blk max = 8*8+64=128.
    # If we put entry 200 in yb[1] (blk 0): S16_B16 changes -> fails S16 check.
    # To pass S16 check while failing S64 check: construct synthetic yb2/yu2 via matrix?
    # Better: in U64_8, negate row 16? No, s64_u = 4 * max_all^2, s16_u = sum blk_max^2.
    # If we multiply U64_8 rows 0..15 by 0 and rows 16..31 by 0, S16 changes.
    # Wait: S16_U64 = 4 * 128^2 = 65536, S16_B16 = 160^2 + 3*32^2 = 28672, diff = 36864.
    # We want S16_U64 - S16_B16 == 36864 STILL, while S64_B16 - S64_U64 != 36864!
    # Put blk_max(yu) = (160, 128, 128, 80)? Wait: 160^2+128^2+128^2+80^2 = 25600+16384+16384+6400 = 64768.
    # Exact Pythagorean match! 128^2 + 128^2 = 32768 = 160^2 + 84^2? No: 128^2*4 = 65536 = 256^2 + 0 + 0 + 0!!
    # YES!! Double row 0..15 of U64_8 (so blk0 max = 256 -> 256^2 = 65536) and zero rows 16..63 (blk1..3 max = 0)!
    # Then S16_U64 = 256^2 = 65536 (IDENTICAL!), so S16_U64 - S16_B16 == 36864 PASSES,
    # while S64_U64 = 4 * 256^2 = 262144 != 65536 -> FAILS S64 check!!
    u64_s64_trap = [([2 * v for v in u64_8[r]] if r < 16 else [0] * 64) for r in range(64)]
    expect_verif_error(
        vmod,
        lambda: vmod.verify_xparam_separation(8, 1, b16_8, u64_s64_trap, had163, h4),
        "BLOCK_G64_THRESHOLD_VIOLATED",
        "Pythagorean S16-preserving trap kills S64 check",
    )

    # Inter-block scale cancellation + R5-16 + uniform boundary
    sc = vmod.verify_interblock_scale_cancellation(
        [Fraction(10), Fraction(3), Fraction(2), Fraction(1)],
        [Fraction(5), Fraction(7), Fraction(11), Fraction(13)],
    )
    check(sc["phi16_scaled"] == sc["phi16_id"], "B16 scale cancellation exact")
    expect_verif_error(
        vmod,
        lambda: vmod.verify_interblock_scale_cancellation([Fraction(1)] * 3, [Fraction(1)] * 4),
        "BLOCK_SCALE_CANCELLATION_MISMATCH",
        "sb len != 4 rejected",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.verify_interblock_scale_cancellation([Fraction(1)] * 4, [Fraction(1)] * 3),
        "BLOCK_SCALE_CANCELLATION_MISMATCH",
        "ub len != 4 rejected",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.verify_interblock_scale_cancellation(
            [Fraction(10), Fraction(3), Fraction(2), Fraction(1)],
            [Fraction(10), Fraction(3), Fraction(2), Fraction(1)],
            claim_b16_beats_u64=True,
        ),
        "BLOCK_SCALE_CANCELLATION_MISMATCH",
        "R5-16 claim B16 beats U64 rejected",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.verify_interblock_scale_cancellation([Fraction(2)] * 4, [Fraction(1)] * 4),
        "BLOCK_SCALE_CANCELLATION_MISMATCH",
        "uniform sb tie boundary rejected (default)",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.verify_interblock_scale_cancellation(
            [Fraction(2)] * 4, [Fraction(1)] * 4, claim_b16_beats_u64=True
        ),
        "BLOCK_SCALE_CANCELLATION_MISMATCH",
        "uniform sb tie boundary rejected (claim_b16_beats_u64)",
    )

    # Float rotation inverse check (R5-15 + exact tol == 0.0 boundary)
    b16_f, u64_f = vmod.build_float_operators()
    check(vmod.verify_rotation_inverse_exact(u64_f, u64_f.T, tol=0.0) == 0.0, "exact 0.0 inverse err passes tol==0.0")
    expect_verif_error(
        vmod,
        lambda: vmod.verify_rotation_inverse_exact(u64_f, u64_f),
        "SIM_WRONG_INVERSE_ROTATION",
        "R5-15 U64 instead of U64^T rejected",
    )


def test_simulation_gates_prereg_and_r5(vmod: Any) -> None:
    b16_f, u64_f = vmod.build_float_operators()
    # Fast smoke run on all 4 regimes (n_rows=32, 1 seed)
    for reg in ("regime_intra_heavy", "regime_intra_subgauss", "regime_inter_het", "regime_corr_overshoot"):
        out = vmod.run_simulation_regime(reg, (1001,), 32, b16_f, u64_f)
        check("NVFP4_g16" in out and "INT4_g64" in out, f"smoke {reg} keys present")
    expect_verif_error(
        vmod,
        lambda: vmod.run_simulation_regime("regime_inter_het", (1001,), 0, b16_f, u64_f),
        "SIGMA_EMPTY_CHANNELS",
        "n_rows==0 boundary rejected",
    )
    expect_verif_error(
        vmod,
        lambda: vmod.run_simulation_regime("unknown_regime", (1001,), 16, b16_f, u64_f),
        "SIM_UNKNOWN_REGIME",
        "unknown regime rejected",
    )

    # Zero-vector quantization safety
    z = np.zeros((2, 64), dtype=np.float64)
    check(float(np.max(np.abs(vmod.quantize_nvfp4(z, 16)))) == 0.0, "zero nvfp4")
    check(float(np.max(np.abs(vmod.quantize_int4(z, 64)))) == 0.0, "zero int4")

    # Phase gates: baseline pass + mutate every single clause & boundary!
    base = _make_valid_sim_fixture(n_seeds=2)
    gates = vmod.verify_simulation_phase_gates(base, 2)
    check(all(gates.values()), "synthetic fixture passes all phase gates")

    # 1. intra_heavy win count gates
    for qn, winner in (("INT4_g16", "S14_Had163"), ("NVFP4_g64", "S14_U64"), ("INT4_g64", "S14_U64"), ("NVFP4_g16", "S14_Id")):
        mut = copy.deepcopy(base)
        mut["regime_intra_heavy"][qn]["seed_wins"][winner] = 1
        expect_verif_error(vmod, lambda m=mut: vmod.verify_simulation_phase_gates(m, 2), "SIM_PHASE_GATE_FAILED", f"ih {qn}")

    # 2. intra_heavy S14_U64 < S12_U64 (equality boundary kills < -> <=!)
    mut = copy.deepcopy(base)
    mut["regime_intra_heavy"]["NVFP4_g16"]["per_seed_mse"]["S12_U64"][1] = 0.0040
    expect_verif_error(vmod, lambda: vmod.verify_simulation_phase_gates(mut, 2), "SIM_PHASE_GATE_FAILED", "ih S12 tie boundary")

    # 3. intra_subgauss NVFP4_g16 Had.16.3 win
    mut = copy.deepcopy(base)
    mut["regime_intra_subgauss"]["NVFP4_g16"]["seed_wins"]["S14_Had163"] = 1
    expect_verif_error(vmod, lambda: vmod.verify_simulation_phase_gates(mut, 2), "SIM_PHASE_GATE_FAILED", "sg Had163")

    # 4. inter_het 4-quantizer U64 wins + exact drop boundaries (0.40 and 0.02!)
    for qn in ("NVFP4_g16", "INT4_g16", "NVFP4_g64", "INT4_g64"):
        mut = copy.deepcopy(base)
        mut["regime_inter_het"][qn]["seed_wins"]["S14_U64"] = 1
        expect_verif_error(vmod, lambda m=mut: vmod.verify_simulation_phase_gates(m, 2), "SIM_PHASE_GATE_FAILED", f"het {qn}")

    mut = copy.deepcopy(base)
    mut["regime_inter_het"]["NVFP4_g16"]["mean_mse"]["S14_U64"] = 0.60  # drop == 0.40 exact boundary!
    expect_verif_error(vmod, lambda: vmod.verify_simulation_phase_gates(mut, 2), "SIM_PHASE_GATE_FAILED", "het u64_drop==0.40")

    mut = copy.deepcopy(base)
    mut["regime_inter_het"]["NVFP4_g16"]["mean_mse"]["S14_Had163"] = 0.98  # drop == 0.02 exact boundary!
    expect_verif_error(vmod, lambda: vmod.verify_simulation_phase_gates(mut, 2), "SIM_PHASE_GATE_FAILED", "het b16_drop==0.02")

    # 5. corr_overshoot 4-way chain (each pairwise equality boundary!)
    for pair in (("Dopt_U64", "S14_U64"), ("S14_U64", "Id"), ("Id", "S12_U64")):
        mut = copy.deepcopy(base)
        ps = mut["regime_corr_overshoot"]["NVFP4_g64"]["per_seed_mse"]
        ps[pair[0]][0] = ps[pair[1]][0]
        expect_verif_error(vmod, lambda m=mut: vmod.verify_simulation_phase_gates(m, 2), "SIM_PHASE_GATE_FAILED", f"co {pair}")

    # Preregistration lock check
    sha = vmod.verify_preregistration_lock(STUDY_DIR / "PREREGISTRATION.md")
    check(sha == vmod.PREREG_LOCKED_SHA256, "prereg sha256 matches lock")
    with tempfile.TemporaryDirectory() as td:
        fake = Path(td) / "PREREGISTRATION.md"
        fake.write_text("tampered\n", encoding="utf-8")
        expect_verif_error(vmod, lambda: vmod.verify_preregistration_lock(fake), "PREREG_SHA256_MISMATCH", "tampered prereg")

    # _expect_refusal meta-guards (wrong code + not refused)
    expect_verif_error(
        vmod,
        lambda: vmod._expect_refusal(lambda: vmod.validate_strict_int(True), "OTHER_CODE"),
        "R5_WRONG_REFUSAL_CODE",
        "wrong refusal code detected",
    )
    expect_verif_error(
        vmod,
        lambda: vmod._expect_refusal(lambda: 42, "ANY_CODE"),
        "R5_CONTROL_NOT_REFUSED",
        "non-refusal detected",
    )

    # Full 18/18 R5 control runner
    h4 = vmod.build_h4_int()
    h16 = vmod.build_h16_int()
    had163 = vmod.build_had163_int()
    i4 = [[1 if r == c else 0 for c in range(4)] for r in range(4)]
    b16_8 = [[2 * v for v in row] for row in vmod.kron_int(i4, had163)]
    u64_8 = vmod.kron_int(h4, had163)
    r5 = vmod.run_r5_negative_controls(h4, h16, had163, b16_8, u64_8, u64_f)
    check(r5["total_controls"] == 18 and r5["passed_controls"] == 18, "all 18 R5 controls passed")


def main() -> int:
    vmod = _load_verifier()
    tests = [
        ("test_strict_type_and_json", test_strict_type_and_json),
        ("test_part_a_exact_and_boundaries", test_part_a_exact_and_boundaries),
        ("test_part_b_exact_and_boundaries", test_part_b_exact_and_boundaries),
        ("test_simulation_gates_prereg_and_r5", test_simulation_gates_prereg_and_r5),
    ]
    for _, fn in tests:
        fn(vmod)
    summary = {
        "status": "PASS",
        "tests_passed": len(tests),
        "r5_controls_verified": 18,
    }
    sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
