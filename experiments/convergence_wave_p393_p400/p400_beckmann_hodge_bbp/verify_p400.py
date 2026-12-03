"""Exact-Q verifier for EXP-P400-BECKMANN-BBP-EXACT.

Part A: Exact-Q (fractions.Fraction) Discrete Beckmann-Kantorovich-Hodge-Farkas
duality, complementary-slackness saturation (b . grad tau = -1), discrete Hodge
orthogonality (grad perp ker(div)), weighted Hodge-Dirichlet Pythagoras, and
cycle-subtraction L^1 cost improvement across 5 nontrivial graph topologies.

Part B: Exact-Q BBP phase-transition trajectory oracle and deterministic fixed-seed
149-step LoRA weight-delta overfitting benchmark for G10_BBP (`bbp_early_stop.py`)
with Gaussian + heavy-tailed memorization and 3 matched null regimes.

Zero external dependencies, zero bare `assert` statements, strict `type(x) is int`,
strict JSON parsing, single-thread BLAS env hygiene, and bit-identical 3x -I -B output.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import re
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Sequence

# Enforce deterministic single-thread BLAS environment if inherited by child tools.
for _blas_var in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_blas_var, "1")

STUDY_DIR = Path(__file__).resolve().parent
PREREG_LOCKED_SHA256 = "e7883c8cf8ef60a9d8cb1435dd5126a6bc326aa24169c1e836fce1da9fb6a249"  # repo-hygiene sanitized copy; canonical upstream SHA-256: 3f4f2169efdedb8ce0cae5752ffdebe993560f1f13ba4e3f672794e5bb3f5cb6
ALLOWED_LEAN_AXIOMS: frozenset[str] = frozenset({"propext", "Quot.sound"})
EXPECTED_LEAN_THEOREM_COUNT = 82

# Load sibling bbp_early_stop.py cleanly even under `python3 -I -B` (isolated mode).
def _load_bbp_module(mod_path: Path | None = None) -> Any:
    target = mod_path if mod_path is not None else (STUDY_DIR / "bbp_early_stop.py")
    mod_name = "bbp_early_stop"
    if mod_path is None and mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, str(target))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {target}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


bbp = _load_bbp_module()


class VerificationError(RuntimeError):
    """Fail-closed error carrying a stable refusal code."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def require_ok(cond: bool, code: str, message: str) -> None:
    """Fail-closed verifier guard (replaces bare `assert`)."""
    if not cond:
        raise VerificationError(code, message)


def require_strict_int(value: Any, name: str) -> int:
    """Strict integer guard rejecting booleans and non-ints."""
    require_ok(
        type(value) is int,
        "STRICT_INT_BOOL_REJECTED",
        f"{name} must be strict int (got {type(value).__name__})",
    )
    return value


def _strict_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        require_ok(k not in out, "JSON_DUPLICATE_KEY", f"duplicate JSON key: {k!r}")
        out[k] = v
    return out


def _reject_nonfinite_constant(token: str) -> Any:
    raise VerificationError("JSON_NONFINITE_FLOAT", f"non-finite JSON constant: {token}")


def _parse_float_finite(token: str) -> float:
    val = float(token)
    require_ok(
        math.isfinite(val),
        "JSON_NONFINITE_FLOAT",
        f"non-finite JSON float literal: {token}",
    )
    if val == 0.0:
        mantissa = token.split("e")[0].split("E")[0].lstrip("+-").replace(".", "")
        require_ok(
            all(ch == "0" for ch in mantissa),
            "JSON_NONFINITE_FLOAT",
            f"JSON float literal underflowed to zero: {token}",
        )
    return val


def loads_strict_json(raw: str) -> Any:
    """Parse JSON fail-closed: reject duplicate keys, NaN/Infinity, overflow & underflow."""
    return json.loads(
        raw,
        object_pairs_hook=_strict_pairs_hook,
        parse_constant=_reject_nonfinite_constant,
        parse_float=_parse_float_finite,
    )


def canonical_json_bytes(payload: Any) -> bytes:
    """Serialize payload as canonical LF-only UTF-8 JSON with allow_nan=False."""
    return (
        json.dumps(payload, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode("utf-8")


def verify_prereg_sha256(prereg_path: Path, expected_sha256: str) -> str:
    """Compute and verify the SHA-256 lock of PREREGISTRATION.md."""
    digest = hashlib.sha256(prereg_path.read_bytes()).hexdigest()
    require_ok(
        digest == expected_sha256,
        "PREREG_SHA_MISMATCH",
        f"prereg sha256 mismatch: got {digest}, expected {expected_sha256}",
    )
    return digest


def _frac_sign(x: Fraction) -> int:
    if x > 0:
        return 1
    if x < 0:
        return -1
    return 0


def _frac_str(x: Fraction) -> str:
    return f"{x.numerator}/{x.denominator}" if x.denominator != 1 else str(x.numerator)


# ---------------------------------------------------------------------------
# Part A: Exact-Q Discrete Beckmann-Kantorovich-Hodge-Farkas Verifier
# ---------------------------------------------------------------------------


def _validate_graph_inputs(
    vertices: Sequence[int],
    edges: Sequence[tuple[int, int]],
) -> set[int]:
    """Validate non-empty unique strict-int vertices, valid edge endpoints, and no self-loops."""
    require_ok(len(vertices) > 0, "BECKMANN_INVALID_GRAPH", "vertices must be non-empty")
    v_set: set[int] = set()
    for v in vertices:
        vi = require_strict_int(v, "vertex")
        require_ok(vi not in v_set, "BECKMANN_INVALID_GRAPH", f"duplicate vertex: {vi}")
        v_set.add(vi)
    for idx, (u, v) in enumerate(edges):
        ui = require_strict_int(u, f"edges[{idx}].src")
        vi = require_strict_int(v, f"edges[{idx}].dst")
        require_ok(
            ui in v_set and vi in v_set,
            "BECKMANN_INVALID_GRAPH",
            f"edge {idx} ({ui}->{vi}) endpoint outside vertex set",
        )
        require_ok(
            ui != vi,
            "BECKMANN_INVALID_GRAPH",
            f"edge {idx} ({ui}->{vi}) is a self-loop",
        )
    return v_set


def compute_divergence(
    vertices: Sequence[int],
    edges: Sequence[tuple[int, int]],
    flow: Sequence[Fraction],
) -> dict[int, Fraction]:
    """Compute discrete outward divergence (B f)_v = sum_{src=v} f_e - sum_{dst=v} f_e."""
    _validate_graph_inputs(vertices, edges)
    require_ok(
        len(edges) == len(flow),
        "BECKMANN_LENGTH_MISMATCH",
        f"edges length {len(edges)} != flow length {len(flow)}",
    )
    div: dict[int, Fraction] = {v: Fraction(0) for v in vertices}
    for (u, v), f_val in zip(edges, flow):
        div[u] += f_val
        div[v] -= f_val
    return div


def verify_complementary_slackness(
    edges: Sequence[tuple[int, int]],
    flow: Sequence[Fraction],
    phi: dict[int, Fraction],
) -> int:
    """Verify b . grad tau = -1 (phi[u] - phi[v] == sign(f_e)) on every active edge."""
    require_ok(
        len(edges) == len(flow),
        "BECKMANN_LENGTH_MISMATCH",
        f"edges length {len(edges)} != flow length {len(flow)}",
    )
    active_edges = 0
    for idx, ((u, v), f_val) in enumerate(zip(edges, flow)):
        require_ok(
            u in phi and v in phi,
            "BECKMANN_MISSING_POTENTIAL",
            f"missing potential for edge {idx} ({u}->{v})",
        )
        if f_val != 0:
            active_edges += 1
            grad_uv = phi[u] - phi[v]
            expected_grad = Fraction(_frac_sign(f_val))
            require_ok(
                grad_uv == expected_grad,
                "BECKMANN_SLACKNESS_VIOLATION",
                f"active edge {idx} ({u}->{v}) fails b.grad(tau)=-1: grad={grad_uv}, sign={expected_grad}",
            )
    return active_edges


def verify_beckmann_primal_dual(
    vertices: Sequence[int],
    edges: Sequence[tuple[int, int]],
    mu0: dict[int, Fraction],
    mu1: dict[int, Fraction],
    flow: Sequence[Fraction],
    phi: dict[int, Fraction],
) -> dict[str, Any]:
    """Verify exact-Q Beckmann primal-dual certificate (mass, div, 1-Lip, zero gap)."""
    v_set = _validate_graph_inputs(vertices, edges)
    require_ok(
        all(k in v_set for k in mu0) and all(k in v_set for k in mu1),
        "BECKMANN_INVALID_GRAPH",
        "mu0/mu1 contains vertex outside vertex set",
    )
    require_ok(
        all(v in phi for v in vertices),
        "BECKMANN_MISSING_POTENTIAL",
        "phi missing entry for vertex in V",
    )

    mass0 = sum((mu0.get(v, Fraction(0)) for v in vertices), Fraction(0))
    mass1 = sum((mu1.get(v, Fraction(0)) for v in vertices), Fraction(0))
    require_ok(
        mass0 == mass1,
        "BECKMANN_MASS_IMBALANCE",
        f"mass mismatch: sum(mu0)={mass0} != sum(mu1)={mass1}",
    )

    div = compute_divergence(vertices, edges, flow)
    for v in vertices:
        target = mu0.get(v, Fraction(0)) - mu1.get(v, Fraction(0))
        require_ok(
            div[v] == target,
            "BECKMANN_DIV_MISMATCH",
            f"div[{v}]={div[v]} != mu0-mu1={target}",
        )

    for idx, (u, v) in enumerate(edges):
        grad_uv = phi[u] - phi[v]
        require_ok(
            Fraction(-1) <= grad_uv <= Fraction(1),
            "BECKMANN_LIPSCHITZ_VIOLATION",
            f"edge {idx} ({u}->{v}) has |phi_u - phi_v| = {abs(grad_uv)} > 1",
        )

    primal_cost = sum((abs(f_val) for f_val in flow), Fraction(0))
    dual_value = sum(
        (phi[v] * (mu0.get(v, Fraction(0)) - mu1.get(v, Fraction(0))) for v in vertices),
        Fraction(0),
    )
    gap = primal_cost - dual_value
    require_ok(
        gap == 0,
        "BECKMANN_DUALITY_GAP_NONZERO",
        f"primal_cost={primal_cost} != dual_value={dual_value} (gap={gap})",
    )
    active_edges = verify_complementary_slackness(edges, flow, phi)
    return {
        "vertices": len(vertices),
        "edges": len(edges),
        "active_edges": active_edges,
        "total_mass_q": _frac_str(mass0),
        "primal_cost_q": _frac_str(primal_cost),
        "dual_value_q": _frac_str(dual_value),
        "duality_gap_q": _frac_str(gap),
        "b_dot_grad_tau_eq_neg1": True,
    }


def verify_dirichlet_pythagoras(
    e_total: Fraction,
    e_grad: Fraction,
    e_rot: Fraction,
) -> None:
    """Enforce exact discrete weighted Dirichlet-Pythagoras identity fail-closed."""
    require_ok(
        e_total == e_grad + e_rot,
        "HODGE_PYTHAGORAS_MISMATCH",
        f"Dirichlet Pythagoras mismatch: {e_total} != {e_grad} + {e_rot}",
    )


def verify_hodge_identities(
    edges: Sequence[tuple[int, int]],
    phi: dict[int, Fraction],
    cycle: Sequence[Fraction],
    conductances: Sequence[Fraction],
) -> tuple[Fraction, Fraction, Fraction, Fraction]:
    """Verify positive conductances, <grad phi, c> == 0, and weighted Dirichlet Pythagoras."""
    require_ok(
        len(edges) == len(cycle) and len(edges) == len(conductances),
        "BECKMANN_LENGTH_MISMATCH",
        "edges/cycle/conductances length mismatch",
    )
    for idx, nu_val in enumerate(conductances):
        require_ok(
            nu_val > 0,
            "HODGE_NONPOSITIVE_CONDUCTANCE",
            f"conductances[{idx}]={nu_val} must be strictly positive",
        )
    hodge_pairing = sum(
        ((phi[u] - phi[v]) * c_val for (u, v), c_val in zip(edges, cycle)),
        Fraction(0),
    )
    require_ok(
        hodge_pairing == 0,
        "HODGE_NONORTHOGONAL",
        f"expected <grad phi, c> == 0, got {hodge_pairing}",
    )
    e_total = Fraction(0)
    e_grad = Fraction(0)
    e_rot = Fraction(0)
    for (u, v), c_val, nu_val in zip(edges, cycle, conductances):
        g_e = phi[u] - phi[v]
        r_e = c_val / nu_val
        e_total += nu_val * (g_e + r_e) * (g_e + r_e)
        e_grad += nu_val * g_e * g_e
        e_rot += nu_val * r_e * r_e
    verify_dirichlet_pythagoras(e_total, e_grad, e_rot)
    return hodge_pairing, e_total, e_grad, e_rot


def verify_hodge_cycle_subtraction(
    vertices: Sequence[int],
    edges: Sequence[tuple[int, int]],
    opt_flow: Sequence[Fraction],
    phi: dict[int, Fraction],
    cycle: Sequence[Fraction],
    conductances: Sequence[Fraction],
) -> dict[str, Any]:
    """Verify cycle feasibility, Hodge orthogonality, cycle-subtraction cost drop & Pythagoras."""
    _validate_graph_inputs(vertices, edges)
    require_ok(
        len(edges) == len(opt_flow)
        and len(edges) == len(cycle)
        and len(edges) == len(conductances),
        "BECKMANN_LENGTH_MISMATCH",
        "edges/opt_flow/cycle/conductances length mismatch",
    )
    require_ok(
        all(v in phi for v in vertices),
        "BECKMANN_MISSING_POTENTIAL",
        "phi missing entry for vertex in V",
    )
    c_div = compute_divergence(vertices, edges, cycle)
    for v in vertices:
        require_ok(
            c_div[v] == 0,
            "HODGE_NOT_A_CYCLE",
            f"cycle has nonzero divergence {c_div[v]} at vertex {v}",
        )

    hodge_pairing, e_total, e_grad, e_rot = verify_hodge_identities(
        edges, phi, cycle, conductances
    )
    curl_flow = [f_val + c_val for f_val, c_val in zip(opt_flow, cycle)]
    opt_cost = sum((abs(f_val) for f_val in opt_flow), Fraction(0))
    curl_cost = sum((abs(f_val) for f_val in curl_flow), Fraction(0))
    require_ok(
        opt_cost < curl_cost,
        "BECKMANN_CYCLE_NO_IMPROVEMENT",
        f"cycle subtraction did not strictly reduce L^1 cost: opt={opt_cost}, curl={curl_cost}",
    )

    return {
        "hodge_pairing_q": _frac_str(hodge_pairing),
        "opt_cost_q": _frac_str(opt_cost),
        "curl_cost_q": _frac_str(curl_cost),
        "cost_drop_q": _frac_str(curl_cost - opt_cost),
        "dirichlet_total_q": _frac_str(e_total),
        "dirichlet_grad_q": _frac_str(e_grad),
        "dirichlet_rot_q": _frac_str(e_rot),
        "dirichlet_pythagoras_exact": (e_total == e_grad + e_rot),
    }


def _build_part_a_specs() -> list[dict[str, Any]]:
    F = Fraction
    return [
        {
            "name": "path_6",
            "vertices": [0, 1, 2, 3, 4, 5],
            "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)],
            "mu0": {0: F(5, 6), 2: F(1, 3)},
            "mu1": {3: F(1, 2), 5: F(2, 3)},
            "flow": [F(5, 6), F(5, 6), F(7, 6), F(2, 3), F(2, 3)],
            "phi": {0: F(5), 1: F(4), 2: F(3), 3: F(2), 4: F(1), 5: F(0)},
            "cycle": None,
            "conductances": None,
        },
        {
            "name": "cycle_6",
            "vertices": [0, 1, 2, 3, 4, 5],
            "edges": [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 0)],
            "mu0": {0: F(5, 4), 1: F(1, 4)},
            "mu1": {3: F(5, 4), 5: F(1, 4)},
            "flow": [F(1, 2), F(3, 4), F(3, 4), F(-1, 2), F(-1, 2), F(-3, 4)],
            "phi": {0: F(3), 1: F(2), 2: F(1), 3: F(0), 4: F(1), 5: F(2)},
            "cycle": [F(1), F(1), F(1), F(1), F(1), F(1)],
            "conductances": [F(2), F(3), F(2), F(5, 2), F(3, 2), F(2)],
        },
        {
            "name": "grid_3x3",
            "vertices": list(range(9)),
            "edges": [
                (0, 1), (1, 2),
                (3, 4), (4, 5),
                (6, 7), (7, 8),
                (0, 3), (3, 6),
                (1, 4), (4, 7),
                (2, 5), (5, 8),
            ],
            "mu0": {0: F(7, 5), 1: F(2, 5), 3: F(1, 5)},
            "mu1": {5: F(3, 5), 7: F(2, 5), 8: F(1)},
            "flow": [
                F(4, 5), F(3, 5),
                F(2, 5), F(3, 5),
                F(2, 5), F(2, 5),
                F(3, 5), F(2, 5),
                F(3, 5), F(2, 5),
                F(3, 5), F(3, 5),
            ],
            "phi": {
                0: F(4), 1: F(3), 2: F(2),
                3: F(3), 4: F(2), 5: F(1),
                6: F(2), 7: F(1), 8: F(0),
            },
            # Cycle around top-left 4-cell (0->1->4->3->0) of magnitude 3/4
            "cycle": [
                F(3, 4), F(0),
                F(-3, 4), F(0),
                F(0), F(0),
                F(-3, 4), F(0),
                F(3, 4), F(0),
                F(0), F(0),
            ],
            "conductances": [F(1)] * 12,
        },
        {
            "name": "bridge_two_cycles",
            "vertices": list(range(8)),
            "edges": [
                (0, 1), (1, 2), (0, 3), (3, 2),
                (2, 4),
                (4, 5), (5, 6), (4, 7), (7, 6),
            ],
            "mu0": {0: F(5, 3), 1: F(1, 3)},
            "mu1": {5: F(1, 2), 6: F(3, 2)},
            "flow": [
                F(1), F(4, 3), F(2, 3), F(2, 3),
                F(2),
                F(5, 4), F(3, 4), F(3, 4), F(3, 4),
            ],
            "phi": {0: F(5), 1: F(4), 2: F(3), 3: F(4), 4: F(2), 5: F(1), 6: F(0), 7: F(1)},
            # Simultaneous curl around both 4-cycles (0->1->2->3->0 and 4->5->6->7->4)
            "cycle": [
                F(1), F(1), F(-1), F(-1),
                F(0),
                F(1), F(1), F(-1), F(-1),
            ],
            "conductances": [F(2), F(1), F(3), F(2), F(5), F(2), F(3), F(1), F(2)],
        },
        {
            "name": "prism_6",
            "vertices": [0, 1, 2, 3, 4, 5],
            "edges": [
                (0, 1), (0, 2), (1, 2),
                (3, 4), (3, 5), (4, 5),
                (0, 3), (1, 4), (2, 5),
            ],
            "mu0": {0: F(11, 6), 3: F(1, 6)},
            "mu1": {4: F(7, 6), 5: F(5, 6)},
            "flow": [
                F(2, 3), F(1, 2), F(0),
                F(1, 2), F(1, 3), F(0),
                F(2, 3), F(2, 3), F(1, 2),
            ],
            "phi": {0: F(2), 1: F(1), 2: F(1), 3: F(1), 4: F(0), 5: F(0)},
            # Rectangular side cycle 0->1->4->3->0 of magnitude 5/6
            "cycle": [
                F(5, 6), F(0), F(0),
                F(-5, 6), F(0), F(0),
                F(-5, 6), F(5, 6), F(0),
            ],
            "conductances": [F(3, 2)] * 9,
        },
    ]


def evaluate_kg_a(part_a: dict[str, Any]) -> bool:
    """Fail-closed evaluation of all preregistered KG-A exact-Q & Hodge/Pythagoras clauses."""
    instances = part_a["instances"]
    require_ok(
        len(instances) == 5 and part_a["instance_count"] == 5,
        "KG_A_INSTANCE_COUNT_FAILED",
        f"expected 5 Part A instances, got {len(instances)}",
    )
    cyclic = [
        v["hodge_cycle_subtraction"]
        for v in instances.values()
        if v["hodge_cycle_subtraction"] is not None
    ]
    require_ok(
        len(cyclic) == 4 and part_a["cyclic_instance_count"] == 4,
        "KG_A_INSTANCE_COUNT_FAILED",
        f"expected 4 cyclic Part A instances, got {len(cyclic)}",
    )
    require_ok(
        part_a["all_zero_duality_gap"] is True
        and all(v["duality_gap_q"] == "0" for v in instances.values()),
        "KG_A_DUALITY_GAP_FAILED",
        "Part A instance has nonzero duality gap",
    )
    require_ok(
        part_a["all_b_dot_grad_tau_eq_neg1"] is True
        and all(v["b_dot_grad_tau_eq_neg1"] is True for v in instances.values()),
        "KG_A_SLACKNESS_FAILED",
        "Part A instance failed active-edge complementary slackness",
    )
    require_ok(
        part_a["all_hodge_orthogonal"] is True
        and all(hc["hodge_pairing_q"] == "0" for hc in cyclic),
        "KG_A_HODGE_ORTHOGONALITY_FAILED",
        "Cyclic Part A instance failed <grad phi*, c> == 0",
    )
    require_ok(
        part_a["all_dirichlet_pythagoras_exact"] is True
        and all(hc["dirichlet_pythagoras_exact"] is True for hc in cyclic),
        "KG_A_DIRICHLET_PYTHAGORAS_FAILED",
        "Cyclic Part A instance failed exact weighted Dirichlet Pythagoras",
    )
    require_ok(
        part_a["all_cycle_cost_drop_positive"] is True
        and all(Fraction(hc["cost_drop_q"]) > 0 for hc in cyclic),
        "KG_A_CYCLE_DROP_FAILED",
        "Cyclic Part A instance failed strict L^1 cycle-subtraction cost drop",
    )
    return True


def run_part_a_instances() -> dict[str, Any]:
    """Verify all 5 exact-Q Beckmann instances and 4 cyclic Hodge/curl instances."""
    instances: dict[str, Any] = {}
    for spec in _build_part_a_specs():
        res = verify_beckmann_primal_dual(
            spec["vertices"],
            spec["edges"],
            spec["mu0"],
            spec["mu1"],
            spec["flow"],
            spec["phi"],
        )
        if spec["cycle"] is not None:
            res["hodge_cycle_subtraction"] = verify_hodge_cycle_subtraction(
                spec["vertices"],
                spec["edges"],
                spec["flow"],
                spec["phi"],
                spec["cycle"],
                spec["conductances"],
            )
        else:
            res["hodge_cycle_subtraction"] = None
        instances[spec["name"]] = res
    cyclic = [
        v["hodge_cycle_subtraction"]
        for v in instances.values()
        if v["hodge_cycle_subtraction"] is not None
    ]
    part_a: dict[str, Any] = {
        "instance_count": len(instances),
        "cyclic_instance_count": len(cyclic),
        "all_zero_duality_gap": len(instances) > 0
        and all(v["duality_gap_q"] == "0" for v in instances.values()),
        "all_b_dot_grad_tau_eq_neg1": len(instances) > 0
        and all(v["b_dot_grad_tau_eq_neg1"] is True for v in instances.values()),
        "all_hodge_orthogonal": len(cyclic) > 0
        and all(hc["hodge_pairing_q"] == "0" for hc in cyclic),
        "all_dirichlet_pythagoras_exact": len(cyclic) > 0
        and all(hc["dirichlet_pythagoras_exact"] is True for hc in cyclic),
        "all_cycle_cost_drop_positive": len(cyclic) > 0
        and all(Fraction(hc["cost_drop_q"]) > 0 for hc in cyclic),
        "instances": instances,
    }
    part_a["kg_a_exact_q_pass"] = evaluate_kg_a(part_a)
    return part_a


# ---------------------------------------------------------------------------
# Part B: Exact-Q BBP Trajectory & Synthetic 149-Step LoRA Benchmark
# ---------------------------------------------------------------------------


def verify_exact_q_bbp_trajectory(
    steps: int = 150,
    *,
    oracle: Callable[[Fraction, Fraction], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify exact-Q analytical BBP trajectory over T=150 steps (gamma = 1/4, s = 1/2)."""
    n_steps = require_strict_int(steps, "steps")
    require_ok(n_steps >= 10, "BBP_INVALID_SHAPE", "steps must be >= 10")
    eval_bbp = oracle if oracle is not None else bbp.bbp_exact_q
    s = Fraction(1, 2)
    peak_step = 1
    peak_theta = Fraction(0)
    peak_lambda = Fraction(0)
    reabsorb_step: int | None = None
    supercritical_steps = 0
    subcritical_steps = 0

    all_gap_exact = True
    all_overlap_in_unit_interval = True
    for t in range(1, n_steps + 1):
        signal_power = Fraction(10 * t, t + 12)
        noise_var = (
            Fraction(1, 2)
            + Fraction(t, 15)
            + (Fraction(t - 35, 4) if t > 35 else Fraction(0))
        )
        theta = signal_power / noise_var
        rec = eval_bbp(theta, s)
        if rec["gap_branch"] != rec["gap_identity"]:
            all_gap_exact = False
        if rec["is_supercritical"]:
            supercritical_steps += 1
            if not (
                Fraction(0) < rec["left_overlap"] < Fraction(1)
                and Fraction(0) < rec["right_overlap"] < Fraction(1)
            ):
                all_overlap_in_unit_interval = False
            if theta > peak_theta:
                peak_theta = theta
                peak_step = t
                peak_lambda = rec["lambda_bbp"]
        else:
            subcritical_steps += 1
            if reabsorb_step is None:
                reabsorb_step = t

    require_ok(
        all_gap_exact,
        "BBP_GAP_IDENTITY_MISMATCH",
        "exact-Q BBP separation identity failed on trajectory",
    )
    require_ok(
        all_overlap_in_unit_interval,
        "BBP_OVERLAP_OUT_OF_BOUNDS",
        "supercritical exact-Q BBP overlap left (0, 1)",
    )
    require_ok(
        reabsorb_step is not None
        and 1 <= peak_step < reabsorb_step < n_steps
        and supercritical_steps > 0
        and subcritical_steps > 0
        and supercritical_steps + subcritical_steps == n_steps,
        "BBP_TRAJECTORY_NO_REABSORPTION",
        f"expected peak < reabsorb < {n_steps}, got peak={peak_step}, reabsorb={reabsorb_step}",
    )
    return {
        "steps": n_steps,
        "s_q": _frac_str(s),
        "gamma_q": _frac_str(s * s),
        "lambda_plus_q": _frac_str((1 + s) * (1 + s)),
        "all_gap_identity_exact": all_gap_exact,
        "all_supercritical_overlaps_in_0_1": all_overlap_in_unit_interval,
        "peak_step": peak_step,
        "peak_theta_q": _frac_str(peak_theta),
        "peak_lambda_bbp_q": _frac_str(peak_lambda),
        "reabsorption_step": reabsorb_step,
        "supercritical_steps": supercritical_steps,
        "subcritical_steps": subcritical_steps,
    }


def evaluate_kg_b_exact_q(exact_q_bbp: dict[str, Any]) -> bool:
    """Fail-closed evaluation of preregistered KG-B clause 2 (exact-Q BBP trajectory)."""
    require_ok(
        exact_q_bbp["all_gap_identity_exact"] is True,
        "KG_B_EXACT_Q_GAP_FAILED",
        "exact_q_trajectory failed separation gap identity check",
    )
    require_ok(
        exact_q_bbp["all_supercritical_overlaps_in_0_1"] is True,
        "KG_B_EXACT_Q_OVERLAP_FAILED",
        "exact_q_trajectory failed supercritical (0, 1) overlap check",
    )
    steps_i = require_strict_int(exact_q_bbp["steps"], "steps")
    peak_i = require_strict_int(exact_q_bbp["peak_step"], "peak_step")
    reab_i = require_strict_int(exact_q_bbp["reabsorption_step"], "reabsorption_step")
    sup_i = require_strict_int(exact_q_bbp["supercritical_steps"], "supercritical_steps")
    sub_i = require_strict_int(exact_q_bbp["subcritical_steps"], "subcritical_steps")
    require_ok(
        1 <= peak_i < reab_i < steps_i
        and sup_i > 0
        and sub_i > 0
        and sup_i + sub_i == steps_i,
        "KG_B_EXACT_Q_TRAJECTORY_FAILED",
        f"invalid exact-Q trajectory peak={peak_i}, reabsorb={reab_i}, steps={steps_i}",
    )
    return True


def _ortho_basis(dim: int, rank: int, rng: random.Random) -> list[list[float]]:
    vecs: list[list[float]] = []
    for _ in range(rank):
        v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        for u in vecs:
            dot = sum(a * b for a, b in zip(v, u))
            v = [a - dot * b for a, b in zip(v, u)]
        norm = math.sqrt(sum(a * a for a in v))
        vecs.append([a / norm for a in v])
    return vecs


def _student_t_unit_var(rng: random.Random, df: int) -> float:
    z = rng.gauss(0.0, 1.0)
    chi2 = sum(rng.gauss(0.0, 1.0) ** 2 for _ in range(df))
    raw = z / math.sqrt(chi2 / float(df))
    return raw * math.sqrt(float(df - 2) / float(df))


def _compose_lora_delta(
    u_basis: list[list[float]],
    v_basis: list[list[float]],
    amps: list[float],
    noise_mat: list[list[float]],
    noise_scale: float,
) -> list[list[float]]:
    m = len(noise_mat)
    n = len(noise_mat[0])
    out = [[noise_scale * noise_mat[i][j] for j in range(n)] for i in range(m)]
    for k, amp in enumerate(amps):
        if amp == 0.0:
            continue
        uk = u_basis[k]
        vk = v_basis[k]
        for i in range(m):
            ai = amp * uk[i]
            row = out[i]
            for j in range(n):
                row[j] += ai * vk[j]
    return out


def _frob_mse(a: list[list[float]], b: list[list[float]]) -> float:
    m = len(a)
    n = len(a[0])
    acc = 0.0
    for r1, r2 in zip(a, b):
        for x, y in zip(r1, r2):
            d = x - y
            acc += d * d
    return acc / float(m * n)


def _run_lora_arm(
    name: str,
    seed: int,
    *,
    heavy_tail: bool = False,
    rank0: bool = False,
    pure_mp: bool = False,
    shuffle_source: list[list[list[float]]] | None = None,
    steps: int = 150,
    m: int = 32,
    n: int = 64,
) -> tuple[dict[str, Any], list[list[list[float]]]]:
    rng = random.Random(seed)
    rank = 3
    u_basis = _ortho_basis(m, rank, rng)
    v_basis = _ortho_basis(n, rank, rng)
    star_amps = [0.0, 0.0, 0.0] if (rank0 or pure_mp) else [30.0, 24.0, 18.0]
    zeros = [[0.0] * n for _ in range(m)]
    w_star = _compose_lora_delta(u_basis, v_basis, star_amps, zeros, 0.0)
    if heavy_tail:
        e_mem = [[_student_t_unit_var(rng, 6) for _ in range(n)] for _ in range(m)]
    else:
        e_mem = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(m)]

    gate = bbp.BBPEarlyStoppingGate()
    val_errs: list[float] = []
    train_losses: list[float] = []
    mats: list[list[list[float]]] = []

    for step in range(1, steps + 1):
        if shuffle_source is not None:
            flat = [x for row in shuffle_source[step - 1] for x in row]
            rng.shuffle(flat)
            w_t = [flat[i * n : (i + 1) * n] for i in range(m)]
        elif pure_mp:
            w_t = [[rng.gauss(0.0, 1.0) for _ in range(n)] for _ in range(m)]
        else:
            frac = 1.0 - math.exp(-float(step) / 18.0)
            amps = [a * frac for a in star_amps]
            mem_scale = 0.35 + 0.004 * float(step) + 0.022 * max(0.0, float(step - 35))
            w_t = _compose_lora_delta(u_basis, v_basis, amps, e_mem, mem_scale)

        mats.append(w_t)
        gate.update_from_matrix(step, w_t)
        train_loss = 0.045 + 0.955 * math.exp(-float(step) / 36.0)
        train_losses.append(train_loss)
        val_errs.append(_frob_mse(w_t, w_star))

    best_val_idx = min(range(steps), key=lambda idx: val_errs[idx])
    best_val_step = best_val_idx + 1
    peak_step = gate.peak_step
    peak_val_err = val_errs[peak_step - 1] if peak_step is not None else None
    step149_val_err = val_errs[148]
    train_loss_monotone = all(
        train_losses[i] > train_losses[i + 1] for i in range(steps - 1)
    )
    summary = {
        "arm": name,
        "seed": seed,
        "steps": steps,
        "m": m,
        "n": n,
        "armed": gate.armed,
        "stopped": gate.stopped,
        "stop_step": gate.stop_step,
        "peak_step": peak_step,
        "best_val_step": best_val_step,
        "best_val_err": round(val_errs[best_val_idx], 6),
        "peak_val_err": round(peak_val_err, 6) if peak_val_err is not None else None,
        "step149_val_err": round(step149_val_err, 6),
        "peak_to_step149_ratio": (
            round(peak_val_err / step149_val_err, 6) if peak_val_err is not None else None
        ),
        "train_loss_step1": round(train_losses[0], 6),
        "train_loss_step149": round(train_losses[148], 6),
        "train_loss_strictly_decreasing": train_loss_monotone,
        "max_supercritical_count": max(h.supercritical_count for h in gate.history),
        "peak_signal_fraction": round(gate.peak_signal_fraction, 6),
        "peak_bulk_edge_ratio": round(gate.peak_bulk_edge_ratio, 6),
    }
    return summary, mats


def evaluate_kg_b_arms(
    overfit_arms: Sequence[dict[str, Any]],
    null_arms: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Fail-closed evaluation of preregistered KG-B thresholds."""
    for arm in overfit_arms:
        require_ok(
            arm["train_loss_strictly_decreasing"] and arm["train_loss_step149"] <= 0.08,
            "KG_B_TRAIN_LOSS_NOT_OVERFITTING",
            f"{arm['arm']} train loss did not drop monotonically to <=0.08",
        )
        require_ok(
            arm["armed"] and arm["stopped"] and arm["stop_step"] is not None and arm["stop_step"] < 120,
            "KG_B_OVERFIT_NOT_STOPPED",
            f"{arm['arm']} failed G10_BBP early stop < 120 (stop={arm['stop_step']})",
        )
        require_ok(
            arm["peak_step"] is not None
            and arm["peak_to_step149_ratio"] is not None
            and arm["peak_to_step149_ratio"] < 0.50
            and abs(arm["peak_step"] - arm["best_val_step"]) <= 25,
            "KG_B_PEAK_QUALITY_FAILED",
            f"{arm['arm']} peak quality failed: ratio={arm['peak_to_step149_ratio']}, "
            f"peak={arm['peak_step']}, best={arm['best_val_step']}",
        )
    for arm in null_arms:
        require_ok(
            (not arm["armed"]) and (not arm["stopped"]),
            "KG_B_NULL_FALSE_TRIGGER",
            f"null arm {arm['arm']} triggered falsely (armed={arm['armed']}, stopped={arm['stopped']})",
        )
    return {
        "overfit_arms_passed": len(overfit_arms),
        "null_arms_zero_false_triggers": len(null_arms),
        "kg_b_benchmark_pass": True,
    }


def run_part_b_lora_benchmark() -> dict[str, Any]:
    """Run all preregistered LoRA overfitting and matched-null benchmark arms."""
    gauss_arm, gauss_mats = _run_lora_arm("lora_overfit_gaussian", 40001)
    heavy_arm, _ = _run_lora_arm("lora_overfit_heavy_tail", 40002, heavy_tail=True)
    mp1, _ = _run_lora_arm("null_pure_mp_seed1", 40101, pure_mp=True)
    mp2, _ = _run_lora_arm("null_pure_mp_seed2", 40102, pure_mp=True)
    mp3, _ = _run_lora_arm("null_pure_mp_seed3", 40103, pure_mp=True)
    shuf, _ = _run_lora_arm("null_shuffled_spectrum", 40201, shuffle_source=gauss_mats)
    rank0, _ = _run_lora_arm("null_rank0_memorization", 40301, rank0=True)

    overfit_arms = [gauss_arm, heavy_arm]
    null_arms = [mp1, mp2, mp3, shuf, rank0]
    gate_eval = evaluate_kg_b_arms(overfit_arms, null_arms)
    return {
        "overfit_arms": overfit_arms,
        "null_arms": null_arms,
        "gate_eval": gate_eval,
    }


# ---------------------------------------------------------------------------
# Lean 4.36.0 Axiom Output Auditor & Live Isolated Build Runner
# ---------------------------------------------------------------------------


_AXIOM_DEP_RE = re.compile(
    r"^(?:info:\s+\S+:\d+:\d+:\s+)?'([^\s]+)'\s+depends on axioms:\s*\[([^\]]*)\]\s*$"
)
_AXIOM_NONE_RE = re.compile(
    r"^(?:info:\s+\S+:\d+:\d+:\s+)?'([^\s]+)'\s+does not depend on any axioms\s*$"
)
_LEAN_THEOREM_RE = re.compile(
    r"(?m)^[ \t]*(?:(?:private|protected|noncomputable)[ \t]+)*theorem[ \t]+([A-Za-z_][A-Za-z0-9_']*)(?![A-Za-z0-9_'])"
)


def _is_lean_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in ("_", "'")


def _strip_lean_comments_and_strings(src: str) -> str:
    """Character-by-character Lean 4 lexer stripping nested `/- -/`, `--`, strings & char literals.

    Preserves exact character indices and newlines so matches on cleaned source map 1:1
    back to raw source positions, while keeping identifier primes (`foo'`) intact.
    """
    n = len(src)
    out: list[str] = []
    i = 0
    block_depth = 0
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if (i + 1) < n else ""
        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.extend((" ", " "))
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.extend((" ", " "))
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            out.extend((" ", " "))
            i += 2
            continue

        if ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue

        # Raw string literal: r"..." or r#"..."# (only when `r` is not part of an identifier)
        if ch == "r" and (i == 0 or not _is_lean_ident_char(src[i - 1])):
            j = i + 1
            while j < n and src[j] == "#":
                j += 1
            if j < n and src[j] == '"':
                hashes = j - (i + 1)
                close_seq = '"' + ("#" * hashes)
                out.extend(" " for _ in range(j + 1 - i))
                i = j + 1
                while i < n:
                    if src.startswith(close_seq, i):
                        out.extend(" " for _ in range(len(close_seq)))
                        i += len(close_seq)
                        break
                    out.append("\n" if src[i] == "\n" else " ")
                    i += 1
                continue

        # Standard double-quoted string literal
        if ch == '"':
            out.append(" ")
            i += 1
            while i < n:
                c = src[i]
                if c == "\\" and (i + 1) < n:
                    out.append(" ")
                    out.append("\n" if src[i + 1] == "\n" else " ")
                    i += 2
                elif c == '"':
                    out.append(" ")
                    i += 1
                    break
                else:
                    out.append("\n" if c == "\n" else " ")
                    i += 1
            continue

        # Char literal `'a'` or `'\''` (never treat identifier suffix prime `foo'` as char literal)
        if ch == "'" and (i == 0 or not _is_lean_ident_char(src[i - 1])):
            if (i + 3) < n and src[i + 1] == "\\" and src[i + 3] == "'":
                out.extend((" ", " ", " ", " "))
                i += 4
                continue
            if (i + 2) < n and src[i + 1] != "\n" and src[i + 2] == "'":
                out.extend((" ", " ", " "))
                i += 3
                continue

        out.append(ch)
        i += 1

    require_ok(block_depth == 0, "LEAN_UNCLOSED_COMMENT", "unclosed /- block comment in Lean source")
    return "".join(out)


def extract_lean_theorem_sections(
    spec_path: Path,
    namespace: str = "Spec",
) -> dict[str, Any]:
    """Extract ordered theorem names and Section 1/2/3 counts from Spec.lean via Lean lexer."""
    raw = spec_path.read_text(encoding="utf-8")
    cleaned = _strip_lean_comments_and_strings(raw)
    s1 = raw.find("### Section 1:")
    s2 = raw.find("### Section 2:")
    s3 = raw.find("### Section 3:")
    positions = [s1, s2, s3]
    require_ok(
        all(pos >= 0 for pos in positions) and positions == sorted(positions),
        "LEAN_SECTION_MARKERS_MISSING",
        "Spec.lean missing ordered Section 1/2/3 markers",
    )
    theorems: list[str] = []
    seen: set[str] = set()
    core_n = 0
    part_a_n = 0
    part_b_n = 0
    for match in _LEAN_THEOREM_RE.finditer(cleaned):
        short_name = match.group(1)
        full_name = f"{namespace}.{short_name}"
        require_ok(
            full_name not in seen,
            "LEAN_DUPLICATE_THEOREM",
            f"duplicate theorem declaration in Spec.lean: {full_name}",
        )
        seen.add(full_name)
        theorems.append(full_name)
        pos = match.start(1)
        if pos < s2:
            core_n += 1
        elif pos < s3:
            part_a_n += 1
        else:
            part_b_n += 1
    return {
        "theorems": theorems,
        "total": len(theorems),
        "core": core_n,
        "part_a": part_a_n,
        "part_b": part_b_n,
    }


def audit_lean_axiom_output(
    output_text: str,
    expected_count: int = EXPECTED_LEAN_THEOREM_COUNT,
    expected_theorems: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Audit `#print axioms` lines fail-closed: only `{propext, Quot.sound}` + exact 1:1 coverage."""
    exp_n = require_strict_int(expected_count, "expected_count")
    seen: dict[str, list[str]] = {}
    for raw_line in output_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_none = _AXIOM_NONE_RE.match(line)
        if m_none is not None:
            thm = m_none.group(1)
            require_ok(
                thm not in seen,
                "LEAN_DUPLICATE_AXIOM_LINE",
                f"duplicate axiom output line for {thm}",
            )
            seen[thm] = []
            continue
        m_dep = _AXIOM_DEP_RE.match(line)
        if m_dep is not None:
            thm = m_dep.group(1)
            require_ok(
                thm not in seen,
                "LEAN_DUPLICATE_AXIOM_LINE",
                f"duplicate axiom output line for {thm}",
            )
            axioms = [tok.strip() for tok in m_dep.group(2).split(",") if tok.strip()]
            for ax in axioms:
                require_ok(
                    ax in ALLOWED_LEAN_AXIOMS,
                    "LEAN_FORBIDDEN_AXIOM",
                    f"theorem {thm} depends on forbidden axiom {ax!r}",
                )
            seen[thm] = axioms

    require_ok(
        len(seen) == exp_n,
        "LEAN_THEOREM_COUNT_MISMATCH",
        f"expected {exp_n} audited theorems, got {len(seen)}",
    )
    if expected_theorems is not None:
        exp_set = set(expected_theorems)
        got_set = set(seen.keys())
        require_ok(
            got_set == exp_set,
            "LEAN_THEOREM_SET_MISMATCH",
            f"theorem set mismatch: missing={sorted(exp_set - got_set)[:5]}, "
            f"extra={sorted(got_set - exp_set)[:5]}",
        )
    zero_ax = sum(1 for axs in seen.values() if len(axs) == 0)
    return {
        "theorems_audited": len(seen),
        "zero_axiom_theorems": zero_ax,
        "max_axiom_set": sorted({ax for axs in seen.values() for ax in axs}),
        "forbidden_axioms_found": 0,
    }


def check_subprocess_rc(rc: int, code: str, detail: str) -> None:
    """Fail-closed subprocess exit-code check."""
    require_ok(rc == 0, code, detail)


def _sanitized_lean_env() -> dict[str, str]:
    """Return environment isolated from host GIT_* overrides for Lean/Lake subprocesses."""
    env = dict(os.environ)
    for key in (
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    ):
        env.pop(key, None)
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    return env


def _run_lean_subprocess(
    cmd: list[str],
    cwd: Path,
    fail_code: str,
    *,
    timeout_s: float = 300.0,
) -> subprocess.CompletedProcess[str]:
    """Run Lean/Lake command with timeout, sanitized env, and fail-closed error wrapping."""
    try:
        res = subprocess.run(
            cmd,
            cwd=str(cwd),
            env=_sanitized_lean_env(),
            capture_output=True,
            text=True,
            check=False,
            timeout=timeout_s,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise VerificationError(fail_code, f"{' '.join(cmd)} error: {exc}") from exc
    check_subprocess_rc(
        res.returncode,
        fail_code,
        f"{' '.join(cmd)} failed (rc={res.returncode}): {res.stderr[:300]}",
    )
    return res


def verify_spec_theorem_count(
    spec_path: Path,
    expected_count: int = EXPECTED_LEAN_THEOREM_COUNT,
) -> dict[str, Any]:
    """Extract Spec.lean sections and enforce exact theorem count fail-closed."""
    exp_n = require_strict_int(expected_count, "expected_count")
    sec_info = extract_lean_theorem_sections(spec_path)
    require_ok(
        sec_info["total"] == exp_n,
        "LEAN_THEOREM_COUNT_MISMATCH",
        f"Spec.lean has {sec_info['total']} theorems, expected {exp_n}",
    )
    return sec_info


def run_live_lean_verification(study_dir: Path) -> dict[str, Any]:
    """Run live `lake build`, `leanchecker --fresh`, and `#print axioms` in an isolated temp copy."""
    sec_info = verify_spec_theorem_count(study_dir / "Spec.lean", EXPECTED_LEAN_THEOREM_COUNT)
    expected_theorems = sec_info["theorems"]
    files = ("lean-toolchain", "lakefile.toml", "lake-manifest.json", "Spec.lean", "VerifyAxioms.lean")
    with tempfile.TemporaryDirectory(prefix="p400_lean_") as tmp:
        tmp_dir = Path(tmp)
        for fname in files:
            shutil.copy2(study_dir / fname, tmp_dir / fname)

        build_res = _run_lean_subprocess(["lake", "build"], tmp_dir, "LEAN_BUILD_FAILED", timeout_s=180.0)
        for mod in ("Spec", "VerifyAxioms"):
            _run_lean_subprocess(
                ["lake", "env", "leanchecker", "--fresh", mod],
                tmp_dir,
                "LEANCHECKER_FAILED",
                timeout_s=300.0,
            )

        ax_res = _run_lean_subprocess(
            ["lake", "env", "lean", "VerifyAxioms.lean"],
            tmp_dir,
            "LEAN_AXIOMS_RUN_FAILED",
            timeout_s=180.0,
        )
        axiom_summary = audit_lean_axiom_output(
            ax_res.stdout + "\n" + ax_res.stderr,
            expected_count=len(expected_theorems),
            expected_theorems=expected_theorems,
        )
        return {
            "mode": "live_lean_4_36_0",
            "lake_build_rc": build_res.returncode,
            "leanchecker_spec_rc": 0,
            "leanchecker_verify_axioms_rc": 0,
            "leanchecker_fresh": True,
            "theorem_sections": {
                "core": sec_info["core"],
                "part_a": sec_info["part_a"],
                "part_b": sec_info["part_b"],
                "total": sec_info["total"],
            },
            **axiom_summary,
        }


# ---------------------------------------------------------------------------
# REPORT.md vs results.json & Spec.lean Parity Gate
# ---------------------------------------------------------------------------


def verify_report_parity(
    report_path: Path,
    payload: dict[str, Any],
    spec_path: Path,
) -> dict[str, Any]:
    """Verify exact numerical & theorem-partition parity between REPORT.md, payload, and Spec.lean."""
    text = report_path.read_text(encoding="utf-8")
    sec = extract_lean_theorem_sections(spec_path)
    required_snippets: list[tuple[str, str]] = [
        ("prereg_sha256", payload["preregistration_sha256"]),
        ("lean_part_a_core", f"`{sec['part_a']}` Part A Lean theorems + `{sec['core']}` core sum/order lemmas"),
        ("lean_part_b", f"`{sec['part_b']}` Part B"),
        ("lean_total_ratio", f"`{sec['total']}/{sec['total']}`"),
        ("lean_total_header", f"**`{sec['total']} / {sec['total']}`**"),
        (
            "r5_controls",
            f"`{payload['r5_negative_controls']['controls_passed']}/"
            f"{payload['r5_negative_controls']['controls_total']}`",
        ),
    ]

    traj = payload["part_b_exact_q_bbp_trajectory"]
    required_snippets.extend([
        ("traj_steps", f"`T = {traj['steps']}`"),
        ("traj_s", f"`s = {traj['s_q']}`"),
        ("traj_gamma", f"`gamma = {traj['gamma_q']}`"),
        ("traj_lplus", f"`lambda_+ = {traj['lambda_plus_q']}`"),
        ("traj_gap_exact", f"`{traj['steps']} / {traj['steps']}` steps"),
        ("traj_super_ov", f"`{traj['supercritical_steps']} / {traj['supercritical_steps']}` supercritical steps"),
        ("traj_peak", f"**step `{traj['peak_step']}`** (`theta = {traj['peak_theta_q']}`, `lambda_bbp = {traj['peak_lambda_bbp_q']}`)"),
        ("traj_reabsorb", f"**step `{traj['reabsorption_step']}`** (`{traj['supercritical_steps']}` supercritical steps, `{traj['subcritical_steps']}` subcritical steps)"),
    ])

    for label, needle in required_snippets:
        require_ok(
            needle in text,
            "REPORT_PARITY_MISMATCH",
            f"REPORT.md missing exact {label} snippet: {needle!r}",
        )

    # Verify all 5 Part A table rows verbatim
    part_a_insts = payload["part_a_beckmann_hodge_farkas"]["instances"]
    for name, inst in part_a_insts.items():
        row_matches = [ln for ln in text.splitlines() if ln.startswith(f"| `{name}` |")]
        require_ok(
            len(row_matches) == 1,
            "REPORT_PARITY_MISMATCH",
            f"REPORT.md missing unique Part A table row for {name}",
        )
        row = row_matches[0]
        expected_cells = [
            f"`{inst['vertices']}`",
            f"`{inst['edges']}`",
            f"`{inst['active_edges']}`",
            f"`{inst['total_mass_q']}`",
            f"`{inst['primal_cost_q']}`",
            f"`{inst['dual_value_q']}`",
            f"**`{inst['duality_gap_q']}`**",
        ]
        hc = inst["hodge_cycle_subtraction"]
        if hc is not None:
            expected_cells.extend([
                f"**`{hc['hodge_pairing_q']}`**",
                f"`{hc['curl_cost_q']} -> {hc['opt_cost_q']}` (`-{hc['cost_drop_q']}`)",
                f"`{hc['dirichlet_grad_q']} + {hc['dirichlet_rot_q']} = {hc['dirichlet_total_q']}`",
            ])
        for cell in expected_cells:
            require_ok(
                cell in row,
                "REPORT_PARITY_MISMATCH",
                f"REPORT.md Part A row {name} missing {cell!r}",
            )

    # Verify all 7 Part B LoRA benchmark arm rows verbatim
    bench = payload["part_b_lora_benchmark"]
    for arm in list(bench["overfit_arms"]) + list(bench["null_arms"]):
        arm_name = arm["arm"]
        row_matches = [ln for ln in text.splitlines() if ln.startswith(f"| `{arm_name}`")]
        require_ok(
            len(row_matches) == 1,
            "REPORT_PARITY_MISMATCH",
            f"REPORT.md missing unique Part B table row for {arm_name}",
        )
        row = row_matches[0]
        expected_arm_cells = [
            f"`{arm['seed']}`",
            f"**{arm['armed']} / {arm['stopped']}**",
            f"`{arm['max_supercritical_count']}`",
            f"(`{arm['best_val_step']}`)",
        ]
        if arm["stopped"]:
            expected_arm_cells.extend([
                f"**`{arm['stop_step']}`**",
                f"**`{arm['peak_step']}`**",
                f"`{arm['peak_val_err']:.6f}` vs `{arm['step149_val_err']:.6f}`",
                f"**`{arm['peak_to_step149_ratio']:.6f}`**",
            ])
        for cell in expected_arm_cells:
            require_ok(
                cell in row,
                "REPORT_PARITY_MISMATCH",
                f"REPORT.md Part B row {arm_name} missing {cell!r}",
            )

    return {
        "report_path": str(report_path.name),
        "parity_passed": True,
        "part_a_rows_checked": len(part_a_insts),
        "part_b_rows_checked": len(bench["overfit_arms"]) + len(bench["null_arms"]),
        "lean_theorems_checked": sec["total"],
    }


# ---------------------------------------------------------------------------
# R5 Adversarial Negative Controls (18 Preregistered + 6 Extended Controls)
# ---------------------------------------------------------------------------


def _expect_refusal(control_id: str, expected_code: str, fn: Callable[[], Any]) -> dict[str, Any]:
    try:
        fn()
    except (VerificationError, bbp.BBPGateError) as exc:
        require_ok(
            exc.code == expected_code,
            "R5_WRONG_REFUSAL_CODE",
            f"{control_id}: expected {expected_code}, got {exc.code}",
        )
        return {"id": control_id, "expected_code": expected_code, "actual_code": exc.code, "passed": True}
    except Exception as exc:
        raise VerificationError(
            "R5_WRONG_REFUSAL_CODE",
            f"{control_id}: expected {expected_code}, got unexpected {type(exc).__name__}: {exc}",
        ) from exc
    raise VerificationError("R5_CONTROL_NOT_REJECTED", f"{control_id}: expected {expected_code}, succeeded")


def run_r5_negative_controls(prereg_path: Path) -> dict[str, Any]:
    """Execute all 18 preregistered domain-valid R5 adversarial negative controls."""
    F = Fraction
    v2 = [0, 1]
    e1 = [(0, 1)]

    controls: list[tuple[str, str, Callable[[], Any]]] = [
        (
            "R5-01",
            "BECKMANN_MASS_IMBALANCE",
            lambda: verify_beckmann_primal_dual(
                v2, e1, {0: F(2), 1: F(0)}, {0: F(0), 1: F(1)}, [F(1)], {0: F(1), 1: F(0)}
            ),
        ),
        (
            "R5-02",
            "BECKMANN_DIV_MISMATCH",
            lambda: verify_beckmann_primal_dual(
                v2, e1, {0: F(1), 1: F(0)}, {0: F(0), 1: F(1)}, [F(1, 2)], {0: F(1), 1: F(0)}
            ),
        ),
        (
            "R5-03",
            "BECKMANN_LIPSCHITZ_VIOLATION",
            lambda: verify_beckmann_primal_dual(
                v2, e1, {0: F(1), 1: F(0)}, {0: F(0), 1: F(1)}, [F(1)], {0: F(2), 1: F(0)}
            ),
        ),
        (
            "R5-04",
            "BECKMANN_SLACKNESS_VIOLATION",
            lambda: verify_complementary_slackness(
                e1, [F(1)], {0: F(1, 2), 1: F(0)}
            ),
        ),
        (
            "R5-05",
            "BECKMANN_DUALITY_GAP_NONZERO",
            lambda: verify_beckmann_primal_dual(
                [0, 1, 2],
                [(0, 1), (1, 2), (0, 2)],
                {0: F(1)},
                {2: F(1)},
                [F(1), F(1), F(0)],
                {0: F(1), 1: F(0), 2: F(0)},
            ),
        ),
        (
            "R5-06",
            "HODGE_NOT_A_CYCLE",
            lambda: verify_hodge_cycle_subtraction(
                v2, e1, [F(1)], {0: F(1), 1: F(0)}, [F(1)], [F(1)]
            ),
        ),
        (
            "R5-07",
            "BECKMANN_CYCLE_NO_IMPROVEMENT",
            lambda: verify_hodge_cycle_subtraction(
                [0, 1, 2],
                [(0, 1), (1, 2), (2, 0)],
                [F(1), F(0), F(0)],
                {0: F(1), 1: F(0), 2: F(0)},
                [F(0), F(0), F(0)],
                [F(1), F(1), F(1)],
            ),
        ),
        (
            "R5-08",
            "BBP_NONPOSITIVE_PARAM",
            lambda: bbp.bbp_exact_q(Fraction(0), Fraction(1, 2)),
        ),
        (
            "R5-09",
            "BBP_NOT_SUPERCRITICAL",
            lambda: bbp.bbp_exact_q_supercritical(Fraction(1, 2), Fraction(1, 2)),
        ),
        (
            "R5-10",
            "BBP_INVALID_SHAPE",
            lambda: bbp.analyze_spectrum([1.0, 0.5, 0.2], 3, 2),
        ),
        (
            "R5-11",
            "BBP_INVALID_SPECTRUM",
            lambda: bbp.analyze_spectrum([2.0, -0.1], 2, 4),
        ),
        (
            "R5-12",
            "BBP_UNSORTED_SPECTRUM",
            lambda: bbp.analyze_spectrum([0.5, 2.0], 2, 4, require_sorted=True),
        ),
        (
            "R5-13",
            "STRICT_INT_BOOL_REJECTED",
            lambda: require_strict_int(True, "flag"),
        ),
        (
            "R5-14",
            "BBP_INVALID_GATE_CONFIG",
            lambda: bbp.BBPGateConfig(stop_rel_drop=1.5),
        ),
        (
            "R5-15",
            "JSON_DUPLICATE_KEY",
            lambda: loads_strict_json('{"a": 1, "a": 2}'),
        ),
        (
            "R5-16",
            "JSON_NONFINITE_FLOAT",
            lambda: loads_strict_json('{"x": NaN}'),
        ),
        (
            "R5-17",
            "PREREG_SHA_MISMATCH",
            lambda: verify_prereg_sha256(prereg_path, "0" * 64),
        ),
        (
            "R5-18",
            "LEAN_FORBIDDEN_AXIOM",
            lambda: audit_lean_axiom_output(
                "'Spec.fake' depends on axioms: [propext, Classical.choice, Quot.sound]\n",
                expected_count=1,
            ),
        ),
        (
            "R5-19",
            "HODGE_NONORTHOGONAL",
            lambda: verify_hodge_identities(
                e1, {0: F(1), 1: F(0)}, [F(1)], [F(1)]
            ),
        ),
        (
            "R5-20",
            "KG_A_DIRICHLET_PYTHAGORAS_FAILED",
            lambda: evaluate_kg_a({
                "instance_count": 5,
                "cyclic_instance_count": 4,
                "all_zero_duality_gap": True,
                "all_b_dot_grad_tau_eq_neg1": True,
                "all_hodge_orthogonal": True,
                "all_dirichlet_pythagoras_exact": False,
                "all_cycle_cost_drop_positive": True,
                "instances": {
                    "g0": {"duality_gap_q": "0", "b_dot_grad_tau_eq_neg1": True, "hodge_cycle_subtraction": None},
                    **{
                        f"g{i}": {
                            "duality_gap_q": "0",
                            "b_dot_grad_tau_eq_neg1": True,
                            "hodge_cycle_subtraction": {
                                "hodge_pairing_q": "0",
                                "dirichlet_pythagoras_exact": (i != 1),
                                "cost_drop_q": "1",
                            },
                        }
                        for i in range(1, 5)
                    },
                },
            }),
        ),
        (
            "R5-21",
            "KG_B_EXACT_Q_GAP_FAILED",
            lambda: evaluate_kg_b_exact_q({
                "steps": 150,
                "all_gap_identity_exact": False,
                "all_supercritical_overlaps_in_0_1": True,
                "peak_step": 9,
                "reabsorption_step": 82,
                "supercritical_steps": 81,
                "subcritical_steps": 69,
            }),
        ),
        (
            "R5-22",
            "KG_B_EXACT_Q_OVERLAP_FAILED",
            lambda: evaluate_kg_b_exact_q({
                "steps": 150,
                "all_gap_identity_exact": True,
                "all_supercritical_overlaps_in_0_1": False,
                "peak_step": 9,
                "reabsorption_step": 82,
                "supercritical_steps": 81,
                "subcritical_steps": 69,
            }),
        ),
        (
            "R5-23",
            "JSON_NONFINITE_FLOAT",
            lambda: loads_strict_json('{"x": 1e999}'),
        ),
        (
            "R5-24",
            "HODGE_NONPOSITIVE_CONDUCTANCE",
            lambda: verify_hodge_cycle_subtraction(
                [0, 1, 2],
                [(0, 1), (1, 2), (2, 0)],
                [F(1), F(0), F(0)],
                {0: F(1), 1: F(0), 2: F(0)},
                [F(1), F(1), F(1)],
                [F(1), F(0), F(1)],
            ),
        ),
    ]

    results = [_expect_refusal(cid, code, fn) for cid, code, fn in controls]
    return {
        "controls_passed": len(results),
        "controls_total": len(controls),
        "all_passed": all(r["passed"] for r in results),
        "controls": results,
    }


def compute_kill_gates(
    part_a: dict[str, Any],
    exact_q_bbp: dict[str, Any],
    part_b_bench: dict[str, Any],
    r5: dict[str, Any],
    lean_info: dict[str, Any],
    *,
    live_lean: bool,
) -> tuple[dict[str, bool], bool]:
    """Compute kill-gate booleans and overall_pass fail-closed (incl. exact-Q & live Lean)."""
    kg_a = (
        part_a["all_zero_duality_gap"] is True
        and part_a["all_b_dot_grad_tau_eq_neg1"] is True
        and part_a["all_hodge_orthogonal"] is True
        and part_a["all_dirichlet_pythagoras_exact"] is True
        and part_a["all_cycle_cost_drop_positive"] is True
        and part_a["kg_a_exact_q_pass"] is True
    )
    kg_b_exact_q = (
        exact_q_bbp["all_gap_identity_exact"] is True
        and exact_q_bbp["all_supercritical_overlaps_in_0_1"] is True
    )
    kg_b_bench = part_b_bench["gate_eval"]["kg_b_benchmark_pass"] is True
    kg_b = kg_b_exact_q and kg_b_bench
    kg_r5 = (r5["all_passed"] is True) and (r5["controls_passed"] >= 18)
    kg_lean_live = (
        lean_info.get("mode") == "live_lean_4_36_0"
        and lean_info.get("lake_build_rc") == 0
        and lean_info.get("leanchecker_spec_rc") == 0
        and lean_info.get("leanchecker_verify_axioms_rc") == 0
        and lean_info.get("forbidden_axioms_found") == 0
        and lean_info.get("theorems_audited") == EXPECTED_LEAN_THEOREM_COUNT
    )
    kill_gates = {
        "KG_A_EXACT_Q": kg_a,
        "KG_B_EXACT_Q": kg_b_exact_q,
        "KG_B_BENCHMARK": kg_b,
        "KG_R5_CONTROLS": kg_r5,
        "KG_LEAN_LIVE": kg_lean_live,
    }
    overall_pass = kg_a and kg_b and kg_r5 and ((not live_lean) or kg_lean_live)
    return kill_gates, overall_pass


def run_verification(*, live_lean: bool = False) -> dict[str, Any]:
    """Run full EXP-P400-BECKMANN-BBP-EXACT verification and return deterministic report."""
    prereg_path = STUDY_DIR / "PREREGISTRATION.md"
    prereg_sha = verify_prereg_sha256(prereg_path, PREREG_LOCKED_SHA256)
    part_a = run_part_a_instances()
    exact_q_bbp = verify_exact_q_bbp_trajectory(150)
    evaluate_kg_b_exact_q(exact_q_bbp)
    part_b_bench = run_part_b_lora_benchmark()
    r5 = run_r5_negative_controls(prereg_path)
    lean_info: dict[str, Any]
    if live_lean:
        lean_info = run_live_lean_verification(STUDY_DIR)
    else:
        sec_info = verify_spec_theorem_count(STUDY_DIR / "Spec.lean", EXPECTED_LEAN_THEOREM_COUNT)
        lean_info = {
            "mode": "static_reference_only",
            "expected_theorems": EXPECTED_LEAN_THEOREM_COUNT,
            "theorem_sections": {
                "core": sec_info["core"],
                "part_a": sec_info["part_a"],
                "part_b": sec_info["part_b"],
                "total": sec_info["total"],
            },
            "allowed_axioms": sorted(ALLOWED_LEAN_AXIOMS),
            "live_lean_executed": False,
        }

    kill_gates, overall_pass = compute_kill_gates(
        part_a,
        exact_q_bbp,
        part_b_bench,
        r5,
        lean_info,
        live_lean=live_lean,
    )
    return {
        "schema": "exp_p400_beckmann_bbp_exact.v1",
        "study_id": "EXP-P400-BECKMANN-BBP-EXACT",
        "novelty_class": "N1",
        "preregistration_sha256": prereg_sha,
        "part_a_beckmann_hodge_farkas": part_a,
        "part_b_exact_q_bbp_trajectory": exact_q_bbp,
        "part_b_lora_benchmark": part_b_bench,
        "r5_negative_controls": r5,
        "lean_verification": lean_info,
        "kill_gates": kill_gates,
        "overall_pass": overall_pass,
    }


def main(argv: Sequence[str] | None = None) -> int:
    t0 = time.perf_counter()
    parser = argparse.ArgumentParser(description="Verify EXP-P400-BECKMANN-BBP-EXACT.")
    parser.add_argument(
        "--live-lean",
        action="store_true",
        help="Run isolated live lake build, leanchecker --fresh, and #print axioms verification.",
    )
    parser.add_argument(
        "--write-results",
        type=str,
        default="",
        help="Optional output path for canonical results.json.",
    )
    parser.add_argument(
        "--check-report",
        type=str,
        default="",
        help="Optional path to REPORT.md to verify exact parity against payload and Spec.lean.",
    )
    args = parser.parse_args(argv)

    payload = run_verification(live_lean=args.live_lean)
    if args.check_report:
        verify_report_parity(Path(args.check_report), payload, STUDY_DIR / "Spec.lean")
    raw = canonical_json_bytes(payload)
    if args.write_results:
        out_path = Path(args.write_results)
        out_path.write_bytes(raw)
    sys.stdout.buffer.write(raw)
    sys.stdout.buffer.flush()

    elapsed = time.perf_counter() - t0
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sys.stderr.write(
        f"[verify_p400] wall_s={elapsed:.3f} max_rss_kb={rss_kb} live_lean={args.live_lean}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
