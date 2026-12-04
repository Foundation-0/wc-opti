#!/usr/bin/env python3
"""Stdlib-only 3x -I verifier for Dec-04 Harmonic Gauge Fixing, E8+H64, & Beauty/Mol Probes.

Performs:
  1. Full directory hygiene scan across all `.py`, `.md`, and `.json` files:
     - LF-only UTF-8 (`\\r` rejected), zero bare `assert`s (`ast.walk`), valid Python syntax.
     - Zero forbidden host paths / env paths / scratch links.
     - Strict RFC-8259 JSON (`parse_constant` rejects NaN/Infinity, duplicate keys rejected,
       zero non-finite floats, zero signed `-0.0`).
  2. Complete `SHA256SUMS` verification against disk for every listed entry (and complete
     coverage of all `.py`, `.md`, and `.json` files in the directory).
  3. Deep quantitative invariant verification across ALL 3 JSON receipts:
     - `harmonic_gauge_probe_results.json` (meta, global_max_df0 recomputation, Kempf-Ness
       shear/Gram/gamma invariants, harmonic energy ordering, exact 2/lambda_max Hessian
       bounds, activation PAR, PTQ gains, and SGD/LoRA/Full-AdamW Subgroup Split Law).
     - `mol_geom_oracle_results.json` (exact recomputation of 2x2 Fisher contingency tables,
       exact hypergeometric p-values, and exact Mann-Whitney H1a AUROCs from `molecules`).
     - `aesthetic_net_shape_results.json` (param parity, Cayley ortho error, exact
       recomputation of all 4 arms x 15 aggregated means & win counts from `raw_runs`,
       Arm 2 collapse control, Arm 3 conditioning, and Arm 4 zero-spike anti-jamming).
  4. Optional `--self-test` mode: runs full directory verification FIRST (never skipped),
     then executes 7 isolated R5 negative controls in a temporary copy verifying that
     tampered JSONs, bad `SHA256SUMS`, signed `-0.0`, NaN tokens, host paths, and bare
     asserts all fail closed.

Zero bare asserts, zero GPU touch, 3x -I bit-exact parity (`-I -B`, `-I -O -B`, `-I -B -W error`).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import shutil
import tempfile
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

REQUIRED_JSONS = (
    "harmonic_gauge_probe_results.json",
    "mol_geom_oracle_results.json",
    "aesthetic_net_shape_results.json",
)

# Non-self-matching forbidden host-path & hygiene needles
_FORBIDDEN_NEEDLES: tuple[tuple[str, str], ...] = (
    ("unix_home", "/" + "ho" + "me/"),
    ("exp_user", "expand" + "user"),
    ("path_home", "Path." + "home("),
    ("tilde_projects", "~/" + "Projects"),
    ("file_uri", "file:" + "//"),
    ("tmp_path", "/tm" + "p/"),
    ("dollar_home", "$" + "HOME"),
    ("dot_venvs", ".ve" + "nvs"),
    ("expedition_scratch", "expedition/" + "scratch"),
    ("expedition_studies", "expedition/" + "studies"),
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"HARMONIC_GAUGE_VERIFY_FAILED: {msg}")


def _reject_json_constant(token: str) -> Any:
    raise RuntimeError(f"HARMONIC_GAUGE_VERIFY_FAILED: non-RFC-8259 JSON constant {token!r}")


def _no_dup_object_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise RuntimeError(f"HARMONIC_GAUGE_VERIFY_FAILED: duplicate JSON key {k!r}")
        out[k] = v
    return out


def _check_json_numbers(obj: Any, path: str) -> None:
    if isinstance(obj, float):
        _require(math.isfinite(obj), f"Non-finite float at {path}: {obj!r}")
        _require(
            not (obj == 0.0 and math.copysign(1.0, obj) < 0.0),
            f"Signed -0.0 detected at {path}",
        )
    elif isinstance(obj, dict):
        for k, v in obj.items():
            _check_json_numbers(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_json_numbers(v, f"{path}[{i}]")


def _load_strict_json(path: Path) -> tuple[dict[str, Any], str]:
    raw = path.read_bytes()
    _require(b"\r" not in raw, f"CRLF detected in {path.name}")
    text = raw.decode("utf-8")
    for label, needle in _FORBIDDEN_NEEDLES:
        _require(needle not in text, f"Forbidden pattern '{label}' detected in {path.name}")
    parsed = json.loads(
        text,
        parse_constant=_reject_json_constant,
        object_pairs_hook=_no_dup_object_pairs,
    )
    _require(isinstance(parsed, dict), f"Top-level JSON in {path.name} must be an object")
    _check_json_numbers(parsed, path.name)
    return parsed, hashlib.sha256(raw).hexdigest()


def _fisher_two_sided_exact(a: int, b: int, c: int, d: int) -> float:
    n1 = a + b
    n2 = c + d
    k1 = a + c
    n = n1 + n2
    denom = math.comb(n, k1)

    def _hyper(x: int) -> float:
        return (math.comb(n1, x) * math.comb(n2, k1 - x)) / denom

    p_obs = _hyper(a)
    lo = max(0, k1 - n2)
    hi = min(n1, k1)
    return sum(_hyper(x) for x in range(lo, hi + 1) if _hyper(x) <= p_obs + 1e-15)


def _mann_whitney_auroc(pos: list[float], neg: list[float]) -> float:
    _require(len(pos) > 0 and len(neg) > 0, "Empty group for AUROC")
    u = 0.0
    for x in pos:
        for y in neg:
            if x > y:
                u += 1.0
            elif x == y:
                u += 0.5
    return u / float(len(pos) * len(neg))


def _verify_hygiene(root: Path) -> dict[str, int]:
    py_files = sorted(root.glob("*.py"))
    md_files = sorted(root.glob("*.md"))
    json_files = sorted(root.glob("*.json"))
    _require(len(py_files) >= 4, f"Expected >=4 Python files, got {len(py_files)}")
    _require(len(md_files) >= 3, f"Expected >=3 Markdown files, got {len(md_files)}")
    _require(len(json_files) >= 3, f"Expected >=3 JSON files, got {len(json_files)}")

    bare_asserts = 0
    for pf in py_files:
        raw = pf.read_bytes()
        _require(b"\r" not in raw, f"CRLF detected in {pf.name}")
        src = raw.decode("utf-8")
        compile(src, pf.name, "exec")
        tree = ast.parse(src, filename=pf.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                bare_asserts += 1
        for label, needle in _FORBIDDEN_NEEDLES:
            _require(needle not in src, f"Forbidden pattern '{label}' detected in {pf.name}")
    _require(bare_asserts == 0, f"Bare asserts found: {bare_asserts}")

    for mf in md_files:
        raw = mf.read_bytes()
        _require(b"\r" not in raw, f"CRLF detected in {mf.name}")
        txt = raw.decode("utf-8")
        for label, needle in _FORBIDDEN_NEEDLES:
            _require(needle not in txt, f"Forbidden pattern '{label}' detected in {mf.name}")

    return {
        "py_files_checked": len(py_files),
        "md_files_checked": len(md_files),
        "json_files_checked": len(json_files),
        "bare_asserts": bare_asserts,
    }


def _verify_sha256sums(root: Path) -> dict[str, Any]:
    sums_path = root / "SHA256SUMS"
    _require(sums_path.is_file(), "Missing SHA256SUMS")
    raw_sums = sums_path.read_bytes()
    _require(b"\r" not in raw_sums, "CRLF detected in SHA256SUMS")
    lines = [ln for ln in raw_sums.decode("utf-8").splitlines() if ln.strip()]
    _require(len(lines) >= 10, f"Expected >=10 entries in SHA256SUMS, got {len(lines)}")

    entries: dict[str, str] = {}
    for ln in lines:
        parts = ln.split("  ", 1)
        _require(len(parts) == 2, f"Malformed SHA256SUMS line: {ln!r}")
        digest, rel = parts[0].strip(), parts[1].strip()
        _require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), f"Bad hex digest for {rel}")
        _require("/" not in rel and "\\" not in rel and ".." not in rel, f"Invalid filename in SHA256SUMS: {rel!r}")
        _require(rel not in entries, f"Duplicate SHA256SUMS entry: {rel}")
        target = root / rel
        _require(target.is_file() and not target.is_symlink(), f"SHA256SUMS target missing/symlink: {rel}")
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        _require(actual == digest, f"SHA256SUMS mismatch for {rel}: expected {digest}, got {actual}")
        entries[rel] = digest

    expected_files = {
        p.name
        for p in root.iterdir()
        if p.is_file() and p.name != "SHA256SUMS" and p.suffix in (".py", ".md", ".json")
    }
    missing = sorted(expected_files - set(entries))
    _require(not missing, f"Files missing from SHA256SUMS: {missing}")
    return {"entries_verified": len(entries), "sha256sums_sha256": hashlib.sha256(raw_sums).hexdigest()}


def _verify_harmonic_gauge(hg: dict[str, Any]) -> dict[str, Any]:
    meta = hg["meta"]
    per_seed = hg["per_seed"]
    _require(meta["seeds"] == [0, 1, 2, 3, 4], f"Unexpected seeds: {meta['seeds']}")
    _require(len(per_seed) == 5, f"Expected 5 seeds, got {len(per_seed)}")
    _require(
        (meta["n_layers"], meta["d_model"], meta["n_heads"], meta["d_head"], meta["d_ff"], meta["seq_len"])
        == (4, 32, 2, 16, 64, 4),
        "Unexpected transformer architecture meta",
    )
    _require(meta["adapt_steps"] == 120, f"Unexpected adapt_steps: {meta['adapt_steps']}")
    _require(float(meta["grad_check_max_rel_err"]) < 1e-6, "Analytic grad check exceeded 1e-6")

    expected_arms = [
        "A_raw", "B_ugly", "C_harmonic", "D_rand_null",
        "C_wt_only", "C_diag_only", "C_orth_only", "D_haar_only",
    ]
    _require(meta["arm_order"] == expected_arms, f"Unexpected arm_order: {meta['arm_order']}")

    recomputed_max_df = 0.0
    hess_c_beats_a = 0
    ptq_nv_w4_b_wins = 0
    ptq_i4_w4a4_a_wins = 0
    ptq_i4_w4a4_b_wins = 0
    nv_w4_b_c: list[float] = []
    nv_w4_b_a: list[float] = []
    full_sgd_wins = 0
    lora_sgd_wins = 0
    full_adamw_cdiag_wins = 0
    full_adamw_c_wins = 0

    for idx, rec in enumerate(per_seed):
        _require(rec["seed"] == idx, f"Seed index mismatch: expected {idx}, got {rec['seed']}")
        df_map = rec["max_df_by_arm"]
        _require(set(df_map.keys()) == set(expected_arms), f"Missing arms in max_df_by_arm seed {idx}")
        for arm, val in df_map.items():
            fv = float(val)
            _require(fv < 1e-12, f"Function preservation violated on seed {idx} arm {arm}: {fv}")
            recomputed_max_df = max(recomputed_max_df, fv)

        st = rec["strain_by_arm"]
        _require(set(st.keys()) == set(expected_arms), f"Missing arms in strain_by_arm seed {idx}")
        for arm, sdict in st.items():
            lmax = float(sdict["hessian_lambda_max_0"])
            _require(lmax > 0.0, f"Non-positive Hessian lambda_max on seed {idx} arm {arm}")
            lr_bound = float(sdict["sgd_stable_lr_bound"])
            _require(
                abs(lr_bound - (2.0 / lmax)) < 1e-9,
                f"sgd_stable_lr_bound != 2/lambda_max on seed {idx} arm {arm}",
            )

        sc = st["C_harmonic"]
        sa = st["A_raw"]
        sb = st["B_ugly"]
        sd = st["D_rand_null"]
        sc_diag = st["C_diag_only"]
        # Kempf-Ness exact balancing invariants on Arm C
        _require(abs(float(sc["mean_neuron_shear"]) - 1.0) < 1e-6, f"Seed {idx} C mean_neuron_shear != 1")
        _require(abs(float(sc["max_neuron_shear"]) - 1.0) < 1e-6, f"Seed {idx} C max_neuron_shear != 1")
        _require(abs(float(sc["max_gamma_ratio"]) - 1.0) < 1e-6, f"Seed {idx} C max_gamma_ratio != 1")
        _require(float(sc["qk_gram_mismatch"]) < 1e-10, f"Seed {idx} C qk_gram_mismatch >= 1e-10")
        _require(float(sc["vo_gram_mismatch"]) < 1e-10, f"Seed {idx} C vo_gram_mismatch >= 1e-10")
        # Energy ordering: E(C) < E(A) < E(D) < E(B), and E(C_diag) == E(C)
        _require(
            float(sc["harmonic_energy"]) < float(sa["harmonic_energy"])
            < float(sd["harmonic_energy"]) < float(sb["harmonic_energy"]),
            f"Seed {idx} harmonic energy ordering violated",
        )
        _require(
            abs(float(sc_diag["harmonic_energy"]) - float(sc["harmonic_energy"])) < 1e-6,
            f"Seed {idx} C_diag_only energy diverged from C_harmonic",
        )
        # Hessian & activation PAR bounds
        _require(float(sc["hessian_lambda_max_0"]) < float(sb["hessian_lambda_max_0"]), f"Seed {idx} H_C >= H_B")
        _require(float(sc["hessian_lambda_max_0"]) < float(sd["hessian_lambda_max_0"]), f"Seed {idx} H_C >= H_D")
        if float(sc["hessian_lambda_max_0"]) < float(sa["hessian_lambda_max_0"]):
            hess_c_beats_a += 1
        _require(float(sc["mean_act_par"]) < float(sa["mean_act_par"]), f"Seed {idx} act_par C >= A")

        # Zero-shot PTQ checks
        ptq = rec["ptq_by_arm"]
        _require(set(ptq.keys()) == set(expected_arms), f"Missing arms in ptq_by_arm seed {idx}")
        c_nv = float(ptq["C_harmonic"]["nvfp4_w4_dloss_b"])
        a_nv = float(ptq["A_raw"]["nvfp4_w4_dloss_b"])
        b_nv = float(ptq["B_ugly"]["nvfp4_w4_dloss_b"])
        d_nv = float(ptq["D_rand_null"]["nvfp4_w4_dloss_b"])
        _require(c_nv < b_nv and c_nv < d_nv, f"Seed {idx} NVFP4-W4 C failed vs B/D")
        if c_nv < a_nv:
            ptq_nv_w4_b_wins += 1
        nv_w4_b_c.append(c_nv)
        nv_w4_b_a.append(a_nv)
        if float(ptq["C_harmonic"]["int4_w4a4_dloss_a"]) < float(ptq["A_raw"]["int4_w4a4_dloss_a"]):
            ptq_i4_w4a4_a_wins += 1
        if float(ptq["C_harmonic"]["int4_w4a4_dloss_b"]) < float(ptq["A_raw"]["int4_w4a4_dloss_b"]):
            ptq_i4_w4a4_b_wins += 1

        # Adaptation checks across all 4 methods
        adapt = rec["adapt"]
        for meth in ("full_sgd", "lora_sgd", "lora_adamw", "full_adamw"):
            _require(meth in adapt and len(adapt[meth]) == 3, f"Seed {idx} missing adapt method/LRs for {meth}")
            for lr_k, lr_arms in adapt[meth].items():
                _require(set(lr_arms.keys()) == set(expected_arms), f"Seed {idx} {meth} {lr_k} missing arms")
        if min(v["C_harmonic"]["best_val_b"] for v in adapt["full_sgd"].values()) < min(
            v["A_raw"]["best_val_b"] for v in adapt["full_sgd"].values()
        ):
            full_sgd_wins += 1
        if min(v["C_harmonic"]["best_val_b"] for v in adapt["lora_sgd"].values()) < min(
            v["A_raw"]["best_val_b"] for v in adapt["lora_sgd"].values()
        ):
            lora_sgd_wins += 1
        best_adamw_a = min(v["A_raw"]["best_val_b"] for v in adapt["full_adamw"].values())
        if min(v["C_diag_only"]["best_val_b"] for v in adapt["full_adamw"].values()) < best_adamw_a:
            full_adamw_cdiag_wins += 1
        if min(v["C_harmonic"]["best_val_b"] for v in adapt["full_adamw"].values()) < best_adamw_a:
            full_adamw_c_wins += 1

    _require(
        abs(recomputed_max_df - float(meta["global_max_df0"])) < 1e-18 and recomputed_max_df < 1e-12,
        f"global_max_df0 mismatch: recomputed={recomputed_max_df}, meta={meta['global_max_df0']}",
    )
    _require(hess_c_beats_a >= 4, f"Expected Hessian C < A on >=4/5 seeds, got {hess_c_beats_a}/5")
    mean_nv_c = sum(nv_w4_b_c) / 5.0
    mean_nv_a = sum(nv_w4_b_a) / 5.0
    nv_rel_cut = (mean_nv_c - mean_nv_a) / mean_nv_a
    _require(ptq_nv_w4_b_wins >= 4 and nv_rel_cut < -0.50, f"NVFP4-W4 B gain failed: wins={ptq_nv_w4_b_wins}, cut={nv_rel_cut}")
    _require(ptq_i4_w4a4_a_wins == 5 and ptq_i4_w4a4_b_wins >= 4, "INT4-W4A4 PTQ gains failed")
    _require(full_sgd_wins == 5 and lora_sgd_wins == 5, "SGD/LoRA-SGD 5/5 wins failed")
    _require(full_adamw_cdiag_wins == 5 and full_adamw_c_wins <= 2, "Subgroup Split Law on Full AdamW failed")

    return {
        "seeds": len(per_seed),
        "global_max_df0": recomputed_max_df,
        "hessian_c_beats_a_of_5": hess_c_beats_a,
        "nvfp4_w4_b_rel_cut": round(nv_rel_cut, 6),
        "full_sgd_c_wins_of_5": full_sgd_wins,
        "lora_sgd_c_wins_of_5": lora_sgd_wins,
        "full_adamw_cdiag_wins_of_5": full_adamw_cdiag_wins,
    }


def _verify_mol_geom_oracle(mol: dict[str, Any]) -> dict[str, Any]:
    mols = mol["molecules"]
    _require(mol["n_molecules"] == 20 and len(mols) == 20, f"Expected 20 molecules, got {len(mols)}")
    _require(mol["verdicts"]["H1a"] == "FALSIFIED", f"Unexpected H1a verdict: {mol['verdicts']['H1a']}")
    _require("PARTIAL" in str(mol["verdicts"]["H1b"]), f"Unexpected H1b verdict: {mol['verdicts']['H1b']}")

    ben = [m for m in mols if m["bio_class"] == "beneficial"]
    harm = [m for m in mols if m["bio_class"] == "harmful"]
    _require(len(ben) == 13 and len(harm) == 5, f"Unexpected strict binary split: {len(ben)} vs {len(harm)}")

    # Recompute exact H1b dynamical 18-molecule 2x2 table & Fisher exact p-value
    a18 = sum(1 for m in ben if bool(m["host_self_clearing"]))
    b18 = len(ben) - a18
    c18 = sum(1 for m in harm if bool(m["host_self_clearing"]))
    d18 = len(harm) - c18
    t18_stored = mol["h1b_dynamic_host_self_clearing_18"]
    _require(t18_stored["table_ben_harm_x_clear_lock"] == [[a18, b18], [c18, d18]], "H1b 18-mol table mismatch")
    acc18 = round((a18 + d18) / 18.0, 4)
    p18 = _fisher_two_sided_exact(a18, b18, c18, d18)
    _require(abs(float(t18_stored["accuracy"]) - acc18) < 1e-9, "H1b 18-mol accuracy mismatch")
    _require(abs(float(t18_stored["p_exact_fisher"]) - p18) < 1e-12 and p18 < 0.001, "H1b 18-mol Fisher p mismatch")

    # Recompute 20-molecule sensitivity table & Fisher exact p-value
    ben20 = [m for m in mols if m["bio_class"] in ("beneficial", "mixed_modulator")]
    harm20 = [m for m in mols if m["bio_class"] in ("harmful", "context_dependent")]
    _require(len(ben20) + len(harm20) == 20, "20-molecule sensitivity split does not partition N=20")
    a20 = sum(1 for m in ben20 if bool(m["host_self_clearing"]))
    b20 = len(ben20) - a20
    c20 = sum(1 for m in harm20 if bool(m["host_self_clearing"]))
    d20 = len(harm20) - c20
    t20_stored = mol["h1b_dynamic_host_self_clearing_20_sensitivity"]
    _require(t20_stored["table"] == [[a20, b20], [c20, d20]], "H1b 20-mol table mismatch")
    p20 = _fisher_two_sided_exact(a20, b20, c20, d20)
    _require(abs(float(t20_stored["p_exact_fisher"]) - p20) < 1e-12 and p20 < 0.0005, "H1b 20-mol Fisher p mismatch")

    # Recompute H1a Mann-Whitney AUROCs directly from molecule records
    auc_comp = _mann_whitney_auroc(
        [float(m["h1a_naive_beauty_z"]) for m in ben],
        [float(m["h1a_naive_beauty_z"]) for m in harm],
    )
    auc_skel = _mann_whitney_auroc(
        [float(m["sym_skeleton"]) for m in ben],
        [float(m["sym_skeleton"]) for m in harm],
    )
    h1a = mol["h1a_tests_13ben_vs_5harm"]
    _require(
        abs(float(h1a["H1a_composite_naive_simplicity_symmetry"]["auroc"]) - auc_comp) < 1e-12 and auc_comp < 0.20,
        f"H1a composite AUROC mismatch/bound failed: {auc_comp}",
    )
    _require(
        abs(float(h1a["skeleton_symmetry_1WL"]["auroc"]) - auc_skel) < 1e-12 and auc_skel < 0.15,
        f"H1a skeleton AUROC mismatch/bound failed: {auc_skel}",
    )

    return {
        "n_molecules": len(mols),
        "h1a_composite_auroc": round(auc_comp, 6),
        "h1a_skeleton_auroc": round(auc_skel, 6),
        "h1b_dyn_18_accuracy": acc18,
        "h1b_dyn_18_fisher_p": round(p18, 9),
        "h1b_dyn_20_fisher_p": round(p20, 9),
    }


def _verify_aesthetic_net(aes: dict[str, Any]) -> dict[str, Any]:
    _require(aes["benchmark"] == "EXP-AESTHETIC-NET-SHAPE", f"Unexpected benchmark: {aes['benchmark']}")
    _require(aes["device"] == "cpu" and aes["cuda_available"] is False, "Expected CPU-only aesthetic receipt")
    _require(aes["seeds"] == [0, 1, 2, 3, 4], f"Unexpected seeds: {aes['seeds']}")
    _require(float(aes["cayley_init_ortho_err"]) < 1e-5, "Cayley ortho error too large")

    expected_arms = (
        "Arm1_Standard_Uniform",
        "Arm2_Anti_Beauty",
        "Arm3_PreOrg_Cayley_bent4",
        "Arm4_C2_Smooth_Homeostatic",
    )
    _require(set(aes["param_counts"].keys()) == set(expected_arms), "Missing param_counts arm")
    for arm, pct in aes["param_rel_pct_vs_arm1"].items():
        _require(abs(float(pct)) < 1.0, f"Param count parity violated on {arm}: {pct}%")

    raw_runs = aes["raw_runs"]
    _require(len(raw_runs) == 20, f"Expected 20 raw_runs (4 arms x 5 seeds), got {len(raw_runs)}")
    by_arm: dict[str, list[dict[str, Any]]] = {
        arm: sorted([r for r in raw_runs if r["arm"] == arm], key=lambda r: int(r["seed"]))
        for arm in expected_arms
    }
    for arm, runs in by_arm.items():
        _require([int(r["seed"]) for r in runs] == [0, 1, 2, 3, 4], f"Missing seeds in raw_runs for {arm}")

    lower_is_better: dict[str, bool] = {
        "test_loss": True,
        "test_mod_acc": False,
        "test_sens_mse": True,
        "ood_loss": True,
        "ood_mod_acc": False,
        "ood_sens_mse": True,
        "dloss_int4_w4": True,
        "dloss_nvfp4_w4": True,
        "dloss_nvfp4_w4a4": True,
        "eff_rank_norm": False,
        "jam_par_test": True,
        "jam_par_ood": True,
        "jam_spike5_ood_pct": True,
        "depth_max_kappa": True,
        "depth_c2_cliff": True,
    }
    agg = aes["aggregated"]
    _require(set(agg.keys()) == set(expected_arms), "Missing arms in aggregated")
    max_mean_err = 0.0
    base_runs = by_arm["Arm1_Standard_Uniform"]
    for arm in expected_arms:
        _require(set(agg[arm].keys()) == set(lower_is_better.keys()), f"Missing metrics in aggregated[{arm}]")
        for mkey, low_better in lower_is_better.items():
            vals = [float(r[mkey]) for r in by_arm[arm]]
            base_vals = [float(r[mkey]) for r in base_runs]
            re_mean = sum(vals) / 5.0
            base_mean = sum(base_vals) / 5.0
            err = abs(re_mean - float(agg[arm][mkey]["mean"]))
            _require(err < 1e-9, f"Aggregated mean mismatch on {arm}.{mkey}: recomputed={re_mean}, stored={agg[arm][mkey]['mean']}")
            _require(
                abs((re_mean - base_mean) - float(agg[arm][mkey]["delta_vs_arm1"])) < 1e-9,
                f"delta_vs_arm1 mismatch on {arm}.{mkey}",
            )
            max_mean_err = max(max_mean_err, err)
            re_wins = sum(
                1 for v, b in zip(vals, base_vals) if (v < b if low_better else v > b)
            )
            _require(
                agg[arm][mkey]["wins_vs_arm1"] == f"{re_wins}/5",
                f"Win count mismatch on {arm}.{mkey}: recomputed={re_wins}/5, stored={agg[arm][mkey]['wins_vs_arm1']!r}",
            )

    # Scientific bounds across arms
    _require(agg["Arm2_Anti_Beauty"]["test_loss"]["wins_vs_arm1"] == "0/5", "Arm 2 neg control beat Arm 1 on test_loss")
    _require(agg["Arm2_Anti_Beauty"]["ood_loss"]["wins_vs_arm1"] == "0/5", "Arm 2 neg control beat Arm 1 on ood_loss")
    _require(float(agg["Arm2_Anti_Beauty"]["test_loss"]["mean"]) > 2.0 * float(agg["Arm1_Standard_Uniform"]["test_loss"]["mean"]), "Arm 2 collapse too weak")
    _require(float(agg["Arm1_Standard_Uniform"]["depth_max_kappa"]["mean"]) > 500.0, "Arm 1 kappa cliff unexpectedly absent")
    _require(float(agg["Arm3_PreOrg_Cayley_bent4"]["depth_max_kappa"]["mean"]) < 5.0, "Arm 3 kappa bound violated")
    arm3_test_wins = int(str(agg["Arm3_PreOrg_Cayley_bent4"]["test_loss"]["wins_vs_arm1"]).split("/")[0])
    _require(arm3_test_wins >= 4, "Arm 3 test_loss wins < 4/5")
    _require(all(float(r["jam_spike5_ood_pct"]) == 0.0 for r in by_arm["Arm4_C2_Smooth_Homeostatic"]), "Arm 4 had nonzero OOD spikes")
    _require(float(agg["Arm4_C2_Smooth_Homeostatic"]["depth_c2_cliff"]["mean"]) < 0.05, "Arm 4 C2 cliff bound violated")

    return {
        "raw_runs": len(raw_runs),
        "max_mean_recompute_err": max_mean_err,
        "arm1_test_loss_mean": round(float(agg["Arm1_Standard_Uniform"]["test_loss"]["mean"]), 6),
        "arm2_test_loss_mean": round(float(agg["Arm2_Anti_Beauty"]["test_loss"]["mean"]), 6),
        "arm3_test_loss_mean": round(float(agg["Arm3_PreOrg_Cayley_bent4"]["test_loss"]["mean"]), 6),
        "arm4_ood_spike5_mean": float(agg["Arm4_C2_Smooth_Homeostatic"]["jam_spike5_ood_pct"]["mean"]),
    }


def verify_directory(root: Path) -> dict[str, Any]:
    hygiene = _verify_hygiene(root)
    sha_receipt = _verify_sha256sums(root)

    hashes: dict[str, str] = {}
    parsed: dict[str, dict[str, Any]] = {}
    for name in REQUIRED_JSONS:
        p = root / name
        _require(p.is_file(), f"Missing {name}")
        obj, digest = _load_strict_json(p)
        parsed[name] = obj
        hashes[name] = digest

    hg_summary = _verify_harmonic_gauge(parsed["harmonic_gauge_probe_results.json"])
    mol_summary = _verify_mol_geom_oracle(parsed["mol_geom_oracle_results.json"])
    aes_summary = _verify_aesthetic_net(parsed["aesthetic_net_shape_results.json"])

    return {
        "schema": "wc_opti.dec04_harmonic_gauge_e8_verify.v2",
        "passed": True,
        "hygiene": hygiene,
        "sha256sums": sha_receipt,
        "json_sha256": hashes,
        "invariants": {
            "harmonic_gauge": hg_summary,
            "mol_geom_oracle": mol_summary,
            "aesthetic_net_shape": aes_summary,
        },
    }


def _rewrite_temp_sha256sums(tmp_root: Path) -> None:
    lines: list[str] = []
    for p in sorted(tmp_root.iterdir()):
        if p.is_file() and p.name != "SHA256SUMS":
            digest = hashlib.sha256(p.read_bytes()).hexdigest()
            lines.append(f"{digest}  {p.name}")
    (tmp_root / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_writable_tree(root: Path) -> None:
    os.chmod(root, 0o700)
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, 0o700)
        for d in dirnames:
            os.chmod(Path(dirpath) / d, 0o700)
        for fn in filenames:
            os.chmod(Path(dirpath) / fn, 0o600)


def _expect_verify_fails(tmp_root: Path, control_name: str) -> None:
    try:
        verify_directory(tmp_root)
    except RuntimeError:
        return
    raise RuntimeError(f"HARMONIC_GAUGE_SELFTEST_FAILED: R5 control '{control_name}' unexpectedly passed")


def run_r5_self_test(source_root: Path) -> dict[str, Any]:
    controls = (
        "r5_bad_sha256sums",
        "r5_tampered_harmonic_gauge_df0",
        "r5_tampered_mol_signed_neg_zero",
        "r5_tampered_mol_fisher_metric",
        "r5_tampered_aesthetic_mean",
        "r5_tampered_json_nan_token",
        "r5_injected_bare_assert_and_host_path",
    )
    results: dict[str, bool] = {}

    for ctrl in controls:
        with tempfile.TemporaryDirectory(prefix="hg_r5_") as td:
            tmp_root = Path(td) / "case"
            shutil.copytree(
                source_root,
                tmp_root,
                copy_function=shutil.copy,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
            _make_writable_tree(tmp_root)

            if ctrl == "r5_bad_sha256sums":
                sums_p = tmp_root / "SHA256SUMS"
                txt = sums_p.read_text(encoding="utf-8")
                flipped = ("0" if txt[0] != "0" else "1") + txt[1:]
                sums_p.write_text(flipped, encoding="utf-8")
            elif ctrl == "r5_tampered_harmonic_gauge_df0":
                p = tmp_root / "harmonic_gauge_probe_results.json"
                data = json.loads(p.read_text(encoding="utf-8"))
                data["per_seed"][0]["max_df_by_arm"]["C_harmonic"] = 1e-3
                data["meta"]["global_max_df0"] = 1e-3
                p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                _rewrite_temp_sha256sums(tmp_root)
            elif ctrl == "r5_tampered_mol_signed_neg_zero":
                p = tmp_root / "mol_geom_oracle_results.json"
                txt = p.read_text(encoding="utf-8")
                _require('"h_deg": 0.0' in txt, "Expected h_deg: 0.0 anchor in mol JSON")
                p.write_text(txt.replace('"h_deg": 0.0', '"h_deg": -0.0', 1), encoding="utf-8")
                _rewrite_temp_sha256sums(tmp_root)
            elif ctrl == "r5_tampered_mol_fisher_metric":
                p = tmp_root / "mol_geom_oracle_results.json"
                data = json.loads(p.read_text(encoding="utf-8"))
                data["h1b_dynamic_host_self_clearing_18"]["accuracy"] = 0.5000
                p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                _rewrite_temp_sha256sums(tmp_root)
            elif ctrl == "r5_tampered_aesthetic_mean":
                p = tmp_root / "aesthetic_net_shape_results.json"
                data = json.loads(p.read_text(encoding="utf-8"))
                data["aggregated"]["Arm1_Standard_Uniform"]["test_loss"]["mean"] = 999.0
                p.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
                _rewrite_temp_sha256sums(tmp_root)
            elif ctrl == "r5_tampered_json_nan_token":
                p = tmp_root / "aesthetic_net_shape_results.json"
                txt = p.read_text(encoding="utf-8")
                _require('"wilcoxon_n5_exact_two_sided_floor": 0.0625' in txt, "Expected anchor in aesthetic JSON")
                p.write_text(
                    txt.replace('"wilcoxon_n5_exact_two_sided_floor": 0.0625', '"wilcoxon_n5_exact_two_sided_floor": NaN', 1),
                    encoding="utf-8",
                )
                _rewrite_temp_sha256sums(tmp_root)
            elif ctrl == "r5_injected_bare_assert_and_host_path":
                p = tmp_root / "probe_mol_geom_oracle.py"
                src = p.read_text(encoding="utf-8")
                p.write_text(src + "\n# " + "/" + "ho" + "me/bad\n" + "ass" + "ert True\n", encoding="utf-8")
                _rewrite_temp_sha256sums(tmp_root)

            _expect_verify_fails(tmp_root, ctrl)
            results[ctrl] = True

    return {
        "all_negative_controls_rejected": all(results.values()) and len(results) == len(controls),
        "controls_passed": results,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify Dec-04 Harmonic Gauge Fixing, E8+H64, & Beauty/Mol receipts."
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run full directory verification plus isolated R5 negative-control tamper tests.",
    )
    args = parser.parse_args(argv)

    payload = verify_directory(HERE)
    if args.self_test:
        payload["self_test"] = run_r5_self_test(HERE)

    canon = json.dumps(payload, sort_keys=True, indent=2, allow_nan=False)
    payload["canonical_payload_sha256"] = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    print(json.dumps(payload, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
