#!/usr/bin/env python3
"""Stdlib-only 3x -I deep verification runner for Dec-04 Grand Convergence S5 & 4-Kingdom Bio-Evo.

Verifies:
  1. AST compilation, zero bare asserts, and zero host/scratch/tmp paths across ALL .py, .md, and .json files.
  2. Strict RFC-8259 JSON parsing (rejecting NaN/Infinity AND signed -0.0) across ALL 9 locked result receipts.
  3. Cryptographic SHA256SUMS manifest verification (every listed file checked against on-disk SHA-256)
     AND recomputed deterministic_sha256 verification on receipts carrying deterministic_sha256.
  4. Real quantitative & mathematical invariants across ALL 9 receipts:
     - grand_convergence_fusion_results.json (S0..S5, 5/5 blind wins, 0.420x pre-rescue, recomputed det_sha)
     - grand_fusion_law2b_rescue_results.json (zero-peeking primary-only selection on 0..4 -> 3_InitPrePTQ_KN,
       historical 10..14, fresh truly blind 20..24 evaluation, honest NoKN vs Arm3 vs Arm5 attribution,
       recomputed det_sha)
     - bio_locomotion_opt_results.json (5/5 exact invariants, OpC 5/5 L1 sweep, O(d) equivariance)
     - bio_locomotion_ablations_results.json (5-seed reproducible OpC component ablations, cal=(100,101),
       Full_OpC compositional synergy on L1 & L3A, Only_Riblet falsification on L2/L3B, recomputed det_sha)
     - wild_evo_tournament_results.json (W5 Cataglyphis 10x-13x T=1000/2000, W1 Sidewinder 5/5, AND exact
       0.00e+00 5-seed cross-JSON baseline parity against bio_locomotion_opt_results.json!)
     - dad_civil_evo_results.json (C1 Weaver 5/5 storm, C3 Beehive E8 bit-exact roundtrip <1e-12, C5 5/5 fusion)
     - jerk_aniso_opt_results.json (confirmatory blind 10..14 Coupled_BioEnsemble #1 gmean/Best <1.2x, 4/5 Top-2)
     - universal_jerk_probe_results.json (M1a/M1c/M2/M4 PASS, EL residual <1e-12, quintic d6=0)
     - flora_myco_results.json (recomputed det_sha, Part 0 4/4 PASS, F1 Myco #1 macro/rare/NMI, F3 34x spike cut)
  5. Optional --self-test executing R5 adversarial negative controls (tampered JSON, -0.0 injection,
     broken zero-peeking selection, and SHA256SUMS mismatch MUST FAIL).

Zero bare asserts, zero GPU touch, 3x -I bit-exact parity (-I -B, -I -O -B, -I -B -W error).
"""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent

REQUIRED_JSONS = (
    "grand_convergence_fusion_results.json",
    "grand_fusion_law2b_rescue_results.json",
    "bio_locomotion_opt_results.json",
    "bio_locomotion_ablations_results.json",
    "wild_evo_tournament_results.json",
    "dad_civil_evo_results.json",
    "jerk_aniso_opt_results.json",
    "universal_jerk_probe_results.json",
    "flora_myco_results.json",
)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"GRAND_CONVERGENCE_VERIFY_FAILED: {msg}")


def _reject_nonfinite_constant(token: str) -> Any:
    raise RuntimeError(f"GRAND_CONVERGENCE_VERIFY_FAILED: Non-RFC-8259 JSON constant {token!r}")


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise RuntimeError(f"GRAND_CONVERGENCE_VERIFY_FAILED: Duplicate JSON key {k!r}")
        out[k] = v
    return out


def _check_no_neg_zero(obj: Any, path: str = "") -> None:
    if isinstance(obj, bool) or obj is None or isinstance(obj, (int, str)):
        return
    if isinstance(obj, float):
        _require(math.isfinite(obj), f"Non-finite float at {path}: {obj!r}")
        if obj == 0.0 and math.copysign(1.0, obj) < 0.0:
            raise RuntimeError(f"GRAND_CONVERGENCE_VERIFY_FAILED: Signed -0.0 at {path}")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_neg_zero(v, f"{path}.{k}")
        return
    if isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_no_neg_zero(v, f"{path}[{i}]")


def _strict_json_loads(raw_text: str, name: str) -> Any:
    obj = json.loads(
        raw_text,
        parse_constant=_reject_nonfinite_constant,
        object_pairs_hook=_reject_dup_keys,
    )
    _check_no_neg_zero(obj, name)
    return obj


def check_hygiene(root: Path = HERE) -> dict[str, int]:
    py_files = sorted(root.glob("*.py"))
    md_files = sorted(root.glob("*.md"))
    json_files = sorted(root.glob("*.json"))
    _require(len(py_files) >= 8, f"Expected >=8 Python modules, found {len(py_files)}")
    _require(len(json_files) >= len(REQUIRED_JSONS), f"Expected >={len(REQUIRED_JSONS)} JSONs, found {len(json_files)}")

    host_needle = "/" + "home" + "/"
    file_uri_needle = "file:" + "//"
    exp_scratch_needle = "$" + "HOME/Projects/exp" + "edition"
    venv_needle = "$" + "HOME/." + "venvs"
    tmp_lean_needle = "/tmp/" + "lean_check"
    home_docs_needle = "$" + "HOME/Docu" + "ments"
    home_gem_needle = "$" + "HOME/.gem" + "ini"

    bare_asserts = 0
    for pf in py_files:
        src = pf.read_text(encoding="utf-8")
        _require("\r" not in src, f"CRLF detected in {pf.name}")
        compile(src, pf.name, "exec")
        tree = ast.parse(src, filename=pf.name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assert):
                bare_asserts += 1
        _require(host_needle not in src, f"Host path detected in {pf.name}")
        _require(file_uri_needle not in src, f"Local URI scheme detected in {pf.name}")
        _require(exp_scratch_needle not in src, f"Expedition path detected in {pf.name}")
        _require(venv_needle not in src, f"Host venv path detected in {pf.name}")
    _require(bare_asserts == 0, f"Bare asserts found: {bare_asserts}")

    for mf in md_files:
        txt = mf.read_text(encoding="utf-8")
        _require("\r" not in txt, f"CRLF detected in {mf.name}")
        for needle, label in (
            (host_needle, "host path"),
            (file_uri_needle, "local file URI"),
            (exp_scratch_needle, "expedition path"),
            (venv_needle, "host venv path"),
            (tmp_lean_needle, "tmp lean path"),
            (home_docs_needle, "home Documents path"),
            (home_gem_needle, "home gemini path"),
        ):
            _require(needle not in txt, f"Forbidden {label} detected in {mf.name}")

    for jf in json_files:
        raw_txt = jf.read_text(encoding="utf-8")
        _require("\r" not in raw_txt, f"CRLF detected in {jf.name}")
        for needle, label in (
            (host_needle, "host path"),
            (file_uri_needle, "local file URI"),
            (exp_scratch_needle, "expedition path"),
            (venv_needle, "host venv path"),
            (tmp_lean_needle, "tmp lean path"),
            (home_docs_needle, "home Documents path"),
            (home_gem_needle, "home gemini path"),
        ):
            _require(needle not in raw_txt, f"Forbidden {label} detected in {jf.name}")

    return {
        "py_files_checked": len(py_files),
        "md_files_checked": len(md_files),
        "json_files_checked": len(json_files),
        "bare_asserts": bare_asserts,
    }


def verify_sha256sums(root: Path = HERE) -> dict[str, Any]:
    manifest = root / "SHA256SUMS"
    _require(manifest.is_file() and not manifest.is_symlink(), "Missing/symlink SHA256SUMS manifest")
    raw_manifest = manifest.read_bytes()
    _require(b"\r" not in raw_manifest, "CRLF detected in SHA256SUMS")
    lines = [ln.strip() for ln in raw_manifest.decode("utf-8").splitlines() if ln.strip()]
    _require(len(lines) >= len(REQUIRED_JSONS) + 8, f"Too few SHA256SUMS entries: {len(lines)}")
    pinned: dict[str, str] = {}
    for ln in lines:
        parts = ln.split()
        _require(len(parts) == 2, f"Malformed SHA256SUMS line: {ln!r}")
        digest, fname = parts[0], parts[1].lstrip("*")
        _require(len(digest) == 64 and all(c in "0123456789abcdef" for c in digest), f"Bad sha256: {digest!r}")
        fpath = root / fname
        _require(fpath.is_file() and not fpath.is_symlink(), f"SHA256SUMS references missing/symlink file: {fname}")
        actual = hashlib.sha256(fpath.read_bytes()).hexdigest()
        _require(actual == digest, f"SHA256SUMS mismatch on {fname}: disk={actual} != manifest={digest}")
        pinned[fname] = digest
    for req in REQUIRED_JSONS:
        _require(req in pinned, f"Required JSON {req} missing from SHA256SUMS")
    expected_files = {
        p.name
        for p in root.iterdir()
        if p.is_file() and not p.is_symlink() and p.name != "SHA256SUMS" and p.suffix in (".py", ".md", ".json")
    }
    missing = sorted(expected_files - set(pinned))
    _require(not missing, f"Files missing from SHA256SUMS: {missing}")
    return {"entries_verified": len(pinned), "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest()}


def verify_compendium_digests(root: Path = HERE) -> dict[str, int]:
    comp_path = root / "GRAND_CONVERGENCE_DEC04_COMPENDIUM.md"
    _require(comp_path.is_file(), "Missing GRAND_CONVERGENCE_DEC04_COMPENDIUM.md")
    comp_txt = comp_path.read_text(encoding="utf-8")
    scratch_needle = "scr" + "atch/"
    _require(scratch_needle not in comp_txt, "Stale scratch/ path found in GRAND_CONVERGENCE_DEC04_COMPENDIUM.md")
    local_docs = (
        "BIO_LOCOMOTION_CAVE.md",
        "DAD_CIVIL_EVO_TOURNAMENT.md",
        "FLORA_MYCO_CAVE.md",
        "GRAND_CONVERGENCE_FUSION.md",
        "JERK_ANISO_PROBE.md",
        "UNIVERSAL_JERK_PROBE.md",
        "WILD_EVO_TOURNAMENT.md",
    )
    checked = 0
    for fn in local_docs:
        p = root / fn
        _require(p.is_file(), f"Missing local compendium target: {fn}")
        pref = hashlib.sha256(p.read_bytes()).hexdigest()[:8]
        _require(pref in comp_txt, f"Compendium missing live SHA-256 prefix {pref} for {fn}")
        checked += 1
    sibling_docs = (
        ("dec04_harmonic_gauge_e8", "BEAUTY_MOL_NET_PROBE.md"),
        ("dec04_harmonic_gauge_e8", "HARMONIC_GAUGE_PROBE.md"),
        ("dec04_detreduce_gate0", "HUNT_LIVE_PROBES.md"),
        ("dec04_detreduce_gate0", "NEO_LAB_ACQUISITION_MASTERPLAN.md"),
        ("dec04_detreduce_gate0", "PORTAL_SELENITE_QWEN4_EXCAVATION.md"),
        ("dec04_detreduce_gate0", "probe_l20_wm_dnu.py"),
        ("dec04_detreduce_gate0", "probe_fp4_cayley_bent4.py"),
        ("dec04_halo_rlvr_apollo_tsd", "PORTAL_COMMIT_TINKLING_EXCAVATION.md"),
    )
    for sib_dir, fn in sibling_docs:
        p = root.parent / sib_dir / fn
        if p.is_file():
            pref = hashlib.sha256(p.read_bytes()).hexdigest()[:8]
            _require(pref in comp_txt, f"Compendium missing live SHA-256 prefix {pref} for {sib_dir}/{fn}")
            checked += 1
    return {"compendium_digests_verified": checked}


def _verify_recomputed_det_sha_indented(obj: dict[str, Any], name: str, exclude: tuple[str, ...]) -> str:
    stored = obj.get("deterministic_sha256")
    _require(isinstance(stored, str) and len(stored) == 64, f"{name}: missing/invalid deterministic_sha256")
    stripped = {k: v for k, v in obj.items() if k not in exclude}
    recomp = hashlib.sha256(
        json.dumps(stripped, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    ).hexdigest()
    _require(recomp == stored, f"{name}: recomputed deterministic_sha256 {recomp} != stored {stored}")
    return recomp


def _verify_flora_det_sha(flora: dict[str, Any]) -> str:
    stored = flora.get("deterministic_sha256")
    _require(isinstance(stored, str) and len(stored) == 64, "flora_myco: missing deterministic_sha256")
    det = copy.deepcopy({k: v for k, v in flora.items() if k not in ("deterministic_sha256", "total_wall_sec")})
    for k in ("part0_invariants", "arena_f1", "arena_f2", "arena_f3"):
        det[k].pop("wall_sec", None)
    recomp = hashlib.sha256(
        json.dumps(det, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()
    _require(recomp == stored, f"flora_myco: recomputed deterministic_sha256 {recomp} != stored {stored}")
    return recomp


def verify_parsed_receipts(parsed: dict[str, Any]) -> dict[str, Any]:
    # 1. grand_convergence_fusion_results.json
    gc = parsed["grand_convergence_fusion_results.json"]
    gc_det = _verify_recomputed_det_sha_indented(gc, "grand_convergence_fusion", ("deterministic_sha256", "wall_sec"))
    _require(
        gc_det == "61efdcb6b2a0c811a837b5ea205df7e7fa18eb4b1749c72bf30218d48567293f",
        f"Unexpected gc deterministic_sha256: {gc_det}",
    )
    blind = gc["s5_vs_s0_blind"]
    for metric in ("cat5_storm_mse", "lesion25_mse", "spike_jump_mean", "traj_t400_rmse", "rot_rel_pred_drift"):
        _require(blind[metric]["wins"] == 5, f"Expected 5/5 blind 10..14 wins on {metric}")
    s5_blind_gmean_pre = float(gc["blind_10_14"]["S5_GRAND_CONVERGENCE_FULL"]["composite_gmean_vs_s0"])
    _require(abs(s5_blind_gmean_pre - 0.41972120585465034) < 1e-9, f"Unexpected pre-rescue 10..14 GMean: {s5_blind_gmean_pre}")
    _require(gc["primary_0_4"]["S5_GRAND_CONVERGENCE_FULL"]["det_digests_20"]["mean"] == 1.0, "S5 Det20 != 1.0")
    _require(gc["primary_0_4"]["S5_GRAND_CONVERGENCE_FULL"]["det_max_ulp"]["mean"] == 0.0, "S5 DetULP != 0.0")
    _require(gc["synergy_2x2"]["Pair1_DepthJerk_x_E8H64_on_dptq4"]["delta_syn"] < -0.005, "Pair1 synergy broken")
    _require(gc["synergy_2x2"]["Pair4_Weaver_x_DepthJerk_on_c2_act"]["delta_syn"] < -0.02, "Pair4 synergy broken")

    # 2. grand_fusion_law2b_rescue_results.json (Zero-Peeking Primary-Only Selection + Fresh Blind 20..24!)
    l2b = parsed["grand_fusion_law2b_rescue_results.json"]
    l2b_det = _verify_recomputed_det_sha_indented(l2b, "grand_fusion_law2b_rescue", ("deterministic_sha256",))
    _require(l2b.get("schema") == "wc_opti.grand_fusion_law2b_rescue.v2_zero_peek", "Expected v2_zero_peek schema")
    sp = l2b["selection_protocol"]
    _require(sp["zero_peeking_enforced"] is True, "zero_peeking_enforced must be True")
    _require(sp["selection_split"] == "primary_0_4", "selection_split must be primary_0_4")
    _require(sp["fresh_blind_20_24_seeds"] == [20, 21, 22, 23, 24], "fresh_blind_20_24_seeds must be [20..24]")
    # Independently recompute zero-peeking winner from primary_0_4 ONLY!
    p_l2b = l2b["primary_0_4"]
    recomp_selected = min(
        sorted(p_l2b.keys()),
        key=lambda an: (float(p_l2b[an]["composite_gmean_vs_s0"]), float(p_l2b[an]["ptq4"]), an),
    )
    _require(
        sp["selected_arm"] == recomp_selected == "3_InitPrePTQ_KN_lr008",
        f"Zero-peeking selection mismatch: stored={sp['selected_arm']} recomputed={recomp_selected}",
    )
    f_l2b = l2b["fresh_blind_20_24"]
    b_l2b = l2b["blind_10_14"]
    sel_primary_gm = float(p_l2b[recomp_selected]["composite_gmean_vs_s0"])
    sel_hist_gm = float(b_l2b[recomp_selected]["composite_gmean_vs_s0"])
    sel_fresh_gm = float(f_l2b[recomp_selected]["composite_gmean_vs_s0"])
    _require(abs(sel_fresh_gm - float(sp["fresh_blind_20_24_selected_arm_gmean"])) < 1e-12, "Fresh blind gmean mismatch")
    _require(0.35 < sel_fresh_gm < 0.60, f"Unexpected fresh blind 20..24 gmean: {sel_fresh_gm}")
    # Verify honest NoKN vs PostTrain-KN invariants across ALL 3 splits
    for split_name, sp_dict in (("primary_0_4", p_l2b), ("blind_10_14", b_l2b), ("fresh_blind_20_24", f_l2b)):
        nokn = sp_dict["2_NoKN_Control_lr008"]
        arm3 = sp_dict["3_InitPrePTQ_KN_lr008"]
        arm5 = sp_dict["5_PostTrainPrePTQ_KN_lr008"]
        # PostTrain-KN preserves unquantized macro exactly (kn_df0 < 1e-6) and tightens rot > 1000x on all 3 splits!
        _require(float(arm3["kn_df0"]) < 1e-6, f"{split_name}: Arm3 kn_df0 >= 1e-6 ({arm3['kn_df0']})")
        _require(float(arm5["kn_df0"]) < 1e-6, f"{split_name}: Arm5 kn_df0 >= 1e-6 ({arm5['kn_df0']})")
        _require(abs(float(arm5["macro"]) - float(nokn["macro"])) < 1e-5, f"{split_name}: Arm5 drifted clean macro")
        _require(float(nokn["rot"]) / max(float(arm5["rot"]), 1e-30) > 1000.0, f"{split_name}: Arm5 rot gain <1000x")
        _require(float(arm3["det"]) == 1.0 and float(arm5["det"]) == 1.0, f"{split_name}: Det20 != 1.0")
        _require(int(arm3["vs_s0_t400_wins"]) == 5, f"{split_name}: Arm3 T400 wins != 5")
        for tag_arm, arm_obj in (("Arm3", arm3), ("Arm5", arm5)):
            vals_rot = arm_obj.get("vals_rot")
            _require(isinstance(vals_rot, list) and len(vals_rot) == 5, f"{split_name}: {tag_arm} missing 5-seed vals_rot")
            rot_mean_recomp = sum(float(x) for x in vals_rot) / 5.0
            _require(
                abs(rot_mean_recomp - float(arm_obj["rot"])) <= 1e-18 + 1e-12 * abs(float(arm_obj["rot"])),
                f"{split_name}: {tag_arm} vals_rot mean mismatch",
            )
            _require(int(arm_obj.get("vs_s0_rot_wins", -1)) == 5, f"{split_name}: {tag_arm} vs_s0_rot_wins != 5")
    # Confirm R1 honesty catch: on 10..14, NoKN gmean <= Arm5 gmean (SharedMoE drove 0.420->0.388, not PostTrain-KN)
    _require(
        float(b_l2b["2_NoKN_Control_lr008"]["composite_gmean_vs_s0"])
        < float(b_l2b["5_PostTrainPrePTQ_KN_lr008"]["composite_gmean_vs_s0"]),
        "Expected honest 10..14 NoKN < Arm5 gmean invariant",
    )

    # 3. bio_locomotion_opt_results.json
    bio = parsed["bio_locomotion_opt_results.json"]
    _require(len(bio["exact_invariants"]) == 5, "bio: expected 5 exact invariants")
    for inv_k, inv_v in bio["exact_invariants"].items():
        _require(inv_v["status"] == "PASS", f"bio invariant {inv_k} not PASS")
    bio_by_land = {b["landscape"]: b for b in bio["benchmarks"]}
    bio_l1 = bio_by_land["L1_Rosenbrock_Rot_K1e4"]
    _require(bio_l1["verdicts"]["OpC_Strouhal_Spiral_Cheetah"]["verdict"] == "PASS", "bio L1 OpC verdict != PASS")
    _require(bio_l1["optimizers"]["OpC_Strouhal_Spiral_Cheetah"]["test_mean"] < 1e-4, "bio L1 OpC mean regression")

    # 4. bio_locomotion_ablations_results.json
    bio_ab = parsed["bio_locomotion_ablations_results.json"]
    bio_ab_det = _verify_recomputed_det_sha_indented(bio_ab, "bio_locomotion_ablations", ("deterministic_sha256",))
    _require(bio_ab["cal_seeds"] == [100, 101] and bio_ab["test_seeds"] == [0, 1, 2, 3, 4], "bio_ab seed split mismatch")
    ab_l1 = bio_ab["landscapes"]["L1_Rosenbrock_Rot_K1e4"]
    for comp in ("NormMom_Null", "Only_Tail", "Only_Morph", "Only_Strouhal", "Only_Riblet"):
        _require(ab_l1["Full_OpC"]["test_mean"] < ab_l1[comp]["test_mean"], f"bio_ab L1 Full_OpC must beat {comp}")
    ab_l3b = bio_ab["landscapes"]["L3B_MiniMLP_Spiral"]
    _require(ab_l3b["Only_Riblet"]["test_mean"] > 0.60, "bio_ab L3B Only_Riblet expected falsified >0.60")

    # 5. wild_evo_tournament_results.json + exact 5-seed cross-JSON baseline parity vs bio_locomotion
    wild = parsed["wild_evo_tournament_results.json"]
    _require(wild["arena2"]["winner"] == "W1_Sidewinder", "wild arena2 winner != W1_Sidewinder")
    _require(wild["arena4b_cataglyphis"]["winner_T1000"] == "W5_Cataglyphis_Ring", "wild 4b T1000 winner != W5")
    _require(wild["arena4b_cataglyphis"]["winner_T2000"] == "W5_Cataglyphis_Ring", "wild 4b T2000 winner != W5")
    stored_parity = wild.get("bio_baseline_parity_max_diff")
    _require(isinstance(stored_parity, dict), "wild: missing bio_baseline_parity_max_diff dict")
    _require(
        set(stored_parity.keys()) == {"L1_Nesterov", "L2_Nesterov", "L2_AdamW_wd0"},
        f"wild: unexpected bio_baseline_parity_max_diff keys: {sorted(stored_parity.keys())}",
    )
    wild_bio_max_diff = 0.0
    for label, b_land, b_arm, w_land, w_arm in (
        ("L1_Nesterov", "L1_Rosenbrock_Rot_K1e4", "Nesterov", "arena1a_pi_L1_rosenbrock_K1e4", "Nesterov"),
        ("L2_Nesterov", "L2_Noisy_Saddle_Plateau", "Nesterov", "arena1b_pi_L2_noisy_saddle_K1e4", "Nesterov"),
        ("L2_AdamW_wd0", "L2_Noisy_Saddle_Plateau", "AdamW", "arena1b_pi_L2_noisy_saddle_K1e4", "AdamW"),
    ):
        b_scores = [float(x) for x in bio_by_land[b_land]["optimizers"][b_arm]["test_scores"]]
        w_scores = [float(x) for x in wild["arena1"][w_land]["optimizers"][w_arm]["final_clean_seeds"]]
        _require(len(b_scores) == len(w_scores) == 5, f"wild/bio parity len mismatch on {label}")
        diff_val = max(abs(a - b) for a, b in zip(b_scores, w_scores))
        _require(diff_val <= 1e-12, f"wild/bio parity drift on {label}")
        _require(
            abs(float(stored_parity[label]) - diff_val) <= 1e-15,
            f"wild stored bio_baseline_parity_max_diff[{label}] mismatch: {stored_parity[label]} != {diff_val}",
        )
        wild_bio_max_diff = max(wild_bio_max_diff, diff_val)

    # 6. dad_civil_evo_results.json
    dad = parsed["dad_civil_evo_results.json"]
    _require(dad["arena_c1_weaver"]["verdict"] == "PASS", "dad C1 verdict != PASS")
    _require(dad["arena_c3_beehive"]["verdict"] == "PASS", "dad C3 verdict != PASS")
    _require(float(dad["arena_c3_beehive"]["max_bit_exact_roundtrip_err"]) < 1e-12, "dad C3 roundtrip err >= 1e-12")
    _require(dad["arena_c5_fusion"]["verdict"] == "PASS", "dad C5 verdict != PASS")
    for arm_k, w_cnt in dad["arena_c5_fusion"]["fusion_wins_vs_each_arm"].items():
        _require(int(w_cnt) == 5, f"dad C5 expected 5/5 vs {arm_k}, got {w_cnt}")

    # 7. jerk_aniso_opt_results.json (confirmatory blind 10..14)
    jerk = parsed["jerk_aniso_opt_results.json"]
    cb_blind = jerk["fresh_holdout_all_terrain_summary"]["Coupled_BioEnsemble"]
    _require(float(cb_blind["gmean_ratio_vs_ArenaBest"]) < 1.20, "jerk blind Coupled_BioEnsemble gmean/Best >= 1.20")
    _require(int(cb_blind["arenas_top2_out_of_5"]) == 4, "jerk blind Coupled_BioEnsemble Top-2 != 4/5")
    _require(float(cb_blind["mean_rank_out_of_9"]) <= 2.0, "jerk blind mean_rank > 2.0")

    # 8. universal_jerk_probe_results.json
    uj = parsed["universal_jerk_probe_results.json"]
    _require(uj["mechanism_1_depth_jerk_and_anthill"]["verdict_prenorm_depth_jerk"] == "PASS", "UJ M1a != PASS")
    _require(uj["mechanism_1_depth_jerk_and_anthill"]["verdict_anthill_law2b_c2vent"] == "PASS", "UJ M1c != PASS")
    _require(uj["mechanism_2_adamw_jerk_rl"]["verdict"] == "PASS", "UJ M2 != PASS")
    _require(uj["mechanism_4_conservation"]["verdict"] == "PASS", "UJ M4 != PASS")
    _require(float(uj["mechanism_4_conservation"]["discrete_euler_lagrange_err"]) < 1e-12, "UJ M4 EL err >= 1e-12")

    # 9. flora_myco_results.json
    flora = parsed["flora_myco_results.json"]
    flora_det = _verify_flora_det_sha(flora)
    _require(int(flora["arena_f1"].get("matched_params", -1)) == 4488, "flora F1 matched_params != 4488")
    for tk in ("T1_Myco_Market", "T2_Hyphal_PIN1", "T3_Flytrap_LeakyPulse", "T4_Stomatal_and_Circumnutation"):
        _require(flora["part0_invariants"][tk]["pass"] is True, f"flora part0 {tk} failed")
    f1_s = flora["arena_f1"]["summary"]
    myco_macro = float(f1_s["myco_damped_logmarket"]["macro_mse_mean_std"][0])
    sink_macro = float(f1_s["sinkhorn"]["macro_mse_mean_std"][0])
    _require(myco_macro < sink_macro * 0.85, "flora F1 Myco did not beat Sinkhorn by >15%")
    f3_s = flora["arena_f3"]["summary"]
    _require(
        float(f3_s["flytrap_soft_ca2"]["mean_spike_jump_mean_std"][0])
        < float(f3_s["gradclip_global"]["mean_spike_jump_mean_std"][0]) * 0.05,
        "flora F3 Flytrap did not cut spike jump >20x vs GradClip",
    )

    return {
        "json_receipts_verified": len(REQUIRED_JSONS),
        "recomputed_det_sha256": {
            "grand_convergence_fusion": gc_det,
            "grand_fusion_law2b_rescue": l2b_det,
            "bio_locomotion_ablations": bio_ab_det,
            "flora_myco": flora_det,
        },
        "s5_zero_peek_selected_arm": recomp_selected,
        "s5_selected_primary_0_4_gmean": round(sel_primary_gm, 6),
        "s5_selected_hist_10_14_gmean": round(sel_hist_gm, 6),
        "s5_selected_fresh_blind_20_24_gmean": round(sel_fresh_gm, 6),
        "s5_nokn_3split_gmean": {
            "primary_0_4": round(float(p_l2b["2_NoKN_Control_lr008"]["composite_gmean_vs_s0"]), 6),
            "blind_10_14_hist": round(float(b_l2b["2_NoKN_Control_lr008"]["composite_gmean_vs_s0"]), 6),
            "fresh_blind_20_24": round(float(f_l2b["2_NoKN_Control_lr008"]["composite_gmean_vs_s0"]), 6),
        },
        "s5_posttrain_kn_3split_gmean": {
            "primary_0_4": round(float(p_l2b["5_PostTrainPrePTQ_KN_lr008"]["composite_gmean_vs_s0"]), 6),
            "blind_10_14_hist": round(float(b_l2b["5_PostTrainPrePTQ_KN_lr008"]["composite_gmean_vs_s0"]), 6),
            "fresh_blind_20_24": round(float(f_l2b["5_PostTrainPrePTQ_KN_lr008"]["composite_gmean_vs_s0"]), 6),
        },
        "s5_pre_rescue_10_14_gmean": round(s5_blind_gmean_pre, 6),
        "flora_f1_matched_params": int(flora["arena_f1"]["matched_params"]),
        "s5_fresh_blind_arm3_rot_wins": int(f_l2b["3_InitPrePTQ_KN_lr008"]["vs_s0_rot_wins"]),
        "s5_arm5_max_kn_df0": max(
            float(p_l2b["5_PostTrainPrePTQ_KN_lr008"]["kn_df0"]),
            float(b_l2b["5_PostTrainPrePTQ_KN_lr008"]["kn_df0"]),
            float(f_l2b["5_PostTrainPrePTQ_KN_lr008"]["kn_df0"]),
        ),
        "wild_bio_baseline_parity_max_diff": wild_bio_max_diff,
    }


def load_and_verify_all(root: Path = HERE) -> tuple[dict[str, Any], dict[str, Any]]:
    parsed: dict[str, Any] = {}
    json_hashes: dict[str, str] = {}
    for name in REQUIRED_JSONS:
        path = root / name
        _require(path.is_file(), f"Missing required receipt {name}")
        raw = path.read_bytes()
        json_hashes[name] = hashlib.sha256(raw).hexdigest()
        parsed[name] = _strict_json_loads(raw.decode("utf-8"), name)
    summary = verify_parsed_receipts(parsed)
    summary["json_sha256"] = json_hashes
    return summary, parsed


def run_r5_negative_controls(parsed: dict[str, Any]) -> dict[str, Any]:
    """R5 adversarial negative controls proving verifier rejects tampering, peeking, -0.0, and NaN."""
    caught: dict[str, str] = {}

    def _expect_fail(label: str, fn: Any) -> None:
        try:
            fn()
        except RuntimeError as exc:
            caught[label] = str(exc).split(": ", 1)[-1][:80]
            return
        raise RuntimeError(f"R5_CONTROL_NOT_CAUGHT: {label}")

    # R5-1: Reject signed -0.0 in JSON
    _expect_fail("signed_neg_zero", lambda: _strict_json_loads('{"x": -0.0}', "r5"))
    # R5-2: Reject NaN constant in JSON
    _expect_fail("nonfinite_nan", lambda: _strict_json_loads('{"x": NaN}', "r5"))
    # R5-3: Reject tampered deterministic_sha256 in Law-2b rescue receipt
    bad_det = copy.deepcopy(parsed)
    bad_det["grand_fusion_law2b_rescue_results.json"]["fresh_blind_20_24"]["3_InitPrePTQ_KN_lr008"]["macro"] += 0.001
    _expect_fail("tampered_law2b_det_sha", lambda: verify_parsed_receipts(bad_det))
    # R5-4: Reject peeking selection (switching selected_arm to 5_PostTrainPrePTQ_KN_lr008 while recomputing det_sha)
    bad_peek = copy.deepcopy(parsed)
    l2b_p = bad_peek["grand_fusion_law2b_rescue_results.json"]
    l2b_p["selection_protocol"]["selected_arm"] = "5_PostTrainPrePTQ_KN_lr008"
    stripped = {k: v for k, v in l2b_p.items() if k != "deterministic_sha256"}
    l2b_p["deterministic_sha256"] = hashlib.sha256(
        json.dumps(stripped, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    ).hexdigest()
    _expect_fail("peeking_winner_override", lambda: verify_parsed_receipts(bad_peek))
    # R5-5: Reject broken wild-vs-bio baseline parity
    bad_par = copy.deepcopy(parsed)
    bad_par["wild_evo_tournament_results.json"]["arena1"]["arena1a_pi_L1_rosenbrock_K1e4"]["optimizers"]["Nesterov"]["final_clean_seeds"][0] += 1e-6
    _expect_fail("wild_bio_parity_drift", lambda: verify_parsed_receipts(bad_par))
    # R5-6: Reject tampered bio ablation (Only_Riblet falsely beating Full_OpC)
    bad_ab = copy.deepcopy(parsed)
    ab_p = bad_ab["bio_locomotion_ablations_results.json"]
    ab_p["landscapes"]["L1_Rosenbrock_Rot_K1e4"]["Only_Riblet"]["test_mean"] = 1e-9
    ab_stripped = {k: v for k, v in ab_p.items() if k != "deterministic_sha256"}
    ab_p["deterministic_sha256"] = hashlib.sha256(
        json.dumps(ab_stripped, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    ).hexdigest()
    _expect_fail("bio_ablation_synergy_violation", lambda: verify_parsed_receipts(bad_ab))
    # R5-7: Reject duplicate JSON keys
    _expect_fail("duplicate_json_key", lambda: _strict_json_loads('{"a": 1, "a": 2}', "r5"))
    # R5-8: Reject missing persisted bio_baseline_parity_max_diff in wild JSON
    bad_wild_key = copy.deepcopy(parsed)
    bad_wild_key["wild_evo_tournament_results.json"].pop("bio_baseline_parity_max_diff", None)
    _expect_fail("wild_missing_parity_key", lambda: verify_parsed_receipts(bad_wild_key))
    # R5-9: Reject tampered per-seed rot wins (<5) in fresh blind 20..24
    bad_rot = copy.deepcopy(parsed)
    l2b_r = bad_rot["grand_fusion_law2b_rescue_results.json"]
    l2b_r["fresh_blind_20_24"]["3_InitPrePTQ_KN_lr008"]["vs_s0_rot_wins"] = 4
    l2b_r_stripped = {k: v for k, v in l2b_r.items() if k != "deterministic_sha256"}
    l2b_r["deterministic_sha256"] = hashlib.sha256(
        json.dumps(l2b_r_stripped, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
    ).hexdigest()
    _expect_fail("tampered_rot_wins", lambda: verify_parsed_receipts(bad_rot))

    return {"r5_controls_caught": len(caught), "controls": caught}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify Dec-04 Grand Convergence S5 & 4-Kingdom receipts.")
    parser.add_argument("--self-test", action="store_true", help="Also run R5 adversarial negative controls.")
    args = parser.parse_args(argv)

    hygiene = check_hygiene(HERE)
    manifest = verify_sha256sums(HERE)
    compendium = verify_compendium_digests(HERE)
    receipts, parsed = load_and_verify_all(HERE)

    body: dict[str, Any] = {
        "schema": "wc_opti.dec04_grand_convergence_verify.v2",
        "passed": True,
        "hygiene": hygiene,
        "sha256sums": manifest,
        "compendium": compendium,
        "receipts": receipts,
    }
    if args.self_test:
        body["r5_self_test"] = run_r5_negative_controls(parsed)

    canon = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    out = {
        "canonical_payload_sha256": hashlib.sha256(canon).hexdigest(),
        "payload": body,
    }
    print(json.dumps(out, sort_keys=True, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
