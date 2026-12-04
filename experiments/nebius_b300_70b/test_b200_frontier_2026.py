#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic Unit, Boundary, Real-Receipt & R5 Tamper-Detection Suite for 2026 3-Arch B200 Study (0 GPU)."""
from __future__ import annotations

import ast
import contextlib
import copy
import hashlib
import io
import json
import math
import statistics
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import verify_b200_frontier_2026 as vf  # noqa: E402


def _make_one_model(mkey: str) -> dict[str, Any]:
    n_layers = vf.EXPECTED_MODEL_LAYERS[mkey]
    if mkey == "ministral3_14b":
        layer_specs = [
            (f"L{i}_dense", [("q_proj", 256, 256), ("k_proj", 128, 256), ("v_proj", 128, 256),
                             ("o_proj", 256, 256), ("gate_proj", 512, 256), ("up_proj", 512, 256),
                             ("down_proj", 256, 512)])
            for i in range(5)
        ]
        bt_list = ["dense_attn_mlp"] * n_layers
        params_b = 13.5
    elif mkey == "gpt_oss_20b":
        layer_specs = [
            (f"L{i}_moe", [("q_proj", 256, 256), ("k_proj", 128, 256), ("v_proj", 128, 256),
                           ("o_proj", 256, 256), ("expert0_gate_up", 512, 256)])
            for i in range(4)
        ]
        bt_list = ["moe_sliding_attention" if i % 2 == 0 else "moe_full_attention" for i in range(n_layers)]
        params_b = 20.9
    else:
        layer_specs = [
            ("L0_mamba", [("mamba_in_proj", 512, 256), ("mamba_out_proj", 256, 256)]),
            ("L1_moe", [("shared_up_proj", 512, 256), ("shared_down_proj", 256, 512), ("expert0_up_proj", 256, 256)]),
            ("L5_attn", [("q_proj", 256, 256), ("k_proj", 128, 256), ("v_proj", 128, 256), ("o_proj", 256, 256)]),
            ("L12_attn", [("q_proj", 256, 256), ("k_proj", 128, 256), ("v_proj", 128, 256), ("o_proj", 256, 256)]),
            ("L20_mamba", [("mamba_in_proj", 512, 256), ("mamba_out_proj", 256, 256)]),
            ("L30_mamba", [("mamba_in_proj", 512, 256), ("mamba_out_proj", 256, 256)]),
            ("L40_moe", [("shared_up_proj", 512, 256), ("shared_down_proj", 256, 512), ("expert0_up_proj", 256, 256)]),
            ("L51_moe", [("shared_up_proj", 512, 256), ("shared_down_proj", 256, 512), ("expert0_up_proj", 256, 256)]),
        ]
        bt_list = (["full_attention"] * 6) + (["mamba2_ssm"] * 23) + (["relu2_moe"] * 23)
        params_b = 31.6

    a1: dict[str, Any] = {}
    proj_shapes: dict[str, tuple[int, int]] = {}
    for lkey, projs in layer_specs:
        ld: dict[str, Any] = {}
        for pname, mr, kc in projs:
            proj_shapes[pname] = (mr, kc)
            qm: dict[str, Any] = {}
            for qname, ref_bpw in (("nvfp4_g16", 4.50), ("int4_g64", 4.25)):
                b1 = round(vf.compute_sih_col_bpw(1, mr, kc, 16, ref_bpw), 6)
                b4 = round(vf.compute_sih_col_bpw(4, mr, kc, 16, ref_bpw), 6)
                qm[qname] = {
                    "id": {"bpw": ref_bpw, "raw_sqnr_db": 22.0, "net_sqnr_db": 22.0, "rel_out_l2": 0.08},
                    "s14_u64": {"bpw": ref_bpw, "raw_sqnr_db": 23.8, "net_sqnr_db": 23.8, "rel_out_l2": 0.065},
                    "d_star_id": {"bpw": ref_bpw, "raw_sqnr_db": 24.1, "net_sqnr_db": 24.1, "rel_out_l2": 0.062},
                    "d_star_u64": {"bpw": ref_bpw, "raw_sqnr_db": 25.2, "net_sqnr_db": 25.2, "rel_out_l2": 0.055},
                    "d_star_sih_col_k1": {
                        "bpw": b1,
                        "raw_sqnr_db": 25.6,
                        "net_sqnr_db": round(25.6 - vf.RATE_SLOPE_DB_PER_BIT * (b1 - ref_bpw), 4),
                        "rel_out_l2": 0.052,
                    },
                    "d_star_sih_col_k4": {
                        "bpw": b4,
                        "raw_sqnr_db": 26.2,
                        "net_sqnr_db": round(26.2 - vf.RATE_SLOPE_DB_PER_BIT * (b4 - ref_bpw), 4),
                        "rel_out_l2": 0.049,
                    },
                    "r5_wrong_inv": {"bpw": ref_bpw, "raw_sqnr_db": 3.5, "net_sqnr_db": 3.5, "rel_out_l2": 0.67},
                    "r5_shuffled_d_star": {"bpw": ref_bpw, "raw_sqnr_db": 18.0, "net_sqnr_db": 18.0, "rel_out_l2": 0.12},
                }
            ld[pname] = {"stats": {"shape": [mr, kc]}, "quant": qm}
        a1[lkey] = ld

    layers_b: list[dict[str, Any]] = []
    for i in range(n_layers):
        ks_val = float(1000 + (n_layers - i) * 10)
        layers_b.append(
            {
                "layer": i,
                "depth_frac": round(i / max(n_layers - 1, 1), 6),
                "block_type": bt_list[i],
                "residual_spectrum": {
                    "participation_ratio": round(20.0 + 0.1 * i, 4),
                    "stable_rank": round(9.0 + 0.05 * i, 4),
                    "kappa_64": round(300.0 + float(i), 2),
                },
                "cal_input_outliers": {"in_attn": {"kappa_sigma": ks_val}},
                "weight_spectra": {"q_proj": {"bbp_edge_ratio": 2.4, "weight_kurtosis_excess": 1.1}},
                "krein_circuit": {"krein_signature_asym": 0.01, "commutator_non_normality": 0.30},
            }
        )
    prs = [l["residual_spectrum"]["participation_ratio"] for l in layers_b]
    srs = [l["residual_spectrum"]["stable_rank"] for l in layers_b]
    k64s = [l["residual_spectrum"]["kappa_64"] for l in layers_b]
    kss = [l["cal_input_outliers"]["in_attn"]["kappa_sigma"] for l in layers_b]
    top_out = sorted(range(n_layers), key=lambda idx: kss[idx], reverse=True)[:4]
    by_bt: dict[str, list[dict[str, Any]]] = {}
    for lrec in layers_b:
        by_bt.setdefault(lrec["block_type"], []).append(lrec)
    bt_sum: dict[str, Any] = {}
    for bt, items in sorted(by_bt.items()):
        bt_sum[bt] = {
            "count": len(items),
            "pr_mean": round(statistics.mean(x["residual_spectrum"]["participation_ratio"] for x in items), 3),
            "stable_rank_mean": round(statistics.mean(x["residual_spectrum"]["stable_rank"] for x in items), 3),
            "kappa_64_median": round(statistics.median(x["residual_spectrum"]["kappa_64"] for x in items), 2),
            "max_kappa_sigma_median": round(statistics.median(x["cal_input_outliers"]["in_attn"]["kappa_sigma"] for x in items), 2),
            "weight_bbp_edge_ratio_mean": 2.4,
            "weight_kurtosis_mean": 1.1,
            "krein_asym_mean": 0.01,
            "krein_nn_mean": 0.30,
        }

    _, sih_nv_bpw = vf._compute_subset_bpw_from_shapes(mkey, proj_shapes, layers_b, set(top_out), 4.50, True)
    _, sih_i4_bpw = vf._compute_subset_bpw_from_shapes(mkey, proj_shapes, layers_b, set(top_out), 4.25, True)

    base_nll = 1.75
    def _en(nll: float, bpw: float) -> dict[str, Any]:
        return {
            "nll": round(nll, 6),
            "ppl": round(math.exp(nll), 4),
            "delta_nll_vs_bf16": round(nll - base_nll, 6),
            "delta_ppl_vs_bf16": round(math.exp(nll) - math.exp(base_nll), 4),
            "extra_runtime_ops": 0,
            "model_avg_bpw": round(bpw, 6),
            "scored_tokens": 1000,
        }

    nvml = {
        "steps": 20,
        "total_tokens": 10240,
        "wall_s": 2.0,
        "tok_per_s": 5120.0,
        "avg_power_w": 550.0,
        "energy_j": 1100.0,
        "energy_wh": round(1100.0 / 3600.0, 5),
        "tok_per_j": round(10240.0 / 1100.0, 4),
        "peak_temp_c": 42.0,
        "max_mem_used_gib": 35.0,
        "throttle_mask_hex": "0x0",
        "poll_ok": 40,
        "poll_fail": 0,
        "thr_ok": 40,
        "thr_fail": 0,
        "telemetry_complete": True,
    }

    return {
        "model_key": mkey,
        "hf_id": f"org/{mkey}",
        "family": "test_family",
        "params_b": params_b,
        "architecture": {"num_hidden_layers": n_layers, "hidden_size": 256},
        "timing_and_vram": {"loaded_vram_gib": 25.0, "teardown_vram_mib": 12.0},
        "arm_a0_fp64_exact_and_obstructions": {
            "full_free_gauge_max_abs_diff": 2.0e-15,
            "r5_wrong_inv_max_abs_diff": 1.5,
            "new_obstruction_max_abs_diff": 0.25,
            "invariance_pass": True,
            "obstructions_pass": True,
            "extra_runtime_ops": 0,
        },
        "arm_a1_projections": a1,
        "arm_a2_e2e_nll": {
            "bf16_exact": {"nll": base_nll, "ppl": round(math.exp(base_nll), 4), "scored_tokens": 1000},
            "bf16_full_free_gauge_folded": {
                "nll": base_nll,
                "ppl": round(math.exp(base_nll), 4),
                "delta_nll_vs_bf16": 0.0,
                "scored_tokens": 1000,
            },
            "nvfp4_g16_id": _en(1.82, 4.50),
            "nvfp4_g16_quarot_r2": _en(1.81, 4.50),
            "nvfp4_g16_full_free_gauge": _en(1.78, 4.50),
            "nvfp4_g16_full_free_gauge_sih_top": _en(1.775, sih_nv_bpw),
            "nvfp4_g16_r5_wrong_inv_vo": _en(3.50, 4.50),
            "nvfp4_g16_r5_shuffled_d_star": _en(2.05, 4.50),
            "int4_g64_id": _en(1.88, 4.25),
            "int4_g64_quarot_r2": _en(1.86, 4.25),
            "int4_g64_full_free_gauge": _en(1.80, 4.25),
            "int4_g64_full_free_gauge_sih_top": _en(1.795, sih_i4_bpw),
        },
        "arm_a3_nvml_telemetry": {
            "prefill_bf16_baseline": copy.deepcopy(nvml),
            "prefill_bf16_full_free_gauge_folded": copy.deepcopy(nvml),
            "prefill_tok_s_ratio_fg_over_base": 1.0,
            "prefill_tok_j_ratio_fg_over_base": 1.0,
        },
        "arm_b": {
            "summary": {
                "num_layers": n_layers,
                "pr_mean": round(statistics.mean(prs), 3),
                "pr_min": round(min(prs), 3),
                "pr_min_layer": min(range(n_layers), key=lambda i: prs[i]),
                "stable_rank_mean": round(statistics.mean(srs), 3),
                "kappa_64_median": round(statistics.median(k64s), 2),
                "kappa_64_max": round(max(k64s), 2),
                "kappa_64_max_layer": max(range(n_layers), key=lambda i: k64s[i]),
                "kappa_sigma_max": round(max(kss), 2),
                "kappa_sigma_max_layer": max(range(n_layers), key=lambda i: kss[i]),
                "top_outlier_layers": top_out,
                "by_block_type": bt_sum,
            },
            "layers": layers_b,
        },
    }


def _make_synthetic_raw() -> dict[str, Any]:
    return {
        "schema_version": vf.EXPECTED_RAW_SCHEMA,
        "hardware": {"gpu_name": "NVIDIA B200", "vram_gib": 178.36},
        "compute_accounting": {
            "hourly_rate_usd": 6.25,
            "hard_cap_usd": 10.0,
            "total_wall_s": 900.0,
            "estimated_modal_spend_usd": 1.5625,
            "nebius_spent_usd": 0.0,
            "nebius_instances": 0,
            "peak_vram_gib": 60.0,
            "teardown_vram_mib": 14.0,
        },
        "prompts": {
            "cal_count": 16,
            "eval_count": 8,
            "cal_sha256": "1" * 64,
            "eval_sha256": "2" * 64,
        },
        "published_prior_anchors": {"qwen3_14b": {"pr_mean": 12.59}},
        "models": {mk: _make_one_model(mk) for mk in vf.EXPECTED_MODELS},
    }


def _make_valid_report(verdict: dict[str, Any]) -> str:
    min_a3 = verdict["models"]["ministral3_14b"]["arm_a3_nvml_summary"]
    nem_bt = verdict["models"]["nemotron_3p5_lightning_30b"]["arm_b_summary"]["by_block_type"]
    nem_fold = verdict["models"]["nemotron_3p5_lightning_30b"]["arm_a2_e2e_rederived"]["bf16_full_free_gauge_folded"]
    gpt_a1 = verdict["models"]["gpt_oss_20b"]["arm_a1_rederived"]["nvfp4_g16"]
    nem_a1_nv = verdict["models"]["nemotron_3p5_lightning_30b"]["arm_a1_rederived"]["nvfp4_g16"]
    nem_a1_i4 = verdict["models"]["nemotron_3p5_lightning_30b"]["arm_a1_rederived"]["int4_g64"]
    g1 = verdict["gates"]["G1_hardware_budget_teardown"]
    return "\n".join(
        [
            f"raw={verdict['raw_data_sha256']} payload={verdict['payload_sha256']} verdict={verdict['verdict_label']}",
            f"vram alloc={g1['allocated_peak_vram_gib']:.3f} nvml={g1['nvml_peak_used_gib']:.3f}",
            f"ministral mem={min_a3['prefill_bf16_baseline']['max_mem_used_gib']:.3f} "
            f"{min_a3['prefill_bf16_baseline']['peak_temp_c']:.1f} C / "
            f"{min_a3['prefill_bf16_full_free_gauge_folded']['peak_temp_c']:.1f} C 0x4 SwPowerCap",
            f"nemotron fold={nem_fold['delta_nll_vs_bf16']:+.5f} quantized_subset_bpw simulated fake-quant",
            f"deltas {gpt_a1['delta_d_star_u64_vs_id_db']:+.2f} {gpt_a1['delta_sih_col_k1_net_vs_id_db']:+.2f} "
            f"{nem_a1_nv['delta_sih_col_k1_net_vs_id_db']:+.2f} {nem_a1_nv['delta_sih_col_k4_net_vs_id_db']:+.2f} "
            f"{nem_a1_i4['delta_sih_col_k4_net_vs_id_db']:+.2f}",
            f"| Nemotron-3.5 Full Attn | {nem_bt['full_attention']['pr_min']:.3f}@L{nem_bt['full_attention']['pr_min_layer']} "
            f"| {nem_bt['full_attention']['kappa_64_max']:,.0f}@L{nem_bt['full_attention']['kappa_64_max_layer']} |",
            f"| Nemotron-3.5 ReLU^2 MoE | {nem_bt['relu2_moe']['pr_min']:.3f}@L{nem_bt['relu2_moe']['pr_min_layer']} "
            f"| {nem_bt['relu2_moe']['kappa_64_max']:,.0f}@L{nem_bt['relu2_moe']['kappa_64_max_layer']} |",
        ]
    ) + "\n"


class TestFrontier2026Verifier(unittest.TestCase):
    real_raw: dict[str, Any]
    real_sha: str
    real_verdict: dict[str, Any]

    @classmethod
    def setUpClass(cls) -> None:
        raw_path = HERE / "raw_b200_frontier_2026.json"
        cls.real_sha = hashlib.sha256(raw_path.read_bytes()).hexdigest()
        cls.real_raw = vf.load_json_strict(raw_path)
        cls.real_verdict = vf.verify_and_derive(cls.real_raw, cls.real_sha)

    def _assert_err(self, fn: Any, expected_code: str) -> None:
        with self.assertRaises(vf.VerificationError) as ctx:
            fn()
        self.assertEqual(ctx.exception.code, expected_code)

    def test_valid_synthetic_verdict_and_boundaries(self) -> None:
        raw = _make_synthetic_raw()
        v1 = vf.verify_and_derive(raw, "a" * 64)
        v2 = vf.verify_and_derive(raw, "a" * 64)
        self.assertTrue(v1["engineering_integrity_passed"])
        self.assertTrue(v1["overall_pass"])
        self.assertEqual(v1["verdict_label"], "ALL_GATES_PASS")
        self.assertEqual(v1["gates"]["G6_arm_b_cross_arch_tomography_complete"]["total_layers_analyzed"], 116)
        self.assertEqual(vf.canonical_json_bytes(v1), vf.canonical_json_bytes(v2))
        self.assertTrue(vf._strict_json_eq(v1, v2))

        # Exact inclusive boundaries must pass (kills <= to < and >= to > mutants)
        rb = copy.deepcopy(raw)
        rb["hardware"]["vram_gib"] = 135.0
        rb["compute_accounting"]["hard_cap_usd"] = 10.0
        rb["compute_accounting"]["total_wall_s"] = 5760.0
        rb["compute_accounting"]["estimated_modal_spend_usd"] = 10.0
        rb["compute_accounting"]["teardown_vram_mib"] = 64.0
        m0 = rb["models"]["ministral3_14b"]
        m0["timing_and_vram"]["teardown_vram_mib"] = 0.0
        m0["arm_a0_fp64_exact_and_obstructions"]["full_free_gauge_max_abs_diff"] = 1e-12
        m0["arm_a2_e2e_nll"]["bf16_full_free_gauge_folded"]["delta_nll_vs_bf16"] = 0.05
        m0["arm_a2_e2e_nll"]["bf16_full_free_gauge_folded"]["nll"] = 1.80
        m0["arm_a2_e2e_nll"]["bf16_full_free_gauge_folded"]["ppl"] = round(math.exp(1.80), 4)
        m0["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["poll_ok"] = 10
        m0["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["thr_ok"] = 10
        m0["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["peak_temp_c"] = 10.0
        m0["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["max_mem_used_gib"] = 0.5
        m0["arm_a3_nvml_telemetry"]["prefill_bf16_full_free_gauge_folded"]["peak_temp_c"] = 100.0
        m0["arm_a3_nvml_telemetry"]["prefill_bf16_full_free_gauge_folded"]["max_mem_used_gib"] = 200.0
        m0["arm_a3_nvml_telemetry"]["prefill_bf16_full_free_gauge_folded"]["throttle_mask_hex"] = "0x4"
        vb = vf.verify_and_derive(rb, "a" * 64)
        self.assertTrue(vb["engineering_integrity_passed"])
        self.assertFalse(vb["overall_pass"])
        self.assertEqual(vb["verdict_label"], "PARTIAL_ARCHITECTURE_DEPENDENT")
        self.assertEqual(vb["gates"]["G5_nvml_20hz_complete_3arch"]["sw_power_cap_0x4_count"], 1)

        # Boundary: teardown_mib == 0.0 and in-frame td_mib == exact cap
        rb2 = copy.deepcopy(raw)
        rb2["compute_accounting"]["teardown_vram_mib"] = 0.0
        rb2["models"]["ministral3_14b"]["timing_and_vram"]["teardown_vram_mib"] = 25.0 * 1024.0 * vf.IN_FRAME_TEARDOWN_FRAC_CAP
        rb2["models"]["ministral3_14b"]["arm_a0_fp64_exact_and_obstructions"]["full_free_gauge_max_abs_diff"] = 0.0
        vf.verify_and_derive(rb2, "a" * 64)

        # FALSIFIED_OR_INCOMPLETE branch when MoE fails E2E
        rb3 = copy.deepcopy(raw)
        rb3["models"]["gpt_oss_20b"]["arm_a2_e2e_nll"]["nvfp4_g16_full_free_gauge"] = copy.deepcopy(
            rb3["models"]["gpt_oss_20b"]["arm_a2_e2e_nll"]["nvfp4_g16_id"]
        )
        v3 = vf.verify_and_derive(rb3, "a" * 64)
        self.assertEqual(v3["verdict_label"], "FALSIFIED_OR_INCOMPLETE")

    def test_real_b200_receipts_honest_partial_verdict(self) -> None:
        v = self.real_verdict
        self.assertTrue(v["engineering_integrity_passed"])
        self.assertFalse(v["overall_pass"])
        self.assertEqual(v["verdict_label"], "PARTIAL_ARCHITECTURE_DEPENDENT")
        self.assertTrue(v["gates"]["G1_hardware_budget_teardown"]["pass"])
        self.assertFalse(v["gates"]["G2_exact_fp64_3arch_invariance_and_new_obstructions"]["pass"])
        self.assertEqual(
            v["gates"]["G2_exact_fp64_3arch_invariance_and_new_obstructions"]["bf16_fold_drift_exceeds_5e3_models"],
            ["nemotron_3p5_lightning_30b"],
        )
        self.assertFalse(v["gates"]["G3_arm_a1_layerwise_dstar_and_r5_3arch"]["pass"])
        self.assertFalse(v["gates"]["G4_arm_a2_e2e_nll_and_r5_3arch"]["pass"])
        self.assertTrue(v["gates"]["G4_arm_a2_e2e_nll_and_r5_3arch"]["moe_hybrid_subset_pass"])
        self.assertTrue(v["gates"]["G5_nvml_20hz_complete_3arch"]["pass"])
        self.assertEqual(v["gates"]["G5_nvml_20hz_complete_3arch"]["sw_power_cap_0x4_count"], 3)
        self.assertTrue(v["gates"]["G6_arm_b_cross_arch_tomography_complete"]["pass"])
        self.assertAlmostEqual(v["gates"]["G1_hardware_budget_teardown"]["nvml_peak_used_gib"], 104.471, places=3)
        self.assertAlmostEqual(
            v["models"]["ministral3_14b"]["arm_a3_nvml_summary"]["prefill_bf16_baseline"]["max_mem_used_gib"],
            33.523,
            places=3,
        )
        nem_bt = v["models"]["nemotron_3p5_lightning_30b"]["arm_b_summary"]["by_block_type"]
        self.assertEqual(nem_bt["full_attention"]["pr_min_layer"], 12)
        self.assertEqual(nem_bt["relu2_moe"]["pr_min_layer"], 13)

    def test_primitive_and_helper_guards(self) -> None:
        self._assert_err(lambda: vf.require_strict_int(True, "b"), "TYPE_NOT_INT")
        self._assert_err(lambda: vf.require_strict_int(1.5, "f"), "TYPE_NOT_INT")
        self._assert_err(lambda: vf.require_finite_float(True, "b"), "TYPE_NOT_NUMBER")
        self._assert_err(lambda: vf.require_finite_float("1", "s"), "TYPE_NOT_NUMBER")
        self._assert_err(lambda: vf.require_finite_float(float("nan"), "n"), "NONFINITE_FLOAT")
        self._assert_err(lambda: vf.require_finite_float(float("inf"), "i"), "NONFINITE_FLOAT")
        self._assert_err(lambda: vf.require_nonempty_str("", "e"), "BAD_STR")
        self._assert_err(lambda: vf.require_nonempty_str(123, "i"), "BAD_STR")
        self._assert_err(lambda: vf.require_sha256_hex("abc", "s"), "BAD_SHA256")
        self._assert_err(lambda: vf.require_sha256_hex("g" * 64, "s"), "BAD_SHA256")
        self._assert_err(lambda: vf._req({}, "k", "ctx"), "MISSING_KEY")
        self._assert_err(lambda: vf._req([], "k", "ctx"), "MISSING_KEY")  # type: ignore[arg-type]

        # _require_close exact boundary passes, above fails
        vf._require_close(0.5, 0.0, 0.5, "C", "ok")
        self._assert_err(lambda: vf._require_close(0.6, 0.0, 0.5, "C", "bad"), "C")

        # compute_sih_col_bpw exact boundaries & invalid shapes
        self.assertGreater(vf.compute_sih_col_bpw(1, 1, 64, 16, 4.5), 4.5)
        self._assert_err(lambda: vf.compute_sih_col_bpw(0, 1, 64, 16, 4.5), "BAD_SIH_SHAPE")
        self._assert_err(lambda: vf.compute_sih_col_bpw(64, 1, 64, 16, 4.5), "BAD_SIH_SHAPE")
        self._assert_err(lambda: vf.compute_sih_col_bpw(1, 0, 64, 16, 4.5), "BAD_SIH_SHAPE")

        # mp_median_check & _check_mp1_bounds
        self.assertAlmostEqual(vf.mp_median_check(1.0), 0.652776, places=5)
        self._assert_err(lambda: vf.mp_median_check(0.0), "BAD_GAMMA")
        self._assert_err(lambda: vf.mp_median_check(1.01), "BAD_GAMMA")
        vf._check_mp1_bounds(0.65)
        vf._check_mp1_bounds(0.66)
        self._assert_err(lambda: vf._check_mp1_bounds(0.649), "MP_MED_FAIL")
        self._assert_err(lambda: vf._check_mp1_bounds(0.661), "MP_MED_FAIL")

        # _strict_json_eq type, dict keys, list len, -0.0 vs +0.0
        self.assertFalse(vf._strict_json_eq(1, True))
        self.assertFalse(vf._strict_json_eq({"a": 1}, {"b": 1}))
        self.assertFalse(vf._strict_json_eq([1], [1, 2]))
        self.assertFalse(vf._strict_json_eq(-0.0, 0.0))
        self.assertTrue(vf._strict_json_eq([0.0, {"k": 1}], [0.0, {"k": 1}]))

        # _parse_throttle_hex boundaries
        self.assertEqual(vf._parse_throttle_hex("0x0", "t"), ("0x0", 0))
        self.assertEqual(vf._parse_throttle_hex("0x4", "t"), ("0x4", 4))
        self._assert_err(lambda: vf._parse_throttle_hex("0x", "t"), "NVML_BAD_THROTTLE_HEX")
        self._assert_err(lambda: vf._parse_throttle_hex("4", "t"), "NVML_BAD_THROTTLE_HEX")
        self._assert_err(lambda: vf._parse_throttle_hex("0x40", "t"), "NVML_FATAL_THROTTLE")

    def test_strict_json_loader_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "dup.json"
            p.write_text('{"a": 1, "a": 2}\n', encoding="utf-8")
            self._assert_err(lambda: vf.load_json_strict(p), "JSON_DUP_KEY")

            p2 = Path(td) / "nan.json"
            p2.write_text('{"x": NaN}\n', encoding="utf-8")
            self._assert_err(lambda: vf.load_json_strict(p2), "JSON_CONST_FORBIDDEN")

            p3 = Path(td) / "crlf.json"
            p3.write_bytes(b'{"x": 1}\r\n')
            self._assert_err(lambda: vf.load_json_strict(p3), "CRLF_FORBIDDEN")

            p4 = Path(td) / "overflow.json"
            p4.write_text('{"x": 1e999}\n', encoding="utf-8")
            self._assert_err(lambda: vf.load_json_strict(p4), "JSON_NONFINITE")

            p5 = Path(td) / "underflow.json"
            p5.write_text('{"x": 1e-999}\n', encoding="utf-8")
            self._assert_err(lambda: vf.load_json_strict(p5), "JSON_UNDERFLOW")

            p6 = Path(td) / "zero.json"
            p6.write_text('{"x": 0.0}\n', encoding="utf-8")
            self.assertEqual(vf.load_json_strict(p6), {"x": 0.0})

    def test_root_and_accounting_r5_guards(self) -> None:
        self._assert_err(lambda: vf.verify_and_derive([], "a" * 64), "RAW_NOT_DICT")  # type: ignore[arg-type]

        raw = _make_synthetic_raw()
        raw["schema_version"] = "wrong.v0"
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BAD_SCHEMA")

        raw = _make_synthetic_raw()
        raw["prompts"]["eval_sha256"] = raw["prompts"]["cal_sha256"]
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "PROMPTS_INVALID")

        raw = _make_synthetic_raw()
        raw["compute_accounting"]["total_wall_s"] = 0.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BAD_WALL_OR_RATE")

        raw = _make_synthetic_raw()
        raw["compute_accounting"]["estimated_modal_spend_usd"] = 2.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "SPEND_MISMATCH")

        raw = _make_synthetic_raw()
        raw["compute_accounting"]["hard_cap_usd"] = 10.5
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "CAP_TOO_HIGH")

        raw = _make_synthetic_raw()
        raw["compute_accounting"]["total_wall_s"] = 6480.0
        raw["compute_accounting"]["estimated_modal_spend_usd"] = 11.25
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BUDGET_EXCEEDED")

        raw = _make_synthetic_raw()
        raw["compute_accounting"]["nebius_instances"] = 1
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NEBIUS_NONZERO")

        raw = _make_synthetic_raw()
        raw["hardware"]["vram_gib"] = 134.9
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "VRAM_TOO_SMALL")

        raw = _make_synthetic_raw()
        raw["compute_accounting"]["peak_vram_gib"] = 0.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BAD_ALLOC_PEAK_VRAM")

        raw = _make_synthetic_raw()
        raw["compute_accounting"]["teardown_vram_mib"] = 64.1
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "TEARDOWN_VRAM_HIGH")

        raw = _make_synthetic_raw()
        raw["compute_accounting"]["teardown_vram_mib"] = -0.1
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "TEARDOWN_VRAM_HIGH")

    def test_model_a0_a1_r5_guards(self) -> None:
        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["params_b"] = 0.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BAD_PARAMS_B")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["architecture"]["num_hidden_layers"] = 39
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "MODEL_LAYERS_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["timing_and_vram"]["loaded_vram_gib"] = 0.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BAD_LOADED_VRAM")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["timing_and_vram"]["teardown_vram_mib"] = 3000.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "MODEL_TEARDOWN_HIGH")

        # Arm A0
        raw = _make_synthetic_raw()
        raw["models"]["gpt_oss_20b"]["arm_a0_fp64_exact_and_obstructions"]["invariance_pass"] = False
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "FP64_INV_FAIL")

        raw = _make_synthetic_raw()
        raw["models"]["gpt_oss_20b"]["arm_a0_fp64_exact_and_obstructions"]["obstructions_pass"] = False
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "FP64_OBS_FAIL")

        raw = _make_synthetic_raw()
        raw["models"]["gpt_oss_20b"]["arm_a0_fp64_exact_and_obstructions"]["extra_runtime_ops"] = 1
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NONZERO_OPS")

        raw = _make_synthetic_raw()
        raw["models"]["gpt_oss_20b"]["arm_a0_fp64_exact_and_obstructions"]["full_free_gauge_max_abs_diff"] = 1e-6
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "FP64_INV_TOO_LARGE")

        raw = _make_synthetic_raw()
        raw["models"]["gpt_oss_20b"]["arm_a0_fp64_exact_and_obstructions"]["full_free_gauge_max_abs_diff"] = -1e-16
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "FP64_INV_TOO_LARGE")

        raw = _make_synthetic_raw()
        raw["models"]["nemotron_3p5_lightning_30b"]["arm_a0_fp64_exact_and_obstructions"]["new_obstruction_max_abs_diff"] = 1e-4
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "FP64_OBS_TOO_SMALL")

        raw = _make_synthetic_raw()
        del raw["models"]["gpt_oss_20b"]["arm_a0_fp64_exact_and_obstructions"]["full_free_gauge_max_abs_diff"]
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "FP64_KEYS_MISSING")

        # Arm A1
        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a1_projections"]["L0_dense"]["q_proj"]["stats"]["shape"] = [256]
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BAD_PROJ_SHAPE")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a1_projections"]["L0_dense"]["q_proj"]["stats"]["shape"] = [256, 32]
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BAD_PROJ_DIMS")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a1_projections"]["L0_dense"]["q_proj"]["stats"]["shape"] = [0, 64]
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BAD_PROJ_DIMS")

        # Exact boundary [1, 64] must pass shape check
        raw = _make_synthetic_raw()
        p0 = raw["models"]["ministral3_14b"]["arm_a1_projections"]["L0_dense"]["q_proj"]
        p0["stats"]["shape"] = [1, 64]
        for qn, ref in (("nvfp4_g16", 4.50), ("int4_g64", 4.25)):
            for kc, op in ((1, "d_star_sih_col_k1"), (4, "d_star_sih_col_k4")):
                b = round(vf.compute_sih_col_bpw(kc, 1, 64, 16, ref), 6)
                p0["quant"][qn][op]["bpw"] = b
                p0["quant"][qn][op]["net_sqnr_db"] = round(p0["quant"][qn][op]["raw_sqnr_db"] - vf.RATE_SLOPE_DB_PER_BIT * (b - ref), 4)
        # Re-sync L1..L4 q_proj keeps shape [256, 256] as last seen in proj_shapes
        vf.verify_and_derive(raw, "a" * 64)

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a1_projections"]["L0_dense"]["q_proj"]["quant"]["nvfp4_g16"]["id"]["bpw"] = 4.6
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "A1_BPW_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a1_projections"]["L0_dense"]["q_proj"]["quant"]["nvfp4_g16"]["d_star_sih_col_k4"]["net_sqnr_db"] = 99.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "RATE_ADJ_MISMATCH")

        raw = _make_synthetic_raw()
        del raw["models"]["ministral3_14b"]["arm_a1_projections"]["L0_dense"]["q_proj"]
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "A1_PROJ_COUNT_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a1_projections"]["L0_dense"]["q_proj"]["quant"]["nvfp4_g16"]["r5_wrong_inv"]["raw_sqnr_db"] = 25.0
        raw["models"]["ministral3_14b"]["arm_a1_projections"]["L0_dense"]["q_proj"]["quant"]["nvfp4_g16"]["r5_wrong_inv"]["net_sqnr_db"] = 25.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "R5_A1_WRONG_INV_FAIL")

    def test_arm_a2_a3_b_r5_guards(self) -> None:
        # Arm A2
        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["bf16_exact"]["scored_tokens"] = 0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BAD_SCORED_TOKENS")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["bf16_exact"]["ppl"] = 99.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BF16_PPL_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["bf16_full_free_gauge_folded"]["scored_tokens"] = 999
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BF16_FOLD_TOKENS_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["bf16_full_free_gauge_folded"]["ppl"] = 99.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BF16_FOLD_PPL_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["bf16_full_free_gauge_folded"]["delta_nll_vs_bf16"] = 0.01
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BF16_FOLD_DNLL_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["bf16_full_free_gauge_folded"]["nll"] = 1.85
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["bf16_full_free_gauge_folded"]["ppl"] = round(math.exp(1.85), 4)
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["bf16_full_free_gauge_folded"]["delta_nll_vs_bf16"] = 0.10
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "BF16_FOLD_DRIFT_EXTREME")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["nvfp4_g16_full_free_gauge"]["extra_runtime_ops"] = 1
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "E2E_NONZERO_OPS")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["nvfp4_g16_full_free_gauge"]["scored_tokens"] = 999
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "E2E_TOKENS_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["nvfp4_g16_full_free_gauge"]["ppl"] = 99.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "E2E_PPL_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["nvfp4_g16_full_free_gauge"]["delta_nll_vs_bf16"] = 0.99
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "E2E_DNLL_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["nvfp4_g16_full_free_gauge"]["delta_ppl_vs_bf16"] = 9.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "E2E_DPPL_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_a2_e2e_nll"]["nvfp4_g16_full_free_gauge"]["model_avg_bpw"] = 4.60
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "E2E_BPW_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["gpt_oss_20b"]["arm_a2_e2e_nll"]["nvfp4_g16_r5_wrong_inv_vo"] = copy.deepcopy(
            raw["models"]["gpt_oss_20b"]["arm_a2_e2e_nll"]["nvfp4_g16_full_free_gauge"]
        )
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "R5_E2E_WRONG_INV_FAIL")

        # Arm A3
        raw = _make_synthetic_raw()
        raw["models"]["nemotron_3p5_lightning_30b"]["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["telemetry_complete"] = False
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NVML_INCOMPLETE")

        raw = _make_synthetic_raw()
        raw["models"]["nemotron_3p5_lightning_30b"]["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["poll_ok"] = 9
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NVML_BAD_POLLS")

        raw = _make_synthetic_raw()
        raw["models"]["nemotron_3p5_lightning_30b"]["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["total_tokens"] = 0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NVML_BAD_TOKS")

        raw = _make_synthetic_raw()
        raw["models"]["nemotron_3p5_lightning_30b"]["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["wall_s"] = 0.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NVML_NONPOS_TIME_ENERGY")

        raw = _make_synthetic_raw()
        raw["models"]["nemotron_3p5_lightning_30b"]["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["tok_per_s"] = 9999.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NVML_TOKS_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["nemotron_3p5_lightning_30b"]["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["tok_per_j"] = 99.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NVML_TOKJ_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["nemotron_3p5_lightning_30b"]["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["avg_power_w"] = 999.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NVML_POWER_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["nemotron_3p5_lightning_30b"]["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["energy_wh"] = 9.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NVML_EWH_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["nemotron_3p5_lightning_30b"]["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["peak_temp_c"] = 105.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NVML_TEMP_RANGE")

        raw = _make_synthetic_raw()
        raw["models"]["nemotron_3p5_lightning_30b"]["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["max_mem_used_gib"] = 0.1
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NVML_MEM_RANGE")

        raw = _make_synthetic_raw()
        raw["models"]["nemotron_3p5_lightning_30b"]["arm_a3_nvml_telemetry"]["prefill_tok_s_ratio_fg_over_base"] = 1.5
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NVML_RATIO_TS_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["nemotron_3p5_lightning_30b"]["arm_a3_nvml_telemetry"]["prefill_tok_j_ratio_fg_over_base"] = 1.5
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "NVML_RATIO_TJ_MISMATCH")

        # Arm B
        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["layers"].pop()
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_LAYER_COUNT")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["num_layers"] = 39
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_SUMMARY_COUNT")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["layers"][0]["layer"] = 99
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_LAYER_IDX")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["layers"][0]["cal_input_outliers"] = {}
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_EMPTY_OUTLIERS")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["pr_mean"] = 999.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_PR_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["pr_min"] = 999.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_PR_MIN_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["pr_min_layer"] = 5
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_PR_MIN_LAYER")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["stable_rank_mean"] = 999.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_SR_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["kappa_64_median"] = 999.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_K64_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["kappa_64_max"] = 999.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_K64_MAX_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["kappa_64_max_layer"] = 0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_K64_MAX_LAYER")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["kappa_sigma_max"] = 999999.0
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_KS_MAX_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["kappa_sigma_max_layer"] = 5
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_KS_MAX_LAYER")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["top_outlier_layers"] = []
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_TOP_OUT_EMPTY")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["top_outlier_layers"] = [39, 38, 37, 36]
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_TOP_OUT_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["by_block_type"]["extra"] = {}
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_BT_KEYS_MISMATCH")

        raw = _make_synthetic_raw()
        raw["models"]["ministral3_14b"]["arm_b"]["summary"]["by_block_type"]["dense_attn_mlp"]["count"] = 39
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_BT_COUNT")

        raw = _make_synthetic_raw()
        for lrec in raw["models"]["ministral3_14b"]["arm_b"]["layers"]:
            lrec["weight_spectra"] = {}
        self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), "ARM_B_EMPTY_WSPECTRA")

        for bt_field, err_code in (
            ("pr_mean", "ARM_B_BT_PR"),
            ("stable_rank_mean", "ARM_B_BT_SR"),
            ("kappa_64_median", "ARM_B_BT_K64"),
            ("max_kappa_sigma_median", "ARM_B_BT_KS"),
            ("weight_bbp_edge_ratio_mean", "ARM_B_BT_BBP"),
            ("weight_kurtosis_mean", "ARM_B_BT_KURT"),
            ("krein_asym_mean", "ARM_B_BT_KA"),
            ("krein_nn_mean", "ARM_B_BT_KN"),
        ):
            raw = _make_synthetic_raw()
            raw["models"]["ministral3_14b"]["arm_b"]["summary"]["by_block_type"]["dense_attn_mlp"][bt_field] = 99999.0
            self._assert_err(lambda: vf.verify_and_derive(raw, "a" * 64), err_code)

    def test_report_parity_and_cli_check_guards(self) -> None:
        v = self.real_verdict
        rep = _make_valid_report(v)
        vf.verify_report_parity(v, rep)

        self._assert_err(lambda: vf.verify_report_parity(v, rep.replace("\n", "\r\n")), "REPORT_CRLF_FORBIDDEN")
        self._assert_err(lambda: vf.verify_report_parity(v, rep.replace("SwPowerCap", "none")), "REPORT_PARITY_MISSING")
        self._assert_err(lambda: vf.verify_report_parity(v, rep + "38.1 GiB\n"), "REPORT_STALE_MISMATCH")
        self._assert_err(
            lambda: vf.verify_report_parity(v, rep.replace("1.376@L12", "1.359@L13")),
            "REPORT_NEMOTRON_ATTN_ROW",
        )
        self._assert_err(
            lambda: vf.verify_report_parity(v, rep.replace("1.359@L13", "9.999@L99")),
            "REPORT_NEMOTRON_MOE_ROW",
        )

        # CLI main(): write -> --check PASS -> semantic tamper -> formatting-only tamper
        with tempfile.TemporaryDirectory() as td:
            raw_p = Path(td) / "raw.json"
            out_p = Path(td) / "verdict.json"
            rep_p = Path(td) / "report.md"
            raw_p.write_bytes(vf.canonical_json_bytes(_make_synthetic_raw()))
            syn_v = vf.verify_and_derive(vf.load_json_strict(raw_p), hashlib.sha256(raw_p.read_bytes()).hexdigest())
            rep_p.write_text(_make_valid_report(syn_v), encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = vf.main(["--raw", str(raw_p), "--out", str(out_p), "--report", str(rep_p)])
            self.assertEqual(rc, 0)
            self.assertIn('"wrote"', buf.getvalue())

            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = vf.main(["--raw", str(raw_p), "--out", str(out_p), "--report", str(rep_p), "--check"])
            self.assertEqual(rc2, 0)
            self.assertIn('"PASS"', buf2.getvalue())

            # Bytes mismatch (valid JSON equal semantically, non-canonical whitespace)
            out_p.write_text(json.dumps(syn_v, sort_keys=True) + "\n", encoding="utf-8")
            self._assert_err(
                lambda: vf.main(["--raw", str(raw_p), "--out", str(out_p), "--check"]),
                "VERDICT_BYTES_MISMATCH",
            )

            # Semantic parity mismatch
            bad_v = copy.deepcopy(syn_v)
            bad_v["overall_pass"] = False
            out_p.write_bytes(vf.canonical_json_bytes(bad_v))
            self._assert_err(
                lambda: vf.main(["--raw", str(raw_p), "--out", str(out_p), "--check"]),
                "VERDICT_PARITY_FAIL",
            )

    def test_hygiene_no_bare_asserts_or_host_paths(self) -> None:
        home_needle = "/" + "home" + "/"
        user_needle = "/" + "Users" + "/"
        for fname in ("modal_b200_frontier_2026.py", "verify_b200_frontier_2026.py", "test_b200_frontier_2026.py"):
            fpath = HERE / fname
            text = fpath.read_text(encoding="utf-8")
            self.assertNotIn("\r", text, f"CR found in {fname}")
            self.assertNotIn(home_needle, text, f"host path found in {fname}")
            self.assertNotIn(user_needle, text, f"user path found in {fname}")
            tree = ast.parse(text)
            self.assertEqual([n for n in ast.walk(tree) if isinstance(n, ast.Assert)], [], f"Bare assert in {fname}")


if __name__ == "__main__":
    unittest.main(verbosity=1)
