#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Deterministic offline test & R5 adversarial negative-control suite for Round 05 bundle."""
from __future__ import annotations

import os

for _blas_env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    if not os.environ.get(_blas_env):
        os.environ[_blas_env] = "1"

import copy
import hashlib
import importlib.util
import io
import json
import math
import resource
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent


def _load_local_module(mod_name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load {mod_name} from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


v = _load_local_module("_wc_opti_round05_verify", HERE / "verify.py")


def _clean_fixtures() -> tuple[dict[str, Any], dict[str, Any], str, str, str]:
    prereg_sha = hashlib.sha256(v._read_lf_utf8(v.PREREG_PATH).encode("utf-8")).hexdigest()
    raw_sha = hashlib.sha256(v._read_lf_utf8(v.RAW_PATH).encode("utf-8")).hexdigest()
    raw = v.load_strict_json(v.RAW_PATH)
    res = v.verify_and_derive_results(raw, prereg_sha256=prereg_sha, raw_sha256=raw_sha)
    md = v._read_lf_utf8(v.REPORT_PATH)
    return raw, res, md, prereg_sha, raw_sha


def _sample_index_md(res: dict[str, Any]) -> str:
    dm = v._derived_report_metrics(res)
    m = res["meta"]
    gm = res["arm_c"]["geomean_speedup_x"]
    l2g = dm["l2g"]
    nv_sum = dm["nv_sum"]
    return (
        f"**Progression Chain:** `Round 05 ({dm['dstar_wins']}/27 wins "
        f"({dm['all_dstar_hi_pct']}..{dm['all_dstar_lo_pct']} all-27; D^*+U_64 {dm['dsu_hi_pct']}..{dm['dsu_lo_pct']}) "
        f"{dm['wins_id_total']}/189 {l2g['delta_sqnr_vs_s14_u64']:+.2f} dB "
        f"GSR-64 Block-H16 {gm['f32_dstar_u64']:.2f}x {dm['u64_ieee_sci']} ${m['estimated_usd']:.4f})`\n\n"
        "| Round | Target & Hardware | Headline E2E / Kernel Result | Spend | Artifacts |\n"
        "|---|---|---|---:|---|\n"
        f"| **Round 05** (Fused Triton vs `GSR-64`/`Block-H16`) | `[PRE-AUDIT / TEAM-OPEN]` | "
        f"`{dm['promoted']}/{dm['total_gates']}` `PROMOTE` / `{dm['falsified']}/{dm['total_gates']}` `FALSIFIED` "
        f"({m['gpu_wall_s']:.2f} s, {m['final_gpu_alloc_mib']:.2f} MiB): "
        f"{dm['dstar_wins']}/27 (D^*+U_64 {dm['dsu_hi_pct']}..{dm['dsu_lo_pct']}; {dm['all_dstar_hi_pct']}..{dm['all_dstar_lo_pct']} all-27), "
        f"{dm['s12_over']}/9, {dm['wins_id_total']}/189, {dm['wins_s14_total']}/189, {dm['ora_agree_pct']}, "
        f"{dm['max_ora_gap']}, {dm['non_deg_cells']}/8, {l2g['cal_selected_eval_out_sqnr_db']:.2f} dB, "
        f"{l2g['delta_sqnr_vs_s14_u64']:+.2f} dB, {dm['u64_ieee_sci']}, {dm['had163_bf16io_err']}, "
        f"{gm['f32_dstar_u64']:.4f}x/{gm['f32_dstar_had163']:.4f}x, {gm['bf16_dstar_u64']:.4f}x/{gm['bf16_dstar_had163']:.4f}x, "
        f"{dm['bw_8192_bf16']}/{dm['bw_8192_f32']} GB/s, {dm['bf16_small_sp']}, "
        f"{nv_sum['records_verified']}/32, {dm['tokj_all_range_2d']}, {dm['tokj_8192_range_2d']}, "
        f"{nv_sum['sw_power_cap_records']}/32 SW_POWER_CAP=0x4, GSR-64, Block-H16 "
        f"| `${m['estimated_usd']:.4f}` ({m['gpu_wall_s']:.2f} s) | [REPORT.md](round_05_sigma_quarter_selector/REPORT.md) |\n"
    )


def _sample_readme_md(res: dict[str, Any]) -> str:
    dm = v._derived_report_metrics(res)
    m = res["meta"]
    gm = res["arm_c"]["geomean_speedup_x"]
    l2g = dm["l2g"]
    return (
        f"| [`experiments/`](experiments/INDEX.md) | Round 05 ({dm['dstar_wins']}/27 "
        f"({dm['all_dstar_hi_pct']}..{dm['all_dstar_lo_pct']} all-27; D^*+U_64 {dm['dsu_hi_pct']}..{dm['dsu_lo_pct']}), "
        f"{dm['wins_id_total']}/189, {l2g['delta_sqnr_vs_s14_u64']:+.2f} dB, GSR-64/Block-H16 "
        f"{gm['f32_dstar_u64']:.2f}x {v.THUE_MORSE_SCHEDULE}, {dm['promoted']}/{dm['total_gates']} PROMOTE, "
        f"${m['estimated_usd']:.4f}) |\n"
    )


class TestRound05Verifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.raw, cls.res, cls.md, cls.prereg_sha, cls.raw_sha = _clean_fixtures()

    def _expect_fail(self, fn: Any, code: str) -> None:
        with self.assertRaises(ValueError) as ctx:
            fn()
        self.assertTrue(
            str(ctx.exception).startswith(f"{code}:"),
            f"Expected prefix {code}:, got {ctx.exception}",
        )

    def _verify(self, raw_obj: dict[str, Any], *, prereg: str | None = None, rsha: str | None = None) -> dict[str, Any]:
        return v.verify_and_derive_results(
            raw_obj,
            prereg_sha256=self.prereg_sha if prereg is None else prereg,
            raw_sha256=self.raw_sha if rsha is None else rsha,
        )

    def test_01_positive_cli_and_helpers(self) -> None:
        buf_out, buf_err = io.StringIO(), io.StringIO()
        with redirect_stdout(buf_out), redirect_stderr(buf_err):
            rc = v.main(["--test"])
        self.assertEqual(rc, 0)
        parsed = v.load_strict_json_text(buf_out.getvalue())
        self.assertEqual(parsed["status"], "PASS")
        self.assertEqual(parsed["promoted_count"], 4)
        self.assertEqual(parsed["total_gates"], 7)
        self.assertGreaterEqual(parsed["r5_controls_passed"], 18)
        self.assertIn("max_rss_kb=", buf_err.getvalue())

        # Strict JSON eq & helpers.
        self.assertFalse(v.strict_json_eq(True, 1))
        self.assertFalse(v.strict_json_eq({"a": 1}, {"a": 1, "b": 2}))
        self.assertFalse(v.strict_json_eq([1], [1, 2]))
        self.assertFalse(v.strict_json_eq(0.0, -0.0))
        self.assertFalse(v.strict_json_eq(1.0, 2.0))
        self.assertTrue(v.strict_json_eq({"x": [1, 2.5, True, "s"]}, {"x": [1, 2.5, True, "s"]}))
        self.assertEqual(v._nz(-0.0, 6), 0.0)
        self.assertEqual(math.copysign(1.0, v._nz(-0.0, 6)), 1.0)
        self._expect_fail(lambda: v._nz(float("inf"), 6), "NON_FINITE_FLOAT")
        self._expect_fail(lambda: v._geomean([]), "BAD_GEOMEAN")
        self._expect_fail(lambda: v._geomean([1.0, 0.0]), "BAD_GEOMEAN")
        self._expect_fail(lambda: v._geomean([1.0, float("nan")]), "BAD_GEOMEAN")
        self.assertAlmostEqual(v._geomean([1.0, 4.0]), 2.0, places=9)

        # Verify --build mode & RESULTS_JSON_MISMATCH / RESULTS_BYTES_MISMATCH + optional/required top docs in isolated tempdir.
        with tempfile.TemporaryDirectory() as td:
            tmp_res = Path(td) / "results.json"
            tmp_idx = Path(td) / "INDEX.md"
            tmp_rdm = Path(td) / "README.md"
            old_res, old_idx, old_rdm = v.RESULTS_PATH, v.INDEX_PATH, v.README_PATH
            try:
                v.RESULTS_PATH = tmp_res
                v.INDEX_PATH = tmp_idx
                v.README_PATH = tmp_rdm
                # Missing top docs pass when optional, fail when --require-top-docs is set.
                buf_opt = io.StringIO()
                with redirect_stdout(buf_opt), redirect_stderr(io.StringIO()):
                    self.assertEqual(v.main(["--build"]), 0)
                opt_parsed = v.load_strict_json_text(buf_opt.getvalue())
                self.assertFalse(opt_parsed["index_verified"])
                self.assertFalse(opt_parsed["readme_verified"])
                self.assertEqual(tmp_res.read_bytes(), old_res.read_bytes())

                self._expect_fail(lambda: v.main(["--require-top-docs"]), "MISSING_INDEX_MD")
                tmp_idx.write_text(_sample_index_md(self.res), encoding="utf-8")
                self._expect_fail(lambda: v.main(["--require-top-docs"]), "MISSING_README_MD")
                tmp_rdm.write_text(_sample_readme_md(self.res), encoding="utf-8")

                buf_req = io.StringIO()
                with redirect_stdout(buf_req), redirect_stderr(io.StringIO()):
                    self.assertEqual(v.main(["--require-top-docs"]), 0)
                req_parsed = v.load_strict_json_text(buf_req.getvalue())
                self.assertTrue(req_parsed["index_verified"])
                self.assertTrue(req_parsed["readme_verified"])

                # Tamper value -> RESULTS_JSON_MISMATCH
                bad_obj = copy.deepcopy(self.res)
                bad_obj["run_id"] = "tampered"
                tmp_res.write_bytes(v.canonical_json_bytes(bad_obj))
                self._expect_fail(lambda: v.main([]), "RESULTS_JSON_MISMATCH")

                # Semantically equal JSON with non-canonical formatting -> RESULTS_BYTES_MISMATCH
                tmp_res.write_text(json.dumps(self.res, sort_keys=False) + "\n", encoding="utf-8")
                self._expect_fail(lambda: v.main([]), "RESULTS_BYTES_MISMATCH")
            finally:
                v.RESULTS_PATH = old_res
                v.INDEX_PATH = old_idx
                v.README_PATH = old_rdm

        # Verify _expect_fail catches non-failing control & wrong refusal code.
        self._expect_fail(lambda: v._expect_fail(lambda: None, "X"), "CONTROL_DID_NOT_FAIL")
        self._expect_fail(lambda: v._expect_fail(lambda: v.require(False, "A", "m"), "B"), "WRONG_REFUSAL_CODE")

    def test_02_strict_json_and_crlf(self) -> None:
        self._expect_fail(lambda: v.load_strict_json_text('{"a": 1, "a": 2}'), "DUP_JSON_KEY")
        self._expect_fail(lambda: v.load_strict_json_text('{"a": NaN}'), "INVALID_JSON_CONST")
        self._expect_fail(lambda: v.load_strict_json_text('{"a": Infinity}'), "INVALID_JSON_CONST")
        self._expect_fail(lambda: v.load_strict_json_text('{"a": 1e999}'), "NON_FINITE_FLOAT")
        self._expect_fail(lambda: v.load_strict_json_text('{"a": 1e-999}'), "UNDERFLOW_FLOAT")
        self._expect_fail(lambda: v.load_strict_json_text('{"a": -0.0}'), "NEG_ZERO_FLOAT")
        self._expect_fail(lambda: v.load_strict_json_text('{"a": 1}\r\n'), "CRLF_FORBIDDEN")
        ok = v.load_strict_json_text('{"z": 0.0, "n": -1.25}')
        self.assertEqual(ok["z"], 0.0)
        self.assertEqual(ok["n"], -1.25)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cr.txt"
            p.write_bytes(b"hello\r\n")
            self._expect_fail(lambda: v._read_lf_utf8(p), "CRLF_FORBIDDEN")

    def test_03_provenance_meta_and_prompts(self) -> None:
        d = copy.deepcopy(self.raw)
        d["schema_version"] = "bad"
        self._expect_fail(lambda: self._verify(d), "BAD_SCHEMA")

        d = copy.deepcopy(self.raw)
        d["preregistration_sha256"] = "0" * 64
        self._expect_fail(lambda: self._verify(d), "PREREG_RAW_MISMATCH")
        self._expect_fail(lambda: self._verify(self.raw, prereg="0" * 64), "PREREG_DISK_MISMATCH")

        d = copy.deepcopy(self.raw)
        d["halo_pinned_commit"] = "deadbeef"
        self._expect_fail(lambda: self._verify(d), "BAD_HALO_COMMIT")
        self._expect_fail(lambda: self._verify(self.raw, rsha="not-hex"), "BAD_RAW_SHA")

        d = copy.deepcopy(self.raw)
        d["run_id"] = "   "
        self._expect_fail(lambda: self._verify(d), "BAD_RUN_ID")
        d = copy.deepcopy(self.raw)
        d["run_id"] = 123
        self._expect_fail(lambda: self._verify(d), "BAD_RUN_ID")
        d = copy.deepcopy(self.raw)
        d["container_image"] = "wrong/image:1.0"
        self._expect_fail(lambda: self._verify(d), "BAD_CONTAINER_IMAGE")
        d = copy.deepcopy(self.raw)
        d["hardware"]["gpu_name"] = "NVIDIA A100"
        self._expect_fail(lambda: self._verify(d), "BAD_HARDWARE")

        for field, bad_val, code in (
            ("local_gpu_used", True, "LOCAL_GPU_USED"),
            ("scale_volume_read_only", False, "VOL_NOT_RO"),
            ("offline_mode", False, "NOT_OFFLINE"),
            ("disclaimer", "none", "META_DISCLAIMER"),
            ("final_gpu_alloc_bytes", True, "BAD_ALLOC_INT"),
            ("final_gpu_alloc_bytes", -1, "BAD_ALLOC_INT"),
            ("gpu_wall_s", 0.0, "BAD_GPU_WALL"),
            ("gpu_wall_s", True, "BAD_GPU_WALL"),
            ("h200_hourly_usd", 5.0, "BAD_HOURLY_USD"),
            ("estimated_usd", 0.01, "USD_PARITY"),
        ):
            d = copy.deepcopy(self.raw)
            d["meta"][field] = bad_val
            self._expect_fail(lambda dd=d: self._verify(dd), code)

        # Prompts checks.
        for mutate_fn, code in (
            (lambda p: p.__setitem__("cal_prompt_count", 15), "BAD_CAL_CNT"),
            (lambda p: p.__setitem__("cal_prompt_count", True), "BAD_CAL_CNT"),
            (lambda p: p.__setitem__("eval_prompt_count", 7), "BAD_EVAL_CNT"),
            (lambda p: p.__setitem__("cal_prompts_sha256", "0" * 64), "BAD_CAL_SHA"),
            (lambda p: p.__setitem__("eval_prompts_sha256", "0" * 64), "BAD_EVAL_SHA"),
            (lambda p: p["cal_prompt_item_sha256s"].pop(), "BAD_ITEM_LEN"),
            (lambda p: p["eval_prompt_item_sha256s"].__setitem__(0, "xyz"), "BAD_ITEM_HEX"),
            (lambda p: p["cal_prompt_item_sha256s"].__setitem__(1, p["cal_prompt_item_sha256s"][0]), "DUP_PROMPT_ITEM"),
            (lambda p: p["eval_prompt_item_sha256s"].__setitem__(0, p["cal_prompt_item_sha256s"][0]), "PROMPT_OVERLAP"),
        ):
            d = copy.deepcopy(self.raw)
            mutate_fn(d["prompts"])
            self._expect_fail(lambda dd=d: self._verify(dd), code)

    def test_04_nvml_boundaries(self) -> None:
        base = copy.deepcopy(self.raw["arm_c"]["shapes"]["8192x14336"]["pairs"]["bf16_dstar_u64"]["nvml_fused"])
        v._check_nvml_record(base, "ok")

        # Exact lower boundaries that MUST pass.
        edge = copy.deepcopy(base)
        edge["sample_count"] = 35
        edge["poll_ok"] = 35
        edge["thr_ok"] = 35
        edge["throttle_mask_or"] = 0
        edge["wall_s"] = 1.9
        edge["nvml_avg_power_w"] = 50.01
        edge["energy_joules"] = round(50.01 * 1.9, 3)
        edge["tok_per_j"] = round(edge["total_tokens"] / edge["energy_joules"], 3)
        edge["joules_per_step"] = round(edge["energy_joules"] / edge["steps"], 5)
        v._check_nvml_record(edge, "edge_ok")

        # Allowed SW_POWER_CAP (0x4) passes _check_nvml_record; any other throttle bit fails.
        edge_sw = copy.deepcopy(edge)
        edge_sw["throttle_mask_or"] = 4
        v._check_nvml_record(edge_sw, "edge_sw_power_cap_ok")

        self._expect_fail(lambda: v._check_nvml_record([], "not_dict"), "NVML_TYPE")  # type: ignore[arg-type]
        for field, bad_val, code in (
            ("sample_count", 34, "NVML_SAMPLES"),
            ("sample_count", True, "NVML_SAMPLES"),
            ("poll_ok", 34, "NVML_POLL_OK"),
            ("poll_fail", 1, "NVML_POLL_FAIL"),
            ("thr_ok", 34, "NVML_THR_OK"),
            ("thr_fail", 1, "NVML_THR_FAIL"),
            ("throttle_mask_or", -1, "NVML_THR_MASK"),
            ("throttle_mask_or", True, "NVML_THR_MASK"),
            ("throttle_mask_or", 1, "NVML_THR_MASK"),
            ("throttle_mask_or", 2, "NVML_THR_MASK"),
            ("throttle_mask_or", 8, "NVML_THR_MASK"),
            ("throttle_mask_or", 0x20, "NVML_THR_MASK"),
            ("throttle_mask_or", 0x40, "NVML_THR_MASK"),
            ("steps", 0, "NVML_STEPS"),
            ("total_tokens", 0, "NVML_TOKENS"),
            ("telemetry_complete", False, "NVML_INCOMPLETE"),
            ("wall_s", 1.89, "NVML_WALL"),
            ("nvml_avg_power_w", 50.0, "NVML_POWER"),
            ("energy_joules", 0.0, "NVML_ENERGY"),
            ("tok_per_j", 0.0, "NVML_TOK_J"),
            ("joules_per_step", 0.0, "NVML_JPS"),
            ("gb_per_j", 0.0, "NVML_GBJ"),
            ("disclaimer", "wrong", "NVML_DISCLAIMER"),
        ):
            rec = copy.deepcopy(base)
            rec[field] = bad_val
            self._expect_fail(lambda r=rec: v._check_nvml_record(r, "bad"), code)

        rec_phys = copy.deepcopy(base)
        rec_phys["energy_joules"] = base["energy_joules"] * 2.0
        self._expect_fail(lambda: v._check_nvml_record(rec_phys, "phys"), "NVML_PHYSICS")

        rec_tj = copy.deepcopy(base)
        rec_tj["tok_per_j"] = base["tok_per_j"] * 1.5
        self._expect_fail(lambda: v._check_nvml_record(rec_tj, "tj"), "NVML_TOK_J_PARITY")

        rec_jps = copy.deepcopy(base)
        rec_jps["joules_per_step"] = base["joules_per_step"] * 1.5
        self._expect_fail(lambda: v._check_nvml_record(rec_jps, "jps"), "NVML_JPS_PARITY")

        rec_psum = copy.deepcopy(base)
        rec_psum["poll_ok"] -= 1
        self._expect_fail(lambda: v._check_nvml_record(rec_psum, "psum"), "NVML_POLL_SUM")

        rec_tsum = copy.deepcopy(base)
        rec_tsum["thr_ok"] -= 1
        self._expect_fail(lambda: v._check_nvml_record(rec_tsum, "tsum"), "NVML_THR_SUM")

    def test_05_arm_a_and_b_invariants(self) -> None:
        d = copy.deepcopy(self.raw)
        del d["arm_a"]["models"]["qwen3_14b"]
        self._expect_fail(lambda: self._verify(d), "BAD_MODELS")

        d = copy.deepcopy(self.raw)
        del d["arm_b"]["models"]["qwen3_14b"]
        self._expect_fail(lambda: self._verify(d), "BAD_B_MODELS")

        d = copy.deepcopy(self.raw)
        d["arm_b"]["selector_pool"] = ["id"]
        self._expect_fail(lambda: self._verify(d), "BAD_POOL")

        d = copy.deepcopy(self.raw)
        d["arm_b"]["shuffle_null_n_perms"] = 10
        self._expect_fail(lambda: self._verify(d), "BAD_SHUF_N")

        d = copy.deepcopy(self.raw)
        d["arm_a"]["models"]["qwen3_14b"]["hf_id"] = "wrong/model"
        self._expect_fail(lambda: self._verify(d), "BAD_HF_ID")

        d = copy.deepcopy(self.raw)
        d["arm_a"]["models"]["qwen3_14b"]["layers"] = [1, 2, 3]
        self._expect_fail(lambda: self._verify(d), "BAD_LAYERS")

        d = copy.deepcopy(self.raw)
        d["arm_a"]["models"]["qwen3_14b"]["projection_count"] = 20
        self._expect_fail(lambda: self._verify(d), "BAD_PROJ_CNT")

        for mf, bad_v, mcode in (
            ("n_cal_prompts", 15, "BAD_MODEL_CAL_CNT"),
            ("n_cal_prompts", True, "BAD_MODEL_CAL_CNT"),
            ("n_eval_prompts", 7, "BAD_MODEL_EVAL_CNT"),
            ("n_eval_prompts", True, "BAD_MODEL_EVAL_CNT"),
            ("wall_s", 0.0, "BAD_MODEL_WALL"),
            ("wall_s", True, "BAD_MODEL_WALL"),
        ):
            d = copy.deepcopy(self.raw)
            d["arm_a"]["models"]["qwen3_14b"][mf] = bad_v
            self._expect_fail(lambda dd=d: self._verify(dd), mcode)

        d = copy.deepcopy(self.raw)
        d["arm_a"]["models"]["qwen3_14b"]["post_teardown_alloc_bytes"] = v.MAX_TEARDOWN_BYTES
        self._expect_fail(lambda: self._verify(d), "MODEL_TEARDOWN")

        d = copy.deepcopy(self.raw)
        del d["arm_a"]["models"]["qwen3_14b"]["projections"]["L2_gate_proj"]
        self._expect_fail(lambda: self._verify(d), "BAD_PROJ_KEYS")

        for bad_shape in ([5120], [True, 5120], [5120, True], [0, 5120], [5120, 0], [5120, 65], "5120x5120"):
            d = copy.deepcopy(self.raw)
            d["arm_a"]["models"]["qwen3_14b"]["projections"]["L2_gate_proj"]["shape"] = bad_shape
            self._expect_fail(lambda dd=d: self._verify(dd), "BAD_PROJ_SHAPE")

        d = copy.deepcopy(self.raw)
        d["arm_a"]["models"]["qwen3_14b"]["projections"]["L2_gate_proj"]["n_cal_tokens"] = 100
        self._expect_fail(lambda: self._verify(d), "BAD_CAL_TOK")

        d = copy.deepcopy(self.raw)
        d["arm_a"]["models"]["qwen3_14b"]["projections"]["L2_gate_proj"]["n_eval_tokens"] = 100
        self._expect_fail(lambda: self._verify(d), "BAD_EVAL_TOK")

        d = copy.deepcopy(self.raw)
        del d["arm_a"]["models"]["qwen3_14b"]["projections"]["L2_gate_proj"]["operators"]["id"]
        self._expect_fail(lambda: self._verify(d), "BAD_OPS")

        d = copy.deepcopy(self.raw)
        del d["arm_a"]["models"]["qwen3_14b"]["projections"]["L2_gate_proj"]["operators"]["id"]["int4_g64"]
        self._expect_fail(lambda: self._verify(d), "BAD_QUANTS")

        for field, code in (
            ("mean_cal_rel_out_l2", "ARM_A_CAL_PARITY"),
            ("mean_eval_rel_out_l2", "ARM_A_EVAL_PARITY"),
            ("mean_eval_out_sqnr_db", "ARM_A_SQNR_PARITY"),
        ):
            d = copy.deepcopy(self.raw)
            d["arm_a"]["models"]["qwen3_14b"]["summary"]["id"]["nvfp4_g16"][field] += 0.1
            self._expect_fail(lambda dd=d: self._verify(dd), code)

        # Arm B checks.
        for mutate_fn, code in (
            (lambda b: b.__setitem__("projection_count", 20), "ARM_B_CNT"),
            (lambda b: b["cal_selected_map"].__setitem__("L2_gate_proj", "id"), "ARM_B_CAL_MAP"),
            (lambda b: b["oracle_map"].__setitem__("L2_gate_proj", "id"), "ARM_B_ORA_MAP"),
            (lambda b: b["per_projection"]["L2_gate_proj"].__setitem__("cal_selected_op", "id"), "ARM_B_PP_OP"),
            (lambda b: b["per_projection"]["L2_gate_proj"].__setitem__("cal_selected_eval_rel_out_l2", 0.5), "ARM_B_PP_L2"),
            (lambda b: b["per_projection"]["L2_gate_proj"].__setitem__("cal_selected_eval_out_sqnr_db", 1.0), "ARM_B_PP_SQ"),
            (lambda b: b["per_projection"]["L2_gate_proj"].__setitem__("id_eval_rel_out_l2", 0.5), "ARM_B_PP_ID_L2"),
            (lambda b: b["per_projection"]["L2_gate_proj"].__setitem__("id_eval_out_sqnr_db", 1.0), "ARM_B_PP_ID_SQ"),
            (lambda b: b["per_projection"]["L2_gate_proj"].__setitem__("s14_u64_eval_rel_out_l2", 0.5), "ARM_B_PP_S14_L2"),
            (lambda b: b["per_projection"]["L2_gate_proj"].__setitem__("s14_u64_eval_out_sqnr_db", 1.0), "ARM_B_PP_S14_SQ"),
            (lambda b: b["per_projection"]["L2_gate_proj"].__setitem__("oracle_eval_rel_out_l2", 0.5), "ARM_B_PP_ORA_L2"),
            (lambda b: b["per_projection"]["L2_gate_proj"].__setitem__("oracle_eval_out_sqnr_db", 1.0), "ARM_B_PP_ORA_SQ"),
            (lambda b: b["per_projection"]["L2_gate_proj"].__setitem__("delta_l2_vs_id", 0.5), "ARM_B_PP_DELTA"),
            (lambda b: b["per_projection"]["L2_gate_proj"].__setitem__("delta_sqnr_vs_s14_u64", 99.0), "ARM_B_PP_DELTA"),
            (lambda b: b["shuffled_null"].__setitem__("seed", 1), "ARM_B_SHUF_SEED"),
            (lambda b: b["shuffled_null"]["primary_perm_map"].__setitem__("L2_gate_proj", "id"), "ARM_B_PRIM_PERM_MAP"),
            (lambda b: b["shuffled_null"].__setitem__("primary_perm_mean_eval_rel_out_l2", 0.5), "ARM_B_PRIM_PERM_L2"),
            (lambda b: b.__setitem__("cal_selected_mean_eval_rel_out_l2", 0.5), "ARM_B_SEL_L2"),
            (lambda b: b.__setitem__("cal_selected_mean_eval_out_sqnr_db", 1.0), "ARM_B_SEL_SQ"),
            (lambda b: b["shuffled_null"].__setitem__("mean_eval_rel_out_l2", 0.5), "ARM_B_SHUF_L2"),
            (lambda b: b["oracle_upper_bound"].__setitem__("mean_eval_rel_out_l2", 0.5), "ARM_B_ORA_L2"),
            (lambda b: b["oracle_upper_bound"].__setitem__("scope_label", "BAD"), "ARM_B_ORA_LBL"),
            (lambda b: b.__setitem__("wins_vs_id", 0), "ARM_B_WINS"),
            (lambda b: b.__setitem__("ties_vs_id", 1), "ARM_B_WINS"),
            (lambda b: b.__setitem__("losses_vs_id", 1), "ARM_B_WINS"),
            (lambda b: b.__setitem__("ties_vs_s14_u64", 99), "ARM_B_WINS"),
            (lambda b: b.__setitem__("losses_vs_s14_u64", 99), "ARM_B_WINS"),
            (lambda b: b.__setitem__("wins_vs_d_star_u64", 99), "ARM_B_WINS"),
            (lambda b: b["selected_op_counts"].__setitem__("id", 99), "ARM_B_OP_COUNTS"),
            (lambda b: b["oracle_upper_bound"].__setitem__("exact_agreement_count", 0), "ARM_B_AGREE"),
            (lambda b: b.__setitem__("n_distinct_selected_ops", 99), "ARM_B_NDIST"),
        ):
            d = copy.deepcopy(self.raw)
            mutate_fn(d["arm_b"]["models"]["qwen3_14b"]["nvfp4_g16"])
            self._expect_fail(lambda dd=d: self._verify(dd), code)

    def test_06_arm_c_and_kill_gate_boundaries(self) -> None:
        for mutate_fn, code in (
            (lambda c: c.__setitem__("thue_morse_schedule", "AAAABBBB"), "BAD_TM_SCHED"),
            (lambda c: c["thue_morse_moments"].__setitem__("linear_moment_diff", 1), "TM_LIN_STORED"),
            (lambda c: c["thue_morse_moments"].__setitem__("quadratic_moment_diff", 1), "TM_QUAD_STORED"),
            (lambda c: c.__setitem__("post_teardown_alloc_bytes", v.MAX_TEARDOWN_BYTES), "ARM_C_TEARDOWN"),
            (lambda c: c["shapes"].pop("2048x5120"), "BAD_SHAPES"),
            (lambda c: c["shapes"]["2048x5120"].__setitem__("shape", [1024, 5120]), "BAD_SHAPE_DIM"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"].pop("bf16_dstar_u64"), "BAD_PAIRS"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"].__setitem__("schedule", "ABABABAB"), "PAIR_SCHED"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"]["slot_median_ms"].pop(), "PAIR_SLOTS"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"].__setitem__("rw_bytes_fused", 123), "BAD_RW_BYTES"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"].__setitem__("rw_bytes_unfused", 123), "BAD_RW_BYTES_UNFUSED"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"].__setitem__("unfused_tm_ms", 9.9), "TM_A_PARITY"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"].__setitem__("fused_tm_ms", 9.9), "TM_B_PARITY"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"].__setitem__("tm_delta_ms", 9.9), "TM_DELTA_PARITY"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"].__setitem__("speedup_x", 9.9), "TM_SP_PARITY"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"].__setitem__("fused_gb_per_s", 1.0), "TM_BW_PARITY"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"].__setitem__("unfused_gb_per_s", 1.0), "TM_UNFUSED_BW_PARITY"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"]["nvml_fused"].__setitem__("total_tokens", 1), "NVML_TOK_J_PARITY"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"]["nvml_fused"].__setitem__("gb_per_j", 999.0), "NVML_GBJ_PARITY"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"]["nvml_unfused"].__setitem__("gb_per_j", 999.0), "NVML_GBJ_PARITY"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"]["nvml_fused"].__setitem__("throttle_mask_or", 4), "NVML_BF16_THROTTLE"),
            (lambda c: c["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"].__setitem__("tok_per_j_ratio_fused_over_unfused", 9.9), "TOKJ_RATIO"),
            (lambda c: c["geomean_speedup_x"].__setitem__("bf16_dstar_u64", 9.9), "GEOMEAN_PARITY"),
        ):
            d = copy.deepcopy(self.raw)
            mutate_fn(d["arm_c"])
            self._expect_fail(lambda dd=d: self._verify(dd), code)

        # Verify NVML_TOTAL_TOKENS_PARITY on both fused and unfused when total_tokens mismatches steps*m_r.
        for side in ("nvml_fused", "nvml_unfused"):
            d_tok = copy.deepcopy(self.raw)
            nv_tok = d_tok["arm_c"]["shapes"]["2048x5120"]["pairs"]["bf16_dstar_u64"][side]
            nv_tok["total_tokens"] = nv_tok["steps"] * 1024
            nv_tok["tok_per_j"] = round(nv_tok["total_tokens"] / nv_tok["energy_joules"], 3)
            self._expect_fail(lambda dd=d_tok: self._verify(dd), "NVML_TOTAL_TOKENS_PARITY")

        # Gate verdict mismatch & promoted count mismatch.
        d = copy.deepcopy(self.raw)
        d["kill_gates"]["gates"]["G1_dstar_and_s12_overshoot"] = "FALSIFIED"
        self._expect_fail(lambda: self._verify(d), "GATE_PARITY")

        d = copy.deepcopy(self.raw)
        d["kill_gates"]["promoted_count"] = 7
        self._expect_fail(lambda: self._verify(d), "PROMOTED_CNT_PARITY")

        # Test exact G5 / G6 / G7 gate flip logic by tweaking raw inputs & matching declared gate.
        # Flip G5 to PROMOTE by lowering had163_bf16io_vs_f32_max_abs_err to exact boundary 0.02.
        d = copy.deepcopy(self.raw)
        d["arm_c"]["parity"]["had163_bf16io_vs_f32_max_abs_err"] = 0.02
        d["kill_gates"]["gates"]["G5_triton_fp32_exact_parity"] = "PROMOTE"
        d["kill_gates"]["promoted_count"] = 5
        self.assertEqual(self._verify(d)["kill_gates"]["gates"]["G5_triton_fp32_exact_parity"], "PROMOTE")

        # Flip G5 back to FALSIFIED if u64_f32in > 1e-5 or all_finite False or ortho != 0.0.
        for pf, bad in (
            ("u64_f32in_to_f32_max_abs_err", 1.1e-5),
            ("u64_bf16in_to_f32_max_abs_err", 1.1e-5),
            ("u64_f32_roundtrip_max_abs_err", 1.1e-5),
            ("had163_f32in_to_f32_max_abs_err", 1.1e-5),
            ("had163_bf16in_to_f32_max_abs_err", 1.1e-5),
            ("had163_f32_roundtrip_max_abs_err", 1.1e-5),
            ("u64_bf16io_vs_f32_max_abs_err", 0.021),
            ("all_finite", False),
        ):
            d2 = copy.deepcopy(d)
            d2["arm_c"]["parity"][pf] = bad
            d2["kill_gates"]["gates"]["G5_triton_fp32_exact_parity"] = "FALSIFIED"
            d2["kill_gates"]["promoted_count"] = 4
            self.assertEqual(self._verify(d2)["kill_gates"]["gates"]["G5_triton_fp32_exact_parity"], "FALSIFIED")

        d_o = copy.deepcopy(d)
        d_o["arm_c"]["bf16_matrix_ortho_errors"]["u64"] = 1e-4
        d_o["kill_gates"]["gates"]["G5_triton_fp32_exact_parity"] = "FALSIFIED"
        d_o["kill_gates"]["promoted_count"] = 4
        self.assertEqual(self._verify(d_o)["kill_gates"]["gates"]["G5_triton_fp32_exact_parity"], "FALSIFIED")

        # Flip G7 to FALSIFIED at exact teardown boundary (MAX_TEARDOWN_BYTES) & spend > 2.00 & wall > 1200.
        d7 = copy.deepcopy(self.raw)
        d7["meta"]["final_gpu_alloc_bytes"] = v.MAX_TEARDOWN_BYTES
        d7["kill_gates"]["gates"]["G7_steady_nvml_and_budget"] = "FALSIFIED"
        d7["kill_gates"]["promoted_count"] = 3
        self.assertEqual(self._verify(d7)["kill_gates"]["gates"]["G7_steady_nvml_and_budget"], "FALSIFIED")

        d7w = copy.deepcopy(self.raw)
        d7w["meta"]["gpu_wall_s"] = 1200.01
        d7w["meta"]["estimated_usd"] = round(1200.01 * v.H200_HOURLY_USD / 3600.0, 4)
        d7w["kill_gates"]["gates"]["G7_steady_nvml_and_budget"] = "FALSIFIED"
        d7w["kill_gates"]["promoted_count"] = 3
        self.assertEqual(self._verify(d7w)["kill_gates"]["gates"]["G7_steady_nvml_and_budget"], "FALSIFIED")

        # Flip G7 to FALSIFIED when wall <= 1200 but spend > 2.00? Not possible at $4.54/hr ($1.51 at 1200s); test tok/J inversion!
        d7t = copy.deepcopy(self.raw)
        p8 = d7t["arm_c"]["shapes"]["8192x14336"]["pairs"]["bf16_dstar_u64"]
        nf = p8["nvml_fused"]
        target_tj = p8["nvml_unfused"]["tok_per_j"]
        nf["tok_per_j"] = target_tj
        nf["energy_joules"] = round(nf["total_tokens"] / target_tj, 3)
        nf["nvml_avg_power_w"] = round(nf["energy_joules"] / nf["wall_s"], 2)
        nf["joules_per_step"] = round(nf["energy_joules"] / nf["steps"], 5)
        nf["gb_per_j"] = round((nf["steps"] * p8["rw_bytes_fused"] / 1e9) / nf["energy_joules"], 3)
        p8["tok_per_j_ratio_fused_over_unfused"] = 1.0
        d7t["kill_gates"]["gates"]["G7_steady_nvml_and_budget"] = "FALSIFIED"
        d7t["kill_gates"]["promoted_count"] = 3
        self.assertEqual(self._verify(d7t)["kill_gates"]["gates"]["G7_steady_nvml_and_budget"], "FALSIFIED")

    def test_07_report_tables_and_prose_parity(self) -> None:
        v.verify_report_parity(self.md, self.res)
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace(v.DISCLAIMER, "x"), self.res), "REPORT_DISCLAIMER")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("[PRE-AUDIT / TEAM-OPEN]", "[X]"), self.res), "REPORT_TAG")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace(self.res["preregistration_sha256"], "0" * 64), self.res), "REPORT_PREREG_SHA")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace(self.res["raw_modal_sha256"], "0" * 64), self.res), "REPORT_RAW_SHA")
        self._expect_fail(lambda: v.verify_report_parity(self.md + "\n| extra |\n|---|\n| 1 |\n", self.res), "REPORT_TABLE_COUNT")

        # Table 0..6 missing-row and duplicate-row checks (kills every row-count & uniqueness guard).
        md_lines = self.md.splitlines()
        table_markers = (
            ("| `G7_steady_nvml_and_budget` |", "| `G1_dstar_and_s12_overshoot` |", "REPORT_T0_ROWS", "REPORT_T0_DUP"),
            ("| `gemma4_31b` | `d_star_u64_wrong_inv_r5` |", "| `qwen3_14b` | `id` |", "REPORT_T1_ROWS", "REPORT_T1_DUP"),
            ("| `gemma4_31b` | `+0.0716` |", "| `qwen3_14b` | `+0.1523` |", "REPORT_T2_ROWS", "REPORT_T2_DUP"),
            ("| `gemma4_31b` | `int4_g64` |", "| `qwen3_14b` | `nvfp4_g16` |", "REPORT_T3_ROWS", "REPORT_T3_DUP"),
            ("| `L2_down_proj` | `int4_g64` |", "| `L2_gate_proj` | `nvfp4_g16` |", "REPORT_T4_ROWS", "REPORT_T4_DUP"),
            ("| `bf16_ortho_gsr64` |", "| `u64_f32in_to_f32_max_abs_err` |", "REPORT_T5_ROWS", "REPORT_T5_DUP"),
            ("| `8192x14336` | `f32_dstar_had163` |", "| `2048x5120` | `bf16_dstar_u64` |", "REPORT_T6_ROWS", "REPORT_T6_DUP"),
        )
        for drop_prefix, dup_prefix, row_code, dup_code in table_markers:
            # Drop 1 row -> row count guard fires.
            dropped = "\n".join(ln for ln in md_lines if not ln.startswith(drop_prefix)) + "\n"
            self._expect_fail(lambda txt=dropped: v.verify_report_parity(txt, self.res), row_code)
            # Replace dropped row with duplicate of first row -> uniqueness guard fires with same row count.
            dup_line = next(ln for ln in md_lines if ln.startswith(dup_prefix))
            duped = "\n".join(dup_line if ln.startswith(drop_prefix) else ln for ln in md_lines) + "\n"
            self._expect_fail(lambda txt=duped: v.verify_report_parity(txt, self.res), dup_code)

        # Table 0 checks (key, verdict, col-3 evidence) + Table 5 notes + Table 6 P1-4 header.
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("`G1_dstar_and_s12_overshoot`", "`G9_fake`"), self.res), "REPORT_T0_KEY")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("| **`PROMOTE`** |", "| **`FALSIFIED`** |", 1), self.res), "REPORT_T0_VERDICT")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("27/27 all rotation/quantizer", "99/27 all rotation/quantizer"), self.res), "REPORT_T0_EVIDENCE")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("MISS +0.001408", "MISS +0.000000"), self.res), "REPORT_T5_NOTE")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("Unfused `GSR-64`/`H16` TM", "Unfused TM"), self.res), "REPORT_T6_HEADER")

        # Table 1..6 numeric parity checks.
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("0.064050", "0.999999", 1), self.res), "REPORT_T1_PARITY")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("+0.1523", "+0.9999", 1), self.res), "REPORT_T2_PARITY")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("0.055624", "0.999999", 1), self.res), "REPORT_T3_PARITY")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("`43.62`", "`10.00`", 1), self.res), "REPORT_T4_PARITY")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("`u64_f32in_to_f32_max_abs_err`", "`fake_metric`"), self.res), "REPORT_T5_KEY")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("0.00000191", "0.50000000", 1), self.res), "REPORT_T5_PARITY")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("2128.58", "100.00", 1), self.res), "REPORT_T6_PARITY")

        # Section-scoped prose headline, range, P1-4, and P2-1..4 checks.
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("## 0.", "## X."), self.res), "REPORT_SECTIONS")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("NVIDIA H200", "NVIDIA A100", 1), self.res), "PROSE_HW_GPU")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("sm_90", "sm_80", 1), self.res), "PROSE_HW_CC")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("139.81 GiB", "80.00 GiB", 1), self.res), "PROSE_HW_VRAM")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("PyTorch 2.11.0+cu130", "PyTorch 2.0", 1), self.res), "PROSE_HW_TORCH")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("CUDA 13.0", "CUDA 12.0", 1), self.res), "PROSE_HW_CUDA")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("Triton 3.6.0", "Triton 3.0", 1), self.res), "PROSE_HW_TRITON")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("-12.4%", "-20.7% to -44.2%", 1), self.res), "PROSE_STALE_RANGE")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("$0.2326", "$9.9999", 1), self.res), "PROSE_USD")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("184.48", "999.99", 1), self.res), "PROSE_WALL")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("32.00 MiB", "99.00 MiB", 1), self.res), "PROSE_TEARDOWN")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("1.3884x", "9.9999x", 1), self.res), "PROSE_GM_BF16_U64")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("1.3835x", "9.9999x", 1), self.res), "PROSE_GM_BF16_H163")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("3.1712x", "9.9999x", 1), self.res), "PROSE_GM_F32_U64")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("3.1014x", "9.9999x", 1), self.res), "PROSE_GM_F32_H163")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("Preregistration Erratum", "Err"), self.res), "PROSE_P21_ERRATUM")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("SW_POWER_CAP", "NONE", 1), self.res), "PROSE_P23_SWCAP")
        self._expect_fail(lambda: v.verify_report_parity(self.md.replace("rw_bytes_unfused", "x"), self.res), "PROSE_P24_UNFUSED")

    def test_08_runner_math_and_thue_morse_cpu_only(self) -> None:
        m5 = _load_local_module("_wc_opti_round05_modal", HERE / "modal_round5_h200.py")

        tm = m5.thue_morse_moments(m5.THUE_MORSE_SCHEDULE)
        self.assertEqual(tm["linear_moment_diff"], 0)
        self.assertEqual(tm["quadratic_moment_diff"], 0)
        pman = m5._prompt_manifest()
        self.assertEqual(pman["cal_prompts_sha256"], v.EXPECTED_CAL_PROMPTS_SHA256)
        self.assertEqual(pman["eval_prompts_sha256"], v.EXPECTED_EVAL_PROMPTS_SHA256)
        self.assertEqual(len(set(pman["cal_prompt_item_sha256s"]) & set(pman["eval_prompt_item_sha256s"])), 0)
        ops = m5.build_rotation_ops_np()
        self.assertEqual(ops["u64"].shape, (64, 64))
        self.assertEqual(ops["had163"].shape, (16, 16))
        mon = m5.SteadyNvmlMonitor(device_index=0, poll_hz=200.0, mock_power_w=320.0)
        mon.start()
        time.sleep(0.05)
        nrep = mon.stop(steps=10, total_tokens=10240, total_gb=1.0)
        self.assertEqual(nrep["backend"], "mock")
        self.assertFalse(nrep["telemetry_complete"])
        runner_src = (HERE / "modal_round5_h200.py").read_text(encoding="utf-8")
        self.assertIn("out_f32_unfused", runner_src)
        self.assertIn("out=out_bf16_unfused.view(-1, 64)", runner_src)
        self.assertIn("exact_sp = statistics.mean", runner_src)

    def test_09_cross_doc_index_and_readme_parity(self) -> None:
        idx_txt = v._read_lf_utf8(v.INDEX_PATH) if v.INDEX_PATH.is_file() else _sample_index_md(self.res)
        rdm_txt = v._read_lf_utf8(v.README_PATH) if v.README_PATH.is_file() else _sample_readme_md(self.res)
        v.verify_index_parity(idx_txt, self.res)
        v.verify_readme_parity(rdm_txt, self.res)

        caught = v.run_r5_negative_controls(self.raw, self.res, self.md, index_text=idx_txt, readme_text=rdm_txt)
        expected_cnt = 44 + (3 if idx_txt is not None else 0) + (3 if rdm_txt is not None else 0)
        self.assertGreaterEqual(len(caught), expected_cnt)

        self._expect_fail(lambda: v.verify_index_parity(idx_txt.replace("-12.4%..-44.2%", "-20.7%..-44.2%", 1), self.res), "INDEX_STALE_RANGE")
        self._expect_fail(
            lambda: v.verify_index_parity(
                idx_txt.replace("(-7.8%..-44.2% all-27; D^*+U_64 -12.4%..-44.2%)", "-12.4%..-44.2%", 1),
                self.res,
            ),
            "INDEX_UNQUALIFIED_RANGE",
        )
        self._expect_fail(lambda: v.verify_index_parity(idx_txt.replace("Progression Chain:", "Chain:"), self.res), "INDEX_CHAIN_MISSING")
        self._expect_fail(lambda: v.verify_index_parity(idx_txt.replace("189/189", "0/189", 1), self.res), "INDEX_CHAIN_PARITY")
        self._expect_fail(lambda: v.verify_index_parity(idx_txt.replace("**Round 05**", "**Round 99**"), self.res), "INDEX_R5_ROW")
        self._expect_fail(lambda: v.verify_index_parity(idx_txt.replace("Fused Triton vs `GSR-64`/`Block-H16`", "Fused Triton", 1), self.res), "INDEX_R5_LABEL")
        self._expect_fail(lambda: v.verify_index_parity(idx_txt.replace("[PRE-AUDIT / TEAM-OPEN]", "[RAW]"), self.res), "INDEX_R5_TAG")
        self._expect_fail(lambda: v.verify_index_parity(idx_txt.replace("43.62 dB", "10.00 dB", 1), self.res), "INDEX_R5_SUMMARY")
        self._expect_fail(lambda: v.verify_index_parity(idx_txt.replace("D^*+U_64", "D^*", 2).replace("D^*", "OP", 1), self.res), "INDEX_UNQUALIFIED_RANGE")
        self._expect_fail(
            lambda: v.verify_index_parity(
                idx_txt.replace("`D^*+U_64`", "`OP`", 1) if "`D^*+U_64`" in idx_txt else idx_txt.replace("27/27 (D^*+U_64", "27/27 (OP", 1),
                self.res,
            ),
            "INDEX_R5_SUMMARY",
        )
        self._expect_fail(lambda: v.verify_index_parity(idx_txt.replace("`$0.2326`", "`$9.9999`", 1), self.res), "INDEX_R5_SPEND")

        self._expect_fail(lambda: v.verify_readme_parity(rdm_txt.replace("-12.4%..-44.2%", "-20.7%..-44.2%", 1), self.res), "README_STALE_RANGE")
        self._expect_fail(
            lambda: v.verify_readme_parity(
                rdm_txt.replace("(-7.8%..-44.2% all-27; D^*+U_64 -12.4%..-44.2%)", "-12.4%..-44.2%", 1),
                self.res,
            ),
            "README_UNQUALIFIED_RANGE",
        )
        self._expect_fail(lambda: v.verify_readme_parity(rdm_txt.replace("Round 05", "Round 99"), self.res), "README_R5_LINE")
        self._expect_fail(lambda: v.verify_readme_parity(rdm_txt.replace("GSR-64", "OLD_OP", 1), self.res), "README_R5_PARITY")


def main() -> int:
    t0 = time.monotonic()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestRound05Verifier)
    runner = unittest.TextTestRunner(stream=io.StringIO(), verbosity=0)
    result = runner.run(suite)
    if not result.wasSuccessful():
        for tc, tb in result.failures + result.errors:
            sys.stderr.write(f"FAIL {tc}:\n{tb}\n")
        return 1
    out = {
        "status": "PASS",
        "tests_run": result.testsRun,
        "failures": len(result.failures),
        "errors": len(result.errors),
    }
    sys.stdout.write(json.dumps(out, sort_keys=True) + "\n")
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sys.stderr.write(f"[test-r5] ok tests={result.testsRun} wall_s={time.monotonic()-t0:.4f} max_rss_kb={rss_kb}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
