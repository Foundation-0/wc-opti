#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Comprehensive Stdlib Unit & R5 Negative-Control Test Suite for EXP-BREV-POLYMERIZED-SM120.

100% pure Python stdlib (zero local GPU, zero Brev calls, zero bare asserts, 3x -I compatible).
Exercises every single `require_ok` guard and exact boundary equality in `verify_brev_poly_sm120.py`
without depending on live `STAGE1_VERDICT.json` parity inside `--test-cmd` (mutation-safe!).
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

import verify_brev_poly_sm120 as vmod  # noqa: E402


class TestBrevPolySm120Verifier(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.bundle = vmod.load_raw_bundle(STUDY_DIR)
        cls.prereg = cls.bundle["prereg"]

    def _assert_ve(self, expected_code: str, fn: object) -> None:
        with self.assertRaises(vmod.VerifyError) as ctx:
            fn()  # type: ignore[operator]
        self.assertEqual(ctx.exception.code, expected_code)

    def _call_kg1(
        self,
        *,
        prereg: dict | None = None,
        spend: dict | None = None,
        post_del: str | None = None,
        gpu_csv: str | None = None,
        brev_meta: dict | None = None,
        lifecycle_txts: dict | None = None,
        nvidia_smi_q: str | None = None,
        host_receipts: dict | None = None,
    ) -> dict:
        b = self.bundle
        return vmod.verify_kg1_brev_and_gpu(
            self.prereg if prereg is None else prereg,
            b["spend"] if spend is None else spend,
            b["post_del"] if post_del is None else post_del,
            b["gpu_csv"] if gpu_csv is None else gpu_csv,
            b["brev_meta"] if brev_meta is None else brev_meta,
            b["lifecycle_txts"] if lifecycle_txts is None else lifecycle_txts,
            b["nvidia_smi_q"] if nvidia_smi_q is None else nvidia_smi_q,
            b["host_receipts"] if host_receipts is None else host_receipts,
        )

    def _call_kg2(
        self,
        *,
        prereg: dict | None = None,
        arm1: dict | None = None,
        wht_ptx: bytes | None = None,
        tier1_ptx: bytes | None = None,
        bat_ptx: str | None = None,
        sass_texts: dict | None = None,
        ncu_csvs: dict | None = None,
        ncu_errs: dict | None = None,
    ) -> dict:
        b = self.bundle
        return vmod.verify_kg2_live_lean_u64(
            self.prereg if prereg is None else prereg,
            b["arm1"] if arm1 is None else arm1,
            b["wht_ptx"] if wht_ptx is None else wht_ptx,
            b["tier1_ptx"] if tier1_ptx is None else tier1_ptx,
            b["bat_ptx"] if bat_ptx is None else bat_ptx,
            b["sass_texts"] if sass_texts is None else sass_texts,
            b["ncu_csvs"] if ncu_csvs is None else ncu_csvs,
            b["ncu_errs"] if ncu_errs is None else ncu_errs,
        )

    # --- Strict Type / JSON / Path / UTC / Combinatorics Guards ---

    def test_strict_types_and_json_parser(self) -> None:
        self.assertEqual(vmod.require_strict_int(5, "x"), 5)
        self._assert_ve("STRICT_INT_REQUIRED", lambda: vmod.require_strict_int(True, "x"))
        self.assertEqual(vmod.require_finite_float(1.5, "x"), 1.5)
        self._assert_ve("FINITE_FLOAT_REQUIRED", lambda: vmod.require_finite_float(False, "x"))
        self._assert_ve("NONFINITE_FLOAT", lambda: vmod.require_finite_float(float("inf"), "x"))
        self._assert_ve("JSON_DUP_KEY", lambda: vmod.parse_json_strict(b'{"a":1,"a":2}\n'))
        self._assert_ve("JSON_CONST_FORBIDDEN", lambda: vmod.parse_json_strict(b'{"a":NaN}\n'))
        self._assert_ve("JSON_FLOAT_OVERFLOW", lambda: vmod.parse_json_strict(b'{"a":1e999}\n'))
        self._assert_ve("JSON_FLOAT_UNDERFLOW", lambda: vmod.parse_json_strict(b'{"a":1e-999}\n'))
        self._assert_ve("JSON_INT_TOO_LARGE", lambda: vmod.parse_json_strict(b'{"a":' + b"9" * 130 + b'}\n'))
        self._assert_ve("CR_BYTE_FORBIDDEN", lambda: vmod.parse_json_strict(b'{"a":1}\r\n'))
        self.assertTrue(vmod.strict_json_eq({"a": [1, 0.0, True]}, {"a": [1, 0.0, True]}))
        self.assertFalse(vmod.strict_json_eq(1, True))
        self.assertFalse(vmod.strict_json_eq(0.0, -0.0))
        self.assertFalse(vmod.strict_json_eq(float("inf"), float("inf")))
        self.assertFalse(vmod.strict_json_eq({"a": 1}, {"b": 1}))
        self.assertFalse(vmod.strict_json_eq([1], [1, 2]))
        self._assert_ve("JSON_PARSE_ERROR", lambda: vmod.parse_json_strict(b"{bad json\n"))
        exact_128 = b'{"n":' + (b"9" * 128) + b"}\n"
        self.assertEqual(len(str(vmod.parse_json_strict(exact_128)["n"])), 128)
        self._assert_ve("BAD_UTC_TIMESTAMP", lambda: vmod.parse_utc_iso("not-a-date", "ts"))
        self._assert_ve("NVSMI_PARSE_ERROR", lambda: vmod._parse_nvidia_smi_q("Driver Version : 595.112.07\n"))
        self._assert_ve(
            "NVSMI_PARSE_ERROR",
            lambda: vmod._parse_nvidia_smi_q(self.bundle["nvidia_smi_q"].replace("FB Memory Usage", "Other Mem")),
        )
        self.assertFalse(vmod._parse_ncu_err("", "empty.err")["benign_pynvml_futurewarning"])
        self._assert_ve("NCU_ERR_UNEXPECTED", lambda: vmod._parse_ncu_err("FATAL: bad\n", "bad.err"))
        # Strict regex guard: prefix-injection like "import pynvml; CUDA_ERROR" MUST fail closed!
        self._assert_ve("NCU_ERR_UNEXPECTED", lambda: vmod._parse_ncu_err("import pynvml; CUDA_ERROR\n", "inj.err"))
        self._assert_ve(
            "NCU_ERR_UNEXPECTED",
            lambda: vmod._parse_ncu_err("/tmp/bad.py:1: FutureWarning: The pynvml package is deprecated.\n", "inj2.err"),
        )

    def test_read_bytes_nofollow_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "sub").mkdir()
            (root / "sub" / "ok.txt").write_text("hi\n", encoding="utf-8")
            self.assertEqual(vmod.read_bytes_nofollow(root, "sub/ok.txt"), b"hi\n")
            self._assert_ve("BAD_REL_PATH", lambda: vmod.read_bytes_nofollow(root, "../escape"))
            self._assert_ve("NOT_REGULAR_FILE", lambda: vmod.read_bytes_nofollow(root, "sub"))
            os.symlink(root / "sub" / "ok.txt", root / "link.txt")
            self._assert_ve("FILE_READ_ERROR", lambda: vmod.read_bytes_nofollow(root, "link.txt"))

    def test_bent4_rm14_independent_guards(self) -> None:
        ok = vmod.verify_bent4_rm14_independently()
        self.assertEqual(ok["min_dist"], 6)
        non_bent = [0] * 16
        self._assert_ve("BENT4_MASK_MISMATCH", lambda: vmod.verify_bent4_rm14_independently(non_bent))
        self._assert_ve("BENT4_NOT_FLAT", lambda: vmod.verify_bent4_rm14_independently(non_bent, expected_mask=None))
        self._assert_ve("BENT4_RM14_DIST", lambda: vmod.verify_bent4_rm14_independently(non_bent, expected_mask=None, check_walsh=False))

    # --- KG1 Guards (Lifecycle, Spend, Meta, nvidia-smi -q, & Host Receipts) ---

    def test_kg1_brev_and_gpu_guards(self) -> None:
        res = self._call_kg1()
        self.assertTrue(res["pass"])
        self.assertEqual(res["exec_window_s"], 3550)
        self.assertEqual(res["active_compute_wall_s"], 4135)
        self.assertEqual(res["billed_wall_s"], 4778)

        # Lifecycle file mismatch vs BREV_SPEND_RECEIPT.json
        lc = dict(self.bundle["lifecycle_txts"])
        lc["brev_provision_start.txt"] = "2026-12-04T07:19:55Z\n"
        self._assert_ve("BREV_LIFECYCLE_TS_MISMATCH", lambda: self._call_kg1(lifecycle_txts=lc))

        # Post-delete file empty, timestamp mismatch, missing JSON, non-zero instances, & exact 2-line boundary
        self._assert_ve("BREV_POST_DEL_EMPTY", lambda: self._call_kg1(post_del=""))
        self._assert_ve(
            "BREV_POST_DEL_TS_MISMATCH",
            lambda: self._call_kg1(post_del=self.bundle["post_del"].replace("08:39:32Z", "08:39:33Z")),
        )
        self._assert_ve(
            "BREV_LS_NOT_ZERO",
            lambda: self._call_kg1(post_del="2026-12-04T08:39:32Z\nNo instances in org aska\n"),
        )
        self._assert_ve(
            "BREV_LS_NOT_ZERO",
            lambda: self._call_kg1(post_del='2026-12-04T08:39:32Z\nNo instances in org aska\n{"workspaces": ["x"]}\n'),
        )
        self.assertTrue(
            self._call_kg1(post_del='2026-12-04T08:39:32Z\nNo instances in org aska {"workspaces": null}\n')["pass"]
        )

        # Chronological ordering boundaries: every '<' fails on equality; '<=' passes on equality
        for a_k, b_k in (
            ("brev_provision_start.txt", "brev_provision_ready.txt"),
            ("brev_provision_ready.txt", "results/start_utc.txt"),
            ("results/start_utc.txt", "results/end_utc.txt"),
            ("results/end_utc.txt", "brev_delete_start.txt"),
            ("brev_delete_done.txt", "post_del"),
        ):
            sp_o = copy.deepcopy(self.bundle["spend"])
            lc_o = dict(self.bundle["lifecycle_txts"])
            pd_o = self.bundle["post_del"]
            if b_k == "post_del":
                sp_o["delete_confirmed_zero_utc"] = sp_o["delete_done_utc"]
                pd_o = pd_o.replace("2026-12-04T08:39:32Z", sp_o["delete_done_utc"])
            else:
                ts_val = lc_o[a_k].strip()
                lc_o[b_k] = ts_val + "\n"
                if b_k == "brev_provision_ready.txt":
                    sp_o["provision_ready_utc"] = ts_val
                elif b_k == "brev_delete_start.txt":
                    sp_o["delete_start_utc"] = ts_val
            self._assert_ve("BREV_LIFECYCLE_ORDER", lambda sp=sp_o, lc=lc_o, pd=pd_o: self._call_kg1(spend=sp, lifecycle_txts=lc, post_del=pd))

        # Exact equality at t_del_start <= t_del_done must PASS
        sp_eq_del = copy.deepcopy(self.bundle["spend"])
        lc_eq_del = dict(self.bundle["lifecycle_txts"])
        sp_eq_del["delete_start_utc"] = sp_eq_del["delete_done_utc"]
        lc_eq_del["brev_delete_start.txt"] = sp_eq_del["delete_done_utc"] + "\n"
        self.assertTrue(self._call_kg1(spend=sp_eq_del, lifecycle_txts=lc_eq_del)["pass"])

        # Wall, active wall, hourly, active spend, billed spend, budget cap, post_delete_instances
        sp = copy.deepcopy(self.bundle["spend"])
        sp["delete_confirmed_zero_utc"] = "2026-12-04T12:00:00Z"
        pd_late = self.bundle["post_del"].replace("2026-12-04T08:39:32Z", "2026-12-04T12:00:00Z")
        self._assert_ve("BREV_WALL_EXCEEDED", lambda: self._call_kg1(spend=sp, post_del=pd_late))

        sp = copy.deepcopy(self.bundle["spend"])
        sp["active_compute_wall_s"] += 50
        self._assert_ve("BREV_ACTIVE_WALL_MISMATCH", lambda: self._call_kg1(spend=sp))

        sp = copy.deepcopy(self.bundle["spend"])
        sp["billed_wall_s"] += 50
        self._assert_ve("BREV_WALL_MISMATCH", lambda: self._call_kg1(spend=sp))

        sp = copy.deepcopy(self.bundle["spend"])
        sp["hourly_rate_usd"] = 0.0
        self._assert_ve("BREV_HOURLY_NONPOS", lambda: self._call_kg1(spend=sp))

        sp = copy.deepcopy(self.bundle["spend"])
        sp["active_compute_spend_usd"] += 1.0
        self._assert_ve("BREV_ACTIVE_SPEND_RECALC", lambda: self._call_kg1(spend=sp))

        sp = copy.deepcopy(self.bundle["spend"])
        sp["estimated_spend_usd"] += 1.0
        self._assert_ve("BREV_SPEND_RECALC", lambda: self._call_kg1(spend=sp))

        pr_cap = copy.deepcopy(self.prereg)
        pr_cap["kill_gates"]["KG1_brev_lifecycle_and_budget"]["max_spend_usd"] = 1.0
        self._assert_ve("BREV_BUDGET_EXCEEDED", lambda: self._call_kg1(prereg=pr_cap))

        sp = copy.deepcopy(self.bundle["spend"])
        sp["hard_cap_usd"] = 15.0
        self._assert_ve("BREV_RECEIPT_CAP_MISMATCH", lambda: self._call_kg1(spend=sp))

        sp = copy.deepcopy(self.bundle["spend"])
        sp["budget_compliant"] = False
        self._assert_ve("BREV_RECEIPT_NOT_COMPLIANT", lambda: self._call_kg1(spend=sp))

        sp = copy.deepcopy(self.bundle["spend"])
        sp["post_delete_instances"] = 1
        self._assert_ve("BREV_INSTANCES_NONZERO", lambda: self._call_kg1(spend=sp))

        # BREV_SPEND_RECEIPT hardware cross-check guards against gpu_summary.csv & PREREG
        sp = copy.deepcopy(self.bundle["spend"])
        sp["gpu"] = "Other GPU"
        self._assert_ve("BREV_RECEIPT_GPU_MISMATCH", lambda: self._call_kg1(spend=sp))

        sp = copy.deepcopy(self.bundle["spend"])
        sp["compute_cap"] = "9.0"
        self._assert_ve("BREV_RECEIPT_CC_MISMATCH", lambda: self._call_kg1(spend=sp))

        sp = copy.deepcopy(self.bundle["spend"])
        sp["vram_gib"] = 48
        self._assert_ve("BREV_RECEIPT_VRAM_MISMATCH", lambda: self._call_kg1(spend=sp))

        self._assert_ve("NVSMI_VRAM_MISMATCH", lambda: self._call_kg1(gpu_csv=self.bundle["gpu_csv"].replace("97887 MiB", "97887 GB")))
        self._assert_ve("GPU_POWER_LIMIT_INVALID", lambda: self._call_kg1(gpu_csv=self.bundle["gpu_csv"].replace("600.00 W", "bad_w")))
        self._assert_ve("GPU_POWER_LIMIT_INVALID", lambda: self._call_kg1(gpu_csv=self.bundle["gpu_csv"].replace("600.00 W", "0.00 W")))

        # brev_instance_meta.json guards
        self._assert_ve("BREV_META_MISMATCH", lambda: self._call_kg1(brev_meta={"workspaces": []}))
        bm_bad = copy.deepcopy(self.bundle["brev_meta"])
        bm_bad["workspaces"][0]["id"] = "wrong_id"
        self._assert_ve("BREV_META_MISMATCH", lambda: self._call_kg1(brev_meta=bm_bad))

        # gpu_summary.csv & nvidia_smi_q.txt cross-check guards
        self._assert_ve("GPU_SUMMARY_ROWS", lambda: self._call_kg1(gpu_csv="name,compute_cap\n"))
        self._assert_ve("GPU_NOT_BLACKWELL", lambda: self._call_kg1(gpu_csv=self.bundle["gpu_csv"].replace("RTX PRO 6000 Blackwell", "OldGPU")))
        self._assert_ve("GPU_CC_MISMATCH", lambda: self._call_kg1(gpu_csv=self.bundle["gpu_csv"].replace("12.0", "8.0")))

        nsq = self.bundle["nvidia_smi_q"]
        self._assert_ve("NVSMI_GPU_COUNT", lambda: self._call_kg1(nvidia_smi_q=nsq.replace("Attached GPUs                                          : 1", "Attached GPUs                                          : 2")))
        self._assert_ve("NVSMI_PRODUCT_MISMATCH", lambda: self._call_kg1(nvidia_smi_q=nsq.replace("NVIDIA RTX PRO 6000 Blackwell Server Edition", "Other GPU")))
        self._assert_ve("NVSMI_ARCH_MISMATCH", lambda: self._call_kg1(nvidia_smi_q=nsq.replace("Product Architecture                               : Blackwell", "Product Architecture                               : Hopper")))
        self._assert_ve("NVSMI_DRIVER_MISMATCH", lambda: self._call_kg1(nvidia_smi_q=nsq.replace("Driver Version                                         : 595.112.07", "Driver Version                                         : 550.00.00")))
        self._assert_ve("NVSMI_BUSID_MISMATCH", lambda: self._call_kg1(nvidia_smi_q=nsq.replace("Bus Id                                         : 00000000:2F:00.0", "Bus Id                                         : 00000000:01:00.0")))
        self._assert_ve("NVSMI_VRAM_MISMATCH", lambda: self._call_kg1(nvidia_smi_q=nsq.replace("Total                                          : 97887 MiB", "Total                                          : 24576 MiB")))
        self._assert_ve("NVSMI_THERMAL_COUNTER_NONZERO", lambda: self._call_kg1(nvidia_smi_q=nsq.replace("HW Thermal Slowdown                            : 0 us", "HW Thermal Slowdown                            : 50 us")))

        # 7 host & CUDA toolchain receipts guards
        hr = dict(self.bundle["host_receipts"])
        hr["results/cuda_tools.txt"] = "/usr/local/cuda-13.2/bin/ptxas\n"
        self._assert_ve("CUDA_TOOLS_MISSING", lambda: self._call_kg1(host_receipts=hr))

        hr = dict(self.bundle["host_receipts"])
        hr["results/ptxas_version.txt"] = "unknown tool\n"
        self._assert_ve("TOOL_VERSION_INVALID", lambda: self._call_kg1(host_receipts=hr))

        hr = dict(self.bundle["host_receipts"])
        hr["results/ptxas_version.txt"] = hr["results/ptxas_version.txt"].replace("release 13.2,", "release 12.8,")
        self._assert_ve("TOOL_VERSION_MISMATCH", lambda: self._call_kg1(host_receipts=hr))

        hr = dict(self.bundle["host_receipts"])
        hr["results/cuobjdump_version.txt"] = hr["results/cuobjdump_version.txt"].replace("release 13.2,", "release 13.0,")
        self._assert_ve("TOOL_VERSION_MISMATCH", lambda: self._call_kg1(host_receipts=hr))

        hr = dict(self.bundle["host_receipts"])
        hr["results/env_versions.txt"] = "gpu= Other cc= (8, 0)\n"
        self._assert_ve("ENV_VERSIONS_MISMATCH", lambda: self._call_kg1(host_receipts=hr))

        hr = dict(self.bundle["host_receipts"])
        hr["results/env_versions.txt"] = "gpu= NVIDIA RTX PRO 6000 Blackwell Server Edition cc= (12, 0)\n"
        self._assert_ve("ENV_VERSIONS_MISMATCH", lambda: self._call_kg1(host_receipts=hr))
        self.assertEqual(res["cuda_driver_version"], "13.2")
        self.assertEqual(res["cuda_toolchain_version"], "13.2")
        self.assertEqual(res["torch_version"], "2.11.0+cu128")
        self.assertEqual(res["torch_cuda_runtime"], "12.8")
        self.assertEqual(res["gpu_power_limit_w"], 600.0)

        hr = dict(self.bundle["host_receipts"])
        hr["results/ram_info.txt"] = "empty\n"
        self._assert_ve("HOST_SYSINFO_INVALID", lambda: self._call_kg1(host_receipts=hr))

    # --- KG2, NCU CSV/ERR, SASS & Register Guards ---

    def test_kg2_live_lean_u64_and_ncu_guards(self) -> None:
        b = self.bundle
        res = self._call_kg2()
        self.assertTrue(res["pass"])
        self.assertEqual(res["ptxas_rc"], 0)
        self.assertEqual(res["ncu_summary"]["holo_wht_u64_batched"]["ptxas_used_regs"], 14)
        self.assertEqual(res["ncu_summary"]["holo_wht_u64_batched"]["ncu_allocated_regs"], 16)
        self.assertEqual(res["ncu_err_audit"]["unexpected_err_lines"], 0)

        # NCU CSV parser guards ((metric, unit)-keyed, dup check, missing metric, positivity/upper bounds)
        self._assert_ve("NCU_EMPTY", lambda: vmod._parse_ncu_csv('"CC","Kernel Name"\n', "holo_wht_u64_batched"))
        ncu0 = b["ncu_csvs"]["holo_wht_u64_batched.csv"]
        self._assert_ve("NCU_NOT_CC12", lambda: vmod._parse_ncu_csv(ncu0.replace('"12.0"', '"9.0"'), "holo_wht_u64_batched"))
        self._assert_ve("NCU_KERNEL_MISMATCH", lambda: vmod._parse_ncu_csv(ncu0, "other_kernel"))
        self._assert_ve("NCU_DUP_METRIC", lambda: vmod._parse_ncu_csv(ncu0 + '\n"0","1","p","h","holo_wht_u64_batched","1","7","(64,1,1)","(1,1,1)","0","12.0","S","Duration","ns","569696","","","","",""\n', "holo_wht_u64_batched"))
        self._assert_ve("NCU_MISSING_METRIC", lambda: vmod._parse_ncu_csv(ncu0.replace('"DRAM Throughput","%","53.37"', '"Other Metric","%","53.37"'), "holo_wht_u64_batched"))
        self._assert_ve("NCU_SPILL_NONZERO", lambda: vmod._parse_ncu_csv(ncu0.replace('"Local Memory Spilling Requests","","0"', '"Local Memory Spilling Requests","","2"'), "holo_wht_u64_batched"))
        self._assert_ve("NCU_BAD_STATS", lambda: vmod._parse_ncu_csv(ncu0.replace('"Registers Per Thread","register/thread","16"', '"Registers Per Thread","register/thread","64"'), "holo_wht_u64_batched"))
        self._assert_ve("NCU_BAD_STATS", lambda: vmod._parse_ncu_csv(ncu0.replace('"Registers Per Thread","register/thread","16"', '"Registers Per Thread","register/thread","0"'), "holo_wht_u64_batched"))
        self._assert_ve("NCU_BAD_STATS", lambda: vmod._parse_ncu_csv(ncu0.replace('"Duration","ns","569696"', '"Duration","ns","0"'), "holo_wht_u64_batched"))
        self._assert_ve("NCU_BAD_STATS", lambda: vmod._parse_ncu_csv(ncu0.replace('"DRAM Throughput","%","53.37"', '"DRAM Throughput","%","0"'), "holo_wht_u64_batched"))
        self._assert_ve("NCU_BAD_STATS", lambda: vmod._parse_ncu_csv(ncu0.replace('"DRAM Throughput","%","53.37"', '"DRAM Throughput","%","101"'), "holo_wht_u64_batched"))
        self._assert_ve("NCU_BAD_STATS", lambda: vmod._parse_ncu_csv(ncu0.replace('"Memory Throughput","byte/s","851815986069.76"', '"Memory Throughput","byte/s","0"'), "holo_wht_u64_batched"))
        self._assert_ve("NCU_BAD_STATS", lambda: vmod._parse_ncu_csv(ncu0.replace('"Theoretical Occupancy","%","100"', '"Theoretical Occupancy","%","0"'), "holo_wht_u64_batched"))
        self._assert_ve("NCU_BAD_STATS", lambda: vmod._parse_ncu_csv(ncu0.replace('"Theoretical Occupancy","%","100"', '"Theoretical Occupancy","%","101"'), "holo_wht_u64_batched"))
        self._assert_ve("NCU_BAD_STATS", lambda: vmod._parse_ncu_csv(ncu0.replace('"Achieved Occupancy","%","27.89"', '"Achieved Occupancy","%","0"'), "holo_wht_u64_batched"))
        self._assert_ve("NCU_BAD_STATS", lambda: vmod._parse_ncu_csv(ncu0.replace('"Achieved Occupancy","%","27.89"', '"Achieved Occupancy","%","100.1"'), "holo_wht_u64_batched"))
        # Exact boundaries: regs==32, dram_pct==100, theo_occ==100, ach_occ==theo_occ must pass
        ncu_eq = (
            ncu0.replace('"Registers Per Thread","register/thread","16"', '"Registers Per Thread","register/thread","32"')
            .replace('"DRAM Throughput","%","53.37"', '"DRAM Throughput","%","100"')
            .replace('"Achieved Occupancy","%","27.89"', '"Achieved Occupancy","%","100"')
        )
        self.assertEqual(vmod._parse_ncu_csv(ncu_eq, "holo_wht_u64_batched")["ncu_allocated_regs"], 32)
        self.assertEqual(res["sass_exec_insn_counts"]["wht_u64_sm120.sass"], 37)
        self.assertEqual(res["sass_raw_line_counts"]["wht_u64_sm120.sass"], 48)

        # PTX SHA, body splice, ptxas, SASS empty/insn/LDL/STL, exactness, GB/s, ptxas-vs-ncu regs, .err
        self._assert_ve("WHT_PTX_SHA_MISMATCH", lambda: self._call_kg2(wht_ptx=b["wht_ptx"] + b" "))
        self._assert_ve("TIER1_PTX_SHA_MISMATCH", lambda: self._call_kg2(tier1_ptx=b["tier1_ptx"] + b" "))

        a1 = copy.deepcopy(b["arm1"])
        a1["verbatim_lean_ptx"]["wht_u64_sm120_sha256"] = "0" * 64
        self._assert_ve("WHT_PTX_SHA_MISMATCH", lambda: self._call_kg2(arm1=a1))

        a1 = copy.deepcopy(b["arm1"])
        a1["verbatim_lean_ptx"]["tier1_sm120_sha256"] = "0" * 64
        self._assert_ve("TIER1_PTX_SHA_MISMATCH", lambda: self._call_kg2(arm1=a1))

        pr_bad = copy.deepcopy(self.prereg)
        fake_ptx = b".version 8.7\n.target sm_120\n"
        pr_bad["lean_ptx_anchors"]["wht_u64_sm120_ptx_sha256"] = hashlib.sha256(fake_ptx).hexdigest()
        a1 = copy.deepcopy(b["arm1"])
        a1["verbatim_lean_ptx"]["wht_u64_sm120_sha256"] = pr_bad["lean_ptx_anchors"]["wht_u64_sm120_ptx_sha256"]
        self._assert_ve("WHT_BODY_EXTRACT", lambda: self._call_kg2(prereg=pr_bad, arm1=a1, wht_ptx=fake_ptx))

        a1 = copy.deepcopy(b["arm1"])
        a1["batched_sm120_ptx"]["splice_hashes"]["lean_u64_body_sha256"] = "0" * 64
        self._assert_ve("LEAN_BODY_SPLICE_SHA", lambda: self._call_kg2(arm1=a1))
        self._assert_ve("LEAN_BODY_NOT_VERBATIM", lambda: self._call_kg2(bat_ptx="not verbatim"))

        a1 = copy.deepcopy(b["arm1"])
        a1["verbatim_lean_ptx"]["wht_u64_asm"]["returncode"] = 255
        self._assert_ve("PTXAS_RC_NONZERO", lambda: self._call_kg2(arm1=a1))

        a1 = copy.deepcopy(b["arm1"])
        a1["verbatim_lean_ptx"]["wht_u64_asm"]["entries"]["holo_wht_u64_tiled"]["stack_bytes"] = 8
        self._assert_ve("PTXAS_STACK_NONZERO", lambda: self._call_kg2(arm1=a1))

        a1 = copy.deepcopy(b["arm1"])
        a1["verbatim_lean_ptx"]["wht_u64_asm"]["entries"]["holo_wht_u64_tiled"]["spill_loads_bytes"] = 4
        self._assert_ve("PTXAS_SPILL_NONZERO", lambda: self._call_kg2(arm1=a1))

        st = dict(b["sass_texts"])
        st["wht_u64_sm120.sass"] = st["wht_u64_sm120.sass"] + " "
        self._assert_ve("SASS_SHA_MISMATCH", lambda: self._call_kg2(sass_texts=st))

        # Empty SASS disassembly -> SASS_EMPTY_DISASM
        a1_empty = copy.deepcopy(b["arm1"])
        st_empty = dict(b["sass_texts"])
        st_empty["wht_u64_sm120.sass"] = "// no insns\n"
        a1_empty["verbatim_lean_ptx"]["wht_u64_asm"]["sass_stats"]["sass_sha256"] = hashlib.sha256(st_empty["wht_u64_sm120.sass"].encode("utf-8")).hexdigest()
        a1_empty["verbatim_lean_ptx"]["wht_u64_asm"]["sass_stats"]["total_sass_insns"] = 0
        self._assert_ve("SASS_EMPTY_DISASM", lambda: self._call_kg2(arm1=a1_empty, sass_texts=st_empty))

        # SASS insn count mismatch
        a1_cnt = copy.deepcopy(b["arm1"])
        a1_cnt["verbatim_lean_ptx"]["wht_u64_asm"]["sass_stats"]["total_sass_insns"] = 1
        self._assert_ve("SASS_INSN_COUNT_MISMATCH", lambda: self._call_kg2(arm1=a1_cnt))

        a1 = copy.deepcopy(b["arm1"])
        st = dict(b["sass_texts"])
        st["wht_u64_sm120.sass"] += "\n/*0ff0*/ STL [R1], R0;\n"
        a1["verbatim_lean_ptx"]["wht_u64_asm"]["sass_stats"]["sass_sha256"] = hashlib.sha256(st["wht_u64_sm120.sass"].encode("utf-8")).hexdigest()
        a1["verbatim_lean_ptx"]["wht_u64_asm"]["sass_stats"]["total_sass_insns"] += 1
        a1["verbatim_lean_ptx"]["wht_u64_asm"]["sass_stats"]["STL"] = 1
        self._assert_ve("SASS_STL_NONZERO", lambda: self._call_kg2(arm1=a1, sass_texts=st))

        a1 = copy.deepcopy(b["arm1"])
        a1["verbatim_lean_ptx"]["wht_u64_max_fp64_abs_err"] = 1e-3
        self._assert_ve("U64_FP64_ERR", lambda: self._call_kg2(arm1=a1))

        # NOP-only SASS disassembly also hits SASS_EMPTY_DISASM
        a1_nop = copy.deepcopy(b["arm1"])
        st_nop = dict(b["sass_texts"])
        st_nop["wht_u64_sm120.sass"] = "/*0000*/ NOP;\n/*0010*/ BRA 0x10;\n"
        a1_nop["verbatim_lean_ptx"]["wht_u64_asm"]["sass_stats"]["sass_sha256"] = hashlib.sha256(st_nop["wht_u64_sm120.sass"].encode("utf-8")).hexdigest()
        a1_nop["verbatim_lean_ptx"]["wht_u64_asm"]["sass_stats"]["total_sass_insns"] = 2
        self._assert_ve("SASS_EMPTY_DISASM", lambda: self._call_kg2(arm1=a1_nop, sass_texts=st_nop))

        # Test vector count & batched parity key guards
        a1_vec = copy.deepcopy(b["arm1"])
        a1_vec["verbatim_lean_ptx"]["wht_u64_live_test_vectors"] = 0
        self._assert_ve("U64_TEST_VEC_COUNT", lambda: self._call_kg2(arm1=a1_vec))

        a1_pk = copy.deepcopy(b["arm1"])
        a1_pk["batched_sm120_ptx"].pop("parity_65536_tiles_mismatches")
        self._assert_ve("U64_PARITY_KEY_INVALID", lambda: self._call_kg2(arm1=a1_pk))

        a1_pk0 = copy.deepcopy(b["arm1"])
        a1_pk0["batched_sm120_ptx"]["parity_0_tiles_mismatches"] = a1_pk0["batched_sm120_ptx"].pop("parity_65536_tiles_mismatches")
        self._assert_ve("U64_PARITY_KEY_INVALID", lambda: self._call_kg2(arm1=a1_pk0))

        # Batched counter, ratio recalc, & >=min_batched_gb_per_s across all 3 kernels
        a1 = copy.deepcopy(b["arm1"])
        a1["batched_sm120_ptx"]["nvml_runs"]["holo_wht_u64_batched"]["steps"] = 0
        self._assert_ve("U64_BATCH_COUNTER_INVALID", lambda: self._call_kg2(arm1=a1))

        a1 = copy.deepcopy(b["arm1"])
        a1["batched_sm120_ptx"]["nvml_runs"]["holo_wht_u64_batched"]["tiles_per_launch"] = 65
        self._assert_ve("U64_BATCH_COUNTER_INVALID", lambda: self._call_kg2(arm1=a1))

        a1 = copy.deepcopy(b["arm1"])
        a1["batched_sm120_ptx"]["nvml_runs"]["holo_wht_u64_batched"]["total_gb"] += 5.0
        self._assert_ve("U64_TOTAL_GB_RECALC_MISMATCH", lambda: self._call_kg2(arm1=a1))

        a1 = copy.deepcopy(b["arm1"])
        a1["batched_sm120_ptx"]["nvml_runs"]["holo_wht_u64_batched"]["total_tokens"] += 1
        self._assert_ve("U64_TOTAL_TOK_RECALC_MISMATCH", lambda: self._call_kg2(arm1=a1))

        a1 = copy.deepcopy(b["arm1"])
        a1["batched_sm120_ptx"]["nvml_runs"]["holo_wht_u64_batched"]["gb_per_s"] = 100.0
        self._assert_ve("NVML_GBS_RECALC_MISMATCH", lambda: self._call_kg2(arm1=a1))

        # Consistent slow run -> passes ratio recalc and hits U64_GBS_LOW (also test bent6!)
        for kslow in ("holo_wht_u64_batched", "holo_wht_u64_bent6_batched"):
            a1_s = copy.deepcopy(b["arm1"])
            nv_s = a1_s["batched_sm120_ptx"]["nvml_runs"][kslow]
            nv_s["wall_s"] = nv_s["total_gb"] / 100.0
            nv_s["gb_per_s"] = 100.0
            nv_s["nvml_avg_power_w"] = nv_s["energy_j_run"] / nv_s["wall_s"]
            self._assert_ve("U64_GBS_LOW", lambda a=a1_s: self._call_kg2(arm1=a))

        # Thue-Morse bounds & GB/s recalc guards
        a1_tm0 = copy.deepcopy(b["arm1"])
        a1_tm0["batched_sm120_ptx"]["gb_per_launch"] = 0.0
        self._assert_ve("THUE_MORSE_BOUNDS", lambda: self._call_kg2(arm1=a1_tm0))

        a1_tmb = copy.deepcopy(b["arm1"])
        a1_tmb["batched_sm120_ptx"]["u64_gb_per_s"] += 10.0
        self._assert_ve("THUE_MORSE_GBS_RECALC_MISMATCH", lambda: self._call_kg2(arm1=a1_tmb))

        a1_tmb4 = copy.deepcopy(b["arm1"])
        a1_tmb4["batched_sm120_ptx"]["bent4_gb_per_s"] += 10.0
        self._assert_ve("THUE_MORSE_GBS_RECALC_MISMATCH", lambda: self._call_kg2(arm1=a1_tmb4))

        # ptxas vs ncu register count guards (0 fails, >16 fails, non-8-multiple fails, ==16 passes)
        a1_r0 = copy.deepcopy(b["arm1"])
        a1_r0["batched_sm120_ptx"]["asm"]["entries"]["holo_wht_u64_batched"]["registers"] = 0
        self._assert_ve("NCU_PTXAS_REGS_MISMATCH", lambda: self._call_kg2(arm1=a1_r0))

        a1_rhi = copy.deepcopy(b["arm1"])
        a1_rhi["batched_sm120_ptx"]["asm"]["entries"]["holo_wht_u64_batched"]["registers"] = 20
        self._assert_ve("NCU_PTXAS_REGS_MISMATCH", lambda: self._call_kg2(arm1=a1_rhi))

        ncu_bad_align = dict(b["ncu_csvs"])
        ncu_bad_align["holo_wht_u64_batched.csv"] = ncu0.replace('"Registers Per Thread","register/thread","16"', '"Registers Per Thread","register/thread","18"')
        self._assert_ve("NCU_PTXAS_REGS_MISMATCH", lambda: self._call_kg2(ncu_csvs=ncu_bad_align))

        a1_req = copy.deepcopy(b["arm1"])
        a1_req["batched_sm120_ptx"]["asm"]["entries"]["holo_wht_u64_batched"]["registers"] = 16
        self.assertTrue(self._call_kg2(arm1=a1_req)["pass"])

        # ncu Duration vs Thue-Morse divergence guard (u64 and bent4)
        ncu_div = dict(b["ncu_csvs"])
        ncu_div["holo_wht_u64_batched.csv"] = ncu0.replace('"Duration","ns","569696"', '"Duration","ns","700000"')
        self._assert_ve("NCU_DURATION_DIVERGENCE", lambda: self._call_kg2(ncu_csvs=ncu_div))

        ncu_div4 = dict(b["ncu_csvs"])
        ncu_div4["holo_wht_u64_bent4_batched.csv"] = b["ncu_csvs"]["holo_wht_u64_bent4_batched.csv"].replace('"Duration","ns","569664"', '"Duration","ns","700000"')
        self._assert_ve("NCU_DURATION_DIVERGENCE", lambda: self._call_kg2(ncu_csvs=ncu_div4))

        # .err file unexpected error guard
        errs_bad = dict(b["ncu_errs"])
        errs_bad["holo_wht_u64_batched.err"] += "\nCUDA_ERROR_INVALID_VALUE\n"
        self._assert_ve("NCU_ERR_UNEXPECTED", lambda: self._call_kg2(ncu_errs=errs_bad))

    # --- KG3 Guards (re-derived PAR/latency/binomial + algebraic dominance) ---

    def test_kg3_xt07_guards(self) -> None:
        b = self.bundle
        res = vmod.verify_kg3_xt07_bent4_had163(self.prereg, b["arm1"], b["arm2"])
        self.assertTrue(res["pass"])
        self.assertEqual(res["bent4_dg_dominance_scope"], "exact_deterministic_algebraic_dominance_not_statistical_hypothesis_test")

        a1 = copy.deepcopy(b["arm1"])
        a1["xt07_signal_benchmark"]["combinatorics"]["bent4_abs_walsh_set"] = [8]
        self._assert_ve("BENT4_WALSH_MISMATCH", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        a1 = copy.deepcopy(b["arm1"])
        a1["xt07_signal_benchmark"]["combinatorics"]["bent4_min_hamming_dist"] = 4
        self._assert_ve("BENT4_DIST_MISMATCH", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        a1 = copy.deepcopy(b["arm1"])
        a1["xt07_signal_benchmark"]["rm14_exact_par_kurtosis"]["u64_bent4"]["worst_par"] = 0.0
        self._assert_ve("BENT4_PAR_BOUNDS", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        a1 = copy.deepcopy(b["arm1"])
        a1["xt07_signal_benchmark"]["par_reduction_sylvester_over_bent4"] = 1.1
        self._assert_ve("BENT4_PAR_RECALC_MISMATCH", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        a1 = copy.deepcopy(b["arm1"])
        a1["xt07_signal_benchmark"]["par_reduction_sylvester_over_bent6"] = 32.0
        self._assert_ve("BENT4_PAR_RECALC_MISMATCH", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        # Consistent low PAR -> passes recalc and hits BENT4_PAR_LOW
        a1 = copy.deepcopy(b["arm1"])
        a1["xt07_signal_benchmark"]["rm14_exact_par_kurtosis"]["u64_bent4"]["worst_par"] = 64.0
        a1["xt07_signal_benchmark"]["par_reduction_sylvester_over_bent4"] = 1.0
        self._assert_ve("BENT4_PAR_LOW", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        a1 = copy.deepcopy(b["arm1"])
        a1["batched_sm120_ptx"]["u64_median_ms"] = 0.0
        self._assert_ve("BENT4_LATENCY_BOUNDS", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        a1 = copy.deepcopy(b["arm1"])
        a1["batched_sm120_ptx"]["bent4_vs_u64_latency_ratio"] = 1.10
        self._assert_ve("BENT4_LATENCY_RECALC_MISMATCH", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        a1 = copy.deepcopy(b["arm1"])
        a1["batched_sm120_ptx"]["bent4_median_ms"] = a1["batched_sm120_ptx"]["u64_median_ms"] * 1.10
        a1["batched_sm120_ptx"]["bent4_vs_u64_latency_ratio"] = 1.10
        self._assert_ve("BENT4_LATENCY_REGRESSION", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        a1 = copy.deepcopy(b["arm1"])
        a1["xt07_signal_benchmark"]["random_nonbent_dg_null"]["n_seeds"] = 0
        self._assert_ve("BENT4_NULL_COUNT_BOUNDS", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        a1 = copy.deepcopy(b["arm1"])
        a1["xt07_signal_benchmark"]["random_nonbent_dg_null"]["bent4_beats_null_count"] = 33
        self._assert_ve("BENT4_NULL_COUNT_BOUNDS", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        a1 = copy.deepcopy(b["arm1"])
        a1["xt07_signal_benchmark"]["random_nonbent_dg_null"]["exact_sign_test_p"] = 0.05
        self._assert_ve("BENT4_SIGN_P_RECALC_MISMATCH", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        # Consistent n_seeds=4, k_win=4 -> exact_p=0.0625 > 0.01 -> BENT4_NULL_P_HIGH
        a1 = copy.deepcopy(b["arm1"])
        a1["xt07_signal_benchmark"]["random_nonbent_dg_null"]["n_seeds"] = 4
        a1["xt07_signal_benchmark"]["random_nonbent_dg_null"]["bent4_beats_null_count"] = 4
        a1["xt07_signal_benchmark"]["random_nonbent_dg_null"]["exact_sign_test_p"] = 0.0625
        self._assert_ve("BENT4_NULL_P_HIGH", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        # Algebraic dominance failure: worst_par_min == bent4 worst_par (4.0) or k_win < n_seeds
        a1 = copy.deepcopy(b["arm1"])
        a1["xt07_signal_benchmark"]["random_nonbent_dg_null"]["worst_par_min"] = 4.0
        self._assert_ve("BENT4_ALGEBRAIC_DOMINANCE_FAIL", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        a1 = copy.deepcopy(b["arm1"])
        a1["xt07_signal_benchmark"]["random_nonbent_dg_null"]["bent4_beats_null_count"] = 31
        a1["xt07_signal_benchmark"]["random_nonbent_dg_null"]["exact_sign_test_p"] = 33.0 / float(1 << 32)
        self._assert_ve("BENT4_ALGEBRAIC_DOMINANCE_FAIL", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        a1 = copy.deepcopy(b["arm1"])
        a1["batched_sm120_ptx"]["asm"]["entries"]["holo_wht_u64_bent4_batched"]["spill_stores_bytes"] = 4
        self._assert_ve("BENT4_SPILL_NONZERO", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1, b["arm2"]))

        a2 = copy.deepcopy(b["arm2"])
        a2["gemma4_31b"]["part_2b_stratified_packed_sqnr"]["int4_had163_actgram_ef_beats_u64_count"] = 0
        self._assert_ve("EF_COUNT_MISMATCH", lambda: vmod.verify_kg3_xt07_bent4_had163(self.prereg, b["arm1"], a2))

    # --- KG4 Guards (incl. FP64 thresholds, n_tokens, delta_nll, log(ppl), & r5_shuffled_cal) ---

    def test_kg4_arm2_guards(self) -> None:
        b = self.bundle
        res = vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, b["arm2"])
        self.assertTrue(res["pass"])
        self.assertEqual(res["models"]["gemma4_31b"]["r5_shuffled_cal_dnll"], 0.017412)

        a2 = copy.deepcopy(b["arm2"])
        a2["qwen35_27b"]["hf_id"] = "Qwen/Qwen" + "2.5-7B"
        self._assert_ve("OLD_QWEN25_FORBIDDEN", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["qwen35_27b"]["wikitext2_cal_sha256"] = a2["qwen35_27b"]["wikitext2_test_sha256"]
        self._assert_ve("WT2_CAL_TEST_OVERLAP", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["gemma4_31b"]["part_2a_fp64_free_gauge"]["invariance_pass"] = False
        self._assert_ve("FP64_GAUGE_INV_FAIL", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["gemma4_31b"]["part_2a_fp64_free_gauge"]["vo_orth_err_fp64"] = 1e-6
        self._assert_ve("FP64_GAUGE_INV_FAIL", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["gemma4_31b"]["part_2a_fp64_free_gauge"]["obstruction_pass"] = False
        self._assert_ve("FP64_GAUGE_OBS_FAIL", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["gemma4_31b"]["part_2a_fp64_free_gauge"]["vo_diag_err_fp64"] = 1e-6
        self._assert_ve("FP64_GAUGE_OBS_FAIL", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["gemma4_31b"]["part_2b_stratified_packed_sqnr"]["pack_bit_mismatches_total"] = 1
        self._assert_ve("PACK_ROUNDTRIP_MISMATCH", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["gemma4_31b"]["part_2b_stratified_packed_sqnr"]["sinkhorn_calls_total"] = 0
        self._assert_ve("DEAD_SINKHORN", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        first_proj = next(iter(a2["gemma4_31b"]["part_2b_stratified_packed_sqnr"]["projections"]))
        a2["gemma4_31b"]["part_2b_stratified_packed_sqnr"]["projections"][first_proj]["shape"][1] = 0
        self._assert_ve("QUANT_SHAPE_INVALID", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["gemma4_31b"]["part_2b_stratified_packed_sqnr"]["projections"] = {}
        self._assert_ve("QUANT_SHAPE_INVALID", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["bf16_reference"]["mean_nll"] = 80.0
        self._assert_ve("PPL_CLAMP_HIT", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["int4_g64__packed_id"]["quant_meta"]["effective_model_bpw"] = 4.24
        self._assert_ve("QUANT_BPW_BOUNDS", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["int4_g64__packed_id"]["quant_meta"]["effective_model_bpw"] = 4.31
        self._assert_ve("QUANT_BPW_BOUNDS", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["nvfp4_g16__packed_id"]["quant_meta"]["effective_model_bpw"] = 4.49
        self._assert_ve("QUANT_BPW_BOUNDS", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["nvfp4_g16__packed_id"]["quant_meta"]["effective_model_bpw"] = 4.56
        self._assert_ve("QUANT_BPW_BOUNDS", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        for av in a2["qwen35_27b"]["part_2c_full_model_wikitext2"].values():
            av["n_tokens"] = 0
        self._assert_ve("WT2_TOKEN_COUNT_MISMATCH", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["int4_g64__packed_id"]["n_tokens"] = 100
        self._assert_ve("WT2_TOKEN_COUNT_MISMATCH", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["bf16_reference"]["ppl"] = 0.0
        self._assert_ve("PPL_EXP_MISMATCH", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["bf16_reference"]["ppl"] = 999.0
        self._assert_ve("PPL_EXP_MISMATCH", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["int4_g64__packed_id"]["delta_nll_vs_bf16"] = 9.0
        self._assert_ve("DNLL_RECALC_MISMATCH", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["int4_g64__packed_id"]["quant_meta"]["pack_roundtrip_calls"] = 0
        self._assert_ve("PACK_CALLS_ZERO", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["int4_g64__packed_id"]["quant_meta"]["pack_max_dequant_diff"] = 0.01
        self._assert_ve("PACK_DEQUANT_DIFF", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        a2 = copy.deepcopy(b["arm2"])
        arm_wi = a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["nvfp4_g16__r5_wrong_inv"]
        bf_q = a2["qwen35_27b"]["part_2c_full_model_wikitext2"]["bf16_reference"]["mean_nll"]
        arm_wi["delta_nll_vs_bf16"] = 0.1
        arm_wi["mean_nll"] = bf_q + 0.1
        arm_wi["ppl"] = math.exp(arm_wi["mean_nll"])
        self._assert_ve("R5_WRONG_INV_NO_COLLAPSE", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

        # r5_shuffled_cal == nvfp4_dstar_u64 must fail (kills > vs >= mutation!)
        a2 = copy.deepcopy(b["arm2"])
        p2c = a2["gemma4_31b"]["part_2c_full_model_wikitext2"]
        eq_dn = p2c["nvfp4_g16__packed_dstar_u64"]["delta_nll_vs_bf16"]
        p2c["nvfp4_g16__r5_shuffled_cal"]["delta_nll_vs_bf16"] = eq_dn
        p2c["nvfp4_g16__r5_shuffled_cal"]["mean_nll"] = p2c["bf16_reference"]["mean_nll"] + eq_dn
        p2c["nvfp4_g16__r5_shuffled_cal"]["ppl"] = math.exp(p2c["nvfp4_g16__r5_shuffled_cal"]["mean_nll"])
        self._assert_ve("R5_SHUFFLED_CAL_BEATS_CALIBRATED", lambda: vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2))

    # --- KG5 Guards (Dual Sub-Regime Within-Model + Cross-Model Falsification) ---

    def test_kg5_xt08_guards(self) -> None:
        b = self.bundle
        res = vmod.verify_kg5_xt08_constellation(self.prereg, b["arm2"], b["cross"])
        self.assertTrue(res["within_model_distinct_comparisons_pass"])
        self.assertFalse(res["within_model_prereg_distinct_mismatched_pass"])
        self.assertFalse(res["within_model_nvfp4_pass"])
        self.assertEqual(res["mismatched_null_aliased_pairs"], 10)
        self.assertEqual(res["mismatched_null_aliased_ratio"], "10/12")
        self.assertEqual(res["nvfp4_regimes_beating_distinct_mismatched_sig"], 1)
        self.assertFalse(res["cross_model_transfer_pass"])
        self.assertFalse(res["pass"])
        self.assertEqual(res["cross_model_status"], "FALSIFIED_CROSS_MODEL")
        self.assertEqual(res["cross_model_summary"]["fg_ot_regressed_vs_raw_count"], 4)
        self.assertEqual(res["cross_model_summary"]["fg_ot_tied_vs_raw_count"], 2)
        self.assertEqual(res["cross_model_summary"]["diag_forced_on_gemma4_o_dh_count"], 4)

        cr_short = copy.deepcopy(b["cross"])
        cr_short["cross_model_pairs"].pop("nemotron_3p5_lightning_30b__to__gemma4_31b__bf16")
        self._assert_ve("XT08_CROSS_PAIR_COUNT", lambda: vmod.verify_kg5_xt08_constellation(self.prereg, b["arm2"], cr_short))

        a2 = copy.deepcopy(b["arm2"])
        a2["nemotron_3p5_lightning_30b"]["part_2d_within_model_xt08_bf16"]["methods"]["freegauge_sinkhorn_jvp_ot"]["sinkhorn_ot"]["non_identity_verified"] = False
        self._assert_ve("SINKHORN_OT_IDENTITY", lambda: vmod.verify_kg5_xt08_constellation(self.prereg, a2, b["cross"]))

        a2 = copy.deepcopy(b["arm2"])
        a2["nemotron_3p5_lightning_30b"]["part_2d_within_model_xt08_bf16"]["methods"]["freegauge_sinkhorn_jvp_ot"]["sinkhorn_ot"]["marginal_err"] = 0.1
        self._assert_ve("SINKHORN_OT_MARG", lambda: vmod.verify_kg5_xt08_constellation(self.prereg, a2, b["cross"]))

        a2 = copy.deepcopy(b["arm2"])
        a2["nemotron_3p5_lightning_30b"]["part_2d_within_model_xt08_bf16"]["methods"]["null_shuffled_pairs"]["r10"] = 0.5
        self._assert_ve("XT08_SHUFFLED_HIGH", lambda: vmod.verify_kg5_xt08_constellation(self.prereg, a2, b["cross"]))

        a2 = copy.deepcopy(b["arm2"])
        a2["nemotron_3p5_lightning_30b"]["part_2d_within_model_xt08_bf16"]["methods"]["null_random_orth"]["r10"] = 0.5
        self._assert_ve("XT08_RANDOM_ORTH_HIGH", lambda: vmod.verify_kg5_xt08_constellation(self.prereg, a2, b["cross"]))

        # P1-1 aliasing guards: raw_od mode inconsistency, unflagged distinct-mode collapse, & 0 distinct regimes
        a2 = copy.deepcopy(b["arm2"])
        a2["nemotron_3p5_lightning_30b"]["part_2d_within_model_xt08_nvfp4"]["methods"]["null_mismatched_gauge"]["r10"] = 0.5
        self._assert_ve("MISMATCHED_NULL_ALIAS_INCONSISTENT", lambda: vmod.verify_kg5_xt08_constellation(self.prereg, a2, b["cross"]))

        a2 = copy.deepcopy(b["arm2"])
        a2["nemotron_3p5_lightning_30b"]["part_2d_within_model_xt08_nvfp4"]["bootstrap_p_freegauge_ot_vs_mismatched"] = 0.5
        self._assert_ve("MISMATCHED_NULL_ALIAS_INCONSISTENT", lambda: vmod.verify_kg5_xt08_constellation(self.prereg, a2, b["cross"]))

        a2 = copy.deepcopy(b["arm2"])
        nv_g = a2["gemma4_31b"]["part_2d_within_model_xt08_nvfp4"]
        nv_g["methods"]["null_mismatched_gauge"]["r10"] = nv_g["methods"]["raw_procrustes_od"]["r10"]
        self._assert_ve("MISMATCHED_NULL_ALIASED", lambda: vmod.verify_kg5_xt08_constellation(self.prereg, a2, b["cross"]))

        # All 3 within-model NVFP4 regimes aliased to raw_od -> 0 distinct regimes -> MISMATCHED_NULL_ALIASED
        a2 = copy.deepcopy(b["arm2"])
        nv_g = a2["gemma4_31b"]["part_2d_within_model_xt08_nvfp4"]
        nv_g["mismatched_gauge_mode"] = "raw_od"
        nv_g["methods"]["null_mismatched_gauge"] = copy.deepcopy(nv_g["methods"]["raw_procrustes_od"])
        nv_g["bootstrap_p_freegauge_ot_vs_mismatched"] = nv_g["bootstrap_p_freegauge_ot_vs_raw_od"]
        self._assert_ve("MISMATCHED_NULL_ALIASED", lambda: vmod.verify_kg5_xt08_constellation(self.prereg, a2, b["cross"]))

        a2 = copy.deepcopy(b["arm2"])
        for mk in vmod.EXPECTED_MODELS:
            nv = a2[mk]["part_2d_within_model_xt08_nvfp4"]
            nv["methods"]["raw_procrustes_od"]["r10"] = 1.0
            if nv["mismatched_gauge_mode"] == "raw_od":
                nv["methods"]["null_mismatched_gauge"]["r10"] = 1.0
        self._assert_ve("XT08_RAW_OD_GATE", lambda: vmod.verify_kg5_xt08_constellation(self.prereg, a2, b["cross"]))

        # R@10 & p-value bounds + cross-model tamper detection
        pk0 = "nemotron_3p5_lightning_30b__to__gemma4_31b__bf16"
        for bad_r in (-0.01, 1.01):
            cr = copy.deepcopy(b["cross"])
            cr["cross_model_pairs"][pk0]["methods"]["freegauge_sinkhorn_jvp_ot"]["r10"] = bad_r
            self._assert_ve("XT08_R10_BOUNDS", lambda c=cr: vmod.verify_kg5_xt08_constellation(self.prereg, b["arm2"], c))

        for bad_p in (-0.01, 1.01):
            cr = copy.deepcopy(b["cross"])
            cr["cross_model_pairs"][pk0]["bootstrap_p_freegauge_ot_vs_raw_od"] = bad_p
            self._assert_ve("XT08_P_BOUNDS", lambda c=cr: vmod.verify_kg5_xt08_constellation(self.prereg, b["arm2"], c))
            cr2 = copy.deepcopy(b["cross"])
            cr2["cross_model_pairs"][pk0]["bootstrap_p_freegauge_ot_vs_mismatched"] = bad_p
            self._assert_ve("XT08_P_BOUNDS", lambda c=cr2: vmod.verify_kg5_xt08_constellation(self.prereg, b["arm2"], c))

        # Tied pair claiming p == max_p (0.05) must hit XT08_CROSS_METRIC_TAMPER (kills <= vs < on both fg<=raw and p<=max_p)
        pk_tie = "nemotron_3p5_lightning_30b__to__qwen35_27b__bf16"
        cr_t1 = copy.deepcopy(b["cross"])
        cr_t1["cross_model_pairs"][pk_tie]["bootstrap_p_freegauge_ot_vs_raw_od"] = 0.05
        cr_t1["cross_model_pairs"][pk_tie]["bootstrap_p_freegauge_ot_vs_mismatched"] = 0.05
        self._assert_ve("XT08_CROSS_METRIC_TAMPER", lambda: vmod.verify_kg5_xt08_constellation(self.prereg, b["arm2"], cr_t1))

        cr_t2 = copy.deepcopy(b["cross"])
        cr_t2["cross_model_pairs"][pk_tie]["mismatched_gauge_mode"] = "mismatched_diag_distort"
        cr_t2["cross_model_pairs"][pk_tie]["methods"]["null_mismatched_gauge"]["r10"] = 0.99
        cr_t2["cross_model_pairs"][pk_tie]["methods"]["freegauge_sinkhorn_jvp_ot"]["r10"] = 0.99
        cr_t2["cross_model_pairs"][pk_tie]["bootstrap_p_freegauge_ot_vs_mismatched"] = 0.05
        self._assert_ve("XT08_CROSS_METRIC_TAMPER", lambda: vmod.verify_kg5_xt08_constellation(self.prereg, b["arm2"], cr_t2))

        # Synthetic all-winning distinct within-model + cross-model pairs -> PASS & PASS_CROSS_MODEL
        a2_win = copy.deepcopy(b["arm2"])
        q_nv = a2_win["qwen35_27b"]["part_2d_within_model_xt08_nvfp4"]
        q_nv["mismatched_gauge_mode"] = "mismatched_diag_distort"
        q_nv["methods"]["null_mismatched_gauge"]["r10"] = 0.70
        q_nv["bootstrap_p_freegauge_ot_vs_mismatched"] = 0.0
        cr_win = copy.deepcopy(b["cross"])
        for pv in cr_win["cross_model_pairs"].values():
            pv["methods"]["raw_procrustes_od"]["r10"] = 0.5
            pv["methods"]["null_mismatched_gauge"] = copy.deepcopy(pv["methods"]["raw_procrustes_od"])
            pv["methods"]["freegauge_sinkhorn_jvp_ot"]["r10"] = 0.9
            pv["methods"]["null_shuffled_pairs"]["r10"] = 0.0
            pv["methods"]["null_random_orth"]["r10"] = 0.0
            pv["bootstrap_p_freegauge_ot_vs_raw_od"] = 0.0
            pv["bootstrap_p_freegauge_ot_vs_mismatched"] = 0.0
        res_win = vmod.verify_kg5_xt08_constellation(self.prereg, a2_win, cr_win)
        self.assertTrue(res_win["within_model_prereg_distinct_mismatched_pass"])
        self.assertTrue(res_win["cross_model_transfer_pass"])
        self.assertTrue(res_win["pass"])
        self.assertEqual(res_win["within_model_status"], "PASS")
        self.assertEqual(res_win["cross_model_status"], "PASS_CROSS_MODEL")

    # --- KG6 Guards (incl. Arm 3 Euler/RedrawFilter & diag_exp_neg_dH) ---

    def test_kg6_xt09_guards(self) -> None:
        b = self.bundle
        res = vmod.verify_kg6_xt09_so3_strang(self.prereg, b["arm3"])
        self.assertTrue(res["pass"])
        self.assertFalse(res["euler_mh_applied_per_source_audit"])
        self.assertEqual(res["n_triples_total"], 10000)
        self.assertEqual(res["n_collinear_near_collinear"], 1000)
        self.assertEqual(res["euler_diag_mean_exp_neg_dH"], 0.078826)
        self.assertEqual(res["euler_redraw_drops"], 134805)

        a3 = copy.deepcopy(b["arm3"])
        a3["collinearity_and_smw"]["n_triples_total"] = 0
        self._assert_ve("ARM3_TRIPLE_COUNT_BOUNDS", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["collinearity_and_smw"]["n_collinear_near_collinear"] = 0
        self._assert_ve("ARM3_TRIPLE_COUNT_BOUNDS", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["collinearity_and_smw"]["n_collinear_near_collinear"] = 10001
        self._assert_ve("ARM3_TRIPLE_COUNT_BOUNDS", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["collinearity_and_smw"]["cayley_nan_count"] = 1
        self._assert_ve("CAYLEY_NAN_NONZERO", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["collinearity_and_smw"]["gram_schmidt_nan_count"] = 0
        self._assert_ve("GS_NO_SINGULARITY", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["collinearity_and_smw"]["cayley_max_ortho_err"] = 1e-2
        self._assert_ve("CAYLEY_ORTHO_DRIFT", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["onesided_euler_redraw"]["final_max_ortho_err"] = 0.0
        self._assert_ve("EULER_NO_DRIFT", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        # Redraw drops bounds: -1, total+1, total==0 fail; 0 and total pass
        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["onesided_euler_redraw"]["redraw_filter_drops"] = -1
        self._assert_ve("ARM3_REDRAW_DROPS_BOUNDS", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["onesided_euler_redraw"]["redraw_filter_drops"] = 200000
        self._assert_ve("ARM3_REDRAW_DROPS_BOUNDS", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["langevin_n_traj"] = 0
        a3["integrator_and_ot_w2"]["onesided_euler_redraw"]["redraw_filter_drops"] = 0
        self._assert_ve("ARM3_REDRAW_DROPS_BOUNDS", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["onesided_euler_redraw"]["redraw_filter_drops"] = 0
        self.assertTrue(vmod.verify_kg6_xt09_so3_strang(self.prereg, a3)["pass"])
        a3["integrator_and_ot_w2"]["onesided_euler_redraw"]["redraw_filter_drops"] = 153600
        self.assertTrue(vmod.verify_kg6_xt09_so3_strang(self.prereg, a3)["pass"])

        # BCH OLS sweep invalid (0 points, 1 point, non-positive, zero variance) / recalc mismatch / low strang slope / invalid trotter slope
        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["bch_deterministic_sweep"] = []
        self._assert_ve("ARM3_BCH_SWEEP_INVALID", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["bch_deterministic_sweep"] = a3["integrator_and_ot_w2"]["bch_deterministic_sweep"][:1]
        self._assert_ve("ARM3_BCH_SWEEP_INVALID", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["bch_deterministic_sweep"][0]["tau"] = 0.0
        self._assert_ve("ARM3_BCH_SWEEP_INVALID", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        for r in a3["integrator_and_ot_w2"]["bch_deterministic_sweep"]:
            r["tau"] = 0.02
        self._assert_ve("ARM3_BCH_SWEEP_INVALID", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["strang_bch_order_slope"] = 1.0
        self._assert_ve("ARM3_BCH_SLOPE_RECALC_MISMATCH", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["trotter_bch_order_slope"] = 1.4
        self._assert_ve("ARM3_BCH_SLOPE_RECALC_MISMATCH", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        # Consistent sweep giving Strang slope 1.0 (< 1.8) -> STRANG_SLOPE_LOW
        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["bch_deterministic_sweep"] = [
            {"tau": 1.0, "strang_cayley_mean_abs_dH": 1.0, "trotter_mean_abs_dH": 1.0},
            {"tau": 2.0, "strang_cayley_mean_abs_dH": 2.0, "trotter_mean_abs_dH": 2.0},
        ]
        a3["integrator_and_ot_w2"]["strang_bch_order_slope"] = 1.0
        a3["integrator_and_ot_w2"]["trotter_bch_order_slope"] = 1.0
        self._assert_ve("STRANG_SLOPE_LOW", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        # Consistent sweep giving Trotter slope 0.4 (< 0.5) or 1.6 (> 1.5) -> TROTTER_SLOPE_INVALID
        for bad_tr_y, bad_tr_s in ((2.0 ** 0.4, 0.4), (2.0 ** 1.6, 1.6)):
            a3 = copy.deepcopy(b["arm3"])
            a3["integrator_and_ot_w2"]["bch_deterministic_sweep"] = [
                {"tau": 1.0, "strang_cayley_mean_abs_dH": 1.0, "trotter_mean_abs_dH": 1.0},
                {"tau": 2.0, "strang_cayley_mean_abs_dH": 4.0, "trotter_mean_abs_dH": bad_tr_y},
            ]
            a3["integrator_and_ot_w2"]["strang_bch_order_slope"] = 2.0
            a3["integrator_and_ot_w2"]["trotter_bch_order_slope"] = bad_tr_s
            self._assert_ve("TROTTER_SLOPE_INVALID", lambda a=a3: vmod.verify_kg6_xt09_so3_strang(self.prereg, a))

        # Consistent sweep where strang == trotter (1.5 <= 1.5 with prereg min=1.0) -> TROTTER_SLOPE_INVALID (kills > vs >=)
        pr_lo_s = copy.deepcopy(self.prereg)
        pr_lo_s["kill_gates"]["KG6_xt09_so3_cayley_strang_bch_ot"]["min_strang_bch_order_slope"] = 1.0
        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["bch_deterministic_sweep"] = [
            {"tau": 1.0, "strang_cayley_mean_abs_dH": 1.0, "trotter_mean_abs_dH": 1.0},
            {"tau": 2.0, "strang_cayley_mean_abs_dH": 2.0, "trotter_mean_abs_dH": 2.0},
        ]
        a3["integrator_and_ot_w2"]["strang_bch_order_slope"] = 1.0
        a3["integrator_and_ot_w2"]["trotter_bch_order_slope"] = 1.0
        self._assert_ve("TROTTER_SLOPE_INVALID", lambda: vmod.verify_kg6_xt09_so3_strang(pr_lo_s, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["mean_mh_accept_prob"] = 0.2
        self._assert_ve("STRANG_MH_LOW", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        # Arm 3 Sinkhorn OT identity, marginal_err, div_sq==w2^2, & W2% recalc/threshold guards
        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["sinkhorn_jvp_energy_w2"]["non_identity_verified"] = False
        self._assert_ve("SINKHORN_OT_IDENTITY", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["sinkhorn_jvp_torus_w2"]["frob_dev_from_id"] = 0.0
        self._assert_ve("SINKHORN_OT_IDENTITY", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["onesided_euler_redraw"]["sinkhorn_jvp_torus_w2"]["marginal_err"] = 0.01
        self._assert_ve("ARM3_SINKHORN_OT_MARG", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["sinkhorn_jvp_energy_w2"]["sinkhorn_div_sq"] += 0.5
        self._assert_ve("ARM3_W2_SQ_MISMATCH", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["sinkhorn_jvp_energy_w2"]["sinkhorn_w2"] = 0.0
        a3["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["sinkhorn_jvp_energy_w2"]["sinkhorn_div_sq"] = 0.0
        self._assert_ve("ARM3_W2_SQ_MISMATCH", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["energy_w2_reduction_pct"] = 5.0
        self._assert_ve("ARM3_W2_RED_RECALC_MISMATCH", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["torus_w2_reduction_pct"] = 5.0
        self._assert_ve("ARM3_W2_RED_RECALC_MISMATCH", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        # Consistent small W2 reduction (10%) -> passes recalc and hits OT_W2_RED_LOW
        a3 = copy.deepcopy(b["arm3"])
        a3["integrator_and_ot_w2"]["onesided_euler_redraw"]["sinkhorn_jvp_energy_w2"]["sinkhorn_w2"] = 10.0
        a3["integrator_and_ot_w2"]["onesided_euler_redraw"]["sinkhorn_jvp_energy_w2"]["sinkhorn_div_sq"] = 100.0
        a3["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["sinkhorn_jvp_energy_w2"]["sinkhorn_w2"] = 9.0
        a3["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["sinkhorn_jvp_energy_w2"]["sinkhorn_div_sq"] = 81.0
        a3["integrator_and_ot_w2"]["energy_w2_reduction_pct"] = 10.0
        self._assert_ve("OT_W2_RED_LOW", lambda: vmod.verify_kg6_xt09_so3_strang(self.prereg, a3))

        # Euler diagnostic exp(-beta*dH) bounds [0, 1]
        for bad_d in (-0.01, 1.01):
            a3 = copy.deepcopy(b["arm3"])
            a3["integrator_and_ot_w2"]["onesided_euler_redraw"]["mean_mh_accept_prob"] = bad_d
            self._assert_ve("ARM3_EULER_DIAG_BOUNDS", lambda a=a3: vmod.verify_kg6_xt09_so3_strang(self.prereg, a))

    # --- KG7 NVML (64-bit unknown bits + 0x10/HW/thermal), Hygiene (.sass/.err), SHA256SUMS ---

    def test_kg7_nvml_hygiene_and_sha_guards(self) -> None:
        b = self.bundle
        kg7 = self.prereg["kill_gates"]["KG7_nvml_telemetry_and_hygiene"]
        nv0 = copy.deepcopy(b["arm1"]["batched_sm120_ptx"]["nvml_runs"]["holo_wht_u64_batched"])

        nv = copy.deepcopy(nv0)
        nv["poll_fail"] = 1
        self._assert_ve("NVML_POLL_FAIL", lambda: vmod.verify_nvml_stream(nv, "t", kg7))

        nv = copy.deepcopy(nv0)
        nv["thr_fail"] = 1
        self._assert_ve("NVML_THR_FAIL", lambda: vmod.verify_nvml_stream(nv, "t", kg7))

        for bad_unk in (0x200, 1 << 40, 1 << 64, -1):
            nv = copy.deepcopy(nv0)
            nv["throttle_mask_or"] = bad_unk
            self._assert_ve("NVML_UNKNOWN_THROTTLE_BIT", lambda rec=nv: vmod.verify_nvml_stream(rec, "t", kg7))

        for bad_thr in (0x08, 0x10, 0x20, 0x40, 0x80):
            nv = copy.deepcopy(nv0)
            nv["throttle_mask_or"] = bad_thr
            self._assert_ve("NVML_HW_THERMAL_THROTTLE", lambda rec=nv: vmod.verify_nvml_stream(rec, "t", kg7))

        nv = copy.deepcopy(nv0)
        nv["peak_temp_c"] = 130.0
        self._assert_ve("NVML_BOUNDS", lambda: vmod.verify_nvml_stream(nv, "t", kg7))

        # NVML operand bounds & ratio re-derivation guards (power, tok/J, GB/s, zero-GB nonzero-GB/s, max_power_w)
        for bad_k, bad_v in (("wall_s", 0.0), ("energy_j_run", 0.0), ("total_tokens", 0), ("total_gb", -1.0)):
            nv = copy.deepcopy(nv0)
            nv[bad_k] = bad_v
            self._assert_ve("NVML_OPERAND_BOUNDS", lambda rec=nv: vmod.verify_nvml_stream(rec, "t", kg7))

        nv = copy.deepcopy(nv0)
        nv["nvml_avg_power_w"] += 5.0
        self._assert_ve("NVML_POWER_RECALC_MISMATCH", lambda: vmod.verify_nvml_stream(nv, "t", kg7))

        nv = copy.deepcopy(nv0)
        nv["energy_tok_per_j"] += 50.0
        self._assert_ve("NVML_TOK_PER_J_RECALC_MISMATCH", lambda: vmod.verify_nvml_stream(nv, "t", kg7))

        nv = copy.deepcopy(nv0)
        nv["gb_per_s"] += 10.0
        self._assert_ve("NVML_GBS_RECALC_MISMATCH", lambda: vmod.verify_nvml_stream(nv, "t", kg7))

        nv_z = copy.deepcopy(b["arm3"]["integrator_and_ot_w2"]["nvml_gpu_benchmark"])
        nv_z["gb_per_s"] = 1.0
        self._assert_ve("NVML_GBS_RECALC_MISMATCH", lambda: vmod.verify_nvml_stream(nv_z, "t", kg7))

        nv_hi = copy.deepcopy(nv0)
        nv_hi["energy_j_run"] = 601.0
        nv_hi["wall_s"] = 1.0
        nv_hi["nvml_avg_power_w"] = 601.0
        nv_hi["total_tokens"] = 601
        nv_hi["energy_tok_per_j"] = 1.0
        nv_hi["total_gb"] = 0.0
        nv_hi["gb_per_s"] = 0.0
        self._assert_ve("NVML_BOUNDS", lambda: vmod.verify_nvml_stream(nv_hi, "t", kg7, max_power_w=600.0))

        nv = copy.deepcopy(nv0)
        nv["disclaimer"] = "none"
        self._assert_ve("NVML_DISCLAIMER", lambda: vmod.verify_nvml_stream(nv, "t", kg7))

        a1_short = copy.deepcopy(b["arm1"])
        a1_short["batched_sm120_ptx"]["nvml_runs"].pop("holo_wht_u64_bent6_batched")
        with tempfile.TemporaryDirectory() as td:
            self._assert_ve("NVML_STREAM_COUNT", lambda: vmod.verify_kg7_nvml_and_hygiene(self.prereg, a1_short, b["arm2"], b["arm3"], Path(td), check_sha256sums=False))

        a2_no_nv = copy.deepcopy(b["arm2"])
        a2_no_nv["qwen35_27b"]["part_2c_full_model_wikitext2"]["bf16_reference"].pop("nvml")
        with tempfile.TemporaryDirectory() as td:
            self._assert_ve("NVML_STREAM_COUNT", lambda: vmod.verify_kg7_nvml_and_hygiene(self.prereg, b["arm1"], a2_no_nv, b["arm3"], Path(td), check_sha256sums=False))

        def _mk_clean_dir(td_path: Path) -> None:
            (td_path / "clean.txt").write_text("hello\n", encoding="utf-8")

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _mk_clean_dir(p)
            (p / "__pycache__").mkdir()
            self._assert_ve("PYCACHE_FORBIDDEN", lambda: vmod.verify_kg7_nvml_and_hygiene(self.prereg, b["arm1"], b["arm2"], b["arm3"], p, check_sha256sums=False))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _mk_clean_dir(p)
            (p / "sub").mkdir()
            os.symlink(p / "sub", p / "dirlink")
            self._assert_ve("SYMLINK_FORBIDDEN", lambda: vmod.verify_kg7_nvml_and_hygiene(self.prereg, b["arm1"], b["arm2"], b["arm3"], p, check_sha256sums=False))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _mk_clean_dir(p)
            os.symlink(p / "clean.txt", p / "flnk")
            self._assert_ve("SYMLINK_FORBIDDEN", lambda: vmod.verify_kg7_nvml_and_hygiene(self.prereg, b["arm1"], b["arm2"], b["arm3"], p, check_sha256sums=False))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "bad.pyc").write_bytes(b"00")
            self._assert_ve("ARTIFACT_FORBIDDEN", lambda: vmod.verify_kg7_nvml_and_hygiene(self.prereg, b["arm1"], b["arm2"], b["arm3"], p, check_sha256sums=False))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "bin.dat").write_bytes(b"\x7fELF1234")
            self._assert_ve("ELF_FORBIDDEN", lambda: vmod.verify_kg7_nvml_and_hygiene(self.prereg, b["arm1"], b["arm2"], b["arm3"], p, check_sha256sums=False))

        for ext in (".txt", ".sass", ".err"):
            with tempfile.TemporaryDirectory() as td:
                p = Path(td)
                (p / f"crlf{ext}").write_bytes(b"hi\r\n")
                self._assert_ve("CR_BYTE_FORBIDDEN", lambda d=p: vmod.verify_kg7_nvml_and_hygiene(self.prereg, b["arm1"], b["arm2"], b["arm3"], d, check_sha256sums=False))

            with tempfile.TemporaryDirectory() as td:
                p = Path(td)
                (p / f"leak{ext}").write_text("path=" + "/ho" + "me/user\n", encoding="utf-8")
                self._assert_ve("HOST_PATH_LEAK", lambda d=p: vmod.verify_kg7_nvml_and_hygiene(self.prereg, b["arm1"], b["arm2"], b["arm3"], d, check_sha256sums=False))

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            _mk_clean_dir(p)
            (p / "SHA256SUMS").write_text("bad line\n", encoding="utf-8")
            self._assert_ve("SHA256SUMS_FORMAT", lambda: vmod.verify_kg7_nvml_and_hygiene(self.prereg, b["arm1"], b["arm2"], b["arm3"], p, check_sha256sums=True))
            h = hashlib.sha256(b"hello\n").hexdigest()
            (p / "SHA256SUMS").write_text(f"{h}  clean.txt\n{h}  clean.txt\n", encoding="utf-8")
            self._assert_ve("SHA256SUMS_DUP", lambda: vmod.verify_kg7_nvml_and_hygiene(self.prereg, b["arm1"], b["arm2"], b["arm3"], p, check_sha256sums=True))
            (p / "SHA256SUMS").write_text(f"{h}  other.txt\n", encoding="utf-8")
            self._assert_ve("SHA256SUMS_FILE_SET", lambda: vmod.verify_kg7_nvml_and_hygiene(self.prereg, b["arm1"], b["arm2"], b["arm3"], p, check_sha256sums=True))
            (p / "SHA256SUMS").write_text(f"{'0'*64}  clean.txt\n", encoding="utf-8")
            self._assert_ve("SHA256SUMS_MISMATCH", lambda: vmod.verify_kg7_nvml_and_hygiene(self.prereg, b["arm1"], b["arm2"], b["arm3"], p, check_sha256sums=True))

    # --- R5 Suite (29 Controls) + Isolated Temp-Dir Parity Guards ---

    def test_r5_controls_and_isolated_parity_guards(self) -> None:
        r5 = vmod.run_r5_negative_controls(STUDY_DIR)
        self.assertEqual(len(r5), 29)
        self.assertTrue(all(x["caught"] for x in r5))
        self._assert_ve("R5_WRONG_CODE", lambda: vmod.check_r5_failure("c", "EXPECTED_A", lambda: (_ for _ in ()).throw(vmod.VerifyError("GOT_B", "m"))))
        self._assert_ve("R5_CONTROL_SET_MISMATCH", lambda: vmod.run_r5_negative_controls(STUDY_DIR, required_ids=["ONLY_ONE"]))

        with tempfile.TemporaryDirectory() as td:
            tmp_study = Path(td) / "study"
            shutil.copytree(STUDY_DIR, tmp_study, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
            vmod.write_verdict_and_report(tmp_study)
            checked = vmod.check_full_study(tmp_study)
            self.assertEqual(checked["status"], "PARTIAL_SILICON_PASS_WITHIN_1OF2_DISTINCT_NULL_CROSS_FALSIFIED")
            self.assertFalse(checked["overall_pass"])
            self.assertTrue(checked["in_script_silicon_and_quant_gates_pass"])
            self.assertTrue(checked["in_script_within_model_distinct_comparisons_pass"])
            self.assertFalse(checked["in_script_within_model_constellation_prereg_pass"])
            self.assertFalse(checked["in_script_cross_model_constellation_pass"])
            self.assertFalse(checked["external_cli_gates_verified_in_script"])
            self.assertEqual(checked["raw_receipts_parsed_count"], 37)

            # Dynamic honest notes branch for empty ncu .err files (no hardcoded FutureWarning prose!)
            b_empty = copy.deepcopy(self.bundle)
            b_empty["ncu_errs"] = {k: "" for k in vmod.EXPECTED_NCU_ERR_FILES}
            v_empty = vmod.evaluate_all_gates(b_empty, tmp_study, check_sha256sums=False)
            self.assertTrue(any("3/3 empty" in n for n in v_empty["honest_architecture_notes"]))
            self.assertFalse(any("FutureWarning" in n for n in v_empty["honest_architecture_notes"]))

            vd = json.loads((tmp_study / "STAGE1_VERDICT.json").read_text(encoding="utf-8"))
            vd["status"] = "TAMPERED"
            (tmp_study / "STAGE1_VERDICT.json").write_text(json.dumps(vd, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            vmod._write_sha256sums(tmp_study)
            self._assert_ve("VERDICT_PARITY_MISMATCH", lambda: vmod.check_full_study(tmp_study))

            vmod.write_verdict_and_report(tmp_study)
            (tmp_study / "STAGE1_REPORT.md").write_text("# tampered\n", encoding="utf-8")
            vmod._write_sha256sums(tmp_study)
            self._assert_ve("REPORT_PARITY_MISMATCH", lambda: vmod.check_full_study(tmp_study))

    def test_exact_boundary_equalities_and_prereg_anchors(self) -> None:
        """Exercise exact boundary values (== threshold) and anchor-vs-arm1 independence."""
        b = self.bundle

        # KG1 exact boundaries: wall_s == max_wall_s, abs(rec_active - active_calc) == 2,
        # abs(rec_wall - wall_s) == 2, abs(rec_active_usd - calc_active) == 1/2048,
        # abs(rec_usd - calc_usd) == 1/2048, rec_usd == max_spend, abs(mem_mib - vram*1024) == 1024
        pr1 = copy.deepcopy(self.prereg)
        sp1 = copy.deepcopy(b["spend"])
        lc1 = dict(b["lifecycle_txts"])
        sp1["provision_start_utc"] = "2026-12-04T07:00:00Z"
        sp1["provision_ready_utc"] = "2026-12-04T07:05:00Z"
        sp1["delete_start_utc"] = "2026-12-04T07:30:00Z"
        sp1["delete_done_utc"] = "2026-12-04T07:30:02Z"  # active_calc = 1802
        sp1["delete_confirmed_zero_utc"] = "2026-12-04T07:59:58Z"  # wall_s = 3598
        lc1["brev_provision_start.txt"] = "2026-12-04T07:00:00Z\n"
        lc1["brev_provision_ready.txt"] = "2026-12-04T07:05:00Z\n"
        lc1["results/start_utc.txt"] = "2026-12-04T07:10:00Z\n"
        lc1["results/end_utc.txt"] = "2026-12-04T07:25:00Z\n"
        lc1["brev_delete_start.txt"] = "2026-12-04T07:30:00Z\n"
        lc1["brev_delete_done.txt"] = "2026-12-04T07:30:02Z\n"
        pd1 = b["post_del"].replace("2026-12-04T08:39:32Z", "2026-12-04T07:59:58Z")
        sp1["active_compute_wall_s"] = 1800  # abs(1800 - 1802) == 2 exact, calc_active = 2.0 exact!
        sp1["billed_wall_s"] = 3600  # abs(3600 - 3598) == 2 exact, calc_usd = 4.0 exact!
        sp1["hourly_rate_usd"] = 4.0
        sp1["active_compute_spend_usd"] = 2.0 + (1.0 / 2048.0)  # exact 1/2048!
        sp1["estimated_spend_usd"] = 4.0 + (1.0 / 2048.0)  # exact 1/2048!
        sp1["hard_cap_usd"] = 4.0 + (1.0 / 2048.0)
        pr1["kill_gates"]["KG1_brev_lifecycle_and_budget"]["max_wall_s"] = 3598
        pr1["kill_gates"]["KG1_brev_lifecycle_and_budget"]["max_spend_usd"] = 4.0 + (1.0 / 2048.0)
        gcsv_eq = b["gpu_csv"].replace("97887 MiB", "97280 MiB")  # 96*1024 - 1024 = 97280 exact!
        nsq_eq = b["nvidia_smi_q"].replace("97887 MiB", "97280 MiB")
        self.assertTrue(self._call_kg1(prereg=pr1, spend=sp1, post_del=pd1, lifecycle_txts=lc1, gpu_csv=gcsv_eq, nvidia_smi_q=nsq_eq)["pass"])

        # KG2 anchor guards (tamper disk PTX + matching arm1 JSON sha so ONLY PREREG anchor catches it)
        tampered_wht = b["wht_ptx"] + b"\n"
        a1_tw = copy.deepcopy(b["arm1"])
        a1_tw["verbatim_lean_ptx"]["wht_u64_sm120_sha256"] = hashlib.sha256(tampered_wht).hexdigest()
        self._assert_ve("WHT_PTX_SHA_MISMATCH", lambda: self._call_kg2(arm1=a1_tw, wht_ptx=tampered_wht))

        tampered_t1 = b["tier1_ptx"] + b"\n"
        a1_tt = copy.deepcopy(b["arm1"])
        a1_tt["verbatim_lean_ptx"]["tier1_sm120_sha256"] = hashlib.sha256(tampered_t1).hexdigest()
        self._assert_ve("TIER1_PTX_SHA_MISMATCH", lambda: self._call_kg2(arm1=a1_tt, tier1_ptx=tampered_t1))

        # KG2 exact dyadic boundaries: fp64_err == max, total_gb == exp + 1/1024, gbs == min_batched_gb_per_s,
        # Thue-Morse == calc + calc/65536, ncu Duration == tm_us + tm_us/64
        a1_eq = copy.deepcopy(b["arm1"])
        kg2 = self.prereg["kill_gates"]["KG2_live_lean_holoemit_u64_sm120"]
        a1_eq["verbatim_lean_ptx"]["wht_u64_max_fp64_abs_err"] = kg2["max_fp64_abs_err"]
        nv_u = a1_eq["batched_sm120_ptx"]["nvml_runs"]["holo_wht_u64_batched"]
        nv_u["steps"] = 1000
        nv_u["tiles_per_launch"] = 1000000  # 1000*1e6*512/1e9 == 512.0 exact, 1000*1e6//64 == 15625000 exact!
        nv_u["total_gb"] = 512.0 + (1.0 / 1024.0)
        nv_u["total_tokens"] = 15625000
        nv_u["wall_s"] = nv_u["total_gb"] / 500.0
        nv_u["gb_per_s"] = 500.0  # == min_batched_gb_per_s exact!
        nv_u["energy_j_run"] = 250.0 * nv_u["wall_s"]
        nv_u["nvml_avg_power_w"] = 250.0
        nv_u["energy_tok_per_j"] = float(nv_u["total_tokens"]) / nv_u["energy_j_run"]
        a1_eq["batched_sm120_ptx"]["gb_per_launch"] = 1.0
        a1_eq["batched_sm120_ptx"]["u64_median_ms"] = 1.0
        a1_eq["batched_sm120_ptx"]["bent4_median_ms"] = 1.0
        a1_eq["batched_sm120_ptx"]["u64_gb_per_s"] = 1000.0 + (1000.0 / 65536.0)
        a1_eq["batched_sm120_ptx"]["bent4_gb_per_s"] = 1000.0 + (1000.0 / 65536.0)
        ncu_eq_d = dict(b["ncu_csvs"])
        # tm_us == 1000.0 -> 1000.0 + 1000.0/64.0 == 1015.625 us == 1015625 ns exact!
        ncu_eq_d["holo_wht_u64_batched.csv"] = b["ncu_csvs"]["holo_wht_u64_batched.csv"].replace('"Duration","ns","569696"', '"Duration","ns","1015625"')
        ncu_eq_d["holo_wht_u64_bent4_batched.csv"] = b["ncu_csvs"]["holo_wht_u64_bent4_batched.csv"].replace('"Duration","ns","569664"', '"Duration","ns","1015625"')
        self.assertTrue(self._call_kg2(arm1=a1_eq, ncu_csvs=ncu_eq_d)["pass"])

        # KG3 exact dyadic boundaries: par_red == min (1.5), par_red6 == calc + 1/1048576, lat_ratio == max (1.05),
        # sign_p == exact_p + 1/2^40, sign_p == max_p (0.01)
        a1_k3 = copy.deepcopy(b["arm1"])
        kg3 = self.prereg["kill_gates"]["KG3_xt07_bent4_rm14_had163_actgram"]
        a1_k3["xt07_signal_benchmark"]["rm14_exact_par_kurtosis"]["sylvester_u64"]["worst_par"] = 6.0
        a1_k3["xt07_signal_benchmark"]["rm14_exact_par_kurtosis"]["u64_bent4"]["worst_par"] = 4.0
        a1_k3["xt07_signal_benchmark"]["rm14_exact_par_kurtosis"]["u64_bent6"]["worst_par"] = 1.0
        a1_k3["xt07_signal_benchmark"]["par_reduction_sylvester_over_bent4"] = 1.5  # == min exact!
        a1_k3["xt07_signal_benchmark"]["par_reduction_sylvester_over_bent6"] = 6.0 + (1.0 / 1048576.0)
        a1_k3["batched_sm120_ptx"]["u64_median_ms"] = 1.0
        a1_k3["batched_sm120_ptx"]["bent4_median_ms"] = 1.05
        a1_k3["batched_sm120_ptx"]["bent4_vs_u64_latency_ratio"] = 1.05
        a1_k3["xt07_signal_benchmark"]["random_nonbent_dg_null"]["n_seeds"] = 8
        a1_k3["xt07_signal_benchmark"]["random_nonbent_dg_null"]["bent4_beats_null_count"] = 8
        a1_k3["xt07_signal_benchmark"]["random_nonbent_dg_null"]["exact_sign_test_p"] = (1.0 / 256.0) + (1.0 / float(1 << 40))
        self.assertTrue(vmod.verify_kg3_xt07_bent4_had163(self.prereg, a1_k3, b["arm2"])["pass"])
        # Exact par4 recalc boundary (1/1048576) + exact lat_ratio recalc boundary (1/1048576) + exact sign_p == max_p
        a1_k3b = copy.deepcopy(a1_k3)
        a1_k3b["xt07_signal_benchmark"]["par_reduction_sylvester_over_bent4"] = 1.5 + (1.0 / 1048576.0)
        a1_k3b["batched_sm120_ptx"]["bent4_median_ms"] = 1.0
        a1_k3b["batched_sm120_ptx"]["bent4_vs_u64_latency_ratio"] = 1.0 + (1.0 / 1048576.0)
        pr_k3 = copy.deepcopy(self.prereg)
        pr_k3["kill_gates"]["KG3_xt07_bent4_rm14_had163_actgram"]["max_bent4_vs_random_nonbent_p"] = (1.0 / 256.0) + (1.0 / float(1 << 40))
        self.assertTrue(vmod.verify_kg3_xt07_bent4_had163(pr_k3, a1_k3b, b["arm2"])["pass"])

        # KG4 exact boundaries: fp64 inv == max, obs == min, 2b sinkhorn_calls == min, bpw exact edges (4.25/4.30/4.50/4.55),
        # log(ppl) err == 1/1024 exact, dnll err == 1/32768 exact, wrong_inv == min
        a2_k4 = copy.deepcopy(b["arm2"])
        kg4 = self.prereg["kill_gates"]["KG4_arm2_true_packed_quant_and_live_sinkhorn"]
        a2_k4["gemma4_31b"]["part_2a_fp64_free_gauge"]["vo_orth_err_fp64"] = kg4["max_fp64_gauge_invariance_err"]
        a2_k4["gemma4_31b"]["part_2a_fp64_free_gauge"]["vo_diag_err_fp64"] = kg4["min_fp64_obstruction_err"]
        a2_k4["qwen35_27b"]["part_2b_stratified_packed_sqnr"]["sinkhorn_calls_total"] = kg4["min_sinkhorn_calls_per_model"]
        p2c_q = a2_k4["qwen35_27b"]["part_2c_full_model_wikitext2"]
        new_bf = 1.0 / 1024.0
        p2c_q["bf16_reference"]["mean_nll"] = new_bf
        p2c_q["bf16_reference"]["ppl"] = 1.0
        for ak, av in p2c_q.items():
            if ak == "bf16_reference":
                continue
            av["mean_nll"] = new_bf + av["delta_nll_vs_bf16"]
            av["ppl"] = math.exp(av["mean_nll"])
        p2c_q["int4_g64__packed_id"]["mean_nll"] = new_bf + 0.5
        p2c_q["int4_g64__packed_id"]["ppl"] = math.exp(new_bf + 0.5)
        p2c_q["int4_g64__packed_id"]["delta_nll_vs_bf16"] = 0.5 + (1.0 / 32768.0)
        p2c_q["int4_g64__packed_id"]["quant_meta"]["effective_model_bpw"] = 4.25
        p2c_q["int4_g64__packed_dstar_u64"]["quant_meta"]["effective_model_bpw"] = 4.30
        p2c_q["nvfp4_g16__packed_id"]["quant_meta"]["effective_model_bpw"] = 4.50
        p2c_q["nvfp4_g16__packed_dstar_u64"]["quant_meta"]["effective_model_bpw"] = 4.55
        p2c_q["nvfp4_g16__r5_wrong_inv"]["delta_nll_vs_bf16"] = kg4["min_r5_wrong_inv_delta_nll"]
        p2c_q["nvfp4_g16__r5_wrong_inv"]["mean_nll"] = new_bf + kg4["min_r5_wrong_inv_delta_nll"]
        p2c_q["nvfp4_g16__r5_wrong_inv"]["ppl"] = math.exp(p2c_q["nvfp4_g16__r5_wrong_inv"]["mean_nll"])
        self.assertTrue(vmod.verify_kg4_arm2_packed_and_sinkhorn(self.prereg, a2_k4)["pass"])

        # KG5 exact boundaries: ot dev == min, merr == max, shuf_r10 == max, rand_orth == max
        a2_k5 = copy.deepcopy(b["arm2"])
        kg5 = self.prereg["kill_gates"]["KG5_xt08_constellation_vs_freegauge_ot"]
        ot_n = a2_k5["nemotron_3p5_lightning_30b"]["part_2d_within_model_xt08_bf16"]["methods"]["freegauge_sinkhorn_jvp_ot"]["sinkhorn_ot"]
        ot_n["frob_dev_from_id"] = kg4["min_sinkhorn_ot_dev_from_id"]
        ot_n["marginal_err"] = kg4["max_sinkhorn_ot_marginal_err"]
        a2_k5["nemotron_3p5_lightning_30b"]["part_2d_within_model_xt08_bf16"]["methods"]["null_shuffled_pairs"]["r10"] = kg5["max_shuffled_null_r10"]
        a2_k5["nemotron_3p5_lightning_30b"]["part_2d_within_model_xt08_bf16"]["methods"]["null_random_orth"]["r10"] = kg5["max_shuffled_null_r10"]
        self.assertTrue(vmod.verify_kg5_xt08_constellation(self.prereg, a2_k5, b["cross"])["within_model_distinct_comparisons_pass"])

        # KG6 exact dyadic boundaries: n_collinear==n_triples, cay/strang/euler ortho, OLS slope + 1/1024,
        # trotter == 0.5 / 1.5, mh == min, ot dev == min, merr == max, div_sq == w2^2 + 1/16384, w2_red == min & calc + 1/1024, euler_diag == 0 / 1
        a3_k6 = copy.deepcopy(b["arm3"])
        kg6 = self.prereg["kill_gates"]["KG6_xt09_so3_cayley_strang_bch_ot"]
        a3_k6["collinearity_and_smw"]["n_collinear_near_collinear"] = a3_k6["collinearity_and_smw"]["n_triples_total"]
        a3_k6["collinearity_and_smw"]["cayley_max_ortho_err"] = kg6["max_cayley_ortho_err"]
        a3_k6["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["final_max_ortho_err"] = kg6["max_cayley_ortho_err"]
        a3_k6["integrator_and_ot_w2"]["onesided_euler_redraw"]["final_max_ortho_err"] = kg6["min_euler_ortho_err"]
        a3_k6["integrator_and_ot_w2"]["bch_deterministic_sweep"] = [
            {"tau": 1.0, "strang_cayley_mean_abs_dH": 1.0, "trotter_mean_abs_dH": 1.0},
            {"tau": 2.0, "strang_cayley_mean_abs_dH": 2.0 ** 1.8, "trotter_mean_abs_dH": 2.0 ** 0.5},
        ]
        a3_k6["integrator_and_ot_w2"]["strang_bch_order_slope"] = 1.8
        a3_k6["integrator_and_ot_w2"]["trotter_bch_order_slope"] = 0.5
        a3_k6["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["mean_mh_accept_prob"] = kg6["min_strang_mh_accept"]
        a3_k6["integrator_and_ot_w2"]["onesided_euler_redraw"]["mean_mh_accept_prob"] = 0.0
        for sec in ("cayley_palindromic_strang_bch", "onesided_euler_redraw"):
            for otk in ("sinkhorn_jvp_energy_w2", "sinkhorn_jvp_torus_w2"):
                a3_k6["integrator_and_ot_w2"][sec][otk]["frob_dev_from_id"] = kg6["min_sinkhorn_ot_dev_from_id"]
                a3_k6["integrator_and_ot_w2"][sec][otk]["marginal_err"] = kg4["max_sinkhorn_ot_marginal_err"]
        a3_k6["integrator_and_ot_w2"]["onesided_euler_redraw"]["sinkhorn_jvp_energy_w2"]["sinkhorn_w2"] = 4.0
        a3_k6["integrator_and_ot_w2"]["onesided_euler_redraw"]["sinkhorn_jvp_energy_w2"]["sinkhorn_div_sq"] = 16.0 + (1.0 / 16384.0)
        a3_k6["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["sinkhorn_jvp_energy_w2"]["sinkhorn_w2"] = 3.0
        a3_k6["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["sinkhorn_jvp_energy_w2"]["sinkhorn_div_sq"] = 9.0
        a3_k6["integrator_and_ot_w2"]["onesided_euler_redraw"]["sinkhorn_jvp_torus_w2"]["sinkhorn_w2"] = 4.0
        a3_k6["integrator_and_ot_w2"]["onesided_euler_redraw"]["sinkhorn_jvp_torus_w2"]["sinkhorn_div_sq"] = 16.0
        a3_k6["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["sinkhorn_jvp_torus_w2"]["sinkhorn_w2"] = 3.0
        a3_k6["integrator_and_ot_w2"]["cayley_palindromic_strang_bch"]["sinkhorn_jvp_torus_w2"]["sinkhorn_div_sq"] = 9.0
        a3_k6["integrator_and_ot_w2"]["energy_w2_reduction_pct"] = 25.0  # == min exact!
        a3_k6["integrator_and_ot_w2"]["torus_w2_reduction_pct"] = 25.0
        self.assertTrue(vmod.verify_kg6_xt09_so3_strang(self.prereg, a3_k6)["pass"])

        # Exact OLS +1/1024, trotter==1.5, w2_red +1/1024, euler_diag==1.0 boundaries
        a3_k6b = copy.deepcopy(a3_k6)
        a3_k6b["integrator_and_ot_w2"]["bch_deterministic_sweep"] = [
            {"tau": 1.0, "strang_cayley_mean_abs_dH": 1.0, "trotter_mean_abs_dH": 1.0},
            {"tau": 2.0, "strang_cayley_mean_abs_dH": 4.0, "trotter_mean_abs_dH": 2.0 ** 1.5},
        ]
        a3_k6b["integrator_and_ot_w2"]["strang_bch_order_slope"] = 2.0 + (1.0 / 1024.0)
        a3_k6b["integrator_and_ot_w2"]["trotter_bch_order_slope"] = 1.5
        a3_k6b["integrator_and_ot_w2"]["energy_w2_reduction_pct"] = 25.0 + (1.0 / 1024.0)
        a3_k6b["integrator_and_ot_w2"]["torus_w2_reduction_pct"] = 25.0 + (1.0 / 1024.0)
        a3_k6b["integrator_and_ot_w2"]["onesided_euler_redraw"]["mean_mh_accept_prob"] = 1.0
        self.assertTrue(vmod.verify_kg6_xt09_so3_strang(self.prereg, a3_k6b)["pass"])

        # Exact trotter OLS +1/1024 boundary
        a3_k6c = copy.deepcopy(a3_k6b)
        a3_k6c["integrator_and_ot_w2"]["bch_deterministic_sweep"] = [
            {"tau": 1.0, "strang_cayley_mean_abs_dH": 1.0, "trotter_mean_abs_dH": 1.0},
            {"tau": 2.0, "strang_cayley_mean_abs_dH": 4.0, "trotter_mean_abs_dH": 2.0},
        ]
        a3_k6c["integrator_and_ot_w2"]["strang_bch_order_slope"] = 2.0
        a3_k6c["integrator_and_ot_w2"]["trotter_bch_order_slope"] = 1.0 + (1.0 / 1024.0)
        self.assertTrue(vmod.verify_kg6_xt09_so3_strang(self.prereg, a3_k6c)["pass"])

        # KG7 exact dyadic NVML ratio & power-limit boundaries
        kg7 = self.prereg["kill_gates"]["KG7_nvml_telemetry_and_hygiene"]
        nv_eq = copy.deepcopy(b["arm1"]["batched_sm120_ptx"]["nvml_runs"]["holo_wht_u64_batched"])
        nv_eq["wall_s"] = 1.0
        nv_eq["energy_j_run"] = 256.0
        nv_eq["nvml_avg_power_w"] = 256.0 + (256.0 / 16384.0)  # exact rel 1/16384!
        nv_eq["total_tokens"] = 65536
        nv_eq["energy_tok_per_j"] = 256.0 + (256.0 / 65536.0)  # exact rel 1/65536!
        nv_eq["total_gb"] = 512.0
        nv_eq["gb_per_s"] = 512.0 + (512.0 / 16384.0)  # exact rel 1/16384!
        nv_eq["peak_temp_c"] = 115.0
        self.assertEqual(vmod.verify_nvml_stream(nv_eq, "eq", kg7, max_power_w=nv_eq["nvml_avg_power_w"])["peak_temp_c"], 115.0)
        nv_eq2 = copy.deepcopy(nv_eq)
        nv_eq2["energy_j_run"] = 1.0
        nv_eq2["nvml_avg_power_w"] = 1.0
        nv_eq2["total_tokens"] = 1
        nv_eq2["energy_tok_per_j"] = 1.0
        nv_eq2["total_gb"] = 0.0
        nv_eq2["gb_per_s"] = 0.0
        self.assertEqual(vmod.verify_nvml_stream(nv_eq2, "eq2", kg7, max_power_w=600.0)["power_w"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
