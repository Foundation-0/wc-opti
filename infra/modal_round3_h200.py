# SPDX-License-Identifier: Apache-2.0
"""Modal Round-03 1x H200 NVFP4 multi-track waterfall runner (<= $3.00 strict cap)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

for _p in (str(Path(__file__).resolve().parent), "/opt/infra"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from modal_day2_bench import H200_HOURLY_USD
from modal_opti_bench import GPU_IMAGE_MAP, HALO_PINNED_COMMIT, PERSISTENT_CACHE_ENV, VOLUME_NAME, _collect_hw_info
from modal_round3_cpu16 import install_round3_hooks

R3_H200_TIMEOUT_S = 2160  # Hard <= 36 min container cap (self-guard 1860s <= $2.35, strictly < $3.00)

R3_STAGES_ENV: dict[str, dict[str, str]] = {
    "bf16_stock_halo": {
        "HALO_OPT_EP1_FROZEN_NVFP4": "0", "HALO_OPT_DEQUANT_K128": "0", "HALO_OPT_GLU_SOFTCAP": "0",
        "HALO_OPT_GPTOSS_1GEMM": "0", "HALO_OPT_FROZEN_CACHE": "0", "HALO_OPT_FROZEN_V2": "0",
        "HALO_OPT_ARROW_TOK": "0", "HALO_OPT_FUSED_HEAD": "0", "HALO_OPT_TILED_ATTNRES": "0",
    },
    "nvfp4_baseline": {
        "HALO_OPT_EP1_FROZEN_NVFP4": "1", "HALO_OPT_DEQUANT_K128": "0", "HALO_OPT_GLU_SOFTCAP": "0",
        "HALO_OPT_GPTOSS_1GEMM": "0", "HALO_OPT_FROZEN_CACHE": "0", "HALO_OPT_FROZEN_V2": "0",
        "HALO_OPT_ARROW_TOK": "0", "HALO_OPT_FUSED_HEAD": "0", "HALO_OPT_TILED_ATTNRES": "0",
    },
    "nvfp4_glu_head": {
        "HALO_OPT_EP1_FROZEN_NVFP4": "1", "HALO_OPT_DEQUANT_K128": "0", "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1", "HALO_OPT_FROZEN_CACHE": "0", "HALO_OPT_FROZEN_V2": "0",
        "HALO_OPT_ARROW_TOK": "0", "HALO_OPT_FUSED_HEAD": "1", "HALO_OPT_FUSED_HEAD_MIN_TOKENS": "4096",
        "HALO_OPT_TILED_ATTNRES": "0",
    },
    "nvfp4_glu_head_p2b": {
        "HALO_OPT_EP1_FROZEN_NVFP4": "1", "HALO_OPT_DEQUANT_K128": "0", "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1", "HALO_OPT_FROZEN_CACHE": "0", "HALO_OPT_FROZEN_V2": "0",
        "HALO_OPT_ARROW_TOK": "0", "HALO_OPT_FUSED_HEAD": "1", "HALO_OPT_FUSED_HEAD_MIN_TOKENS": "4096",
        "HALO_OPT_TILED_ATTNRES": "1", "HALO_OPT_ATTNRES_MIN_TOKENS": "0",
    },
    "nvfp4_glu_head_p2a": {
        "HALO_OPT_EP1_FROZEN_NVFP4": "1", "HALO_OPT_DEQUANT_K128": "1", "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1", "HALO_OPT_FROZEN_CACHE": "0", "HALO_OPT_FROZEN_V2": "1",
        "HALO_OPT_FROZEN_V2_TIER1_MB": "24576", "HALO_OPT_FROZEN_V2_TIER0_SLOTS": "2",
        "HALO_OPT_ARROW_TOK": "0", "HALO_OPT_FUSED_HEAD": "1", "HALO_OPT_FUSED_HEAD_MIN_TOKENS": "4096",
        "HALO_OPT_TILED_ATTNRES": "0",
    },
    "nvfp4_full_stack": {
        "HALO_OPT_EP1_FROZEN_NVFP4": "1", "HALO_OPT_DEQUANT_K128": "1", "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1", "HALO_OPT_FROZEN_CACHE": "0", "HALO_OPT_FROZEN_V2": "1",
        "HALO_OPT_FROZEN_V2_TIER1_MB": "24576", "HALO_OPT_FROZEN_V2_TIER0_SLOTS": "2",
        "HALO_OPT_ARROW_TOK": "0", "HALO_OPT_FUSED_HEAD": "1", "HALO_OPT_FUSED_HEAD_MIN_TOKENS": "4096",
        "HALO_OPT_TILED_ATTNRES": "1", "HALO_OPT_ATTNRES_MIN_TOKENS": "0",
    },
    "nvfp4_full_stack_tier0": {
        "HALO_OPT_EP1_FROZEN_NVFP4": "1", "HALO_OPT_DEQUANT_K128": "1", "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1", "HALO_OPT_FROZEN_CACHE": "0", "HALO_OPT_FROZEN_V2": "1",
        "HALO_OPT_FROZEN_V2_TIER1_MB": "0", "HALO_OPT_FROZEN_V2_TIER0_SLOTS": "2",
        "HALO_OPT_ARROW_TOK": "0", "HALO_OPT_FUSED_HEAD": "1", "HALO_OPT_FUSED_HEAD_MIN_TOKENS": "4096",
        "HALO_OPT_TILED_ATTNRES": "1", "HALO_OPT_ATTNRES_MIN_TOKENS": "0",
    },
}


def _parse_hook_telemetry(log_text: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "p2a_calls": 0, "p2a_t1_hits": 0, "p2a_t0_hits": 0, "p2a_misses": 0, "p2a_evict": 0, "p2a_t1_peak_mb": 0,
        "p2b_attnres_calls": 0, "p2b_msggate_calls": 0,
        "k1152_eager_warnings": len(re.findall(r"K=1152 dequantizes on the eager path", log_text)),
        "ep1_frozen_active": "EP=1 frozen_quantized_experts active" in log_text,
    }
    if m := re.search(r"P2a stats: calls=(\d+) t1_hits=(\d+) t0_hits=(\d+) misses=(\d+) evict=(\d+) t1_peak_mb=(\d+)", log_text):
        out.update({
            "p2a_calls": int(m.group(1)), "p2a_t1_hits": int(m.group(2)), "p2a_t0_hits": int(m.group(3)),
            "p2a_misses": int(m.group(4)), "p2a_evict": int(m.group(5)), "p2a_t1_peak_mb": int(m.group(6)),
        })
    if m2 := re.search(r"P2b stats: attnres_calls=(\d+) msggate_calls=(\d+)", log_text):
        out["p2b_attnres_calls"] = int(m2.group(1))
        out["p2b_msggate_calls"] = int(m2.group(2))
    return out


def _run_remote_round3_h200(
    run_id: str, stage_pairs: list[tuple[str, str]], timeout_s: int,
    *, run_audit: bool = True, run_p3: bool = True,
) -> dict[str, Any]:
    t_start = time.monotonic()
    os.environ.update(PERSISTENT_CACHE_ENV)
    halo_dir = Path("/vol/halo-src")
    install_round3_hooks(halo_dir)
    for p in (str(halo_dir), "/opt", "/opt/infra"):
        if p not in sys.path:
            sys.path.insert(0, p)

    from wc_opti.nvml_harness import NvmlTelemetryHarness
    from modal_round3_h200_suite import run_h200_nvfp4_audit_and_k128, run_h200_qwen3_4b_p3_grpo

    hw = _collect_hw_info()

    # Part 1: Live H200 Row-0 NVFP4 audit + K=1152 cure + real 24L P2a lifecycle
    nvfp4_audit_k128: dict[str, Any] = {}
    if run_audit:
        t_a0 = time.monotonic()
        nvfp4_audit_k128 = run_h200_nvfp4_audit_and_k128(str(halo_dir))
        nvfp4_audit_k128["section_wall_s"] = round(time.monotonic() - t_a0, 2)
        Path(f"/vol/runs/{run_id}-nvfp4-audit-k128.json").write_text(json.dumps(nvfp4_audit_k128, indent=2) + "\n", encoding="utf-8")
        k1 = nvfp4_audit_k128["k1152_single_dequant"]
        l24 = nvfp4_audit_k128["full_24l_real_nvfp4_lifecycle"]
        print(
            f"[r3-h200] Part1 done in {nvfp4_audit_k128['section_wall_s']}s: "
            f"K1152 {k1['stock_eager_ms']}->{k1['k128_triton_ms']}ms ({k1['speedup_x']}x, exact={k1['bit_exact_delta0']}, warns={k1['stock_eager_warnings']}->{k1['k128_eager_warnings']}) | "
            f"24L steady={l24['p2a_kirchhoff_24g_k128_steady']['speedup_vs_stock_x']}x | "
            f"R5={nvfp4_audit_k128['r5_fault_injection_gpu']['caught_count']}/{nvfp4_audit_k128['r5_fault_injection_gpu']['total_faults']}",
            flush=True,
        )

    # Part 2: Live H200 E2E NVFP4 Stacked Waterfall (Inkling-2-Mini)
    row = "inkling2-mini-sft-lora-1gpu"
    e2e_stages: list[dict[str, Any]] = []
    stopped_early = False
    reserve_for_p3_s = 135 if run_p3 else 20

    for pt, stage in stage_pairs:
        elapsed = time.monotonic() - t_start
        remaining = int(timeout_s - elapsed)
        min_need = (210 if pt.startswith("16384") else (160 if pt.startswith("8192") else 95)) + reserve_for_p3_s
        if remaining <= min_need:
            stopped_early = True
            e2e_stages.append({"point": pt, "stage": stage, "skipped_timeout_guard": True, "remaining_s": remaining})
            continue

        pt_slug = pt.replace("x", "_")
        out_dir = f"/vol/runs/{run_id}/{pt_slug}/{stage}"
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        cmd = [
            "python3", "-B", "scripts/benchmarks/reference/compare.py",
            "measure", row, f"--out={out_dir}", "--root=/vol/ref-root", f"--point={pt}",
        ]
        env = {**os.environ, **PERSISTENT_CACHE_ENV, **R3_STAGES_ENV[stage], "PYTHONPATH": f"/opt:{halo_dir}"}
        nvml = NvmlTelemetryHarness(sample_hz=20.0)
        nvml.start()
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(cmd, cwd=str(halo_dir), env=env, timeout=max(remaining - reserve_for_p3_s, 60), capture_output=True, text=True, check=False)
            rc, stdout_txt, stderr_txt = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out, rc = True, -1
            stdout_txt = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr_txt = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        wall_s = round(time.monotonic() - t0, 3)

        rec_file = Path(out_dir) / "recording.json"
        rec: dict[str, Any] = json.loads(rec_file.read_text(encoding="utf-8")) if rec_file.is_file() else {}
        n_steps = max(int(rec.get("num_steps", 1)), 1)
        tot_tok = sum(rec.get("tokens_per_step_list", []))
        nv_rep = nvml.stop(steps=n_steps, total_tokens=tot_tok)
        j_per_tok = (nv_rep.energy_joules / tot_tok) if tot_tok > 0 else 0.0

        launch_log = Path(out_dir) / "launch.log"
        log_text = launch_log.read_text(encoding="utf-8", errors="replace") if launch_log.is_file() else ""
        combined_log = log_text + "\n" + stdout_txt + "\n" + stderr_txt
        latched = [ln for ln in combined_log.splitlines() if "[wc-opti]" in ln or "K=1152" in ln][:25]

        entry: dict[str, Any] = {
            "point": pt,
            "stage": stage,
            "returncode": rc,
            "timed_out": timed_out,
            "wall_s": wall_s,
            "out_dir": out_dir,
            "hook_telemetry": _parse_hook_telemetry(combined_log),
            "wc_opti_log": latched,
            "nvml": {
                "nvml_avg_power_w": round(nv_rep.mean_watts, 2),
                "energy_joules": round(nv_rep.energy_joules, 2),
                "joules_per_step": round(nv_rep.joules_per_step, 3),
                "energy_j_per_tok": round(j_per_tok, 6),
                "energy_tok_per_j": round(nv_rep.tokens_per_joule, 3),
                "energy_wh_run": round(nv_rep.energy_joules / 3600.0, 5),
                "sample_count": nv_rep.sample_count,
                "backend": nv_rep.backend,
            },
            "stdout_tail": stdout_txt.splitlines()[-8:],
        }
        if rc != 0:
            entry["stderr_tail"] = stderr_txt.splitlines()[-25:]
            entry["launch_log_tail"] = log_text.splitlines()[-35:]
        if rec:
            entry["recording"] = {
                k: rec.get(k)
                for k in (
                    "num_steps", "measured_from_step", "step_times_s", "losses", "grad_norms",
                    "steady_wall_s", "steady_tokens", "tokens_per_second_per_gpu",
                    "peak_mem_allocated_gib", "peak_mem_reserved_gib",
                    "time_to_first_step_s", "time_to_window_s", "batch_digests", "data_verification",
                )
            }
        e2e_stages.append(entry)
        ht = entry["hook_telemetry"]
        tok_s = entry.get("recording", {}).get("tokens_per_second_per_gpu")
        vres = entry.get("recording", {}).get("peak_mem_reserved_gib")
        print(
            f"[r3-h200] Stage {pt}:{stage} rc={rc} wall={wall_s}s tok/s={tok_s} res_gib={vres} "
            f"p2a={ht['p2a_calls']}(ev={ht['p2a_evict']}) p2b={ht['p2b_attnres_calls']}/{ht['p2b_msggate_calls']} "
            f"k1152_warn={ht['k1152_eager_warnings']} ep1_nvfp4={ht['ep1_frozen_active']}",
            flush=True,
        )
        if rc != 0:
            print(f"[r3-h200] ERR {pt}:{stage} tail={entry.get('launch_log_tail', entry.get('stderr_tail', []))[-4:]}", flush=True)

    # Part 3: Live H200 opt-hf Track — Real Qwen/Qwen3-4B-Instruct-2507 P3 GrpoTreePlan
    qwen3_p3: dict[str, Any] = {}
    if run_p3 and (timeout_s - (time.monotonic() - t_start)) >= 45:
        t_q0 = time.monotonic()
        try:
            qwen3_p3 = run_h200_qwen3_4b_p3_grpo(str(halo_dir))
            qwen3_p3["section_wall_s"] = round(time.monotonic() - t_q0, 2)
        except Exception as exc:
            qwen3_p3 = {"error": f"{type(exc).__name__}: {exc}"}

    total_wall_s = round(time.monotonic() - t_start, 3)
    est_cost_usd = round((total_wall_s / 3600.0) * H200_HOURLY_USD, 4)
    report = {
        "schema": "wc-opti-round03-modal-h200/v1",
        "run_id": run_id,
        "gpu_spec": "H200",
        "hourly_rate_usd": H200_HOURLY_USD,
        "estimated_cost_usd": est_cost_usd,
        "row": row,
        "halo_pinned_commit": HALO_PINNED_COMMIT,
        "hardware": hw,
        "total_wall_s": total_wall_s,
        "stopped_early": stopped_early,
        "nvfp4_audit_and_k128": nvfp4_audit_k128,
        "e2e_inkling2_mini_stages": e2e_stages,
        "qwen3_4b_p3_grpo": qwen3_p3,
    }
    Path(f"/vol/runs/{run_id}-waterfall.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

if modal is not None:
    _REPO_ROOT = Path(__file__).resolve().parents[1]
    app = modal.App("wc-opti-round3-h200")
    cache_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

    _hopper_img = (
        modal.Image.from_registry(GPU_IMAGE_MAP["H200"])
        .entrypoint([])
        .add_local_dir(str(_REPO_ROOT / "src" / "wc_opti"), remote_path="/opt/wc_opti", copy=False, ignore=["__pycache__", "*.pyc"])
        .add_local_dir(str(_REPO_ROOT / "infra"), remote_path="/opt/infra", copy=False, ignore=["__pycache__", "*.pyc"])
    )

    @app.function(image=_hopper_img, gpu="H200", volumes={"/vol": cache_volume}, timeout=R3_H200_TIMEOUT_S)
    def run_h200_round3(run_id: str, stage_pairs: list[tuple[str, str]], timeout_s: int, run_audit: bool = True, run_p3: bool = True) -> dict[str, Any]:
        rep = _run_remote_round3_h200(run_id, stage_pairs, timeout_s, run_audit=run_audit, run_p3=run_p3)
        cache_volume.commit()
        return rep

    @app.local_entrypoint()
    def main(
        run_id: str = "round3-h200-r1",
        stages: str = (
            "8192x1:bf16_stock_halo,8192x1:nvfp4_baseline,8192x1:nvfp4_glu_head,"
            "8192x1:nvfp4_glu_head_p2b,8192x1:nvfp4_glu_head_p2a,8192x1:nvfp4_full_stack,"
            "1024x1:bf16_stock_halo,1024x1:nvfp4_baseline,1024x1:nvfp4_full_stack,"
            "16384x1:bf16_stock_halo,16384x1:nvfp4_full_stack,16384x1:nvfp4_full_stack_tier0"
        ),
        timeout: int = 1860,
        skip_audit: bool = False,
        skip_p3: bool = False,
        out_json: str = "",
    ) -> None:
        pairs = [tuple(x.strip().split(":", 1)) for x in stages.split(",") if x.strip()]
        rep = run_h200_round3.remote(run_id, pairs, min(timeout, R3_H200_TIMEOUT_S - 120), not skip_audit, not skip_p3)
        payload = json.dumps(rep, indent=2, sort_keys=True) + "\n"
        if out_json:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(payload, encoding="utf-8")
            print(f"Wrote {out_json} (wall_s={rep.get('total_wall_s')}, est_usd={rep.get('estimated_cost_usd')}, stopped_early={rep.get('stopped_early')})")
        else:
            print(payload)
