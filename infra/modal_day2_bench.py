# SPDX-License-Identifier: Apache-2.0
"""Modal Day-2 frugal runner: 16-vCPU P1 + bundled 1x H200 Day-2 waterfall."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

for _p in (str(Path(__file__).resolve().parent), "/opt/infra"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from modal_opti_bench import (
    GPU_IMAGE_MAP,
    HALO_BRANCH,
    HALO_PINNED_COMMIT,
    PERSISTENT_CACHE_ENV,
    VOLUME_NAME,
    _collect_hw_info,
    _ensure_halo_and_overlay,
)

DAY2_GPU_TIMEOUT_S = 1140  # Strict <= 1200s container cap
H200_HOURLY_USD = 4.54
CPU16_HOURLY_USD = 0.0000131 * 3600 * 16 + 0.00000222 * 3600 * 32

_DAY2_EXTRA_HOOKS: tuple[tuple[str, str], ...] = (
    (
        "halo/kernels/lowp/frozen_bank.py",
        "\n# wc-opti-day2-hook\nimport sys as _wc_sys2\nfrom wc_opti.day2_hooks import maybe_patch_frozen_bank_v2 as _wc_p_fb2\n_wc_p_fb2(_wc_sys2.modules[__name__])\n",
    ),
    (
        "halo/models/families/inkling2.py",
        "\n# wc-opti-day2-hook\nimport sys as _wc_sys2\nfrom wc_opti.day2_hooks import maybe_patch_inkling2_attnres as _wc_p_ar2\n_wc_p_ar2(_wc_sys2.modules[__name__])\n",
    ),
)

DAY2_STAGES_ENV: dict[str, dict[str, str]] = {
    "baseline_warm": {
        "HALO_OPT_GLU_SOFTCAP": "0",
        "HALO_OPT_GPTOSS_1GEMM": "0",
        "HALO_OPT_FROZEN_CACHE": "0",
        "HALO_OPT_FROZEN_V2": "0",
        "HALO_OPT_ARROW_TOK": "0",
        "HALO_OPT_FUSED_HEAD": "0",
        "HALO_OPT_TILED_ATTNRES": "0",
    },
    "day1_glu_head": {
        "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1",
        "HALO_OPT_FROZEN_CACHE": "0",
        "HALO_OPT_FROZEN_V2": "0",
        "HALO_OPT_ARROW_TOK": "0",
        "HALO_OPT_FUSED_HEAD": "1",
        "HALO_OPT_FUSED_HEAD_MIN_TOKENS": "4096",
        "HALO_OPT_TILED_ATTNRES": "0",
    },
    "day2_glu_head_p2a": {
        "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1",
        "HALO_OPT_FROZEN_CACHE": "0",
        "HALO_OPT_FROZEN_V2": "1",
        "HALO_OPT_FROZEN_V2_TIER1_MB": "24576",
        "HALO_OPT_FROZEN_V2_TIER0_SLOTS": "2",
        "HALO_OPT_ARROW_TOK": "0",
        "HALO_OPT_FUSED_HEAD": "1",
        "HALO_OPT_FUSED_HEAD_MIN_TOKENS": "4096",
        "HALO_OPT_TILED_ATTNRES": "0",
    },
    "day2_stacked": {
        "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1",
        "HALO_OPT_FROZEN_CACHE": "0",
        "HALO_OPT_FROZEN_V2": "1",
        "HALO_OPT_FROZEN_V2_TIER1_MB": "24576",
        "HALO_OPT_FROZEN_V2_TIER0_SLOTS": "2",
        "HALO_OPT_ARROW_TOK": "0",
        "HALO_OPT_FUSED_HEAD": "1",
        "HALO_OPT_FUSED_HEAD_MIN_TOKENS": "4096",
        "HALO_OPT_TILED_ATTNRES": "1",
        "HALO_OPT_ATTNRES_MIN_TOKENS": "0",
    },
}


def _install_day2_hooks(halo_dir: Path) -> None:
    _ensure_halo_and_overlay(halo_dir, HALO_BRANCH, HALO_PINNED_COMMIT)
    for rel_path, snippet in _DAY2_EXTRA_HOOKS:
        target = halo_dir / rel_path
        text = target.read_text(encoding="utf-8")
        if "# wc-opti-day2-hook" not in text:
            target.write_text(text.rstrip() + "\n" + snippet, encoding="utf-8")


def _run_remote_day2_h200(run_id: str, stage_pairs: list[tuple[str, str]], timeout_s: int, with_kernels: bool) -> dict[str, Any]:
    t_start = time.monotonic()
    os.environ.update(PERSISTENT_CACHE_ENV)
    halo_dir = Path("/vol/halo-src")
    _install_day2_hooks(halo_dir)
    sys.path.insert(0, str(halo_dir))
    sys.path.insert(0, "/opt/infra")

    from wc_opti.nvml_harness import NvmlTelemetryHarness

    hw = _collect_hw_info()
    kernel_waterfall: dict[str, Any] = {}
    if with_kernels:
        from modal_day2_suite import run_day2_gpu_kernel_waterfall
        kernel_waterfall = run_day2_gpu_kernel_waterfall(str(halo_dir))
        Path(f"/vol/runs/{run_id}-kernels.json").write_text(json.dumps(kernel_waterfall, indent=2) + "\n", encoding="utf-8")

    row = "inkling2-mini-sft-lora-1gpu"
    results = []
    stopped_early = False
    for pt, stage in stage_pairs:
        elapsed = time.monotonic() - t_start
        remaining = int(timeout_s - elapsed)
        min_need = 115 if pt.startswith("8192") else 75
        if remaining <= min_need:
            stopped_early = True
            results.append({"point": pt, "stage": stage, "skipped_timeout_guard": True, "remaining_s": remaining})
            continue
        pt_slug = pt.replace("x", "_")
        out_dir = f"/vol/runs/{run_id}/{pt_slug}/{stage}"
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        cmd = [
            "python3", "-B", "scripts/benchmarks/reference/compare.py",
            "measure", row, f"--out={out_dir}", "--root=/vol/ref-root", f"--point={pt}",
        ]
        env = {**os.environ, **PERSISTENT_CACHE_ENV, **DAY2_STAGES_ENV[stage]}
        nvml = NvmlTelemetryHarness(sample_hz=20.0)
        nvml.start()
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(cmd, cwd=str(halo_dir), env=env, timeout=max(remaining - 20, 30), capture_output=True, text=True, check=False)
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

        launch_log = Path(out_dir) / "launch.log"
        log_text = launch_log.read_text(encoding="utf-8", errors="replace") if launch_log.is_file() else ""
        latched_lines = [ln for ln in (log_text + "\n" + stdout_txt).splitlines() if "[wc-opti]" in ln][:20]

        entry: dict[str, Any] = {
            "point": pt,
            "stage": stage,
            "returncode": rc,
            "timed_out": timed_out,
            "wall_s": wall_s,
            "out_dir": out_dir,
            "wc_opti_log": latched_lines,
            "nvml": {
                "mean_watts": round(nv_rep.mean_watts, 2),
                "energy_joules": round(nv_rep.energy_joules, 2),
                "joules_per_step": round(nv_rep.joules_per_step, 3),
                "tokens_per_joule": round(nv_rep.tokens_per_joule, 3),
                "sample_count": nv_rep.sample_count,
                "backend": nv_rep.backend,
            },
            "stdout_tail": stdout_txt.splitlines()[-8:],
        }
        if rc != 0:
            entry["stderr_tail"] = stderr_txt.splitlines()[-20:]
            entry["launch_log_tail"] = log_text.splitlines()[-30:]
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
        results.append(entry)

    total_wall_s = round(time.monotonic() - t_start, 3)
    est_cost_usd = round((total_wall_s / 3600.0) * H200_HOURLY_USD, 4)
    report = {
        "schema": "wc-opti-day2-modal-h200/v1",
        "run_id": run_id,
        "gpu_spec": "H200",
        "hourly_rate_usd": H200_HOURLY_USD,
        "estimated_cost_usd": est_cost_usd,
        "row": row,
        "halo_pinned_commit": HALO_PINNED_COMMIT,
        "hardware": hw,
        "total_wall_s": total_wall_s,
        "stopped_early": stopped_early,
        "kernel_waterfall": kernel_waterfall,
        "stages": results,
    }
    Path(f"/vol/runs/{run_id}-waterfall.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

if modal is not None:
    _REPO_ROOT = Path(__file__).resolve().parents[1]
    app = modal.App("wc-opti-day2-bench")
    cache_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

    _hopper_img = (
        modal.Image.from_registry(GPU_IMAGE_MAP["H200"])
        .entrypoint([])
        .add_local_dir(str(_REPO_ROOT / "src" / "wc_opti"), remote_path="/opt/wc_opti", copy=False, ignore=["__pycache__", "*.pyc"])
        .add_local_dir(str(_REPO_ROOT / "infra"), remote_path="/opt/infra", copy=False, ignore=["__pycache__", "*.pyc"])
    )

    @app.function(image=_hopper_img, cpu=16, memory=32768, volumes={"/vol": cache_volume}, timeout=600)
    def run_cpu16_p1() -> dict[str, Any]:
        t0 = time.monotonic()
        os.environ.update(PERSISTENT_CACHE_ENV)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        halo_dir = Path("/vol/halo-src")
        _ensure_halo_and_overlay(halo_dir, HALO_BRANCH, HALO_PINNED_COMMIT)
        sys.path.insert(0, "/opt/infra")
        from modal_day2_suite import run_cpu16_p1_and_inspect

        rep = run_cpu16_p1_and_inspect(str(halo_dir))
        wall_s = round(time.monotonic() - t0, 3)
        rep["container_wall_s"] = wall_s
        rep["estimated_cost_usd"] = round((wall_s / 3600.0) * CPU16_HOURLY_USD, 4)
        Path("/vol/runs/day2-cpu16-p1.json").write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        cache_volume.commit()
        return rep

    @app.function(image=_hopper_img, gpu="H200", volumes={"/vol": cache_volume}, timeout=DAY2_GPU_TIMEOUT_S)
    def run_h200_day2(run_id: str, stage_pairs: list[tuple[str, str]], timeout_s: int, with_kernels: bool) -> dict[str, Any]:
        rep = _run_remote_day2_h200(run_id, stage_pairs, timeout_s, with_kernels)
        cache_volume.commit()
        return rep

    @app.local_entrypoint()
    def main(
        mode: str = "gpu",
        run_id: str = "day2-h200-r1",
        stages: str = "8192x1:baseline_warm,8192x1:day1_glu_head,8192x1:day2_glu_head_p2a,8192x1:day2_stacked,1024x1:baseline_warm,1024x1:day1_glu_head,1024x1:day2_stacked",
        timeout: int = DAY2_GPU_TIMEOUT_S,
        with_kernels: bool = True,
        out_json: str = "",
    ) -> None:
        if mode == "cpu16":
            rep = run_cpu16_p1.remote()
        elif mode == "gpu":
            pairs = [tuple(x.strip().split(":", 1)) for x in stages.split(",") if x.strip()]
            rep = run_h200_day2.remote(run_id, pairs, min(timeout, DAY2_GPU_TIMEOUT_S), with_kernels)
        else:
            raise SystemExit(f"Unsupported mode {mode!r}")
        payload = json.dumps(rep, indent=2, sort_keys=True) + "\n"
        if out_json:
            Path(out_json).write_text(payload, encoding="utf-8")
            print(f"Wrote {out_json} (wall_s={rep.get('total_wall_s', rep.get('container_wall_s'))}, est_usd={rep.get('estimated_cost_usd')})")
        else:
            print(payload)
