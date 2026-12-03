# SPDX-License-Identifier: Apache-2.0
"""Modal H100/H200/B200/B300 HALO v1.3.0 waterfall runner with persistent cache volume.

Usage (dry-run locally, zero GPU cost):
    PYTHONDONTWRITEBYTECODE=1 python3 -I -B infra/modal_opti_bench.py --dry-run --gpu H200

Usage (CPU-only cache warmup + HALO silitok check, zero GPU cost):
    modal run infra/modal_opti_bench.py --mode prep

Usage (Modal cloud GPU — hard <=600s timeout guard):
    modal run infra/modal_opti_bench.py --mode gpu --gpu H200 --row inkling2-mini-sft-lora-1gpu --points 1024x1,8192x1 --stages baseline,glu,all
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HALO_REPO_URL = "https://github.com/whitecircle/halo.git"
HALO_BRANCH = "competition"
HALO_PINNED_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
INKLING2_MINI_REPO = "thinkingmachines/Inkling-2-Mini"
INKLING2_MINI_REV = "fcd43a4241eb71e9f56f5f4d4bb125438cc613d9"
FRUGAL_TIMEOUT_S = 600
MAX_RERUN_TIMEOUT_S = 1740  # Strict <30 min HALO rerun guard
VOLUME_NAME = "wc-opti-cache"

GPU_IMAGE_MAP: dict[str, str] = {
    "H100": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "H200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "B200": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    "B300": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
}

GPU_HOURLY_USD: dict[str, float] = {
    "H100": 3.95,
    "H200": 4.54,
    "B200": 6.25,
    "B300": 8.00,
}

WATERFALL_ENV: dict[str, dict[str, str]] = {
    "baseline": {
        "HALO_OPT_GLU_SOFTCAP": "0",
        "HALO_OPT_GPTOSS_1GEMM": "0",
        "HALO_OPT_FROZEN_CACHE": "0",
        "HALO_OPT_ARROW_TOK": "0",
        "HALO_OPT_FUSED_HEAD": "0",
    },
    "baseline_warm": {
        "HALO_OPT_GLU_SOFTCAP": "0",
        "HALO_OPT_GPTOSS_1GEMM": "0",
        "HALO_OPT_FROZEN_CACHE": "0",
        "HALO_OPT_ARROW_TOK": "0",
        "HALO_OPT_FUSED_HEAD": "0",
    },
    "glu": {
        "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1",
        "HALO_OPT_FROZEN_CACHE": "0",
        "HALO_OPT_ARROW_TOK": "0",
        "HALO_OPT_FUSED_HEAD": "0",
    },
    "frozen_bank": {
        "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1",
        "HALO_OPT_FROZEN_CACHE": "1",
        "HALO_OPT_ARROW_TOK": "0",
        "HALO_OPT_FUSED_HEAD": "0",
    },
    "silitok": {
        "HALO_OPT_GLU_SOFTCAP": "0",
        "HALO_OPT_GPTOSS_1GEMM": "0",
        "HALO_OPT_FROZEN_CACHE": "0",
        "HALO_OPT_ARROW_TOK": "1",
        "HALO_OPT_FUSED_HEAD": "0",
    },
    "fused_head": {
        "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1",
        "HALO_OPT_FROZEN_CACHE": "0",
        "HALO_OPT_ARROW_TOK": "0",
        "HALO_OPT_FUSED_HEAD": "1",
    },
    "all": {
        "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1",
        "HALO_OPT_FROZEN_CACHE": "1",
        "HALO_OPT_ARROW_TOK": "1",
        "HALO_OPT_FUSED_HEAD": "1",
    },
}

PERSISTENT_CACHE_ENV: dict[str, str] = {
    "HF_HOME": "/vol/hf",
    "HF_DATASETS_CACHE": "/vol/hf/datasets",
    "UV_CACHE_DIR": "/vol/uv",
    "TORCHINDUCTOR_CACHE_DIR": "/vol/inductor",
    "TRITON_CACHE_DIR": "/vol/triton",
    "HALO_SCRATCH": "/vol/scratch",
    "HALO_DATA_ROOT": "/vol/ref-root",
    "PYTHONDONTWRITEBYTECODE": "1",
}

_HALO_HOOKS: tuple[tuple[str, str], ...] = (
    (
        "halo/distributed/expert_parallel/families/inkling2.py",
        "\n# wc-opti-hook\nfrom wc_opti.halo_overlay import maybe_patch_inkling2 as _wc_p_ink\n_wc_p_ink(EPInkling2MoELayer)\n",
    ),
    (
        "halo/distributed/expert_parallel/families/gpt_oss.py",
        "\n# wc-opti-hook\nfrom wc_opti.halo_overlay import maybe_patch_gptoss as _wc_p_gpt\n_wc_p_gpt(EPGptOssMoELayer)\n",
    ),
    (
        "halo/kernels/lowp/frozen_bank.py",
        "\n# wc-opti-hook\nimport sys as _wc_sys\nfrom wc_opti.halo_overlay import maybe_patch_frozen_bank as _wc_p_fb\n_wc_p_fb(_wc_sys.modules[__name__])\n",
    ),
    (
        "halo/data/pipeline/coordinated_map.py",
        "\n# wc-opti-hook\nfrom wc_opti.halo_overlay import maybe_patch_coordinated_map as _wc_p_cm\n_wc_p_cm(_TRL_PACKERS)\n",
    ),
    (
        "halo/models/families/inkling2.py",
        "\n# wc-opti-hook\nfrom wc_opti.fused_head import maybe_patch_inkling2_head as _wc_p_head\n_wc_p_head(getattr(inkling2_modeling, 'Inkling2ForConditionalGeneration', None), getattr(inkling2_loop_modeling, 'Inkling2LoopForConditionalGeneration', None))\n",
    ),
)


def resolve_image_uri(gpu: str) -> str:
    key = gpu.strip().upper()
    if key not in GPU_IMAGE_MAP:
        raise ValueError(f"Unsupported HALO GPU SKU {gpu!r}; choose from {sorted(GPU_IMAGE_MAP)}")
    return GPU_IMAGE_MAP[key]


def build_waterfall_plan(
    *,
    gpu: str,
    nproc: int,
    row: str,
    stages: list[str],
    points: str,
    repeats: int,
    timeout_s: int,
    run_id: str,
    with_kernel_suite: bool = True,
) -> dict[str, Any]:
    """Validate flags and assemble a deterministic Modal + HALO compare.py plan."""
    if nproc < 1 or nproc > 8:
        raise ValueError(f"nproc must be in [1, 8], got {nproc}")
    if timeout_s <= 0 or timeout_s > MAX_RERUN_TIMEOUT_S:
        raise ValueError(f"timeout_s must be in (0, {MAX_RERUN_TIMEOUT_S}], got {timeout_s}")
    image_uri = resolve_image_uri(gpu)
    gpu_upper = gpu.strip().upper()
    gpu_spec = f"{gpu_upper}:{nproc}" if nproc > 1 else gpu_upper
    point_list = [p.strip() for p in points.split(",") if p.strip()] or [""]
    pairs: list[tuple[str, str]] = []
    if stages and all(":" in s for s in stages):
        for spec in stages:
            pt, st = [x.strip() for x in spec.split(":", 1)]
            if st not in WATERFALL_ENV:
                raise ValueError(f"Unknown waterfall stage {st!r}; choose from {sorted(WATERFALL_ENV)}")
            pairs.append((pt, st))
    else:
        for stage in stages:
            if stage not in WATERFALL_ENV:
                raise ValueError(f"Unknown waterfall stage {stage!r}; choose from {sorted(WATERFALL_ENV)}")
        for pt in point_list:
            for stage in stages:
                pairs.append((pt, stage))
    stage_cmds = []
    for pt, stage in pairs:
        pt_slug = pt.replace("x", "_") if pt else "sample"
        out_dir = f"/vol/runs/{run_id}/{pt_slug}/{stage}"
        cmd = [
            "python3",
            "-B",
            "scripts/benchmarks/reference/compare.py",
            "measure",
            row,
            f"--out={out_dir}",
            "--root=/vol/ref-root",
        ]
        if pt:
            cmd.append(f"--point={pt}")
        stage_cmds.append(
            {
                "point": pt,
                "stage": stage,
                "env": {**PERSISTENT_CACHE_ENV, **WATERFALL_ENV[stage]},
                "command": cmd,
                "out_dir": out_dir,
            }
        )
    return {
        "schema": "wc-opti-modal-plan/v2",
        "halo_repo": HALO_REPO_URL,
        "halo_branch": HALO_BRANCH,
        "halo_pinned_commit": HALO_PINNED_COMMIT,
        "image_uri": image_uri,
        "gpu_sku": gpu_upper,
        "gpu_spec": gpu_spec,
        "hourly_rate_usd": GPU_HOURLY_USD.get(gpu_upper, 0.0) * nproc,
        "volume_name": VOLUME_NAME,
        "volume_mount": "/vol",
        "timeout_s": timeout_s,
        "frugal_default_s": FRUGAL_TIMEOUT_S,
        "max_rerun_s": MAX_RERUN_TIMEOUT_S,
        "row": row,
        "points": point_list,
        "repeats": repeats,
        "run_id": run_id,
        "with_kernel_suite": bool(with_kernel_suite),
        "report_to": "none",
        "stages": stage_cmds,
    }


def _ensure_halo_and_overlay(halo_dir: Path, halo_branch: str, halo_commit: str) -> None:
    """Clone pinned HALO checkout once, sync wc_opti package, and install toggleable 2-line hooks."""
    for sub in ("/vol/hf", "/vol/hf/datasets", "/vol/uv", "/vol/inductor", "/vol/triton", "/vol/scratch", "/vol/runs", "/vol/ref-root"):
        Path(sub).mkdir(parents=True, exist_ok=True)
    if not (halo_dir / ".git").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", halo_branch, HALO_REPO_URL, str(halo_dir)],
            check=True,
        )
    subprocess.run(["git", "-C", str(halo_dir), "checkout", "--", "halo"], check=False)
    subprocess.run(["git", "-C", str(halo_dir), "checkout", halo_commit], check=True)
    src_pkg = Path("/opt/wc_opti")
    dst_pkg = halo_dir / "wc_opti"
    if src_pkg.is_dir():
        if dst_pkg.exists():
            shutil.rmtree(dst_pkg)
        shutil.copytree(src_pkg, dst_pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    for rel_path, snippet in _HALO_HOOKS:
        target = halo_dir / rel_path
        text = target.read_text(encoding="utf-8")
        if "# wc-opti-hook" not in text:
            target.write_text(text.rstrip() + "\n" + snippet, encoding="utf-8")


def _run_remote_prep(row: str, seqs: list[int]) -> dict[str, Any]:
    """CPU-only cache warmup: HALO checkout, HF Inkling-2-Mini weights, canonical data, & silitok check."""
    t0 = time.monotonic()
    os.environ.update(PERSISTENT_CACHE_ENV)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    halo_dir = Path("/vol/halo-src")
    _ensure_halo_and_overlay(halo_dir, HALO_BRANCH, HALO_PINNED_COMMIT)

    from huggingface_hub import snapshot_download

    t_dl = time.monotonic()
    model_dir = snapshot_download(INKLING2_MINI_REPO, revision=INKLING2_MINI_REV)
    dl_s = round(time.monotonic() - t_dl, 2)

    t_data = time.monotonic()
    data_cmd = [
        "python3", "-B", "scripts/benchmarks/reference/compare.py", "data", row, "--root=/vol/ref-root",
        *[f"--seq={s}" for s in seqs],
    ]
    data_env = {**os.environ, **PERSISTENT_CACHE_ENV, **WATERFALL_ENV["baseline"], "CUDA_VISIBLE_DEVICES": ""}
    data_proc = subprocess.run(data_cmd, cwd=str(halo_dir), env=data_env, capture_output=True, text=True, check=False)
    data_s = round(time.monotonic() - t_data, 2)

    sys.path.insert(0, "/opt/infra")
    from modal_kernel_suite import run_cpu_prep_checks

    cpu_checks = run_cpu_prep_checks(str(halo_dir))
    return {
        "schema": "wc-opti-modal-prep/v1",
        "halo_pinned_commit": HALO_PINNED_COMMIT,
        "model_dir": model_dir,
        "model_download_s": dl_s,
        "data_build_s": data_s,
        "data_returncode": data_proc.returncode,
        "data_stdout_tail": data_proc.stdout.splitlines()[-10:],
        "data_stderr_tail": data_proc.stderr.splitlines()[-10:],
        "cpu_checks": cpu_checks,
        "total_wall_s": round(time.monotonic() - t0, 2),
    }


def _collect_hw_info() -> dict[str, Any]:
    import torch
    import triton

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,power.limit", "--format=csv,noheader"],
        capture_output=True, text=True, check=False,
    )
    return {
        "gpu_name": str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "none",
        "cuda_capability": list(torch.cuda.get_device_capability(0)) if torch.cuda.is_available() else [],
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "triton": str(triton.__version__),
        "nvidia_smi": smi.stdout.strip(),
    }


def _run_remote_waterfall(plan: dict[str, Any]) -> dict[str, Any]:
    """Execute pinned HALO v1.3.0 GPU waterfall + live CUDA kernel suite with 20 Hz NVML telemetry."""
    t_start = time.monotonic()
    os.environ.update(PERSISTENT_CACHE_ENV)
    halo_dir = Path("/vol/halo-src")
    _ensure_halo_and_overlay(halo_dir, plan["halo_branch"], plan["halo_pinned_commit"])
    sys.path.insert(0, str(halo_dir))
    sys.path.insert(0, "/opt/infra")

    from wc_opti.nvml_harness import NvmlTelemetryHarness

    hw = _collect_hw_info()
    kernel_suite: dict[str, Any] = {}
    if plan.get("with_kernel_suite", True):
        from modal_kernel_suite import run_gpu_kernel_ablations
        t_k = time.monotonic()
        kernel_suite = run_gpu_kernel_ablations(str(halo_dir))
        kernel_suite["wall_s"] = round(time.monotonic() - t_k, 2)
        Path(f"/vol/runs/{plan['run_id']}-kernel-suite.json").write_text(json.dumps(kernel_suite, indent=2) + "\n", encoding="utf-8")

    results = []
    stopped_early = False
    for step in plan["stages"]:
        elapsed = time.monotonic() - t_start
        remaining = int(plan["timeout_s"] - elapsed)
        min_need = 115 if step["point"].startswith("8192") else 80
        if remaining <= min_need:
            stopped_early = True
            results.append({"point": step["point"], "stage": step["stage"], "skipped_timeout_guard": True, "remaining_s": remaining})
            continue
        env = {**os.environ, **step["env"]}
        out_path = Path(step["out_dir"])
        out_path.mkdir(parents=True, exist_ok=True)
        nvml = NvmlTelemetryHarness(sample_hz=20.0)
        nvml.start()
        t0 = time.monotonic()
        timed_out = False
        try:
            proc = subprocess.run(
                step["command"], cwd=str(halo_dir), env=env, timeout=max(remaining - 20, 30), capture_output=True, text=True, check=False
            )
            rc, stdout_txt, stderr_txt = proc.returncode, proc.stdout, proc.stderr
        except subprocess.TimeoutExpired as exc:
            timed_out, rc = True, -1
            stdout_txt = exc.stdout.decode(errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            stderr_txt = exc.stderr.decode(errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        wall_s = round(time.monotonic() - t0, 3)

        rec_file = out_path / "recording.json"
        rec: dict[str, Any] = json.loads(rec_file.read_text(encoding="utf-8")) if rec_file.is_file() else {}
        n_steps = max(int(rec.get("num_steps", 1)), 1)
        tot_tok = sum(rec.get("tokens_per_step_list", []))
        nv_rep = nvml.stop(steps=n_steps, total_tokens=tot_tok)

        launch_log = out_path / "launch.log"
        log_text = launch_log.read_text(encoding="utf-8", errors="replace") if launch_log.is_file() else ""
        latched_lines = [ln for ln in log_text.splitlines() if "[wc-opti]" in ln][:5]

        entry: dict[str, Any] = {
            "point": step["point"],
            "stage": step["stage"],
            "returncode": rc,
            "timed_out": timed_out,
            "wall_s": wall_s,
            "out_dir": step["out_dir"],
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
            entry["stderr_tail"] = stderr_txt.splitlines()[-15:]
            entry["launch_log_tail"] = log_text.splitlines()[-25:]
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
    est_cost_usd = round((total_wall_s / 3600.0) * float(plan.get("hourly_rate_usd", 0.0)), 4)
    report = {
        "schema": "wc-opti-modal-result/v2",
        "run_id": plan["run_id"],
        "gpu_spec": plan["gpu_spec"],
        "hourly_rate_usd": plan.get("hourly_rate_usd", 0.0),
        "estimated_cost_usd": est_cost_usd,
        "row": plan["row"],
        "halo_pinned_commit": plan["halo_pinned_commit"],
        "hardware": hw,
        "total_wall_s": total_wall_s,
        "stopped_early": stopped_early,
        "kernel_suite": kernel_suite,
        "stages": results,
    }
    report_path = Path(f"/vol/runs/{plan['run_id']}-{plan['row']}-waterfall.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


try:
    import modal
except ImportError:  # pragma: no cover - dry-run on bare Python
    modal = None  # type: ignore[assignment]

if modal is not None:
    _REPO_ROOT = Path(__file__).resolve().parents[1]
    app = modal.App("wc-opti-halo-bench")
    cache_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

    def _with_local_code(img: Any) -> Any:
        return (
            img.entrypoint([])
            .add_local_dir(str(_REPO_ROOT / "src" / "wc_opti"), remote_path="/opt/wc_opti", copy=False, ignore=["__pycache__", "*.pyc"])
            .add_local_dir(str(_REPO_ROOT / "infra"), remote_path="/opt/infra", copy=False, ignore=["__pycache__", "*.pyc"])
        )

    _hopper_img = _with_local_code(modal.Image.from_registry(GPU_IMAGE_MAP["H200"]))
    _blackwell_img = _with_local_code(modal.Image.from_registry(GPU_IMAGE_MAP["B200"]))

    @app.function(image=_hopper_img, cpu=8, memory=16384, volumes={"/vol": cache_volume}, timeout=FRUGAL_TIMEOUT_S)
    def prep_cpu_cache(row: str, seqs: list[int], check_only: bool = False) -> dict[str, Any]:
        if check_only:
            os.environ.update(PERSISTENT_CACHE_ENV)
            os.environ["CUDA_VISIBLE_DEVICES"] = ""
            halo_dir = Path("/vol/halo-src")
            _ensure_halo_and_overlay(halo_dir, HALO_BRANCH, HALO_PINNED_COMMIT)
            sys.path.insert(0, "/opt/infra")
            from modal_kernel_suite import run_cpu_prep_checks
            out = {"schema": "wc-opti-modal-check/v1", "cpu_checks": run_cpu_prep_checks(str(halo_dir))}
            cache_volume.commit()
            return out
        out = _run_remote_prep(row, seqs)
        cache_volume.commit()
        return out

    @app.function(image=_hopper_img, gpu="H200", volumes={"/vol": cache_volume}, timeout=FRUGAL_TIMEOUT_S)
    def run_h200_frugal(plan: dict[str, Any]) -> dict[str, Any]:
        out = _run_remote_waterfall(plan)
        cache_volume.commit()
        return out

    @app.function(image=_hopper_img, gpu="H100", volumes={"/vol": cache_volume}, timeout=FRUGAL_TIMEOUT_S)
    def run_h100_frugal(plan: dict[str, Any]) -> dict[str, Any]:
        out = _run_remote_waterfall(plan)
        cache_volume.commit()
        return out

    @app.function(image=_blackwell_img, gpu="B200", volumes={"/vol": cache_volume}, timeout=FRUGAL_TIMEOUT_S)
    def run_b200_frugal(plan: dict[str, Any]) -> dict[str, Any]:
        out = _run_remote_waterfall(plan)
        cache_volume.commit()
        return out

    @app.local_entrypoint()
    def modal_main(
        mode: str = "gpu",
        gpu: str = "H200",
        row: str = "inkling2-mini-sft-lora-1gpu",
        stages: str = "baseline,glu,all",
        points: str = "1024x1,8192x1",
        seqs: str = "1024,4096,8192",
        timeout: int = FRUGAL_TIMEOUT_S,
        run_id: str = "day1-h200",
        with_kernel_suite: bool = True,
        out_json: str = "",
    ) -> None:
        if mode in ("prep", "check"):
            seq_list = [int(s.strip()) for s in seqs.split(",") if s.strip()]
            report = prep_cpu_cache.remote(row, seq_list, check_only=(mode == "check"))
        elif mode == "gpu":
            stage_list = [s.strip() for s in stages.split(",") if s.strip()]
            plan = build_waterfall_plan(
                gpu=gpu, nproc=1, row=row, stages=stage_list, points=points, repeats=1,
                timeout_s=timeout, run_id=run_id, with_kernel_suite=with_kernel_suite,
            )
            fn_map = {"H100": run_h100_frugal, "H200": run_h200_frugal, "B200": run_b200_frugal}
            report = fn_map[gpu.strip().upper()].remote(plan)
        else:
            raise SystemExit(f"Unknown mode {mode!r}; use 'prep' or 'gpu'")
        payload = json.dumps(report, indent=2, sort_keys=True) + "\n"
        if out_json:
            Path(out_json).write_text(payload, encoding="utf-8")
            print(f"Wrote report to {out_json} (total_wall_s={report.get('total_wall_s')})")
        else:
            print(payload)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Modal HALO v1.3.0 wc-opti waterfall harness.")
    parser.add_argument("--gpu", default="H200", choices=sorted(GPU_IMAGE_MAP))
    parser.add_argument("--nproc", type=int, default=1)
    parser.add_argument("--row", default="inkling2-mini-sft-lora-1gpu")
    parser.add_argument("--stages", default="baseline,glu,frozen_bank,silitok,all")
    parser.add_argument("--points", default="1024x1")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=int, default=FRUGAL_TIMEOUT_S)
    parser.add_argument("--run-id", default="day1-smoke")
    parser.add_argument("--dry-run", action="store_true", help="Print validated plan JSON without invoking Modal.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    plan = build_waterfall_plan(
        gpu=args.gpu,
        nproc=args.nproc,
        row=args.row,
        stages=stages,
        points=args.points,
        repeats=args.repeats,
        timeout_s=args.timeout,
        run_id=args.run_id,
    )
    if args.dry_run:
        print(json.dumps(plan, indent=2, sort_keys=True))
        return 0
    raise SystemExit("Run via `modal run infra/modal_opti_bench.py --mode prep|gpu ...` or pass --dry-run")


if __name__ == "__main__":
    raise SystemExit(main())
