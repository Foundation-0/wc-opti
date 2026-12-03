# SPDX-License-Identifier: Apache-2.0
"""Modal H100/H200/B200/B300 HALO v1.3.0 waterfall runner with persistent cache volume.

Usage (dry-run locally, zero GPU cost):
    PYTHONDONTWRITEBYTECODE=1 python3 -I -B infra/modal_opti_bench.py --dry-run --gpu H200

Usage (Modal cloud GPU — requires `modal token new` / active profile):
    modal run infra/modal_opti_bench.py --gpu H200 --row inkling2-mini-sft-lora-1gpu --timeout 600
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

HALO_REPO_URL = "https://github.com/whitecircle/halo.git"
HALO_BRANCH = "competition"
HALO_PINNED_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
FRUGAL_TIMEOUT_S = 600
MAX_RERUN_TIMEOUT_S = 1740  # Strict <30 min HALO rerun guard
VOLUME_NAME = "wc-opti-cache"

GPU_IMAGE_MAP: dict[str, str] = {
    "H100": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "H200": "public.ecr.aws/whitecircle/halo:hopper-1.3.0",
    "B200": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
    "B300": "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
}

WATERFALL_ENV: dict[str, dict[str, str]] = {
    "baseline": {
        "HALO_OPT_GLU_SOFTCAP": "0",
        "HALO_OPT_GPTOSS_1GEMM": "0",
        "HALO_OPT_FROZEN_CACHE": "0",
        "HALO_OPT_ARROW_TOK": "0",
    },
    "glu": {
        "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1",
        "HALO_OPT_FROZEN_CACHE": "0",
        "HALO_OPT_ARROW_TOK": "0",
    },
    "frozen_bank": {
        "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1",
        "HALO_OPT_FROZEN_CACHE": "1",
        "HALO_OPT_ARROW_TOK": "0",
    },
    "silitok": {
        "HALO_OPT_GLU_SOFTCAP": "0",
        "HALO_OPT_GPTOSS_1GEMM": "0",
        "HALO_OPT_FROZEN_CACHE": "0",
        "HALO_OPT_ARROW_TOK": "1",
    },
    "all": {
        "HALO_OPT_GLU_SOFTCAP": "1",
        "HALO_OPT_GPTOSS_1GEMM": "1",
        "HALO_OPT_FROZEN_CACHE": "1",
        "HALO_OPT_ARROW_TOK": "1",
    },
}

PERSISTENT_CACHE_ENV: dict[str, str] = {
    "HF_HOME": "/vol/hf",
    "HF_DATASETS_CACHE": "/vol/hf/datasets",
    "UV_CACHE_DIR": "/vol/uv",
    "TORCHINDUCTOR_CACHE_DIR": "/vol/inductor",
    "TRITON_CACHE_DIR": "/vol/triton",
    "HALO_SCRATCH": "/vol/scratch",
    "PYTHONDONTWRITEBYTECODE": "1",
}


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
) -> dict[str, Any]:
    """Validate flags and assemble a deterministic Modal + HALO compare.py plan."""
    if nproc < 1 or nproc > 8:
        raise ValueError(f"nproc must be in [1, 8], got {nproc}")
    if timeout_s <= 0 or timeout_s > MAX_RERUN_TIMEOUT_S:
        raise ValueError(f"timeout_s must be in (0, {MAX_RERUN_TIMEOUT_S}], got {timeout_s}")
    for stage in stages:
        if stage not in WATERFALL_ENV:
            raise ValueError(f"Unknown waterfall stage {stage!r}; choose from {sorted(WATERFALL_ENV)}")
    image_uri = resolve_image_uri(gpu)
    gpu_spec = f"{gpu.upper()}:{nproc}" if nproc > 1 else gpu.upper()
    stage_cmds = []
    for stage in stages:
        out_dir = f"/vol/runs/{run_id}/{stage}"
        cmd = [
            "python3",
            "-B",
            "scripts/benchmarks/reference/compare.py",
            "measure",
            row,
            f"--out={out_dir}",
            f"--root=/vol/ref-root",
        ]
        if points:
            cmd.append(f"--points={points}")
        stage_cmds.append(
            {
                "stage": stage,
                "env": {**PERSISTENT_CACHE_ENV, **WATERFALL_ENV[stage]},
                "command": cmd,
                "out_dir": out_dir,
            }
        )
    return {
        "schema": "wc-opti-modal-plan/v1",
        "halo_repo": HALO_REPO_URL,
        "halo_branch": HALO_BRANCH,
        "halo_pinned_commit": HALO_PINNED_COMMIT,
        "image_uri": image_uri,
        "gpu_spec": gpu_spec,
        "volume_name": VOLUME_NAME,
        "volume_mount": "/vol",
        "timeout_s": timeout_s,
        "frugal_default_s": FRUGAL_TIMEOUT_S,
        "max_rerun_s": MAX_RERUN_TIMEOUT_S,
        "row": row,
        "repeats": repeats,
        "report_to": "none",
        "stages": stage_cmds,
    }


def _run_remote_waterfall(plan: dict[str, Any]) -> dict[str, Any]:
    """Execute pinned HALO checkout + toggleable waterfall inside Modal container."""
    halo_dir = Path("/vol/halo-src")
    for sub in ("/vol/hf", "/vol/uv", "/vol/inductor", "/vol/triton", "/vol/scratch", "/vol/runs", "/vol/ref-root"):
        Path(sub).mkdir(parents=True, exist_ok=True)
    if not (halo_dir / ".git").exists():
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", plan["halo_branch"], plan["halo_repo"], str(halo_dir)],
            check=True,
        )
    subprocess.run(["git", "-C", str(halo_dir), "checkout", plan["halo_pinned_commit"]], check=True)
    results = []
    t_start = time.monotonic()
    for step in plan["stages"]:
        elapsed = time.monotonic() - t_start
        remaining = int(plan["timeout_s"] - elapsed)
        if remaining <= 30:
            raise TimeoutError(f"Stopped before stage {step['stage']} to preserve timeout_s={plan['timeout_s']}")
        env = {**os.environ, **step["env"]}
        Path(step["out_dir"]).mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        proc = subprocess.run(
            step["command"], cwd=str(halo_dir), env=env, timeout=remaining, capture_output=True, text=True, check=False
        )
        results.append(
            {
                "stage": step["stage"],
                "returncode": proc.returncode,
                "wall_s": round(time.monotonic() - t0, 3),
                "out_dir": step["out_dir"],
                "stdout_tail": proc.stdout.splitlines()[-5:],
            }
        )
    report = {
        "schema": "wc-opti-modal-result/v1",
        "gpu_spec": plan["gpu_spec"],
        "row": plan["row"],
        "halo_pinned_commit": plan["halo_pinned_commit"],
        "total_wall_s": round(time.monotonic() - t_start, 3),
        "stages": results,
    }
    report_path = Path(f"/vol/runs/{plan['row']}-waterfall.json")
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


try:
    import modal
except ImportError:  # pragma: no cover - dry-run on bare Python
    modal = None  # type: ignore[assignment]

if modal is not None:
    app = modal.App("wc-opti-halo-bench")
    cache_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
    _hopper_img = modal.Image.from_registry(GPU_IMAGE_MAP["H200"]).entrypoint([])
    _blackwell_img = modal.Image.from_registry(GPU_IMAGE_MAP["B200"]).entrypoint([])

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
    if modal is None:
        raise SystemExit("modal package not installed; run `modal run infra/modal_opti_bench.py ...` or pass --dry-run")
    fn_map = {"H100": run_h100_frugal, "H200": run_h200_frugal, "B200": run_b200_frugal}
    if args.gpu not in fn_map or args.nproc != 1:
        raise SystemExit("Use `modal run` with a matching single-GPU entrypoint or extend fn_map for multi-GPU.")
    with app.run():
        report = fn_map[args.gpu].remote(plan)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
