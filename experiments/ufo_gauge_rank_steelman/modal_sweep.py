#!/usr/bin/env python3
"""Ephemeral single-GPU Modal runner for EXP-UFO-GAUGE-RANK-STEELMAN.

Hard budget discipline:
  - Active Modal profile verified as `ahraz-arifuddin`
  - Single ephemeral GPU (`H100`, `timeout <= 900s`, strict cost cap `$5.00`)
  - Mandatory teardown verification (`modal container list` -> `ACTIVE_CONTAINERS=0`)
  - Zero bare `assert`s, zero hardcoded host paths
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import modal

STUDY_DIR = Path(__file__).resolve().parent
ENGINE_PATH = STUDY_DIR / "ufo_steelman_engine.py"
PREREG_PATH = STUDY_DIR / "PREREGISTRATION.json"
RAW_RESULTS_PATH = STUDY_DIR / "results" / "sweep_raw.json"
RECEIPT_PATH = STUDY_DIR / "MODAL_SPEND_RECEIPT.json"

H100_RATE_USD_PER_HR = 3.95
H100_CONSERVATIVE_USD_PER_HR = 4.50
HARD_CAP_USD = 5.00

app = modal.App("exp-ufo-gauge-rank-steelman")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch", "numpy")
    .add_local_file(str(ENGINE_PATH), remote_path="/root/ufo_steelman_engine.py")
)


def _require_ok(cond: bool, msg: str) -> None:
    if cond is not True:
        raise RuntimeError(msg)


@app.function(image=image, gpu="H100", timeout=180)
def run_modal_bench() -> str:
    sys.path.insert(0, "/root")
    import torch
    import ufo_steelman_engine as eng

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    gpu_name = str(torch.cuda.get_device_name(0))
    seeds = eng.SEEDS_ALL
    # Pre-warm data cache & CUDA once
    eng.build_data(seed=0)
    _ = torch.empty((1,), device=device)
    torch.cuda.synchronize()

    bench_steps = 500
    groups: list[tuple[str, list[Any], bool, bool]] = [
        (
            "inter_attn_6arms_bf16_eager",
            [
                eng.ArmSpec(f"ia_{i}", 0.0 if i >= 3 else 0.03, ("scheduled", "updates0", "updates1")[i % 3], "intercomponent", "attention", 5.0, bench_steps, 500)
                for i in range(6)
            ],
            False,
            True,
        ),
        (
            "inter_attn_6arms_bf16_compile",
            [
                eng.ArmSpec(f"iac_{i}", 0.0 if i >= 3 else 0.03, ("scheduled", "updates0", "updates1")[i % 3], "intercomponent", "attention", 5.0, bench_steps, 500)
                for i in range(6)
            ],
            True,
            True,
        ),
        (
            "intra_mlp_6arms_bf16_eager",
            [
                eng.ArmSpec(f"im_{i}", 0.0 if i >= 3 else 0.03, ("scheduled", "updates0", "updates1")[i % 3], "intracomponent", "mlp", 1.0, bench_steps, 500)
                for i in range(6)
            ],
            False,
            True,
        ),
        (
            "xt04_8arms_bf16_eager",
            [
                eng.ArmSpec(f"xt_{i}", 0.0, "scheduled", "intracomponent", "mlp", 1.0, bench_steps, 500, r_floor=(2, 4, 6, 10)[i % 4], lam_hinge=5.0 if i > 0 else 0.0, remainder_fix=True, wrong_sign_hinge=(i == 7))
                for i in range(8)
            ],
            False,
            True,
        ),
        (
            "svd_mlp_2arms_bf16_eager",
            [
                eng.ArmSpec("svd_0", 0.03, "svd_rank2", "svd", "mlp", 1.0, bench_steps, 500),
                eng.ArmSpec("svd_1", 0.0, "svd_rank2", "svd", "mlp", 1.0, bench_steps, 500),
            ],
            False,
            True,
        ),
    ]
    timings: dict[str, Any] = {}
    for gname, specs, use_comp, use_bf in groups:
        torch.cuda.synchronize()
        gt0 = time.perf_counter()
        out_list = eng.run_arm_group(specs, seeds=seeds, device=device, use_compile=use_comp, use_bf16=use_bf)
        torch.cuda.synchronize()
        dt = time.perf_counter() - gt0
        steady_ms = out_list[0]["steady_ms_per_step"]
        timings[gname] = {
            "num_arms": len(specs),
            "num_models": len(specs) * len(seeds),
            "elapsed_500_s": round(dt, 3),
            "steady_ms_per_step": steady_ms,
            "est_100k_s": round(steady_ms * 100.0, 2),
        }
        print(f"BENCH {gname}: {timings[gname]}", flush=True)
    total_s = time.perf_counter() - t0
    peak_vram_mib = round(torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0), 2)
    return json.dumps(
        {
            "gpu_name": gpu_name,
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "peak_vram_mib": peak_vram_mib,
            "total_gpu_s": round(total_s, 3),
            "timings": timings,
        },
        sort_keys=True,
    )


@app.function(image=image, gpu="H100", timeout=900)
def run_modal_sweep(prereg_json: str) -> str:
    sys.path.insert(0, "/root")
    import torch
    import ufo_steelman_engine as eng

    prereg_dict = json.loads(prereg_json)
    t_start = time.perf_counter()
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _tmp = torch.empty((1,), device=device)
    del _tmp
    torch.cuda.reset_peak_memory_stats(device)
    gpu_name = str(torch.cuda.get_device_name(0))
    seeds = tuple(prereg_dict["seeds"])
    use_compile = bool(prereg_dict.get("use_compile", False))
    use_bf16 = bool(prereg_dict.get("use_bf16", True))

    grouped: dict[str, list[Any]] = defaultdict(list)
    group_order: list[str] = []
    for arm_cfg in prereg_dict["arms"]:
        gid = str(arm_cfg["group_id"])
        if gid not in grouped:
            group_order.append(gid)
        grouped[gid].append(
            eng.ArmSpec(
                arm_id=arm_cfg["arm_id"],
                weight_decay=float(arm_cfg["weight_decay"]),
                treatment=str(arm_cfg["treatment"]),
                family=arm_cfg["family"],
                modality=arm_cfg["modality"],
                lam_ufo=float(arm_cfg["lam_ufo"]),
                max_steps=int(arm_cfg["max_steps"]),
                eval_every=int(arm_cfg["eval_every"]),
                r_floor=arm_cfg["r_floor"],
                lam_hinge=float(arm_cfg["lam_hinge"]),
                remainder_fix=bool(arm_cfg["remainder_fix"]),
                wrong_sign_hinge=bool(arm_cfg["wrong_sign_hinge"]),
                shuffle_train_labels=bool(arm_cfg["shuffle_train_labels"]),
            )
        )

    arms_by_id: dict[str, dict[str, Any]] = {}
    for g_idx, gid in enumerate(group_order, start=1):
        specs = grouped[gid]
        # Compile arm groups with max_steps >= 6000; 4k-step negative-control groups run eager BF16
        # to avoid torch.compile overhead exceeding short control runtimes (disclosed in report).
        grp_compile = use_compile and (max(sp.max_steps for sp in specs) >= 6000)
        torch.cuda.synchronize()
        res_list = eng.run_arm_group(specs, seeds=seeds, device=device, use_compile=grp_compile, use_bf16=use_bf16)
        torch.cuda.synchronize()
        elapsed_total = time.perf_counter() - t_start
        for res in res_list:
            arms_by_id[res["arm_id"]] = res
            g95 = sum(1 for sr in res["seeds"] if sr["grokked_95"])
            g99 = sum(1 for sr in res["seeds"] if sr["grokked_99"])
            print(
                f"[G{g_idx}/{len(group_order)}:{gid}] {res['arm_id']}: "
                f"grok95={g95}/{len(seeds)} grok99={g99}/{len(seeds)} "
                f"steps={res['steps_executed']} steady_ms={res['steady_ms_per_step']} "
                f"grp_s={res['group_elapsed_s']:.1f}s total_s={elapsed_total:.1f}s",
                flush=True,
            )

    arms_out = [arms_by_id[arm_cfg["arm_id"]] for arm_cfg in prereg_dict["arms"]]
    total_gpu_s = time.perf_counter() - t_start
    peak_vram_mib = round(torch.cuda.max_memory_allocated(0) / (1024.0 * 1024.0), 2)
    return json.dumps(
        {
            "schema": "ufo_steelman_sweep_raw.v1",
            "prereg_sha256": str(prereg_dict["_prereg_sha256"]),
            "gpu_name": gpu_name,
            "torch_version": str(torch.__version__),
            "cuda_version": str(torch.version.cuda),
            "seeds": list(seeds),
            "peak_vram_mib": peak_vram_mib,
            "total_gpu_s": round(total_gpu_s, 3),
            "arms": arms_out,
        },
        sort_keys=True,
    )


def _check_modal_profile() -> str:
    proc = subprocess.run(["modal", "profile", "current"], capture_output=True, text=True, check=True)
    profile = proc.stdout.strip()
    _require_ok(profile == "ahraz-arifuddin", f"Expected Modal profile ahraz-arifuddin, got {profile!r}")
    return profile


def _count_active_containers() -> tuple[int, str]:
    proc = subprocess.run(["modal", "container", "list", "--json"], capture_output=True, text=True, check=False)
    if proc.returncode == 0 and proc.stdout.strip().startswith("["):
        data = json.loads(proc.stdout)
        return len(data), proc.stdout.strip()
    proc2 = subprocess.run(["modal", "container", "list"], capture_output=True, text=True, check=True)
    lines = [ln for ln in proc2.stdout.splitlines() if "ta-" in ln]
    return len(lines), proc2.stdout.strip()


@app.local_entrypoint()
def main(mode: str = "bench", prior_bench_gpu_s: float = 0.0) -> None:
    profile = _check_modal_profile()
    if mode == "bench":
        res = json.loads(run_modal_bench.remote())
        print(json.dumps(res, indent=2, sort_keys=True))
        return

    _require_ok(mode == "sweep", f"Unknown mode: {mode}")
    _require_ok(PREREG_PATH.exists(), f"Missing {PREREG_PATH}")
    prereg_bytes = PREREG_PATH.read_bytes()
    prereg_sha = hashlib.sha256(prereg_bytes).hexdigest()
    prereg_dict = json.loads(prereg_bytes.decode("utf-8"))
    prereg_dict["_prereg_sha256"] = prereg_sha

    wall_t0 = time.perf_counter()
    sweep_res = json.loads(run_modal_sweep.remote(json.dumps(prereg_dict, sort_keys=True)))
    wall_s = time.perf_counter() - wall_t0

    RAW_RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RAW_RESULTS_PATH.write_text(json.dumps(sweep_res, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    time.sleep(3.0)
    active_cnt, _ = _count_active_containers()
    if active_cnt > 0:
        time.sleep(5.0)
        active_cnt, _ = _count_active_containers()

    total_gpu_s = float(sweep_res["total_gpu_s"]) + float(prior_bench_gpu_s)
    est_usd = round((total_gpu_s / 3600.0) * H100_RATE_USD_PER_HR, 4)
    cons_usd = round((total_gpu_s / 3600.0) * H100_CONSERVATIVE_USD_PER_HR, 4)
    receipt = {
        "schema": "modal_spend_receipt.v1",
        "modal_profile": profile,
        "gpu_type": "H100",
        "gpu_name": sweep_res["gpu_name"],
        "timeout_cap_s": 900,
        "hard_cap_usd": HARD_CAP_USD,
        "prior_bench_gpu_s": round(float(prior_bench_gpu_s), 3),
        "sweep_gpu_s": round(float(sweep_res["total_gpu_s"]), 3),
        "total_gpu_s": round(total_gpu_s, 3),
        "client_wall_s": round(wall_s, 3),
        "rate_usd_per_hr": H100_RATE_USD_PER_HR,
        "conservative_rate_usd_per_hr": H100_CONSERVATIVE_USD_PER_HR,
        "estimated_usd": est_usd,
        "conservative_usd": cons_usd,
        "within_hard_cap": (est_usd <= HARD_CAP_USD) and (cons_usd <= HARD_CAP_USD),
        "peak_vram_mib": sweep_res["peak_vram_mib"],
        "active_containers_post_teardown": active_cnt,
        "teardown_verified_zero": active_cnt == 0,
        "raw_results_sha256": hashlib.sha256(RAW_RESULTS_PATH.read_bytes()).hexdigest(),
        "prereg_sha256": prereg_sha,
    }
    RECEIPT_PATH.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, indent=2, sort_keys=True))
