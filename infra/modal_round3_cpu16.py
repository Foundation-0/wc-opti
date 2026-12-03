# SPDX-License-Identifier: Apache-2.0
"""Modal Round-03 CPU16 launcher: all 16 official *-cpu16 tracks + NVFP4 zero-GPU preflight."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

for _p in (str(Path(__file__).resolve().parent), "/opt/infra"):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from modal_day2_bench import CPU16_HOURLY_USD, _install_day2_hooks
from modal_opti_bench import GPU_IMAGE_MAP, PERSISTENT_CACHE_ENV, VOLUME_NAME

R3_CPU16_TIMEOUT_S = 240  # Ample headroom for ~85s all-16-track run (~$0.024)

_ROUND3_EXTRA_HOOKS: tuple[tuple[str, str], ...] = (
    (
        "halo/distributed/parallelism_config.py",
        "\n# wc-opti-r3-hook\nimport sys as _wc_sys3\nfrom wc_opti.round3_hooks import maybe_patch_ep1_frozen_nvfp4 as _wc_p_ep1\n_wc_p_ep1(_wc_sys3.modules[__name__])\n",
    ),
    (
        "halo/model_loading/parallel/loader.py",
        "\n# wc-opti-r3-hook\nimport sys as _wc_sys3\nimport halo.distributed.parallelism_config as _wc_pc3\nfrom wc_opti.round3_hooks import maybe_patch_ep1_frozen_nvfp4 as _wc_p_ep1\n_wc_p_ep1(_wc_pc3, _wc_sys3.modules[__name__])\n",
    ),
    (
        "halo/kernels/lowp/frozen_bank.py",
        "\n# wc-opti-r3-hook\nimport sys as _wc_sys3\nimport halo.kernels.lowp.dequant_triton as _wc_dq3\nfrom wc_opti.round3_hooks import maybe_patch_dequant_k128_standalone as _wc_p_k128\n_wc_p_k128(_wc_dq3, _wc_sys3.modules[__name__])\n",
    ),
    (
        "halo/data/preprocessed/tokenization.py",
        "\n# wc-opti-r3-hook\nimport sys as _wc_sys3\nfrom wc_opti.round3_hooks import maybe_patch_p1_tokenization as _wc_p_p1tok\n_wc_p_p1tok(_wc_sys3.modules[__name__])\n",
    ),
    (
        "halo/data/preprocessed/preparation.py",
        "\n# wc-opti-r3-hook\nimport sys as _wc_sys3\nimport halo.data.preprocessed.tokenization as _wc_tok3\nfrom wc_opti.round3_hooks import maybe_patch_p1_tokenization as _wc_p_p1tok\n_wc_p_p1tok(_wc_tok3, _wc_sys3.modules[__name__])\n",
    ),
)


def install_round3_hooks(halo_dir: Path) -> None:
    """Install Day-1 + Day-2 + Round-03 toggleable hooks (all OFF when HALO_OPT_*=0)."""
    _install_day2_hooks(halo_dir)
    for rel_path, snippet in _ROUND3_EXTRA_HOOKS:
        target = halo_dir / rel_path
        text = target.read_text(encoding="utf-8")
        if "# wc-opti-r3-hook" not in text:
            target.write_text(text.rstrip() + "\n" + snippet, encoding="utf-8")


try:
    import modal
except ImportError:  # pragma: no cover
    modal = None  # type: ignore[assignment]

if modal is not None:
    _REPO_ROOT = Path(__file__).resolve().parents[1]
    app = modal.App("wc-opti-round3-cpu16")
    cache_volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

    _img = (
        modal.Image.from_registry(GPU_IMAGE_MAP["H200"])
        .entrypoint([])
        .add_local_dir(str(_REPO_ROOT / "src" / "wc_opti"), remote_path="/opt/wc_opti", copy=False, ignore=["__pycache__", "*.pyc"])
        .add_local_dir(str(_REPO_ROOT / "infra"), remote_path="/opt/infra", copy=False, ignore=["__pycache__", "*.pyc"])
    )

    @app.function(image=_img, cpu=16, memory=32768, volumes={"/vol": cache_volume}, timeout=R3_CPU16_TIMEOUT_S)
    def run_cpu16_round3(run_id: str) -> dict[str, Any]:
        t0 = time.monotonic()
        deadline = t0 + (R3_CPU16_TIMEOUT_S - 10)
        os.environ.update(PERSISTENT_CACHE_ENV)
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        halo_dir = Path("/vol/halo-src")
        install_round3_hooks(halo_dir)
        sys.path.insert(0, "/opt/infra")
        sys.path.insert(0, "/opt")
        from modal_round3_cpu16_suite import run_round3_cpu16_all

        rep = run_round3_cpu16_all(str(halo_dir), deadline, commit_fn=cache_volume.commit)
        wall_s = round(time.monotonic() - t0, 3)
        rep["run_id"] = run_id
        rep["container_wall_s"] = wall_s
        rep["hourly_rate_usd"] = round(CPU16_HOURLY_USD, 4)
        rep["estimated_cost_usd"] = round((wall_s / 3600.0) * CPU16_HOURLY_USD, 4)
        out_p = Path(f"/vol/runs/{run_id}.json")
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        cache_volume.commit()
        return rep

    @app.local_entrypoint()
    def main(run_id: str = "round3-cpu16-r1", out_json: str = "") -> None:
        rep = run_cpu16_round3.remote(run_id)
        payload = json.dumps(rep, indent=2, sort_keys=True) + "\n"
        if out_json:
            Path(out_json).parent.mkdir(parents=True, exist_ok=True)
            Path(out_json).write_text(payload, encoding="utf-8")
            print(
                f"Wrote {out_json} (wall_s={rep.get('container_wall_s')}, est_usd={rep.get('estimated_cost_usd')}, "
                f"direct_exact={rep.get('direct_p1_all16', {}).get('summary', {}).get('all_pinned_1t_bit_exact')}, "
                f"geomean_1t={rep.get('direct_p1_all16', {}).get('summary', {}).get('geomean_pinned_1t_all16_x')})"
            )
        else:
            print(payload)
