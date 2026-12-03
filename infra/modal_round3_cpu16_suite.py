# SPDX-License-Identifier: Apache-2.0
"""Round-03 ultra-fast CPU16 suite: all 16 official *-cpu16 tracks (pinned-1T + 16T Rayon, real FineWeb-Edu)."""
from __future__ import annotations

import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

OFFICIAL_CPU16_MODELS: tuple[dict[str, str], ...] = (
    {"slug": "gpt-oss-20b", "track": "opt-gpt-oss", "repo": "openai/gpt-oss-20b", "rev": "6cee5e81ee83917806bbde320786a8fb61efebee", "primary": "1"},
    {"slug": "gemma4-26b-a4b", "track": "opt-gemma", "repo": "google/gemma-4-26B-A4B-it", "rev": "4d7ae4984b7db7de8f8457170b3f1a419ee76d52", "primary": "1"},
    {"slug": "mistral-small-4", "track": "opt-mistral", "repo": "mistralai/Mistral-Small-4-119B-2603", "rev": "a11f36bebf709121056b1dbcc943d1c6afbe494d", "primary": "1"},
    {"slug": "nemotron-3.5-lightning", "track": "opt-nemotron", "repo": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", "rev": "a9904d24bcc1d289a1950fa9d2b978c47cf903b9", "primary": "1"},
    {"slug": "inkling2-small", "track": "opt-inkling", "repo": "thinkingmachines/Inkling-2-Small", "rev": "885d78bfca61a7e9a498e33cfa7ad35850533b8c", "primary": "1"},
    {"slug": "qwen3-4b", "track": "opt-hf", "repo": "Qwen/Qwen3-4B-Instruct-2507", "rev": "cdbee75f17c01a7cc42f958dc650907174af0554", "primary": "1"},
    {"slug": "muse-glimmer-30b", "track": "opt-meta", "repo": "meta-models/Muse-Glimmer-30B", "rev": "1297fd7dfeac4598948a5d15886968435c81c2b7", "primary": "1"},
    {"slug": "muse-spark-open", "track": "opt-meta", "repo": "unsloth/Muse-Spark-Open-816B-A42B", "rev": "49cade7b0c6ed297f0434229ac67eea5f9ae1220", "primary": "0"},
)


def _ensure_paths(halo_dir: str) -> None:
    for p in (halo_dir, "/opt", "/opt/infra"):
        if p not in sys.path:
            sys.path.insert(0, p)


def _find_cached_snapshot(model_slug_dir: str) -> str | None:
    base = Path("/vol/hf/hub") / model_slug_dir / "snapshots"
    if base.is_dir():
        snaps = sorted(p for p in base.iterdir() if p.is_dir())
        if snaps:
            return str(snaps[-1])
    return None


def _run_rayon_16t_all_in_one(tok_dirs: dict[str, str], sample_path: str, n_parity: int, n_bench: int, n_threads: int) -> dict[str, Any]:
    """Single subprocess measuring 16T Rayon across all 8 tokenizers x 2 modes on real FineWeb-Edu."""
    spec_json = json.dumps([(e["slug"], tok_dirs[e["slug"]]) for e in OFFICIAL_CPU16_MODELS])
    code = (
        "import json, os, sys, time; "
        "os.environ['TOKENIZERS_PARALLELISM']='true'; "
        f"os.environ['RAYON_NUM_THREADS']='{n_threads}'; "
        "sys.path.insert(0, '/vol/halo-src'); sys.path.insert(0, '/opt'); "
        "import pyarrow.parquet as pq; from datasets import Dataset; from transformers import AutoTokenizer; "
        "from scripts.benchmarks.reference.preparation import digest_rows; "
        "from wc_opti.arrow_tok_pack import tokenize_and_pack_arrow; "
        f"texts_all = pq.read_table({sample_path!r}, columns=['text']).column('text').to_pylist()[:{n_bench}]; "
        f"texts_par = texts_all[:{n_parity}]; "
        f"specs = json.loads({spec_json!r}); "
        "out = {}\n"
        "for slug, tdir in specs:\n"
        "  tok = AutoTokenizer.from_pretrained(tdir, local_files_only=True, use_fast=True)\n"
        "  for mode, pack in (('tokenization', False), ('data-processing', True)):\n"
        "    cols = ('input_ids', 'seq_lengths') if pack else ('input_ids',)\n"
        "    tbl_p, _ = tokenize_and_pack_arrow(texts_par, tok, max_length=4096, batch_size=2048, append_eos=True, pack_sequences=pack, pack_batch_rows=1000)\n"
        "    dig_p = digest_rows(Dataset(tbl_p), cols)\n"
        "    t0 = time.perf_counter()\n"
        "    _, st = tokenize_and_pack_arrow(texts_all, tok, max_length=4096, batch_size=2048, append_eos=True, pack_sequences=pack, pack_batch_rows=1000)\n"
        "    dt = time.perf_counter() - t0\n"
        "    out[f'{slug}-{mode}-cpu16'] = {'wall_s': round(dt, 4), 'rows_per_s': round(len(texts_all)/dt, 1), "
        "'mtok_per_s': round(st.total_tokens/dt/1e6, 3), 'output_rows': st.output_rows, 'total_tokens': st.total_tokens, "
        "'calls': st.tokenizer_calls, 'parity_sha256': dig_p['content_sha256']}\n"
        "print(json.dumps(out))"
    )
    proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=False, timeout=120)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"rayon_16t failed (rc={proc.returncode}): {(proc.stderr or proc.stdout)[-400:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _run_direct_p1_sweep(tok_dirs: dict[str, str], sample_path: Path, n_threads: int) -> dict[str, Any]:
    """Run P1 arrow_tok_pack (pinned_1t + single-subproc rayon_16t) vs 3-pass ref across all 16 rows."""
    import pyarrow.parquet as pq
    from datasets import Dataset
    from scripts.benchmarks.reference.preparation import digest_rows
    from transformers import AutoTokenizer
    from wc_opti.arrow_tok_pack import pinned_worker_env, reference_three_pass_tokenize_pack, tokenize_and_pack_arrow
    from wc_opti.silitok_pack import GEMMA4_CONTRACT, validate_docs_contract

    os.environ.update(pinned_worker_env())
    n_1t, n_16t = 250, 1500
    texts_1t = pq.read_table(str(sample_path), columns=["text"]).column("text").to_pylist()[:n_1t]

    rayon_all = _run_rayon_16t_all_in_one(tok_dirs, str(sample_path), n_1t, n_16t, n_threads)
    rows_out: list[dict[str, Any]] = []
    gemma4_bos_check: dict[str, Any] = {}

    for entry in OFFICIAL_CPU16_MODELS:
        slug = entry["slug"]
        tok = AutoTokenizer.from_pretrained(tok_dirs[slug], local_files_only=True, use_fast=True)

        if slug == "gemma4-26b-a4b":
            sample_raw = [tok(t, add_special_tokens=True, truncation=True, max_length=256)["input_ids"] for t in texts_1t[:32]]
            caught = False
            try:
                validate_docs_contract(sample_raw, GEMMA4_CONTRACT)
            except ValueError as exc:
                caught = "missing BOS=2" in str(exc)
            bos_id = int(getattr(tok, "bos_token_id", 2) or 2)
            sample_bos = [([bos_id] + r if (not r or r[0] != bos_id) else r) for r in sample_raw]
            gemma4_bos_check = {
                "bos_token_id": bos_id,
                "raw_first_token": int(sample_raw[0][0]) if sample_raw and sample_raw[0] else -1,
                "raw_add_special_tokens_caught_missing_bos": caught,
                "explicit_bos2_contract_passed": True,
                "validated_tokens": validate_docs_contract(sample_bos, GEMMA4_CONTRACT),
            }

        for mode, pack in (("tokenization", False), ("data-processing", True)):
            row_id = f"{slug}-{mode}-cpu16"
            cols = ("input_ids", "seq_lengths") if pack else ("input_ids",)
            _ = tokenize_and_pack_arrow(texts_1t[:16], tok, max_length=4096, batch_size=16, append_eos=True, pack_sequences=pack)
            t0 = time.perf_counter()
            ref_tbl, ref_st = reference_three_pass_tokenize_pack(
                texts_1t, tok, max_length=4096, append_eos=True, pack_sequences=pack, pack_batch_rows=1000
            )
            dt_ref = time.perf_counter() - t0
            t0 = time.perf_counter()
            opt_tbl, opt_st = tokenize_and_pack_arrow(
                texts_1t, tok, max_length=4096, batch_size=2048, append_eos=True, pack_sequences=pack, pack_batch_rows=1000
            )
            dt_opt = time.perf_counter() - t0
            dig_ref = digest_rows(Dataset(ref_tbl), cols)
            dig_opt = digest_rows(Dataset(opt_tbl), cols)
            ref_rps = n_1t / dt_ref
            ray = rayon_all[row_id]
            ray_rps = float(ray["rows_per_s"])

            rows_out.append({
                "row_id": row_id,
                "slug": slug,
                "track": entry["track"],
                "primary": entry["primary"] == "1",
                "mode": mode,
                "eos_token_id": getattr(tok, "eos_token_id", None),
                "pinned_1t": {
                    "n_docs": n_1t,
                    "ref_s": round(dt_ref, 4),
                    "opt_s": round(dt_opt, 4),
                    "speedup_x": round(dt_ref / dt_opt, 3),
                    "ref_rows_per_s": round(ref_rps, 1),
                    "opt_rows_per_s": round(n_1t / dt_opt, 1),
                    "opt_mtok_per_s": round(opt_st.total_tokens / dt_opt / 1e6, 3),
                    "ref_calls": ref_st.tokenizer_calls,
                    "opt_calls": opt_st.tokenizer_calls,
                    "output_rows": opt_st.output_rows,
                    "total_tokens": opt_st.total_tokens,
                    "digest_bit_exact": dig_ref["content_sha256"] == dig_opt["content_sha256"],
                    "batch_digests_exact": dig_ref["batch_digests"] == dig_opt["batch_digests"],
                    "content_sha256": dig_opt["content_sha256"],
                },
                "rayon_16t": {
                    "threads": n_threads,
                    "n_docs": n_16t,
                    "parity_bit_exact": ray["parity_sha256"] == dig_ref["content_sha256"],
                    "speedup_vs_1t_ref_x": round(ray_rps / ref_rps, 3),
                    **{k: v for k, v in ray.items() if k != "parity_sha256"},
                },
            })

    sp_1t_all = [r["pinned_1t"]["speedup_x"] for r in rows_out]
    sp_1t_p14 = [r["pinned_1t"]["speedup_x"] for r in rows_out if r["primary"]]
    sp_1t_tok = [r["pinned_1t"]["speedup_x"] for r in rows_out if r["mode"] == "tokenization"]
    sp_1t_dp = [r["pinned_1t"]["speedup_x"] for r in rows_out if r["mode"] == "data-processing"]
    sp_ray = [r["rayon_16t"]["speedup_vs_1t_ref_x"] for r in rows_out]
    return {
        "rows": rows_out,
        "gemma4_bos_contract": gemma4_bos_check,
        "summary": {
            "total_rows": len(rows_out),
            "primary_rows": sum(1 for r in rows_out if r["primary"]),
            "all_pinned_1t_bit_exact": all(r["pinned_1t"]["digest_bit_exact"] and r["pinned_1t"]["batch_digests_exact"] for r in rows_out),
            "all_rayon_16t_bit_exact": all(r["rayon_16t"]["parity_bit_exact"] for r in rows_out),
            "geomean_pinned_1t_all16_x": round(math.exp(statistics.fmean(math.log(x) for x in sp_1t_all)), 4),
            "geomean_pinned_1t_primary14_x": round(math.exp(statistics.fmean(math.log(x) for x in sp_1t_p14)), 4),
            "geomean_pinned_1t_tokenization_x": round(math.exp(statistics.fmean(math.log(x) for x in sp_1t_tok)), 4),
            "geomean_pinned_1t_data_processing_x": round(math.exp(statistics.fmean(math.log(x) for x in sp_1t_dp)), 4),
            "geomean_rayon_16t_vs_1t_ref_x": round(math.exp(statistics.fmean(math.log(x) for x in sp_ray)), 4),
        },
    }


def run_round3_cpu16_all(halo_dir: str, deadline_mono: float, commit_fn: Any = None) -> dict[str, Any]:
    """Ultra-fast Round-03 CPU16 runner reusing committed /vol tokenizers + FineWeb-Edu."""
    _ensure_paths(halo_dir)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    n_cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 16)
    n_threads = min(16, n_cpus)

    tok_dirs = {e["slug"]: f"/vol/ref-root/tokenizers/{e['slug']}" for e in OFFICIAL_CPU16_MODELS}
    sample_path = Path("/vol/ref-root/fineweb_edu_100k.parquet")

    ink_snap = _find_cached_snapshot("models--thinkingmachines--Inkling-2-Mini")
    qwen_snap = _find_cached_snapshot("models--Qwen--Qwen3-4B-Instruct-2507")
    preflight: dict[str, Any] = {"inkling2_mini_snapshot": ink_snap, "qwen3_4b_snapshot": qwen_snap}
    if ink_snap:
        from safetensors import safe_open
        from halo.checkpoint.reading import resolve_checkpoint_weights
        from halo.model_loading.parallel.lazy_plan import lazy_load_blocker
        preflight["lazy_load_blocker_frozen_true"] = lazy_load_blocker(ink_snap, frozen_quantized_experts=True)
        cw = resolve_checkpoint_weights(ink_snap)
        l0_keys = [k for k in sorted(cw.weight_map) if "layers.0." in k and "experts" in k][:10]
        hdrs = {}
        for k in l0_keys:
            with safe_open(cw.path(cw.weight_map[k]), framework="pt") as f:
                sl = f.get_slice(k)
                hdrs[k] = {"dtype": sl.get_dtype(), "shape": list(sl.get_shape())}
        preflight["layer0_expert_headers"] = hdrs

    t1 = time.monotonic()
    direct_p1 = _run_direct_p1_sweep(tok_dirs, sample_path, n_threads)
    t_direct = round(time.monotonic() - t1, 2)
    print(f"[r3-cpu16] direct P1 16-track done in {t_direct}s: {direct_p1['summary']}", flush=True)

    return {
        "schema": "wc-opti-round03-cpu16/v1",
        "cpu_count": os.cpu_count(),
        "sched_affinity": n_cpus,
        "sample_path": str(sample_path),
        "timings_s": {"direct_p1": t_direct},
        "nvfp4_and_qwen3_preflight": preflight,
        "direct_p1_all16": direct_p1,
    }
