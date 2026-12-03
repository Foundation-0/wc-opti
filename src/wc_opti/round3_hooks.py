# SPDX-License-Identifier: Apache-2.0
"""Round-03 toggleable HALO hooks: EP=1 frozen NVFP4, K128 standalone, and P1 batched map."""
from __future__ import annotations

import functools, logging, os
from collections.abc import Mapping
from typing import Any

from wc_opti.frozen_bank_k128 import maybe_patch_dequant_k128

logger = logging.getLogger(__name__)
R3_HOOK_STATS = {"ep1_frozen_nvfp4": 0, "k128_standalone": 0, "p1_tokenize": 0}


def _env_on(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() not in ("0", "false", "off", "no", "")


def _p1_encode_batch_ids(tokenizer: Any, texts: list[str]) -> list[list[int]]:
    raw_tok = getattr(tokenizer, "_tokenizer", None)
    if raw_tok is not None and hasattr(raw_tok, "encode_batch"):
        return [list(enc.ids) for enc in raw_tok.encode_batch(texts, add_special_tokens=False)]
    out = tokenizer(texts, add_special_tokens=False, truncation=False, return_attention_mask=False)
    return [list(r) for r in (out["input_ids"] if isinstance(out, Mapping) else out)]


def _p1_text_batch(
    batch: dict[str, list[Any]], *, tokenizer: Any, text_field: str,
    max_length: int, append_eos: bool, truncate: bool, include_mask: bool,
) -> dict[str, list[list[int]]]:
    """Single-pass B=2048 batched Rust tokenize + inline rejection (0 filter pass)."""
    valid = [t for t in batch.get(text_field, []) if isinstance(t, str) and t]
    if not valid:
        return {"input_ids": [], "attention_mask": []} if include_mask else {"input_ids": []}
    eos_id = getattr(tokenizer, "eos_token_id", None)
    add_eos = bool(append_eos and isinstance(eos_id, int) and not isinstance(eos_id, bool))
    cap = (max_length - 1 if add_eos else max_length) if truncate else -1
    out_ids: list[list[int]] = []
    for ids in _p1_encode_batch_ids(tokenizer, valid):
        if cap >= 0 and len(ids) > cap:
            ids = ids[:cap]
        if add_eos:
            ids.append(int(eos_id))  # type: ignore[arg-type]
        if ids:
            out_ids.append(ids)
    return {"input_ids": out_ids, "attention_mask": [[1] * len(r) for r in out_ids]} if include_mask else {"input_ids": out_ids}


def maybe_patch_p1_tokenization(tok_mod: Any, prep_mod: Any | None = None) -> bool:
    """Patch HALO tokenize_dataset (mode='text') to single-pass batched Arrow/Rust P1."""
    if not _env_on("HALO_OPT_ARROW_TOK", "0"):
        return False
    patched = False
    if not getattr(tok_mod, "_wc_opti_p1_tok", False):
        orig_tokenize = tok_mod.tokenize_dataset
        batch_sz = max(int(os.environ.get("HALO_OPT_ARROW_BATCH_SIZE", "2048")), 1)

        def _p1_tokenize_dataset(dataset: Any, tokenizer: Any, config: Any, split_name: str = "train", *, eos_token_ids: Any = None) -> Any:
            if getattr(config, "mode", None) != "text" or getattr(config, "train_on_completions_only", False):
                return orig_tokenize(dataset, tokenizer, config, split_name, eos_token_ids=eos_token_ids)
            tok_mod.reject_unrendered_reasoning_effort(tokenizer, config.reasoning_effort_field)
            tokenizer = tok_mod.resolve_tokenizer_backend(tokenizer, config.tokenizer_backend)
            original_len, num_proc = len(dataset), tok_mod.resolve_map_num_proc(config.num_proc)
            fn = functools.partial(
                _p1_text_batch, tokenizer=tokenizer, text_field=config.text_field, max_length=config.max_length,
                append_eos=config.append_eos, truncate=not config.pack_sequences, include_mask=not config.pack_sequences,
            )
            R3_HOOK_STATS["p1_tokenize"] += 1
            tokenized = tok_mod.coordinated_map(
                dataset, fn, desc=f"tokenizing {split_name}", num_proc=num_proc, batched=True, batch_size=batch_sz,
                remove_columns=list(dataset.column_names), cache_key_extras={"wc_opti_p1": True, "batch_sz": batch_sz, "pack": bool(config.pack_sequences)},
            )
            if original_len > 0 and len(tokenized) == 0:
                raise ValueError(f"Every example in '{split_name}' was dropped during tokenization ({original_len} -> 0).")
            tok_mod.report_rejected_rows(original_len, len(tokenized), f"tokenization of '{split_name}' (rows over max_length={config.max_length})")
            return tokenized

        tok_mod.tokenize_dataset, tok_mod._wc_opti_p1_tok, patched = _p1_tokenize_dataset, True, True
        logger.info(f"[wc-opti] latched P1 batched text tokenize_dataset (batch_size={batch_sz})")
    if prep_mod is not None and hasattr(prep_mod, "tokenize_dataset") and prep_mod.tokenize_dataset is not tok_mod.tokenize_dataset:
        prep_mod.tokenize_dataset, patched = tok_mod.tokenize_dataset, True
    return patched


def maybe_patch_ep1_frozen_nvfp4(pc_mod: Any, loader_mod: Any | None = None) -> bool:
    """Enable EP=1 frozen_quantized_experts NVFP4 lazy loading when HALO_OPT_EP1_FROZEN_NVFP4=1."""
    if not _env_on("HALO_OPT_EP1_FROZEN_NVFP4", "0"):
        return False
    patched = False
    if not getattr(pc_mod, "_wc_opti_ep1_nvfp4", False):
        pc_cls = pc_mod.ParallelismConfig
        orig_validate = pc_cls._validate_field_values

        def _patched_validate(self: Any) -> None:
            if _env_on("HALO_OPT_EP1_FROZEN_NVFP4", "0") and self.ep_size == 1 and self.world_size == 1:
                self.frozen_quantized_experts = False
                orig_validate(self)
                self.frozen_quantized_experts = True
                needs = {
                    "expert_tensor_parallel_size: 1": self.expert_tp_size == 1, "ep_lazy_loading: true": self.ep_lazy_loading,
                    "merge_expert_lora_on_save: false": not self.merge_expert_lora_on_save,
                    "lowp_precision: bf16 or lowp_apply_moe_experts: false": not (self.lowp.enabled and self.lowp.apply_moe_experts),
                }
                if missing := [k for k, ok in needs.items() if not ok]:
                    raise ValueError(f"EP=1 frozen_quantized_experts requires {', '.join(missing)}.")
                return
            orig_validate(self)

        pc_cls._validate_field_values, pc_mod._wc_opti_ep1_nvfp4, patched = _patched_validate, True, True
    if loader_mod is not None and not getattr(loader_mod, "_wc_opti_ep1_nvfp4", False):
        orig_dispatch = loader_mod._dispatch_model_loading

        def _patched_dispatch(
            source: Any, pc: Any, model_class: Any, model_config: Any, dtype: Any, *,
            attn_implementation: str, trust_remote_code: bool, quantization_config: Any,
            preserve_checkpoint_precision: bool, wraps_experts: bool, model_kwargs: dict[str, Any],
        ) -> Any:
            if (
                _env_on("HALO_OPT_EP1_FROZEN_NVFP4", "0") and pc.frozen_quantized_experts and wraps_experts
                and not pc.has_ep_group and not pc.is_pp_mode and not pc.is_tp_mode and not pc.is_cp_mode
            ):
                fp_kwargs: dict[str, Any] = dict(
                    config=model_config, dtype=dtype, trust_remote_code=trust_remote_code,
                    attn_implementation=attn_implementation, **model_kwargs,
                )
                if source.revision is not None: fp_kwargs["revision"] = source.revision
                if quantization_config is not None: fp_kwargs["quantization_config"] = quantization_config
                R3_HOOK_STATS["ep1_frozen_nvfp4"] += 1
                logger.info("[wc-opti] EP=1 frozen_quantized_experts active: routing via load_ep_model_lazy")
                return loader_mod.load_ep_model(source, pc, model_class, fp_kwargs, preserve_checkpoint_precision=preserve_checkpoint_precision)
            return orig_dispatch(
                source, pc, model_class, model_config, dtype, attn_implementation=attn_implementation,
                trust_remote_code=trust_remote_code, quantization_config=quantization_config,
                preserve_checkpoint_precision=preserve_checkpoint_precision, wraps_experts=wraps_experts, model_kwargs=model_kwargs,
            )

        loader_mod._dispatch_model_loading, loader_mod._wc_opti_ep1_nvfp4, patched = _patched_dispatch, True, True
    return patched


def maybe_patch_dequant_k128_standalone(dq_mod: Any, fb_mod: Any | None = None) -> bool:
    """Standalone K%128==0 fused dequant hook (default OFF unless HALO_OPT_DEQUANT_K128=1)."""
    if not _env_on("HALO_OPT_DEQUANT_K128", "0"):
        return False
    patched = maybe_patch_dequant_k128(dq_mod, fb_mod)
    if patched:
        R3_HOOK_STATS["k128_standalone"] += 1
        logger.info("[wc-opti] latched standalone K%128==0 fused Triton NVFP4/MXFP8 dequantizer")
    return patched
