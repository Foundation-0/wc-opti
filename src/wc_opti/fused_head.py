# SPDX-License-Identifier: Apache-2.0
"""Fused softcapped LM head + cross-entropy for Inkling-2 (eliminates [B,S,V] FP32 logits)."""
from __future__ import annotations

import logging, os
from typing import Any

logger = logging.getLogger(__name__)
HEAD_STATS = {"patched_classes": 0, "fused_calls": 0}


def fused_head_enabled() -> bool:
    raw = os.environ.get("HALO_OPT_FUSED_HEAD", "0")
    return raw.strip().lower() not in ("0", "false", "off", "no", "")


def compute_fused_softcap_ce(
    lm_head: Any,
    transform: Any,
    hidden_states: Any,
    labels: Any,
    *,
    shift_labels: Any = None,
    num_items_in_batch: Any = None,
) -> tuple[Any, Any]:
    """Compute exact shifted softcapped CE loss and token accuracy via Liger chunked kernel."""
    import torch
    from halo.kernels.logprobs import LABEL_IGNORE_INDEX
    from halo.model_loading.liger.cross_entropy import fused_head_ce_sum

    if shift_labels is not None:
        shift_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
        targets = shift_labels.reshape(-1)
    else:
        shift_hidden = hidden_states[:, :-1, :].reshape(-1, hidden_states.shape[-1])
        targets = labels[:, 1:].reshape(-1)

    shift_hidden = shift_hidden.to(lm_head.weight.dtype).contiguous()
    targets = targets.to(device=shift_hidden.device, dtype=torch.long).contiguous()
    if targets.numel() == 0:
        return shift_hidden.sum() * 0.0, torch.zeros((), device=shift_hidden.device, dtype=torch.float32)

    valid = targets != LABEL_IGNORE_INDEX
    valid_count = valid.sum().clamp(min=1)
    frozen_head = not bool(lm_head.weight.requires_grad)
    ce_sum, preds = fused_head_ce_sum(lm_head, transform, shift_hidden, targets, frozen_head=frozen_head)
    if num_items_in_batch is not None:
        denom = num_items_in_batch.to(ce_sum.device) if torch.is_tensor(num_items_in_batch) else num_items_in_batch
        loss = ce_sum / denom
    else:
        loss = ce_sum / valid_count.to(ce_sum.dtype)
    token_acc = ((preds == targets) & valid).sum().float() / valid_count.float()
    return loss, token_acc


def fused_head_min_tokens() -> int:
    return max(int(os.environ.get("HALO_OPT_FUSED_HEAD_MIN_TOKENS", "4096")), 0)


def maybe_patch_inkling2_head(*model_classes: type) -> bool:
    """Patch Inkling2 / Inkling2Loop causal-LM forward to fuse lm_head + softcap + CE in training."""
    if not fused_head_enabled():
        return False
    import torch
    from liger_kernel.transformers.model.output_classes import LigerMoeCausalLMOutputWithPast
    from halo.models.head_transform import resolve_head_transform_spec

    patched_any = False
    for cls in model_classes:
        if cls is None or getattr(cls, "_wc_opti_fused_head", False):
            continue
        orig_forward = cls.forward

        def _make_forward(orig_fn: Any):
            def _fused_forward(
                self: Any,
                input_ids: Any = None,
                pixel_values: Any = None,
                image_grid_thw: Any = None,
                attention_mask: Any = None,
                position_ids: Any = None,
                cache: Any = None,
                inputs_embeds: Any = None,
                labels: Any = None,
                use_cache: Any = None,
                logits_to_keep: Any = 0,
                mm_encoder_outputs: Any = None,
                **kwargs: Any,
            ) -> Any:
                shift_labels = kwargs.get("shift_labels")
                n_tok = int(labels.numel()) if labels is not None else (int(shift_labels.numel()) if shift_labels is not None else 0)
                can_fuse = (
                    self.training
                    and torch.is_grad_enabled()
                    and (labels is not None or shift_labels is not None)
                    and n_tok >= fused_head_min_tokens()
                    and isinstance(logits_to_keep, int)
                    and logits_to_keep == 0
                    and not kwargs.get("output_router_logits", False)
                    and getattr(self.lm_head, "bias", None) is None
                    and self.lm_head.weight.is_cuda
                )
                if not can_fuse:
                    return orig_fn(
                        self, input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                        attention_mask=attention_mask, position_ids=position_ids, cache=cache,
                        inputs_embeds=inputs_embeds, labels=labels, use_cache=use_cache,
                        logits_to_keep=logits_to_keep, mm_encoder_outputs=mm_encoder_outputs, **kwargs,
                    )
                num_items = kwargs.pop("num_items_in_batch", None)
                slabels = kwargs.pop("shift_labels", None)
                for k in ("skip_logits", "return_token_accuracy", "use_token_scaling"):
                    kwargs.pop(k, None)
                outputs = self.model(
                    input_ids=input_ids, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                    attention_mask=attention_mask, position_ids=position_ids, cache=cache,
                    inputs_embeds=inputs_embeds, use_cache=use_cache, mm_encoder_outputs=mm_encoder_outputs, **kwargs,
                )
                transform = resolve_head_transform_spec(type(self)).transform(self.config)
                loss, token_acc = compute_fused_softcap_ce(
                    self.lm_head, transform, outputs.last_hidden_state, labels, shift_labels=slabels, num_items_in_batch=num_items
                )
                HEAD_STATS["fused_calls"] += 1
                if HEAD_STATS["fused_calls"] == 1:
                    logger.info(f"[wc-opti] active fused softcapped LM head CE (softcap={transform.softcap}, vocab={transform.vocab_size})")
                return LigerMoeCausalLMOutputWithPast(
                    loss=loss, aux_loss=None, token_accuracy=token_acc, logits=None,
                    hidden_states=outputs.hidden_states, attentions=outputs.attentions,
                    router_logits=getattr(outputs, "router_logits", None),
                )

            return _fused_forward

        cls.forward, cls._wc_opti_fused_head = _make_forward(orig_forward), True
        HEAD_STATS["patched_classes"] += 1
        patched_any = True
    return patched_any
