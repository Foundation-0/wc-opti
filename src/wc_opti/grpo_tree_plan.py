# SPDX-License-Identifier: Apache-2.0
"""P3: Depth-1 NodeTable GRPO shared-prefix tree scoring schedule (wc-opti x wc-spec)."""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class GrpoTreePlan:
    """Halo-compatible depth-1 NodeTable schedule for G shared-prefix completions."""

    starts: np.ndarray
    lengths: np.ndarray
    parents: np.ndarray
    input_ids: torch.Tensor
    position_ids: torch.Tensor
    depth: torch.Tensor
    subtree_end: torch.Tensor
    predecessor: torch.Tensor
    leaf_count: torch.Tensor
    leaf_spans: tuple[tuple[int, int], ...]
    logit_gather_idx: torch.Tensor
    target_ids: torch.Tensor
    group_sizes: tuple[int, ...]
    flat_tokens: int

    @property
    def tree_tokens(self) -> int:
        return int(self.input_ids.numel())

    @property
    def compression_ratio(self) -> float:
        return 0.0 if self.tree_tokens == 0 else self.flat_tokens / self.tree_tokens


def build_grpo_tree_plan(groups: Sequence[tuple[Sequence[int], Sequence[Sequence[int]]]]) -> GrpoTreePlan:
    """Pack [(prompt, [c_1..c_G]), ...] into depth-1 NodeTable trees (2.4x cut @ G=8)."""
    if not groups:
        raise ValueError("groups must be non-empty")
    starts_l, lengths_l, parents_l, ids_l, pos_l = [], [], [], [], []
    depth_l, sub_end_l, pred_l, leaf_cnt_l = [], [], [], []
    leaf_spans, gather_l, targets_l, group_sizes = [], [], [], []
    flat_tokens, cursor = 0, 0

    for g_idx, (prompt, completions) in enumerate(groups):
        p_len = len(prompt)
        if p_len == 0 or not completions or any(len(c) == 0 for c in completions):
            raise ValueError(f"group {g_idx}: prompt and all completions must be non-empty")
        comp_lens = [len(c) for c in completions]
        root_node, root_start, root_end = len(starts_l), cursor, cursor + p_len
        group_end = root_end + sum(comp_lens)
        group_sizes.append(len(completions))
        flat_tokens += len(completions) * p_len + sum(comp_lens)
        starts_l.append(root_start); lengths_l.append(p_len); parents_l.append(-1)
        ids_l.extend(int(t) for t in prompt); pos_l.extend(range(p_len))
        depth_l.extend([0] * p_len); sub_end_l.extend([group_end] * p_len)
        pred_l.extend([-1, *range(root_start, root_end - 1)]); leaf_cnt_l.extend([len(completions)] * p_len)
        cursor = root_end

        for comp in completions:
            c_len = len(comp)
            c_start, c_end = cursor, cursor + c_len
            starts_l.append(c_start); lengths_l.append(c_len); parents_l.append(root_node)
            ids_l.extend(int(t) for t in comp); pos_l.extend(range(p_len, p_len + c_len))
            depth_l.extend([1] * c_len); sub_end_l.extend([c_end] * c_len)
            c_preds = [root_end - 1, *range(c_start, c_end - 1)]
            pred_l.extend(c_preds); gather_l.extend(c_preds); targets_l.extend(int(t) for t in comp)
            leaf_cnt_l.extend([1] * c_len); leaf_spans.append((c_start, c_end)); cursor = c_end

    return GrpoTreePlan(
        np.asarray(starts_l, dtype=np.int64), np.asarray(lengths_l, dtype=np.int64), np.asarray(parents_l, dtype=np.int64),
        torch.tensor(ids_l, dtype=torch.long), torch.tensor(pos_l, dtype=torch.long), torch.tensor(depth_l, dtype=torch.long),
        torch.tensor(sub_end_l, dtype=torch.long), torch.tensor(pred_l, dtype=torch.long), torch.tensor(leaf_cnt_l, dtype=torch.long),
        tuple(leaf_spans), torch.tensor(gather_l, dtype=torch.long), torch.tensor(targets_l, dtype=torch.long),
        tuple(group_sizes), flat_tokens,
    )


def build_single_group_tree_plan(prompt_ids: Sequence[int], completions: Sequence[Sequence[int]]) -> GrpoTreePlan:
    """Convenience wrapper for a single prompt + G completions."""
    return build_grpo_tree_plan([(prompt_ids, completions)])


def build_causal_tree_mask(plan: GrpoTreePlan) -> torch.Tensor:
    """Exact Halo tree_plan.py visibility: key e visible to q iff e <= q < subtree_end[e]."""
    idx = torch.arange(plan.tree_tokens, dtype=torch.long)
    return (idx[None, :] <= idx[:, None]) & (idx[:, None] < plan.subtree_end[None, :])


def tree_causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, plan: GrpoTreePlan) -> torch.Tensor:
    """Split depth-1 star-tree SDPA on [H, N_tree, D]: 0 sibling FLOPs, exact mask parity."""
    starts, lengths, parents = plan.starts.tolist(), plan.lengths.tolist(), plan.parents.tolist()
    if q.is_cuda:
        out = torch.empty_like(q)
        for st, ln, par in zip(starts, lengths, parents):
            en = st + ln
            if par == -1:
                out[:, st:en] = F.scaled_dot_product_attention(
                    q[:, st:en].unsqueeze(0), k[:, st:en].unsqueeze(0), v[:, st:en].unsqueeze(0), is_causal=True
                ).squeeze(0)
            else:
                pst, pln = starts[par], lengths[par]
                pen = pst + pln
                k_cat = torch.cat((k[:, pst:pen], k[:, st:en]), dim=1).unsqueeze(0)
                v_cat = torch.cat((v[:, pst:pen], v[:, st:en]), dim=1).unsqueeze(0)
                cmask = torch.cat((torch.ones((ln, pln), dtype=torch.bool, device=q.device), torch.tril(torch.ones((ln, ln), dtype=torch.bool, device=q.device))), dim=1)
                out[:, st:en] = F.scaled_dot_product_attention(q[:, st:en].unsqueeze(0), k_cat, v_cat, attn_mask=cmask).squeeze(0)
        return out
    qf, kf, vf = q.float(), k.float(), v.float()
    out = torch.empty_like(qf)
    scale = 1.0 / math.sqrt(qf.shape[-1])
    for st, ln, par in zip(starts, lengths, parents):
        en = st + ln
        if par == -1:
            cmask = torch.tril(torch.ones((ln, ln), dtype=torch.bool, device=q.device))
            sc = torch.matmul(qf[:, st:en], kf[:, st:en].transpose(-2, -1)) * scale
            out[:, st:en] = torch.matmul(F.softmax(sc.masked_fill(~cmask.unsqueeze(0), float("-inf")), dim=-1), vf[:, st:en])
        else:
            pst, pln = starts[par], lengths[par]
            pen = pst + pln
            k_cat, v_cat = torch.cat((kf[:, pst:pen], kf[:, st:en]), dim=1), torch.cat((vf[:, pst:pen], vf[:, st:en]), dim=1)
            cmask = torch.cat((torch.ones((ln, pln), dtype=torch.bool, device=q.device), torch.tril(torch.ones((ln, ln), dtype=torch.bool, device=q.device))), dim=1)
            sc = torch.matmul(qf[:, st:en], k_cat.transpose(-2, -1)) * scale
            out[:, st:en] = torch.matmul(F.softmax(sc.masked_fill(~cmask.unsqueeze(0), float("-inf")), dim=-1), v_cat)
    return out.to(q.dtype)


def score_completion_logprobs_tree(
    hidden: torch.Tensor, lm_head_weight: torch.Tensor, plan: GrpoTreePlan
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run lm_head ONLY on leaf completion predictor positions (skipping prompt tokens)."""
    leaf_h = hidden.index_select(0, plan.logit_gather_idx.to(hidden.device))
    logits = F.linear(leaf_h, lm_head_weight).float()
    tok_lp = F.log_softmax(logits, dim=-1).gather(1, plan.target_ids.to(hidden.device).unsqueeze(1)).squeeze(1)
    return tok_lp, logits
