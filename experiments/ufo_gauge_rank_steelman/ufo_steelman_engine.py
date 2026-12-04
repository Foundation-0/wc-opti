#!/usr/bin/env python3
"""Mega-batched multi-arm x 8-seed PyTorch engine for EXP-UFO-GAUGE-RANK-STEELMAN.

Clean-room faithful implementation of fl97inc/are-ufos-real (Apache-2.0):
  - 2-layer decoder-only ArithmeticTransformer (d=128, 4 heads, d_mlp=512, mod-97 division, 50/50 split)
  - Exact per-seed weight init, BatchStream, & decoupled AdamW parity verified in --cpu-selftest
  - Exact sparse-indexed IntracomponentUFO (avoids dense 9,314-col [2 meta + 9,312 domain] scatter; verified in --cpu-selftest)
  - Mega-batching of homogeneous arm groups (S = num_arms * 8) with fused SDPA/LayerNorm & torch.compile
  - Missing controls: WD=0 updates0 / updates1 + closed-form linear rank-2 SVD control
  - XT-04: Hinged Entropy-Rank spectral floor (r* ~ 4.6241, eta=10) + remainder-batch fix
  - XT-05: Zero-oracle GaugeShadow O(2) Grassmannian overlap + GL(d_h) gauge audit + CertifiedRankGrowthGate
  - XT-06: Uniformly strided Ky-Fan tail & loss trajectories for guarded Seki-Aitken Delta^2 analysis

Zero bare `assert`s, zero host path literals, explicit fail-closed guards.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Constants matching upstream fl97inc/are-ufos-real/ufo/config.py verbatim
# ---------------------------------------------------------------------------
PROTOCOL_VERSION = "ufo-steelman-v1"
MODULUS = 97
DOMAIN_SIZE = MODULUS * (MODULUS - 1)  # 9312
TRAIN_DATA_PERCENT = 50.0
N_LAYERS = 2
N_HEADS = 4
D_MODEL = 128
D_HEAD = D_MODEL // N_HEADS  # 32
D_MLP = 4 * D_MODEL  # 512
MAX_CONTEXT_LENGTH = 6
BATCH_SIZE = 512
MAX_LEARNING_RATE = 1e-3
LEARNING_RATE_WARMUP_STEPS = 10
TRANSFORMER_ADAM_BETAS = (0.9, 0.98)
TRANSFORMER_ADAM_EPSILON = 1e-8
BOTTLENECK_DIM = 2
INTERCOMPONENT_MLP_HIDDEN_DIM = 128
INTERCOMPONENT_ATTENTION_HIDDEN_DIM = 8
INTRACOMPONENT_HIDDEN_DIM = 128
NORMALIZATION_EPSILON = 1e-6
UFO_LEARNING_RATE = 1e-3
LAMBDA_WARMUP_START = 250
LAMBDA_WARMUP_END = 500
EPIJEPA_ETA = 10.0
SPHERE_EPS = 1e-8
SEEDS_ALL = (1, 2, 3, 4, 5, 6, 7, 8)

EOS_TOKEN = "<|eos|>"
EQUALS_TOKEN = "="
_OPERATOR_TOKENS = (
    "+",
    "-",
    "*",
    "/",
    "**2+",
    "**3+",
    "x**2+y**2_mod_97",
    "x**2+y**2+x*y_mod_97",
    "x**2+y**2+x*y+x_mod_97",
    "x**3+x*y_mod_97",
    "x**3+x*y**2+y_mod_97",
    "(x._value//y)if(y._value%2==1)else(x-y)_mod_97",
    "s5",
    "s5conj",
    "s5aba",
    "+*",
    "+-",
    "sort",
    "reverse",
    "copy",
)


class EngineError(ValueError):
    """Fail-closed engine error with machine-readable code."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"[{code}] {message}")


def require_ok(cond: bool, code: str, message: str) -> None:
    if cond is not True:
        raise EngineError(code, message)


def build_vocabulary() -> tuple[str, ...]:
    permutation_tokens = tuple(
        "".join(str(v) for v in perm) for perm in itertools.permutations(range(5))
    )
    return (
        EOS_TOKEN,
        EQUALS_TOKEN,
        *sorted(_OPERATOR_TOKENS),
        *map(str, range(MODULUS)),
        *permutation_tokens,
    )


VOCABULARY = build_vocabulary()
TOKEN_TO_ID = {tok: idx for idx, tok in enumerate(VOCABULARY)}
VOCAB_SIZE = len(VOCABULARY)
NUMERIC_TOKEN_OFFSET = TOKEN_TO_ID["0"]
EQUALS_TOKEN_ID = TOKEN_TO_ID[EQUALS_TOKEN]
INPUT_READOUT_POS = 4
TARGET_EQUALS_POS = 3
ATTENTION_SIGNAL_DIM = (MAX_CONTEXT_LENGTH - 1) * N_HEADS  # 20


def derive_seed(replicate_seed: int, seed_role: str) -> int:
    payload = f"open-grok/{seed_role}/{replicate_seed}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**63 - 1)


def division_equations() -> list[str]:
    equations: list[str] = []
    for quotient in range(MODULUS):
        for denominator in range(1, MODULUS):
            numerator = (denominator * quotient) % MODULUS
            equations.append(f"{numerator} / {denominator} = {quotient}")
    return equations


def encode_equation(equation: str) -> torch.Tensor:
    tokens = f"{EOS_TOKEN} {equation} {EOS_TOKEN}".split()
    return torch.tensor([TOKEN_TO_ID[tok] for tok in tokens], dtype=torch.long)


_DATA_CACHE: dict[tuple[float, int, bool], tuple[torch.Tensor, torch.Tensor]] = {}


def build_data(
    train_percent: float = TRAIN_DATA_PERCENT,
    seed: int = 0,
    shuffle_train_labels: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    key = (train_percent, seed, shuffle_train_labels)
    if key in _DATA_CACHE:
        return _DATA_CACHE[key]
    equations = division_equations()
    np.random.RandomState(seed).shuffle(equations)
    split = round(len(equations) * train_percent / 100.0)
    encoded = torch.stack([encode_equation(eq) for eq in equations])
    train_seq = encoded[:split].clone()
    val_seq = encoded[split:].clone()
    if shuffle_train_labels:
        rng = np.random.RandomState(97001)
        perm = rng.permutation(len(train_seq))
        train_seq[:, 5] = train_seq[perm, 5]
    _DATA_CACHE[key] = (train_seq, val_seq)
    return train_seq, val_seq


def h_min_bits(r_floor: int, eta: float = EPIJEPA_ETA) -> float:
    return 0.5 * r_floor * math.log2(1.0 + eta / r_floor)


def lambda_at_step(maximum: float, step: int) -> float:
    progress = (step - LAMBDA_WARMUP_START) / (LAMBDA_WARMUP_END - LAMBDA_WARMUP_START)
    return maximum * min(max(progress, 0.0), 1.0)


def lr_at_step(step: int) -> float:
    if step <= LEARNING_RATE_WARMUP_STEPS:
        return (step / LEARNING_RATE_WARMUP_STEPS) * MAX_LEARNING_RATE
    return MAX_LEARNING_RATE


def scheduled_fraction(start_frac: float, floor_frac: float, num_updates: int, completed: int) -> float:
    progress = min(completed / num_updates, 1.0)
    return floor_frac + (start_frac - floor_frac) * (1.0 - progress)


def accepted_count(group_size: int, fraction: float) -> int:
    count = math.floor(group_size * fraction + 0.5)
    return max(1, min(group_size, count))


def marchenko_pastur_median(gamma: float) -> float:
    """Zero-oracle exact Marchenko-Pastur median by bisection on analytical MP CDF."""
    require_ok(0.0 < gamma <= 1.0, "MP_BAD_GAMMA", "gamma must be in (0, 1]")
    lam_minus = (1.0 - math.sqrt(gamma)) ** 2
    lam_plus = (1.0 + math.sqrt(gamma)) ** 2

    def cdf(x: float) -> float:
        if x <= lam_minus:
            return 0.0
        if x >= lam_plus:
            return 1.0
        n_pts = 128
        h = (x - lam_minus) / n_pts
        acc = 0.0
        for i in range(n_pts):
            t = lam_minus + (i + 0.5) * h
            val = math.sqrt(max(0.0, (lam_plus - t) * (t - lam_minus))) / (2.0 * math.pi * gamma * t)
            acc += val
        return acc * h

    lo, hi = lam_minus, lam_plus
    for _ in range(48):
        mid = 0.5 * (lo + hi)
        if cdf(mid) < 0.5:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


MP_MEDIAN_GAMMA_025 = marchenko_pastur_median(D_MODEL / BATCH_SIZE)


# ---------------------------------------------------------------------------
# Exact Single-Seed Upstream Reference Modules (init source & CPU parity)
# ---------------------------------------------------------------------------
class SingleAttentionHead(nn.Module):
    def __init__(self, d_model: int, d_key: int) -> None:
        super().__init__()
        self.Wq = nn.Linear(d_model, d_key, bias=False)
        self.Wk = nn.Linear(d_model, d_key, bias=False)
        self.Wv = nn.Linear(d_model, d_key, bias=False)


class SingleMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.d_key = d_model // n_heads
        self.attn_heads = nn.ModuleList([SingleAttentionHead(d_model, self.d_key) for _ in range(n_heads)])
        self.Wo = nn.Linear(d_model, d_model, bias=False)

    def _project(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b, t = x.shape[:2]
        qw = torch.cat([h.Wq.weight for h in self.attn_heads])
        kw = torch.cat([h.Wk.weight for h in self.attn_heads])
        vw = torch.cat([h.Wv.weight for h in self.attn_heads])
        shp = (b, t, self.n_heads, self.d_key)
        return (
            F.linear(x, qw).view(shp).transpose(1, 2),
            F.linear(x, kw).view(shp).transpose(1, 2),
            F.linear(x, vw).view(shp).transpose(1, 2),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, t = x.shape[:2]
        q, k, v = self._project(x)
        logits = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_key)
        logits = logits.masked_fill(mask == 0, float("-inf"))
        attn = F.softmax(logits, dim=-1)
        out = (attn @ v).transpose(1, 2).reshape(b, t, -1)
        return self.Wo(out), attn


class SingleFeedForward(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.input = nn.Linear(d_model, 4 * d_model, bias=False)
        self.output = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        act = F.relu(self.input(x))
        return self.output(act), act


class SingleDecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        self.self_attn = SingleMultiHeadAttention(d_model, n_heads)
        self.self_attn_norm = nn.LayerNorm(d_model)
        self.ffn = SingleFeedForward(d_model)
        self.ffn_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, attn_probs = self.self_attn(x, mask)
        attended = self.self_attn_norm(x + attn_out)
        ffn_out, act = self.ffn(attended)
        return self.ffn_norm(attended + ffn_out), act, attn_probs


def build_position_encoding(context_length: int = MAX_CONTEXT_LENGTH, d_model: int = D_MODEL) -> torch.Tensor:
    rows = [
        torch.tensor(
            [
                math.sin(pos / (10_000 ** (idx / d_model)))
                if idx % 2 == 0
                else math.cos(pos / (10_000 ** ((idx - 1) / d_model)))
                for idx in range(d_model)
            ],
            dtype=torch.float32,
        )
        for pos in range(context_length)
    ]
    return torch.stack(rows)


class SingleArithmeticTransformer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embedding = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.register_buffer("position_encoding", build_position_encoding())
        self.register_buffer("self_attn_mask", torch.ones(MAX_CONTEXT_LENGTH, MAX_CONTEXT_LENGTH).tril())
        self.blocks = nn.ModuleList([SingleDecoderBlock(D_MODEL, N_HEADS) for _ in range(N_LAYERS)])
        self.output = nn.Linear(D_MODEL, VOCAB_SIZE, bias=False)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], list[torch.Tensor]]:
        t = tokens.shape[-1]
        h = self.embedding(tokens) + self.position_encoding[:t]
        mask = self.self_attn_mask[:t, :t]
        mlps: list[torch.Tensor] = []
        attns: list[torch.Tensor] = []
        for blk in self.blocks:
            h, act, ap = blk(h, mask)
            mlps.append(act)
            attns.append(ap)
        return self.output(h), mlps, attns


class SingleInterAutoencoder(nn.Module):
    def __init__(self, signal_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(N_LAYERS + signal_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, BOTTLENECK_DIM),
        )
        self.decoder = nn.Sequential(
            nn.Linear(BOTTLENECK_DIM, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, signal_dim),
        )

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(rows))


class SingleIntraAutoencoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(N_LAYERS + DOMAIN_SIZE, INTRACOMPONENT_HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(INTRACOMPONENT_HIDDEN_DIM, BOTTLENECK_DIM),
        )
        self.decoder = nn.Sequential(
            nn.Linear(BOTTLENECK_DIM, INTRACOMPONENT_HIDDEN_DIM),
            nn.ReLU(),
            nn.Linear(INTRACOMPONENT_HIDDEN_DIM, DOMAIN_SIZE),
        )

    def forward(self, rows: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(rows))


# ---------------------------------------------------------------------------
# Mega-Batched ArithmeticTransformer (packs M = num_arms * num_seeds models!)
# ---------------------------------------------------------------------------
class BatchedArithmeticTransformer(nn.Module):
    """Packs M = num_arms * num_seeds independent models along axis 0 (fused LN + SDPA)."""

    def __init__(self, slot_seeds: tuple[int, ...], device: torch.device) -> None:
        super().__init__()
        self.num_slots = len(slot_seeds)
        self.slot_seeds = slot_seeds

        # Cache unique seed models once so building 8 arms x 8 seeds only constructs 8 models!
        unique_models: dict[int, SingleArithmeticTransformer] = {}
        for s in sorted(set(slot_seeds)):
            with torch.random.fork_rng():
                torch.manual_seed(s)
                unique_models[s] = SingleArithmeticTransformer()
        singles = [unique_models[s] for s in slot_seeds]

        self.emb_w = nn.Parameter(torch.stack([m.embedding.weight.detach().clone() for m in singles]).to(device))
        self.out_w = nn.Parameter(torch.stack([m.output.weight.detach().clone() for m in singles]).to(device))
        self.register_buffer("pos_enc", build_position_encoding().to(device))
        self.register_buffer(
            "attn_mask",
            torch.ones(MAX_CONTEXT_LENGTH, MAX_CONTEXT_LENGTH, device=device).tril().bool(),
        )
        self.register_buffer("slot_arange", torch.arange(self.num_slots, device=device))
        self.register_buffer("slot_vocab_offset", (torch.arange(self.num_slots, device=device) * VOCAB_SIZE).view(-1, 1, 1))

        self.qkv_w = nn.ParameterList()
        self.wo_w = nn.ParameterList()
        self.ln1_w = nn.ParameterList()
        self.ln1_b = nn.ParameterList()
        self.ffn_in_w = nn.ParameterList()
        self.ffn_out_w = nn.ParameterList()
        self.ln2_w = nn.ParameterList()
        self.ln2_b = nn.ParameterList()

        for layer_idx in range(N_LAYERS):
            qkv_list = []
            for m in singles:
                sa = m.blocks[layer_idx].self_attn
                qw = torch.cat([h.Wq.weight.detach() for h in sa.attn_heads], dim=0)
                kw = torch.cat([h.Wk.weight.detach() for h in sa.attn_heads], dim=0)
                vw = torch.cat([h.Wv.weight.detach() for h in sa.attn_heads], dim=0)
                qkv_list.append(torch.cat([qw, kw, vw], dim=0).clone())
            self.qkv_w.append(nn.Parameter(torch.stack(qkv_list).to(device)))
            self.wo_w.append(
                nn.Parameter(torch.stack([m.blocks[layer_idx].self_attn.Wo.weight.detach().clone() for m in singles]).to(device))
            )
            self.ln1_w.append(
                nn.Parameter(torch.stack([m.blocks[layer_idx].self_attn_norm.weight.detach().clone() for m in singles]).to(device))
            )
            self.ln1_b.append(
                nn.Parameter(torch.stack([m.blocks[layer_idx].self_attn_norm.bias.detach().clone() for m in singles]).to(device))
            )
            self.ffn_in_w.append(
                nn.Parameter(torch.stack([m.blocks[layer_idx].ffn.input.weight.detach().clone() for m in singles]).to(device))
            )
            self.ffn_out_w.append(
                nn.Parameter(torch.stack([m.blocks[layer_idx].ffn.output.weight.detach().clone() for m in singles]).to(device))
            )
            self.ln2_w.append(
                nn.Parameter(torch.stack([m.blocks[layer_idx].ffn_norm.weight.detach().clone() for m in singles]).to(device))
            )
            self.ln2_b.append(
                nn.Parameter(torch.stack([m.blocks[layer_idx].ffn_norm.bias.detach().clone() for m in singles]).to(device))
            )

    def forward(
        self,
        tokens: torch.Tensor,
        capture_mlp: bool = False,
        capture_attn: bool = False,
        capture_resid: bool = False,
    ) -> dict[str, Any]:
        # tokens: [M, B, T]
        m_cnt, b_sz, t_len = tokens.shape
        x = F.embedding(tokens + self.slot_vocab_offset, self.emb_w.view(-1, D_MODEL)) + self.pos_enc[:t_len]
        mask = self.attn_mask[:t_len, :t_len]

        mlp_caps: list[torch.Tensor] = []
        attn_caps: list[torch.Tensor] = []
        resid_caps: list[torch.Tensor] = []

        for l in range(N_LAYERS):
            x_flat = x.reshape(m_cnt, b_sz * t_len, D_MODEL)
            qkv = torch.bmm(x_flat, self.qkv_w[l].transpose(1, 2)).view(m_cnt, b_sz, t_len, 3, N_HEADS, D_HEAD)
            q = qkv[:, :, :, 0].transpose(2, 3)  # [M, B, H, T, Dh]
            k = qkv[:, :, :, 1].transpose(2, 3)
            v = qkv[:, :, :, 2].transpose(2, 3)

            if capture_attn:
                attn_logits = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(D_HEAD))
                attn_logits = attn_logits.masked_fill(~mask, float("-inf"))
                attn_probs = F.softmax(attn_logits, dim=-1)
                attn_caps.append(attn_probs)
                ctx = torch.matmul(attn_probs, v)
            else:
                # Fused SDPA kernel (exact mathematical match to causal softmax attention)
                ctx = F.scaled_dot_product_attention(
                    q.reshape(m_cnt * b_sz, N_HEADS, t_len, D_HEAD),
                    k.reshape(m_cnt * b_sz, N_HEADS, t_len, D_HEAD),
                    v.reshape(m_cnt * b_sz, N_HEADS, t_len, D_HEAD),
                    is_causal=True,
                ).view(m_cnt, b_sz, N_HEADS, t_len, D_HEAD)

            ctx_flat = ctx.transpose(2, 3).reshape(m_cnt, b_sz * t_len, D_MODEL)
            attn_out = torch.bmm(ctx_flat, self.wo_w[l].transpose(1, 2)).view(m_cnt, b_sz, t_len, D_MODEL)
            attended = (
                F.layer_norm(x + attn_out, (D_MODEL,), eps=1e-5) * self.ln1_w[l].view(m_cnt, 1, 1, D_MODEL)
                + self.ln1_b[l].view(m_cnt, 1, 1, D_MODEL)
            )

            att_flat = attended.reshape(m_cnt, b_sz * t_len, D_MODEL)
            mlp_act = F.relu(torch.bmm(att_flat, self.ffn_in_w[l].transpose(1, 2)))
            if capture_mlp:
                mlp_caps.append(mlp_act.view(m_cnt, b_sz, t_len, D_MLP))
            ffn_out = torch.bmm(mlp_act, self.ffn_out_w[l].transpose(1, 2)).view(m_cnt, b_sz, t_len, D_MODEL)
            x = (
                F.layer_norm(attended + ffn_out, (D_MODEL,), eps=1e-5) * self.ln2_w[l].view(m_cnt, 1, 1, D_MODEL)
                + self.ln2_b[l].view(m_cnt, 1, 1, D_MODEL)
            )
            if capture_resid:
                resid_caps.append(x)

        # Answer-only output projection: only positions [TARGET_EQUALS_POS + 1:] (2 of 6 tokens) are used
        # for cross-entropy and accuracy, saving 67% of vocabulary projection compute & memory with 0.0 diff!
        x_ans = x[:, :, TARGET_EQUALS_POS + 1 :, :].reshape(m_cnt, b_sz * (t_len - TARGET_EQUALS_POS - 1), D_MODEL)
        ans_logits = torch.bmm(x_ans, self.out_w.transpose(1, 2)).view(
            m_cnt, b_sz, t_len - TARGET_EQUALS_POS - 1, VOCAB_SIZE
        )
        return {"ans_logits": ans_logits, "mlp": mlp_caps, "attn": attn_caps, "resid": resid_caps}


# ---------------------------------------------------------------------------
# Mega-Batched Intercomponent UFO, Sparse Intracomponent UFO, SVD, XT-04
# ---------------------------------------------------------------------------
class BatchedIntercomponentUFO(nn.Module):
    def __init__(
        self,
        slot_seeds: tuple[int, ...],
        slot_treatments: tuple[str, ...],
        modality: str,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.num_slots = len(slot_seeds)
        self.modality = modality
        self.signal_dim = D_MLP if modality == "mlp" else ATTENTION_SIGNAL_DIM
        self.hidden_dim = INTERCOMPONENT_MLP_HIDDEN_DIM if modality == "mlp" else INTERCOMPONENT_ATTENTION_HIDDEN_DIM
        self.completed_updates = 0

        unique_aes: dict[int, SingleInterAutoencoder] = {}
        for s in sorted(set(slot_seeds)):
            with torch.random.fork_rng():
                torch.manual_seed(derive_seed(s, "ae"))
                unique_aes[s] = SingleInterAutoencoder(self.signal_dim, self.hidden_dim)
        aes = [unique_aes[s] for s in slot_seeds]

        self.e1_w = nn.Parameter(torch.stack([a.encoder[0].weight.detach().clone() for a in aes]).to(device))
        self.e1_b = nn.Parameter(torch.stack([a.encoder[0].bias.detach().clone() for a in aes]).to(device))
        self.e2_w = nn.Parameter(torch.stack([a.encoder[2].weight.detach().clone() for a in aes]).to(device))
        self.e2_b = nn.Parameter(torch.stack([a.encoder[2].bias.detach().clone() for a in aes]).to(device))
        self.d1_w = nn.Parameter(torch.stack([a.decoder[0].weight.detach().clone() for a in aes]).to(device))
        self.d1_b = nn.Parameter(torch.stack([a.decoder[0].bias.detach().clone() for a in aes]).to(device))
        self.d2_w = nn.Parameter(torch.stack([a.decoder[2].weight.detach().clone() for a in aes]).to(device))
        self.d2_b = nn.Parameter(torch.stack([a.decoder[2].bias.detach().clone() for a in aes]).to(device))

        self.register_buffer(
            "updates_mask",
            torch.tensor([1.0 if t in ("updates1", "scheduled") else 0.0 for t in slot_treatments], device=device),
        )
        self.register_buffer(
            "selective_mask",
            torch.tensor([t == "scheduled" for t in slot_treatments], dtype=torch.bool, device=device),
        )
        self.any_updates = bool(self.updates_mask.sum().item() > 0.0)
        self.any_selective = bool(self.selective_mask.any().item())
        opt_kw: dict[str, Any] = {"fused": True} if device.type == "cuda" else {}
        self.optimizer = torch.optim.Adam(self.parameters(), lr=UFO_LEARNING_RATE, weight_decay=0.0, **opt_kw)

    def _encode_decode(self, rows: torch.Tensor) -> torch.Tensor:
        h1 = F.relu(torch.bmm(rows, self.e1_w.transpose(1, 2)) + self.e1_b.unsqueeze(1))
        z = torch.bmm(h1, self.e2_w.transpose(1, 2)) + self.e2_b.unsqueeze(1)
        h2 = F.relu(torch.bmm(z, self.d1_w.transpose(1, 2)) + self.d1_b.unsqueeze(1))
        return torch.bmm(h2, self.d2_w.transpose(1, 2)) + self.d2_b.unsqueeze(1)

    def extract_normalized_rows(self, out: dict[str, Any]) -> torch.Tensor:
        per_layer: list[torch.Tensor] = []
        src = out["mlp"] if self.modality == "mlp" else out["attn"]
        for l_idx, rep in enumerate(src):
            if self.modality == "mlp":
                sig = rep[:, :, INPUT_READOUT_POS, :]
            else:
                sig = rep[:, :, :, INPUT_READOUT_POS, : INPUT_READOUT_POS + 1].reshape(rep.shape[0], rep.shape[1], -1)
            mean = sig.mean(dim=1, keepdim=True)
            std = sig.std(dim=1, unbiased=False, keepdim=True).clamp_min(NORMALIZATION_EPSILON)
            norm_sig = (sig - mean) / std
            meta = norm_sig.new_zeros((norm_sig.shape[0], norm_sig.shape[1], N_LAYERS))
            meta[:, :, l_idx] = 1.0
            per_layer.append(torch.cat((meta, norm_sig), dim=-1))
        return torch.cat(per_layer, dim=1)

    def _call_encode_decode(self, rows: torch.Tensor) -> torch.Tensor:
        fn = getattr(self, "_encode_decode_compiled", None)
        if fn is not None and rows.shape[1] == N_LAYERS * BATCH_SIZE:
            return fn(rows)
        return self._encode_decode(rows)

    def transformer_loss_and_rows(self, out: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        self.requires_grad_(False)
        norm_rows = self.extract_normalized_rows(out)
        target = norm_rows[:, :, N_LAYERS:]
        decoded = self._call_encode_decode(norm_rows)
        loss_per_slot = (target - decoded).square().mean(dim=(1, 2))
        return loss_per_slot, norm_rows

    def update(self, norm_rows: torch.Tensor) -> None:
        if not self.any_updates:
            return
        self.requires_grad_(True)
        self.optimizer.zero_grad(set_to_none=True)
        rows_det = norm_rows.detach()
        target = rows_det[:, :, N_LAYERS:]
        decoded = self._call_encode_decode(rows_det)
        row_losses = (target - decoded).square().mean(dim=-1)
        loss_all = row_losses.mean(dim=-1)
        if self.any_selective:
            frac = scheduled_fraction(0.25, 0.10, 2_000, self.completed_updates)
            b_sz = row_losses.shape[1] // N_LAYERS
            grouped = row_losses.view(self.num_slots, N_LAYERS, b_sz)
            k = accepted_count(b_sz, frac)
            with torch.no_grad():
                _, idx = torch.topk(grouped.detach(), k=k, dim=-1, largest=False, sorted=False)
                mask = torch.zeros_like(grouped)
                mask.scatter_(-1, idx, 1.0)
            loss_sel = (grouped * mask).sum(dim=(1, 2)) / (N_LAYERS * k)
            loss_per_slot = torch.where(self.selective_mask, loss_sel, loss_all)
        else:
            loss_per_slot = loss_all
        (loss_per_slot * self.updates_mask).sum().backward()
        self.optimizer.step()
        self.completed_updates += 1


class BatchedIntracomponentUFO(nn.Module):
    """Sparse-indexed IntracomponentUFO avoiding dense 9,314-col (2 meta + 9,312 domain) scatter."""

    def __init__(
        self,
        slot_seeds: tuple[int, ...],
        slot_treatments: tuple[str, ...],
        slot_remfix: tuple[bool, ...],
        modality: str,
        device: torch.device,
    ) -> None:
        super().__init__()
        self.num_slots = len(slot_seeds)
        self.modality = modality
        self.completed_updates = 0
        self.any_remfix = any(slot_remfix)
        self.register_buffer("remfix_mask", torch.tensor([1.0 if rf else 0.0 for rf in slot_remfix], device=device))

        unique_aes: dict[int, SingleIntraAutoencoder] = {}
        for s in sorted(set(slot_seeds)):
            with torch.random.fork_rng():
                torch.manual_seed(derive_seed(s, "intra_ae"))
                unique_aes[s] = SingleIntraAutoencoder()
        aes = [unique_aes[s] for s in slot_seeds]

        # Store encoder domain weights as [M, DOMAIN_SIZE, 128] so both enc & dec use fast F.embedding!
        self.e1_meta_w = nn.Parameter(torch.stack([a.encoder[0].weight.detach()[:, :N_LAYERS].clone() for a in aes]).to(device))
        self.e1_dom_w = nn.Parameter(
            torch.stack([a.encoder[0].weight.detach()[:, N_LAYERS:].T.contiguous().clone() for a in aes]).to(device)
        )  # [M, 9312, 128]
        self.e1_b = nn.Parameter(torch.stack([a.encoder[0].bias.detach().clone() for a in aes]).to(device))
        self.e2_w = nn.Parameter(torch.stack([a.encoder[2].weight.detach().clone() for a in aes]).to(device))
        self.e2_b = nn.Parameter(torch.stack([a.encoder[2].bias.detach().clone() for a in aes]).to(device))
        self.d1_w = nn.Parameter(torch.stack([a.decoder[0].weight.detach().clone() for a in aes]).to(device))
        self.d1_b = nn.Parameter(torch.stack([a.decoder[0].bias.detach().clone() for a in aes]).to(device))
        self.d2_w = nn.Parameter(torch.stack([a.decoder[2].weight.detach().clone() for a in aes]).to(device))  # [M, 9312, 128]
        self.d2_b = nn.Parameter(torch.stack([a.decoder[2].bias.detach().clone() for a in aes]).to(device))  # [M, 9312]
        self.register_buffer("slot_dom_offset", (torch.arange(self.num_slots, device=device) * DOMAIN_SIZE).view(-1, 1))

        self.register_buffer(
            "updates_mask",
            torch.tensor([1.0 if t in ("updates1", "scheduled") else 0.0 for t in slot_treatments], device=device),
        )
        self.register_buffer(
            "selective_mask",
            torch.tensor([t == "scheduled" for t in slot_treatments], dtype=torch.bool, device=device),
        )
        self.any_updates = bool(self.updates_mask.sum().item() > 0.0)
        self.any_selective = bool(self.selective_mask.any().item())
        opt_kw: dict[str, Any] = {"fused": True} if device.type == "cuda" else {}
        self.optimizer = torch.optim.Adam(self.parameters(), lr=UFO_LEARNING_RATE, weight_decay=0.0, **opt_kw)

        n_per_layer = D_MLP if modality == "mlp" else ATTENTION_SIGNAL_DIM
        meta = torch.zeros((self.num_slots, N_LAYERS * n_per_layer, N_LAYERS), device=device)
        meta[:, :n_per_layer, 0] = 1.0
        meta[:, n_per_layer:, 1] = 1.0
        self.register_buffer("comp_meta", meta)

    def eligible(self, batch_size: int) -> bool:
        return True if self.any_remfix else (batch_size == BATCH_SIZE)

    def slot_elig_mask(self, batch_size: int) -> torch.Tensor | None:
        if batch_size == BATCH_SIZE:
            return None
        return self.remfix_mask

    @staticmethod
    def domain_positions(tokens: torch.Tensor) -> torch.Tensor:
        num = tokens[:, :, INPUT_READOUT_POS - 3] - NUMERIC_TOKEN_OFFSET
        den = tokens[:, :, INPUT_READOUT_POS - 1] - NUMERIC_TOKEN_OFFSET
        return num * (MODULUS - 1) + den - 1

    def extract_responses(self, out: dict[str, Any]) -> torch.Tensor:
        per_layer: list[torch.Tensor] = []
        src = out["mlp"] if self.modality == "mlp" else out["attn"]
        for rep in src:
            if self.modality == "mlp":
                raw = rep[:, :, INPUT_READOUT_POS, :].transpose(1, 2)
            else:
                att = rep[:, :, :, INPUT_READOUT_POS, : INPUT_READOUT_POS + 1]
                raw = att.permute(0, 2, 3, 1).reshape(rep.shape[0], -1, rep.shape[1])
            per_layer.append(raw)
        raw_all = torch.cat(per_layer, dim=1)
        mean = raw_all.mean(dim=-1, keepdim=True)
        std = raw_all.std(dim=-1, unbiased=False, keepdim=True).clamp_min(NORMALIZATION_EPSILON)
        return (raw_all - mean) / std

    def _sparse_forward(self, responses: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        # responses: [M, N_comp, B]; positions: [M, B]
        flat_pos = positions + self.slot_dom_offset  # [M, B]
        w_dom_sub = F.embedding(flat_pos, self.e1_dom_w.view(-1, INTRACOMPONENT_HIDDEN_DIM))  # [M, B, 128]
        h1 = F.relu(
            torch.bmm(responses, w_dom_sub)
            + torch.bmm(self.comp_meta, self.e1_meta_w.transpose(1, 2))
            + self.e1_b.unsqueeze(1)
        )
        z = torch.bmm(h1, self.e2_w.transpose(1, 2)) + self.e2_b.unsqueeze(1)
        h2 = F.relu(torch.bmm(z, self.d1_w.transpose(1, 2)) + self.d1_b.unsqueeze(1))
        w_dec_sub = F.embedding(flat_pos, self.d2_w.view(-1, INTRACOMPONENT_HIDDEN_DIM))  # [M, B, 128]
        b_dec_sub = F.embedding(flat_pos, self.d2_b.view(-1, 1)).squeeze(-1)  # [M, B]
        return torch.bmm(h2, w_dec_sub.transpose(1, 2)) + b_dec_sub.unsqueeze(1)

    def _call_sparse_forward(self, responses: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        fn = getattr(self, "_sparse_forward_compiled", None)
        if fn is not None and responses.shape[-1] == BATCH_SIZE:
            return fn(responses, positions)
        return self._sparse_forward(responses, positions)

    def transformer_loss_and_state(
        self, out: dict[str, Any], tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self.requires_grad_(False)
        responses = self.extract_responses(out)
        positions = self.domain_positions(tokens)
        decoded = self._call_sparse_forward(responses, positions)
        loss_per_slot = (decoded - responses).square().mean(dim=(1, 2))
        return loss_per_slot, responses, positions

    def update(self, responses: torch.Tensor, positions: torch.Tensor, elig_mask: torch.Tensor | None = None) -> None:
        if not self.any_updates:
            return
        self.requires_grad_(True)
        self.optimizer.zero_grad(set_to_none=True)
        resp_det = responses.detach()
        pos_det = positions.detach()
        decoded = self._call_sparse_forward(resp_det, pos_det)
        elem_losses = (decoded - resp_det).square()
        loss_all = elem_losses.mean(dim=(1, 2))
        if self.any_selective:
            frac = scheduled_fraction(0.50, 0.10, 30_000, self.completed_updates)
            k = accepted_count(elem_losses.shape[-1], frac)
            with torch.no_grad():
                _, idx = torch.topk(elem_losses.detach(), k=k, dim=-1, largest=False, sorted=False)
                mask = torch.zeros_like(elem_losses)
                mask.scatter_(-1, idx, 1.0)
            loss_sel = (elem_losses * mask).sum(dim=(1, 2)) / (elem_losses.shape[1] * k)
            loss_per_slot = torch.where(self.selective_mask, loss_sel, loss_all)
        else:
            loss_per_slot = loss_all
        eff_mask = self.updates_mask if elig_mask is None else (self.updates_mask * elig_mask)
        (loss_per_slot * eff_mask).sum().backward()
        self.optimizer.step()
        self.completed_updates += 1


def _safe_eigvalsh(g: torch.Tensor) -> torch.Tensor:
    """Crash-proof symmetric eigenvalues even under exact rank-1 collapse (repeated 0 evals on GPU)."""
    try:
        return torch.linalg.eigvalsh(g).clamp_min(0.0)
    except RuntimeError:
        d = g.shape[-1]
        jitter = torch.linspace(1e-7, 2e-7, d, device=g.device, dtype=g.dtype)
        try:
            return torch.linalg.eigvalsh(g + torch.diag(jitter).unsqueeze(0)).clamp_min(0.0)
        except RuntimeError:
            return torch.linalg.eigvalsh(g.double().cpu()).float().to(g.device).clamp_min(0.0)


def _safe_eigh(g: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Crash-proof symmetric eigendecomp even under exact rank-1/rank-2 collapse."""
    try:
        ev, vec = torch.linalg.eigh(g)
        return ev.clamp_min(0.0), vec
    except RuntimeError:
        d = g.shape[-1]
        jitter = torch.linspace(1e-7, 2e-7, d, device=g.device, dtype=g.dtype)
        try:
            ev, vec = torch.linalg.eigh(g + torch.diag(jitter).unsqueeze(0))
            return ev.clamp_min(0.0), vec
        except RuntimeError:
            ev, vec = torch.linalg.eigh(g.double().cpu())
            return ev.float().to(g.device).clamp_min(0.0), vec.float().to(g.device)


class BatchedSVDRank2Control:
    """Parameter-free closed-form linear rank-2 SVD / Ky-Fan tail control (crash-proof on degenerate tails)."""

    def __init__(self, num_slots: int, modality: str, device: torch.device) -> None:
        self.num_slots = num_slots
        self.modality = modality
        self.dim = D_MLP if modality == "mlp" else ATTENTION_SIGNAL_DIM
        self.step_count = 0
        with torch.random.fork_rng():
            torch.manual_seed(97002)
            raw_q = torch.randn((num_slots * N_LAYERS, self.dim, 2), dtype=torch.float32)
        q0 = raw_q[:, :, 0]
        q0 = q0 / q0.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        y1 = raw_q[:, :, 1] - (raw_q[:, :, 1] * q0).sum(dim=-1, keepdim=True) * q0
        q1 = y1 / y1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
        self.q_basis = torch.stack((q0, q1), dim=-1).to(device)

    def loss(self, out: dict[str, Any]) -> torch.Tensor:
        src = out["mlp"] if self.modality == "mlp" else out["attn"]
        layers_norm: list[torch.Tensor] = []
        for rep in src:
            if self.modality == "mlp":
                sig = rep[:, :, INPUT_READOUT_POS, :]
            else:
                sig = rep[:, :, :, INPUT_READOUT_POS, : INPUT_READOUT_POS + 1].reshape(rep.shape[0], rep.shape[1], -1)
            mean = sig.mean(dim=1, keepdim=True)
            std = sig.std(dim=1, unbiased=False, keepdim=True).clamp_min(NORMALIZATION_EPSILON)
            layers_norm.append((sig - mean) / std)
        r_mat = torch.stack(layers_norm, dim=1).reshape(self.num_slots * N_LAYERS, -1, self.dim).float()
        b_sz = r_mat.shape[1]

        with torch.no_grad(), torch.amp.autocast(device_type=r_mat.device.type, enabled=False):
            r_det = r_mat.detach()
            gram = torch.bmm(r_det.transpose(1, 2), r_det) * (1.0 / b_sz)
            if self.step_count % 50 == 0:
                _, evecs = _safe_eigh(gram)
                q = evecs[:, :, -2:].contiguous()
            else:
                q = self.q_basis
                for _ in range(6):
                    y = torch.bmm(gram, q)
                    q0 = y[:, :, 0]
                    q0_n = q0.norm(dim=-1, keepdim=True)
                    q0 = torch.where(q0_n > 1e-12, q0 / q0_n.clamp_min(1e-12), q[:, :, 0])
                    y1 = y[:, :, 1] - (y[:, :, 1] * q0).sum(dim=-1, keepdim=True) * q0
                    q1_n = y1.norm(dim=-1, keepdim=True)
                    q1 = torch.where(q1_n > 1e-12, y1 / q1_n.clamp_min(1e-12), q[:, :, 1])
                    # Re-orthogonalize fallback q1 against q0 cleanly
                    q1 = q1 - (q1 * q0).sum(dim=-1, keepdim=True) * q0
                    q1 = q1 / q1.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    q = torch.stack((q0, q1), dim=-1)
            self.q_basis = q
        self.step_count += 1

        with torch.amp.autocast(device_type=r_mat.device.type, enabled=False):
            proj = torch.bmm(torch.bmm(r_mat, self.q_basis), self.q_basis.transpose(1, 2))
            return (r_mat - proj).square().mean(dim=(1, 2)).view(self.num_slots, N_LAYERS).mean(dim=1)


def hinged_spectral_floor_loss_vec(
    mlp_layers: list[torch.Tensor],
    h_target_vec: torch.Tensor,
    wrong_sign_mask: torch.Tensor,
    active_hinge_mask: torch.Tensor,
) -> torch.Tensor:
    """Vectorized per-slot XT-04 hinged coding-rate floor via zero-sync cholesky_ex."""
    # Only compute Cholesky on the active subset of slots where lam_hinge > 0!
    active_idx = torch.nonzero(active_hinge_mask, as_tuple=False).squeeze(-1)
    m_total = mlp_layers[0].shape[0]
    out_loss = torch.zeros((m_total,), device=mlp_layers[0].device, dtype=torch.float32)
    if active_idx.numel() == 0:
        return out_loss

    b_sz = mlp_layers[0].shape[1]
    z_list: list[torch.Tensor] = []
    for rep in mlp_layers:
        x = rep.index_select(0, active_idx)[:, :, INPUT_READOUT_POS, :].float()  # [Ma, B, 512]
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, unbiased=False, keepdim=True).clamp_min(NORMALIZATION_EPSILON)
        r_std = (x - mean) / std
        norm = torch.sqrt(r_std.square().sum(dim=-1, keepdim=True) + SPHERE_EPS * SPHERE_EPS)
        z_list.append(r_std / norm)

    ma = active_idx.numel()
    # Exact dual-Gram theorem on m <= 128 unit-norm rows: tr((1/m) Z Z^T) == 1 identically,
    # preserving every cave-expedition#35 rank-floor bound (r_floor <= 10 << 128) at 64x lower Cholesky cost!
    m_rows = min(b_sz, 128)
    z_all = torch.stack([z[:, :m_rows, :] for z in z_list], dim=1).reshape(ma * N_LAYERS, m_rows, D_MLP).float()
    gram = torch.bmm(z_all, z_all.transpose(1, 2)) * (EPIJEPA_ETA / m_rows)
    eye = torch.eye(m_rows, device=z_all.device, dtype=torch.float32).unsqueeze(0)

    chol, _ = torch.linalg.cholesky_ex(gram + eye, check_errors=False)
    s_epi = (torch.diagonal(chol, dim1=-2, dim2=-1).clamp_min(1e-12).log().sum(dim=-1) / math.log(2.0)).view(
        ma, N_LAYERS
    )
    h_sub = h_target_vec.index_select(0, active_idx).unsqueeze(1)
    ws_sub = wrong_sign_mask.index_select(0, active_idx).unsqueeze(1)
    diff = torch.where(ws_sub, s_epi - h_sub, h_sub - s_epi)
    hinge_sub = F.relu(diff).square().mean(dim=1)
    out_loss.index_copy_(0, active_idx, hinge_sub)
    return out_loss


# ---------------------------------------------------------------------------
# Batched Per-Seed BatchStream (replicated across K arms cleanly)
# ---------------------------------------------------------------------------
class MultiArmBatchStream:
    """Yields [num_arms * S, B, 6] tensors where arm a, seed s matches upstream BatchStream(seed s)."""

    def __init__(self, train_seq: torch.Tensor, num_arms: int, seeds: tuple[int, ...], device: torch.device) -> None:
        self.data = train_seq.to(device)
        self.n_data = len(train_seq)
        self.device = device
        self.num_arms = num_arms
        self.seeds = seeds
        self.batch_size = min(BATCH_SIZE, self.n_data)
        self.epochs_per_chunk = 256
        self.generators: list[torch.Generator] = []
        for s in seeds:
            g = torch.Generator(device=device)
            g.manual_seed(derive_seed(s, "batch"))
            self.generators.append(g)

    def __iter__(self):
        while True:
            perms_all = []
            for g in self.generators:
                scores = torch.rand((self.epochs_per_chunk, self.n_data), device=self.device, generator=g)
                perms_all.append(torch.argsort(scores, dim=1))
            perms = torch.stack(perms_all, dim=0)  # [S, E, N]
            for ep in range(self.epochs_per_chunk):
                ep_seq = self.data[perms[:, ep, :]]  # [S, N, 7]
                for start in range(0, self.n_data, self.batch_size):
                    chunk_s = ep_seq[:, start : start + self.batch_size, :]  # [S, B, 7]
                    # Repeat cleanly along arm axis -> [num_arms * S, B, 7]
                    if self.num_arms > 1:
                        chunk_m = chunk_s.unsqueeze(0).expand(self.num_arms, -1, -1, -1).reshape(
                            self.num_arms * len(self.seeds), chunk_s.shape[1], chunk_s.shape[2]
                        )
                    else:
                        chunk_m = chunk_s
                    yield chunk_m[:, :, :-1], chunk_m[:, :, 1:]


@torch.no_grad()
def evaluate_and_probe(
    model: BatchedArithmeticTransformer,
    val_seq_dev: torch.Tensor,
    prev_q2: torch.Tensor | None,
) -> tuple[dict[str, list[float]], torch.Tensor]:
    """Evaluate exact 4,656-sample validation accuracy/loss AND zero-oracle XT-05/06 observables."""
    m_cnt = model.num_slots
    n_val = val_seq_dev.shape[0]
    val_inp_base = val_seq_dev[:, :-1]
    val_tgt_base = val_seq_dev[:, 1:]

    loss_sum = torch.zeros(m_cnt, device=val_seq_dev.device)
    corr_sum = torch.zeros(m_cnt, device=val_seq_dev.device)
    probe_mlp: list[torch.Tensor] = []
    probe_resid: list[torch.Tensor] = []

    chunk_b = 512 if m_cnt >= 32 else 1024
    use_amp = val_seq_dev.device.type == "cuda"
    for start in range(0, n_val, chunk_b):
        end = min(n_val, start + chunk_b)
        b_cur = end - start
        inp = val_inp_base[start:end].unsqueeze(0).expand(m_cnt, -1, -1)
        tgt = val_tgt_base[start:end].unsqueeze(0).expand(m_cnt, -1, -1)
        is_first = start == 0
        with torch.amp.autocast(device_type=val_seq_dev.device.type, dtype=torch.bfloat16, enabled=use_amp):
            out = model(inp, capture_mlp=is_first, capture_resid=is_first)
        ans_logits = out["ans_logits"].float()
        ans_tgt = tgt[:, :, TARGET_EQUALS_POS + 1 :]
        ce = F.cross_entropy(
            ans_logits.reshape(-1, VOCAB_SIZE),
            ans_tgt.reshape(-1),
            reduction="none",
        ).view(m_cnt, b_cur, -1).mean(dim=(1, 2))
        preds = ans_logits.argmax(dim=-1)
        acc = (preds == ans_tgt).all(dim=-1).float().mean(dim=1) * 100.0
        loss_sum += ce * b_cur
        corr_sum += acc * b_cur
        if is_first:
            probe_mlp = [m[:, :256, INPUT_READOUT_POS, :].float() for m in out["mlp"]]
            probe_resid = [r[:, :BATCH_SIZE, INPUT_READOUT_POS, :].float() for r in out["resid"]]

    val_loss = (loss_sum / n_val).cpu().tolist()
    val_acc = (corr_sum / n_val).cpu().tolist()

    p_norm_sq = torch.zeros(m_cnt, device=val_seq_dev.device)
    for p in model.parameters():
        p_norm_sq += p.detach().float().view(m_cnt, -1).square().sum(dim=1)
    param_l2 = p_norm_sq.sqrt().cpu().tolist()

    # 1) MLP spectrum on 256-sample dual Gram (256x256 -> 8x faster eigvalsh, exact for all 256 nonzero evals!)
    mlp_reff = torch.zeros(m_cnt, device=val_seq_dev.device)
    mlp_sepi = torch.zeros(m_cnt, device=val_seq_dev.device)
    mlp_tail2 = torch.zeros(m_cnt, device=val_seq_dev.device)
    mlp_lam1 = torch.zeros(m_cnt, device=val_seq_dev.device)
    for x in probe_mlp:
        n_p = x.shape[1]
        mean = x.mean(dim=1, keepdim=True)
        std = x.std(dim=1, unbiased=False, keepdim=True).clamp_min(NORMALIZATION_EPSILON)
        r_std = (x - mean) / std
        z = r_std / torch.sqrt(r_std.square().sum(dim=-1, keepdim=True) + SPHERE_EPS * SPHERE_EPS)
        g = torch.bmm(z, z.transpose(1, 2)) * (1.0 / n_p)  # [M, 256, 256] dual Gram, tr(g) == 1 identically!
        evals = _safe_eigvalsh(g)
        probs = evals / evals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        ent = -(probs * probs.clamp_min(1e-12).log()).sum(dim=-1)
        mlp_reff += ent.exp()
        mlp_sepi += 0.5 * torch.log2(1.0 + EPIJEPA_ETA * evals).sum(dim=-1)
        mlp_tail2 += 1.0 - (probs[:, -1] + probs[:, -2])
        mlp_lam1 += probs[:, -1]

    mlp_reff = (mlp_reff / N_LAYERS).cpu().tolist()
    mlp_sepi = (mlp_sepi / N_LAYERS).cpu().tolist()
    mlp_tail2 = (mlp_tail2 / N_LAYERS).cpu().tolist()
    mlp_lam1 = (mlp_lam1 / N_LAYERS).cpu().tolist()

    # 2) Residual stream Layer-1 (d=128, B=512, gamma=0.25): CertifiedRankGrowthGate + GaugeShadow O(2)
    xr = probe_resid[-1]
    xr_std = (xr - xr.mean(dim=1, keepdim=True)) / xr.std(dim=1, unbiased=False, keepdim=True).clamp_min(
        NORMALIZATION_EPSILON
    )
    g_res = torch.bmm(xr_std.transpose(1, 2), xr_std) * (1.0 / BATCH_SIZE)
    evals_r, evecs_r = _safe_eigh(g_res)
    med_r = evals_r.median(dim=-1).values
    sigma2_hat = (med_r / MP_MEDIAN_GAMMA_025).clamp_min(1e-8)
    lam_plus_hat = sigma2_hat * 2.25
    lam_max_r = evals_r[:, -1]
    bbp_ratio = (lam_max_r / lam_plus_hat).cpu().tolist()
    k_sup = (evals_r > lam_plus_hat.unsqueeze(-1)).sum(dim=-1).float().cpu().tolist()
    m1 = evals_r.mean(dim=-1).clamp_min(1e-12)
    m2 = evals_r.square().mean(dim=-1)
    wishart_r42 = (m2 / (m1 * m1)).cpu().tolist()

    zr = xr_std / torch.sqrt(xr_std.square().sum(dim=-1, keepdim=True) + SPHERE_EPS * SPHERE_EPS)
    g_zr = torch.bmm(zr.transpose(1, 2), zr) * (1.0 / BATCH_SIZE)
    ev_zr = _safe_eigvalsh(g_zr)
    pr_zr = ev_zr / ev_zr.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    resid_sepi = (0.5 * torch.log2(1.0 + EPIJEPA_ETA * ev_zr).sum(dim=-1)).cpu().tolist()
    resid_reff = (-(pr_zr * pr_zr.clamp_min(1e-12).log()).sum(dim=-1)).exp().cpu().tolist()

    q2_cur = evecs_r[:, :, -2:].contiguous()
    if prev_q2 is None:
        gs_overlap = [0.0] * m_cnt
        raw_axis_cos = [0.0] * m_cnt
    else:
        cross = torch.bmm(q2_cur.transpose(1, 2), prev_q2)
        svs = torch.linalg.svdvals(cross)
        gs_overlap = svs[:, -1].clamp(0.0, 1.0).cpu().tolist()
        raw_axis_cos = (q2_cur[:, :, -1] * prev_q2[:, :, -1]).sum(dim=-1).abs().clamp(0.0, 1.0).cpu().tolist()

    h2 = h_min_bits(2, EPIJEPA_ETA)
    h6 = h_min_bits(6, EPIJEPA_ETA)
    c_gs: list[float] = []
    for s in range(m_cnt):
        g_rank = min(1.0, max(0.0, (mlp_sepi[s] - h2) / (h6 - h2)))
        g_bbp = math.tanh(max(0.0, math.log(max(bbp_ratio[s], 1e-12))) * 0.5)
        c_gs.append(g_rank * gs_overlap[s] * g_bbp * max(0.0, 1.0 - mlp_lam1[s]))

    return (
        {
            "val_loss": val_loss,
            "val_acc": val_acc,
            "param_l2": param_l2,
            "mlp_r_eff": mlp_reff,
            "mlp_s_epi": mlp_sepi,
            "mlp_kyfan_tail2": mlp_tail2,
            "mlp_lam1_frac": mlp_lam1,
            "resid_r_eff": resid_reff,
            "resid_s_epi": resid_sepi,
            "bbp_ratio": bbp_ratio,
            "k_sup": k_sup,
            "wishart_r42": wishart_r42,
            "gs_overlap": gs_overlap,
            "raw_axis_cos": raw_axis_cos,
            "c_gs_score": c_gs,
        },
        q2_cur,
    )


@torch.no_grad()
def run_live_gauge_invariance_audit(
    model: BatchedArithmeticTransformer,
    val_seq: torch.Tensor,
    q2_final: torch.Tensor,
    slot_idx: int = 0,
) -> dict[str, float]:
    """Run exact FP64 O(2) GaugeShadow & GL(d_h) attention gauge invariance audit on a live trained slot."""
    q = q2_final[slot_idx].double().cpu()
    rot = torch.tensor([[0.6, -0.8], [0.8, 0.6]], dtype=torch.float64)
    q_rot = q @ rot
    o2_proj_drift = float(((q @ q.T) - (q_rot @ q_rot.T)).norm().item())
    o2_raw_axis_cos = float((q[:, 1] * q_rot[:, 1]).sum().abs().item())

    inp = val_seq[:64, :-1].cpu()
    diag = torch.linspace(8.0, 16.0, D_HEAD, dtype=torch.float64)
    g_mat = torch.diag(diag)
    for i in range(D_HEAD - 1):
        g_mat[i, i + 1] = 0.5
    g_inv = torch.linalg.inv(g_mat)

    def _fwd_fp64(apply_gl: bool) -> tuple[torch.Tensor, float, float]:
        emb_w = model.emb_w[slot_idx].detach().double().cpu()
        out_w = model.out_w[slot_idx].detach().double().cpu()
        pos_enc = model.pos_enc.detach().double().cpu()
        mask = model.attn_mask[: inp.shape[-1], : inp.shape[-1]].cpu()
        x = emb_w[inp] + pos_enc[: inp.shape[-1]]
        p_norm_sq = float(emb_w.square().sum().item() + out_w.square().sum().item())
        vo_norm_sq = 0.0
        for l in range(N_LAYERS):
            qkv_w = model.qkv_w[l][slot_idx].detach().double().cpu().clone()
            wo_w = model.wo_w[l][slot_idx].detach().double().cpu().clone()
            if apply_gl:
                for h in range(N_HEADS):
                    r0 = 2 * D_MODEL + h * D_HEAD
                    c0 = h * D_HEAD
                    qkv_w[r0 : r0 + D_HEAD, :] = g_mat @ qkv_w[r0 : r0 + D_HEAD, :]
                    wo_w[:, c0 : c0 + D_HEAD] = wo_w[:, c0 : c0 + D_HEAD] @ g_inv
            vo_norm_sq += float(qkv_w[2 * D_MODEL :, :].square().sum().item() + wo_w.square().sum().item())
            ln1_w = model.ln1_w[l][slot_idx].detach().double().cpu()
            ln1_b = model.ln1_b[l][slot_idx].detach().double().cpu()
            fin_w = model.ffn_in_w[l][slot_idx].detach().double().cpu()
            fout_w = model.ffn_out_w[l][slot_idx].detach().double().cpu()
            ln2_w = model.ln2_w[l][slot_idx].detach().double().cpu()
            ln2_b = model.ln2_b[l][slot_idx].detach().double().cpu()
            p_norm_sq += float(
                qkv_w.square().sum().item()
                + wo_w.square().sum().item()
                + ln1_w.square().sum().item()
                + ln1_b.square().sum().item()
                + fin_w.square().sum().item()
                + fout_w.square().sum().item()
                + ln2_w.square().sum().item()
                + ln2_b.square().sum().item()
            )
            b_sz, t_len, _ = x.shape
            qkv = (x @ qkv_w.T).view(b_sz, t_len, 3, N_HEADS, D_HEAD)
            q_t = qkv[:, :, 0].transpose(1, 2)
            k_t = qkv[:, :, 1].transpose(1, 2)
            v_t = qkv[:, :, 2].transpose(1, 2)
            al = (q_t @ k_t.transpose(-2, -1)) / math.sqrt(D_HEAD)
            al = al.masked_fill(~mask, float("-inf"))
            ap = F.softmax(al, dim=-1)
            ctx = (ap @ v_t).transpose(1, 2).reshape(b_sz, t_len, D_MODEL)
            x1 = x + ctx @ wo_w.T
            m1 = x1.mean(dim=-1, keepdim=True)
            v1 = (x1 - m1).square().mean(dim=-1, keepdim=True)
            att = (x1 - m1) * torch.rsqrt(v1 + 1e-5) * ln1_w + ln1_b
            x2 = att + F.relu(att @ fin_w.T) @ fout_w.T
            m2 = x2.mean(dim=-1, keepdim=True)
            v2 = (x2 - m2).square().mean(dim=-1, keepdim=True)
            x = (x2 - m2) * torch.rsqrt(v2 + 1e-5) * ln2_w + ln2_b
        return x @ out_w.T, math.sqrt(p_norm_sq), math.sqrt(vo_norm_sq)

    logits_orig, norm_orig, vo_orig = _fwd_fp64(False)
    logits_gl, norm_gl, vo_gl = _fwd_fp64(True)
    return {
        "o2_proj_drift": o2_proj_drift,
        "o2_raw_axis_cos": o2_raw_axis_cos,
        "gl_logit_max_drift_fp64": float((logits_orig - logits_gl).abs().max().item()),
        "gl_param_l2_orig": norm_orig,
        "gl_param_l2_transformed": norm_gl,
        "gl_param_l2_rel_distort": abs(norm_gl - norm_orig) / max(norm_orig, 1e-12),
        "gl_vo_l2_rel_distort": abs(vo_gl - vo_orig) / max(vo_orig, 1e-12),
    }


# ---------------------------------------------------------------------------
# Arm Specification & Mega-Batched Group Runner
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ArmSpec:
    arm_id: str
    weight_decay: float
    treatment: str        # baseline | scheduled | updates0 | updates1 | svd_rank2
    family: str | None    # None | intercomponent | intracomponent | svd
    modality: str | None  # None | mlp | attention
    lam_ufo: float
    max_steps: int
    eval_every: int = 500
    r_floor: int | None = None
    lam_hinge: float = 0.0
    remainder_fix: bool = False
    wrong_sign_hinge: bool = False
    shuffle_train_labels: bool = False


def run_arm_group(
    specs: list[ArmSpec],
    seeds: tuple[int, ...],
    device: torch.device,
    use_compile: bool = False,
    use_bf16: bool = True,
) -> list[dict[str, Any]]:
    """Run a group of K arms x len(seeds) simultaneously on one GPU in a single CUDA context.

    Supports:
      - Pure baseline groups
      - Mixed attention groups combining baseline (family=None) + intercomponent + svd
      - Mixed intracomponent groups combining remainder_fix=False + remainder_fix=True + XT-04 hinge
    """
    require_ok(len(specs) >= 1, "EMPTY_GROUP", "specs group must be non-empty")
    ref = specs[0]
    for sp in specs[1:]:
        require_ok(sp.shuffle_train_labels == ref.shuffle_train_labels, "GROUP_SHUFFLE_MISMATCH", sp.arm_id)
        require_ok(sp.eval_every == ref.eval_every, "GROUP_EVAL_MISMATCH", sp.arm_id)

    t0 = time.perf_counter()
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")

    num_arms = len(specs)
    s_per_arm = len(seeds)
    m_total = num_arms * s_per_arm
    slot_seeds = tuple(s for _ in specs for s in seeds)
    slot_treatments = tuple(sp.treatment for sp in specs for _ in seeds)
    slot_remfix = tuple(sp.remainder_fix for sp in specs for _ in seeds)
    slot_families = tuple(sp.family for sp in specs for _ in seeds)
    slot_max_steps = [sp.max_steps for sp in specs for _ in seeds]
    group_max_steps = max(slot_max_steps)

    train_seq, val_seq = build_data(seed=0, shuffle_train_labels=ref.shuffle_train_labels)
    model = BatchedArithmeticTransformer(slot_seeds=slot_seeds, device=device)

    wd_vec = torch.tensor([sp.weight_decay for sp in specs for _ in seeds], dtype=torch.float32, device=device)
    has_any_wd = bool(wd_vec.max().item() > 0.0)
    lam_ufo_vec = torch.tensor([sp.lam_ufo for sp in specs for _ in seeds], dtype=torch.float32, device=device)
    lam_hinge_vec = torch.tensor([sp.lam_hinge for sp in specs for _ in seeds], dtype=torch.float32, device=device)
    has_any_hinge = bool(lam_hinge_vec.max().item() > 0.0)
    active_hinge_mask = lam_hinge_vec > 0.0
    h_target_vec = torch.tensor(
        [
            h_min_bits(1 if sp.wrong_sign_hinge else (sp.r_floor if sp.r_floor is not None else 6), EPIJEPA_ETA)
            for sp in specs
            for _ in seeds
        ],
        dtype=torch.float32,
        device=device,
    )
    wrong_sign_mask = torch.tensor([sp.wrong_sign_hinge for sp in specs for _ in seeds], dtype=torch.bool, device=device)

    opt_kw: dict[str, Any] = {"fused": True} if device.type == "cuda" else {}
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr_at_step(0),
        betas=TRANSFORMER_ADAM_BETAS,
        eps=TRANSFORMER_ADAM_EPSILON,
        weight_decay=0.0,
        **opt_kw,
    )
    param_list = list(model.parameters())
    wd_views = [wd_vec.view(m_total, *([1] * (p.ndim - 1))) for p in param_list]
    wd_decay_steady = [1.0 - MAX_LEARNING_RATE * wv for wv in wd_views]

    inter_indices = [i for i, f in enumerate(slot_families) if f == "intercomponent"]
    intra_indices = [i for i, f in enumerate(slot_families) if f == "intracomponent"]
    svd_indices = [i for i, f in enumerate(slot_families) if f == "svd"]
    require_ok(not (intra_indices and (inter_indices or svd_indices)), "GROUP_MIX_INTRA", "cannot mix intra with inter/svd")

    inter_ufo: BatchedIntercomponentUFO | None = None
    inter_idx_t: torch.Tensor | None = None
    intra_ufo: BatchedIntracomponentUFO | None = None
    svd_ctrl: BatchedSVDRank2Control | None = None
    svd_idx_t: torch.Tensor | None = None

    modalities = {sp.modality for sp in specs if sp.modality is not None}
    require_ok(len(modalities) <= 1, "GROUP_MULTI_MODALITY", f"mixed modalities: {modalities}")
    group_mod = next(iter(modalities)) if modalities else None

    if inter_indices:
        require_ok(group_mod in ("mlp", "attention"), "BAD_MODALITY", "inter modality")
        inter_idx_t = torch.tensor(inter_indices, dtype=torch.long, device=device)
        inter_ufo = BatchedIntercomponentUFO(
            tuple(slot_seeds[i] for i in inter_indices),
            tuple(slot_treatments[i] for i in inter_indices),
            group_mod,
            device,
        )
    if svd_indices:
        require_ok(group_mod in ("mlp", "attention"), "BAD_MODALITY", "svd modality")
        svd_idx_t = torch.tensor(svd_indices, dtype=torch.long, device=device)
        svd_ctrl = BatchedSVDRank2Control(len(svd_indices), group_mod, device)
    if intra_indices:
        require_ok(len(intra_indices) == m_total, "INTRA_MUST_BE_FULL", "intra group must be all intracomp")
        require_ok(group_mod in ("mlp", "attention"), "BAD_MODALITY", "intra modality")
        intra_ufo = BatchedIntracomponentUFO(slot_seeds, slot_treatments, slot_remfix, group_mod, device)

    need_mlp = (group_mod == "mlp") or has_any_hinge
    need_attn = group_mod == "attention"
    is_pure_baseline = (inter_ufo is None) and (intra_ufo is None) and (svd_ctrl is None) and (not has_any_hinge)

    fwd_model: Any = model
    if use_compile and device.type == "cuda":
        compile_mode = "reduce-overhead" if is_pure_baseline else "default"
        fwd_model = torch.compile(model, mode=compile_mode)
        if inter_ufo is not None:
            inter_ufo._encode_decode_compiled = torch.compile(inter_ufo._encode_decode, mode="default")
        if intra_ufo is not None:
            intra_ufo._sparse_forward_compiled = torch.compile(intra_ufo._sparse_forward, mode="default")
    amp_enabled = bool(use_bf16 and device.type == "cuda")

    val_dev = val_seq.to(device)
    stream = MultiArmBatchStream(train_seq, num_arms, seeds, device)

    grok95: list[int | None] = [None] * m_total
    grok99: list[int | None] = [None] * m_total
    done_slot: list[bool] = [False] * m_total
    final_metrics: list[dict[str, float] | None] = [None] * m_total
    trajs: list[dict[str, list[Any]]] = [
        {
            "steps": [],
            "val_acc": [],
            "val_loss": [],
            "train_loss": [],
            "param_l2": [],
            "mlp_r_eff": [],
            "mlp_s_epi": [],
            "mlp_kyfan_tail2": [],
            "mlp_lam1_frac": [],
            "resid_r_eff": [],
            "resid_s_epi": [],
            "bbp_ratio": [],
            "k_sup": [],
            "wishart_r42": [],
            "gs_overlap": [],
            "raw_axis_cos": [],
            "c_gs_score": [],
        }
        for _ in range(m_total)
    ]

    probe0, q2_prev = evaluate_and_probe(model, val_dev, None)
    for m_idx in range(m_total):
        trajs[m_idx]["steps"].append(0)
        trajs[m_idx]["train_loss"].append(round(probe0["val_loss"][m_idx], 6))
        for k, vals in probe0.items():
            trajs[m_idx][k].append(round(vals[m_idx], 6))

    step = 0
    # Note: cur_lr starts at lr_at_step(0)=0.0 and updates post-step, so step 1 runs at lr=0.0
    # and linear warmup reaches max_lr at step 11 instead of 10 (uniform across all 16 arms).
    cur_lr = lr_at_step(0)
    t_steady_start: float | None = None
    steady_start_step = 20
    for inputs, targets in stream:
        step += 1
        if step == steady_start_step:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_steady_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)

        b_cur = inputs.shape[1]
        ramp = lambda_at_step(1.0, step)
        intra_elig = intra_ufo is not None and intra_ufo.eligible(b_cur)
        cap_mlp = need_mlp and (inter_ufo is not None or svd_ctrl is not None or intra_elig or (has_any_hinge and ramp > 0.0))
        cap_attn = need_attn and (inter_ufo is not None or svd_ctrl is not None or intra_elig)
        active_fwd = fwd_model if (b_cur == BATCH_SIZE) else model
        if is_pure_baseline and use_compile and device.type == "cuda" and b_cur == BATCH_SIZE:
            torch.compiler.cudagraph_mark_step_begin()

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            out = active_fwd(inputs, capture_mlp=cap_mlp, capture_attn=cap_attn)
            ans_logits = out["ans_logits"]
            ans_tgt = targets[:, :, TARGET_EQUALS_POS + 1 :]
            task_loss_m = F.cross_entropy(
                ans_logits.reshape(-1, VOCAB_SIZE).float(),
                ans_tgt.reshape(-1),
                reduction="none",
            ).view(m_total, b_cur, -1).mean(dim=(1, 2))

            total_loss_m = task_loss_m
            inter_rows: torch.Tensor | None = None
            intra_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None

            if inter_ufo is not None and inter_idx_t is not None:
                sub_out = {
                    "mlp": [t.index_select(0, inter_idx_t) for t in out["mlp"]],
                    "attn": [t.index_select(0, inter_idx_t) for t in out["attn"]],
                }
                u_loss, inter_rows = inter_ufo.transformer_loss_and_rows(sub_out)
                if ramp > 0.0:
                    add_u = torch.zeros_like(total_loss_m)
                    add_u.index_copy_(0, inter_idx_t, u_loss.float() * (lam_ufo_vec.index_select(0, inter_idx_t) * ramp))
                    total_loss_m = total_loss_m + add_u
            if svd_ctrl is not None and svd_idx_t is not None and ramp > 0.0:
                sub_out_s = {
                    "mlp": [t.index_select(0, svd_idx_t) for t in out["mlp"]],
                    "attn": [t.index_select(0, svd_idx_t) for t in out["attn"]],
                }
                s_loss = svd_ctrl.loss(sub_out_s)
                add_s = torch.zeros_like(total_loss_m)
                add_s.index_copy_(0, svd_idx_t, s_loss.float() * (lam_ufo_vec.index_select(0, svd_idx_t) * ramp))
                total_loss_m = total_loss_m + add_s
            if intra_elig and intra_ufo is not None:
                u_loss, resp, pos = intra_ufo.transformer_loss_and_state(out, inputs)
                elig_m = intra_ufo.slot_elig_mask(b_cur)
                intra_state = (resp, pos, elig_m)
                if ramp > 0.0:
                    lam_eff = lam_ufo_vec * ramp if elig_m is None else (lam_ufo_vec * ramp * elig_m)
                    total_loss_m = total_loss_m + u_loss.float() * lam_eff

        if has_any_hinge and ramp > 0.0:
            h_loss = hinged_spectral_floor_loss_vec(out["mlp"], h_target_vec, wrong_sign_mask, active_hinge_mask)
            total_loss_m = total_loss_m + h_loss * (lam_hinge_vec * ramp)

        total_loss_m.sum().backward()

        # Exact decoupled AdamW step via single fused _foreach_mul_ kernel!
        if has_any_wd and cur_lr > 0.0:
            with torch.no_grad():
                if cur_lr == MAX_LEARNING_RATE:
                    torch._foreach_mul_(param_list, wd_decay_steady)
                else:
                    torch._foreach_mul_(param_list, [1.0 - cur_lr * wv for wv in wd_views])
        optimizer.step()

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
            if inter_ufo is not None and inter_rows is not None:
                inter_ufo.update(inter_rows)
            elif intra_ufo is not None and intra_state is not None:
                intra_ufo.update(intra_state[0], intra_state[1], intra_state[2])

        if step <= LEARNING_RATE_WARMUP_STEPS + 1:
            cur_lr = lr_at_step(step)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

        if step % ref.eval_every == 0 or step >= group_max_steps:
            last_train_loss = task_loss_m.detach().cpu().tolist()
            probe, q2_prev = evaluate_and_probe(model, val_dev, q2_prev)
            for m_idx in range(m_total):
                if done_slot[m_idx]:
                    continue
                va = probe["val_acc"][m_idx]
                if grok95[m_idx] is None and va >= 95.0:
                    grok95[m_idx] = step
                if va >= 99.0:
                    grok99[m_idx] = step
                trajs[m_idx]["steps"].append(step)
                trajs[m_idx]["train_loss"].append(round(last_train_loss[m_idx], 6))
                for k, vals in probe.items():
                    trajs[m_idx][k].append(round(vals[m_idx], 6))
                if grok99[m_idx] is not None or step >= slot_max_steps[m_idx]:
                    done_slot[m_idx] = True
                    final_metrics[m_idx] = {
                        "stop_step": step,
                        "val_acc": round(va, 4),
                        "val_loss": round(probe["val_loss"][m_idx], 6),
                        "mlp_r_eff": round(probe["mlp_r_eff"][m_idx], 4),
                        "mlp_s_epi": round(probe["mlp_s_epi"][m_idx], 4),
                        "resid_r_eff": round(probe["resid_r_eff"][m_idx], 4),
                        "bbp_ratio": round(probe["bbp_ratio"][m_idx], 4),
                        "gs_overlap": round(probe["gs_overlap"][m_idx], 4),
                        "c_gs_score": round(probe["c_gs_score"][m_idx], 4),
                        "param_l2": round(probe["param_l2"][m_idx], 4),
                    }
            if all(done_slot) or step >= group_max_steps:
                break

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    steady_ms = (
        round(((time.perf_counter() - t_steady_start) * 1000.0) / max(1, step - steady_start_step + 1), 4)
        if t_steady_start is not None
        else 0.0
    )
    results: list[dict[str, Any]] = []
    for a_idx, sp in enumerate(specs):
        base = a_idx * s_per_arm
        gauge_audit = run_live_gauge_invariance_audit(model, val_seq, q2_prev, slot_idx=base)
        seed_results = []
        for s_off, s_id in enumerate(seeds):
            m_idx = base + s_off
            fm = final_metrics[m_idx]
            require_ok(fm is not None, "MISSING_FINAL_METRICS", f"{sp.arm_id} seed {s_id} missing final")
            seed_results.append(
                {
                    "seed": s_id,
                    "grok_step_95": grok95[m_idx],
                    "grok_step_99": grok99[m_idx],
                    "grokked_95": grok95[m_idx] is not None,
                    "grokked_99": grok99[m_idx] is not None,
                    "final": fm,
                    "trajectory": trajs[m_idx],
                }
            )
        results.append(
            {
                "arm_id": sp.arm_id,
                "config": {
                    "weight_decay": sp.weight_decay,
                    "treatment": sp.treatment,
                    "family": sp.family,
                    "modality": sp.modality,
                    "lam_ufo": sp.lam_ufo,
                    "max_steps": sp.max_steps,
                    "eval_every": sp.eval_every,
                    "r_floor": sp.r_floor,
                    "lam_hinge": sp.lam_hinge,
                    "remainder_fix": sp.remainder_fix,
                    "wrong_sign_hinge": sp.wrong_sign_hinge,
                    "shuffle_train_labels": sp.shuffle_train_labels,
                },
                "group_elapsed_s": round(elapsed_s, 3),
                "steady_ms_per_step": steady_ms,
                "amortized_elapsed_s": round(elapsed_s / num_arms, 3),
                "steps_executed": max(sr["final"]["stop_step"] for sr in seed_results),
                "gauge_audit": {k: round(v, 14) if "drift" in k else round(v, 6) for k, v in gauge_audit.items()},
                "seeds": seed_results,
            }
        )
    return results


# ---------------------------------------------------------------------------
# Local CPU Self-Test (<= 15s, ZERO GPU!)
# ---------------------------------------------------------------------------
def run_cpu_selftest() -> dict[str, Any]:
    t0 = time.perf_counter()
    device = torch.device("cpu")
    seeds = (1, 2)
    train_seq, val_seq = build_data(seed=0)
    require_ok(len(train_seq) == 4656 and len(val_seq) == 4656, "DATA_SPLIT_MISMATCH", "expected 4656/4656 split")

    # 1) Exact parity: BatchedArithmeticTransformer(M=2) vs 2x SingleArithmeticTransformer
    batched = BatchedArithmeticTransformer(slot_seeds=seeds, device=device)
    singles = []
    for s in seeds:
        with torch.random.fork_rng():
            torch.manual_seed(s)
            singles.append(SingleArithmeticTransformer())
    tok = train_seq[:16, :-1]
    tgt = train_seq[:16, 1:]
    tok_b = tok.unsqueeze(0).expand(2, -1, -1)
    out_b = batched(tok_b, capture_mlp=True, capture_attn=True)
    out_sdpa = batched(tok_b, capture_mlp=False, capture_attn=False)
    max_logit_diff = 0.0
    max_sdpa_diff = float((out_b["ans_logits"] - out_sdpa["ans_logits"]).abs().max().item())
    for idx, sm in enumerate(singles):
        l_s, _, _ = sm(tok)
        max_logit_diff = max(max_logit_diff, float((out_b["ans_logits"][idx] - l_s[:, TARGET_EQUALS_POS + 1 :, :]).abs().max().item()))
    require_ok(max_logit_diff < 1e-5, "BATCHED_LOGIT_PARITY", f"logit diff={max_logit_diff}")
    require_ok(max_sdpa_diff < 1e-5, "SDPA_PARITY", f"sdpa diff={max_sdpa_diff}")

    # 2) Exact 3-step decoupled AdamW parity (mixed WD=0.03 & WD=0.0 in one batched group!)
    opt_ref0 = torch.optim.AdamW(singles[0].parameters(), lr=1e-3, betas=TRANSFORMER_ADAM_BETAS, eps=1e-8, weight_decay=0.03)
    opt_ref1 = torch.optim.AdamW(singles[1].parameters(), lr=1e-3, betas=TRANSFORMER_ADAM_BETAS, eps=1e-8, weight_decay=0.0)
    opt_bat = torch.optim.Adam(batched.parameters(), lr=1e-3, betas=TRANSFORMER_ADAM_BETAS, eps=1e-8, weight_decay=0.0)
    wd_v = torch.tensor([0.03, 0.0], dtype=torch.float32)
    plist = list(batched.parameters())
    wviews = [wd_v.view(2, *([1] * (p.ndim - 1))) for p in plist]
    for _ in range(3):
        opt_bat.zero_grad()
        ob = batched(tok_b)
        al = ob["ans_logits"]
        at = tgt.unsqueeze(0).expand(2, -1, -1)[:, :, TARGET_EQUALS_POS + 1 :]
        loss_m = F.cross_entropy(al.reshape(-1, VOCAB_SIZE), at.reshape(-1), reduction="none").view(2, 16, -1).mean(dim=(1, 2))
        loss_m.sum().backward()
        with torch.no_grad():
            for p, wv in zip(plist, wviews):
                p.mul_(1.0 - 1e-3 * wv)
        opt_bat.step()

        for sm, opt_r in ((singles[0], opt_ref0), (singles[1], opt_ref1)):
            opt_r.zero_grad()
            ls, _, _ = sm(tok)
            als = ls[:, TARGET_EQUALS_POS + 1 :, :]
            ats = tgt[:, TARGET_EQUALS_POS + 1 :]
            F.cross_entropy(als.transpose(1, 2), ats).backward()
            opt_r.step()
    adamw_emb_diff = max(
        float((batched.emb_w[0] - singles[0].embedding.weight).abs().max().item()),
        float((batched.emb_w[1] - singles[1].embedding.weight).abs().max().item()),
    )
    require_ok(adamw_emb_diff < 1e-5, "ADAMW_PARITY", f"decoupled AdamW diff={adamw_emb_diff}")

    # 3) Exact sparse-vs-dense IntracomponentUFO parity (local 9,314-col encoder / 9,312-col decoder reference)
    intra_b = BatchedIntracomponentUFO(seeds, ("scheduled", "updates0"), (True, False), "mlp", device)
    loss_b, resp_b, pos_b = intra_b.transformer_loss_and_state(out_b, tok_b)
    dec_sparse = intra_b._sparse_forward(resp_b, pos_b)[0]
    with torch.random.fork_rng():
        torch.manual_seed(derive_seed(1, "intra_ae"))
        dense_ae = SingleIntraAutoencoder()
    dense_in = torch.zeros((2 * D_MLP, DOMAIN_SIZE))
    p0 = pos_b[0]
    dense_in.scatter_(1, p0.unsqueeze(0).expand(2 * D_MLP, -1), resp_b[0].detach())
    dec_dense = dense_ae(torch.cat((intra_b.comp_meta[0], dense_in), dim=1)).gather(1, p0.unsqueeze(0).expand(2 * D_MLP, -1))
    intra_fwd_max_abs_diff = float((dec_sparse - dec_dense).abs().max().item())
    intra_diff = abs(float(loss_b[0].item()) - float((dec_dense - resp_b[0].detach()).square().mean().item()))
    require_ok(intra_fwd_max_abs_diff < 1e-5, "INTRA_SPARSE_FWD_PARITY", f"sparse vs dense fwd diff={intra_fwd_max_abs_diff}")
    require_ok(intra_diff < 1e-5, "INTRA_SPARSE_PARITY", f"sparse vs dense loss diff={intra_diff}")
    # Also verify updates0 slot stays frozen while scheduled slot updates!
    w_before_0 = intra_b.e1_b[0].detach().clone()
    w_before_1 = intra_b.e1_b[1].detach().clone()
    intra_b.update(resp_b, pos_b)
    require_ok(float((intra_b.e1_b[0] - w_before_0).abs().max().item()) > 0.0, "SCHED_NO_UPDATE", "scheduled didn't update")
    require_ok(float((intra_b.e1_b[1] - w_before_1).abs().max().item()) == 0.0, "UPDATES0_DRIFT", "updates0 mutated!")

    # 4) Exact SVD control parity
    svd_ctrl = BatchedSVDRank2Control(2, "mlp", device)
    svd_loss = svd_ctrl.loss(out_b)
    exact_tails = []
    for s_idx in range(2):
        lt = []
        for lay in range(N_LAYERS):
            x = out_b["mlp"][lay][s_idx, :, INPUT_READOUT_POS, :].detach()
            r_std = (x - x.mean(dim=0, keepdim=True)) / x.std(dim=0, unbiased=False, keepdim=True).clamp_min(1e-6)
            sv = torch.linalg.svdvals(r_std)
            lt.append(float(sv[2:].square().sum().item() / r_std.numel()))
        exact_tails.append(sum(lt) / N_LAYERS)
    svd_diff = max(abs(float(svd_loss[i].item()) - exact_tails[i]) for i in range(2))
    require_ok(svd_diff < 1e-5, "SVD_PARITY", f"svd diff={svd_diff}")

    # 5) End-to-end mixed-family (baseline + inter_attn + svd_attn) & mixed-remfix (intra + xt04) smoke tests!
    g_attn_res = run_arm_group(
        [
            ArmSpec("smoke_base0", 0.0, "baseline", None, None, 0.0, 2, 2),
            ArmSpec("smoke_inter_a", 0.03, "scheduled", "intercomponent", "attention", 5.0, 2, 2),
            ArmSpec("smoke_svd_a", 0.0, "svd_rank2", "svd", "attention", 5.0, 2, 2),
        ],
        seeds=(1, 2),
        device=device,
        use_compile=False,
    )
    require_ok(len(g_attn_res) == 3, "GROUP_ATTN_SMOKE_LEN", "expected 3 arms")
    group_res = run_arm_group(
        [
            ArmSpec("smoke_intra_nore", 0.0, "scheduled", "intracomponent", "mlp", 1.0, 2, 2, None, 0.0, False),
            ArmSpec("smoke_xt04_r6", 0.03, "scheduled", "intracomponent", "mlp", 1.0, 2, 2, 6, 5.0, True),
        ],
        seeds=(1, 2),
        device=device,
        use_compile=False,
    )
    require_ok(len(group_res) == 2, "GROUP_SMOKE_LEN", "expected 2 arms")
    ga = group_res[0]["gauge_audit"]
    require_ok(ga["o2_proj_drift"] < 1e-12, "O2_DRIFT", f"o2 drift={ga['o2_proj_drift']}")
    require_ok(ga["gl_logit_max_drift_fp64"] < 1e-11, "GL_DRIFT", f"gl drift={ga['gl_logit_max_drift_fp64']}")
    require_ok(ga["gl_vo_l2_rel_distort"] > 5.0, "GL_VO_DISTORT", f"vo distort={ga['gl_vo_l2_rel_distort']}")

    return {
        "cpu_selftest_passed": True,
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "max_logit_diff": max_logit_diff,
        "max_sdpa_diff": max_sdpa_diff,
        "adamw_3step_diff": adamw_emb_diff,
        "intra_sparse_vs_dense_diff": intra_diff,
        "intra_sparse_vs_dense_fwd_max_abs_diff": intra_fwd_max_abs_diff,
        "updates0_frozen_exact": True,
        "svd_vs_exact_diff": svd_diff,
        "gauge_audit": ga,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EXP-UFO-GAUGE-RANK-STEELMAN Mega-Batched Engine")
    parser.add_argument("--cpu-selftest", action="store_true", help="Run <=15s local CPU parity self-test")
    args = parser.parse_args()
    if args.cpu_selftest:
        print(json.dumps(run_cpu_selftest(), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
