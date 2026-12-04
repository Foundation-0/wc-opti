#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Arm B: Real 2026 Frontier 3-Family Quantization & Zero-Op Gauge Validation on 96 GB Blackwell VRAM.

Targets three real ungated 2026 frontier architectures spanning all three V->O gauge symmetry classes:
  1. mistralai/Ministral-3-14B-Instruct-2512-BF16 (13.95B BF16, 40L, GQA 32Q/8KV d_h=128, SwiGLU):
       Unobstructed V->O -> Full GL(d_h) = U_{d_h} D*^{-1} zero-op gauge + up->down bilinear gauge.
  2. Qwen/Qwen3.5-27B (27.78B BF16, 64L: 48 Gated DeltaNet + 16 Gated Full-Attn 24Q/4KV d_h=256, SwiGLU):
       Double-width q_proj sigmoid output gate -> O(d_h) OBSTRUCTED, Diag(d_h) EXACT zero-op gauge
       + up->down bilinear gauge across all 64 layers + DeltaNet linear_attn quantization.
  3. google/gemma-4-31B-it (31.27B BF16, 60L, sliding d_h=256 + global d_h=512 w/ v_norm & k_eq_v, GeGLU):
       Parameterless v_norm -> non-orthogonal D OBSTRUCTED, O(d_h) EXACT zero-op gauge + up->down bilinear gauge.

Executes three strictly zero-leakage experiments per model on ONE 96 GB Blackwell GPU:
  - Part B1: Stratified per-layer held-out SQNR (early/mid/late x projections) comparing Id, S14+U_64,
      D*+U_64, D*+Id, Sinkhorn_JVP_U64, D*+SIH-Col(k=1,4) [raw & net 4.50 bpw], BW_16^int, + R5 controls.
  - Part B2: Real full-block zero-op algebraic gauge verification (0 extra runtime ops!):
      up->down `gauge_free_bilinear` + V->O 3-way symmetry test (GL(d_h) vs O(d_h) vs Diag(d_h) + obstructions + R5).
  - Part B3: Full-model ALL-LAYER held-out WikiText-2 test Perplexity / NLL delta (32 x 512 = 16,384 tokens,
      strictly disjoint from WikiText-2 train calibration) + real Blackwell 20 Hz NVML (tok/s, W, tok/J).
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import shutil
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import arm_a_blackwell_kernels as kern  # noqa: E402

RATE_SLOPE_DB_PER_BIT = 20.0 * math.log10(2.0)

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "ministral3_14b": {
        "hf_id": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
        "stratified_layers": [2, 19, 37],
        "has_bos": True,
        "bos_token_id": 1,
        "act_fn": "silu",
        "expected_vo_symmetry": "GL_dh",
    },
    "qwen35_27b": {
        "hf_id": "Qwen/Qwen3.5-27B",
        "stratified_layers": [2, 3, 31, 63],  # L2 linear_attn (DeltaNet) + L3/31/63 full_attention
        "has_bos": False,
        "bos_token_id": None,
        "act_fn": "silu",
        "expected_vo_symmetry": "Diag_dh_gated",
    },
    "gemma4_31b": {
        "hf_id": "google/gemma-4-31B-it",
        "stratified_layers": [2, 29, 57],
        "has_bos": True,
        "bos_token_id": 2,
        "use_chat_turn_prefix": True,
        "act_fn": "gelu_pytorch_tanh",
        "expected_vo_symmetry": "O_dh_vnorm",
    },
}

_CAL_PROMPTS: tuple[str, ...] = (
    "Householder reflections and Givens rotations preserve Euclidean norms because orthogonal matrices map the unit sphere onto itself without stretching principal axes. In block floating-point pipelines, power-of-two scaling constants prevent mantissa rounding drift across repeated transforms, ensuring exact round-trip orthogonality even in reduced-precision formats like brain float sixteen. Preconditioning a linear system with its regularized inverse covariance square root transforms anisotropic ellipsoidal level sets into nearly spherical geometry where iterative conjugate gradient methods converge rapidly.",
    "Modern GPU accelerators achieve peak matrix throughput only when data movement across high-bandwidth memory, level-two caches, shared static memory, and register files remains carefully balanced. Fusing elementwise transformations directly into matrix-multiplication epilogues or loading tiles once into registers eliminates redundant round-trips to global memory that otherwise starve tensor cores of operands. Memory coalescing requires adjacent threads within a warp to access contiguous addresses aligned to cache-line boundaries.",
    "Reed-Muller binary linear codes construct nested hierarchies of codewords by evaluating low-degree multivariate Boolean polynomials over every point of a finite binary vector space. The first-order code in sixteen coordinates contains thirty-two codewords with minimum Hamming distance eight, corresponding precisely to affine Boolean functions and their bitwise complements. Lifting these binary codewords into sixteen-dimensional Euclidean space yields the Barnes-Wall lattice with dense sphere packing.",
    "In transformer attention layers with grouped-query sharing, multiple query heads attend over a single key and value projection head to reduce key-value cache bandwidth during autoregressive decoding. Because the softmax weights combine value vectors linearly across sequence positions, any invertible linear transformation applied to the value output space cancels identically when its inverse multiplies the corresponding columns of the output projection matrix without altering attention logits.",
    "Diagonal preconditioning of weight matrices trades dynamic range between activations and weights prior to low-bit micro-block quantization. When input activation channels span several orders of magnitude due to residual stream sinks, dividing activations by the fourth root of channel variance while multiplying weight columns by the reciprocal factor balances quantization error across both operands according to the classical Cauchy-Schwarz equality condition.",
    "Alternating Sinkhorn scaling drives any strictly positive kernel matrix toward prescribed row and column marginals through repeated diagonal normalizations. In Hilbert projective geometry, each iteration contracts the cross-ratio metric strictly toward a unique stationary equilibrium independent of initialization. Power-Sinkhorn generalizes this iteration to minimize weighted quantization distortion functionals coupling input covariance and downstream Jacobian row sensitivities.",
    "Forward-mode automatic differentiation propagates primal values and directional tangents simultaneously through computational graphs using dual-number arithmetic. Unlike reverse-mode backpropagation, which must store intermediate activations across all layers for the backward pass, streaming directional derivatives requires zero activation cache memory while yielding unbiased stochastic trace estimators when probed with orthogonal Hadamard or Rademacher vectors.",
    "Compiler register allocators map unbounded virtual static single-assignment variables onto a fixed hardware register file without inserting spill loads or stores to local memory. Translation validation certifies each concrete allocation by checking interference invariants in a single linear pass, allowing a formal proof assistant to establish semantic preservation from intermediate representation down to target assembly instructions.",
    "Spectral analysis of high-dimensional sample covariance matrices follows the Marchenko-Pastur distribution when entries are independent with finite fourth moments. Adding a low-rank perturbation above the critical Baik-Ben Arous-Peche threshold causes an isolated outlier eigenvalue to detach cleanly from the bulk edge while its corresponding eigenvector aligns predictably with the true signal subspace.",
    "Micro-block floating-point quantization partitions every weight row into short contiguous groups of sixteen elements sharing an eight-bit floating-point exponent-mantissa scale alongside a per-row global scale. When a single channel carries extreme outlier energy exceeding the Voronoi cell boundary of a rotated block, isolating that channel in higher precision prevents uniform rotation matrices from smearing spike energy across clean neighboring blocks.",
    "Thermal throttling and dynamic clock boosting introduce systematic drift into sequential GPU kernel benchmarks unless paired treatments are scheduled symmetrically. The Thue-Morse sequence balances both linear and quadratic time moments between two alternating kernels across eight slots, canceling smooth temperature and voltage ramps identically without increasing total measurement time.",
    "SwiGLU feed-forward blocks compute the elementwise product of a smooth gated projection and an unconstrained linear up-projection before mapping back to the residual dimension via a down-projection. Because elementwise multiplication commutes with diagonal scaling on the linear branch, an arbitrary positive diagonal matrix can be folded between the up and down projections at strictly zero runtime arithmetic overhead.",
    "Lattice vector quantization achieves strictly lower normalized second moment than scalar quantization by replacing hypercubic Voronoi cells with tighter high-dimensional polytopes. In eight dimensions the Gosset lattice reduces quantization variance significantly, and in sixteen dimensions the Barnes-Wall lattice improves packing density further while admitting an exact thirty-two coset nearest-neighbor decoder based on first-order Reed-Muller codes.",
    "Hardware performance counters collected via Nsight Compute expose exact memory sector traffic, achieved streaming multiprocessor occupancy, instruction issue stall breakdowns, and register pressure per thread. Combining static cubin disassembly checks for zero local loads and stores with live counter measurements verifies that fused kernels operate close to the device memory bandwidth roofline.",
    "Rotary positional embeddings rotate consecutive pairs of query and key coordinates in two-dimensional planes at geometrically spaced angular frequencies. Any linear transformation commuting with all position-dependent rotations must lie in the centralizer of two-dimensional special orthogonal rotations, restricting invertible zero-op query-key gauges to scaled conformal plane transformations when normalization layers do not obstruct scaling.",
    "Deterministic software verification requires isolating execution environments from ambient site packages, bytecode caches, and floating-point nondeterminism. Running independent verification suites across standard, optimized, and strict warning-as-error interpreter flags while checking cryptographic digests guarantees reproducible scientific evidence across machines.",
)

_EVAL_PROMPTS: tuple[str, ...] = (
    "Quantum error correction protects encoded logical states against localized decoherence by measuring multi-qubit stabilizer syndromes that reveal error locations without collapsing the logical superposition. Surface codes arrange physical qubits on a two-dimensional lattice where plaquette and vertex parity checks detect bit-flip and phase-flip faults using strictly nearest-neighbor interactions.",
    "Astrophysical spectroscopy infers the chemical composition, radial velocity, and surface gravity of distant stars from narrow absorption lines imprinted across optical and infrared continua. High-resolution echelle spectrographs disperse starlight into stacked diffraction orders calibrated against thorium-argon emission lamps and stabilized laser frequency combs.",
    "Oceanic thermohaline circulation transports heat from equatorial latitudes toward polar basins through density-driven sinking of cold saline surface waters. Deep western boundary currents carry oxygenated bottom water along continental slopes while turbulent diapycnal mixing over rough submarine topography gradually returns dense fluid toward the upper pycnocline.",
    "Enzymatic catalysis accelerates biochemical reactions by stabilizing high-energy transition states inside structured active-site pockets lined with polar and hydrophobic amino acid side chains. Allosteric effectors binding at distal regulatory sites shift conformational equilibria across multisubunit protein complexes to modulate metabolic flux.",
    "Bridge engineers analyze aeroelastic flutter by coupling structural finite-element vibration modes with unsteady aerodynamic lift and pitching-moment coefficients measured in boundary-layer wind tunnels. Streamlined box-girder deck sections with tuned mass dampers raise critical flutter wind speeds well above extreme storm gusts.",
    "Monetary policy transmission operates through short-term interbank interest rates, sovereign yield curves, credit spreads, and exchange-rate expectations. Central banks monitor core inflation persistence alongside labor-market slack to anchor medium-term nominal expectations without inducing unnecessary financial instability.",
    "Seismic tomography reconstructs three-dimensional mantle velocity anomalies by inverting travel-time residuals from thousands of global earthquake ray paths recorded across broadband seismometer arrays. Subducting oceanic lithosphere appears as fast cold slabs descending through the transition zone while buoyant plumes manifest as slow low-velocity conduits.",
    "Compilers for functional programming languages apply continuation-passing style and closure conversion to turn nested lexical scopes into flat top-level procedures suitable for register machines. Escape analysis determines when heap-allocated closures can instead reside safely on the call stack, reducing garbage collection pause times.",
)


def require(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[{code}] {msg}")


def _nz(v: float, ndigits: int = 6) -> float:
    r = round(float(v), ndigits)
    return 0.0 if r == 0.0 else r


def _geomean_norm(v_f64: torch.Tensor, max_ratio: float = 0.0) -> torch.Tensor:
    clamped = torch.clamp(v_f64.to(torch.float64), min=1e-30)
    gm = torch.exp(torch.log(clamped).mean())
    normed = clamped / gm
    if max_ratio > 0.0:
        normed = torch.clamp(normed, min=1.0 / max_ratio, max=max_ratio)
        normed = normed / torch.exp(torch.log(normed).mean())
    return normed.to(torch.float32)


def build_u64_torch(device: torch.device) -> torch.Tensor:
    h16 = kern.build_had163_np()
    h4 = kern.build_walsh_np(4)
    u64 = np.kron(h4, h16)
    return torch.from_numpy(u64).to(device=device, dtype=torch.float32)


def build_orth_dh_torch(d_h: int, u64: torch.Tensor, dtype: Any = torch.float32) -> torch.Tensor:
    require(d_h % 64 == 0, "BAD_DH", f"d_h={d_h} not divisible by 64")
    k_blocks = d_h // 64
    h_blk = torch.from_numpy(kern.build_walsh_np(k_blocks)).to(device=u64.device, dtype=dtype)
    if dtype == torch.float64:
        u64_d = torch.from_numpy(np.kron(kern.build_walsh_np(4), kern.build_had163_np())).to(device=u64.device, dtype=torch.float64)
        return torch.kron(h_blk, u64_d).contiguous()
    return torch.kron(h_blk, u64.to(dtype)).contiguous()


def rot64(w: torch.Tensor, u64_t: torch.Tensor) -> torch.Tensor:
    m, k = w.shape
    return (w.reshape(m * (k // 64), 64) @ u64_t).reshape(m, k)


def unrot64(w: torch.Tensor, u64: torch.Tensor, wrong_inv: bool = False) -> torch.Tensor:
    m, k = w.shape
    mat = u64.T if wrong_inv else u64
    return (w.reshape(m * (k // 64), 64) @ mat).reshape(m, k)


def quantize_int4_g64_torch(x: torch.Tensor) -> torch.Tensor:
    m, k = int(x.shape[0]), int(x.shape[1])
    xb = x.to(torch.float32).reshape(m, k // 64, 64)
    scale = torch.clamp(xb.abs().amax(dim=-1, keepdim=True) / 7.0, min=1e-12).to(torch.float16).to(torch.float32)
    scale = torch.clamp(scale, min=1e-12)
    q = torch.clamp(torch.round(xb / scale), -7.0, 7.0)
    return (q * scale).reshape(m, k)


def quantize_nvfp4_fast(x: torch.Tensor) -> torch.Tensor:
    xf = x.to(torch.float32).contiguous()
    g_s = torch.clamp(xf.abs().amax(dim=-1) / (6.0 * 448.0), min=1e-12).contiguous()
    out = torch.empty_like(xf)
    kern.launch_nvfp4_g16(xf, g_s, out)
    return out


def quantize_bw16_fast(x: torch.Tensor, rm14_t: torch.Tensor) -> torch.Tensor:
    xf = x.to(torch.float32).contiguous()
    r_lat = 7.0 * (2.0 ** (12.0 / 16.0))
    g_s = torch.clamp(xf.abs().amax(dim=-1) / (r_lat * 448.0), min=1e-12).contiguous()
    out = torch.empty_like(xf)
    z_dummy = torch.empty((1,), device=x.device, dtype=torch.float32)
    kern.launch_bw16_int(xf, g_s, rm14_t, out, z_dummy, save_z=False)
    return out


def apply_quant(x: torch.Tensor, qname: str, rm14_t: torch.Tensor) -> torch.Tensor:
    if qname == "nvfp4_g16":
        return quantize_nvfp4_fast(x)
    if qname == "int4_g64":
        return quantize_int4_g64_torch(x)
    if qname == "bw16_g16":
        return quantize_bw16_fast(x, rm14_t)
    raise ValueError(f"Unknown quantizer {qname}")


def compute_two_sided_sinkhorn_torch(
    w_f32: torch.Tensor,
    sigma_in: torch.Tensor,
    h_out: torch.Tensor,
    iters: int = 20,
) -> tuple[torch.Tensor, torch.Tensor]:
    A = w_f32.to(torch.float64).pow(2)
    s = torch.clamp(sigma_in.to(torch.float64), min=1e-30)
    h = torch.clamp(h_out.to(torch.float64), min=1e-30)
    m, n = A.shape
    u = torch.ones(m, device=A.device, dtype=torch.float64)
    v = torch.ones(n, device=A.device, dtype=torch.float64)
    for _ in range(iters):
        av = torch.clamp(A @ v, min=1e-30)
        u = torch.sqrt(h / av)
        u = u / torch.exp(torch.log(torch.clamp(u, min=1e-30)).mean())
        atu = torch.clamp(A.T @ u, min=1e-30)
        v = torch.sqrt(s / atu)
        v = v / torch.exp(torch.log(torch.clamp(v, min=1e-30)).mean())
    L = torch.clamp(torch.sqrt(u), min=1.0 / 16.0, max=16.0).to(torch.float32)
    R = torch.clamp(torch.sqrt(v), min=1.0 / 16.0, max=16.0).to(torch.float32)
    return L, R


def quantize_weight_with_sih_col(
    w_f32: torch.Tensor,
    d_scale: torch.Tensor,
    sigma_cal: torch.Tensor,
    u64: torch.Tensor,
    qname: str,
    rm14_t: torch.Tensor,
    k_col: int,
) -> tuple[torch.Tensor, float]:
    m, k = w_f32.shape
    w_rms2 = w_f32.to(torch.float64).pow(2).mean(dim=0)
    imp = sigma_cal.to(torch.float64) * w_rms2
    top_idx = torch.topk(imp, k=k_col, largest=True).indices
    mask = torch.ones(k, device=w_f32.device, dtype=torch.bool)
    mask[top_idx] = False
    bulk_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)

    ws = w_f32 * d_scale[None, :]
    n_bulk = int(bulk_idx.numel())
    n_pad = (64 - (n_bulk % 64)) % 64
    w_bulk = torch.zeros((m, n_bulk + n_pad), device=w_f32.device, dtype=torch.float32)
    w_bulk[:, :n_bulk] = ws[:, bulk_idx]
    w_bulk_hat = unrot64(apply_quant(rot64(w_bulk, u64.T), qname, rm14_t), u64)[:, :n_bulk]

    w_out = torch.empty_like(ws)
    w_out[:, bulk_idx] = w_bulk_hat
    w_out[:, top_idx] = ws[:, top_idx].to(torch.float16).to(torch.float32)
    w_eff = w_out / d_scale[None, :]

    bulk_bpw = 4.25 if qname == "int4_g64" else 4.50
    idx_bits_total = k_col * math.ceil(math.log2(max(k, 2)))
    total_bits = (m * (n_bulk + n_pad) * bulk_bpw) + (m * k_col * 16.0) + idx_bits_total
    exact_bpw = total_bits / float(m * k)
    return w_eff, exact_bpw


def sqnr_and_l2(w_ref: torch.Tensor, w_eff: torch.Tensor, x_eval: torch.Tensor) -> tuple[float, float]:
    y_ref = x_eval @ w_ref.T
    y_err = x_eval @ (w_eff - w_ref).T
    sig_pow = float(y_ref.to(torch.float64).pow(2).sum().item())
    err_pow = float(y_err.to(torch.float64).pow(2).sum().item())
    rel_l2 = math.sqrt(err_pow / max(sig_pow, 1e-30))
    sqnr = 10.0 * math.log10(max(sig_pow, 1e-30) / max(err_pow, 1e-30))
    return rel_l2, sqnr


def discover_layer_linears(lay: Any) -> list[tuple[str, torch.nn.Linear]]:
    """Discover all quantizable Linear projections (in_features % 64 == 0) in a decoder layer."""
    found: list[tuple[str, torch.nn.Linear]] = []
    # Standard full attention
    attn = getattr(lay, "self_attn", None)
    if attn is not None:
        for pn in ("q_proj", "k_proj", "v_proj", "o_proj"):
            m = getattr(attn, pn, None)
            if isinstance(m, torch.nn.Linear) and (m.weight.shape[1] % 64 == 0):
                found.append((pn, m))
    # Hybrid Gated DeltaNet / Linear attention (Qwen3.5)
    lattn = getattr(lay, "linear_attn", None)
    if lattn is not None:
        for sub_name, m in lattn.named_children():
            if isinstance(m, torch.nn.Linear) and (m.weight.shape[1] % 64 == 0):
                found.append((f"linear_attn.{sub_name}", m))
    # Dense MLP
    mlp = getattr(lay, "mlp", None)
    if mlp is not None:
        for pn in ("gate_proj", "up_proj", "down_proj"):
            m = getattr(mlp, pn, None)
            if isinstance(m, torch.nn.Linear) and (m.weight.shape[1] % 64 == 0):
                found.append((pn, m))
    return found


def build_safetensors_key_map(snap_dir: Path) -> dict[str, Path]:
    idx_path = snap_dir / "model.safetensors.index.json"
    if idx_path.is_file():
        idx = json.loads(idx_path.read_text(encoding="utf-8"))
        return {k: snap_dir / v for k, v in idx["weight_map"].items()}
    single = snap_dir / "model.safetensors"
    require(single.is_file(), "MISSING_SAFETENSORS", f"No safetensors found in {snap_dir}")
    with safe_open(str(single), framework="pt", device="cpu") as f:
        return {k: single for k in f.keys()}


def restore_model_weights_from_disk(
    model: Any,
    target_param_names: list[str],
    weight_map: dict[str, Path],
    device: torch.device,
) -> float:
    t0 = time.monotonic()
    params_by_name = dict(model.named_parameters())
    by_file: dict[Path, list[tuple[str, str]]] = {}
    for pname in target_param_names:
        sf_key = pname
        if sf_key not in weight_map:
            candidates = [
                pname.replace("model.", "model.language_model.", 1),
                pname.replace("model.language_model.", "language_model.model.", 1),
                pname.replace("model.language_model.", "language_model.", 1),
                pname.replace("language_model.model.", "model.language_model.", 1),
            ]
            hit = next((c for c in candidates if c in weight_map), None)
            if hit is not None:
                sf_key = hit
            else:
                # Exact suffix match on layers.<id>.<rest> excluding vision and mtp heads
                m_part = pname.split("layers.", 1)
                matches = [
                    k for k in weight_map
                    if len(m_part) == 2 and k.endswith("layers." + m_part[1])
                    and "vision" not in k and not k.startswith("mtp.")
                ]
                require(len(matches) == 1, "SAFETENSORS_KEY_AMBIG", f"Cannot map {pname} -> {matches}")
                sf_key = matches[0]
        by_file.setdefault(weight_map[sf_key], []).append((pname, sf_key))

    with torch.no_grad():
        for sf_path, pairs in by_file.items():
            with safe_open(str(sf_path), framework="pt", device=str(device)) as f:
                for pname, sf_key in pairs:
                    params_by_name[pname].copy_(f.get_tensor(sf_key).to(dtype=torch.bfloat16))
    torch.cuda.synchronize()
    return time.monotonic() - t0


def prepare_wikitext2_chunks(
    tokenizer: Any,
    has_bos: bool,
    bos_id: int | None,
    n_chunks: int = 32,
    seq_len: int = 512,
    prefix_ids: list[int] | None = None,
) -> tuple[list[list[int]], list[list[int]], str, str]:
    from datasets import load_dataset

    ds_train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    ds_test = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    pfx = list(prefix_ids) if prefix_ids else ([int(bos_id)] if (has_bos and bos_id is not None) else [])
    body_len = seq_len - len(pfx)
    require(body_len >= 256, "BAD_PREFIX_LEN", f"Prefix too long: {len(pfx)}")

    def _chunk_split(ds: Any) -> tuple[list[list[int]], str]:
        text = "\n\n".join(x for x in ds["text"] if x and x.strip())
        ids = tokenizer.encode(text[:450_000], add_special_tokens=False)
        need = n_chunks * body_len
        require(len(ids) >= need, "WIKITEXT_TOO_SHORT", f"Got {len(ids)} tokens < {need}")
        chunks: list[list[int]] = []
        for i in range(n_chunks):
            c = pfx + [int(t) for t in ids[i * body_len : (i + 1) * body_len]]
            chunks.append(c)
        digest = hashlib.sha256(json.dumps(chunks).encode("utf-8")).hexdigest()
        return chunks, digest

    cal_chunks, cal_sha = _chunk_split(ds_train)
    test_chunks, test_sha = _chunk_split(ds_test)
    require(cal_sha != test_sha, "CAL_TEST_OVERLAP", "Cal and test hashes collided")
    return cal_chunks, test_chunks, cal_sha, test_sha


def eval_full_model_nll_and_nvml(
    model: Any,
    test_chunks: list[list[int]],
    device: torch.device,
    batch_size: int = 2,
    measure_nvml: bool = True,
    score_start_idx: int = 1,
) -> dict[str, Any]:
    total_nll = 0.0
    total_tokens = 0
    nvml = kern.SteadyNvmlMonitor(device_index=0, poll_hz=20.0) if measure_nvml else None
    torch.cuda.synchronize()
    t0 = time.monotonic()
    if nvml is not None:
        nvml.start()

    with torch.inference_mode():
        for i in range(0, len(test_chunks), batch_size):
            batch = torch.tensor(test_chunks[i : i + batch_size], dtype=torch.long, device=device)
            out = model(input_ids=batch, use_cache=False)
            logits = out.logits[:, score_start_idx - 1 : -1, :].to(torch.float32)
            targets = batch[:, score_start_idx:]
            loss_sum = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), reduction="sum")
            total_nll += float(loss_sum.item())
            total_tokens += int(targets.numel())
    torch.cuda.synchronize()
    eval_wall_s = time.monotonic() - t0
    nvml_tokens = total_tokens
    nvml_steps = len(test_chunks) // batch_size
    nvml_rec = None
    if nvml is not None:
        while (time.monotonic() - t0) < 2.15:
            with torch.inference_mode():
                batch = torch.tensor(test_chunks[:batch_size], dtype=torch.long, device=device)
                _ = model(input_ids=batch, use_cache=False)
            torch.cuda.synchronize()
            nvml_tokens += int(batch[:, score_start_idx:].numel())
            nvml_steps += 1
        nvml_rec = nvml.stop(steps=nvml_steps, total_tokens=nvml_tokens, total_gb=0.0)

    mean_nll = total_nll / float(total_tokens)
    ppl = math.exp(min(mean_nll, 80.0))
    tok_s = float(total_tokens) / max(eval_wall_s, 1e-9)
    res: dict[str, Any] = {
        "n_tokens": total_tokens,
        "mean_nll": _nz(mean_nll, 6),
        "ppl": _nz(ppl, 4),
        "wall_s": _nz(eval_wall_s, 3),
        "tok_per_s": _nz(tok_s, 2),
    }
    if nvml_rec is not None:
        res["nvml"] = nvml_rec
    return res


def get_language_backbone(model: Any) -> Any:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model") and hasattr(model.language_model, "model"):
        return model.language_model.model
    if hasattr(model, "language_model"):
        return model.language_model
    return model.model


def run_model_validation(model_key: str, out_dir: Path, cleanup_hf_cache: bool) -> dict[str, Any]:
    from huggingface_hub import snapshot_download
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    spec = MODEL_SPECS[model_key]
    hf_id = spec["hf_id"]
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = False
    u64 = build_u64_torch(device)
    rm14_t = torch.from_numpy(kern.build_rm14_np()).to(device=device, dtype=torch.float32)

    print(f"\n=== [Arm B] Downloading & Loading {hf_id} ===", flush=True)
    t_dl0 = time.monotonic()
    snap_path = Path(snapshot_download(repo_id=hf_id))
    dl_s = time.monotonic() - t_dl0
    print(f"[Arm B] {model_key} snapshot ready in {dl_s:.1f}s", flush=True)

    weight_map = build_safetensors_key_map(snap_path)
    tok = AutoTokenizer.from_pretrained(str(snap_path), local_files_only=True, use_fast=True)

    t_ld0 = time.monotonic()
    load_kw: dict[str, Any] = {"dtype": torch.bfloat16, "local_files_only": True, "device_map": "cuda:0"}
    try:
        model = AutoModelForCausalLM.from_pretrained(str(snap_path), **load_kw)
    except ValueError:
        model = AutoModelForImageTextToText.from_pretrained(str(snap_path), **load_kw)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    load_s = time.monotonic() - t_ld0
    vram_gb = torch.cuda.memory_allocated(device) / 1e9
    print(f"[Arm B] {model_key} loaded in {load_s:.1f}s | VRAM={vram_gb:.2f} GB", flush=True)

    backbone = get_language_backbone(model)
    n_layers = len(backbone.layers)

    mod_to_pname: dict[int, str] = {}
    for pname, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            mod_to_pname[id(mod)] = f"{pname}.weight"

    layer_info: list[dict[str, Any]] = []
    full_attn_count = 0
    linear_attn_count = 0
    v_norm_count = 0
    out_gate_count = 0
    v_proj_count = 0
    k_eq_v_count = 0

    for li, lay in enumerate(backbone.layers):
        attn = getattr(lay, "self_attn", None)
        lattn = getattr(lay, "linear_attn", None)
        if attn is not None:
            full_attn_count += 1
            has_vn = hasattr(attn, "v_norm") and getattr(attn, "v_norm") is not None
            has_vp = hasattr(attn, "v_proj") and getattr(attn, "v_proj") is not None
            q_out = int(attn.q_proj.weight.shape[0])
            k_out = int(attn.k_proj.weight.shape[0])
            o_in = int(attn.o_proj.weight.shape[1])
            has_out_gate = (q_out == 2 * o_in)  # Qwen3.5 double-width q_proj (query + sigmoid gate)
            d_h = int(getattr(attn, "head_dim", 128))
            n_q = o_in // d_h
            n_kv = k_out // d_h
            if has_vn:
                v_norm_count += 1
            if has_out_gate:
                out_gate_count += 1
            if has_vp:
                v_proj_count += 1
            else:
                k_eq_v_count += 1
            if not has_vp:
                vo_sym = "k_eq_v_no_v_proj"
            elif has_vn:
                vo_sym = "O_dh_vnorm"
            elif has_out_gate:
                vo_sym = "Diag_dh_gated"
            else:
                vo_sym = "GL_dh"
            layer_info.append({
                "layer": li,
                "kind": "full_attention",
                "has_v_norm": has_vn,
                "has_out_gate": has_out_gate,
                "has_v_proj": has_vp,
                "vo_symmetry": vo_sym,
                "head_dim": d_h,
                "n_q_heads": n_q,
                "n_kv_heads": n_kv,
                "gqa_group": max(1, n_q // max(n_kv, 1)),
            })
        else:
            linear_attn_count += 1
            layer_info.append({
                "layer": li,
                "kind": "linear_attention" if lattn is not None else "other",
                "has_v_norm": False,
                "has_out_gate": False,
                "has_v_proj": False,
                "vo_symmetry": "linear_attn_deltanet",
                "head_dim": 0,
                "n_q_heads": 0,
                "n_kv_heads": 0,
                "gqa_group": 1,
            })

    arch_summary = {
        "hf_id": hf_id,
        "n_layers": n_layers,
        "vram_bf16_gb": _nz(vram_gb, 2),
        "full_attn_layers": full_attn_count,
        "linear_attn_layers": linear_attn_count,
        "v_norm_layers": v_norm_count,
        "output_gated_attn_layers": out_gate_count,
        "v_proj_layers": v_proj_count,
        "k_eq_v_layers": k_eq_v_count,
        "head_dims_present": sorted({x["head_dim"] for x in layer_info if x["head_dim"] > 0}),
        "vo_symmetry_classes": sorted({x["vo_symmetry"] for x in layer_info}),
    }
    print(f"[Arm B] Arch: {arch_summary}", flush=True)

    # Disjoint calibration & eval corpora
    def _encode_prompts(prompts: tuple[str, ...], seq_len: int = 128) -> tuple[list[list[int]], str]:
        seqs = []
        for p in prompts:
            ids = [int(x) for x in tok.encode(p, add_special_tokens=False)]
            while len(ids) < seq_len:
                ids = ids + ids
            ids = ids[:seq_len]
            if spec["has_bos"] and spec["bos_token_id"] is not None:
                ids = [int(spec["bos_token_id"])] + ids
            seqs.append(ids)
        return seqs, hashlib.sha256(json.dumps(seqs).encode("utf-8")).hexdigest()

    # For instruction-tuned Gemma-4-31B-it, prepend native chat turn prefix so continuation tokens are in-distribution
    wt_prefix_ids: list[int] | None = None
    score_start_idx = 1
    if spec.get("use_chat_turn_prefix"):
        p_txt = tok.apply_chat_template(
            [{"role": "user", "content": "Write an encyclopedic article."}],
            tokenize=False,
            add_generation_prompt=True,
        )
        # Include empty thought tag so model is directly in answer channel
        p_txt = p_txt + "<|channel>thought\n<channel|>"
        wt_prefix_ids = [int(t) for t in tok.encode(p_txt, add_special_tokens=False)]
        score_start_idx = len(wt_prefix_ids)
        print(f"[Arm B] {model_key} using chat turn prefix len={len(wt_prefix_ids)} tokens (scoring strictly on held-out WikiText-2 body)", flush=True)

    cal_p_seqs, cal_p_sha = _encode_prompts(_CAL_PROMPTS, 128)
    eval_p_seqs, eval_p_sha = _encode_prompts(_EVAL_PROMPTS, 128)
    wt_cal_chunks, wt_test_chunks, wt_cal_sha, wt_test_sha = prepare_wikitext2_chunks(
        tok, bool(spec["has_bos"]), spec["bos_token_id"], n_chunks=32, seq_len=512, prefix_ids=wt_prefix_ids
    )

    strat_layers: list[int] = [l for l in spec["stratified_layers"] if l < n_layers]
    strat_mods: dict[tuple[int, str], torch.nn.Linear] = {}
    for li in strat_layers:
        for pn, m_obj in discover_layer_linears(backbone.layers[li]):
            strat_mods[(li, pn)] = m_obj

    def _capture_strat(seqs: list[list[int]], batch_size: int = 4) -> dict[tuple[int, str], torch.Tensor]:
        bufs: dict[tuple[int, str], list[torch.Tensor]] = {k: [] for k in strat_mods}
        hooks = []
        has_bos = bool(spec["has_bos"])
        for key, mod in strat_mods.items():
            def _mk(k_cap: tuple[int, str]) -> Any:
                def _pre(_m: Any, inp: tuple[Any, ...]) -> None:
                    x = inp[0].detach()
                    if has_bos and x.ndim == 3:
                        x = x[:, 1:, :]
                    bufs[k_cap].append(x.reshape(-1, x.shape[-1]).to(dtype=torch.float32, device="cpu"))
                return _pre
            hooks.append(mod.register_forward_pre_hook(_mk(key)))
        try:
            with torch.inference_mode():
                for i in range(0, len(seqs), batch_size):
                    batch = torch.tensor(seqs[i : i + batch_size], dtype=torch.long, device=device)
                    _ = model(input_ids=batch, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        return {k: torch.cat(v, dim=0) for k, v in bufs.items() if len(v) > 0}

    cal_acts = _capture_strat(cal_p_seqs, batch_size=4)
    eval_acts = _capture_strat(eval_p_seqs, batch_size=4)

    # -----------------------------------------------------------------------
    # PART B1: Stratified Per-Layer Projection SQNR
    # -----------------------------------------------------------------------
    print(f"[Arm B] Running Part B1 stratified projection SQNR ({len(cal_acts)} projections)...", flush=True)
    b1_per_proj: dict[str, Any] = {}
    act_fn = F.silu if spec["act_fn"] == "silu" else (lambda t: F.gelu(t, approximate="tanh"))

    for (li, pn), mod in strat_mods.items():
        if (li, pn) not in cal_acts:
            continue
        pkey = f"L{li}_{pn}"
        w_f32 = mod.weight.detach().to(device=device, dtype=torch.float32)
        x_cal = cal_acts[(li, pn)].to(device=device, dtype=torch.float32)
        x_eval = eval_acts[(li, pn)].to(device=device, dtype=torch.float32)
        m_out, k_in = w_f32.shape

        sigma_cal = torch.clamp(x_cal.to(torch.float64).pow(2).mean(dim=0), min=1e-30)
        w_rms = torch.clamp(w_f32.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30)
        sigma_cv = float((sigma_cal.std() / sigma_cal.mean()).item())
        kappa_sigma = float((sigma_cal.max() / sigma_cal.min()).item())

        d_s14 = _geomean_norm(sigma_cal.pow(0.25))
        d_star = _geomean_norm(sigma_cal.pow(0.25) * w_rms.pow(-0.5))

        lay = backbone.layers[li]
        if pn == "up_proj":
            w_gate = lay.mlp.gate_proj.weight.detach().to(device=device, dtype=torch.float32)
            w_down = lay.mlp.down_proj.weight.detach().to(device=device, dtype=torch.float32)
            g_act = act_fn(x_cal @ w_gate.T).to(torch.float64).pow(2).mean(dim=0)
            wd_col = w_down.to(torch.float64).pow(2).sum(dim=0)
            h_out = torch.clamp(g_act * wd_col, min=1e-30)
        elif pn == "gate_proj":
            w_gate = w_f32
            w_up = lay.mlp.up_proj.weight.detach().to(device=device, dtype=torch.float32)
            w_down = lay.mlp.down_proj.weight.detach().to(device=device, dtype=torch.float32)
            z = x_cal @ w_gate.T
            if spec["act_fn"] == "silu":
                sig = torch.sigmoid(z)
                dphi = sig * (1.0 + z * (1.0 - sig))
            else:
                c0 = math.sqrt(2.0 / math.pi)
                u_t = c0 * (z + 0.044715 * z.pow(3))
                th = torch.tanh(u_t)
                du = c0 * (1.0 + 3.0 * 0.044715 * z.pow(2))
                dphi = 0.5 * (1.0 + th) + 0.5 * z * (1.0 - th.pow(2)) * du
            up_val = x_cal @ w_up.T
            wd_col = w_down.to(torch.float64).pow(2).sum(dim=0)
            h_out = torch.clamp((dphi * up_val).to(torch.float64).pow(2).mean(dim=0) * wd_col, min=1e-30)
        elif pn == "v_proj" and layer_info[li]["has_v_proj"]:
            w_o = lay.self_attn.o_proj.weight.detach().to(device=device, dtype=torch.float32)
            d_h = layer_info[li]["head_dim"]
            n_kv = layer_info[li]["n_kv_heads"]
            grp = layer_info[li]["gqa_group"]
            wo_col = w_o.to(torch.float64).pow(2).sum(dim=0).reshape(n_kv, grp, d_h).sum(dim=1).reshape(-1)
            h_out = torch.clamp(wo_col, min=1e-30)
        else:
            h_out = torch.ones(m_out, device=device, dtype=torch.float64)

        L_sink, R_sink = compute_two_sided_sinkhorn_torch(w_f32, sigma_cal, h_out, iters=20)
        L_inv = 1.0 / L_sink
        R_inv = 1.0 / R_sink

        gen = torch.Generator(device="cpu").manual_seed(20261203 + li * 31 + sum(ord(c) for c in pn))
        perm = torch.randperm(k_in, generator=gen).to(device=device)
        d_star_shuf = d_star[perm]

        q_results: dict[str, Any] = {}
        for qn in ("nvfp4_g16", "int4_g64", "bw16_g16"):
            base_bpw = 4.25 if qn == "int4_g64" else 4.50
            ops_out: dict[str, Any] = {}

            def _eval_op(op_name: str, w_eff: torch.Tensor, bpw: float) -> None:
                l2, sq = sqnr_and_l2(w_f32, w_eff, x_eval)
                net_sq = sq - RATE_SLOPE_DB_PER_BIT * (bpw - base_bpw)
                ops_out[op_name] = {
                    "rel_l2": _nz(l2, 6),
                    "sqnr_db": _nz(sq, 4),
                    "bpw": _nz(bpw, 6),
                    "net_sqnr_db": _nz(net_sq, 4),
                }

            _eval_op("id", apply_quant(w_f32, qn, rm14_t), base_bpw)
            _eval_op("s14_u64", unrot64(apply_quant(rot64(w_f32 * d_s14[None, :], u64.T), qn, rm14_t), u64) / d_s14[None, :], base_bpw)
            _eval_op("d_star_id", apply_quant(w_f32 * d_star[None, :], qn, rm14_t) / d_star[None, :], base_bpw)
            _eval_op("d_star_u64", unrot64(apply_quant(rot64(w_f32 * d_star[None, :], u64.T), qn, rm14_t), u64) / d_star[None, :], base_bpw)
            ws_sink = (L_sink[:, None] * w_f32) * R_sink[None, :]
            w_sink_hat = (L_inv[:, None] * unrot64(apply_quant(rot64(ws_sink, u64.T), qn, rm14_t), u64)) * R_inv[None, :]
            _eval_op("sinkhorn_jvp_u64", w_sink_hat, base_bpw)

            for k_c in (1, 4):
                w_sih, bpw_sih = quantize_weight_with_sih_col(w_f32, d_star, sigma_cal, u64, qn, rm14_t, k_c)
                _eval_op(f"d_star_sih_col_k{k_c}", w_sih, bpw_sih)

            if qn == "nvfp4_g16":
                w_bad = unrot64(apply_quant(rot64(w_f32 * d_star[None, :], u64.T), qn, rm14_t), u64, wrong_inv=True) / d_star[None, :]
                _eval_op("r5_wrong_inv", w_bad, base_bpw)
                w_shuf = unrot64(apply_quant(rot64(w_f32 * d_star_shuf[None, :], u64.T), qn, rm14_t), u64) / d_star_shuf[None, :]
                _eval_op("r5_shuffled_cal", w_shuf, base_bpw)

            q_results[qn] = ops_out

        b1_per_proj[pkey] = {
            "shape": [int(m_out), int(k_in)],
            "sigma_cv": _nz(sigma_cv, 4),
            "kappa_sigma": float(f"{kappa_sigma:.4e}"),
            "quantizers": q_results,
        }

    b1_summary: dict[str, dict[str, dict[str, float]]] = {}
    for qn in ("nvfp4_g16", "int4_g64", "bw16_g16"):
        b1_summary[qn] = {}
        op_names = list(next(iter(b1_per_proj.values()))["quantizers"][qn].keys())
        for op in op_names:
            sqs = [p["quantizers"][qn][op]["sqnr_db"] for p in b1_per_proj.values()]
            nsqs = [p["quantizers"][qn][op]["net_sqnr_db"] for p in b1_per_proj.values()]
            l2s = [p["quantizers"][qn][op]["rel_l2"] for p in b1_per_proj.values()]
            b1_summary[qn][op] = {
                "mean_sqnr_db": _nz(statistics.mean(sqs), 4),
                "mean_net_sqnr_db": _nz(statistics.mean(nsqs), 4),
                "mean_rel_l2": _nz(statistics.mean(l2s), 6),
            }
    print(f"[Arm B] Part B1 NVFP4_g16 Net SQNR: { {k: v['mean_net_sqnr_db'] for k, v in b1_summary['nvfp4_g16'].items()} }", flush=True)

    # -----------------------------------------------------------------------
    # PART B2: Real Full-Block Zero-Op Algebraic Gauge Proof (up->down & 3-Way V->O)
    # -----------------------------------------------------------------------
    print(f"[Arm B] Running Part B2 full-block zero-op gauge tests on layers {strat_layers}...", flush=True)
    b2_blocks: dict[str, Any] = {}
    for li in strat_layers:
        lay = backbone.layers[li]
        x_cal = cal_acts[(li, "up_proj")].to(device=device, dtype=torch.float32)
        x_eval = eval_acts[(li, "up_proj")].to(device=device, dtype=torch.float32)
        w_gate = lay.mlp.gate_proj.weight.detach().to(device=device, dtype=torch.float32)
        w_up = lay.mlp.up_proj.weight.detach().to(device=device, dtype=torch.float32)
        w_down = lay.mlp.down_proj.weight.detach().to(device=device, dtype=torch.float32)

        def _mlp_eval(wg: torch.Tensor, wu: torch.Tensor, wd: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return (act_fn(x @ wg.T) * (x @ wu.T)) @ wd.T

        y_mlp_ref = _mlp_eval(w_gate, w_up, w_down, x_eval)
        y_mlp_pow = float(y_mlp_ref.to(torch.float64).pow(2).sum().item())

        sig_in = torch.clamp(x_cal.to(torch.float64).pow(2).mean(dim=0), min=1e-30)
        g_cal = act_fn(x_cal @ w_gate.T)
        u_cal = x_cal @ w_up.T
        sig_inter = torch.clamp((g_cal * u_cal).to(torch.float64).pow(2).mean(dim=0), min=1e-30)
        wd_rms = torch.clamp(w_down.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30)
        wd_col_e = torch.clamp(w_down.to(torch.float64).pow(2).sum(dim=0), min=1e-30)
        h_up = torch.clamp(g_cal.to(torch.float64).pow(2).mean(dim=0) * wd_col_e, min=1e-30)

        L_sink, R_sink = compute_two_sided_sinkhorn_torch(w_up, sig_in, h_up, iters=20)
        d_down_opt = _geomean_norm(sig_inter.pow(0.25) * wd_rms.pow(-0.5), max_ratio=16.0)
        L_d = 1.0 / d_down_opt

        y_pre_sink = _mlp_eval(w_gate, L_sink[:, None] * w_up, w_down * (1.0 / L_sink)[None, :], x_eval)
        y_pre_ld = _mlp_eval(w_gate, L_d[:, None] * w_up, w_down * d_down_opt[None, :], x_eval)
        pre_err_sink_f32 = float((y_pre_sink - y_mlp_ref).abs().max().item())
        pre_err_ld_f32 = float((y_pre_ld - y_mlp_ref).abs().max().item())

        xs64 = x_eval[:16].to(torch.float64)
        wg64, wu64, wd64, L64 = w_gate.to(torch.float64), w_up.to(torch.float64), w_down.to(torch.float64), L_d.to(torch.float64)
        y64_ref = (act_fn(xs64 @ wg64.T) * (xs64 @ wu64.T)) @ wd64.T
        y64_gau = (act_fn(xs64 @ wg64.T) * (xs64 @ (L64[:, None] * wu64).T)) @ (wd64 * (1.0 / L64)[None, :]).T
        pre_err_ld_f64 = float((y64_gau - y64_ref).abs().max().item())
        require(pre_err_ld_f64 <= 1e-10, "BILINEAR_GAUGE_FAIL", f"L{li} pre_err_ld_f64={pre_err_ld_f64}")

        mlp_quant_res: dict[str, Any] = {}
        d_in_gate = _geomean_norm(sig_in.pow(0.25) * torch.clamp(w_gate.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30).pow(-0.5))
        d_in_up = _geomean_norm(sig_in.pow(0.25) * torch.clamp(w_up.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30).pow(-0.5))

        for qn in ("nvfp4_g16", "int4_g64"):
            def _mlp_sqnr(wg_q: torch.Tensor, wu_q: torch.Tensor, wd_q: torch.Tensor) -> float:
                yh = _mlp_eval(wg_q, wu_q, wd_q, x_eval)
                ep = float((yh - y_mlp_ref).to(torch.float64).pow(2).sum().item())
                return _nz(10.0 * math.log10(max(y_mlp_pow, 1e-30) / max(ep, 1e-30)), 4)

            sq_id = _mlp_sqnr(apply_quant(w_gate, qn, rm14_t), apply_quant(w_up, qn, rm14_t), apply_quant(w_down, qn, rm14_t))
            sq_zop_sink = _mlp_sqnr(
                apply_quant(w_gate, qn, rm14_t),
                apply_quant(L_sink[:, None] * w_up, qn, rm14_t),
                apply_quant(w_down * (1.0 / L_sink)[None, :], qn, rm14_t),
            )
            sq_zop_dstar = _mlp_sqnr(
                apply_quant(w_gate, qn, rm14_t),
                apply_quant(L_d[:, None] * w_up, qn, rm14_t),
                apply_quant(w_down * d_down_opt[None, :], qn, rm14_t),
            )
            wg_r05 = unrot64(apply_quant(rot64(w_gate * d_in_gate[None, :], u64.T), qn, rm14_t), u64) / d_in_gate[None, :]
            wu_r05 = unrot64(apply_quant(rot64(w_up * d_in_up[None, :], u64.T), qn, rm14_t), u64) / d_in_up[None, :]
            wd_r05 = unrot64(apply_quant(rot64(w_down * d_down_opt[None, :], u64.T), qn, rm14_t), u64) / d_down_opt[None, :]
            sq_r05 = _mlp_sqnr(wg_r05, wu_r05, wd_r05)
            wu_gfb = unrot64(apply_quant(rot64((L_d[:, None] * w_up) * d_in_up[None, :], u64.T), qn, rm14_t), u64) / d_in_up[None, :]
            wd_gfb = unrot64(apply_quant(rot64(w_down * d_down_opt[None, :], u64.T), qn, rm14_t), u64)
            sq_r05_gfb = _mlp_sqnr(wg_r05, wu_gfb, wd_gfb)
            wg_sih, _ = quantize_weight_with_sih_col(w_gate, d_in_gate, sig_in, u64, qn, rm14_t, 4)
            wu_sink_u64 = unrot64(apply_quant(rot64((L_sink[:, None] * w_up) * R_sink[None, :], u64.T), qn, rm14_t), u64) / R_sink[None, :]
            wd_sink_u64 = unrot64(apply_quant(rot64(w_down * (1.0 / L_sink)[None, :], u64.T), qn, rm14_t), u64)
            sq_full_sih_sink = _mlp_sqnr(wg_sih, wu_sink_u64, wd_sink_u64)

            mlp_quant_res[qn] = {
                "id_sqnr_db": sq_id,
                "zero_op_bilinear_sinkhorn_sqnr_db": sq_zop_sink,
                "zero_op_bilinear_dstar_sqnr_db": sq_zop_dstar,
                "d_star_u64_r05_sqnr_db": sq_r05,
                "d_star_u64_plus_gfb_zero_down_scale_sqnr_db": sq_r05_gfb,
                "full_stack_sih_col_sinkhorn_gfb_sqnr_db": sq_full_sih_sink,
            }

        # --- B2b: Attention `V -> O` 3-Way Symmetry Verification (GL(d_h) vs O(d_h) vs Diag(d_h)) ---
        li_meta = layer_info[li]
        attn_res: dict[str, Any] = dict(li_meta)
        if li_meta["kind"] == "full_attention" and li_meta["has_v_proj"]:
            d_h = li_meta["head_dim"]
            n_q = li_meta["n_q_heads"]
            n_kv = li_meta["n_kv_heads"]
            grp = li_meta["gqa_group"]
            has_vn = li_meta["has_v_norm"]
            has_og = li_meta["has_out_gate"]
            v_norm_mod = getattr(lay.self_attn, "v_norm", None)

            w_v = lay.self_attn.v_proj.weight.detach().to(device=device, dtype=torch.float32)
            w_o = lay.self_attn.o_proj.weight.detach().to(device=device, dtype=torch.float32)
            x_v_cal = cal_acts[(li, "v_proj")].to(device=device, dtype=torch.float32)
            x_v_eval = eval_acts[(li, "v_proj")].to(device=device, dtype=torch.float32)

            # For Qwen3.5 output-gated full attention, extract real sigmoid(gate) from double-width q_proj!
            gate_eval = None
            gate_cal = None
            if has_og:
                w_q = lay.self_attn.q_proj.weight.detach().to(device=device, dtype=torch.float32)
                # Qwen3.5 splits q_proj output per head as (query, gate) -> shape (T, n_q, 2*d_h)
                qg_eval = (x_v_eval @ w_q.T).reshape(-1, n_q, 2 * d_h)
                gate_eval = torch.sigmoid(qg_eval[:, :, d_h:]).reshape(-1, n_q * d_h)
                qg_cal = (x_v_cal @ w_q.T).reshape(-1, n_q, 2 * d_h)
                gate_cal = torch.sigmoid(qg_cal[:, :, d_h:]).reshape(-1, n_q * d_h)

            def _vo_eval(wv_m: torch.Tensor, wo_m: torch.Tensor, x_in: torch.Tensor, g_in: torch.Tensor | None) -> torch.Tensor:
                v = (x_in @ wv_m.T).reshape(-1, n_kv, d_h)
                if has_vn and v_norm_mod is not None:
                    v = v_norm_mod(v.to(torch.bfloat16)).to(torch.float32)
                v_rep = v.unsqueeze(2).expand(-1, n_kv, grp, d_h).reshape(-1, n_q * d_h)
                if g_in is not None:
                    v_rep = v_rep * g_in
                return v_rep @ wo_m.T

            y_vo_ref = _vo_eval(w_v, w_o, x_v_eval, gate_eval)
            y_vo_pow = float(y_vo_ref.to(torch.float64).pow(2).sum().item())

            v_cal = (x_v_cal @ w_v.T).reshape(-1, n_kv, d_h)
            if has_vn and v_norm_mod is not None:
                v_cal = v_norm_mod(v_cal.to(torch.bfloat16)).to(torch.float32)
            v_rep_cal = v_cal.unsqueeze(2).expand(-1, n_kv, grp, d_h).reshape(-1, n_q * d_h)
            if gate_cal is not None:
                v_rep_cal = v_rep_cal * gate_cal
            sig_v = torch.clamp(v_rep_cal.to(torch.float64).pow(2).reshape(-1, n_kv, grp, d_h).mean(dim=(0, 2)), min=1e-30)

            wo_4d = w_o.reshape(w_o.shape[0], n_kv, grp, d_h)
            wo_rms = torch.clamp(wo_4d.to(torch.float64).pow(2).mean(dim=(0, 2)).sqrt(), min=1e-30)
            u_dh = build_orth_dh_torch(d_h, u64)
            wv_3d = w_v.reshape(n_kv, d_h, -1)

            d_kv = torch.stack([_geomean_norm(sig_v[h].pow(0.25) * wo_rms[h].pow(-0.5), max_ratio=16.0) for h in range(n_kv)], dim=0)
            d_kv_inv = 1.0 / d_kv

            wv_orth = torch.einsum("ab,hbc->hac", u_dh, wv_3d).reshape_as(w_v)
            wo_orth = torch.einsum("ohga,ab->ohgb", wo_4d, u_dh.T).reshape_as(w_o)
            wv_diag = (wv_3d * d_kv_inv[:, :, None]).reshape_as(w_v)
            wo_diag = (wo_4d * d_kv[None, :, None, :]).reshape_as(w_o)
            wv_gl = torch.einsum("ab,hbc->hac", u_dh, wv_3d * d_kv_inv[:, :, None]).reshape_as(w_v)
            wo_gl = torch.einsum("ohga,ab->ohgb", wo_4d * d_kv[None, :, None, :], u_dh.T).reshape_as(w_o)

            pre_err_orth = float((_vo_eval(wv_orth, wo_orth, x_v_eval, gate_eval) - y_vo_ref).abs().max().item())
            pre_err_diag = float((_vo_eval(wv_diag, wo_diag, x_v_eval, gate_eval) - y_vo_ref).abs().max().item())
            pre_err_gl = float((_vo_eval(wv_gl, wo_gl, x_v_eval, gate_eval) - y_vo_ref).abs().max().item())

            # R5 GQA rigidity control on active exact subgroup
            if li_meta["vo_symmetry"] == "GL_dh":
                w_test_v, w_test_o = wv_gl, wo_gl
            elif li_meta["vo_symmetry"] == "O_dh_vnorm":
                w_test_v, w_test_o = wv_orth, wo_orth
            else:
                w_test_v, w_test_o = wv_diag, wo_diag
            wo_rig_bad = w_test_o.reshape(w_o.shape[0], n_kv, grp, d_h).clone()
            wo_rig_bad[:, 0, 1 if grp >= 2 else 0, :] *= -1.0
            r5_gqa_rigidity_err = float((_vo_eval(w_test_v, wo_rig_bad.reshape_as(w_o), x_v_eval, gate_eval) - y_vo_ref).abs().max().item())

            # Exact FP64 equivalence on active symmetry subgroup (when no BF16-cast v_norm)
            exact_f64_err = None
            if not has_vn:
                xv64 = x_v_eval[:16].to(torch.float64)
                wv64 = w_v.to(torch.float64).reshape(n_kv, d_h, -1)
                wo64 = w_o.to(torch.float64).reshape(w_o.shape[0], n_kv, grp, d_h)
                u64_d = build_orth_dh_torch(d_h, u64, dtype=torch.float64)
                dk64 = d_kv.to(torch.float64)
                g64 = gate_eval[:16].to(torch.float64) if gate_eval is not None else None

                def _vo64(wvm: torch.Tensor, wom: torch.Tensor) -> torch.Tensor:
                    vv = (xv64 @ wvm.T).reshape(-1, n_kv, 1, d_h).expand(-1, n_kv, grp, d_h).reshape(-1, n_q * d_h)
                    if g64 is not None:
                        vv = vv * g64
                    return vv @ wom.T

                ref64 = _vo64(w_v.to(torch.float64), w_o.to(torch.float64))
                if not has_og:
                    wv64_act = torch.einsum("ab,hbc->hac", u64_d, wv64 * (1.0 / dk64)[:, :, None]).reshape(n_kv * d_h, -1)
                    wo64_act = torch.einsum("ohga,ab->ohgb", wo64 * dk64[None, :, None, :], u64_d.T).reshape(w_o.shape[0], n_q * d_h)
                else:
                    wv64_act = (wv64 * (1.0 / dk64)[:, :, None]).reshape(n_kv * d_h, -1)
                    wo64_act = (wo64 * dk64[None, :, None, :]).reshape(w_o.shape[0], n_q * d_h)
                exact_f64_err = float((_vo64(wv64_act, wo64_act) - ref64).abs().max().item())
                require(exact_f64_err <= 1e-10, "VO_ACTIVE_GAUGE_FAIL", f"L{li} {li_meta['vo_symmetry']} f64_err={exact_f64_err}")

            vo_quant_res: dict[str, Any] = {}
            for qn in ("nvfp4_g16", "int4_g64"):
                def _vo_sq(wv_q: torch.Tensor, wo_q: torch.Tensor) -> float:
                    yh = _vo_eval(wv_q, wo_q, x_v_eval, gate_eval)
                    ep = float((yh - y_vo_ref).to(torch.float64).pow(2).sum().item())
                    return _nz(10.0 * math.log10(max(y_vo_pow, 1e-30) / max(ep, 1e-30)), 4)

                vo_quant_res[qn] = {
                    "id_sqnr_db": _vo_sq(apply_quant(w_v, qn, rm14_t), apply_quant(w_o, qn, rm14_t)),
                    "quarot_r2_O_dh_sqnr_db": _vo_sq(apply_quant(wv_orth, qn, rm14_t), apply_quant(wo_orth, qn, rm14_t)),
                    "diag_only_sqnr_db": _vo_sq(apply_quant(wv_diag, qn, rm14_t), apply_quant(wo_diag, qn, rm14_t)),
                    "gl_dh_zero_op_sqnr_db": _vo_sq(apply_quant(wv_gl, qn, rm14_t), apply_quant(wo_gl, qn, rm14_t)),
                }

            attn_res.update({
                "pre_quant_max_abs_err_O_dh_f32": float(f"{pre_err_orth:.6e}"),
                "pre_quant_max_abs_err_Diag_dh_f32": float(f"{pre_err_diag:.6e}"),
                "pre_quant_max_abs_err_GL_dh_f32": float(f"{pre_err_gl:.6e}"),
                "active_subgroup_exact_f64_err": float(f"{exact_f64_err:.6e}") if exact_f64_err is not None else None,
                "v_norm_obstructs_nonorthogonal_D": bool(has_vn and pre_err_diag > 1e-2),
                "output_gate_obstructs_nondiagonal_O": bool(has_og and pre_err_orth > 1e-2),
                "r5_gqa_rigidity_err": float(f"{r5_gqa_rigidity_err:.6e}"),
                "quantizers": vo_quant_res,
            })

        b2_blocks[f"L{li}"] = {
            "mlp_bilinear_up_down": {
                "runtime_extra_ops": 0,
                "pre_quant_max_abs_err_sinkhorn_f32": float(f"{pre_err_sink_f32:.6e}"),
                "pre_quant_max_abs_err_dstar_f32": float(f"{pre_err_ld_f32:.6e}"),
                "pre_quant_max_abs_err_dstar_f64": float(f"{pre_err_ld_f64:.6e}"),
                "quantizers": mlp_quant_res,
            },
            "attn_v_to_o": attn_res,
        }

    cal_acts.clear()
    eval_acts.clear()
    gc.collect()
    torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # PART B3: Full-Model ALL-LAYER Held-Out WikiText-2 Perplexity / NLL + NVML
    # -----------------------------------------------------------------------
    print(f"[Arm B] Running Part B3 ALL-{n_layers}-LAYER WikiText-2 calibration & NLL/PPL...", flush=True)

    all_linears: list[tuple[int, str, torch.nn.Linear, str]] = []
    for li, lay in enumerate(backbone.layers):
        for pn, m_obj in discover_layer_linears(lay):
            all_linears.append((li, pn, m_obj, mod_to_pname[id(m_obj)]))

    target_param_names = [x[3] for x in all_linears]
    sigma_sum: dict[tuple[int, str], torch.Tensor] = {}
    sigma_cnt: dict[tuple[int, str], int] = {}
    gate_sq_sum: dict[int, torch.Tensor] = {}
    gate_sq_cnt: dict[int, int] = {}
    v_out_sq_sum: dict[int, torch.Tensor] = {}
    v_out_sq_cnt: dict[int, int] = {}

    hooks = []
    for li, pn, mod, _ in all_linears:
        k_dim = int(mod.weight.shape[1])
        sigma_sum[(li, pn)] = torch.zeros(k_dim, device=device, dtype=torch.float64)
        sigma_cnt[(li, pn)] = 0

        def _mk_pre(key: tuple[int, str]) -> Any:
            def _pre(_m: Any, inp: tuple[Any, ...]) -> None:
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
                sigma_sum[key] += x.pow(2).sum(dim=0)
                sigma_cnt[key] += int(x.shape[0])
            return _pre
        hooks.append(mod.register_forward_pre_hook(_mk_pre((li, pn))))

        if pn == "gate_proj":
            m_dim = int(mod.weight.shape[0])
            gate_sq_sum[li] = torch.zeros(m_dim, device=device, dtype=torch.float64)
            gate_sq_cnt[li] = 0

            def _mk_gate(l_cap: int) -> Any:
                def _post(_m: Any, _inp: Any, out: Any) -> None:
                    g = act_fn(out.detach().to(torch.float32)).reshape(-1, out.shape[-1]).to(torch.float64)
                    gate_sq_sum[l_cap] += g.pow(2).sum(dim=0)
                    gate_sq_cnt[l_cap] += int(g.shape[0])
                return _post
            hooks.append(mod.register_forward_hook(_mk_gate(li)))

        if pn == "v_proj":
            m_dim = int(mod.weight.shape[0])
            v_out_sq_sum[li] = torch.zeros(m_dim, device=device, dtype=torch.float64)
            v_out_sq_cnt[li] = 0

            def _mk_v(l_cap: int) -> Any:
                def _post(_m: Any, _inp: Any, out: Any) -> None:
                    v = out.detach().reshape(-1, out.shape[-1]).to(torch.float64)
                    v_out_sq_sum[l_cap] += v.pow(2).sum(dim=0)
                    v_out_sq_cnt[l_cap] += int(v.shape[0])
                return _post
            hooks.append(mod.register_forward_hook(_mk_v(li)))

    t_cal0 = time.monotonic()
    try:
        with torch.inference_mode():
            for i in range(0, len(wt_cal_chunks), 2):
                batch = torch.tensor(wt_cal_chunks[i : i + 2], dtype=torch.long, device=device)
                _ = model(input_ids=batch, use_cache=False)
    finally:
        for h in hooks:
            h.remove()
    cal_pass_s = time.monotonic() - t_cal0

    sigma_all = {k: torch.clamp(sigma_sum[k] / max(sigma_cnt[k], 1), min=1e-30) for k in sigma_sum}
    gate_sq_mean = {li: torch.clamp(gate_sq_sum[li] / max(gate_sq_cnt[li], 1), min=1e-30) for li in gate_sq_sum}
    v_out_sq_mean = {li: torch.clamp(v_out_sq_sum[li] / max(v_out_sq_cnt[li], 1), min=1e-30) for li in v_out_sq_sum}

    proj_outlier_scores: list[tuple[float, int, str]] = []
    for (li, pn), sig in sigma_all.items():
        scv = float((sig.std() / sig.mean()).item())
        proj_outlier_scores.append((scv, li, pn))
    proj_outlier_scores.sort(reverse=True)
    n_sih_targets = max(6, len(all_linears) // 12)
    sih_col_targets = {(li, pn) for _, li, pn in proj_outlier_scores[:n_sih_targets]}
    top10_outliers = [
        {"layer": li, "proj": pn, "sigma_cv": _nz(scv, 3)} for scv, li, pn in proj_outlier_scores[:10]
    ]
    print(f"[Arm B] Cal pass done in {cal_pass_s:.1f}s | Top outlier projs: {top10_outliers[:5]}", flush=True)

    bf16_eval = eval_full_model_nll_and_nvml(model, wt_test_chunks, device, batch_size=2, measure_nvml=True, score_start_idx=score_start_idx)
    print(f"[Arm B] {model_key} BF16 Ref: NLL={bf16_eval['mean_nll']} PPL={bf16_eval['ppl']} tok/s={bf16_eval['tok_per_s']}", flush=True)

    def _apply_full_model_arm(arm_name: str, qn: str) -> dict[str, Any]:
        t_q0 = time.monotonic()
        sih_count = 0
        gauge_up_down_count = 0
        gauge_vo_gl_count = 0
        gauge_vo_orth_count = 0
        gauge_vo_diag_count = 0
        bpw_num = 0.0
        bpw_den = 0.0
        base_bpw = 4.25 if qn == "int4_g64" else 4.50

        with torch.no_grad():
            for li, lay in enumerate(backbone.layers):
                li_meta = layer_info[li]
                use_zero_op = arm_name in ("d_star_u64_zero_op_gauge", "full_stack_sih_col_sinkhorn", "full_stack_bw16")
                use_sih_sink = arm_name in ("full_stack_sih_col_sinkhorn", "full_stack_bw16")

                # --- (A) Attention V -> O Zero-Op Gauge (respects exact 3-way symmetry!) ---
                vo_handled = False
                if use_zero_op and li_meta["kind"] == "full_attention" and li_meta["has_v_proj"]:
                    d_h = li_meta["head_dim"]
                    n_kv = li_meta["n_kv_heads"]
                    grp = li_meta["gqa_group"]
                    sym = li_meta["vo_symmetry"]
                    u_dh = build_orth_dh_torch(d_h, u64)

                    wv = lay.self_attn.v_proj.weight.detach().to(torch.float32)
                    wo = lay.self_attn.o_proj.weight.detach().to(torch.float32)
                    sig_vin = sigma_all[(li, "v_proj")]
                    dv_in = _geomean_norm(sig_vin.pow(0.25) * torch.clamp(wv.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30).pow(-0.5))

                    wv_3d = wv.reshape(n_kv, d_h, -1)
                    wo_4d = wo.reshape(wo.shape[0], n_kv, grp, d_h)

                    if sym == "GL_dh":
                        sig_vo = v_out_sq_mean[li].reshape(n_kv, d_h)
                        wo_rms = torch.clamp(wo_4d.to(torch.float64).pow(2).mean(dim=(0, 2)).sqrt(), min=1e-30)
                        d_kv = torch.stack([_geomean_norm(sig_vo[h].pow(0.25) * wo_rms[h].pow(-0.5), max_ratio=16.0) for h in range(n_kv)], dim=0)
                        wv_tr = torch.einsum("ab,hbc->hac", u_dh, wv_3d * (1.0 / d_kv)[:, :, None]).reshape_as(wv)
                        wo_tr = torch.einsum("ohga,ab->ohgb", wo_4d * d_kv[None, :, None, :], u_dh.T).reshape_as(wo)
                        wo_q_tr = apply_quant(wo_tr, qn, rm14_t)
                        gauge_vo_gl_count += 1
                    elif sym == "O_dh_vnorm":
                        wv_tr = torch.einsum("ab,hbc->hac", u_dh, wv_3d).reshape_as(wv)
                        wo_tr = torch.einsum("ohga,ab->ohgb", wo_4d, u_dh.T).reshape_as(wo)
                        wo_q_tr = apply_quant(wo_tr, qn, rm14_t)
                        gauge_vo_orth_count += 1
                    else:  # Diag_dh_gated (Qwen3.5 output sigmoid gate obstructs O(d_h); Diag(d_h) is exact!)
                        sig_vo = v_out_sq_mean[li].reshape(n_kv, d_h)
                        wo_rms = torch.clamp(wo_4d.to(torch.float64).pow(2).mean(dim=(0, 2)).sqrt(), min=1e-30)
                        d_kv = torch.stack([_geomean_norm(sig_vo[h].pow(0.25) * wo_rms[h].pow(-0.5), max_ratio=16.0) for h in range(n_kv)], dim=0)
                        wv_tr = (wv_3d * (1.0 / d_kv)[:, :, None]).reshape_as(wv)
                        wo_tr = (wo_4d * d_kv[None, :, None, :]).reshape_as(wo)
                        # On output-gated o_proj, Diag(d_h) replaces online D*_o while U_64 can still rotate online!
                        wo_q_tr = unrot64(apply_quant(rot64(wo_tr, u64.T), qn, rm14_t), u64)
                        gauge_vo_diag_count += 1

                    wv_q_tr = unrot64(apply_quant(rot64(wv_tr * dv_in[None, :], u64.T), qn, rm14_t), u64) / dv_in[None, :]
                    lay.self_attn.v_proj.weight.copy_(wv_q_tr.to(torch.bfloat16))
                    lay.self_attn.o_proj.weight.copy_(wo_q_tr.to(torch.bfloat16))
                    bpw_num += (wv.numel() + wo.numel()) * base_bpw
                    bpw_den += (wv.numel() + wo.numel())
                    vo_handled = True

                # --- (B) MLP up -> down gauge_free_bilinear (+ Sinkhorn_JVP_U64) ---
                up_down_handled = False
                if use_zero_op and hasattr(lay, "mlp") and hasattr(lay.mlp, "up_proj") and hasattr(lay.mlp, "down_proj"):
                    wu = lay.mlp.up_proj.weight.detach().to(torch.float32)
                    wd = lay.mlp.down_proj.weight.detach().to(torch.float32)
                    sig_in = sigma_all[(li, "up_proj")]
                    sig_inter = sigma_all[(li, "down_proj")]
                    wd_rms = torch.clamp(wd.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30)
                    d_down_opt = _geomean_norm(sig_inter.pow(0.25) * wd_rms.pow(-0.5), max_ratio=16.0)

                    if arm_name == "sinkhorn_up_only_ablation":
                        wd_col_e = torch.clamp(wd.to(torch.float64).pow(2).sum(dim=0), min=1e-30)
                        h_up = torch.clamp(gate_sq_mean[li] * wd_col_e, min=1e-30)
                        L_g, R_u = compute_two_sided_sinkhorn_torch(wu, sig_in, h_up, iters=15)
                        wu_q_tr = unrot64(apply_quant(rot64((L_g[:, None] * wu) * R_u[None, :], u64.T), qn, rm14_t), u64) / R_u[None, :]
                        wd_q_tr = unrot64(apply_quant(rot64(wd * (1.0 / L_g)[None, :], u64.T), qn, rm14_t), u64)
                    else:
                        L_g = 1.0 / d_down_opt
                        du_in = _geomean_norm(sig_in.pow(0.25) * torch.clamp(wu.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30).pow(-0.5))
                        wu_q_tr = unrot64(apply_quant(rot64((L_g[:, None] * wu) * du_in[None, :], u64.T), qn, rm14_t), u64) / du_in[None, :]
                        wd_q_tr = unrot64(apply_quant(rot64(wd * d_down_opt[None, :], u64.T), qn, rm14_t), u64)

                    lay.mlp.up_proj.weight.copy_(wu_q_tr.to(torch.bfloat16))
                    lay.mlp.down_proj.weight.copy_(wd_q_tr.to(torch.bfloat16))
                    bpw_num += (wu.numel() + wd.numel()) * base_bpw
                    bpw_den += (wu.numel() + wd.numel())
                    gauge_up_down_count += 1
                    up_down_handled = True

                # --- (C) All remaining projections (incl. DeltaNet linear_attn.*) ---
                for pn, mod in discover_layer_linears(lay):
                    if vo_handled and pn in ("v_proj", "o_proj"):
                        continue
                    if up_down_handled and pn in ("up_proj", "down_proj"):
                        continue
                    w = mod.weight.detach().to(torch.float32)
                    sig = sigma_all[(li, pn)]
                    w_rms = torch.clamp(w.to(torch.float64).pow(2).mean(dim=0).sqrt(), min=1e-30)

                    if arm_name == "baseline_id":
                        w_eff = apply_quant(w, qn, rm14_t)
                        eff_bpw = base_bpw
                    elif arm_name == "s14_u64":
                        ds = _geomean_norm(sig.pow(0.25))
                        w_eff = unrot64(apply_quant(rot64(w * ds[None, :], u64.T), qn, rm14_t), u64) / ds[None, :]
                        eff_bpw = base_bpw
                    elif arm_name in ("d_star_u64", "d_star_u64_zero_op_gauge"):
                        ds = _geomean_norm(sig.pow(0.25) * w_rms.pow(-0.5))
                        w_eff = unrot64(apply_quant(rot64(w * ds[None, :], u64.T), qn, rm14_t), u64) / ds[None, :]
                        eff_bpw = base_bpw
                    elif arm_name in ("full_stack_sih_col_sinkhorn", "full_stack_bw16"):
                        ds = _geomean_norm(sig.pow(0.25) * w_rms.pow(-0.5))
                        if (li, pn) in sih_col_targets:
                            w_eff, eff_bpw = quantize_weight_with_sih_col(w, ds, sig, u64, qn, rm14_t, 4)
                            sih_count += 1
                        else:
                            w_eff = unrot64(apply_quant(rot64(w * ds[None, :], u64.T), qn, rm14_t), u64) / ds[None, :]
                            eff_bpw = base_bpw
                    elif arm_name == "r5_wrong_inv":
                        ds = _geomean_norm(sig.pow(0.25) * w_rms.pow(-0.5))
                        w_eff = unrot64(apply_quant(rot64(w * ds[None, :], u64.T), qn, rm14_t), u64, wrong_inv=True) / ds[None, :]
                        eff_bpw = base_bpw
                    elif arm_name == "r5_shuffled_cal":
                        ds = _geomean_norm(sig.pow(0.25) * w_rms.pow(-0.5))
                        gen = torch.Generator(device="cpu").manual_seed(20261203 + li * 37 + sum(ord(c) for c in pn))
                        perm = torch.randperm(int(w.shape[1]), generator=gen).to(device=device)
                        ds_sh = ds[perm]
                        w_eff = unrot64(apply_quant(rot64(w * ds_sh[None, :], u64.T), qn, rm14_t), u64) / ds_sh[None, :]
                        eff_bpw = base_bpw
                    else:
                        raise ValueError(f"Unknown arm {arm_name}")

                    mod.weight.copy_(w_eff.to(torch.bfloat16))
                    bpw_num += w.numel() * eff_bpw
                    bpw_den += w.numel()

        torch.cuda.synchronize()
        return {
            "quant_time_s": _nz(time.monotonic() - t_q0, 3),
            "effective_model_bpw": _nz(bpw_num / max(bpw_den, 1.0), 6),
            "sih_col_layers_applied": sih_count,
            "gauge_up_down_layers": gauge_up_down_count,
            "gauge_vo_gl_layers": gauge_vo_gl_count,
            "gauge_vo_orth_layers": gauge_vo_orth_count,
            "gauge_vo_diag_layers": gauge_vo_diag_count,
        }

    b3_arms: dict[str, Any] = {"bf16_reference": bf16_eval}
    arm_schedule = [
        ("nvfp4_g16", "baseline_id", True),
        ("nvfp4_g16", "s14_u64", False),
        ("nvfp4_g16", "d_star_u64", True),
        ("nvfp4_g16", "d_star_u64_zero_op_gauge", True),
        ("nvfp4_g16", "full_stack_sih_col_sinkhorn", True),
        ("bw16_g16", "full_stack_bw16", True),
        ("int4_g64", "baseline_id", False),
        ("int4_g64", "s14_u64", False),
        ("int4_g64", "d_star_u64", False),
        ("int4_g64", "d_star_u64_zero_op_gauge", False),
        ("int4_g64", "full_stack_sih_col_sinkhorn", True),
        ("nvfp4_g16", "r5_shuffled_cal", False),
        ("nvfp4_g16", "r5_wrong_inv", False),
    ]
    for qn, arm_name, do_nvml in arm_schedule:
        restore_s = restore_model_weights_from_disk(model, target_param_names, weight_map, device)
        q_meta = _apply_full_model_arm(arm_name, qn)
        ev = eval_full_model_nll_and_nvml(model, wt_test_chunks, device, batch_size=2, measure_nvml=do_nvml, score_start_idx=score_start_idx)
        ev["delta_nll_vs_bf16"] = _nz(ev["mean_nll"] - bf16_eval["mean_nll"], 6)
        ev["delta_ppl_vs_bf16"] = _nz(ev["ppl"] - bf16_eval["ppl"], 4)
        ev["restore_s"] = _nz(restore_s, 3)
        ev["quant_meta"] = q_meta
        arm_key = f"{qn}__{arm_name}"
        b3_arms[arm_key] = ev
        print(
            f"[Arm B] {model_key} {arm_key}: NLL={ev['mean_nll']} (d={ev['delta_nll_vs_bf16']:+.5f}) "
            f"PPL={ev['ppl']} (d={ev['delta_ppl_vs_bf16']:+.4f}) bpw={q_meta['effective_model_bpw']}",
            flush=True,
        )

    require(
        b3_arms["nvfp4_g16__r5_wrong_inv"]["mean_nll"] > bf16_eval["mean_nll"] + 2.0,
        "R5_WRONG_INV_DID_NOT_COLLAPSE",
        f"wrong_inv NLL={b3_arms['nvfp4_g16__r5_wrong_inv']['mean_nll']}",
    )
    require(
        b3_arms["nvfp4_g16__r5_shuffled_cal"]["mean_nll"] > b3_arms["nvfp4_g16__d_star_u64"]["mean_nll"],
        "R5_SHUFFLED_CAL_NOT_WORSE",
        f"shuf={b3_arms['nvfp4_g16__r5_shuffled_cal']['mean_nll']} vs dstar={b3_arms['nvfp4_g16__d_star_u64']['mean_nll']}",
    )

    del model, backbone, all_linears, strat_mods, sigma_sum, sigma_all
    gc.collect()
    torch.cuda.empty_cache()
    teardown_mb = torch.cuda.memory_allocated(device) / (1024.0 ** 2)

    if cleanup_hf_cache:
        cache_root = snap_path.parent.parent
        if "models--" in cache_root.name:
            shutil.rmtree(cache_root, ignore_errors=True)
            print(f"[Arm B] Cleaned HF cache dir {cache_root.name}", flush=True)

    result = {
        "schema": "arm_b_real_2026_frontier_quant.v1",
        "model_key": model_key,
        "architecture": arch_summary,
        "timing": {"download_s": _nz(dl_s, 2), "load_s": _nz(load_s, 2), "cal_pass_s": _nz(cal_pass_s, 2)},
        "corpora_sha256": {
            "cal_prompts_16x128": cal_p_sha,
            "eval_prompts_8x128": eval_p_sha,
            "wikitext2_train_cal_32x512": wt_cal_sha,
            "wikitext2_test_eval_32x512": wt_test_sha,
        },
        "top10_calibration_outliers": top10_outliers,
        "part_b1_stratified_sqnr": {"summary": b1_summary, "per_projection": b1_per_proj},
        "part_b2_zero_op_gauge_blocks": b2_blocks,
        "part_b3_full_model_wikitext2": b3_arms,
        "teardown_vram_mib": _nz(teardown_mb, 2),
    }
    out_path = out_dir / f"arm_b_{model_key}_receipt.json"
    out_path.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", type=str, default="ministral3_14b,qwen35_27b,gemma4_31b")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--cleanup-hf-cache", action="store_true")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for mk in [m.strip() for m in args.models.split(",") if m.strip()]:
        require(mk in MODEL_SPECS, "UNKNOWN_MODEL", f"Unknown model {mk}")
        run_model_validation(mk, args.out_dir, cleanup_hf_cache=args.cleanup_hf_cache)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
