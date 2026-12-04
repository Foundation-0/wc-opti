#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""2026 3-Architecture Frontier Blackwell B200 Study: SiliQuant Free-Gauge + Spectral Tomography.

Benchmarks 3 brand-new 2026 open-weight frontier architectures sequentially on 1x NVIDIA B200 (180 GB):
  1. Dense Transformer: mistralai/Ministral-3-14B-Instruct-2512-BF16 (40L, H=5120, GQA+SwiGLU)
  2. Pure Sparse MoE + Attention Sinks + Clamped-Biased SwiGLU: unsloth/gpt-oss-20b-BF16 (24L, 32 experts)
  3. Hybrid Mamba-2 SSM + Attention + ReLU^2 MoE: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 (52L)

Arm A: Exact FP64 gauge invariance (<=1e-12, 0 extra ops) & new 2026 obstructions (GptOss clamped+1
       SwiGLU, Mamba-2 SSM/RMSNormGated core, Nemotron degree-2 ReLU^2 quadratic gauge), real layerwise
       projection SQNR (NVFP4_g16 & INT4_g64, D*+U_64, SIH-Col, R5 controls), TRUE full-model E2E
       held-out NLL/PPL across all layers, and 20 Hz NVML tok/s & tok/J throughput/energy parity.
Arm B: First-ever 116-layer cross-architecture spectral tomography (PR, stable rank, kappa_64,
       kappa_sigma, zero-oracle Marchenko-Pastur G10_BBP edge ratio, weight kurtosis, outlier
       alignment, Krein indefinite bilinear inertia & commutator non-normality) comparing Dense vs
       Sparse MoE (sliding vs full) vs Hybrid Mamba-2 SSM vs ReLU^2 MoE vs Attention.

Usage:
  Local CPU self-test (0 local GPU):
    CUDA_VISIBLE_DEVICES="" python3 -I -B modal_b200_frontier_2026.py --cpu-selftest
  Live Modal 1x B200 run (<= $10.00 hard cap, timeout <= 4800 s):
    modal run modal_b200_frontier_2026.py --out-json raw_b200_frontier_2026.json
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any

# =============================================================================
# Section 1: Constants, Pricing, Disjoint Prompts & Published Cross-Scale Anchors
# =============================================================================

SCHEMA_VERSION = "b200_frontier_2026_3arch.v1"
B200_HOURLY_USD = 6.25
HARD_BUDGET_CAP_USD = 10.00
MODAL_TIMEOUT_S = 4800
SOFT_WALL_LIMIT_S = 3900
RATE_SLOPE_DB_PER_BIT = 6.020599913279624

ENERGY_VARIANCE_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

# Exact canonical Sloane Class-III Had.16.3 row negative-entry bitmasks (non-involutive).
HAD163_ROW_NEG_MASKS: tuple[int, ...] = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)

MODEL_SPECS: tuple[dict[str, Any], ...] = (
    {
        "key": "ministral3_14b",
        "hf_id": "mistralai/Ministral-3-14B-Instruct-2512-BF16",
        "family": "dense_transformer_2026",
        "loader": "Mistral3ForConditionalGeneration",
        "attn_impl": "sdpa",
        "params_b": 13.5,
    },
    {
        "key": "gpt_oss_20b",
        "hf_id": "unsloth/gpt-oss-20b-BF16",
        "family": "sparse_moe_attention_sinks_2026",
        "loader": "GptOssForCausalLM",
        "attn_impl": "eager",  # Preserves exact live attention sinks per halo-private/gpt-oss.md
        "params_b": 20.9,
    },
    {
        "key": "nemotron_3p5_lightning_30b",
        "hf_id": "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16",
        "family": "hybrid_mamba2_moe_attn_2026",
        "loader": "NemotronHForCausalLM",
        "attn_impl": "sdpa",
        "params_b": 31.6,
    },
)

# Prior published anchors (transverse-interp scale-14b-31b + wc-opti R05) for cross-scale context.
PUBLISHED_PRIOR_ANCHORS: dict[str, dict[str, Any]] = {
    "qwen3_14b": {
        "model_id": "Qwen/Qwen3-14B",
        "family": "dense_transformer_prior",
        "num_layers": 40,
        "pr_mean": 12.59,
        "pr_min": 1.00,
        "kappa_64_median": 77087.7,
        "kappa_64_max": 370282.6,
        "l2_gate_proj_kappa_sigma": 8189204.94,
    },
    "gemma4_26b_a4b": {
        "model_id": "google/gemma-4-26B-A4B-it",
        "family": "moe_transformer_prior",
        "num_layers": 30,
        "pr_mean": 33.90,
        "pr_min": 6.64,
        "kappa_64_median": 54.6,
        "kappa_64_max": 253.6,
    },
    "gemma4_31b": {
        "model_id": "google/gemma-4-31B-it",
        "family": "dense_transformer_prior",
        "num_layers": 60,
        "pr_mean": 49.34,
        "pr_min": 3.09,
        "kappa_64_median": 49.5,
        "kappa_64_max": 520.6,
    },
}

# 16 Calibration Prompts + 8 Strictly Disjoint Held-Out Eval Prompts (zero topic/passage overlap).
CAL_TOPICS: tuple[tuple[str, str], ...] = (
    (
        "numerical_linear_algebra",
        "Householder reflections and Givens rotations preserve Euclidean norms because orthogonal matrices map the unit sphere onto itself without stretching or shearing principal axes. "
        "When computing singular value decompositions of ill-conditioned rectangular matrices, bidiagonal reduction followed by implicit QR shifts avoids squaring condition numbers that would otherwise destroy small singular values during normal-equation formation. "
        "In block-structured floating-point pipelines, power-of-two scaling constants prevent mantissa rounding drift across repeated forward and inverse transforms, ensuring exact round-trip orthogonality even in reduced-precision formats like brain float sixteen. "
        "Furthermore, preconditioning a linear system with its regularized inverse covariance square root transforms anisotropic ellipsoidal level sets into nearly spherical geometry where iterative conjugate gradient methods converge in far fewer steps.",
    ),
    (
        "systems_memory_hierarchy",
        "Modern GPU accelerators achieve peak matrix throughput only when data movement across high-bandwidth memory, level-two caches, shared static memory, and register files remains carefully balanced. "
        "Fusing elementwise transformations directly into matrix-multiplication epilogues or loading tiles once into registers eliminates redundant round-trips to global memory that otherwise starve tensor cores of operands. "
        "Memory coalescing requires adjacent threads within a warp to access contiguous addresses aligned to cache-line boundaries so the memory controller issues minimal sector transactions per instruction. "
        "In low-precision quantized inference, micro-block scaling factors stored alongside packed four-bit nibbles dramatically reduce footprint, allowing larger models and longer sequence contexts to remain resident without host offloading.",
    ),
    (
        "error_correcting_codes",
        "Reed-Muller binary linear codes construct nested hierarchies of codewords by evaluating low-degree multivariate Boolean polynomials over every point of a finite binary vector space. "
        "The first-order code in sixteen coordinates contains thirty-two codewords with minimum Hamming distance eight, corresponding precisely to affine Boolean functions and their bitwise complements. "
        "Liftings such as Construction A embed binary codes into Euclidean space by taking integer vectors whose modulo-two reductions belong to the chosen code, yielding dense periodic sphere packings. "
        "Restricting the even integer component further to the checkerboard lattice doubles the minimum squared Euclidean norm while preserving key discrete symmetries, producing the famous sixteen-dimensional Barnes-Wall lattice.",
    ),
    (
        "compiler_optimization",
        "Static single assignment form simplifies dataflow analysis inside optimizing compilers by ensuring that every virtual register is defined at exactly one program point before any use. "
        "Loop-invariant code motion hoists pure computations out of inner loop nests whenever dominance relations prove execution safety, whereas common subexpression elimination reuses previously evaluated values across basic blocks. "
        "Polyhedral scheduling models affine loop iterations as integer points inside convex polytopes, enabling automatic loop tiling, skewing, and vectorization that maximize spatial and temporal cache locality. "
        "Register allocators formulate liveness conflicts as interference graphs and apply graph coloring with coalescing heuristics so copy instructions vanish whenever source and destination ranges never overlap.",
    ),
    (
        "molecular_biology",
        "Ribosomes translate messenger RNA transcripts into folded polypeptide chains by decoding sequential trinucleotide codons with aminoacyl transfer RNAs inside the peptidyl transferase center. "
        "Chaperone complexes assist nascent proteins in navigating rugged folding landscapes, preventing hydrophobic core residues from aggregating into non-functional amyloid fibrils under thermal stress. "
        "Post-translational modifications including phosphorylation, ubiquitination, and acetylation dynamically remodel protein surfaces, altering binding affinities and triggering rapid signal transduction cascades across the cytoplasm. "
        "Chromatin remodeling enzymes slide nucleosomes along genomic DNA in an ATP-dependent manner, exposing promoter motifs to transcription factors and RNA polymerase assemblies during tissue differentiation.",
    ),
    (
        "macroeconomics_policy",
        "Central banks manage inflation expectations and employment stability by adjusting short-term policy interest rates alongside open-market operations that influence aggregate liquidity across banking reserves. "
        "When supply shocks raise energy and transport costs simultaneously with slowing output, policymakers confront an asymmetric trade-off between anchoring long-run price stability and cushioning near-term labor displacement. "
        "Yield curve slopes aggregate market forecasts of future overnight rates together with term premia demanded by investors holding long-duration sovereign debt through periods of fiscal uncertainty. "
        "Cross-border capital flows respond rapidly to real interest differentials, transmitting monetary tightening through exchange-rate appreciation, trade-balance adjustments, and external debt servicing burdens in emerging economies.",
    ),
    (
        "oceanography_climate",
        "Thermohaline circulation transports vast quantities of thermal energy from tropical latitudes toward subpolar basins as warm surface currents cool, lose freshwater through evaporation, and sink into abyssal layers. "
        "Mesoscale ocean eddies spanning tens to hundreds of kilometers stir heat, salinity, and dissolved carbon horizontally across sharp density fronts, transferring kinetic energy back into large-scale jet streams. "
        "Phytoplankton blooms near coastal upwelling zones draw inorganic carbon and macronutrients from sunlit surface waters, fueling marine food webs and exporting organic particulate matter to deep sediments. "
        "Autonomous profiling floats drifting throughout global ocean basins continuously measure temperature and salinity profiles down to two kilometers, narrowing uncertainties in planetary heat uptake estimates.",
    ),
    (
        "graph_algorithms",
        "Minimum spanning trees connect every vertex of an undirected weighted graph with minimal total edge cost, and both Kruskal and Prim algorithms exploit the cut property to grow optimal forests greedily. "
        "Shortest-path queries in sparse road networks accelerate dramatically through contraction hierarchies, which precompute shortcut edges across ordered node levels to support bidirectional search in microseconds. "
        "Maximum flow formulations model capacitated transport networks where the max-flow min-cut theorem equates peak throughput to the narrowest bottleneck separating source and terminal partitions. "
        "Spectral graph partitioning examines the second smallest eigenvalue and Fiedler eigenvector of the normalized graph Laplacian to uncover sparse community cuts with balanced cluster volumes.",
    ),
    (
        "materials_physics",
        "Crystalline solids exhibit distinct electronic band structures determined by the periodic electrostatic potential of their atomic lattice and the symmetry operations of their Bravais space group. "
        "Semiconductor doping introduces trace donor or acceptor impurities whose shallow energy states shift the Fermi level, enabling precise control over carrier concentrations and junction rectification behavior. "
        "Dislocation glide along close-packed crystal planes governs plastic deformation in ductile metals, while grain boundaries and nanoscale precipitates impede dislocation motion to raise yield strength. "
        "Superconducting alloys transition below their critical temperature into a zero-resistance macroscopic quantum state characterized by Cooper pair condensation and expulsion of weak magnetic fields.",
    ),
    (
        "urban_civil_engineering",
        "Suspension bridges carry long deck spans by transferring vertical dead and traffic loads through vertical hangers into parabolic main cables anchored inside massive gravity abutments. "
        "Aerodynamic deck fairings and tuned mass dampers suppress vortex-induced oscillations and torsional flutter during severe coastal wind storms, preventing fatigue cracks at welded steel joints. "
        "Geotechnical engineers characterize subsurface clay and bedrock strata using cone penetration soundings before designing deep pile foundations that limit differential settlement under tall towers. "
        "Modern stormwater networks integrate permeable pavements, bioswales, and underground retention vaults to attenuate peak runoff hydrographs and reduce combined-sewer overflows during extreme rainfall events.",
    ),
    (
        "agricultural_ecology",
        "Crop rotation schedules alternating nitrogen-fixing legumes with deep-rooted cereal grasses replenish soil organic matter while interrupting life cycles of specialized root nematodes and fungal blights. "
        "Mycorrhizal fungi form symbiotic hyphal networks around plant roots, extending effective absorption surface area for immobile phosphorus ions in exchange for photosynthetic carbohydrates. "
        "Precision drip irrigation guided by soil-moisture capacitance probes delivers water directly to active root zones, cutting evaporative losses and minimizing nitrate leaching into underlying aquifers. "
        "Integrated pest management combines pheromone monitoring traps, beneficial predatory insects, and targeted threshold interventions to stabilize yields without accelerating pesticide resistance.",
    ),
    (
        "operating_systems",
        "Virtual memory subsystems translate process-private virtual addresses into physical page frames using multi-level page tables accelerated by associative translation lookaside buffers inside each processor core. "
        "Preemptive schedulers balance interactive responsiveness against batch throughput by maintaining per-core run queues, tracking virtual runtime weights, and migrating runnable threads across sockets only when imbalance exceeds cache-affinity penalties. "
        "Journaling filesystems write metadata transactions sequentially to an append-only log before updating in-place block bitmaps and inode tables, guaranteeing structural consistency after sudden power loss. "
        "Zero-copy network stacks map packet ring buffers directly into user-space descriptors or splice kernel page-cache extents straight into socket queues, eliminating redundant CPU memory copies at multi-gigabit line rates.",
    ),
    (
        "signal_processing",
        "Discrete Fourier transforms decompose finite sampled waveforms into orthogonal complex sinusoids, and radix-two Cooley-Tukey factorizations compute the spectrum in log-linear arithmetic operations. "
        "Window functions such as Hann and Blackman-Harris taper time-domain frame edges smoothly toward zero, trading slight main-lobe broadening for strong sidelobe suppression against spectral leakage. "
        "Finite impulse response filters guarantee bounded-input bounded-output stability and exact linear phase response whenever their tap coefficients display symmetric reflection around the central sample. "
        "Adaptive least-mean-squares echo cancellers iteratively update filter weights along instantaneous stochastic gradients to track time-varying acoustic room reflections during full-duplex voice calls.",
    ),
    (
        "statistical_inference",
        "Maximum likelihood estimation selects parameter vectors that maximize the joint probability density of observed independent samples, achieving asymptotic efficiency under regular smoothness conditions. "
        "Cross-validation partitions datasets into strictly disjoint training and evaluation folds so hyperparameter selection cannot memorize idiosyncratic noise patterns present in held-out observations. "
        "Bootstrap resampling estimates sampling distributions and confidence intervals for complicated nonlinear statistics without relying on fragile Gaussian approximations when sample sizes remain moderate. "
        "Shrinkage estimators such as James-Stein and ridge regularization accept a controlled amount of estimation bias in exchange for substantial variance reduction when feature dimensions rival observation counts.",
    ),
    (
        "distributed_consensus",
        "Replicated state machines guarantee fault-tolerant consistency across geographically separated servers by ordering client operations through a quorum-backed log replication protocol before local execution. "
        "Leader election protocols rely on randomized election timeouts and strictly monotonic term numbers so partitioned minority clusters cannot commit conflicting entries during network splits. "
        "Snapshot compaction truncates old committed prefixes once durable state checkpoints reach stable storage, bounding recovery latency when newly provisioned followers join an active cluster. "
        "Linearizable read paths verify quorum leadership through lightweight lease heartbeats or read-index barriers so stale leaders never serve outdated configuration values to concurrent clients.",
    ),
    (
        "planetary_geology",
        "Impact cratering excavates deep transient cavities whose central peaks rebound elastically on large rocky worlds, exposing uplifted lower-crustal lithologies around ringed multiring basins. "
        "Basaltic flood volcanism resurfaces vast planetary plains when buoyant mantle plumes decompress beneath thin lithospheric plates, erupting low-viscosity lava flows across thousands of kilometers. "
        "Aeolian dune fields migrate slowly under prevailing winds even within tenuous atmospheres, preserving cross-bedded sandstone strata that record ancient paleoclimate circulation patterns. "
        "Orbital radar sounders penetrate kilometers of polar ice sheets to map buried bedrock valleys, basal meltwater reservoirs, and seasonal dust-accumulation unconformities.",
    ),
)

EVAL_TOPICS: tuple[tuple[str, str], ...] = (
    (
        "medieval_cartography",
        "Portolan nautical charts crafted along Mediterranean harbors during the fourteenth century replaced theological world diagrams with dense compass-rose rhumb networks calibrated for dead-reckoning voyages. "
        "Master hydrographers inked coastal headlands, shoals, and safe anchorages onto full calfskin vellum while leaving interior continental kingdoms sparsely decorated unless trade caravans supplied reliable bearings. "
        "Magnetic declination puzzled early navigators who noticed eastern and western Mediterranean shorelines rotating subtly relative to astronomical meridian observations collected by port astronomers. "
        "When oceanic caravels ventured beyond coastal sightlines, Gerardus Mercator solved constant-bearing navigation by stretching latitude spacing proportionally toward the poles so loxodromes plotted as straight segments.",
    ),
    (
        "acoustic_lutherie",
        "Violin makers carve spruce soundboards along radial quarter-sawn grain lines so high longitudinal stiffness pairs with low density to radiate overtones cleanly across four octaves. "
        "Inside the resonant cavity, an asymmetric bass bar reinforces lower-register plate vibrations while a friction-fitted soundpost wedged beneath the treble bridge foot couples top and back arches. "
        "Tap-tuning listens for distinct Chladni nodal ring modes before gluing the corpus closed, adjusting local graduation thickness by tenths of a millimeter to balance wolf-note suppression against projection. "
        "Spirit and oil varnishes seal microscopic wood pores without excessively damping internal mechanical friction, preserving bright transient articulation under subtle bow pressure variations.",
    ),
    (
        "glaciology_ice_cores",
        "Antarctic firn layers compress gradually over centuries into impermeable glacial ice, trapping tiny fossil air bubbles that archive ancient atmospheric methane and carbon dioxide mixing ratios. "
        "Mass spectrometers measuring deuterium and oxygen-eighteen isotope ratios along continuous core sections reconstruct local condensation temperatures across multiple Pleistocene glacial cycles. "
        "Volcanic tephra horizons and sulfate conductivity spikes anchor independent ice sheets onto a synchronized chronological timeline, exposing abrupt millennial hemisphere-scale climate seesaws. "
        "Deep ice-stream shear margins warm internally through viscous strain heating, allowing fast outlet glaciers to discharge continental ice shelves rapidly into surrounding polar seas.",
    ),
    (
        "antiquarian_horology",
        "Marine chronometers conquered the longitude problem by isolating delicate balance springs from rolling ship decks via gimballed brass bowls and temperature-compensated bimetallic rims. "
        "John Harrison introduced diamond pallets, caged roller bearings, and helical remontoires that delivered uniform impulse torque to the escapement regardless of mainspring unwinding decay. "
        "Observatory trials rated pocket and deck watches across hot oven chambers, chilled ice chests, and six spatial orientations to certify daily drift rates below fractions of a second. "
        "Synchronized time-ball towers overlooking bustling harbors dropped at exact solar noon so departing captains could log chronometer offset tables before crossing open oceans.",
    ),
    (
        "mycology_wood_decay",
        "White-rot basidiomycetes secrete extracellular manganese peroxidases and laccases capable of depolymerizing stubborn aromatic lignin networks that shield cellulose fibers inside fallen timber. "
        "Brown-rot fungi pursue a contrasting non-enzymatic Fenton chemistry strategy, generating localized hydroxyl radicals that cleave hemicellulose chains while leaving crumbly cubical lignin residues behind. "
        "Wood-boring beetles cultivate symbiotic ambrosia gardens inside sapwood galleries, inoculating freshly excavated tunnels with fungal spores that convert nutrient-poor xylem into digestible mycelial lawns. "
        "Across temperate old-growth forests, nurse logs slowly release stored moisture and mineral nitrogen over decades, sheltering germinating hemlock seedlings above shaded herbaceous competition.",
    ),
    (
        "textile_loom_mechanics",
        "Jacquard weaving attachments revolutionized brocade manufacturing by translating binary punched-card perforations into mechanical hooks that independently lifted hundreds of warp threads per pick. "
        "Flying shuttles propelled swiftly across wooden race boards doubled broadloom productivity while demanding reliable reed beat-up alignment to maintain uniform weft density along selvedges. "
        "Twill and satin weave structures float yarns systematically across multiple orthogonal crossings, trading abrasion resistance for supple diagonal drape and lustrous directional light reflection. "
        "Natural mordants derived from alum and iron salts form coordination complexes between cellulose or keratin fibers and botanical pigments, locking deep indigo and madder hues against laundering.",
    ),
    (
        "hydrothermal_vent_ecology",
        "Black smoker chimneys along mid-ocean spreading ridges vent superheated metal-sulfide fluids into frigid abyssal seawater, precipitating porous anhydrite and chalcopyrite mineral towers. "
        "Chemolithoautotrophic bacteria thriving inside giant tube-worm trophosomes oxidize dissolved hydrogen sulfide to fix inorganic carbon without receiving a single photon of solar illumination. "
        "Vent shrimp hovering near shimmering thermal plumes possess modified dorsal photoreceptors sensitive to faint blackbody infrared glow, steering them away from lethal scalding jets. "
        "Larval dispersal along axial valley currents bridges isolated volcanic vent fields separated by hundreds of kilometers, sustaining endemic biogeographic provinces across deep oceanic basins.",
    ),
    (
        "archival_epigraphy",
        "Epigraphers decipher weathered limestone inscriptions using raking oblique illumination and reflectance transformation imaging to expose shallow chisel strokes invisible under flat daylight. "
        "Squeeze impressions pressed from damp filter paper capture three-dimensional letterforms cleanly without abrasive chemical contact, creating portable negative molds suitable for long-term philological collation. "
        "Regional orthographic shifts, ligature conventions, and civic magistracy titles narrow undated decrees to tight historical intervals even when introductory regnal formulas broke away. "
        "Digital paleographic corpora link fragmentary marble blocks discovered miles apart in reused medieval fortifications, reconstructing complete treaty texts and municipal boundary arbitrations.",
    ),
)


def require(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[{code}] {msg}")


def _nz(val: float, ndigits: int = 6) -> float:
    f = float(val)
    require(math.isfinite(f), "NONFINITE_FLOAT", f"non-finite value: {val!r}")
    r = round(f, ndigits)
    return 0.0 if r == 0.0 else r


def _sha256_obj(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


# =============================================================================
# Section 2: Exact Orthogonal Operators, Quantizers, SIH-Col & MP/Krein Math
# =============================================================================


def build_walsh_np(n: int) -> Any:
    import numpy as np

    require(n > 0 and (n & (n - 1)) == 0, "BAD_WALSH_N", f"n={n}")
    h = np.empty((n, n), dtype=np.float64)
    scale = 1.0 / math.sqrt(float(n))
    for r in range(n):
        for c in range(n):
            h[r, c] = (-scale) if ((r & c).bit_count() & 1) else scale
    return h


def build_had163_np() -> Any:
    import numpy as np

    h = np.empty((16, 16), dtype=np.float64)
    for r, mask in enumerate(HAD163_ROW_NEG_MASKS):
        for c in range(16):
            h[r, c] = -0.25 if ((mask >> c) & 1) else 0.25
    return h


def build_u64_u128_np() -> dict[str, Any]:
    import numpy as np

    h2 = build_walsh_np(2)
    h4 = build_walsh_np(4)
    had163 = build_had163_np()
    u64 = np.kron(h4, had163)
    u128 = np.kron(h2, u64)
    require(float(np.max(np.abs(u64 @ u64.T - np.eye(64)))) < 1e-14, "U64_ORTH", "U_64 not orthogonal")
    require(float(np.max(np.abs(u128 @ u128.T - np.eye(128)))) < 1e-14, "U128_ORTH", "U_128 not orthogonal")
    require(float(np.max(np.abs(u64 @ u64 - np.eye(64)))) > 0.25, "U64_NONINV", "U_64 must be non-involutive")
    require(float(np.max(np.abs(u128 @ u128 - np.eye(128)))) > 0.25, "U128_NONINV", "U_128 must be non-involutive")
    return {"h2": h2, "h4": h4, "had163": had163, "u64": u64, "u128": u128}


def compute_sih_col_bpw(k_cols: int, n_rows: int, n_cols: int, spike_bits: int, bulk_bpw: float, block_size: int = 64) -> float:
    require(1 <= k_cols < n_cols and n_rows >= 1, "BAD_SIH_SHAPE", f"k={k_cols}, m={n_rows}, n={n_cols}")
    n_bulk = n_cols - k_cols
    n_pad = (block_size - (n_bulk % block_size)) % block_size
    idx_bpw = float(k_cols * int(math.ceil(math.log2(n_cols)))) / float(n_rows * n_cols)
    return (float(k_cols * spike_bits) + float(n_bulk + n_pad) * bulk_bpw) / float(n_cols) + idx_bpw


def rate_adjusted_sqnr_db(raw_sqnr_db: float, bpw: float, ref_bpw: float) -> float:
    return raw_sqnr_db - RATE_SLOPE_DB_PER_BIT * (bpw - ref_bpw)


def mp_median_exact(gamma: float) -> float:
    """Deterministic numerical Marchenko-Pastur CDF median on [lambda_-, lambda_+] for gamma in (0, 1]."""
    require(0.0 < gamma <= 1.0, "BAD_GAMMA", f"gamma={gamma}")
    sg = math.sqrt(gamma)
    lam_minus = (1.0 - sg) ** 2
    lam_plus = (1.0 + sg) ** 2
    n_grid = 2048
    half_span = 0.5 * (lam_plus - lam_minus)
    mid = 0.5 * (lam_plus + lam_minus)
    dtheta = math.pi / float(n_grid)
    cdf = 0.0
    for i in range(n_grid):
        th = (i + 0.5) * dtheta
        x = mid - half_span * math.cos(th)
        if x <= 1e-15:
            continue
        dens_dx = (half_span * half_span * (math.sin(th) ** 2)) / (2.0 * math.pi * gamma * x) * dtheta
        if cdf + dens_dx >= 0.5:
            frac = (0.5 - cdf) / max(dens_dx, 1e-30)
            return mid - half_span * math.cos((i + frac) * dtheta)
        cdf += dens_dx
    return mid


def quantize_nvfp4_torch(x: Any, group_size: int = 16) -> Any:
    """Two-level hardware-faithful NVFP4 (FP4 E2M1 + FP8 E4M3 micro-block scale + FP32 row scale)."""
    import torch

    require(group_size in (16, 64), "BAD_GROUP_SIZE", f"group_size={group_size}")
    m, k = int(x.shape[0]), int(x.shape[1])
    require(k % group_size == 0, "BAD_K_DIM", f"K={k} not divisible by {group_size}")
    xf = x.to(torch.float32)
    row_amax = xf.abs().amax(dim=-1, keepdim=True)
    g_scale = torch.clamp(row_amax / (6.0 * 448.0), min=1e-12)

    xb = xf.reshape(m, k // group_size, group_size)
    b_amax = xb.abs().amax(dim=-1, keepdim=True)
    s_raw = torch.clamp(b_amax / (6.0 * g_scale.unsqueeze(-1)), min=0.0, max=448.0)
    s_fp8 = s_raw.to(torch.float8_e4m3fn).to(torch.float32)
    eff_s = torch.clamp(s_fp8 * g_scale.unsqueeze(-1), min=1e-12)

    y = xb / eff_s
    ay = y.abs()
    q_mag = torch.zeros_like(ay)
    q_mag = torch.where(ay >= 0.25, 0.5, q_mag)
    q_mag = torch.where(ay >= 0.75, 1.0, q_mag)
    q_mag = torch.where(ay >= 1.25, 1.5, q_mag)
    q_mag = torch.where(ay >= 1.75, 2.0, q_mag)
    q_mag = torch.where(ay >= 2.50, 3.0, q_mag)
    q_mag = torch.where(ay >= 3.50, 4.0, q_mag)
    q_mag = torch.where(ay >= 5.00, 6.0, q_mag)
    yq = torch.where(y < 0.0, -q_mag, q_mag)
    return (yq * eff_s).reshape(m, k)


def quantize_int4_g64_torch(x: Any) -> Any:
    """Symmetric INT4 [-7, 7] with per-64-element FP16 scale."""
    import torch

    m, k = int(x.shape[0]), int(x.shape[1])
    require(k % 64 == 0, "BAD_K_DIM", f"K={k} not divisible by 64")
    xb = x.to(torch.float32).reshape(m, k // 64, 64)
    scale = torch.clamp(xb.abs().amax(dim=-1, keepdim=True) / 7.0, min=1e-12).to(torch.float16).to(torch.float32)
    scale = torch.clamp(scale, min=1e-12)
    q = torch.clamp(torch.round(xb / scale), -7.0, 7.0)
    return (q * scale).reshape(m, k)


def apply_quant_torch(x: Any, qname: str) -> Any:
    if qname == "nvfp4_g16":
        return quantize_nvfp4_torch(x, 16)
    if qname == "int4_g64":
        return quantize_int4_g64_torch(x)
    raise ValueError(f"Unknown quantizer: {qname!r}")


def _rot_blocks_64(w: Any, u64_f32: Any) -> Any:
    m, k = int(w.shape[0]), int(w.shape[1])
    return (w.reshape(m, k // 64, 64) @ u64_f32.T).reshape(m, k)


def _unrot_blocks_64(w: Any, u64_f32: Any, wrong_inv: bool = False) -> Any:
    m, k = int(w.shape[0]), int(w.shape[1])
    mat = u64_f32.T if wrong_inv else u64_f32
    return (w.reshape(m, k // 64, 64) @ mat).reshape(m, k)


def _geomean_norm_f32(v_f64: Any, clamp_lo: float = 1e-2, clamp_hi: float = 1e2) -> Any:
    import torch

    clamped = torch.clamp(v_f64, min=1e-30)
    gm = torch.exp(torch.log(clamped).mean())
    out = torch.clamp(clamped / gm, min=clamp_lo, max=clamp_hi)
    gm2 = torch.exp(torch.log(out).mean())
    return (out / gm2).to(torch.float32)


def apply_sih_col_quant_torch(
    w_f32: Any,
    sigma_cal_f32: Any,
    k_col: int,
    qname: str,
    u64_f32: Any | None = None,
) -> Any:
    """Shared-index column-wise SIH-Col(k_col, FP16) using calibration-selected top-k columns."""
    import torch

    m, k = int(w_f32.shape[0]), int(w_f32.shape[1])
    w_col_sq = (w_f32 * w_f32).mean(dim=0)
    imp = sigma_cal_f32 * w_col_sq
    top_cols = torch.topk(imp, k=min(k_col, k - 1), largest=True, sorted=False).indices
    mask = torch.ones(k, dtype=torch.bool, device=w_f32.device)
    mask[top_cols] = False
    bulk_cols = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    n_bulk = int(bulk_cols.numel())
    n_pad = (64 - (n_bulk % 64)) % 64

    w_bulk = torch.zeros((m, n_bulk + n_pad), dtype=torch.float32, device=w_f32.device)
    w_bulk[:, :n_bulk] = w_f32[:, bulk_cols]
    if u64_f32 is not None:
        w_bulk_q = _unrot_blocks_64(apply_quant_torch(_rot_blocks_64(w_bulk, u64_f32), qname), u64_f32)[:, :n_bulk]
    else:
        w_bulk_q = apply_quant_torch(w_bulk, qname)[:, :n_bulk]

    w_out = torch.empty_like(w_f32)
    w_out[:, bulk_cols] = w_bulk_q
    w_out[:, top_cols] = w_f32[:, top_cols].to(torch.float16).to(torch.float32)
    return w_out


def quantize_3d_experts_along_in_dim(t_bf16: Any, in_axis: int, qname: str) -> Any:
    """Quantize a 3D batched expert tensor [E, A, B] along the specified input axis (1 or 2)."""
    import torch

    e_cnt, d1, d2 = int(t_bf16.shape[0]), int(t_bf16.shape[1]), int(t_bf16.shape[2])
    if in_axis == 2:
        flat = t_bf16.reshape(e_cnt * d1, d2)
        q_flat = apply_quant_torch(flat, qname)
        return q_flat.reshape(e_cnt, d1, d2).to(torch.bfloat16)
    require(in_axis == 1, "BAD_EXPERT_AXIS", f"in_axis={in_axis}")
    perm = t_bf16.transpose(1, 2).contiguous().reshape(e_cnt * d2, d1)
    q_perm = apply_quant_torch(perm, qname)
    return q_perm.reshape(e_cnt, d2, d1).transpose(1, 2).contiguous().to(torch.bfloat16)


# =============================================================================
# Section 3: Thread-Safe 20 Hz NVML Telemetry Monitor
# =============================================================================


class SteadyNvmlMonitor:
    """Fail-closed 20 Hz NVML monitor with telemetry_complete + 64-bit throttle mask."""

    def __init__(self, *, device_index: int = 0, poll_hz: float = 20.0, mock_power_w: float | None = None) -> None:
        self.device_index = int(device_index)
        self.interval_s = 1.0 / max(float(poll_hz), 1.0)
        self._mock_power_w = mock_power_w
        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: threading.Thread | None = None
        self._pynvml: Any = None
        self._handle: Any = None
        self._fn_thr: Any = None
        self._initialized = False
        self.gpu_name = "mock-cpu" if mock_power_w is not None else "unknown"
        self.poll_ok = 0
        self.poll_fail = 0
        self.thr_ok = 0
        self.thr_fail = 0
        self.peak_temp_c = 0.0
        self.max_mem_used_gib = 0.0
        self.throttle_mask_or = 0
        self._samples: list[tuple[float, float]] = []
        self._t0 = 0.0
        self._t1 = 0.0

    def start(self) -> None:
        if self._mock_power_w is None:
            import pynvml  # type: ignore[import-not-found]

            self._pynvml = pynvml
            pynvml.nvmlInit()
            self._initialized = True
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
            name = pynvml.nvmlDeviceGetName(self._handle)
            self.gpu_name = name.decode("utf-8", "replace") if isinstance(name, bytes) else str(name)
            fn_thr = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
                pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None
            )
            require(fn_thr is not None, "NVML_NO_THROTTLE_FN", "Missing NVML clock throttle reason getter")
            self._fn_thr = fn_thr
        self._samples = []
        self._stop_evt.clear()
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._poll_loop, name="b200-nvml-20hz", daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop_evt.is_set():
            ts = time.monotonic()
            if self._mock_power_w is not None:
                with self._lock:
                    self._samples.append((ts, float(self._mock_power_w)))
                    self.poll_ok += 1
                    self.thr_ok += 1
                    self.peak_temp_c = 42.0
                    self.max_mem_used_gib = 1.0
            else:
                try:
                    p_mw = self._pynvml.nvmlDeviceGetPowerUsage(self._handle)
                    temp = float(self._pynvml.nvmlDeviceGetTemperature(self._handle, self._pynvml.NVML_TEMPERATURE_GPU))
                    mem = self._pynvml.nvmlDeviceGetMemoryInfo(self._handle)
                    mem_gib = float(mem.used) / (1024.0 ** 3)
                    with self._lock:
                        self._samples.append((ts, float(p_mw) / 1000.0))
                        self.poll_ok += 1
                        if temp > self.peak_temp_c:
                            self.peak_temp_c = temp
                        if mem_gib > self.max_mem_used_gib:
                            self.max_mem_used_gib = mem_gib
                except Exception:
                    with self._lock:
                        self.poll_fail += 1
                try:
                    mask = int(self._fn_thr(self._handle))
                    with self._lock:
                        self.throttle_mask_or |= mask
                        self.thr_ok += 1
                except Exception:
                    with self._lock:
                        self.thr_fail += 1
            self._stop_evt.wait(self.interval_s)

    def stop(self, *, total_tokens: int, steps: int) -> dict[str, Any]:
        require(steps > 0 and total_tokens > 0, "BAD_NVML_STOP_ARGS", f"steps={steps}, tokens={total_tokens}")
        self._stop_evt.set()
        thr = self._thread
        if thr is not None:
            thr.join(timeout=3.0)
        with self._lock:
            self._t1 = time.monotonic()
            samples = list(self._samples)
            if self._initialized and self._pynvml is not None and (thr is None or not thr.is_alive()):
                self._pynvml.nvmlShutdown()
                self._initialized = False
        wall_s = max(self._t1 - self._t0, 1e-6)
        energy_j = 0.0
        if len(samples) >= 2:
            for i in range(1, len(samples)):
                dt = max(samples[i][0] - samples[i - 1][0], 0.0)
                energy_j += 0.5 * (samples[i][1] + samples[i - 1][1]) * dt
            energy_j += samples[0][1] * max(samples[0][0] - self._t0, 0.0)
            energy_j += samples[-1][1] * max(self._t1 - samples[-1][0], 0.0)
        elif len(samples) == 1:
            energy_j = samples[0][1] * wall_s
        avg_w = energy_j / wall_s
        tok_s = float(total_tokens) / wall_s
        tok_j = float(total_tokens) / max(energy_j, 1e-9)
        telem_complete = bool(
            self.poll_ok >= 10
            and self.poll_fail == 0
            and self.thr_ok >= 10
            and self.thr_fail == 0
            and (self._mock_power_w is not None or self._fn_thr is not None)
        )
        return {
            "gpu_name": self.gpu_name,
            "steps": int(steps),
            "total_tokens": int(total_tokens),
            "wall_s": _nz(wall_s, 4),
            "tok_per_s": _nz(tok_s, 3),
            "avg_power_w": _nz(avg_w, 2),
            "energy_j": _nz(energy_j, 3),
            "energy_wh": _nz(energy_j / 3600.0, 5),
            "tok_per_j": _nz(tok_j, 4),
            "peak_temp_c": _nz(self.peak_temp_c, 1),
            "max_mem_used_gib": _nz(self.max_mem_used_gib, 3),
            "throttle_mask_hex": hex(self.throttle_mask_or),
            "sw_power_cap_detected": bool(self.throttle_mask_or & 0x4),
            "non_sw_power_cap_throttle": bool(self.throttle_mask_or & ~0x4),
            "poll_ok": int(self.poll_ok),
            "poll_fail": int(self.poll_fail),
            "thr_ok": int(self.thr_ok),
            "thr_fail": int(self.thr_fail),
            "telemetry_complete": telem_complete,
        }


# =============================================================================
# Section 4: Exact FP64 Free-Gauge Invariance & 2026 Architecture Obstructions
# =============================================================================


def _apply_rope_fp64(x: Any, cos: Any, sin: Any) -> Any:
    d_half = int(x.shape[-1]) // 2
    rot = x.new_empty(x.shape)
    rot[..., :d_half] = -x[..., d_half:]
    rot[..., d_half:] = x[..., :d_half]
    return (x * cos) + (rot * sin)


def verify_fp64_dense_block(
    w_in_ln: Any, w_q: Any, w_k: Any, w_v: Any, w_o: Any,
    w_post_ln: Any, w_gate: Any, w_up: Any, w_down: Any,
    x_in: Any, u_dh: Any, *, n_q: int, n_kv: int, d_h: int, eps: float = 1e-5,
) -> dict[str, Any]:
    """FP64 exact pre-quant check for Dense GQA+SwiGLU (Ministral-3)."""
    import torch
    import torch.nn.functional as F

    gqa = n_q // n_kv
    bsz, t_len, d_model = int(x_in.shape[0]), int(x_in.shape[1]), int(x_in.shape[2])
    d_ff = int(w_up.shape[0])
    inv_f = 1.0 / (1000000.0 ** (torch.arange(0, d_h, 2, dtype=torch.float64) / float(d_h)))
    freqs = torch.outer(torch.arange(t_len, dtype=torch.float64), inv_f)
    emb = torch.cat([freqs, freqs], dim=-1)
    cos, sin = emb.cos()[None, None], emb.sin()[None, None]
    cmask = torch.triu(torch.full((t_len, t_len), float("-inf"), dtype=torch.float64), diagonal=1)

    def _fwd(gi: Any, q: Any, k: Any, v: Any, o: Any, gp: Any, wg: Any, wu: Any, wd: Any) -> Any:
        h1 = (x_in * torch.rsqrt((x_in * x_in).mean(dim=-1, keepdim=True) + eps)) * gi
        qh = _apply_rope_fp64(F.linear(h1, q).view(bsz, t_len, n_q, d_h).transpose(1, 2), cos, sin)
        kh = _apply_rope_fp64(F.linear(h1, k).view(bsz, t_len, n_kv, d_h).transpose(1, 2), cos, sin)
        vh = F.linear(h1, v).view(bsz, t_len, n_kv, d_h).transpose(1, 2)
        att = torch.softmax((qh @ kh.repeat_interleave(gqa, dim=1).transpose(-2, -1)) / math.sqrt(float(d_h)) + cmask, dim=-1)
        ctx = (att @ vh.repeat_interleave(gqa, dim=1)).transpose(1, 2).contiguous().view(bsz, t_len, n_q * d_h)
        hm = x_in + F.linear(ctx, o)
        h2 = (hm * torch.rsqrt((hm * hm).mean(dim=-1, keepdim=True) + eps)) * gp
        return hm + F.linear(F.silu(F.linear(h2, wg)) * F.linear(h2, wu), wd)

    y_ref = _fwd(w_in_ln, w_q, w_k, w_v, w_o, w_post_ln, w_gate, w_up, w_down)
    gen = torch.Generator().manual_seed(20261203)
    d_in = torch.exp(0.8 * torch.randn(d_model, generator=gen, dtype=torch.float64))
    d_post = torch.exp(0.8 * torch.randn(d_model, generator=gen, dtype=torch.float64))
    d_up = torch.exp(0.8 * torch.randn(d_ff, generator=gen, dtype=torch.float64))
    d_vo = torch.exp(0.8 * torch.randn((n_kv, d_h), generator=gen, dtype=torch.float64))

    # Full Free-Gauge: Pre-LN D* + GQA V->O GL(d_h) + SwiGLU up->down gauge_free_bilinear
    wv_fg = w_v * d_in[None, :]
    wo_fg = w_o.clone()
    for h in range(n_kv):
        sl_v = slice(h * d_h, (h + 1) * d_h)
        wv_fg[sl_v] = (u_dh * (1.0 / d_vo[h])[None, :]) @ wv_fg[sl_v]
        for r in range(h * gqa, (h + 1) * gqa):
            sl_o = slice(r * d_h, (r + 1) * d_h)
            wo_fg[:, sl_o] = wo_fg[:, sl_o] @ (d_vo[h][:, None] * u_dh.T)
    y_fg = _fwd(
        w_in_ln / d_in, w_q * d_in[None, :], w_k * d_in[None, :], wv_fg, wo_fg,
        w_post_ln / d_post, w_gate * d_post[None, :], (w_up * d_post[None, :]) / d_up[:, None], w_down * d_up[None, :],
    )
    err_fg = float((y_fg - y_ref).abs().max().item())

    # R5 obstructions: wrong inv & SiLU gate fold
    wo_bad = w_o.clone()
    wv_r2 = w_v.clone()
    for h in range(n_kv):
        sl_v = slice(h * d_h, (h + 1) * d_h)
        wv_r2[sl_v] = u_dh @ w_v[sl_v]
        for r in range(h * gqa, (h + 1) * gqa):
            sl_o = slice(r * d_h, (r + 1) * d_h)
            wo_bad[:, sl_o] = w_o[:, sl_o] @ u_dh
    err_bad_inv = float((_fwd(w_in_ln, w_q, w_k, wv_r2, wo_bad, w_post_ln, w_gate, w_up, w_down) - y_ref).abs().max().item())
    err_silu = float((_fwd(w_in_ln, w_q, w_k, w_v, w_o, w_post_ln, w_gate / d_up[:, None], w_up, w_down * d_up[None, :]) - y_ref).abs().max().item())

    return {
        "full_free_gauge_max_abs_diff": float(f"{err_fg:.6e}"),
        "r5_wrong_inv_max_abs_diff": float(f"{err_bad_inv:.6e}"),
        "r5_silu_obstruction_max_abs_diff": float(f"{err_silu:.6e}"),
        "invariance_pass": bool(err_fg <= 1e-12),
        "obstructions_pass": bool(err_bad_inv > 1e-4 and err_silu > 1e-4),
        "extra_runtime_ops": 0,
    }


def verify_fp64_gpt_oss_block(
    w_in_ln: Any, w_q: Any, b_q: Any, w_k: Any, b_k: Any, w_v: Any, b_v: Any, w_o: Any, b_o: Any, sinks: Any,
    w_post_ln: Any, w_router: Any, b_router: Any, w_gu: Any, b_gu: Any, w_down: Any, b_down: Any,
    x_in: Any, u64_f64: Any, *, n_q: int, n_kv: int, d_h: int = 64, eps: float = 1e-5,
) -> dict[str, Any]:
    """FP64 check for GptOss: GL(64) survives live attention sinks + router-aware Pre-LN D*,
    while clamped-biased SwiGLU (+1) OBSTRUCTS up->down bilinear scaling!"""
    import torch
    import torch.nn.functional as F

    gqa = n_q // n_kv
    bsz, t_len, d_model = int(x_in.shape[0]), int(x_in.shape[1]), int(x_in.shape[2])
    n_exp, _, two_m = int(w_gu.shape[0]), int(w_gu.shape[1]), int(w_gu.shape[2])
    m_ff = two_m // 2
    alpha, limit = 1.702, 7.0
    cmask = torch.triu(torch.full((t_len, t_len), float("-inf"), dtype=torch.float64), diagonal=1)

    def _fwd(gi: Any, q: Any, k: Any, v: Any, bv: Any, o: Any, gp: Any, wr: Any, gu: Any, dw: Any) -> Any:
        h1 = (x_in * torch.rsqrt((x_in * x_in).mean(dim=-1, keepdim=True) + eps)) * gi
        qh = F.linear(h1, q, b_q).view(bsz, t_len, n_q, d_h).transpose(1, 2)
        kh = F.linear(h1, k, b_k).view(bsz, t_len, n_kv, d_h).transpose(1, 2)
        vh = F.linear(h1, v, bv).view(bsz, t_len, n_kv, d_h).transpose(1, 2)
        scores = (qh @ kh.repeat_interleave(gqa, dim=1).transpose(-2, -1)) / math.sqrt(float(d_h)) + cmask
        # Exact GptOss learnable per-head attention sink column appended before softmax!
        sink_col = sinks.view(1, n_q, 1, 1).expand(bsz, n_q, t_len, 1)
        probs = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :-1]
        ctx = (probs @ vh.repeat_interleave(gqa, dim=1)).transpose(1, 2).contiguous().view(bsz, t_len, n_q * d_h)
        hm = x_in + F.linear(ctx, o, b_o)
        h2 = (hm * torch.rsqrt((hm * hm).mean(dim=-1, keepdim=True) + eps)) * gp
        # Dense sum over top-2 experts with GptOss clamped-biased (+1) SwiGLU
        r_logits = F.linear(h2, wr, b_router)
        top_w, top_i = torch.topk(r_logits, k=min(2, n_exp), dim=-1)
        top_w = torch.softmax(top_w, dim=-1)
        moe_out = torch.zeros_like(h2)
        for e in range(n_exp):
            # [B, T, H] @ [H, 2M] + [2M]
            gu_e = h2 @ gu[e] + b_gu[e]
            g_e = torch.clamp(gu_e[..., ::2], max=limit)
            u_e = torch.clamp(gu_e[..., 1::2], min=-limit, max=limit)
            act_e = (u_e + 1.0) * (g_e * torch.sigmoid(alpha * g_e))
            y_e = act_e @ dw[e] + b_down[e]
            mask_e = (top_i == e).to(torch.float64)
            w_e = (top_w * mask_e).sum(dim=-1, keepdim=True)
            moe_out = moe_out + w_e * y_e
        return hm + moe_out

    y_ref = _fwd(w_in_ln, w_q, w_k, w_v, b_v, w_o, w_post_ln, w_router, w_gu, w_down)
    gen = torch.Generator().manual_seed(20261204)
    d_in = torch.exp(0.8 * torch.randn(d_model, generator=gen, dtype=torch.float64))
    d_post = torch.exp(0.8 * torch.randn(d_model, generator=gen, dtype=torch.float64))
    d_vo = torch.exp(0.8 * torch.randn((n_kv, d_h), generator=gen, dtype=torch.float64))
    d_up = torch.exp(0.8 * torch.randn(m_ff, generator=gen, dtype=torch.float64))

    # Full Free-Gauge for GptOss: Pre-LN D* (incl. router + experts) + GL(64) on V->O with b_V & live sinks!
    wv_fg = w_v * d_in[None, :]
    bv_fg = b_v.clone()
    wo_fg = w_o.clone()
    for h in range(n_kv):
        sl_v = slice(h * d_h, (h + 1) * d_h)
        m_h = u64_f64 * (1.0 / d_vo[h])[None, :]
        m_inv = d_vo[h][:, None] * u64_f64.T
        wv_fg[sl_v] = m_h @ wv_fg[sl_v]
        bv_fg[sl_v] = m_h @ bv_fg[sl_v]
        for r in range(h * gqa, (h + 1) * gqa):
            sl_o = slice(r * d_h, (r + 1) * d_h)
            wo_fg[:, sl_o] = wo_fg[:, sl_o] @ m_inv
    y_fg = _fwd(
        w_in_ln / d_in, w_q * d_in[None, :], w_k * d_in[None, :], wv_fg, bv_fg, wo_fg,
        w_post_ln / d_post, w_router * d_post[None, :], w_gu * d_post[None, :, None], w_down,
    )
    err_fg = float((y_fg - y_ref).abs().max().item())

    # NEW OBSTRUCTION 1: Clamped-biased (+1) SwiGLU breaks naive up->down gauge_free_bilinear!
    gu_bad = w_gu.clone()
    gu_bad[:, :, 1::2] = gu_bad[:, :, 1::2] / d_up[None, None, :]
    dw_bad = w_down * d_up[None, :, None]
    err_clamped_obs = float((_fwd(w_in_ln, w_q, w_k, w_v, b_v, w_o, w_post_ln, w_router, gu_bad, dw_bad) - y_ref).abs().max().item())

    # R5 control: wrong inv U_64 on V->O
    wo_bad = w_o.clone()
    wv_r2 = w_v.clone()
    bv_r2 = b_v.clone()
    for h in range(n_kv):
        sl_v = slice(h * d_h, (h + 1) * d_h)
        wv_r2[sl_v] = u64_f64 @ w_v[sl_v]
        bv_r2[sl_v] = u64_f64 @ b_v[sl_v]
        for r in range(h * gqa, (h + 1) * gqa):
            sl_o = slice(r * d_h, (r + 1) * d_h)
            wo_bad[:, sl_o] = w_o[:, sl_o] @ u64_f64
    err_bad_inv = float((_fwd(w_in_ln, w_q, w_k, wv_r2, bv_r2, wo_bad, w_post_ln, w_router, w_gu, w_down) - y_ref).abs().max().item())

    return {
        "gl64_sinks_plus_router_preln_max_abs_diff": float(f"{err_fg:.6e}"),
        "new_obstruction_clamped_plus1_swiglu_max_abs_diff": float(f"{err_clamped_obs:.6e}"),
        "r5_wrong_inv_vo_max_abs_diff": float(f"{err_bad_inv:.6e}"),
        "invariance_pass": bool(err_fg <= 1e-12),
        "obstructions_pass": bool(err_clamped_obs > 1e-4 and err_bad_inv > 1e-4),
        "extra_runtime_ops": 0,
    }


def verify_fp64_nemotron_attention_block(
    w_norm: Any,
    w_q: Any,
    w_k: Any,
    w_v: Any,
    w_o: Any,
    x_in: Any,
    u_dh_f64: Any,
    *,
    n_q: int,
    n_kv: int,
    d_h: int,
    eps: float = 1e-5,
) -> dict[str, Any]:
    """FP64 sliced algebraic check for pure NemotronHAttention (NO RoPE, NO spliced MLP):
    verifies Pre-LN D* + GQA V->O GL(d_h) (<=1e-12) and R5 wrong-inverse V->O obstruction (>1e-4)."""
    import torch
    import torch.nn.functional as F

    bs, seq, d_model = int(x_in.shape[0]), int(x_in.shape[1]), int(x_in.shape[2])
    gqa = n_q // n_kv
    causal_mask = torch.triu(torch.full((seq, seq), float("-inf"), dtype=torch.float64), diagonal=1)

    def _attn_fwd(gn: Any, q_w: Any, k_w: Any, v_w: Any, o_w: Any) -> Any:
        h = (x_in * torch.rsqrt((x_in * x_in).mean(dim=-1, keepdim=True) + eps)) * gn
        q = F.linear(h, q_w).view(bs, seq, n_q, d_h).transpose(1, 2)
        k = F.linear(h, k_w).view(bs, seq, n_kv, d_h).transpose(1, 2).repeat_interleave(gqa, dim=1)
        v = F.linear(h, v_w).view(bs, seq, n_kv, d_h).transpose(1, 2).repeat_interleave(gqa, dim=1)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(float(d_h)) + causal_mask[None, None, :, :]
        probs = torch.softmax(scores, dim=-1)
        ctx = (probs @ v).transpose(1, 2).contiguous().view(bs, seq, n_q * d_h)
        return x_in + F.linear(ctx, o_w)

    y_ref = _attn_fwd(w_norm, w_q, w_k, w_v, w_o)
    gen = torch.Generator().manual_seed(20261206)
    d_in = torch.exp(0.8 * torch.randn(d_model, generator=gen, dtype=torch.float64))
    d_vo = torch.exp(0.7 * torch.randn((n_kv, d_h), generator=gen, dtype=torch.float64))

    gn_t = w_norm / d_in
    wq_t = w_q * d_in[None, :]
    wk_t = w_k * d_in[None, :]
    wv_t = w_v * d_in[None, :]
    wo_t = w_o.clone()
    wo_bad = w_o.clone()
    wv_bad = w_v.clone()
    for h_i in range(n_kv):
        sl_v = slice(h_i * d_h, (h_i + 1) * d_h)
        m_h = u_dh_f64 * (1.0 / d_vo[h_i])[None, :]
        m_inv = d_vo[h_i][:, None] * u_dh_f64.T
        wv_t[sl_v] = m_h @ wv_t[sl_v]
        wv_bad[sl_v] = u_dh_f64 @ w_v[sl_v]
        for r_i in range(h_i * gqa, (h_i + 1) * gqa):
            sl_o = slice(r_i * d_h, (r_i + 1) * d_h)
            wo_t[:, sl_o] = wo_t[:, sl_o] @ m_inv
            wo_bad[:, sl_o] = w_o[:, sl_o] @ u_dh_f64

    err_fg = float((_attn_fwd(gn_t, wq_t, wk_t, wv_t, wo_t) - y_ref).abs().max().item())
    err_bad = float((_attn_fwd(w_norm, w_q, w_k, wv_bad, wo_bad) - y_ref).abs().max().item())
    return {
        "attention_gl128_max_abs_diff": float(f"{err_fg:.6e}"),
        "r5_attention_wrong_inv_vo_max_abs_diff": float(f"{err_bad:.6e}"),
        "invariance_pass": bool(err_fg <= 1e-12),
        "obstructions_pass": bool(err_bad > 1e-4),
        "extra_runtime_ops": 0,
    }


def verify_fp64_nemotron_mamba2_and_relu2_moe(
    m_ln: Any, m_in: Any, m_norm: Any, m_out: Any,
    e_ln: Any, e_gate: Any, e_sh_up: Any, e_sh_down: Any,
    x_in: Any, u64_f64: Any, *, eps: float = 1e-5,
) -> dict[str, Any]:
    """FP64 sliced proxy-block algebraic check for Nemotron-3.5-Lightning (distinct from full BF16 model):
    1) Mamba-2 Pre-LN D* + Post-Norm D* (<=1e-12) AND real causal depthwise conv1d + diagonal SSM + SiLU/RMSNormGated GL obstruction (>1e-2).
    2) Degree-2 ReLU^2 Quadratic Gauge (W_up / d, W_down * d^2 <=1e-12) vs broken linear D (>1e-2)."""
    import torch
    import torch.nn.functional as F

    d_model = int(x_in.shape[-1])
    d_inner = int(m_out.shape[1])
    d_ff = int(e_sh_up.shape[0])
    gen = torch.Generator().manual_seed(20261205)

    # Fixed causal depthwise conv1d (k=4) + diagonal selective SSM parameters (per-channel non-commuting with GL)
    conv_w = 0.25 * torch.randn((d_inner, 1, 4), generator=gen, dtype=torch.float64)
    ssm_a = torch.sigmoid(torch.randn(d_inner, generator=gen, dtype=torch.float64)) * 0.8 + 0.1
    ssm_b = 0.5 + 0.3 * torch.randn(d_inner, generator=gen, dtype=torch.float64)

    # 1. Mamba-2 algebraic core (Pre-LN -> in_proj -> causal depthwise conv1d + SiLU -> diag SSM -> RMSNormGated * m_norm -> out_proj)
    def _mamba_fwd(gln: Any, win: Any, mnorm: Any, wout: Any, rot_mid: Any | None = None) -> Any:
        h = (x_in * torch.rsqrt((x_in * x_in).mean(dim=-1, keepdim=True) + eps)) * gln
        proj = F.linear(h, win)
        y_raw = proj[..., :d_inner]
        z_gate = proj[..., d_inner : 2 * d_inner]
        if rot_mid is not None:
            # Attempting to push orthogonal mixing through causal depthwise conv1d + diagonal SSM + SiLU/RMSNormGated
            y_raw = (y_raw.reshape(*y_raw.shape[:-1], d_inner // 64, 64) @ rot_mid.T).reshape(*y_raw.shape)
        # Causal depthwise conv1d (kernel=4, left-padded by 3) + SiLU
        u_t = y_raw.transpose(1, 2)
        u_pad = F.pad(u_t, (3, 0))
        u_conv = F.silu(F.conv1d(u_pad, conv_w, groups=d_inner)).transpose(1, 2)
        # Diagonal SSM recurrence: s_t = a * s_{t-1} + b * u_conv_t
        state = torch.zeros_like(u_conv[:, 0, :])
        outs = []
        for t in range(int(u_conv.shape[1])):
            state = ssm_a[None, :] * state + ssm_b[None, :] * u_conv[:, t, :]
            outs.append(state)
        y_ssm = torch.stack(outs, dim=1)
        y_g = y_ssm * F.silu(z_gate)
        y_n = (y_g * torch.rsqrt((y_g * y_g).mean(dim=-1, keepdim=True) + eps)) * mnorm
        return x_in + F.linear(y_n, wout)

    y_m_ref = _mamba_fwd(m_ln, m_in, m_norm, m_out)
    d_in_m = torch.exp(0.8 * torch.randn(d_model, generator=gen, dtype=torch.float64))
    d_post_m = torch.exp(0.8 * torch.randn(d_inner, generator=gen, dtype=torch.float64))
    y_m_fg = _mamba_fwd(m_ln / d_in_m, m_in * d_in_m[None, :], m_norm / d_post_m, m_out * d_post_m[None, :])
    err_mamba_fg = float((y_m_fg - y_m_ref).abs().max().item())

    # Mamba-2 obstruction: pushing U_64 through causal depthwise conv1d + diagonal SSM + RMSNormGated into out_proj
    wout_rot = (m_out.reshape(d_model, d_inner // 64, 64) @ u64_f64.T).reshape(d_model, d_inner)
    y_m_obs = _mamba_fwd(m_ln, m_in, m_norm, wout_rot, rot_mid=u64_f64)
    err_mamba_obs = float((y_m_obs - y_m_ref).abs().max().item())

    # 2. ReLU^2 Gateless MoE shared+router exact Degree-2 Quadratic Gauge: relu(z/d)^2 * d^2 == relu(z)^2!
    def _relu2_fwd(gln: Any, wgate: Any, wup: Any, wdown: Any) -> Any:
        h = (x_in * torch.rsqrt((x_in * x_in).mean(dim=-1, keepdim=True) + eps)) * gln
        r_score = torch.sigmoid(F.linear(h, wgate)).mean(dim=-1, keepdim=True)
        act = F.relu(F.linear(h, wup)) ** 2
        return x_in + r_score * F.linear(act, wdown)

    y_r_ref = _relu2_fwd(e_ln, e_gate, e_sh_up, e_sh_down)
    d_in_e = torch.exp(0.8 * torch.randn(d_model, generator=gen, dtype=torch.float64))
    d_quad = torch.exp(0.8 * torch.randn(d_ff, generator=gen, dtype=torch.float64))  # strictly > 0!
    y_r_fg = _relu2_fwd(
        e_ln / d_in_e,
        e_gate * d_in_e[None, :],
        (e_sh_up * d_in_e[None, :]) / d_quad[:, None],
        e_sh_down * (d_quad * d_quad)[None, :],
    )
    err_relu2_quad = float((y_r_fg - y_r_ref).abs().max().item())

    # Negative control: naive degree-1 linear fold (w_down * d instead of d^2) fails!
    y_r_lin_bad = _relu2_fwd(e_ln, e_gate, e_sh_up / d_quad[:, None], e_sh_down * d_quad[None, :])
    err_relu2_lin_bad = float((y_r_lin_bad - y_r_ref).abs().max().item())

    return {
        "mamba2_preln_and_postnorm_max_abs_diff": float(f"{err_mamba_fg:.6e}"),
        "new_obstruction_mamba2_ssm_gl_max_abs_diff": float(f"{err_mamba_obs:.6e}"),
        "new_relu2_degree2_quadratic_gauge_max_abs_diff": float(f"{err_relu2_quad:.6e}"),
        "r5_relu2_wrong_degree1_max_abs_diff": float(f"{err_relu2_lin_bad:.6e}"),
        "invariance_pass": bool(err_mamba_fg <= 1e-12 and err_relu2_quad <= 1e-12),
        "obstructions_pass": bool(err_mamba_obs > 1e-4 and err_relu2_lin_bad > 1e-4),
        "extra_runtime_ops": 0,
    }


# =============================================================================
# Section 5: Arm A1 (Per-Projection) & Arm B (Spectral + BBP + Krein Tomography)
# =============================================================================


def eval_single_projection_arm_a1(
    w_bf16: Any, x_cal_f32: Any, x_eval_f32: Any, u64_f32: Any, *, seed: int = 20261203
) -> dict[str, Any]:
    """Evaluate all Arm A1 operators + R5 controls on one real 2026 projection matrix."""
    import torch

    w = w_bf16.to(torch.float32)
    m, k = int(w.shape[0]), int(w.shape[1])
    sigma_cal = torch.clamp((x_cal_f32 * x_cal_f32).mean(dim=0), min=1e-12)
    w_rms = torch.sqrt(torch.clamp((w * w).mean(dim=0), min=1e-16))

    d_s14 = _geomean_norm_f32(sigma_cal.to(torch.float64) ** 0.25)
    d_star = _geomean_norm_f32((sigma_cal.to(torch.float64) ** 0.25) * (w_rms.to(torch.float64) ** -0.5))
    gen = torch.Generator(device=w.device).manual_seed(seed)
    d_shuf = d_star[torch.randperm(k, generator=gen, device=w.device)]

    y_ref = x_eval_f32 @ w.T
    y_pow = float((y_ref * y_ref).sum().item())
    require(y_pow > 1e-20, "ZERO_EVAL_POWER", f"eval output power too small: {y_pow}")

    sig_stats = {
        "shape": [m, k],
        "kappa_sigma": _nz(float((sigma_cal.max() / sigma_cal.min()).item()), 2),
        "sigma_cv": _nz(float((sigma_cal.std() / sigma_cal.mean()).item()), 4),
        "top1_sigma_share": _nz(float((sigma_cal.max() / sigma_cal.sum()).item()), 6),
        "w_rms_cv": _nz(float((w_rms.std() / w_rms.mean()).item()), 4),
    }

    quant_results: dict[str, Any] = {}
    for qname, ref_bpw in (("nvfp4_g16", 4.50), ("int4_g64", 4.25)):
        ops_out: dict[str, Any] = {}

        def _score(name: str, w_eff: Any, bpw: float) -> None:
            dy = x_eval_f32 @ (w_eff - w).T
            err = float((dy * dy).sum().item())
            rel_mse = err / max(y_pow, 1e-30)
            raw_sqnr = 10.0 * math.log10(y_pow / max(err, 1e-30))
            net_sqnr = rate_adjusted_sqnr_db(raw_sqnr, bpw, ref_bpw)
            ops_out[name] = {
                "bpw": _nz(bpw, 6),
                "raw_sqnr_db": _nz(raw_sqnr, 4),
                "net_sqnr_db": _nz(net_sqnr, 4),
                "rel_out_l2": _nz(math.sqrt(max(rel_mse, 0.0)), 6),
            }

        _score("id", apply_quant_torch(w, qname), ref_bpw)
        ws14 = w * d_s14[None, :]
        _score("s14_u64", _unrot_blocks_64(apply_quant_torch(_rot_blocks_64(ws14, u64_f32), qname), u64_f32) / d_s14[None, :], ref_bpw)
        wd = w * d_star[None, :]
        _score("d_star_id", apply_quant_torch(wd, qname) / d_star[None, :], ref_bpw)
        _score("d_star_u64", _unrot_blocks_64(apply_quant_torch(_rot_blocks_64(wd, u64_f32), qname), u64_f32) / d_star[None, :], ref_bpw)
        sig_after_d = sigma_cal / (d_star * d_star)
        bpw_k1 = compute_sih_col_bpw(1, m, k, 16, ref_bpw)
        _score("d_star_sih_col_k1", apply_sih_col_quant_torch(wd, sig_after_d, 1, qname, u64_f32=u64_f32) / d_star[None, :], bpw_k1)
        bpw_k4 = compute_sih_col_bpw(4, m, k, 16, ref_bpw)
        _score("d_star_sih_col_k4", apply_sih_col_quant_torch(wd, sig_after_d, 4, qname, u64_f32=u64_f32) / d_star[None, :], bpw_k4)
        _score(
            "r5_wrong_inv",
            _unrot_blocks_64(apply_quant_torch(_rot_blocks_64(wd, u64_f32), qname), u64_f32, wrong_inv=True) / d_star[None, :],
            ref_bpw,
        )
        wsh = w * d_shuf[None, :]
        _score(
            "r5_shuffled_d_star",
            _unrot_blocks_64(apply_quant_torch(_rot_blocks_64(wsh, u64_f32), qname), u64_f32) / d_shuf[None, :],
            ref_bpw,
        )
        quant_results[qname] = ops_out

    return {"stats": sig_stats, "quant": quant_results}


def analyze_residual_spectrum_gpu(h_f32: Any) -> dict[str, Any]:
    import torch

    n_tok, d_model = int(h_f32.shape[0]), int(h_f32.shape[1])
    h64 = h_f32.to(torch.float64)
    hc = h64 - h64.mean(dim=0, keepdim=True)
    gram = (hc @ hc.T) / float(max(n_tok - 1, 1))
    evals = torch.clamp(torch.linalg.eigvalsh(gram).flip(0), min=0.0)
    total = float(evals.sum().item())
    lam_max = float(evals[0].item())
    pr = (total * total) / max(float((evals * evals).sum().item()), 1e-30)
    stable_rank = total / max(lam_max, 1e-30)
    cumsum = torch.cumsum(evals, dim=0) / max(total, 1e-30)
    er95 = int((cumsum < 0.95).sum().item()) + 1
    er99 = int((cumsum < 0.99).sum().item()) + 1
    k64 = lam_max / max(float(evals[min(63, n_tok - 1)].item()), 1e-30)
    top1 = lam_max / max(total, 1e-30)
    top5 = float(evals[: min(5, n_tok)].sum().item()) / max(total, 1e-30)

    sub = h64[: min(64, n_tok)]
    u = sub / torch.clamp(torch.linalg.norm(sub, dim=-1, keepdim=True), min=1e-12)
    cos_mat = (u @ u.T).abs()
    n_s = int(sub.shape[0])
    mean_abs_cos = float((cos_mat.sum() - cos_mat.diag().sum()).item()) / float(max(n_s * (n_s - 1), 1))

    diff = h64 - h64.mean()
    var = float((diff * diff).mean().item())
    kurt = float(((diff ** 4).mean().item()) / max(var * var, 1e-30)) - 3.0

    return {
        "n_tokens": n_tok,
        "hidden_size": d_model,
        "participation_ratio": _nz(pr, 4),
        "stable_rank": _nz(stable_rank, 4),
        "eff_rank_95": int(er95),
        "eff_rank_99": int(er99),
        "kappa_64": _nz(k64, 4),
        "top1_var_share": _nz(top1, 6),
        "top5_var_share": _nz(top5, 6),
        "mean_abs_cos": _nz(mean_abs_cos, 6),
        "act_kurtosis_excess": _nz(kurt, 4),
    }


def analyze_weight_spectrum_gpu(w_bf16: Any, sigma_in_f32: Any | None, mp_med_cache: dict[tuple[int, int], float]) -> dict[str, Any]:
    import torch

    w = w_bf16.to(torch.float32)
    rows, cols = int(w.shape[0]), int(w.shape[1])
    m, n = min(rows, cols), max(rows, cols)
    gamma = float(m) / float(n)
    if rows <= cols:
        gram = (w @ w.T) / float(n)
        use_left = True
    else:
        gram = (w.T @ w) / float(n)
        use_left = False

    evals, evecs = torch.linalg.eigh(gram)
    evals = torch.clamp(evals.flip(0), min=0.0)
    top_vec = evecs[:, -1]
    svals = torch.sqrt(evals * float(n))

    outlier_align = 0.0
    if sigma_in_f32 is not None and int(sigma_in_f32.numel()) == cols:
        v1 = (w.T @ top_vec) if use_left else top_vec
        v1 = v1 / torch.clamp(torch.linalg.norm(v1), min=1e-12)
        s_dir = torch.sqrt(torch.clamp(sigma_in_f32, min=1e-12))
        s_dir = s_dir / torch.clamp(torch.linalg.norm(s_dir), min=1e-12)
        outlier_align = float(torch.abs((v1 * s_dir).sum()).item())

    key = (m, n)
    if key not in mp_med_cache:
        mp_med_cache[key] = mp_median_exact(gamma)
    mp_med = mp_med_cache[key]

    emp_med = float(torch.median(evals).item())
    sigma2_hat = max(emp_med / max(mp_med, 1e-12), 1e-30)
    sg = math.sqrt(gamma)
    lam_plus = sigma2_hat * ((1.0 + sg) ** 2)
    lam_max = float(evals[0].item())
    bbp_edge_ratio = lam_max / max(lam_plus, 1e-30)
    tw_scale = sigma2_hat * (1.0 + sg) * ((1.0 / sg + 1.0) ** (1.0 / 3.0)) * (float(n) ** (-2.0 / 3.0))
    tau_edge = lam_plus + 3.0 * tw_scale
    sup_count = int((evals > tau_edge).sum().item())

    m1 = float(evals.mean().item())
    m2 = float((evals * evals).mean().item())
    r42_ratio = (m2 / max(m1 * m1, 1e-30)) / (1.0 + gamma)
    tr_eval = float(evals.sum().item())
    stable_rank = tr_eval / max(lam_max, 1e-30)

    w_diff = w - w.mean()
    w_var = float((w_diff * w_diff).mean().item())
    w_kurt = float(((w_diff ** 4).mean().item()) / max(w_var * w_var, 1e-30)) - 3.0

    return {
        "shape": [rows, cols],
        "gamma": _nz(gamma, 6),
        "s_max": _nz(float(svals[0].item()), 5),
        "s_median": _nz(float(torch.median(svals).item()), 5),
        "stable_rank": _nz(stable_rank, 3),
        "bbp_edge_ratio": _nz(bbp_edge_ratio, 4),
        "bbp_supercritical_count": int(sup_count),
        "bbp_supercritical_frac": _nz(float(sup_count) / float(m), 6),
        "wishart_r42_ratio": _nz(r42_ratio, 4),
        "weight_kurtosis_excess": _nz(w_kurt, 4),
        "outlier_alignment_cos": _nz(outlier_align, 6),
    }


def analyze_krein_bilinear_gpu(w_left_bf16: Any, w_right_bf16: Any) -> dict[str, Any]:
    """Krein indefinite inertia & commutator non-normality of square/small bilinear operator B = L @ R."""
    import torch

    b_mat = (w_left_bf16.to(torch.float32) @ w_right_bf16.to(torch.float32)).to(torch.float64)
    s_mat = 0.5 * (b_mat + b_mat.T)
    eigs = torch.linalg.eigvalsh(s_mat)
    n_pos = int((eigs > 1e-12).sum().item())
    n_neg = int((eigs < -1e-12).sum().item())
    asym = float(n_pos - n_neg) / float(max(n_pos + n_neg, 1))
    pos_sum = float(eigs[eigs > 0].sum().item())
    neg_sum = float((-eigs[eigs < 0]).sum().item())
    tr_imb = (pos_sum - neg_sum) / max(pos_sum + neg_sum, 1e-30)
    comm = b_mat @ b_mat.T - b_mat.T @ b_mat
    nn = float(torch.linalg.norm(comm, ord="fro").item()) / max(float((b_mat * b_mat).sum().item()), 1e-30)
    return {
        "dim": int(b_mat.shape[0]),
        "krein_pos": int(n_pos),
        "krein_neg": int(n_neg),
        "krein_signature_asym": _nz(asym, 5),
        "krein_trace_imbalance": _nz(tr_imb, 5),
        "commutator_non_normality": _nz(nn, 5),
    }


def analyze_krein_vo_gqa_gpu(wv: Any, wo: Any, n_q: int, n_kv: int, d_h: int) -> dict[str, Any]:
    gqa = n_q // n_kv
    asyms, nns = [], []
    pos_t, neg_t = 0, 0
    for h in range(n_kv):
        v_h = wv[h * d_h : (h + 1) * d_h, :]
        o_grp = wo[:, h * gqa * d_h : (h + 1) * gqa * d_h].view(wo.shape[0], gqa, d_h).mean(dim=1)
        st = analyze_krein_bilinear_gpu(v_h, o_grp)
        pos_t += st["krein_pos"]
        neg_t += st["krein_neg"]
        asyms.append(st["krein_signature_asym"])
        nns.append(st["commutator_non_normality"])
    return {
        "circuit": "gqa_v_o",
        "krein_pos": int(pos_t),
        "krein_neg": int(neg_t),
        "krein_signature_asym": _nz(statistics.mean(asyms), 5),
        "commutator_non_normality": _nz(statistics.mean(nns), 5),
    }


# =============================================================================
# Section 6: Unified Per-Model Free-Gauge Folding, Quantization & Evaluation
# =============================================================================


def _get_backbone_layers(model: Any, model_key: str) -> list[Any]:
    if model_key == "ministral3_14b":
        return list(model.model.language_model.layers)
    return list(model.model.layers)


def _classify_layer(layer: Any, model_key: str, l_idx: int, cfg: Any) -> str:
    if model_key == "ministral3_14b":
        return "dense_attn_mlp"
    if model_key == "gpt_oss_20b":
        ltypes = getattr(cfg, "layer_types", None)
        if ltypes and l_idx < len(ltypes):
            return f"moe_{ltypes[l_idx]}"
        return "moe_attn"
    # Nemotron-3.5-Lightning
    if hasattr(layer.mixer, "conv1d"):
        return "mamba2_ssm"
    if hasattr(layer.mixer, "experts"):
        return "relu2_moe"
    return "full_attention"


def _run_model_study_on_b200(spec: dict[str, Any], u64_f32: Any, u128_f32: Any, ops_np: dict[str, Any], dev: Any) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers import AutoTokenizer

    mkey = spec["key"]
    hf_id = spec["hf_id"]
    t_m0 = time.monotonic()
    print(f"\n==================== [{mkey}] Loading {hf_id} ====================", flush=True)

    tok_kwargs: dict[str, Any] = {"trust_remote_code": False}
    if mkey == "ministral3_14b":
        tok_kwargs["fix_mistral_regex"] = True
    tokenizer = AutoTokenizer.from_pretrained(hf_id, **tok_kwargs)
    cls = getattr(transformers, spec["loader"])
    model = cls.from_pretrained(
        hf_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
        low_cpu_mem_usage=True,
        attn_implementation=spec["attn_impl"],
    )
    model.eval()
    t_load = time.monotonic() - t_m0
    vram_loaded = float(torch.cuda.memory_allocated(0)) / (1024.0 ** 3)
    cfg = getattr(model.config, "text_config", model.config)
    layers = _get_backbone_layers(model, mkey)
    n_layers = len(layers)
    hidden_size = int(cfg.hidden_size)
    n_q = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    d_h = int(getattr(cfg, "head_dim", hidden_size // n_q))
    print(
        f"[{mkey}] Loaded in {t_load:.1f}s | VRAM={vram_loaded:.2f} GiB | L={n_layers} H={hidden_size} Q/KV={n_q}/{n_kv} d_h={d_h}",
        flush=True,
    )

    # Tokenize strictly disjoint calibration (16) and held-out eval (8) passages (seq_len=128)
    seq_len = 128
    cal_seqs = [tokenizer(txt, return_tensors="pt", truncation=True, max_length=seq_len).input_ids.to(dev) for _, txt in CAL_TOPICS]
    eval_seqs = [tokenizer(txt, return_tensors="pt", truncation=True, max_length=seq_len).input_ids.to(dev) for _, txt in EVAL_TOPICS]
    cal_tokens = int(sum(int(t.numel()) for t in cal_seqs))
    eval_tokens = int(sum(int(t.numel()) for t in eval_seqs))

    # Helper for stock model NLL/PPL evaluation
    def _eval_full_model_nll() -> dict[str, Any]:
        tot_nll = 0.0
        tot_tok = 0
        with torch.inference_mode():
            for ids in eval_seqs:
                logits = model(input_ids=ids, use_cache=False).logits.to(torch.float32)
                sl = logits[:, :-1, :].contiguous()
                lb = ids[:, 1:].contiguous()
                tot_nll += float(F.cross_entropy(sl.view(-1, sl.shape[-1]), lb.view(-1), reduction="sum").item())
                tot_tok += int(lb.numel())
        nll = tot_nll / float(max(tot_tok, 1))
        return {"nll": _nz(nll, 6), "ppl": _nz(math.exp(min(nll, 50.0)), 4), "scored_tokens": int(tot_tok)}

    # =========================================================================
    # Step 1: Arm B Full-Depth Spectral Tomography + Calibration Variance Capture
    # =========================================================================
    t_b0 = time.monotonic()
    # Attach lightweight hooks to ALL layers to capture calibration input variances + eval residual streams
    cal_sum_sq: list[dict[str, Any]] = [{} for _ in range(n_layers)]
    cal_cnts: list[dict[str, int]] = [{} for _ in range(n_layers)]
    eval_res_buf: list[list[Any]] = [[] for _ in range(n_layers)]
    hooks: list[Any] = []

    def _add_sq_hook(mod: Any, l_idx: int, slot: str) -> None:
        def _hk(_m: Any, inp: tuple[Any, ...]) -> None:
            x = inp[0].detach().to(torch.float32).reshape(-1, inp[0].shape[-1])
            s2 = (x * x).sum(dim=0)
            if slot not in cal_sum_sq[l_idx]:
                cal_sum_sq[l_idx][slot] = s2
                cal_cnts[l_idx][slot] = int(x.shape[0])
            else:
                cal_sum_sq[l_idx][slot] = cal_sum_sq[l_idx][slot] + s2
                cal_cnts[l_idx][slot] += int(x.shape[0])
        hooks.append(mod.register_forward_pre_hook(_hk))

    for l_idx, ly in enumerate(layers):
        ltype = _classify_layer(ly, mkey, l_idx, cfg)
        if mkey == "ministral3_14b":
            _add_sq_hook(ly.self_attn.q_proj, l_idx, "in_attn")
            _add_sq_hook(ly.self_attn.o_proj, l_idx, "in_o")
            _add_sq_hook(ly.mlp.gate_proj, l_idx, "in_mlp")
            _add_sq_hook(ly.mlp.down_proj, l_idx, "in_down")
        elif mkey == "gpt_oss_20b":
            _add_sq_hook(ly.self_attn.q_proj, l_idx, "in_attn")
            _add_sq_hook(ly.self_attn.o_proj, l_idx, "in_o")
            _add_sq_hook(ly.mlp.router, l_idx, "in_mlp")
        else:  # nemotron_3p5_lightning_30b
            if ltype == "mamba2_ssm":
                _add_sq_hook(ly.mixer.in_proj, l_idx, "in_mamba")
                _add_sq_hook(ly.mixer.out_proj, l_idx, "in_mamba_out")
            elif ltype == "relu2_moe":
                _add_sq_hook(ly.mixer.gate, l_idx, "in_moe")
                _add_sq_hook(ly.mixer.shared_experts.down_proj, l_idx, "in_sh_down")
            else:
                _add_sq_hook(ly.mixer.q_proj, l_idx, "in_attn")
                _add_sq_hook(ly.mixer.o_proj, l_idx, "in_o")

    try:
        with torch.inference_mode():
            for ids in cal_seqs:
                _ = model(input_ids=ids, use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()
        hooks.clear()

    layer_sigmas: list[dict[str, Any]] = []
    for l_idx in range(n_layers):
        sd: dict[str, Any] = {}
        for slot, s2 in cal_sum_sq[l_idx].items():
            sd[slot] = torch.clamp(s2 / float(max(cal_cnts[l_idx][slot], 1)), min=1e-12)
        layer_sigmas.append(sd)
    del cal_sum_sq, cal_cnts

    # Capture held-out eval residual streams + exact BF16 baseline NLL in one pass!
    def _mk_res_hook(l_idx: int) -> Any:
        def _hk(_m: Any, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, tuple) else out
            eval_res_buf[l_idx].append(t.detach().to(torch.float32).reshape(-1, t.shape[-1]))
        return _hk

    for l_idx, ly in enumerate(layers):
        hooks.append(ly.register_forward_hook(_mk_res_hook(l_idx)))
    try:
        bf16_nll = _eval_full_model_nll()
    finally:
        for hk in hooks:
            hk.remove()
        hooks.clear()

    # Compute full Arm B spectral tomography across all layers of this model
    mp_med_cache: dict[tuple[int, int], float] = {}
    arm_b_layers: list[dict[str, Any]] = []
    for l_idx, ly in enumerate(layers):
        ltype = _classify_layer(ly, mkey, l_idx, cfg)
        h_cat = torch.cat(eval_res_buf[l_idx], dim=0)
        res_spec = analyze_residual_spectrum_gpu(h_cat)
        eval_res_buf[l_idx].clear()

        sd = layer_sigmas[l_idx]
        sig_out: dict[str, Any] = {}
        for slot, sv in sd.items():
            sig_out[slot] = {
                "kappa_sigma": _nz(float((sv.max() / sv.min()).item()), 2),
                "sigma_cv": _nz(float((sv.std() / sv.mean()).item()), 4),
                "top1_energy_share": _nz(float((sv.max() / sv.sum()).item()), 6),
            }

        w_specs: dict[str, Any] = {}
        krein: dict[str, Any] = {}
        if mkey == "ministral3_14b":
            w_specs["q_proj"] = analyze_weight_spectrum_gpu(ly.self_attn.q_proj.weight.data, sd["in_attn"], mp_med_cache)
            w_specs["o_proj"] = analyze_weight_spectrum_gpu(ly.self_attn.o_proj.weight.data, sd["in_o"], mp_med_cache)
            w_specs["gate_proj"] = analyze_weight_spectrum_gpu(ly.mlp.gate_proj.weight.data, sd["in_mlp"], mp_med_cache)
            w_specs["down_proj"] = analyze_weight_spectrum_gpu(ly.mlp.down_proj.weight.data, sd["in_down"], mp_med_cache)
            krein = analyze_krein_vo_gqa_gpu(ly.self_attn.v_proj.weight.data, ly.self_attn.o_proj.weight.data, n_q, n_kv, d_h)
        elif mkey == "gpt_oss_20b":
            w_specs["q_proj"] = analyze_weight_spectrum_gpu(ly.self_attn.q_proj.weight.data, sd["in_attn"], mp_med_cache)
            w_specs["o_proj"] = analyze_weight_spectrum_gpu(ly.self_attn.o_proj.weight.data, sd["in_o"], mp_med_cache)
            # Expert 0 gate_up [H, 2M] -> transpose [2M, H] so input axis is cols
            w_specs["expert0_gate_up"] = analyze_weight_spectrum_gpu(
                ly.mlp.experts.gate_up_proj.data[0].T.contiguous(), sd["in_mlp"], mp_med_cache
            )
            w_specs["expert0_down"] = analyze_weight_spectrum_gpu(
                ly.mlp.experts.down_proj.data[0].T.contiguous(), None, mp_med_cache
            )
            krein = analyze_krein_vo_gqa_gpu(ly.self_attn.v_proj.weight.data, ly.self_attn.o_proj.weight.data, n_q, n_kv, d_h)
        else:
            if ltype == "mamba2_ssm":
                w_specs["in_proj"] = analyze_weight_spectrum_gpu(ly.mixer.in_proj.weight.data, sd["in_mamba"], mp_med_cache)
                w_specs["out_proj"] = analyze_weight_spectrum_gpu(ly.mixer.out_proj.weight.data, sd["in_mamba_out"], mp_med_cache)
                # Bilinear Krein proxy on Mamba-2 (out_proj @ in_proj_x_branch): [H, d_inner] @ [d_inner, H] -> [H, H]
                d_in_m = int(ly.mixer.out_proj.weight.shape[1])
                krein = analyze_krein_bilinear_gpu(
                    ly.mixer.out_proj.weight.data, ly.mixer.in_proj.weight.data[:d_in_m, :]
                )
                krein["circuit"] = "mamba2_out_in"
            elif ltype == "relu2_moe":
                w_specs["shared_up"] = analyze_weight_spectrum_gpu(ly.mixer.shared_experts.up_proj.weight.data, sd["in_moe"], mp_med_cache)
                w_specs["shared_down"] = analyze_weight_spectrum_gpu(
                    ly.mixer.shared_experts.down_proj.weight.data, sd["in_sh_down"], mp_med_cache
                )
                # Routed expert 0
                e0_up = ly.mixer.experts.up_proj.data[0]
                if int(e0_up.shape[1]) != hidden_size:
                    e0_up = e0_up.T.contiguous()
                w_specs["expert0_up"] = analyze_weight_spectrum_gpu(e0_up, sd["in_moe"], mp_med_cache)
                krein = analyze_krein_bilinear_gpu(
                    ly.mixer.shared_experts.up_proj.weight.data, ly.mixer.shared_experts.down_proj.weight.data
                )
                krein["circuit"] = "relu2_shared_up_down"
            else:
                w_specs["q_proj"] = analyze_weight_spectrum_gpu(ly.mixer.q_proj.weight.data, sd["in_attn"], mp_med_cache)
                w_specs["o_proj"] = analyze_weight_spectrum_gpu(ly.mixer.o_proj.weight.data, sd["in_o"], mp_med_cache)
                krein = analyze_krein_vo_gqa_gpu(ly.mixer.v_proj.weight.data, ly.mixer.o_proj.weight.data, n_q, n_kv, d_h)

        arm_b_layers.append({
            "layer": int(l_idx),
            "depth_frac": _nz(float(l_idx) / float(max(n_layers - 1, 1)), 6),
            "block_type": ltype,
            "residual_spectrum": res_spec,
            "cal_input_outliers": sig_out,
            "weight_spectra": w_specs,
            "krein_circuit": krein,
        })
    t_b = time.monotonic() - t_b0
    print(f"[{mkey}] Arm B ({n_layers}L) done in {t_b:.1f}s | BF16 NLL={bf16_nll['nll']:.5f}, PPL={bf16_nll['ppl']:.3f}", flush=True)

    # =========================================================================
    # Step 2: Arm A0 — Exact FP64 Invariance & Architecture Obstructions on REAL Weights
    # =========================================================================
    gen_fp = torch.Generator().manual_seed(20261203)
    if mkey == "ministral3_14b":
        ly2 = layers[2]
        d_sl, nq_sl, nkv_sl, dh_sl, ff_sl = 512, 8, 2, 128, 512
        x_sl = torch.randn((1, 8, d_sl), generator=gen_fp, dtype=torch.float64)
        fp64_check = verify_fp64_dense_block(
            ly2.input_layernorm.weight.data[:d_sl].detach().cpu().to(torch.float64),
            ly2.self_attn.q_proj.weight.data[: nq_sl * dh_sl, :d_sl].detach().cpu().to(torch.float64),
            ly2.self_attn.k_proj.weight.data[: nkv_sl * dh_sl, :d_sl].detach().cpu().to(torch.float64),
            ly2.self_attn.v_proj.weight.data[: nkv_sl * dh_sl, :d_sl].detach().cpu().to(torch.float64),
            ly2.self_attn.o_proj.weight.data[:d_sl, : nq_sl * dh_sl].detach().cpu().to(torch.float64),
            ly2.post_attention_layernorm.weight.data[:d_sl].detach().cpu().to(torch.float64),
            ly2.mlp.gate_proj.weight.data[:ff_sl, :d_sl].detach().cpu().to(torch.float64),
            ly2.mlp.up_proj.weight.data[:ff_sl, :d_sl].detach().cpu().to(torch.float64),
            ly2.mlp.down_proj.weight.data[:d_sl, :ff_sl].detach().cpu().to(torch.float64),
            x_sl,
            torch.from_numpy(ops_np["u128"]).to(torch.float64),
            n_q=nq_sl, n_kv=nkv_sl, d_h=dh_sl, eps=float(cfg.rms_norm_eps),
        )
    elif mkey == "gpt_oss_20b":
        ly1 = layers[1]
        d_sl, nq_sl, nkv_sl, dh_sl, e_sl, m_sl = 256, 16, 2, 64, 4, 128
        x_sl = torch.randn((1, 8, d_sl), generator=gen_fp, dtype=torch.float64)
        fp64_check = verify_fp64_gpt_oss_block(
            ly1.input_layernorm.weight.data[:d_sl].detach().cpu().to(torch.float64),
            ly1.self_attn.q_proj.weight.data[: nq_sl * dh_sl, :d_sl].detach().cpu().to(torch.float64),
            ly1.self_attn.q_proj.bias.data[: nq_sl * dh_sl].detach().cpu().to(torch.float64),
            ly1.self_attn.k_proj.weight.data[: nkv_sl * dh_sl, :d_sl].detach().cpu().to(torch.float64),
            ly1.self_attn.k_proj.bias.data[: nkv_sl * dh_sl].detach().cpu().to(torch.float64),
            ly1.self_attn.v_proj.weight.data[: nkv_sl * dh_sl, :d_sl].detach().cpu().to(torch.float64),
            ly1.self_attn.v_proj.bias.data[: nkv_sl * dh_sl].detach().cpu().to(torch.float64),
            ly1.self_attn.o_proj.weight.data[:d_sl, : nq_sl * dh_sl].detach().cpu().to(torch.float64),
            ly1.self_attn.o_proj.bias.data[:d_sl].detach().cpu().to(torch.float64),
            ly1.self_attn.sinks.data[:nq_sl].detach().cpu().to(torch.float64),
            ly1.post_attention_layernorm.weight.data[:d_sl].detach().cpu().to(torch.float64),
            ly1.mlp.router.weight.data[:e_sl, :d_sl].detach().cpu().to(torch.float64),
            ly1.mlp.router.bias.data[:e_sl].detach().cpu().to(torch.float64),
            ly1.mlp.experts.gate_up_proj.data[:e_sl, :d_sl, : 2 * m_sl].detach().cpu().to(torch.float64),
            ly1.mlp.experts.gate_up_proj_bias.data[:e_sl, : 2 * m_sl].detach().cpu().to(torch.float64),
            ly1.mlp.experts.down_proj.data[:e_sl, :m_sl, :d_sl].detach().cpu().to(torch.float64),
            ly1.mlp.experts.down_proj_bias.data[:e_sl, :d_sl].detach().cpu().to(torch.float64),
            x_sl,
            torch.from_numpy(ops_np["u64"]).to(torch.float64),
            n_q=nq_sl, n_kv=nkv_sl, d_h=dh_sl, eps=float(cfg.rms_norm_eps),
        )
    else:
        # Nemotron-3.5-Lightning: verify Mamba-2 (first mamba) + ReLU^2 MoE (first moe) + Attention (first attn)
        idx_m = next(i for i, ly in enumerate(layers) if _classify_layer(ly, mkey, i, cfg) == "mamba2_ssm")
        idx_e = next(i for i, ly in enumerate(layers) if _classify_layer(ly, mkey, i, cfg) == "relu2_moe")
        idx_a = next(i for i, ly in enumerate(layers) if _classify_layer(ly, mkey, i, cfg) == "full_attention")
        ly_m, ly_e, ly_a = layers[idx_m], layers[idx_e], layers[idx_a]
        d_sl, di_sl, ff_sl = 256, 256, 256
        x_sl = torch.randn((1, 8, d_sl), generator=gen_fp, dtype=torch.float64)
        fp64_m_e = verify_fp64_nemotron_mamba2_and_relu2_moe(
            ly_m.norm.weight.data[:d_sl].detach().cpu().to(torch.float64),
            ly_m.mixer.in_proj.weight.data[: 2 * di_sl, :d_sl].detach().cpu().to(torch.float64),
            ly_m.mixer.norm.weight.data[:di_sl].detach().cpu().to(torch.float64),
            ly_m.mixer.out_proj.weight.data[:d_sl, :di_sl].detach().cpu().to(torch.float64),
            ly_e.norm.weight.data[:d_sl].detach().cpu().to(torch.float64),
            ly_e.mixer.gate.weight.data[:4, :d_sl].detach().cpu().to(torch.float64),
            ly_e.mixer.shared_experts.up_proj.weight.data[:ff_sl, :d_sl].detach().cpu().to(torch.float64),
            ly_e.mixer.shared_experts.down_proj.weight.data[:d_sl, :ff_sl].detach().cpu().to(torch.float64),
            x_sl,
            torch.from_numpy(ops_np["u64"]).to(torch.float64),
            eps=float(getattr(cfg, "layer_norm_epsilon", 1e-5)),
        )
        # Verify pure NemotronHAttention GL(128) on real Attention layer weights (NO RoPE, NO spliced MoE)!
        nq_sl, nkv_sl, dh_sl = 16, 2, 128
        fp64_attn = verify_fp64_nemotron_attention_block(
            ly_a.norm.weight.data[:d_sl].detach().cpu().to(torch.float64),
            ly_a.mixer.q_proj.weight.data[: nq_sl * dh_sl, :d_sl].detach().cpu().to(torch.float64),
            ly_a.mixer.k_proj.weight.data[: nkv_sl * dh_sl, :d_sl].detach().cpu().to(torch.float64),
            ly_a.mixer.v_proj.weight.data[: nkv_sl * dh_sl, :d_sl].detach().cpu().to(torch.float64),
            ly_a.mixer.o_proj.weight.data[:d_sl, : nq_sl * dh_sl].detach().cpu().to(torch.float64),
            x_sl,
            torch.from_numpy(ops_np["u128"]).to(torch.float64),
            n_q=nq_sl, n_kv=nkv_sl, d_h=dh_sl, eps=float(getattr(cfg, "layer_norm_epsilon", 1e-5)),
        )
        fp64_check = {
            **fp64_m_e,
            "attention_gl128_max_abs_diff": fp64_attn["attention_gl128_max_abs_diff"],
            "r5_attention_wrong_inv_vo_max_abs_diff": fp64_attn["r5_attention_wrong_inv_vo_max_abs_diff"],
            "invariance_pass": bool(fp64_m_e["invariance_pass"] and fp64_attn["invariance_pass"]),
            "obstructions_pass": bool(fp64_m_e["obstructions_pass"] and fp64_attn["obstructions_pass"]),
        }
    print(f"[{mkey}] Arm A0 FP64 check: {fp64_check}", flush=True)
    require(fp64_check["invariance_pass"] and fp64_check["obstructions_pass"], f"FP64_FAIL_{mkey}", json.dumps(fp64_check))

    # =========================================================================
    # Step 3: Arm A1 — Real Layerwise Projections (Early/Mid/Late + Worst Outlier)
    # =========================================================================
    t_a1_0 = time.monotonic()
    # Rank layers by peak calibration kappa_sigma
    def _layer_max_ksig(idx: int) -> float:
        outs = arm_b_layers[idx]["cal_input_outliers"]
        return max((v["kappa_sigma"] for v in outs.values()), default=1.0)

    ranked_l = sorted(range(n_layers), key=_layer_max_ksig, reverse=True)
    top_outlier_count = max(4, n_layers // 6)
    top_outlier_layers = ranked_l[:top_outlier_count]

    # Pick 4-5 diverse target layers (early, mid, late + worst outlier, ensuring Mamba/MoE/Attn coverage on Nemotron!)
    if mkey == "nemotron_3p5_lightning_30b":
        m_idxs = [i for i, ly in enumerate(layers) if _classify_layer(ly, mkey, i, cfg) == "mamba2_ssm"]
        e_idxs = [i for i, ly in enumerate(layers) if _classify_layer(ly, mkey, i, cfg) == "relu2_moe"]
        a_idxs = [i for i, ly in enumerate(layers) if _classify_layer(ly, mkey, i, cfg) == "full_attention"]
        a1_target_layers = sorted(set([
            m_idxs[0], m_idxs[len(m_idxs) // 2], m_idxs[-1],
            e_idxs[0], e_idxs[len(e_idxs) // 2],
            a_idxs[0], a_idxs[-1],
            ranked_l[0],
        ]))
    else:
        a1_target_layers = sorted(set([0, 2, n_layers // 2, n_layers - 2, ranked_l[0]]))

    # Capture exact cal & eval activation matrices for target layers only
    cap_cal: dict[tuple[int, str], list[Any]] = {}
    cap_eval: dict[tuple[int, str], list[Any]] = {}

    def _reg_cap(store: dict[tuple[int, str], list[Any]], mod: Any, l_idx: int, slot: str) -> None:
        key = (l_idx, slot)
        store[key] = []
        def _hk(_m: Any, inp: tuple[Any, ...]) -> None:
            store[key].append(inp[0].detach().to(torch.float32).reshape(-1, inp[0].shape[-1]))
        hooks.append(mod.register_forward_pre_hook(_hk))

    def _bind_a1_hooks(store: dict[tuple[int, str], list[Any]]) -> None:
        for l_idx in a1_target_layers:
            ly = layers[l_idx]
            ltype = _classify_layer(ly, mkey, l_idx, cfg)
            if mkey == "ministral3_14b":
                _reg_cap(store, ly.self_attn.q_proj, l_idx, "in_attn")
                _reg_cap(store, ly.self_attn.o_proj, l_idx, "in_o")
                _reg_cap(store, ly.mlp.gate_proj, l_idx, "in_mlp")
                _reg_cap(store, ly.mlp.down_proj, l_idx, "in_down")
            elif mkey == "gpt_oss_20b":
                _reg_cap(store, ly.self_attn.q_proj, l_idx, "in_attn")
                _reg_cap(store, ly.self_attn.o_proj, l_idx, "in_o")
                _reg_cap(store, ly.mlp.router, l_idx, "in_mlp")
            else:
                if ltype == "mamba2_ssm":
                    _reg_cap(store, ly.mixer.in_proj, l_idx, "in_mamba")
                    _reg_cap(store, ly.mixer.out_proj, l_idx, "in_mamba_out")
                elif ltype == "relu2_moe":
                    _reg_cap(store, ly.mixer.gate, l_idx, "in_moe")
                    _reg_cap(store, ly.mixer.shared_experts.down_proj, l_idx, "in_sh_down")
                else:
                    _reg_cap(store, ly.mixer.q_proj, l_idx, "in_attn")
                    _reg_cap(store, ly.mixer.o_proj, l_idx, "in_o")

    _bind_a1_hooks(cap_cal)
    try:
        with torch.inference_mode():
            for ids in cal_seqs:
                _ = model(input_ids=ids, use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()
        hooks.clear()

    _bind_a1_hooks(cap_eval)
    try:
        with torch.inference_mode():
            for ids in eval_seqs:
                _ = model(input_ids=ids, use_cache=False)
    finally:
        for hk in hooks:
            hk.remove()
        hooks.clear()

    arm_a1_projs: dict[str, Any] = {}
    for l_idx in a1_target_layers:
        ly = layers[l_idx]
        ltype = _classify_layer(ly, mkey, l_idx, cfg)
        p_entries: list[tuple[str, Any, str]] = []
        if mkey == "ministral3_14b":
            p_entries = [
                ("q_proj", ly.self_attn.q_proj.weight.data, "in_attn"),
                ("k_proj", ly.self_attn.k_proj.weight.data, "in_attn"),
                ("v_proj", ly.self_attn.v_proj.weight.data, "in_attn"),
                ("o_proj", ly.self_attn.o_proj.weight.data, "in_o"),
                ("gate_proj", ly.mlp.gate_proj.weight.data, "in_mlp"),
                ("up_proj", ly.mlp.up_proj.weight.data, "in_mlp"),
                ("down_proj", ly.mlp.down_proj.weight.data, "in_down"),
            ]
        elif mkey == "gpt_oss_20b":
            p_entries = [
                ("q_proj", ly.self_attn.q_proj.weight.data, "in_attn"),
                ("k_proj", ly.self_attn.k_proj.weight.data, "in_attn"),
                ("v_proj", ly.self_attn.v_proj.weight.data, "in_attn"),
                ("o_proj", ly.self_attn.o_proj.weight.data, "in_o"),
                ("expert0_gate_up", ly.mlp.experts.gate_up_proj.data[0].T.contiguous(), "in_mlp"),
            ]
        else:
            if ltype == "mamba2_ssm":
                p_entries = [
                    ("mamba_in_proj", ly.mixer.in_proj.weight.data, "in_mamba"),
                    ("mamba_out_proj", ly.mixer.out_proj.weight.data, "in_mamba_out"),
                ]
            elif ltype == "relu2_moe":
                e0_up = ly.mixer.experts.up_proj.data[0]
                if int(e0_up.shape[1]) != hidden_size:
                    e0_up = e0_up.T.contiguous()
                p_entries = [
                    ("shared_up_proj", ly.mixer.shared_experts.up_proj.weight.data, "in_moe"),
                    ("shared_down_proj", ly.mixer.shared_experts.down_proj.weight.data, "in_sh_down"),
                    ("expert0_up_proj", e0_up, "in_moe"),
                ]
            else:
                p_entries = [
                    ("q_proj", ly.mixer.q_proj.weight.data, "in_attn"),
                    ("k_proj", ly.mixer.k_proj.weight.data, "in_attn"),
                    ("v_proj", ly.mixer.v_proj.weight.data, "in_attn"),
                    ("o_proj", ly.mixer.o_proj.weight.data, "in_o"),
                ]
        ldict: dict[str, Any] = {}
        for pname, w_mat, slot in p_entries:
            xc = torch.cat(cap_cal[(l_idx, slot)], dim=0)
            xe = torch.cat(cap_eval[(l_idx, slot)], dim=0)
            ldict[pname] = eval_single_projection_arm_a1(w_mat, xc, xe, u64_f32, seed=20261203 + l_idx * 13)
        arm_a1_projs[f"L{l_idx}_{ltype}"] = ldict
    del cap_cal, cap_eval
    gc.collect()
    t_a1 = time.monotonic() - t_a1_0
    print(f"[{mkey}] Arm A1 ({len(arm_a1_projs)} layers) done in {t_a1:.1f}s", flush=True)

    # =========================================================================
    # Step 4: Arm A2 — Full-Model End-to-End Held-Out NLL & PPL Across All Layers
    # =========================================================================
    t_a2_0 = time.monotonic()
    # Keep exact BF16 backup of all decoder layer params in huge 1.28 TiB host RAM!
    cpu_backup = [{k: v.detach().cpu().clone() for k, v in ly.state_dict().items()} for ly in layers]

    def _restore_all_layers() -> None:
        for ly, st in zip(layers, cpu_backup):
            for k, p in ly.named_parameters():
                if k in st:
                    p.data.copy_(st[k], non_blocking=True)
        torch.cuda.synchronize()

    u_dh_f32 = u64_f32 if d_h == 64 else u128_f32
    gqa = n_q // n_kv
    top_out_set = set(top_outlier_layers)

    def _fold_and_quantize_all(mode: str, qname: str | None, use_sih_top: bool = False) -> dict[str, Any]:
        tot_w_elems = 0
        tot_w_bits = 0.0
        ref_bpw = 4.50 if qname == "nvfp4_g16" else (4.25 if qname == "int4_g64" else 16.0)
        use_fg = mode in ("full_free_gauge", "full_free_gauge_sih", "r5_shuffled_d_star")
        use_r2 = mode in ("quarot_r2", "full_free_gauge", "full_free_gauge_sih", "r5_wrong_inv_vo", "r5_shuffled_d_star")
        wrong_inv = mode == "r5_wrong_inv_vo"
        shuf = mode == "r5_shuffled_d_star"

        def _maybe_shuf(v: Any, seed_off: int) -> Any:
            if not shuf:
                return v
            g = torch.Generator(device=v.device).manual_seed(20261203 + seed_off)
            return v.reshape(-1)[torch.randperm(v.numel(), generator=g, device=v.device)].view_as(v)

        def _q_lin(w_f32: Any, sig: Any | None, sih_k: int) -> Any:
            nonlocal tot_w_elems, tot_w_bits
            m_r, k_c = int(w_f32.shape[0]), int(w_f32.shape[1])
            tot_w_elems += m_r * k_c
            if qname is None:
                tot_w_bits += 16.0 * m_r * k_c
                return w_f32
            if sih_k > 0 and sig is not None and int(sig.numel()) == k_c:
                bpw_eff = compute_sih_col_bpw(sih_k, m_r, k_c, 16, ref_bpw)
                tot_w_bits += bpw_eff * m_r * k_c
                return apply_sih_col_quant_torch(w_f32, sig, sih_k, qname, u64_f32=None)
            tot_w_bits += ref_bpw * m_r * k_c
            return apply_quant_torch(w_f32, qname)

        def _apply_vo_gauge(
            wq: Any, wk: Any, wv: Any, bv: Any | None, wo: Any, sig_o: Any, l_idx: int
        ) -> tuple[Any, Any | None, Any, Any]:
            so_eff = sig_o.clone()
            if not (use_r2 or use_fg):
                return wv, bv, wo, so_eff
            wo_col_sq = (wo * wo).sum(dim=0).view(n_q, d_h).to(torch.float64)
            so_h = torch.clamp(sig_o.to(torch.float64), min=1e-12).view(n_q, d_h)
            for h in range(n_kv):
                r0, r1 = h * gqa, (h + 1) * gqa
                sl_v = slice(h * d_h, (h + 1) * d_h)
                if use_fg:
                    sig_eff = so_h[r0:r1].sum(dim=0)
                    w_eff_rms = torch.sqrt(torch.clamp(wo_col_sq[r0:r1].sum(dim=0) / float(wo.shape[0] * gqa), min=1e-16))
                    d_h_vec = _maybe_shuf(_geomean_norm_f32((sig_eff ** 0.25) * (w_eff_rms ** -0.5)), l_idx * 31 + h)
                else:
                    d_h_vec = torch.ones(d_h, device=dev, dtype=torch.float32)
                if use_r2:
                    m_h = u_dh_f32 * (1.0 / d_h_vec)[None, :]
                    m_inv = d_h_vec[:, None] * (u_dh_f32 if wrong_inv else u_dh_f32.T)
                else:
                    m_h = torch.diag(1.0 / d_h_vec)
                    m_inv = torch.diag(d_h_vec)
                wv[sl_v] = m_h @ wv[sl_v]
                if bv is not None:
                    bv[sl_v] = m_h @ bv[sl_v]
                for r in range(r0, r1):
                    sl_o = slice(r * d_h, (r + 1) * d_h)
                    wo[:, sl_o] = wo[:, sl_o] @ m_inv
                    base_s = so_eff[sl_o] / (d_h_vec * d_h_vec)
                    so_eff[sl_o] = base_s.mean().expand(d_h) if use_r2 else base_s
            return wv, bv, wo, so_eff

        for l_idx, ly in enumerate(layers):
            ltype = _classify_layer(ly, mkey, l_idx, cfg)
            sd = layer_sigmas[l_idx]
            sih_k = 4 if (use_sih_top and l_idx in top_out_set) else 0

            if mkey == "ministral3_14b":
                g_in = ly.input_layernorm.weight.data.to(torch.float32)
                wq = ly.self_attn.q_proj.weight.data.to(torch.float32)
                wk = ly.self_attn.k_proj.weight.data.to(torch.float32)
                wv = ly.self_attn.v_proj.weight.data.to(torch.float32)
                wo = ly.self_attn.o_proj.weight.data.to(torch.float32)
                s_in = sd["in_attn"].clone()
                if use_fg:
                    m_qkv = float(wq.shape[0] + wk.shape[0] + wv.shape[0])
                    w_rms = torch.sqrt(torch.clamp(((wq * wq).sum(0) + (wk * wk).sum(0) + (wv * wv).sum(0)) / m_qkv, min=1e-16)).to(torch.float64)
                    d_in = _maybe_shuf(_geomean_norm_f32((s_in.to(torch.float64) ** 0.25) * (w_rms ** -0.5)), l_idx * 7 + 1)
                    g_in = g_in / d_in
                    wq = wq * d_in[None, :]
                    wk = wk * d_in[None, :]
                    wv = wv * d_in[None, :]
                    s_in = s_in / (d_in * d_in)
                wv, _, wo, s_o = _apply_vo_gauge(wq, wk, wv, None, wo, sd["in_o"], l_idx)
                ly.input_layernorm.weight.data.copy_(g_in.to(torch.bfloat16))
                ly.self_attn.q_proj.weight.data.copy_(_q_lin(wq, s_in, sih_k).to(torch.bfloat16))
                ly.self_attn.k_proj.weight.data.copy_(_q_lin(wk, s_in, sih_k).to(torch.bfloat16))
                ly.self_attn.v_proj.weight.data.copy_(_q_lin(wv, s_in, sih_k).to(torch.bfloat16))
                ly.self_attn.o_proj.weight.data.copy_(_q_lin(wo, s_o, sih_k).to(torch.bfloat16))
                del g_in, wq, wk, wv, wo

                g_p = ly.post_attention_layernorm.weight.data.to(torch.float32)
                wg = ly.mlp.gate_proj.weight.data.to(torch.float32)
                wu = ly.mlp.up_proj.weight.data.to(torch.float32)
                wd = ly.mlp.down_proj.weight.data.to(torch.float32)
                s_p = sd["in_mlp"].clone()
                s_d = sd["in_down"].clone()
                if use_fg:
                    w_rms = torch.sqrt(torch.clamp(((wg * wg).sum(0) + (wu * wu).sum(0)) / float(wg.shape[0] + wu.shape[0]), min=1e-16)).to(torch.float64)
                    d_p = _maybe_shuf(_geomean_norm_f32((s_p.to(torch.float64) ** 0.25) * (w_rms ** -0.5)), l_idx * 7 + 2)
                    g_p = g_p / d_p
                    wg = wg * d_p[None, :]
                    wu = wu * d_p[None, :]
                    s_p = s_p / (d_p * d_p)
                    wd_rms = torch.sqrt(torch.clamp((wd * wd).mean(0), min=1e-16)).to(torch.float64)
                    d_u = _maybe_shuf(_geomean_norm_f32((s_d.to(torch.float64) ** 0.25) * (wd_rms ** -0.5)), l_idx * 7 + 3)
                    wu = wu / d_u[:, None]
                    wd = wd * d_u[None, :]
                    s_d = s_d / (d_u * d_u)
                ly.post_attention_layernorm.weight.data.copy_(g_p.to(torch.bfloat16))
                ly.mlp.gate_proj.weight.data.copy_(_q_lin(wg, s_p, sih_k).to(torch.bfloat16))
                ly.mlp.up_proj.weight.data.copy_(_q_lin(wu, s_p, sih_k).to(torch.bfloat16))
                ly.mlp.down_proj.weight.data.copy_(_q_lin(wd, s_d, sih_k).to(torch.bfloat16))
                del g_p, wg, wu, wd

            elif mkey == "gpt_oss_20b":
                g_in = ly.input_layernorm.weight.data.to(torch.float32)
                wq = ly.self_attn.q_proj.weight.data.to(torch.float32)
                wk = ly.self_attn.k_proj.weight.data.to(torch.float32)
                wv = ly.self_attn.v_proj.weight.data.to(torch.float32)
                bv = ly.self_attn.v_proj.bias.data.to(torch.float32)
                wo = ly.self_attn.o_proj.weight.data.to(torch.float32)
                s_in = sd["in_attn"].clone()
                if use_fg:
                    m_qkv = float(wq.shape[0] + wk.shape[0] + wv.shape[0])
                    w_rms = torch.sqrt(torch.clamp(((wq * wq).sum(0) + (wk * wk).sum(0) + (wv * wv).sum(0)) / m_qkv, min=1e-16)).to(torch.float64)
                    d_in = _maybe_shuf(_geomean_norm_f32((s_in.to(torch.float64) ** 0.25) * (w_rms ** -0.5)), l_idx * 7 + 1)
                    g_in = g_in / d_in
                    wq = wq * d_in[None, :]
                    wk = wk * d_in[None, :]
                    wv = wv * d_in[None, :]
                    s_in = s_in / (d_in * d_in)
                wv, bv, wo, s_o = _apply_vo_gauge(wq, wk, wv, bv, wo, sd["in_o"], l_idx)
                ly.input_layernorm.weight.data.copy_(g_in.to(torch.bfloat16))
                ly.self_attn.q_proj.weight.data.copy_(_q_lin(wq, s_in, sih_k).to(torch.bfloat16))
                ly.self_attn.k_proj.weight.data.copy_(_q_lin(wk, s_in, sih_k).to(torch.bfloat16))
                ly.self_attn.v_proj.weight.data.copy_(_q_lin(wv, s_in, sih_k).to(torch.bfloat16))
                ly.self_attn.v_proj.bias.data.copy_(bv.to(torch.bfloat16))
                ly.self_attn.o_proj.weight.data.copy_(_q_lin(wo, s_o, sih_k).to(torch.bfloat16))
                del g_in, wq, wk, wv, bv, wo

                # GptOss MoE: Router-aware Pre-LN D* (clamped+1 SwiGLU obstructs up->down!)
                g_p = ly.post_attention_layernorm.weight.data.to(torch.float32)
                wr = ly.mlp.router.weight.data.to(torch.float32)
                gu = ly.mlp.experts.gate_up_proj.data  # [E, H, 2M]
                dw = ly.mlp.experts.down_proj.data     # [E, M, H]
                s_p = sd["in_mlp"].clone()
                if use_fg:
                    # Mean squared weight energy per input channel across all 32 experts
                    gu_rms = torch.sqrt(torch.clamp((gu.to(torch.float32) ** 2).mean(dim=(0, 2)), min=1e-16)).to(torch.float64)
                    d_p = _maybe_shuf(_geomean_norm_f32((s_p.to(torch.float64) ** 0.25) * (gu_rms ** -0.5)), l_idx * 7 + 2)
                    g_p = g_p / d_p
                    wr = wr * d_p[None, :]
                    ly.mlp.experts.gate_up_proj.data.copy_((gu.to(torch.float32) * d_p[None, :, None]).to(torch.bfloat16))
                ly.post_attention_layernorm.weight.data.copy_(g_p.to(torch.bfloat16))
                ly.mlp.router.weight.data.copy_(wr.to(torch.bfloat16))
                if qname is not None:
                    ly.mlp.experts.gate_up_proj.data.copy_(quantize_3d_experts_along_in_dim(ly.mlp.experts.gate_up_proj.data, 1, qname))
                    ly.mlp.experts.down_proj.data.copy_(quantize_3d_experts_along_in_dim(dw, 1, qname))
                    n_e_w = int(gu.numel() + dw.numel())
                    tot_w_elems += n_e_w
                    tot_w_bits += ref_bpw * n_e_w
                del g_p, wr

            else:  # nemotron_3p5_lightning_30b
                if ltype == "full_attention":
                    g_in = ly.norm.weight.data.to(torch.float32)
                    wq = ly.mixer.q_proj.weight.data.to(torch.float32)
                    wk = ly.mixer.k_proj.weight.data.to(torch.float32)
                    wv = ly.mixer.v_proj.weight.data.to(torch.float32)
                    wo = ly.mixer.o_proj.weight.data.to(torch.float32)
                    s_in = sd["in_attn"].clone()
                    if use_fg:
                        m_qkv = float(wq.shape[0] + wk.shape[0] + wv.shape[0])
                        w_rms = torch.sqrt(torch.clamp(((wq * wq).sum(0) + (wk * wk).sum(0) + (wv * wv).sum(0)) / m_qkv, min=1e-16)).to(torch.float64)
                        d_in = _maybe_shuf(_geomean_norm_f32((s_in.to(torch.float64) ** 0.25) * (w_rms ** -0.5)), l_idx * 7 + 1)
                        g_in = g_in / d_in
                        wq = wq * d_in[None, :]
                        wk = wk * d_in[None, :]
                        wv = wv * d_in[None, :]
                        s_in = s_in / (d_in * d_in)
                    wv, _, wo, s_o = _apply_vo_gauge(wq, wk, wv, None, wo, sd["in_o"], l_idx)
                    ly.norm.weight.data.copy_(g_in.to(torch.bfloat16))
                    ly.mixer.q_proj.weight.data.copy_(_q_lin(wq, s_in, sih_k).to(torch.bfloat16))
                    ly.mixer.k_proj.weight.data.copy_(_q_lin(wk, s_in, sih_k).to(torch.bfloat16))
                    ly.mixer.v_proj.weight.data.copy_(_q_lin(wv, s_in, sih_k).to(torch.bfloat16))
                    ly.mixer.o_proj.weight.data.copy_(_q_lin(wo, s_o, sih_k).to(torch.bfloat16))
                    del g_in, wq, wk, wv, wo

                elif ltype == "mamba2_ssm":
                    g_in = ly.norm.weight.data.to(torch.float32)
                    win = ly.mixer.in_proj.weight.data.to(torch.float32)
                    mnorm = ly.mixer.norm.weight.data.to(torch.float32)
                    wout = ly.mixer.out_proj.weight.data.to(torch.float32)
                    s_in = sd["in_mamba"].clone()
                    s_out = sd["in_mamba_out"].clone()
                    if use_fg:
                        # 1. Pre-LN D* -> in_proj
                        win_rms = torch.sqrt(torch.clamp((win * win).mean(0), min=1e-16)).to(torch.float64)
                        d_in = _maybe_shuf(_geomean_norm_f32((s_in.to(torch.float64) ** 0.25) * (win_rms ** -0.5)), l_idx * 7 + 1)
                        g_in = g_in / d_in
                        win = win * d_in[None, :]
                        s_in = s_in / (d_in * d_in)
                        # 2. Mamba-2 Post-Norm D* (mixer.norm / d_out, mixer.out_proj * d_out)
                        wout_rms = torch.sqrt(torch.clamp((wout * wout).mean(0), min=1e-16)).to(torch.float64)
                        d_out = _maybe_shuf(_geomean_norm_f32((s_out.to(torch.float64) ** 0.25) * (wout_rms ** -0.5)), l_idx * 7 + 2)
                        mnorm = mnorm / d_out
                        wout = wout * d_out[None, :]
                        s_out = s_out / (d_out * d_out)
                    ly.norm.weight.data.copy_(g_in.to(torch.bfloat16))
                    ly.mixer.in_proj.weight.data.copy_(_q_lin(win, s_in, sih_k).to(torch.bfloat16))
                    ly.mixer.norm.weight.data.copy_(mnorm.to(torch.bfloat16))
                    ly.mixer.out_proj.weight.data.copy_(_q_lin(wout, s_out, sih_k).to(torch.bfloat16))
                    del g_in, win, mnorm, wout

                else:  # relu2_moe
                    g_in = ly.norm.weight.data.to(torch.float32)
                    wgate = ly.mixer.gate.weight.data.to(torch.float32)
                    sh_up = ly.mixer.shared_experts.up_proj.weight.data.to(torch.float32)
                    sh_dw = ly.mixer.shared_experts.down_proj.weight.data.to(torch.float32)
                    ex_up = ly.mixer.experts.up_proj.data
                    ex_dw = ly.mixer.experts.down_proj.data
                    # Detect routed expert layout dynamically: [E, M, H] (in_axis=2) vs [E, H, M] (in_axis=1)
                    up_in_ax = 2 if int(ex_up.shape[2]) == hidden_size else 1
                    dw_in_ax = 1 if int(ex_dw.shape[2]) == hidden_size else 2
                    s_in = sd["in_moe"].clone()
                    s_sh_d = sd["in_sh_down"].clone()
                    if use_fg:
                        # 1. Router+Shared+Routed Pre-LN D*
                        if up_in_ax == 2:
                            ex_rms2 = (ex_up.to(torch.float32) ** 2).mean(dim=(0, 1))
                        else:
                            ex_rms2 = (ex_up.to(torch.float32) ** 2).mean(dim=(0, 2))
                        sh_rms2 = (sh_up * sh_up).mean(dim=0)
                        w_rms = torch.sqrt(torch.clamp(0.5 * (ex_rms2 + sh_rms2), min=1e-16)).to(torch.float64)
                        d_in = _maybe_shuf(_geomean_norm_f32((s_in.to(torch.float64) ** 0.25) * (w_rms ** -0.5)), l_idx * 7 + 1)
                        g_in = g_in / d_in
                        wgate = wgate * d_in[None, :]
                        sh_up = sh_up * d_in[None, :]
                        s_in = s_in / (d_in * d_in)
                        if up_in_ax == 2:
                            ly.mixer.experts.up_proj.data.copy_((ex_up.to(torch.float32) * d_in[None, None, :]).to(torch.bfloat16))
                        else:
                            ly.mixer.experts.up_proj.data.copy_((ex_up.to(torch.float32) * d_in[None, :, None]).to(torch.bfloat16))
                        # 2. BRAND-NEW Degree-2 ReLU^2 Quadratic Gauge on shared_experts: up / sqrt(s*), down * s*!
                        sh_dw_rms = torch.sqrt(torch.clamp((sh_dw * sh_dw).mean(0), min=1e-16)).to(torch.float64)
                        s_star = _maybe_shuf(_geomean_norm_f32((s_sh_d.to(torch.float64) ** 0.25) * (sh_dw_rms ** -0.5)), l_idx * 7 + 2)
                        d_quad = torch.sqrt(s_star)
                        sh_up = sh_up / d_quad[:, None]
                        sh_dw = sh_dw * s_star[None, :]
                        s_sh_d = s_sh_d / (s_star * s_star)
                        # 3. Degree-2 ReLU^2 weight-balancing quadratic gauge on all 128 routed experts (d_e = w_dw_rms^{-1/4})
                        dw_f32 = ex_dw.to(torch.float32)
                        up_f32 = ly.mixer.experts.up_proj.data.to(torch.float32)
                        dw_col_rms = torch.sqrt(torch.clamp((dw_f32 * dw_f32).mean(dim=(2 if dw_in_ax == 1 else 1)), min=1e-16)).to(torch.float64)
                        # Per-expert geomean-normalized s_e = dw_col_rms^{-1/2} (zero-activation-variance-assumption weight equilibration)
                        log_s = -0.5 * torch.log(torch.clamp(dw_col_rms, min=1e-16))
                        log_s = log_s - log_s.mean(dim=-1, keepdim=True)
                        s_e = torch.clamp(torch.exp(log_s), min=0.25, max=4.0).to(torch.float32)
                        d_e = torch.sqrt(s_e)
                        if up_in_ax == 2:
                            up_f32 = up_f32 / d_e[:, :, None]
                        else:
                            up_f32 = up_f32 / d_e[:, None, :]
                        if dw_in_ax == 1:
                            dw_f32 = dw_f32 * s_e[:, :, None]
                        else:
                            dw_f32 = dw_f32 * s_e[:, None, :]
                        ly.mixer.experts.up_proj.data.copy_(up_f32.to(torch.bfloat16))
                        ly.mixer.experts.down_proj.data.copy_(dw_f32.to(torch.bfloat16))
                        del dw_f32, up_f32

                    ly.norm.weight.data.copy_(g_in.to(ly.norm.weight.dtype))
                    ly.mixer.gate.weight.data.copy_(wgate.to(ly.mixer.gate.weight.dtype))
                    ly.mixer.shared_experts.up_proj.weight.data.copy_(_q_lin(sh_up, s_in, sih_k).to(torch.bfloat16))
                    ly.mixer.shared_experts.down_proj.weight.data.copy_(_q_lin(sh_dw, s_sh_d, sih_k).to(torch.bfloat16))
                    if qname is not None:
                        ly.mixer.experts.up_proj.data.copy_(quantize_3d_experts_along_in_dim(ly.mixer.experts.up_proj.data, up_in_ax, qname))
                        ly.mixer.experts.down_proj.data.copy_(quantize_3d_experts_along_in_dim(ly.mixer.experts.down_proj.data, dw_in_ax, qname))
                        n_e_w = int(ex_up.numel() + ex_dw.numel())
                        tot_w_elems += n_e_w
                        tot_w_bits += ref_bpw * n_e_w
                    del g_in, wgate, sh_up, sh_dw

        subset_bpw = _nz(tot_w_bits / float(max(tot_w_elems, 1)), 6)
        return {
            "model_avg_bpw": subset_bpw,
            "quantized_subset_bpw": subset_bpw,
            "quant_implementation": "simulated_bf16_fake_quant_storage",
            "a2_uses_u64_rotation": False,
            "extra_runtime_ops": 0,
        }

    # Check whole-model pre-quant BF16 parity AFTER folding Full Free-Gauge into EVERY layer of the model!
    _restore_all_layers()
    _ = _fold_and_quantize_all("full_free_gauge", None, use_sih_top=False)
    prequant_fg_bf16_nll = _eval_full_model_nll()
    prequant_fg_bf16_nll["delta_nll_vs_bf16"] = _nz(prequant_fg_bf16_nll["nll"] - bf16_nll["nll"], 6)
    print(f"[{mkey}] Pre-quant ALL-{n_layers}L Full Free-Gauge BF16 delta_nll = {prequant_fg_bf16_nll['delta_nll_vs_bf16']:+.6f}", flush=True)

    # Measure sustained 20 Hz NVML prefill (>=1.5s steady window -> >=30 polls) on Folded Full Free-Gauge vs Baseline BF16!
    prefill_bs, prefill_seq = 4, 128
    pf_ids = torch.randint(100, 30000, (prefill_bs, prefill_seq), device=dev, dtype=torch.long)
    with torch.inference_mode():
        for _ in range(3):
            _ = model(input_ids=pf_ids, use_cache=False).logits
    torch.cuda.synchronize()
    mon_fg = SteadyNvmlMonitor(device_index=0, poll_hz=20.0)
    mon_fg.start()
    fg_steps = 0
    t_nv0 = time.monotonic()
    with torch.inference_mode():
        while fg_steps < 20 or (time.monotonic() - t_nv0) < 1.5:
            _ = model(input_ids=pf_ids, use_cache=False).logits
            fg_steps += 1
        torch.cuda.synchronize()
    nvml_prefill_fg = mon_fg.stop(total_tokens=prefill_bs * prefill_seq * fg_steps, steps=fg_steps)

    _restore_all_layers()
    with torch.inference_mode():
        for _ in range(3):
            _ = model(input_ids=pf_ids, use_cache=False).logits
    torch.cuda.synchronize()
    mon_base = SteadyNvmlMonitor(device_index=0, poll_hz=20.0)
    mon_base.start()
    base_steps = 0
    t_nv1 = time.monotonic()
    with torch.inference_mode():
        while base_steps < 20 or (time.monotonic() - t_nv1) < 1.5:
            _ = model(input_ids=pf_ids, use_cache=False).logits
            base_steps += 1
        torch.cuda.synchronize()
    nvml_prefill_base = mon_base.stop(total_tokens=prefill_bs * prefill_seq * base_steps, steps=base_steps)
    del pf_ids

    # Evaluate TRUE End-to-End Held-Out NLL & PPL for all quantized arms
    e2e_specs: tuple[tuple[str, str, str, bool], ...] = (
        ("nvfp4_g16_id", "id", "nvfp4_g16", False),
        ("nvfp4_g16_quarot_r2", "quarot_r2", "nvfp4_g16", False),
        ("nvfp4_g16_full_free_gauge", "full_free_gauge", "nvfp4_g16", False),
        ("nvfp4_g16_full_free_gauge_sih_top", "full_free_gauge_sih", "nvfp4_g16", True),
        ("nvfp4_g16_r5_wrong_inv_vo", "r5_wrong_inv_vo", "nvfp4_g16", False),
        ("nvfp4_g16_r5_shuffled_d_star", "r5_shuffled_d_star", "nvfp4_g16", False),
        ("int4_g64_id", "id", "int4_g64", False),
        ("int4_g64_quarot_r2", "quarot_r2", "int4_g64", False),
        ("int4_g64_full_free_gauge", "full_free_gauge", "int4_g64", False),
        ("int4_g64_full_free_gauge_sih_top", "full_free_gauge_sih", "int4_g64", True),
    )
    e2e_results: dict[str, Any] = {"bf16_exact": bf16_nll, "bf16_full_free_gauge_folded": prequant_fg_bf16_nll}
    for ak, mode, qname, use_sih in e2e_specs:
        _restore_all_layers()
        meta = _fold_and_quantize_all(mode, qname, use_sih_top=use_sih)
        st = _eval_full_model_nll()
        st["delta_nll_vs_bf16"] = _nz(st["nll"] - bf16_nll["nll"], 6)
        st["delta_ppl_vs_bf16"] = _nz(st["ppl"] - bf16_nll["ppl"], 4)
        st["model_avg_bpw"] = meta["model_avg_bpw"]
        st["extra_runtime_ops"] = 0
        e2e_results[ak] = st
        print(
            f"  [{mkey} E2E] {ak:36s}: NLL={st['nll']:.5f} (d={st['delta_nll_vs_bf16']:+.5f}), "
            f"PPL={st['ppl']:.3f}, bpw={st['model_avg_bpw']:.5f}",
            flush=True,
        )

    t_a2 = time.monotonic() - t_a2_0

    # Arm B per-model & per-block-type summary
    prs = [x["residual_spectrum"]["participation_ratio"] for x in arm_b_layers]
    sranks = [x["residual_spectrum"]["stable_rank"] for x in arm_b_layers]
    k64s = [x["residual_spectrum"]["kappa_64"] for x in arm_b_layers]
    max_ksigs = [_layer_max_ksig(i) for i in range(n_layers)]
    by_btype: dict[str, list[dict[str, Any]]] = {}
    for x in arm_b_layers:
        by_btype.setdefault(x["block_type"], []).append(x)
    btype_summary: dict[str, Any] = {}
    for bt, items in sorted(by_btype.items()):
        bt_bbps = [w["bbp_edge_ratio"] for it in items for w in it["weight_spectra"].values()]
        bt_kurts = [w["weight_kurtosis_excess"] for it in items for w in it["weight_spectra"].values()]
        btype_summary[bt] = {
            "count": len(items),
            "pr_mean": _nz(statistics.mean(it["residual_spectrum"]["participation_ratio"] for it in items), 3),
            "stable_rank_mean": _nz(statistics.mean(it["residual_spectrum"]["stable_rank"] for it in items), 3),
            "kappa_64_median": _nz(statistics.median(it["residual_spectrum"]["kappa_64"] for it in items), 2),
            "max_kappa_sigma_median": _nz(
                statistics.median(max(v["kappa_sigma"] for v in it["cal_input_outliers"].values()) for it in items), 2
            ),
            "weight_bbp_edge_ratio_mean": _nz(statistics.mean(bt_bbps), 4),
            "weight_kurtosis_mean": _nz(statistics.mean(bt_kurts), 4),
            "krein_asym_mean": _nz(statistics.mean(it["krein_circuit"]["krein_signature_asym"] for it in items), 5),
            "krein_nn_mean": _nz(statistics.mean(it["krein_circuit"]["commutator_non_normality"] for it in items), 5),
        }

    # Cleanup model + CPU backup + loop refs + HF cache before moving to next 2026 model!
    ly2 = ly1 = ly_m = ly_e = ly_a = ly = None
    del ly2, ly1, ly_m, ly_e, ly_a, ly, model, cpu_backup, layers, layer_sigmas, cal_seqs, eval_seqs
    gc.collect()
    torch.cuda.empty_cache()
    teardown_mib = float(torch.cuda.memory_allocated(0)) / (1024.0 ** 2)
    hf_cache = Path.home() / ".cache" / "huggingface" / "hub"
    if hf_cache.exists():
        shutil.rmtree(hf_cache, ignore_errors=True)

    return {
        "model_key": mkey,
        "hf_id": hf_id,
        "family": spec["family"],
        "params_b": spec["params_b"],
        "architecture": {
            "num_hidden_layers": n_layers,
            "hidden_size": hidden_size,
            "num_attention_heads": n_q,
            "num_key_value_heads": n_kv,
            "head_dim": d_h,
            "attn_impl": spec["attn_impl"],
        },
        "timing_and_vram": {
            "load_s": _nz(t_load, 2),
            "arm_b_s": _nz(t_b, 2),
            "arm_a1_s": _nz(t_a1, 2),
            "arm_a2_nvml_s": _nz(t_a2, 2),
            "total_model_s": _nz(time.monotonic() - t_m0, 2),
            "loaded_vram_gib": _nz(vram_loaded, 3),
            "teardown_vram_mib": _nz(teardown_mib, 3),
            "cal_tokens": cal_tokens,
            "eval_tokens": eval_tokens,
        },
        "arm_a0_fp64_exact_and_obstructions": fp64_check,
        "arm_a1_projections": arm_a1_projs,
        "arm_a2_e2e_nll": e2e_results,
        "arm_a3_nvml_telemetry": {
            "prefill_bf16_baseline": nvml_prefill_base,
            "prefill_bf16_full_free_gauge_folded": nvml_prefill_fg,
            "prefill_tok_s_ratio_fg_over_base": _nz(
                nvml_prefill_fg["tok_per_s"] / max(nvml_prefill_base["tok_per_s"], 1e-9), 4
            ),
            "prefill_tok_j_ratio_fg_over_base": _nz(
                nvml_prefill_fg["tok_per_j"] / max(nvml_prefill_base["tok_per_j"], 1e-9), 4
            ),
        },
        "arm_b": {
            "summary": {
                "num_layers": n_layers,
                "pr_mean": _nz(statistics.mean(prs), 3),
                "pr_min": _nz(min(prs), 3),
                "pr_min_layer": int(min(range(n_layers), key=lambda i: prs[i])),
                "stable_rank_mean": _nz(statistics.mean(sranks), 3),
                "kappa_64_median": _nz(statistics.median(k64s), 2),
                "kappa_64_max": _nz(max(k64s), 2),
                "kappa_64_max_layer": int(max(range(n_layers), key=lambda i: k64s[i])),
                "kappa_sigma_max": _nz(max(max_ksigs), 2),
                "kappa_sigma_max_layer": int(max(range(n_layers), key=lambda i: max_ksigs[i])),
                "top_outlier_layers": [int(i) for i in top_outlier_layers],
                "by_block_type": btype_summary,
            },
            "layers": arm_b_layers,
        },
    }


def _run_remote_all3_b200_impl() -> dict[str, Any]:
    import torch
    import transformers
    import safetensors

    t_wall0 = time.monotonic()
    dev = torch.device("cuda:0")
    torch.cuda.set_device(dev)
    _ = torch.empty((1,), device=dev)
    del _
    torch.cuda.reset_peak_memory_stats(dev)
    torch.set_grad_enabled(False)

    props = torch.cuda.get_device_properties(0)
    hw_info = {
        "gpu_name": str(torch.cuda.get_device_name(0)),
        "vram_gib": _nz(float(props.total_memory) / (1024.0 ** 3), 2),
        "compute_capability": [int(props.major), int(props.minor)],
        "sm_count": int(props.multi_processor_count),
        "torch_version": str(torch.__version__),
        "cuda_version": str(torch.version.cuda),
        "transformers_version": str(transformers.__version__),
        "safetensors_version": str(safetensors.__version__),
    }
    ops_np = build_u64_u128_np()
    u64_f32 = torch.from_numpy(ops_np["u64"]).to(device=dev, dtype=torch.float32)
    u128_f32 = torch.from_numpy(ops_np["u128"]).to(device=dev, dtype=torch.float32)

    models_out: dict[str, Any] = {}
    for spec in MODEL_SPECS:
        require(time.monotonic() - t_wall0 < SOFT_WALL_LIMIT_S, "SOFT_WALL_LIMIT", "Stopping before budget cap")
        models_out[spec["key"]] = _run_model_study_on_b200(spec, u64_f32, u128_f32, ops_np, dev)

    del u64_f32, u128_f32
    gc.collect()
    torch.cuda.empty_cache()
    peak_vram_gib = float(torch.cuda.max_memory_allocated(0)) / (1024.0 ** 3)
    teardown_vram_mib = float(torch.cuda.memory_allocated(0)) / (1024.0 ** 2)
    total_wall_s = time.monotonic() - t_wall0
    est_spend = (total_wall_s / 3600.0) * B200_HOURLY_USD

    nvml_peak_used_gib = max(
        max(
            float(m["arm_a3_nvml_telemetry"]["prefill_bf16_baseline"]["max_mem_used_gib"]),
            float(m["arm_a3_nvml_telemetry"]["prefill_bf16_full_free_gauge_folded"]["max_mem_used_gib"]),
        )
        for m in models_out.values()
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "hardware": hw_info,
        "compute_accounting": {
            "provider": "modal",
            "profile": "ahraz-arifuddin",
            "provider_accounting_scope": "declared_script_metadata_plus_wall_clock_arithmetic",
            "nebius_spent_usd": 0.0,
            "nebius_instances": 0,
            "hourly_rate_usd": B200_HOURLY_USD,
            "hard_cap_usd": HARD_BUDGET_CAP_USD,
            "total_wall_s": _nz(total_wall_s, 2),
            "estimated_modal_spend_usd": _nz(est_spend, 4),
            "peak_vram_gib": _nz(peak_vram_gib, 3),
            "allocated_peak_vram_gib": _nz(peak_vram_gib, 3),
            "nvml_peak_used_gib": _nz(nvml_peak_used_gib, 3),
            "teardown_vram_mib": _nz(teardown_vram_mib, 3),
            "post_process_teardown_vram_mib": _nz(teardown_vram_mib, 3),
        },
        "prompts": {
            "cal_count": len(CAL_TOPICS),
            "eval_count": len(EVAL_TOPICS),
            "cal_sha256": _sha256_obj(CAL_TOPICS),
            "eval_sha256": _sha256_obj(EVAL_TOPICS),
        },
        "energy_disclaimer": ENERGY_VARIANCE_DISCLAIMER,
        "published_prior_anchors": PUBLISHED_PRIOR_ANCHORS,
        "models": models_out,
    }


# =============================================================================
# Section 7: Deterministic Local CPU Self-Test (0 Local GPU)
# =============================================================================


def run_cpu_selftest() -> dict[str, Any]:
    import torch

    t0 = time.monotonic()
    ops = build_u64_u128_np()
    u64_f64 = torch.from_numpy(ops["u64"]).to(torch.float64)
    u128_f64 = torch.from_numpy(ops["u128"]).to(torch.float64)
    u64_f32 = torch.from_numpy(ops["u64"]).to(torch.float32)
    gen = torch.Generator().manual_seed(20261203)

    # 1. Dense FP64 check
    x_d = torch.randn((1, 6, 128), generator=gen, dtype=torch.float64)
    c_dense = verify_fp64_dense_block(
        torch.ones(128, dtype=torch.float64),
        0.05 * torch.randn((256, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn((128, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn((128, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn((128, 256), generator=gen, dtype=torch.float64),
        torch.ones(128, dtype=torch.float64),
        0.05 * torch.randn((192, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn((192, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn((128, 192), generator=gen, dtype=torch.float64),
        x_d, u128_f64, n_q=2, n_kv=1, d_h=128,
    )
    require(c_dense["invariance_pass"] and c_dense["obstructions_pass"], "CPU_DENSE_FAIL", json.dumps(c_dense))

    # 2. GptOss FP64 check (live attention sinks + router Pre-LN D* + clamped+1 SwiGLU obstruction)
    c_gpt = verify_fp64_gpt_oss_block(
        torch.ones(128, dtype=torch.float64),
        0.05 * torch.randn((256, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn(256, generator=gen, dtype=torch.float64),
        0.05 * torch.randn((128, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn(128, generator=gen, dtype=torch.float64),
        0.05 * torch.randn((128, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn(128, generator=gen, dtype=torch.float64),
        0.05 * torch.randn((128, 256), generator=gen, dtype=torch.float64),
        0.05 * torch.randn(128, generator=gen, dtype=torch.float64),
        torch.randn(4, generator=gen, dtype=torch.float64),
        torch.ones(128, dtype=torch.float64),
        0.05 * torch.randn((4, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn(4, generator=gen, dtype=torch.float64),
        0.05 * torch.randn((4, 128, 256), generator=gen, dtype=torch.float64),
        0.05 * torch.randn((4, 256), generator=gen, dtype=torch.float64),
        0.05 * torch.randn((4, 128, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn((4, 128), generator=gen, dtype=torch.float64),
        x_d, u64_f64, n_q=4, n_kv=2, d_h=64,
    )
    require(c_gpt["invariance_pass"] and c_gpt["obstructions_pass"], "CPU_GPTOSS_FAIL", json.dumps(c_gpt))

    # 3. Nemotron Mamba-2 (real causal conv1d+SSM) + ReLU^2 Quadratic Gauge + Pure Attention (no RoPE) FP64 check
    c_nem = verify_fp64_nemotron_mamba2_and_relu2_moe(
        torch.ones(128, dtype=torch.float64),
        0.05 * torch.randn((256, 128), generator=gen, dtype=torch.float64),
        torch.ones(128, dtype=torch.float64),
        0.05 * torch.randn((128, 128), generator=gen, dtype=torch.float64),
        torch.ones(128, dtype=torch.float64),
        0.05 * torch.randn((4, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn((192, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn((128, 192), generator=gen, dtype=torch.float64),
        x_d, u64_f64,
    )
    require(c_nem["invariance_pass"] and c_nem["obstructions_pass"], "CPU_NEMOTRON_FAIL", json.dumps(c_nem))
    c_nem_attn = verify_fp64_nemotron_attention_block(
        torch.ones(128, dtype=torch.float64),
        0.05 * torch.randn((256, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn((128, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn((128, 128), generator=gen, dtype=torch.float64),
        0.05 * torch.randn((128, 256), generator=gen, dtype=torch.float64),
        x_d, u128_f64, n_q=2, n_kv=1, d_h=128,
    )
    require(c_nem_attn["invariance_pass"] and c_nem_attn["obstructions_pass"], "CPU_NEM_ATTN_FAIL", json.dumps(c_nem_attn))

    # 4. Arm A1 spike projection + SIH-Col + R5 check
    scales = torch.exp(torch.linspace(-1.5, 1.5, 1024, dtype=torch.float32))
    scales[7] = 500.0
    xc = torch.randn((64, 1024), generator=gen, dtype=torch.float32) * scales[None, :]
    xe = torch.randn((64, 1024), generator=gen, dtype=torch.float32) * scales[None, :]
    ws = (0.04 * torch.randn((128, 1024), generator=gen, dtype=torch.float32)).to(torch.bfloat16)
    a1_syn = eval_single_projection_arm_a1(ws, xc, xe, u64_f32)
    nv = a1_syn["quant"]["nvfp4_g16"]
    require(nv["d_star_u64"]["raw_sqnr_db"] > nv["id"]["raw_sqnr_db"], "CPU_DSTAR_WIN", "D*+U64 failed")
    require(nv["d_star_sih_col_k1"]["net_sqnr_db"] > nv["d_star_u64"]["net_sqnr_db"], "CPU_SIH_WIN", "SIH-Col failed")
    require(nv["r5_wrong_inv"]["raw_sqnr_db"] < 10.0, "CPU_R5_FAIL", "wrong inv did not collapse")

    # 5. Mock NVML
    mon = SteadyNvmlMonitor(mock_power_w=520.0, poll_hz=50.0)
    mon.start()
    time.sleep(0.30)
    nvml_ok = mon.stop(total_tokens=512, steps=4)["telemetry_complete"]
    require(nvml_ok is True, "CPU_NVML_FAIL", "mock nvml incomplete")

    return {
        "status": "CPU_SELFTEST_PASS",
        "elapsed_s": _nz(time.monotonic() - t0, 3),
        "dense_fp64": c_dense,
        "gpt_oss_fp64": c_gpt,
        "nemotron_mamba2_relu2_fp64": c_nem,
        "nemotron_pure_attn_fp64": c_nem_attn,
        "mp_median_gamma_1": _nz(mp_median_exact(1.0), 6),
        "nvml_mock_complete": nvml_ok,
    }


# Modal wiring (lazy-imported so local python3 -I -B runs without modal installed)
try:
    import modal  # type: ignore[import-not-found]

    app = modal.App("b200-frontier-2026-3arch")
    b200_image = (
        modal.Image.debian_slim(python_version="3.12")
        .pip_install(
            "torch>=2.7.0",
            "transformers>=4.46.0",
            "accelerate>=1.0.0",
            "safetensors>=0.4.5",
            "huggingface_hub>=0.26.0",
            "hf_transfer>=0.1.8",
            "nvidia-ml-py>=12.560.30",
            "numpy>=2.0.0",
            "scipy>=1.14.0",
            extra_index_url="https://download.pytorch.org/whl/cu128",
        )
        .pip_install("sentencepiece", "protobuf", "tiktoken")
        .env({"HF_XET_HIGH_PERFORMANCE": "1"})
    )

    @app.function(gpu="B200", image=b200_image, timeout=MODAL_TIMEOUT_S, memory=262144)
    def run_frontier_2026_b200_remote() -> str:
        res = _run_remote_all3_b200_impl()
        return json.dumps(res, sort_keys=True, allow_nan=False)

    @app.local_entrypoint()
    def modal_main(out_json: str = "raw_b200_frontier_2026.json") -> None:
        raw_str = run_frontier_2026_b200_remote.remote()
        data = json.loads(raw_str)
        out_path = Path(out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
        acct = data["compute_accounting"]
        print(
            f"[OK] Saved {out_path} (sha256:{sha[:16]}...) | GPU={data['hardware']['gpu_name']} "
            f"| wall={acct['total_wall_s']}s | est_spend=${acct['estimated_modal_spend_usd']:.4f}"
        )
except ImportError:
    app = None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="2026 3-Architecture Frontier B200 Study Runner")
    parser.add_argument("--cpu-selftest", action="store_true", help="Run deterministic CPU-only self-test (0 local GPU)")
    args = parser.parse_args(argv)
    if args.cpu_selftest:
        res = run_cpu_selftest()
        print(json.dumps(res, indent=2, sort_keys=True, allow_nan=False))
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
