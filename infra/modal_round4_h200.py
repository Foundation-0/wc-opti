#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Modal Round-04 1x H200 runner: U_64 = (1/2)H_4 (x) Had.16.3, BW_16^int, W_white, & mxfp8 backlog.

Mounts persistent Modal volumes:
  - `wc-spec-scale-cache` READ-ONLY at `/cache` (Qwen3-14B, Gemma-4-26B-A4B-it, Gemma-4-31B-it; $0 download)
  - `wc-opti-cache` at `/vol` (Inkling-2-Mini, pinned HALO v1.3.0, Triton cache, raw run logs)

Hard safety envelope:
  - GPU wall cap <= 1500s (25 min), hard Modal spend cap <= $2.50 USD
  - Zero local GPU launches for `--cpu-selftest` (CUDA_VISIBLE_DEVICES="")
  - Fail-closed `20 Hz` NVML steady-window telemetry (`sample_count >= 35`, `poll_fail == 0`, `thr_fail == 0`)

Usage (local CPU preflight, 0 GPU):
    CUDA_VISIBLE_DEVICES="" $HOME/.venvs/aletheia-gpu/bin/python3 -I -B infra/modal_round4_h200.py --cpu-selftest

Usage (single clean live 1x H200 run on Modal):
    modal run infra/modal_round4_h200.py
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import re
import statistics
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable

for _p in (
    str(Path(__file__).resolve().parent),
    str(Path(__file__).resolve().parents[1] / "src"),
    "/opt",
    "/opt/infra",
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

H200_HOURLY_USD = 4.54
R4_H200_TIMEOUT_S = 1500  # 25 min hard Modal container cap
R4_SPEND_CAP_USD = 2.50
HALO_PINNED_COMMIT = "2e91de0e3aab1387d608845ecc3ec119c7924775"
HOPPER_IMAGE_URI = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
PREREG_SHA256 = "22a2b6277b53763ffd06b03de176ed980fe64005bc0f940cea8c520f932ea26a"

ENERGY_VARIANCE_DISCLAIMER = (
    "Energy readings are not guaranteed to be consistent due to uncontrollable variables "
    "(thermal state, ambient temperature, fan curve, and dynamic power limits)."
)

# Exact canonical Sloane Class-III Had.16.3 row negative-entry bitmasks (matches p387 Lean proofs).
HAD163_ROW_NEG_MASKS: tuple[int, ...] = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)

# Exact 32 RM(1,4) codewords (matches p387_bw16_had16 Lean proofs & GeoRefine masks).
RM14_MASKS: tuple[int, ...] = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x55AA, 0x33CC, 0x9966, 0x0FF0, 0xA55A, 0xC33C, 0x6996,
    0xFFFF, 0x5555, 0x3333, 0x9999, 0x0F0F, 0xA5A5, 0xC3C3, 0x6969,
    0x00FF, 0xAA55, 0xCC33, 0x6699, 0xF00F, 0x5AA5, 0x3CC3, 0x9669,
)

# Locked preregistered models, stratified layers, and projections.
MODEL_SPECS: dict[str, dict[str, Any]] = {
    "qwen3_14b": {
        "hf_id": "Qwen/Qwen3-14B",
        "cache_slug": "models--Qwen--Qwen3-14B",
        "layers": [2, 20, 37],
        "has_bos": False,
        "bos_token_id": None,
        "arm_b": True,
        "arm_c": True,
    },
    "gemma4_26b_a4b": {
        "hf_id": "google/gemma-4-26B-A4B-it",
        "cache_slug": "models--google--gemma-4-26B-A4B-it",
        "layers": [2, 14, 27],
        "has_bos": True,
        "bos_token_id": 2,
        "arm_b": False,
        "arm_c": False,
    },
    "gemma4_31b": {
        "hf_id": "google/gemma-4-31B-it",
        "cache_slug": "models--google--gemma-4-31B-it",
        "layers": [2, 30, 57],
        "has_bos": True,
        "bos_token_id": 2,
        "arm_b": True,
        "arm_c": True,
    },
}

ARM_A_PROJECTIONS: tuple[str, ...] = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj",
)
ARM_BC_PROJECTIONS: tuple[str, ...] = ("q_proj", "o_proj", "gate_proj", "down_proj")
ARM_A_QUANTIZERS: tuple[str, ...] = ("nvfp4_g16", "nvfp4_g64", "int4_g64")
ARM_A_OPERATORS: tuple[str, ...] = (
    "identity",
    "block_h4",
    "block_h16",
    "block_h64",
    "had163",
    "u64",
    "gsr64",
    "u64_shuffled_null",
    "u64_wrong_inv_r5",
)
ARM_C_METHODS: tuple[str, ...] = (
    "identity",
    "block_h16",
    "u64",
    "w_white_diag",
    "w_white_diag_u64",
    "w_white_diag_half_u64",
    "w_white_zca64",
    "w_white_zca64_u64",
    "w_white_zca64_opt",
    "w_white_zca64_opt_u64",
    "w_white_diag_shuffled_null",
    "w_white_zca64_opt_u64_wrong_inv_r5",
)
ARM_C_QUANTIZERS: tuple[str, ...] = ("nvfp4_g16", "nvfp4_g64")

KERNEL_BENCH_SHAPES: tuple[tuple[int, int], ...] = (
    (5120, 5120),
    (17408, 5120),
    (5376, 21504),
)

# 16 Calibration Prompts + 8 Strictly Disjoint Held-Out Test Prompts (each >= 160 words so >= 128 tokens).
_CAL_TOPICS: tuple[tuple[str, str], ...] = (
    (
        "numerical_linear_algebra",
        "Householder reflections and Givens rotations preserve Euclidean norms because orthogonal matrices map the unit sphere onto itself without stretching or shearing principal axes. "
        "When computing singular value decompositions of ill-conditioned rectangular matrices, bidiagonal reduction followed by implicit QR shifts avoids squaring condition numbers that would otherwise destroy small singular values during normal-equation formation. "
        "In block-structured floating-point pipelines, power-of-two scaling constants prevent mantissa rounding drift across repeated forward and inverse transforms, ensuring exact round-trip orthogonality even in reduced-precision formats like brain float sixteen. "
        "Furthermore, preconditioning a linear system with its regularized inverse covariance square root transforms anisotropic ellipsoidal level sets into nearly spherical geometry where iterative conjugate gradient methods converge in far fewer steps. "
        "Analysts studying high-dimensional weight tensors observe that structured Kronecker factorizations reduce arithmetic complexity while simultaneously breaking periodic alignment resonances with low-order coordinate axes and structured outlier channels.",
    ),
    (
        "systems_memory_hierarchy",
        "Modern GPU accelerators achieve peak matrix throughput only when data movement across high-bandwidth memory, level-two caches, shared static memory, and register files remains carefully balanced. "
        "Fusing elementwise transformations directly into matrix-multiplication epilogues or loading tiles once into registers eliminates redundant round-trips to global memory that otherwise starve tensor cores of operands. "
        "Memory coalescing requires adjacent threads within a warp to access contiguous addresses aligned to cache-line boundaries so the memory controller issues minimal sector transactions per instruction. "
        "In low-precision quantized inference, micro-block scaling factors stored alongside packed four-bit nibbles dramatically reduce footprint, allowing larger models and longer sequence contexts to remain resident without host offloading. "
        "Latency hiding depends on maintaining sufficient active warps per streaming multiprocessor while keeping per-thread register counts low enough to avoid local-memory spills that degrade sustained bandwidth.",
    ),
    (
        "error_correcting_codes",
        "Reed-Muller binary linear codes construct nested hierarchies of codewords by evaluating low-degree multivariate Boolean polynomials over every point of a finite binary vector space. "
        "The first-order code in sixteen coordinates contains thirty-two codewords with minimum Hamming distance eight, corresponding precisely to affine Boolean functions and their bitwise complements. "
        "Liftings such as Construction A embed binary codes into Euclidean space by taking integer vectors whose modulo-two reductions belong to the chosen code, yielding dense periodic sphere packings. "
        "Restricting the even integer component further to the checkerboard lattice doubles the minimum squared Euclidean norm while preserving key discrete symmetries, producing the famous sixteen-dimensional Barnes-Wall lattice. "
        "Optimal vector quantization exploits these high kissing numbers and low normalized second moments so that each bit of codebook rate achieves measurably lower mean-squared distortion than independent scalar rounding.",
    ),
    (
        "compiler_optimization",
        "Static single assignment form simplifies dataflow analysis inside optimizing compilers by ensuring that every virtual register is defined at exactly one program point before any use. "
        "Loop-invariant code motion hoists pure computations out of inner loop nests whenever dominance relations prove execution safety, whereas common subexpression elimination reuses previously evaluated values across basic blocks. "
        "Polyhedral scheduling models affine loop iterations as integer points inside convex polytopes, enabling automatic loop tiling, skewing, and vectorization that maximize spatial and temporal cache locality. "
        "Register allocators formulate liveness conflicts as interference graphs and apply graph coloring with coalescing heuristics so copy instructions vanish whenever source and destination ranges never overlap. "
        "Verification passes running after lowering confirm that algebraic reassociations preserve floating-point rounding contracts, exception semantics, and memory ordering guarantees required by concurrent hardware.",
    ),
    (
        "molecular_biology",
        "Ribosomes translate messenger RNA transcripts into folded polypeptide chains by decoding sequential trinucleotide codons with aminoacyl transfer RNAs inside the peptidyl transferase center. "
        "Chaperone complexes assist nascent proteins in navigating rugged folding landscapes, preventing hydrophobic core residues from aggregating into non-functional amyloid fibrils under thermal stress. "
        "Post-translational modifications including phosphorylation, ubiquitination, and acetylation dynamically remodel protein surfaces, altering binding affinities and triggering rapid signal transduction cascades across the cytoplasm. "
        "Chromatin remodeling enzymes slide nucleosomes along genomic DNA in an ATP-dependent manner, exposing promoter motifs to transcription factors and RNA polymerase assemblies during tissue differentiation. "
        "Quantitative proteomics combines tandem mass spectrometry with isotopic labeling to track synthesis and degradation rates of thousands of distinct cellular enzymes across changing metabolic environments.",
    ),
    (
        "macroeconomics_policy",
        "Central banks manage inflation expectations and employment stability by adjusting short-term policy interest rates alongside open-market operations that influence aggregate liquidity across banking reserves. "
        "When supply shocks raise energy and transport costs simultaneously with slowing output, policymakers confront an asymmetric trade-off between anchoring long-run price stability and cushioning near-term labor displacement. "
        "Yield curve slopes aggregate market forecasts of future overnight rates together with term premia demanded by investors holding long-duration sovereign debt through periods of fiscal uncertainty. "
        "Cross-border capital flows respond rapidly to real interest differentials, transmitting monetary tightening through exchange-rate appreciation, trade-balance adjustments, and external debt servicing burdens in emerging economies. "
        "Empirical structural vector autoregressions attempt to isolate exogenous policy surprises from endogenous economic forecasts by imposing sign restrictions or high-frequency announcement windows.",
    ),
    (
        "oceanography_climate",
        "Thermohaline circulation transports vast quantities of thermal energy from tropical latitudes toward subpolar basins as warm surface currents cool, lose freshwater through evaporation, and sink into abyssal layers. "
        "Mesoscale ocean eddies spanning tens to hundreds of kilometers stir heat, salinity, and dissolved carbon horizontally across sharp density fronts, transferring kinetic energy back into large-scale jet streams. "
        "Phytoplankton blooms near coastal upwelling zones draw inorganic carbon and macronutrients from sunlit surface waters, fueling marine food webs and exporting organic particulate matter to deep sediments. "
        "Autonomous profiling floats drifting throughout global ocean basins continuously measure temperature and salinity profiles down to two kilometers, narrowing uncertainties in planetary heat uptake estimates. "
        "Coupled atmosphere-ocean climate simulations parameterize unresolved vertical mixing and sea-ice albedo feedbacks to project multi-decadal regional sea-level and precipitation shifts.",
    ),
    (
        "graph_algorithms",
        "Minimum spanning trees connect every vertex of an undirected weighted graph with minimal total edge cost, and both Kruskal and Prim algorithms exploit the cut property to grow optimal forests greedily. "
        "Shortest-path queries in sparse road networks accelerate dramatically through contraction hierarchies, which precompute shortcut edges across ordered node levels to support bidirectional search in microseconds. "
        "Maximum flow formulations model capacitated transport networks where the max-flow min-cut theorem equates peak throughput to the narrowest bottleneck separating source and terminal partitions. "
        "Spectral graph partitioning examines the second smallest eigenvalue and Fiedler eigenvector of the normalized graph Laplacian to uncover sparse community cuts with balanced cluster volumes. "
        "Dynamic graph data structures maintain connectivity invariants under rapid edge insertions and deletions by organizing spanning forests into Euler tour trees with logarithmic amortized update cost.",
    ),
    (
        "materials_physics",
        "Crystalline solids exhibit distinct electronic band structures determined by the periodic electrostatic potential of their atomic lattice and the symmetry operations of their Bravais space group. "
        "Semiconductor doping introduces trace donor or acceptor impurities whose shallow energy states shift the Fermi level, enabling precise control over carrier concentrations and junction rectification behavior. "
        "Dislocation glide along close-packed crystal planes governs plastic deformation in ductile metals, while grain boundaries and nanoscale precipitates impede dislocation motion to raise yield strength. "
        "Superconducting alloys transition below their critical temperature into a zero-resistance macroscopic quantum state characterized by Cooper pair condensation and expulsion of weak magnetic fields. "
        "High-resolution transmission electron microscopy paired with density functional theory calculations links atomic stacking faults directly to macroscopic thermal conductivity and fracture toughness.",
    ),
    (
        "urban_civil_engineering",
        "Suspension bridges carry long deck spans by transferring vertical dead and traffic loads through vertical hangers into parabolic main cables anchored inside massive gravity abutments. "
        "Aerodynamic deck fairings and tuned mass dampers suppress vortex-induced oscillations and torsional flutter during severe coastal wind storms, preventing fatigue cracks at welded steel joints. "
        "Geotechnical engineers characterize subsurface clay and bedrock strata using cone penetration soundings before designing deep pile foundations that limit differential settlement under tall towers. "
        "Modern stormwater networks integrate permeable pavements, bioswales, and underground retention vaults to attenuate peak runoff hydrographs and reduce combined-sewer overflows during extreme rainfall events. "
        "Seismic base isolation decouples superstructure columns from horizontal ground acceleration using laminated elastomeric bearings that lengthen fundamental vibration periods away from destructive earthquake frequencies.",
    ),
    (
        "agricultural_ecology",
        "Crop rotation schedules alternating nitrogen-fixing legumes with deep-rooted cereal grasses replenish soil organic matter while interrupting life cycles of specialized root nematodes and fungal blights. "
        "Mycorrhizal fungi form symbiotic hyphal networks around plant roots, extending effective absorption surface area for immobile phosphorus ions in exchange for photosynthetic carbohydrates. "
        "Precision drip irrigation guided by soil-moisture capacitance probes delivers water directly to active root zones, cutting evaporative losses and minimizing nitrate leaching into underlying aquifers. "
        "Integrated pest management combines pheromone monitoring traps, beneficial predatory insects, and targeted threshold interventions to stabilize yields without accelerating pesticide resistance. "
        "Agroforestry windbreaks reduce topsoil erosion across open plains while moderating microclimate humidity and providing habitat corridors for native wild pollinators throughout flowering seasons.",
    ),
    (
        "operating_systems",
        "Virtual memory subsystems translate process-private virtual addresses into physical page frames using multi-level page tables accelerated by associative translation lookaside buffers inside each processor core. "
        "Preemptive schedulers balance interactive responsiveness against batch throughput by maintaining per-core run queues, tracking virtual runtime weights, and migrating runnable threads across sockets only when imbalance exceeds cache-affinity penalties. "
        "Journaling filesystems write metadata transactions sequentially to an append-only log before updating in-place block bitmaps and inode tables, guaranteeing structural consistency after sudden power loss. "
        "Zero-copy network stacks map packet ring buffers directly into user-space descriptors or splice kernel page-cache extents straight into socket queues, eliminating redundant CPU memory copies at multi-gigabit line rates. "
        "Hardware performance counters expose branch mispredictions, last-level cache misses, and page-walk stalls so systems engineers can diagnose tail latency spikes under heavy multi-tenant contention.",
    ),
    (
        "signal_processing",
        "Discrete Fourier transforms decompose finite sampled waveforms into orthogonal complex sinusoids, and radix-two Cooley-Tukey factorizations compute the spectrum in log-linear arithmetic operations. "
        "Window functions such as Hann and Blackman-Harris taper time-domain frame edges smoothly toward zero, trading slight main-lobe broadening for strong sidelobe suppression against spectral leakage. "
        "Finite impulse response filters guarantee bounded-input bounded-output stability and exact linear phase response whenever their tap coefficients display symmetric reflection around the central sample. "
        "Adaptive least-mean-squares echo cancellers iteratively update filter weights along instantaneous stochastic gradients to track time-varying acoustic room reflections during full-duplex voice calls. "
        "Compressive sensing theory demonstrates that sparse signals can be recovered accurately from far fewer incoherent linear projections than classical Nyquist sampling limits require.",
    ),
    (
        "statistical_inference",
        "Maximum likelihood estimation selects parameter vectors that maximize the joint probability density of observed independent samples, achieving asymptotic efficiency under regular smoothness conditions. "
        "Cross-validation partitions datasets into strictly disjoint training and evaluation folds so hyperparameter selection cannot memorize idiosyncratic noise patterns present in held-out observations. "
        "Bootstrap resampling estimates sampling distributions and confidence intervals for complicated nonlinear statistics without relying on fragile Gaussian approximations when sample sizes remain moderate. "
        "Shrinkage estimators such as James-Stein and ridge regularization accept a controlled amount of estimation bias in exchange for substantial variance reduction when feature dimensions rival observation counts. "
        "Multiple hypothesis testing across thousands of simultaneous comparisons requires controlling the false discovery rate or family-wise error rate so random fluctuations are not mistaken for reproducible effects.",
    ),
    (
        "aviation_aerodynamics",
        "Subsonic airfoils generate lift by creating asymmetric pressure distributions where accelerated airflow over the curved upper surface drops static pressure relative to the lower stagnation region. "
        "Induced drag arises from wingtip vortices rolling up behind finite-span wings, motivating high-aspect-ratio planforms and blended winglets that reduce downward wash and improve cruise fuel efficiency. "
        "As flight speeds approach the transonic regime, local supersonic pockets terminate in normal shock waves that thicken boundary layers and trigger sharp wave-drag rises unless wings are swept backward. "
        "High-bypass turbofan engines extract energy from a compact high-pressure core to accelerate a wide column of cooler bypass air, achieving superior propulsive efficiency and lower acoustic footprints. "
        "Fly-by-wire flight control laws continuously blend pilot stick commands with inertial rate sensors to maintain envelope protection against stall, overspeed, and excessive structural load factors.",
    ),
    (
        "geology_tectonics",
        "Oceanic lithosphere forms continuously along mid-ocean spreading ridges as upwelling mantle peridotite undergoes decompression melting and solidifies into layered basaltic crust and underlying gabbro. "
        "Over tens of millions of years, conductive cooling increases plate density until aging oceanic slabs subduct beneath buoyant continental margins, driving deep-focus earthquakes and volcanic island arcs. "
        "Radiometric uranium-lead dating of resilient zircon crystals recovered from ancient metamorphic terranes provides precise absolute chronologies spanning more than four billion years of crustal evolution. "
        "Sedimentary basins record cyclic transgressions and regressions of ancient shallow seas through stacked limestone, shale, and sandstone strata whose fossil assemblages correlate continents across ocean basins. "
        "Seismic tomography inverts global travel-time anomalies from thousands of broadband stations to image sinking cold slabs and buoyant thermal plumes deep inside the lower mantle.",
    ),
)

_TEST_TOPICS: tuple[tuple[str, str], ...] = (
    (
        "observational_astronomy",
        "Adaptive optics systems mounted on large ground-based reflectors measure atmospheric wavefront distortions using laser guide stars and deform thin secondary mirrors hundreds of times per second to restore diffraction-limited resolution. "
        "Transit photometry detects exoplanets by tracking minuscule periodic dips in stellar brightness, while radial velocity spectrographs measure tiny Doppler wobbles that constrain planetary masses and orbital eccentricities. "
        "Radio interferometry arrays combine phase-coherent signals collected across continental baselines to synthesize virtual apertures capable of resolving glowing plasma rings surrounding supermassive black hole shadows. "
        "Infrared space telescopes operating far from terrestrial thermal emission peer straight through opaque interstellar dust clouds to observe protostellar disks and redshifted galaxies assembled shortly after reionization. "
        "Careful calibration of dark currents, flat-field detector gradients, and barycentric clock corrections prevents subtle instrumental drifts from masquerading as astrophysical periodicities.",
    ),
    (
        "applied_cryptography",
        "Public-key encryption protocols rely on trapdoor mathematical problems whose forward evaluation executes in milliseconds while inverting without secret trapdoor material remains computationally infeasible. "
        "Lattice-based post-quantum schemes derive security from the worst-case hardness of finding short vectors or solving noisy linear systems over structured polynomial rings, resisting Shor quantum factoring attacks. "
        "Authenticated encryption modes bind ciphertext confidentiality together with cryptographic message authentication tags so any single bit modification during network transit is rejected before plaintext processing. "
        "Constant-time software implementations avoid secret-dependent memory table lookups and conditional branches, eliminating cache-timing side channels that could otherwise leak private signing exponents across shared cores. "
        "Zero-knowledge proof systems allow a prover to convince a skeptical verifier that a complex arithmetic circuit executed validly without revealing private witness inputs.",
    ),
    (
        "distributed_databases",
        "Consensus protocols such as Raft and Paxos replicate deterministic state-machine logs across fault-prone server clusters so surviving majorities agree on identical command sequences despite network partitions. "
        "Multi-version concurrency control stores timestamped row snapshots so long analytical scans read consistent historical states without blocking concurrent short transactional writes. "
        "Log-structured merge trees buffer incoming mutations inside sorted memory tables before flushing immutable sorted string runs to flash storage, trading background compaction work for high sequential write throughput. "
        "Distributed transactions spanning multiple shard ranges coordinate atomic commits using two-phase commit protocols paired with write-ahead coordinator logs to recover cleanly from mid-protocol crashes. "
        "Consistent hashing rings assign key partitions evenly across heterogeneous storage nodes while minimizing key migration overhead whenever individual servers join or depart the cluster.",
    ),
    (
        "classical_thermodynamics",
        "The second law of thermodynamics establishes that isolated macroscopic systems evolve toward states of maximum entropy, setting strict upper limits on the work extractable from heat engines operating between thermal reservoirs. "
        "Carnot cycles composed of reversible isothermal and adiabatic legs achieve the theoretical ceiling on thermal efficiency, whereas real turbines suffer irreversible losses from friction, finite temperature drops, and turbulent mixing. "
        "Phase diagrams map equilibrium coexistence curves separating solid, liquid, and vapor states, terminating at critical points where density distinctions and latent heat vanish continuously. "
        "Gibbs free energy combines enthalpy and entropy contributions to predict spontaneous chemical reaction directions under constant temperature and pressure conditions common in laboratory reactors. "
        "Statistical mechanics derives these macroscopic laws from microscopic phase-space ensembles, linking heat capacity directly to equilibrium energy fluctuations across constituent degrees of freedom.",
    ),
    (
        "acoustic_music_theory",
        "Plucked strings and open cylindrical wind columns vibrate simultaneously at fundamental frequencies and integer-multiple harmonic overtones whose relative amplitudes define instrumental timbre. "
        "Just intonation tunes intervals to exact small-integer frequency ratios such as three-to-two fifths and five-to-four major thirds, whereas twelve-tone equal temperament distributes the Pythagorean comma uniformly so composers can modulate freely across every key. "
        "Counterpoint treatises codify voice-leading principles that preserve melodic independence among simultaneous lines while resolving dissonant suspensions smoothly into consonant triadic harmonies. "
        "Concert hall acousticians balance early lateral reflections that create perceived spatial warmth against late reverberation decay times long enough for orchestral blend without blurring rapid articulated passages. "
        "Digital physical-modeling synthesizers solve waveguide difference equations in real time to reproduce bow-stick-slip excitations and nonlinear brass bell radiation characteristics.",
    ),
    (
        "historical_linguistics",
        "Comparative reconstruction identifies regular sound correspondences across cognate vocabularies to infer phonological systems and grammatical inflections of unattested ancestral proto-languages. "
        "Chain shifts occur when articulatory drift in one vowel or stop consonant encroaches on neighboring perceptual margins, prompting systematic compensatory movements across an entire phoneme inventory. "
        "Language contact along trade corridors produces lexical borrowing, syntactic calquing, and areal convergence zones where genealogically unrelated tongues develop shared evidential markers or tone contours. "
        "Grammaticalization gradually bleaches concrete nouns and motion verbs into abstract tense auxiliaries, case postpositions, and bound agreement affixes over centuries of everyday conversational repetition. "
        "Computational phylogenetics adapts Bayesian evolutionary models to dated lexical Swadesh lists to estimate divergence timelines and migration pathways across prehistoric populations.",
    ),
    (
        "autonomous_robotics",
        "Simultaneous localization and mapping fuses inertial measurement units with lidar point clouds and stereo camera features inside factor graphs to estimate six-degree-of-freedom robot trajectories and consistent spatial maps. "
        "Model predictive control optimizes finite-horizon torque sequences subject to kinematic joint limits, friction cones, and dynamic obstacle avoidance constraints, re-solving at every control tick to reject unexpected disturbances. "
        "Compliant force-controlled manipulators regulate end-effector impedance rather than rigid position targets, allowing smooth insertion of tight mechanical fasteners without jamming or damaging delicate workpieces. "
        "Kinodynamic motion planners sample feasible state-space trees that respect non-holonomic steering curvature and acceleration bounds across cluttered warehouse environments. "
        "Hardware-in-the-loop testbeds inject sensor dropouts, clock skew, and actuator latency into closed-loop simulations before deploying locomotion policies onto physical legged platforms.",
    ),
    (
        "constitutional_jurisprudence",
        "Separation-of-powers doctrines divide legislative, executive, and judicial authority across distinct institutional branches equipped with mutual checks that restrain unilateral overreach. "
        "Appellate courts articulate binding legal standards through reasoned written opinions whose holdings guide lower tribunals under principles of stare decisis while allowing narrow factual distinctions in novel disputes. "
        "Procedural due process guarantees require fair notice, an impartial adjudicator, and a meaningful opportunity to present evidence before administrative agencies revoke protected property or liberty interests. "
        "Statutory interpretation balances textual precision against structural harmony across related provisions, avoiding readings that render entire clauses superfluous or produce absurd enforcement contradictions. "
        "Comparative constitutional scholars examine how federal systems allocate regulatory competence between national parliaments and subnational states across taxation, commerce, and environmental stewardship.",
    ),
)


_TOPIC_EXTENSIONS: dict[str, str] = {
    "numerical_linear_algebra": "Empirical experiments confirm that careful orthogonal pivoting preserves trailing singular vectors across deeply stacked transformations, preventing subtle rank loss when matrices undergo repeated low-precision compression and subsequent linear reconstruction.",
    "systems_memory_hierarchy": "Profiling hardware counters across streaming multiprocessors exposes hidden bank conflicts in shared memory tiles, guiding stride padding adjustments that immediately lift effective sustained memory bandwidth closer to hardware limits.",
    "error_correcting_codes": "Algebraic decoding tables map received syndrome vectors directly to minimal-weight error patterns, allowing fast parallel hardware circuits to recover exact transmitted codewords within strict nanosecond latency budgets.",
    "compiler_optimization": "Profile-guided feedback loops merge runtime branch frequencies with static intermediate representations, enabling aggressive function inlining along hot paths while outlining cold error handlers to preserve instruction-cache capacity.",
    "molecular_biology": "Single-cell sequencing workflows now capture simultaneous chromatin accessibility and transcript abundance within thousands of individual nuclei, revealing rare transitional progenitor states that bulk tissue homogenates completely obscure.",
    "macroeconomics_policy": "Transparent forward guidance anchors private-sector wage and pricing contracts across multi-year horizons, dampening sudden bond-market volatility whenever incoming quarterly inflation releases diverge modestly from consensus expectations.",
    "oceanography_climate": "Satellite altimetry missions track millimeter-scale variations in global sea-surface height across entire ocean gyres, enabling researchers to quantify geostrophic volume transport and monitor seasonal freshwater redistribution accurately.",
    "graph_algorithms": "Parallel breadth-first traversal kernels switch dynamically between top-down frontier expansion and bottom-up parent probing so scale-free networks with skewed hub degrees avoid redundant edge scans at peak depth.",
    "materials_physics": "Additive laser powder-bed fusion creates rapid solidification gradients that refine cellular grain morphologies, although residual thermal stresses require carefully scheduled post-build annealing cycles to prevent micro-cracking.",
    "urban_civil_engineering": "Automated structural health monitoring arrays combine fiber-optic strain gauges with triaxial accelerometers to detect subtle modal frequency shifts long before visual inspections reveal concrete spalling or tendon corrosion.",
    "agricultural_ecology": "Remote multispectral drone imagery maps spatial chlorophyll variability across heterogeneous field blocks, allowing variable-rate fertilizer spreaders to reduce surplus nutrient application along riparian buffer zones without sacrificing harvest quality.",
    "operating_systems": "Capability-based sandboxes restrict untrusted user-space services to explicitly delegated file descriptors and bounded memory quotas, containing potential software vulnerabilities without imposing heavy system-call interposition penalties on normal workloads.",
    "signal_processing": "Polyphase filter banks combine decimation and spectral channelization into unified computational structures, reducing multiply-accumulate counts proportionally to the subband count while preserving near-perfect reconstruction across adjacent frequency bins in wideband digital software-defined radio receivers.",
    "statistical_inference": "Hierarchical Bayesian models share statistical strength across sparsely sampled subgroups through partial pooling, producing calibrated posterior predictive intervals that avoid both extreme over-fitting and rigid global averaging.",
    "aviation_aerodynamics": "Wind-tunnel particle image velocimetry captures instantaneous wake vorticity behind deployed high-lift flaps, validating computational fluid dynamics turbulence closures across steep angles of attack near low-speed approach speeds.",
    "geology_tectonics": "Borehole tiltmeters and continuous global navigation satellite stations detect slow aseismic slip transients unfolding quietly over weeks along deep subduction interfaces, illuminating how elastic strain accumulates between megathrust ruptures.",
    "observational_astronomy": "Wide-field robotic survey cameras scan thousands of square degrees nightly to alert spectroscopic follow-up facilities within minutes of supernova explosions, kilonova afterglows, and rapidly moving near-earth asteroids.",
    "applied_cryptography": "Threshold signature schemes distribute secret key shares across independent hardware security modules so quorum subsets jointly authorize transactions without ever reconstructing the complete private exponent inside any single machine.",
    "distributed_databases": "Deterministic simulation testing injects deterministic packet reordering, disk fsync delays, and clock jumps into virtualized cluster topologies, uncovering rare split-brain edge cases long before production deployment.",
    "classical_thermodynamics": "Supercritical working fluids operating above critical pressure eliminate abrupt boiling transitions inside compact heat exchangers, raising cycle thermal efficiency while mitigating localized film-boiling burnout across high-flux solar receivers.",
    "acoustic_music_theory": "Psychoacoustic masking experiments demonstrate how loud low-frequency spectral components elevate perceptual detection thresholds for quieter upper partials, informing transparent perceptual audio codecs that discard inaudible quantization noise.",
    "historical_linguistics": "Epigraphic corpora digitized with multispectral reflectance imaging recover faint ink traces on damaged parchment palimpsests, refining orthographic timelines and dialect boundary maps across ancient Mediterranean administrative archives and regional trade settlements.",
    "autonomous_robotics": "Tactile optical skin sensors embedded inside soft robotic fingertips measure three-axis shear distributions during delicate object manipulation, enabling closed-loop slip prevention before fragile payloads begin rotating unexpectedly.",
    "constitutional_jurisprudence": "Independent audit commissions review executive emergency decrees against statutory sunset clauses and proportionality benchmarks, safeguarding democratic accountability while preserving rapid institutional response capacity during genuine public crises.",
}


def _full_prompt_text(topic: str, base_text: str) -> str:
    return base_text + " " + _TOPIC_EXTENSIONS[topic]


def require(cond: bool, code: str, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"[{code}] {msg}")


def _nz(val: float, ndigits: int = 6) -> float:
    f = float(val)
    require(math.isfinite(f), "NON_FINITE_VALUE", f"Non-finite value: {val!r}")
    r = round(f, ndigits)
    return 0.0 if r == 0.0 else r


def _geomean(vals: list[float]) -> float:
    require(len(vals) > 0, "EMPTY_GEOMEAN", "Empty sequence for geomean")
    for v in vals:
        require(math.isfinite(v) and v > 0.0, "BAD_GEOMEAN_VAL", f"Invalid geomean value: {v}")
    return math.exp(sum(math.log(v) for v in vals) / float(len(vals)))


# =============================================================================
# Section 1: Exact Operators & Mathematical Primitives (CPU/GPU Shared)
# =============================================================================


def build_walsh_matrix_np(n: int) -> Any:
    import numpy as np
    mat = np.empty((n, n), dtype=np.float64)
    scale = 1.0 / math.sqrt(float(n))
    for r in range(n):
        for c in range(n):
            mat[r, c] = -scale if ((r & c).bit_count() & 1) else scale
    return mat


def build_had163_matrix_np() -> Any:
    import numpy as np
    mat = np.empty((16, 16), dtype=np.float64)
    for r, mask in enumerate(HAD163_ROW_NEG_MASKS):
        for c in range(16):
            mat[r, c] = -0.25 if ((mask >> c) & 1) else 0.25
    return mat


def build_haar_orth_np(n: int, seed: int = 20260401) -> Any:
    import numpy as np
    rng = np.random.default_rng(seed)
    g = rng.standard_normal((n, n))
    q, r = np.linalg.qr(g)
    d = np.sign(np.diag(r))
    d[d == 0.0] = 1.0
    return (q * d[None, :]).astype(np.float64)


def build_arm_a_operators_np() -> dict[str, tuple[Any, Any]]:
    """Return {op_name: (Q_fwd_64, Q_inv_64)} in FP64 where forward is X @ Q_fwd^T and inv is Y @ Q_inv^T."""
    import numpy as np

    i4 = np.eye(4, dtype=np.float64)
    i16 = np.eye(16, dtype=np.float64)
    i64 = np.eye(64, dtype=np.float64)
    h4 = build_walsh_matrix_np(4)
    h16 = build_walsh_matrix_np(16)
    had163 = build_had163_matrix_np()

    block_h4 = np.kron(i16, h4)
    block_h16 = np.kron(i4, h16)
    block_h64 = np.kron(h4, h16)
    block_had163 = np.kron(i4, had163)
    u64 = np.kron(h4, had163)
    gsr64 = build_haar_orth_np(64, seed=20260401)

    # Exact algebraic sanity checks (zero bare asserts).
    for name, q in (
        ("identity", i64),
        ("block_h4", block_h4),
        ("block_h16", block_h16),
        ("block_h64", block_h64),
        ("had163", block_had163),
        ("u64", u64),
        ("gsr64", gsr64),
    ):
        err = float(np.linalg.norm(q @ q.T - i64, ord="fro"))
        require(err <= 1e-12, "ORTHO_CHECK_FAIL", f"{name} ortho err {err}")

    # Confirm U_64 is genuinely non-involutive (U_64 @ U_64 != I_64).
    invol_err = float(np.linalg.norm(u64 @ u64 - i64, ord="fro"))
    require(invol_err > 1.0, "U64_INVOLUTIVE_BUG", f"Expected non-involutive U_64, got err={invol_err}")

    return {
        "identity": (i64, i64.T),
        "block_h4": (block_h4, block_h4.T),
        "block_h16": (block_h16, block_h16.T),
        "block_h64": (block_h64, block_h64.T),
        "had163": (block_had163, block_had163.T),
        "u64": (u64, u64.T),
        "gsr64": (gsr64, gsr64.T),
        # R5 bug-trap: applies U_64 (instead of U_64^T) as inverse!
        "u64_wrong_inv_r5": (u64, u64),
    }


def bf16_matrix_ortho_errors() -> dict[str, float]:
    """Exact BF16 orthogonality error ||Q_bf16 @ Q_bf16^T - I_64||_F for each Arm A operator."""
    import torch

    ops = build_arm_a_operators_np()
    eye64 = torch.eye(64, dtype=torch.float64)
    out: dict[str, float] = {}
    for name in ("identity", "block_h4", "block_h16", "block_h64", "had163", "u64", "gsr64"):
        q_bf16 = torch.from_numpy(ops[name][0]).to(torch.bfloat16).to(torch.float64)
        err = float(torch.linalg.norm(q_bf16 @ q_bf16.T - eye64, ord="fro").item())
        out[name] = _nz(err, 8)
    return out


# =============================================================================
# Section 2: Hardware-Faithful NVFP4 (g16/g64) & INT4 (g64) Quantizers
# =============================================================================


def quantize_nvfp4_torch(x: Any, group_size: int) -> Any:
    """Two-level hardware-faithful NVFP4 (FP4 E2M1 + FP8 E4M3 micro-block scale + FP32 global scale)."""
    import torch

    require(group_size in (16, 64), "BAD_GROUP_SIZE", f"Unsupported NVFP4 group_size={group_size}")
    m, k = int(x.shape[0]), int(x.shape[1])
    require(k % group_size == 0, "BAD_K_DIM", f"K={k} not divisible by {group_size}")
    xf = x.to(torch.float32)
    row_amax = xf.abs().amax(dim=-1, keepdim=True)
    g_scale = torch.clamp(row_amax / (6.0 * 448.0), min=1e-12)  # [M, 1]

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


def apply_quantizer_torch(x: Any, qname: str) -> Any:
    if qname == "nvfp4_g16":
        return quantize_nvfp4_torch(x, 16)
    if qname == "nvfp4_g64":
        return quantize_nvfp4_torch(x, 64)
    if qname == "int4_g64":
        return quantize_int4_g64_torch(x)
    raise ValueError(f"Unknown quantizer: {qname!r}")


def _block64_cov_f64(x_f32: Any, chunk_blocks: int = 65536) -> Any:
    """Exact 64x64 block covariance matrix in FP64 with bounded VRAM."""
    import torch

    xb = x_f32.reshape(-1, 64)
    n_blk = int(xb.shape[0])
    dev = xb.device
    sum_x = torch.zeros(64, dtype=torch.float64, device=dev)
    sum_xx = torch.zeros((64, 64), dtype=torch.float64, device=dev)
    for start in range(0, n_blk, chunk_blocks):
        sl = xb[start : start + chunk_blocks].to(torch.float64)
        sum_x.add_(sl.sum(dim=0))
        sum_xx.add_(sl.T @ sl)
    mu = sum_x / float(n_blk)
    cov = (sum_xx / float(n_blk)) - torch.outer(mu, mu)
    return 0.5 * (cov + cov.T)


def eval_weight_matrix_arm_a(
    w_bf16: Any,
    ops_gpu: dict[str, tuple[Any, Any]],
    *,
    perm_seed: int,
) -> dict[str, Any]:
    """Evaluate all 9 operators x 3 quantizers on one real [M, K] weight matrix."""
    import torch

    m, k = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    require(k % 64 == 0, "K_NOT_DIV_64", f"Weight shape [{m}, {k}] has K % 64 != 0")
    dev = w_bf16.device
    w_f32 = w_bf16.to(torch.float32)

    # Precompute reference norms & 64D block covariance in exact FP64 once per matrix.
    sig_pow = float(w_f32.to(torch.float64).pow(2).sum().item())
    cov_ref = _block64_cov_f64(w_f32)
    cov_ref_norm = max(float(torch.linalg.norm(cov_ref, ord=2).item()), 1e-30)

    # Deterministic channel permutation for U_64_shuffled_null.
    g_cpu = torch.Generator(device="cpu").manual_seed(perm_seed)
    perm = torch.randperm(k, generator=g_cpu).to(dev)
    inv_perm = torch.argsort(perm)

    out_ops: dict[str, Any] = {}
    for op_name in ARM_A_OPERATORS:
        if op_name == "u64_shuffled_null":
            q_fwd, q_inv = ops_gpu["u64"]
            w_in = w_f32[:, perm]
        else:
            q_fwd, q_inv = ops_gpu[op_name]
            w_in = w_f32

        # Forward rotate: Y = W_in @ Q_fwd^T along 64-blocks.
        y = (w_in.reshape(-1, 64) @ q_fwd.T).reshape(m, k)

        # Distribution stats on rotated tensor Y in FP64.
        y64 = y.to(torch.float64)
        rms_y = math.sqrt(max(float(y64.pow(2).mean().item()), 1e-30))
        cr_peak = float(y64.abs().max().item()) / rms_y
        mu_y = float(y64.mean().item())
        yc = y64 - mu_y
        var_y = max(float(yc.pow(2).mean().item()), 1e-30)
        kurtosis = float(yc.pow(4).mean().item()) / (var_y * var_y) - 3.0
        del y64, yc

        q_metrics: dict[str, Any] = {}
        for qname in ARM_A_QUANTIZERS:
            yq = apply_quantizer_torch(y, qname)
            w_hat = (yq.reshape(-1, 64) @ q_inv.T).reshape(m, k)
            if op_name == "u64_shuffled_null":
                w_hat = w_hat[:, inv_perm]
            err_pow = float((w_f32 - w_hat).to(torch.float64).pow(2).sum().item())
            sqnr_db = 10.0 * math.log10(max(sig_pow, 1e-30) / max(err_pow, 1e-30))
            rel_frob = math.sqrt(err_pow / max(sig_pow, 1e-30))
            cov_q = _block64_cov_f64(w_hat)
            cov_drift = float(torch.linalg.norm(cov_q - cov_ref, ord=2).item()) / cov_ref_norm
            q_metrics[qname] = {
                "sqnr_db": _nz(sqnr_db, 6),
                "rel_frob_err": _nz(rel_frob, 6),
                "cov_spectral_drift": _nz(cov_drift, 6),
            }
            del yq, w_hat, cov_q

        out_ops[op_name] = {
            "cr_peak": _nz(cr_peak, 6),
            "kurtosis": _nz(kurtosis, 6),
            "quantizers": q_metrics,
        }
        del y

    return {
        "shape": [m, k],
        "sig_fro_norm": _nz(math.sqrt(max(sig_pow, 1e-30)), 6),
        "operators": out_ops,
    }


def eval_bf16_weight_roundtrip(w_bf16: Any, ops_bf16: dict[str, tuple[Any, Any]]) -> dict[str, float]:
    """Measure exact BF16 weight roundtrip relative L2 error ||(W Q^T) Q_inv^T - W||_F / ||W||_F."""
    import torch

    m, k = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    w_f64 = w_bf16.to(torch.float64)
    w_norm = max(float(torch.linalg.norm(w_f64, ord="fro").item()), 1e-30)
    out: dict[str, float] = {}
    for op_name in ("identity", "block_h4", "block_h16", "block_h64", "had163", "u64", "gsr64"):
        q_fwd, q_inv = ops_bf16[op_name]
        y_bf16 = (w_bf16.reshape(-1, 64) @ q_fwd.T)
        rt_bf16 = (y_bf16 @ q_inv.T).reshape(m, k)
        err = float(torch.linalg.norm(rt_bf16.to(torch.float64) - w_f64, ord="fro").item()) / w_norm
        out[op_name] = _nz(err, 8)
    return out


# =============================================================================
# Section 3: Arm B — Exact FP64 BW_16^int vs 2Z^16+RM(1,4) & Q_16 Automorphism
# =============================================================================


def _build_rm14_tensor_f64(device: Any) -> Any:
    import torch
    bits = [[float((m >> j) & 1) for j in range(16)] for m in RM14_MASKS]
    return torch.tensor(bits, dtype=torch.float64, device=device)


def _cvp_d16_torch_f64(u: Any) -> Any:
    """Exact Conway-Sloane closest point in D_16 (even integer sum) for shape (..., 16)."""
    import torch

    z = torch.round(u)
    parity = (z.to(torch.int64).sum(dim=-1) & 1) != 0
    if not bool(parity.any().item()):
        return z
    err = u - z
    idx = err.abs().argmax(dim=-1)  # (...,)
    flat_z = z.reshape(-1, 16)
    flat_err = err.reshape(-1, 16)
    flat_par = parity.reshape(-1)
    flat_idx = idx.reshape(-1)
    bad_rows = torch.nonzero(flat_par, as_tuple=False).squeeze(-1)
    sel_j = flat_idx[bad_rows]
    sel_e = flat_err[bad_rows, sel_j]
    step = torch.where(sel_e >= 0.0, 1.0, -1.0)
    flat_z[bad_rows, sel_j] = flat_z[bad_rows, sel_j] + step
    return flat_z.reshape(u.shape)


def cvp_rm14_torch_f64(x: Any, c14: Any, *, bw16: bool, chunk: int = 2048) -> Any:
    """Exact nearest lattice point in BW_16^int = 2D_16+RM(1,4) (bw16=True) or 2Z^16+RM(1,4) (bw16=False)."""
    import torch

    n_blk = int(x.shape[0])
    out = torch.empty_like(x)
    for start in range(0, n_blk, chunk):
        end = min(start + chunk, n_blk)
        xb = x[start:end]  # [B, 16]
        u = (xb.unsqueeze(1) - c14.unsqueeze(0)) * 0.5  # [B, 32, 16]
        z = _cvp_d16_torch_f64(u) if bw16 else torch.round(u)
        cand = 2.0 * z + c14.unsqueeze(0)
        dist = (xb.unsqueeze(1) - cand).pow(2).sum(dim=-1)  # [B, 32]
        best_cid = dist.argmin(dim=-1)
        out[start:end] = cand[torch.arange(end - start, device=x.device), best_cid, :]
    return out


def verify_lattice_membership_f64(pts: Any, *, bw16: bool) -> dict[str, int]:
    """Verify 100% exact membership in BW_16^int or 2Z^16 + RM(1,4)."""
    import torch

    r = torch.round(pts)
    non_int = int(((pts - r).abs() > 1e-9).any(dim=-1).sum().item())
    v_int = r.to(torch.int64)
    bits = v_int & 1  # [N, 16] in {0, 1}
    powers = (1 << torch.arange(16, dtype=torch.int64, device=pts.device))
    masks = (bits * powers.unsqueeze(0)).sum(dim=-1)
    rm_set_t = torch.tensor(RM14_MASKS, dtype=torch.int64, device=pts.device)
    in_rm = torch.isin(masks, rm_set_t)
    bad_rm = int((~in_rm).sum().item())
    bad_parity = 0
    if bw16:
        half = (v_int - bits) >> 1
        bad_parity = int(((half.sum(dim=-1) & 1) != 0).sum().item())
    return {
        "n_points": int(pts.shape[0]),
        "non_integer_count": non_int,
        "bad_rm14_coset_count": bad_rm,
        "bad_d16_parity_count": bad_parity,
        "valid_count": int(pts.shape[0]) - max(non_int, bad_rm, bad_parity),
    }


def eval_arm_b_model(blocks_f64: Any, c_rate: float = 4.0) -> dict[str, Any]:
    """Evaluate BW_16^int vs 2Z^16+RM(1,4) vs Z^16 vs NVFP4_g16 + exact Q_16 automorphism invariance."""
    import torch

    dev = blocks_f64.device
    n_blk = int(blocks_f64.shape[0])
    require(tuple(blocks_f64.shape) == (n_blk, 16), "BAD_ARM_B_SHAPE", f"Got {tuple(blocks_f64.shape)}")

    c14 = _build_rm14_tensor_f64(dev)
    q16 = torch.from_numpy(build_walsh_matrix_np(16)).to(device=dev, dtype=torch.float64)
    w_orig = blocks_f64
    w_q16 = blocks_f64 @ q16.T

    # Q_16-invariant L2 RMS per 16-block: ||Q_16 w||_2 == ||w||_2 identically.
    rms_orig = torch.clamp(torch.sqrt(w_orig.pow(2).mean(dim=-1, keepdim=True)), min=1e-12)
    rms_q16 = torch.clamp(torch.sqrt(w_q16.pow(2).mean(dim=-1, keepdim=True)), min=1e-12)
    max_rms_diff = float((rms_orig - rms_q16).abs().max().item())

    vol_root_bw16 = 2.0 ** (12.0 / 16.0)
    vol_root_rm14 = 2.0 ** (11.0 / 16.0)
    vol_root_z16 = 1.0

    sig_pow_orig = float(w_orig.pow(2).sum().item())
    sig_pow_q16 = float(w_q16.pow(2).sum().item())

    def _run_unclipped(w: Any, rms: Any, name: str) -> tuple[float, Any, dict[str, int] | None]:
        if name == "bw16_int":
            alpha = rms / (c_rate * vol_root_bw16)
            z = cvp_rm14_torch_f64(w / alpha, c14, bw16=True)
            mem = verify_lattice_membership_f64(z, bw16=True)
            wh = z * alpha
        elif name == "lambda_a_rm14":
            alpha = rms / (c_rate * vol_root_rm14)
            z = cvp_rm14_torch_f64(w / alpha, c14, bw16=False)
            mem = verify_lattice_membership_f64(z, bw16=False)
            wh = z * alpha
        elif name == "z16_scalar":
            alpha = rms / (c_rate * vol_root_z16)
            z = torch.round(w / alpha)
            mem = None
            wh = z * alpha
        else:
            raise ValueError(name)
        w_norm = torch.clamp(w.pow(2).sum(dim=-1).sqrt(), min=1e-12)
        err_sq = (w - wh).pow(2).sum(dim=-1)
        rel_err = err_sq.sqrt() / w_norm
        err_pow = float(err_sq.sum().item())
        sqnr = 10.0 * math.log10(max(float(w.pow(2).sum().item()), 1e-30) / max(err_pow, 1e-30))
        return sqnr, rel_err, err_sq, err_pow, mem

    unclipped: dict[str, Any] = {}
    err_sq_orig_map: dict[str, Any] = {}
    for qname in ("bw16_int", "lambda_a_rm14", "z16_scalar"):
        sq_o, rv_o, esq_o, ep_o, mem_o = _run_unclipped(w_orig, rms_orig, qname)
        sq_q, rv_q, _esq_q, ep_q, mem_q = _run_unclipped(w_q16, rms_q16, qname)
        err_sq_orig_map[qname] = esq_o
        diff_vec = (rv_o - rv_q).abs()
        broken_cnt = int((diff_vec > 1e-6).sum().item())
        broken_frac = float(broken_cnt) / float(n_blk)
        entry: dict[str, Any] = {
            "sqnr_db_orig": _nz(sq_o, 8),
            "sqnr_db_q16": _nz(sq_q, 8),
            "abs_sqnr_diff_db": float(abs(sq_o - sq_q)),
            "max_block_rel_err_diff": float(diff_vec.max().item()),
            "mean_block_rel_err_diff": float(diff_vec.mean().item()),
            "broken_block_fraction_1e6": _nz(broken_frac, 6),
            "broken_block_count_1e6": broken_cnt,
            "rel_err_diff_sum": float(diff_vec.sum().item()),
            "err_pow_orig": float(ep_o),
            "err_pow_q16": float(ep_q),
        }
        if mem_o is not None and mem_q is not None:
            entry["membership_orig"] = mem_o
            entry["membership_q16"] = mem_q
        unclipped[qname] = entry

    # Paired per-block z-score of (err_sq_rm14 - err_sq_bw16) normalized by block power.
    blk_pow = torch.clamp(w_orig.pow(2).sum(dim=-1), min=1e-24)
    delta_rel_mse = (err_sq_orig_map["lambda_a_rm14"] - err_sq_orig_map["bw16_int"]) / blk_pow
    delta_sum = float(delta_rel_mse.sum().item())
    delta_sum_sq = float(delta_rel_mse.pow(2).sum().item())
    delta_mean = float(delta_rel_mse.mean().item())
    delta_std = float(delta_rel_mse.std(unbiased=True).item())
    paired_z = delta_mean / max(delta_std / math.sqrt(float(n_blk)), 1e-30)

    # Finite-radius 4-bit clipped regime alongside real hardware-faithful NVFP4_g16.
    def _run_clipped_lattice(w: Any, vol_root: float, bw16: bool) -> float:
        r_lat = 7.0 * vol_root
        amax = torch.clamp(w.abs().amax(dim=-1, keepdim=True), min=1e-12)
        scale = amax / r_lat
        y = torch.clamp(w / scale, -r_lat, r_lat)
        z = cvp_rm14_torch_f64(y, c14, bw16=bw16)
        wh = z * scale
        err_pow = float((w - wh).pow(2).sum().item())
        return 10.0 * math.log10(max(float(w.pow(2).sum().item()), 1e-30) / max(err_pow, 1e-30))

    # NVFP4_g16 on W and Q_16 W (reshape to [N_blk // 4, 64] so row global scale spans realistic 64-elem groups).
    n_rows_nv = n_blk // 4
    w_nv_o = w_orig[: n_rows_nv * 4].reshape(n_rows_nv, 64)
    w_nv_q = w_q16[: n_rows_nv * 4].reshape(n_rows_nv, 64)
    wh_nv_o = quantize_nvfp4_torch(w_nv_o, 16).to(torch.float64)
    wh_nv_q = quantize_nvfp4_torch(w_nv_q, 16).to(torch.float64)
    nv_sq_o = 10.0 * math.log10(float(w_nv_o.pow(2).sum().item()) / max(float((w_nv_o - wh_nv_o).pow(2).sum().item()), 1e-30))
    nv_sq_q = 10.0 * math.log10(float(w_nv_q.pow(2).sum().item()) / max(float((w_nv_q - wh_nv_q).pow(2).sum().item()), 1e-30))

    clipped_4bit = {
        "bw16_int_clipped": {
            "sqnr_db_orig": _nz(_run_clipped_lattice(w_orig, vol_root_bw16, True), 6),
            "sqnr_db_q16": _nz(_run_clipped_lattice(w_q16, vol_root_bw16, True), 6),
        },
        "lambda_a_rm14_clipped": {
            "sqnr_db_orig": _nz(_run_clipped_lattice(w_orig, vol_root_rm14, False), 6),
            "sqnr_db_q16": _nz(_run_clipped_lattice(w_q16, vol_root_rm14, False), 6),
        },
        "nvfp4_g16": {
            "sqnr_db_orig": _nz(nv_sq_o, 6),
            "sqnr_db_q16": _nz(nv_sq_q, 6),
            "abs_sqnr_diff_db": _nz(abs(nv_sq_o - nv_sq_q), 6),
        },
    }

    return {
        "n_blocks": n_blk,
        "c_rate": c_rate,
        "max_q16_rms_diff": float(max_rms_diff),
        "sig_pow_orig": _nz(sig_pow_orig, 6),
        "sig_pow_q16": _nz(sig_pow_q16, 6),
        "unclipped_rate_matched": unclipped,
        "clipped_4bit_comparison": clipped_4bit,
        "bw16_gain_over_rm14_db": _nz(
            unclipped["bw16_int"]["sqnr_db_orig"] - unclipped["lambda_a_rm14"]["sqnr_db_orig"], 6
        ),
        "bw16_gain_over_z16_db": _nz(
            unclipped["bw16_int"]["sqnr_db_orig"] - unclipped["z16_scalar"]["sqnr_db_orig"], 6
        ),
        "paired_z_bw16_vs_rm14": _nz(paired_z, 3),
        "paired_delta_stats": {
            "n": int(n_blk),
            "sum": delta_sum,
            "sum_sq": delta_sum_sq,
            "mean": delta_mean,
            "std_unbiased": delta_std,
        },
    }


# =============================================================================
# Section 4: Arm C — W_white (x) U_64 Activation-Aware Layer-Output Evaluation
# =============================================================================


def eval_arm_c_projection(
    w_bf16: Any,
    x_cal_f32: Any,
    x_test_f32: Any,
    ops_gpu: dict[str, tuple[Any, Any]],
    *,
    shuffle_seed: int,
) -> dict[str, Any]:
    """Evaluate 7 activation-aware / rotation methods + 2 controls on held-out test activations."""
    import torch

    dev = w_bf16.device
    m, k = int(w_bf16.shape[0]), int(w_bf16.shape[1])
    n_cal, n_test = int(x_cal_f32.shape[0]), int(x_test_f32.shape[0])
    require(k % 64 == 0 and int(x_cal_f32.shape[1]) == k and int(x_test_f32.shape[1]) == k,
            "ARM_C_DIM_MISMATCH", f"W={tuple(w_bf16.shape)}, Xcal={tuple(x_cal_f32.shape)}, Xte={tuple(x_test_f32.shape)}")

    w_f32 = w_bf16.to(torch.float32)
    x_cal = x_cal_f32.to(device=dev, dtype=torch.float32)
    x_test = x_test_f32.to(device=dev, dtype=torch.float32)

    # Exact reference layer output on held-out test activations (FP64 norm).
    y_ref = (x_test @ w_f32.T).to(torch.float64)
    y_ref_pow = max(float(y_ref.pow(2).sum().item()), 1e-30)

    # 1. Diagonal W_white: full d_j = (E[x_j^2] + lam)^{1/2} and Cauchy-Schwarz optimal d_half = (E[x_j^2] + lam)^{1/4}.
    x_sq_mean = x_cal.to(torch.float64).pow(2).mean(dim=0)  # [K]
    lam_diag = 1e-4 * max(float(x_sq_mean.mean().item()), 1e-12)
    d_vec = torch.sqrt(x_sq_mean + lam_diag).to(torch.float32)  # [K]
    d_inv = 1.0 / d_vec
    d_half = torch.pow(x_sq_mean + lam_diag, 0.25).to(torch.float32)  # [K]
    d_half_inv = 1.0 / d_half

    # Matched null: randomly permuted diagonal activation scales.
    g_cpu = torch.Generator(device="cpu").manual_seed(shuffle_seed)
    d_perm = d_vec[torch.randperm(k, generator=g_cpu).to(dev)]
    d_perm_inv = 1.0 / d_perm

    # 2. Block-64 ZCA W_white: both full Sigma_b^{1/2} and Cauchy-Schwarz optimal Sigma_b^{1/4} in FP64.
    n_b = k // 64
    xc_blk = x_cal.reshape(n_cal, n_b, 64).permute(1, 0, 2).to(torch.float64)  # [B, N_cal, 64]
    sigma_b = torch.bmm(xc_blk.transpose(1, 2), xc_blk) / float(n_cal)  # [B, 64, 64]
    sigma_b = 0.5 * (sigma_b + sigma_b.transpose(1, 2))
    evals, evecs = torch.linalg.eigh(sigma_b)  # [B, 64], [B, 64, 64]
    evals = torch.clamp(evals, min=0.0)
    lam_b = 1e-3 * torch.clamp(evals.mean(dim=-1, keepdim=True), min=1e-12)  # [B, 1]
    ev_reg = evals + lam_b
    s_half = torch.bmm(evecs * torch.sqrt(ev_reg).unsqueeze(1), evecs.transpose(1, 2)).to(torch.float32)
    s_inv = torch.bmm(evecs * torch.rsqrt(ev_reg).unsqueeze(1), evecs.transpose(1, 2)).to(torch.float32)
    s_qtr = torch.bmm(evecs * torch.pow(ev_reg, 0.25).unsqueeze(1), evecs.transpose(1, 2)).to(torch.float32)
    s_qtr_inv = torch.bmm(evecs * torch.pow(ev_reg, -0.25).unsqueeze(1), evecs.transpose(1, 2)).to(torch.float32)
    # Activation condition number diagnostic across blocks (median top/bottom eig ratio).
    k64_ratios = (evals[:, -1] + 1e-12) / (evals[:, 0] + 1e-12)
    median_act_kappa64 = float(torch.median(k64_ratios).item())
    del xc_blk, sigma_b, evals, evecs, lam_b, ev_reg

    q_h16_f, q_h16_i = ops_gpu["block_h16"]
    q_u64_f, q_u64_i = ops_gpu["u64"]
    q_u64_bad_f, q_u64_bad_i = ops_gpu["u64_wrong_inv_r5"]

    def _apply_block_right(mat_mk: Any, blk_b6464: Any) -> Any:
        # mat_mk: [M, B*64], blk_b6464: [B, 64, 64] -> [M, B*64]
        t = mat_mk.reshape(m, n_b, 64).permute(1, 0, 2)  # [B, M, 64]
        return torch.bmm(t, blk_b6464).permute(1, 0, 2).reshape(m, k)

    def _score_weff(w_eff: Any) -> dict[str, float]:
        y_hat = (x_test @ w_eff.T).to(torch.float64)
        err_pow = float((y_hat - y_ref).pow(2).sum().item())
        rel_l2 = math.sqrt(err_pow / y_ref_pow)
        out_sqnr = 10.0 * math.log10(y_ref_pow / max(err_pow, 1e-30))
        return {"rel_out_l2": _nz(rel_l2, 6), "out_sqnr_db": _nz(out_sqnr, 6)}

    # Precompute transformed weights once across quantizers.
    w_diag = w_f32 * d_vec.unsqueeze(0)
    w_diag_half = w_f32 * d_half.unsqueeze(0)
    w_diag_shuf = w_f32 * d_perm.unsqueeze(0)
    w_zca = _apply_block_right(w_f32, s_half)
    w_zca_opt = _apply_block_right(w_f32, s_qtr)

    # Precompute fused ZCA + U_64 right-multipliers [B, 64, 64].
    s_half_u64t = torch.matmul(s_half, q_u64_f.T.unsqueeze(0))
    u64_s_inv = torch.matmul(q_u64_i.T.unsqueeze(0), s_inv)
    s_qtr_u64t = torch.matmul(s_qtr, q_u64_f.T.unsqueeze(0))
    u64_sqtr_inv = torch.matmul(q_u64_i.T.unsqueeze(0), s_qtr_inv)
    u64_bad_sqtr_inv = torch.matmul(q_u64_bad_i.T.unsqueeze(0), s_qtr_inv)
    w_zca_u64 = _apply_block_right(w_f32, s_half_u64t)
    w_zca_opt_u64 = _apply_block_right(w_f32, s_qtr_u64t)

    methods_out: dict[str, dict[str, Any]] = {mn: {} for mn in ARM_C_METHODS}
    for qname in ARM_C_QUANTIZERS:
        # 1. Identity
        methods_out["identity"][qname] = _score_weff(apply_quantizer_torch(w_f32, qname))
        # 2. Block-H16
        yh16 = (w_f32.reshape(-1, 64) @ q_h16_f.T).reshape(m, k)
        methods_out["block_h16"][qname] = _score_weff((apply_quantizer_torch(yh16, qname).reshape(-1, 64) @ q_h16_i.T).reshape(m, k))
        # 3. U_64 alone
        yu64 = (w_f32.reshape(-1, 64) @ q_u64_f.T).reshape(m, k)
        methods_out["u64"][qname] = _score_weff((apply_quantizer_torch(yu64, qname).reshape(-1, 64) @ q_u64_i.T).reshape(m, k))
        # 4. W_white_diag alone
        methods_out["w_white_diag"][qname] = _score_weff(apply_quantizer_torch(w_diag, qname) * d_inv.unsqueeze(0))
        # 5. W_white_diag + U_64
        yd_u = (w_diag.reshape(-1, 64) @ q_u64_f.T).reshape(m, k)
        wd_u_q = (apply_quantizer_torch(yd_u, qname).reshape(-1, 64) @ q_u64_i.T).reshape(m, k) * d_inv.unsqueeze(0)
        methods_out["w_white_diag_u64"][qname] = _score_weff(wd_u_q)
        # 6. W_white_diag_half + U_64 (Cauchy-Schwarz optimal diagonal scaling)
        ydh_u = (w_diag_half.reshape(-1, 64) @ q_u64_f.T).reshape(m, k)
        wdh_u_q = (apply_quantizer_torch(ydh_u, qname).reshape(-1, 64) @ q_u64_i.T).reshape(m, k) * d_half_inv.unsqueeze(0)
        methods_out["w_white_diag_half_u64"][qname] = _score_weff(wdh_u_q)
        # 7. W_white_zca64 alone (Sigma^{1/2})
        methods_out["w_white_zca64"][qname] = _score_weff(_apply_block_right(apply_quantizer_torch(w_zca, qname), s_inv))
        # 8. W_white_zca64 + U_64 (Sigma^{1/2} (x) U_64)
        wq_zu = apply_quantizer_torch(w_zca_u64, qname)
        methods_out["w_white_zca64_u64"][qname] = _score_weff(_apply_block_right(wq_zu, u64_s_inv))
        # 9. W_white_zca64_opt alone (Sigma^{1/4})
        methods_out["w_white_zca64_opt"][qname] = _score_weff(_apply_block_right(apply_quantizer_torch(w_zca_opt, qname), s_qtr_inv))
        # 10. W_white_zca64_opt + U_64 (primary candidate: Cauchy-Schwarz optimal Sigma^{1/4} (x) U_64)
        wq_zopt_u = apply_quantizer_torch(w_zca_opt_u64, qname)
        methods_out["w_white_zca64_opt_u64"][qname] = _score_weff(_apply_block_right(wq_zopt_u, u64_sqtr_inv))
        # 11. Matched null: W_white_diag_shuffled_null
        methods_out["w_white_diag_shuffled_null"][qname] = _score_weff(
            apply_quantizer_torch(w_diag_shuf, qname) * d_perm_inv.unsqueeze(0)
        )
        # 12. R5 bug-trap: W_white_zca64_opt + U_64_wrong_inv
        methods_out["w_white_zca64_opt_u64_wrong_inv_r5"][qname] = _score_weff(_apply_block_right(wq_zopt_u, u64_bad_sqtr_inv))

    return {
        "shape": [m, k],
        "n_cal_tokens": n_cal,
        "n_test_tokens": n_test,
        "median_act_kappa64": _nz(median_act_kappa64, 4),
        "methods": methods_out,
    }


# =============================================================================
# Section 5: Fail-Closed Thread-Safe 20 Hz Steady-Window NVML Monitor
# =============================================================================


class SteadyNvmlMonitor:
    """Thread-safe 20 Hz NVML monitor enforcing telemetry_complete & Lock pre-shutdown."""

    def __init__(
        self,
        *,
        device_index: int = 0,
        poll_hz: float = 20.0,
        mock_power_w: float | None = None,
    ) -> None:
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
        self.backend = "mock" if mock_power_w is not None else "uninitialized"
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
            try:
                pynvml.nvmlInit()
                self._initialized = True
                self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.device_index)
                name = pynvml.nvmlDeviceGetName(self._handle)
                self.gpu_name = name.decode("utf-8", "replace") if isinstance(name, bytes) else str(name)
                fn_thr = getattr(pynvml, "nvmlDeviceGetCurrentClocksEventReasons", None)
                if fn_thr is None:
                    fn_thr = getattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons", None)
                require(fn_thr is not None, "NVML_NO_THROTTLE_FN", "Missing NVML clock throttle reason getter")
                self._fn_thr = fn_thr
                self.backend = "pynvml"
            except Exception:
                if self._initialized:
                    try:
                        pynvml.nvmlShutdown()
                    except Exception:
                        pass
                    self._initialized = False
                raise
        self._samples = []
        self._stop_evt.clear()
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._poll_loop, name="r4-nvml-20hz", daemon=True)
        self._thread.start()

    def _poll_loop(self) -> None:
        while not self._stop_evt.is_set():
            ts = time.monotonic()
            if self._mock_power_w is not None:
                with self._lock:
                    self._samples.append((ts, float(self._mock_power_w)))
                    self.poll_ok += 1
                    self.thr_ok += 1
                    self.peak_temp_c = 45.0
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

    def stop(self, *, steps: int, total_tokens: int = 0, total_gb: float = 0.0) -> dict[str, Any]:
        require(steps > 0, "BAD_STEPS", f"steps must be > 0, got {steps}")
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
            self._thread = None
            poll_ok, poll_fail = self.poll_ok, self.poll_fail
            thr_ok, thr_fail = self.thr_ok, self.thr_fail
            peak_temp_c = self.peak_temp_c
            max_mem_gib = self.max_mem_used_gib
            throttle_mask_or = self.throttle_mask_or

        wall_s = max(self._t1 - self._t0, 1e-9)
        if len(samples) >= 2:
            # Trapezoidal integration plus boundary extrapolation over [t0, t1].
            e_j = samples[0][1] * max(samples[0][0] - self._t0, 0.0)
            for i in range(1, len(samples)):
                dt = max(samples[i][0] - samples[i - 1][0], 0.0)
                e_j += 0.5 * (samples[i - 1][1] + samples[i][1]) * dt
            e_j += samples[-1][1] * max(self._t1 - samples[-1][0], 0.0)
        elif len(samples) == 1:
            e_j = samples[0][1] * wall_s
        else:
            e_j = 0.0

        mean_w = e_j / wall_s if samples else 0.0
        telemetry_complete = bool(
            (self.backend in ("pynvml", "mock"))
            and poll_ok >= 35
            and poll_fail == 0
            and thr_ok >= 35
            and thr_fail == 0
            and wall_s >= 1.9
        )
        return {
            "gpu_name": self.gpu_name,
            "backend": self.backend,
            "wall_s": _nz(wall_s, 4),
            "steps": int(steps),
            "total_tokens": int(total_tokens),
            "sample_count": len(samples),
            "poll_ok": int(poll_ok),
            "poll_fail": int(poll_fail),
            "thr_ok": int(thr_ok),
            "thr_fail": int(thr_fail),
            "throttle_mask_or": int(throttle_mask_or),
            "telemetry_complete": telemetry_complete,
            "nvml_avg_power_w": _nz(mean_w, 2),
            "energy_joules": _nz(e_j, 3),
            "joules_per_step": _nz(e_j / float(steps), 5),
            "energy_wh_run": _nz(e_j / 3600.0, 6),
            "tok_per_j": _nz(float(total_tokens) / e_j, 3) if (total_tokens > 0 and e_j > 0.0) else 0.0,
            "gb_per_j": _nz(float(total_gb) / e_j, 3) if (total_gb > 0.0 and e_j > 0.0) else 0.0,
            "peak_temp_c": _nz(peak_temp_c, 1),
            "max_mem_used_gib": _nz(max_mem_gib, 3),
            "disclaimer": ENERGY_VARIANCE_DISCLAIMER,
        }


# =============================================================================
# Section 6: Fused Kronecker Triton Kernels (U_64, Block-H64, Block-H16, Had.16.3)
# =============================================================================

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = tl = None  # type: ignore[assignment]

if triton is not None:
    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 32}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 128}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 256}, num_warps=8, num_stages=2),
        ],
        key=["M"],
    )
    @triton.jit
    def _triton_kron_h4_x_16_kernel(
        x_ptr,
        h16_t_ptr,
        out_ptr,
        M,
        BLOCK_M: tl.constexpr,
    ):
        """Fused Kronecker ((1/2) H_4 (x) H_16_like) BF16 rotation kernel.

        Loads [BLOCK_M, 4, 16] BF16 once, computes 4x Tensor-Core [BLOCK_M, 16] @ [16, 16] in FP32,
        applies register-only H_4 butterfly in FP32 (0 intermediate BF16 rounding), stores BF16 once.
        """
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        offs_c = tl.arange(0, 16)
        # Load 16x16 H16^T once into registers.
        h16_t = tl.load(h16_t_ptr + offs_c[:, None] * 16 + offs_c[None, :]).to(tl.bfloat16)

        base = offs_m[:, None] * 64 + offs_c[None, :]
        x0 = tl.load(x_ptr + base + 0, mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        x1 = tl.load(x_ptr + base + 16, mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        x2 = tl.load(x_ptr + base + 32, mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        x3 = tl.load(x_ptr + base + 48, mask=mask_m[:, None], other=0.0).to(tl.bfloat16)

        t0 = tl.dot(x0, h16_t, out_dtype=tl.float32)
        t1 = tl.dot(x1, h16_t, out_dtype=tl.float32)
        t2 = tl.dot(x2, h16_t, out_dtype=tl.float32)
        t3 = tl.dot(x3, h16_t, out_dtype=tl.float32)

        s01 = t0 + t1
        d01 = t0 - t1
        s23 = t2 + t3
        d23 = t2 - t3
        y0 = (s01 + s23) * 0.5
        y1 = (d01 + d23) * 0.5
        y2 = (s01 - s23) * 0.5
        y3 = (d01 - d23) * 0.5

        tl.store(out_ptr + base + 0, y0.to(tl.bfloat16), mask=mask_m[:, None])
        tl.store(out_ptr + base + 16, y1.to(tl.bfloat16), mask=mask_m[:, None])
        tl.store(out_ptr + base + 32, y2.to(tl.bfloat16), mask=mask_m[:, None])
        tl.store(out_ptr + base + 48, y3.to(tl.bfloat16), mask=mask_m[:, None])

    @triton.autotune(
        configs=[
            triton.Config({"BLOCK_M": 64}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 128}, num_warps=4, num_stages=2),
            triton.Config({"BLOCK_M": 256}, num_warps=8, num_stages=2),
            triton.Config({"BLOCK_M": 512}, num_warps=8, num_stages=2),
        ],
        key=["M16"],
    )
    @triton.jit
    def _triton_block16_kernel(
        x_ptr,
        h16_t_ptr,
        out_ptr,
        M16,
        BLOCK_M: tl.constexpr,
    ):
        """Fused 16D block rotation (Block-H16 or Had.16.3) in BF16 Tensor Cores."""
        pid = tl.program_id(0).to(tl.int64)
        offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < M16
        offs_c = tl.arange(0, 16)
        h16_t = tl.load(h16_t_ptr + offs_c[:, None] * 16 + offs_c[None, :]).to(tl.bfloat16)
        base = offs_m[:, None] * 16 + offs_c[None, :]
        x = tl.load(x_ptr + base, mask=mask_m[:, None], other=0.0).to(tl.bfloat16)
        y = tl.dot(x, h16_t, out_dtype=tl.float32)
        tl.store(out_ptr + base, y.to(tl.bfloat16), mask=mask_m[:, None])


def triton_kron_rot_bf16(x_bf16: Any, h16_t_bf16: Any, out: Any | None = None) -> Any:
    import torch

    require(triton is not None and x_bf16.is_cuda, "TRITON_CUDA_REQUIRED", "Triton CUDA required")
    m_rows, k = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    require(k % 64 == 0, "BAD_K_64", f"K={k} not divisible by 64")
    m64 = m_rows * (k // 64)
    x_c = x_bf16.contiguous()
    if out is None:
        out = torch.empty_like(x_c)
    grid = lambda meta: (triton.cdiv(m64, meta["BLOCK_M"]),)
    _triton_kron_h4_x_16_kernel[grid](x_c, h16_t_bf16, out, m64)
    return out


def triton_block16_rot_bf16(x_bf16: Any, h16_t_bf16: Any, out: Any | None = None) -> Any:
    import torch

    require(triton is not None and x_bf16.is_cuda, "TRITON_CUDA_REQUIRED", "Triton CUDA required")
    m_rows, k = int(x_bf16.shape[0]), int(x_bf16.shape[1])
    require(k % 16 == 0, "BAD_K_16", f"K={k} not divisible by 16")
    m16 = m_rows * (k // 16)
    x_c = x_bf16.contiguous()
    if out is None:
        out = torch.empty_like(x_c)
    grid = lambda meta: (triton.cdiv(m16, meta["BLOCK_M"]),)
    _triton_block16_kernel[grid](x_c, h16_t_bf16, out, m16)
    return out


def _bench_gpu_kernel_steady(
    fn: Callable[[], Any],
    *,
    bytes_per_call: int,
    tokens_per_call: int = 0,
    warmup: int = 10,
    timing_iters: int = 50,
    steady_target_s: float = 2.2,
) -> dict[str, Any]:
    """Measure clean CUDA-event latency + sustained >=2.2s steady-window 20 Hz NVML."""
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    times_ms: list[float] = []
    for _ in range(timing_iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        fn()
        ev1.record()
        torch.cuda.synchronize()
        times_ms.append(float(ev0.elapsed_time(ev1)))

    med_ms = statistics.median(times_ms)
    mean_ms = statistics.mean(times_ms)
    peak_mib = float(torch.cuda.max_memory_allocated()) / (1024.0 ** 2)
    gb_per_call = float(bytes_per_call) / 1e9
    gb_per_s = gb_per_call / (med_ms / 1000.0) if med_ms > 0.0 else 0.0

    # Sustained tight GPU steady-state window (>= 2.2s, zero inter-call host stalls).
    batch_k = max(1, min(128, int(round(10.0 / max(med_ms, 0.02)))))
    nvml = SteadyNvmlMonitor(device_index=0, poll_hz=20.0)
    torch.cuda.synchronize()
    nvml.start()
    t0 = time.monotonic()
    n_calls = 0
    while (time.monotonic() - t0) < steady_target_s or n_calls < 10:
        for _ in range(batch_k):
            fn()
        torch.cuda.synchronize()
        n_calls += batch_k
    nvml_rep = nvml.stop(
        steps=n_calls,
        total_tokens=tokens_per_call * n_calls,
        total_gb=gb_per_call * n_calls,
    )

    return {
        "median_ms": _nz(med_ms, 5),
        "mean_ms": _nz(mean_ms, 5),
        "gb_per_s": _nz(gb_per_s, 2),
        "peak_mib": _nz(peak_mib, 2),
        "steady_calls": int(n_calls),
        "nvml": nvml_rep,
    }


def run_arm_a_kernel_benchmarks(device: Any) -> dict[str, Any]:
    """Benchmark Triton fused Kronecker U_64 vs Block-H16 vs Block-H64 vs dense GSR-64 on H200."""
    import torch

    ops_np = build_arm_a_operators_np()
    h4_bf16 = torch.from_numpy(build_walsh_matrix_np(4)).to(device=device, dtype=torch.bfloat16).contiguous()
    h16_t_bf16 = torch.from_numpy(build_walsh_matrix_np(16).T.copy()).to(device=device, dtype=torch.bfloat16).contiguous()
    had163_t_bf16 = torch.from_numpy(build_had163_matrix_np().T.copy()).to(device=device, dtype=torch.bfloat16).contiguous()
    u64_t_bf16 = torch.from_numpy(ops_np["u64"][0].T.copy()).to(device=device, dtype=torch.bfloat16).contiguous()
    h64_t_bf16 = torch.from_numpy(ops_np["block_h64"][0].T.copy()).to(device=device, dtype=torch.bfloat16).contiguous()
    gsr64_t_bf16 = torch.from_numpy(ops_np["gsr64"][0].T.copy()).to(device=device, dtype=torch.bfloat16).contiguous()

    # Verify numerical parity between Triton fused Kronecker U_64 and dense FP32/BF16 U_64.
    gen = torch.Generator(device="cpu").manual_seed(20260402)
    x_check = torch.randn((512, 1024), generator=gen, dtype=torch.float32).to(device=device, dtype=torch.bfloat16)
    y_triton = triton_kron_rot_bf16(x_check, had163_t_bf16)
    y_dense_bf16 = (x_check.reshape(-1, 64) @ u64_t_bf16).reshape(512, 1024)
    u64_t_f32 = torch.from_numpy(ops_np["u64"][0].T.copy()).to(device=device, dtype=torch.float32)
    y_dense_f32 = (x_check.to(torch.float32).reshape(-1, 64) @ u64_t_f32).reshape(512, 1024)
    # Check both forward BF16 parity and exact roundtrip with inverse U_64 (had163 without transpose).
    had163_bf16 = torch.from_numpy(build_had163_matrix_np().copy()).to(device=device, dtype=torch.bfloat16).contiguous()
    y_rt = triton_kron_rot_bf16(y_triton, had163_bf16)
    parity = {
        "triton_vs_dense_bf16_max_abs": _nz(float((y_triton.float() - y_dense_bf16.float()).abs().max().item()), 6),
        "triton_vs_dense_f32_max_abs": _nz(float((y_triton.float() - y_dense_f32).abs().max().item()), 6),
        "triton_vs_dense_f32_rel_l2": _nz(
            float(torch.linalg.norm((y_triton.float() - y_dense_f32).double()).item() /
                  max(float(torch.linalg.norm(y_dense_f32.double()).item()), 1e-30)), 6
        ),
        "triton_roundtrip_rel_l2": _nz(
            float(torch.linalg.norm((y_rt.float() - x_check.float()).double()).item() /
                  max(float(torch.linalg.norm(x_check.float().double()).item()), 1e-30)), 6
        ),
        "all_finite": bool(torch.isfinite(y_triton).all().item() and torch.isfinite(y_rt).all().item()),
    }
    del x_check, y_triton, y_dense_bf16, y_dense_f32, y_rt, u64_t_f32

    shapes_out: dict[str, Any] = {}
    speedups_vs_gsr: list[float] = []
    ratios_vs_h16: list[float] = []

    for m_rows, k_cols in KERNEL_BENCH_SHAPES:
        slug = f"{m_rows}x{k_cols}"
        x = torch.randn((m_rows, k_cols), device=device, dtype=torch.bfloat16)
        out_buf = torch.empty_like(x)
        # Effective HBM read + write bytes for BF16 tensor rotation (2 bytes read + 2 bytes write = 4 bytes/elem).
        rw_bytes = m_rows * k_cols * 4

        def _pt_u64_factored() -> Any:
            t = torch.matmul(x.view(-1, 4, 16), had163_t_bf16)
            return torch.matmul(h4_bf16, t).view(m_rows, k_cols)

        kernels: dict[str, Callable[[], Any]] = {
            "triton_u64_kron": lambda: triton_kron_rot_bf16(x, had163_t_bf16, out_buf),
            "triton_block_h64_kron": lambda: triton_kron_rot_bf16(x, h16_t_bf16, out_buf),
            "triton_block_h16": lambda: triton_block16_rot_bf16(x, h16_t_bf16, out_buf),
            "triton_had163": lambda: triton_block16_rot_bf16(x, had163_t_bf16, out_buf),
            "pytorch_u64_factored": _pt_u64_factored,
            "pytorch_block_h64_dense": lambda: torch.matmul(x.view(-1, 64), h64_t_bf16).view(m_rows, k_cols),
            "pytorch_gsr64_dense": lambda: torch.matmul(x.view(-1, 64), gsr64_t_bf16).view(m_rows, k_cols),
        }
        shape_res: dict[str, Any] = {"shape": [m_rows, k_cols], "rw_bytes": rw_bytes, "kernels": {}}
        for kname, kfn in kernels.items():
            shape_res["kernels"][kname] = _bench_gpu_kernel_steady(
                kfn, bytes_per_call=rw_bytes, warmup=10, timing_iters=50, steady_target_s=2.2
            )
        t_u64 = shape_res["kernels"]["triton_u64_kron"]["median_ms"]
        t_gsr = shape_res["kernels"]["pytorch_gsr64_dense"]["median_ms"]
        t_h16 = shape_res["kernels"]["triton_block_h16"]["median_ms"]
        sp_gsr = t_gsr / t_u64
        rat_h16 = t_u64 / t_h16
        shape_res["u64_vs_gsr64_speedup_x"] = _nz(sp_gsr, 4)
        shape_res["u64_vs_block_h16_latency_ratio"] = _nz(rat_h16, 4)
        speedups_vs_gsr.append(sp_gsr)
        ratios_vs_h16.append(rat_h16)
        shapes_out[slug] = shape_res
        del x, out_buf
        torch.cuda.empty_cache()

    return {
        "parity": parity,
        "shapes": shapes_out,
        "geomean_u64_vs_gsr64_speedup_x": _nz(_geomean(speedups_vs_gsr), 4),
        "max_u64_vs_block_h16_latency_ratio": _nz(max(ratios_vs_h16), 4),
    }


# =============================================================================
# Section 7: Arm D — Real Inkling-2-Mini mxfp8 Row-0 / K=1152 & Steady-Window NVML
# =============================================================================


class _EagerWarnCounter(logging.Handler):
    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.messages: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if "eager path" in msg or "K=1152" in msg:
            self.messages.append(msg)


def run_arm_d_mxfp8_and_steady_nvml(halo_dir: str, device: Any) -> dict[str, Any]:
    """Close wc-opti R03 backlog: 8/8 real mxfp8 row-0 audits, 6/6 R5 faults, K=1152 & 24L steady NVML."""
    import torch
    import halo.kernels.lowp.dequant_triton as dq_mod
    import halo.kernels.lowp.frozen_bank as fb_mod
    from modal_round3_h200_suite import _find_cached_snapshot, _load_real_inkling2_banks
    from wc_opti.frozen_bank_cache import BankCacheKey
    from wc_opti.frozen_bank_k128 import dequantize_bank_k128, supports_fused_dequant_k128
    from wc_opti.frozen_bank_v2 import TwoTierFrozenBankCache
    from wc_opti.quant_row0_audit import audit_nvfp4_bank_row0, audit_quant_linear_row0

    t0 = time.monotonic()
    snap_dir = _find_cached_snapshot("models--thinkingmachines--Inkling-2-Mini")
    require(snap_dir is not None, "INKLING_MISSING", "Inkling-2-Mini snapshot missing from /vol/hf/hub")

    real_banks = _load_real_inkling2_banks(snap_dir, device, list(range(24)))
    packed_gib = round(torch.cuda.memory_allocated(device) / (1024.0 ** 3), 3)

    mxfp8_keys = sorted((l, k) for (l, k), b in real_banks.items() if b.quant_format == "mxfp8")
    nvfp4_keys = sorted((l, k) for (l, k), b in real_banks.items() if b.quant_format == "nvfp4")
    require(len(mxfp8_keys) == 8, "BAD_MXFP8_COUNT", f"Expected 8 mxfp8 banks, found {len(mxfp8_keys)}")

    # 1. Audit ALL 8 real mxfp8 banks (4 dn:K=1152 + 4 gu:K=2304): 8-expert CPU ref + 128-expert GPU torch.equal.
    mxfp8_audits: dict[str, Any] = {}
    for layer_idx, kind in mxfp8_keys:
        bank = real_banks[(layer_idx, kind)]
        tile_k = 128 if bank.in_features % 256 != 0 else 256
        d8, s8 = bank.data[:8].contiguous(), bank.scales[:8].contiguous()
        res = audit_nvfp4_bank_row0(
            d8, s8, None, dequantize_bank_k128, quant_format="mxfp8", tile_k=tile_k, atol=0.0, rtol=0.0, seed=2026
        )
        orig_sup, orig_dq = fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton
        fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = dq_mod.supports_fused_dequant, dq_mod.dequantize_bank_triton
        try:
            w_stock = bank.dequantize_linear()
        finally:
            fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = orig_sup, orig_dq
        w_k128 = dequantize_bank_k128(bank.data, bank.scales, None, "mxfp8")
        full_eq = bool(torch.equal(w_stock, w_k128))
        full_max_abs = float((w_stock.float() - w_k128.float()).abs().max().item())
        del w_stock, w_k128, d8, s8
        mxfp8_audits[f"layer{layer_idx}_{kind}_k{bank.in_features}"] = {
            "layer": int(layer_idx),
            "kind": kind,
            "shape": [int(bank.num_experts), int(bank.out_features), int(bank.in_features)],
            "quant_format": "mxfp8",
            "tile_k": int(tile_k),
            "passed": bool(res.passed),
            "bitwise_deterministic": bool(res.bitwise_deterministic),
            "row0_batch_invariant": bool(res.row0_batch_invariant),
            "row0_singleton_invariant": bool(res.row0_singleton_invariant),
            "all_finite": bool(res.all_finite),
            "row0_ref_max_abs": float(res.row0_ref_max_abs),
            "boundary_tile_max_abs": float(res.boundary_tile_max_abs),
            "failure_codes": list(res.failure_codes),
            "full_128e_bit_exact_vs_stock_halo": full_eq,
            "full_128e_max_abs_vs_stock_halo": _nz(full_max_abs, 8),
        }

    # 2. Live GPU R5 fault-injection controls (6/6) on a real mxfp8 K=1152 bank.
    mx_dn_key = next((l, k) for (l, k) in mxfp8_keys if k == "dn")
    mx_gu_key = next((l, k) for (l, k) in mxfp8_keys if k == "gu")
    mx_dn = real_banks[mx_dn_key]
    mx_gu = real_banks[mx_gu_key]
    d4, s4 = mx_dn.data[:4].contiguous(), mx_dn.scales[:4].contiguous()
    w_ref4 = dequantize_bank_k128(d4, s4, None, "mxfp8")
    ref_lin = lambda x: torch.matmul(x, w_ref4[0].transpose(0, 1))

    def _f_r0_scale(d, s, g, fmt):
        w = dequantize_bank_k128(d, s, g, fmt).clone()
        w[1, 0, :] = (w[1, 0, :].float() * 1.25).to(w.dtype)
        return w

    def _f_boundary(d, s, g, fmt):
        w = dequantize_bank_k128(d, s, g, fmt).clone()
        w[0, 1, -16:] = (w[0, 1, -16:].float() + 0.5).to(w.dtype)
        return w

    f1 = audit_nvfp4_bank_row0(d4, s4, None, _f_r0_scale, quant_format="mxfp8", tile_k=128)
    f2 = audit_nvfp4_bank_row0(d4, s4, None, _f_boundary, quant_format="mxfp8", tile_k=128)
    f3 = audit_quant_linear_row0(lambda x: ref_lin(x) + x.mean() * 0.25, in_features=1152, ref_linear_fn=ref_lin, tile_k=128, dtype=torch.bfloat16, device=device)
    f4 = audit_quant_linear_row0(lambda x: ref_lin(x) + (0.25 if x.shape[0] == 1 else 0.0), in_features=1152, ref_linear_fn=ref_lin, tile_k=128, dtype=torch.bfloat16, device=device)
    _ctr = {"n": 0}
    def _f_nondet(x):
        _ctr["n"] += 1
        return ref_lin(x) + (0.5 if _ctr["n"] % 2 == 0 else 0.0)
    f5 = audit_quant_linear_row0(_f_nondet, in_features=1152, ref_linear_fn=ref_lin, tile_k=128, dtype=torch.bfloat16, device=device)
    def _f_nan(x):
        y = ref_lin(x).clone()
        y[0, 0] = float("nan")
        return y
    f6 = audit_quant_linear_row0(_f_nan, in_features=1152, ref_linear_fn=ref_lin, tile_k=128, dtype=torch.bfloat16, device=device)

    r5_mxfp8: dict[str, Any] = {}
    for name, res, expected in (
        ("row0_scale_corrupt", f1, "ROW0_SCALE_PARITY_FAIL"),
        ("boundary_tile_corrupt", f2, "BOUNDARY_TILE_PARITY_FAIL"),
        ("row0_batch_drift", f3, "ROW0_BATCH_DRIFT"),
        ("row0_singleton_drift", f4, "ROW0_SINGLETON_DRIFT"),
        ("non_deterministic", f5, "NON_DETERMINISTIC"),
        ("non_finite_output", f6, "NON_FINITE_OUTPUT"),
    ):
        r5_mxfp8[name] = {"caught": bool((not res.passed) and (expected in res.failure_codes)), "codes": list(res.failure_codes)}
    del w_ref4, d4, s4
    torch.cuda.empty_cache()

    # 3. Single-bank mxfp8 K=1152 dequant benchmark: Stock eager vs frozen_bank_k128 Triton (+ steady NVML!).
    # Note: BF16 dequantized output write-only bytes = E * O * I * 2 (2 B/elem, excluding packed FP8 + E8M0 scale reads),
    # distinct from Arm A's 4 B/elem read+write rotation bandwidth.
    fb_logger = logging.getLogger("halo.kernels.lowp.frozen_bank")
    dn_out_bytes = int(mx_dn.num_experts) * int(mx_dn.out_features) * int(mx_dn.in_features) * 2
    gu_out_bytes = int(mx_gu.num_experts) * int(mx_gu.out_features) * int(mx_gu.in_features) * 2

    orig_sup, orig_dq = fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton
    fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = dq_mod.supports_fused_dequant, dq_mod.dequantize_bank_triton
    warn_stock = _EagerWarnCounter()
    fb_mod._eager_cuda_banks_warned.clear()
    fb_logger.addHandler(warn_stock)
    try:
        stock_k1152 = _bench_gpu_kernel_steady(
            lambda: mx_dn.dequantize_linear(), bytes_per_call=dn_out_bytes, warmup=3, timing_iters=15, steady_target_s=2.2
        )
    finally:
        fb_logger.removeHandler(warn_stock)

    fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = supports_fused_dequant_k128, dequantize_bank_k128
    warn_k128 = _EagerWarnCounter()
    fb_mod._eager_cuda_banks_warned.clear()
    fb_logger.addHandler(warn_k128)
    try:
        triton_k1152 = _bench_gpu_kernel_steady(
            lambda: mx_dn.dequantize_linear(), bytes_per_call=dn_out_bytes, warmup=5, timing_iters=25, steady_target_s=2.2
        )
        triton_k2304 = _bench_gpu_kernel_steady(
            lambda: mx_gu.dequantize_linear(), bytes_per_call=gu_out_bytes, warmup=5, timing_iters=25, steady_target_s=2.2
        )
    finally:
        fb_logger.removeHandler(warn_k128)
        fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = orig_sup, orig_dq

    # Exact bit-equality verification on K=1152 mxfp8 bank.
    w_s = mx_dn.dequantize_linear()
    w_k = dequantize_bank_k128(mx_dn.data, mx_dn.scales, None, "mxfp8")
    k1152_bit_exact = bool(torch.equal(w_s, w_k))
    del w_s, w_k
    torch.cuda.empty_cache()

    # 4. Real 24L mixed NVFP4+MXFP8 lifecycle with FRESH independent cache instances & >=2.2s steady NVML!
    # Exact Inkling-2-Mini 3x-looped schedule: L0..5 + 3*(L6..17) + L18..23 = 48 layer executions x 2 banks x 3 phases = 288 calls.
    exec_seq = list(range(0, 6)) + list(range(6, 18)) * 3 + list(range(18, 24))
    loop_layers = set(range(6, 18))
    bank_keys = {
        (l_i, kind): BankCacheKey(f"L{l_i}.{kind}", f"real_{l_i}_{kind}", real_banks[(l_i, kind)].quant_format, "bf16", True)
        for l_i in range(24) for kind in ("gu", "dn")
    }

    def _one_24l_pass(use_k128: bool, cache: TwoTierFrozenBankCache | None) -> int:
        if use_k128:
            fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = supports_fused_dequant_k128, dequantize_bank_k128
        else:
            fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = dq_mod.supports_fused_dequant, dq_mod.dequantize_bank_triton
        actual_dq = 0

        def _fetch(l_i: int, kind: str, phase: str) -> Any:
            nonlocal actual_dq
            b = real_banks[(l_i, kind)]
            def _do() -> Any:
                nonlocal actual_dq
                actual_dq += 1
                return b.dequantize_linear().to(torch.bfloat16).transpose(1, 2)
            if cache is None:
                return _do()
            return cache.get_or_dequant(bank_keys[(l_i, kind)], _do, phase=phase, loop_multiplicity=3 if l_i in loop_layers else 1)

        with torch.no_grad():
            for l_i in exec_seq:
                _ = _fetch(l_i, "gu", "fwd")
                _ = _fetch(l_i, "dn", "fwd")
            for l_i in reversed(exec_seq):
                _ = _fetch(l_i, "gu", "recompute")
                _ = _fetch(l_i, "dn", "recompute")
                _ = _fetch(l_i, "dn", "bwd")
                _ = _fetch(l_i, "gu", "bwd")
                if cache is not None:
                    cache.end_layer_backward()
        return actual_dq

    def _bench_24l(mode: str, use_k128: bool, cache_bytes: int | None) -> dict[str, Any]:
        cache = None if cache_bytes is None else TwoTierFrozenBankCache(tier1_budget_bytes=cache_bytes, tier0_slots=2)
        if cache is not None:
            # Warm 1 full step so Tier-1 Kirchhoff steady state is populated, then snapshot per-pass deltas!
            _one_24l_pass(use_k128, cache)
            torch.cuda.synchronize()
        st0 = None if cache is None else (cache.stats.tier1_hits, cache.stats.tier0_hits, cache.stats.misses, cache.stats.tier1_evictions)
        actual_per_pass_ref = _one_24l_pass(use_k128, cache)
        torch.cuda.synchronize()
        st1 = None if cache is None else (cache.stats.tier1_hits, cache.stats.tier0_hits, cache.stats.misses, cache.stats.tier1_evictions)
        if cache is not None:
            cache.verify_kirchhoff_invariants(require_zero_boundary=True)

        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        times: list[float] = []
        n_time = 2 if not use_k128 else 5
        for _ in range(n_time):
            ev0.record()
            _one_24l_pass(use_k128, cache)
            ev1.record()
            torch.cuda.synchronize()
            times.append(float(ev0.elapsed_time(ev1)))
        med_ms = statistics.median(times)

        nvml = SteadyNvmlMonitor(device_index=0, poll_hz=20.0)
        torch.cuda.synchronize()
        nvml.start()
        t_s0 = time.monotonic()
        n_passes = 0
        while (time.monotonic() - t_s0) < 2.2 or n_passes < 1:
            _one_24l_pass(use_k128, cache)
            torch.cuda.synchronize()
            n_passes += 1
        nv_rep = nvml.stop(steps=n_passes, total_tokens=8192 * n_passes)

        res_d: dict[str, Any] = {
            "mode": mode,
            "dequant_wall_ms": _nz(med_ms, 3),
            "actual_dequants_per_pass": int(actual_per_pass_ref),
            "total_calls_per_pass": 288,
            "steady_passes": int(n_passes),
            "nvml_steady": nv_rep,
        }
        if cache is not None and st0 is not None and st1 is not None:
            cache.verify_kirchhoff_invariants(require_zero_boundary=True)
            res_d["per_pass_cache_deltas"] = {
                "tier1_hits": int(st1[0] - st0[0]),
                "tier0_hits": int(st1[1] - st0[1]),
                "misses": int(st1[2] - st0[2]),
                "evictions": int(st1[3] - st0[3]),
                "max_inter_layer_tier0_bytes": int(cache.stats.max_inter_layer_tier0_bytes),
            }
        del cache
        torch.cuda.empty_cache()
        return res_d

    try:
        l24_stock = _bench_24l("stock_uncached_k256_eager", False, None)
        l24_k128 = _bench_24l("uncached_k128_only", True, None)
        l24_steady = _bench_24l("p2a_kirchhoff_24g_k128_steady", True, 24 * 1024**3)
    finally:
        fb_mod.supports_fused_dequant, fb_mod.dequantize_bank_triton = orig_sup, orig_dq

    base_ms = l24_stock["dequant_wall_ms"]
    for entry in (l24_stock, l24_k128, l24_steady):
        entry["speedup_vs_stock_x"] = _nz(base_ms / max(entry["dequant_wall_ms"], 1e-6), 3)

    # Full VRAM teardown of Inkling-2-Mini banks (explicitly clear closures holding tensor refs)!
    real_banks.clear()
    del real_banks, mx_dn, mx_gu, _bench_24l, _one_24l_pass, ref_lin, _f_r0_scale, _f_boundary, _f_nondet, _f_nan
    gc.collect()
    torch.cuda.empty_cache()
    teardown_bytes = int(torch.cuda.memory_allocated(device))

    return {
        "checkpoint": "thinkingmachines/Inkling-2-Mini",
        "packed_24l_gib": packed_gib,
        "nvfp4_bank_count": len(nvfp4_keys),
        "mxfp8_bank_count": len(mxfp8_keys),
        "mxfp8_row0_audits": mxfp8_audits,
        "mxfp8_r5_fault_injection_gpu": {
            "total_faults": len(r5_mxfp8),
            "caught_count": sum(1 for v in r5_mxfp8.values() if v["caught"]),
            "faults": r5_mxfp8,
        },
        "mxfp8_k1152_single_dequant": {
            "bank_key": f"layer{mx_dn_key[0]}_{mx_dn_key[1]}",
            "shape": [128, 2304, 1152],
            "quant_format": "mxfp8",
            "gb_per_s_basis": "bf16_output_write_only_2B_per_elem",
            "bit_exact_delta0": k1152_bit_exact,
            "stock_eager_warnings": len(warn_stock.messages),
            "k128_eager_warnings": len(warn_k128.messages),
            "speedup_x": _nz(stock_k1152["median_ms"] / max(triton_k1152["median_ms"], 1e-6), 3),
            "stock_eager": stock_k1152,
            "k128_triton": triton_k1152,
            "k2304_triton_ref": triton_k2304,
        },
        "full_24l_steady_nvml_lifecycle": {
            "stock_uncached_k256_eager": l24_stock,
            "uncached_k128_only": l24_k128,
            "p2a_kirchhoff_24g_k128_steady": l24_steady,
        },
        "post_teardown_alloc_bytes": teardown_bytes,
        "section_wall_s": _nz(time.monotonic() - t0, 2),
    }


# =============================================================================
# Section 8: Model Loaders (Offline RO Cache) & Arm A/B/C Orchestrator
# =============================================================================


def _find_snapshot_dir(hub_root: Path, cache_slug: str) -> Path:
    snaps_dir = hub_root / cache_slug / "snapshots"
    require(snaps_dir.is_dir(), "MISSING_SNAPSHOT_DIR", f"Missing snapshot dir: {snaps_dir}")
    snaps = sorted(p for p in snaps_dir.iterdir() if p.is_dir())
    require(len(snaps) > 0, "EMPTY_SNAPSHOT_DIR", f"No snapshot found in {snaps_dir}")
    return snaps[-1]


def _extract_26b_weights_via_safetensors(snap_dir: Path, layers: list[int], device: Any) -> dict[tuple[int, str], Any]:
    """Read only the 21 stratified BF16 weight tensors for Gemma-4-26B-A4B-it in <3s via safetensors."""
    from safetensors import safe_open

    index_path = snap_dir / "model.safetensors.index.json"
    require(index_path.is_file(), "MISSING_ST_INDEX", f"Missing {index_path}")
    weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]

    layer_set = set(layers)
    proj_pat = re.compile(
        r"layers\.(\d+)\.(?:self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))\.weight$"
    )
    wanted: dict[tuple[int, str], str] = {}
    for k_name in weight_map:
        if any(bad in k_name for bad in ("vision", "audio", "multi_modal", "embed")):
            continue
        m = proj_pat.search(k_name)
        if m:
            l_i, p_name = int(m.group(1)), m.group(2) or m.group(3)
            if l_i in layer_set and (l_i, p_name) not in wanted:
                wanted[(l_i, p_name)] = k_name

    # Open each needed shard once.
    handles: dict[str, Any] = {}
    tensors: dict[tuple[int, str], Any] = {}
    try:
        for (l_i, p_name), full_key in sorted(wanted.items()):
            shard = weight_map[full_key]
            if shard not in handles:
                handles[shard] = safe_open(str(snap_dir / shard), framework="pt", device=str(device))
            tensors[(l_i, p_name)] = handles[shard].get_tensor(full_key).contiguous()
    finally:
        handles.clear()
    return tensors


def _sample_arm_b_blocks(
    weights_by_key: dict[tuple[int, str], Any],
    layers: list[int],
    total_blocks: int = 32768,
) -> Any:
    """Deterministically sample exact `total_blocks` stratified 16-blocks in FP64 across 12 projections."""
    import torch

    keys = [(l_i, p_name) for l_i in layers for p_name in ARM_BC_PROJECTIONS]
    n_keys = len(keys)
    base_n = total_blocks // n_keys
    rem = total_blocks % n_keys
    chunks: list[Any] = []
    for idx, key in enumerate(keys):
        n_take = base_n + (1 if idx < rem else 0)
        w = weights_by_key[key]
        flat16 = w.reshape(-1, 16)
        n_avail = int(flat16.shape[0])
        require(n_avail >= n_take, "ARM_B_TOO_FEW_BLOCKS", f"{key} has {n_avail} < {n_take} 16-blocks")
        # Deterministic evenly-spaced strided indices across the entire matrix.
        sel = torch.linspace(0, n_avail - 1, steps=n_take, dtype=torch.long, device=w.device)
        chunks.append(flat16[sel].to(torch.float64))
    out = torch.cat(chunks, dim=0)
    require(int(out.shape[0]) == total_blocks, "ARM_B_BAD_TOTAL", f"Expected {total_blocks}, got {out.shape[0]}")
    return out


def _summarize_arm_a_model(per_matrix: dict[str, Any]) -> dict[str, Any]:
    """Compute exact per-model mean metrics across all matrices for each operator x quantizer."""
    out: dict[str, Any] = {}
    mat_keys = sorted(per_matrix.keys())
    require(len(mat_keys) > 0, "EMPTY_ARM_A", "No matrices in Arm A model")
    for op_name in ARM_A_OPERATORS:
        cr_vals = [per_matrix[mk]["operators"][op_name]["cr_peak"] for mk in mat_keys]
        ku_vals = [per_matrix[mk]["operators"][op_name]["kurtosis"] for mk in mat_keys]
        q_sum: dict[str, Any] = {}
        for qname in ARM_A_QUANTIZERS:
            sq = [per_matrix[mk]["operators"][op_name]["quantizers"][qname]["sqnr_db"] for mk in mat_keys]
            rf = [per_matrix[mk]["operators"][op_name]["quantizers"][qname]["rel_frob_err"] for mk in mat_keys]
            cd = [per_matrix[mk]["operators"][op_name]["quantizers"][qname]["cov_spectral_drift"] for mk in mat_keys]
            q_sum[qname] = {
                "mean_sqnr_db": _nz(statistics.mean(sq), 6),
                "mean_rel_frob_err": _nz(statistics.mean(rf), 6),
                "mean_cov_spectral_drift": _nz(statistics.mean(cd), 6),
            }
        out[op_name] = {
            "mean_cr_peak": _nz(statistics.mean(cr_vals), 6),
            "mean_kurtosis": _nz(statistics.mean(ku_vals), 6),
            "quantizers": q_sum,
        }
    return out


def _summarize_arm_c_model(per_proj: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    pkeys = sorted(per_proj.keys())
    require(len(pkeys) > 0, "EMPTY_ARM_C", "No projections in Arm C model")
    for mname in ARM_C_METHODS:
        out[mname] = {}
        for qname in ARM_C_QUANTIZERS:
            l2s = [per_proj[pk]["methods"][mname][qname]["rel_out_l2"] for pk in pkeys]
            sqs = [per_proj[pk]["methods"][mname][qname]["out_sqnr_db"] for pk in pkeys]
            out[mname][qname] = {
                "mean_rel_out_l2": _nz(statistics.mean(l2s), 6),
                "mean_out_sqnr_db": _nz(statistics.mean(sqs), 6),
            }
    return out


def _run_full_model_arms_abc(
    mk: str,
    spec: dict[str, Any],
    snap_dir: Path,
    ops_gpu: dict[str, tuple[Any, Any]],
    ops_bf16: dict[str, tuple[Any, Any]],
    device: Any,
) -> tuple[dict[str, Any], dict[str, Any] | None, dict[str, Any] | None]:
    """Run Arm A (+ Arm B + Arm C when enabled) for one frontier model inside isolated scope."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_m0 = time.monotonic()
    layers: list[int] = spec["layers"]
    has_bos = bool(spec["has_bos"])
    bos_id = spec["bos_token_id"]

    # For 26B-A4B (Arm A only), read only the 21 stratified BF16 tensors directly via safetensors!
    if not spec["arm_b"] and not spec["arm_c"]:
        w_map = _extract_26b_weights_via_safetensors(snap_dir, layers, device)
        require(len(w_map) == len(layers) * len(ARM_A_PROJECTIONS),
                "MISSING_26B_PROJS", f"Expected {len(layers)*len(ARM_A_PROJECTIONS)}, got {len(w_map)}: {sorted(w_map)}")
        per_mat: dict[str, Any] = {}
        for idx, (l_i, p_name) in enumerate(sorted(w_map.keys())):
            key_str = f"L{l_i}_{p_name}"
            per_mat[key_str] = eval_weight_matrix_arm_a(w_map[(l_i, p_name)], ops_gpu, perm_seed=2026400 + idx)
        rt_mid = eval_bf16_weight_roundtrip(w_map[(layers[1], "q_proj")], ops_bf16)
        w_map.clear()
        gc.collect()
        torch.cuda.empty_cache()
        arm_a_res = {
            "hf_id": spec["hf_id"],
            "layers": layers,
            "matrix_count": len(per_mat),
            "bf16_mid_q_proj_roundtrip": rt_mid,
            "summary": _summarize_arm_a_model(per_mat),
            "matrices": per_mat,
            "post_teardown_alloc_bytes": int(torch.cuda.memory_allocated(device)),
            "wall_s": _nz(time.monotonic() - t_m0, 2),
        }
        return arm_a_res, None, None

    # Full model load for Qwen3-14B & Gemma-4-31B-it (Arm A + Arm B + Arm C).
    tok = AutoTokenizer.from_pretrained(str(snap_dir), local_files_only=True, use_fast=True)
    load_kwargs: dict[str, Any] = {"dtype": torch.bfloat16, "local_files_only": True}
    try:
        import accelerate  # noqa: F401
        load_kwargs["device_map"] = "cuda:0"
    except ImportError:
        pass
    model = AutoModelForCausalLM.from_pretrained(str(snap_dir), **load_kwargs)
    if "device_map" not in load_kwargs:
        model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    backbone = model.model.language_model if hasattr(model.model, "language_model") else model.model
    print(f"[r4] loaded {mk} in {time.monotonic()-t_m0:.1f}s | vram={torch.cuda.memory_allocated(device)/1e9:.2f}GB", flush=True)

    # Collect target nn.Linear modules for Arm A/B/C.
    w_map_full: dict[tuple[int, str], Any] = {}
    arm_c_mods: dict[tuple[int, str], Any] = {}
    for l_i in layers:
        lay = backbone.layers[l_i]
        for p_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            mod = getattr(lay.self_attn, p_name, None)
            require(mod is not None, "MISSING_ATTN_PROJ", f"{mk} L{l_i} missing {p_name}")
            w_map_full[(l_i, p_name)] = mod.weight.detach()
            if p_name in ARM_BC_PROJECTIONS:
                arm_c_mods[(l_i, p_name)] = mod
        for p_name in ("gate_proj", "up_proj", "down_proj"):
            mod = getattr(lay.mlp, p_name, None)
            require(mod is not None, "MISSING_MLP_PROJ", f"{mk} L{l_i} missing {p_name}")
            w_map_full[(l_i, p_name)] = mod.weight.detach()
            if p_name in ARM_BC_PROJECTIONS:
                arm_c_mods[(l_i, p_name)] = mod

    # Arm A on all 21 real weight matrices.
    per_mat_a: dict[str, Any] = {}
    seed_off = 2026100 if mk == "qwen3_14b" else 2026300
    for idx, (l_i, p_name) in enumerate(sorted(w_map_full.keys())):
        per_mat_a[f"L{l_i}_{p_name}"] = eval_weight_matrix_arm_a(
            w_map_full[(l_i, p_name)], ops_gpu, perm_seed=seed_off + idx
        )
    rt_mid = eval_bf16_weight_roundtrip(w_map_full[(layers[1], "q_proj")], ops_bf16)

    # Arm B on 32,768 deterministic stratified 16-blocks in exact FP64.
    blocks_b = _sample_arm_b_blocks(w_map_full, layers, total_blocks=32768)
    arm_b_res = eval_arm_b_model(blocks_b, c_rate=4.0)
    del blocks_b
    torch.cuda.empty_cache()

    # Arm C: Real BF16 forward pass on strictly disjoint Cal (16 x 128) & Test (8 x 128) prompts.
    def _encode_fixed(prompts: tuple[tuple[str, str], ...], content_len: int = 128) -> list[list[int]]:
        seqs: list[list[int]] = []
        for topic, text in prompts:
            full_text = _full_prompt_text(topic, text)
            ids = [int(x) for x in tok.encode(full_text, add_special_tokens=False)]
            require(len(ids) >= content_len, "PROMPT_TOO_SHORT", f"{mk} {topic}: {len(ids)} < {content_len}")
            ids = ids[:content_len]
            if has_bos:
                require(bos_id is not None, "MISSING_BOS_ID", f"{mk} missing bos_token_id")
                ids = [int(bos_id)] + ids
            seqs.append(ids)
        return seqs

    cal_seqs = _encode_fixed(_CAL_TOPICS, 128)
    test_seqs = _encode_fixed(_TEST_TOPICS, 128)

    def _capture_pre_inputs(seqs: list[list[int]], batch_size: int = 4) -> dict[tuple[int, str], Any]:
        bufs: dict[tuple[int, str], list[Any]] = {k: [] for k in arm_c_mods}
        hooks = []

        def _make_pre(key: tuple[int, str]) -> Any:
            def _pre(_mod: Any, inp: tuple[Any, ...]) -> None:
                x = inp[0].detach()
                if x.ndim == 3 and has_bos:
                    x = x[:, 1:, :]
                bufs[key].append(x.reshape(-1, x.shape[-1]).to(dtype=torch.float32, device="cpu"))
            return _pre

        for key, mod in arm_c_mods.items():
            hooks.append(mod.register_forward_pre_hook(_make_pre(key)))
        try:
            with torch.no_grad():
                for start in range(0, len(seqs), batch_size):
                    t_in = torch.tensor(seqs[start : start + batch_size], dtype=torch.long, device=device)
                    backbone(input_ids=t_in, use_cache=False)
        finally:
            for hk in hooks:
                hk.remove()
        return {k: torch.cat(v, dim=0) for k, v in bufs.items()}

    cal_acts = _capture_pre_inputs(cal_seqs, batch_size=4)
    test_acts = _capture_pre_inputs(test_seqs, batch_size=4)

    per_proj_c: dict[str, Any] = {}
    for idx, key in enumerate(sorted(arm_c_mods.keys())):
        l_i, p_name = key
        per_proj_c[f"L{l_i}_{p_name}"] = eval_arm_c_projection(
            w_map_full[key], cal_acts[key], test_acts[key], ops_gpu, shuffle_seed=seed_off + 500 + idx
        )

    # Full GPU teardown BEFORE returning!
    cal_acts.clear()
    test_acts.clear()
    w_map_full.clear()
    arm_c_mods.clear()
    del backbone, model, tok
    gc.collect()
    torch.cuda.empty_cache()
    teardown_bytes = int(torch.cuda.memory_allocated(device))

    arm_a_res = {
        "hf_id": spec["hf_id"],
        "layers": layers,
        "matrix_count": len(per_mat_a),
        "bf16_mid_q_proj_roundtrip": rt_mid,
        "summary": _summarize_arm_a_model(per_mat_a),
        "matrices": per_mat_a,
        "post_teardown_alloc_bytes": teardown_bytes,
        "wall_s": _nz(time.monotonic() - t_m0, 2),
    }
    arm_c_res = {
        "hf_id": spec["hf_id"],
        "layers": layers,
        "bos_token_id": bos_id,
        "n_cal_prompts": len(_CAL_TOPICS),
        "n_test_prompts": len(_TEST_TOPICS),
        "n_cal_tokens": len(_CAL_TOPICS) * 128,
        "n_test_tokens": len(_TEST_TOPICS) * 128,
        "projection_count": len(per_proj_c),
        "summary": _summarize_arm_c_model(per_proj_c),
        "projections": per_proj_c,
    }
    return arm_a_res, arm_b_res, arm_c_res


# =============================================================================
# Section 9: Preregistered Kill-Gate Evaluator (G1..G7, Zero Waivers)
# =============================================================================


def evaluate_kill_gates(payload: dict[str, Any]) -> dict[str, Any]:
    """Evaluate preregistered kill gates G1..G7 strictly from raw payload metrics."""
    arm_a = payload["arm_a"]
    arm_b = payload["arm_b"]
    arm_c = payload["arm_c"]
    arm_d = payload["arm_d"]
    meta = payload["meta"]

    # G1: U_64 vs Identity / Block-H4 / Block-H16 / Had.16.3 across 3 models.
    ortho = arm_a["bf16_matrix_ortho_errors"]
    g1_checks: list[bool] = [ortho["u64"] == 0.0]
    for mk in ("qwen3_14b", "gemma4_26b_a4b", "gemma4_31b"):
        sm = arm_a["models"][mk]["summary"]
        for qn in ("int4_g64", "nvfp4_g64"):
            u_sq = sm["u64"]["quantizers"][qn]["mean_sqnr_db"]
            for base in ("identity", "block_h4", "block_h16", "had163"):
                g1_checks.append(u_sq > sm[base]["quantizers"][qn]["mean_sqnr_db"])
            g1_checks.append(
                sm["u64"]["quantizers"][qn]["mean_cov_spectral_drift"]
                < sm["identity"]["quantizers"][qn]["mean_cov_spectral_drift"]
            )
        for base in ("identity", "block_h4", "block_h16", "had163"):
            g1_checks.append(sm["u64"]["mean_cr_peak"] < sm[base]["mean_cr_peak"])
        g1_checks.append(
            sm["u64"]["quantizers"]["nvfp4_g16"]["mean_sqnr_db"]
            >= sm["identity"]["quantizers"]["nvfp4_g16"]["mean_sqnr_db"]
        )
    g1_pass = all(g1_checks)

    # G2: BF16 exact ortho + R5 U_64_wrong_inv collapse >= 15.0 dB (and < 5.0 dB) + shuffled null present.
    g2_checks: list[bool] = [
        all(ortho[k] == 0.0 for k in ("identity", "block_h4", "block_h16", "block_h64", "had163", "u64")),
        ortho["gsr64"] > 1e-3,
    ]
    for mk in ("qwen3_14b", "gemma4_26b_a4b", "gemma4_31b"):
        sm = arm_a["models"][mk]["summary"]
        g2_checks.append(arm_a["models"][mk]["matrix_count"] == 21)
        for qn in ARM_A_QUANTIZERS:
            u_sq = sm["u64"]["quantizers"][qn]["mean_sqnr_db"]
            bad_sq = sm["u64_wrong_inv_r5"]["quantizers"][qn]["mean_sqnr_db"]
            g2_checks.append((u_sq - bad_sq) >= 15.0 and bad_sq < 5.0)
            g2_checks.append(math.isfinite(sm["u64_shuffled_null"]["quantizers"][qn]["mean_sqnr_db"]))
    g2_pass = all(g2_checks)

    # G3: Fused Kronecker Triton U_64 parity & real H200 throughput.
    kb = arm_a["h200_kernel_benchmarks"]
    kp = kb["parity"]
    g3_pass = bool(
        kp["all_finite"]
        and kp["triton_vs_dense_bf16_max_abs"] <= 2e-2
        and kp["triton_vs_dense_f32_max_abs"] <= 1e-5
        and kb["geomean_u64_vs_gsr64_speedup_x"] >= 1.25
        and kb["max_u64_vs_block_h16_latency_ratio"] <= 1.35
        and kb["shapes"]["5376x21504"]["kernels"]["triton_u64_kron"]["gb_per_s"] > 1000.0
    )

    # G4: BW_16^int beats 2Z^16+RM(1,4) by >= 0.030 dB (paired z >= 5.0) & Z^16 by >= 0.70 dB on 2/2 models + 100% membership.
    g4_checks: list[bool] = []
    for mk in ("qwen3_14b", "gemma4_31b"):
        mb = arm_b["models"][mk]
        g4_checks.append(mb["n_blocks"] == 32768)
        g4_checks.append(mb["bw16_gain_over_rm14_db"] >= 0.030)
        g4_checks.append(mb["paired_z_bw16_vs_rm14"] >= 5.0)
        g4_checks.append(mb["bw16_gain_over_z16_db"] >= 0.70)
        for lat in ("bw16_int", "lambda_a_rm14"):
            for side in ("membership_orig", "membership_q16"):
                mm = mb["unclipped_rate_matched"][lat][side]
                g4_checks.append(mm["valid_count"] == mb["n_blocks"])
    g4_pass = all(g4_checks)

    # G5: Exact Q_16 automorphism invariance on BW_16^int vs symmetry breaking on 2Z^16+RM(1,4).
    g5_checks: list[bool] = []
    for mk in ("qwen3_14b", "gemma4_31b"):
        um = arm_b["models"][mk]["unclipped_rate_matched"]
        bw = um["bw16_int"]
        rm = um["lambda_a_rm14"]
        g5_checks.append(
            bw["abs_sqnr_diff_db"] <= 1e-9
            and bw["max_block_rel_err_diff"] <= 1e-9
            and bw["broken_block_fraction_1e6"] == 0.0
        )
        g5_checks.append(
            rm["abs_sqnr_diff_db"] > 1e-6
            and rm["mean_block_rel_err_diff"] >= 1e-3
            and rm["broken_block_fraction_1e6"] >= 0.50
        )
    g5_pass = all(g5_checks)

    # G6: W_white_zca64_opt + U_64 strictly beats U_64, W_white_zca64_opt, Block-H16 on both NVFP4_g16 & g64 on 2/2 models.
    g6_checks: list[bool] = []
    for mk in ("qwen3_14b", "gemma4_31b"):
        sc = arm_c["models"][mk]["summary"]
        for qn in ARM_C_QUANTIZERS:
            cand = sc["w_white_zca64_opt_u64"][qn]["mean_rel_out_l2"]
            for base in ("u64", "w_white_zca64_opt", "block_h16"):
                g6_checks.append(cand < sc[base][qn]["mean_rel_out_l2"])
            if mk == "qwen3_14b":
                h16_l2 = sc["block_h16"][qn]["mean_rel_out_l2"]
                g6_checks.append((h16_l2 - cand) / max(h16_l2, 1e-12) >= 0.05)
            g6_checks.append(sc["w_white_zca64_opt_u64_wrong_inv_r5"][qn]["mean_rel_out_l2"] > 0.50)
            g6_checks.append(
                sc["w_white_diag_shuffled_null"][qn]["mean_rel_out_l2"]
                > sc["w_white_diag_half_u64"][qn]["mean_rel_out_l2"]
            )
    g6_pass = all(g6_checks)

    # G7: 8/8 mxfp8 audits + 6/6 R5 + K=1152 >= 2.5x + steady NVML telemetry_complete + budget/wall cap.
    m_aud = arm_d["mxfp8_row0_audits"]
    g7_checks: list[bool] = [
        len(m_aud) == 8,
        all(
            v["passed"] and v["full_128e_bit_exact_vs_stock_halo"]
            and v["row0_ref_max_abs"] == 0.0 and v["boundary_tile_max_abs"] == 0.0
            for v in m_aud.values()
        ),
        arm_d["mxfp8_r5_fault_injection_gpu"]["caught_count"] == 6,
        arm_d["mxfp8_k1152_single_dequant"]["bit_exact_delta0"] is True,
        arm_d["mxfp8_k1152_single_dequant"]["k128_eager_warnings"] == 0,
        arm_d["mxfp8_k1152_single_dequant"]["stock_eager_warnings"] >= 1,
        arm_d["mxfp8_k1152_single_dequant"]["speedup_x"] >= 2.5,
        meta["estimated_usd"] <= R4_SPEND_CAP_USD,
        meta["gpu_wall_s"] <= float(R4_H200_TIMEOUT_S),
    ]
    # Check ALL steady-window NVML records across Arm D and Arm A kernel benchmarks!
    nvml_records: list[dict[str, Any]] = [
        arm_d["mxfp8_k1152_single_dequant"]["stock_eager"]["nvml"],
        arm_d["mxfp8_k1152_single_dequant"]["k128_triton"]["nvml"],
        arm_d["mxfp8_k1152_single_dequant"]["k2304_triton_ref"]["nvml"],
        arm_d["full_24l_steady_nvml_lifecycle"]["stock_uncached_k256_eager"]["nvml_steady"],
        arm_d["full_24l_steady_nvml_lifecycle"]["uncached_k128_only"]["nvml_steady"],
        arm_d["full_24l_steady_nvml_lifecycle"]["p2a_kirchhoff_24g_k128_steady"]["nvml_steady"],
    ]
    for s_entry in kb["shapes"].values():
        for k_entry in s_entry["kernels"].values():
            nvml_records.append(k_entry["nvml"])
    for nv in nvml_records:
        g7_checks.append(
            nv["telemetry_complete"] is True
            and nv["sample_count"] >= 35
            and nv["wall_s"] >= 1.9
            and nv["poll_fail"] == 0
            and nv["thr_fail"] == 0
            and nv["nvml_avg_power_w"] > 50.0
            and nv["disclaimer"] == ENERGY_VARIANCE_DISCLAIMER
        )
    g7_pass = all(g7_checks)

    gates = {
        "G1_arm_a_u64_accuracy_cov": "PROMOTE" if g1_pass else "FALSIFIED",
        "G2_arm_a_ortho_and_r5_wrong_inv": "PROMOTE" if g2_pass else "FALSIFIED",
        "G3_arm_a_h200_triton_speed": "PROMOTE" if g3_pass else "FALSIFIED",
        "G4_arm_b_bw16_lattice_gain": "PROMOTE" if g4_pass else "FALSIFIED",
        "G5_arm_b_q16_automorphism": "PROMOTE" if g5_pass else "FALSIFIED",
        "G6_arm_c_w_white_u64_layer_mse": "PROMOTE" if g6_pass else "FALSIFIED",
        "G7_arm_d_mxfp8_and_steady_nvml": "PROMOTE" if g7_pass else "FALSIFIED",
    }
    promoted = sum(1 for v in gates.values() if v == "PROMOTE")
    return {
        "gates": gates,
        "promoted_count": promoted,
        "total_gates": len(gates),
        "overall_status": "ALL_PROMOTED" if promoted == len(gates) else "MIXED_PARTIAL_FALSIFICATION",
    }


# =============================================================================
# Section 10: Local CPU Selftest (0 Local GPU, CUDA_VISIBLE_DEVICES="")
# =============================================================================


def run_cpu_selftest() -> dict[str, Any]:
    """Exercise all 4 arms mathematically on CPU with realistic synthetic data before any Modal launch."""
    import torch
    from wc_opti.frozen_bank_k128 import dequantize_bank_k128
    from wc_opti.quant_row0_audit import audit_nvfp4_bank_row0, audit_quant_linear_row0

    t0 = time.monotonic()
    dev = torch.device("cpu")
    require(os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "LOCAL_GPU_FORBIDDEN", "Set CUDA_VISIBLE_DEVICES=''")

    # 1. Prompt disjointness & length audit.
    cal_texts = {_full_prompt_text(k, t) for k, t in _CAL_TOPICS}
    test_texts = {_full_prompt_text(k, t) for k, t in _TEST_TOPICS}
    require(len(cal_texts) == 16 and len(test_texts) == 8 and cal_texts.isdisjoint(test_texts),
            "PROMPT_LEAK", "Cal/test prompts not strictly disjoint")
    for name, txt in _CAL_TOPICS + _TEST_TOPICS:
        full_txt = _full_prompt_text(name, txt)
        require(len(full_txt.split()) >= 145, "SHORT_PROMPT", f"{name} has only {len(full_txt.split())} words")

    # 2. Operators + BF16 exact orthogonality.
    ops_np = build_arm_a_operators_np()
    ops_f32 = {k: (torch.from_numpy(a).to(torch.float32), torch.from_numpy(b).to(torch.float32)) for k, (a, b) in ops_np.items()}
    ops_bf16 = {k: (torch.from_numpy(a).to(torch.bfloat16), torch.from_numpy(b).to(torch.bfloat16)) for k, (a, b) in ops_np.items()}
    ortho = bf16_matrix_ortho_errors()
    for k in ("identity", "block_h4", "block_h16", "block_h64", "had163", "u64"):
        require(ortho[k] == 0.0, "BF16_ORTHO_NONZERO", f"{k}: {ortho[k]}")
    require(ortho["gsr64"] > 1e-3, "GSR64_ORTHO_TOO_SMALL", f"gsr64: {ortho['gsr64']}")

    # 3. Arm A selftest on heavy-tailed Student-t weight matrix [128, 256] BF16.
    gen = torch.Generator(device="cpu").manual_seed(20260410)
    w_syn = torch.randn((128, 256), generator=gen, dtype=torch.float32)
    # Inject sparse heavy outliers (mimicking real frontier weight outliers).
    w_syn[:, ::32] *= 8.0
    w_syn_bf16 = w_syn.to(torch.bfloat16)
    res_a = eval_weight_matrix_arm_a(w_syn_bf16, ops_f32, perm_seed=2026401)
    u64_sq = res_a["operators"]["u64"]["quantizers"]["int4_g64"]["sqnr_db"]
    id_sq = res_a["operators"]["identity"]["quantizers"]["int4_g64"]["sqnr_db"]
    bad_sq = res_a["operators"]["u64_wrong_inv_r5"]["quantizers"]["int4_g64"]["sqnr_db"]
    require(u64_sq > id_sq + 2.0, "SELFTEST_ARM_A_FAIL", f"u64={u64_sq} vs id={id_sq}")
    require(u64_sq - bad_sq >= 15.0 and bad_sq < 5.0, "SELFTEST_R5_WRONG_INV_FAIL", f"u64={u64_sq}, bad={bad_sq}")
    rt_a = eval_bf16_weight_roundtrip(w_syn_bf16, ops_bf16)
    require(rt_a["u64"] < 1e-2, "SELFTEST_BF16_RT_FAIL", f"rt={rt_a['u64']}")

    # Verify Kronecker factorization math matches dense U_64 identically!
    h4 = torch.from_numpy(build_walsh_matrix_np(4)).to(torch.float32)
    had163_t = torch.from_numpy(build_had163_matrix_np().T.copy()).to(torch.float32)
    y_dense = (w_syn_bf16.float().reshape(-1, 64) @ ops_f32["u64"][0].T).reshape(128, 256)
    y_kron = torch.matmul(h4, torch.matmul(w_syn_bf16.float().reshape(-1, 4, 16), had163_t)).reshape(128, 256)
    kron_diff = float((y_dense - y_kron).abs().max().item())
    require(kron_diff <= 1e-5, "SELFTEST_KRON_MISMATCH", f"kron_diff={kron_diff}")

    # 4. Arm B selftest on 1,024 BF16-rounded realistic 16-blocks (exact Q_16 invariance + symmetry breaking!).
    w_b = torch.randn((1024, 16), generator=gen, dtype=torch.float32).to(torch.bfloat16).to(torch.float64)
    res_b = eval_arm_b_model(w_b, c_rate=4.0)
    bw = res_b["unclipped_rate_matched"]["bw16_int"]
    rm = res_b["unclipped_rate_matched"]["lambda_a_rm14"]
    require(res_b["bw16_gain_over_rm14_db"] >= 0.030 and res_b["bw16_gain_over_z16_db"] >= 0.70,
            "SELFTEST_BW16_GAIN_FAIL", f"gain_rm14={res_b['bw16_gain_over_rm14_db']}, gain_z16={res_b['bw16_gain_over_z16_db']}")
    require(bw["abs_sqnr_diff_db"] <= 1e-9 and bw["max_block_rel_err_diff"] <= 1e-9 and bw["broken_block_fraction_1e6"] == 0.0,
            "SELFTEST_Q16_INV_FAIL", f"bw={bw}")
    require(rm["mean_block_rel_err_diff"] >= 1e-3 and rm["broken_block_fraction_1e6"] >= 0.50,
            "SELFTEST_Q16_BREAK_FAIL", f"rm={rm}")
    require(bw["membership_orig"]["valid_count"] == 1024 and rm["membership_orig"]["valid_count"] == 1024,
            "SELFTEST_MEMBERSHIP_FAIL", "Bad lattice membership")
    pds = res_b["paired_delta_stats"]
    pds_mean = pds["sum"] / float(pds["n"])
    pds_var = (pds["sum_sq"] - float(pds["n"]) * pds_mean * pds_mean) / float(pds["n"] - 1)
    pds_z = pds_mean / (math.sqrt(pds_var) / math.sqrt(float(pds["n"])))
    require(math.isclose(res_b["paired_z_bw16_vs_rm14"], pds_z, rel_tol=0.0, abs_tol=2e-3),
            "SELFTEST_PAIRED_Z_STATS_FAIL", f"z={res_b['paired_z_bw16_vs_rm14']} vs {pds_z}")
    require(bw["broken_block_count_1e6"] == 0 and rm["broken_block_count_1e6"] >= 512,
            "SELFTEST_BROKEN_CNT_FAIL", f"bw={bw['broken_block_count_1e6']}, rm={rm['broken_block_count_1e6']}")

    # 5. Arm C selftest on anisotropic activations (kappa >> 100) with disjoint cal/test.
    scales_ch = torch.ones(256, dtype=torch.float32)
    scales_ch[1::16] = 12.0
    scales_ch[11::16] = 15.0
    x_cal = torch.randn((512, 256), generator=gen, dtype=torch.float32) * scales_ch
    x_test = torch.randn((256, 256), generator=gen, dtype=torch.float32) * scales_ch
    w_c = (torch.randn((128, 256), generator=gen, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    res_c = eval_arm_c_projection(w_c, x_cal, x_test, ops_f32, shuffle_seed=2026501)
    l2_zopt_u = res_c["methods"]["w_white_zca64_opt_u64"]["nvfp4_g64"]["rel_out_l2"]
    l2_zopt = res_c["methods"]["w_white_zca64_opt"]["nvfp4_g64"]["rel_out_l2"]
    l2_u = res_c["methods"]["u64"]["nvfp4_g64"]["rel_out_l2"]
    l2_h16 = res_c["methods"]["block_h16"]["nvfp4_g64"]["rel_out_l2"]
    l2_bad = res_c["methods"]["w_white_zca64_opt_u64_wrong_inv_r5"]["nvfp4_g64"]["rel_out_l2"]
    require(l2_zopt_u < l2_u and l2_zopt_u < l2_h16 and l2_zopt_u < l2_zopt,
            "SELFTEST_ARM_C_FAIL", f"zopt_u={l2_zopt_u}, zopt={l2_zopt}, u={l2_u}, h16={l2_h16}")
    require(l2_bad > 0.50, "SELFTEST_ARM_C_R5_FAIL", f"bad={l2_bad}")

    # 6. Arm D CPU mxfp8 K=1152 row-0 audit + steady NVML mock test.
    e_n, n_out, k_in = 4, 32, 1152
    mx_data = (torch.randn((e_n, n_out, k_in), generator=gen, dtype=torch.float32) * 2.0).to(torch.float8_e4m3fn)
    mx_scales = torch.randint(120, 134, (e_n, n_out, k_in // 32), generator=gen, dtype=torch.uint8)
    aud_mx = audit_nvfp4_bank_row0(mx_data, mx_scales, None, dequantize_bank_k128, quant_format="mxfp8", tile_k=128, atol=0.0, rtol=0.0)
    require(aud_mx.passed and aud_mx.row0_ref_max_abs == 0.0 and aud_mx.boundary_tile_max_abs == 0.0,
            "SELFTEST_MXFP8_FAIL", f"aud={aud_mx}")
    w_mx_ref = dequantize_bank_k128(mx_data, mx_scales, None, "mxfp8")
    f_nan = audit_quant_linear_row0(
        lambda x: torch.full((x.shape[0], n_out), float("nan"), dtype=torch.bfloat16),
        in_features=k_in, ref_linear_fn=lambda x: torch.matmul(x, w_mx_ref[0].T), tile_k=128, device=dev,
    )
    require((not f_nan.passed) and ("NON_FINITE_OUTPUT" in f_nan.failure_codes), "SELFTEST_MXFP8_R5_FAIL", f"{f_nan}")

    # Mock steady-window NVML (verify >= 35 samples over 2.0s).
    mon = SteadyNvmlMonitor(poll_hz=20.0, mock_power_w=320.0)
    mon.start()
    time.sleep(2.05)
    mon_rep = mon.stop(steps=10, total_tokens=81920, total_gb=100.0)
    require(mon_rep["telemetry_complete"] is True and mon_rep["sample_count"] >= 35,
            "SELFTEST_NVML_FAIL", f"mon={mon_rep}")

    return {
        "selftest_passed": True,
        "wall_s": _nz(time.monotonic() - t0, 2),
        "kron_max_abs_diff": _nz(kron_diff, 8),
        "arm_a_u64_vs_id_int4_db": _nz(u64_sq - id_sq, 4),
        "arm_a_r5_collapse_db": _nz(u64_sq - bad_sq, 4),
        "arm_b_bw16_gain_over_rm14_db": res_b["bw16_gain_over_rm14_db"],
        "arm_b_bw16_q16_diff_db": bw["abs_sqnr_diff_db"],
        "arm_b_rm14_q16_diff_db": rm["abs_sqnr_diff_db"],
        "arm_c_zopt_u64_vs_u64_vs_h16_l2": [_nz(l2_zopt_u, 4), _nz(l2_u, 4), _nz(l2_h16, 4)],
        "arm_d_mxfp8_cpu_k1152_passed": aud_mx.passed,
        "nvml_mock_samples": mon_rep["sample_count"],
    }


# =============================================================================
# Section 11: Live Modal 1x H200 Execution Entrypoint
# =============================================================================


def _run_remote_round4_h200(run_id: str) -> dict[str, Any]:
    import torch
    from modal_opti_bench import _collect_hw_info

    t_global = time.monotonic()
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["TRITON_CACHE_DIR"] = "/vol/triton"

    scale_hub = Path("/cache/hf/hub")
    require(scale_hub.is_dir(), "MISSING_SCALE_CACHE", f"Missing read-only cache dir {scale_hub}")
    halo_dir = Path("/vol/halo-src")
    require(halo_dir.is_dir(), "MISSING_HALO_SRC", f"Missing {halo_dir}")
    for p in (str(halo_dir), "/opt", "/opt/infra"):
        if p not in sys.path:
            sys.path.insert(0, p)

    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    _ = torch.empty((1,), device=device)
    del _
    torch.cuda.reset_peak_memory_stats(device)

    hw = _collect_hw_info()
    print(f"[r4-h200] Start run_id={run_id} | hw={hw}", flush=True)

    # Global 20 Hz NVML monitor for full-run audit (separate from per-benchmark steady windows!).
    ops_np = build_arm_a_operators_np()
    ops_gpu = {
        k: (torch.from_numpy(a).to(device=device, dtype=torch.float32),
            torch.from_numpy(b).to(device=device, dtype=torch.float32))
        for k, (a, b) in ops_np.items()
    }
    ops_bf16 = {
        k: (torch.from_numpy(a).to(device=device, dtype=torch.bfloat16),
            torch.from_numpy(b).to(device=device, dtype=torch.bfloat16))
        for k, (a, b) in ops_np.items()
    }
    ortho_errs = bf16_matrix_ortho_errors()

    # Phase 1: Arm D — Inkling-2-Mini mxfp8 row-0/K=1152 & 24L steady-window NVML backlog closure.
    print("[r4-h200] === Phase 1: Arm D (mxfp8 row-0 / K=1152 / 24L steady NVML) ===", flush=True)
    arm_d = run_arm_d_mxfp8_and_steady_nvml(str(halo_dir), device)
    print(
        f"[r4-h200] Arm D done in {arm_d['section_wall_s']}s | "
        f"mxfp8 K=1152 {arm_d['mxfp8_k1152_single_dequant']['speedup_x']}x | "
        f"R5={arm_d['mxfp8_r5_fault_injection_gpu']['caught_count']}/6 | "
        f"teardown_alloc={arm_d['post_teardown_alloc_bytes']}",
        flush=True,
    )

    # Phase 2: Arm A H200 Rotation Kernel Throughput & Steady-Window NVML.
    print("[r4-h200] === Phase 2: Arm A H200 Kernel Throughput ===", flush=True)
    t_k0 = time.monotonic()
    kernel_bench = run_arm_a_kernel_benchmarks(device)
    kernel_bench["section_wall_s"] = _nz(time.monotonic() - t_k0, 2)
    print(
        f"[r4-h200] Kernels done in {kernel_bench['section_wall_s']}s | "
        f"geomean U_64 vs GSR-64 = {kernel_bench['geomean_u64_vs_gsr64_speedup_x']}x | "
        f"max U_64/H16 = {kernel_bench['max_u64_vs_block_h16_latency_ratio']}x",
        flush=True,
    )

    # Phase 3: Real Frontier 14B / 26B-A4B / 31B Models (Arms A, B, C sequentially with full VRAM teardown!).
    arm_a_models: dict[str, Any] = {}
    arm_b_models: dict[str, Any] = {}
    arm_c_models: dict[str, Any] = {}

    for mk in ("gemma4_26b_a4b", "qwen3_14b", "gemma4_31b"):
        elapsed = time.monotonic() - t_global
        require(elapsed < R4_H200_TIMEOUT_S - 120, "WALL_BUDGET_GUARD", f"Stopping before {mk}: elapsed={elapsed:.1f}s")
        spec = MODEL_SPECS[mk]
        snap_dir = _find_snapshot_dir(scale_hub, spec["cache_slug"])
        print(f"[r4-h200] === Phase 3 ({mk}) snapshot={snap_dir.name} ===", flush=True)
        res_a, res_b, res_c = _run_full_model_arms_abc(mk, spec, snap_dir, ops_gpu, ops_bf16, device)
        arm_a_models[mk] = res_a
        if res_b is not None:
            arm_b_models[mk] = res_b
        if res_c is not None:
            arm_c_models[mk] = res_c
        print(
            f"[r4-h200] {mk} done in {res_a['wall_s']}s | "
            f"U_64 NVFP4_g64={res_a['summary']['u64']['quantizers']['nvfp4_g64']['mean_sqnr_db']} dB | "
            f"teardown_alloc={res_a['post_teardown_alloc_bytes']}",
            flush=True,
        )

    # Clean up small operator buffers and verify final VRAM.
    ops_gpu.clear()
    ops_bf16.clear()
    gc.collect()
    torch.cuda.empty_cache()

    gpu_wall_s = time.monotonic() - t_global
    est_usd = gpu_wall_s * H200_HOURLY_USD / 3600.0
    payload: dict[str, Any] = {
        "schema_version": "wc_opti_round04.v1",
        "run_id": run_id,
        "preregistration_sha256": PREREG_SHA256,
        "halo_pinned_commit": HALO_PINNED_COMMIT,
        "container_image": HOPPER_IMAGE_URI,
        "hardware": hw,
        "meta": {
            "gpu_wall_s": _nz(gpu_wall_s, 3),
            "h200_hourly_usd": H200_HOURLY_USD,
            "estimated_usd": _nz(est_usd, 4),
            "spend_cap_usd": R4_SPEND_CAP_USD,
            "wall_cap_s": R4_H200_TIMEOUT_S,
            "local_gpu_used": False,
            "scale_volume_read_only": True,
            "offline_mode": True,
            "final_gpu_alloc_bytes": int(torch.cuda.memory_allocated(device)),
            "disclaimer": ENERGY_VARIANCE_DISCLAIMER,
        },
        "arm_a": {
            "bf16_matrix_ortho_errors": ortho_errs,
            "h200_kernel_benchmarks": kernel_bench,
            "models": arm_a_models,
        },
        "arm_b": {
            "models": arm_b_models,
        },
        "arm_c": {
            "cal_prompt_count": len(_CAL_TOPICS),
            "test_prompt_count": len(_TEST_TOPICS),
            "cal_prompts_sha256": hashlib.sha256(
                json.dumps([[k, _full_prompt_text(k, t)] for k, t in _CAL_TOPICS]).encode("utf-8")
            ).hexdigest(),
            "test_prompts_sha256": hashlib.sha256(
                json.dumps([[k, _full_prompt_text(k, t)] for k, t in _TEST_TOPICS]).encode("utf-8")
            ).hexdigest(),
            "cal_prompt_item_sha256s": [
                hashlib.sha256(_full_prompt_text(k, t).encode("utf-8")).hexdigest() for k, t in _CAL_TOPICS
            ],
            "test_prompt_item_sha256s": [
                hashlib.sha256(_full_prompt_text(k, t).encode("utf-8")).hexdigest() for k, t in _TEST_TOPICS
            ],
            "models": arm_c_models,
        },
        "arm_d": arm_d,
    }
    payload["kill_gates"] = evaluate_kill_gates(payload)

    out_dir = Path("/vol/runs")
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_path = out_dir / f"{run_id}-modal_raw.json"
    raw_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        f"[r4-h200] COMPLETE in {gpu_wall_s:.2f}s (${est_usd:.4f}) | "
        f"gates={payload['kill_gates']['promoted_count']}/{payload['kill_gates']['total_gates']} "
        f"({payload['kill_gates']['overall_status']})",
        flush=True,
    )
    return payload


try:
    import modal
except ImportError:
    modal = None  # type: ignore[assignment]

if modal is not None:
    _REPO_ROOT = Path(__file__).resolve().parents[1]
    app = modal.App("wc-opti-round4-h200")
    scale_cache_vol = modal.Volume.from_name("wc-spec-scale-cache").read_only()
    opti_cache_vol = modal.Volume.from_name("wc-opti-cache", create_if_missing=True)

    _hopper_img = (
        modal.Image.from_registry(HOPPER_IMAGE_URI)
        .entrypoint([])
        .add_local_dir(str(_REPO_ROOT / "src" / "wc_opti"), remote_path="/opt/wc_opti", copy=False, ignore=["__pycache__", "*.pyc"])
        .add_local_dir(str(_REPO_ROOT / "infra"), remote_path="/opt/infra", copy=False, ignore=["__pycache__", "*.pyc"])
    )

    @app.function(
        image=_hopper_img,
        gpu="H200",
        volumes={"/cache": scale_cache_vol, "/vol": opti_cache_vol},
        timeout=R4_H200_TIMEOUT_S,
    )
    def run_h200_round4(run_id: str) -> dict[str, Any]:
        rep = _run_remote_round4_h200(run_id)
        opti_cache_vol.commit()
        return rep

    @app.local_entrypoint()
    def modal_main(run_id: str = "r4-h200-live", out_json: str = "") -> None:
        t0 = time.monotonic()
        rep = run_h200_round4.remote(run_id=run_id)
        client_wall = round(time.monotonic() - t0, 2)
        rep["meta"]["client_wall_s"] = client_wall
        out_path = Path(out_json) if out_json else (_REPO_ROOT / "experiments" / "round_04_h4had16_bw16_nvfp4" / "modal_raw.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
        print(
            f"[modal-r4] saved {out_path} ({out_path.stat().st_size} B) | "
            f"gpu_wall={rep['meta']['gpu_wall_s']}s client_wall={client_wall}s "
            f"usd=${rep['meta']['estimated_usd']} | "
            f"gates={rep['kill_gates']['gates']}",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Round 04 H200 harness (CPU selftest only locally).")
    parser.add_argument("--cpu-selftest", action="store_true", help="Run full offline CPU selftest (0 GPU).")
    args = parser.parse_args(argv)
    if args.cpu_selftest:
        rep = run_cpu_selftest()
        print(json.dumps(rep, indent=2))
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
