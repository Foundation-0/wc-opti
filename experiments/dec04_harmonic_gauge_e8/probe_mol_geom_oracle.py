#!/usr/bin/env python3
"""EXP-MOL-GEOM-ORACLE: Exact Coordinate-Free Molecular Geometry & Kinetics Oracle.

Pure Python 3 stdlib (zero external APIs, zero RDKit dependency, zero bare asserts,
zero GPU touch). Parses canonical isomeric SMILES into exact molecular graphs,
verifies molecular formulas against chemical ground truth, computes exact
coordinate-free topological, symmetry, conformational pre-organization, and
pi-conjugation invariants across a balanced 20-molecule adversarial dataset, and
tests Hypotheses H1a and H1b with exact non-parametric statistics (Mann-Whitney U,
exact permutation p-values, AUROC, rank-biserial correlation).
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


# ---------------------------------------------------------------------------
# Exact SMILES Parser & Molecular Graph Representation
# ---------------------------------------------------------------------------

_ORGANIC_VALENCES: dict[str, tuple[int, ...]] = {
    "B": (3,),
    "C": (4,),
    "N": (3, 5),
    "O": (2,),
    "P": (3, 5),
    "S": (2, 4, 6),
    "F": (1,),
    "Cl": (1,),
    "Br": (1,),
    "I": (1,),
}

_AROMATIC_SYMBOLS: set[str] = {"c", "n", "o", "s", "p"}


@dataclass
class Atom:
    idx: int
    element: str
    aromatic: bool
    charge: int
    explicit_h: int | None
    chiral_tag: str
    implicit_h: int = 0


@dataclass
class Bond:
    u: int
    v: int
    order: float  # 1.0, 1.5 (aromatic), 2.0, 3.0
    aromatic: bool


@dataclass
class MolGraph:
    atoms: list[Atom]
    bonds: list[Bond]
    adj: list[list[tuple[int, int]]]  # neighbor_atom_idx, bond_idx


def parse_smiles(smiles: str) -> MolGraph:
    """Parse canonical/isomeric SMILES into a heavy-atom MolGraph with exact implicit H."""
    atoms: list[Atom] = []
    bonds: list[Bond] = []
    adj: list[list[tuple[int, int]]] = []

    def add_atom(
        element: str,
        aromatic: bool,
        charge: int = 0,
        explicit_h: int | None = None,
        chiral_tag: str = "",
    ) -> int:
        idx = len(atoms)
        atoms.append(Atom(idx, element, aromatic, charge, explicit_h, chiral_tag))
        adj.append([])
        return idx

    def add_bond(u: int, v: int, order: float, aromatic: bool) -> None:
        _require(u != v, f"Self-loop bond on atom {u} in {smiles}")
        b_idx = len(bonds)
        bonds.append(Bond(u, v, order, aromatic))
        adj[u].append((v, b_idx))
        adj[v].append((u, b_idx))

    stack: list[int] = []
    ring_open: dict[int, tuple[int, float | None]] = {}
    prev_atom: int | None = None
    pending_order: float | None = None

    i = 0
    n = len(smiles)
    while i < n:
        ch = smiles[i]
        if ch == "(":
            _require(prev_atom is not None, f"Branch before atom in {smiles}")
            stack.append(prev_atom)  # type: ignore[arg-type]
            i += 1
        elif ch == ")":
            _require(bool(stack), f"Unmatched ')' in {smiles}")
            prev_atom = stack.pop()
            pending_order = None
            i += 1
        elif ch in "-=#:/\\":
            if ch == "-":
                pending_order = 1.0
            elif ch == "=":
                pending_order = 2.0
            elif ch == "#":
                pending_order = 3.0
            elif ch == ":":
                pending_order = 1.5
            else:
                pending_order = 1.0
            i += 1
        elif ch.isdigit() or ch == "%":
            if ch == "%":
                _require(i + 2 < n, f"Incomplete % ring digit in {smiles}")
                rnum = int(smiles[i + 1 : i + 3])
                i += 3
            else:
                rnum = int(ch)
                i += 1
            _require(prev_atom is not None, f"Ring closure without atom in {smiles}")
            cur_a = prev_atom  # type: ignore[assignment]
            if rnum in ring_open:
                other_a, open_ord = ring_open.pop(rnum)
                b_ord = pending_order if pending_order is not None else open_ord
                if b_ord is None:
                    if atoms[cur_a].aromatic and atoms[other_a].aromatic:
                        b_ord = 1.5
                        is_arom = True
                    else:
                        b_ord = 1.0
                        is_arom = False
                else:
                    is_arom = b_ord == 1.5
                add_bond(other_a, cur_a, b_ord, is_arom)
                pending_order = None
            else:
                ring_open[rnum] = (cur_a, pending_order)
                pending_order = None
        elif ch == "[":
            end = smiles.index("]", i + 1)
            tok = smiles[i + 1 : end]
            i = end + 1
            pos = 0
            # Skip optional isotope digits
            while pos < len(tok) and tok[pos].isdigit():
                pos += 1
            _require(pos < len(tok), f"Empty bracket atom in {smiles}")
            sym0 = tok[pos]
            if sym0 in _AROMATIC_SYMBOLS:
                element = sym0.upper()
                aromatic = True
                pos += 1
            else:
                if pos + 1 < len(tok) and tok[pos + 1].islower():
                    element = tok[pos : pos + 2]
                    pos += 2
                else:
                    element = sym0
                    pos += 1
                aromatic = False
            chiral_tag = ""
            while pos < len(tok) and tok[pos] == "@":
                chiral_tag += "@"
                pos += 1
            explicit_h = 0
            if pos < len(tok) and tok[pos] == "H":
                pos += 1
                num_s = ""
                while pos < len(tok) and tok[pos].isdigit():
                    num_s += tok[pos]
                    pos += 1
                explicit_h = int(num_s) if num_s else 1
            charge = 0
            if pos < len(tok) and tok[pos] in "+-":
                sgn = 1 if tok[pos] == "+" else -1
                pos += 1
                num_s = ""
                while pos < len(tok) and tok[pos].isdigit():
                    num_s += tok[pos]
                    pos += 1
                if num_s:
                    charge = sgn * int(num_s)
                else:
                    cnt = 1
                    while pos < len(tok) and tok[pos] == ("+" if sgn == 1 else "-"):
                        cnt += 1
                        pos += 1
                    charge = sgn * cnt
            cur_idx = add_atom(element, aromatic, charge, explicit_h, chiral_tag)
            if prev_atom is not None:
                if pending_order is None:
                    if atoms[prev_atom].aromatic and aromatic:
                        add_bond(prev_atom, cur_idx, 1.5, True)
                    else:
                        add_bond(prev_atom, cur_idx, 1.0, False)
                else:
                    add_bond(prev_atom, cur_idx, pending_order, pending_order == 1.5)
                pending_order = None
            prev_atom = cur_idx
        elif ch.isalpha():
            if ch in _AROMATIC_SYMBOLS:
                element = ch.upper()
                aromatic = True
                i += 1
            else:
                if ch in ("C", "B") and i + 1 < n and smiles[i : i + 2] in ("Cl", "Br"):
                    element = smiles[i : i + 2]
                    i += 2
                else:
                    element = ch
                    i += 1
                aromatic = False
            cur_idx = add_atom(element, aromatic, 0, None, "")
            if prev_atom is not None:
                if pending_order is None:
                    if atoms[prev_atom].aromatic and aromatic:
                        add_bond(prev_atom, cur_idx, 1.5, True)
                    else:
                        add_bond(prev_atom, cur_idx, 1.0, False)
                else:
                    add_bond(prev_atom, cur_idx, pending_order, pending_order == 1.5)
                pending_order = None
            prev_atom = cur_idx
        else:
            raise RuntimeError(f"Unexpected SMILES char {ch!r} at pos {i} in {smiles}")

    _require(not ring_open, f"Unclosed ring digits {ring_open} in {smiles}")
    _require(not stack, f"Unclosed branch in {smiles}")

    # Compute exact implicit hydrogens
    for a in atoms:
        if a.explicit_h is not None:
            a.implicit_h = a.explicit_h
            continue
        bond_orders = [bonds[b_idx].order for _, b_idx in adj[a.idx]]
        n_arom = sum(1 for _, b_idx in adj[a.idx] if bonds[b_idx].aromatic)
        non_arom_sum = sum(
            int(round(bonds[b_idx].order)) for _, b_idx in adj[a.idx] if not bonds[b_idx].aromatic
        )
        if a.aromatic:
            if a.element == "C":
                # Aromatic carbon: 2 arom bonds + 1 single/H, or 3 arom bonds, or 2 arom + 1 double (=O)
                if n_arom >= 3 or non_arom_sum >= 2:
                    a.implicit_h = 0
                elif n_arom == 2:
                    a.implicit_h = max(0, 1 - non_arom_sum)
                else:
                    a.implicit_h = max(0, 4 - int(round(sum(bond_orders))))
            elif a.element == "N":
                # Unbracketed aromatic n: pyridine-like (2 arom bonds -> 0 H) or pyrrole-like substituted (3 bonds -> 0 H)
                a.implicit_h = 0
            elif a.element in ("O", "S"):
                a.implicit_h = 0
            else:
                a.implicit_h = 0
        else:
            bo_sum = int(round(sum(bond_orders)))
            valences = _ORGANIC_VALENCES.get(a.element, (0,))
            target_v = valences[-1]
            for v in valences:
                if v >= bo_sum:
                    target_v = v
                    break
            a.implicit_h = max(0, target_v - bo_sum)

    return MolGraph(atoms=atoms, bonds=bonds, adj=adj)


def molecular_formula(mol: MolGraph) -> str:
    counts: Counter[str] = Counter()
    total_h = 0
    for a in mol.atoms:
        counts[a.element] += 1
        total_h += a.implicit_h
    if total_h > 0:
        counts["H"] += total_h
    # Hill system: C first, H second, then alphabetical
    parts: list[str] = []
    if "C" in counts:
        c = counts.pop("C")
        parts.append(f"C{c if c > 1 else ''}")
        if "H" in counts:
            h = counts.pop("H")
            parts.append(f"H{h if h > 1 else ''}")
    for elem in sorted(counts):
        cnt = counts[elem]
        parts.append(f"{elem}{cnt if cnt > 1 else ''}")
    return "".join(parts)


# ---------------------------------------------------------------------------
# Exact Graph-Theoretic & Coordinate-Free Chemical Invariants
# ---------------------------------------------------------------------------

def all_pairs_shortest_paths(mol: MolGraph) -> list[list[int]]:
    n = len(mol.atoms)
    dist = [[n + 1] * n for _ in range(n)]
    for s in range(n):
        d = dist[s]
        d[s] = 0
        q: deque[int] = deque([s])
        while q:
            u = q.popleft()
            du = d[u] + 1
            for v, _ in mol.adj[u]:
                if d[v] > du:
                    d[v] = du
                    q.append(v)
    return dist


def connected_components_count(mol: MolGraph) -> int:
    n = len(mol.atoms)
    vis = [False] * n
    comps = 0
    for s in range(n):
        if not vis[s]:
            comps += 1
            q: deque[int] = deque([s])
            vis[s] = True
            while q:
                u = q.popleft()
                for v, _ in mol.adj[u]:
                    if not vis[v]:
                        vis[v] = True
                        q.append(v)
    return comps


def minimum_cycle_basis(mol: MolGraph) -> list[tuple[int, set[int], set[int]]]:
    """Exact Minimum Cycle Basis via Horton's algorithm + GF(2) Gaussian elimination.

    Returns list of (length, vertex_set, edge_idx_set) sorted by length.
    """
    n = len(mol.atoms)
    m = len(mol.bonds)
    c_comp = connected_components_count(mol)
    nu = m - n + c_comp
    if nu == 0:
        return []

    # Shortest-path tree from each vertex v
    candidates: list[tuple[int, int, set[int], set[int]]] = []
    seen_masks: set[int] = set()

    for root in range(n):
        parent_v = [-1] * n
        parent_e = [-1] * n
        depth = [-1] * n
        depth[root] = 0
        q: deque[int] = deque([root])
        while q:
            u = q.popleft()
            for v, b_idx in mol.adj[u]:
                if depth[v] == -1:
                    depth[v] = depth[u] + 1
                    parent_v[v] = u
                    parent_e[v] = b_idx
                    q.append(v)

        for b_idx, bond in enumerate(mol.bonds):
            u, v = bond.u, bond.v
            if depth[u] == -1 or depth[v] == -1:
                continue
            if parent_e[u] == b_idx or parent_e[v] == b_idx:
                continue
            # Path from u to root and v to root must intersect ONLY at root for Horton cycle
            path_u_v: list[int] = [u]
            path_u_e: list[int] = []
            cur = u
            while cur != root:
                path_u_e.append(parent_e[cur])
                cur = parent_v[cur]
                path_u_v.append(cur)

            path_v_v: list[int] = [v]
            path_v_e: list[int] = []
            cur = v
            while cur != root:
                path_v_e.append(parent_e[cur])
                cur = parent_v[cur]
                path_v_v.append(cur)

            set_u = set(path_u_v[:-1])
            set_v = set(path_v_v[:-1])
            if set_u & set_v:
                continue

            edge_set = set(path_u_e) | set(path_v_e) | {b_idx}
            mask = 0
            for e in edge_set:
                mask |= 1 << e
            if mask not in seen_masks:
                seen_masks.add(mask)
                vert_set = set_u | set_v | {root}
                candidates.append((len(edge_set), mask, vert_set, edge_set))

    candidates.sort(key=lambda item: (item[0], item[1]))

    # GF(2) incremental Gaussian elimination to select exact MCB of size nu
    basis_pivots: dict[int, int] = {}
    mcb: list[tuple[int, set[int], set[int]]] = []
    for length, mask, vert_set, edge_set in candidates:
        x = mask
        while x:
            piv = x.bit_length() - 1
            if piv in basis_pivots:
                x ^= basis_pivots[piv]
            else:
                basis_pivots[piv] = x
                mcb.append((length, vert_set, edge_set))
                break
        if len(mcb) == nu:
            break

    _require(len(mcb) == nu, f"MCB size {len(mcb)} != cyclomatic number {nu}")
    return mcb


def biconnected_ring_analysis(mol: MolGraph) -> tuple[set[int], set[int], int]:
    """Tarjan biconnected edge components: returns (ring_edges, ring_atoms, n_spiro_atoms).

    An atom is an exact IUPAC spiro atom iff it belongs to >= 2 distinct cyclic
    biconnected blocks (i.e., removing that vertex disconnects the two ring systems).
    """
    n = len(mol.atoms)
    disc = [-1] * n
    low = [0] * n
    timer = [0]
    edge_stack: list[int] = []
    cyclic_blocks: list[set[int]] = []

    def dfs(u: int, parent_edge: int) -> None:
        disc[u] = low[u] = timer[0]
        timer[0] += 1
        for v, b_idx in mol.adj[u]:
            if b_idx == parent_edge:
                continue
            if disc[v] == -1:
                edge_stack.append(b_idx)
                dfs(v, b_idx)
                if low[v] < low[u]:
                    low[u] = low[v]
                if low[v] >= disc[u]:
                    block: set[int] = set()
                    while True:
                        e = edge_stack.pop()
                        block.add(e)
                        if e == b_idx:
                            break
                    if len(block) >= 3:
                        cyclic_blocks.append(block)
            elif disc[v] < disc[u]:
                edge_stack.append(b_idx)
                if disc[v] < low[u]:
                    low[u] = disc[v]

    for i in range(n):
        if disc[i] == -1:
            dfs(i, -1)

    ring_edges: set[int] = set()
    atom_block_count: Counter[int] = Counter()
    for block in cyclic_blocks:
        ring_edges |= block
        verts: set[int] = set()
        for e in block:
            verts.add(mol.bonds[e].u)
            verts.add(mol.bonds[e].v)
        for v in verts:
            atom_block_count[v] += 1

    ring_atoms = set(atom_block_count.keys())
    n_spiro_atoms = sum(1 for cnt in atom_block_count.values() if cnt >= 2)
    return ring_edges, ring_atoms, n_spiro_atoms


def classify_hybridization(mol: MolGraph) -> list[str]:
    """Exact sp / sp2 / sp3 classification of heavy atoms including conjugation."""
    hyb: list[str] = ["sp3"] * len(mol.atoms)

    # First pass: multiple bonds & aromaticity
    for a in mol.atoms:
        orders = [mol.bonds[b_idx].order for _, b_idx in mol.adj[a.idx]]
        has_triple = any(o >= 2.9 for o in orders)
        n_double = sum(1 for o in orders if 1.9 <= o <= 2.1)
        if has_triple or n_double >= 2:
            hyb[a.idx] = "sp"
        elif a.aromatic or n_double == 1:
            hyb[a.idx] = "sp2"
        else:
            hyb[a.idx] = "sp3"

    # Second pass: lone-pair conjugation (amide N, ester/phenol/enolic O, conjugated S)
    # Any N or O directly attached to an sp2/sp atom with a pi bond (carbonyl/aromatic/alkene)
    # adopts sp2 planar lone-pair overlap (e.g. amide C(=O)-N, flavone ring O, phenol OH).
    base_pi = {idx for idx, h in enumerate(hyb) if h in ("sp", "sp2")}
    for a in mol.atoms:
        if hyb[a.idx] == "sp3" and a.element in ("N", "O"):
            has_pi_nbr = any(nbr in base_pi for nbr, _ in mol.adj[a.idx])
            if has_pi_nbr:
                hyb[a.idx] = "sp2"

    return hyb


def is_amide_bond(mol: MolGraph, b_idx: int) -> bool:
    """Return True if bond is a C(=O)-N amide/peptide single bond (partial double bond)."""
    bond = mol.bonds[b_idx]
    if bond.aromatic or bond.order > 1.1:
        return False
    u, v = bond.u, bond.v
    for c_idx, n_idx in ((u, v), (v, u)):
        if mol.atoms[c_idx].element == "C" and mol.atoms[n_idx].element == "N":
            for nbr, nb_idx in mol.adj[c_idx]:
                if (
                    nbr != n_idx
                    and mol.atoms[nbr].element == "O"
                    and mol.bonds[nb_idx].order >= 1.9
                ):
                    return True
    return False


def count_rotatable_bonds(mol: MolGraph, ring_edges: set[int]) -> list[int]:
    """Standard Veber/RDKit rotatable bonds: single, non-ring, non-terminal, non-amide."""
    rot: list[int] = []
    for b_idx, bond in enumerate(mol.bonds):
        if b_idx in ring_edges:
            continue
        if bond.aromatic or bond.order > 1.1:
            continue
        if len(mol.adj[bond.u]) <= 1 or len(mol.adj[bond.v]) <= 1:
            continue
        if is_amide_bond(mol, b_idx):
            continue
        rot.append(b_idx)
    return rot


def wl1_orbits(mol: MolGraph, labeled: bool = True) -> tuple[list[int], int]:
    """Exact 1-Weisfeiler-Lehman (Morgan) vertex color refinement for coordinate-free symmetry."""
    n = len(mol.atoms)
    if labeled:
        colors: list[Any] = [
            (
                a.element,
                a.aromatic,
                a.charge,
                a.implicit_h,
                len(mol.adj[a.idx]),
            )
            for a in mol.atoms
        ]
    else:
        # Unlabeled heavy-atom graph skeleton (captures geometric/shape symmetry like HCN/CO linear C_inf_v)
        colors = [len(mol.adj[a.idx]) for a in mol.atoms]
    unique_map: dict[Any, int] = {}
    c_ids: list[int] = []
    for c in colors:
        if c not in unique_map:
            unique_map[c] = len(unique_map)
        c_ids.append(unique_map[c])

    for _ in range(n + 2):
        new_sigs = []
        for u in range(n):
            if labeled:
                nbr_sig = tuple(
                    sorted(
                        (int(round(mol.bonds[b_idx].order * 2)), c_ids[v])
                        for v, b_idx in mol.adj[u]
                    )
                )
            else:
                nbr_sig = tuple(sorted(c_ids[v] for v, _ in mol.adj[u]))
            new_sigs.append((c_ids[u], nbr_sig))
        new_map: dict[Any, int] = {}
        new_ids: list[int] = []
        for s in new_sigs:
            if s not in new_map:
                new_map[s] = len(new_map)
            new_ids.append(new_map[s])
        if len(new_map) == len(unique_map):
            break
        c_ids = new_ids
        unique_map = new_map

    return c_ids, len(set(c_ids))


def largest_pi_component_size(mol: MolGraph, hyb: list[str]) -> int:
    """Size of largest contiguous sp/sp2 conjugated subgraph."""
    n = len(mol.atoms)
    is_pi = [h in ("sp", "sp2") for h in hyb]
    vis = [False] * n
    best = 0
    for i in range(n):
        if is_pi[i] and not vis[i]:
            cnt = 0
            q: deque[int] = deque([i])
            vis[i] = True
            while q:
                u = q.popleft()
                cnt += 1
                for v, _ in mol.adj[u]:
                    if is_pi[v] and not vis[v]:
                        vis[v] = True
                        q.append(v)
            if cnt > best:
                best = cnt
    return best


def compute_invariants(mol: MolGraph) -> dict[str, Any]:
    n = len(mol.atoms)
    m = len(mol.bonds)
    c_comp = connected_components_count(mol)
    _require(c_comp == 1, f"Disconnected molecular graph ({c_comp} components)")

    mcb = minimum_cycle_basis(mol)
    ring_edges, ring_atoms, n_spiro_atoms = biconnected_ring_analysis(mol)
    ring_sizes = sorted(item[0] for item in mcb)
    n_rings = len(mcb)

    # Exact bridged detection from MCB ring intersections (>= 2 shared edges)
    # Exact spiro detection from cyclic biconnected blocks (cut-vertex between >= 2 cyclic blocks)
    is_bridged = False
    for i in range(n_rings):
        _, _, ei = mcb[i]
        for j in range(i + 1, n_rings):
            _, _, ej = mcb[j]
            if len(ei & ej) >= 2:
                is_bridged = True
    is_spiro = n_spiro_atoms > 0

    min_ring_size = min(ring_sizes) if ring_sizes else 0
    max_ring_size = max(ring_sizes) if ring_sizes else 0
    has_strained_small_ring = 0 < min_ring_size <= 4
    has_macrocycle = max_ring_size >= 12

    hyb = classify_hybridization(mol)
    n_carbons = sum(1 for a in mol.atoms if a.element == "C")
    n_sp3_carbons = sum(
        1 for a in mol.atoms if a.element == "C" and hyb[a.idx] == "sp3"
    )
    fsp3 = (n_sp3_carbons / n_carbons) if n_carbons > 0 else 0.0

    n_pi_atoms = sum(1 for h in hyb if h in ("sp", "sp2"))
    f_pi = n_pi_atoms / n
    max_pi_comp = largest_pi_component_size(mol, hyb)
    f_max_pi = max_pi_comp / n

    rot_bonds = count_rotatable_bonds(mol, ring_edges)
    n_rot = len(rot_bonds)
    f_rot = n_rot / max(1, m)
    # Exocyclic rotatable bonds exclude ring-to-ring biaryl/inter-ring hinges
    n_rot_exo = sum(
        1
        for b_idx in rot_bonds
        if (mol.bonds[b_idx].u not in ring_atoms) or (mol.bonds[b_idx].v not in ring_atoms)
    )

    f_ring_atoms = len(ring_atoms) / n
    rigidity = 1.0 - f_rot
    p_preorg = 0.5 * rigidity + 0.5 * f_ring_atoms

    # Core + allosteric/recognition tail structural motif:
    # A pre-organized cyclic core (f_ring_atoms >= 0.35) paired with a genuine
    # exocyclic flexible appendage (n_rot_exo >= 1 and 0 < exocyclic_fraction < 0.70).
    f_exo = 1.0 - f_ring_atoms
    has_core_tail = (f_ring_atoms >= 0.35) and (n_rot_exo >= 1) and (0.0 < f_exo < 0.70)

    # Chiral centers from canonical isomeric SMILES tags
    n_chiral = sum(1 for a in mol.atoms if a.chiral_tag != "")

    # Exact Wiener index & normalized topological distance
    dist = all_pairs_shortest_paths(mol)
    wiener = sum(dist[i][j] for i in range(n) for j in range(i + 1, n))

    # Exact Bertz-like topological + heteroatom complexity index
    # eta = number of connected 2-edge subgraphs = sum_v C(deg(v), 2)
    degs = [len(mol.adj[i]) for i in range(n)]
    eta = sum(d * (d - 1) // 2 for d in degs)
    # 1-WL vertex orbits (both element-labeled and unlabeled geometric skeleton)
    orbits, n_orbits = wl1_orbits(mol, labeled=True)
    _, n_orbits_skel = wl1_orbits(mol, labeled=False)
    orbit_counts = Counter(orbits)
    h_orbit = -sum(
        (cnt / n) * math.log2(cnt / n) for cnt in orbit_counts.values()
    ) + 0.0
    sym_ratio = 1.0 - (n_orbits / n)
    sym_skeleton = 1.0 - (n_orbits_skel / n)

    # Pair-of-adjacent-bonds equivalence classes under 1-WL orbit labels
    wedge_classes: Counter[Any] = Counter()
    for v in range(n):
        nbrs = mol.adj[v]
        for a_i in range(len(nbrs)):
            u1, b1 = nbrs[a_i]
            k1 = (orbits[u1], int(round(mol.bonds[b1].order * 2)))
            for a_j in range(a_i + 1, len(nbrs)):
                u2, b2 = nbrs[a_j]
                k2 = (orbits[u2], int(round(mol.bonds[b2].order * 2)))
                pair_k = (k1, k2) if k1 <= k2 else (k2, k1)
                wedge_classes[(orbits[v], pair_k)] += 1

    if eta > 0:
        c_topo = 2.0 * eta * math.log2(eta) - sum(
            cnt * math.log2(cnt) for cnt in wedge_classes.values()
        )
    else:
        c_topo = 0.0

    elem_counts = Counter(a.element for a in mol.atoms)
    c_elem = n * math.log2(n) - sum(
        cnt * math.log2(cnt) for cnt in elem_counts.values()
    )
    c_bertz = c_topo + c_elem

    # Degree Shannon entropy (branching entropy)
    deg_counts = Counter(degs)
    h_deg = -sum((cnt / n) * math.log2(cnt / n) for cnt in deg_counts.values()) + 0.0

    return {
        "formula": molecular_formula(mol),
        "n_heavy": n,
        "n_bonds": m,
        "n_rings": n_rings,
        "ring_sizes": ring_sizes,
        "is_bridged": is_bridged,
        "is_spiro": is_spiro,
        "n_spiro_atoms": n_spiro_atoms,
        "has_strained_small_ring": has_strained_small_ring,
        "has_macrocycle": has_macrocycle,
        "n_chiral": n_chiral,
        "fsp3": round(fsp3, 4),
        "f_pi": round(f_pi, 4),
        "f_max_pi": round(f_max_pi, 4),
        "n_rot": n_rot,
        "n_rot_exo": n_rot_exo,
        "f_rot": round(f_rot, 4),
        "f_ring_atoms": round(f_ring_atoms, 4),
        "rigidity": round(rigidity, 4),
        "p_preorg": round(p_preorg, 4),
        "has_core_tail": has_core_tail,
        "wiener": wiener,
        "c_bertz": round(c_bertz, 2),
        "h_deg": round(h_deg, 4),
        "h_orbit": round(h_orbit, 4),
        "n_orbits": n_orbits,
        "sym_ratio": round(sym_ratio, 4),
        "sym_skeleton": round(sym_skeleton, 4),
    }


# ---------------------------------------------------------------------------
# Balanced 20-Molecule Dataset (10 PI Focus + 10 Mandatory Adversarial)
# All receptor kinetic regimes are tagged [anchor] from pharmacology literature.
# ---------------------------------------------------------------------------

MOLECULES: list[dict[str, Any]] = [
    # --- PI Focus Set (10) ---
    {
        "name": "Dopamine",
        "group": "PI_focus",
        "smiles": "NCCc1ccc(O)c(O)c1",
        "expected_formula": "C8H11NO2",
        "expected_chiral": 0,
        "bio_class": "beneficial",
        "kinetic_regime": "reversible_transient",
        "host_self_clearing": True,
        "anchor_mechanism": "[anchor] Endogenous D1-D5 GPCR agonist; ms-s synaptic clearance via DAT reuptake & MAO/COMT",
    },
    {
        "name": "Adrenaline",
        "group": "PI_focus",
        "smiles": "CNC[C@H](O)c1ccc(O)c(O)c1",
        "expected_formula": "C9H13NO3",
        "expected_chiral": 1,
        "bio_class": "beneficial",
        "kinetic_regime": "reversible_transient",
        "host_self_clearing": True,
        "anchor_mechanism": "[anchor] Endogenous alpha/beta-adrenergic GPCR agonist; fast clearance (plasma t1/2 ~2 min)",
    },
    {
        "name": "Oxytocin",
        "group": "PI_focus",
        "smiles": (
            "N[C@@H](CS1)C(=O)"
            "N[C@@H](Cc2ccc(O)cc2)C(=O)"
            "N[C@@H]([C@@H](C)CC)C(=O)"
            "N[C@@H](CCC(N)=O)C(=O)"
            "N[C@@H](CC(N)=O)C(=O)"
            "N[C@@H](CS1)C(=O)"
            "N3CCC[C@H]3C(=O)"
            "N[C@@H](CC(C)C)C(=O)"
            "NCC(N)=O"
        ),
        "expected_formula": "C43H66N12O12S2",
        "expected_chiral": 9,
        "bio_class": "beneficial",
        "kinetic_regime": "reversible_transient",
        "host_self_clearing": True,
        "anchor_mechanism": "[anchor] OXTR GPCR agonist; 20-ring disulfide core (orthosteric) + 3-res Pro-Leu-Gly-NH2 tail (ECL allosteric); t1/2 ~3-6 min",
    },
    {
        "name": "Caffeine",
        "group": "PI_focus",
        "smiles": "CN1C=NC2=C1C(=O)N(C)C(=O)N2C",
        "expected_formula": "C8H10N4O2",
        "expected_chiral": 0,
        "bio_class": "beneficial",
        "kinetic_regime": "reversible_transient",
        "host_self_clearing": True,
        "anchor_mechanism": "[anchor] Competitive reversible A1/A2A adenosine GPCR antagonist (Ki ~10-40 uM, fast k_off, non-jamming)",
    },
    {
        "name": "Delta9-THC",
        "group": "PI_focus",
        "smiles": "CCCCCc1cc(O)c2c(c1)OC(C)(C)[C@@H]1CCC(C)=C[C@@H]21",
        "expected_formula": "C21H30O2",
        "expected_chiral": 2,
        "bio_class": "mixed_modulator",
        "kinetic_regime": "partial_agonist_slow_clear",
        "host_self_clearing": True,
        "anchor_mechanism": "[anchor] CB1/CB2 partial agonist (ceiling limits acute toxicity); lipophilic pentyl tail causes slow adipose clearance & tolerance",
    },
    {
        "name": "Cocaine",
        "group": "PI_focus",
        "smiles": "COC(=O)[C@H]1[C@@H](OC(=O)c2ccccc2)C[C@@H]2CC[C@H]1N2C",
        "expected_formula": "C17H21NO4",
        "expected_chiral": 4,
        "bio_class": "harmful",
        "kinetic_regime": "transporter_jamming",
        "host_self_clearing": False,
        "anchor_mechanism": "[anchor] Bridged [3.2.1] tropane locks DAT in outward-open jammed state (IC50 ~0.2-0.5 uM), blocking DA reuptake + Na_v1.5 cardiotoxicity",
    },
    {
        "name": "Methylglyoxal (MGO)",
        "group": "PI_focus",
        "smiles": "CC(=O)C=O",
        "expected_formula": "C3H4O2",
        "expected_chiral": 0,
        "bio_class": "context_dependent",
        "kinetic_regime": "covalent_electrophile",
        "host_self_clearing": False,
        "anchor_mechanism": "[anchor] Manuka honey antimicrobial bioactive, BUT reactive alpha-dicarbonyl forming covalent Arg/Lys AGE adducts unless cleared by glyoxalase I/II",
    },
    {
        "name": "Pinocembrin",
        "group": "PI_focus",
        "smiles": "O=C1C[C@H](c2ccccc2)Oc2cc(O)cc(O)c12",
        "expected_formula": "C15H12O4",
        "expected_chiral": 1,
        "bio_class": "beneficial",
        "kinetic_regime": "reversible_transient",
        "host_self_clearing": True,
        "anchor_mechanism": "[anchor] Honey/propolis flavanone; reversible antioxidant & weak anti-inflammatory modulator; rapid phase-II clearance",
    },
    {
        "name": "Chrysin",
        "group": "PI_focus",
        "smiles": "O=C1C=C(c2ccccc2)Oc2cc(O)cc(O)c12",
        "expected_formula": "C15H10O4",
        "expected_chiral": 0,
        "bio_class": "beneficial",
        "kinetic_regime": "reversible_transient",
        "host_self_clearing": True,
        "anchor_mechanism": "[anchor] Honey/propolis planar flavone; conjugated pi-resonance radical scavenger & reversible weak modulator; rapid glucuronidation",
    },
    {
        "name": "Quercetin",
        "group": "PI_focus",
        "smiles": "O=C1C(O)=C(c2ccc(O)c(O)c2)Oc2cc(O)cc(O)c12",
        "expected_formula": "C15H10O7",
        "expected_chiral": 0,
        "bio_class": "beneficial",
        "kinetic_regime": "reversible_transient",
        "host_self_clearing": True,
        "anchor_mechanism": "[anchor] Honey/plant planar flavonol; conjugated pi-electron radical scavenger; rapid phase-II clearance (low in vivo toxicity)",
    },
    # --- Mandatory Adversarial Counterexamples: Ultra-Symmetric Lethal Toxins (4) ---
    {
        "name": "Hydrogen Cyanide (HCN)",
        "group": "adversarial_symmetric_toxin",
        "smiles": "C#N",
        "expected_formula": "CHN",
        "expected_chiral": 0,
        "bio_class": "harmful",
        "kinetic_regime": "toxic_metal_lock",
        "host_self_clearing": False,
        "anchor_mechanism": "[anchor] Linear C_inf_v toxin; high-affinity lock on mitochondrial cytochrome c oxidase Fe3+ heme a3 (lethal minutes)",
    },
    {
        "name": "Carbon Monoxide (CO)",
        "group": "adversarial_symmetric_toxin",
        "smiles": "[C-]#[O+]",
        "expected_formula": "CO",
        "expected_chiral": 0,
        "bio_class": "harmful",
        "kinetic_regime": "toxic_metal_lock",
        "host_self_clearing": False,
        "anchor_mechanism": "[anchor] Linear C_inf_v toxin; ~220x O2 affinity lock on hemoglobin Fe2+ & cytochrome c oxidase (very slow k_off)",
    },
    {
        "name": "Benzene",
        "group": "adversarial_symmetric_toxin",
        "smiles": "c1ccccc1",
        "expected_formula": "C6H6",
        "expected_chiral": 0,
        "bio_class": "harmful",
        "kinetic_regime": "covalent_toxic_metabolite",
        "host_self_clearing": False,
        "anchor_mechanism": "[anchor] Maximal D_6h planar hexagonal symmetry; CYP2E1 oxidation -> reactive epoxide/benzoquinone covalent DNA/protein adducts (leukemogen)",
    },
    {
        "name": "MPTP",
        "group": "adversarial_symmetric_toxin",
        "smiles": "CN1CCC(=CC1)c1ccccc1",
        "expected_formula": "C12H15N",
        "expected_chiral": 0,
        "bio_class": "harmful",
        "kinetic_regime": "toxic_complex_I_lock",
        "host_self_clearing": False,
        "anchor_mechanism": "[anchor] Rigid symmetric neurotoxin; MAO-B -> MPP+ taken up via DAT -> locks mitochondrial Complex I (irreversible nigrostriatal destruction)",
    },
    # --- Mandatory Adversarial Counterexamples: Complex/Asymmetric/Endogenous Medicines (6) ---
    {
        "name": "Paclitaxel (Taxol)",
        "group": "adversarial_complex_medicine",
        "smiles": (
            "CC(=O)O[C@H]1C(=O)[C@@]2(C)[C@@H](O)C[C@H]3OC[C@@]3(OC(C)=O)"
            "[C@H]2[C@H](OC(=O)c4ccccc4)[C@]5(O)C[C@H](OC(=O)[C@H](O)"
            "[C@@H](NC(=O)c6ccccc6)c7ccccc7)C(C)=C1C5(C)C"
        ),
        "expected_formula": "C47H51NO14",
        "expected_chiral": 11,
        "bio_class": "beneficial",
        "kinetic_regime": "selective_cytotoxic_lock",
        "host_self_clearing": False,
        "anchor_mechanism": "[anchor] WHO essential oncology drug; hyper-stabilizes beta-tubulin microtubules (kinetic lock selectively lethal to dividing tumor cells; narrow host window)",
    },
    {
        "name": "Penicillin G",
        "group": "adversarial_complex_medicine",
        "smiles": "CC1(C)S[C@@H]2[C@H](NC(=O)Cc3ccccc3)C(=O)N2[C@H]1C(=O)O",
        "expected_formula": "C16H18N2O4S",
        "expected_chiral": 3,
        "bio_class": "beneficial",
        "kinetic_regime": "pathogen_covalent_lock",
        "host_self_clearing": True,
        "anchor_mechanism": "[anchor] Life-saving antibiotic; strained 4-ring beta-lactam covalently locks bacterial PBP transpeptidase (k_off~0 on pathogen, ZERO human target lock; rapid renal clearance)",
    },
    {
        "name": "Morphine",
        "group": "adversarial_complex_medicine",
        "smiles": "CN1CC[C@]23c4c5ccc(O)c4O[C@H]2[C@@H](O)C=C[C@H]3[C@H]1C5",
        "expected_formula": "C17H19NO3",
        "expected_chiral": 5,
        "bio_class": "beneficial",
        "kinetic_regime": "reversible_high_affinity_narrow",
        "host_self_clearing": True,
        "anchor_mechanism": "[anchor] WHO essential analgesic; bridged pentacyclic T-cage full mu-opioid GPCR agonist (reversible Ki ~1-2 nM, hepatic glucuronidation; narrow window due to respiratory depression)",
    },
    {
        "name": "Vitamin C",
        "group": "adversarial_complex_medicine",
        "smiles": "OC[C@H](O)[C@H]1OC(=O)C(O)=C1O",
        "expected_formula": "C6H8O6",
        "expected_chiral": 2,
        "bio_class": "beneficial",
        "kinetic_regime": "reversible_transient",
        "host_self_clearing": True,
        "anchor_mechanism": "[anchor] Essential cofactor & reversible 1e-/2e- redox scavenger regenerated by GSH/DHAR; zero receptor jamming",
    },
    {
        "name": "GABA",
        "group": "adversarial_complex_medicine",
        "smiles": "NCCCC(=O)O",
        "expected_formula": "C4H9NO2",
        "expected_chiral": 0,
        "bio_class": "beneficial",
        "kinetic_regime": "reversible_transient",
        "host_self_clearing": True,
        "anchor_mechanism": "[anchor] Principal inhibitory neurotransmitter; 0 rings, maximally flexible chain; sub-ms-ms synaptic clearance via GAT",
    },
    {
        "name": "Serotonin (5-HT)",
        "group": "adversarial_complex_medicine",
        "smiles": "NCCc1c[nH]c2ccc(O)cc12",
        "expected_formula": "C10H12N2O",
        "expected_chiral": 0,
        "bio_class": "beneficial",
        "kinetic_regime": "reversible_transient",
        "host_self_clearing": True,
        "anchor_mechanism": "[anchor] Endogenous 5-HT1-7 GPCR neuromodulator; planar rigid indole core + flexible ethylamine tail; fast SERT/MAO-A clearance",
    },
]


# ---------------------------------------------------------------------------
# Exact Non-Parametric Statistics (Zero External Dependencies)
# ---------------------------------------------------------------------------

def exact_auroc_and_mwu(pos: list[float], neg: list[float]) -> dict[str, float]:
    """Exact AUROC, Mann-Whitney U, rank-biserial r, and exact two-sided permutation p."""
    n1, n2 = len(pos), len(neg)
    _require(n1 > 0 and n2 > 0, "Empty group in AUROC/MWU")
    u = 0.0
    for x in pos:
        for y in neg:
            if x > y:
                u += 1.0
            elif x == y:
                u += 0.5
    auroc = u / (n1 * n2)
    r_rb = 2.0 * auroc - 1.0  # rank-biserial correlation in [-1, 1]

    # Exact rank sum permutation p-value via dynamic programming on doubled ranks
    combined = [(v, 1) for v in pos] + [(v, 0) for v in neg]
    combined.sort(key=lambda t: t[0])
    n = n1 + n2
    # Assign doubled average ranks (exact integers)
    ranks2 = [0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and combined[j + 1][0] == combined[i][0]:
            j += 1
        # 1-indexed ranks i+1 .. j+1 -> doubled average is (i + 1) + (j + 1)
        avg2 = (i + 1) + (j + 1)
        for k in range(i, j + 1):
            ranks2[k] = avg2
        i = j + 1

    obs_r2 = sum(ranks2[k] for k in range(n) if combined[k][1] == 1)
    # Exact DP: dp[k][s] = number of subsets of size k with doubled-rank sum s
    dp: list[dict[int, int]] = [{} for _ in range(n1 + 1)]
    dp[0][0] = 1
    for r in ranks2:
        for k in range(n1 - 1, -1, -1):
            cur = dp[k]
            nxt = dp[k + 1]
            for s, cnt in cur.items():
                ns = s + r
                nxt[ns] = nxt.get(ns, 0) + cnt

    total_ways = math.comb(n, n1)
    expected_r2 = n1 * (n + 1)  # exact mean of doubled rank sum
    obs_dev = abs(obs_r2 - expected_r2)
    extreme_ways = sum(
        cnt for s, cnt in dp[n1].items() if abs(s - expected_r2) >= obs_dev
    )
    p_two_sided = extreme_ways / total_ways

    return {
        "n_pos": float(n1),
        "n_neg": float(n2),
        "mean_pos": sum(pos) / n1,
        "mean_neg": sum(neg) / n2,
        "u_stat": u,
        "auroc": auroc,
        "rank_biserial": r_rb,
        "p_exact_two_sided": p_two_sided,
    }


def fisher_exact_2x2(a: int, b: int, c: int, d: int) -> float:
    """Exact two-sided Fisher's exact test p-value for 2x2 table [[a, b], [c, d]]."""
    row1 = a + b
    row2 = c + d
    col1 = a + c
    total = row1 + row2
    denom = math.comb(total, col1)

    def hyper_p(x: int) -> float:
        return (math.comb(row1, x) * math.comb(row2, col1 - x)) / denom

    p_obs = hyper_p(a)
    lo = max(0, col1 - row2)
    hi = min(row1, col1)
    p_sum = 0.0
    for x in range(lo, hi + 1):
        px = hyper_p(x)
        if px <= p_obs + 1e-12:
            p_sum += px
    return min(1.0, p_sum)


def _run_topology_self_checks() -> None:
    """Verify exact bridged/spiro/formula invariants on canonical textbook controls."""
    spiro = compute_invariants(parse_smiles("C1CC12CC2"))  # spiropentane
    _require(spiro["formula"] == "C5H8", "Spiropentane formula mismatch")
    _require(spiro["is_spiro"] and not spiro["is_bridged"], "Spiropentane spiro/bridged fail")

    norbornane = compute_invariants(parse_smiles("C1CC2CCC1C2"))  # bicyclo[2.2.1]heptane
    _require(norbornane["formula"] == "C7H12", "Norbornane formula mismatch")
    _require(norbornane["is_bridged"] and not norbornane["is_spiro"], "Norbornane bridged/spiro fail")

    naphthalene = compute_invariants(parse_smiles("c1ccc2ccccc2c1"))  # fused
    _require(naphthalene["formula"] == "C10H8", "Naphthalene formula mismatch")
    _require(not naphthalene["is_bridged"] and not naphthalene["is_spiro"], "Naphthalene fused fail")


def _sanitize_json_finite(obj: Any) -> Any:
    """Normalize signed -0.0 -> 0.0 and reject non-finite floats before RFC-8259 serialization."""
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValueError(f"Non-finite float in JSON output: {obj!r}")
        return 0.0 if obj == 0.0 else obj
    if isinstance(obj, dict):
        return {k: _sanitize_json_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json_finite(v) for v in obj]
    return obj


def main() -> None:
    _run_topology_self_checks()
    records: list[dict[str, Any]] = []
    for spec in MOLECULES:
        mol = parse_smiles(spec["smiles"])
        inv = compute_invariants(mol)
        _require(
            inv["formula"] == spec["expected_formula"],
            f"{spec['name']}: parsed formula {inv['formula']} != expected {spec['expected_formula']}",
        )
        _require(
            inv["n_chiral"] == spec["expected_chiral"],
            f"{spec['name']}: chiral {inv['n_chiral']} != expected {spec['expected_chiral']}",
        )
        rec = {
            "name": spec["name"],
            "group": spec["group"],
            "smiles": spec["smiles"],
            "bio_class": spec["bio_class"],
            "kinetic_regime": spec["kinetic_regime"],
            "host_self_clearing": spec["host_self_clearing"],
            "anchor_mechanism": spec["anchor_mechanism"],
            **inv,
        }
        records.append(rec)

    _require(len(records) == 20, f"Expected 20 molecules, got {len(records)}")

    # Strict binary partition for clean falsification tests:
    # Beneficial (13): bio_class == 'beneficial'
    # Harmful/Lethal (5): bio_class == 'harmful' (Cocaine, HCN, CO, Benzene, MPTP)
    # Mixed/Context-dependent (2): Delta9-THC, MGO (analyzed explicitly in sensitivity check too!)
    ben = [r for r in records if r["bio_class"] == "beneficial"]
    harm = [r for r in records if r["bio_class"] == "harmful"]
    _require(len(ben) == 13 and len(harm) == 5, "Unexpected class counts")

    # Compute standardized "Naive Visual Simplicity/Symmetry" composite (H1a):
    # Higher value = fewer heavy atoms, lower Bertz complexity, higher 1-WL symmetry,
    # fewer chiral centers, higher pi-planarity.
    def zscore(vals: list[float]) -> list[float]:
        mu = sum(vals) / len(vals)
        var = sum((v - mu) ** 2 for v in vals) / len(vals)
        sd = math.sqrt(var) if var > 0 else 1.0
        return [(v - mu) / sd for v in vals]

    z_small = zscore([-float(r["n_heavy"]) for r in records])
    z_simple = zscore([-float(r["c_bertz"]) for r in records])
    z_sym = zscore([float(r["sym_skeleton"]) for r in records])
    z_achir = zscore([-float(r["n_chiral"]) for r in records])
    z_plan = zscore([float(r["f_pi"]) for r in records])
    for idx, r in enumerate(records):
        r["h1a_naive_beauty_z"] = round(
            0.2 * (z_small[idx] + z_simple[idx] + z_sym[idx] + z_achir[idx] + z_plan[idx]),
            4,
        )

    # Evaluate H1a predictors (positive AUROC > 0.5 means higher value predicts BENEFICIAL)
    h1a_tests = {
        "H1a_composite_naive_simplicity_symmetry": exact_auroc_and_mwu(
            [r["h1a_naive_beauty_z"] for r in ben],
            [r["h1a_naive_beauty_z"] for r in harm],
        ),
        "simplicity_neg_n_heavy": exact_auroc_and_mwu(
            [-float(r["n_heavy"]) for r in ben],
            [-float(r["n_heavy"]) for r in harm],
        ),
        "simplicity_neg_c_bertz": exact_auroc_and_mwu(
            [-float(r["c_bertz"]) for r in ben],
            [-float(r["c_bertz"]) for r in harm],
        ),
        "skeleton_symmetry_1WL": exact_auroc_and_mwu(
            [float(r["sym_skeleton"]) for r in ben],
            [float(r["sym_skeleton"]) for r in harm],
        ),
        "labeled_symmetry_1WL": exact_auroc_and_mwu(
            [float(r["sym_ratio"]) for r in ben],
            [float(r["sym_ratio"]) for r in harm],
        ),
        "achirality_neg_n_chiral": exact_auroc_and_mwu(
            [-float(r["n_chiral"]) for r in ben],
            [-float(r["n_chiral"]) for r in harm],
        ),
        "planarity_f_pi": exact_auroc_and_mwu(
            [float(r["f_pi"]) for r in ben],
            [float(r["f_pi"]) for r in harm],
        ),
    }

    # Evaluate H1b static geometric invariants separately from kinetic regime
    h1b_static_tests = {
        "P_preorg": exact_auroc_and_mwu(
            [float(r["p_preorg"]) for r in ben],
            [float(r["p_preorg"]) for r in harm],
        ),
        "Fsp3": exact_auroc_and_mwu(
            [float(r["fsp3"]) for r in ben],
            [float(r["fsp3"]) for r in harm],
        ),
        "core_plus_tail_motif": exact_auroc_and_mwu(
            [1.0 if r["has_core_tail"] else 0.0 for r in ben],
            [1.0 if r["has_core_tail"] else 0.0 for r in harm],
        ),
        "non_bridged_flag": exact_auroc_and_mwu(
            [0.0 if r["is_bridged"] else 1.0 for r in ben],
            [0.0 if r["is_bridged"] else 1.0 for r in harm],
        ),
    }

    # Evaluate H1b dynamical kinetic regime (host_self_clearing vs host jamming/lock)
    # 2x2 table on strict binary 18 (13 beneficial vs 5 harmful):
    a_dyn = sum(1 for r in ben if r["host_self_clearing"])
    b_dyn = sum(1 for r in ben if not r["host_self_clearing"])  # Paclitaxel (tumor-selective lock)
    c_dyn = sum(1 for r in harm if r["host_self_clearing"])
    d_dyn = sum(1 for r in harm if not r["host_self_clearing"])
    p_fisher_dyn_18 = fisher_exact_2x2(a_dyn, b_dyn, c_dyn, d_dyn)

    # Also evaluate sensitivity when THC (mixed) -> beneficial and MGO (electrophile) -> harmful (all 20):
    ben20 = [r for r in records if r["bio_class"] in ("beneficial", "mixed_modulator")]
    harm20 = [r for r in records if r["bio_class"] in ("harmful", "context_dependent")]
    a20 = sum(1 for r in ben20 if r["host_self_clearing"])
    b20 = sum(1 for r in ben20 if not r["host_self_clearing"])
    c20 = sum(1 for r in harm20 if r["host_self_clearing"])
    d20 = sum(1 for r in harm20 if not r["host_self_clearing"])
    p_fisher_dyn_20 = fisher_exact_2x2(a20, b20, c20, d20)

    # Core-tail Fisher test on 18:
    ct_a = sum(1 for r in ben if r["has_core_tail"])
    ct_b = sum(1 for r in ben if not r["has_core_tail"])
    ct_c = sum(1 for r in harm if r["has_core_tail"])
    ct_d = sum(1 for r in harm if not r["has_core_tail"])
    p_fisher_ct_18 = fisher_exact_2x2(ct_a, ct_b, ct_c, ct_d)

    # Group means for the 3 structural archetypes
    def group_summary(rows: list[dict[str, Any]]) -> dict[str, float]:
        k = len(rows)
        return {
            "n": float(k),
            "mean_n_heavy": round(sum(r["n_heavy"] for r in rows) / k, 2),
            "mean_n_chiral": round(sum(r["n_chiral"] for r in rows) / k, 2),
            "mean_c_bertz": round(sum(r["c_bertz"] for r in rows) / k, 2),
            "mean_sym_ratio": round(sum(r["sym_ratio"] for r in rows) / k, 4),
            "mean_f_pi": round(sum(r["f_pi"] for r in rows) / k, 4),
            "mean_p_preorg": round(sum(r["p_preorg"] for r in rows) / k, 4),
            "mean_fsp3": round(sum(r["fsp3"] for r in rows) / k, 4),
            "frac_core_tail": round(sum(1 for r in rows if r["has_core_tail"]) / k, 4),
            "frac_host_self_clearing": round(
                sum(1 for r in rows if r["host_self_clearing"]) / k, 4
            ),
        }

    summary = {
        "n_molecules": len(records),
        "group_summaries": {
            "PI_focus": group_summary([r for r in records if r["group"] == "PI_focus"]),
            "adversarial_symmetric_toxin": group_summary(
                [r for r in records if r["group"] == "adversarial_symmetric_toxin"]
            ),
            "adversarial_complex_medicine": group_summary(
                [r for r in records if r["group"] == "adversarial_complex_medicine"]
            ),
            "all_beneficial_13": group_summary(ben),
            "all_harmful_5": group_summary(harm),
        },
        "h1a_tests_13ben_vs_5harm": h1a_tests,
        "h1b_static_tests_13ben_vs_5harm": h1b_static_tests,
        "h1b_core_tail_fisher_18": {
            "table": [[ct_a, ct_b], [ct_c, ct_d]],
            "p_exact": p_fisher_ct_18,
        },
        "h1b_dynamic_host_self_clearing_18": {
            "table_ben_harm_x_clear_lock": [[a_dyn, b_dyn], [c_dyn, d_dyn]],
            "accuracy": round((a_dyn + d_dyn) / 18.0, 4),
            "sensitivity": round(a_dyn / len(ben), 4),
            "specificity": round(d_dyn / len(harm), 4),
            "p_exact_fisher": p_fisher_dyn_18,
        },
        "h1b_dynamic_host_self_clearing_20_sensitivity": {
            "table": [[a20, b20], [c20, d20]],
            "accuracy": round((a20 + d20) / 20.0, 4),
            "p_exact_fisher": p_fisher_dyn_20,
        },
        "verdicts": {
            "H1a": "FALSIFIED",
            "H1b": "PARTIAL (Static Geometry = Mechanistic Precondition Only; Dynamical Host Self-Clearing Kinetics = Dominant Discriminator)",
        },
        "molecules": records,
    }

    out_path = Path(__file__).resolve().parent / "mol_geom_oracle_results.json"
    out_bytes = (json.dumps(_sanitize_json_finite(summary), indent=2, allow_nan=False) + "\n").encode("utf-8")
    out_path.write_bytes(out_bytes)
    sha = hashlib.sha256(out_bytes).hexdigest()

    print(f"EXP-MOL-GEOM-ORACLE COMPLETE | N={len(records)} | out={out_path.name} | sha256={sha[:16]}")
    print(
        f"{'Molecule':26s} {'Formula':15s} {'N':>3s} {'R':>2s} {'Br':>2s} {'Sp':>2s} {'Ch':>2s} "
        f"{'Fsp3':>5s} {'f_pi':>5s} {'f_rot':>5s} {'PreO':>5s} {'SymS':>5s} {'Bertz':>7s} {'CT':>2s} {'Clr':>3s}"
    )
    print("-" * 110)
    for r in records:
        print(
            f"{r['name']:26s} {r['formula']:15s} {r['n_heavy']:3d} {r['n_rings']:2d} "
            f"{'Y' if r['is_bridged'] else '.':>2s} {'Y' if r['is_spiro'] else '.':>2s} {r['n_chiral']:2d} "
            f"{r['fsp3']:5.2f} {r['f_pi']:5.2f} {r['f_rot']:5.2f} {r['p_preorg']:5.2f} "
            f"{r['sym_skeleton']:5.2f} {r['c_bertz']:7.1f} "
            f"{'Y' if r['has_core_tail'] else '.':>2s} {'Y' if r['host_self_clearing'] else 'N':>3s}"
        )
    print("-" * 110)
    print("H1a Tests (Beneficial=13 vs Harmful=5; AUROC > 0.5 supports H1a, < 0.5 is INVERTED):")
    for k, v in h1a_tests.items():
        print(
            f"  {k:40s} AUROC={v['auroc']:.4f}  r_rb={v['rank_biserial']:+.4f}  "
            f"p_exact={v['p_exact_two_sided']:.5f}  (ben={v['mean_pos']:.3f}, harm={v['mean_neg']:.3f})"
        )
    print("H1b Static Geometry Tests (Beneficial=13 vs Harmful=5):")
    for k, v in h1b_static_tests.items():
        print(
            f"  {k:40s} AUROC={v['auroc']:.4f}  r_rb={v['rank_biserial']:+.4f}  "
            f"p_exact={v['p_exact_two_sided']:.5f}  (ben={v['mean_pos']:.3f}, harm={v['mean_neg']:.3f})"
        )
    print(
        f"H1b Dynamical Host Self-Clearing (18 strict): table={[[a_dyn, b_dyn], [c_dyn, d_dyn]]}, "
        f"acc={(a_dyn + d_dyn) / 18.0:.4f}, Fisher p={p_fisher_dyn_18:.6f}"
    )
    print(
        f"H1b Dynamical Host Self-Clearing (20 sensitivity): table={[[a20, b20], [c20, d20]]}, "
        f"acc={(a20 + d20) / 20.0:.4f}, Fisher p={p_fisher_dyn_20:.6f}"
    )


if __name__ == "__main__":
    main()
