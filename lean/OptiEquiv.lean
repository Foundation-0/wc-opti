/-
SPDX-License-Identifier: Apache-2.0
Pure-Init Lean 4.36.0 Equivalence Certificates for `wc-opti` (HALO `opt-*` Play A).

Zero Mathlib, zero external packages, zero `Classical.choice`, zero `sorryAx`.
Proves:
  1. Exact `[gate | up]` row-block GEMM concatenation, bias fusion, and de-interleaving
     equivalence (`whitecircle/halo#267`, `src/wc_opti/glu_combine.py`).
  2. Exact `FrozenExpertBank` memoization invariance, cache soundness preservation,
     LRU tail eviction soundness, and key-mismatch non-aliasing (`src/wc_opti/frozen_bank_cache.py`).
  3. Exact sequence-packing token conservation and `silitok` BOS prefix preservation
     (`src/wc_opti/silitok_pack.py`).
  4. Anti-vacuity witness theorems rejecting swapped `[up | gate]` and missing BOS.
-/

namespace WcOpti

-- ============================================================================
-- 1. [gate | up] 1-GEMM Row-Block Concatenation, Bias Fusion & De-interleaving
-- ============================================================================

/-- Exact integer inner product of two vectors. -/
def dot : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dot as bs

/-- Matrix-vector product where each row of `W` is an output neuron weight vector. -/
def matVec (W : List (List Int)) (x : List Int) : List Int :=
  W.map (fun row => dot row x)

/-- Elementwise vector addition. -/
def vecAdd : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a + b) :: vecAdd as bs

/-- Split a concatenated `[gate | up]` activation vector at width `m`. -/
def splitConcat (m : Nat) (v : List Int) : List Int × List Int :=
  (v.take m, v.drop m)

/-- Interleave two equal-length row blocks: `[g0, u0, g1, u1, ...]`. -/
def interleave : List (List Int) → List (List Int) → List (List Int)
  | [], _ => []
  | _, [] => []
  | g :: gs, u :: us => g :: u :: interleave gs us

/-- De-interleave `[g0, u0, g1, u1, ...]` into `([g0, g1, ...], [u0, u1, ...])`. -/
def deinterleave : List (List Int) → List (List Int) × List (List Int)
  | [] => ([], [])
  | [g] => ([g], [])
  | g :: u :: rest =>
      let (gs, us) := deinterleave rest
      (g :: gs, u :: us)

theorem matVec_append (Wg Wu : List (List Int)) (x : List Int) :
    matVec (Wg ++ Wu) x = matVec Wg x ++ matVec Wu x := by
  simp [matVec, List.map_append]

theorem matVec_length (W : List (List Int)) (x : List Int) :
    (matVec W x).length = W.length := by
  simp [matVec]

theorem take_append_exact {α : Type} (xs ys : List α) :
    (xs ++ ys).take xs.length = xs := by
  induction xs with
  | nil => rfl
  | cons a as ih => simp [ih]

theorem drop_append_exact {α : Type} (xs ys : List α) :
    (xs ++ ys).drop xs.length = ys := by
  induction xs with
  | nil => rfl
  | cons a as ih => simp [ih]

/-- Core 1-GEMM `[gate | up]` equivalence: one GEMM on `Wg ++ Wu` split at `Wg.length`
    equals two separate GEMMs `(matVec Wg x, matVec Wu x)`. -/
theorem split_concat_gemm_equiv (Wg Wu : List (List Int)) (x : List Int) :
    splitConcat Wg.length (matVec (Wg ++ Wu) x) = (matVec Wg x, matVec Wu x) := by
  unfold splitConcat
  rw [matVec_append]
  have hlen : (matVec Wg x).length = Wg.length := matVec_length Wg x
  rw [← hlen, take_append_exact, drop_append_exact]

theorem vecAdd_length (a b : List Int) (h : a.length = b.length) :
    (vecAdd a b).length = a.length := by
  induction a generalizing b with
  | nil =>
      cases b with
      | nil => rfl
      | cons _ _ => cases h
  | cons x xs ih =>
      cases b with
      | nil => cases h
      | cons y ys =>
          have h' : xs.length = ys.length := Nat.succ.inj h
          change (vecAdd xs ys).length + 1 = xs.length + 1
          rw [ih ys h']

theorem vecAdd_append (a1 a2 b1 b2 : List Int) (h : a1.length = b1.length) :
    vecAdd (a1 ++ a2) (b1 ++ b2) = vecAdd a1 b1 ++ vecAdd a2 b2 := by
  induction a1 generalizing b1 with
  | nil =>
      cases b1 with
      | nil => rfl
      | cons _ _ => cases h
  | cons x xs ih =>
      cases b1 with
      | nil => cases h
      | cons y ys =>
          have h' : xs.length = ys.length := Nat.succ.inj h
          change (x + y) :: vecAdd (xs ++ a2) (ys ++ b2) = (x + y) :: (vecAdd xs ys ++ vecAdd a2 b2)
          rw [ih ys h']

/-- Fused 1-GEMM + fused bias equivalence (`halo#267` with `gate_up_proj_bias`). -/
theorem split_concat_gemm_bias_equiv
    (Wg Wu : List (List Int)) (bg bu x : List Int) (hbg : Wg.length = bg.length) :
    splitConcat Wg.length (vecAdd (matVec (Wg ++ Wu) x) (bg ++ bu)) =
      (vecAdd (matVec Wg x) bg, vecAdd (matVec Wu x) bu) := by
  unfold splitConcat
  rw [matVec_append]
  have h1 : (matVec Wg x).length = bg.length := by rw [matVec_length, hbg]
  rw [vecAdd_append (matVec Wg x) (matVec Wu x) bg bu h1]
  have h2 : (vecAdd (matVec Wg x) bg).length = Wg.length := by
    rw [vecAdd_length _ _ h1, matVec_length]
  rw [← h2, take_append_exact, drop_append_exact]

/-- De-interleaving an interleaved `[g0, u0, g1, u1, ...]` checkpoint recovers `(Wg, Wu)`. -/
theorem deinterleave_interleave (Wg Wu : List (List Int)) (h : Wg.length = Wu.length) :
    deinterleave (interleave Wg Wu) = (Wg, Wu) := by
  induction Wg generalizing Wu with
  | nil =>
      cases Wu with
      | nil => rfl
      | cons _ _ => cases h
  | cons g gs ih =>
      cases Wu with
      | nil => cases h
      | cons u us =>
          have h' : gs.length = us.length := Nat.succ.inj h
          change (let (gs', us') := deinterleave (interleave gs us); (g :: gs', u :: us')) = (g :: gs, u :: us)
          rw [ih us h']

/-- End-to-end `#267` adoption theorem: de-interleave once, concatenate `[Wg | Wu]`,
    run ONE GEMM, and split -> identical to dual-GEMM `(matVec Wg x, matVec Wu x)`. -/
theorem deinterleave_concat_gemm_equiv
    (Wg Wu : List (List Int)) (x : List Int) (h : Wg.length = Wu.length) :
    let (dg, du) := deinterleave (interleave Wg Wu)
    splitConcat dg.length (matVec (dg ++ du) x) = (matVec Wg x, matVec Wu x) := by
  rw [deinterleave_interleave Wg Wu h]
  exact split_concat_gemm_equiv Wg Wu x

-- ============================================================================
-- 2. FrozenExpertBank Memoization & Cache-Key Invariance
-- ============================================================================

/-- Exact content-addressed cache key matching `src/wc_opti/frozen_bank_cache.py`. -/
structure BankKey where
  bankId     : Nat
  digest     : Nat
  formatId   : Nat
  dtypeId    : Nat
  transposed : Bool
  deriving DecidableEq

/-- Association-list cache model (head = most recently used). -/
abbrev BankCache (W : Type) := List (BankKey × W)

def cacheLookup {W : Type} : BankCache W → BankKey → Option W
  | [], _ => none
  | (k', v) :: rest, k => if k' = k then some v else cacheLookup rest k

/-- Invariant: every entry stored in the cache equals the pure reference dequantizer. -/
def CacheSound {W : Type} (deq : BankKey → W) (c : BankCache W) : Prop :=
  ∀ k v, cacheLookup c k = some v → v = deq k

/-- Memoized bank dequantization returning `(weight, updated_cache)`. -/
def cachedDequant {W : Type} (deq : BankKey → W) (c : BankCache W) (k : BankKey) : W × BankCache W :=
  match cacheLookup c k with
  | some v => (v, c)
  | none =>
      let v := deq k
      (v, (k, v) :: c)

/-- Drop oldest (LRU tail) entry when cache hits VRAM budget. -/
def evictOldest {W : Type} : BankCache W → BankCache W
  | [] => []
  | [_] => []
  | x :: xs => x :: evictOldest xs

theorem empty_cache_sound {W : Type} (deq : BankKey → W) :
    CacheSound deq ([] : BankCache W) := by
  intro k v h
  cases h

/-- Core FrozenBank cache equivalence: hit or miss returns exact `deq k`. -/
theorem cachedDequant_equiv {W : Type} (deq : BankKey → W) (c : BankCache W) (k : BankKey)
    (hs : CacheSound deq c) :
    (cachedDequant deq c k).1 = deq k := by
  unfold cachedDequant
  cases h : cacheLookup c k with
  | none => rfl
  | some v => exact hs k v h

/-- Updating the cache on hit or miss preserves `CacheSound`. -/
theorem cachedDequant_preserves_sound {W : Type} (deq : BankKey → W) (c : BankCache W) (k : BankKey)
    (hs : CacheSound deq c) :
    CacheSound deq (cachedDequant deq c k).2 := by
  unfold cachedDequant
  cases h : cacheLookup c k with
  | some v => exact hs
  | none =>
      intro k' v' hlook
      unfold cacheLookup at hlook
      split at hlook
      · rename_i heq
        cases hlook
        rw [heq]
      · exact hs k' v' hlook

/-- Helper: every entry surviving tail eviction existed at the same key before eviction. -/
theorem lookup_evictOldest_some {W : Type} (c : BankCache W) (k : BankKey) (v : W) :
    cacheLookup (evictOldest c) k = some v → cacheLookup c k = some v := by
  induction c with
  | nil => intro h; cases h
  | cons entry rest ih =>
      cases rest with
      | nil => intro h; cases h
      | cons next tail =>
          intro h
          have h' : (if entry.1 = k then some entry.2 else cacheLookup (evictOldest (next :: tail)) k) = some v := h
          change (if entry.1 = k then some entry.2 else cacheLookup (next :: tail) k) = some v
          split at h'
          · rename_i heq; simp [heq, h']
          · rename_i hne; simp [hne, ih h']

/-- LRU eviction strictly preserves `CacheSound`. -/
theorem evictOldest_preserves_sound {W : Type} (deq : BankKey → W) (c : BankCache W)
    (hs : CacheSound deq c) :
    CacheSound deq (evictOldest c) := by
  intro k v h
  exact hs k v (lookup_evictOldest_some c k v h)

/-- Any difference in `BankKey` (bankId, digest, format, dtype, transpose) prevents stale hit. -/
theorem key_mismatch_no_stale_hit {W : Type} (c : BankCache W) (k1 k2 : BankKey) (v1 : W)
    (hne : k1 ≠ k2) :
    cacheLookup ((k1, v1) :: c) k2 = cacheLookup c k2 := by
  change (if k1 = k2 then some v1 else cacheLookup c k2) = cacheLookup c k2
  simp [hne]

-- ============================================================================
-- 3. Sequence Packing Token Conservation & BOS Prefix Preservation (`silitok`)
-- ============================================================================

/-- Total token count in a list of documents. -/
def docTokens : List (List Nat) → Nat
  | [] => 0
  | d :: ds => d.length + docTokens ds

/-- Total token count across all packed bins. -/
def binTokens : List (List (List Nat)) → Nat
  | [] => 0
  | b :: bs => docTokens b + binTokens bs

/-- Place `doc` into bin `idx` (or append a new bin if `idx >= bins.length`). -/
def placeInBin : List (List (List Nat)) → Nat → List Nat → List (List (List Nat))
  | [], _, doc => [[doc]]
  | b :: bs, 0, doc => (doc :: b) :: bs
  | b :: bs, n + 1, doc => b :: placeInBin bs n doc

/-- Packing a document into any bin conserves exact total token count (zero silent drops). -/
theorem placeInBin_preserves_tokens (bins : List (List (List Nat))) (idx : Nat) (doc : List Nat) :
    binTokens (placeInBin bins idx doc) = binTokens bins + doc.length := by
  induction bins generalizing idx with
  | nil => simp [placeInBin, binTokens, docTokens]
  | cons b bs ih =>
      cases idx with
      | zero =>
          simp [placeInBin, binTokens, docTokens]
          omega
      | succ n =>
          simp [placeInBin, binTokens, ih n]
          omega

/-- Predicate: every document in a bin starts with `bos`. -/
def BinHasBos (bos : Nat) : List (List Nat) → Prop
  | [] => True
  | d :: ds => d.head? = some bos ∧ BinHasBos bos ds

/-- Predicate: every packed bin satisfies `BinHasBos bos`. -/
def AllBinsHaveBos (bos : Nat) : List (List (List Nat)) → Prop
  | [] => True
  | b :: bs => BinHasBos bos b ∧ AllBinsHaveBos bos bs

/-- Placing a BOS-valid document into any bin preserves `AllBinsHaveBos`. -/
theorem placeInBin_preserves_bos (bos : Nat) (bins : List (List (List Nat))) (idx : Nat)
    (doc : List Nat) (hbins : AllBinsHaveBos bos bins) (hdoc : doc.head? = some bos) :
    AllBinsHaveBos bos (placeInBin bins idx doc) := by
  induction bins generalizing idx with
  | nil =>
      exact ⟨⟨hdoc, trivial⟩, trivial⟩
  | cons b bs ih =>
      cases idx with
      | zero =>
          exact ⟨⟨hdoc, hbins.1⟩, hbins.2⟩
      | succ n =>
          exact ⟨hbins.1, ih n hbins.2⟩

-- ============================================================================
-- 4. Anti-Vacuity Counterexample Witnesses
-- ============================================================================

/-- Swapping `[up | gate]` breaks `[gate | up]` equivalence (non-vacuity check). -/
theorem swapped_gate_up_not_equiv :
    splitConcat 1 (matVec ([[0, 1]] ++ [[1, 0]]) [2, 5]) ≠
      (matVec [[1, 0]] [2, 5], matVec [[0, 1]] [2, 5]) := by
  decide

/-- Missing Gemma-4 `BOS=2` is rejected by the `head? = some 2` contract. -/
theorem missing_bos_rejected : ¬ (([31, 42] : List Nat).head? = some 2) := by
  decide

end WcOpti
