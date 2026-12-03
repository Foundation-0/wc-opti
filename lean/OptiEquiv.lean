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

-- ============================================================================
-- 5. Unnormalized Integer Hadamard Orthogonality (H4, H16 = H4 ⊗ H4, Dyadic)
-- ============================================================================

/-- Unnormalized 4x4 Walsh-Hadamard matrix over `Int` (zero square roots). -/
def H4 : List (List Int) :=
  [ [ 1,  1,  1,  1],
    [ 1, -1,  1, -1],
    [ 1,  1, -1, -1],
    [ 1, -1, -1,  1] ]

/-- Multiply every entry of a row by an integer scalar. -/
def scaleRow (c : Int) (row : List Int) : List Int :=
  row.map (fun x => c * x)

/-- Pure structural `flatMap` over lists (0 axioms). -/
def listFlatMap {α β : Type} (f : α → List β) : List α → List β
  | [] => []
  | a :: as => f a ++ listFlatMap f as

/-- Pure structural indexed lookup defaulting to `0` (0 axioms). -/
def listGet0 : List Int → Nat → Int
  | [], _ => 0
  | a :: _, 0 => a
  | _ :: as, n + 1 => listGet0 as n

/-- Kronecker product of two integer rows. -/
def kronRow (a b : List Int) : List Int :=
  listFlatMap (fun x => scaleRow x b) a

/-- Kronecker product of two integer matrices. -/
def kron (A B : List (List Int)) : List (List Int) :=
  listFlatMap (fun ra => B.map (fun rb => kronRow ra rb)) A

/-- Unnormalized 16x16 Hadamard matrix `H16 = H4 ⊗ H4` over `Int`. -/
def H16 : List (List Int) :=
  kron H4 H4

/-- Column extraction helper for matrix transpose (Pure-Init, total, 0 axioms). -/
def matCol (A : List (List Int)) (j : Nat) : List Int :=
  A.map (fun row => listGet0 row j)

/-- Transpose of an `m x n` integer matrix starting at column `j` for `rem` columns. -/
def transposeFrom (A : List (List Int)) : Nat → Nat → List (List Int)
  | _, 0 => []
  | j, rem + 1 => matCol A j :: transposeFrom A (j + 1) rem

/-- Transpose of a matrix using the width of its first row. -/
def transpose (A : List (List Int)) : List (List Int) :=
  match A with
  | [] => []
  | r :: _ => transposeFrom A 0 r.length

/-- Matrix multiplication `A * B` via exact integer `dot` against columns of `B`. -/
def matMul (A B : List (List Int)) : List (List Int) :=
  let Bt := transpose B
  A.map (fun ra => Bt.map (fun cb => dot ra cb))

/-- Standard basis vector of length `n` with `s` at index `k` and `0` elsewhere. -/
def unitVec : Nat → Nat → Int → List Int
  | _, 0, _ => []
  | 0, n + 1, s => s :: List.replicate n 0
  | k + 1, n + 1, s => 0 :: unitVec k n s

/-- Rows `k .. k + rem - 1` of the `n x n` scaled identity `s * I_n`. -/
def scaledIdFrom (n : Nat) (s : Int) : Nat → Nat → List (List Int)
  | _, 0 => []
  | k, rem + 1 => unitVec k n s :: scaledIdFrom n s (k + 1) rem

/-- Scaled `n x n` integer identity matrix `s * I_n`. -/
def scaledId (n : Nat) (s : Int) : List (List Int) :=
  scaledIdFrom n s 0 n

/-- Predicate: every row of `A` has exact width `n`. -/
def AllRowsLen (n : Nat) : List (List Int) → Prop
  | [] => True
  | r :: rs => r.length = n ∧ AllRowsLen n rs

/-- Exact symmetry `H4^T = H4` (0 axioms). -/
theorem H4_symm : transpose H4 = H4 := rfl

/-- Exact unnormalized orthogonality `H4^T * H4 = 4 * I_4` (0 axioms, 0 square roots). -/
theorem H4_orthog : matMul (transpose H4) H4 = scaledId 4 4 := rfl

/-- Exact symmetry `H16^T = H16` for `H16 = H4 ⊗ H4` (0 axioms). -/
theorem H16_symm : transpose H16 = H16 := rfl

private theorem dot_append_0ax (a1 a2 b1 b2 : List Int) (h : a1.length = b1.length) :
    dot (a1 ++ a2) (b1 ++ b2) = dot a1 b1 + dot a2 b2 := by
  induction a1 generalizing b1 with
  | nil =>
      cases b1 with
      | nil =>
          change dot a2 b2 = 0 + dot a2 b2
          rw [Int.zero_add]
      | cons _ _ => cases h
  | cons x xs ih =>
      cases b1 with
      | nil => cases h
      | cons y ys =>
          have h' : xs.length = ys.length := Nat.succ.inj h
          change x * y + dot (xs ++ a2) (ys ++ b2) = (x * y + dot xs ys) + dot a2 b2
          rw [ih ys h', Int.add_assoc]

private theorem listLength_map {α β : Type} (f : α → β) (xs : List α) :
    (xs.map f).length = xs.length := by
  induction xs with
  | nil => rfl
  | cons _ as ih =>
      change (as.map f).length + 1 = as.length + 1
      rw [ih]

private theorem dot_scaleRow_both (x y : Int) (a2 b2 : List Int) (h2 : a2.length = b2.length) :
    dot (scaleRow x a2) (scaleRow y b2) = (x * y) * dot a2 b2 := by
  induction a2 generalizing b2 with
  | nil =>
      cases b2 with
      | nil =>
          change (0 : Int) = (x * y) * 0
          rw [Int.mul_zero]
      | cons _ _ => cases h2
  | cons p ps ih =>
      cases b2 with
      | nil => cases h2
      | cons q qs =>
          have h2' : ps.length = qs.length := Nat.succ.inj h2
          change (x * p) * (y * q) + dot (scaleRow x ps) (scaleRow y qs) =
            (x * y) * (p * q + dot ps qs)
          rw [ih qs h2', Int.mul_add]
          have hcomm : (x * p) * (y * q) = (x * y) * (p * q) := by
            rw [Int.mul_assoc, Int.mul_left_comm p y q, ← Int.mul_assoc]
          rw [hcomm]

/-- General Kronecker inner-product factorization `⟨a1 ⊗ a2, b1 ⊗ b2⟩ = ⟨a1, b1⟩ * ⟨a2, b2⟩` (<= [propext]). -/
theorem dot_kronRow (a1 a2 b1 b2 : List Int) (h1 : a1.length = b1.length) (h2 : a2.length = b2.length) :
    dot (kronRow a1 a2) (kronRow b1 b2) = dot a1 b1 * dot a2 b2 := by
  induction a1 generalizing b1 with
  | nil =>
      cases b1 with
      | nil =>
          change (0 : Int) = 0 * dot a2 b2
          rw [Int.zero_mul]
      | cons _ _ => cases h1
  | cons x xs ih =>
      cases b1 with
      | nil => cases h1
      | cons y ys =>
          have h1' : xs.length = ys.length := Nat.succ.inj h1
          have hsc : (scaleRow x a2).length = (scaleRow y b2).length := by
            change (a2.map (fun z => x * z)).length = (b2.map (fun z => y * z)).length
            rw [listLength_map, listLength_map, h2]
          change dot (scaleRow x a2 ++ kronRow xs a2) (scaleRow y b2 ++ kronRow ys b2) =
            (x * y + dot xs ys) * dot a2 b2
          rw [dot_append_0ax _ _ _ _ hsc, ih ys h1', dot_scaleRow_both x y a2 b2 h2, Int.add_mul]

/-- Exact unnormalized orthogonality `H16^T * H16 = 16 * I_16` via `H16_symm` + `H4` (0 axioms, 0 square roots). -/
theorem H16_orthog : matMul (transpose H16) H16 = scaledId 16 16 := by
  unfold matMul
  rw [H16_symm]
  -- Evaluate `H16.map (fun ra => H16.map (fun rb => dot ra rb))` without re-transposing H16
  rfl

private theorem dot_comm (u v : List Int) : dot u v = dot v u := by
  induction u generalizing v with
  | nil => cases v <;> rfl
  | cons a as ih =>
      cases v with
      | nil => rfl
      | cons b bs =>
          change a * b + dot as bs = b * a + dot bs as
          rw [Int.mul_comm a b, ih bs]

private theorem dot_zeros_left (n : Nat) (x : List Int) :
    dot (List.replicate n 0) x = 0 := by
  induction n generalizing x with
  | zero => rfl
  | succ k ih =>
      cases x with
      | nil => rfl
      | cons a as =>
          change 0 * a + dot (List.replicate k 0) as = 0
          rw [Int.zero_mul, Int.zero_add, ih as]

private theorem dot_vecAdd_left (u v x : List Int) (h : u.length = v.length) :
    dot (vecAdd u v) x = dot u x + dot v x := by
  induction u generalizing v x with
  | nil =>
      cases v with
      | nil => cases x <;> rfl
      | cons _ _ => cases h
  | cons a as ih =>
      cases v with
      | nil => cases h
      | cons b bs =>
          have h' : as.length = bs.length := Nat.succ.inj h
          cases x with
          | nil => rfl
          | cons c cs =>
              change (a + b) * c + dot (vecAdd as bs) cs = (a * c + dot as cs) + (b * c + dot bs cs)
              rw [ih bs cs h', Int.add_mul]
              rw [Int.add_assoc (a * c) (b * c) (dot as cs + dot bs cs)]
              rw [Int.add_left_comm (b * c) (dot as cs) (dot bs cs)]
              rw [← Int.add_assoc (a * c) (dot as cs)]

private theorem dot_scaleRow_left (c : Int) (u x : List Int) :
    dot (scaleRow c u) x = c * dot u x := by
  induction u generalizing x with
  | nil =>
      change (0 : Int) = c * 0
      rw [Int.mul_zero]
  | cons a as ih =>
      cases x with
      | nil =>
          change (0 : Int) = c * 0
          rw [Int.mul_zero]
      | cons b bs =>
          change (c * a) * b + dot (scaleRow c as) bs = c * (a * b + dot as bs)
          rw [ih bs, Int.mul_add, Int.mul_assoc]

private theorem dot_scaleRow_right (r x : List Int) (c : Int) :
    dot r (scaleRow c x) = c * dot r x := by
  rw [dot_comm, dot_scaleRow_left, dot_comm]

private theorem matVec_transposeFrom_nil (j rem : Nat) :
    matVec (transposeFrom [] j rem) [] = List.replicate rem 0 := by
  induction rem generalizing j with
  | zero => rfl
  | succ k ih =>
      change (0 : Int) :: matVec (transposeFrom [] (j + 1) k) [] = 0 :: List.replicate k 0
      rw [ih (j + 1)]

private theorem listDrop_nil_of_le (xs : List Int) (j : Nat) (h : xs.length ≤ j) :
    xs.drop j = [] := by
  induction xs generalizing j with
  | nil =>
      cases j <;> rfl
  | cons _ as ih =>
      cases j with
      | zero => cases h
      | succ k => exact ih k (Nat.le_of_succ_le_succ h)

private theorem listAppend_assoc {α : Type} (xs ys zs : List α) :
    (xs ++ ys) ++ zs = xs ++ (ys ++ zs) := by
  induction xs with
  | nil => rfl
  | cons a as ih =>
      change a :: ((as ++ ys) ++ zs) = a :: (as ++ (ys ++ zs))
      rw [ih]

private theorem matVec_length_0ax (W : List (List Int)) (x : List Int) :
    (matVec W x).length = W.length :=
  listLength_map (fun row => dot row x) W

private theorem matVec_transposeFrom_cons
    (b : List Int) (bs : List (List Int)) (c : Int) (cs : List Int)
    (j rem : Nat) (hrem : j + rem = b.length) :
    matVec (transposeFrom (b :: bs) j rem) (c :: cs) =
      vecAdd (scaleRow c (b.drop j)) (matVec (transposeFrom bs j rem) cs) := by
  induction rem generalizing j with
  | zero =>
      have hge : b.length ≤ j := by
        rw [← hrem, Nat.add_zero]
        exact Nat.le_refl j
      have hdrop : b.drop j = [] := listDrop_nil_of_le b j hge
      rw [hdrop]
      rfl
  | succ k ih =>
      have hlt : j < b.length := by
        rw [← hrem]
        exact Nat.lt_of_lt_of_le (Nat.lt_succ_self j) (Nat.add_le_add_left (Nat.succ_le_succ (Nat.zero_le k)) j)
      have hdrop : b.drop j = listGet0 b j :: b.drop (j + 1) := by
        clear ih hrem
        induction b generalizing j with
        | nil => cases hlt
        | cons x xs ihb =>
            cases j with
            | zero => rfl
            | succ m =>
                exact ihb m (Nat.lt_of_succ_lt_succ hlt)
      have hrem' : (j + 1) + k = b.length := by
        rw [Nat.add_assoc, Nat.add_comm 1 k, ← Nat.add_assoc]
        exact hrem
      change (listGet0 b j * c + dot (matCol bs j) cs) :: matVec (transposeFrom (b :: bs) (j + 1) k) (c :: cs) = _
      rw [hdrop, ih (j + 1) hrem']
      change (listGet0 b j * c + dot (matCol bs j) cs) :: _ = (c * listGet0 b j + dot (matCol bs j) cs) :: _
      rw [Int.mul_comm (listGet0 b j) c]
      rfl

private theorem length_matVec_transposeFrom (B : List (List Int)) (row : List Int) (j rem : Nat) :
    (matVec (transposeFrom B j rem) row).length = rem := by
  induction rem generalizing j with
  | zero => rfl
  | succ k ih =>
      change (matVec (transposeFrom B (j + 1) k) row).length + 1 = k + 1
      rw [ih (j + 1)]

/-- Core adjoint identity: `⟨row, B x⟩ = ⟨B^T row, x⟩` for integer matrices (<= [propext]). -/
theorem dot_matVec_transpose
    (B : List (List Int)) (row x : List Int)
    (hrow : row.length = B.length) (hB : AllRowsLen x.length B) :
    dot row (matVec B x) = dot (matVec (transposeFrom B 0 x.length) row) x := by
  induction B generalizing row with
  | nil =>
      cases row with
      | nil =>
          rw [matVec_transposeFrom_nil, dot_zeros_left]
          rfl
      | cons _ _ => cases hrow
  | cons b bs ih =>
      cases row with
      | nil => cases hrow
      | cons c cs =>
          have hrow' : cs.length = bs.length := Nat.succ.inj hrow
          have hb : b.length = x.length := hB.1
          have hbs : AllRowsLen x.length bs := hB.2
          have hrem : 0 + x.length = b.length := by rw [Nat.zero_add, hb]
          change c * dot b x + dot cs (matVec bs x) = _
          rw [ih cs hrow' hbs]
          rw [matVec_transposeFrom_cons b bs c cs 0 x.length hrem]
          have hlen_eq : (scaleRow c (b.drop 0)).length = (matVec (transposeFrom bs 0 x.length) cs).length := by
            rw [length_matVec_transposeFrom]
            change (b.map (fun z => c * z)).length = x.length
            rw [listLength_map, hb]
          rw [dot_vecAdd_left _ _ x hlen_eq]
          change c * dot b x + dot (matVec (transposeFrom bs 0 x.length) cs) x =
            dot (scaleRow c b) x + dot (matVec (transposeFrom bs 0 x.length) cs) x
          rw [dot_scaleRow_left]

private theorem matVec_matVec_aux
    (A B : List (List Int)) (x : List Int)
    (hA : AllRowsLen B.length A) (hB : AllRowsLen x.length B) :
    matVec A (matVec B x) = matVec (A.map (fun ra => (transposeFrom B 0 x.length).map (fun cb => dot ra cb))) x := by
  induction A with
  | nil => rfl
  | cons ra ras ih =>
      change dot ra (matVec B x) :: matVec ras (matVec B x) =
        dot ((transposeFrom B 0 x.length).map (fun cb => dot ra cb)) x :: _
      rw [ih hA.2, dot_matVec_transpose B ra x hA.1 hB]
      have hcol : ∀ cols : List (List Int), cols.map (fun cb => dot cb ra) = cols.map (fun cb => dot ra cb) := by
        intro cols
        induction cols with
        | nil => rfl
        | cons u us ihc =>
            change dot u ra :: us.map (fun cb => dot cb ra) = dot ra u :: us.map (fun cb => dot ra cb)
            rw [dot_comm u ra, ihc]
      change dot ((transposeFrom B 0 x.length).map (fun cb => dot cb ra)) x :: _ = _
      rw [hcol]
      rfl

private theorem dot_unitVec_head (k : Nat) (s : Int) (xs : List Int) :
    dot (unitVec k xs.length s) xs = s * listGet0 xs k := by
  induction xs generalizing k with
  | nil =>
      cases k with
      | zero =>
          change (0 : Int) = s * 0
          rw [Int.mul_zero]
      | succ _ =>
          change (0 : Int) = s * 0
          rw [Int.mul_zero]
  | cons a as ih =>
      cases k with
      | zero =>
          change s * a + dot (List.replicate as.length 0) as = s * a
          rw [dot_zeros_left, Int.add_zero]
      | succ m =>
          change 0 * a + dot (unitVec m as.length s) as = s * listGet0 as m
          rw [Int.zero_mul, Int.zero_add, ih m]

private theorem matVec_scaledIdFrom (s : Int) (x : List Int) (k rem : Nat) (h : k + rem = x.length) :
    matVec (scaledIdFrom x.length s k rem) x = scaleRow s (x.drop k) := by
  induction rem generalizing k with
  | zero =>
      have hle : x.length ≤ k := by
        rw [← h, Nat.add_zero]
        exact Nat.le_refl k
      rw [listDrop_nil_of_le x k hle]
      rfl
  | succ m ih =>
      have hlt : k < x.length := by
        rw [← h]
        exact Nat.lt_of_lt_of_le (Nat.lt_succ_self k) (Nat.add_le_add_left (Nat.succ_le_succ (Nat.zero_le m)) k)
      have hdrop : x.drop k = listGet0 x k :: x.drop (k + 1) := by
        clear ih h
        induction x generalizing k with
        | nil => cases hlt
        | cons a as ihx =>
            cases k with
            | zero => rfl
            | succ j => exact ihx j (Nat.lt_of_succ_lt_succ hlt)
      have h' : (k + 1) + m = x.length := by
        rw [← h, Nat.add_assoc, Nat.add_comm 1 m, ← Nat.add_assoc]
      change dot (unitVec k x.length s) x :: matVec (scaledIdFrom x.length s (k + 1) m) x = _
      rw [dot_unitVec_head, ih (k + 1) h', hdrop]
      rfl

private theorem matVec_scaledId (n : Nat) (s : Int) (x : List Int) (hx : x.length = n) :
    matVec (scaledId n s) x = scaleRow s x := by
  rw [← hx]
  exact matVec_scaledIdFrom s x 0 x.length (Nat.zero_add x.length)

private theorem H4_rows_len : AllRowsLen 4 H4 :=
  ⟨rfl, rfl, rfl, rfl, trivial⟩

private theorem H16_rows_len : AllRowsLen 16 H16 := by
  exact ⟨rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, rfl, trivial⟩

private theorem div_scaleRow_cancel (s : Int) (hne : s ≠ 0) (x : List Int) :
    (scaleRow s x).map (fun v => v / s) = x := by
  induction x with
  | nil => rfl
  | cons a as ih =>
      change (s * a) / s :: (scaleRow s as).map (fun v => v / s) = a :: as
      rw [Int.mul_ediv_cancel_left a hne, ih]

/-- Universal `H4` roundtrip + exact dyadic `2^-1 * 2^-1 = 2^-2` recovery (<= [propext]). -/
theorem H4_roundtrip_dyadic (x : List Int) (hx : x.length = 4) :
    matVec H4 (matVec H4 x) = scaleRow 4 x ∧
      (matVec H4 (matVec H4 x)).map (fun v => v / (2 ^ 2 : Int)) = x := by
  have h1 : matVec H4 (matVec H4 x) = scaleRow 4 x := by
    have hB : AllRowsLen x.length H4 := hx ▸ H4_rows_len
    have hmul := matVec_matVec_aux H4 H4 x H4_rows_len hB
    rw [hmul]
    have htr : transposeFrom H4 0 x.length = transpose H4 := by rw [hx]; rfl
    rw [htr]
    change matVec (matMul H4 H4) x = scaleRow 4 x
    have hsym : matMul H4 H4 = scaledId 4 4 := by
      have h := H4_orthog
      rw [H4_symm] at h
      exact h
    rw [hsym]
    exact matVec_scaledId 4 4 x hx
  refine ⟨h1, ?_⟩
  rw [h1]
  exact div_scaleRow_cancel 4 (by decide) x

/-- Universal `H16 = H4 ⊗ H4` roundtrip + exact dyadic `2^-2 * 2^-2 = 2^-4` recovery (<= [propext]). -/
theorem H16_roundtrip_dyadic (x : List Int) (hx : x.length = 16) :
    matVec H16 (matVec H16 x) = scaleRow 16 x ∧
      (matVec H16 (matVec H16 x)).map (fun v => v / (2 ^ 4 : Int)) = x := by
  have h1 : matVec H16 (matVec H16 x) = scaleRow 16 x := by
    have hB : AllRowsLen x.length H16 := hx ▸ H16_rows_len
    have hmul := matVec_matVec_aux H16 H16 x H16_rows_len hB
    rw [hmul]
    have htr : transposeFrom H16 0 x.length = transpose H16 := by rw [hx]; rfl
    rw [htr]
    change matVec (matMul H16 H16) x = scaleRow 16 x
    have hsym : matMul H16 H16 = scaledId 16 16 := by
      have h := H16_orthog
      rw [H16_symm] at h
      exact h
    rw [hsym]
    exact matVec_scaledId 16 16 x hx
  refine ⟨h1, ?_⟩
  rw [h1]
  exact div_scaleRow_cancel 16 (by decide) x

/-- Exact bilinear inner-product scaling for `H4`: `⟨H4 x, H4 y⟩ = 4 ⟨x, y⟩` (<= [propext]). -/
theorem H4_dot_scale4 (x y : List Int) (hx : x.length = 4) (hy : y.length = 4) :
    dot (matVec H4 x) (matVec H4 y) = 4 * dot x y := by
  have hlen : (matVec H4 x).length = H4.length := matVec_length_0ax H4 x
  have hB : AllRowsLen y.length H4 := hy ▸ H4_rows_len
  rw [dot_matVec_transpose H4 (matVec H4 x) y hlen hB]
  have htr : transposeFrom H4 0 y.length = H4 := by rw [hy]; exact H4_symm
  rw [htr, (H4_roundtrip_dyadic x hx).1, dot_scaleRow_left]

/-- Exact bilinear inner-product scaling for `H16`: `⟨H16 x, H16 y⟩ = 16 ⟨x, y⟩` (<= [propext]). -/
theorem H16_dot_scale16 (x y : List Int) (hx : x.length = 16) (hy : y.length = 16) :
    dot (matVec H16 x) (matVec H16 y) = 16 * dot x y := by
  have hlen : (matVec H16 x).length = H16.length := matVec_length_0ax H16 x
  have hB : AllRowsLen y.length H16 := hy ▸ H16_rows_len
  rw [dot_matVec_transpose H16 (matVec H16 x) y hlen hB]
  have htr : transposeFrom H16 0 y.length = H16 := by rw [hy]; exact H16_symm
  rw [htr, (H16_roundtrip_dyadic x hx).1, dot_scaleRow_left]

/-- Exact integer Parseval energy scaling for `H4`: `||H4 x||^2 = 4 ||x||^2` (<= [propext]). -/
theorem H4_parseval_energy (x : List Int) (hx : x.length = 4) :
    dot (matVec H4 x) (matVec H4 x) = 4 * dot x x :=
  H4_dot_scale4 x x hx hx

/-- Exact integer Parseval energy scaling for `H16`: `||H16 x||^2 = 16 ||x||^2` (<= [propext]). -/
theorem H16_parseval_energy (x : List Int) (hx : x.length = 16) :
    dot (matVec H16 x) (matVec H16 x) = 16 * dot x x :=
  H16_dot_scale16 x x hx hx

/-- Anti-vacuity witness: perturbing one sign in `H4` breaks `H^T H = 4 I_4` (0 axioms). -/
theorem perturbed_H4_not_orthog :
    let Hbad : List (List Int) :=
      [ [ 1,  1,  1,  1],
        [ 1,  1,  1, -1],
        [ 1,  1, -1, -1],
        [ 1, -1, -1,  1] ]
    matMul (transpose Hbad) Hbad ≠ scaledId 4 4 := by
  decide

-- ============================================================================
-- 6. Quotient Trace Conjugacy & `pack_bfd_arrow` Multiset / Partition Invariants
-- ============================================================================

/-- Execute a deterministic transition system over an action trace. -/
def runTrace {S A O : Type} (step : S → A → O × S) : S → List A → List O × S
  | s, [] => ([], s)
  | s, a :: rest =>
      let res := step s a
      let tail := runTrace step res.2 rest
      (res.1 :: tail.1, tail.2)

/-- Zero-axiom finite-trace quotient conjugacy: one-step bisimulation lifts to all traces. -/
theorem trace_conjugacy {S Q A O : Type}
    (stepS : S → A → O × S) (stepQ : Q → A → O × Q) (proj : S → Q)
    (hstep : ∀ s a, (stepQ (proj s) a).1 = (stepS s a).1 ∧ (stepQ (proj s) a).2 = proj (stepS s a).2) :
    ∀ (tr : List A) (s : S),
      (runTrace stepQ (proj s) tr).1 = (runTrace stepS s tr).1 ∧
      (runTrace stepQ (proj s) tr).2 = proj (runTrace stepS s tr).2 := by
  intro tr
  induction tr with
  | nil =>
      intro s
      exact ⟨rfl, rfl⟩
  | cons a rest ih =>
      intro s
      have hs := hstep s a
      have hr := ih (stepS s a).2
      change (stepQ (proj s) a).1 :: (runTrace stepQ (stepQ (proj s) a).2 rest).1 =
          (stepS s a).1 :: (runTrace stepS (stepS s a).2 rest).1 ∧
        (runTrace stepQ (stepQ (proj s) a).2 rest).2 =
          proj (runTrace stepS (stepS s a).2 rest).2
      rw [hs.1, hs.2, hr.1, hr.2]
      exact ⟨rfl, rfl⟩

/-- Zero-axiom future observable equivalence under quotient projection (`π s1 = π s2`). -/
theorem future_equivalence {S Q A O : Type}
    (stepS : S → A → O × S) (stepQ : Q → A → O × Q) (proj : S → Q)
    (hstep : ∀ s a, (stepQ (proj s) a).1 = (stepS s a).1 ∧ (stepQ (proj s) a).2 = proj (stepS s a).2)
    (s1 s2 : S) (hproj : proj s1 = proj s2) (tr : List A) :
    (runTrace stepS s1 tr).1 = (runTrace stepS s2 tr).1 := by
  have h1 := (trace_conjugacy stepS stepQ proj hstep tr s1).1
  have h2 := (trace_conjugacy stepS stepQ proj hstep tr s2).1
  rw [← h1, hproj, h2]

/-- Boolean indicator `1` when two token sequences are equal, else `0`. -/
def docEqCount (target doc : List Nat) : Nat :=
  if doc == target then 1 else 0

/-- Multiplicity of `target` inside a single packed bin. -/
def binDocMultiplicity (target : List Nat) : List (List Nat) → Nat
  | [] => 0
  | d :: ds => docEqCount target d + binDocMultiplicity target ds

/-- Total multiplicity of `target` across all packed bins. -/
def allBinsMultiplicity (target : List Nat) : List (List (List Nat)) → Nat
  | [] => 0
  | b :: bs => binDocMultiplicity target b + allBinsMultiplicity target bs

/-- Exact multiset conservation for a single `placeInBin` step (0 axioms). -/
theorem placeInBin_preserves_multiset
    (target : List Nat) (bins : List (List (List Nat))) (idx : Nat) (doc : List Nat) :
    allBinsMultiplicity target (placeInBin bins idx doc) =
      allBinsMultiplicity target bins + docEqCount target doc := by
  induction bins generalizing idx with
  | nil =>
      change (docEqCount target doc + 0) + 0 = 0 + docEqCount target doc
      rw [Nat.add_zero, Nat.zero_add]
  | cons b bs ih =>
      cases idx with
      | zero =>
          change (docEqCount target doc + binDocMultiplicity target b) + allBinsMultiplicity target bs =
            (binDocMultiplicity target b + allBinsMultiplicity target bs) + docEqCount target doc
          rw [Nat.add_assoc, Nat.add_comm (docEqCount target doc)]
      | succ n =>
          change binDocMultiplicity target b + allBinsMultiplicity target (placeInBin bs n doc) =
            (binDocMultiplicity target b + allBinsMultiplicity target bs) + docEqCount target doc
          rw [ih n, Nat.add_assoc]

/-- Pack a stream of `(doc, bin_idx)` BFD placements sequentially into `bins`. -/
def packStream : List (List (List Nat)) → List (List Nat × Nat) → List (List (List Nat))
  | bins, [] => bins
  | bins, (doc, idx) :: rest => packStream (placeInBin bins idx doc) rest

/-- Multiplicity of `target` in an input placement stream. -/
def streamMultiplicity (target : List Nat) : List (List Nat × Nat) → Nat
  | [] => 0
  | (doc, _) :: rest => docEqCount target doc + streamMultiplicity target rest

/-- Total tokens in an input placement stream. -/
def streamTokens : List (List Nat × Nat) → Nat
  | [] => 0
  | (doc, _) :: rest => doc.length + streamTokens rest

/-- Full stream multiset conservation for BFD packing (0 axioms). -/
theorem packStream_preserves_multiset
    (target : List Nat) (bins : List (List (List Nat))) (stream : List (List Nat × Nat)) :
    allBinsMultiplicity target (packStream bins stream) =
      allBinsMultiplicity target bins + streamMultiplicity target stream := by
  induction stream generalizing bins with
  | nil =>
      change allBinsMultiplicity target bins = allBinsMultiplicity target bins + 0
      rw [Nat.add_zero]
  | cons item rest ih =>
      cases item with
      | mk doc idx =>
          change allBinsMultiplicity target (packStream (placeInBin bins idx doc) rest) =
            allBinsMultiplicity target bins + (docEqCount target doc + streamMultiplicity target rest)
          rw [ih (placeInBin bins idx doc), placeInBin_preserves_multiset, Nat.add_assoc]

private theorem placeInBin_tokens_0ax (bins : List (List (List Nat))) (idx : Nat) (doc : List Nat) :
    binTokens (placeInBin bins idx doc) = binTokens bins + doc.length := by
  induction bins generalizing idx with
  | nil =>
      change (doc.length + 0) + 0 = 0 + doc.length
      rw [Nat.add_zero, Nat.zero_add]
  | cons b bs ih =>
      cases idx with
      | zero =>
          change (doc.length + docTokens b) + binTokens bs = (docTokens b + binTokens bs) + doc.length
          rw [Nat.add_assoc, Nat.add_comm doc.length]
      | succ n =>
          change docTokens b + binTokens (placeInBin bs n doc) = (docTokens b + binTokens bs) + doc.length
          rw [ih n, Nat.add_assoc]

/-- Exact token conservation for a full BFD placement stream (0 axioms). -/
theorem packStream_preserves_tokens
    (bins : List (List (List Nat))) (stream : List (List Nat × Nat)) :
    binTokens (packStream bins stream) = binTokens bins + streamTokens stream := by
  induction stream generalizing bins with
  | nil =>
      change binTokens bins = binTokens bins + 0
      rw [Nat.add_zero]
  | cons item rest ih =>
      cases item with
      | mk doc idx =>
          change binTokens (packStream (placeInBin bins idx doc) rest) =
            binTokens bins + (doc.length + streamTokens rest)
          rw [ih (placeInBin bins idx doc), placeInBin_tokens_0ax, Nat.add_assoc]

/-- Batched block packing (`pack_bfd_arrow` over independent `batch_rows` blocks). -/
def packBlocks (blocks : List (List (List Nat × Nat))) : List (List (List Nat)) :=
  listFlatMap (fun blk => packStream [] blk) blocks

private theorem binTokens_append (b1 b2 : List (List (List Nat))) :
    binTokens (b1 ++ b2) = binTokens b1 + binTokens b2 := by
  induction b1 with
  | nil =>
      change binTokens b2 = 0 + binTokens b2
      rw [Nat.zero_add]
  | cons b bs ih =>
      change docTokens b + binTokens (bs ++ b2) = (docTokens b + binTokens bs) + binTokens b2
      rw [ih, Nat.add_assoc]

private theorem allBinsMultiplicity_append (target : List Nat) (b1 b2 : List (List (List Nat))) :
    allBinsMultiplicity target (b1 ++ b2) =
      allBinsMultiplicity target b1 + allBinsMultiplicity target b2 := by
  induction b1 with
  | nil =>
      change allBinsMultiplicity target b2 = 0 + allBinsMultiplicity target b2
      rw [Nat.zero_add]
  | cons b bs ih =>
      change binDocMultiplicity target b + allBinsMultiplicity target (bs ++ b2) =
        (binDocMultiplicity target b + allBinsMultiplicity target bs) + allBinsMultiplicity target b2
      rw [ih, Nat.add_assoc]

/-- Block-partition invariance: splitting `blocks` into `b1 ++ b2` preserves exact output bins,
    exact total token count, and exact per-document multiplicity (0 axioms). -/
theorem block_partition_invariance
    (target : List Nat) (b1 b2 : List (List (List Nat × Nat))) :
    packBlocks (b1 ++ b2) = packBlocks b1 ++ packBlocks b2 ∧
      binTokens (packBlocks (b1 ++ b2)) = binTokens (packBlocks b1) + binTokens (packBlocks b2) ∧
      allBinsMultiplicity target (packBlocks (b1 ++ b2)) =
        allBinsMultiplicity target (packBlocks b1) + allBinsMultiplicity target (packBlocks b2) := by
  have hsplit : packBlocks (b1 ++ b2) = packBlocks b1 ++ packBlocks b2 := by
    induction b1 with
    | nil => rfl
    | cons x xs ih =>
        change packStream [] x ++ packBlocks (xs ++ b2) = (packStream [] x ++ packBlocks xs) ++ packBlocks b2
        rw [ih, listAppend_assoc]
  refine ⟨hsplit, ?_, ?_⟩
  · rw [hsplit, binTokens_append]
  · rw [hsplit, allBinsMultiplicity_append]

end WcOpti
