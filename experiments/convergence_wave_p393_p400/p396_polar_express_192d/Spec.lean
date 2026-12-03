namespace Spec

/-!
Pure-`Init` Lean 4.36.0 Formalization for `EXP-P396-CISPO-MUON-EXACT`:
  - Section 1: Exact rational arithmetic (`QRat`) with decidable equality/order (`0` Mathlib).
  - Section 2 (Part A): Exact `CISPO` vs `GRPO`/`PPO` gradient-survival, dead-zone,
    unbounded downside-risk, bounded Lipschitz envelope, `C_max < 1` verified-dominance &
    `wc-spec` `R_lex` margin dominance, geometric multi-turn budget contraction, and
    rational Gini-Simpson (`H_2`) entropy-floor theorems.
  - Section 3 (Part B): Exact-`Q` cubic & quintic Newton-Schulz theorems — cubic monotonicity,
    no-overshoot & small-SV obstruction; standard Muon `(3.4445, -4.7750, 2.0315)` overshoot,
    non-monotonicity, 5-step small-SV failure, & universal `[0.9969, 1.0018]` band expulsion;
    universal homogeneous degree-5 Bernstein positivity engine; and universal continuum
    10-step clean-room Polar-Express enclosure (`∀ x ∈ [10^-5, 1], pe10(x) ∈ [0.9969, 1.0018]`).
  - Section 4 (Part C): `192D` rotary-free `v_j` exact block-64 decomposition
    `I_3 ⊗ (H_4 ⊗ Had.16.3)` — zero-padding tiling, `∀ k, 2^k ≠ 192`, `H_256`/`H_128`
    obstructions, exact `192×192` right/left orthogonality `= 64 I_192`, exact `U^T`
    roundtrip inverse, exact Parseval norm scaling, non-symmetry/non-involutivity,
    `2×` tighter Walsh cross-coherence (`≤ 8` on `16D`, `≤ 32` on `64D`/`192D` for Class-III
    non-Sylvester modes `≥ 9`), and R5 single-sign-flip perturbation control.

Zero Mathlib, zero external Lake packages, zero `Classical.choice` / `sorryAx` / `native_decide`.
-/

-- ============================================================================
-- Section 1: Pure-`Init` Exact Rational Arithmetic (`QRat`)
-- ============================================================================

structure QRat where
  num : Int
  den : Int
  den_pos : 0 < den

def mkQ (n : Int) (d : Int) (hd : 0 < d := by decide) : QRat :=
  ⟨n, d, hd⟩

def qZero : QRat := mkQ 0 1
def qOne : QRat := mkQ 1 1

def qEq (x y : QRat) : Prop := x.num * y.den = y.num * x.den
def qLe (x y : QRat) : Prop := x.num * y.den ≤ y.num * x.den
def qLt (x y : QRat) : Prop := x.num * y.den < y.num * x.den

instance (x y : QRat) : Decidable (qEq x y) := inferInstanceAs (Decidable (x.num * y.den = y.num * x.den))
instance (x y : QRat) : Decidable (qLe x y) := inferInstanceAs (Decidable (x.num * y.den ≤ y.num * x.den))
instance (x y : QRat) : Decidable (qLt x y) := inferInstanceAs (Decidable (x.num * y.den < y.num * x.den))

def qNeg (x : QRat) : QRat := ⟨-x.num, x.den, x.den_pos⟩

def qAbs (x : QRat) : QRat := ⟨if x.num < 0 then -x.num else x.num, x.den, x.den_pos⟩

def qAdd (x y : QRat) : QRat :=
  ⟨x.num * y.den + y.num * x.den, x.den * y.den, Int.mul_pos x.den_pos y.den_pos⟩

def qSub (x y : QRat) : QRat :=
  ⟨x.num * y.den - y.num * x.den, x.den * y.den, Int.mul_pos x.den_pos y.den_pos⟩

def qMul (x y : QRat) : QRat :=
  ⟨x.num * y.num, x.den * y.den, Int.mul_pos x.den_pos y.den_pos⟩

def qDiv (x y : QRat) (hy : qLt qZero y) : QRat :=
  ⟨x.num * y.den, x.den * y.num, Int.mul_pos x.den_pos (by
    unfold qLt qZero mkQ at hy
    simp only [Int.zero_mul, Int.mul_one] at hy
    exact hy)⟩

def qMin (x y : QRat) : QRat :=
  if qLe x y then x else y

def qMax (x y : QRat) : QRat :=
  if qLe x y then y else x

def qPow : QRat → Nat → QRat
  | _, 0 => qOne
  | x, n + 1 => qMul (qPow x n) x

private theorem int_mul_pos_cancel_right {a b c : Int} (hc : 0 < c) (h : a * c ≤ b * c) : a ≤ b := by
  by_cases hab : a ≤ b
  · exact hab
  · have hba : b < a := by omega
    have hmul : b * c < a * c := Int.mul_lt_mul_of_pos_right hba hc
    omega

private theorem int_mul_pos_lt_cancel_right {a b c : Int} (hc : 0 < c) (h : a * c < b * c) : a < b := by
  by_cases hab : a < b
  · exact hab
  · have hba : b ≤ a := by omega
    have hmul : b * c ≤ a * c := Int.mul_le_mul_of_nonneg_right hba (by omega)
    omega

private theorem int_mul_pos_eq_cancel_right {a b c : Int} (hc : 0 < c) (h : a * c = b * c) : a = b := by
  have h1 : a ≤ b := int_mul_pos_cancel_right hc (by omega)
  have h2 : b ≤ a := int_mul_pos_cancel_right hc (by omega)
  omega

theorem qEq_refl (x : QRat) : qEq x x := rfl

theorem qEq_symm {x y : QRat} (h : qEq x y) : qEq y x := h.symm

theorem qEq_trans {x y z : QRat} (hxy : qEq x y) (hyz : qEq y z) : qEq x z := by
  unfold qEq at *
  have h1 : x.num * z.den * y.den = z.num * x.den * y.den := by
    calc x.num * z.den * y.den
        = (x.num * y.den) * z.den := by rw [Int.mul_right_comm]
      _ = (y.num * x.den) * z.den := by rw [hxy]
      _ = (y.num * z.den) * x.den := by rw [Int.mul_right_comm]
      _ = (z.num * y.den) * x.den := by rw [hyz]
      _ = z.num * x.den * y.den := by rw [Int.mul_right_comm]
  exact int_mul_pos_eq_cancel_right y.den_pos h1

theorem qLe_refl (x : QRat) : qLe x x := Int.le_refl _

theorem qLe_of_qLt {x y : QRat} (h : qLt x y) : qLe x y := Int.le_of_lt h

theorem qLe_trans {x y z : QRat} (hxy : qLe x y) (hyz : qLe y z) : qLe x z := by
  unfold qLe at *
  have h1 : x.num * y.den * z.den ≤ y.num * x.den * z.den :=
    Int.mul_le_mul_of_nonneg_right hxy (by have := z.den_pos; omega)
  have h2 : y.num * z.den * x.den ≤ z.num * y.den * x.den :=
    Int.mul_le_mul_of_nonneg_right hyz (by have := x.den_pos; omega)
  have h3 : x.num * z.den * y.den ≤ z.num * x.den * y.den := by
    rw [Int.mul_right_comm x.num z.den y.den]
    rw [Int.mul_right_comm z.num x.den y.den]
    have h4 : y.num * x.den * z.den = y.num * z.den * x.den := Int.mul_right_comm _ _ _
    omega
  exact int_mul_pos_cancel_right y.den_pos h3

theorem qLt_of_qLt_of_qLe {x y z : QRat} (hxy : qLt x y) (hyz : qLe y z) : qLt x z := by
  unfold qLt qLe at *
  have h1 : x.num * y.den * z.den < y.num * x.den * z.den :=
    Int.mul_lt_mul_of_pos_right hxy z.den_pos
  have h2 : y.num * z.den * x.den ≤ z.num * y.den * x.den :=
    Int.mul_le_mul_of_nonneg_right hyz (by have := x.den_pos; omega)
  have h3 : x.num * z.den * y.den < z.num * x.den * y.den := by
    rw [Int.mul_right_comm x.num z.den y.den]
    rw [Int.mul_right_comm z.num x.den y.den]
    have h4 : y.num * x.den * z.den = y.num * z.den * x.den := Int.mul_right_comm _ _ _
    omega
  exact int_mul_pos_lt_cancel_right y.den_pos h3

theorem qLt_of_qLe_of_qLt {x y z : QRat} (hxy : qLe x y) (hyz : qLt y z) : qLt x z := by
  unfold qLt qLe at *
  have h1 : x.num * y.den * z.den ≤ y.num * x.den * z.den :=
    Int.mul_le_mul_of_nonneg_right hxy (by have := z.den_pos; omega)
  have h2 : y.num * z.den * x.den < z.num * y.den * x.den :=
    Int.mul_lt_mul_of_pos_right hyz x.den_pos
  have h3 : x.num * z.den * y.den < z.num * x.den * y.den := by
    rw [Int.mul_right_comm x.num z.den y.den]
    rw [Int.mul_right_comm z.num x.den y.den]
    have h4 : y.num * x.den * z.den = y.num * z.den * x.den := Int.mul_right_comm _ _ _
    omega
  exact int_mul_pos_lt_cancel_right y.den_pos h3

theorem qLe_total (x y : QRat) : qLe x y ∨ qLe y x := by
  unfold qLe
  omega

private theorem qZero_lt_iff (x : QRat) : qLt qZero x ↔ 0 < x.num := by
  unfold qLt qZero mkQ
  simp only [Int.zero_mul, Int.mul_one]

private theorem qZero_le_iff (x : QRat) : qLe qZero x ↔ 0 ≤ x.num := by
  unfold qLe qZero mkQ
  simp only [Int.zero_mul, Int.mul_one]

private theorem qLt_zero_iff (x : QRat) : qLt x qZero ↔ x.num < 0 := by
  unfold qLt qZero mkQ
  simp only [Int.zero_mul, Int.mul_one]

private theorem qEq_zero_iff (x : QRat) : qEq x qZero ↔ x.num = 0 := by
  unfold qEq qZero mkQ
  simp only [Int.zero_mul, Int.mul_one]

theorem qMul_le_mul_of_nonneg_right {x y z : QRat} (hxy : qLe x y) (hz : qLe qZero z) :
    qLe (qMul x z) (qMul y z) := by
  have hznum : 0 ≤ z.num := (qZero_le_iff z).mp hz
  unfold qLe at hxy
  unfold qLe qMul
  dsimp only
  have h1 : x.num * y.den * z.num ≤ y.num * x.den * z.num :=
    Int.mul_le_mul_of_nonneg_right hxy hznum
  have h2 : (x.num * y.den * z.num) * z.den ≤ (y.num * x.den * z.num) * z.den :=
    Int.mul_le_mul_of_nonneg_right h1 (by have := z.den_pos; omega)
  have hlhs : x.num * z.num * (y.den * z.den) = (x.num * y.den * z.num) * z.den := by ac_rfl
  have hrhs : y.num * z.num * (x.den * z.den) = (y.num * x.den * z.num) * z.den := by ac_rfl
  omega

theorem qMul_le_mul_of_nonneg_left {x y z : QRat} (hx : qLe qZero x) (hyz : qLe y z) :
    qLe (qMul x y) (qMul x z) := by
  have h1 := qMul_le_mul_of_nonneg_right hyz hx
  unfold qLe qMul at h1 ⊢
  dsimp only at h1 ⊢
  have hl : x.num * y.num * (x.den * z.den) = y.num * x.num * (z.den * x.den) := by ac_rfl
  have hr : x.num * z.num * (x.den * y.den) = z.num * x.num * (y.den * x.den) := by ac_rfl
  omega

theorem qAbs_nonneg (x : QRat) : qLe qZero (qAbs x) := by
  rw [qZero_le_iff]
  unfold qAbs
  dsimp only
  split <;> omega

theorem qAbs_mul_eq (x y : QRat) : qEq (qAbs (qMul x y)) (qMul (qAbs x) (qAbs y)) := by
  unfold qEq qAbs qMul
  dsimp only
  have h1 : (if x.num * y.num < 0 then -(x.num * y.num) else x.num * y.num) =
      (if x.num < 0 then -x.num else x.num) * (if y.num < 0 then -y.num else y.num) := by
    by_cases hx : x.num < 0 <;> by_cases hy : y.num < 0
    · have hpos : 0 < x.num * y.num := by
        have hnx : 0 < -x.num := by omega
        have hny : 0 < -y.num := by omega
        have hm := Int.mul_pos hnx hny
        rw [Int.neg_mul, Int.mul_neg, Int.neg_neg] at hm
        exact hm
      have hnot : ¬ (x.num * y.num < 0) := by omega
      simp only [hx, hy, hnot, ↓reduceIte, Int.neg_mul, Int.mul_neg, Int.neg_neg]
    · by_cases hy0 : y.num = 0
      · rw [hy0]
        simp only [Int.mul_zero, Int.lt_irrefl, ↓reduceIte]
      · have hpy : 0 < y.num := by omega
        have hnx : 0 < -x.num := by omega
        have hneg : x.num * y.num < 0 := by
          have hm := Int.mul_pos hnx hpy
          rw [Int.neg_mul] at hm
          omega
        simp only [hx, hy, hneg, ↓reduceIte, Int.neg_mul]
    · by_cases hx0 : x.num = 0
      · rw [hx0]
        simp only [Int.zero_mul, Int.lt_irrefl, ↓reduceIte]
      · have hpx : 0 < x.num := by omega
        have hny : 0 < -y.num := by omega
        have hneg : x.num * y.num < 0 := by
          have hm := Int.mul_pos hpx hny
          rw [Int.mul_neg] at hm
          omega
        simp only [hx, hy, hneg, ↓reduceIte, Int.mul_neg]
    · have hpx : 0 ≤ x.num := by omega
      have hpy : 0 ≤ y.num := by omega
      have hnn : 0 ≤ x.num * y.num := Int.mul_nonneg hpx hpy
      have hnot : ¬ (x.num * y.num < 0) := by omega
      simp only [hx, hy, hnot, ↓reduceIte]
  rw [h1]

theorem qAbs_of_nonneg {x : QRat} (hx : qLe qZero x) : qAbs x = x := by
  have hn : 0 ≤ x.num := (qZero_le_iff x).mp hx
  cases x with
  | mk num den den_pos =>
    unfold qAbs
    dsimp only at hn ⊢
    have hnot : ¬ (num < 0) := by omega
    simp only [hnot, ↓reduceIte]

-- ============================================================================
-- Section 2 (Part A): Exact CISPO vs GRPO/PPO Anti-Collapse & Turn Contraction
-- ============================================================================

/-- Clipped importance ratio `clip(r, 1 - a, 1 + b)`. -/
def clipRatio (r a b : QRat) : QRat :=
  qMin (qMax r (qSub qOne a)) (qAdd qOne b)

/-- Effective PPO/GRPO clipped surrogate gradient weight on `∇ log π_θ(y_t)`. -/
def grpoGradWeight (r adv a b : QRat) : QRat :=
  if (qLt qZero adv ∧ qLt (qAdd qOne b) r) ∨ (qLt adv qZero ∧ qLt r (qSub qOne a)) then
    qZero
  else
    qMul r adv

/-- Effective CISPO detached clipped-ratio gradient weight on `∇ log π_θ(y_t)`. -/
def cispoGradWeight (r adv a b : QRat) : QRat :=
  qMul (clipRatio r a b) adv

private theorem one_sub_a_le_one_add_b {a b : QRat} (ha : qLt qZero a) (hb : qLe qZero b) :
    qLe (qSub qOne a) (qAdd qOne b) := by
  have ha' : 0 < a.num := (qZero_lt_iff a).mp ha
  have hb' : 0 ≤ b.num := (qZero_le_iff b).mp hb
  unfold qLe qSub qAdd qOne mkQ
  dsimp only
  have h1 : (1 * a.den - a.num * 1) * (1 * b.den) = a.den * b.den - a.num * b.den := by
    rw [Int.one_mul, Int.mul_one, Int.one_mul, Int.sub_mul]
  have h2 : (1 * b.den + b.num * 1) * (1 * a.den) = b.den * a.den + b.num * a.den := by
    rw [Int.one_mul, Int.mul_one, Int.one_mul, Int.add_mul]
  have hcomm : a.den * b.den = b.den * a.den := Int.mul_comm _ _
  have hp1 : 0 < a.num * b.den := Int.mul_pos ha' b.den_pos
  have hp2 : 0 ≤ b.num * a.den := Int.mul_nonneg hb' (by have := a.den_pos; omega)
  omega

private theorem one_sub_a_pos {a : QRat} (ha1 : qLt a qOne) : qLt qZero (qSub qOne a) := by
  rw [qZero_lt_iff]
  unfold qSub qOne mkQ
  dsimp only
  unfold qLt qOne mkQ at ha1
  dsimp only at ha1
  omega

/-- Part A1: GRPO/PPO positive-advantage rare-token dead-zone theorem (`w_eff = 0`). -/
theorem grpo_dead_zone_pos (r adv a b : QRat)
    (hA : qLt qZero adv) (hr : qLt (qAdd qOne b) r) :
    grpoGradWeight r adv a b = qZero := by
  unfold grpoGradWeight
  have hcond : (qLt qZero adv ∧ qLt (qAdd qOne b) r) ∨ (qLt adv qZero ∧ qLt r (qSub qOne a)) :=
    Or.inl ⟨hA, hr⟩
  simp only [hcond, ↓reduceIte]

/-- Part A1: GRPO/PPO negative-advantage dead-zone theorem (`w_eff = 0`). -/
theorem grpo_dead_zone_neg (r adv a b : QRat)
    (hA : qLt adv qZero) (hr : qLt r (qSub qOne a)) :
    grpoGradWeight r adv a b = qZero := by
  unfold grpoGradWeight
  have hcond : (qLt qZero adv ∧ qLt (qAdd qOne b) r) ∨ (qLt adv qZero ∧ qLt r (qSub qOne a)) :=
    Or.inr ⟨hA, hr⟩
  simp only [hcond, ↓reduceIte]

/-- Part A1: GRPO retains unbounded downside gradient when `A < 0` and `r > 1 + b`. -/
theorem grpo_unbounded_downside_branch (r adv a b : QRat)
    (ha : qLt qZero a) (hb : qLe qZero b)
    (hA : qLt adv qZero) (hr : qLt (qAdd qOne b) r) :
    grpoGradWeight r adv a b = qMul r adv := by
  have hnotPos : ¬ qLt qZero adv := by
    rw [qZero_lt_iff]
    have := (qLt_zero_iff adv).mp hA
    omega
  have hlt : qLt (qSub qOne a) r := qLt_of_qLe_of_qLt (one_sub_a_le_one_add_b ha hb) hr
  have hnotLow : ¬ qLt r (qSub qOne a) := by
    unfold qLt at hlt ⊢
    omega
  unfold grpoGradWeight
  have hnot : ¬ ((qLt qZero adv ∧ qLt (qAdd qOne b) r) ∨ (qLt adv qZero ∧ qLt r (qSub qOne a))) := by
    intro h
    cases h with
    | inl h1 => exact hnotPos h1.1
    | inr h2 => exact hnotLow h2.2
  simp only [hnot, ↓reduceIte]

/-- Part A2: CISPO clipped importance weight lies strictly in `[1 - a, 1 + b]` and is `> 0`. -/
theorem cispo_weight_bounds (r a b : QRat)
    (ha0 : qLt qZero a) (ha1 : qLt a qOne) (hb : qLe qZero b) :
    qLe (qSub qOne a) (clipRatio r a b) ∧
    qLe (clipRatio r a b) (qAdd qOne b) ∧
    qLt qZero (clipRatio r a b) := by
  have hlo_hi : qLe (qSub qOne a) (qAdd qOne b) := one_sub_a_le_one_add_b ha0 hb
  have hpos : qLt qZero (qSub qOne a) := one_sub_a_pos ha1
  unfold clipRatio qMin qMax
  have hmax_ge : qLe (qSub qOne a) (if qLe r (qSub qOne a) then qSub qOne a else r) := by
    split
    · exact qLe_refl _
    · rename_i hnot
      unfold qLe at hnot ⊢
      omega
  by_cases hcmp : qLe (if qLe r (qSub qOne a) then qSub qOne a else r) (qAdd qOne b)
  · simp only [hcmp, ↓reduceIte]
    exact ⟨hmax_ge, trivial, qLt_of_qLt_of_qLe hpos hmax_ge⟩
  · simp only [hcmp, ↓reduceIte]
    exact ⟨hlo_hi, qLe_refl _, qLt_of_qLt_of_qLe hpos hlo_hi⟩

/-- Part A2: CISPO gradient weight never vanishes for any `A ≠ 0` (zero dead zones). -/
theorem cispo_nonvanishing_grad (r adv a b : QRat)
    (ha0 : qLt qZero a) (ha1 : qLt a qOne) (hb : qLe qZero b)
    (hA : ¬ qEq adv qZero) :
    ¬ qEq (cispoGradWeight r adv a b) qZero := by
  have hwpos : qLt qZero (clipRatio r a b) := (cispo_weight_bounds r a b ha0 ha1 hb).2.2
  have hwnum : 0 < (clipRatio r a b).num := (qZero_lt_iff _).mp hwpos
  have hAnum : adv.num ≠ 0 := fun h0 => hA ((qEq_zero_iff adv).mpr h0)
  intro hzero
  have hprod : (clipRatio r a b).num * adv.num = 0 := (qEq_zero_iff _).mp hzero
  have hcases := Int.mul_eq_zero.mp hprod
  cases hcases with
  | inl h1 => omega
  | inr h2 => exact hAnum h2

/-- Part A2: CISPO exact magnitude envelope `(1 - a)|A| ≤ |g_CISPO| ≤ (1 + b)|A|`. -/
theorem cispo_grad_magnitude_envelope (r adv a b : QRat)
    (ha0 : qLt qZero a) (ha1 : qLt a qOne) (hb : qLe qZero b) :
    qLe (qMul (qSub qOne a) (qAbs adv)) (qAbs (cispoGradWeight r adv a b)) ∧
    qLe (qAbs (cispoGradWeight r adv a b)) (qMul (qAdd qOne b) (qAbs adv)) := by
  have hbnds := cispo_weight_bounds r a b ha0 ha1 hb
  have hw_nonneg : qLe qZero (clipRatio r a b) := qLe_of_qLt hbnds.2.2
  have habs_w : qAbs (clipRatio r a b) = clipRatio r a b := qAbs_of_nonneg hw_nonneg
  have hmul_abs : qEq (qAbs (cispoGradWeight r adv a b)) (qMul (clipRatio r a b) (qAbs adv)) := by
    unfold cispoGradWeight
    have h := qAbs_mul_eq (clipRatio r a b) adv
    rw [habs_w] at h
    exact h
  have hA_nn : qLe qZero (qAbs adv) := qAbs_nonneg adv
  have hlo : qLe (qMul (qSub qOne a) (qAbs adv)) (qMul (clipRatio r a b) (qAbs adv)) :=
    qMul_le_mul_of_nonneg_right hbnds.1 hA_nn
  have hhi : qLe (qMul (clipRatio r a b) (qAbs adv)) (qMul (qAdd qOne b) (qAbs adv)) :=
    qMul_le_mul_of_nonneg_right hbnds.2.1 hA_nn
  have hlo' : qLe (qMul (qSub qOne a) (qAbs adv)) (qAbs (cispoGradWeight r adv a b)) :=
    qLe_trans hlo (by unfold qEq at hmul_abs; unfold qLe; omega)
  have hhi' : qLe (qAbs (cispoGradWeight r adv a b)) (qMul (qAdd qOne b) (qAbs adv)) :=
    qLe_trans (by unfold qEq at hmul_abs; unfold qLe; omega) hhi
  exact ⟨hlo', hhi'⟩

/-- Part A2: CISPO preserves exact advantage sign on every token. -/
theorem cispo_sign_preservation (r adv a b : QRat)
    (ha0 : qLt qZero a) (ha1 : qLt a qOne) (hb : qLe qZero b) :
    (qLt qZero adv → qLt qZero (cispoGradWeight r adv a b)) ∧
    (qLt adv qZero → qLt (cispoGradWeight r adv a b) qZero) := by
  have hwpos : 0 < (clipRatio r a b).num :=
    (qZero_lt_iff _).mp (cispo_weight_bounds r a b ha0 ha1 hb).2.2
  constructor
  · intro hA
    have hAn : 0 < adv.num := (qZero_lt_iff adv).mp hA
    rw [qZero_lt_iff]
    unfold cispoGradWeight qMul
    dsimp only
    exact Int.mul_pos hwpos hAn
  · intro hA
    have hAn : adv.num < 0 := (qLt_zero_iff adv).mp hA
    rw [qLt_zero_iff]
    unfold cispoGradWeight qMul
    dsimp only
    have hneg : 0 < -adv.num := by omega
    have hm := Int.mul_pos hwpos hneg
    rw [Int.mul_neg] at hm
    omega

/-- Part A2: In the rare-pivot dead zone (`A > 0, r > 1 + b`), GRPO = 0 < (1 + b) A = CISPO. -/
theorem cispo_dominates_grpo_in_dead_zone (r adv a b : QRat)
    (ha0 : qLt qZero a) (hb : qLe qZero b)
    (hA : qLt qZero adv) (hr : qLt (qAdd qOne b) r) :
    grpoGradWeight r adv a b = qZero ∧
    cispoGradWeight r adv a b = qMul (qAdd qOne b) adv ∧
    qLt (grpoGradWeight r adv a b) (cispoGradWeight r adv a b) := by
  have hgrpo : grpoGradWeight r adv a b = qZero := grpo_dead_zone_pos r adv a b hA hr
  have h1a_le_1b : qLe (qSub qOne a) (qAdd qOne b) := one_sub_a_le_one_add_b ha0 hb
  have hlo_lt_r : qLt (qSub qOne a) r := qLt_of_qLe_of_qLt h1a_le_1b hr
  have hnot_r_le_lo : ¬ qLe r (qSub qOne a) := by
    unfold qLt at hlo_lt_r; unfold qLe; omega
  have hnot_r_le_hi : ¬ qLe r (qAdd qOne b) := by
    unfold qLt at hr; unfold qLe; omega
  have hclip : clipRatio r a b = qAdd qOne b := by
    unfold clipRatio qMin qMax
    simp only [hnot_r_le_lo, hnot_r_le_hi, ↓reduceIte]
  have hcispo : cispoGradWeight r adv a b = qMul (qAdd qOne b) adv := by
    unfold cispoGradWeight
    rw [hclip]
  have h1b_pos : qLt qZero (qAdd qOne b) := by
    rw [qZero_lt_iff]
    have hb' : 0 ≤ b.num := (qZero_le_iff b).mp hb
    unfold qAdd qOne mkQ
    dsimp only
    have := b.den_pos
    omega
  have hpos : qLt qZero (qMul (qAdd qOne b) adv) := by
    rw [qZero_lt_iff] at h1b_pos hA ⊢
    unfold qMul; dsimp only
    exact Int.mul_pos h1b_pos hA
  refine ⟨hgrpo, hcispo, ?_⟩
  rw [hgrpo, hcispo]
  exact hpos

/-- Penalized reward `R_tilde = R - C_max * phi` under turn+token quantile penalty (`phi ∈ [0, 1]`). -/
def turnPenalizedReward (rawReward cMax excessFrac : QRat) : QRat :=
  qSub rawReward (qMul cMax excessFrac)

/-- Part A3: Under `0 ≤ C_max < 1`, every verified rollout (`R = 1`) strictly dominates every failed rollout (`R ≤ 0`). -/
theorem cmax_verified_dominance (cMax phi rFail : QRat)
    (hc0 : qLe qZero cMax) (hc1 : qLt cMax qOne)
    (hp1 : qLe phi qOne) (hfail : qLe rFail qZero) :
    qLt rFail (turnPenalizedReward qOne cMax phi) := by
  have hprod_le : qLe (qMul cMax phi) (qMul cMax qOne) :=
    qMul_le_mul_of_nonneg_left hc0 hp1
  have hc_mul_1 : qEq (qMul cMax qOne) cMax := by
    unfold qEq qMul qOne mkQ; dsimp only; rw [Int.mul_one, Int.mul_one]
  have hprod_lt_1 : qLt (qMul cMax phi) qOne :=
    qLt_of_qLe_of_qLt (qLe_trans hprod_le (by unfold qEq at hc_mul_1; unfold qLe; omega)) hc1
  have hpen_pos : qLt qZero (turnPenalizedReward qOne cMax phi) := by
    rw [qZero_lt_iff]
    unfold turnPenalizedReward qSub qMul qOne mkQ
    dsimp only
    unfold qLt qMul qOne mkQ at hprod_lt_1
    dsimp only at hprod_lt_1
    omega
  exact qLt_of_qLe_of_qLt hfail hpen_pos

/-- Part A3: `wc-spec` `R_lex` compatibility — for `0 ≤ C_max < 4/5`, penalized verified (`R=1`) strictly beats partial (`≤ 1/5`). -/
theorem cmax_r_lex_margin_dominance (cMax phi rPartial : QRat)
    (hc0 : qLe qZero cMax) (hc45 : qLt cMax (mkQ 4 5))
    (hp1 : qLe phi qOne) (hpart : qLe rPartial (mkQ 1 5)) :
    qLt rPartial (turnPenalizedReward qOne cMax phi) := by
  have hprod_le : qLe (qMul cMax phi) (qMul cMax qOne) :=
    qMul_le_mul_of_nonneg_left hc0 hp1
  have hprod_lt_45 : qLt (qMul cMax phi) (mkQ 4 5) := by
    have hc_eq : qLe (qMul cMax qOne) cMax := by
      unfold qLe qMul qOne mkQ; dsimp only; rw [Int.mul_one, Int.mul_one]; exact Int.le_refl _
    exact qLt_of_qLe_of_qLt (qLe_trans hprod_le hc_eq) hc45
  have h15_lt : qLt (mkQ 1 5) (turnPenalizedReward qOne cMax phi) := by
    unfold turnPenalizedReward qLt qSub qMul qOne mkQ
    dsimp only
    unfold qLt qMul mkQ at hprod_lt_45
    dsimp only at hprod_lt_45
    omega
  exact qLt_of_qLe_of_qLt hpart h15_lt

/-- Finite geometric sum `∑_{t=0}^{T-1} γ^t` over `QRat`. -/
def geomSum (gamma : QRat) : Nat → QRat
  | 0 => qZero
  | T + 1 => qAdd (geomSum gamma T) (qPow gamma T)

private theorem qPow_succ (x : QRat) (k : Nat) : qPow x (k + 1) = qMul (qPow x k) x := rfl
private theorem geomSum_succ (g : QRat) (k : Nat) : geomSum g (k + 1) = qAdd (geomSum g k) (qPow g k) := rfl

/-- Part A3: Exact finite geometric identity `(1 - γ) * ∑_{t=0}^{T-1} γ^t = 1 - γ^T`. -/
theorem geomSum_identity (gamma : QRat) (T : Nat) :
    qEq (qMul (qSub qOne gamma) (geomSum gamma T)) (qSub qOne (qPow gamma T)) := by
  induction T with
  | zero =>
    unfold geomSum qPow qEq qMul qSub qZero qOne mkQ
    dsimp only
    omega
  | succ k ih =>
    rw [geomSum_succ, qPow_succ]
    unfold qEq qMul qSub qOne mkQ at ih
    unfold qEq qMul qAdd qSub qOne mkQ
    dsimp only at ih ⊢
    let sN := (geomSum gamma k).num
    let sD := (geomSum gamma k).den
    let pN := (qPow gamma k).num
    let pD := (qPow gamma k).den
    let gN := gamma.num
    let gD := gamma.den
    have ih' : (gD - gN) * sN * pD = (pD - pN) * (gD * sD) := by
      dsimp only [sN, sD, pN, pD, gN, gD]
      simpa only [Int.one_mul, Int.mul_one] using ih
    change (1 * gD - gN * 1) * (sN * pD + pN * sD) * (1 * (pD * gD)) =
           (1 * (pD * gD) - pN * gN * 1) * (1 * gD * (sD * pD))
    simp only [Int.one_mul, Int.mul_one]
    have h1 : (gD - gN) * (sN * pD + pN * sD) * (pD * gD) =
        ((gD - gN) * sN * pD) * (pD * gD) + (gD - gN) * (pN * sD) * (pD * gD) := by
      rw [Int.mul_add, Int.add_mul, Int.mul_assoc (gD - gN) sN pD]
    rw [h1, ih']
    have h2 : (pD - pN) * (gD * sD) * (pD * gD) =
        pD * gD * (gD * (sD * pD)) - pN * gD * (gD * (sD * pD)) := by
      rw [Int.sub_mul, Int.sub_mul]
      have ea : pD * (gD * sD) * (pD * gD) = pD * gD * (gD * (sD * pD)) := by ac_rfl
      have eb : pN * (gD * sD) * (pD * gD) = pN * gD * (gD * (sD * pD)) := by ac_rfl
      rw [ea, eb]
    have h3 : (gD - gN) * (pN * sD) * (pD * gD) =
        pN * gD * (gD * (sD * pD)) - pN * gN * (gD * (sD * pD)) := by
      rw [Int.sub_mul, Int.sub_mul]
      have ea : gD * (pN * sD) * (pD * gD) = pN * gD * (gD * (sD * pD)) := by ac_rfl
      have eb : gN * (pN * sD) * (pD * gD) = pN * gN * (gD * (sD * pD)) := by ac_rfl
      rw [ea, eb]
    rw [h2, h3, Int.sub_mul]
    omega

private theorem qPow_nonneg_of_nonneg {x : QRat} (hx : qLe qZero x) (T : Nat) :
    qLe qZero (qPow x T) := by
  induction T with
  | zero =>
    unfold qPow qLe qZero qOne mkQ
    decide
  | succ k ih =>
    unfold qPow
    rw [qZero_le_iff] at hx ih ⊢
    unfold qMul; dsimp only
    exact Int.mul_nonneg ih hx

private theorem qPow_pos_of_pos {x : QRat} (hx : qLt qZero x) (T : Nat) :
    qLt qZero (qPow x T) := by
  induction T with
  | zero =>
    unfold qPow qLt qZero qOne mkQ
    decide
  | succ k ih =>
    unfold qPow
    rw [qZero_lt_iff] at hx ih ⊢
    unfold qMul; dsimp only
    exact Int.mul_pos ih hx

private theorem qPow_lt_one_of_pos_lt_one {x : QRat} (hx0 : qLt qZero x) (hx1 : qLt x qOne)
    {T : Nat} (hT : 0 < T) : qLt (qPow x T) qOne := by
  induction T with
  | zero => omega
  | succ k ih =>
    cases k with
    | zero =>
      unfold qLt qOne mkQ at hx1
      unfold qPow qMul qLt qOne mkQ
      unfold qPow qOne mkQ
      dsimp only at hx1 ⊢
      simp only [Int.one_mul, Int.mul_one] at hx1 ⊢
      exact hx1
    | succ m =>
      have ih' : qLt (qPow x (m + 1)) qOne := ih (by omega)
      have hp_pos : qLt qZero (qPow x (m + 1)) := qPow_pos_of_pos hx0 (m + 1)
      have hx_num : 0 < x.num := (qZero_lt_iff x).mp hx0
      have hp_num : 0 < (qPow x (m + 1)).num := (qZero_lt_iff _).mp hp_pos
      unfold qLt qOne mkQ at hx1 ih'
      dsimp only at hx1 ih'
      simp only [Int.one_mul, Int.mul_one] at hx1 ih'
      have h1 : (qPow x (m + 1)).num * x.num < (qPow x (m + 1)).den * x.num :=
        Int.mul_lt_mul_of_pos_right ih' hx_num
      have h2 : (qPow x (m + 1)).den * x.num < (qPow x (m + 1)).den * x.den :=
        Int.mul_lt_mul_of_pos_left hx1 (qPow x (m + 1)).den_pos
      unfold qPow qMul qLt qOne mkQ
      dsimp only
      simp only [Int.one_mul, Int.mul_one]
      omega

/-- Part A3: Multi-turn contraction for `0 < C_max < 1` and `T > 0`:
    `0 < (1 - C_max) * ∑_{t=0}^{T-1} C_max^t = 1 - C_max^T < 1`.
    (At `C_max = 0, T > 0`, `(1 - 0) * geomSum 0 T = 1`, so strict `< 1` requires `0 < C_max`.) -/
theorem cmax_turn_budget_contraction (cMax : QRat) (T : Nat)
    (hc0 : qLt qZero cMax) (hc1 : qLt cMax qOne) (hT : 0 < T) :
    qLt qZero (qMul (qSub qOne cMax) (geomSum cMax T)) ∧
    qLt (qMul (qSub qOne cMax) (geomSum cMax T)) qOne := by
  have hid := geomSum_identity cMax T
  have hpow_pos : qLt qZero (qPow cMax T) := qPow_pos_of_pos hc0 T
  have hpow_lt1 : qLt (qPow cMax T) qOne := qPow_lt_one_of_pos_lt_one hc0 hc1 hT
  have hsub_pos : qLt qZero (qSub qOne (qPow cMax T)) := one_sub_a_pos hpow_lt1
  have hsub_lt : qLt (qSub qOne (qPow cMax T)) qOne := by
    have hp : 0 < (qPow cMax T).num := (qZero_lt_iff _).mp hpow_pos
    unfold qLt qSub qOne mkQ
    dsimp only
    omega
  constructor
  · exact qLt_of_qLt_of_qLe hsub_pos (by unfold qEq at hid; unfold qLe; omega)
  · exact qLt_of_qLe_of_qLt (by unfold qEq at hid; unfold qLe; omega) hsub_lt

/-- Part A3: Cumulative `T`-turn drift bound for `0 ≤ C_max < 1`, `Δ ≥ 0`, and all `T : Nat`:
    `Δ * ∑_{t=0}^{T-1} C_max^t ≤ Δ / (1 - C_max)`. -/
theorem cmax_cumulative_drift_bound (cMax delta : QRat) (T : Nat)
    (hc0 : qLe qZero cMax) (hc1 : qLt cMax qOne) (hd : qLe qZero delta) :
    qLe (qMul delta (geomSum cMax T)) (qDiv delta (qSub qOne cMax) (one_sub_a_pos hc1)) := by
  have hid := geomSum_identity cMax T
  have hpow_nn : qLe qZero (qPow cMax T) := qPow_nonneg_of_nonneg hc0 T
  have hsub_le : qLe (qSub qOne (qPow cMax T)) qOne := by
    have hp : 0 ≤ (qPow cMax T).num := (qZero_le_iff _).mp hpow_nn
    unfold qLe qSub qOne mkQ
    dsimp only
    omega
  have hprod_le : (qSub qOne cMax).num * (geomSum cMax T).num ≤
      (qSub qOne cMax).den * (geomSum cMax T).den := by
    have hq : qLe (qMul (qSub qOne cMax) (geomSum cMax T)) qOne :=
      qLe_trans (by unfold qEq at hid; unfold qLe; omega) hsub_le
    unfold qLe qMul at hq
    dsimp only at hq
    change (qSub qOne cMax).num * (geomSum cMax T).num * 1 ≤ 1 * ((qSub qOne cMax).den * (geomSum cMax T).den) at hq
    omega
  have hd_num : 0 ≤ delta.num := (qZero_le_iff delta).mp hd
  have hd_prod : 0 ≤ delta.num * delta.den := Int.mul_nonneg hd_num (by have := delta.den_pos; omega)
  have hmul := Int.mul_le_mul_of_nonneg_right hprod_le hd_prod
  unfold qLe qMul qDiv
  dsimp only
  have hlhs : delta.num * (geomSum cMax T).num * (delta.den * (qSub qOne cMax).num) =
      (qSub qOne cMax).num * (geomSum cMax T).num * (delta.num * delta.den) := by ac_rfl
  have hrhs : delta.num * (qSub qOne cMax).den * (delta.den * (geomSum cMax T).den) =
      (qSub qOne cMax).den * (geomSum cMax T).den * (delta.num * delta.den) := by ac_rfl
  omega

/-- Part A3: Strict cumulative `T`-turn drift bound for `0 < C_max < 1`, `Δ > 0`, and all `T : Nat`:
    `Δ * ∑_{t=0}^{T-1} C_max^t < Δ / (1 - C_max)`. -/
theorem cmax_cumulative_drift_strict (cMax delta : QRat) (T : Nat)
    (hc0 : qLt qZero cMax) (hc1 : qLt cMax qOne) (hd : qLt qZero delta) :
    qLt (qMul delta (geomSum cMax T)) (qDiv delta (qSub qOne cMax) (one_sub_a_pos hc1)) := by
  have hid := geomSum_identity cMax T
  have hpow_pos : qLt qZero (qPow cMax T) := qPow_pos_of_pos hc0 T
  have hsub_lt : qLt (qSub qOne (qPow cMax T)) qOne := by
    have hp : 0 < (qPow cMax T).num := (qZero_lt_iff _).mp hpow_pos
    unfold qLt qSub qOne mkQ
    dsimp only
    omega
  have hprod_lt : (qSub qOne cMax).num * (geomSum cMax T).num <
      (qSub qOne cMax).den * (geomSum cMax T).den := by
    have hq : qLt (qMul (qSub qOne cMax) (geomSum cMax T)) qOne :=
      qLt_of_qLe_of_qLt (by unfold qEq at hid; unfold qLe; omega) hsub_lt
    unfold qLt qMul at hq
    dsimp only at hq
    change (qSub qOne cMax).num * (geomSum cMax T).num * 1 < 1 * ((qSub qOne cMax).den * (geomSum cMax T).den) at hq
    omega
  have hd_num : 0 < delta.num := (qZero_lt_iff delta).mp hd
  have hd_prod : 0 < delta.num * delta.den := Int.mul_pos hd_num delta.den_pos
  have hmul := Int.mul_lt_mul_of_pos_right hprod_lt hd_prod
  unfold qLt qMul qDiv
  dsimp only
  have hlhs : delta.num * (geomSum cMax T).num * (delta.den * (qSub qOne cMax).num) =
      (qSub qOne cMax).num * (geomSum cMax T).num * (delta.num * delta.den) := by ac_rfl
  have hrhs : delta.num * (qSub qOne cMax).den * (delta.den * (geomSum cMax T).den) =
      (qSub qOne cMax).den * (geomSum cMax T).den * (delta.num * delta.den) := by ac_rfl
  omega

/-- Exact rational Gini-Simpson collision entropy `H_2(p) = 2 * p * (1 - p)` (lower bound on Shannon entropy in nats). -/
def giniEntropy2 (p : QRat) : QRat :=
  qMul (mkQ 2 1) (qMul p (qSub qOne p))

/-- Part A3: Entropy-floor preservation — if `p ∈ [ε, 1 - ε]` with `0 < ε ≤ 1/2`, then `H_2(p) ≥ 2 ε (1 - ε) > 0`. -/
theorem entropy_floor_preserved (p eps : QRat)
    (he0 : qLt qZero eps) (he_half : qLe eps (mkQ 1 2))
    (hp_lo : qLe eps p) (hp_hi : qLe p (qSub qOne eps)) :
    qLe (giniEntropy2 eps) (giniEntropy2 p) ∧ qLt qZero (giniEntropy2 eps) := by
  have he_lt_1 : qLt eps qOne := qLt_of_qLe_of_qLt he_half (by decide)
  have h1e_pos : qLt qZero (qSub qOne eps) := one_sub_a_pos he_lt_1
  have hge_pos : qLt qZero (giniEntropy2 eps) := by
    rw [qZero_lt_iff] at he0 h1e_pos ⊢
    unfold giniEntropy2 qMul mkQ
    dsimp only
    have h1 := Int.mul_pos he0 h1e_pos
    omega
  have hdiff_nn : qLe (giniEntropy2 eps) (giniEntropy2 p) := by
    unfold qLe at hp_lo hp_hi
    unfold qSub qOne mkQ at hp_hi
    dsimp only at hp_hi
    have hA : 0 ≤ p.num * eps.den - eps.num * p.den := by omega
    have hB : 0 ≤ (eps.den - eps.num) * p.den - p.num * eps.den := by
      simp only [Int.one_mul, Int.mul_one] at hp_hi
      omega
    have hprod : 0 ≤ (p.num * eps.den - eps.num * p.den) * ((eps.den - eps.num) * p.den - p.num * eps.den) :=
      Int.mul_nonneg hA hB
    unfold giniEntropy2 qLe qMul qSub qOne mkQ
    dsimp only
    simp only [Int.one_mul, Int.mul_one]
    have hident :
        p.num * (p.den - p.num) * (eps.den * eps.den) -
        eps.num * (eps.den - eps.num) * (p.den * p.den) =
        (p.num * eps.den - eps.num * p.den) * ((eps.den - eps.num) * p.den - p.num * eps.den) := by
      simp only [Int.mul_sub, Int.mul_left_comm, Int.mul_comm]
      omega
    have h2 : 2 * (eps.num * (eps.den - eps.num)) * (p.den * p.den) =
        2 * (eps.num * (eps.den - eps.num) * (p.den * p.den)) := by
      rw [Int.mul_assoc]
    have h3 : 2 * (p.num * (p.den - p.num)) * (eps.den * eps.den) =
        2 * (p.num * (p.den - p.num) * (eps.den * eps.den)) := by
      rw [Int.mul_assoc]
    omega
  exact ⟨hdiff_nn, hge_pos⟩

/-- Part A3: Collapsed policy (`p = 0`) has identically zero entropy (`H_2(0) = 0`). -/
theorem entropy_zero_on_collapse : qEq (giniEntropy2 qZero) qZero := by
  decide

-- ============================================================================
-- Section 3 (Part B): Exact-`Q` Cubic & Quintic Newton-Schulz Spectral Band
-- ============================================================================

/-- Quintic Newton-Schulz odd polynomial coefficients `(a, b, c) / den` for `p(x) = a x + b x^3 + c x^5`. -/
structure QuinticCoeff where
  aNum : Int
  bNum : Int
  cNum : Int
  den : Int
  den_pos : 0 < den

/-- Exact rational evaluation of `p(x) = (aNum*x + bNum*x^3 + cNum*x^5) / den`. -/
def evalQuintic (c : QuinticCoeff) (x : QRat) : QRat :=
  let xd2 := x.den * x.den
  let xd4 := xd2 * xd2
  let xd5 := xd4 * x.den
  let xn2 := x.num * x.num
  let xn3 := xn2 * x.num
  let xn5 := xn3 * xn2
  ⟨c.aNum * x.num * xd4 + c.bNum * xn3 * xd2 + c.cNum * xn5,
   c.den * xd5,
   Int.mul_pos c.den_pos (Int.mul_pos (Int.mul_pos (Int.mul_pos x.den_pos x.den_pos) (Int.mul_pos x.den_pos x.den_pos)) x.den_pos)⟩

/-- Classical cubic Newton-Schulz `p_cubic(x) = (3/2) x - (1/2) x^3`. -/
def cubicNS : QuinticCoeff := ⟨3, -1, 0, 2, by decide⟩

/-- Standard Muon quintic `(3.4445, -4.7750, 2.0315)`. -/
def stdMuon : QuinticCoeff := ⟨34445, -47750, 20315, 10000, by decide⟩

private theorem int_c2 (a : Int) : 2 * a = a + a := by omega
private theorem int_c3 (a : Int) : 3 * a = a + a + a := by omega
private theorem int_c4 (a : Int) : 4 * a = a + a + a + a := by omega
private theorem int_c5 (a : Int) : 5 * a = a + a + a + a + a := by omega
private theorem int_c6 (a : Int) : 6 * a = a + a + a + a + a + a := by omega
private theorem int_c10 (a : Int) : 10 * a = a + a + a + a + a + a + a + a + a + a := by omega

/-- Part B1: Exact cubic NS residual identity `1 - p_cubic(x) = (1/2) * (1 - x)^2 * (x + 2)`. -/
theorem cubic_ns_residual_identity (x : QRat) :
    qEq (qSub qOne (evalQuintic cubicNS x))
        (qMul (mkQ 1 2) (qMul (qMul (qSub qOne x) (qSub qOne x)) (qAdd x (mkQ 2 1)))) := by
  unfold evalQuintic cubicNS qEq qSub qMul qAdd qOne mkQ
  dsimp only
  simp only [Int.zero_mul, Int.add_zero, Int.one_mul, Int.mul_one, Int.neg_mul]
  let n := x.num
  let d := x.den
  have hpoly : 2 * (d * d * d) - 3 * (n * d * d) + n * n * n =
      (d - n) * (d - n) * (n + 2 * d) := by
    simp only [int_c2, int_c3]
    simp only [Int.mul_add, Int.mul_sub, Int.mul_left_comm, Int.mul_comm]
    omega
  have hL : (2 * (d * d * (d * d) * d) - (3 * n * (d * d * (d * d)) + -(n * n * n * (d * d)))) *
      (2 * (d * d * d)) =
      (2 * (d * d * d) - 3 * (n * d * d) + n * n * n) * (2 * (d * d * d * (d * d))) := by
    simp only [int_c2, int_c3]
    simp only [Int.mul_add, Int.mul_sub, Int.mul_neg, Int.mul_left_comm, Int.mul_comm]
    omega
  have hR : (d - n) * (d - n) * (n + 2 * d) * (2 * (d * d * (d * d) * d)) =
      ((d - n) * (d - n) * (n + 2 * d)) * (2 * (d * d * d * (d * d))) := by ac_rfl
  change (2 * (d * d * (d * d) * d) - (3 * n * (d * d * (d * d)) + -(n * n * n * (d * d)))) *
      (2 * (d * d * d)) =
      (d - n) * (d - n) * (n + 2 * d) * (2 * (d * d * (d * d) * d))
  rw [hL, hR, hpoly]

/-- Part B1: Cubic NS never overshoots `1` and ascends monotonically (`x ≤ p_cubic(x) ≤ 1`) on `[0, 1]`. -/
theorem cubic_ns_no_overshoot_and_ascent (x : QRat)
    (hx0 : qLe qZero x) (hx1 : qLe x qOne) :
    qLe x (evalQuintic cubicNS x) ∧ qLe (evalQuintic cubicNS x) qOne := by
  have hx0' : 0 ≤ x.num := (qZero_le_iff x).mp hx0
  have hx1' : x.num ≤ x.den := by unfold qLe qOne mkQ at hx1; dsimp only at hx1; omega
  have hdx : 0 ≤ x.den - x.num := by omega
  have hsum : 0 ≤ x.den + x.num := by have := x.den_pos; omega
  have hxd2 : 0 ≤ x.den * x.den := Int.mul_nonneg (by have := x.den_pos; omega) (by have := x.den_pos; omega)
  have hxd4 : 0 ≤ x.den * x.den * (x.den * x.den) := Int.mul_nonneg hxd2 hxd2
  constructor
  · have hprod : 0 ≤ x.num * ((x.den - x.num) * (x.den + x.num)) * (x.den * x.den * x.den) :=
      Int.mul_nonneg (Int.mul_nonneg hx0' (Int.mul_nonneg hdx hsum)) (Int.mul_nonneg hxd2 (by have := x.den_pos; omega))
    unfold evalQuintic cubicNS qLe
    dsimp only
    simp only [Int.zero_mul, Int.add_zero, Int.neg_mul, Int.one_mul]
    have hdiff :
        (3 * x.num * (x.den * x.den * (x.den * x.den)) + -(x.num * x.num * x.num * (x.den * x.den))) * x.den -
        x.num * (2 * (x.den * x.den * (x.den * x.den) * x.den)) =
        x.num * ((x.den - x.num) * (x.den + x.num)) * (x.den * x.den * x.den) := by
      rw [int_c3, int_c2]
      simp only [Int.mul_add, Int.mul_sub, Int.mul_neg, Int.mul_left_comm, Int.mul_comm]
      omega
    omega
  · have h2 : 0 ≤ (x.den - x.num) * (x.den - x.num) * (x.num + 2 * x.den) * (x.den * x.den) :=
      Int.mul_nonneg (Int.mul_nonneg (Int.mul_nonneg hdx hdx) (by have := x.den_pos; omega)) hxd2
    unfold evalQuintic cubicNS qLe qOne mkQ
    dsimp only
    simp only [Int.zero_mul, Int.add_zero, Int.neg_mul, Int.one_mul, Int.mul_one]
    have hdiff :
        2 * (x.den * x.den * (x.den * x.den) * x.den) -
        (3 * x.num * (x.den * x.den * (x.den * x.den)) + -(x.num * x.num * x.num * (x.den * x.den))) =
        (x.den - x.num) * (x.den - x.num) * (x.num + 2 * x.den) * (x.den * x.den) := by
      rw [int_c2, int_c2, int_c3]
      simp only [Int.mul_add, Int.mul_sub, Int.mul_left_comm, Int.mul_comm]
      omega
    omega

/-- Part B1: Cubic NS is strictly increasing on `[0, 1]`. -/
theorem cubic_ns_strict_mono (x y : QRat)
    (hx0 : qLe qZero x) (hxy : qLt x y) (hy1 : qLe y qOne) :
    qLt (evalQuintic cubicNS x) (evalQuintic cubicNS y) := by
  have hx0' : 0 ≤ x.num := (qZero_le_iff x).mp hx0
  have hy1' : y.num ≤ y.den := by unfold qLe qOne mkQ at hy1; dsimp only at hy1; omega
  have hxd : 0 < x.den := x.den_pos
  have hyd : 0 < y.den := y.den_pos
  let X := x.num * y.den
  let Y := y.num * x.den
  let D := x.den * y.den
  have hX_lt_Y : X < Y := hxy
  have hY_le_D : Y ≤ D := by
    have h := Int.mul_le_mul_of_nonneg_right hy1' (by omega : 0 ≤ x.den)
    dsimp only [Y, D]
    rw [Int.mul_comm x.den y.den]
    exact h
  have hX_nn : 0 ≤ X := Int.mul_nonneg hx0' (by omega)
  have hY_nn : 0 ≤ Y := by omega
  have hX_lt_D : X < D := by omega
  have hD_pos : 0 < D := Int.mul_pos hxd hyd
  have hX2 : X * X < D * D := by
    have h1 : X * X ≤ X * D := Int.mul_le_mul_of_nonneg_left (by omega) hX_nn
    have h2 : X * D < D * D := Int.mul_lt_mul_of_pos_right hX_lt_D hD_pos
    omega
  have hXY : X * Y < D * D := by
    have h1 : X * Y ≤ X * D := Int.mul_le_mul_of_nonneg_left hY_le_D hX_nn
    have h2 : X * D < D * D := Int.mul_lt_mul_of_pos_right hX_lt_D hD_pos
    omega
  have hY2 : Y * Y ≤ D * D := by
    have h1 : Y * Y ≤ Y * D := Int.mul_le_mul_of_nonneg_left hY_le_D hY_nn
    have h2 : Y * D ≤ D * D := Int.mul_le_mul_of_nonneg_right hY_le_D (by omega)
    omega
  have hfac_pos : 0 < (Y - X) * (3 * (D * D) - (X * X + X * Y + Y * Y)) :=
    Int.mul_pos (by omega) (by omega)
  have hscale : 0 < 2 * (x.den * x.den) * (y.den * y.den) :=
    Int.mul_pos (Int.mul_pos (by decide) (Int.mul_pos hxd hxd)) (Int.mul_pos hyd hyd)
  have hbig : 0 < 2 * (x.den * x.den) * (y.den * y.den) *
      ((Y - X) * (3 * (D * D) - (X * X + X * Y + Y * Y))) :=
    Int.mul_pos hscale hfac_pos
  unfold evalQuintic cubicNS qLt
  dsimp only
  simp only [Int.zero_mul, Int.add_zero, Int.neg_mul, Int.one_mul]
  have hdiff :
      (3 * y.num * (y.den * y.den * (y.den * y.den)) + -(y.num * y.num * y.num * (y.den * y.den))) *
        (2 * (x.den * x.den * (x.den * x.den) * x.den)) -
      (3 * x.num * (x.den * x.den * (x.den * x.den)) + -(x.num * x.num * x.num * (x.den * x.den))) *
        (2 * (y.den * y.den * (y.den * y.den) * y.den)) =
      2 * (x.den * x.den) * (y.den * y.den) *
        ((Y - X) * (3 * (D * D) - (X * X + X * Y + Y * Y))) := by
    dsimp only [X, Y, D]
    have hl2 : ∀ a b : Int, a * (2 * b) = 2 * (a * b) := by intro a b; ac_rfl
    rw [hl2, hl2]
    have hinner :
        (3 * y.num * (y.den * y.den * (y.den * y.den)) + -(y.num * y.num * y.num * (y.den * y.den))) *
          (x.den * x.den * (x.den * x.den) * x.den) -
        (3 * x.num * (x.den * x.den * (x.den * x.den)) + -(x.num * x.num * x.num * (x.den * x.den))) *
          (y.den * y.den * (y.den * y.den) * y.den) =
        (x.den * x.den) * (y.den * y.den) *
          ((y.num * x.den - x.num * y.den) *
            (3 * ((x.den * y.den) * (x.den * y.den)) -
              (x.num * y.den * (x.num * y.den) + x.num * y.den * (y.num * x.den) + y.num * x.den * (y.num * x.den)))) := by
      rw [int_c3, int_c3, int_c3]
      simp only [Int.mul_add, Int.mul_sub, Int.mul_neg, Int.mul_left_comm, Int.mul_comm]
      omega
    calc 2 * ((3 * y.num * (y.den * y.den * (y.den * y.den)) + -(y.num * y.num * y.num * (y.den * y.den))) *
              (x.den * x.den * (x.den * x.den) * x.den)) -
         2 * ((3 * x.num * (x.den * x.den * (x.den * x.den)) + -(x.num * x.num * x.num * (x.den * x.den))) *
              (y.den * y.den * (y.den * y.den) * y.den))
        = 2 * ((3 * y.num * (y.den * y.den * (y.den * y.den)) + -(y.num * y.num * y.num * (y.den * y.den))) *
              (x.den * x.den * (x.den * x.den) * x.den) -
            (3 * x.num * (x.den * x.den * (x.den * x.den)) + -(x.num * x.num * x.num * (x.den * x.den))) *
              (y.den * y.den * (y.den * y.den) * y.den)) := by rw [Int.mul_sub]
      _ = 2 * ((x.den * x.den) * (y.den * y.den) *
            ((y.num * x.den - x.num * y.den) *
              (3 * ((x.den * y.den) * (x.den * y.den)) -
                (x.num * y.den * (x.num * y.den) + x.num * y.den * (y.num * x.den) + y.num * x.den * (y.num * x.den))))) := by
            rw [hinner]
      _ = _ := by simp only [Int.mul_assoc]
  omega

/-- Part B1: Cubic NS small-SV growth cap `p_cubic(x) < (3/2) * x` for all `x > 0`. -/
theorem cubic_ns_slope_cap (x : QRat) (hx : qLt qZero x) :
    qLt (evalQuintic cubicNS x) (qMul (mkQ 3 2) x) := by
  have hxp : 0 < x.num := (qZero_lt_iff x).mp hx
  have hx3 : 0 < 2 * (x.num * x.num * x.num * (x.den * x.den * x.den)) :=
    Int.mul_pos (by decide) (Int.mul_pos (Int.mul_pos (Int.mul_pos hxp hxp) hxp)
      (Int.mul_pos (Int.mul_pos x.den_pos x.den_pos) x.den_pos))
  unfold evalQuintic cubicNS qLt qMul mkQ
  dsimp only
  simp only [Int.zero_mul, Int.add_zero, Int.neg_mul, Int.one_mul]
  have hdiff :
      3 * x.num * (2 * (x.den * x.den * (x.den * x.den) * x.den)) -
      (3 * x.num * (x.den * x.den * (x.den * x.den)) + -(x.num * x.num * x.num * (x.den * x.den))) * (2 * x.den) =
      2 * (x.num * x.num * x.num * (x.den * x.den * x.den)) := by
    have h1 : 3 * x.num * (2 * (x.den * x.den * (x.den * x.den) * x.den)) =
        (3 * x.num * (x.den * x.den * (x.den * x.den))) * (2 * x.den) := by ac_rfl
    have h2 : (x.num * x.num * x.num * (x.den * x.den)) * (2 * x.den) =
        2 * (x.num * x.num * x.num * (x.den * x.den * x.den)) := by ac_rfl
    rw [Int.add_mul, Int.neg_mul, h1, h2]
    omega
  omega

/-- `n`-step iteration of a quintic Newton-Schulz polynomial. -/
def iterQuintic (c : QuinticCoeff) : Nat → QRat → QRat
  | 0, x => x
  | n + 1, x => evalQuintic c (iterQuintic c n x)

private theorem cubic_ns_pos_of_pos {x : QRat} (hx0 : qLt qZero x) (hx1 : qLe x qOne) :
    qLt qZero (evalQuintic cubicNS x) :=
  qLt_of_qLt_of_qLe hx0 (cubic_ns_no_overshoot_and_ascent x (qLe_of_qLt hx0) hx1).1

private theorem cubic_ns_iter_bound (x : QRat) (n : Nat)
    (hx0 : qLt qZero x) (hx1 : qLe x qOne) :
    qLt qZero (iterQuintic cubicNS n x) ∧
    qLe (iterQuintic cubicNS n x) qOne ∧
    qLe (iterQuintic cubicNS n x) (qMul (qPow (mkQ 3 2) n) x) := by
  induction n with
  | zero =>
    unfold iterQuintic qPow
    refine ⟨hx0, hx1, ?_⟩
    unfold qLe qMul qOne mkQ; dsimp only; rw [Int.one_mul, Int.one_mul]; exact Int.le_refl _
  | succ k ih =>
    unfold iterQuintic
    have hpos := cubic_ns_pos_of_pos ih.1 ih.2.1
    have hle1 := (cubic_ns_no_overshoot_and_ascent _ (qLe_of_qLt ih.1) ih.2.1).2
    have hcap := qLe_of_qLt (cubic_ns_slope_cap _ ih.1)
    have hmul : qLe (qMul (mkQ 3 2) (iterQuintic cubicNS k x))
                    (qMul (mkQ 3 2) (qMul (qPow (mkQ 3 2) k) x)) :=
      qMul_le_mul_of_nonneg_left (by decide) ih.2.2
    have hassoc : qLe (qMul (mkQ 3 2) (qMul (qPow (mkQ 3 2) k) x))
                      (qMul (qPow (mkQ 3 2) (k + 1)) x) := by
      rw [qPow_succ]
      unfold qLe qMul mkQ; dsimp only
      exact Int.le_of_eq (by ac_rfl)
    exact ⟨hpos, hle1, qLe_trans hcap (qLe_trans hmul hassoc)⟩

/-- Part B1: Classical 10-step cubic NS fails `[0.9969, 1.0018]` at `δ = 10^-5` (`< 1/1000`). -/
theorem cubic_ns_10step_small_sv_obstruction :
    qLt (iterQuintic cubicNS 10 (mkQ 1 100000)) (mkQ 1 1000) ∧
    qLt (iterQuintic cubicNS 10 (mkQ 1 100000)) (mkQ 9969 10000) := by
  have hb := (cubic_ns_iter_bound (mkQ 1 100000) 10 (by decide) (by decide)).2.2
  have h1 : qLt (qMul (qPow (mkQ 3 2) 10) (mkQ 1 100000)) (mkQ 1 1000) := by decide
  have h2 : qLt (mkQ 1 1000) (mkQ 9969 10000) := by decide
  have hr1 := qLt_of_qLe_of_qLt hb h1
  exact ⟨hr1, qLt_of_qLt_of_qLe hr1 (qLe_of_qLt h2)⟩

/-- Part B2: Standard Muon `(3.4445, -4.7750, 2.0315)` fails fixed point at `x = 1` (`p_std(1) = 701/1000 < 0.9969`). -/
theorem std_muon_fixed_point_undershoot :
    qEq (evalQuintic stdMuon qOne) (mkQ 701 1000) ∧
    qLt (evalQuintic stdMuon qOne) (mkQ 9969 10000) := by
  constructor <;> decide

/-- Part B2: Standard Muon exhibits exact spectral overshoot (`> 1.18 > 1.0018`) AND non-monotonicity at `x = 1/2 < 1`. -/
theorem std_muon_overshoot_and_nonmono :
    qEq (evalQuintic stdMuon (mkQ 1 2)) (mkQ 76087 64000) ∧
    qLt (mkQ 10018 10000) (evalQuintic stdMuon (mkQ 1 2)) ∧
    qLt (mkQ 1 2) qOne ∧
    qLt (evalQuintic stdMuon qOne) (evalQuintic stdMuon (mkQ 1 2)) := by
  refine ⟨by decide, by decide, by decide, by decide⟩

private theorem std_muon_small_bound {x : QRat} (hx0 : qLt qZero x) (hx_sm : qLe x (mkQ 1 100)) :
    qLt qZero (evalQuintic stdMuon x) ∧ qLt (evalQuintic stdMuon x) (qMul (mkQ 7 2) x) := by
  have hxp : 0 < x.num := (qZero_lt_iff x).mp hx0
  have hxs : 100 * x.num ≤ x.den := by unfold qLe mkQ at hx_sm; dsimp only at hx_sm; omega
  have hxd : 0 < x.den := x.den_pos
  have hx2_le : 10000 * (x.num * x.num) ≤ x.den * x.den := by
    have h1 := Int.mul_le_mul_of_nonneg_left hxs (by omega : 0 ≤ 100 * x.num)
    have h2 := Int.mul_le_mul_of_nonneg_right hxs (by omega : 0 ≤ x.den)
    have h3 : 100 * x.num * (100 * x.num) = 10000 * (x.num * x.num) := by
      have ha : 100 * x.num * (100 * x.num) = (100 * 100) * (x.num * x.num) := by ac_rfl
      rw [ha]; rfl
    omega
  constructor
  · rw [qZero_lt_iff]
    unfold evalQuintic stdMuon
    dsimp only
    have hpos_d2 : 0 < x.den * x.den := Int.mul_pos hxd hxd
    have hterm : 47750 * (x.num * x.num) < 34445 * (x.den * x.den) := by omega
    have hscale : 0 < x.num * (x.den * x.den) := Int.mul_pos hxp hpos_d2
    have h1 : 47750 * (x.num * x.num) * (x.num * (x.den * x.den)) <
              34445 * (x.den * x.den) * (x.num * (x.den * x.den)) :=
      Int.mul_lt_mul_of_pos_right hterm hscale
    have hx5 : 0 < 20315 * (x.num * x.num * x.num * (x.num * x.num)) :=
      Int.mul_pos (by decide) (Int.mul_pos (Int.mul_pos (Int.mul_pos hxp hxp) hxp) (Int.mul_pos hxp hxp))
    have eA : 34445 * (x.den * x.den) * (x.num * (x.den * x.den)) =
        34445 * x.num * (x.den * x.den * (x.den * x.den)) := by ac_rfl
    have eB : 47750 * (x.num * x.num) * (x.num * (x.den * x.den)) =
        47750 * (x.num * x.num * x.num) * (x.den * x.den) := by ac_rfl
    rw [eA, eB] at h1
    have eNeg : (-47750) * (x.num * x.num * x.num) * (x.den * x.den) =
        -(47750 * (x.num * x.num * x.num) * (x.den * x.den)) := by
      simp only [Int.neg_mul]
    rw [eNeg]
    omega
  · unfold evalQuintic stdMuon qLt qMul mkQ
    dsimp only
    have hpos_d2 : 0 < x.den * x.den := Int.mul_pos hxd hxd
    have hneg_tail : 20315 * (x.num * x.num) < 47750 * (x.den * x.den) := by omega
    have hx3 : 0 < 2 * (x.num * x.num * x.num * x.den) :=
      Int.mul_pos (by decide) (Int.mul_pos (Int.mul_pos (Int.mul_pos hxp hxp) hxp) hxd)
    have h1 : 20315 * (x.num * x.num) * (2 * (x.num * x.num * x.num * x.den)) <
              47750 * (x.den * x.den) * (2 * (x.num * x.num * x.num * x.den)) :=
      Int.mul_lt_mul_of_pos_right hneg_tail hx3
    have h2 : 0 < x.num * (x.den * x.den * (x.den * x.den) * x.den) :=
      Int.mul_pos hxp (Int.mul_pos (Int.mul_pos hpos_d2 hpos_d2) hxd)
    have hlin : 68890 * (x.num * (x.den * x.den * (x.den * x.den) * x.den)) <
                70000 * (x.num * (x.den * x.den * (x.den * x.den) * x.den)) := by omega
    have eL1 : 34445 * x.num * (x.den * x.den * (x.den * x.den)) * (2 * x.den) =
        68890 * (x.num * (x.den * x.den * (x.den * x.den) * x.den)) := by
      have ha : 34445 * x.num * (x.den * x.den * (x.den * x.den)) * (2 * x.den) =
          (34445 * 2) * (x.num * (x.den * x.den * (x.den * x.den) * x.den)) := by ac_rfl
      rw [ha]; rfl
    have eR1 : 7 * x.num * (10000 * (x.den * x.den * (x.den * x.den) * x.den)) =
        70000 * (x.num * (x.den * x.den * (x.den * x.den) * x.den)) := by
      have ha : 7 * x.num * (10000 * (x.den * x.den * (x.den * x.den) * x.den)) =
          (7 * 10000) * (x.num * (x.den * x.den * (x.den * x.den) * x.den)) := by ac_rfl
      rw [ha]; rfl
    have eL2 : (-47750) * (x.num * x.num * x.num) * (x.den * x.den) * (2 * x.den) =
        -(47750 * (x.den * x.den) * (2 * (x.num * x.num * x.num * x.den))) := by
      rw [Int.neg_mul, Int.neg_mul, Int.neg_mul]
      congr 1; ac_rfl
    have eL3 : 20315 * (x.num * x.num * x.num * (x.num * x.num)) * (2 * x.den) =
        20315 * (x.num * x.num) * (2 * (x.num * x.num * x.num * x.den)) := by ac_rfl
    rw [Int.add_mul, Int.add_mul, eL1, eL2, eL3, eR1]
    omega

/-- Part B2: Standard 5-step Muon leaves `δ = 10^-5` dead below `6/1000` (`< 0.9969`). -/
theorem std_muon_5step_small_sv_failure :
    qLt (iterQuintic stdMuon 5 (mkQ 1 100000)) (mkQ 6 1000) ∧
    qLt (iterQuintic stdMuon 5 (mkQ 1 100000)) (mkQ 9969 10000) := by
  have step_le : ∀ {x u : QRat}, qLt qZero x → qLe x u → qLe u (mkQ 1 100) →
      qLt qZero (evalQuintic stdMuon x) ∧ qLe (evalQuintic stdMuon x) (qMul (mkQ 7 2) u) := by
    intro x u hx0 hxu hu
    have hsm := std_muon_small_bound hx0 (qLe_trans hxu hu)
    have hmu : qLe (qMul (mkQ 7 2) x) (qMul (mkQ 7 2) u) :=
      qMul_le_mul_of_nonneg_left (by decide) hxu
    exact ⟨hsm.1, qLe_trans (qLe_of_qLt hsm.2) hmu⟩
  have h1 := step_le (x := mkQ 1 100000) (u := mkQ 1 100000) (by decide) (qLe_refl _) (by decide)
  have h2 := step_le h1.1 h1.2 (by decide)
  have h3 := step_le h2.1 h2.2 (by decide)
  have h4 := step_le h3.1 h3.2 (by decide)
  have h5 := step_le h4.1 h4.2 (by decide)
  have hcap : qLt (qMul (mkQ 7 2) (qMul (mkQ 7 2) (qMul (mkQ 7 2) (qMul (mkQ 7 2) (qMul (mkQ 7 2) (mkQ 1 100000)))))) (mkQ 6 1000) := by decide
  have hlt1 : qLt (iterQuintic stdMuon 5 (mkQ 1 100000)) (mkQ 6 1000) := qLt_of_qLe_of_qLt h5.2 hcap
  exact ⟨hlt1, qLt_of_qLt_of_qLe hlt1 (by decide)⟩

-- ----------------------------------------------------------------------------
-- Universal Homogeneous Degree-5 Bernstein Positivity Engine (Pure-`Init`)
-- ----------------------------------------------------------------------------

/-- Homogeneous degree-5 odd+constant polynomial `C0*B^5 + C1*A*B^4 + C3*A^3*B^2 + C5*A^5`. -/
def evalHomog5 (C0 C1 C3 C5 A B : Int) : Int :=
  let B2 := B * B
  let B4 := B2 * B2
  let B5 := B4 * B
  let A2 := A * A
  let A3 := A2 * A
  let A5 := A3 * A2
  C0 * B5 + C1 * A * B4 + C3 * A3 * B2 + C5 * A5

/-- Six integer homogeneous Bernstein coefficients on `[L/D, U/D]` (independent of `x`). -/
def bernsteinCoeffs5 (C0 C1 C3 C5 L U D : Int) : Int × Int × Int × Int × Int × Int :=
  let D2 := D * D
  let D4 := D2 * D2
  let D5 := D4 * D
  let L2 := L * L
  let L3 := L2 * L
  let L4 := L2 * L2
  let L5 := L4 * L
  let U2 := U * U
  let U3 := U2 * U
  let U4 := U2 * U2
  let U5 := U4 * U
  let b0 := C0 * D5 + C1 * D4 * L + C3 * D2 * L3 + C5 * L5
  let b1 := 5 * C0 * D5 + C1 * D4 * (4 * L + U) + C3 * D2 * (2 * L3 + 3 * L2 * U) + 5 * C5 * L4 * U
  let b2 := 10 * C0 * D5 + C1 * D4 * (6 * L + 4 * U) + C3 * D2 * (L3 + 6 * L2 * U + 3 * L * U2) + 10 * C5 * L3 * U2
  let b3 := 10 * C0 * D5 + C1 * D4 * (4 * L + 6 * U) + C3 * D2 * (3 * L2 * U + 6 * L * U2 + U3) + 10 * C5 * L2 * U3
  let b4 := 5 * C0 * D5 + C1 * D4 * (L + 4 * U) + C3 * D2 * (3 * L * U2 + 2 * U3) + 5 * C5 * L * U4
  let b5 := C0 * D5 + C1 * D4 * U + C3 * D2 * U3 + C5 * U5
  (b0, b1, b2, b3, b4, b5)

private theorem homog5_scale (C0 C1 C3 C5 K A B : Int) :
    evalHomog5 C0 C1 C3 C5 (K * A) (K * B) =
    (K * K * K * K * K) * evalHomog5 C0 C1 C3 C5 A B := by
  unfold evalHomog5
  dsimp only
  simp only [Int.mul_add, Int.mul_left_comm, Int.mul_comm]

private theorem binom_t_s_5 (S T : Int) :
    ((T + S) * (T + S)) * ((T + S) * (T + S)) * (T + S) =
    T * T * T * T * T + 5 * (S * (T * T * T * T)) + 10 * (S * S * (T * T * T)) +
    10 * (S * S * S * (T * T)) + 5 * (S * S * S * S * T) + S * S * S * S * S := by
  rw [int_c5, int_c5, int_c10, int_c10]
  simp only [Int.mul_add, Int.mul_left_comm, Int.mul_comm]
  omega

private theorem binom_1_4 (L U S T : Int) :
    (L * T + U * S) * (((T + S) * (T + S)) * ((T + S) * (T + S))) =
    L * (T * T * T * T * T) + (4 * L + U) * (S * (T * T * T * T)) +
    (6 * L + 4 * U) * (S * S * (T * T * T)) + (4 * L + 6 * U) * (S * S * S * (T * T)) +
    (L + 4 * U) * (S * S * S * S * T) + U * (S * S * S * S * S) := by
  simp only [int_c4, int_c6]
  simp only [Int.mul_add, Int.mul_left_comm, Int.mul_comm]
  omega

private theorem binom_3_2 (L U S T : Int) :
    ((L * T + U * S) * (L * T + U * S) * (L * T + U * S)) * ((T + S) * (T + S)) =
    (L * L * L) * (T * T * T * T * T) +
    (2 * (L * L * L) + 3 * (L * L) * U) * (S * (T * T * T * T)) +
    (L * L * L + 6 * (L * L) * U + 3 * L * (U * U)) * (S * S * (T * T * T)) +
    (3 * (L * L) * U + 6 * L * (U * U) + U * U * U) * (S * S * S * (T * T)) +
    (3 * L * (U * U) + 2 * (U * U * U)) * (S * S * S * S * T) +
    (U * U * U) * (S * S * S * S * S) := by
  simp only [int_c2, int_c3, int_c6]
  simp only [Int.mul_add, Int.mul_left_comm, Int.mul_comm]
  omega

private theorem binom_5_0 (L U S T : Int) :
    ((L * T + U * S) * (L * T + U * S) * (L * T + U * S)) *
    ((L * T + U * S) * (L * T + U * S)) =
    (L * L * (L * L) * L) * (T * T * T * T * T) +
    (5 * (L * L * (L * L)) * U) * (S * (T * T * T * T)) +
    (10 * (L * L * L) * (U * U)) * (S * S * (T * T * T)) +
    (10 * (L * L) * (U * U * U)) * (S * S * S * (T * T)) +
    (5 * L * (U * U * (U * U))) * (S * S * S * S * T) +
    (U * U * (U * U) * U) * (S * S * S * S * S) := by
  rw [int_c5, int_c5, int_c10, int_c10]
  simp only [Int.mul_add, Int.mul_left_comm, Int.mul_comm]
  omega

/-- Master homogeneous Bernstein polynomial identity over `Int` (exact for ALL `C0, C1, C3, C5, L, U, D, S, T`). -/
theorem homog5_bernstein_identity (C0 C1 C3 C5 L U D S T : Int) :
    let bc := bernsteinCoeffs5 C0 C1 C3 C5 L U D
    evalHomog5 C0 C1 C3 C5 (L * T + U * S) (D * (T + S)) =
    bc.1 * (T * T * T * T * T) +
    bc.2.1 * (S * (T * T * T * T)) +
    bc.2.2.1 * (S * S * (T * T * T)) +
    bc.2.2.2.1 * (S * S * S * (T * T)) +
    bc.2.2.2.2.1 * (S * S * S * S * T) +
    bc.2.2.2.2.2 * (S * S * S * S * S) := by
  unfold evalHomog5 bernsteinCoeffs5
  dsimp only
  have h0 := binom_t_s_5 S T
  have h1 := binom_1_4 L U S T
  have h3 := binom_3_2 L U S T
  have h5 := binom_5_0 L U S T
  have e0 : C0 * ((D * (T + S) * (D * (T + S))) * (D * (T + S) * (D * (T + S))) * (D * (T + S))) =
      C0 * (D * D * (D * D) * D) * (((T + S) * (T + S)) * ((T + S) * (T + S)) * (T + S)) := by
    simp only [Int.mul_left_comm, Int.mul_comm]
  have e1 : C1 * (L * T + U * S) * ((D * (T + S) * (D * (T + S))) * (D * (T + S) * (D * (T + S)))) =
      C1 * (D * D * (D * D)) * ((L * T + U * S) * (((T + S) * (T + S)) * ((T + S) * (T + S)))) := by
    simp only [Int.mul_left_comm, Int.mul_comm]
  have e3 : C3 * ((L * T + U * S) * (L * T + U * S) * (L * T + U * S)) * (D * (T + S) * (D * (T + S))) =
      C3 * (D * D) * (((L * T + U * S) * (L * T + U * S) * (L * T + U * S)) * ((T + S) * (T + S))) := by
    simp only [Int.mul_left_comm, Int.mul_comm]
  rw [e0, e1, e3, h0, h1, h3, h5]
  -- Distribute ONLY the outer coefficient sums without swapping numeric constants inside!
  have d5 (A B0 B1 B2 B3 B4 B5 : Int) :
      A * (B0 + B1 + B2 + B3 + B4 + B5) = A * B0 + A * B1 + A * B2 + A * B3 + A * B4 + A * B5 := by
    simp only [Int.mul_add]
  have d4 (A0 A1 A2 A3 M : Int) :
      (A0 + A1 + A2 + A3) * M = A0 * M + A1 * M + A2 * M + A3 * M := by
    simp only [Int.add_mul]
  rw [d5, d5, d5, d5, d4, d4, d4, d4, d4, d4]
  have m00 : C0 * (D * D * (D * D) * D) * (5 * (S * (T * T * T * T))) =
      5 * C0 * (D * D * (D * D) * D) * (S * (T * T * T * T)) := by ac_rfl
  have m01 : C0 * (D * D * (D * D) * D) * (10 * (S * S * (T * T * T))) =
      10 * C0 * (D * D * (D * D) * D) * (S * S * (T * T * T)) := by ac_rfl
  have m02 : C0 * (D * D * (D * D) * D) * (10 * (S * S * S * (T * T))) =
      10 * C0 * (D * D * (D * D) * D) * (S * S * S * (T * T)) := by ac_rfl
  have m03 : C0 * (D * D * (D * D) * D) * (5 * (S * S * S * S * T)) =
      5 * C0 * (D * D * (D * D) * D) * (S * S * S * S * T) := by ac_rfl
  have m51 : C5 * (5 * (L * L * (L * L)) * U * (S * (T * T * T * T))) =
      5 * C5 * (L * L * (L * L)) * U * (S * (T * T * T * T)) := by ac_rfl
  have m52 : C5 * (10 * (L * L * L) * (U * U) * (S * S * (T * T * T))) =
      10 * C5 * (L * L * L) * (U * U) * (S * S * (T * T * T)) := by ac_rfl
  have m53 : C5 * (10 * (L * L) * (U * U * U) * (S * S * S * (T * T))) =
      10 * C5 * (L * L) * (U * U * U) * (S * S * S * (T * T)) := by ac_rfl
  have m54 : C5 * (5 * L * (U * U * (U * U)) * (S * S * S * S * T)) =
      5 * C5 * L * (U * U * (U * U)) * (S * S * S * S * T) := by ac_rfl
  rw [m00, m01, m02, m03, m51, m52, m53, m54]
  simp only [Int.mul_assoc]
  omega

/-- Decidable check that all 6 homogeneous Bernstein coefficients on `[lo, hi]` are `≥ 0`. -/
def checkBernsteinNonneg (C0 C1 C3 C5 : Int) (lo hi : QRat) : Bool :=
  let L := lo.num * hi.den
  let U := hi.num * lo.den
  let D := lo.den * hi.den
  let bc := bernsteinCoeffs5 C0 C1 C3 C5 L U D
  decide (L < U ∧ 0 ≤ bc.1 ∧ 0 ≤ bc.2.1 ∧ 0 ≤ bc.2.2.1 ∧ 0 ≤ bc.2.2.2.1 ∧ 0 ≤ bc.2.2.2.2.1 ∧ 0 ≤ bc.2.2.2.2.2)

/-- Master Single-Interval Bernstein Positivity Theorem: if all 6 Bernstein coefficients are `≥ 0`,
    then `evalHomog5 C0 C1 C3 C5 x.num x.den ≥ 0` for ALL rationals `x ∈ [lo, hi]`. -/
theorem bernstein5_nonneg (C0 C1 C3 C5 : Int) (lo hi : QRat)
    (hchk : checkBernsteinNonneg C0 C1 C3 C5 lo hi = true) :
    ∀ x : QRat, qLe lo x → qLe x hi → 0 ≤ evalHomog5 C0 C1 C3 C5 x.num x.den := by
  intro x hlo hhi
  unfold checkBernsteinNonneg at hchk
  have hdec := of_decide_eq_true hchk
  let L := lo.num * hi.den
  let U := hi.num * lo.den
  let D := lo.den * hi.den
  have hLU : L < U := hdec.1
  have hb0 : 0 ≤ (bernsteinCoeffs5 C0 C1 C3 C5 L U D).1 := hdec.2.1
  have hb1 : 0 ≤ (bernsteinCoeffs5 C0 C1 C3 C5 L U D).2.1 := hdec.2.2.1
  have hb2 : 0 ≤ (bernsteinCoeffs5 C0 C1 C3 C5 L U D).2.2.1 := hdec.2.2.2.1
  have hb3 : 0 ≤ (bernsteinCoeffs5 C0 C1 C3 C5 L U D).2.2.2.1 := hdec.2.2.2.2.1
  have hb4 : 0 ≤ (bernsteinCoeffs5 C0 C1 C3 C5 L U D).2.2.2.2.1 := hdec.2.2.2.2.2.1
  have hb5 : 0 ≤ (bernsteinCoeffs5 C0 C1 C3 C5 L U D).2.2.2.2.2 := hdec.2.2.2.2.2.2
  have hD_pos : 0 < D := Int.mul_pos lo.den_pos hi.den_pos
  let S := x.num * D - L * x.den
  let T := U * x.den - x.num * D
  have hS : 0 ≤ S := by
    unfold qLe at hlo
    have h1 : lo.num * x.den * hi.den ≤ x.num * lo.den * hi.den :=
      Int.mul_le_mul_of_nonneg_right hlo (by have := hi.den_pos; omega)
    dsimp only [S, L, D]
    have e1 : lo.num * hi.den * x.den = lo.num * x.den * hi.den := Int.mul_right_comm _ _ _
    have e2 : x.num * (lo.den * hi.den) = x.num * lo.den * hi.den := (Int.mul_assoc _ _ _).symm
    omega
  have hT : 0 ≤ T := by
    unfold qLe at hhi
    have h1 : x.num * hi.den * lo.den ≤ hi.num * x.den * lo.den :=
      Int.mul_le_mul_of_nonneg_right hhi (by have := lo.den_pos; omega)
    dsimp only [T, U, D]
    have e1 : hi.num * lo.den * x.den = hi.num * x.den * lo.den := Int.mul_right_comm _ _ _
    have e2 : x.num * (lo.den * hi.den) = x.num * hi.den * lo.den := by
      simp only [Int.mul_left_comm, Int.mul_comm]
    omega
  let K := (U - L) * D
  have hK_pos : 0 < K := Int.mul_pos (by omega) hD_pos
  have hA : L * T + U * S = K * x.num := by
    dsimp only [S, T, K]
    simp only [Int.mul_sub, Int.mul_left_comm, Int.mul_comm]
    omega
  have hB : D * (T + S) = K * x.den := by
    dsimp only [S, T, K]
    simp only [Int.mul_sub, Int.mul_add, Int.mul_left_comm, Int.mul_comm]
    omega
  have hid := homog5_bernstein_identity C0 C1 C3 C5 L U D S T
  rw [hA, hB, homog5_scale] at hid
  have hT2 := Int.mul_nonneg hT hT
  have hT3 := Int.mul_nonneg hT2 hT
  have hT4 := Int.mul_nonneg hT3 hT
  have hT5 := Int.mul_nonneg hT4 hT
  have hS2 := Int.mul_nonneg hS hS
  have hS3 := Int.mul_nonneg hS2 hS
  have hS4 := Int.mul_nonneg hS3 hS
  have hS5 := Int.mul_nonneg hS4 hS
  have hrhs_nn : 0 ≤ (K * K * K * K * K) * evalHomog5 C0 C1 C3 C5 x.num x.den := by
    rw [hid]
    have t0 := Int.mul_nonneg hb0 hT5
    have t1 := Int.mul_nonneg hb1 (Int.mul_nonneg hS hT4)
    have t2 := Int.mul_nonneg hb2 (Int.mul_nonneg hS2 hT3)
    have t3 := Int.mul_nonneg hb3 (Int.mul_nonneg hS3 hT2)
    have t4 := Int.mul_nonneg hb4 (Int.mul_nonneg hS4 hT)
    have t5 := Int.mul_nonneg hb5 hS5
    omega
  have hK5_pos : 0 < K * K * K * K * K :=
    Int.mul_pos (Int.mul_pos (Int.mul_pos (Int.mul_pos hK_pos hK_pos) hK_pos) hK_pos) hK_pos
  have hzero : 0 * (K * K * K * K * K) ≤ evalHomog5 C0 C1 C3 C5 x.num x.den * (K * K * K * K * K) := by
    rw [Int.zero_mul, Int.mul_comm]
    exact hrhs_nn
  exact int_mul_pos_cancel_right hK5_pos hzero

/-- Decidable check of a piecewise knot chain for `evalHomog5 ≥ 0` on `[lo, hi]`. -/
def checkPiecewiseBernstein (C0 C1 C3 C5 : Int) : QRat → List QRat → QRat → Bool
  | lo, [], hi => checkBernsteinNonneg C0 C1 C3 C5 lo hi
  | lo, m :: ms, hi => checkBernsteinNonneg C0 C1 C3 C5 lo m && checkPiecewiseBernstein C0 C1 C3 C5 m ms hi

/-- Master Piecewise Bernstein Positivity Theorem over arbitrary rational knot partitions. -/
theorem piecewise_bernstein5_nonneg (C0 C1 C3 C5 : Int) :
    ∀ (lo : QRat) (ms : List QRat) (hi : QRat),
      checkPiecewiseBernstein C0 C1 C3 C5 lo ms hi = true →
      ∀ x : QRat, qLe lo x → qLe x hi → 0 ≤ evalHomog5 C0 C1 C3 C5 x.num x.den := by
  intro lo ms
  induction ms generalizing lo with
  | nil =>
    intro hi hchk x hlo hhi
    exact bernstein5_nonneg C0 C1 C3 C5 lo hi hchk x hlo hhi
  | cons m rest ih =>
    intro hi hchk x hlo hhi
    unfold checkPiecewiseBernstein at hchk
    have hboth := Bool.and_eq_true_iff.mp hchk
    cases qLe_total x m with
    | inl hxm => exact bernstein5_nonneg C0 C1 C3 C5 lo m hboth.1 x hlo hxm
    | inr hmx => exact ih m hi hboth.2 x hmx hhi

/-- Bridge from homogeneous Bernstein certificate to `evalQuintic c x ∈ [tLo, tHi]`. -/
theorem quintic_band_of_bernstein (c : QuinticCoeff) (lo hi tLo tHi : QRat) (ms : List QRat)
    (hlo_cert : checkPiecewiseBernstein (-tLo.num * c.den) (tLo.den * c.aNum) (tLo.den * c.bNum) (tLo.den * c.cNum) lo ms hi = true)
    (hhi_cert : checkPiecewiseBernstein (tHi.num * c.den) (-tHi.den * c.aNum) (-tHi.den * c.bNum) (-tHi.den * c.cNum) lo ms hi = true) :
    ∀ x : QRat, qLe lo x → qLe x hi →
      qLe tLo (evalQuintic c x) ∧ qLe (evalQuintic c x) tHi := by
  intro x hlo hhi
  have hl := piecewise_bernstein5_nonneg _ _ _ _ lo ms hi hlo_cert x hlo hhi
  have hu := piecewise_bernstein5_nonneg _ _ _ _ lo ms hi hhi_cert x hlo hhi
  constructor
  · unfold evalHomog5 at hl
    unfold evalQuintic qLe
    dsimp only at hl ⊢
    have hEq :
        (c.aNum * x.num * (x.den * x.den * (x.den * x.den)) +
         c.bNum * (x.num * x.num * x.num) * (x.den * x.den) +
         c.cNum * (x.num * x.num * x.num * (x.num * x.num))) * tLo.den -
        tLo.num * (c.den * (x.den * x.den * (x.den * x.den) * x.den)) =
        -tLo.num * c.den * (x.den * x.den * (x.den * x.den) * x.den) +
        tLo.den * c.aNum * x.num * (x.den * x.den * (x.den * x.den)) +
        tLo.den * c.bNum * (x.num * x.num * x.num) * (x.den * x.den) +
        tLo.den * c.cNum * (x.num * x.num * x.num * (x.num * x.num)) := by
      rw [Int.add_mul, Int.add_mul, Int.neg_mul, Int.neg_mul]
      have ea : c.aNum * x.num * (x.den * x.den * (x.den * x.den)) * tLo.den =
          tLo.den * c.aNum * x.num * (x.den * x.den * (x.den * x.den)) := by ac_rfl
      have eb : c.bNum * (x.num * x.num * x.num) * (x.den * x.den) * tLo.den =
          tLo.den * c.bNum * (x.num * x.num * x.num) * (x.den * x.den) := by ac_rfl
      have ec : c.cNum * (x.num * x.num * x.num * (x.num * x.num)) * tLo.den =
          tLo.den * c.cNum * (x.num * x.num * x.num * (x.num * x.num)) := by ac_rfl
      have ed : tLo.num * (c.den * (x.den * x.den * (x.den * x.den) * x.den)) =
          tLo.num * c.den * (x.den * x.den * (x.den * x.den) * x.den) := by ac_rfl
      rw [ea, eb, ec, ed]
      omega
    omega
  · unfold evalHomog5 at hu
    unfold evalQuintic qLe
    dsimp only at hu ⊢
    have hEq :
        tHi.num * (c.den * (x.den * x.den * (x.den * x.den) * x.den)) -
        (c.aNum * x.num * (x.den * x.den * (x.den * x.den)) +
         c.bNum * (x.num * x.num * x.num) * (x.den * x.den) +
         c.cNum * (x.num * x.num * x.num * (x.num * x.num))) * tHi.den =
        tHi.num * c.den * (x.den * x.den * (x.den * x.den) * x.den) +
        -tHi.den * c.aNum * x.num * (x.den * x.den * (x.den * x.den)) +
        -tHi.den * c.bNum * (x.num * x.num * x.num) * (x.den * x.den) +
        -tHi.den * c.cNum * (x.num * x.num * x.num * (x.num * x.num)) := by
      rw [Int.add_mul, Int.add_mul]
      simp only [Int.neg_mul]
      have ea : c.aNum * x.num * (x.den * x.den * (x.den * x.den)) * tHi.den =
          tHi.den * c.aNum * x.num * (x.den * x.den * (x.den * x.den)) := by ac_rfl
      have eb : c.bNum * (x.num * x.num * x.num) * (x.den * x.den) * tHi.den =
          tHi.den * c.bNum * (x.num * x.num * x.num) * (x.den * x.den) := by ac_rfl
      have ec : c.cNum * (x.num * x.num * x.num * (x.num * x.num)) * tHi.den =
          tHi.den * c.cNum * (x.num * x.num * x.num * (x.num * x.num)) := by ac_rfl
      have ed : tHi.num * (c.den * (x.den * x.den * (x.den * x.den) * x.den)) =
          tHi.num * c.den * (x.den * x.den * (x.den * x.den) * x.den) := by ac_rfl
      rw [ea, eb, ec, ed]
      omega
    omega

/-- Part B2 (Universal Expulsion): Standard Muon maps the ENTIRE `[0.9969, 1.0018]` band strictly below `0.72` (0 fixed points in target band!). -/
theorem std_muon_expels_entire_target_band :
    ∀ x : QRat, qLe (mkQ 9969 10000) x → qLe x (mkQ 10018 10000) →
      qLe (evalQuintic stdMuon x) (mkQ 72 100) := by
  intro x hlo hhi
  have hcert : checkBernsteinNonneg (72 * stdMuon.den) (-100 * stdMuon.aNum) (-100 * stdMuon.bNum) (-100 * stdMuon.cNum)
      (mkQ 9969 10000) (mkQ 10018 10000) = true := by decide
  have hu := bernstein5_nonneg _ _ _ _ _ _ hcert x hlo hhi
  unfold evalHomog5 at hu
  unfold evalQuintic qLe mkQ
  dsimp only at hu ⊢
  have hEq :
      72 * (stdMuon.den * (x.den * x.den * (x.den * x.den) * x.den)) -
      (stdMuon.aNum * x.num * (x.den * x.den * (x.den * x.den)) +
       stdMuon.bNum * (x.num * x.num * x.num) * (x.den * x.den) +
       stdMuon.cNum * (x.num * x.num * x.num * (x.num * x.num))) * 100 =
      72 * stdMuon.den * (x.den * x.den * (x.den * x.den) * x.den) +
      -100 * stdMuon.aNum * x.num * (x.den * x.den * (x.den * x.den)) +
      -100 * stdMuon.bNum * (x.num * x.num * x.num) * (x.den * x.den) +
      -100 * stdMuon.cNum * (x.num * x.num * x.num * (x.num * x.num)) := by
    rw [Int.add_mul, Int.add_mul]
    simp only [Int.neg_mul]
    have ea : stdMuon.aNum * x.num * (x.den * x.den * (x.den * x.den)) * 100 =
        100 * stdMuon.aNum * x.num * (x.den * x.den * (x.den * x.den)) := by ac_rfl
    have eb : stdMuon.bNum * (x.num * x.num * x.num) * (x.den * x.den) * 100 =
        100 * stdMuon.bNum * (x.num * x.num * x.num) * (x.den * x.den) := by ac_rfl
    have ec : stdMuon.cNum * (x.num * x.num * x.num * (x.num * x.num)) * 100 =
        100 * stdMuon.cNum * (x.num * x.num * x.num * (x.num * x.num)) := by ac_rfl
    have ed : 72 * (stdMuon.den * (x.den * x.den * (x.den * x.den) * x.den)) =
        72 * stdMuon.den * (x.den * x.den * (x.den * x.den) * x.den) := by ac_rfl
    rw [ea, eb, ec, ed]
    omega
  omega

-- ----------------------------------------------------------------------------
-- Clean-Room 10-Step Polar-Express Minimax Quintic Schedule (cushion=0.024, safety=1.01)
-- ----------------------------------------------------------------------------

def peCoeff16 : QuinticCoeff := ⟨41199, -117321, 86022, 10000, by decide⟩
def peCoeff7  : QuinticCoeff := ⟨40206, -109491, 79186, 10000, by decide⟩
def peCoeff8  : QuinticCoeff := ⟨34570,  -71589, 46920, 10000, by decide⟩
def peCoeff9  : QuinticCoeff := ⟨23415,  -24162, 10648, 10000, by decide⟩
def peCoeff10 : QuinticCoeff := ⟨18994,  -12994,  3999, 10000, by decide⟩

/-- Full 10-step clean-room Polar-Express composition `p_10 ∘ ... ∘ p_1`. -/
def pe10 (x : QRat) : QRat :=
  let x1  := evalQuintic peCoeff16 x
  let x2  := evalQuintic peCoeff16 x1
  let x3  := evalQuintic peCoeff16 x2
  let x4  := evalQuintic peCoeff16 x3
  let x5  := evalQuintic peCoeff16 x4
  let x6  := evalQuintic peCoeff16 x5
  let x7  := evalQuintic peCoeff7  x6
  let x8  := evalQuintic peCoeff8  x7
  let x9  := evalQuintic peCoeff9  x8
  evalQuintic peCoeff10 x9

theorem pe10_step1_bounds : ∀ x : QRat, qLe (mkQ 1 100000) x → qLe x qOne →
    qLe (mkQ 1 25000) (evalQuintic peCoeff16 x) ∧ qLe (evalQuintic peCoeff16 x) (mkQ 9921 10000) :=
  quintic_band_of_bernstein peCoeff16 (mkQ 1 100000) qOne (mkQ 1 25000) (mkQ 9921 10000)
    [mkQ 1 4, mkQ 3 8, mkQ 1 2, mkQ 3 4] (by decide) (by decide)

theorem pe10_step2_bounds : ∀ x : QRat, qLe (mkQ 1 25000) x → qLe x (mkQ 9921 10000) →
    qLe (mkQ 163 1000000) (evalQuintic peCoeff16 x) ∧ qLe (evalQuintic peCoeff16 x) (mkQ 9921 10000) :=
  quintic_band_of_bernstein peCoeff16 (mkQ 1 25000) (mkQ 9921 10000) (mkQ 163 1000000) (mkQ 9921 10000)
    [mkQ 1 4, mkQ 3 8, mkQ 1 2, mkQ 3 4] (by decide) (by decide)

theorem pe10_step3_bounds : ∀ x : QRat, qLe (mkQ 163 1000000) x → qLe x (mkQ 9921 10000) →
    qLe (mkQ 167 250000) (evalQuintic peCoeff16 x) ∧ qLe (evalQuintic peCoeff16 x) (mkQ 9921 10000) :=
  quintic_band_of_bernstein peCoeff16 (mkQ 163 1000000) (mkQ 9921 10000) (mkQ 167 250000) (mkQ 9921 10000)
    [mkQ 1 4, mkQ 3 8, mkQ 1 2, mkQ 3 4] (by decide) (by decide)

theorem pe10_step4_bounds : ∀ x : QRat, qLe (mkQ 167 250000) x → qLe x (mkQ 9921 10000) →
    qLe (mkQ 273 100000) (evalQuintic peCoeff16 x) ∧ qLe (evalQuintic peCoeff16 x) (mkQ 9921 10000) :=
  quintic_band_of_bernstein peCoeff16 (mkQ 167 250000) (mkQ 9921 10000) (mkQ 273 100000) (mkQ 9921 10000)
    [mkQ 1 4, mkQ 3 8, mkQ 1 2, mkQ 3 4] (by decide) (by decide)

theorem pe10_step5_bounds : ∀ x : QRat, qLe (mkQ 273 100000) x → qLe x (mkQ 9921 10000) →
    qLe (mkQ 1119 100000) (evalQuintic peCoeff16 x) ∧ qLe (evalQuintic peCoeff16 x) (mkQ 9921 10000) :=
  quintic_band_of_bernstein peCoeff16 (mkQ 273 100000) (mkQ 9921 10000) (mkQ 1119 100000) (mkQ 9921 10000)
    [mkQ 1 4, mkQ 3 8, mkQ 1 2, mkQ 3 4] (by decide) (by decide)

theorem pe10_step6_bounds : ∀ x : QRat, qLe (mkQ 1119 100000) x → qLe x (mkQ 9921 10000) →
    qLe (mkQ 917 20000) (evalQuintic peCoeff16 x) ∧ qLe (evalQuintic peCoeff16 x) (mkQ 9921 10000) :=
  quintic_band_of_bernstein peCoeff16 (mkQ 1119 100000) (mkQ 9921 10000) (mkQ 917 20000) (mkQ 9921 10000)
    [mkQ 1 4, mkQ 3 8, mkQ 1 2, mkQ 3 4, mkQ 7 8] (by decide) (by decide)

theorem pe10_step7_bounds : ∀ x : QRat, qLe (mkQ 917 20000) x → qLe x (mkQ 9921 10000) →
    qLe (mkQ 1823 10000) (evalQuintic peCoeff7 x) ∧ qLe (evalQuintic peCoeff7 x) (mkQ 9921 10000) :=
  quintic_band_of_bernstein peCoeff7 (mkQ 917 20000) (mkQ 9921 10000) (mkQ 1823 10000) (mkQ 9921 10000)
    [mkQ 1 4, mkQ 3 8, mkQ 2 5, mkQ 1 2, mkQ 3 4, mkQ 4 5, mkQ 7 8] (by decide) (by decide)

theorem pe10_step8_bounds : ∀ x : QRat, qLe (mkQ 1823 10000) x → qLe x (mkQ 9921 10000) →
    qLe (mkQ 731 1250) (evalQuintic peCoeff8 x) ∧ qLe (evalQuintic peCoeff8 x) (mkQ 4961 5000) :=
  quintic_band_of_bernstein peCoeff8 (mkQ 1823 10000) (mkQ 9921 10000) (mkQ 731 1250) (mkQ 4961 5000)
    [mkQ 1 4, mkQ 3 8, mkQ 2 5, mkQ 7 16, mkQ 1 2, mkQ 3 4] (by decide) (by decide)

theorem pe10_step9_bounds : ∀ x : QRat, qLe (mkQ 731 1250) x → qLe x (mkQ 4961 5000) →
    qLe (mkQ 9541 10000) (evalQuintic peCoeff9 x) ∧ qLe (evalQuintic peCoeff9 x) (mkQ 4961 5000) :=
  quintic_band_of_bernstein peCoeff9 (mkQ 731 1250) (mkQ 4961 5000) (mkQ 9541 10000) (mkQ 4961 5000)
    [mkQ 3 4] (by decide) (by decide)

theorem pe10_step10_bounds : ∀ x : QRat, qLe (mkQ 9541 10000) x → qLe x (mkQ 4961 5000) →
    qLe (mkQ 9969 10000) (evalQuintic peCoeff10 x) ∧ qLe (evalQuintic peCoeff10 x) (mkQ 10018 10000) :=
  quintic_band_of_bernstein peCoeff10 (mkQ 9541 10000) (mkQ 4961 5000) (mkQ 9969 10000) (mkQ 10018 10000)
    [] (by decide) (by decide)

/-- Part B3 (Crown Jewel): Universal Continuum 10-Step Spectral Contraction Band Certificate
    for ALL rationals `x ∈ [10^-5, 1]`: `pe10(x) ∈ [0.9969, 1.0018]`. -/
theorem pe10_universal_band_enclosure :
    ∀ x : QRat, qLe (mkQ 1 100000) x → qLe x qOne →
      qLe (mkQ 9969 10000) (pe10 x) ∧ qLe (pe10 x) (mkQ 10018 10000) := by
  intro x hlo hhi
  unfold pe10
  dsimp only
  have s1  := pe10_step1_bounds  x hlo hhi
  have s2  := pe10_step2_bounds  _ s1.1 s1.2
  have s3  := pe10_step3_bounds  _ s2.1 s2.2
  have s4  := pe10_step4_bounds  _ s3.1 s3.2
  have s5  := pe10_step5_bounds  _ s4.1 s4.2
  have s6  := pe10_step6_bounds  _ s5.1 s5.2
  have s7  := pe10_step7_bounds  _ s6.1 s6.2
  have s8  := pe10_step8_bounds  _ s7.1 s7.2
  have s9  := pe10_step9_bounds  _ s8.1 s8.2
  exact pe10_step10_bounds _ s9.1 s9.2

/-- Part B3: Universal worst-case spectral-norm deviation `|pe10(x) - 1| ≤ 31/10000` on `[10^-5, 1]`. -/
theorem pe10_worst_case_spectral_deviation :
    ∀ x : QRat, qLe (mkQ 1 100000) x → qLe x qOne →
      qLe (qAbs (qSub (pe10 x) qOne)) (mkQ 31 10000) := by
  intro x hlo hhi
  have hb := pe10_universal_band_enclosure x hlo hhi
  have h1 := hb.1
  have h2 := hb.2
  unfold qLe mkQ at h1 h2
  dsimp only at h1 h2
  unfold qLe qAbs qSub qOne mkQ
  dsimp only
  split <;> omega

-- ============================================================================
-- Section 4 (Part C): 192D Rotary-Free `v_j` Block-64 Exact Decomposition
-- ============================================================================

/-- Part C1: Exact zero-padding / zero-remainder tiling `192 = 3 × 64 = 3 × (4 × 16)`. -/
theorem dim192_exact_tiling :
    192 = 3 * 64 ∧ 192 % 64 = 0 ∧ 192 = 3 * (4 * 16) := by
  decide

/-- Part C1: `192` is NOT a power of two (`∀ k, 2^k ≠ 192`), obstructing any single `H_{2^k}`. -/
theorem dim192_not_power_of_two : ∀ k : Nat, 2 ^ k ≠ 192 := by
  intro k
  match k with
  | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 => decide
  | k' + 8 =>
    have hpow : 2 ^ (k' + 8) ≥ 256 := by
      induction k' with
      | zero => decide
      | succ m ih =>
        have h1 : 2 ^ (m + 1 + 8) = 2 * 2 ^ (m + 8) := by
          have : m + 1 + 8 = (m + 8) + 1 := by omega
          rw [this, Nat.pow_succ, Nat.mul_comm]
        omega
    omega

/-- Part C1: `H_256` forces `64` zero-padded dead channels (`33.3%` overhead) and `H_128` leaves a `64D` remainder. -/
theorem dim192_pow2_obstructions :
    2 ^ 8 = 256 ∧ 256 - 192 = 64 ∧ 64 * 3 = 192 ∧
    2 ^ 7 = 128 ∧ 192 - 128 = 64 ∧ 128 < 192 ∧ 192 < 256 := by
  decide

/-- Finite integer sum over `0 .. k-1`. -/
def sumRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | k + 1, f => sumRange k f + f k

def sumFin {n : Nat} (f : Fin n → Int) : Int :=
  sumRange n (fun i => if h : i < n then f ⟨i, h⟩ else 0)

def dot {n : Nat} (x y : Fin n → Int) : Int :=
  sumFin (fun i => x i * y i)

def sqNorm {n : Nat} (x : Fin n → Int) : Int :=
  dot x x

def matVec {m n : Nat} (M : Fin m → Fin n → Int) (x : Fin n → Int) (r : Fin m) : Int :=
  sumFin (fun c => M r c * x c)

def matMul {m k n : Nat} (A : Fin m → Fin k → Int) (B : Fin k → Fin n → Int)
    (r : Fin m) (c : Fin n) : Int :=
  sumFin (fun t => A r t * B t c)

def matTrans {m n : Nat} (M : Fin m → Fin n → Int) (r : Fin n) (c : Fin m) : Int :=
  M c r

def scaleId (n : Nat) (s : Int) (r c : Fin n) : Int :=
  if r.val = c.val then s else 0

private theorem sumRange_congr (k : Nat) (f g : Nat → Int) (h : ∀ i, i < k → f i = g i) :
    sumRange k f = sumRange k g := by
  induction k with
  | zero => rfl
  | succ m ih =>
    change sumRange m f + f m = sumRange m g + g m
    rw [ih (fun i hi => h i (by omega)), h m (by omega)]

private theorem sumRange_zero_fn (k : Nat) : sumRange k (fun _ => 0) = 0 := by
  induction k with
  | zero => rfl
  | succ m ih =>
    change sumRange m (fun _ => 0) + 0 = 0
    rw [ih]
    omega

private theorem sumRange_add (k : Nat) (f g : Nat → Int) :
    sumRange k (fun i => f i + g i) = sumRange k f + sumRange k g := by
  induction k with
  | zero => rfl
  | succ m ih =>
    change sumRange m (fun i => f i + g i) + (f m + g m) = (sumRange m f + f m) + (sumRange m g + g m)
    rw [ih]
    omega

private theorem sumRange_mul_left (k : Nat) (c : Int) (f : Nat → Int) :
    sumRange k (fun i => c * f i) = c * sumRange k f := by
  induction k with
  | zero => simp [sumRange]
  | succ m ih =>
    change sumRange m (fun i => c * f i) + c * f m = c * (sumRange m f + f m)
    rw [ih, Int.mul_add]

private theorem sumRange_mul_right (k : Nat) (f : Nat → Int) (c : Int) :
    sumRange k (fun i => f i * c) = sumRange k f * c := by
  induction k with
  | zero => simp [sumRange]
  | succ m ih =>
    change sumRange m (fun i => f i * c) + f m * c = (sumRange m f + f m) * c
    rw [ih, Int.add_mul]

private theorem sumRange_swap (m n : Nat) (f : Nat → Nat → Int) :
    sumRange m (fun i => sumRange n (fun j => f i j)) =
    sumRange n (fun j => sumRange m (fun i => f i j)) := by
  induction m with
  | zero =>
    change 0 = sumRange n (fun _ => 0)
    exact (sumRange_zero_fn n).symm
  | succ k ih =>
    change sumRange k (fun i => sumRange n (fun j => f i j)) + sumRange n (fun j => f k j) =
      sumRange n (fun j => sumRange k (fun i => f i j) + f k j)
    rw [ih, ← sumRange_add]

private theorem sumRange_add_len (a b : Nat) (f : Nat → Int) :
    sumRange (a + b) f = sumRange a f + sumRange b (fun j => f (a + j)) := by
  induction b with
  | zero => simp [sumRange]
  | succ m ih =>
    have h1 : a + (m + 1) = (a + m) + 1 := by omega
    rw [h1]
    change sumRange (a + m) f + f (a + m) = sumRange a f + (sumRange m (fun j => f (a + j)) + f (a + m))
    rw [ih]
    omega

private theorem sumRange_single (k idx : Nat) (val : Int) (hidx : idx < k) :
    sumRange k (fun i => if i = idx then val else 0) = val := by
  induction k with
  | zero => omega
  | succ m ih =>
    change sumRange m (fun i => if i = idx then val else 0) + (if m = idx then val else 0) = val
    by_cases hm : m = idx
    · subst hm
      have hz : sumRange m (fun i => if i = m then val else 0) = 0 := by
        rw [sumRange_congr m _ (fun _ => 0) (fun i hi => by
          have hne : i ≠ m := by omega
          simp only [hne, ↓reduceIte])]
        exact sumRange_zero_fn m
      simp only [hz, ↓reduceIte, Int.zero_add]
    · have hlt : idx < m := by omega
      rw [ih hlt]
      simp only [hm, ↓reduceIte, Int.add_zero]

private theorem sumRange_mul_block (a b : Nat) (f : Nat → Int) :
    sumRange (a * b) f = sumRange a (fun q => sumRange b (fun r => f (q * b + r))) := by
  induction a with
  | zero => simp [sumRange]
  | succ m ih =>
    have hm : (m + 1) * b = m * b + b := Nat.succ_mul m b
    rw [hm, sumRange_add_len, ih]
    rfl

private theorem sumFin_congr {n : Nat} (f g : Fin n → Int) (h : ∀ i, f i = g i) :
    sumFin f = sumFin g := by
  unfold sumFin
  apply sumRange_congr
  intro i hi
  simp only [hi, ↓reduceDIte, h]

private theorem sumFin_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    sumFin (fun i => c * f i) = c * sumFin f := by
  unfold sumFin
  rw [← sumRange_mul_left]
  apply sumRange_congr
  intro i hi
  simp only [hi, ↓reduceDIte]

private theorem sumFin_mul_right {n : Nat} (f : Fin n → Int) (c : Int) :
    sumFin (fun i => f i * c) = sumFin f * c := by
  unfold sumFin
  rw [← sumRange_mul_right]
  apply sumRange_congr
  intro i hi
  simp only [hi, ↓reduceDIte]

private theorem sumFin_swap {m n : Nat} (f : Fin m → Fin n → Int) :
    sumFin (fun i => sumFin (fun j => f i j)) = sumFin (fun j => sumFin (fun i => f i j)) := by
  unfold sumFin
  have hL : sumRange m (fun i => if h : i < m then sumRange n (fun j => if hj : j < n then f ⟨i, h⟩ ⟨j, hj⟩ else 0) else 0) =
      sumRange m (fun i => sumRange n (fun j => if hi : i < m then (if hj : j < n then f ⟨i, hi⟩ ⟨j, hj⟩ else 0) else 0)) := by
    apply sumRange_congr; intro i hi; simp only [hi, ↓reduceDIte]
  have hR : sumRange n (fun j => if hj : j < n then sumRange m (fun i => if hi : i < m then f ⟨i, hi⟩ ⟨j, hj⟩ else 0) else 0) =
      sumRange n (fun j => sumRange m (fun i => if hi : i < m then (if hj : j < n then f ⟨i, hi⟩ ⟨j, hj⟩ else 0) else 0)) := by
    apply sumRange_congr; intro j hj; simp only [hj, ↓reduceDIte]
  rw [hL, hR, sumRange_swap]

private theorem sumFin_single_scale {n : Nat} (k : Fin n) (s : Int) (x : Fin n → Int) :
    sumFin (fun c => (if k.val = c.val then s else 0) * x c) = s * x k := by
  unfold sumFin
  have h1 : sumRange n (fun i => if h : i < n then (if k.val = i then s else 0) * x ⟨i, h⟩ else 0) =
      sumRange n (fun i => if i = k.val then s * x k else 0) := by
    apply sumRange_congr
    intro i hi
    by_cases hik : i = k.val
    · subst hik
      simp only [hi, ↓reduceDIte, ↓reduceIte]
    · have hki : k.val ≠ i := fun h => hik h.symm
      simp only [hi, ↓reduceDIte, hki, hik, ↓reduceIte, Int.zero_mul]
  rw [h1]
  exact sumRange_single n k.val (s * x k) k.isLt

theorem matVec_matMul {m k n : Nat} (A : Fin m → Fin k → Int) (B : Fin k → Fin n → Int)
    (x : Fin n → Int) (r : Fin m) :
    matVec A (matVec B x) r = matVec (matMul A B) x r := by
  unfold matVec matMul
  have h1 : sumFin (fun t => A r t * sumFin (fun c => B t c * x c)) =
      sumFin (fun t => sumFin (fun c => A r t * (B t c * x c))) := by
    apply sumFin_congr; intro t; rw [← sumFin_mul_left]
  rw [h1, sumFin_swap]
  apply sumFin_congr
  intro c
  rw [← sumFin_mul_right]
  apply sumFin_congr
  intro t
  rw [Int.mul_assoc]

theorem dot_matVec_left {m n : Nat} (M : Fin m → Fin n → Int)
    (x : Fin n → Int) (y : Fin m → Int) :
    dot (matVec M x) y = dot x (matVec (matTrans M) y) := by
  unfold dot matVec matTrans
  have h1 : sumFin (fun r => sumFin (fun c => M r c * x c) * y r) =
      sumFin (fun r => sumFin (fun c => (M r c * x c) * y r)) := by
    apply sumFin_congr; intro r; rw [← sumFin_mul_right]
  rw [h1, sumFin_swap]
  apply sumFin_congr
  intro c
  rw [← sumFin_mul_left]
  apply sumFin_congr
  intro r
  simp only [Int.mul_left_comm, Int.mul_comm]

theorem matVec_scaleId_roundtrip {m n : Nat} (A : Fin m → Fin n → Int) (B : Fin n → Fin m → Int)
    (s : Int) (hAB : ∀ r c, matMul A B r c = scaleId m s r c)
    (x : Fin m → Int) (r : Fin m) :
    matVec A (matVec B x) r = s * x r := by
  rw [matVec_matMul]
  unfold matVec
  have h1 : sumFin (fun c => matMul A B r c * x c) = sumFin (fun c => scaleId m s r c * x c) := by
    apply sumFin_congr; intro c; rw [hAB r c]
  rw [h1]
  exact sumFin_single_scale r s x

theorem matVec_scaleId_sqNorm {m n : Nat} (M : Fin m → Fin n → Int) (s : Int)
    (hMtM : ∀ r c, matMul (matTrans M) M r c = scaleId n s r c) (x : Fin n → Int) :
    sqNorm (matVec M x) = s * sqNorm x := by
  unfold sqNorm
  rw [dot_matVec_left]
  unfold dot
  have h1 : sumFin (fun i => x i * matVec (matTrans M) (matVec M x) i) =
      sumFin (fun i => s * (x i * x i)) := by
    apply sumFin_congr
    intro i
    rw [matVec_scaleId_roundtrip (matTrans M) M s hMtM x i]
    simp only [Int.mul_left_comm]
  rw [h1, sumFin_mul_left]

-- Elementary Hadamard & Sloane Had.16.3 Definitions
def popcount6 (v : Nat) : Nat :=
  (v &&& 1) + ((v >>> 1) &&& 1) + ((v >>> 2) &&& 1) +
  ((v >>> 3) &&& 1) + ((v >>> 4) &&& 1) + ((v >>> 5) &&& 1)

def hadWalsh (n : Nat) (r c : Fin n) : Int :=
  if popcount6 (r.val &&& c.val) % 2 = 0 then 1 else -1

def H4  : Fin 4  → Fin 4  → Int := hadWalsh 4
def H16 : Fin 16 → Fin 16 → Int := hadWalsh 16
def H64 : Fin 64 → Fin 64 → Int := hadWalsh 64

/-- Sloane Class-III `Had.16.3` row negative-entry bitmasks (`bit c = 1` iff entry is `-1`). -/
def had163NegMask (r : Fin 16) : Nat :=
  match r.val with
  | 0  => 0x0000 | 1  => 0xAAAA | 2  => 0xCCCC | 3  => 0x6666
  | 4  => 0xF0F0 | 5  => 0x5A5A | 6  => 0x3C3C | 7  => 0x9696
  | 8  => 0xFF00 | 9  => 0x17E8 | 10 => 0x8B74 | 11 => 0x639C
  | 12 => 0x2DD2 | 13 => 0xC53A | 14 => 0x59A6 | _  => 0xB14E

def Had163 (r c : Fin 16) : Int :=
  if ((had163NegMask r >>> c.val) &&& 1) = 1 then -1 else 1

/-- Kronecker product `A ⊗ B` (`4×4` ⊗ `16×16` → `64×64`). -/
def kron4x16 (A : Fin 4 → Fin 4 → Int) (B : Fin 16 → Fin 16 → Int)
    (r c : Fin 64) : Int :=
  A ⟨r.val / 16, by omega⟩ ⟨c.val / 16, by omega⟩ *
  B ⟨r.val % 16, by omega⟩ ⟨c.val % 16, by omega⟩

/-- `3`-block diagonal lift `I_3 ⊗ M` (`64×64` → `192×192`, zero padding). -/
def blockDiag3 (M : Fin 64 → Fin 64 → Int) (r c : Fin 192) : Int :=
  if r.val / 64 = c.val / 64 then
    M ⟨r.val % 64, by omega⟩ ⟨c.val % 64, by omega⟩
  else
    0

/-- Unnormalized `64×64` operator `M_64 = H_4 ⊗ Had.16.3` (orthonormal `U_64 = (1/8) M_64`). -/
def M64 : Fin 64 → Fin 64 → Int := kron4x16 H4 Had163

/-- Unnormalized `192×192` rotary-free `v_j` operator `M_192 = I_3 ⊗ (H_4 ⊗ Had.16.3)` (orthonormal `U_192 = (1/8) M_192`). -/
def M192 : Fin 192 → Fin 192 → Int := blockDiag3 M64

/-- Unnormalized `192×192` Walsh-Hadamard baseline `I_3 ⊗ H_64`. -/
def W192 : Fin 192 → Fin 192 → Int := blockDiag3 (kron4x16 H4 H16)

theorem H4_orthog_right : ∀ r c : Fin 4, matMul H4 (matTrans H4) r c = scaleId 4 4 r c := by
  decide

theorem H4_orthog_left : ∀ r c : Fin 4, matMul (matTrans H4) H4 r c = scaleId 4 4 r c := by
  decide

theorem Had163_orthog_right : ∀ r c : Fin 16, matMul Had163 (matTrans Had163) r c = scaleId 16 16 r c := by
  decide

theorem Had163_orthog_left : ∀ r c : Fin 16, matMul (matTrans Had163) Had163 r c = scaleId 16 16 r c := by
  decide

/-- Part C2: Exact `16D` Walsh cross-coherence on all Class-III non-Sylvester rows (`9 ≤ r`) AND modes (`9 ≤ c`): `|dot| ≤ 8` (`2×` tighter than `16`). -/
theorem Had163_walsh_coherence_rows_le_8 :
    ∀ r c : Fin 16, 9 ≤ r.val → -8 ≤ dot (Had163 r) (H16 c) ∧ dot (Had163 r) (H16 c) ≤ 8 := by
  decide

theorem Had163_walsh_coherence_modes_le_8 :
    ∀ r c : Fin 16, 9 ≤ c.val → -8 ≤ dot (Had163 r) (H16 c) ∧ dot (Had163 r) (H16 c) ≤ 8 := by
  decide

/-- Part C2 (Sharp Domain Boundary): On Sylvester-shared modes `c < 9`, `Had.16.3` row `c` equals `H_16` row `c`,
    so `dot (Had163 c) (H16 c) = 16` (proving `9 ≤ c` is sharp for the `2×` coherence bound `≤ 8`). -/
theorem Had163_low_modes_match_walsh :
    ∀ c : Fin 16, c.val < 9 → dot (Had163 c) (H16 c) = 16 := by
  decide

theorem kron4x16_trans (A : Fin 4 → Fin 4 → Int) (B : Fin 16 → Fin 16 → Int) (r c : Fin 64) :
    matTrans (kron4x16 A B) r c = kron4x16 (matTrans A) (matTrans B) r c := rfl

theorem kron4x16_mul (A1 A2 : Fin 4 → Fin 4 → Int) (B1 B2 : Fin 16 → Fin 16 → Int) (r c : Fin 64) :
    matMul (kron4x16 A1 B1) (kron4x16 A2 B2) r c =
    kron4x16 (matMul A1 A2) (matMul B1 B2) r c := by
  unfold matMul kron4x16 sumFin
  dsimp only
  change sumRange (4 * 16) _ = _
  rw [sumRange_mul_block 4 16]
  have hinner :
      sumRange 4 (fun q => sumRange 16 (fun rem =>
        if h : q * 16 + rem < 64 then
          A1 ⟨r.val / 16, by omega⟩ ⟨(q * 16 + rem) / 16, by omega⟩ *
          B1 ⟨r.val % 16, by omega⟩ ⟨(q * 16 + rem) % 16, by omega⟩ *
          (A2 ⟨(q * 16 + rem) / 16, by omega⟩ ⟨c.val / 16, by omega⟩ *
           B2 ⟨(q * 16 + rem) % 16, by omega⟩ ⟨c.val % 16, by omega⟩)
        else 0)) =
      sumRange 4 (fun q =>
        (if hq : q < 4 then A1 ⟨r.val / 16, by omega⟩ ⟨q, hq⟩ * A2 ⟨q, hq⟩ ⟨c.val / 16, by omega⟩ else 0) *
        sumRange 16 (fun rem =>
          if hr : rem < 16 then B1 ⟨r.val % 16, by omega⟩ ⟨rem, hr⟩ * B2 ⟨rem, hr⟩ ⟨c.val % 16, by omega⟩ else 0)) := by
    apply sumRange_congr
    intro q hq
    rw [← sumRange_mul_left]
    apply sumRange_congr
    intro rem hrem
    have hlt : q * 16 + rem < 64 := by omega
    have hdiv : (q * 16 + rem) / 16 = q := by omega
    have hmod : (q * 16 + rem) % 16 = rem := by omega
    simp only [hlt, hq, hrem, ↓reduceDIte, hdiv, hmod]
    ac_rfl
  rw [hinner, sumRange_mul_right]

theorem kron4x16_scaleId (sA sB : Int) (r c : Fin 64) :
    kron4x16 (scaleId 4 sA) (scaleId 16 sB) r c = scaleId 64 (sA * sB) r c := by
  unfold kron4x16 scaleId
  dsimp only
  by_cases hrc : r.val = c.val
  · simp only [hrc, ↓reduceIte]
  · by_cases hq : r.val / 16 = c.val / 16
    · have hmod : r.val % 16 ≠ c.val % 16 := by omega
      simp only [hrc, hq, hmod, ↓reduceIte, Int.mul_zero]
    · simp only [hrc, hq, ↓reduceIte, Int.zero_mul]

theorem M64_orthog_right (r c : Fin 64) : matMul M64 (matTrans M64) r c = scaleId 64 64 r c := by
  unfold M64
  have ht : matTrans (kron4x16 H4 Had163) = kron4x16 (matTrans H4) (matTrans Had163) := rfl
  rw [ht, kron4x16_mul]
  have h1 : kron4x16 (matMul H4 (matTrans H4)) (matMul Had163 (matTrans Had163)) r c =
      kron4x16 (scaleId 4 4) (scaleId 16 16) r c := by
    unfold kron4x16
    rw [H4_orthog_right, Had163_orthog_right]
  rw [h1, kron4x16_scaleId]
  rfl

theorem M64_orthog_left (r c : Fin 64) : matMul (matTrans M64) M64 r c = scaleId 64 64 r c := by
  unfold M64
  have ht : matTrans (kron4x16 H4 Had163) = kron4x16 (matTrans H4) (matTrans Had163) := rfl
  rw [ht, kron4x16_mul]
  have h1 : kron4x16 (matMul (matTrans H4) H4) (matMul (matTrans Had163) Had163) r c =
      kron4x16 (scaleId 4 4) (scaleId 16 16) r c := by
    unfold kron4x16
    rw [H4_orthog_left, Had163_orthog_left]
  rw [h1, kron4x16_scaleId]
  rfl

/-- Part C2: Exact `64D` Walsh cross-coherence on all Class-III modes `9 ≤ c % 16`: `|dot| ≤ 32` (`2×` tighter than `64`). -/
theorem M64_walsh_coherence_modes_le_32 (r c : Fin 64) (hc : 9 ≤ c.val % 16) :
    -32 ≤ dot (M64 r) (kron4x16 H4 H16 c) ∧ dot (M64 r) (kron4x16 H4 H16 c) ≤ 32 := by
  have hdot : dot (M64 r) (kron4x16 H4 H16 c) =
      matMul (kron4x16 H4 Had163) (kron4x16 (matTrans H4) (matTrans H16)) r c := rfl
  rw [hdot, kron4x16_mul]
  unfold kron4x16
  rw [H4_orthog_right]
  unfold scaleId
  have hhad : matMul Had163 (matTrans H16) ⟨r.val % 16, by omega⟩ ⟨c.val % 16, by omega⟩ =
      dot (Had163 ⟨r.val % 16, by omega⟩) (H16 ⟨c.val % 16, by omega⟩) := rfl
  rw [hhad]
  have h8 := Had163_walsh_coherence_modes_le_8 ⟨r.val % 16, by omega⟩ ⟨c.val % 16, by omega⟩ hc
  split
  · constructor <;> omega
  · simp only [Int.zero_mul]; constructor <;> omega

theorem blockDiag3_trans (M : Fin 64 → Fin 64 → Int) (r c : Fin 192) :
    matTrans (blockDiag3 M) r c = blockDiag3 (matTrans M) r c := by
  unfold matTrans blockDiag3
  split <;> split <;> first | rfl | omega

theorem blockDiag3_mul (A B : Fin 64 → Fin 64 → Int) (r c : Fin 192) :
    matMul (blockDiag3 A) (blockDiag3 B) r c = blockDiag3 (matMul A B) r c := by
  unfold matMul blockDiag3 sumFin
  dsimp only
  change sumRange (3 * 64) _ = _
  rw [sumRange_mul_block 3 64]
  by_cases hrc : r.val / 64 = c.val / 64
  · simp only [hrc, ↓reduceIte]
    have hsingle :
        sumRange 3 (fun q => sumRange 64 (fun rem =>
          if h : q * 64 + rem < 192 then
            (if c.val / 64 = (q * 64 + rem) / 64 then A ⟨r.val % 64, by omega⟩ ⟨(q * 64 + rem) % 64, by omega⟩ else 0) *
            (if (q * 64 + rem) / 64 = c.val / 64 then B ⟨(q * 64 + rem) % 64, by omega⟩ ⟨c.val % 64, by omega⟩ else 0)
          else 0)) =
        sumRange 3 (fun q => if q = c.val / 64 then
          sumRange 64 (fun rem => if hrem : rem < 64 then A ⟨r.val % 64, by omega⟩ ⟨rem, hrem⟩ * B ⟨rem, hrem⟩ ⟨c.val % 64, by omega⟩ else 0)
        else 0) := by
      apply sumRange_congr
      intro q hq
      by_cases hqc : q = c.val / 64
      · subst hqc
        simp only [↓reduceIte]
        apply sumRange_congr
        intro rem hrem
        have hlt : c.val / 64 * 64 + rem < 192 := by omega
        have hdiv : (c.val / 64 * 64 + rem) / 64 = c.val / 64 := by omega
        have hmod : (c.val / 64 * 64 + rem) % 64 = rem := by omega
        simp only [hlt, hrem, hdiv, hmod, ↓reduceDIte, ↓reduceIte]
      · simp only [hqc, ↓reduceIte]
        rw [sumRange_congr 64 _ (fun _ => 0) (fun rem hrem => by
          have hlt : q * 64 + rem < 192 := by omega
          have hdiv : (q * 64 + rem) / 64 = q := by omega
          have hneq : c.val / 64 ≠ q := fun h => hqc h.symm
          simp only [hlt, hdiv, hneq, ↓reduceDIte, ↓reduceIte, Int.zero_mul])]
        exact sumRange_zero_fn 64
    rw [hsingle]
    exact sumRange_single 3 (c.val / 64) _ (by omega)
  · simp only [hrc, ↓reduceIte]
    rw [sumRange_congr 3 _ (fun _ => 0) (fun q hq => by
      rw [sumRange_congr 64 _ (fun _ => 0) (fun rem hrem => by
        have hlt : q * 64 + rem < 192 := by omega
        have hdiv : (q * 64 + rem) / 64 = q := by omega
        by_cases hqr : r.val / 64 = q
        · have hqc : q ≠ c.val / 64 := by omega
          simp only [hlt, hdiv, hqr, hqc, ↓reduceDIte, ↓reduceIte, Int.mul_zero]
        · simp only [hlt, hdiv, hqr, ↓reduceDIte, ↓reduceIte, Int.zero_mul])]
      exact sumRange_zero_fn 64)]
    exact sumRange_zero_fn 3

theorem blockDiag3_scaleId (s : Int) (r c : Fin 192) :
    blockDiag3 (scaleId 64 s) r c = scaleId 192 s r c := by
  unfold blockDiag3 scaleId
  dsimp only
  by_cases hrc : r.val = c.val
  · simp only [hrc, ↓reduceIte]
  · by_cases hq : r.val / 64 = c.val / 64
    · have hmod : r.val % 64 ≠ c.val % 64 := by omega
      simp only [hrc, hq, hmod, ↓reduceIte]
    · simp only [hrc, hq, ↓reduceIte]

/-- Part C2: Exact `192×192` right orthogonality `M_192 M_192^T = 64 I_192` (`U_192 U_192^T = I_192`). -/
theorem M192_orthog_right (r c : Fin 192) :
    matMul M192 (matTrans M192) r c = scaleId 192 64 r c := by
  unfold M192
  have ht : matTrans (blockDiag3 M64) = blockDiag3 (matTrans M64) :=
    funext fun a => funext fun b => blockDiag3_trans M64 a b
  rw [ht, blockDiag3_mul]
  have h1 : blockDiag3 (matMul M64 (matTrans M64)) r c = blockDiag3 (scaleId 64 64) r c := by
    unfold blockDiag3
    split
    · exact M64_orthog_right _ _
    · rfl
  rw [h1, blockDiag3_scaleId]

/-- Part C2: Exact `192×192` left orthogonality `M_192^T M_192 = 64 I_192` (`U_192^T U_192 = I_192`). -/
theorem M192_orthog_left (r c : Fin 192) :
    matMul (matTrans M192) M192 r c = scaleId 192 64 r c := by
  unfold M192
  have ht : matTrans (blockDiag3 M64) = blockDiag3 (matTrans M64) :=
    funext fun a => funext fun b => blockDiag3_trans M64 a b
  rw [ht, blockDiag3_mul]
  have h1 : blockDiag3 (matMul (matTrans M64) M64) r c = blockDiag3 (scaleId 64 64) r c := by
    unfold blockDiag3
    split
    · exact M64_orthog_left _ _
    · rfl
  rw [h1, blockDiag3_scaleId]

/-- Part C2: Exact `U^T` roundtrip inverse on arbitrary `192D` rotary-free value vectors `x`. -/
theorem M192_roundtrip_left (x : Fin 192 → Int) (r : Fin 192) :
    matVec (matTrans M192) (matVec M192 x) r = 64 * x r :=
  matVec_scaleId_roundtrip (matTrans M192) M192 64 M192_orthog_left x r

theorem M192_roundtrip_right (x : Fin 192 → Int) (r : Fin 192) :
    matVec M192 (matVec (matTrans M192) x) r = 64 * x r :=
  matVec_scaleId_roundtrip M192 (matTrans M192) 64 M192_orthog_right x r

/-- Part C2: Exact Parseval norm preservation `‖M_192 x‖² = 64 ‖x‖²` (`‖U_192 x‖² = ‖x‖²`). -/
theorem M192_sqNorm_scale (x : Fin 192 → Int) :
    sqNorm (matVec M192 x) = 64 * sqNorm x :=
  matVec_scaleId_sqNorm M192 64 M192_orthog_left x

/-- Part C2: Exact `192D` Walsh cross-coherence across all 3 blocks on Class-III modes `9 ≤ c % 16`:
    `|⟨M_192[r], (I_3 ⊗ H_64)[c]⟩| ≤ 32` (`2×` tighter than `64` achieved by `I_3 ⊗ H_64`). -/
theorem M192_walsh_coherence_modes_le_32 (r c : Fin 192) (hc : 9 ≤ c.val % 16) :
    -32 ≤ dot (M192 r) (W192 c) ∧ dot (M192 r) (W192 c) ≤ 32 := by
  have hdot : dot (M192 r) (W192 c) = matMul M192 (matTrans W192) r c := rfl
  rw [hdot]
  unfold M192 W192
  have ht : matTrans (blockDiag3 (kron4x16 H4 H16)) = blockDiag3 (matTrans (kron4x16 H4 H16)) :=
    funext fun a => funext fun b => blockDiag3_trans (kron4x16 H4 H16) a b
  rw [ht, blockDiag3_mul]
  unfold blockDiag3
  split
  · have hc64 : 9 ≤ (c.val % 64) % 16 := by omega
    exact M64_walsh_coherence_modes_le_32 ⟨r.val % 64, by omega⟩ ⟨c.val % 64, by omega⟩ hc64
  · constructor <;> omega

/-- Part C2 (Sharp Domain Boundary): On modes `c % 16 < 9`, `dot (M_192[c], (I_3 ⊗ H_64)[c]) = 64`
    (e.g. `c = 0`), proving `9 ≤ c % 16` is the exact sharp domain for the `≤ 32` bound. -/
theorem M192_low_modes_coherence_eq_64 (c : Fin 192) (hc : c.val % 16 < 9) :
    dot (M192 c) (W192 c) = 64 := by
  have hdot : dot (M192 c) (W192 c) = matMul M192 (matTrans W192) c c := rfl
  rw [hdot]
  unfold M192 W192
  have ht : matTrans (blockDiag3 (kron4x16 H4 H16)) = blockDiag3 (matTrans (kron4x16 H4 H16)) :=
    funext fun a => funext fun b => blockDiag3_trans (kron4x16 H4 H16) a b
  rw [ht, blockDiag3_mul]
  unfold blockDiag3
  simp only [↓reduceIte]
  unfold M64
  have ht64 : matTrans (kron4x16 H4 H16) = kron4x16 (matTrans H4) (matTrans H16) := rfl
  rw [ht64, kron4x16_mul]
  unfold kron4x16
  rw [H4_orthog_right]
  unfold scaleId
  simp only [↓reduceIte]
  have hhad : matMul Had163 (matTrans H16) ⟨(c.val % 64) % 16, by omega⟩ ⟨(c.val % 64) % 16, by omega⟩ =
      dot (Had163 ⟨(c.val % 64) % 16, by omega⟩) (H16 ⟨(c.val % 64) % 16, by omega⟩) := rfl
  rw [hhad]
  have hc16 : (c.val % 64) % 16 < 9 := by omega
  rw [Had163_low_modes_match_walsh ⟨(c.val % 64) % 16, by omega⟩ hc16]
  decide

/-- Part C2: `M_192` is strictly non-symmetric and non-involutive (`U^T` is required, NOT `U`). -/
theorem M192_not_symm_not_involutive :
    M192 ⟨9, by decide⟩ ⟨1, by decide⟩ ≠ M192 ⟨1, by decide⟩ ⟨9, by decide⟩ ∧
    matMul M192 M192 ⟨1, by decide⟩ ⟨1, by decide⟩ ≠ scaleId 192 64 ⟨1, by decide⟩ ⟨1, by decide⟩ := by
  constructor
  · decide
  · unfold M192
    rw [blockDiag3_mul]
    unfold blockDiag3 scaleId M64
    dsimp only
    rw [kron4x16_mul]
    decide

/-- R5 Lean Negative Control: flipping a single sign in `M_192` destroys orthogonality. -/
def perturbedM192 (r c : Fin 192) : Int :=
  if r.val = 0 ∧ c.val = 0 then -M192 r c else M192 r c

theorem perturbed_M192_not_orthog :
    matMul perturbedM192 (matTrans perturbedM192) ⟨0, by decide⟩ ⟨1, by decide⟩ ≠
    scaleId 192 64 ⟨0, by decide⟩ ⟨1, by decide⟩ := by
  have hval : matMul perturbedM192 (matTrans perturbedM192) ⟨0, by decide⟩ ⟨1, by decide⟩ = -2 := by
    unfold matMul matTrans perturbedM192 sumFin
    have hsplit : sumRange 192 (fun t => if h : t < 192 then
        (if (0 = 0 ∧ t = 0) then -M192 ⟨0, by decide⟩ ⟨t, h⟩ else M192 ⟨0, by decide⟩ ⟨t, h⟩) *
        (if (1 = 0 ∧ t = 0) then -M192 ⟨1, by decide⟩ ⟨t, h⟩ else M192 ⟨1, by decide⟩ ⟨t, h⟩) else 0) =
      sumRange 64 (fun t => if h : t < 64 then
        (if t = 0 then -M64 ⟨0, by decide⟩ ⟨t, h⟩ else M64 ⟨0, by decide⟩ ⟨t, h⟩) *
        M64 ⟨1, by decide⟩ ⟨t, h⟩ else 0) := by
      change sumRange (64 + 128) _ = _
      rw [sumRange_add_len 64 128]
      have hz : sumRange 128 (fun j => if h : 64 + j < 192 then
          (if (0 = 0 ∧ 64 + j = 0) then -M192 ⟨0, by decide⟩ ⟨64 + j, h⟩ else M192 ⟨0, by decide⟩ ⟨64 + j, h⟩) *
          (if (1 = 0 ∧ 64 + j = 0) then -M192 ⟨1, by decide⟩ ⟨64 + j, h⟩ else M192 ⟨1, by decide⟩ ⟨64 + j, h⟩) else 0) = 0 := by
        rw [sumRange_congr 128 _ (fun _ => 0) (fun j hj => by
          have hlt : 64 + j < 192 := by omega
          have hne : (0 : Nat) ≠ (64 + j) / 64 := by omega
          have hne0 : 64 + j ≠ 0 := by omega
          simp only [hlt, hne0, and_false, ↓reduceDIte, ↓reduceIte]
          unfold M192 blockDiag3
          have h0div : (0 : Nat) / 64 = 0 := rfl
          simp only [h0div, hne, ↓reduceIte, Int.zero_mul])]
        exact sumRange_zero_fn 128
      rw [hz, Int.add_zero]
      apply sumRange_congr
      intro t ht
      have hlt : t < 192 := by omega
      have hdiv : t / 64 = 0 := by omega
      have hmod : t % 64 = t := by omega
      simp only [ht, hlt, ↓reduceDIte]
      unfold M192 blockDiag3
      have h0d : (0 : Nat) / 64 = 0 := rfl
      simp only [h0d, hdiv, hmod, ↓reduceIte, Nat.zero_mod, Nat.one_mod]
      by_cases ht0 : t = 0
      · subst ht0
        simp only [and_self, ↓reduceIte]
        rfl
      · simp only [ht0, and_false, ↓reduceIte]
    rw [hsplit]
    decide
  rw [hval]
  decide

end Spec
