namespace Spec

/-!
Pure-`Init` Lean 4.36.0 formalization for `EXP-SIGMA-QUARTER-OPTIMALITY`:
  - Part A: Universal `Sigma^{1/4} |W|^{-1/2}` minimax quantization optimality over exact
    positive rationals (`PQ`/`QRat`), `Sigma^{1/2}` overshoot obstruction (isotropic zero-gain
    and correlated-weight Chebyshev strict degradation), exact 2-scale `kappa = 100` (`121/202`),
    and exact power-family `alpha^* = 1/4` reflection symmetry, global uniqueness, and strict
    unimodality.
  - Part B: Exact `H_4 ⊗ Had.16.3` Kronecker factorization, `2x` Walsh cross-coherence
    separation, universal single-spike leakage and `g=64` peak/RMS compression (`1/8`),
    universal parametric simultaneous separation (`g=16` dilution vs `g=64` compression),
    and inter-block `B_16` scale-cancellation obstruction.
Zero Mathlib, zero external packages, zero `Classical.choice`, zero `sorryAx`,
zero `Lean.ofReduceBool` / `Lean.trustCompiler`.
-/

/-! ## Section 1: Elementary `Int` & Exact Rational (`QRat` / `PQ`) Foundations -/

private theorem ite_of_true {α : Type} {p : Prop} [Decidable p] (h : p) (a b : α) :
    (if p then a else b) = a := by
  split
  · rfl
  · contradiction

private theorem ite_of_false {α : Type} {p : Prop} [Decidable p] (h : ¬ p) (a b : α) :
    (if p then a else b) = b := by
  split
  · contradiction
  · rfl

private theorem dite_of_true {α : Type} {p : Prop} [Decidable p] (h : p)
    (a : p → α) (b : ¬ p → α) : (if hp : p then a hp else b hp) = a h := by
  split
  · rfl
  · contradiction

private theorem dite_of_false {α : Type} {p : Prop} [Decidable p] (h : ¬ p)
    (a : p → α) (b : ¬ p → α) : (if hp : p then a hp else b hp) = b h := by
  split
  · contradiction
  · rfl

theorem sq_nonneg (a : Int) : 0 ≤ a * a := by
  by_cases h : 0 ≤ a
  · exact Int.mul_nonneg h h
  · have hneg : 0 ≤ -a := by omega
    have hprod : 0 ≤ (-a) * (-a) := Int.mul_nonneg hneg hneg
    have heq : (-a) * (-a) = a * a := Int.neg_mul_neg a a
    rw [heq] at hprod
    exact hprod

theorem sq_pos_of_ne_zero {a : Int} (ha : a ≠ 0) : 0 < a * a := by
  by_cases h : 0 < a
  · exact Int.mul_pos h h
  · have hneg : 0 < -a := by omega
    have hprod : 0 < (-a) * (-a) := Int.mul_pos hneg hneg
    have heq : (-a) * (-a) = a * a := Int.neg_mul_neg a a
    rw [heq] at hprod
    exact hprod

theorem sq_eq_zero_iff (a : Int) : a * a = 0 ↔ a = 0 := by
  constructor
  · intro h
    by_cases ha : a = 0
    · exact ha
    · have hpos := sq_pos_of_ne_zero ha
      omega
  · intro h
    rw [h]
    rfl

theorem mul_eq_zero_iff (a b : Int) : a * b = 0 ↔ a = 0 ∨ b = 0 := by
  constructor
  · intro h
    by_cases ha : a = 0
    · exact Or.inl ha
    · by_cases hb : b = 0
      · exact Or.inr hb
      · have hp : 0 < (a * b) * (a * b) := by
          have ha2 := sq_pos_of_ne_zero ha
          have hb2 := sq_pos_of_ne_zero hb
          have hm := Int.mul_pos ha2 hb2
          have heq : (a * b) * (a * b) = (a * a) * (b * b) := by
            rw [Int.mul_assoc, Int.mul_left_comm b a b, ← Int.mul_assoc]
          rw [heq]
          exact hm
        rw [h] at hp
        omega
  · intro h
    cases h with
    | inl ha => rw [ha]; exact Int.zero_mul b
    | inr hb => rw [hb]; exact Int.mul_zero a

theorem mul_le_mul_of_nonneg_right' {a b c : Int} (hab : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c := by
  have hdiff : 0 ≤ b - a := by omega
  have hprod : 0 ≤ (b - a) * c := Int.mul_nonneg hdiff hc
  rw [Int.sub_mul] at hprod
  omega

theorem mul_lt_mul_of_pos_right' {a b c : Int} (hab : a < b) (hc : 0 < c) :
    a * c < b * c := by
  have hdiff : 0 < b - a := by omega
  have hprod : 0 < (b - a) * c := Int.mul_pos hdiff hc
  rw [Int.sub_mul] at hprod
  omega

theorem mul_lt_mul_of_pos_left' {a b c : Int} (hab : a < b) (hc : 0 < c) :
    c * a < c * b := by
  rw [Int.mul_comm c a, Int.mul_comm c b]
  exact mul_lt_mul_of_pos_right' hab hc

theorem mul_cancel_right_pos {a b c : Int} (hc : 0 < c) (h : a * c = b * c) : a = b := by
  have hsub : (a - b) * c = 0 := by
    rw [Int.sub_mul]
    omega
  have h0 := (mul_eq_zero_iff (a - b) c).mp hsub
  cases h0 with
  | inl hab => omega
  | inr hc0 => omega

theorem le_of_mul_le_mul_right_pos {a b c : Int} (hc : 0 < c) (h : a * c ≤ b * c) : a ≤ b := by
  by_cases hab : a ≤ b
  · exact hab
  · have hlt : b < a := by omega
    have hm := mul_lt_mul_of_pos_right' hlt hc
    omega

theorem lt_of_mul_lt_mul_right_pos {a b c : Int} (hc : 0 < c) (h : a * c < b * c) : a < b := by
  by_cases hab : a < b
  · exact hab
  · have hle : b ≤ a := by omega
    have hm := mul_le_mul_of_nonneg_right' hle (by omega : 0 ≤ c)
    omega

/-- Exact integer absolute value. -/
def intAbs (x : Int) : Int :=
  if 0 ≤ x then x else -x

theorem intAbs_nonneg (x : Int) : 0 ≤ intAbs x := by
  unfold intAbs
  split
  · assumption
  · omega

theorem intAbs_eq_of_nonneg {x : Int} (hx : 0 ≤ x) : intAbs x = x :=
  ite_of_true hx x (-x)

theorem intAbs_eq_of_neg {x : Int} (hx : x < 0) : intAbs x = -x :=
  ite_of_false (by omega) x (-x)

theorem intAbs_neg (x : Int) : intAbs (-x) = intAbs x := by
  unfold intAbs
  split <;> split <;> omega

theorem intAbs_mul (a b : Int) : intAbs (a * b) = intAbs a * intAbs b := by
  by_cases ha : 0 ≤ a
  · by_cases hb : 0 ≤ b
    · rw [intAbs_eq_of_nonneg (Int.mul_nonneg ha hb),
          intAbs_eq_of_nonneg ha, intAbs_eq_of_nonneg hb]
    · have hbn : b < 0 := by omega
      have hnb : 0 ≤ -b := by omega
      have hmul : 0 ≤ -(a * b) := by
        have h1 : 0 ≤ a * (-b) := Int.mul_nonneg ha hnb
        rw [Int.mul_neg] at h1
        exact h1
      rw [intAbs_eq_of_nonneg ha, intAbs_eq_of_neg hbn]
      by_cases hab0 : a * b = 0
      · rw [hab0, intAbs_eq_of_nonneg (by omega), Int.mul_neg]
        omega
      · have habn : a * b < 0 := by omega
        rw [intAbs_eq_of_neg habn, Int.mul_neg]
  · have han : a < 0 := by omega
    have hna : 0 ≤ -a := by omega
    by_cases hb : 0 ≤ b
    · have hmul : 0 ≤ -(a * b) := by
        have h1 : 0 ≤ (-a) * b := Int.mul_nonneg hna hb
        rw [Int.neg_mul] at h1
        exact h1
      rw [intAbs_eq_of_neg han, intAbs_eq_of_nonneg hb]
      by_cases hab0 : a * b = 0
      · rw [hab0, intAbs_eq_of_nonneg (by omega), Int.neg_mul]
        omega
      · have habn : a * b < 0 := by omega
        rw [intAbs_eq_of_neg habn, Int.neg_mul]
    · have hbn : b < 0 := by omega
      have hnb : 0 ≤ -b := by omega
      have hmul : 0 ≤ a * b := by
        have h1 : 0 ≤ (-a) * (-b) := Int.mul_nonneg hna hnb
        rw [Int.neg_mul_neg] at h1
        exact h1
      rw [intAbs_eq_of_nonneg hmul, intAbs_eq_of_neg han, intAbs_eq_of_neg hbn, Int.neg_mul_neg]

/-- Exact integer natural power `a ^ k`. -/
def intPow (a : Int) : Nat → Int
  | 0 => 1
  | k + 1 => intPow a k * a

theorem intPow_zero (a : Int) : intPow a 0 = 1 := rfl
theorem intPow_succ (a : Int) (k : Nat) : intPow a (k + 1) = intPow a k * a := rfl

theorem intPow_pos {a : Int} (ha : 0 < a) : ∀ k : Nat, 0 < intPow a k
  | 0 => by show (0 : Int) < 1; omega
  | k + 1 => Int.mul_pos (intPow_pos ha k) ha

theorem intPow_add (a : Int) (m : Nat) : ∀ n : Nat, intPow a (m + n) = intPow a m * intPow a n
  | 0 => by rw [Nat.add_zero, intPow_zero, Int.mul_one]
  | n + 1 => by
      rw [← Nat.add_assoc, intPow_succ, intPow_add a m n, intPow_succ, Int.mul_assoc]

theorem intPow_mul_base (a b : Int) : ∀ k : Nat, intPow (a * b) k = intPow a k * intPow b k
  | 0 => rfl
  | k + 1 => by
      rw [intPow_succ, intPow_succ, intPow_succ, intPow_mul_base a b k]
      rw [Int.mul_assoc, Int.mul_left_comm (intPow b k) a b, ← Int.mul_assoc]

theorem intPow_lt_of_lt_pos {a b : Int} (ha : 0 < a) (hab : a < b) :
    ∀ k : Nat, 0 < k → intPow a k < intPow b k
  | 0, hk => by omega
  | 1, _ => by
      show intPow a 0 * a < intPow b 0 * b
      rw [intPow_zero, intPow_zero, Int.one_mul, Int.one_mul]
      exact hab
  | k + 2, _ => by
      have ih : intPow a (k + 1) < intPow b (k + 1) :=
        intPow_lt_of_lt_pos ha hab (k + 1) (by omega)
      have hb : 0 < b := by omega
      have h1 : intPow a (k + 1) * a < intPow b (k + 1) * a :=
        mul_lt_mul_of_pos_right' ih ha
      have h2 : intPow b (k + 1) * a < intPow b (k + 1) * b :=
        mul_lt_mul_of_pos_left' hab (intPow_pos hb (k + 1))
      show intPow a (k + 1) * a < intPow b (k + 1) * b
      omega

/-- Exact rational with strictly positive denominator. -/
structure QRat where
  num : Int
  den : Int
  den_pos : 0 < den

/-- Strictly positive rational (`num > 0`, `den > 0`), supporting total `inv`, `div`, `zpow`. -/
structure PQ where
  num : Int
  den : Int
  num_pos : 0 < num
  den_pos : 0 < den

def PQ.toQ (x : PQ) : QRat := ⟨x.num, x.den, x.den_pos⟩
def PQ.one : PQ := ⟨1, 1, by omega, by omega⟩
def PQ.ofPosInt (n : Int) (hn : 0 < n) : PQ := ⟨n, 1, hn, by omega⟩
def PQ.mul (a b : PQ) : PQ :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.num_pos b.num_pos, Int.mul_pos a.den_pos b.den_pos⟩
def PQ.sq (a : PQ) : PQ := PQ.mul a a
def PQ.inv (a : PQ) : PQ := ⟨a.den, a.num, a.den_pos, a.num_pos⟩
def PQ.div (a b : PQ) : PQ := PQ.mul a (PQ.inv b)
def PQ.npow (a : PQ) (k : Nat) : PQ :=
  ⟨intPow a.num k, intPow a.den k, intPow_pos a.num_pos k, intPow_pos a.den_pos k⟩

def PQ.zpow (a : PQ) (k : Int) : PQ :=
  if 0 ≤ k then PQ.npow a k.toNat else PQ.inv (PQ.npow a (-k).toNat)

def qOfInt (z : Int) : QRat := ⟨z, 1, by omega⟩
def qZero : QRat := qOfInt 0
def qOne : QRat := qOfInt 1

def qAdd (a b : QRat) : QRat :=
  ⟨a.num * b.den + b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def qSub (a b : QRat) : QRat :=
  ⟨a.num * b.den - b.num * a.den, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def qMul (a b : QRat) : QRat :=
  ⟨a.num * b.num, a.den * b.den, Int.mul_pos a.den_pos b.den_pos⟩

def qSq (a : QRat) : QRat := qMul a a

private theorem qAdd_num (a b : QRat) : (qAdd a b).num = a.num * b.den + b.num * a.den := rfl
private theorem qAdd_den (a b : QRat) : (qAdd a b).den = a.den * b.den := rfl
private theorem qSub_num (a b : QRat) : (qSub a b).num = a.num * b.den - b.num * a.den := rfl
private theorem qSub_den (a b : QRat) : (qSub a b).den = a.den * b.den := rfl
private theorem qMul_num (a b : QRat) : (qMul a b).num = a.num * b.num := rfl
private theorem qMul_den (a b : QRat) : (qMul a b).den = a.den * b.den := rfl
private theorem qSq_num (a : QRat) : (qSq a).num = a.num * a.num := rfl
private theorem qSq_den (a : QRat) : (qSq a).den = a.den * a.den := rfl
private theorem qOfInt_num (z : Int) : (qOfInt z).num = z := rfl
private theorem qOfInt_den (z : Int) : (qOfInt z).den = 1 := rfl
private theorem qZero_num : qZero.num = 0 := rfl
private theorem qZero_den : qZero.den = 1 := rfl
private theorem qOne_num : qOne.num = 1 := rfl
private theorem qOne_den : qOne.den = 1 := rfl
private theorem pq_toQ_num (x : PQ) : x.toQ.num = x.num := rfl
private theorem pq_toQ_den (x : PQ) : x.toQ.den = x.den := rfl
private theorem pq_one_num : PQ.one.num = 1 := rfl
private theorem pq_one_den : PQ.one.den = 1 := rfl
private theorem pq_mul_num (a b : PQ) : (PQ.mul a b).num = a.num * b.num := rfl
private theorem pq_mul_den (a b : PQ) : (PQ.mul a b).den = a.den * b.den := rfl
private theorem pq_sq_num (a : PQ) : (PQ.sq a).num = a.num * a.num := rfl
private theorem pq_sq_den (a : PQ) : (PQ.sq a).den = a.den * a.den := rfl
private theorem pq_inv_num (a : PQ) : (PQ.inv a).num = a.den := rfl
private theorem pq_inv_den (a : PQ) : (PQ.inv a).den = a.num := rfl
private theorem pq_div_num (a b : PQ) : (PQ.div a b).num = a.num * b.den := rfl
private theorem pq_div_den (a b : PQ) : (PQ.div a b).den = a.den * b.num := rfl
private theorem pq_npow_num (a : PQ) (k : Nat) : (PQ.npow a k).num = intPow a.num k := rfl
private theorem pq_npow_den (a : PQ) (k : Nat) : (PQ.npow a k).den = intPow a.den k := rfl
private theorem pq_mul_toQ_eq (a b : PQ) : (PQ.mul a b).toQ = qMul a.toQ b.toQ := rfl
private theorem pq_div_toQ_eq (a b : PQ) : (PQ.div a b).toQ = qMul a.toQ (PQ.inv b).toQ := rfl

def qEq (a b : QRat) : Prop := a.num * b.den = b.num * a.den
def qLe (a b : QRat) : Prop := a.num * b.den ≤ b.num * a.den
def qLt (a b : QRat) : Prop := a.num * b.den < b.num * a.den
def qNonneg (a : QRat) : Prop := 0 ≤ a.num
def qPos (a : QRat) : Prop := 0 < a.num

theorem qEq_refl (a : QRat) : qEq a a := rfl
theorem qEq_symm {a b : QRat} (h : qEq a b) : qEq b a := h.symm

theorem qEq_trans {a b c : QRat} (hab : qEq a b) (hbc : qEq b c) : qEq a c := by
  unfold qEq at hab hbc ⊢
  have h1 : a.num * c.den * b.den = c.num * a.den * b.den := by
    calc a.num * c.den * b.den
        = (a.num * b.den) * c.den := by rw [Int.mul_right_comm]
      _ = (b.num * a.den) * c.den := by rw [hab]
      _ = (b.num * c.den) * a.den := by rw [Int.mul_right_comm]
      _ = (c.num * b.den) * a.den := by rw [hbc]
      _ = c.num * a.den * b.den := by rw [Int.mul_right_comm]
  exact mul_cancel_right_pos b.den_pos h1

theorem qLe_of_qEq {a b : QRat} (h : qEq a b) : qLe a b := by
  unfold qEq at h
  unfold qLe
  omega

theorem qLe_trans {a b c : QRat} (hab : qLe a b) (hbc : qLe b c) : qLe a c := by
  unfold qLe at hab hbc ⊢
  have hcd : 0 ≤ c.den := by have := c.den_pos; omega
  have had : 0 ≤ a.den := by have := a.den_pos; omega
  have h1 : a.num * c.den * b.den ≤ c.num * a.den * b.den := by
    have p1 : (a.num * b.den) * c.den ≤ (b.num * a.den) * c.den :=
      mul_le_mul_of_nonneg_right' hab hcd
    have p2 : (b.num * c.den) * a.den ≤ (c.num * b.den) * a.den :=
      mul_le_mul_of_nonneg_right' hbc had
    have e1 : a.num * c.den * b.den = (a.num * b.den) * c.den := Int.mul_right_comm a.num c.den b.den
    have e2 : (b.num * a.den) * c.den = (b.num * c.den) * a.den := Int.mul_right_comm b.num a.den c.den
    have e3 : (c.num * b.den) * a.den = c.num * a.den * b.den := Int.mul_right_comm c.num b.den a.den
    rw [e1, ← e3]
    rw [e2] at p1
    omega
  exact le_of_mul_le_mul_right_pos b.den_pos h1

theorem qLe_congr {a a' b b' : QRat} (ha : qEq a a') (hb : qEq b b') (h : qLe a b) :
    qLe a' b' :=
  qLe_trans (qLe_of_qEq (qEq_symm ha)) (qLe_trans h (qLe_of_qEq hb))

theorem qLt_congr {a a' b b' : QRat} (ha : qEq a a') (hb : qEq b b') (h : qLt a b) :
    qLt a' b' := by
  unfold qEq at ha hb
  unfold qLt at h ⊢
  have h1 : a'.num * b'.den * (a.den * b.den) < b'.num * a'.den * (a.den * b.den) := by
    have lhs_eq : a'.num * b'.den * (a.den * b.den) = (a.num * b.den) * (a'.den * b'.den) := by
      calc a'.num * b'.den * (a.den * b.den)
          = (a'.num * a.den) * (b'.den * b.den) := by
              rw [Int.mul_assoc, Int.mul_left_comm b'.den a.den b.den, ← Int.mul_assoc]
        _ = (a.num * a'.den) * (b'.den * b.den) := by rw [← ha]
        _ = (a.num * b.den) * (a'.den * b'.den) := by
              rw [Int.mul_assoc, Int.mul_comm b'.den b.den, Int.mul_left_comm a'.den b.den b'.den, ← Int.mul_assoc]
    have rhs_eq : b'.num * a'.den * (a.den * b.den) = (b.num * a.den) * (a'.den * b'.den) := by
      calc b'.num * a'.den * (a.den * b.den)
          = (b'.num * b.den) * (a'.den * a.den) := by
              rw [Int.mul_assoc, Int.mul_comm a.den b.den, Int.mul_left_comm a'.den b.den a.den, ← Int.mul_assoc]
        _ = (b.num * b'.den) * (a'.den * a.den) := by rw [← hb]
        _ = (b.num * a.den) * (a'.den * b'.den) := by
              rw [Int.mul_assoc, Int.mul_comm a'.den a.den, Int.mul_left_comm b'.den a.den a'.den,
                  ← Int.mul_assoc, Int.mul_comm b'.den a'.den]
    rw [lhs_eq, rhs_eq]
    exact mul_lt_mul_of_pos_right' h (Int.mul_pos a'.den_pos b'.den_pos)
  exact lt_of_mul_lt_mul_right_pos (Int.mul_pos a.den_pos b.den_pos) h1

theorem qEq_add_congr {a a' b b' : QRat} (ha : qEq a a') (hb : qEq b b') :
    qEq (qAdd a b) (qAdd a' b') := by
  unfold qEq at ha hb ⊢
  rw [qAdd_num, qAdd_den, qAdd_num, qAdd_den, Int.add_mul, Int.add_mul]
  have t1 : a.num * b.den * (a'.den * b'.den) = a'.num * b'.den * (a.den * b.den) := by
    calc a.num * b.den * (a'.den * b'.den)
        = (a.num * a'.den) * (b.den * b'.den) := by
            rw [Int.mul_assoc, Int.mul_left_comm b.den a'.den b'.den, ← Int.mul_assoc]
      _ = (a'.num * a.den) * (b.den * b'.den) := by rw [ha]
      _ = a'.num * b'.den * (a.den * b.den) := by
            rw [Int.mul_assoc, Int.mul_comm b.den b'.den, Int.mul_left_comm a.den b'.den b.den, ← Int.mul_assoc]
  have t2 : b.num * a.den * (a'.den * b'.den) = b'.num * a'.den * (a.den * b.den) := by
    calc b.num * a.den * (a'.den * b'.den)
        = (b.num * b'.den) * (a.den * a'.den) := by
            rw [Int.mul_assoc, Int.mul_comm a'.den b'.den, Int.mul_left_comm a.den b'.den a'.den, ← Int.mul_assoc]
      _ = (b'.num * b.den) * (a.den * a'.den) := by rw [hb]
      _ = b'.num * a'.den * (a.den * b.den) := by
            rw [Int.mul_assoc, Int.mul_comm a.den a'.den, Int.mul_left_comm b.den a'.den a.den,
                ← Int.mul_assoc, Int.mul_comm b.den a.den]
  omega

theorem qEq_sub_congr {a a' b b' : QRat} (ha : qEq a a') (hb : qEq b b') :
    qEq (qSub a b) (qSub a' b') := by
  unfold qEq at ha hb ⊢
  rw [qSub_num, qSub_den, qSub_num, qSub_den, Int.sub_mul, Int.sub_mul]
  have t1 : a.num * b.den * (a'.den * b'.den) = a'.num * b'.den * (a.den * b.den) := by
    calc a.num * b.den * (a'.den * b'.den)
        = (a.num * a'.den) * (b.den * b'.den) := by
            rw [Int.mul_assoc, Int.mul_left_comm b.den a'.den b'.den, ← Int.mul_assoc]
      _ = (a'.num * a.den) * (b.den * b'.den) := by rw [ha]
      _ = a'.num * b'.den * (a.den * b.den) := by
            rw [Int.mul_assoc, Int.mul_comm b.den b'.den, Int.mul_left_comm a.den b'.den b.den, ← Int.mul_assoc]
  have t2 : b.num * a.den * (a'.den * b'.den) = b'.num * a'.den * (a.den * b.den) := by
    calc b.num * a.den * (a'.den * b'.den)
        = (b.num * b'.den) * (a.den * a'.den) := by
            rw [Int.mul_assoc, Int.mul_comm a'.den b'.den, Int.mul_left_comm a.den b'.den a'.den, ← Int.mul_assoc]
      _ = (b'.num * b.den) * (a.den * a'.den) := by rw [hb]
      _ = b'.num * a'.den * (a.den * b.den) := by
            rw [Int.mul_assoc, Int.mul_comm a.den a'.den, Int.mul_left_comm b.den a'.den a.den,
                ← Int.mul_assoc, Int.mul_comm b.den a.den]
  omega

theorem qEq_mul_congr {a a' b b' : QRat} (ha : qEq a a') (hb : qEq b b') :
    qEq (qMul a b) (qMul a' b') := by
  unfold qEq at ha hb ⊢
  rw [qMul_num, qMul_den, qMul_num, qMul_den]
  calc a.num * b.num * (a'.den * b'.den)
      = (a.num * a'.den) * (b.num * b'.den) := by
          rw [Int.mul_assoc, Int.mul_left_comm b.num a'.den b'.den, ← Int.mul_assoc]
    _ = (a'.num * a.den) * (b'.num * b.den) := by rw [ha, hb]
    _ = a'.num * b'.num * (a.den * b.den) := by
          rw [Int.mul_assoc, Int.mul_left_comm a.den b'.num b.den, ← Int.mul_assoc]

theorem qEq_sq_congr {a a' : QRat} (ha : qEq a a') : qEq (qSq a) (qSq a') :=
  qEq_mul_congr ha ha

theorem qAdd_comm (a b : QRat) : qEq (qAdd a b) (qAdd b a) := by
  unfold qEq
  rw [qAdd_num, qAdd_den, qAdd_num, qAdd_den, Int.mul_comm b.den a.den, Int.add_comm]

theorem qAdd_assoc (a b c : QRat) : qEq (qAdd (qAdd a b) c) (qAdd a (qAdd b c)) := by
  unfold qEq
  rw [qAdd_num, qAdd_den, qAdd_num, qAdd_den, qAdd_num, qAdd_den, qAdd_num, qAdd_den, qAdd_den]
  have hL : ((a.num * b.den + b.num * a.den) * c.den + c.num * (a.den * b.den)) * (a.den * (b.den * c.den)) =
            a.num * b.den * c.den * (a.den * (b.den * c.den)) +
            b.num * a.den * c.den * (a.den * (b.den * c.den)) +
            c.num * (a.den * b.den) * (a.den * (b.den * c.den)) := by
    rw [Int.add_mul, Int.add_mul, Int.add_mul]
  have hR : (a.num * (b.den * c.den) + (b.num * c.den + c.num * b.den) * a.den) * (a.den * b.den * c.den) =
            a.num * (b.den * c.den) * (a.den * b.den * c.den) +
            b.num * c.den * a.den * (a.den * b.den * c.den) +
            c.num * b.den * a.den * (a.den * b.den * c.den) := by
    rw [Int.add_mul, Int.add_mul, Int.add_mul, ← Int.add_assoc]
  rw [hL, hR]
  have e1 : a.num * b.den * c.den * (a.den * (b.den * c.den)) =
            a.num * (b.den * c.den) * (a.den * b.den * c.den) := by
    rw [Int.mul_assoc a.num b.den c.den, Int.mul_assoc a.den b.den c.den]
  have e2 : b.num * a.den * c.den * (a.den * (b.den * c.den)) =
            b.num * c.den * a.den * (a.den * b.den * c.den) := by
    rw [Int.mul_right_comm b.num a.den c.den, Int.mul_assoc a.den b.den c.den]
  have e3 : c.num * (a.den * b.den) * (a.den * (b.den * c.den)) =
            c.num * b.den * a.den * (a.den * b.den * c.den) := by
    rw [Int.mul_comm a.den b.den, Int.mul_assoc c.num b.den a.den, Int.mul_comm b.den a.den,
        Int.mul_assoc a.den b.den c.den]
  omega

theorem qAdd_zero (a : QRat) : qEq (qAdd a qZero) a := by
  unfold qEq
  rw [qAdd_num, qAdd_den, qZero_num, qZero_den, Int.mul_one, Int.mul_one, Int.zero_mul, Int.add_zero]

theorem qZero_add (a : QRat) : qEq (qAdd qZero a) a :=
  qEq_trans (qAdd_comm qZero a) (qAdd_zero a)

theorem qMul_comm (a b : QRat) : qEq (qMul a b) (qMul b a) := by
  unfold qEq
  rw [qMul_num, qMul_den, qMul_num, qMul_den, Int.mul_comm a.num b.num, Int.mul_comm b.den a.den]

theorem qMul_assoc (a b c : QRat) : qEq (qMul (qMul a b) c) (qMul a (qMul b c)) := by
  unfold qEq
  rw [qMul_num, qMul_den, qMul_num, qMul_den, qMul_num, qMul_den, qMul_num, qMul_den,
      Int.mul_assoc a.num b.num c.num, Int.mul_assoc a.den b.den c.den]

theorem qMul_one (a : QRat) : qEq (qMul a qOne) a := by
  unfold qEq
  rw [qMul_num, qMul_den, qOne_num, qOne_den, Int.mul_one, Int.mul_one]

theorem qOne_mul (a : QRat) : qEq (qMul qOne a) a :=
  qEq_trans (qMul_comm qOne a) (qMul_one a)

theorem qMul_zero (a : QRat) : qEq (qMul a qZero) qZero := by
  unfold qEq
  rw [qMul_num, qMul_den, qZero_num, qZero_den, Int.mul_zero, Int.zero_mul, Int.zero_mul]

theorem qMul_add (a b c : QRat) : qEq (qMul a (qAdd b c)) (qAdd (qMul a b) (qMul a c)) := by
  unfold qEq
  rw [qMul_num, qMul_den, qAdd_num, qAdd_den, qAdd_num, qAdd_den, qMul_num, qMul_den, qMul_num, qMul_den]
  rw [Int.mul_add, Int.add_mul, Int.add_mul]
  have e1 : a.num * (b.num * c.den) * (a.den * b.den * (a.den * c.den)) =
            a.num * b.num * (a.den * c.den) * (a.den * (b.den * c.den)) := by
    calc a.num * (b.num * c.den) * (a.den * b.den * (a.den * c.den))
        = (a.num * b.num) * (c.den * (a.den * b.den * (a.den * c.den))) := by
            rw [← Int.mul_assoc a.num b.num c.den, Int.mul_assoc]
      _ = (a.num * b.num) * ((a.den * c.den) * (a.den * (b.den * c.den))) := by
            congr 1
            calc c.den * (a.den * b.den * (a.den * c.den))
                = (a.den * c.den) * (c.den * (a.den * b.den)) := by
                    rw [Int.mul_comm c.den, Int.mul_comm (a.den * b.den) (a.den * c.den),
                        Int.mul_assoc, Int.mul_comm (a.den * b.den) c.den]
              _ = (a.den * c.den) * (a.den * (b.den * c.den)) := by
                    congr 1
                    rw [Int.mul_comm c.den, Int.mul_assoc]
      _ = a.num * b.num * (a.den * c.den) * (a.den * (b.den * c.den)) := by
            rw [← Int.mul_assoc]
  have e2 : a.num * (c.num * b.den) * (a.den * b.den * (a.den * c.den)) =
            a.num * c.num * (a.den * b.den) * (a.den * (b.den * c.den)) := by
    calc a.num * (c.num * b.den) * (a.den * b.den * (a.den * c.den))
        = (a.num * c.num) * (b.den * (a.den * b.den * (a.den * c.den))) := by
            rw [← Int.mul_assoc a.num c.num b.den, Int.mul_assoc]
      _ = (a.num * c.num) * ((a.den * b.den) * (a.den * (b.den * c.den))) := by
            congr 1
            calc b.den * (a.den * b.den * (a.den * c.den))
                = (a.den * b.den) * (b.den * (a.den * c.den)) := by
                    rw [Int.mul_left_comm]
              _ = (a.den * b.den) * (a.den * (b.den * c.den)) := by
                    congr 1
                    rw [Int.mul_left_comm]
      _ = a.num * c.num * (a.den * b.den) * (a.den * (b.den * c.den)) := by
            rw [← Int.mul_assoc]
  omega

theorem qAdd_mul (a b c : QRat) : qEq (qMul (qAdd a b) c) (qAdd (qMul a c) (qMul b c)) := by
  exact qEq_trans (qMul_comm (qAdd a b) c)
    (qEq_trans (qMul_add c a b) (qEq_add_congr (qMul_comm c a) (qMul_comm c b)))

theorem qNonneg_congr {a b : QRat} (hab : qEq a b) (ha : qNonneg a) : qNonneg b := by
  unfold qEq at hab
  unfold qNonneg at ha ⊢
  have hbd : 0 ≤ b.den := by have := b.den_pos; omega
  have h1 : 0 ≤ b.num * a.den := by
    rw [← hab]
    exact Int.mul_nonneg ha hbd
  have h2 : 0 * a.den ≤ b.num * a.den := by
    rw [Int.zero_mul]
    exact h1
  exact le_of_mul_le_mul_right_pos a.den_pos h2

theorem qPos_congr {a b : QRat} (hab : qEq a b) (ha : qPos a) : qPos b := by
  unfold qEq at hab
  unfold qPos at ha ⊢
  have h1 : 0 < b.num * a.den := by
    rw [← hab]
    exact Int.mul_pos ha b.den_pos
  have h2 : 0 * a.den < b.num * a.den := by
    rw [Int.zero_mul]
    exact h1
  exact lt_of_mul_lt_mul_right_pos a.den_pos h2

theorem qEq_zero_iff (a : QRat) : qEq a qZero ↔ a.num = 0 := by
  unfold qEq
  rw [qZero_num, qZero_den, Int.mul_one, Int.zero_mul]

theorem qLe_iff_sub_nonneg (a b : QRat) : qLe a b ↔ qNonneg (qSub b a) := by
  unfold qLe qNonneg
  rw [qSub_num]
  constructor
  · intro h; omega
  · intro h; omega

theorem qLt_iff_sub_pos (a b : QRat) : qLt a b ↔ qPos (qSub b a) := by
  unfold qLt qPos
  rw [qSub_num]
  constructor
  · intro h; omega
  · intro h; omega

theorem qEq_iff_sub_zero (a b : QRat) : qEq a b ↔ qEq (qSub a b) qZero := by
  rw [qEq_zero_iff, qSub_num]
  unfold qEq
  constructor
  · intro h; omega
  · intro h; omega

theorem qNonneg_add {a b : QRat} (ha : qNonneg a) (hb : qNonneg b) : qNonneg (qAdd a b) := by
  unfold qNonneg at ha hb ⊢
  rw [qAdd_num]
  have hbd : 0 ≤ b.den := by have := b.den_pos; omega
  have had : 0 ≤ a.den := by have := a.den_pos; omega
  have h1 : 0 ≤ a.num * b.den := Int.mul_nonneg ha hbd
  have h2 : 0 ≤ b.num * a.den := Int.mul_nonneg hb had
  omega

theorem qPos_add_of_nonneg_pos {a b : QRat} (ha : qNonneg a) (hb : qPos b) : qPos (qAdd a b) := by
  unfold qNonneg at ha
  unfold qPos at hb ⊢
  rw [qAdd_num]
  have hbd : 0 ≤ b.den := by have := b.den_pos; omega
  have h1 : 0 ≤ a.num * b.den := Int.mul_nonneg ha hbd
  have h2 : 0 < b.num * a.den := Int.mul_pos hb a.den_pos
  omega

theorem qPos_add_of_pos_nonneg {a b : QRat} (ha : qPos a) (hb : qNonneg b) : qPos (qAdd a b) := by
  unfold qPos at ha ⊢
  unfold qNonneg at hb
  rw [qAdd_num]
  have had : 0 ≤ a.den := by have := a.den_pos; omega
  have h1 : 0 < a.num * b.den := Int.mul_pos ha b.den_pos
  have h2 : 0 ≤ b.num * a.den := Int.mul_nonneg hb had
  omega

theorem qAdd_eq_zero_iff_of_nonneg {a b : QRat} (ha : qNonneg a) (hb : qNonneg b) :
    qEq (qAdd a b) qZero ↔ qEq a qZero ∧ qEq b qZero := by
  rw [qEq_zero_iff, qEq_zero_iff, qEq_zero_iff, qAdd_num]
  unfold qNonneg at ha hb
  have hbd : 0 ≤ b.den := by have := b.den_pos; omega
  have had : 0 ≤ a.den := by have := a.den_pos; omega
  have h1 : 0 ≤ a.num * b.den := Int.mul_nonneg ha hbd
  have h2 : 0 ≤ b.num * a.den := Int.mul_nonneg hb had
  constructor
  · intro hsum
    have hz1 : a.num * b.den = 0 := by omega
    have hz2 : b.num * a.den = 0 := by omega
    have ha0 : a.num = 0 := by
      have hm := (mul_eq_zero_iff a.num b.den).mp hz1
      cases hm with
      | inl h => exact h
      | inr h => have := b.den_pos; omega
    have hb0 : b.num = 0 := by
      have hm := (mul_eq_zero_iff b.num a.den).mp hz2
      cases hm with
      | inl h => exact h
      | inr h => have := a.den_pos; omega
    exact ⟨ha0, hb0⟩
  · intro ⟨ha0, hb0⟩
    rw [ha0, hb0, Int.zero_mul, Int.zero_mul]
    rfl

theorem qSq_nonneg (a : QRat) : qNonneg (qSq a) := sq_nonneg a.num

theorem qMul_nonneg {a b : QRat} (ha : qNonneg a) (hb : qNonneg b) : qNonneg (qMul a b) :=
  Int.mul_nonneg ha hb

theorem qMul_pos {a b : QRat} (ha : qPos a) (hb : qPos b) : qPos (qMul a b) :=
  Int.mul_pos ha hb

theorem qPos_of_pq (x : PQ) : qPos x.toQ := x.num_pos
theorem qNonneg_of_pq (x : PQ) : qNonneg x.toQ := by
  unfold qNonneg
  rw [pq_toQ_num]
  have := x.num_pos
  omega

/-- Finite sum of `QRat` elements. -/
def sumQ : List QRat → QRat
  | [] => qZero
  | x :: xs => qAdd x (sumQ xs)

theorem sumQ_nil : sumQ [] = qZero := rfl
theorem sumQ_cons (x : QRat) (xs : List QRat) : sumQ (x :: xs) = qAdd x (sumQ xs) := rfl

theorem sumQ_congr {α : Type} (l : List α) (f g : α → QRat)
    (h : ∀ x ∈ l, qEq (f x) (g x)) : qEq (sumQ (l.map f)) (sumQ (l.map g)) := by
  induction l with
  | nil => exact qEq_refl qZero
  | cons a rest ih =>
      have ha : qEq (f a) (g a) := h a List.mem_cons_self
      have hr : ∀ x ∈ rest, qEq (f x) (g x) := fun x hx => h x (List.mem_cons_of_mem a hx)
      exact qEq_add_congr ha (ih hr)

theorem sumQ_add {α : Type} (l : List α) (f g : α → QRat) :
    qEq (sumQ (l.map (fun x => qAdd (f x) (g x))))
        (qAdd (sumQ (l.map f)) (sumQ (l.map g))) := by
  induction l with
  | nil => exact qEq_symm (qAdd_zero qZero)
  | cons a rest ih =>
      have s1 : qEq (qAdd (qAdd (f a) (g a)) (sumQ (rest.map (fun x => qAdd (f x) (g x)))))
                    (qAdd (qAdd (f a) (g a)) (qAdd (sumQ (rest.map f)) (sumQ (rest.map g)))) :=
        qEq_add_congr (qEq_refl _) ih
      have s2 : qEq (qAdd (qAdd (f a) (g a)) (qAdd (sumQ (rest.map f)) (sumQ (rest.map g))))
                    (qAdd (qAdd (f a) (sumQ (rest.map f))) (qAdd (g a) (sumQ (rest.map g)))) := by
        refine qEq_trans (qAdd_assoc (f a) (g a) _) ?_
        refine qEq_trans (qEq_add_congr (qEq_refl (f a))
          (qEq_trans (qEq_symm (qAdd_assoc (g a) _ _))
            (qEq_trans (qEq_add_congr (qAdd_comm (g a) _) (qEq_refl _))
              (qAdd_assoc _ (g a) _)))) ?_
        exact qEq_symm (qAdd_assoc (f a) _ _)
      exact qEq_trans s1 s2

theorem sumQ_sub {α : Type} (l : List α) (f g : α → QRat) :
    qEq (sumQ (l.map (fun x => qSub (f x) (g x))))
        (qSub (sumQ (l.map f)) (sumQ (l.map g))) := by
  induction l with
  | nil =>
      unfold qEq
      rw [List.map_nil, sumQ_nil, qSub_num, qSub_den, qZero_num, qZero_den]
      rfl
  | cons a rest ih =>
      have s1 : qEq (qAdd (qSub (f a) (g a)) (sumQ (rest.map (fun x => qSub (f x) (g x)))))
                    (qAdd (qSub (f a) (g a)) (qSub (sumQ (rest.map f)) (sumQ (rest.map g)))) :=
        qEq_add_congr (qEq_refl _) ih
      have s2 : ∀ p q r s : QRat,
          qEq (qAdd (qSub p q) (qSub r s)) (qSub (qAdd p r) (qAdd q s)) := by
        intro p q r s
        unfold qEq
        rw [qAdd_num, qAdd_den, qSub_num, qSub_den, qSub_num, qSub_den,
            qSub_num, qSub_den, qAdd_num, qAdd_den, qAdd_num, qAdd_den]
        rw [Int.add_mul, Int.sub_mul, Int.sub_mul, Int.sub_mul, Int.add_mul, Int.add_mul,
            Int.sub_mul, Int.sub_mul, Int.add_mul, Int.add_mul]
        have h1 : p.num * q.den * (r.den * s.den) * (p.den * r.den * (q.den * s.den)) =
                  p.num * r.den * (q.den * s.den) * (p.den * q.den * (r.den * s.den)) := by
          calc p.num * q.den * (r.den * s.den) * (p.den * r.den * (q.den * s.den))
              = p.num * ((q.den * (r.den * s.den)) * (p.den * r.den * (q.den * s.den))) := by
                  rw [Int.mul_assoc p.num, Int.mul_assoc p.num]
            _ = p.num * ((r.den * (q.den * s.den)) * (p.den * q.den * (r.den * s.den))) := by
                  congr 1
                  calc (q.den * (r.den * s.den)) * (p.den * r.den * (q.den * s.den))
                      = (q.den * (p.den * r.den)) * ((r.den * s.den) * (q.den * s.den)) := by
                          rw [Int.mul_assoc, Int.mul_left_comm (r.den * s.den), ← Int.mul_assoc]
                    _ = (r.den * (p.den * q.den)) * ((q.den * s.den) * (r.den * s.den)) := by
                          rw [Int.mul_comm (r.den * s.den) (q.den * s.den)]
                          congr 1
                          rw [Int.mul_left_comm q.den p.den r.den, Int.mul_left_comm r.den p.den q.den,
                              Int.mul_comm q.den r.den]
                    _ = (r.den * (q.den * s.den)) * (p.den * q.den * (r.den * s.den)) := by
                          rw [Int.mul_assoc, Int.mul_left_comm (p.den * q.den), ← Int.mul_assoc]
            _ = p.num * r.den * (q.den * s.den) * (p.den * q.den * (r.den * s.den)) := by
                  rw [← Int.mul_assoc p.num, ← Int.mul_assoc p.num]
        have h2 : q.num * p.den * (r.den * s.den) * (p.den * r.den * (q.den * s.den)) =
                  q.num * s.den * (p.den * r.den) * (p.den * q.den * (r.den * s.den)) := by
          calc q.num * p.den * (r.den * s.den) * (p.den * r.den * (q.den * s.den))
              = q.num * ((p.den * (r.den * s.den)) * (p.den * r.den * (q.den * s.den))) := by
                  rw [Int.mul_assoc q.num, Int.mul_assoc q.num]
            _ = q.num * ((s.den * (p.den * r.den)) * (p.den * q.den * (r.den * s.den))) := by
                  congr 1
                  calc (p.den * (r.den * s.den)) * (p.den * r.den * (q.den * s.den))
                      = (p.den * (q.den * s.den)) * ((r.den * s.den) * (p.den * r.den)) := by
                          rw [Int.mul_comm (p.den * r.den) (q.den * s.den), Int.mul_assoc,
                              Int.mul_left_comm (r.den * s.den), ← Int.mul_assoc]
                    _ = (s.den * (p.den * q.den)) * ((p.den * r.den) * (r.den * s.den)) := by
                          rw [Int.mul_comm (r.den * s.den) (p.den * r.den)]
                          congr 1
                          rw [← Int.mul_assoc, Int.mul_comm (p.den * q.den) s.den]
                    _ = (s.den * (p.den * r.den)) * (p.den * q.den * (r.den * s.den)) := by
                          rw [Int.mul_assoc, Int.mul_left_comm (p.den * q.den), ← Int.mul_assoc]
            _ = q.num * s.den * (p.den * r.den) * (p.den * q.den * (r.den * s.den)) := by
                  rw [← Int.mul_assoc q.num, ← Int.mul_assoc q.num]
        have h3 : r.num * s.den * (p.den * q.den) * (p.den * r.den * (q.den * s.den)) =
                  r.num * p.den * (q.den * s.den) * (p.den * q.den * (r.den * s.den)) := by
          calc r.num * s.den * (p.den * q.den) * (p.den * r.den * (q.den * s.den))
              = r.num * ((s.den * (p.den * q.den)) * (p.den * r.den * (q.den * s.den))) := by
                  rw [Int.mul_assoc r.num, Int.mul_assoc r.num]
            _ = r.num * ((p.den * (q.den * s.den)) * (p.den * q.den * (r.den * s.den))) := by
                  congr 1
                  calc (s.den * (p.den * q.den)) * (p.den * r.den * (q.den * s.den))
                      = (s.den * (p.den * r.den)) * ((p.den * q.den) * (q.den * s.den)) := by
                          rw [Int.mul_assoc, Int.mul_left_comm (p.den * q.den), ← Int.mul_assoc]
                    _ = (p.den * (r.den * s.den)) * ((q.den * s.den) * (p.den * q.den)) := by
                          rw [Int.mul_comm (p.den * q.den) (q.den * s.den)]
                          congr 1
                          rw [Int.mul_left_comm s.den p.den r.den, Int.mul_comm s.den r.den]
                    _ = (p.den * (q.den * s.den)) * (p.den * q.den * (r.den * s.den)) := by
                          rw [Int.mul_assoc, Int.mul_left_comm (r.den * s.den), ← Int.mul_assoc,
                              Int.mul_comm (r.den * s.den) (p.den * q.den)]
            _ = r.num * p.den * (q.den * s.den) * (p.den * q.den * (r.den * s.den)) := by
                  rw [← Int.mul_assoc r.num, ← Int.mul_assoc r.num]
        have h4 : s.num * r.den * (p.den * q.den) * (p.den * r.den * (q.den * s.den)) =
                  s.num * q.den * (p.den * r.den) * (p.den * q.den * (r.den * s.den)) := by
          calc s.num * r.den * (p.den * q.den) * (p.den * r.den * (q.den * s.den))
              = s.num * ((r.den * (p.den * q.den)) * (p.den * r.den * (q.den * s.den))) := by
                  rw [Int.mul_assoc s.num, Int.mul_assoc s.num]
            _ = s.num * ((q.den * (p.den * r.den)) * (p.den * q.den * (r.den * s.den))) := by
                  congr 1
                  calc (r.den * (p.den * q.den)) * (p.den * r.den * (q.den * s.den))
                      = (r.den * (q.den * s.den)) * ((p.den * q.den) * (p.den * r.den)) := by
                          rw [Int.mul_comm (p.den * r.den) (q.den * s.den), Int.mul_assoc,
                              Int.mul_left_comm (p.den * q.den), ← Int.mul_assoc]
                    _ = (q.den * (r.den * s.den)) * ((p.den * r.den) * (p.den * q.den)) := by
                          rw [Int.mul_comm (p.den * q.den) (p.den * r.den)]
                          congr 1
                          rw [Int.mul_left_comm r.den q.den s.den]
                    _ = (q.den * (p.den * r.den)) * (p.den * q.den * (r.den * s.den)) := by
                          rw [Int.mul_assoc, Int.mul_left_comm (r.den * s.den), ← Int.mul_assoc,
                              Int.mul_comm (r.den * s.den) (p.den * q.den)]
            _ = s.num * q.den * (p.den * r.den) * (p.den * q.den * (r.den * s.den)) := by
                  rw [← Int.mul_assoc s.num, ← Int.mul_assoc s.num]
        omega
      exact qEq_trans s1 (s2 _ _ _ _)

theorem sumQ_mul_left {α : Type} (c : QRat) (l : List α) (f : α → QRat) :
    qEq (qMul c (sumQ (l.map f))) (sumQ (l.map (fun x => qMul c (f x)))) := by
  induction l with
  | nil => exact qMul_zero c
  | cons a rest ih =>
      exact qEq_trans (qMul_add c (f a) (sumQ (rest.map f)))
        (qEq_add_congr (qEq_refl _) ih)

theorem sumQ_nonneg (l : List QRat) (h : ∀ x ∈ l, qNonneg x) : qNonneg (sumQ l) := by
  induction l with
  | nil => exact Int.le_refl 0
  | cons a rest ih =>
      exact qNonneg_add (h a List.mem_cons_self)
        (ih (fun x hx => h x (List.mem_cons_of_mem a hx)))

theorem sumQ_eq_zero_iff_of_nonneg (l : List QRat) (h : ∀ x ∈ l, qNonneg x) :
    qEq (sumQ l) qZero ↔ ∀ x ∈ l, qEq x qZero := by
  induction l with
  | nil =>
      constructor
      · intro _ x hx; cases hx
      · intro _; exact qEq_refl qZero
  | cons a rest ih =>
      have ha : qNonneg a := h a List.mem_cons_self
      have hr : ∀ x ∈ rest, qNonneg x := fun x hx => h x (List.mem_cons_of_mem a hx)
      have hsr : qNonneg (sumQ rest) := sumQ_nonneg rest hr
      constructor
      · intro hsum x hx
        have hboth := (qAdd_eq_zero_iff_of_nonneg ha hsr).mp hsum
        cases hx with
        | head => exact hboth.1
        | tail _ hmem => exact (ih hr).mp hboth.2 x hmem
      · intro hall
        have ha0 : qEq a qZero := hall a List.mem_cons_self
        have hr0 : qEq (sumQ rest) qZero :=
          (ih hr).mpr (fun x hx => hall x (List.mem_cons_of_mem a hx))
        exact (qAdd_eq_zero_iff_of_nonneg ha hsr).mpr ⟨ha0, hr0⟩

theorem sumQ_pos_of_nonneg_exists_pos (l : List QRat) (h : ∀ x ∈ l, qNonneg x)
    (hex : ∃ x ∈ l, qPos x) : qPos (sumQ l) := by
  induction l with
  | nil =>
      rcases hex with ⟨_, hx, _⟩
      cases hx
  | cons a rest ih =>
      have ha : qNonneg a := h a List.mem_cons_self
      have hr : ∀ x ∈ rest, qNonneg x := fun x hx => h x (List.mem_cons_of_mem a hx)
      rcases hex with ⟨x, hx, hxpos⟩
      cases hx with
      | head => exact qPos_add_of_pos_nonneg hxpos (sumQ_nonneg rest hr)
      | tail _ hmem => exact qPos_add_of_nonneg_pos ha (ih hr ⟨x, hmem, hxpos⟩)

theorem sumQ_const {α : Type} (l : List α) (c : QRat) :
    qEq (sumQ (l.map (fun _ => c))) (qMul (qOfInt l.length) c) := by
  induction l with
  | nil =>
      unfold qEq
      rw [List.map_nil, sumQ_nil, qMul_num, qMul_den, qZero_num, qZero_den, qOfInt_num, qOfInt_den]
      show 0 * (1 * c.den) = (0 : Int) * c.num * 1
      rw [Int.zero_mul, Int.zero_mul, Int.zero_mul]
  | cons _ rest ih =>
      have s1 : qEq (qAdd c (sumQ (rest.map (fun _ => c))))
                    (qAdd c (qMul (qOfInt rest.length) c)) :=
        qEq_add_congr (qEq_refl c) ih
      have s2 : qEq (qAdd c (qMul (qOfInt rest.length) c))
                    (qMul (qOfInt (rest.length + 1)) c) := by
        unfold qEq
        rw [qAdd_num, qAdd_den, qMul_num, qMul_den, qMul_num, qMul_den,
            qOfInt_num, qOfInt_den, qOfInt_num, qOfInt_den, Int.one_mul]
        have hL : (c.num * c.den + (rest.length : Int) * c.num * c.den) * c.den =
                  c.num * (c.den * c.den) + (rest.length : Int) * c.num * (c.den * c.den) := by
          rw [Int.add_mul, Int.mul_assoc c.num c.den c.den, Int.mul_assoc ((rest.length : Int) * c.num) c.den c.den]
        have hR : ((rest.length : Int) + 1) * c.num * (c.den * c.den) =
                  (rest.length : Int) * c.num * (c.den * c.den) + c.num * (c.den * c.den) := by
          rw [Int.add_mul, Int.one_mul, Int.add_mul]
        rw [hL, hR]
        omega
      exact qEq_trans s1 s2

/-! ## Section 2: Part A — Universal `Sigma^{1/4} |W|^{-1/2}` Minimax Quantization Law -/

/-- A quantization channel carrying positive weight RMS `w`, activation std `s = sqrt(sigma)`,
    and squared diagonal preconditioning `u = d^2`. -/
structure Channel where
  w : PQ
  s : PQ
  u : PQ

/-- Orthogonalized weight energy `E_W(D) = ∑_i w_i^2 d_i^2`. -/
def E_W (chs : List Channel) : QRat :=
  sumQ (chs.map (fun c => (PQ.mul (PQ.sq c.w) c.u).toQ))

/-- Inverse-scaled activation energy `E_X(D) = ∑_i sigma_i / d_i^2 = ∑_i s_i^2 / u_i`. -/
def E_X (chs : List Channel) : QRat :=
  sumQ (chs.map (fun c => (PQ.div (PQ.sq c.s) c.u).toQ))

/-- Minimax orthogonalized quantization MSE product objective `Phi(D) = E_W(D) * E_X(D)`. -/
def Phi (chs : List Channel) : QRat :=
  qMul (E_W chs) (E_X chs)

/-- Cauchy-Schwarz root `∑_i w_i s_i`. -/
def minRoot (chs : List Channel) : QRat :=
  sumQ (chs.map (fun c => (PQ.mul c.w c.s).toQ))

/-- Universal lower bound `(∑_i w_i s_i)^2`. -/
def minBound (chs : List Channel) : QRat :=
  qSq (minRoot chs)

/-- Exact nonnegative pairwise Lagrange residual `(w_i s_j u_i - w_j s_i u_j)^2 / (u_i u_j)`. -/
def lagrangePair (c1 c2 : Channel) : QRat :=
  let lhs := (PQ.mul (PQ.mul c1.w c2.s) c1.u).toQ
  let rhs := (PQ.mul (PQ.mul c2.w c1.s) c2.u).toQ
  qMul (qSq (qSub lhs rhs)) (PQ.inv (PQ.mul c1.u c2.u)).toQ

/-- Ordered-pair Lagrange sum-of-squares `∑_{i < j} lagrangePair c_i c_j`. -/
def lagrangeResid : List Channel → QRat
  | [] => qZero
  | c :: rest => qAdd (lagrangeResid rest) (sumQ (rest.map (lagrangePair c)))

/-- Proportionality condition `w_i u_i / s_i = w_j u_j / s_j` in cleared form. -/
def isProportional (c1 c2 : Channel) : Prop :=
  qEq (PQ.mul (PQ.mul c1.w c2.s) c1.u).toQ (PQ.mul (PQ.mul c2.w c1.s) c2.u).toQ

theorem isProportional_refl (c : Channel) : isProportional c c := qEq_refl _
theorem isProportional_symm {c1 c2 : Channel} (h : isProportional c1 c2) :
    isProportional c2 c1 := qEq_symm h

theorem lagrangePair_nonneg (c1 c2 : Channel) : qNonneg (lagrangePair c1 c2) := by
  unfold lagrangePair
  exact qMul_nonneg (qSq_nonneg _) (qNonneg_of_pq _)

theorem lagrangePair_eq_zero_iff (c1 c2 : Channel) :
    qEq (lagrangePair c1 c2) qZero ↔ isProportional c1 c2 := by
  unfold lagrangePair isProportional
  rw [qEq_zero_iff, qMul_num, qSq_num, qSub_num,
      pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_inv_num, pq_mul_den,
      pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den,
      pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den]
  have hden_pos : 0 < c1.u.den * c2.u.den := Int.mul_pos c1.u.den_pos c2.u.den_pos
  constructor
  · intro h0
    have hm := (mul_eq_zero_iff _ (c1.u.den * c2.u.den)).mp h0
    cases hm with
    | inl hsq =>
        have hd := (sq_eq_zero_iff _).mp hsq
        unfold qEq
        rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
            pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den,
            pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den]
        omega
    | inr hden0 => exact False.elim (by omega)
  · intro heq
    unfold qEq at heq
    rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
        pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den,
        pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den] at heq
    have hd : c1.w.num * c2.s.num * c1.u.num * (c2.w.den * c1.s.den * c2.u.den) -
              c2.w.num * c1.s.num * c2.u.num * (c1.w.den * c2.s.den * c1.u.den) = 0 := by omega
    rw [hd, Int.zero_mul, Int.zero_mul]

/-- Exact rational cross-term identity for one pair `(c, cj)`. -/
private theorem lagrange_pair_cross_eq (c cj : Channel) :
    qEq (qSub (qAdd (qMul (PQ.mul (PQ.sq c.w) c.u).toQ (PQ.div (PQ.sq cj.s) cj.u).toQ)
                    (qMul (PQ.div (PQ.sq c.s) c.u).toQ (PQ.mul (PQ.sq cj.w) cj.u).toQ))
              (qMul (qOfInt 2) (qMul (PQ.mul c.w c.s).toQ (PQ.mul cj.w cj.s).toQ)))
        (lagrangePair c cj) := by
  unfold lagrangePair qEq
  rw [qSub_num, qSub_den, qAdd_num, qAdd_den, qMul_num, qMul_den, qMul_num, qMul_den,
      qMul_num, qMul_den, qMul_num, qMul_den, qMul_num, qMul_den,
      qSq_num, qSq_den, qSub_num, qSub_den, qOfInt_num, qOfInt_den]
  rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
      pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
      pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den]
  rw [pq_mul_num, pq_mul_den, pq_sq_num, pq_sq_den, pq_div_num, pq_div_den, pq_sq_num, pq_sq_den,
      pq_div_num, pq_div_den, pq_sq_num, pq_sq_den, pq_mul_num, pq_mul_den, pq_sq_num, pq_sq_den,
      pq_mul_num, pq_mul_den, pq_mul_num, pq_mul_den,
      pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den,
      pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den,
      pq_inv_num, pq_inv_den, pq_mul_num, pq_mul_den]
  let wn1 := c.w.num
  let wd1 := c.w.den
  let sn1 := c.s.num
  let sd1 := c.s.den
  let un1 := c.u.num
  let ud1 := c.u.den
  let wn2 := cj.w.num
  let wd2 := cj.w.den
  let sn2 := cj.s.num
  let sd2 := cj.s.den
  let un2 := cj.u.num
  let ud2 := cj.u.den
  let P := wd2 * sd1 * ud2
  let Q := wd1 * sd2 * ud1
  let A := wn1 * sn2 * un1 * P
  let B := wn2 * sn1 * un2 * Q
  let Rden := (Q * P) * (Q * P) * (un1 * un2)
  let Lden1 := wd1 * wd1 * ud1 * (sd2 * sd2 * un2)
  let Lden2 := sd1 * sd1 * un1 * (wd2 * wd2 * ud2)
  let Lden3 := 1 * (wd1 * sd1 * (wd2 * sd2))
  change ((wn1 * wn1 * un1 * (sn2 * sn2 * ud2) * Lden2 +
           sn1 * sn1 * ud1 * (wn2 * wn2 * un2) * Lden1) * Lden3 -
          2 * (wn1 * sn1 * (wn2 * sn2)) * (Lden1 * Lden2)) * Rden =
         (A - B) * (A - B) * (ud1 * ud2) * (Lden1 * Lden2 * Lden3)
  have hsq : (A - B) * (A - B) = A * A + B * B - 2 * (A * B) := by
    rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm B A]
    omega
  rw [hsq]
  have hLexp :
      ((wn1 * wn1 * un1 * (sn2 * sn2 * ud2) * Lden2 +
        sn1 * sn1 * ud1 * (wn2 * wn2 * un2) * Lden1) * Lden3 -
       2 * (wn1 * sn1 * (wn2 * sn2)) * (Lden1 * Lden2)) * Rden =
      wn1 * wn1 * un1 * (sn2 * sn2 * ud2) * Lden2 * Lden3 * Rden +
      sn1 * sn1 * ud1 * (wn2 * wn2 * un2) * Lden1 * Lden3 * Rden -
      2 * (wn1 * sn1 * (wn2 * sn2)) * (Lden1 * Lden2) * Rden := by
    rw [Int.sub_mul, Int.add_mul, Int.add_mul]
  have hRexp :
      (A * A + B * B - 2 * (A * B)) * (ud1 * ud2) * (Lden1 * Lden2 * Lden3) =
      A * A * (ud1 * ud2) * (Lden1 * Lden2 * Lden3) +
      B * B * (ud1 * ud2) * (Lden1 * Lden2 * Lden3) -
      2 * (A * B) * (ud1 * ud2) * (Lden1 * Lden2 * Lden3) := by
    rw [Int.sub_mul, Int.add_mul, Int.sub_mul, Int.add_mul]
  rw [hLexp, hRexp]
  have hterm1 :
      wn1 * wn1 * un1 * (sn2 * sn2 * ud2) * Lden2 * Lden3 * Rden =
      A * A * (ud1 * ud2) * (Lden1 * Lden2 * Lden3) := by
    have hcore :
        wn1 * wn1 * un1 * (sn2 * sn2 * ud2) * Rden =
        A * A * (ud1 * ud2) * Lden1 := by
      have hR : Rden = (P * P) * ((Q * Q) * (un1 * un2)) := by
        calc (Q * P) * (Q * P) * (un1 * un2)
            = ((Q * Q) * (P * P)) * (un1 * un2) := by
                congr 1
                rw [Int.mul_assoc, Int.mul_left_comm P Q P, ← Int.mul_assoc]
          _ = (P * P) * ((Q * Q) * (un1 * un2)) := by
                rw [Int.mul_comm (Q * Q) (P * P), Int.mul_assoc]
      have hA : A * A = (P * P) * ((wn1 * sn2 * un1) * (wn1 * sn2 * un1)) := by
        calc (wn1 * sn2 * un1 * P) * (wn1 * sn2 * un1 * P)
            = ((wn1 * sn2 * un1) * (wn1 * sn2 * un1)) * (P * P) := by
                rw [Int.mul_assoc, Int.mul_left_comm P (wn1 * sn2 * un1) P, ← Int.mul_assoc]
          _ = (P * P) * ((wn1 * sn2 * un1) * (wn1 * sn2 * un1)) := Int.mul_comm _ _
      rw [hR, hA]
      rw [Int.mul_left_comm (wn1 * wn1 * un1 * (sn2 * sn2 * ud2)) (P * P),
          Int.mul_assoc (P * P), Int.mul_assoc (P * P)]
      congr 1
      have hQQ : Q * Q = (wd1 * wd1) * (sd2 * sd2) * (ud1 * ud1) := by
        calc (wd1 * sd2 * ud1) * (wd1 * sd2 * ud1)
            = ((wd1 * sd2) * (wd1 * sd2)) * (ud1 * ud1) := by
                rw [Int.mul_assoc, Int.mul_left_comm ud1 (wd1 * sd2) ud1, ← Int.mul_assoc]
          _ = (wd1 * wd1) * (sd2 * sd2) * (ud1 * ud1) := by
                congr 1
                rw [Int.mul_assoc, Int.mul_left_comm sd2 wd1 sd2, ← Int.mul_assoc]
      have hW : (wn1 * sn2 * un1) * (wn1 * sn2 * un1) = (wn1 * wn1) * (sn2 * sn2) * (un1 * un1) := by
        calc (wn1 * sn2 * un1) * (wn1 * sn2 * un1)
            = ((wn1 * sn2) * (wn1 * sn2)) * (un1 * un1) := by
                rw [Int.mul_assoc, Int.mul_left_comm un1 (wn1 * sn2) un1, ← Int.mul_assoc]
          _ = (wn1 * wn1) * (sn2 * sn2) * (un1 * un1) := by
                congr 1
                rw [Int.mul_assoc, Int.mul_left_comm sn2 wn1 sn2, ← Int.mul_assoc]
      rw [hQQ, hW]
      let x1 := wn1 * wn1
      let x2 := sn2 * sn2
      let x3 := wd1 * wd1
      let x4 := sd2 * sd2
      calc x1 * un1 * (x2 * ud2) * (x3 * x4 * (ud1 * ud1) * (un1 * un2))
          = (x1 * x2 * (un1 * un1)) * (ud2 * (x3 * x4 * (ud1 * ud1) * un2)) := by
              calc x1 * un1 * (x2 * ud2) * (x3 * x4 * (ud1 * ud1) * (un1 * un2))
                  = (x1 * x2 * (un1 * ud2)) * ((x3 * x4 * (ud1 * ud1) * un2) * un1) := by
                      congr 1
                      · rw [Int.mul_assoc, Int.mul_left_comm un1 x2 ud2, ← Int.mul_assoc]
                      · rw [Int.mul_comm un1 un2, ← Int.mul_assoc]
                _ = (x1 * x2 * (un1 * un1)) * (ud2 * (x3 * x4 * (ud1 * ud1) * un2)) := by
                      rw [Int.mul_assoc (x1 * x2), Int.mul_assoc (x1 * x2)]
                      congr 1
                      rw [Int.mul_comm (x3 * x4 * (ud1 * ud1) * un2) un1, Int.mul_assoc un1 ud2,
                          Int.mul_left_comm ud2 un1, ← Int.mul_assoc un1 un1]
        _ = (x1 * x2 * (un1 * un1)) * (ud1 * ud2 * (x3 * ud1 * (x4 * un2))) := by
              congr 1
              calc ud2 * (x3 * x4 * (ud1 * ud1) * un2)
                  = ud2 * ((ud1 * ud1) * (x3 * x4 * un2)) := by
                      congr 1
                      rw [Int.mul_right_comm (x3 * x4) (ud1 * ud1) un2,
                          Int.mul_comm (x3 * x4 * un2) (ud1 * ud1)]
                _ = ud1 * ud2 * (x3 * ud1 * (x4 * un2)) := by
                      rw [← Int.mul_assoc ud2, Int.mul_comm ud2 (ud1 * ud1),
                          Int.mul_right_comm ud1 ud1 ud2, Int.mul_assoc (ud1 * ud2)]
                      congr 1
                      rw [Int.mul_assoc x3 x4 un2, Int.mul_left_comm ud1 x3, ← Int.mul_assoc x3 ud1]
        _ = (x1 * x2 * (un1 * un1)) * (ud1 * ud2) * Lden1 := (Int.mul_assoc _ _ _).symm
    calc wn1 * wn1 * un1 * (sn2 * sn2 * ud2) * Lden2 * Lden3 * Rden
        = (wn1 * wn1 * un1 * (sn2 * sn2 * ud2) * Rden) * (Lden2 * Lden3) := by
            rw [Int.mul_assoc _ Lden2 Lden3, Int.mul_right_comm _ (Lden2 * Lden3) Rden]
      _ = (A * A * (ud1 * ud2) * Lden1) * (Lden2 * Lden3) := by rw [hcore]
      _ = A * A * (ud1 * ud2) * (Lden1 * Lden2 * Lden3) := by
            rw [Int.mul_assoc, Int.mul_assoc Lden1 Lden2 Lden3]
  have hterm2 :
      sn1 * sn1 * ud1 * (wn2 * wn2 * un2) * Lden1 * Lden3 * Rden =
      B * B * (ud1 * ud2) * (Lden1 * Lden2 * Lden3) := by
    have hcore :
        sn1 * sn1 * ud1 * (wn2 * wn2 * un2) * Rden =
        B * B * (ud1 * ud2) * Lden2 := by
      have hR : Rden = (Q * Q) * ((P * P) * (un1 * un2)) := by
        calc (Q * P) * (Q * P) * (un1 * un2)
            = ((Q * Q) * (P * P)) * (un1 * un2) := by
                congr 1
                rw [Int.mul_assoc, Int.mul_left_comm P Q P, ← Int.mul_assoc]
          _ = (Q * Q) * ((P * P) * (un1 * un2)) := Int.mul_assoc _ _ _
      have hB : B * B = (Q * Q) * ((wn2 * sn1 * un2) * (wn2 * sn1 * un2)) := by
        calc (wn2 * sn1 * un2 * Q) * (wn2 * sn1 * un2 * Q)
            = ((wn2 * sn1 * un2) * (wn2 * sn1 * un2)) * (Q * Q) := by
                rw [Int.mul_assoc, Int.mul_left_comm Q (wn2 * sn1 * un2) Q, ← Int.mul_assoc]
          _ = (Q * Q) * ((wn2 * sn1 * un2) * (wn2 * sn1 * un2)) := Int.mul_comm _ _
      rw [hR, hB]
      rw [Int.mul_left_comm (sn1 * sn1 * ud1 * (wn2 * wn2 * un2)) (Q * Q),
          Int.mul_assoc (Q * Q), Int.mul_assoc (Q * Q)]
      congr 1
      have hPP : P * P = (wd2 * wd2) * (sd1 * sd1) * (ud2 * ud2) := by
        calc (wd2 * sd1 * ud2) * (wd2 * sd1 * ud2)
            = ((wd2 * sd1) * (wd2 * sd1)) * (ud2 * ud2) := by
                rw [Int.mul_assoc, Int.mul_left_comm ud2 (wd2 * sd1) ud2, ← Int.mul_assoc]
          _ = (wd2 * wd2) * (sd1 * sd1) * (ud2 * ud2) := by
                congr 1
                rw [Int.mul_assoc, Int.mul_left_comm sd1 wd2 sd1, ← Int.mul_assoc]
      have hW : (wn2 * sn1 * un2) * (wn2 * sn1 * un2) = (wn2 * wn2) * (sn1 * sn1) * (un2 * un2) := by
        calc (wn2 * sn1 * un2) * (wn2 * sn1 * un2)
            = ((wn2 * sn1) * (wn2 * sn1)) * (un2 * un2) := by
                rw [Int.mul_assoc, Int.mul_left_comm un2 (wn2 * sn1) un2, ← Int.mul_assoc]
          _ = (wn2 * wn2) * (sn1 * sn1) * (un2 * un2) := by
                congr 1
                rw [Int.mul_assoc, Int.mul_left_comm sn1 wn2 sn1, ← Int.mul_assoc]
      rw [hPP, hW]
      let x1 := wn2 * wn2
      let x2 := sn1 * sn1
      let x3 := wd2 * wd2
      let x4 := sd1 * sd1
      calc x2 * ud1 * (x1 * un2) * (x3 * x4 * (ud2 * ud2) * (un1 * un2))
          = (x1 * x2 * (un2 * un2)) * (ud1 * (x3 * x4 * (ud2 * ud2) * un1)) := by
              calc x2 * ud1 * (x1 * un2) * (x3 * x4 * (ud2 * ud2) * (un1 * un2))
                  = (x1 * x2 * (ud1 * un2)) * ((x3 * x4 * (ud2 * ud2) * un1) * un2) := by
                      congr 1
                      · rw [Int.mul_assoc, Int.mul_left_comm ud1 x1 un2, ← Int.mul_assoc, Int.mul_comm x2 x1]
                      · rw [← Int.mul_assoc]
                _ = (x1 * x2 * (un2 * un2)) * (ud1 * (x3 * x4 * (ud2 * ud2) * un1)) := by
                      rw [Int.mul_assoc (x1 * x2), Int.mul_assoc (x1 * x2)]
                      congr 1
                      rw [Int.mul_comm (x3 * x4 * (ud2 * ud2) * un1) un2, Int.mul_comm ud1 un2,
                          Int.mul_assoc un2 ud1, Int.mul_left_comm ud1 un2, ← Int.mul_assoc un2 un2]
        _ = (x1 * x2 * (un2 * un2)) * (ud1 * ud2 * (x4 * un1 * (x3 * ud2))) := by
              congr 1
              calc ud1 * (x3 * x4 * (ud2 * ud2) * un1)
                  = ud1 * ((ud2 * ud2) * (x4 * un1 * x3)) := by
                      congr 1
                      rw [Int.mul_right_comm (x3 * x4) (ud2 * ud2) un1,
                          Int.mul_comm (x3 * x4 * un1) (ud2 * ud2),
                          Int.mul_assoc x3 x4 un1, Int.mul_comm x3 (x4 * un1)]
                _ = ud1 * ud2 * (x4 * un1 * (x3 * ud2)) := by
                      rw [← Int.mul_assoc ud1 (ud2 * ud2), ← Int.mul_assoc ud1 ud2 ud2, Int.mul_assoc (ud1 * ud2)]
                      congr 1
                      rw [Int.mul_left_comm ud2 (x4 * un1) x3, Int.mul_comm ud2 x3]
        _ = (x1 * x2 * (un2 * un2)) * (ud1 * ud2) * Lden2 := (Int.mul_assoc _ _ _).symm
    calc sn1 * sn1 * ud1 * (wn2 * wn2 * un2) * Lden1 * Lden3 * Rden
        = (sn1 * sn1 * ud1 * (wn2 * wn2 * un2) * Rden) * (Lden1 * Lden3) := by
            rw [Int.mul_assoc _ Lden1 Lden3, Int.mul_right_comm _ (Lden1 * Lden3) Rden]
      _ = (B * B * (ud1 * ud2) * Lden2) * (Lden1 * Lden3) := by rw [hcore]
      _ = B * B * (ud1 * ud2) * (Lden1 * Lden2 * Lden3) := by
            rw [Int.mul_assoc, Int.mul_left_comm Lden2 Lden1 Lden3, Int.mul_assoc Lden1 Lden2 Lden3]
  have hterm3 :
      2 * (wn1 * sn1 * (wn2 * sn2)) * (Lden1 * Lden2) * Rden =
      2 * (A * B) * (ud1 * ud2) * (Lden1 * Lden2 * Lden3) := by
    have hcore :
        wn1 * sn1 * (wn2 * sn2) * Rden =
        A * B * (ud1 * ud2) * Lden3 := by
      have hL3 : Lden3 = wd1 * sd1 * (wd2 * sd2) := Int.one_mul _
      rw [hL3]
      have hAB : A * B = (wn1 * sn1 * (wn2 * sn2)) * ((un1 * un2) * (P * Q)) := by
        calc (wn1 * sn2 * un1 * P) * (wn2 * sn1 * un2 * Q)
            = ((wn1 * sn2 * un1) * (wn2 * sn1 * un2)) * (P * Q) := by
                rw [Int.mul_assoc, Int.mul_left_comm P (wn2 * sn1 * un2) Q, ← Int.mul_assoc]
          _ = ((wn1 * sn1 * (wn2 * sn2)) * (un1 * un2)) * (P * Q) := by
                congr 1
                calc (wn1 * sn2 * un1) * (wn2 * sn1 * un2)
                    = ((wn1 * sn2) * (wn2 * sn1)) * (un1 * un2) := by
                        rw [Int.mul_assoc, Int.mul_left_comm un1 (wn2 * sn1) un2, ← Int.mul_assoc]
                  _ = (wn1 * sn1 * (wn2 * sn2)) * (un1 * un2) := by
                        congr 1
                        rw [Int.mul_assoc wn1 sn2, Int.mul_comm wn2 sn1,
                            Int.mul_left_comm sn2 sn1 wn2, ← Int.mul_assoc wn1 sn1,
                            Int.mul_comm sn2 wn2]
          _ = (wn1 * sn1 * (wn2 * sn2)) * ((un1 * un2) * (P * Q)) := Int.mul_assoc _ _ _
      rw [hAB, Int.mul_assoc (wn1 * sn1 * (wn2 * sn2)), Int.mul_assoc (wn1 * sn1 * (wn2 * sn2))]
      congr 1
      have hPQ_eq : P * Q = (ud1 * ud2) * (wd1 * sd1 * (wd2 * sd2)) := by
        calc (wd2 * sd1 * ud2) * (wd1 * sd2 * ud1)
            = ((wd2 * sd1) * (wd1 * sd2)) * (ud2 * ud1) := by
                rw [Int.mul_assoc, Int.mul_left_comm ud2 (wd1 * sd2) ud1, ← Int.mul_assoc]
          _ = (ud1 * ud2) * (wd1 * sd1 * (wd2 * sd2)) := by
                rw [Int.mul_comm ud2 ud1, Int.mul_comm _ (ud1 * ud2)]
                congr 1
                calc wd2 * sd1 * (wd1 * sd2)
                    = (wd1 * wd2) * (sd1 * sd2) := by
                        rw [Int.mul_assoc wd2 sd1, Int.mul_left_comm sd1 wd1 sd2,
                            ← Int.mul_assoc wd2 wd1, Int.mul_comm wd2 wd1]
                  _ = wd1 * sd1 * (wd2 * sd2) := by
                        rw [Int.mul_assoc wd1 wd2, Int.mul_left_comm wd2 sd1 sd2, ← Int.mul_assoc wd1 sd1]
      calc (Q * P) * (Q * P) * (un1 * un2)
          = (un1 * un2) * ((P * Q) * (P * Q)) := by
              rw [Int.mul_comm _ (un1 * un2), Int.mul_comm Q P]
        _ = (un1 * un2) * (P * Q) * (ud1 * ud2) * (wd1 * sd1 * (wd2 * sd2)) := by
              rw [Int.mul_assoc ((un1 * un2) * (P * Q)), ← hPQ_eq, ← Int.mul_assoc (un1 * un2)]
    calc 2 * (wn1 * sn1 * (wn2 * sn2)) * (Lden1 * Lden2) * Rden
        = 2 * (wn1 * sn1 * (wn2 * sn2) * Rden) * (Lden1 * Lden2) := by
            rw [Int.mul_assoc 2, Int.mul_assoc 2, Int.mul_right_comm _ (Lden1 * Lden2) Rden,
                ← Int.mul_assoc 2]
      _ = 2 * (A * B * (ud1 * ud2) * Lden3) * (Lden1 * Lden2) := by rw [hcore]
      _ = 2 * (A * B) * (ud1 * ud2) * (Lden1 * Lden2 * Lden3) := by
            rw [← Int.mul_assoc 2 (A * B * (ud1 * ud2)) Lden3,
                Int.mul_assoc (2 * (A * B * (ud1 * ud2))) Lden3 (Lden1 * Lden2),
                Int.mul_comm Lden3 (Lden1 * Lden2), ← Int.mul_assoc 2 (A * B) (ud1 * ud2)]
  omega

/-- Exact rational single-channel identity `E_W(c) * E_X(c) = (w * s)^2`. -/
private theorem single_channel_prod_eq_sq (c : Channel) :
    qEq (qMul (PQ.mul (PQ.sq c.w) c.u).toQ (PQ.div (PQ.sq c.s) c.u).toQ)
        (qSq (PQ.mul c.w c.s).toQ) := by
  unfold qEq
  rw [qMul_num, qMul_den, qSq_num, qSq_den, pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
      pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den, pq_div_num, pq_div_den,
      pq_mul_num, pq_mul_den, pq_sq_num, pq_sq_den, pq_sq_num, pq_sq_den]
  let wn := c.w.num
  let wd := c.w.den
  let sn := c.s.num
  let sd := c.s.den
  let un := c.u.num
  let ud := c.u.den
  change wn * wn * un * (sn * sn * ud) * (wd * sd * (wd * sd)) =
         wn * sn * (wn * sn) * (wd * wd * ud * (sd * sd * un))
  have h1 : wn * wn * un * (sn * sn * ud) = (wn * sn) * (wn * sn) * (un * ud) := by
    calc wn * wn * un * (sn * sn * ud)
        = (wn * wn * (sn * sn)) * (un * ud) := by
            rw [Int.mul_assoc, Int.mul_left_comm un (sn * sn) ud, ← Int.mul_assoc]
      _ = (wn * sn) * (wn * sn) * (un * ud) := by
            congr 1
            rw [Int.mul_assoc, Int.mul_left_comm wn sn sn, ← Int.mul_assoc]
  have h2 : wd * wd * ud * (sd * sd * un) = (wd * sd) * (wd * sd) * (un * ud) := by
    calc wd * wd * ud * (sd * sd * un)
        = (wd * wd * (sd * sd)) * (ud * un) := by
            rw [Int.mul_assoc, Int.mul_left_comm ud (sd * sd) un, ← Int.mul_assoc]
      _ = (wd * sd) * (wd * sd) * (un * ud) := by
            rw [Int.mul_comm ud un]
            congr 1
            rw [Int.mul_assoc, Int.mul_left_comm wd sd sd, ← Int.mul_assoc]
  rw [h1, h2, Int.mul_right_comm ((wn * sn) * (wn * sn)) (un * ud), Int.mul_assoc]

/-- Universal algebraic helper: `(a + A)(b + B) - (m + C)^2 = (A*B - C^2) + (a*B + b*A - 2*m*C)` when `a*b = m^2`. -/
private theorem qr_expand_step (a A b B m C : QRat) (hab : qEq (qMul a b) (qSq m)) :
    qEq (qSub (qMul (qAdd a A) (qAdd b B)) (qSq (qAdd m C)))
        (qAdd (qSub (qMul A B) (qSq C))
              (qSub (qAdd (qMul a B) (qMul b A)) (qMul (qOfInt 2) (qMul m C)))) := by
  have h1 : qEq (qMul (qAdd a A) (qAdd b B))
                (qAdd (qAdd (qMul a b) (qMul A B)) (qAdd (qMul a B) (qMul b A))) := by
    have e1 := qAdd_mul a A (qAdd b B)
    have e2 := qEq_add_congr (qMul_add a b B) (qMul_add A b B)
    have e3 := qEq_trans e1 e2
    have e4 : qEq (qAdd (qAdd (qMul a b) (qMul a B)) (qAdd (qMul A b) (qMul A B)))
                  (qAdd (qAdd (qMul a b) (qMul A B)) (qAdd (qMul a B) (qMul b A))) := by
      refine qEq_trans (qAdd_assoc (qMul a b) (qMul a B) _) ?_
      refine qEq_trans (qEq_add_congr (qEq_refl _)
        (qEq_trans (qEq_add_congr (qEq_refl _) (qAdd_comm (qMul A b) (qMul A B)))
          (qEq_trans (qEq_symm (qAdd_assoc (qMul a B) (qMul A B) (qMul A b)))
            (qEq_trans (qEq_add_congr (qAdd_comm (qMul a B) (qMul A B)) (qEq_refl _))
              (qAdd_assoc (qMul A B) (qMul a B) (qMul A b)))))) ?_
      refine qEq_trans (qEq_symm (qAdd_assoc (qMul a b) (qMul A B) _)) ?_
      exact qEq_add_congr (qEq_refl _) (qEq_add_congr (qEq_refl _) (qMul_comm A b))
    exact qEq_trans e3 e4
  have h2 : qEq (qSq (qAdd m C))
                (qAdd (qAdd (qSq m) (qSq C)) (qMul (qOfInt 2) (qMul m C))) := by
    unfold qSq
    have e1 := qAdd_mul m C (qAdd m C)
    have e2 := qEq_add_congr (qMul_add m m C) (qMul_add C m C)
    have e3 := qEq_trans e1 e2
    have e4 : qEq (qAdd (qMul m C) (qMul C m)) (qMul (qOfInt 2) (qMul m C)) := by
      have hc : qEq (qAdd (qMul m C) (qMul C m)) (qAdd (qMul m C) (qMul m C)) :=
        qEq_add_congr (qEq_refl _) (qMul_comm C m)
      have h2m : ∀ x : QRat, qEq (qAdd x x) (qMul (qOfInt 2) x) := by
        intro x
        unfold qEq
        rw [qAdd_num, qAdd_den, qMul_num, qMul_den, qOfInt_num, qOfInt_den, Int.one_mul,
            Int.add_mul, Int.mul_assoc, Int.mul_assoc]
        omega
      exact qEq_trans hc (h2m (qMul m C))
    have e5 : qEq (qAdd (qAdd (qMul m m) (qMul m C)) (qAdd (qMul C m) (qMul C C)))
                  (qAdd (qAdd (qMul m m) (qMul C C)) (qAdd (qMul m C) (qMul C m))) := by
      refine qEq_trans (qAdd_assoc (qMul m m) (qMul m C) _) ?_
      refine qEq_trans (qEq_add_congr (qEq_refl _)
        (qEq_trans (qEq_add_congr (qEq_refl _) (qAdd_comm (qMul C m) (qMul C C)))
          (qEq_trans (qEq_symm (qAdd_assoc (qMul m C) (qMul C C) (qMul C m)))
            (qEq_trans (qEq_add_congr (qAdd_comm (qMul m C) (qMul C C)) (qEq_refl _))
              (qAdd_assoc (qMul C C) (qMul m C) (qMul C m)))))) ?_
      exact qEq_symm (qAdd_assoc (qMul m m) (qMul C C) _)
    exact qEq_trans e3 (qEq_trans e5 (qEq_add_congr (qEq_refl _) e4))
  have hsub_add : ∀ p q r s : QRat,
      qEq (qSub (qAdd p q) (qAdd r s)) (qAdd (qSub p r) (qSub q s)) := by
    intro p q r s
    have h2s := sumQ_sub [(p, r), (q, s)] Prod.fst Prod.snd
    have hl : qEq (sumQ ([(p, r), (q, s)].map (fun t => qSub t.1 t.2)))
                  (qAdd (qSub p r) (qSub q s)) :=
      qEq_add_congr (qEq_refl _) (qAdd_zero _)
    have hr : qEq (qSub (sumQ ([(p, r), (q, s)].map Prod.fst))
                        (sumQ ([(p, r), (q, s)].map Prod.snd)))
                  (qSub (qAdd p q) (qAdd r s)) :=
      qEq_sub_congr (qEq_add_congr (qEq_refl _) (qAdd_zero _))
                    (qEq_add_congr (qEq_refl _) (qAdd_zero _))
    exact qEq_trans (qEq_symm hr) (qEq_trans (qEq_symm h2s) hl)
  have hcancel : ∀ x y z u v w : QRat, qEq x u →
      qEq (qSub (qAdd (qAdd x y) z) (qAdd (qAdd u v) w))
          (qAdd (qSub y v) (qSub z w)) := by
    intro x y z u v w hxu
    have hsub1 := hsub_add (qAdd x y) z (qAdd u v) w
    have hsub2 : qEq (qSub (qAdd x y) (qAdd u v)) (qSub y v) := by
      have h0 : qEq (qSub x u) qZero := (qEq_iff_sub_zero x u).mp hxu
      exact qEq_trans (hsub_add x y u v)
        (qEq_trans (qEq_add_congr h0 (qEq_refl _)) (qZero_add _))
    exact qEq_trans hsub1 (qEq_add_congr hsub2 (qEq_refl _))
  exact qEq_trans (qEq_sub_congr h1 h2) (hcancel _ _ _ _ _ _ hab)

/-- **Theorem A.1 (Exact Cleared-Denominator Lagrange Identity for `Phi(D)`):**
    For ANY list of channels `(w_i, s_i, u_i)` (`w_i, s_i, u_i > 0`),
    `Phi(D) - (∑_i w_i s_i)^2 = ∑_{i < j} (w_i s_j u_i - w_j s_i u_j)^2 / (u_i u_j)`. -/
theorem phi_sub_minBound_eq_lagrangeResid (chs : List Channel) :
    qEq (qSub (Phi chs) (minBound chs)) (lagrangeResid chs) := by
  induction chs with
  | nil =>
      unfold Phi E_W E_X minBound minRoot lagrangeResid qEq
      rw [List.map_nil, List.map_nil, List.map_nil, sumQ_nil, qSub_num, qSub_den,
          qMul_num, qMul_den, qSq_num, qSq_den, qZero_num, qZero_den]
      rfl
  | cons c rest ih =>
      unfold Phi E_W E_X minBound minRoot lagrangeResid
      have hstep := qr_expand_step
        (PQ.mul (PQ.sq c.w) c.u).toQ (E_W rest)
        (PQ.div (PQ.sq c.s) c.u).toQ (E_X rest)
        (PQ.mul c.w c.s).toQ (minRoot rest)
        (single_channel_prod_eq_sq c)
      have hcross :
          qEq (qSub (qAdd (qMul (PQ.mul (PQ.sq c.w) c.u).toQ (E_X rest))
                          (qMul (PQ.div (PQ.sq c.s) c.u).toQ (E_W rest)))
                    (qMul (qOfInt 2) (qMul (PQ.mul c.w c.s).toQ (minRoot rest))))
              (sumQ (rest.map (lagrangePair c))) := by
        have hm1 := sumQ_mul_left (PQ.mul (PQ.sq c.w) c.u).toQ rest
                      (fun cj => (PQ.div (PQ.sq cj.s) cj.u).toQ)
        have hm2 := sumQ_mul_left (PQ.div (PQ.sq c.s) c.u).toQ rest
                      (fun cj => (PQ.mul (PQ.sq cj.w) cj.u).toQ)
        have hm3 : qEq (qMul (qOfInt 2) (qMul (PQ.mul c.w c.s).toQ (minRoot rest)))
                       (sumQ (rest.map (fun cj => qMul (qOfInt 2)
                         (qMul (PQ.mul c.w c.s).toQ (PQ.mul cj.w cj.s).toQ)))) := by
          have m3a := sumQ_mul_left (PQ.mul c.w c.s).toQ rest (fun cj => (PQ.mul cj.w cj.s).toQ)
          have m3b := sumQ_mul_left (qOfInt 2) rest
                        (fun cj => qMul (PQ.mul c.w c.s).toQ (PQ.mul cj.w cj.s).toQ)
          exact qEq_trans (qEq_mul_congr (qEq_refl _) m3a) m3b
        have hadd := qEq_symm (sumQ_add rest
          (fun cj => qMul (PQ.mul (PQ.sq c.w) c.u).toQ (PQ.div (PQ.sq cj.s) cj.u).toQ)
          (fun cj => qMul (PQ.div (PQ.sq c.s) c.u).toQ (PQ.mul (PQ.sq cj.w) cj.u).toQ))
        have hsub := qEq_symm (sumQ_sub rest
          (fun cj => qAdd (qMul (PQ.mul (PQ.sq c.w) c.u).toQ (PQ.div (PQ.sq cj.s) cj.u).toQ)
                          (qMul (PQ.div (PQ.sq c.s) c.u).toQ (PQ.mul (PQ.sq cj.w) cj.u).toQ))
          (fun cj => qMul (qOfInt 2) (qMul (PQ.mul c.w c.s).toQ (PQ.mul cj.w cj.s).toQ)))
        have hterm := sumQ_congr rest _ (lagrangePair c) (fun cj _ => lagrange_pair_cross_eq c cj)
        exact qEq_trans
          (qEq_sub_congr (qEq_trans (qEq_add_congr hm1 hm2) hadd) hm3)
          (qEq_trans hsub hterm)
      exact qEq_trans hstep (qEq_add_congr ih hcross)

theorem lagrangeResid_nonneg (chs : List Channel) : qNonneg (lagrangeResid chs) := by
  induction chs with
  | nil => exact Int.le_refl 0
  | cons c rest ih =>
      exact qNonneg_add ih (sumQ_nonneg _ (by
        intro x hx
        rcases List.mem_map.mp hx with ⟨cj, _, rfl⟩
        exact lagrangePair_nonneg c cj))

/-- **Theorem A.2 (Universal Minimax Lower Bound):**
    For ALL positive rational channel specs `(w_i, s_i, u_i)`, `(∑_i w_i s_i)^2 ≤ Phi(D)`. -/
theorem phi_ge_minBound (chs : List Channel) : qLe (minBound chs) (Phi chs) := by
  rw [qLe_iff_sub_nonneg]
  exact qNonneg_congr (qEq_symm (phi_sub_minBound_eq_lagrangeResid chs)) (lagrangeResid_nonneg chs)

private theorem lagrangeResid_eq_zero_iff (chs : List Channel) :
    qEq (lagrangeResid chs) qZero ↔ ∀ c1 ∈ chs, ∀ c2 ∈ chs, isProportional c1 c2 := by
  induction chs with
  | nil =>
      constructor
      · intro _ c1 hc1; cases hc1
      · intro _; exact qEq_refl qZero
  | cons c rest ih =>
      unfold lagrangeResid
      have h1 : qNonneg (lagrangeResid rest) := lagrangeResid_nonneg rest
      have h2 : ∀ x ∈ rest.map (lagrangePair c), qNonneg x := by
        intro x hx
        rcases List.mem_map.mp hx with ⟨cj, _, rfl⟩
        exact lagrangePair_nonneg c cj
      have h2s : qNonneg (sumQ (rest.map (lagrangePair c))) := sumQ_nonneg _ h2
      rw [qAdd_eq_zero_iff_of_nonneg h1 h2s, ih, sumQ_eq_zero_iff_of_nonneg _ h2]
      constructor
      · intro ⟨hrest, hhead⟩ c1 hc1 c2 hc2
        cases hc1 with
        | head =>
            cases hc2 with
            | head => exact isProportional_refl c
            | tail _ hm2 =>
                exact (lagrangePair_eq_zero_iff c c2).mp
                  (hhead (lagrangePair c c2) (List.mem_map.mpr ⟨c2, hm2, rfl⟩))
        | tail _ hm1 =>
            cases hc2 with
            | head =>
                exact isProportional_symm ((lagrangePair_eq_zero_iff c c1).mp
                  (hhead (lagrangePair c c1) (List.mem_map.mpr ⟨c1, hm1, rfl⟩)))
            | tail _ hm2 => exact hrest c1 hm1 c2 hm2
      · intro hall
        constructor
        · intro c1 hm1 c2 hm2
          exact hall c1 (List.mem_cons_of_mem c hm1) c2 (List.mem_cons_of_mem c hm2)
        · intro x hx
          rcases List.mem_map.mp hx with ⟨cj, hmj, rfl⟩
          exact (lagrangePair_eq_zero_iff c cj).mpr
            (hall c List.mem_cons_self cj (List.mem_cons_of_mem c hmj))

/-- **Theorem A.3 (Exact Global Equality Characterization):**
    `Phi(D) = (∑_i w_i s_i)^2` iff `w_i u_i / s_i` is constant across ALL channels
    (`d_i^2 = c * sqrt(sigma_i) / |w_i|`). -/
theorem phi_eq_minBound_iff (chs : List Channel) :
    qEq (Phi chs) (minBound chs) ↔ ∀ c1 ∈ chs, ∀ c2 ∈ chs, isProportional c1 c2 := by
  rw [qEq_iff_sub_zero]
  constructor
  · intro h
    exact (lagrangeResid_eq_zero_iff chs).mp
      (qEq_trans (qEq_symm (phi_sub_minBound_eq_lagrangeResid chs)) h)
  · intro hall
    exact qEq_trans (phi_sub_minBound_eq_lagrangeResid chs)
      ((lagrangeResid_eq_zero_iff chs).mpr hall)

/-- Channels with optimal weight-aware preconditioning `u_i = c * s_i / w_i`. -/
def optWeightAwareChannels (ws : List (PQ × PQ)) (c : PQ) : List Channel :=
  ws.map (fun p => Channel.mk p.1 p.2 (PQ.div (PQ.mul c p.2) p.1))

/-- **Theorem A.4 (Explicit Global Attainment at `D^* ∝ Sigma^{1/4} |W|^{-1/2}`):**
    For any list of `(w_i, s_i)` pairs and any positive constant `c : PQ`,
    setting `u_i = c * s_i / w_i` attains the exact global lower bound `(∑_i w_i s_i)^2`. -/
theorem phi_attained_at_sigma_quarter_weight_aware (ws : List (PQ × PQ)) (c : PQ) :
    qEq (Phi (optWeightAwareChannels ws c)) (minBound (optWeightAwareChannels ws c)) := by
  apply (phi_eq_minBound_iff (optWeightAwareChannels ws c)).mpr
  intro c1 hc1 c2 hc2
  unfold optWeightAwareChannels at hc1 hc2
  rcases List.mem_map.mp hc1 with ⟨p1, _, rfl⟩
  rcases List.mem_map.mp hc2 with ⟨p2, _, rfl⟩
  unfold isProportional qEq
  rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
      pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den,
      pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den,
      pq_div_num, pq_div_den, pq_div_num, pq_div_den,
      pq_mul_num, pq_mul_den, pq_mul_num, pq_mul_den]
  let w1n := p1.1.num
  let w1d := p1.1.den
  let s1n := p1.2.num
  let s1d := p1.2.den
  let w2n := p2.1.num
  let w2d := p2.1.den
  let s2n := p2.2.num
  let s2d := p2.2.den
  let cn := c.num
  let cd := c.den
  calc w1n * s2n * (cn * s1n * w1d) * (w2d * s1d * (cd * s2d * w2n))
      = (w1n * w1d * (w2n * w2d)) * ((cn * cd) * (s1n * s2n * (s1d * s2d))) := by
          calc w1n * s2n * (cn * s1n * w1d) * (w2d * s1d * (cd * s2d * w2n))
              = (w1n * w1d * (cn * (s1n * s2n))) * (w2n * w2d * (cd * (s1d * s2d))) := by
                  congr 1
                  · rw [Int.mul_assoc w1n s2n, Int.mul_comm (cn * s1n) w1d,
                        Int.mul_left_comm s2n w1d (cn * s1n), ← Int.mul_assoc w1n w1d,
                        Int.mul_left_comm s2n cn s1n, Int.mul_comm s2n s1n]
                  · rw [Int.mul_assoc w2d s1d, Int.mul_comm (cd * s2d) w2n,
                        Int.mul_left_comm s1d w2n (cd * s2d), ← Int.mul_assoc w2d w2n,
                        Int.mul_comm w2d w2n, Int.mul_left_comm s1d cd s2d]
            _ = (w1n * w1d * (w2n * w2d)) * ((cn * cd) * (s1n * s2n * (s1d * s2d))) := by
                  rw [Int.mul_assoc (w1n * w1d), Int.mul_left_comm (cn * (s1n * s2n)) (w2n * w2d),
                      ← Int.mul_assoc (w1n * w1d)]
                  congr 1
                  rw [Int.mul_assoc cn, Int.mul_left_comm (s1n * s2n) cd, ← Int.mul_assoc cn cd]
    _ = w2n * s1n * (cn * s2n * w2d) * (w1d * s2d * (cd * s1d * w1n)) := by
          symm
          calc w2n * s1n * (cn * s2n * w2d) * (w1d * s2d * (cd * s1d * w1n))
              = (w2n * w2d * (cn * (s1n * s2n))) * (w1n * w1d * (cd * (s1d * s2d))) := by
                  congr 1
                  · rw [Int.mul_assoc w2n s1n, Int.mul_comm (cn * s2n) w2d,
                        Int.mul_left_comm s1n w2d (cn * s2n), ← Int.mul_assoc w2n w2d,
                        Int.mul_left_comm s1n cn s2n]
                  · rw [Int.mul_assoc w1d s2d, Int.mul_comm (cd * s1d) w1n,
                        Int.mul_left_comm s2d w1n (cd * s1d), ← Int.mul_assoc w1d w1n,
                        Int.mul_comm w1d w1n, Int.mul_left_comm s2d cd s1d, Int.mul_comm s2d s1d]
            _ = (w1n * w1d * (w2n * w2d)) * ((cn * cd) * (s1n * s2n * (s1d * s2d))) := by
                  rw [Int.mul_assoc (w2n * w2d), Int.mul_left_comm (cn * (s1n * s2n)) (w1n * w1d),
                      ← Int.mul_assoc (w2n * w2d), Int.mul_comm (w2n * w2d) (w1n * w1d)]
                  congr 1
                  rw [Int.mul_assoc cn, Int.mul_left_comm (s1n * s2n) cd, ← Int.mul_assoc cn cd]

/-- Isotropic channels with scaled quarter-root preconditioning `u_i = c * s_i`. -/
def isoQuarterChannels (ss : List PQ) (c : PQ) : List Channel :=
  ss.map (fun s => Channel.mk PQ.one s (PQ.mul c s))

/-- **Theorem A.5 (Isotropic Specialization `D^* ∝ Sigma^{1/4}`):**
    For isotropic weights `w_i = 1`, setting `u_i = c * s_i` (`d_i^2 = c * sqrt(sigma_i)`)
    attains the global minimum `(∑_i sqrt(sigma_i))^2`. -/
theorem phi_attained_at_sigma_quarter_isotropic (ss : List PQ) (c : PQ) :
    qEq (Phi (isoQuarterChannels ss c)) (minBound (isoQuarterChannels ss c)) := by
  apply (phi_eq_minBound_iff (isoQuarterChannels ss c)).mpr
  intro c1 hc1 c2 hc2
  unfold isoQuarterChannels at hc1 hc2
  rcases List.mem_map.mp hc1 with ⟨s1, _, rfl⟩
  rcases List.mem_map.mp hc2 with ⟨s2, _, rfl⟩
  unfold isProportional qEq
  rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
      pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den,
      pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den,
      pq_mul_num, pq_mul_den, pq_mul_num, pq_mul_den,
      pq_one_num, pq_one_den,
      Int.one_mul, Int.one_mul, Int.one_mul, Int.one_mul]
  calc s2.num * (c.num * s1.num) * (s1.den * (c.den * s2.den))
      = (c.num * (s1.num * s2.num)) * (c.den * (s1.den * s2.den)) := by
          rw [Int.mul_left_comm s2.num c.num s1.num, Int.mul_comm s2.num s1.num,
              Int.mul_left_comm s1.den c.den s2.den]
    _ = s1.num * (c.num * s2.num) * (s2.den * (c.den * s1.den)) := by
          rw [Int.mul_left_comm s1.num c.num s2.num, Int.mul_left_comm s2.den c.den s1.den,
              Int.mul_comm s2.den s1.den]

/-- **Theorem A.6 (Strict Suboptimality of Any Non-Proportional Preconditioning):** -/
theorem phi_gt_minBound_of_nonprop (chs : List Channel)
    (hnon : ∃ c1 ∈ chs, ∃ c2 ∈ chs, ¬ isProportional c1 c2) :
    qLt (minBound chs) (Phi chs) := by
  have hle : qLe (minBound chs) (Phi chs) := phi_ge_minBound chs
  have hneq : ¬ qEq (Phi chs) (minBound chs) := by
    intro heq
    have hall := (phi_eq_minBound_iff chs).mp heq
    rcases hnon with ⟨c1, hc1, c2, hc2, hnp⟩
    exact hnp (hall c1 hc1 c2 hc2)
  unfold qLe at hle
  unfold qEq at hneq
  unfold qLt
  omega

/-! ## Section 3: Part A.2 — Exact `Sigma^{1/2}` Overshoot Degradation & 2-Scale Law -/

def isoList (ss : List PQ) : List (PQ × PQ) := ss.map (fun s => (PQ.one, s))
def withIdentity (ws : List (PQ × PQ)) : List Channel := ws.map (fun p => ⟨p.1, p.2, PQ.one⟩)
def withSigmaQuarter (ws : List (PQ × PQ)) : List Channel := ws.map (fun p => ⟨p.1, p.2, p.2⟩)
def withSigmaHalf (ws : List (PQ × PQ)) : List Channel := ws.map (fun p => ⟨p.1, p.2, PQ.sq p.2⟩)
def withOptWeightAware (ws : List (PQ × PQ)) : List Channel :=
  ws.map (fun p => ⟨p.1, p.2, PQ.div p.2 p.1⟩)

def sumSqS (ss : List PQ) : QRat := sumQ (ss.map (fun s => (PQ.sq s).toQ))
def sumS (ss : List PQ) : QRat := sumQ (ss.map (fun s => s.toQ))

private theorem map_comp_eq {α β γ : Type} (l : List α) (f : α → β) (g : β → γ) :
    (l.map f).map g = l.map (fun x => g (f x)) := by
  induction l with
  | nil => rfl
  | cons _ _ ih => exact congrArg (List.cons _) ih

/-- **Theorem A.7 (Isotropic Identity Formula):** `Phi(I) = n * ∑_i sigma_i`. -/
theorem phi_iso_identity (ss : List PQ) :
    qEq (Phi (withIdentity (isoList ss))) (qMul (qOfInt ss.length) (sumSqS ss)) := by
  unfold Phi E_W E_X withIdentity isoList sumSqS
  rw [map_comp_eq, map_comp_eq, map_comp_eq, map_comp_eq]
  have hW : qEq (sumQ (ss.map (fun _ => (PQ.mul (PQ.sq PQ.one) PQ.one).toQ)))
                (qOfInt ss.length) := by
    have h1 := sumQ_const ss (PQ.mul (PQ.sq PQ.one) PQ.one).toQ
    exact qEq_trans h1 (qMul_one (qOfInt ss.length))
  have hX : qEq (sumQ (ss.map (fun s => (PQ.div (PQ.sq s) PQ.one).toQ)))
                (sumQ (ss.map (fun s => (PQ.sq s).toQ))) := by
    apply sumQ_congr
    intro s _
    unfold qEq
    rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
        pq_div_num, pq_div_den, pq_one_num, pq_one_den, Int.mul_one, Int.mul_one]
  exact qEq_mul_congr hW hX

/-- **Theorem A.8 (Exact Isotropic `Sigma^{1/2}` Zero-Gain Identity):**
    For isotropic weights and ANY spectrum `sigma`, `Phi(Sigma^{1/2}) = Phi(I)` identically! -/
theorem phi_iso_sigma_half_eq_identity (ss : List PQ) :
    qEq (Phi (withSigmaHalf (isoList ss))) (Phi (withIdentity (isoList ss))) := by
  have hhalf : qEq (Phi (withSigmaHalf (isoList ss))) (qMul (sumSqS ss) (qOfInt ss.length)) := by
    unfold Phi E_W E_X withSigmaHalf isoList sumSqS
    rw [map_comp_eq, map_comp_eq, map_comp_eq, map_comp_eq]
    have hW : qEq (sumQ (ss.map (fun s => (PQ.mul (PQ.sq PQ.one) (PQ.sq s)).toQ)))
                  (sumQ (ss.map (fun s => (PQ.sq s).toQ))) := by
      apply sumQ_congr
      intro s _
      unfold qEq
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den]
      have h1n : (PQ.sq PQ.one).num = 1 := rfl
      have h1d : (PQ.sq PQ.one).den = 1 := rfl
      rw [h1n, h1d, Int.one_mul, Int.one_mul]
    have hX : qEq (sumQ (ss.map (fun s => (PQ.div (PQ.sq s) (PQ.sq s)).toQ)))
                  (qOfInt ss.length) := by
      have hcongr : qEq (sumQ (ss.map (fun s => (PQ.div (PQ.sq s) (PQ.sq s)).toQ)))
                        (sumQ (ss.map (fun _ => qOne))) := by
        apply sumQ_congr
        intro s _
        unfold qEq
        rw [pq_toQ_num, pq_toQ_den, pq_div_num, pq_div_den, qOne_num, qOne_den,
            Int.mul_one, Int.one_mul, Int.mul_comm]
      exact qEq_trans hcongr (qEq_trans (sumQ_const ss qOne) (qMul_one (qOfInt ss.length)))
    exact qEq_mul_congr hW hX
  exact qEq_trans hhalf (qEq_trans (qMul_comm _ _) (qEq_symm (phi_iso_identity ss)))

/-- **Theorem A.9 (Isotropic `Sigma^{1/4}` Exact Value & Strict Improvement over `I` and `Sigma^{1/2}`):** -/
theorem phi_iso_sigma_quarter_eq_sq_sum (ss : List PQ) :
    qEq (Phi (withSigmaQuarter (isoList ss))) (qSq (sumS ss)) := by
  have h1 := phi_attained_at_sigma_quarter_isotropic ss PQ.one
  have hcongr : qEq (Phi (withSigmaQuarter (isoList ss)))
                    (Phi (isoQuarterChannels ss PQ.one)) := by
    unfold Phi E_W E_X withSigmaQuarter isoList isoQuarterChannels
    rw [map_comp_eq, map_comp_eq, map_comp_eq, map_comp_eq, map_comp_eq, map_comp_eq]
    refine qEq_mul_congr ?_ ?_
    · apply sumQ_congr; intro s _
      unfold qEq
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
          pq_mul_num, pq_mul_den, pq_mul_num, pq_mul_den, pq_mul_num, pq_mul_den,
          pq_sq_num, pq_sq_den, pq_one_num, pq_one_den,
          Int.one_mul, Int.one_mul, Int.one_mul, Int.one_mul, Int.one_mul]
    · apply sumQ_congr; intro s _
      unfold qEq
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
          pq_div_num, pq_div_den, pq_div_num, pq_div_den, pq_mul_num, pq_mul_den,
          pq_one_num, pq_one_den, Int.one_mul, Int.one_mul]
  have hmb : qEq (minBound (isoQuarterChannels ss PQ.one)) (qSq (sumS ss)) := by
    unfold minBound minRoot isoQuarterChannels sumS
    rw [map_comp_eq]
    apply qEq_sq_congr
    apply sumQ_congr
    intro s _
    unfold qEq
    rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den,
        pq_one_num, pq_one_den, Int.one_mul, Int.one_mul]
  exact qEq_trans hcongr (qEq_trans h1 hmb)

theorem phi_iso_sigma_quarter_lt_identity_of_nonconst (ss : List PQ)
    (hnc : ∃ s1 ∈ ss, ∃ s2 ∈ ss, ¬ qEq s1.toQ s2.toQ) :
    qLt (Phi (withSigmaQuarter (isoList ss))) (Phi (withIdentity (isoList ss))) := by
  have hmb_id : qEq (minBound (withIdentity (isoList ss))) (Phi (withSigmaQuarter (isoList ss))) := by
    have h1 : qEq (minBound (withIdentity (isoList ss))) (qSq (sumS ss)) := by
      unfold minBound minRoot withIdentity isoList sumS
      rw [map_comp_eq, map_comp_eq]
      apply qEq_sq_congr
      apply sumQ_congr; intro s _
      unfold qEq
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den,
          pq_one_num, pq_one_den, Int.one_mul, Int.one_mul]
    exact qEq_trans h1 (qEq_symm (phi_iso_sigma_quarter_eq_sq_sum ss))
  have hnp : ∃ c1 ∈ withIdentity (isoList ss), ∃ c2 ∈ withIdentity (isoList ss), ¬ isProportional c1 c2 := by
    rcases hnc with ⟨s1, hs1, s2, hs2, hneq⟩
    refine ⟨⟨PQ.one, s1, PQ.one⟩, ?_, ⟨PQ.one, s2, PQ.one⟩, ?_, ?_⟩
    · unfold withIdentity isoList
      rw [map_comp_eq]
      exact List.mem_map.mpr ⟨s1, hs1, rfl⟩
    · unfold withIdentity isoList
      rw [map_comp_eq]
      exact List.mem_map.mpr ⟨s2, hs2, rfl⟩
    · intro hp
      unfold isProportional qEq at hp
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
          pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den,
          pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den,
          pq_one_num, pq_one_den,
          Int.one_mul, Int.one_mul, Int.mul_one, Int.mul_one,
          Int.one_mul, Int.one_mul, Int.mul_one, Int.mul_one] at hp
      exact hneq (qEq_symm hp)
  exact qLt_congr hmb_id (qEq_refl _) (phi_gt_minBound_of_nonprop _ hnp)

theorem phi_iso_sigma_quarter_lt_sigma_half_of_nonconst (ss : List PQ)
    (hnc : ∃ s1 ∈ ss, ∃ s2 ∈ ss, ¬ qEq s1.toQ s2.toQ) :
    qLt (Phi (withSigmaQuarter (isoList ss))) (Phi (withSigmaHalf (isoList ss))) :=
  qLt_congr (qEq_refl _) (qEq_symm (phi_iso_sigma_half_eq_identity ss))
    (phi_iso_sigma_quarter_lt_identity_of_nonconst ss hnc)

/-- **Theorem A.10 (Exact 2-Scale Spectrum `sigma = [1, r^2]` Law & `kappa = 100` Anchor):** -/
def twoScaleList (r : PQ) : List PQ := [PQ.one, r]

theorem twoScale_identity_eq (r : PQ) :
    qEq (Phi (withIdentity (isoList (twoScaleList r))))
        (qMul (qOfInt 2) (qAdd qOne (PQ.sq r).toQ)) := by
  have h1 := phi_iso_identity (twoScaleList r)
  have h2 : qEq (sumSqS (twoScaleList r)) (qAdd qOne (PQ.sq r).toQ) := by
    unfold sumSqS twoScaleList sumQ
    exact qEq_add_congr (by unfold qEq; rw [pq_toQ_num, pq_toQ_den, pq_sq_num, pq_sq_den, pq_one_num, pq_one_den, qOne_num, qOne_den]; rfl)
                        (qAdd_zero _)
  exact qEq_trans h1 (qEq_mul_congr (qEq_refl _) h2)

theorem twoScale_sigma_half_eq (r : PQ) :
    qEq (Phi (withSigmaHalf (isoList (twoScaleList r))))
        (qMul (qOfInt 2) (qAdd qOne (PQ.sq r).toQ)) :=
  qEq_trans (phi_iso_sigma_half_eq_identity (twoScaleList r)) (twoScale_identity_eq r)

theorem twoScale_sigma_quarter_eq (r : PQ) :
    qEq (Phi (withSigmaQuarter (isoList (twoScaleList r))))
        (qSq (qAdd qOne r.toQ)) := by
  have h1 := phi_iso_sigma_quarter_eq_sq_sum (twoScaleList r)
  have h2 : qEq (sumS (twoScaleList r)) (qAdd qOne r.toQ) := by
    unfold sumS twoScaleList sumQ
    exact qEq_add_congr (qEq_refl _) (qAdd_zero _)
  exact qEq_trans h1 (qEq_sq_congr h2)

/-- Exact 2-scale gap `Phi(I) - Phi(Sigma^{1/4}) = (r - 1)^2` for ANY positive rational `r`. -/
theorem twoScale_gap_eq_sq_sub (r : PQ) :
    qEq (qSub (Phi (withIdentity (isoList (twoScaleList r))))
              (Phi (withSigmaQuarter (isoList (twoScaleList r)))))
        (qSq (qSub r.toQ qOne)) := by
  refine qEq_trans (qEq_sub_congr (twoScale_identity_eq r) (twoScale_sigma_quarter_eq r)) ?_
  unfold qEq
  rw [qSub_num, qSub_den, qMul_num, qMul_den, qAdd_num, qAdd_den,
      qSq_num, qSq_den, qAdd_num, qAdd_den, qSq_num, qSq_den, qSub_num, qSub_den,
      qOfInt_num, qOfInt_den, qOne_num, qOne_den,
      pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_sq_num, pq_sq_den]
  let rn := r.num
  let rd := r.den
  change (2 * (1 * (rd * rd) + rn * rn * 1) * (1 * rd * (1 * rd)) -
          (1 * rd + rn * 1) * (1 * rd + rn * 1) * (1 * (1 * (rd * rd)))) * (rd * 1 * (rd * 1)) =
         (rn * 1 - 1 * rd) * (rn * 1 - 1 * rd) * (1 * (1 * (rd * rd)) * (1 * rd * (1 * rd)))
  rw [Int.one_mul, Int.one_mul, Int.one_mul, Int.mul_one, Int.mul_one, Int.mul_one]
  have hpoly : 2 * (rd * rd + rn * rn) - (rd + rn) * (rd + rn) = (rn - rd) * (rn - rd) := by
    rw [Int.mul_add, Int.add_mul, Int.mul_add, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_sub,
        Int.mul_comm rn rd]
    omega
  calc (2 * (rd * rd + rn * rn) * (rd * rd) - (rd + rn) * (rd + rn) * (rd * rd)) * (rd * rd)
      = (2 * (rd * rd + rn * rn) - (rd + rn) * (rd + rn)) * (rd * rd) * (rd * rd) := by
          rw [← Int.sub_mul]
    _ = (rn - rd) * (rn - rd) * (rd * rd * (rd * rd)) := by
          rw [hpoly, Int.mul_assoc]

def r10 : PQ := PQ.ofPosInt 10 (by omega)

/-- Exact `kappa = 100` (`r = 10`) anchor: `Phi(I) = Phi(Sigma^{1/2}) = 202`, `Phi(Sigma^{1/4}) = 121`,
    exact rational ratio `121 / 202`, exact reduction `81 / 202` (`-40.099%`). -/
theorem twoScale_kappa100_exact :
    qEq (Phi (withIdentity (isoList (twoScaleList r10)))) (qOfInt 202) ∧
    qEq (Phi (withSigmaHalf (isoList (twoScaleList r10)))) (qOfInt 202) ∧
    qEq (Phi (withSigmaQuarter (isoList (twoScaleList r10)))) (qOfInt 121) ∧
    qEq (qMul (qOfInt 202) (Phi (withSigmaQuarter (isoList (twoScaleList r10)))))
        (qMul (qOfInt 121) (Phi (withIdentity (isoList (twoScaleList r10))))) := by
  unfold qEq
  decide

/-! ### Exact Correlated-Weight Chebyshev Overshoot Theorem (`Phi(Sigma^{1/2}) > Phi(I)`) -/

def chebyshevPair (p1 p2 : PQ × PQ) : QRat :=
  qMul (qSub (PQ.sq p1.1).toQ (PQ.sq p2.1).toQ)
       (qSub (PQ.sq p1.2).toQ (PQ.sq p2.2).toQ)

def chebyshevResid : List (PQ × PQ) → QRat
  | [] => qZero
  | p :: rest => qAdd (chebyshevResid rest) (sumQ (rest.map (chebyshevPair p)))

private theorem chebyshev_single_step (a A b B ab AB : QRat) (n : Int)
    (hab : qEq (qMul a b) ab) :
    qEq (qSub (qMul (qOfInt (n + 1)) (qAdd ab AB)) (qMul (qAdd a A) (qAdd b B)))
        (qAdd (qSub (qMul (qOfInt n) AB) (qMul A B))
              (qAdd (qAdd (qMul (qOfInt n) ab) AB)
                    (qSub qZero (qAdd (qMul a B) (qMul b A))))) := by
  have hleft : qEq (qMul (qOfInt (n + 1)) (qAdd ab AB))
                   (qAdd (qAdd ab (qMul (qOfInt n) AB)) (qAdd (qMul (qOfInt n) ab) AB)) := by
    have hn : qEq (qOfInt (n + 1)) (qAdd qOne (qOfInt n)) := by
      unfold qEq
      rw [qOfInt_num, qOfInt_den, qAdd_num, qAdd_den, qOne_num, qOne_den, qOfInt_num, qOfInt_den]
      omega
    have e1 := qEq_trans (qEq_mul_congr hn (qEq_refl _)) (qAdd_mul qOne (qOfInt n) (qAdd ab AB))
    have e2 := qEq_add_congr (qOne_mul (qAdd ab AB)) (qMul_add (qOfInt n) ab AB)
    have e3 : qEq (qAdd (qAdd ab AB) (qAdd (qMul (qOfInt n) ab) (qMul (qOfInt n) AB)))
                  (qAdd (qAdd ab (qMul (qOfInt n) AB)) (qAdd (qMul (qOfInt n) ab) AB)) := by
      refine qEq_trans (qAdd_assoc ab AB _) ?_
      refine qEq_trans (qEq_add_congr (qEq_refl ab)
        (qEq_trans (qEq_add_congr (qEq_refl AB) (qAdd_comm _ _))
          (qEq_trans (qEq_symm (qAdd_assoc AB _ _))
            (qEq_trans (qEq_add_congr (qAdd_comm AB _) (qEq_refl _))
              (qAdd_assoc _ AB _))))) ?_
      refine qEq_trans (qEq_symm (qAdd_assoc ab _ _)) ?_
      exact qEq_add_congr (qEq_refl _) (qAdd_comm AB _)
    exact qEq_trans (qEq_trans e1 e2) e3
  have hright : qEq (qMul (qAdd a A) (qAdd b B))
                    (qAdd (qAdd ab (qMul A B)) (qAdd (qMul a B) (qMul b A))) := by
    have e1 := qAdd_mul a A (qAdd b B)
    have e2 := qEq_add_congr (qMul_add a b B) (qMul_add A b B)
    have e3 : qEq (qAdd (qAdd (qMul a b) (qMul a B)) (qAdd (qMul A b) (qMul A B)))
                  (qAdd (qAdd (qMul a b) (qMul A B)) (qAdd (qMul a B) (qMul b A))) := by
      refine qEq_trans (qAdd_assoc (qMul a b) (qMul a B) _) ?_
      refine qEq_trans (qEq_add_congr (qEq_refl _)
        (qEq_trans (qEq_add_congr (qEq_refl _) (qAdd_comm (qMul A b) (qMul A B)))
          (qEq_trans (qEq_symm (qAdd_assoc (qMul a B) (qMul A B) (qMul A b)))
            (qEq_trans (qEq_add_congr (qAdd_comm (qMul a B) (qMul A B)) (qEq_refl _))
              (qAdd_assoc (qMul A B) (qMul a B) (qMul A b)))))) ?_
      refine qEq_trans (qEq_symm (qAdd_assoc (qMul a b) (qMul A B) _)) ?_
      exact qEq_add_congr (qEq_refl _) (qEq_add_congr (qEq_refl _) (qMul_comm A b))
    exact qEq_trans (qEq_trans e1 e2)
      (qEq_trans e3 (qEq_add_congr (qEq_add_congr hab (qEq_refl _)) (qEq_refl _)))
  have hsub_add : ∀ x y z w : QRat,
      qEq (qSub (qAdd x y) (qAdd z w)) (qAdd (qSub x z) (qSub y w)) := by
    intro x y z w
    have h2s := sumQ_sub [(x, z), (y, w)] Prod.fst Prod.snd
    have hl : qEq (sumQ ([(x, z), (y, w)].map (fun p => qSub p.1 p.2)))
                  (qAdd (qSub x z) (qSub y w)) :=
      qEq_add_congr (qEq_refl _) (qAdd_zero _)
    have hr : qEq (qSub (sumQ ([(x, z), (y, w)].map Prod.fst))
                        (sumQ ([(x, z), (y, w)].map Prod.snd)))
                  (qSub (qAdd x y) (qAdd z w)) :=
      qEq_sub_congr (qEq_add_congr (qEq_refl _) (qAdd_zero _))
                    (qEq_add_congr (qEq_refl _) (qAdd_zero _))
    exact qEq_trans (qEq_symm hr) (qEq_trans (qEq_symm h2s) hl)
  have hcancel_same : ∀ x y z : QRat, qEq (qSub (qAdd x y) (qAdd x z)) (qSub y z) := by
    intro x y z
    have h1 := hsub_add x y x z
    have h0 : qEq (qSub x x) qZero := (qEq_iff_sub_zero x x).mp (qEq_refl x)
    exact qEq_trans h1 (qEq_trans (qEq_add_congr h0 (qEq_refl _)) (qZero_add _))
  have h0sub : ∀ u v : QRat, qEq (qSub u v) (qAdd u (qSub qZero v)) := by
    intro u v
    unfold qEq
    rw [qSub_num, qSub_den, qAdd_num, qAdd_den, qSub_num, qSub_den, qZero_num, qZero_den,
        Int.zero_mul, Int.mul_one, Int.one_mul, Int.zero_sub, Int.neg_mul, Int.sub_eq_add_neg]
  exact qEq_trans (qEq_sub_congr hleft hright)
    (qEq_trans (hsub_add _ _ _ _)
      (qEq_add_congr (hcancel_same _ _ _) (h0sub _ _)))

/-- Exact general Chebyshev identity over `QRat`:
    `n * ∑_i a_i b_i - (∑_i a_i)(∑_i b_i) = ∑_{i < j} (a_i - a_j)(b_i - b_j)`. -/
def qChebResid {α : Type} (f g : α → QRat) : List α → QRat
  | [] => qZero
  | a :: rest =>
      qAdd (qChebResid f g rest)
           (sumQ (rest.map (fun b => qMul (qSub (f a) (f b)) (qSub (g a) (g b)))))

theorem qChebyshev_identity {α : Type} (l : List α) (f g : α → QRat) :
    qEq (qSub (qMul (qOfInt l.length) (sumQ (l.map (fun x => qMul (f x) (g x)))))
              (qMul (sumQ (l.map f)) (sumQ (l.map g))))
        (qChebResid f g l) := by
  induction l with
  | nil =>
      unfold qChebResid qEq
      rw [List.map_nil, List.map_nil, List.map_nil, sumQ_nil, qSub_num, qSub_den,
          qMul_num, qMul_den, qMul_num, qMul_den, qZero_num, qZero_den, qOfInt_num, qOfInt_den]
      rfl
  | cons a rest ih =>
      unfold qChebResid
      have hlen : ((a :: rest).length : Int) = (rest.length : Int) + 1 := by
        show ((rest.length + 1 : Nat) : Int) = (rest.length : Int) + 1
        omega
      have hstep := chebyshev_single_step (f a) (sumQ (rest.map f)) (g a) (sumQ (rest.map g))
        (qMul (f a) (g a)) (sumQ (rest.map (fun x => qMul (f x) (g x)))) (rest.length : Int)
        (qEq_refl _)
      have hlen_q : qEq (qOfInt (a :: rest).length) (qOfInt ((rest.length : Int) + 1)) := by
        rw [hlen]; exact qEq_refl _
      have hpair : ∀ x y z w : QRat,
          qEq (qSub (qAdd (qMul x z) (qMul y w)) (qAdd (qMul x w) (qMul y z)))
              (qMul (qSub x y) (qSub z w)) := by
        intro x y z w
        unfold qEq
        rw [qSub_num, qSub_den, qAdd_num, qAdd_den, qAdd_num, qAdd_den,
            qMul_num, qMul_den, qMul_num, qMul_den, qMul_num, qMul_den, qMul_num, qMul_den,
            qMul_num, qMul_den, qSub_num, qSub_den, qSub_num, qSub_den]
        let xn := x.num
        let xd := x.den
        let yn := y.num
        let yd := y.den
        let zn := z.num
        let zd := z.den
        let wn := w.num
        let wd := w.den
        let D1 := xd * zd * (yd * wd)
        let D2 := xd * wd * (yd * zd)
        change ((xn * zn * (yd * wd) + yn * wn * (xd * zd)) * D2 -
                (xn * wn * (yd * zd) + yn * zn * (xd * wd)) * D1) * (xd * yd * (zd * wd)) =
               (xn * yd - yn * xd) * (zn * wd - wn * zd) * (D1 * D2)
        have h1 : (xn * yd - yn * xd) * (zn * wd - wn * zd) =
                  (xn * zn) * (yd * wd) + (yn * wn) * (xd * zd) -
                  ((xn * wn) * (yd * zd) + (yn * zn) * (xd * wd)) := by
          rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
          have p1 : xn * yd * (zn * wd) = xn * zn * (yd * wd) := by
            rw [Int.mul_assoc, Int.mul_left_comm yd zn wd, ← Int.mul_assoc]
          have p2 : xn * yd * (wn * zd) = xn * wn * (yd * zd) := by
            rw [Int.mul_assoc, Int.mul_left_comm yd wn zd, ← Int.mul_assoc]
          have p3 : yn * xd * (zn * wd) = yn * zn * (xd * wd) := by
            rw [Int.mul_assoc, Int.mul_left_comm xd zn wd, ← Int.mul_assoc]
          have p4 : yn * xd * (wn * zd) = yn * wn * (xd * zd) := by
            rw [Int.mul_assoc, Int.mul_left_comm xd wn zd, ← Int.mul_assoc]
          omega
        rw [h1]
        have hD : D1 = D2 := by
          calc xd * zd * (yd * wd)
              = xd * yd * (zd * wd) := by rw [Int.mul_assoc xd zd, Int.mul_left_comm zd yd wd, ← Int.mul_assoc xd yd]
            _ = xd * yd * (wd * zd) := by rw [Int.mul_comm zd wd]
            _ = xd * wd * (yd * zd) := by rw [Int.mul_assoc xd yd, Int.mul_left_comm yd wd zd, ← Int.mul_assoc xd wd]
        have hD3 : xd * yd * (zd * wd) = D1 := by
          rw [Int.mul_assoc xd yd, Int.mul_left_comm yd zd wd, ← Int.mul_assoc xd zd]
        rw [hD3, ← hD]
        have hL_d :
            ((xn * zn * (yd * wd) + yn * wn * (xd * zd)) * D1 -
             (xn * wn * (yd * zd) + yn * zn * (xd * wd)) * D1) * D1 =
            xn * zn * (yd * wd) * (D1 * D1) + yn * wn * (xd * zd) * (D1 * D1) -
            (xn * wn * (yd * zd) * (D1 * D1) + yn * zn * (xd * wd) * (D1 * D1)) := by
          rw [Int.sub_mul, Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul,
              Int.mul_assoc _ D1 D1, Int.mul_assoc _ D1 D1, Int.mul_assoc _ D1 D1, Int.mul_assoc _ D1 D1]
        have hR_d :
            (xn * zn * (yd * wd) + yn * wn * (xd * zd) -
             (xn * wn * (yd * zd) + yn * zn * (xd * wd))) * (D1 * D1) =
            xn * zn * (yd * wd) * (D1 * D1) + yn * wn * (xd * zd) * (D1 * D1) -
            (xn * wn * (yd * zd) * (D1 * D1) + yn * zn * (xd * wd) * (D1 * D1)) := by
          rw [Int.sub_mul, Int.add_mul, Int.add_mul]
        rw [hL_d, hR_d]
      have hcross :
          qEq (qAdd (qAdd (qMul (qOfInt rest.length) (qMul (f a) (g a)))
                          (sumQ (rest.map (fun x => qMul (f x) (g x)))))
                    (qSub qZero (qAdd (qMul (f a) (sumQ (rest.map g)))
                                      (qMul (g a) (sumQ (rest.map f))))))
              (sumQ (rest.map (fun b => qMul (qSub (f a) (f b)) (qSub (g a) (g b))))) := by
        have h0sub : ∀ u v : QRat, qEq (qAdd u (qSub qZero v)) (qSub u v) := by
          intro u v
          unfold qEq
          rw [qAdd_num, qAdd_den, qSub_num, qSub_den, qSub_num, qSub_den, qZero_num, qZero_den,
              Int.zero_mul, Int.mul_one, Int.one_mul, Int.zero_sub, Int.neg_mul, Int.sub_eq_add_neg]
        have hconst := qEq_symm (sumQ_const rest (qMul (f a) (g a)))
        have hm1 := sumQ_mul_left (f a) rest g
        have hm2 := sumQ_mul_left (g a) rest f
        have hadd1 := qEq_symm (sumQ_add rest (fun _ => qMul (f a) (g a)) (fun b => qMul (f b) (g b)))
        have hadd2 := qEq_symm (sumQ_add rest (fun b => qMul (f a) (g b)) (fun b => qMul (g a) (f b)))
        have hadd2' : qEq (sumQ (rest.map (fun b => qAdd (qMul (f a) (g b)) (qMul (g a) (f b)))))
                          (sumQ (rest.map (fun b => qAdd (qMul (f a) (g b)) (qMul (f b) (g a))))) :=
          sumQ_congr rest _ _ (fun b _ => qEq_add_congr (qEq_refl _) (qMul_comm (g a) (f b)))
        have hsub := qEq_symm (sumQ_sub rest
          (fun b => qAdd (qMul (f a) (g a)) (qMul (f b) (g b)))
          (fun b => qAdd (qMul (f a) (g b)) (qMul (f b) (g a))))
        have hfin := sumQ_congr rest _ _ (fun b _ => hpair (f a) (f b) (g a) (g b))
        exact qEq_trans (h0sub _ _)
          (qEq_trans (qEq_sub_congr
            (qEq_trans (qEq_add_congr hconst (qEq_refl _)) hadd1)
            (qEq_trans (qEq_add_congr hm1 hm2) (qEq_trans hadd2 hadd2')))
            (qEq_trans hsub hfin))
      have hl_eq : qEq (qSub (qMul (qOfInt (a :: rest).length)
                                   (sumQ ((a :: rest).map (fun x => qMul (f x) (g x)))))
                             (qMul (sumQ ((a :: rest).map f)) (sumQ ((a :: rest).map g))))
                       (qSub (qMul (qOfInt ((rest.length : Int) + 1))
                                   (qAdd (qMul (f a) (g a)) (sumQ (rest.map (fun x => qMul (f x) (g x))))))
                             (qMul (qAdd (f a) (sumQ (rest.map f))) (qAdd (g a) (sumQ (rest.map g))))) :=
        qEq_sub_congr (qEq_mul_congr hlen_q (qEq_refl _)) (qEq_refl _)
      exact qEq_trans hl_eq (qEq_trans hstep (qEq_add_congr ih hcross))

/-- **Theorem A.11 (Exact Correlated-Weight `Sigma^{1/2}` Overshoot Identity):**
    `Phi(Sigma^{1/2}) - Phi(I) = ∑_{i < j} (w_i^2 - w_j^2) * (sigma_i - sigma_j)`. -/
theorem phi_sigma_half_sub_identity_chebyshev (ws : List (PQ × PQ)) :
    qEq (qSub (Phi (withSigmaHalf ws)) (Phi (withIdentity ws))) (chebyshevResid ws) := by
  have hhalf : qEq (Phi (withSigmaHalf ws))
                   (qMul (qOfInt ws.length)
                         (sumQ (ws.map (fun p => qMul (PQ.sq p.1).toQ (PQ.sq p.2).toQ)))) := by
    unfold Phi E_W E_X withSigmaHalf
    rw [map_comp_eq, map_comp_eq]
    have hW : qEq (sumQ (ws.map (fun p => (PQ.mul (PQ.sq p.1) (PQ.sq p.2)).toQ)))
                  (sumQ (ws.map (fun p => qMul (PQ.sq p.1).toQ (PQ.sq p.2).toQ))) :=
      sumQ_congr ws _ _ (fun _ _ => qEq_refl _)
    have hX : qEq (sumQ (ws.map (fun p => (PQ.div (PQ.sq p.2) (PQ.sq p.2)).toQ)))
                  (qOfInt ws.length) := by
      have h1 : qEq (sumQ (ws.map (fun p => (PQ.div (PQ.sq p.2) (PQ.sq p.2)).toQ)))
                    (sumQ (ws.map (fun _ => qOne))) :=
        sumQ_congr ws _ _ (fun p _ => by
          unfold qEq
          rw [pq_toQ_num, pq_toQ_den, pq_div_num, pq_div_den, qOne_num, qOne_den,
              Int.mul_one, Int.one_mul, Int.mul_comm])
      exact qEq_trans h1 (qEq_trans (sumQ_const ws qOne) (qMul_one _))
    exact qEq_trans (qEq_mul_congr hW hX) (qMul_comm _ _)
  have hid : qEq (Phi (withIdentity ws))
                 (qMul (sumQ (ws.map (fun p => (PQ.sq p.1).toQ)))
                       (sumQ (ws.map (fun p => (PQ.sq p.2).toQ)))) := by
    unfold Phi E_W E_X withIdentity
    rw [map_comp_eq, map_comp_eq]
    refine qEq_mul_congr ?_ ?_
    · exact sumQ_congr ws _ _ (fun p _ => by
        unfold qEq; rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den,
                        pq_one_num, pq_one_den, Int.mul_one, Int.mul_one])
    · exact sumQ_congr ws _ _ (fun p _ => by
        unfold qEq; rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_div_num, pq_div_den,
                        pq_one_num, pq_one_den, Int.mul_one, Int.mul_one])
  have hcheb := qChebyshev_identity ws (fun p => (PQ.sq p.1).toQ) (fun p => (PQ.sq p.2).toQ)
  have hgo : qEq (qChebResid (fun p : PQ × PQ => (PQ.sq p.1).toQ) (fun p => (PQ.sq p.2).toQ) ws)
                 (chebyshevResid ws) := by
    clear hhalf hid hcheb
    induction ws with
    | nil => exact qEq_refl qZero
    | cons _ _ ih => exact qEq_add_congr ih (qEq_refl _)
  exact qEq_trans (qEq_sub_congr hhalf hid) (qEq_trans hcheb hgo)

private theorem chebyshevResid_nonneg (ws : List (PQ × PQ))
    (hco : ∀ p1 ∈ ws, ∀ p2 ∈ ws, qNonneg (chebyshevPair p1 p2)) :
    qNonneg (chebyshevResid ws) := by
  induction ws with
  | nil => exact Int.le_refl 0
  | cons b tl ihr =>
      exact qNonneg_add
        (ihr (fun p1 h1 p2 h2 => hco p1 (List.mem_cons_of_mem b h1) p2 (List.mem_cons_of_mem b h2)))
        (sumQ_nonneg _ (by
          intro x hx
          rcases List.mem_map.mp hx with ⟨p, hp, rfl⟩
          exact hco b List.mem_cons_self p (List.mem_cons_of_mem b hp)))

private theorem chebyshevResid_pos_of_comonotone (ws : List (PQ × PQ))
    (hco : ∀ p1 ∈ ws, ∀ p2 ∈ ws, qNonneg (chebyshevPair p1 p2))
    (hstr : ∃ p1 ∈ ws, ∃ p2 ∈ ws, qPos (chebyshevPair p1 p2)) :
    qPos (chebyshevResid ws) := by
  have hsymm_pair : ∀ p1 p2 : PQ × PQ, qEq (chebyshevPair p1 p2) (chebyshevPair p2 p1) := by
    intro p1 p2
    unfold chebyshevPair qEq
    rw [qMul_num, qMul_den, qMul_num, qMul_den,
        qSub_num, qSub_den, qSub_num, qSub_den, qSub_num, qSub_den, qSub_num, qSub_den,
        pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den]
    have ha : (PQ.sq p1.1).num * (PQ.sq p2.1).den - (PQ.sq p2.1).num * (PQ.sq p1.1).den =
              -((PQ.sq p2.1).num * (PQ.sq p1.1).den - (PQ.sq p1.1).num * (PQ.sq p2.1).den) := by omega
    have hb : (PQ.sq p1.2).num * (PQ.sq p2.2).den - (PQ.sq p2.2).num * (PQ.sq p1.2).den =
              -((PQ.sq p2.2).num * (PQ.sq p1.2).den - (PQ.sq p1.2).num * (PQ.sq p2.2).den) := by omega
    rw [ha, hb, Int.neg_mul_neg,
        Int.mul_comm (PQ.sq p1.1).den (PQ.sq p2.1).den, Int.mul_comm (PQ.sq p1.2).den (PQ.sq p2.2).den]
  have hdiag : ∀ p : PQ × PQ, ¬ qPos (chebyshevPair p p) := by
    intro p
    unfold chebyshevPair qPos
    rw [qMul_num, qSub_num, pq_toQ_num, pq_toQ_den]
    have h0 : (PQ.sq p.1).num * (PQ.sq p.1).den - (PQ.sq p.1).num * (PQ.sq p.1).den = 0 := by omega
    rw [h0, Int.zero_mul]
    omega
  induction ws with
  | nil =>
      rcases hstr with ⟨_, h1, _⟩
      cases h1
  | cons a rest ih =>
      unfold chebyshevResid
      have hco_r : ∀ p1 ∈ rest, ∀ p2 ∈ rest, qNonneg (chebyshevPair p1 p2) :=
        fun p1 h1 p2 h2 => hco p1 (List.mem_cons_of_mem a h1) p2 (List.mem_cons_of_mem a h2)
      have hnn_map : ∀ x ∈ rest.map (chebyshevPair a), qNonneg x := by
        intro x hx
        rcases List.mem_map.mp hx with ⟨p, hp, rfl⟩
        exact hco a List.mem_cons_self p (List.mem_cons_of_mem a hp)
      have hnn_sum : qNonneg (sumQ (rest.map (chebyshevPair a))) := sumQ_nonneg _ hnn_map
      have hnn_res : qNonneg (chebyshevResid rest) := chebyshevResid_nonneg rest hco_r
      rcases hstr with ⟨p1, hp1, p2, hp2, hpos⟩
      cases hp1 with
      | head =>
          cases hp2 with
          | head => exact absurd hpos (hdiag a)
          | tail _ hm2 =>
              exact qPos_add_of_nonneg_pos hnn_res
                (sumQ_pos_of_nonneg_exists_pos _ hnn_map
                  ⟨chebyshevPair a p2, List.mem_map.mpr ⟨p2, hm2, rfl⟩, hpos⟩)
      | tail _ hm1 =>
          cases hp2 with
          | head =>
              have hpos' : qPos (chebyshevPair a p1) := qPos_congr (hsymm_pair p1 a) hpos
              exact qPos_add_of_nonneg_pos hnn_res
                (sumQ_pos_of_nonneg_exists_pos _ hnn_map
                  ⟨chebyshevPair a p1, List.mem_map.mpr ⟨p1, hm1, rfl⟩, hpos'⟩)
          | tail _ hm2 =>
              exact qPos_add_of_pos_nonneg (ih hco_r ⟨p1, hm1, p2, hm2, hpos⟩) hnn_sum

/-- **Theorem A.12 (Strict `Sigma^{1/2}` Overshoot Degradation Under Positively Correlated Weights):**
    Whenever `w_i^2` and `sigma_i` are comonotone with at least one strict pair,
    `Phi(Sigma^{1/2}) > Phi(I)` STRICTLY (full whitening strictly degrades MSE vs Identity!). -/
theorem phi_sigma_half_gt_identity_of_comonotone (ws : List (PQ × PQ))
    (hco : ∀ p1 ∈ ws, ∀ p2 ∈ ws, qNonneg (chebyshevPair p1 p2))
    (hstr : ∃ p1 ∈ ws, ∃ p2 ∈ ws, qPos (chebyshevPair p1 p2)) :
    qLt (Phi (withIdentity ws)) (Phi (withSigmaHalf ws)) := by
  rw [qLt_iff_sub_pos]
  exact qPos_congr (qEq_symm (phi_sigma_half_sub_identity_chebyshev ws))
    (chebyshevResid_pos_of_comonotone ws hco hstr)

/-- **Theorem A.13 (`Sigma^{1/2}` vs `Sigma^{1/4}` Chebyshev Gap):**
    `Phi(Sigma^{1/2}) - Phi(Sigma^{1/4}) = ∑_{i < j} (w_i^2 s_i - w_j^2 s_j) * (s_i - s_j)`. -/
theorem phi_sigma_half_sub_sigma_quarter_chebyshev (ws : List (PQ × PQ)) :
    qEq (qSub (Phi (withSigmaHalf ws)) (Phi (withSigmaQuarter ws)))
        (qChebResid (fun p : PQ × PQ => (PQ.mul (PQ.sq p.1) p.2).toQ) (fun p => p.2.toQ) ws) := by
  have hhalf : qEq (Phi (withSigmaHalf ws))
                   (qMul (qOfInt ws.length)
                         (sumQ (ws.map (fun p => qMul (PQ.mul (PQ.sq p.1) p.2).toQ p.2.toQ)))) := by
    unfold Phi E_W E_X withSigmaHalf
    rw [map_comp_eq, map_comp_eq]
    have hW : qEq (sumQ (ws.map (fun p => (PQ.mul (PQ.sq p.1) (PQ.sq p.2)).toQ)))
                  (sumQ (ws.map (fun p => qMul (PQ.mul (PQ.sq p.1) p.2).toQ p.2.toQ))) :=
      sumQ_congr ws _ _ (fun p _ => by
        unfold qEq
        rw [pq_toQ_num, pq_toQ_den, qMul_num, qMul_den, pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
            pq_mul_num, pq_mul_den, pq_mul_num, pq_mul_den, pq_sq_num, pq_sq_den, pq_sq_num, pq_sq_den,
            Int.mul_assoc (p.1.num * p.1.num) p.2.num p.2.num,
            Int.mul_assoc (p.1.den * p.1.den) p.2.den p.2.den])
    have hX : qEq (sumQ (ws.map (fun p => (PQ.div (PQ.sq p.2) (PQ.sq p.2)).toQ)))
                  (qOfInt ws.length) := by
      have h1 : qEq (sumQ (ws.map (fun p => (PQ.div (PQ.sq p.2) (PQ.sq p.2)).toQ)))
                    (sumQ (ws.map (fun _ => qOne))) :=
        sumQ_congr ws _ _ (fun p _ => by
          unfold qEq
          rw [pq_toQ_num, pq_toQ_den, pq_div_num, pq_div_den, qOne_num, qOne_den,
              Int.mul_one, Int.one_mul, Int.mul_comm])
      exact qEq_trans h1 (qEq_trans (sumQ_const ws qOne) (qMul_one _))
    exact qEq_trans (qEq_mul_congr hW hX) (qMul_comm _ _)
  have hqtr : qEq (Phi (withSigmaQuarter ws))
                  (qMul (sumQ (ws.map (fun p => (PQ.mul (PQ.sq p.1) p.2).toQ)))
                        (sumQ (ws.map (fun p => p.2.toQ)))) := by
    unfold Phi E_W E_X withSigmaQuarter
    rw [map_comp_eq, map_comp_eq]
    refine qEq_mul_congr (qEq_refl _) ?_
    exact sumQ_congr ws _ _ (fun p _ => by
      unfold qEq
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_div_num, pq_div_den, pq_sq_num, pq_sq_den]
      rw [Int.mul_assoc, Int.mul_assoc, Int.mul_comm p.2.num (p.2.den * p.2.den), Int.mul_assoc])
  exact qEq_trans (qEq_sub_congr hhalf hqtr)
    (qChebyshev_identity ws (fun p => (PQ.mul (PQ.sq p.1) p.2).toQ) (fun p => p.2.toQ))

def corrWitnessList : List (PQ × PQ) :=
  [(PQ.ofPosInt 1 (by omega), PQ.ofPosInt 1 (by omega)),
   (PQ.ofPosInt 2 (by omega), PQ.ofPosInt 10 (by omega))]

/-- **Theorem A.14 (Concrete 4-Way Correlated-Weight Separation Witness):**
    For `w = [1, 2], s = [1, 10]` (`sigma = [1, 100]`):
    `Phi(D^*) = 441 < Phi(Sigma^{1/4}) = 451 < Phi(I) = 505 < Phi(Sigma^{1/2}) = 802`. -/
theorem witness_correlated_four_way_chain :
    qEq (Phi (withOptWeightAware corrWitnessList)) (qOfInt 441) ∧
    qEq (Phi (withSigmaQuarter corrWitnessList)) (qOfInt 451) ∧
    qEq (Phi (withIdentity corrWitnessList)) (qOfInt 505) ∧
    qEq (Phi (withSigmaHalf corrWitnessList)) (qOfInt 802) ∧
    qLt (Phi (withOptWeightAware corrWitnessList)) (Phi (withSigmaQuarter corrWitnessList)) ∧
    qLt (Phi (withSigmaQuarter corrWitnessList)) (Phi (withIdentity corrWitnessList)) ∧
    qLt (Phi (withIdentity corrWitnessList)) (Phi (withSigmaHalf corrWitnessList)) := by
  unfold qEq qLt
  decide

/-! ## Section 4: Part A.3 — Exact Optimal Exponent `alpha^* = 1/4` Uniqueness, Symmetry & Strict Unimodality -/

/-- Power-family channels for rational exponent `alpha = 1/4 + e / (4 * m)` (`m > 0`, `e : Int`):
    `sigma_i = t_i^{2m}`, `s_i = t_i^m`, `u_i = d_i^2 = t_i^{m + e}`.
    Every rational `alpha = p / q` is represented with `m = q`, `e = 4 * p - q` (`e = 0 ↔ alpha = 1/4`). -/
def powerChannels (ts : List PQ) (m : Nat) (e : Int) : List Channel :=
  ts.map (fun t => Channel.mk PQ.one (PQ.npow t m) (PQ.zpow t ((m : Int) + e)))

def PhiPow (ts : List PQ) (m : Nat) (e : Int) : QRat :=
  Phi (powerChannels ts m e)

private theorem pq_zpow_nonneg (t : PQ) (k : Int) (hk : 0 ≤ k) :
    PQ.zpow t k = PQ.npow t k.toNat :=
  ite_of_true hk _ _

private theorem pq_zpow_neg (t : PQ) (k : Int) (hk : k < 0) :
    PQ.zpow t k = PQ.inv (PQ.npow t (-k).toNat) :=
  ite_of_false (by omega) _ _

private theorem pq_zpow_mul_add (t : PQ) (a b : Int) :
    qEq (PQ.mul (PQ.zpow t a) (PQ.zpow t b)).toQ (PQ.zpow t (a + b)).toQ := by
  have hnpow_eq : ∀ p q : Nat, qEq (PQ.mul (PQ.npow t p) (PQ.npow t q)).toQ (PQ.npow t (p + q)).toQ := by
    intro p q
    unfold qEq
    rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den,
        pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den,
        intPow_add, intPow_add]
  have hcancel_inv : ∀ p q : Nat,
      qEq (PQ.mul (PQ.npow t p) (PQ.inv (PQ.npow t q))).toQ
          (if q ≤ p then (PQ.npow t (p - q)).toQ else (PQ.inv (PQ.npow t (q - p))).toQ) := by
    intro p q
    by_cases hqp : q ≤ p
    · rw [ite_of_true hqp]
      unfold qEq
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den,
          pq_inv_num, pq_inv_den, pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den,
          pq_npow_num, pq_npow_den]
      have h1 : intPow t.num p = intPow t.num (p - q) * intPow t.num q := by
        rw [← intPow_add, Nat.sub_add_cancel hqp]
      have h2 : intPow t.den p = intPow t.den (p - q) * intPow t.den q := by
        rw [← intPow_add, Nat.sub_add_cancel hqp]
      rw [h1, h2]
      let xn := intPow t.num (p - q)
      let xd := intPow t.den (p - q)
      let yn := intPow t.num q
      let yd := intPow t.den q
      change xn * yn * yd * xd = xn * (xd * yd * yn)
      calc xn * yn * yd * xd = (xn * xd) * (yn * yd) := by
              rw [Int.mul_assoc (xn * yn) yd xd, Int.mul_comm yd xd, Int.mul_assoc xn yn,
                  Int.mul_left_comm yn xd yd, ← Int.mul_assoc xn xd]
        _ = xn * (xd * yd * yn) := by
              rw [Int.mul_assoc xn xd, Int.mul_assoc xd yd yn, Int.mul_comm yn yd]
    · rw [ite_of_false hqp]
      unfold qEq
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den,
          pq_inv_num, pq_inv_den, pq_inv_num, pq_inv_den, pq_npow_num, pq_npow_den,
          pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den]
      have hpq : p ≤ q := by omega
      have h1 : intPow t.num q = intPow t.num (q - p) * intPow t.num p := by
        rw [← intPow_add, Nat.sub_add_cancel hpq]
      have h2 : intPow t.den q = intPow t.den (q - p) * intPow t.den p := by
        rw [← intPow_add, Nat.sub_add_cancel hpq]
      rw [h1, h2]
      let xn := intPow t.num p
      let xd := intPow t.den p
      let un := intPow t.num (q - p)
      let ud := intPow t.den (q - p)
      change xn * (ud * xd) * un = ud * (xd * (un * xn))
      calc xn * (ud * xd) * un = (ud * un) * (xn * xd) := by
              rw [Int.mul_left_comm xn ud xd, Int.mul_assoc ud (xn * xd) un,
                  Int.mul_comm (xn * xd) un, ← Int.mul_assoc ud un]
        _ = ud * (xd * (un * xn)) := by
              rw [Int.mul_assoc ud un, Int.mul_left_comm un xn xd]
              congr 1
              rw [Int.mul_left_comm xn un xd, Int.mul_comm xn xd, Int.mul_left_comm un xd xn]
  by_cases ha : 0 ≤ a
  · by_cases hb : 0 ≤ b
    · have hab : 0 ≤ a + b := by omega
      rw [pq_zpow_nonneg t a ha, pq_zpow_nonneg t b hb, pq_zpow_nonneg t (a + b) hab]
      have hnat : a.toNat + b.toNat = (a + b).toNat := by omega
      rw [← hnat]
      exact hnpow_eq a.toNat b.toNat
    · have hbn : b < 0 := by omega
      rw [pq_zpow_nonneg t a ha, pq_zpow_neg t b hbn]
      have hc := hcancel_inv a.toNat (-b).toNat
      by_cases hab : 0 ≤ a + b
      · have hle : (-b).toNat ≤ a.toNat := by omega
        have hsub : a.toNat - (-b).toNat = (a + b).toNat := by omega
        rw [ite_of_true hle, hsub] at hc
        rw [pq_zpow_nonneg t (a + b) hab]
        exact hc
      · have hgt : ¬ ((-b).toNat ≤ a.toNat) := by omega
        have hsub : (-b).toNat - a.toNat = (-(a + b)).toNat := by omega
        rw [ite_of_false hgt, hsub] at hc
        rw [pq_zpow_neg t (a + b) (by omega)]
        exact hc
  · have han : a < 0 := by omega
    by_cases hb : 0 ≤ b
    · rw [pq_zpow_neg t a han, pq_zpow_nonneg t b hb]
      have hcomm : qEq (PQ.mul (PQ.inv (PQ.npow t (-a).toNat)) (PQ.npow t b.toNat)).toQ
                       (PQ.mul (PQ.npow t b.toNat) (PQ.inv (PQ.npow t (-a).toNat))).toQ := by
        unfold qEq
        rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den, pq_mul_num, pq_mul_den,
            Int.mul_comm (PQ.inv _).num, Int.mul_comm (PQ.inv _).den]
      have hc := hcancel_inv b.toNat (-a).toNat
      by_cases hab : 0 ≤ a + b
      · have hle : (-a).toNat ≤ b.toNat := by omega
        have hsub : b.toNat - (-a).toNat = (a + b).toNat := by omega
        rw [ite_of_true hle, hsub] at hc
        rw [pq_zpow_nonneg t (a + b) hab]
        exact qEq_trans hcomm hc
      · have hgt : ¬ ((-a).toNat ≤ b.toNat) := by omega
        have hsub : (-a).toNat - b.toNat = (-(a + b)).toNat := by omega
        rw [ite_of_false hgt, hsub] at hc
        rw [pq_zpow_neg t (a + b) (by omega)]
        exact qEq_trans hcomm hc
    · have hbn : b < 0 := by omega
      have habn : a + b < 0 := by omega
      rw [pq_zpow_neg t a han, pq_zpow_neg t b hbn, pq_zpow_neg t (a + b) habn]
      have hnat : (-a).toNat + (-b).toNat = (-(a + b)).toNat := by omega
      rw [← hnat]
      unfold qEq
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den,
          pq_inv_num, pq_inv_den, pq_inv_num, pq_inv_den, pq_inv_num, pq_inv_den,
          pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den,
          intPow_add, intPow_add]

private theorem pq_zpow_div_eq (t : PQ) (a b : Int) :
    qEq (PQ.div (PQ.zpow t a) (PQ.zpow t b)).toQ (PQ.zpow t (a - b)).toQ := by
  have hinv : qEq (PQ.inv (PQ.zpow t b)).toQ (PQ.zpow t (-b)).toQ := by
    by_cases hb : 0 < b
    · rw [pq_zpow_nonneg t b (by omega), pq_zpow_neg t (-b) (by omega)]
      have heq : (- -b).toNat = b.toNat := by omega
      rw [heq]; exact qEq_refl _
    · by_cases hb0 : b = 0
      · rw [hb0]; unfold qEq
        rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_inv_num, pq_inv_den]
        rfl
      · have hbn : b < 0 := by omega
        rw [pq_zpow_neg t b hbn, pq_zpow_nonneg t (-b) (by omega)]
        exact qEq_refl _
  have h1 : qEq (PQ.div (PQ.zpow t a) (PQ.zpow t b)).toQ
                (PQ.mul (PQ.zpow t a) (PQ.zpow t (-b))).toQ := by
    rw [pq_div_toQ_eq, pq_mul_toQ_eq]
    exact qEq_mul_congr (qEq_refl (PQ.zpow t a).toQ) hinv
  have h2 := pq_zpow_mul_add t a (-b)
  have heq : a + -b = a - b := by omega
  rw [heq] at h2
  exact qEq_trans h1 h2

private theorem E_W_power_eq (ts : List PQ) (m : Nat) (e : Int) :
    qEq (E_W (powerChannels ts m e))
        (sumQ (ts.map (fun t => (PQ.zpow t ((m : Int) + e)).toQ))) := by
  unfold E_W powerChannels
  rw [map_comp_eq]
  apply sumQ_congr
  intro t _
  unfold qEq
  rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den,
      pq_sq_num, pq_sq_den, pq_one_num, pq_one_den, Int.one_mul, Int.one_mul, Int.one_mul]

private theorem E_X_power_eq (ts : List PQ) (m : Nat) (e : Int) :
    qEq (E_X (powerChannels ts m e))
        (sumQ (ts.map (fun t => (PQ.zpow t ((m : Int) - e)).toQ))) := by
  unfold E_X powerChannels
  rw [map_comp_eq]
  apply sumQ_congr
  intro t _
  have hsq : qEq (PQ.sq (PQ.npow t m)).toQ (PQ.zpow t (2 * (m : Int))).toQ := by
    have hnn : 0 ≤ 2 * (m : Int) := by omega
    rw [pq_zpow_nonneg t (2 * (m : Int)) hnn]
    have hm2 : (2 * (m : Int)).toNat = m + m := by omega
    rw [hm2]
    unfold qEq
    rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_sq_num, pq_sq_den,
        pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den, intPow_add, intPow_add]
  have h1 : qEq (PQ.div (PQ.sq (PQ.npow t m)) (PQ.zpow t ((m : Int) + e))).toQ
                (PQ.div (PQ.zpow t (2 * (m : Int))) (PQ.zpow t ((m : Int) + e))).toQ := by
    rw [pq_div_toQ_eq, pq_div_toQ_eq]
    exact qEq_mul_congr hsq (qEq_refl _)
  have h2 := pq_zpow_div_eq t (2 * (m : Int)) ((m : Int) + e)
  have hsub : 2 * (m : Int) - ((m : Int) + e) = (m : Int) - e := by omega
  rw [hsub] at h2
  exact qEq_trans h1 h2

/-- **Theorem A.15 (Exact Reflection Symmetry Around `alpha = 1/4`):**
    `Phi(1/4 - delta) = Phi(1/4 + delta)` IDENTICALLY for ALL rational shifts `e` and spectra `ts`! -/
theorem phiPow_symm (ts : List PQ) (m : Nat) (e : Int) :
    qEq (PhiPow ts m (-e)) (PhiPow ts m e) := by
  unfold PhiPow Phi
  have h1 := E_W_power_eq ts m (-e)
  have h2 := E_X_power_eq ts m (-e)
  have h3 := E_W_power_eq ts m e
  have h4 := E_X_power_eq ts m e
  have ha : (m : Int) + -e = (m : Int) - e := by omega
  have hb : (m : Int) - -e = (m : Int) + e := by omega
  rw [ha] at h1
  rw [hb] at h2
  exact qEq_trans (qEq_mul_congr h1 h2)
    (qEq_trans (qMul_comm _ _) (qEq_symm (qEq_mul_congr h3 h4)))

/-- **Theorem A.16 (`Phi(1/2) = Phi(0)` Corollary of Symmetry):** -/
theorem phiPow_half_eq_zero (ts : List PQ) (m : Nat) :
    qEq (PhiPow ts m (m : Int)) (PhiPow ts m (-(m : Int))) :=
  qEq_symm (phiPow_symm ts m (m : Int))

/-- Helper: for positive rationals `a ≠ b`, `(a / b)^k = 1 ↔ k = 0`. -/
private theorem pq_npow_eq_iff_zero {a b : PQ} (hneq : ¬ qEq a.toQ b.toQ) (k : Nat) :
    qEq (PQ.npow a k).toQ (PQ.npow b k).toQ ↔ k = 0 := by
  constructor
  · intro heq
    by_cases hk : k = 0
    · exact hk
    · have hkpos : 0 < k := by omega
      unfold qEq at hneq heq
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den] at hneq
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_npow_num, pq_npow_den,
          pq_npow_num, pq_npow_den] at heq
      have hpow_eq : intPow (a.num * b.den) k = intPow (b.num * a.den) k := by
        rw [intPow_mul_base, intPow_mul_base, heq]
      by_cases hlt : a.num * b.den < b.num * a.den
      · have hp := intPow_lt_of_lt_pos (Int.mul_pos a.num_pos b.den_pos) hlt k hkpos
        omega
      · have hgt : b.num * a.den < a.num * b.den := by omega
        have hp := intPow_lt_of_lt_pos (Int.mul_pos b.num_pos a.den_pos) hgt k hkpos
        omega
  · intro hk
    rw [hk]
    exact qEq_refl _

/-- **Theorem A.17 (Global Uniqueness of `alpha^* = 1/4` Across ALL Rational Exponents):**
    For ANY non-constant spectrum `ts`, `PhiPow ts m e = minBound ↔ e = 0` (`alpha = 1/4`)! -/
theorem phiPow_unique_quarter_iff (ts : List PQ) (m : Nat) (e : Int)
    (hnc : ∃ t1 ∈ ts, ∃ t2 ∈ ts, ¬ qEq t1.toQ t2.toQ) :
    qEq (PhiPow ts m e) (minBound (powerChannels ts m 0)) ↔ e = 0 := by
  have hmb : qEq (minBound (powerChannels ts m e)) (minBound (powerChannels ts m 0)) := by
    unfold minBound minRoot powerChannels
    rw [map_comp_eq, map_comp_eq]
    exact qEq_refl _
  constructor
  · intro heq
    have hpeq : qEq (Phi (powerChannels ts m e)) (minBound (powerChannels ts m e)) :=
      qEq_trans heq (qEq_symm hmb)
    have hall := (phi_eq_minBound_iff _).mp hpeq
    rcases hnc with ⟨t1, ht1, t2, ht2, hneq⟩
    have hc1 : Channel.mk PQ.one (PQ.npow t1 m) (PQ.zpow t1 ((m : Int) + e)) ∈ powerChannels ts m e :=
      List.mem_map.mpr ⟨t1, ht1, rfl⟩
    have hc2 : Channel.mk PQ.one (PQ.npow t2 m) (PQ.zpow t2 ((m : Int) + e)) ∈ powerChannels ts m e :=
      List.mem_map.mpr ⟨t2, ht2, rfl⟩
    have hprop := hall _ hc1 _ hc2
    have hte : qEq (PQ.zpow t1 e).toQ (PQ.zpow t2 e).toQ := by
      have hp1 : qEq (PQ.mul (PQ.npow t2 m) (PQ.zpow t1 ((m : Int) + e))).toQ
                     (PQ.mul (PQ.npow t1 m) (PQ.zpow t2 ((m : Int) + e))).toQ := by
        unfold isProportional qEq at hprop
        rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
            pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den,
            pq_mul_num, pq_mul_num, pq_mul_den, pq_mul_den,
            pq_one_num, pq_one_den, Int.one_mul, Int.one_mul, Int.one_mul, Int.one_mul] at hprop
        unfold qEq
        rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den, pq_mul_num, pq_mul_den]
        exact hprop
      have hm1 : qEq (PQ.zpow t1 ((m : Int) + e)).toQ
                     (PQ.mul (PQ.npow t1 m) (PQ.zpow t1 e)).toQ := by
        have hnn : 0 ≤ (m : Int) := by omega
        have h := qEq_symm (pq_zpow_mul_add t1 (m : Int) e)
        rw [pq_zpow_nonneg t1 (m : Int) hnn] at h
        have hmn : (m : Int).toNat = m := by omega
        rw [hmn] at h
        exact h
      have hm2 : qEq (PQ.zpow t2 ((m : Int) + e)).toQ
                     (PQ.mul (PQ.npow t2 m) (PQ.zpow t2 e)).toQ := by
        have hnn : 0 ≤ (m : Int) := by omega
        have h := qEq_symm (pq_zpow_mul_add t2 (m : Int) e)
        rw [pq_zpow_nonneg t2 (m : Int) hnn] at h
        have hmn : (m : Int).toNat = m := by omega
        rw [hmn] at h
        exact h
      have hmul : qEq (qMul (PQ.mul (PQ.npow t2 m) (PQ.npow t1 m)).toQ (PQ.zpow t1 e).toQ)
                      (qMul (PQ.mul (PQ.npow t2 m) (PQ.npow t1 m)).toQ (PQ.zpow t2 e).toQ) := by
        have l1 : qEq (qMul (PQ.mul (PQ.npow t2 m) (PQ.npow t1 m)).toQ (PQ.zpow t1 e).toQ)
                      (PQ.mul (PQ.npow t2 m) (PQ.zpow t1 ((m : Int) + e))).toQ := by
          rw [pq_mul_toQ_eq, pq_mul_toQ_eq]
          refine qEq_trans (qMul_assoc _ _ _) ?_
          apply qEq_mul_congr (qEq_refl _)
          rw [← pq_mul_toQ_eq]
          exact qEq_symm hm1
        have r1 : qEq (PQ.mul (PQ.npow t1 m) (PQ.zpow t2 ((m : Int) + e))).toQ
                      (qMul (PQ.mul (PQ.npow t2 m) (PQ.npow t1 m)).toQ (PQ.zpow t2 e).toQ) := by
          rw [pq_mul_toQ_eq, pq_mul_toQ_eq]
          refine qEq_trans (qEq_mul_congr (qEq_refl _) hm2) ?_
          rw [pq_mul_toQ_eq]
          exact qEq_trans (qEq_symm (qMul_assoc _ _ _))
            (qEq_mul_congr (qMul_comm _ _) (qEq_refl _))
        exact qEq_trans l1 (qEq_trans hp1 r1)
      let C := PQ.mul (PQ.npow t2 m) (PQ.npow t1 m)
      unfold qEq at hmul ⊢
      rw [qMul_num, qMul_den, qMul_num, qMul_den, pq_toQ_num, pq_toQ_den,
          pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den] at hmul
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den]
      have hcn : 0 < C.num * C.den := Int.mul_pos C.num_pos C.den_pos
      have hcancel : (PQ.zpow t1 e).num * (PQ.zpow t2 e).den * (C.num * C.den) =
                     (PQ.zpow t2 e).num * (PQ.zpow t1 e).den * (C.num * C.den) := by
        calc (PQ.zpow t1 e).num * (PQ.zpow t2 e).den * (C.num * C.den)
            = C.num * (PQ.zpow t1 e).num * (C.den * (PQ.zpow t2 e).den) := by
                rw [Int.mul_assoc, Int.mul_left_comm (PQ.zpow t2 e).den C.num C.den,
                    ← Int.mul_assoc, Int.mul_comm (PQ.zpow t1 e).num C.num,
                    Int.mul_comm (PQ.zpow t2 e).den C.den]
          _ = C.num * (PQ.zpow t2 e).num * (C.den * (PQ.zpow t1 e).den) := hmul
          _ = (PQ.zpow t2 e).num * (PQ.zpow t1 e).den * (C.num * C.den) := by
                rw [Int.mul_comm C.num, Int.mul_comm C.den, Int.mul_assoc,
                    Int.mul_left_comm C.num (PQ.zpow t1 e).den C.den, ← Int.mul_assoc]
      exact mul_cancel_right_pos hcn hcancel
    by_cases he : 0 ≤ e
    · rw [pq_zpow_nonneg t1 e he, pq_zpow_nonneg t2 e he] at hte
      have hz := (pq_npow_eq_iff_zero hneq e.toNat).mp hte
      omega
    · have hen : e < 0 := by omega
      rw [pq_zpow_neg t1 e hen, pq_zpow_neg t2 e hen] at hte
      have hte' : qEq (PQ.npow t1 (-e).toNat).toQ (PQ.npow t2 (-e).toNat).toQ := by
        unfold qEq at hte ⊢
        rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_inv_num, pq_inv_den,
            pq_inv_num, pq_inv_den] at hte
        rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den]
        rw [Int.mul_comm, ← hte, Int.mul_comm]
      have hz := (pq_npow_eq_iff_zero hneq (-e).toNat).mp hte'
      omega
  · intro he0
    rw [he0]
    have hatt := phi_attained_at_sigma_quarter_isotropic (ts.map (fun t => PQ.npow t m)) PQ.one
    have hcongr : qEq (PhiPow ts m 0)
                      (Phi (isoQuarterChannels (ts.map (fun t => PQ.npow t m)) PQ.one)) := by
      unfold PhiPow Phi E_W E_X powerChannels isoQuarterChannels
      rw [map_comp_eq, map_comp_eq, map_comp_eq, map_comp_eq, map_comp_eq, map_comp_eq]
      have hzm : ∀ t : PQ, PQ.zpow t ((m : Int) + 0) = PQ.npow t m := by
        intro t
        have hnn : 0 ≤ (m : Int) + 0 := by omega
        rw [pq_zpow_nonneg t _ hnn]
        have heq : ((m : Int) + 0).toNat = m := by omega
        rw [heq]
      refine qEq_mul_congr ?_ ?_
      · apply sumQ_congr; intro t _
        rw [hzm t]
        unfold qEq
        rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
            pq_mul_num, pq_mul_den, pq_mul_num, pq_mul_den, pq_mul_num, pq_mul_den,
            pq_sq_num, pq_sq_den, pq_one_num, pq_one_den,
            Int.one_mul, Int.one_mul, Int.one_mul, Int.one_mul, Int.one_mul]
      · apply sumQ_congr; intro t _
        rw [hzm t]
        unfold qEq
        rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
            pq_div_num, pq_div_den, pq_div_num, pq_div_den, pq_mul_num, pq_mul_den,
            pq_one_num, pq_one_den, Int.one_mul, Int.one_mul]
    have hmb2 : qEq (minBound (isoQuarterChannels (ts.map (fun t => PQ.npow t m)) PQ.one))
                    (minBound (powerChannels ts m 0)) := by
      unfold minBound minRoot isoQuarterChannels powerChannels
      rw [map_comp_eq, map_comp_eq, map_comp_eq]
      exact qEq_refl _
    exact qEq_trans hcongr (qEq_trans hatt hmb2)

/-- Pairwise symmetric cosh-like term `t1^m * t2^m * ((t1/t2)^k + (t2/t1)^k)` for `k : Nat`. -/
def symPowPair (m k : Nat) (t1 t2 : PQ) : QRat :=
  qAdd (PQ.mul (PQ.npow t1 (m + k)) (PQ.zpow t2 ((m : Int) - (k : Int)))).toQ
       (PQ.mul (PQ.npow t2 (m + k)) (PQ.zpow t1 ((m : Int) - (k : Int)))).toQ

private theorem qMul_sub (c a b : QRat) : qEq (qSub (qMul c a) (qMul c b)) (qMul c (qSub a b)) := by
  unfold qEq
  rw [qSub_num, qSub_den, qMul_num, qMul_den, qMul_num, qMul_den, qMul_num, qMul_den,
      qSub_num, qSub_den, Int.mul_sub, Int.sub_mul, Int.sub_mul]
  have e1 : c.num * a.num * (c.den * b.den) * (c.den * (a.den * b.den)) =
            c.num * (a.num * b.den) * (c.den * a.den * (c.den * b.den)) := by
    calc c.num * a.num * (c.den * b.den) * (c.den * (a.den * b.den))
        = (c.num * (a.num * b.den)) * (c.den * (c.den * (a.den * b.den))) := by
            rw [Int.mul_assoc c.num a.num, Int.mul_left_comm a.num c.den b.den,
                ← Int.mul_assoc c.num c.den, Int.mul_comm c.num c.den,
                Int.mul_assoc c.den c.num, Int.mul_assoc c.den (c.num * (a.num * b.den)),
                Int.mul_left_comm c.den (c.num * (a.num * b.den))]
      _ = c.num * (a.num * b.den) * (c.den * a.den * (c.den * b.den)) := by
            congr 1
            rw [Int.mul_assoc c.den a.den, Int.mul_left_comm a.den c.den b.den,
                ← Int.mul_assoc c.den c.den, Int.mul_assoc c.den c.den]
  have e2 : c.num * b.num * (c.den * a.den) * (c.den * (a.den * b.den)) =
            c.num * (b.num * a.den) * (c.den * a.den * (c.den * b.den)) := by
    calc c.num * b.num * (c.den * a.den) * (c.den * (a.den * b.den))
        = (c.num * (b.num * a.den)) * (c.den * (c.den * (a.den * b.den))) := by
            rw [Int.mul_assoc c.num b.num, Int.mul_left_comm b.num c.den a.den,
                ← Int.mul_assoc c.num c.den, Int.mul_comm c.num c.den,
                Int.mul_assoc c.den c.num, Int.mul_assoc c.den (c.num * (b.num * a.den)),
                Int.mul_left_comm c.den (c.num * (b.num * a.den))]
      _ = c.num * (b.num * a.den) * (c.den * a.den * (c.den * b.den)) := by
            congr 1
            rw [Int.mul_assoc c.den a.den, Int.mul_left_comm a.den c.den b.den,
                ← Int.mul_assoc c.den c.den, Int.mul_assoc c.den c.den]
  omega

private theorem qCosh_diff (u v : PQ) :
    qEq (qSub (qAdd v.toQ (PQ.inv v).toQ) (qAdd u.toQ (PQ.inv u).toQ))
        (qMul (qSub v.toQ u.toQ)
              (qMul (qSub (PQ.mul u v).toQ qOne) (PQ.inv (PQ.mul u v)).toQ)) := by
  unfold qEq
  rw [qSub_num, qSub_den, qAdd_num, qAdd_den, qAdd_num, qAdd_den,
      qMul_num, qMul_den, qSub_num, qSub_den, qMul_num, qMul_den, qSub_num, qSub_den,
      pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
      pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
      pq_inv_num, pq_inv_den, pq_inv_num, pq_inv_den, pq_inv_num, pq_inv_den,
      pq_mul_num, pq_mul_den, qOne_num, qOne_den]
  let un := u.num
  let ud := u.den
  let vn := v.num
  let vd := v.den
  change ((vn * vn + vd * vd) * (ud * un) - (un * un + ud * ud) * (vd * vn)) *
         (vd * ud * (ud * vd * 1 * (un * vn))) =
         (vn * ud - un * vd) * ((un * vn * 1 - 1 * (ud * vd)) * (ud * vd)) * (vd * vn * (ud * un))
  rw [Int.one_mul, Int.mul_one, Int.mul_one]
  have hpoly :
      (vn * vn + vd * vd) * (ud * un) - (un * un + ud * ud) * (vd * vn) =
      (vn * ud - un * vd) * (un * vn - ud * vd) := by
    rw [Int.add_mul, Int.add_mul, Int.sub_mul, Int.mul_sub, Int.mul_sub]
    have p1 : vn * vn * (ud * un) = vn * ud * (un * vn) := by
      rw [Int.mul_assoc, Int.mul_left_comm vn ud un, ← Int.mul_assoc, Int.mul_comm vn un]
    have p2 : vd * vd * (ud * un) = un * vd * (ud * vd) := by
      calc vd * vd * (ud * un)
          = (un * ud) * (vd * vd) := by rw [Int.mul_comm (vd * vd), Int.mul_comm ud un]
        _ = un * vd * (ud * vd) := by rw [Int.mul_assoc, Int.mul_left_comm ud vd vd, ← Int.mul_assoc]
    have p3 : un * un * (vd * vn) = un * vd * (un * vn) := by
      rw [Int.mul_assoc, Int.mul_left_comm un vd vn, ← Int.mul_assoc]
    have p4 : ud * ud * (vd * vn) = vn * ud * (ud * vd) := by
      calc ud * ud * (vd * vn)
          = (vn * vd) * (ud * ud) := by rw [Int.mul_comm (ud * ud), Int.mul_comm vd vn]
        _ = vn * ud * (ud * vd) := by rw [Int.mul_assoc, Int.mul_left_comm vd ud ud, ← Int.mul_assoc, Int.mul_comm vd ud]
    omega
  rw [hpoly]
  calc (vn * ud - un * vd) * (un * vn - ud * vd) * (vd * ud * (ud * vd * (un * vn)))
      = (vn * ud - un * vd) * ((un * vn - ud * vd) * (ud * vd)) * (vd * vn * (ud * un)) := by
          rw [Int.mul_assoc (vn * ud - un * vd) (un * vn - ud * vd),
              Int.mul_assoc (vn * ud - un * vd) ((un * vn - ud * vd) * (ud * vd))]
          congr 1
          rw [Int.mul_assoc (un * vn - ud * vd) (ud * vd)]
          congr 1
          calc vd * ud * (ud * vd * (un * vn))
              = ud * vd * (ud * vd * (un * vn)) := by rw [Int.mul_comm vd ud]
            _ = ud * vd * (vd * vn * (ud * un)) := by
                  congr 1
                  calc ud * vd * (un * vn)
                      = (ud * un) * (vd * vn) := by
                          rw [Int.mul_assoc, Int.mul_left_comm vd un vn, ← Int.mul_assoc]
                    _ = vd * vn * (ud * un) := Int.mul_comm _ _

private theorem symPowPair_diff_eq (m k1 k2 : Nat) (t1 t2 : PQ) :
    qEq (qSub (symPowPair m k2 t1 t2) (symPowPair m k1 t1 t2))
        (qMul (PQ.mul (PQ.npow t1 m) (PQ.npow t2 m)).toQ
              (qMul (qSub (PQ.npow (PQ.div t1 t2) k2).toQ (PQ.npow (PQ.div t1 t2) k1).toQ)
                    (qMul (qSub (PQ.mul (PQ.npow (PQ.div t1 t2) k1) (PQ.npow (PQ.div t1 t2) k2)).toQ qOne)
                          (PQ.inv (PQ.mul (PQ.npow (PQ.div t1 t2) k1) (PQ.npow (PQ.div t1 t2) k2))).toQ))) := by
  let x := PQ.div t1 t2
  let z1 := PQ.npow x k1
  let z2 := PQ.npow x k2
  have hpair_form : ∀ k : Nat,
      qEq (symPowPair m k t1 t2)
          (qMul (PQ.mul (PQ.npow t1 m) (PQ.npow t2 m)).toQ
                (qAdd (PQ.npow x k).toQ (PQ.inv (PQ.npow x k)).toQ)) := by
    intro k
    have hpow_div : ∀ a b : PQ,
        qEq (PQ.npow (PQ.div a b) k).toQ (PQ.div (PQ.npow a k) (PQ.npow b k)).toQ := by
      intro a b
      unfold qEq
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
          pq_npow_num, pq_npow_den, pq_div_num, pq_div_den,
          pq_div_num, pq_div_den, pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den,
          intPow_mul_base, intPow_mul_base]
    have h1 : qEq (PQ.mul (PQ.npow t1 (m + k)) (PQ.zpow t2 ((m : Int) - (k : Int)))).toQ
                  (qMul (PQ.mul (PQ.npow t1 m) (PQ.npow t2 m)).toQ (PQ.npow x k).toQ) := by
      have ha : qEq (PQ.npow t1 (m + k)).toQ (PQ.mul (PQ.npow t1 m) (PQ.npow t1 k)).toQ := by
        unfold qEq
        rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_npow_num, pq_npow_den,
            pq_mul_num, pq_mul_den, pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den,
            intPow_add, intPow_add]
      have hb : qEq (PQ.zpow t2 ((m : Int) - (k : Int))).toQ
                    (PQ.div (PQ.npow t2 m) (PQ.npow t2 k)).toQ := by
        have hd := qEq_symm (pq_zpow_div_eq t2 (m : Int) (k : Int))
        rw [pq_zpow_nonneg t2 (m : Int) (by omega), pq_zpow_nonneg t2 (k : Int) (by omega)] at hd
        have hm' : (m : Int).toNat = m := by omega
        have hk' : (k : Int).toNat = k := by omega
        rw [hm', hk'] at hd
        exact hd
      have hc := qEq_mul_congr ha hb
      have hd : qEq (qMul (PQ.mul (PQ.npow t1 m) (PQ.npow t1 k)).toQ
                          (PQ.div (PQ.npow t2 m) (PQ.npow t2 k)).toQ)
                    (qMul (PQ.mul (PQ.npow t1 m) (PQ.npow t2 m)).toQ
                          (PQ.div (PQ.npow t1 k) (PQ.npow t2 k)).toQ) := by
        unfold qEq
        rw [qMul_num, qMul_den, qMul_num, qMul_den,
            pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
            pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
            pq_mul_num, pq_mul_den, pq_div_num, pq_div_den,
            pq_mul_num, pq_mul_den, pq_div_num, pq_div_den]
        let a := (PQ.npow t1 m).num
        let ad := (PQ.npow t1 m).den
        let b := (PQ.npow t1 k).num
        let bd := (PQ.npow t1 k).den
        let c := (PQ.npow t2 m).num
        let cd := (PQ.npow t2 m).den
        let d := (PQ.npow t2 k).num
        let dd := (PQ.npow t2 k).den
        have hn : a * b * (c * dd) = a * c * (b * dd) := by
          rw [Int.mul_assoc, Int.mul_left_comm b c dd, ← Int.mul_assoc]
        have he : ad * bd * (cd * d) = ad * cd * (bd * d) := by
          rw [Int.mul_assoc, Int.mul_left_comm bd cd d, ← Int.mul_assoc]
        rw [hn, he]
      exact qEq_trans hc (qEq_trans hd (qEq_mul_congr (qEq_refl _) (qEq_symm (hpow_div t1 t2))))
    have h2 : qEq (PQ.mul (PQ.npow t2 (m + k)) (PQ.zpow t1 ((m : Int) - (k : Int)))).toQ
                  (qMul (PQ.mul (PQ.npow t1 m) (PQ.npow t2 m)).toQ (PQ.inv (PQ.npow x k)).toQ) := by
      have ha : qEq (PQ.npow t2 (m + k)).toQ (PQ.mul (PQ.npow t2 m) (PQ.npow t2 k)).toQ := by
        unfold qEq
        rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_npow_num, pq_npow_den,
            pq_mul_num, pq_mul_den, pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den,
            intPow_add, intPow_add]
      have hb : qEq (PQ.zpow t1 ((m : Int) - (k : Int))).toQ
                    (PQ.div (PQ.npow t1 m) (PQ.npow t1 k)).toQ := by
        have hd := qEq_symm (pq_zpow_div_eq t1 (m : Int) (k : Int))
        rw [pq_zpow_nonneg t1 (m : Int) (by omega), pq_zpow_nonneg t1 (k : Int) (by omega)] at hd
        have hm' : (m : Int).toNat = m := by omega
        have hk' : (k : Int).toNat = k := by omega
        rw [hm', hk'] at hd
        exact hd
      have hc := qEq_mul_congr ha hb
      have hd : qEq (qMul (PQ.mul (PQ.npow t2 m) (PQ.npow t2 k)).toQ
                          (PQ.div (PQ.npow t1 m) (PQ.npow t1 k)).toQ)
                    (qMul (PQ.mul (PQ.npow t1 m) (PQ.npow t2 m)).toQ
                          (PQ.inv (PQ.div (PQ.npow t1 k) (PQ.npow t2 k))).toQ) := by
        unfold qEq
        rw [qMul_num, qMul_den, qMul_num, qMul_den,
            pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
            pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
            pq_mul_num, pq_mul_den, pq_div_num, pq_div_den,
            pq_mul_num, pq_mul_den, pq_inv_num, pq_inv_den, pq_div_num, pq_div_den]
        let a := (PQ.npow t1 m).num
        let ad := (PQ.npow t1 m).den
        let b := (PQ.npow t1 k).num
        let bd := (PQ.npow t1 k).den
        let c := (PQ.npow t2 m).num
        let cd := (PQ.npow t2 m).den
        let d := (PQ.npow t2 k).num
        let dd := (PQ.npow t2 k).den
        have hn : c * d * (a * bd) = a * c * (bd * d) := by
          rw [Int.mul_assoc, Int.mul_left_comm d a bd, ← Int.mul_assoc, Int.mul_comm c a,
              Int.mul_comm d bd]
        have he : cd * dd * (ad * b) = ad * cd * (b * dd) := by
          rw [Int.mul_assoc, Int.mul_left_comm dd ad b, ← Int.mul_assoc, Int.mul_comm cd ad,
              Int.mul_comm dd b]
        rw [hn, he]
      have hinv_div : qEq (PQ.inv (PQ.div (PQ.npow t1 k) (PQ.npow t2 k))).toQ
                          (PQ.inv (PQ.npow x k)).toQ := by
        have hpd := hpow_div t1 t2
        unfold qEq at hpd ⊢
        rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den] at hpd
        rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_inv_num, pq_inv_den, pq_inv_num, pq_inv_den]
        show (PQ.div (PQ.npow t1 k) (PQ.npow t2 k)).den * (PQ.npow (PQ.div t1 t2) k).num =
             (PQ.npow (PQ.div t1 t2) k).den * (PQ.div (PQ.npow t1 k) (PQ.npow t2 k)).num
        rw [Int.mul_comm, hpd, Int.mul_comm]
      exact qEq_trans hc (qEq_trans hd (qEq_mul_congr (qEq_refl _) hinv_div))
    exact qEq_trans (qEq_add_congr h1 h2) (qEq_symm (qMul_add _ _ _))
  exact qEq_trans (qEq_sub_congr (hpair_form k2) (hpair_form k1))
    (qEq_trans (qMul_sub _ _ _) (qEq_mul_congr (qEq_refl _) (qCosh_diff z1 z2)))

private theorem symPowPair_diff_nonneg (m k1 k2 : Nat) (hk : k1 < k2) (t1 t2 : PQ) :
    qNonneg (qSub (symPowPair m k2 t1 t2) (symPowPair m k1 t1 t2)) := by
  have hd := symPowPair_diff_eq m k1 k2 t1 t2
  let x := PQ.div t1 t2
  let z1 := PQ.npow x k1
  let z2 := PQ.npow x k2
  apply qNonneg_congr (qEq_symm hd)
  apply qMul_nonneg (qNonneg_of_pq _)
  have hprod : qNonneg (qMul (qSub z2.toQ z1.toQ) (qSub (PQ.mul z1 z2).toQ qOne)) := by
    unfold qNonneg
    rw [qMul_num, qSub_num, qSub_num, pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
        pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den, qOne_num, qOne_den,
        Int.mul_one, Int.one_mul]
    by_cases hlt : x.den < x.num
    · have h1 : z1.num * z2.den < z2.num * z1.den := by
        have hstep : k2 = k1 + (k2 - k1) := by omega
        have hpos : 0 < k2 - k1 := by omega
        have hgt1 : intPow x.den (k2 - k1) < intPow x.num (k2 - k1) :=
          intPow_lt_of_lt_pos x.den_pos hlt (k2 - k1) hpos
        rw [pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den, hstep, intPow_add, intPow_add]
        have hm := mul_lt_mul_of_pos_left' hgt1 (Int.mul_pos (intPow_pos x.num_pos k1) (intPow_pos x.den_pos k1))
        calc intPow x.num k1 * (intPow x.den k1 * intPow x.den (k2 - k1))
            = intPow x.num k1 * intPow x.den k1 * intPow x.den (k2 - k1) := by rw [Int.mul_assoc]
          _ < intPow x.num k1 * intPow x.den k1 * intPow x.num (k2 - k1) := hm
          _ = intPow x.num k1 * intPow x.num (k2 - k1) * intPow x.den k1 := by rw [Int.mul_right_comm]
      have h2 : z1.den * z2.den < z1.num * z2.num := by
        have hsum : 0 < k1 + k2 := by omega
        have hgt := intPow_lt_of_lt_pos x.den_pos hlt (k1 + k2) hsum
        rw [intPow_add, intPow_add] at hgt
        exact hgt
      exact Int.mul_nonneg (by omega) (by omega)
    · by_cases heq : x.num = x.den
      · have h1 : z2.num * z1.den - z1.num * z2.den = 0 := by
          rw [pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den, heq, Int.mul_comm]
          omega
        rw [h1, Int.zero_mul]; omega
      · have hgt : x.num < x.den := by omega
        have h1 : z2.num * z1.den < z1.num * z2.den := by
          have hstep : k2 = k1 + (k2 - k1) := by omega
          have hpos : 0 < k2 - k1 := by omega
          have hlt1 : intPow x.num (k2 - k1) < intPow x.den (k2 - k1) :=
            intPow_lt_of_lt_pos x.num_pos hgt (k2 - k1) hpos
          rw [pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den, hstep, intPow_add, intPow_add]
          have hm := mul_lt_mul_of_pos_left' hlt1 (Int.mul_pos (intPow_pos x.num_pos k1) (intPow_pos x.den_pos k1))
          calc intPow x.num k1 * intPow x.num (k2 - k1) * intPow x.den k1
              = intPow x.num k1 * intPow x.den k1 * intPow x.num (k2 - k1) := by rw [Int.mul_right_comm]
            _ < intPow x.num k1 * intPow x.den k1 * intPow x.den (k2 - k1) := hm
            _ = intPow x.num k1 * (intPow x.den k1 * intPow x.den (k2 - k1)) := by rw [Int.mul_assoc]
        have h2 : z1.num * z2.num < z1.den * z2.den := by
          have hsum : 0 < k1 + k2 := by omega
          have hlt2 := intPow_lt_of_lt_pos x.num_pos hgt (k1 + k2) hsum
          rw [intPow_add, intPow_add] at hlt2
          exact hlt2
        have hp : 0 < (z1.num * z2.den - z2.num * z1.den) * (z1.den * z2.den - z1.num * z2.num) :=
          Int.mul_pos (by omega) (by omega)
        have hneg : (z2.num * z1.den - z1.num * z2.den) * (z1.num * z2.num - z1.den * z2.den) =
                    (z1.num * z2.den - z2.num * z1.den) * (z1.den * z2.den - z1.num * z2.num) := by
          have ha : z2.num * z1.den - z1.num * z2.den = -(z1.num * z2.den - z2.num * z1.den) := by omega
          have hb : z1.num * z2.num - z1.den * z2.den = -(z1.den * z2.den - z1.num * z2.num) := by omega
          rw [ha, hb, Int.neg_mul_neg]
        omega
  exact qNonneg_congr (qMul_assoc _ _ _) (qMul_nonneg hprod (qNonneg_of_pq _))

private theorem symPowPair_diff_pos (m k1 k2 : Nat) (hk : k1 < k2) {t1 t2 : PQ}
    (hneq : ¬ qEq t1.toQ t2.toQ) :
    qPos (qSub (symPowPair m k2 t1 t2) (symPowPair m k1 t1 t2)) := by
  have hd := symPowPair_diff_eq m k1 k2 t1 t2
  let x := PQ.div t1 t2
  let z1 := PQ.npow x k1
  let z2 := PQ.npow x k2
  apply qPos_congr (qEq_symm hd)
  apply qMul_pos (qPos_of_pq _)
  have hxneq : x.num ≠ x.den := by
    intro heq
    apply hneq
    unfold qEq
    rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den]
    have h1 : x.num = t1.num * t2.den := rfl
    have h2 : x.den = t1.den * t2.num := rfl
    rw [h1, h2] at heq
    rw [Int.mul_comm t1.den t2.num] at heq
    exact heq
  have hprod : qPos (qMul (qSub z2.toQ z1.toQ) (qSub (PQ.mul z1 z2).toQ qOne)) := by
    unfold qPos
    rw [qMul_num, qSub_num, qSub_num, pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
        pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den, qOne_num, qOne_den,
        Int.mul_one, Int.one_mul]
    by_cases hlt : x.den < x.num
    · have h1 : z1.num * z2.den < z2.num * z1.den := by
        have hstep : k2 = k1 + (k2 - k1) := by omega
        have hpos : 0 < k2 - k1 := by omega
        have hgt1 : intPow x.den (k2 - k1) < intPow x.num (k2 - k1) :=
          intPow_lt_of_lt_pos x.den_pos hlt (k2 - k1) hpos
        rw [pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den, hstep, intPow_add, intPow_add]
        have hm := mul_lt_mul_of_pos_left' hgt1 (Int.mul_pos (intPow_pos x.num_pos k1) (intPow_pos x.den_pos k1))
        calc intPow x.num k1 * (intPow x.den k1 * intPow x.den (k2 - k1))
            = intPow x.num k1 * intPow x.den k1 * intPow x.den (k2 - k1) := by rw [Int.mul_assoc]
          _ < intPow x.num k1 * intPow x.den k1 * intPow x.num (k2 - k1) := hm
          _ = intPow x.num k1 * intPow x.num (k2 - k1) * intPow x.den k1 := by rw [Int.mul_right_comm]
      have h2 : z1.den * z2.den < z1.num * z2.num := by
        have hsum : 0 < k1 + k2 := by omega
        have hgt := intPow_lt_of_lt_pos x.den_pos hlt (k1 + k2) hsum
        rw [intPow_add, intPow_add] at hgt
        exact hgt
      exact Int.mul_pos (by omega) (by omega)
    · have hgt : x.num < x.den := by omega
      have h1 : z2.num * z1.den < z1.num * z2.den := by
        have hstep : k2 = k1 + (k2 - k1) := by omega
        have hpos : 0 < k2 - k1 := by omega
        have hlt1 : intPow x.num (k2 - k1) < intPow x.den (k2 - k1) :=
          intPow_lt_of_lt_pos x.num_pos hgt (k2 - k1) hpos
        rw [pq_npow_num, pq_npow_den, pq_npow_num, pq_npow_den, hstep, intPow_add, intPow_add]
        have hm := mul_lt_mul_of_pos_left' hlt1 (Int.mul_pos (intPow_pos x.num_pos k1) (intPow_pos x.den_pos k1))
        calc intPow x.num k1 * intPow x.num (k2 - k1) * intPow x.den k1
            = intPow x.num k1 * intPow x.den k1 * intPow x.num (k2 - k1) := by rw [Int.mul_right_comm]
          _ < intPow x.num k1 * intPow x.den k1 * intPow x.den (k2 - k1) := hm
          _ = intPow x.num k1 * (intPow x.den k1 * intPow x.den (k2 - k1)) := by rw [Int.mul_assoc]
      have h2 : z1.num * z2.num < z1.den * z2.den := by
        have hsum : 0 < k1 + k2 := by omega
        have hlt2 := intPow_lt_of_lt_pos x.num_pos hgt (k1 + k2) hsum
        rw [intPow_add, intPow_add] at hlt2
        exact hlt2
      have hp : 0 < (z1.num * z2.den - z2.num * z1.den) * (z1.den * z2.den - z1.num * z2.num) :=
        Int.mul_pos (by omega) (by omega)
      have hneg : (z2.num * z1.den - z1.num * z2.den) * (z1.num * z2.num - z1.den * z2.den) =
                  (z1.num * z2.den - z2.num * z1.den) * (z1.den * z2.den - z1.num * z2.num) := by
        have ha : z2.num * z1.den - z1.num * z2.den = -(z1.num * z2.den - z2.num * z1.den) := by omega
        have hb : z1.num * z2.num - z1.den * z2.den = -(z1.den * z2.den - z1.num * z2.num) := by omega
        rw [ha, hb, Int.neg_mul_neg]
      omega
  exact qPos_congr (qMul_assoc _ _ _) (qMul_pos hprod (qPos_of_pq _))

def symPowResid (m k : Nat) : List PQ → QRat
  | [] => qZero
  | t :: rest => qAdd (symPowResid m k rest) (sumQ (rest.map (symPowPair m k t)))

private theorem phiPow_nat_expand (ts : List PQ) (m k : Nat) :
    qEq (PhiPow ts m (k : Int))
        (qAdd (sumQ (ts.map (fun t => (PQ.npow t (2 * m)).toQ))) (symPowResid m k ts)) := by
  have hphi : qEq (PhiPow ts m (k : Int))
                  (qMul (sumQ (ts.map (fun t => (PQ.npow t (m + k)).toQ)))
                        (sumQ (ts.map (fun t => (PQ.zpow t ((m : Int) - (k : Int))).toQ)))) := by
    unfold PhiPow Phi
    have hW := E_W_power_eq ts m (k : Int)
    have hW' : qEq (sumQ (ts.map (fun t => (PQ.zpow t ((m : Int) + (k : Int))).toQ)))
                   (sumQ (ts.map (fun t => (PQ.npow t (m + k)).toQ))) := by
      apply sumQ_congr; intro t _
      rw [pq_zpow_nonneg t _ (by omega)]
      have hmk : ((m : Int) + (k : Int)).toNat = m + k := by omega
      rw [hmk]; exact qEq_refl _
    exact qEq_mul_congr (qEq_trans hW hW') (E_X_power_eq ts m (k : Int))
  refine qEq_trans hphi ?_
  clear hphi
  induction ts with
  | nil =>
      unfold symPowResid qEq
      rw [List.map_nil, List.map_nil, List.map_nil, sumQ_nil, qMul_num, qMul_den,
          qAdd_num, qAdd_den, qZero_num, qZero_den]
      rfl
  | cons t rest ih =>
      unfold symPowResid
      have hdiag : qEq (qMul (PQ.npow t (m + k)).toQ (PQ.zpow t ((m : Int) - (k : Int))).toQ)
                       (PQ.npow t (2 * m)).toQ := by
        have hnn : 0 ≤ (m : Int) + (k : Int) := by omega
        have hm1 : qEq (PQ.npow t (m + k)).toQ (PQ.zpow t ((m : Int) + (k : Int))).toQ := by
          rw [pq_zpow_nonneg t _ hnn]
          have hmk : ((m : Int) + (k : Int)).toNat = m + k := by omega
          rw [hmk]; exact qEq_refl _
        have hprod : qEq (qMul (PQ.npow t (m + k)).toQ (PQ.zpow t ((m : Int) - (k : Int))).toQ)
                         (PQ.zpow t (((m : Int) + (k : Int)) + ((m : Int) - (k : Int)))).toQ := by
          refine qEq_trans (qEq_mul_congr hm1 (qEq_refl _)) ?_
          rw [← pq_mul_toQ_eq]
          exact pq_zpow_mul_add t ((m : Int) + (k : Int)) ((m : Int) - (k : Int))
        have hsum : (m : Int) + (k : Int) + ((m : Int) - (k : Int)) = ((2 * m : Nat) : Int) := by omega
        rw [hsum, pq_zpow_nonneg t ((2 * m : Nat) : Int) (by omega)] at hprod
        have h2m : ((2 * m : Nat) : Int).toNat = 2 * m := by omega
        rw [h2m] at hprod
        exact hprod
      have hcross :
          qEq (qAdd (qMul (PQ.npow t (m + k)).toQ (sumQ (rest.map (fun u => (PQ.zpow u ((m : Int) - (k : Int))).toQ))))
                    (qMul (PQ.zpow t ((m : Int) - (k : Int))).toQ (sumQ (rest.map (fun u => (PQ.npow u (m + k)).toQ)))))
              (sumQ (rest.map (symPowPair m k t))) := by
        have m1 := sumQ_mul_left (PQ.npow t (m + k)).toQ rest (fun u => (PQ.zpow u ((m : Int) - (k : Int))).toQ)
        have m2 := sumQ_mul_left (PQ.zpow t ((m : Int) - (k : Int))).toQ rest (fun u => (PQ.npow u (m + k)).toQ)
        have m2' : qEq (sumQ (rest.map (fun u => qMul (PQ.zpow t ((m : Int) - (k : Int))).toQ (PQ.npow u (m + k)).toQ)))
                       (sumQ (rest.map (fun u => (PQ.mul (PQ.npow u (m + k)) (PQ.zpow t ((m : Int) - (k : Int)))).toQ))) :=
          sumQ_congr rest _ _ (fun u _ => qMul_comm _ _)
        have hadd := qEq_symm (sumQ_add rest
          (fun u => (PQ.mul (PQ.npow t (m + k)) (PQ.zpow u ((m : Int) - (k : Int)))).toQ)
          (fun u => (PQ.mul (PQ.npow u (m + k)) (PQ.zpow t ((m : Int) - (k : Int)))).toQ))
        exact qEq_trans (qEq_add_congr m1 (qEq_trans m2 m2')) hadd
      have hexp : ∀ a A b B : QRat,
          qEq (qMul (qAdd a A) (qAdd b B))
              (qAdd (qAdd (qMul a b) (qMul A B)) (qAdd (qMul a B) (qMul b A))) := by
        intro a A b B
        have e1 := qAdd_mul a A (qAdd b B)
        have e2 := qEq_add_congr (qMul_add a b B) (qMul_add A b B)
        refine qEq_trans (qEq_trans e1 e2) ?_
        refine qEq_trans (qAdd_assoc (qMul a b) (qMul a B) _) ?_
        refine qEq_trans (qEq_add_congr (qEq_refl _)
          (qEq_trans (qEq_add_congr (qEq_refl _) (qAdd_comm (qMul A b) (qMul A B)))
            (qEq_trans (qEq_symm (qAdd_assoc (qMul a B) (qMul A B) (qMul A b)))
              (qEq_trans (qEq_add_congr (qAdd_comm (qMul a B) (qMul A B)) (qEq_refl _))
                (qAdd_assoc (qMul A B) (qMul a B) (qMul A b)))))) ?_
        refine qEq_trans (qEq_symm (qAdd_assoc (qMul a b) (qMul A B) _)) ?_
        exact qEq_add_congr (qEq_refl _) (qEq_add_congr (qEq_refl _) (qMul_comm A b))
      have hrearr : ∀ d S R C : QRat,
          qEq (qAdd (qAdd d (qAdd S R)) C) (qAdd (qAdd d S) (qAdd R C)) := by
        intro d S R C
        exact qEq_trans (qEq_add_congr (qEq_symm (qAdd_assoc d S R)) (qEq_refl C))
                        (qAdd_assoc (qAdd d S) R C)
      exact qEq_trans (hexp _ _ _ _)
        (qEq_trans (qEq_add_congr (qEq_add_congr hdiag ih) hcross) (hrearr _ _ _ _))

/-- **Theorem A.18 (Strict Unimodality Away from `alpha = 1/4`):**
    For ANY non-constant spectrum `ts` and ALL `0 ≤ k1 < k2`,
    `Phi(1/4 + k1/(4m)) < Phi(1/4 + k2/(4m))` STRICTLY! -/
theorem phiPow_strict_unimodal (ts : List PQ) (m k1 k2 : Nat) (hk : k1 < k2)
    (hnc : ∃ t1 ∈ ts, ∃ t2 ∈ ts, ¬ qEq t1.toQ t2.toQ) :
    qLt (PhiPow ts m (k1 : Int)) (PhiPow ts m (k2 : Int)) := by
  have h1 := phiPow_nat_expand ts m k1
  have h2 := phiPow_nat_expand ts m k2
  rw [qLt_iff_sub_pos]
  have hdiff : qEq (qSub (PhiPow ts m (k2 : Int)) (PhiPow ts m (k1 : Int)))
                   (qSub (symPowResid m k2 ts) (symPowResid m k1 ts)) := by
    have hsub_cancel : ∀ d a b : QRat, qEq (qSub (qAdd d a) (qAdd d b)) (qSub a b) := by
      intro d a b
      have h2s := sumQ_sub [(d, d), (a, b)] Prod.fst Prod.snd
      have hl : qEq (sumQ ([(d, d), (a, b)].map (fun p => qSub p.1 p.2)))
                    (qAdd (qSub d d) (qSub a b)) :=
        qEq_add_congr (qEq_refl _) (qAdd_zero _)
      have hr : qEq (qSub (sumQ ([(d, d), (a, b)].map Prod.fst))
                          (sumQ ([(d, d), (a, b)].map Prod.snd)))
                    (qSub (qAdd d a) (qAdd d b)) :=
        qEq_sub_congr (qEq_add_congr (qEq_refl _) (qAdd_zero _))
                      (qEq_add_congr (qEq_refl _) (qAdd_zero _))
      have h0 : qEq (qSub d d) qZero := (qEq_iff_sub_zero d d).mp (qEq_refl d)
      exact qEq_trans (qEq_symm hr)
        (qEq_trans (qEq_symm h2s) (qEq_trans hl (qEq_trans (qEq_add_congr h0 (qEq_refl _)) (qZero_add _))))
    exact qEq_trans (qEq_sub_congr h2 h1) (hsub_cancel _ _ _)
  apply qPos_congr (qEq_symm hdiff)
  clear h1 h2 hdiff
  have hsub_add : ∀ x y z w : QRat,
      qEq (qSub (qAdd x y) (qAdd z w)) (qAdd (qSub x z) (qSub y w)) := by
    intro x y z w
    have h2s := sumQ_sub [(x, z), (y, w)] Prod.fst Prod.snd
    have hl : qEq (sumQ ([(x, z), (y, w)].map (fun p => qSub p.1 p.2)))
                  (qAdd (qSub x z) (qSub y w)) :=
      qEq_add_congr (qEq_refl _) (qAdd_zero _)
    have hr : qEq (qSub (sumQ ([(x, z), (y, w)].map Prod.fst))
                        (sumQ ([(x, z), (y, w)].map Prod.snd)))
                  (qSub (qAdd x y) (qAdd z w)) :=
      qEq_sub_congr (qEq_add_congr (qEq_refl _) (qAdd_zero _))
                    (qEq_add_congr (qEq_refl _) (qAdd_zero _))
    exact qEq_trans (qEq_symm hr) (qEq_trans (qEq_symm h2s) hl)
  have hnn_all : ∀ l : List PQ, qNonneg (qSub (symPowResid m k2 l) (symPowResid m k1 l)) := by
    intro l
    induction l with
    | nil =>
        unfold symPowResid qNonneg
        rw [qSub_num, qZero_num, qZero_den]; omega
    | cons a rest ihl =>
        unfold symPowResid
        apply qNonneg_congr (qEq_symm (hsub_add _ _ _ _))
        apply qNonneg_add ihl
        apply qNonneg_congr (sumQ_sub rest (symPowPair m k2 a) (symPowPair m k1 a))
        apply sumQ_nonneg
        intro x hx
        rcases List.mem_map.mp hx with ⟨b, _, rfl⟩
        exact symPowPair_diff_nonneg m k1 k2 hk a b
  induction ts with
  | nil =>
      rcases hnc with ⟨_, h1, _⟩; cases h1
  | cons a rest ih =>
      unfold symPowResid
      apply qPos_congr (qEq_symm (hsub_add _ _ _ _))
      rcases hnc with ⟨t1, ht1, t2, ht2, hneq⟩
      cases ht1 with
      | head =>
          cases ht2 with
          | head => exact absurd (qEq_refl a.toQ) hneq
          | tail _ hm2 =>
              apply qPos_add_of_nonneg_pos (hnn_all rest)
              apply qPos_congr (sumQ_sub rest (symPowPair m k2 a) (symPowPair m k1 a))
              apply sumQ_pos_of_nonneg_exists_pos
              · intro x hx
                rcases List.mem_map.mp hx with ⟨b, _, rfl⟩
                exact symPowPair_diff_nonneg m k1 k2 hk a b
              · exact ⟨qSub (symPowPair m k2 a t2) (symPowPair m k1 a t2),
                  List.mem_map.mpr ⟨t2, hm2, rfl⟩,
                  symPowPair_diff_pos m k1 k2 hk hneq⟩
      | tail _ hm1 =>
          cases ht2 with
          | head =>
              apply qPos_add_of_nonneg_pos (hnn_all rest)
              apply qPos_congr (sumQ_sub rest (symPowPair m k2 a) (symPowPair m k1 a))
              apply sumQ_pos_of_nonneg_exists_pos
              · intro x hx
                rcases List.mem_map.mp hx with ⟨b, _, rfl⟩
                exact symPowPair_diff_nonneg m k1 k2 hk a b
              · exact ⟨qSub (symPowPair m k2 a t1) (symPowPair m k1 a t1),
                  List.mem_map.mpr ⟨t1, hm1, rfl⟩,
                  symPowPair_diff_pos m k1 k2 hk (fun h => hneq (qEq_symm h))⟩
          | tail _ hm2 =>
              have hnn_head : qNonneg (qSub (sumQ (rest.map (symPowPair m k2 a)))
                                            (sumQ (rest.map (symPowPair m k1 a)))) := by
                apply qNonneg_congr (sumQ_sub rest (symPowPair m k2 a) (symPowPair m k1 a))
                apply sumQ_nonneg
                intro x hx
                rcases List.mem_map.mp hx with ⟨b, _, rfl⟩
                exact symPowPair_diff_nonneg m k1 k2 hk a b
              exact qPos_add_of_pos_nonneg (ih ⟨t1, hm1, t2, hm2, hneq⟩) hnn_head

/-- **Theorem A.19 (Strict Degradation Outside `[0, 1/2]`):**
    For ANY non-constant spectrum `ts` and ANY exponent with `|e| > m` (i.e. `alpha > 1/2` or `alpha < 0`),
    `Phi(alpha) > Phi(0) = Phi(1/2)` STRICTLY! -/
theorem phiPow_strict_gt_identity_outside (ts : List PQ) (m : Nat) (e : Int)
    (hout : (m : Int) < e ∨ e < -(m : Int))
    (hnc : ∃ t1 ∈ ts, ∃ t2 ∈ ts, ¬ qEq t1.toQ t2.toQ) :
    qLt (PhiPow ts m (-(m : Int))) (PhiPow ts m e) := by
  cases hout with
  | inl hgt =>
      have hlt : m < e.toNat := by omega
      have he : (e.toNat : Int) = e := by omega
      have h1 := phiPow_strict_unimodal ts m m e.toNat hlt hnc
      rw [he] at h1
      exact qLt_congr (phiPow_half_eq_zero ts m) (qEq_refl _) h1
  | inr hlt_neg =>
      have hlt : m < (-e).toNat := by omega
      have he : ((-e).toNat : Int) = -e := by omega
      have h1 := phiPow_strict_unimodal ts m m (-e).toNat hlt hnc
      rw [he] at h1
      exact qLt_congr (phiPow_half_eq_zero ts m) (phiPow_symm ts m e) h1

/-! ## Section 5: Part B — Exact Block-Commensurability & Cross-Block Scale-Cancellation Duality -/

def sumRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | k + 1, f => sumRange k f + f k

def sumFin {n : Nat} (f : Fin n → Int) : Int :=
  sumRange n (fun i => if h : i < n then f ⟨i, h⟩ else 0)

def matVec {m n : Nat} (M : Fin m → Fin n → Int) (x : Fin n → Int) (r : Fin m) : Int :=
  sumFin (fun c => M r c * x c)

def matMul {m k n : Nat} (A : Fin m → Fin k → Int) (B : Fin k → Fin n → Int)
    (r : Fin m) (c : Fin n) : Int :=
  sumFin (fun t => A r t * B t c)

def matTrans {m n : Nat} (M : Fin m → Fin n → Int) (r : Fin n) (c : Fin m) : Int := M c r
def matId (n : Nat) (r c : Fin n) : Int := if r.val = c.val then 1 else 0
def scaleId (n : Nat) (s : Int) (r c : Fin n) : Int := if r.val = c.val then s else 0

def popcount6 (v : Nat) : Nat :=
  (v &&& 1) + ((v >>> 1) &&& 1) + ((v >>> 2) &&& 1) +
  ((v >>> 3) &&& 1) + ((v >>> 4) &&& 1) + ((v >>> 5) &&& 1)

def hadWalsh (n : Nat) (r c : Fin n) : Int :=
  if popcount6 (r.val &&& c.val) % 2 = 0 then 1 else -1

def H4 : Fin 4 → Fin 4 → Int := hadWalsh 4
def H16 : Fin 16 → Fin 16 → Int := hadWalsh 16
def H64 : Fin 64 → Fin 64 → Int := hadWalsh 64
def I4 : Fin 4 → Fin 4 → Int := matId 4
def I16 : Fin 16 → Fin 16 → Int := matId 16

/-- Exact Sloane Class-III `Had.16.3` row negative-entry bitmasks. -/
def had163NegMask (r : Fin 16) : Nat :=
  match r.val with
  | 0 => 0x0000 | 1 => 0xAAAA | 2 => 0xCCCC | 3 => 0x6666
  | 4 => 0xF0F0 | 5 => 0x5A5A | 6 => 0x3C3C | 7 => 0x9696
  | 8 => 0xFF00 | 9 => 0x17E8 | 10 => 0x8B74 | 11 => 0x639C
  | 12 => 0x2DD2 | 13 => 0xC53A | 14 => 0x59A6 | _ => 0xB14E

/-- Unnormalized `16×16` Sloane Class-III `Had.16.3` matrix (`Had163 · Had163^T = 16 I_16`). -/
def Had163 (r c : Fin 16) : Int :=
  if ((had163NegMask r >>> c.val) &&& 1) = 1 then -1 else 1

def kron4x16 (A : Fin 4 → Fin 4 → Int) (B : Fin 16 → Fin 16 → Int) (r c : Fin 64) : Int :=
  A ⟨r.val / 16, by omega⟩ ⟨c.val / 16, by omega⟩ *
  B ⟨r.val % 16, by omega⟩ ⟨c.val % 16, by omega⟩

/-- Cleared-by-8 integer operators (all sharing exact common norm factor `8`):
    - `I64_8 = 8 I_64`
    - `B16_int = 2 (I_4 ⊗ Had.16.3) = 8 * (I_4 ⊗ ((1/4) Had.16.3))`
    - `U64_int = H_4 ⊗ Had.16.3 = 8 * ((1/2) H_4 ⊗ ((1/4) Had.16.3))`
    - `H4mix_int = H_4 ⊗ I_16 = 2 * ((1/2) H_4 ⊗ I_16)` -/
def I64_8 : Fin 64 → Fin 64 → Int := scaleId 64 8
def B16_int (r c : Fin 64) : Int := 2 * kron4x16 I4 Had163 r c
def U64_int : Fin 64 → Fin 64 → Int := kron4x16 H4 Had163
def H4mix_int : Fin 64 → Fin 64 → Int := kron4x16 H4 I16

theorem sumRange_congr (k : Nat) (f g : Nat → Int) (h : ∀ i, i < k → f i = g i) :
    sumRange k f = sumRange k g := by
  induction k with
  | zero => rfl
  | succ k ih =>
      unfold sumRange
      rw [ih (fun i hi => h i (by omega)), h k (by omega)]

theorem sumRange_add (k : Nat) (f g : Nat → Int) :
    sumRange k (fun i => f i + g i) = sumRange k f + sumRange k g := by
  induction k with
  | zero => rfl
  | succ k ih =>
      show sumRange k (fun i => f i + g i) + (f k + g k) = (sumRange k f + f k) + (sumRange k g + g k)
      rw [ih]; omega

theorem sumRange_mul_left (k : Nat) (c : Int) (f : Nat → Int) :
    sumRange k (fun i => c * f i) = c * sumRange k f := by
  induction k with
  | zero => show (0 : Int) = c * 0; rw [Int.mul_zero]
  | succ k ih =>
      show sumRange k (fun i => c * f i) + c * f k = c * (sumRange k f + f k)
      rw [ih, Int.mul_add]

theorem sumRange_zero_of_all (k : Nat) (f : Nat → Int) (h : ∀ i, i < k → f i = 0) :
    sumRange k f = 0 := by
  induction k with
  | zero => rfl
  | succ k ih =>
      show sumRange k f + f k = 0
      rw [ih (fun i hi => h i (by omega)), h k (by omega)]
      rfl

theorem sumRange_indicator (k target : Nat) (ht : target < k) (v : Int) :
    sumRange k (fun i => if i = target then v else 0) = v := by
  induction k with
  | zero => omega
  | succ k ih =>
      show sumRange k (fun i => if i = target then v else 0) + (if k = target then v else 0) = v
      by_cases htk : target = k
      · rw [ite_of_true htk.symm]
        have hz : sumRange k (fun i => if i = target then v else 0) = 0 :=
          sumRange_zero_of_all k _ (fun i hi => ite_of_false (by omega) v 0)
        rw [hz, Int.zero_add]
      · rw [ite_of_false (by omega), Int.add_zero]
        exact ih (by omega)

private theorem sumFin4_eq (f : Fin 4 → Int) :
    sumFin f = f ⟨0, by omega⟩ + f ⟨1, by omega⟩ + f ⟨2, by omega⟩ + f ⟨3, by omega⟩ := by
  unfold sumFin sumRange
  show 0 + f ⟨0, by omega⟩ + f ⟨1, by omega⟩ + f ⟨2, by omega⟩ + f ⟨3, by omega⟩ =
       f ⟨0, by omega⟩ + f ⟨1, by omega⟩ + f ⟨2, by omega⟩ + f ⟨3, by omega⟩
  omega

theorem sumFin_congr {n : Nat} (f g : Fin n → Int) (h : ∀ i : Fin n, f i = g i) :
    sumFin f = sumFin g := by
  unfold sumFin
  apply sumRange_congr
  intro i hi
  rw [dite_of_true hi, dite_of_true hi, h ⟨i, hi⟩]

theorem sumFin_add {n : Nat} (f g : Fin n → Int) :
    sumFin (fun i => f i + g i) = sumFin f + sumFin g := by
  unfold sumFin
  rw [← sumRange_add]
  apply sumRange_congr
  intro i hi
  rw [dite_of_true hi, dite_of_true hi, dite_of_true hi]

theorem sumFin_mul_left {n : Nat} (c : Int) (f : Fin n → Int) :
    sumFin (fun i => c * f i) = c * sumFin f := by
  unfold sumFin
  rw [← sumRange_mul_left]
  apply sumRange_congr
  intro i hi
  rw [dite_of_true hi, dite_of_true hi]

theorem sumFin_indicator {n : Nat} (target : Fin n) (v : Int) :
    sumFin (fun i => if i = target then v else 0) = v := by
  unfold sumFin
  have heq : sumRange n (fun i => if h : i < n then (if (⟨i, h⟩ : Fin n) = target then v else 0) else 0) =
             sumRange n (fun i => if i = target.val then v else 0) := by
    apply sumRange_congr
    intro i hi
    rw [dite_of_true hi]
    by_cases h : i = target.val
    · have hf : (⟨i, hi⟩ : Fin n) = target := Fin.ext h
      rw [ite_of_true hf, ite_of_true h]
    · have hf : (⟨i, hi⟩ : Fin n) ≠ target := fun he => h (congrArg Fin.val he)
      rw [ite_of_false hf, ite_of_false h]
  rw [heq]
  exact sumRange_indicator n target.val target.isLt v

/-- Exact double-sum split `∑_{t < 64} f t = ∑_{a < 4} ∑_{b < 16} f (16 * a + b)`. -/
private theorem sumRange_64_split (f : Nat → Int) :
    sumRange 64 f = sumRange 4 (fun a => sumRange 16 (fun b => f (16 * a + b))) := by
  have hshift : ∀ base m : Nat,
      sumRange (base + m) f = sumRange base f + sumRange m (fun j => f (base + j)) := by
    intro base m
    induction m with
    | zero =>
        rw [Nat.add_zero]; unfold sumRange; omega
    | succ m ih =>
        have hstep : base + (m + 1) = (base + m) + 1 := by omega
        rw [hstep]
        show sumRange (base + m) f + f (base + m) = sumRange base f + (sumRange m (fun j => f (base + j)) + f (base + m))
        rw [ih]; omega
  have hmul : ∀ k : Nat,
      sumRange (16 * k) f = sumRange k (fun a => sumRange 16 (fun b => f (16 * a + b))) := by
    intro k
    induction k with
    | zero => rfl
    | succ k ih =>
        have hstep : 16 * (k + 1) = 16 * k + 16 := by omega
        rw [hstep, hshift (16 * k) 16, ih]
        rfl
  exact hmul 4

theorem kron4x16_matMul (A1 A2 : Fin 4 → Fin 4 → Int) (B1 B2 : Fin 16 → Fin 16 → Int)
    (r c : Fin 64) :
    matMul (kron4x16 A1 B1) (kron4x16 A2 B2) r c =
    kron4x16 (matMul A1 A2) (matMul B1 B2) r c := by
  unfold matMul kron4x16 sumFin
  rw [sumRange_64_split]
  let ra : Fin 4 := ⟨r.val / 16, by omega⟩
  let rb : Fin 16 := ⟨r.val % 16, by omega⟩
  let ca : Fin 4 := ⟨c.val / 16, by omega⟩
  let cb : Fin 16 := ⟨c.val % 16, by omega⟩
  have hinner : ∀ a : Nat, ∀ ha : a < 4,
      sumRange 16 (fun b =>
        if h : 16 * a + b < 64 then
          A1 ra ⟨(16 * a + b) / 16, by omega⟩ * B1 rb ⟨(16 * a + b) % 16, by omega⟩ *
          (A2 ⟨(16 * a + b) / 16, by omega⟩ ca * B2 ⟨(16 * a + b) % 16, by omega⟩ cb)
        else 0) =
      (A1 ra ⟨a, ha⟩ * A2 ⟨a, ha⟩ ca) *
      sumRange 16 (fun b => if hb : b < 16 then B1 rb ⟨b, hb⟩ * B2 ⟨b, hb⟩ cb else 0) := by
    intro a ha
    rw [← sumRange_mul_left]
    apply sumRange_congr
    intro b hb
    have hlt : 16 * a + b < 64 := by omega
    rw [dite_of_true hlt, dite_of_true hb]
    have hdiv_v : (16 * a + b) / 16 = a := by omega
    have hmod_v : (16 * a + b) % 16 = b := by omega
    have hdiv : (⟨(16 * a + b) / 16, by omega⟩ : Fin 4) = ⟨a, ha⟩ := Fin.ext hdiv_v
    have hmod : (⟨(16 * a + b) % 16, by omega⟩ : Fin 16) = ⟨b, hb⟩ := Fin.ext hmod_v
    rw [hdiv, hmod]
    rw [Int.mul_assoc, Int.mul_left_comm (B1 rb ⟨b, hb⟩) (A2 ⟨a, ha⟩ ca), ← Int.mul_assoc]
  have houter :
      sumRange 4 (fun a => sumRange 16 (fun b =>
        if h : 16 * a + b < 64 then
          A1 ra ⟨(16 * a + b) / 16, by omega⟩ * B1 rb ⟨(16 * a + b) % 16, by omega⟩ *
          (A2 ⟨(16 * a + b) / 16, by omega⟩ ca * B2 ⟨(16 * a + b) % 16, by omega⟩ cb)
        else 0)) =
      sumRange 4 (fun a =>
        (if ha : a < 4 then A1 ra ⟨a, ha⟩ * A2 ⟨a, ha⟩ ca else 0) *
        sumRange 16 (fun b => if hb : b < 16 then B1 rb ⟨b, hb⟩ * B2 ⟨b, hb⟩ cb else 0)) := by
    apply sumRange_congr
    intro a ha
    rw [dite_of_true ha]
    exact hinner a ha
  rw [houter]
  have hpull : ∀ k : Nat, ∀ (g : Nat → Int) (C : Int),
      sumRange k (fun a => g a * C) = sumRange k g * C := by
    intro k g C
    induction k with
    | zero => show (0 : Int) = 0 * C; rw [Int.zero_mul]
    | succ k ih =>
        show sumRange k (fun a => g a * C) + g k * C = (sumRange k g + g k) * C
        rw [ih, Int.add_mul]
  exact hpull 4 _ _

theorem kron4x16_trans (A : Fin 4 → Fin 4 → Int) (B : Fin 16 → Fin 16 → Int) (r c : Fin 64) :
    matTrans (kron4x16 A B) r c = kron4x16 (matTrans A) (matTrans B) r c := rfl

/-- **Theorem B.1 (Exact Orthogonality & Non-Symmetry of `H_4`, `Had.16.3`, `U_64`, `B_16`):** -/
theorem H4_orthog_right : ∀ r c : Fin 4, matMul H4 (matTrans H4) r c = scaleId 4 4 r c := by decide
theorem H4_orthog_left : ∀ r c : Fin 4, matMul (matTrans H4) H4 r c = scaleId 4 4 r c := by decide
theorem Had163_orthog_right : ∀ r c : Fin 16, matMul Had163 (matTrans Had163) r c = scaleId 16 16 r c := by decide
theorem Had163_orthog_left : ∀ r c : Fin 16, matMul (matTrans Had163) Had163 r c = scaleId 16 16 r c := by decide

theorem Had163_not_symm : ∃ r c : Fin 16, Had163 r c ≠ Had163 c r :=
  ⟨⟨9, by omega⟩, ⟨1, by omega⟩, by decide⟩

theorem Had163_not_involutive : ∃ r c : Fin 16, matMul Had163 Had163 r c ≠ scaleId 16 16 r c :=
  ⟨⟨1, by omega⟩, ⟨1, by omega⟩, by decide⟩

private theorem kron4x16_scaleId (s1 s2 : Int) (r c : Fin 64) :
    kron4x16 (scaleId 4 s1) (scaleId 16 s2) r c = scaleId 64 (s1 * s2) r c := by
  unfold kron4x16 scaleId
  by_cases hrc : r.val = c.val
  · have hdiv : r.val / 16 = c.val / 16 := by omega
    have hmod : r.val % 16 = c.val % 16 := by omega
    rw [ite_of_true hdiv, ite_of_true hmod, ite_of_true hrc]
  · rw [ite_of_false hrc]
    by_cases hdiv : r.val / 16 = c.val / 16
    · have hmod : r.val % 16 ≠ c.val % 16 := by omega
      rw [ite_of_true hdiv, ite_of_false hmod, Int.mul_zero]
    · rw [ite_of_false hdiv, Int.zero_mul]

theorem U64_orthog_right (r c : Fin 64) :
    matMul U64_int (matTrans U64_int) r c = scaleId 64 64 r c := by
  unfold U64_int
  have ht : matTrans (kron4x16 H4 Had163) = kron4x16 (matTrans H4) (matTrans Had163) := rfl
  rw [ht, kron4x16_matMul]
  have h4 : matMul H4 (matTrans H4) = scaleId 4 4 := funext (fun a => funext (H4_orthog_right a))
  have h16 : matMul Had163 (matTrans Had163) = scaleId 16 16 := funext (fun a => funext (Had163_orthog_right a))
  rw [h4, h16]
  exact kron4x16_scaleId 4 16 r c

theorem U64_orthog_left (r c : Fin 64) :
    matMul (matTrans U64_int) U64_int r c = scaleId 64 64 r c := by
  unfold U64_int
  have ht : matTrans (kron4x16 H4 Had163) = kron4x16 (matTrans H4) (matTrans Had163) := rfl
  rw [ht, kron4x16_matMul]
  have h4 : matMul (matTrans H4) H4 = scaleId 4 4 := funext (fun a => funext (H4_orthog_left a))
  have h16 : matMul (matTrans Had163) Had163 = scaleId 16 16 := funext (fun a => funext (Had163_orthog_left a))
  rw [h4, h16]
  exact kron4x16_scaleId 4 16 r c

theorem B16_orthog_right (r c : Fin 64) :
    matMul B16_int (matTrans B16_int) r c = scaleId 64 64 r c := by
  unfold matMul matTrans B16_int
  have hpull : sumFin (fun t => (2 * kron4x16 I4 Had163 r t) * (2 * kron4x16 I4 Had163 c t)) =
               4 * matMul (kron4x16 I4 Had163) (matTrans (kron4x16 I4 Had163)) r c := by
    unfold matMul matTrans
    rw [← sumFin_mul_left]
    apply sumFin_congr
    intro t
    rw [Int.mul_assoc, Int.mul_left_comm (kron4x16 I4 Had163 r t) 2, ← Int.mul_assoc]; rfl
  rw [hpull]
  have ht : matTrans (kron4x16 I4 Had163) = kron4x16 (matTrans I4) (matTrans Had163) := rfl
  rw [ht, kron4x16_matMul]
  have hI4 : matMul I4 (matTrans I4) = scaleId 4 1 := by
    funext a b
    have hd : ∀ x y : Fin 4, matMul I4 (matTrans I4) x y = scaleId 4 1 x y := by decide
    exact hd a b
  have h16 : matMul Had163 (matTrans Had163) = scaleId 16 16 := funext (fun a => funext (Had163_orthog_right a))
  rw [hI4, h16, kron4x16_scaleId]
  unfold scaleId
  by_cases hrc : r.val = c.val
  · rw [ite_of_true hrc, ite_of_true hrc]; omega
  · rw [ite_of_false hrc, ite_of_false hrc]; omega

theorem B16_orthog_left (r c : Fin 64) :
    matMul (matTrans B16_int) B16_int r c = scaleId 64 64 r c := by
  unfold matMul matTrans B16_int
  have hpull : sumFin (fun t => (2 * kron4x16 I4 Had163 t r) * (2 * kron4x16 I4 Had163 t c)) =
               4 * matMul (matTrans (kron4x16 I4 Had163)) (kron4x16 I4 Had163) r c := by
    unfold matMul matTrans
    rw [← sumFin_mul_left]
    apply sumFin_congr
    intro t
    rw [Int.mul_assoc, Int.mul_left_comm (kron4x16 I4 Had163 t r) 2, ← Int.mul_assoc]; rfl
  rw [hpull]
  have ht : matTrans (kron4x16 I4 Had163) = kron4x16 (matTrans I4) (matTrans Had163) := rfl
  rw [ht, kron4x16_matMul]
  have hI4 : matMul (matTrans I4) I4 = scaleId 4 1 := by
    funext a b
    have hd : ∀ x y : Fin 4, matMul (matTrans I4) I4 x y = scaleId 4 1 x y := by decide
    exact hd a b
  have h16 : matMul (matTrans Had163) Had163 = scaleId 16 16 := funext (fun a => funext (Had163_orthog_left a))
  rw [hI4, h16, kron4x16_scaleId]
  unfold scaleId
  by_cases hrc : r.val = c.val
  · rw [ite_of_true hrc, ite_of_true hrc]; omega
  · rw [ite_of_false hrc, ite_of_false hrc]; omega

/-- **Theorem B.2 (Exact Kronecker Factorization `2 * U64_int = H4mix_int · B16_int`, i.e. `U_64 = ((1/2) H_4 ⊗ I_16) ∘ B_16`):** -/
theorem U64_kronecker_factorization (r c : Fin 64) :
    2 * U64_int r c = matMul H4mix_int B16_int r c := by
  unfold matMul H4mix_int B16_int U64_int
  have hpull : sumFin (fun t => kron4x16 H4 I16 r t * (2 * kron4x16 I4 Had163 t c)) =
               2 * matMul (kron4x16 H4 I16) (kron4x16 I4 Had163) r c := by
    unfold matMul
    rw [← sumFin_mul_left]
    apply sumFin_congr
    intro t
    rw [Int.mul_left_comm]
  rw [hpull, kron4x16_matMul]
  have h4 : matMul H4 I4 = H4 := by
    funext a b
    have hd : ∀ x y : Fin 4, matMul H4 I4 x y = H4 x y := by decide
    exact hd a b
  have h16 : matMul I16 Had163 = Had163 := by
    funext a b
    have hd : ∀ x y : Fin 16, matMul I16 Had163 x y = Had163 x y := by decide
    exact hd a b
  rw [h4, h16]

/-- **Theorem B.3 (Exact `2x` Tighter Walsh Cross-Coherence of `Had.16.3` & `U_64` vs `H_16` & `H_64`):** -/
theorem Had163_walsh_coherence_half :
    ∀ r c : Fin 16, 9 ≤ r.val →
      -8 ≤ matMul Had163 (matTrans H16) r c ∧ matMul Had163 (matTrans H16) r c ≤ 8 := by
  decide

private theorem H64_eq_kron_H4_H16 : ∀ r c : Fin 64, H64 r c = kron4x16 H4 H16 r c := by decide

theorem U64_walsh_coherence_half (r c : Fin 64) (hr : 9 ≤ r.val % 16) :
    -32 ≤ matMul U64_int (matTrans H64) r c ∧ matMul U64_int (matTrans H64) r c ≤ 32 := by
  have h64 : matTrans H64 = kron4x16 (matTrans H4) (matTrans H16) := by
    funext a b
    unfold matTrans
    rw [H64_eq_kron_H4_H16 b a]
    rfl
  unfold U64_int
  rw [h64, kron4x16_matMul]
  have h4 : matMul H4 (matTrans H4) = scaleId 4 4 := funext (fun a => funext (H4_orthog_right a))
  rw [h4]
  unfold kron4x16 scaleId
  have h16 := Had163_walsh_coherence_half ⟨r.val % 16, by omega⟩ ⟨c.val % 16, by omega⟩ hr
  by_cases hdiv : r.val / 16 = c.val / 16
  · rw [ite_of_true hdiv]
    exact ⟨by omega, by omega⟩
  · rw [ite_of_false hdiv, Int.zero_mul]
    exact ⟨by omega, by omega⟩

/-! ### Exact Block-16 and Block-64 Scale Overheads `S16`, `S64` & Single-Spike Theorems -/

def maxInt (a b : Int) : Int := if a ≤ b then b else a

theorem maxInt_ge_left (a b : Int) : a ≤ maxInt a b := by
  unfold maxInt; split <;> omega

theorem maxInt_ge_right (a b : Int) : b ≤ maxInt a b := by
  unfold maxInt; split <;> omega

theorem maxInt_le {a b c : Int} (ha : a ≤ c) (hb : b ≤ c) : maxInt a b ≤ c := by
  unfold maxInt; split <;> omega

def maxRange : Nat → (Nat → Int) → Int
  | 0, _ => 0
  | k + 1, f => maxInt (maxRange k f) (f k)

theorem maxRange_nonneg (k : Nat) (f : Nat → Int) : 0 ≤ maxRange k f := by
  induction k with
  | zero => exact Int.le_refl 0
  | succ k ih =>
      unfold maxRange
      exact Int.le_trans ih (maxInt_ge_left _ _)

theorem maxRange_ge (k i : Nat) (hi : i < k) (f : Nat → Int) : f i ≤ maxRange k f := by
  induction k with
  | zero => omega
  | succ k ih =>
      unfold maxRange
      by_cases hik : i = k
      · rw [hik]; exact maxInt_ge_right _ _
      · exact Int.le_trans (ih (by omega)) (maxInt_ge_left _ _)

theorem maxRange_le (k : Nat) (f : Nat → Int) (M : Int) (hM : 0 ≤ M)
    (hall : ∀ i, i < k → f i ≤ M) : maxRange k f ≤ M := by
  induction k with
  | zero => exact hM
  | succ k ih =>
      unfold maxRange
      exact maxInt_le (ih (fun i hi => hall i (by omega))) (hall k (by omega))

theorem maxRange_eq_of_const (k : Nat) (hk : 0 < k) (f : Nat → Int) (M : Int) (hM : 0 ≤ M)
    (hall : ∀ i, i < k → f i = M) : maxRange k f = M := by
  have hle : maxRange k f ≤ M := maxRange_le k f M hM (fun i hi => by rw [hall i hi]; exact Int.le_refl M)
  have hge : M ≤ maxRange k f := by
    have h0 := maxRange_ge k 0 hk f
    rw [hall 0 hk] at h0
    exact h0
  omega

theorem maxRange_eq_of_ub_and_hit (k : Nat) (f : Nat → Int) (M : Int) (hM : 0 ≤ M)
    (hub : ∀ i, i < k → f i ≤ M) (hhit : ∃ i, i < k ∧ f i = M) : maxRange k f = M := by
  have hle : maxRange k f ≤ M := maxRange_le k f M hM hub
  rcases hhit with ⟨i, hi, hfi⟩
  have hge : M ≤ maxRange k f := by
    have hg := maxRange_ge k i hi f
    rw [hfi] at hg
    exact hg
  omega

/-- Maximum absolute coordinate inside 16-block `b ∈ Fin 4`. -/
def blkMaxAbs (y : Fin 64 → Int) (b : Fin 4) : Int :=
  maxRange 16 (fun j => if hj : j < 16 then intAbs (y ⟨16 * b.val + j, by omega⟩) else 0)

/-- Maximum absolute coordinate across the entire 64-vector `y`. -/
def allMaxAbs (y : Fin 64 → Int) : Int :=
  maxRange 4 (fun b => if hb : b < 4 then blkMaxAbs y ⟨b, hb⟩ else 0)

/-- Uniform block-16 scale overhead `S_{16}(y) = ∑_{b=0}^3 (max_{j<16} |y^{(b)}_j|)^2`. -/
def S16 (y : Fin 64 → Int) : Int :=
  sumFin (fun b : Fin 4 => blkMaxAbs y b * blkMaxAbs y b)

/-- Uniform block-64 scale overhead `S_{64}(y) = 4 * (max_{j<64} |y_j|)^2` (same per-16-block scale). -/
def S64 (y : Fin 64 → Int) : Int :=
  4 * (allMaxAbs y * allMaxAbs y)

theorem blkMaxAbs_nonneg (y : Fin 64 → Int) (b : Fin 4) : 0 ≤ blkMaxAbs y b :=
  maxRange_nonneg 16 _

theorem blkMaxAbs_le_allMaxAbs (y : Fin 64 → Int) (b : Fin 4) : blkMaxAbs y b ≤ allMaxAbs y := by
  unfold allMaxAbs
  have h := maxRange_ge 4 b.val b.isLt (fun a => if ha : a < 4 then blkMaxAbs y ⟨a, ha⟩ else 0)
  rw [dite_of_true b.isLt] at h
  exact h

/-- **Theorem B.4 (Universal Scale Dominance `S_{16}(y) ≤ S_{64}(y)`):** -/
theorem S16_le_S64 (y : Fin 64 → Int) : S16 y ≤ S64 y := by
  unfold S16 S64
  rw [sumFin4_eq]
  have hsq : ∀ b : Fin 4, blkMaxAbs y b * blkMaxAbs y b ≤ allMaxAbs y * allMaxAbs y := by
    intro b
    have hnn := blkMaxAbs_nonneg y b
    have hle := blkMaxAbs_le_allMaxAbs y b
    have hnnA : 0 ≤ allMaxAbs y := Int.le_trans hnn hle
    have h1 := mul_le_mul_of_nonneg_right' hle hnn
    have h2 : allMaxAbs y * blkMaxAbs y b ≤ allMaxAbs y * allMaxAbs y := by
      rw [Int.mul_comm (allMaxAbs y) (blkMaxAbs y b), Int.mul_comm (allMaxAbs y) (allMaxAbs y)]
      exact mul_le_mul_of_nonneg_right' hle hnnA
    omega
  have h0 := hsq ⟨0, by omega⟩
  have h1 := hsq ⟨1, by omega⟩
  have h2 := hsq ⟨2, by omega⟩
  have h3 := hsq ⟨3, by omega⟩
  omega

/-- Standard basis spike `M * e_k` in dimension 64. -/
def spikeVec (M : Int) (k : Fin 64) (j : Fin 64) : Int :=
  if j = k then M else 0

private theorem matVec_spike (Mat : Fin 64 → Fin 64 → Int) (M : Int) (k r : Fin 64) :
    matVec Mat (spikeVec M k) r = Mat r k * M := by
  unfold matVec spikeVec
  have h : (fun c : Fin 64 => Mat r c * (if c = k then M else 0)) =
           (fun c : Fin 64 => if c = k then Mat r k * M else 0) := by
    funext c
    by_cases hck : c = k
    · rw [ite_of_true hck, ite_of_true hck, hck]
    · rw [ite_of_false hck, ite_of_false hck, Int.mul_zero]
  rw [h]
  exact sumFin_indicator k (Mat r k * M)

private theorem H4_abs_one (r c : Fin 4) : intAbs (H4 r c) = 1 := by
  unfold H4 hadWalsh
  split
  · rfl
  · rfl

private theorem Had163_abs_one (r c : Fin 16) : intAbs (Had163 r c) = 1 := by
  unfold Had163
  split
  · rfl
  · rfl

/-- **Theorem B.5 (Single-Spike Zero Cross-Block Leakage for `B_16` vs All-4-Block Leakage for `U_64`):** -/
theorem B16_spike_zero_leakage (M : Int) (k r : Fin 64) (hdiff : r.val / 16 ≠ k.val / 16) :
    matVec B16_int (spikeVec M k) r = 0 := by
  rw [matVec_spike]
  unfold B16_int kron4x16 I4 matId
  rw [ite_of_false hdiff, Int.zero_mul, Int.mul_zero, Int.zero_mul]

theorem B16_spike_abs (M : Int) (hM : 0 ≤ M) (k r : Fin 64) :
    intAbs (matVec B16_int (spikeVec M k) r) = if r.val / 16 = k.val / 16 then 2 * M else 0 := by
  rw [matVec_spike]
  unfold B16_int kron4x16 I4 matId
  by_cases hsame : r.val / 16 = k.val / 16
  · rw [ite_of_true hsame, ite_of_true hsame, Int.one_mul, intAbs_mul, intAbs_mul,
        intAbs_eq_of_nonneg (by omega : (0 : Int) ≤ 2), Had163_abs_one, intAbs_eq_of_nonneg hM, Int.mul_one]
  · rw [ite_of_false hsame, ite_of_false hsame, Int.zero_mul, Int.mul_zero, Int.zero_mul]; rfl

theorem U64_spike_abs (M : Int) (hM : 0 ≤ M) (k r : Fin 64) :
    intAbs (matVec U64_int (spikeVec M k) r) = M := by
  rw [matVec_spike]
  unfold U64_int kron4x16
  rw [intAbs_mul, intAbs_mul, H4_abs_one, Had163_abs_one, intAbs_eq_of_nonneg hM,
      Int.one_mul, Int.one_mul]

private theorem blkMaxAbs_B16_spike (M : Int) (hM : 0 ≤ M) (k : Fin 64) (b : Fin 4) :
    blkMaxAbs (matVec B16_int (spikeVec M k)) b = if b.val = k.val / 16 then 2 * M else 0 := by
  unfold blkMaxAbs
  by_cases hb : b.val = k.val / 16
  · rw [ite_of_true hb]
    apply maxRange_eq_of_const 16 (by omega) _ (2 * M) (by omega)
    intro j hj
    rw [dite_of_true hj, B16_spike_abs M hM k ⟨16 * b.val + j, by omega⟩]
    have hdiv : (16 * b.val + j) / 16 = k.val / 16 := by omega
    rw [ite_of_true hdiv]
  · rw [ite_of_false hb]
    apply maxRange_eq_of_const 16 (by omega) _ 0 (by omega)
    intro j hj
    rw [dite_of_true hj, B16_spike_abs M hM k ⟨16 * b.val + j, by omega⟩]
    have hdiv : (16 * b.val + j) / 16 ≠ k.val / 16 := by omega
    rw [ite_of_false hdiv]

private theorem blkMaxAbs_U64_spike (M : Int) (hM : 0 ≤ M) (k : Fin 64) (b : Fin 4) :
    blkMaxAbs (matVec U64_int (spikeVec M k)) b = M := by
  unfold blkMaxAbs
  apply maxRange_eq_of_const 16 (by omega) _ M hM
  intro j hj
  rw [dite_of_true hj, U64_spike_abs M hM k ⟨16 * b.val + j, by omega⟩]

/-- **Theorem B.6 (Single-Spike Exact `g=16` Tie & `g=64` Peak/RMS Compression Law):** -/
theorem spike_S16_B16_eq (M : Int) (hM : 0 ≤ M) (k : Fin 64) :
    S16 (matVec B16_int (spikeVec M k)) = 4 * (M * M) := by
  unfold S16
  have h : (fun b : Fin 4 => blkMaxAbs (matVec B16_int (spikeVec M k)) b *
                             blkMaxAbs (matVec B16_int (spikeVec M k)) b) =
           (fun b : Fin 4 => if b = ⟨k.val / 16, by omega⟩ then 4 * (M * M) else 0) := by
    funext b
    rw [blkMaxAbs_B16_spike M hM k b]
    by_cases hb : b.val = k.val / 16
    · have hfe : b = ⟨k.val / 16, by omega⟩ := Fin.ext hb
      rw [ite_of_true hb, ite_of_true hfe]
      rw [Int.mul_assoc, Int.mul_left_comm M 2 M, ← Int.mul_assoc]; rfl
    · have hfn : b ≠ ⟨k.val / 16, by omega⟩ := fun he => hb (congrArg Fin.val he)
      rw [ite_of_false hb, ite_of_false hfn]; rfl
  rw [h]
  exact sumFin_indicator ⟨k.val / 16, by omega⟩ (4 * (M * M))

theorem spike_S16_U64_eq (M : Int) (hM : 0 ≤ M) (k : Fin 64) :
    S16 (matVec U64_int (spikeVec M k)) = 4 * (M * M) := by
  unfold S16
  have h : (fun b : Fin 4 => blkMaxAbs (matVec U64_int (spikeVec M k)) b *
                             blkMaxAbs (matVec U64_int (spikeVec M k)) b) =
           (fun _ : Fin 4 => M * M) := by
    funext b
    rw [blkMaxAbs_U64_spike M hM k b]
  rw [h, sumFin4_eq]
  omega

theorem spike_S16_tie (M : Int) (hM : 0 ≤ M) (k : Fin 64) :
    S16 (matVec U64_int (spikeVec M k)) = S16 (matVec B16_int (spikeVec M k)) := by
  rw [spike_S16_U64_eq M hM k, spike_S16_B16_eq M hM k]

theorem spike_S64_U64_eq (M : Int) (hM : 0 ≤ M) (k : Fin 64) :
    S64 (matVec U64_int (spikeVec M k)) = 4 * (M * M) := by
  unfold S64 allMaxAbs
  have hall : maxRange 4 (fun b => if hb : b < 4 then blkMaxAbs (matVec U64_int (spikeVec M k)) ⟨b, hb⟩ else 0) = M := by
    apply maxRange_eq_of_const 4 (by omega) _ M hM
    intro b hb
    rw [dite_of_true hb, blkMaxAbs_U64_spike M hM k ⟨b, hb⟩]
  rw [hall]

theorem spike_S64_B16_eq (M : Int) (hM : 0 ≤ M) (k : Fin 64) :
    S64 (matVec B16_int (spikeVec M k)) = 16 * (M * M) := by
  unfold S64 allMaxAbs
  have hall : maxRange 4 (fun b => if hb : b < 4 then blkMaxAbs (matVec B16_int (spikeVec M k)) ⟨b, hb⟩ else 0) = 2 * M := by
    apply maxRange_eq_of_ub_and_hit 4 _ (2 * M) (by omega)
    · intro b hb
      rw [dite_of_true hb, blkMaxAbs_B16_spike M hM k ⟨b, hb⟩]
      split <;> omega
    · refine ⟨k.val / 16, by omega, ?_⟩
      rw [dite_of_true (by omega : k.val / 16 < 4), blkMaxAbs_B16_spike M hM k ⟨k.val / 16, by omega⟩, ite_of_true rfl]
  rw [hall]
  calc 4 * (2 * M * (2 * M)) = 4 * (4 * (M * M)) := by
        congr 1; rw [Int.mul_assoc, Int.mul_left_comm M 2 M, ← Int.mul_assoc]; rfl
    _ = 16 * (M * M) := by rw [← Int.mul_assoc]; rfl

theorem spike_S64_I64_eq (M : Int) (hM : 0 ≤ M) (k : Fin 64) :
    S64 (matVec I64_8 (spikeVec M k)) = 256 * (M * M) := by
  have hI : ∀ r : Fin 64, intAbs (matVec I64_8 (spikeVec M k) r) = if r.val = k.val then 8 * M else 0 := by
    intro r
    rw [matVec_spike]
    unfold I64_8 scaleId
    by_cases h : r.val = k.val
    · rw [ite_of_true h, ite_of_true h, intAbs_eq_of_nonneg (by omega)]
    · rw [ite_of_false h, ite_of_false h, Int.zero_mul]; rfl
  have hblk : ∀ b : Fin 4, blkMaxAbs (matVec I64_8 (spikeVec M k)) b = if b.val = k.val / 16 then 8 * M else 0 := by
    intro b
    unfold blkMaxAbs
    by_cases hb : b.val = k.val / 16
    · rw [ite_of_true hb]
      apply maxRange_eq_of_ub_and_hit 16 _ (8 * M) (by omega)
      · intro j hj
        rw [dite_of_true hj, hI ⟨16 * b.val + j, by omega⟩]
        split <;> omega
      · refine ⟨k.val % 16, by omega, ?_⟩
        rw [dite_of_true (by omega : k.val % 16 < 16), hI ⟨16 * b.val + k.val % 16, by omega⟩]
        have he : 16 * b.val + k.val % 16 = k.val := by omega
        rw [ite_of_true he]
    · rw [ite_of_false hb]
      apply maxRange_eq_of_const 16 (by omega) _ 0 (by omega)
      intro j hj
      rw [dite_of_true hj, hI ⟨16 * b.val + j, by omega⟩]
      have hne : 16 * b.val + j ≠ k.val := by omega
      rw [ite_of_false hne]
  unfold S64 allMaxAbs
  have hall : maxRange 4 (fun b => if hb : b < 4 then blkMaxAbs (matVec I64_8 (spikeVec M k)) ⟨b, hb⟩ else 0) = 8 * M := by
    apply maxRange_eq_of_ub_and_hit 4 _ (8 * M) (by omega)
    · intro b hb
      rw [dite_of_true hb, hblk ⟨b, hb⟩]
      split <;> omega
    · refine ⟨k.val / 16, by omega, ?_⟩
      rw [dite_of_true (by omega : k.val / 16 < 4), hblk ⟨k.val / 16, by omega⟩, ite_of_true rfl]
  rw [hall]
  calc 4 * (8 * M * (8 * M)) = 4 * (64 * (M * M)) := by
        congr 1; rw [Int.mul_assoc, Int.mul_left_comm M 8 M, ← Int.mul_assoc]; rfl
    _ = 256 * (M * M) := by rw [← Int.mul_assoc]; rfl

theorem spike_S64_strict_compression (M : Int) (hM : 0 < M) (k : Fin 64) :
    S64 (matVec U64_int (spikeVec M k)) < S64 (matVec B16_int (spikeVec M k)) ∧
    S64 (matVec B16_int (spikeVec M k)) < S64 (matVec I64_8 (spikeVec M k)) := by
  have hnn : 0 ≤ M := by omega
  rw [spike_S64_U64_eq M hnn k, spike_S64_B16_eq M hnn k, spike_S64_I64_eq M hnn k]
  have hsq : 0 < M * M := Int.mul_pos hM hM
  exact ⟨by omega, by omega⟩

/-- **Theorem B.7 (Post-`B_16` `H_4` Leakage of a Single Sub-Block-0 Outlier `M` -> `M/2` Across All 4 Blocks):** -/
theorem H4mix_postB16_spike_leakage (M : Int) (hM : 0 ≤ M) :
    (∀ b : Fin 4, blkMaxAbs (matVec H4mix_int (spikeVec M ⟨0, by omega⟩)) b = M) ∧
    S16 (matVec H4mix_int (spikeVec M ⟨0, by omega⟩)) = 4 * (M * M) := by
  have hval : ∀ r : Fin 64, intAbs (matVec H4mix_int (spikeVec M ⟨0, by omega⟩) r) =
      if r.val % 16 = 0 then M else 0 := by
    intro r
    rw [matVec_spike]
    unfold H4mix_int kron4x16 I16 matId
    by_cases hm : r.val % 16 = 0
    · have hm' : (⟨r.val % 16, by omega⟩ : Fin 16).val = (⟨(⟨0, by omega⟩ : Fin 64).val % 16, by omega⟩ : Fin 16).val := hm
      rw [ite_of_true hm', ite_of_true hm, Int.mul_one, intAbs_mul, H4_abs_one, intAbs_eq_of_nonneg hM, Int.one_mul]
    · have hm' : ¬ ((⟨r.val % 16, by omega⟩ : Fin 16).val = (⟨(⟨0, by omega⟩ : Fin 64).val % 16, by omega⟩ : Fin 16).val) := hm
      rw [ite_of_false hm', ite_of_false hm, Int.mul_zero, Int.zero_mul]; rfl
  have hblk : ∀ b : Fin 4, blkMaxAbs (matVec H4mix_int (spikeVec M ⟨0, by omega⟩)) b = M := by
    intro b
    unfold blkMaxAbs
    apply maxRange_eq_of_ub_and_hit 16 _ M hM
    · intro j hj
      rw [dite_of_true hj, hval ⟨16 * b.val + j, by omega⟩]
      split <;> omega
    · refine ⟨0, by omega, ?_⟩
      rw [dite_of_true (by omega : 0 < 16), hval ⟨16 * b.val + 0, by omega⟩]
      have h0 : (16 * b.val + 0) % 16 = 0 := by omega
      rw [ite_of_true h0]
  constructor
  · exact hblk
  · unfold S16
    have hfun : (fun b : Fin 4 => blkMaxAbs (matVec H4mix_int (spikeVec M ⟨0, by omega⟩)) b *
                                  blkMaxAbs (matVec H4mix_int (spikeVec M ⟨0, by omega⟩)) b) =
                (fun _ : Fin 4 => M * M) := by
      funext b; rw [hblk b]
    rw [hfun, sumFin4_eq]
    omega

/-! ### Theorem B.8: Universal Simultaneous `g=16` Dilution vs `g=64` Compression Theorem -/

/-- Exact parametric family `xParam M b ∈ Z^{64}` combining a spike `8*M*e_0` in block 0
    with an `H_4`-coherent background `b` across blocks. -/
def xBgUnit (c : Fin 64) : Int :=
  sumFin (fun j : Fin 4 => H4 ⟨c.val / 16, by omega⟩ j * Had163 ⟨j.val, by omega⟩ ⟨c.val % 16, by omega⟩)

def xParam (M b : Int) (c : Fin 64) : Int :=
  8 * M * (if c = ⟨0, by omega⟩ then 1 else 0) + b * xBgUnit c

private theorem Had163_col0_one : ∀ j : Fin 16, Had163 j ⟨0, by omega⟩ = 1 := by decide
private theorem H4_col0_one : ∀ a : Fin 4, H4 a ⟨0, by omega⟩ = 1 := by decide

private theorem B16_e0_eval (r : Fin 64) :
    matVec B16_int (fun c => if c = ⟨0, by omega⟩ then 1 else 0) r =
      if r.val / 16 = 0 then 2 else 0 := by
  have hs := matVec_spike B16_int 1 ⟨0, by omega⟩ r
  unfold spikeVec at hs
  rw [hs, Int.mul_one]
  unfold B16_int kron4x16 I4 matId
  have h016 : (⟨(⟨0, by omega⟩ : Fin 64).val % 16, by omega⟩ : Fin 16) = ⟨0, by omega⟩ := Fin.ext rfl
  have h04v : (⟨(⟨0, by omega⟩ : Fin 64).val / 16, by omega⟩ : Fin 4).val = 0 := Nat.zero_div 16
  rw [h016, Had163_col0_one ⟨r.val % 16, by omega⟩, Int.mul_one, h04v]
  by_cases h0 : r.val / 16 = 0
  · rw [ite_of_true h0, ite_of_true h0]; exact Int.mul_one 2
  · rw [ite_of_false h0, ite_of_false h0]; exact Int.mul_zero 2

private theorem U64_e0_eval (r : Fin 64) :
    matVec U64_int (fun c => if c = ⟨0, by omega⟩ then 1 else 0) r = 1 := by
  have hs := matVec_spike U64_int 1 ⟨0, by omega⟩ r
  unfold spikeVec at hs
  rw [hs, Int.mul_one]
  unfold U64_int kron4x16
  have h04 : (⟨(⟨0, by omega⟩ : Fin 64).val / 16, by omega⟩ : Fin 4) = ⟨0, by omega⟩ := Fin.ext (Nat.zero_div 16)
  have h016 : (⟨(⟨0, by omega⟩ : Fin 64).val % 16, by omega⟩ : Fin 16) = ⟨0, by omega⟩ := Fin.ext rfl
  rw [h04, h016, H4_col0_one ⟨r.val / 16, by omega⟩, Had163_col0_one ⟨r.val % 16, by omega⟩]
  exact Int.one_mul 1

private theorem B16_xBgUnit_eval (r : Fin 64) :
    matVec B16_int xBgUnit r =
      if h : r.val % 16 < 4 then 32 * H4 ⟨r.val / 16, by omega⟩ ⟨r.val % 16, h⟩ else 0 := by
  unfold matVec sumFin
  rw [sumRange_64_split]
  let ra : Fin 4 := ⟨r.val / 16, by omega⟩
  let rb : Fin 16 := ⟨r.val % 16, by omega⟩
  have hblk : ∀ a : Nat, a < 4 →
      sumRange 16 (fun b => if h : 16 * a + b < 64 then B16_int r ⟨16 * a + b, h⟩ * xBgUnit ⟨16 * a + b, h⟩ else 0) =
      if a = r.val / 16 then
        (if h : r.val % 16 < 4 then 32 * H4 ra ⟨r.val % 16, h⟩ else 0)
      else 0 := by
    intro a ha
    by_cases hsame : a = r.val / 16
    · rw [ite_of_true hsame]
      have hterm : ∀ b : Nat, b < 16 →
          (if h : 16 * a + b < 64 then B16_int r ⟨16 * a + b, h⟩ * xBgUnit ⟨16 * a + b, h⟩ else 0) =
          2 * (Had163 rb ⟨b % 16, by omega⟩ * sumFin (fun j : Fin 4 => H4 ra j * Had163 ⟨j.val, by omega⟩ ⟨b % 16, by omega⟩)) := by
        intro b hb
        rw [dite_of_true (by omega : 16 * a + b < 64)]
        unfold B16_int kron4x16 I4 matId xBgUnit
        have hdiv : (16 * a + b) / 16 = r.val / 16 := by omega
        have hmod : (16 * a + b) % 16 = b % 16 := by omega
        have hdiv_eq : (⟨r.val / 16, by omega⟩ : Fin 4).val = (⟨(16 * a + b) / 16, by omega⟩ : Fin 4).val := hdiv.symm
        rw [ite_of_true hdiv_eq, Int.one_mul]
        have hf1 : (⟨(16 * a + b) / 16, by omega⟩ : Fin 4) = ra := Fin.ext hdiv
        have hf2 : (⟨(16 * a + b) % 16, by omega⟩ : Fin 16) = ⟨b % 16, by omega⟩ := Fin.ext hmod
        rw [hf1, hf2, Int.mul_assoc]
      rw [sumRange_congr 16 _ _ hterm, sumRange_mul_left]
      have hexp : ∀ b : Nat, b < 16 →
          Had163 rb ⟨b % 16, by omega⟩ * sumFin (fun j : Fin 4 => H4 ra j * Had163 ⟨j.val, by omega⟩ ⟨b % 16, by omega⟩) =
          H4 ra ⟨0, by omega⟩ * (Had163 rb ⟨b % 16, by omega⟩ * Had163 ⟨0, by omega⟩ ⟨b % 16, by omega⟩) +
          H4 ra ⟨1, by omega⟩ * (Had163 rb ⟨b % 16, by omega⟩ * Had163 ⟨1, by omega⟩ ⟨b % 16, by omega⟩) +
          H4 ra ⟨2, by omega⟩ * (Had163 rb ⟨b % 16, by omega⟩ * Had163 ⟨2, by omega⟩ ⟨b % 16, by omega⟩) +
          H4 ra ⟨3, by omega⟩ * (Had163 rb ⟨b % 16, by omega⟩ * Had163 ⟨3, by omega⟩ ⟨b % 16, by omega⟩) := by
        intro b _
        rw [sumFin4_eq, Int.mul_add, Int.mul_add, Int.mul_add]
        rw [Int.mul_left_comm (Had163 rb ⟨b % 16, by omega⟩) (H4 ra ⟨0, by omega⟩),
            Int.mul_left_comm (Had163 rb ⟨b % 16, by omega⟩) (H4 ra ⟨1, by omega⟩),
            Int.mul_left_comm (Had163 rb ⟨b % 16, by omega⟩) (H4 ra ⟨2, by omega⟩),
            Int.mul_left_comm (Had163 rb ⟨b % 16, by omega⟩) (H4 ra ⟨3, by omega⟩)]
      have horth : ∀ j : Fin 16,
          sumRange 16 (fun b => if hb : b < 16 then Had163 rb ⟨b, hb⟩ * Had163 j ⟨b, hb⟩ else 0) =
          scaleId 16 16 rb j := fun j => Had163_orthog_right rb j
      have hsplit : sumRange 16 (fun b => Had163 rb ⟨b % 16, by omega⟩ *
                      sumFin (fun j : Fin 4 => H4 ra j * Had163 ⟨j.val, by omega⟩ ⟨b % 16, by omega⟩)) =
                    H4 ra ⟨0, by omega⟩ * scaleId 16 16 rb ⟨0, by omega⟩ +
                    H4 ra ⟨1, by omega⟩ * scaleId 16 16 rb ⟨1, by omega⟩ +
                    H4 ra ⟨2, by omega⟩ * scaleId 16 16 rb ⟨2, by omega⟩ +
                    H4 ra ⟨3, by omega⟩ * scaleId 16 16 rb ⟨3, by omega⟩ := by
        have h1 : sumRange 16 (fun b => Had163 rb ⟨b % 16, by omega⟩ *
                    sumFin (fun j : Fin 4 => H4 ra j * Had163 ⟨j.val, by omega⟩ ⟨b % 16, by omega⟩)) =
                  sumRange 16 (fun b =>
                    (if hb : b < 16 then H4 ra ⟨0, by omega⟩ * (Had163 rb ⟨b, hb⟩ * Had163 ⟨0, by omega⟩ ⟨b, hb⟩) else 0) +
                    (if hb : b < 16 then H4 ra ⟨1, by omega⟩ * (Had163 rb ⟨b, hb⟩ * Had163 ⟨1, by omega⟩ ⟨b, hb⟩) else 0) +
                    (if hb : b < 16 then H4 ra ⟨2, by omega⟩ * (Had163 rb ⟨b, hb⟩ * Had163 ⟨2, by omega⟩ ⟨b, hb⟩) else 0) +
                    (if hb : b < 16 then H4 ra ⟨3, by omega⟩ * (Had163 rb ⟨b, hb⟩ * Had163 ⟨3, by omega⟩ ⟨b, hb⟩) else 0)) := by
          apply sumRange_congr; intro b hb
          rw [dite_of_true hb, dite_of_true hb, dite_of_true hb, dite_of_true hb]
          have hbm : (⟨b % 16, by omega⟩ : Fin 16) = ⟨b, hb⟩ := Fin.ext (Nat.mod_eq_of_lt hb)
          rw [hexp b hb, hbm]
        rw [h1, sumRange_add, sumRange_add, sumRange_add]
        have hpull : ∀ j : Fin 4,
            sumRange 16 (fun b => if hb : b < 16 then H4 ra j * (Had163 rb ⟨b, hb⟩ * Had163 ⟨j.val, by omega⟩ ⟨b, hb⟩) else 0) =
            H4 ra j * scaleId 16 16 rb ⟨j.val, by omega⟩ := by
          intro j
          rw [← horth ⟨j.val, by omega⟩, ← sumRange_mul_left]
          apply sumRange_congr; intro b hb
          rw [dite_of_true hb, dite_of_true hb]
        rw [hpull ⟨0, by omega⟩, hpull ⟨1, by omega⟩, hpull ⟨2, by omega⟩, hpull ⟨3, by omega⟩]
      rw [hsplit]
      unfold scaleId
      by_cases h0 : r.val % 16 = 0
      · have hlt : r.val % 16 < 4 := by omega
        have e0 : rb.val = (⟨0, by omega⟩ : Fin 16).val := h0
        have e1 : ¬ (rb.val = (⟨1, by omega⟩ : Fin 16).val) := by show r.val % 16 ≠ 1; omega
        have e2 : ¬ (rb.val = (⟨2, by omega⟩ : Fin 16).val) := by show r.val % 16 ≠ 2; omega
        have e3 : ¬ (rb.val = (⟨3, by omega⟩ : Fin 16).val) := by show r.val % 16 ≠ 3; omega
        rw [dite_of_true hlt, ite_of_true e0, ite_of_false e1, ite_of_false e2, ite_of_false e3]
        have hf : (⟨r.val % 16, hlt⟩ : Fin 4) = ⟨0, by omega⟩ := Fin.ext h0
        rw [hf]; omega
      · by_cases h1 : r.val % 16 = 1
        · have hlt : r.val % 16 < 4 := by omega
          have e0 : ¬ (rb.val = (⟨0, by omega⟩ : Fin 16).val) := h0
          have e1 : rb.val = (⟨1, by omega⟩ : Fin 16).val := h1
          have e2 : ¬ (rb.val = (⟨2, by omega⟩ : Fin 16).val) := by show r.val % 16 ≠ 2; omega
          have e3 : ¬ (rb.val = (⟨3, by omega⟩ : Fin 16).val) := by show r.val % 16 ≠ 3; omega
          rw [dite_of_true hlt, ite_of_false e0, ite_of_true e1, ite_of_false e2, ite_of_false e3]
          have hf : (⟨r.val % 16, hlt⟩ : Fin 4) = ⟨1, by omega⟩ := Fin.ext h1
          rw [hf]; omega
        · by_cases h2 : r.val % 16 = 2
          · have hlt : r.val % 16 < 4 := by omega
            have e0 : ¬ (rb.val = (⟨0, by omega⟩ : Fin 16).val) := h0
            have e1 : ¬ (rb.val = (⟨1, by omega⟩ : Fin 16).val) := h1
            have e2 : rb.val = (⟨2, by omega⟩ : Fin 16).val := h2
            have e3 : ¬ (rb.val = (⟨3, by omega⟩ : Fin 16).val) := by show r.val % 16 ≠ 3; omega
            rw [dite_of_true hlt, ite_of_false e0, ite_of_false e1, ite_of_true e2, ite_of_false e3]
            have hf : (⟨r.val % 16, hlt⟩ : Fin 4) = ⟨2, by omega⟩ := Fin.ext h2
            rw [hf]; omega
          · by_cases h3 : r.val % 16 = 3
            · have hlt : r.val % 16 < 4 := by omega
              have e0 : ¬ (rb.val = (⟨0, by omega⟩ : Fin 16).val) := h0
              have e1 : ¬ (rb.val = (⟨1, by omega⟩ : Fin 16).val) := h1
              have e2 : ¬ (rb.val = (⟨2, by omega⟩ : Fin 16).val) := h2
              have e3 : rb.val = (⟨3, by omega⟩ : Fin 16).val := h3
              rw [dite_of_true hlt, ite_of_false e0, ite_of_false e1, ite_of_false e2, ite_of_true e3]
              have hf : (⟨r.val % 16, hlt⟩ : Fin 4) = ⟨3, by omega⟩ := Fin.ext h3
              rw [hf]; omega
            · have hge : ¬ (r.val % 16 < 4) := by omega
              have e0 : ¬ (rb.val = (⟨0, by omega⟩ : Fin 16).val) := h0
              have e1 : ¬ (rb.val = (⟨1, by omega⟩ : Fin 16).val) := h1
              have e2 : ¬ (rb.val = (⟨2, by omega⟩ : Fin 16).val) := h2
              have e3 : ¬ (rb.val = (⟨3, by omega⟩ : Fin 16).val) := h3
              rw [dite_of_false hge, ite_of_false e0, ite_of_false e1, ite_of_false e2, ite_of_false e3]
              omega
    · rw [ite_of_false hsame]
      apply sumRange_zero_of_all 16
      intro b hb
      rw [dite_of_true (by omega : 16 * a + b < 64)]
      unfold B16_int kron4x16 I4 matId
      have hne : ¬ ((⟨r.val / 16, by omega⟩ : Fin 4).val = (⟨(16 * a + b) / 16, by omega⟩ : Fin 4).val) := by
        show r.val / 16 ≠ (16 * a + b) / 16; omega
      rw [ite_of_false hne, Int.zero_mul, Int.mul_zero, Int.zero_mul]
  rw [sumRange_congr 4 _ _ hblk]
  exact sumRange_indicator 4 (r.val / 16) (by omega) _

private theorem U64_xBgUnit_eval (r : Fin 64) :
    matVec U64_int xBgUnit r =
      if r.val % 16 = r.val / 16 then 64 else 0 := by
  have h2 : 2 * matVec U64_int xBgUnit r = matVec H4mix_int (matVec B16_int xBgUnit) r := by
    unfold matVec
    rw [← sumFin_mul_left]
    have hL : sumFin (fun c : Fin 64 => 2 * (U64_int r c * xBgUnit c)) =
              sumFin (fun c : Fin 64 => matMul H4mix_int B16_int r c * xBgUnit c) := by
      apply sumFin_congr; intro c
      rw [← Int.mul_assoc, U64_kronecker_factorization r c]
    rw [hL]
    have hassoc : ∀ (A B : Fin 64 → Fin 64 → Int) (x : Fin 64 → Int),
        sumFin (fun c : Fin 64 => matMul A B r c * x c) =
        sumFin (fun t : Fin 64 => A r t * sumFin (fun c : Fin 64 => B t c * x c)) := by
      intro A B x
      unfold matMul sumFin
      have hswap : ∀ (m n : Nat) (F : Nat → Nat → Int),
          sumRange m (fun c => sumRange n (fun t => F t c)) =
          sumRange n (fun t => sumRange m (fun c => F t c)) := by
        intro m n F
        induction m with
        | zero =>
            symm
            exact sumRange_zero_of_all n _ (fun _ _ => rfl)
        | succ m ihm =>
            show sumRange m (fun c => sumRange n (fun t => F t c)) + sumRange n (fun t => F t m) =
                 sumRange n (fun t => sumRange m (fun c => F t c) + F t m)
            rw [ihm, sumRange_add]
      have h1 : sumRange 64 (fun c => if hc : c < 64 then
                  sumRange 64 (fun t => if ht : t < 64 then A r ⟨t, ht⟩ * B ⟨t, ht⟩ ⟨c, hc⟩ else 0) * x ⟨c, hc⟩
                else 0) =
                sumRange 64 (fun c => sumRange 64 (fun t =>
                  if ht : t < 64 then if hc : c < 64 then A r ⟨t, ht⟩ * (B ⟨t, ht⟩ ⟨c, hc⟩ * x ⟨c, hc⟩) else 0 else 0)) := by
        apply sumRange_congr; intro c hc
        rw [dite_of_true hc]
        have hpull : ∀ k : Nat, ∀ (g : Nat → Int) (C : Int), sumRange k (fun i => g i) * C = sumRange k (fun i => g i * C) := by
          intro k g C
          induction k with
          | zero => show 0 * C = 0; rw [Int.zero_mul]
          | succ k ihk => show (sumRange k g + g k) * C = sumRange k (fun i => g i * C) + g k * C; rw [Int.add_mul, ihk]
        rw [hpull 64 _ (x ⟨c, hc⟩)]
        apply sumRange_congr; intro t ht
        rw [dite_of_true ht, dite_of_true ht, dite_of_true hc, Int.mul_assoc]
      rw [h1, hswap 64 64]
      apply sumRange_congr; intro t ht
      rw [dite_of_true ht]
      show sumRange 64 (fun c => if ht' : t < 64 then if hc : c < 64 then A r ⟨t, ht'⟩ * (B ⟨t, ht'⟩ ⟨c, hc⟩ * x ⟨c, hc⟩) else 0 else 0) =
           A r ⟨t, ht⟩ * sumRange 64 (fun c => if hc : c < 64 then B ⟨t, ht⟩ ⟨c, hc⟩ * x ⟨c, hc⟩ else 0)
      rw [← sumRange_mul_left]
      apply sumRange_congr; intro c hc
      rw [dite_of_true ht, dite_of_true hc, dite_of_true hc]
    exact hassoc H4mix_int B16_int xBgUnit
  have hRHS : matVec H4mix_int (matVec B16_int xBgUnit) r =
      if r.val % 16 = r.val / 16 then 128 else 0 := by
    unfold matVec sumFin
    rw [sumRange_64_split]
    let ra : Fin 4 := ⟨r.val / 16, by omega⟩
    have hblk : ∀ a : Nat, a < 4 →
        sumRange 16 (fun b => if h : 16 * a + b < 64 then
          H4mix_int r ⟨16 * a + b, h⟩ * matVec B16_int xBgUnit ⟨16 * a + b, h⟩ else 0) =
        H4 ra ⟨a % 4, by omega⟩ * (if hrb : r.val % 16 < 4 then 32 * H4 ⟨a % 4, by omega⟩ ⟨r.val % 16, hrb⟩ else 0) := by
      intro a ha
      have hind : sumRange 16 (fun b => if h : 16 * a + b < 64 then
            H4mix_int r ⟨16 * a + b, h⟩ * matVec B16_int xBgUnit ⟨16 * a + b, h⟩ else 0) =
          sumRange 16 (fun b => if b = r.val % 16 then
            H4 ra ⟨a % 4, by omega⟩ * (if hrb : r.val % 16 < 4 then 32 * H4 ⟨a % 4, by omega⟩ ⟨r.val % 16, hrb⟩ else 0)
          else 0) := by
        apply sumRange_congr; intro b hb
        rw [dite_of_true (by omega : 16 * a + b < 64), B16_xBgUnit_eval ⟨16 * a + b, by omega⟩]
        unfold H4mix_int kron4x16 I16 matId
        have hdiv : (16 * a + b) / 16 = a % 4 := by omega
        by_cases hbr : b = r.val % 16
        · have heq : (⟨r.val % 16, by omega⟩ : Fin 16).val = (⟨(16 * a + b) % 16, by omega⟩ : Fin 16).val := by
            show r.val % 16 = (16 * a + b) % 16; omega
          rw [ite_of_true hbr, ite_of_true heq, Int.mul_one]
          have hfa : (⟨(16 * a + b) / 16, by omega⟩ : Fin 4) = ⟨a % 4, by omega⟩ := Fin.ext hdiv
          rw [hfa]
          by_cases hlt4 : r.val % 16 < 4
          · have hlt4' : (⟨16 * a + b, by omega⟩ : Fin 64).val % 16 < 4 := by show (16 * a + b) % 16 < 4; omega
            rw [dite_of_true hlt4, dite_of_true hlt4']
            have hfa2 : (⟨(⟨16 * a + b, by omega⟩ : Fin 64).val / 16, by omega⟩ : Fin 4) = ⟨a % 4, by omega⟩ :=
              Fin.ext (by show (16 * a + b) / 16 = a % 4; omega)
            have hfb : (⟨(⟨16 * a + b, by omega⟩ : Fin 64).val % 16, hlt4'⟩ : Fin 4) = ⟨r.val % 16, hlt4⟩ :=
              Fin.ext (by show (16 * a + b) % 16 = r.val % 16; omega)
            rw [hfa2, hfb]
          · have hlt4' : ¬ ((⟨16 * a + b, by omega⟩ : Fin 64).val % 16 < 4) := by show ¬ ((16 * a + b) % 16 < 4); omega
            rw [dite_of_false hlt4, dite_of_false hlt4']
        · have hne : ¬ ((⟨r.val % 16, by omega⟩ : Fin 16).val = (⟨(16 * a + b) % 16, by omega⟩ : Fin 16).val) := by
            show r.val % 16 ≠ (16 * a + b) % 16; omega
          rw [ite_of_false hbr, ite_of_false hne, Int.mul_zero, Int.zero_mul]
      rw [hind]
      exact sumRange_indicator 16 (r.val % 16) (by omega) _
    show sumRange 4 (fun a => sumRange 16 (fun b => if h : 16 * a + b < 64 then
           H4mix_int r ⟨16 * a + b, h⟩ * matVec B16_int xBgUnit ⟨16 * a + b, h⟩ else 0)) =
         if r.val % 16 = r.val / 16 then 128 else 0
    rw [sumRange_congr 4 _ _ hblk]
    by_cases hlt4 : r.val % 16 < 4
    · have hcon : sumRange 4 (fun a => if ha : a < 4 then
          H4 ra ⟨a, ha⟩ * (if hrb : r.val % 16 < 4 then 32 * H4 ⟨a, ha⟩ ⟨r.val % 16, hrb⟩ else 0) else 0) =
          32 * matMul H4 (matTrans H4) ra ⟨r.val % 16, hlt4⟩ := by
        unfold matMul matTrans sumFin
        rw [← sumRange_mul_left]
        apply sumRange_congr; intro a ha
        rw [dite_of_true ha, dite_of_true ha, dite_of_true hlt4]
        have hsym : ∀ x y : Fin 4, H4 x y = H4 y x := by decide
        rw [hsym ⟨a, ha⟩ ⟨r.val % 16, hlt4⟩, Int.mul_left_comm (H4 ra ⟨a, ha⟩) 32]
      have hsum4 : sumRange 4 (fun a => H4 ra ⟨a % 4, by omega⟩ *
            (if hrb : r.val % 16 < 4 then 32 * H4 ⟨a % 4, by omega⟩ ⟨r.val % 16, hrb⟩ else 0)) =
          32 * scaleId 4 4 ra ⟨r.val % 16, hlt4⟩ := by
        rw [← H4_orthog_right ra ⟨r.val % 16, hlt4⟩, ← hcon]
        apply sumRange_congr; intro a ha
        rw [dite_of_true ha]
        have ham : (⟨a % 4, by omega⟩ : Fin 4) = ⟨a, ha⟩ := Fin.ext (Nat.mod_eq_of_lt ha)
        rw [ham]
      rw [hsum4]
      unfold scaleId
      by_cases heq : r.val % 16 = r.val / 16
      · have heq' : ra.val = (⟨r.val % 16, hlt4⟩ : Fin 4).val := heq.symm
        rw [ite_of_true heq', ite_of_true heq]; rfl
      · have heq' : ¬ (ra.val = (⟨r.val % 16, hlt4⟩ : Fin 4).val) := fun h => heq h.symm
        rw [ite_of_false heq', ite_of_false heq]; rfl
    · have hne : ¬ (r.val % 16 = r.val / 16) := by omega
      rw [ite_of_false hne]
      apply sumRange_zero_of_all 4; intro a ha
      rw [dite_of_false hlt4, Int.mul_zero]
  omega

private theorem matVec_lin_comb (Mat : Fin 64 → Fin 64 → Int) (a b : Int) (u v : Fin 64 → Int) (r : Fin 64) :
    matVec Mat (fun c => a * u c + b * v c) r = a * matVec Mat u r + b * matVec Mat v r := by
  unfold matVec
  have h : (fun c : Fin 64 => Mat r c * (a * u c + b * v c)) =
           (fun c : Fin 64 => a * (Mat r c * u c) + b * (Mat r c * v c)) := by
    funext c
    rw [Int.mul_add, Int.mul_left_comm (Mat r c) a (u c), Int.mul_left_comm (Mat r c) b (v c)]
  rw [h, sumFin_add, sumFin_mul_left, sumFin_mul_left]

theorem B16_xParam_eval (M b : Int) (r : Fin 64) :
    matVec B16_int (xParam M b) r =
      (if r.val / 16 = 0 then 16 * M else 0) +
      (if h : r.val % 16 < 4 then 32 * b * H4 ⟨r.val / 16, by omega⟩ ⟨r.val % 16, h⟩ else 0) := by
  unfold xParam
  rw [matVec_lin_comb, B16_e0_eval r, B16_xBgUnit_eval r]
  by_cases h0 : r.val / 16 = 0
  · by_cases h4 : r.val % 16 < 4
    · rw [ite_of_true h0, ite_of_true h0, dite_of_true h4, dite_of_true h4]
      rw [Int.mul_assoc 8 M 2, Int.mul_comm M 2, ← Int.mul_assoc 8 2 M,
          Int.mul_left_comm b 32, ← Int.mul_assoc 32 b]; rfl
    · rw [ite_of_true h0, ite_of_true h0, dite_of_false h4, dite_of_false h4, Int.mul_zero]
      rw [Int.mul_assoc 8 M 2, Int.mul_comm M 2, ← Int.mul_assoc 8 2 M]; rfl
  · by_cases h4 : r.val % 16 < 4
    · rw [ite_of_false h0, ite_of_false h0, dite_of_true h4, dite_of_true h4, Int.mul_zero]
      rw [Int.mul_left_comm b 32, ← Int.mul_assoc 32 b]
    · rw [ite_of_false h0, ite_of_false h0, dite_of_false h4, dite_of_false h4, Int.mul_zero, Int.mul_zero]

theorem U64_xParam_eval (M b : Int) (r : Fin 64) :
    matVec U64_int (xParam M b) r =
      8 * M + (if r.val % 16 = r.val / 16 then 64 * b else 0) := by
  unfold xParam
  rw [matVec_lin_comb, U64_e0_eval r, U64_xBgUnit_eval r, Int.mul_one]
  by_cases h : r.val % 16 = r.val / 16
  · rw [ite_of_true h, ite_of_true h, Int.mul_comm b 64]
  · rw [ite_of_false h, ite_of_false h, Int.mul_zero]

private theorem H4_row0_one : ∀ j : Fin 4, H4 ⟨0, by omega⟩ j = 1 := by decide

private theorem blkMaxAbs_B16_xParam (M b : Int) (hM : 0 ≤ M) (hb : 0 ≤ b) (blk : Fin 4) :
    blkMaxAbs (matVec B16_int (xParam M b)) blk =
      if blk.val = 0 then 16 * M + 32 * b else 32 * b := by
  unfold blkMaxAbs
  by_cases h0 : blk.val = 0
  · rw [ite_of_true h0]
    apply maxRange_eq_of_ub_and_hit 16 _ (16 * M + 32 * b) (by omega)
    · intro j hj
      rw [dite_of_true hj, B16_xParam_eval M b ⟨16 * blk.val + j, by omega⟩]
      have hdiv : (16 * blk.val + j) / 16 = 0 := by omega
      rw [ite_of_true hdiv]
      by_cases hj4 : (16 * blk.val + j) % 16 < 4
      · rw [dite_of_true hj4]
        have hf0 : (⟨(16 * blk.val + j) / 16, by omega⟩ : Fin 4) = ⟨0, by omega⟩ := Fin.ext hdiv
        rw [hf0, H4_row0_one, Int.mul_one, intAbs_eq_of_nonneg (by omega)]
        exact Int.le_refl _
      · rw [dite_of_false hj4, Int.add_zero, intAbs_eq_of_nonneg (by omega)]
        omega
    · refine ⟨0, by omega, ?_⟩
      rw [dite_of_true (by omega : 0 < 16), B16_xParam_eval M b ⟨16 * blk.val + 0, by omega⟩]
      have hdiv : (16 * blk.val + 0) / 16 = 0 := by omega
      have hmod : (16 * blk.val + 0) % 16 < 4 := by omega
      rw [ite_of_true hdiv, dite_of_true hmod]
      have hf0 : (⟨(16 * blk.val + 0) / 16, by omega⟩ : Fin 4) = ⟨0, by omega⟩ := Fin.ext hdiv
      rw [hf0, H4_row0_one, Int.mul_one, intAbs_eq_of_nonneg (by omega)]
  · rw [ite_of_false h0]
    apply maxRange_eq_of_ub_and_hit 16 _ (32 * b) (by omega)
    · intro j hj
      rw [dite_of_true hj, B16_xParam_eval M b ⟨16 * blk.val + j, by omega⟩]
      have hdiv : (16 * blk.val + j) / 16 ≠ 0 := by omega
      rw [ite_of_false hdiv, Int.zero_add]
      by_cases hj4 : (16 * blk.val + j) % 16 < 4
      · rw [dite_of_true hj4, intAbs_mul, intAbs_eq_of_nonneg (by omega : 0 ≤ 32 * b), H4_abs_one, Int.mul_one]
        exact Int.le_refl _
      · rw [dite_of_false hj4]; unfold intAbs; omega
    · refine ⟨0, by omega, ?_⟩
      rw [dite_of_true (by omega : 0 < 16), B16_xParam_eval M b ⟨16 * blk.val + 0, by omega⟩]
      have hdiv : (16 * blk.val + 0) / 16 ≠ 0 := by omega
      have hmod : (16 * blk.val + 0) % 16 < 4 := by omega
      rw [ite_of_false hdiv, Int.zero_add, dite_of_true hmod, intAbs_mul,
          intAbs_eq_of_nonneg (by omega : 0 ≤ 32 * b), H4_abs_one, Int.mul_one]

private theorem blkMaxAbs_U64_xParam (M b : Int) (hM : 0 ≤ M) (hb : 0 ≤ b) (blk : Fin 4) :
    blkMaxAbs (matVec U64_int (xParam M b)) blk = 8 * M + 64 * b := by
  unfold blkMaxAbs
  apply maxRange_eq_of_ub_and_hit 16 _ (8 * M + 64 * b) (by omega)
  · intro j hj
    rw [dite_of_true hj, U64_xParam_eval M b ⟨16 * blk.val + j, by omega⟩]
    by_cases heq : (16 * blk.val + j) % 16 = (16 * blk.val + j) / 16
    · rw [ite_of_true heq, intAbs_eq_of_nonneg (by omega)]; exact Int.le_refl _
    · rw [ite_of_false heq, Int.add_zero, intAbs_eq_of_nonneg (by omega)]; omega
  · refine ⟨blk.val, by omega, ?_⟩
    rw [dite_of_true (by omega : blk.val < 16), U64_xParam_eval M b ⟨16 * blk.val + blk.val, by omega⟩]
    have heq : (16 * blk.val + blk.val) % 16 = (16 * blk.val + blk.val) / 16 := by omega
    rw [ite_of_true heq, intAbs_eq_of_nonneg (by omega)]

theorem xParam_S16_B16_eq (M b : Int) (hM : 0 ≤ M) (hb : 0 ≤ b) :
    S16 (matVec B16_int (xParam M b)) = 256 * (M * M + 4 * (M * b) + 16 * (b * b)) := by
  unfold S16
  rw [sumFin4_eq,
      blkMaxAbs_B16_xParam M b hM hb ⟨0, by omega⟩,
      blkMaxAbs_B16_xParam M b hM hb ⟨1, by omega⟩,
      blkMaxAbs_B16_xParam M b hM hb ⟨2, by omega⟩,
      blkMaxAbs_B16_xParam M b hM hb ⟨3, by omega⟩]
  have e0 : (if (⟨0, by omega⟩ : Fin 4).val = 0 then 16 * M + 32 * b else 32 * b) = 16 * M + 32 * b := rfl
  have e1 : (if (⟨1, by omega⟩ : Fin 4).val = 0 then 16 * M + 32 * b else 32 * b) = 32 * b := rfl
  have e2 : (if (⟨2, by omega⟩ : Fin 4).val = 0 then 16 * M + 32 * b else 32 * b) = 32 * b := rfl
  have e3 : (if (⟨3, by omega⟩ : Fin 4).val = 0 then 16 * M + 32 * b else 32 * b) = 32 * b := rfl
  rw [e0, e1, e2, e3]
  have p1 : (16 * M + 32 * b) * (16 * M + 32 * b) = 256 * (M * M) + 1024 * (M * b) + 1024 * (b * b) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have a1 : 16 * M * (16 * M) = 256 * (M * M) := by rw [Int.mul_assoc, Int.mul_left_comm M 16 M, ← Int.mul_assoc]; rfl
    have a2 : 16 * M * (32 * b) = 512 * (M * b) := by rw [Int.mul_assoc, Int.mul_left_comm M 32 b, ← Int.mul_assoc]; rfl
    have a3 : 32 * b * (16 * M) = 512 * (M * b) := by rw [Int.mul_assoc, Int.mul_left_comm b 16 M, ← Int.mul_assoc, Int.mul_comm b M]; rfl
    have a4 : 32 * b * (32 * b) = 1024 * (b * b) := by rw [Int.mul_assoc, Int.mul_left_comm b 32 b, ← Int.mul_assoc]; rfl
    omega
  have p2 : 32 * b * (32 * b) = 1024 * (b * b) := by
    rw [Int.mul_assoc, Int.mul_left_comm b 32 b, ← Int.mul_assoc]; rfl
  rw [p1, p2, Int.mul_add, Int.mul_add, ← Int.mul_assoc 256 4, ← Int.mul_assoc 256 16]
  omega

theorem xParam_S16_U64_eq (M b : Int) (hM : 0 ≤ M) (hb : 0 ≤ b) :
    S16 (matVec U64_int (xParam M b)) = 256 * (M * M + 16 * (M * b) + 64 * (b * b)) := by
  unfold S16
  rw [sumFin4_eq,
      blkMaxAbs_U64_xParam M b hM hb ⟨0, by omega⟩,
      blkMaxAbs_U64_xParam M b hM hb ⟨1, by omega⟩,
      blkMaxAbs_U64_xParam M b hM hb ⟨2, by omega⟩,
      blkMaxAbs_U64_xParam M b hM hb ⟨3, by omega⟩]
  have p1 : (8 * M + 64 * b) * (8 * M + 64 * b) = 64 * (M * M) + 1024 * (M * b) + 4096 * (b * b) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have a1 : 8 * M * (8 * M) = 64 * (M * M) := by rw [Int.mul_assoc, Int.mul_left_comm M 8 M, ← Int.mul_assoc]; rfl
    have a2 : 8 * M * (64 * b) = 512 * (M * b) := by rw [Int.mul_assoc, Int.mul_left_comm M 64 b, ← Int.mul_assoc]; rfl
    have a3 : 64 * b * (8 * M) = 512 * (M * b) := by rw [Int.mul_assoc, Int.mul_left_comm b 8 M, ← Int.mul_assoc, Int.mul_comm b M]; rfl
    have a4 : 64 * b * (64 * b) = 4096 * (b * b) := by rw [Int.mul_assoc, Int.mul_left_comm b 64 b, ← Int.mul_assoc]; rfl
    omega
  rw [p1, Int.mul_add, Int.mul_add, ← Int.mul_assoc 256 16, ← Int.mul_assoc 256 64]
  omega

/-- **Theorem B.8a (Exact `g=16` Block-Dilution Gap):**
    `S16(U64 x) - S16(B16 x) = 3072 * M * b + 12288 * b^2 = 4096 * ((3/4) M b + 3 b^2) > 0`
    STRICTLY for ALL `M ≥ 0, b > 0`! -/
theorem xParam_S16_strict_dilution (M b : Int) (hM : 0 ≤ M) (hb : 0 < b) :
    S16 (matVec U64_int (xParam M b)) - S16 (matVec B16_int (xParam M b)) =
      3072 * (M * b) + 12288 * (b * b) ∧
    S16 (matVec B16_int (xParam M b)) < S16 (matVec U64_int (xParam M b)) := by
  have hbn : 0 ≤ b := by omega
  rw [xParam_S16_U64_eq M b hM hbn, xParam_S16_B16_eq M b hM hbn]
  have hMb : 0 ≤ M * b := Int.mul_nonneg hM hbn
  have hbb : 0 < b * b := Int.mul_pos hb hb
  rw [Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add,
      ← Int.mul_assoc 256 16, ← Int.mul_assoc 256 64,
      ← Int.mul_assoc 256 4, ← Int.mul_assoc 256 16]
  exact ⟨by omega, by omega⟩

theorem xParam_S64_B16_eq (M b : Int) (hM : 0 ≤ M) (hb : 0 ≤ b) :
    S64 (matVec B16_int (xParam M b)) = 1024 * (M * M + 4 * (M * b) + 4 * (b * b)) := by
  unfold S64 allMaxAbs
  have hall : maxRange 4 (fun a => if ha : a < 4 then blkMaxAbs (matVec B16_int (xParam M b)) ⟨a, ha⟩ else 0) =
              16 * M + 32 * b := by
    apply maxRange_eq_of_ub_and_hit 4 _ (16 * M + 32 * b) (by omega)
    · intro a ha
      rw [dite_of_true ha, blkMaxAbs_B16_xParam M b hM hb ⟨a, ha⟩]
      split <;> omega
    · refine ⟨0, by omega, ?_⟩
      rw [dite_of_true (by omega : 0 < 4), blkMaxAbs_B16_xParam M b hM hb ⟨0, by omega⟩, ite_of_true rfl]
  rw [hall]
  have p1 : (16 * M + 32 * b) * (16 * M + 32 * b) = 256 * (M * M) + 1024 * (M * b) + 1024 * (b * b) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have a1 : 16 * M * (16 * M) = 256 * (M * M) := by rw [Int.mul_assoc, Int.mul_left_comm M 16 M, ← Int.mul_assoc]; rfl
    have a2 : 16 * M * (32 * b) = 512 * (M * b) := by rw [Int.mul_assoc, Int.mul_left_comm M 32 b, ← Int.mul_assoc]; rfl
    have a3 : 32 * b * (16 * M) = 512 * (M * b) := by rw [Int.mul_assoc, Int.mul_left_comm b 16 M, ← Int.mul_assoc, Int.mul_comm b M]; rfl
    have a4 : 32 * b * (32 * b) = 1024 * (b * b) := by rw [Int.mul_assoc, Int.mul_left_comm b 32 b, ← Int.mul_assoc]; rfl
    omega
  rw [p1, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add,
      ← Int.mul_assoc 4 256, ← Int.mul_assoc 4 1024, ← Int.mul_assoc 4 1024, ← Int.mul_assoc 1024 4]
  omega

theorem xParam_S64_U64_eq (M b : Int) (hM : 0 ≤ M) (hb : 0 ≤ b) :
    S64 (matVec U64_int (xParam M b)) = 256 * (M * M + 16 * (M * b) + 64 * (b * b)) := by
  unfold S64 allMaxAbs
  have hall : maxRange 4 (fun a => if ha : a < 4 then blkMaxAbs (matVec U64_int (xParam M b)) ⟨a, ha⟩ else 0) =
              8 * M + 64 * b := by
    apply maxRange_eq_of_const 4 (by omega) _ (8 * M + 64 * b) (by omega)
    intro a ha
    rw [dite_of_true ha, blkMaxAbs_U64_xParam M b hM hb ⟨a, ha⟩]
  rw [hall]
  have p1 : (8 * M + 64 * b) * (8 * M + 64 * b) = 64 * (M * M) + 1024 * (M * b) + 4096 * (b * b) := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add]
    have a1 : 8 * M * (8 * M) = 64 * (M * M) := by rw [Int.mul_assoc, Int.mul_left_comm M 8 M, ← Int.mul_assoc]; rfl
    have a2 : 8 * M * (64 * b) = 512 * (M * b) := by rw [Int.mul_assoc, Int.mul_left_comm M 64 b, ← Int.mul_assoc]; rfl
    have a3 : 64 * b * (8 * M) = 512 * (M * b) := by rw [Int.mul_assoc, Int.mul_left_comm b 8 M, ← Int.mul_assoc, Int.mul_comm b M]; rfl
    have a4 : 64 * b * (64 * b) = 4096 * (b * b) := by rw [Int.mul_assoc, Int.mul_left_comm b 64 b, ← Int.mul_assoc]; rfl
    omega
  rw [p1, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add,
      ← Int.mul_assoc 4 64, ← Int.mul_assoc 4 1024, ← Int.mul_assoc 4 4096,
      ← Int.mul_assoc 256 16, ← Int.mul_assoc 256 64]
  omega

/-- **Theorem B.8b (Exact `g=64` Compression Advantage):**
    `S64(B16 x) - S64(U64 x) = 768 * (M - 4*b) * (M + 4*b) > 0` STRICTLY iff `M > 4 * b`! -/
theorem xParam_S64_strict_compression (M b : Int) (hM : 0 ≤ M) (hb : 0 ≤ b) (hgt : 4 * b < M) :
    S64 (matVec B16_int (xParam M b)) - S64 (matVec U64_int (xParam M b)) =
      768 * ((M - 4 * b) * (M + 4 * b)) ∧
    S64 (matVec U64_int (xParam M b)) < S64 (matVec B16_int (xParam M b)) := by
  rw [xParam_S64_B16_eq M b hM hb, xParam_S64_U64_eq M b hM hb]
  have hfac : (M - 4 * b) * (M + 4 * b) = M * M - 16 * (b * b) := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add]
    have a1 : M * (4 * b) = 4 * (M * b) := by rw [Int.mul_left_comm]
    have a2 : 4 * b * M = 4 * (M * b) := by rw [Int.mul_assoc, Int.mul_comm b M]
    have a3 : 4 * b * (4 * b) = 16 * (b * b) := by rw [Int.mul_assoc, Int.mul_left_comm b 4 b, ← Int.mul_assoc]; rfl
    omega
  rw [hfac, Int.mul_sub, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add,
      ← Int.mul_assoc 1024 4, ← Int.mul_assoc 256 16, ← Int.mul_assoc 256 64,
      ← Int.mul_assoc 768 16]
  have hpos : 0 < (M - 4 * b) * (M + 4 * b) := Int.mul_pos (by omega) (by omega)
  rw [hfac] at hpos
  exact ⟨by omega, by omega⟩

/-- **Theorem B.8c (Simultaneous Block-Commensurability Separation Theorem):**
    For EVERY `M, b : Int` with `0 < b` and `4 * b < M`, on the EXACT SAME 64-vector `xParam M b`:
    - Under `g = 16`: `B_16` (`I_4 ⊗ Had.16.3`) STRICTLY beats `U_64` (`H_4 ⊗ Had.16.3`), AND
    - Under `g = 64`: `U_64` (`H_4 ⊗ Had.16.3`) STRICTLY beats `B_16` (`I_4 ⊗ Had.16.3`)! -/
theorem xParam_simultaneous_commensurability_separation (M b : Int) (hb : 0 < b) (hgt : 4 * b < M) :
    S16 (matVec B16_int (xParam M b)) < S16 (matVec U64_int (xParam M b)) ∧
    S64 (matVec U64_int (xParam M b)) < S64 (matVec B16_int (xParam M b)) :=
  ⟨(xParam_S16_strict_dilution M b (by omega) hb).2,
   (xParam_S64_strict_compression M b (by omega) (by omega) hgt).2⟩

/-! ### Theorem B.9: Inter-Block Scale-Cancellation Obstruction for Block-Diagonal `B_16` -/

/-- A 16-channel constant block with `w = 1`, `s = sb`, `u = ub`. -/
def constBlock16 (sb ub : PQ) : List Channel :=
  List.replicate 16 (Channel.mk PQ.one sb ub)

/-- Decoupled per-16-block quantization objective under `B_16` (independent per-block scales). -/
def PhiBlock16 (sb ub : Fin 4 → PQ) : QRat :=
  sumQ ([0, 1, 2, 3].map (fun b =>
    if hb : b < 4 then Phi (constBlock16 (sb ⟨b, hb⟩) (ub ⟨b, hb⟩)) else qZero))

/-- Coupled 64-block quantization objective under `U_64` (single coupled 64-dim block). -/
def PhiBlock64 (sb ub : Fin 4 → PQ) : QRat :=
  Phi (constBlock16 (sb ⟨0, by omega⟩) (ub ⟨0, by omega⟩) ++
       constBlock16 (sb ⟨1, by omega⟩) (ub ⟨1, by omega⟩) ++
       constBlock16 (sb ⟨2, by omega⟩) (ub ⟨2, by omega⟩) ++
       constBlock16 (sb ⟨3, by omega⟩) (ub ⟨3, by omega⟩))

private theorem phi_constBlock16_eq (sb ub : PQ) :
    qEq (Phi (constBlock16 sb ub)) (qMul (qOfInt 256) (PQ.sq sb).toQ) := by
  unfold Phi E_W E_X constBlock16
  have h1 : ∀ (c : QRat), qEq (sumQ ((List.replicate 16 (Channel.mk PQ.one sb ub)).map (fun _ => c)))
                              (qMul (qOfInt 16) c) := by
    intro c
    have h := sumQ_const (List.replicate 16 (Channel.mk PQ.one sb ub)) c
    have hlen : (List.replicate 16 (Channel.mk PQ.one sb ub)).length = 16 := rfl
    rw [hlen] at h
    exact h
  have hW : qEq (sumQ ((List.replicate 16 (Channel.mk PQ.one sb ub)).map
                  (fun c => (PQ.mul (PQ.sq c.w) c.u).toQ)))
                (qMul (qOfInt 16) ub.toQ) := by
    have hm : (List.replicate 16 (Channel.mk PQ.one sb ub)).map (fun c => (PQ.mul (PQ.sq c.w) c.u).toQ) =
              (List.replicate 16 (Channel.mk PQ.one sb ub)).map (fun _ => (PQ.mul (PQ.sq PQ.one) ub).toQ) := rfl
    rw [hm]
    refine qEq_trans (h1 _) (qEq_mul_congr (qEq_refl _) ?_)
    unfold qEq
    rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den,
        pq_sq_num, pq_sq_den, pq_one_num, pq_one_den, Int.one_mul, Int.one_mul, Int.one_mul]
  have hX : qEq (sumQ ((List.replicate 16 (Channel.mk PQ.one sb ub)).map
                  (fun c => (PQ.div (PQ.sq c.s) c.u).toQ)))
                (qMul (qOfInt 16) (PQ.div (PQ.sq sb) ub).toQ) := by
    have hm : (List.replicate 16 (Channel.mk PQ.one sb ub)).map (fun c => (PQ.div (PQ.sq c.s) c.u).toQ) =
              (List.replicate 16 (Channel.mk PQ.one sb ub)).map (fun _ => (PQ.div (PQ.sq sb) ub).toQ) := rfl
    rw [hm]
    exact h1 _
  refine qEq_trans (qEq_mul_congr hW hX) ?_
  unfold qEq
  rw [qMul_num, qMul_den, qMul_num, qMul_den, qMul_num, qMul_den, qMul_num, qMul_den,
      qOfInt_num, qOfInt_den, qOfInt_num, qOfInt_den,
      pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den,
      pq_div_num, pq_div_den, pq_sq_num, pq_sq_den, Int.one_mul, Int.one_mul, Int.one_mul]
  let sn := sb.num
  let sd := sb.den
  let un := ub.num
  let ud := ub.den
  change 16 * un * (16 * (sn * sn * ud)) * (sd * sd) = 256 * (sn * sn) * (ud * (sd * sd * un))
  calc 16 * un * (16 * (sn * sn * ud)) * (sd * sd)
      = (16 * 16) * (sn * sn) * (un * ud * (sd * sd)) := by
          rw [Int.mul_assoc 16 un, Int.mul_left_comm un 16, ← Int.mul_assoc 16 16,
              Int.mul_assoc (16 * 16), Int.mul_left_comm un (sn * sn) ud,
              Int.mul_assoc (sn * sn) (un * ud) (sd * sd), ← Int.mul_assoc (16 * 16) (sn * sn)]
    _ = 256 * (sn * sn) * (ud * (sd * sd * un)) := by
          have h16 : (16 : Int) * 16 = 256 := rfl
          rw [h16]
          congr 1
          rw [Int.mul_comm un ud, Int.mul_assoc ud un, Int.mul_comm un (sd * sd)]

/-- **Theorem B.9 (Exact Inter-Block Scale-Cancellation Obstruction for Block-Diagonal `B_16`):** -/
theorem phiBlock16_scale_cancellation (sb ub : Fin 4 → PQ) :
    qEq (PhiBlock16 sb ub) (PhiBlock16 sb (fun _ => PQ.one)) := by
  unfold PhiBlock16
  apply sumQ_congr
  intro b _
  by_cases hb : b < 4
  · rw [dite_of_true hb, dite_of_true hb]
    exact qEq_trans (phi_constBlock16_eq (sb ⟨b, hb⟩) (ub ⟨b, hb⟩))
                    (qEq_symm (phi_constBlock16_eq (sb ⟨b, hb⟩) PQ.one))
  · rw [dite_of_false hb, dite_of_false hb]; exact qEq_refl _

private theorem sumQ_append (l1 l2 : List QRat) :
    qEq (sumQ (l1 ++ l2)) (qAdd (sumQ l1) (sumQ l2)) := by
  induction l1 with
  | nil => exact qEq_symm (qZero_add (sumQ l2))
  | cons a rest ih =>
      exact qEq_trans (qEq_add_congr (qEq_refl a) ih) (qEq_symm (qAdd_assoc a _ _))

/-- **Theorem B.10 (Cross-Block `U_64 + Sigma^{1/4}` Strictly Beats Decoupled `B_16` on Any Heterogeneous Inter-Block Spectrum):** -/
theorem phiBlock64_sigma_quarter_lt_decoupled (sb : Fin 4 → PQ)
    (hhet : ∃ b1 b2 : Fin 4, ¬ qEq (sb b1).toQ (sb b2).toQ) :
    qLt (PhiBlock64 sb sb) (qMul (qOfInt 4) (PhiBlock16 sb sb)) := by
  let ss : List PQ := [sb ⟨0, by omega⟩, sb ⟨1, by omega⟩, sb ⟨2, by omega⟩, sb ⟨3, by omega⟩]
  have hnc : ∃ s1 ∈ ss, ∃ s2 ∈ ss, ¬ qEq s1.toQ s2.toQ := by
    rcases hhet with ⟨b1, b2, hneq⟩
    have hmem : ∀ b : Fin 4, sb b ∈ ss := by
      intro b
      rcases b with ⟨v, hv⟩
      match v, hv with
      | 0, _ => exact List.mem_cons_self
      | 1, _ => exact List.mem_cons_of_mem _ List.mem_cons_self
      | 2, _ => exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self)
      | 3, _ => exact List.mem_cons_of_mem _ (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ List.mem_cons_self))
      | _ + 4, hv => exact False.elim (by omega)
    exact ⟨sb b1, hmem b1, sb b2, hmem b2, hneq⟩
  have hstrict := phi_iso_sigma_quarter_lt_identity_of_nonconst ss hnc
  have h16_eq : qEq (qMul (qOfInt 4) (PhiBlock16 sb sb))
                    (qMul (qOfInt 256) (Phi (withIdentity (isoList ss)))) := by
    have hphi16 : qEq (PhiBlock16 sb sb) (qMul (qOfInt 256) (sumSqS ss)) := by
      unfold PhiBlock16 sumSqS
      have hmap : qEq (sumQ ([0, 1, 2, 3].map (fun b =>
                        if hb : b < 4 then Phi (constBlock16 (sb ⟨b, hb⟩) (sb ⟨b, hb⟩)) else qZero)))
                      (sumQ (ss.map (fun s => qMul (qOfInt 256) (PQ.sq s).toQ))) := by
        exact qEq_add_congr (phi_constBlock16_eq _ _)
          (qEq_add_congr (phi_constBlock16_eq _ _)
            (qEq_add_congr (phi_constBlock16_eq _ _)
              (qEq_add_congr (phi_constBlock16_eq _ _) (qEq_refl _))))
      exact qEq_trans hmap (qEq_symm (sumQ_mul_left (qOfInt 256) ss (fun s => (PQ.sq s).toQ)))
    have hid := phi_iso_identity ss
    have hlen : ss.length = 4 := rfl
    rw [hlen] at hid
    refine qEq_trans (qEq_mul_congr (qEq_refl _) hphi16) ?_
    refine qEq_trans (qEq_symm (qMul_assoc _ _ _)) ?_
    refine qEq_trans (qEq_mul_congr (qMul_comm (qOfInt 4) (qOfInt 256)) (qEq_refl _)) ?_
    exact qEq_trans (qMul_assoc (qOfInt 256) (qOfInt 4) (sumSqS ss))
                    (qEq_mul_congr (qEq_refl _) (qEq_symm hid))
  have h64_eq : qEq (PhiBlock64 sb sb)
                    (qMul (qOfInt 256) (Phi (withSigmaQuarter (isoList ss)))) := by
    have hsq := phi_iso_sigma_quarter_eq_sq_sum ss
    have hblk_EW : ∀ s : PQ,
        qEq (E_W (constBlock16 s s)) (qMul (qOfInt 16) s.toQ) := by
      intro s
      unfold E_W constBlock16
      have h := sumQ_const (List.replicate 16 (Channel.mk PQ.one s s)) (PQ.mul (PQ.sq PQ.one) s).toQ
      have hm : (List.replicate 16 (Channel.mk PQ.one s s)).map (fun c => (PQ.mul (PQ.sq c.w) c.u).toQ) =
                (List.replicate 16 (Channel.mk PQ.one s s)).map (fun _ => (PQ.mul (PQ.sq PQ.one) s).toQ) := rfl
      rw [hm]
      have hlen : (List.replicate 16 (Channel.mk PQ.one s s)).length = 16 := rfl
      rw [hlen] at h
      refine qEq_trans h (qEq_mul_congr (qEq_refl _) ?_)
      unfold qEq
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den,
          pq_sq_num, pq_sq_den, pq_one_num, pq_one_den, Int.one_mul, Int.one_mul, Int.one_mul]
    have hblk_EX : ∀ s : PQ,
        qEq (E_X (constBlock16 s s)) (qMul (qOfInt 16) s.toQ) := by
      intro s
      unfold E_X constBlock16
      have h := sumQ_const (List.replicate 16 (Channel.mk PQ.one s s)) (PQ.div (PQ.sq s) s).toQ
      have hm : (List.replicate 16 (Channel.mk PQ.one s s)).map (fun c => (PQ.div (PQ.sq c.s) c.u).toQ) =
                (List.replicate 16 (Channel.mk PQ.one s s)).map (fun _ => (PQ.div (PQ.sq s) s).toQ) := rfl
      rw [hm]
      have hlen : (List.replicate 16 (Channel.mk PQ.one s s)).length = 16 := rfl
      rw [hlen] at h
      refine qEq_trans h (qEq_mul_congr (qEq_refl _) ?_)
      unfold qEq
      rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_div_num, pq_div_den, pq_sq_num, pq_sq_den]
      rw [Int.mul_assoc, Int.mul_assoc, Int.mul_comm s.num (s.den * s.den), Int.mul_assoc]
    have hmap_app : ∀ (l1 l2 : List Channel) (f : Channel → QRat),
        (l1 ++ l2).map f = l1.map f ++ l2.map f := by
      intro l1 l2 f
      induction l1 with
      | nil => rfl
      | cons a rest ih => exact congrArg (List.cons (f a)) ih
    have hEW64 : qEq (E_W (constBlock16 (sb ⟨0, by omega⟩) (sb ⟨0, by omega⟩) ++
                           constBlock16 (sb ⟨1, by omega⟩) (sb ⟨1, by omega⟩) ++
                           constBlock16 (sb ⟨2, by omega⟩) (sb ⟨2, by omega⟩) ++
                           constBlock16 (sb ⟨3, by omega⟩) (sb ⟨3, by omega⟩)))
                     (qMul (qOfInt 16) (sumS ss)) := by
      unfold E_W
      rw [hmap_app, hmap_app, hmap_app]
      have hcomb :
          qEq (sumQ (((constBlock16 (sb ⟨0, by omega⟩) (sb ⟨0, by omega⟩)).map (fun c => (PQ.mul (PQ.sq c.w) c.u).toQ) ++
                      (constBlock16 (sb ⟨1, by omega⟩) (sb ⟨1, by omega⟩)).map (fun c => (PQ.mul (PQ.sq c.w) c.u).toQ)) ++
                     (constBlock16 (sb ⟨2, by omega⟩) (sb ⟨2, by omega⟩)).map (fun c => (PQ.mul (PQ.sq c.w) c.u).toQ) ++
                     (constBlock16 (sb ⟨3, by omega⟩) (sb ⟨3, by omega⟩)).map (fun c => (PQ.mul (PQ.sq c.w) c.u).toQ)))
              (qAdd (qAdd (qAdd (E_W (constBlock16 (sb ⟨0, by omega⟩) (sb ⟨0, by omega⟩)))
                                (E_W (constBlock16 (sb ⟨1, by omega⟩) (sb ⟨1, by omega⟩))))
                          (E_W (constBlock16 (sb ⟨2, by omega⟩) (sb ⟨2, by omega⟩))))
                    (E_W (constBlock16 (sb ⟨3, by omega⟩) (sb ⟨3, by omega⟩)))) := by
        refine qEq_trans (sumQ_append _ _) ?_
        refine qEq_add_congr ?_ (qEq_refl _)
        refine qEq_trans (sumQ_append _ _) ?_
        exact qEq_add_congr (sumQ_append _ _) (qEq_refl _)
      have h4 := qEq_add_congr (qEq_add_congr (qEq_add_congr (hblk_EW (sb ⟨0, by omega⟩)) (hblk_EW (sb ⟨1, by omega⟩))) (hblk_EW (sb ⟨2, by omega⟩))) (hblk_EW (sb ⟨3, by omega⟩))
      have hsumS : qEq (qAdd (qAdd (qAdd (qMul (qOfInt 16) (sb ⟨0, by omega⟩).toQ)
                                         (qMul (qOfInt 16) (sb ⟨1, by omega⟩).toQ))
                                   (qMul (qOfInt 16) (sb ⟨2, by omega⟩).toQ))
                             (qMul (qOfInt 16) (sb ⟨3, by omega⟩).toQ))
                       (qMul (qOfInt 16) (sumS ss)) := by
        have hm := sumQ_mul_left (qOfInt 16) ss (fun s => s.toQ)
        refine qEq_trans ?_ (qEq_symm hm)
        refine qEq_trans (qAdd_assoc _ _ _) ?_
        refine qEq_trans (qAdd_assoc _ _ _) ?_
        exact qEq_add_congr (qEq_refl _)
          (qEq_add_congr (qEq_refl _) (qEq_add_congr (qEq_refl _) (qEq_symm (qAdd_zero _))))
      exact qEq_trans hcomb (qEq_trans h4 hsumS)
    have hEX64 : qEq (E_X (constBlock16 (sb ⟨0, by omega⟩) (sb ⟨0, by omega⟩) ++
                           constBlock16 (sb ⟨1, by omega⟩) (sb ⟨1, by omega⟩) ++
                           constBlock16 (sb ⟨2, by omega⟩) (sb ⟨2, by omega⟩) ++
                           constBlock16 (sb ⟨3, by omega⟩) (sb ⟨3, by omega⟩)))
                     (qMul (qOfInt 16) (sumS ss)) := by
      unfold E_X
      rw [hmap_app, hmap_app, hmap_app]
      have hcomb :
          qEq (sumQ (((constBlock16 (sb ⟨0, by omega⟩) (sb ⟨0, by omega⟩)).map (fun c => (PQ.div (PQ.sq c.s) c.u).toQ) ++
                      (constBlock16 (sb ⟨1, by omega⟩) (sb ⟨1, by omega⟩)).map (fun c => (PQ.div (PQ.sq c.s) c.u).toQ)) ++
                     (constBlock16 (sb ⟨2, by omega⟩) (sb ⟨2, by omega⟩)).map (fun c => (PQ.div (PQ.sq c.s) c.u).toQ) ++
                     (constBlock16 (sb ⟨3, by omega⟩) (sb ⟨3, by omega⟩)).map (fun c => (PQ.div (PQ.sq c.s) c.u).toQ)))
              (qAdd (qAdd (qAdd (E_X (constBlock16 (sb ⟨0, by omega⟩) (sb ⟨0, by omega⟩)))
                                (E_X (constBlock16 (sb ⟨1, by omega⟩) (sb ⟨1, by omega⟩))))
                          (E_X (constBlock16 (sb ⟨2, by omega⟩) (sb ⟨2, by omega⟩))))
                    (E_X (constBlock16 (sb ⟨3, by omega⟩) (sb ⟨3, by omega⟩)))) := by
        refine qEq_trans (sumQ_append _ _) ?_
        refine qEq_add_congr ?_ (qEq_refl _)
        refine qEq_trans (sumQ_append _ _) ?_
        exact qEq_add_congr (sumQ_append _ _) (qEq_refl _)
      have h4 := qEq_add_congr (qEq_add_congr (qEq_add_congr (hblk_EX (sb ⟨0, by omega⟩)) (hblk_EX (sb ⟨1, by omega⟩))) (hblk_EX (sb ⟨2, by omega⟩))) (hblk_EX (sb ⟨3, by omega⟩))
      have hsumS : qEq (qAdd (qAdd (qAdd (qMul (qOfInt 16) (sb ⟨0, by omega⟩).toQ)
                                         (qMul (qOfInt 16) (sb ⟨1, by omega⟩).toQ))
                                   (qMul (qOfInt 16) (sb ⟨2, by omega⟩).toQ))
                             (qMul (qOfInt 16) (sb ⟨3, by omega⟩).toQ))
                       (qMul (qOfInt 16) (sumS ss)) := by
        have hm := sumQ_mul_left (qOfInt 16) ss (fun s => s.toQ)
        refine qEq_trans ?_ (qEq_symm hm)
        refine qEq_trans (qAdd_assoc _ _ _) ?_
        refine qEq_trans (qAdd_assoc _ _ _) ?_
        exact qEq_add_congr (qEq_refl _)
          (qEq_add_congr (qEq_refl _) (qEq_add_congr (qEq_refl _) (qEq_symm (qAdd_zero _))))
      exact qEq_trans hcomb (qEq_trans h4 hsumS)
    have hmul256 : qEq (qMul (qMul (qOfInt 16) (sumS ss)) (qMul (qOfInt 16) (sumS ss)))
                       (qMul (qOfInt 256) (qSq (sumS ss))) := by
      unfold qEq
      rw [qMul_num, qMul_den, qMul_num, qMul_den, qMul_num, qMul_den,
          qSq_num, qSq_den, qOfInt_num, qOfInt_den, qOfInt_num, qOfInt_den,
          Int.one_mul, Int.one_mul]
      let x := (sumS ss).num
      let d := (sumS ss).den
      change 16 * x * (16 * x) * (d * d) = 256 * (x * x) * (d * d)
      rw [Int.mul_assoc 16 x, Int.mul_left_comm x 16 x, ← Int.mul_assoc 16 16]; rfl
    unfold PhiBlock64 Phi
    exact qEq_trans (qEq_mul_congr hEW64 hEX64)
      (qEq_trans hmul256 (qEq_mul_congr (qEq_refl _) (qEq_symm hsq)))
  have hscale_lt : qLt (qMul (qOfInt 256) (Phi (withSigmaQuarter (isoList ss))))
                       (qMul (qOfInt 256) (Phi (withIdentity (isoList ss)))) := by
    unfold qLt at hstrict ⊢
    rw [qMul_num, qMul_den, qMul_num, qMul_den, qOfInt_num, qOfInt_den,
        Int.one_mul, Int.one_mul, Int.mul_assoc 256, Int.mul_assoc 256]
    exact mul_lt_mul_of_pos_left' hstrict (by omega)
  exact qLt_congr (qEq_symm h64_eq) (qEq_symm h16_eq) hscale_lt

def blkHetWitnessSb (b : Fin 4) : PQ :=
  match b.val with
  | 0 => PQ.ofPosInt 10 (by omega)
  | 1 => PQ.ofPosInt 3 (by omega)
  | 2 => PQ.ofPosInt 2 (by omega)
  | _ => PQ.ofPosInt 1 (by omega)

/-- Exact algebraic closed form `PhiBlock16 sb sb = 256 * ∑_b sb_b^2`. -/
private theorem phiBlock16_eq_256_sumSq (sb : Fin 4 → PQ) :
    qEq (PhiBlock16 sb sb)
        (qMul (qOfInt 256) (sumSqS [sb ⟨0, by omega⟩, sb ⟨1, by omega⟩, sb ⟨2, by omega⟩, sb ⟨3, by omega⟩])) := by
  unfold PhiBlock16 sumSqS
  have hmap : qEq (sumQ ([0, 1, 2, 3].map (fun b =>
                    if hb : b < 4 then Phi (constBlock16 (sb ⟨b, hb⟩) (sb ⟨b, hb⟩)) else qZero)))
                  (sumQ ([sb ⟨0, by omega⟩, sb ⟨1, by omega⟩, sb ⟨2, by omega⟩, sb ⟨3, by omega⟩].map
                    (fun s => qMul (qOfInt 256) (PQ.sq s).toQ))) :=
    qEq_add_congr (phi_constBlock16_eq _ _)
      (qEq_add_congr (phi_constBlock16_eq _ _)
        (qEq_add_congr (phi_constBlock16_eq _ _)
          (qEq_add_congr (phi_constBlock16_eq _ _) (qEq_refl _))))
  exact qEq_trans hmap
    (qEq_symm (sumQ_mul_left (qOfInt 256)
      [sb ⟨0, by omega⟩, sb ⟨1, by omega⟩, sb ⟨2, by omega⟩, sb ⟨3, by omega⟩]
      (fun s => (PQ.sq s).toQ)))

/-- Exact algebraic closed form `PhiBlock64 sb sb = 256 * (∑_b sb_b)^2`. -/
private theorem phiBlock64_eq_256_sqSum (sb : Fin 4 → PQ) :
    qEq (PhiBlock64 sb sb)
        (qMul (qOfInt 256) (qSq (sumS [sb ⟨0, by omega⟩, sb ⟨1, by omega⟩, sb ⟨2, by omega⟩, sb ⟨3, by omega⟩]))) := by
  let ss : List PQ := [sb ⟨0, by omega⟩, sb ⟨1, by omega⟩, sb ⟨2, by omega⟩, sb ⟨3, by omega⟩]
  have hblk_EW : ∀ s : PQ, qEq (E_W (constBlock16 s s)) (qMul (qOfInt 16) s.toQ) := by
    intro s
    unfold E_W constBlock16
    have h := sumQ_const (List.replicate 16 (Channel.mk PQ.one s s)) (PQ.mul (PQ.sq PQ.one) s).toQ
    have hm : (List.replicate 16 (Channel.mk PQ.one s s)).map (fun c => (PQ.mul (PQ.sq c.w) c.u).toQ) =
              (List.replicate 16 (Channel.mk PQ.one s s)).map (fun _ => (PQ.mul (PQ.sq PQ.one) s).toQ) := rfl
    rw [hm]
    have hlen : (List.replicate 16 (Channel.mk PQ.one s s)).length = 16 := rfl
    rw [hlen] at h
    refine qEq_trans h (qEq_mul_congr (qEq_refl _) ?_)
    unfold qEq
    rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_mul_num, pq_mul_den,
        pq_sq_num, pq_sq_den, pq_one_num, pq_one_den, Int.one_mul, Int.one_mul, Int.one_mul]
  have hblk_EX : ∀ s : PQ, qEq (E_X (constBlock16 s s)) (qMul (qOfInt 16) s.toQ) := by
    intro s
    unfold E_X constBlock16
    have h := sumQ_const (List.replicate 16 (Channel.mk PQ.one s s)) (PQ.div (PQ.sq s) s).toQ
    have hm : (List.replicate 16 (Channel.mk PQ.one s s)).map (fun c => (PQ.div (PQ.sq c.s) c.u).toQ) =
              (List.replicate 16 (Channel.mk PQ.one s s)).map (fun _ => (PQ.div (PQ.sq s) s).toQ) := rfl
    rw [hm]
    have hlen : (List.replicate 16 (Channel.mk PQ.one s s)).length = 16 := rfl
    rw [hlen] at h
    refine qEq_trans h (qEq_mul_congr (qEq_refl _) ?_)
    unfold qEq
    rw [pq_toQ_num, pq_toQ_den, pq_toQ_num, pq_toQ_den, pq_div_num, pq_div_den, pq_sq_num, pq_sq_den]
    rw [Int.mul_assoc, Int.mul_assoc, Int.mul_comm s.num (s.den * s.den), Int.mul_assoc]
  have hmap_app : ∀ (l1 l2 : List Channel) (f : Channel → QRat),
      (l1 ++ l2).map f = l1.map f ++ l2.map f := by
    intro l1 l2 f
    induction l1 with
    | nil => rfl
    | cons a rest ih => exact congrArg (List.cons (f a)) ih
  have hEW64 : qEq (E_W (constBlock16 (sb ⟨0, by omega⟩) (sb ⟨0, by omega⟩) ++
                         constBlock16 (sb ⟨1, by omega⟩) (sb ⟨1, by omega⟩) ++
                         constBlock16 (sb ⟨2, by omega⟩) (sb ⟨2, by omega⟩) ++
                         constBlock16 (sb ⟨3, by omega⟩) (sb ⟨3, by omega⟩)))
                   (qMul (qOfInt 16) (sumS ss)) := by
    unfold E_W
    rw [hmap_app, hmap_app, hmap_app]
    have hcomb :
        qEq (sumQ (((constBlock16 (sb ⟨0, by omega⟩) (sb ⟨0, by omega⟩)).map (fun c => (PQ.mul (PQ.sq c.w) c.u).toQ) ++
                    (constBlock16 (sb ⟨1, by omega⟩) (sb ⟨1, by omega⟩)).map (fun c => (PQ.mul (PQ.sq c.w) c.u).toQ)) ++
                   (constBlock16 (sb ⟨2, by omega⟩) (sb ⟨2, by omega⟩)).map (fun c => (PQ.mul (PQ.sq c.w) c.u).toQ) ++
                   (constBlock16 (sb ⟨3, by omega⟩) (sb ⟨3, by omega⟩)).map (fun c => (PQ.mul (PQ.sq c.w) c.u).toQ)))
            (qAdd (qAdd (qAdd (E_W (constBlock16 (sb ⟨0, by omega⟩) (sb ⟨0, by omega⟩)))
                              (E_W (constBlock16 (sb ⟨1, by omega⟩) (sb ⟨1, by omega⟩))))
                        (E_W (constBlock16 (sb ⟨2, by omega⟩) (sb ⟨2, by omega⟩))))
                  (E_W (constBlock16 (sb ⟨3, by omega⟩) (sb ⟨3, by omega⟩)))) := by
      refine qEq_trans (sumQ_append _ _) ?_
      refine qEq_add_congr ?_ (qEq_refl _)
      refine qEq_trans (sumQ_append _ _) ?_
      exact qEq_add_congr (sumQ_append _ _) (qEq_refl _)
    have h4 := qEq_add_congr (qEq_add_congr (qEq_add_congr (hblk_EW (sb ⟨0, by omega⟩)) (hblk_EW (sb ⟨1, by omega⟩))) (hblk_EW (sb ⟨2, by omega⟩))) (hblk_EW (sb ⟨3, by omega⟩))
    have hsumS : qEq (qAdd (qAdd (qAdd (qMul (qOfInt 16) (sb ⟨0, by omega⟩).toQ)
                                       (qMul (qOfInt 16) (sb ⟨1, by omega⟩).toQ))
                                 (qMul (qOfInt 16) (sb ⟨2, by omega⟩).toQ))
                           (qMul (qOfInt 16) (sb ⟨3, by omega⟩).toQ))
                     (qMul (qOfInt 16) (sumS ss)) := by
      have hm := sumQ_mul_left (qOfInt 16) ss (fun s => s.toQ)
      refine qEq_trans ?_ (qEq_symm hm)
      refine qEq_trans (qAdd_assoc _ _ _) ?_
      refine qEq_trans (qAdd_assoc _ _ _) ?_
      exact qEq_add_congr (qEq_refl _)
        (qEq_add_congr (qEq_refl _) (qEq_add_congr (qEq_refl _) (qEq_symm (qAdd_zero _))))
    exact qEq_trans hcomb (qEq_trans h4 hsumS)
  have hEX64 : qEq (E_X (constBlock16 (sb ⟨0, by omega⟩) (sb ⟨0, by omega⟩) ++
                         constBlock16 (sb ⟨1, by omega⟩) (sb ⟨1, by omega⟩) ++
                         constBlock16 (sb ⟨2, by omega⟩) (sb ⟨2, by omega⟩) ++
                         constBlock16 (sb ⟨3, by omega⟩) (sb ⟨3, by omega⟩)))
                   (qMul (qOfInt 16) (sumS ss)) := by
    unfold E_X
    rw [hmap_app, hmap_app, hmap_app]
    have hcomb :
        qEq (sumQ (((constBlock16 (sb ⟨0, by omega⟩) (sb ⟨0, by omega⟩)).map (fun c => (PQ.div (PQ.sq c.s) c.u).toQ) ++
                    (constBlock16 (sb ⟨1, by omega⟩) (sb ⟨1, by omega⟩)).map (fun c => (PQ.div (PQ.sq c.s) c.u).toQ)) ++
                   (constBlock16 (sb ⟨2, by omega⟩) (sb ⟨2, by omega⟩)).map (fun c => (PQ.div (PQ.sq c.s) c.u).toQ) ++
                   (constBlock16 (sb ⟨3, by omega⟩) (sb ⟨3, by omega⟩)).map (fun c => (PQ.div (PQ.sq c.s) c.u).toQ)))
            (qAdd (qAdd (qAdd (E_X (constBlock16 (sb ⟨0, by omega⟩) (sb ⟨0, by omega⟩)))
                              (E_X (constBlock16 (sb ⟨1, by omega⟩) (sb ⟨1, by omega⟩))))
                        (E_X (constBlock16 (sb ⟨2, by omega⟩) (sb ⟨2, by omega⟩))))
                  (E_X (constBlock16 (sb ⟨3, by omega⟩) (sb ⟨3, by omega⟩)))) := by
      refine qEq_trans (sumQ_append _ _) ?_
      refine qEq_add_congr ?_ (qEq_refl _)
      refine qEq_trans (sumQ_append _ _) ?_
      exact qEq_add_congr (sumQ_append _ _) (qEq_refl _)
    have h4 := qEq_add_congr (qEq_add_congr (qEq_add_congr (hblk_EX (sb ⟨0, by omega⟩)) (hblk_EX (sb ⟨1, by omega⟩))) (hblk_EX (sb ⟨2, by omega⟩))) (hblk_EX (sb ⟨3, by omega⟩))
    have hsumS : qEq (qAdd (qAdd (qAdd (qMul (qOfInt 16) (sb ⟨0, by omega⟩).toQ)
                                       (qMul (qOfInt 16) (sb ⟨1, by omega⟩).toQ))
                                 (qMul (qOfInt 16) (sb ⟨2, by omega⟩).toQ))
                           (qMul (qOfInt 16) (sb ⟨3, by omega⟩).toQ))
                     (qMul (qOfInt 16) (sumS ss)) := by
      have hm := sumQ_mul_left (qOfInt 16) ss (fun s => s.toQ)
      refine qEq_trans ?_ (qEq_symm hm)
      refine qEq_trans (qAdd_assoc _ _ _) ?_
      refine qEq_trans (qAdd_assoc _ _ _) ?_
      exact qEq_add_congr (qEq_refl _)
        (qEq_add_congr (qEq_refl _) (qEq_add_congr (qEq_refl _) (qEq_symm (qAdd_zero _))))
    exact qEq_trans hcomb (qEq_trans h4 hsumS)
  have hmul256 : qEq (qMul (qMul (qOfInt 16) (sumS ss)) (qMul (qOfInt 16) (sumS ss)))
                     (qMul (qOfInt 256) (qSq (sumS ss))) := by
    unfold qEq
    rw [qMul_num, qMul_den, qMul_num, qMul_den, qMul_num, qMul_den,
        qSq_num, qSq_den, qOfInt_num, qOfInt_den, qOfInt_num, qOfInt_den,
        Int.one_mul, Int.one_mul]
    let x := (sumS ss).num
    let d := (sumS ss).den
    change 16 * x * (16 * x) * (d * d) = 256 * (x * x) * (d * d)
    rw [Int.mul_assoc 16 x, Int.mul_left_comm x 16 x, ← Int.mul_assoc 16 16]; rfl
  unfold PhiBlock64 Phi
  exact qEq_trans (qEq_mul_congr hEW64 hEX64) hmul256

/-- **Theorem B.11 (Concrete Inter-Block Scale-Cancellation Witness `sb = [10, 3, 2, 1]`):**
    `PhiBlock16` is identically `29184` under BOTH `I` and `Sigma^{1/4}` (`4 * 29184 = 116736`),
    while `U_64 + Sigma^{1/4}` achieves `PhiBlock64 = 65536` (`-43.86%` exact drop!). -/
theorem witness_blkhet_scale_cancellation :
    qEq (PhiBlock16 blkHetWitnessSb blkHetWitnessSb) (qOfInt 29184) ∧
    qEq (PhiBlock16 blkHetWitnessSb (fun _ => PQ.one)) (qOfInt 29184) ∧
    qEq (PhiBlock64 blkHetWitnessSb blkHetWitnessSb) (qOfInt 65536) ∧
    qLt (PhiBlock64 blkHetWitnessSb blkHetWitnessSb) (qMul (qOfInt 4) (PhiBlock16 blkHetWitnessSb blkHetWitnessSb)) := by
  have h16 : qEq (PhiBlock16 blkHetWitnessSb blkHetWitnessSb) (qOfInt 29184) :=
    qEq_trans (phiBlock16_eq_256_sumSq blkHetWitnessSb) (by unfold qEq; decide)
  have h16_id : qEq (PhiBlock16 blkHetWitnessSb (fun _ => PQ.one)) (qOfInt 29184) :=
    qEq_trans (qEq_symm (phiBlock16_scale_cancellation blkHetWitnessSb blkHetWitnessSb)) h16
  have h64 : qEq (PhiBlock64 blkHetWitnessSb blkHetWitnessSb) (qOfInt 65536) :=
    qEq_trans (phiBlock64_eq_256_sqSum blkHetWitnessSb) (by unfold qEq; decide)
  have hlt : qLt (PhiBlock64 blkHetWitnessSb blkHetWitnessSb)
                 (qMul (qOfInt 4) (PhiBlock16 blkHetWitnessSb blkHetWitnessSb)) := by
    have hhet : ∃ b1 b2 : Fin 4, ¬ qEq (blkHetWitnessSb b1).toQ (blkHetWitnessSb b2).toQ :=
      ⟨⟨0, by omega⟩, ⟨3, by omega⟩, by unfold qEq; decide⟩
    exact phiBlock64_sigma_quarter_lt_decoupled blkHetWitnessSb hhet
  exact ⟨h16, h16_id, h64, hlt⟩

end Spec
