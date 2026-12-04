/-!
# Universal Minimum-Jerk Conservation, Discrete 6th-Order Euler-Lagrange Identity,
  Sawtooth Spectral Amplification, and Parseval White-Noise Obstruction

Pure-`Init` Lean 4.36.0 formalization (zero Mathlib, zero `sorry`, zero `axiom`,
zero `admit`, zero `partial`, zero `unsafe`, zero `native_decide`, zero `grind`,
zero `Classical.choice` — `1` literal `[]` + `7` `[propext, Quot.sound]`).
-/

namespace UniversalJerk

def d1 (u : Int → Int) (t : Int) : Int := u (t + 1) - u t
def d2 (u : Int → Int) (t : Int) : Int := u (t + 2) - 2 * u (t + 1) + u t
def d3 (u : Int → Int) (t : Int) : Int := u (t + 3) - 3 * u (t + 2) + 3 * u (t + 1) - u t
def d6 (u : Int → Int) (t : Int) : Int :=
  u (t + 6) - 6 * u (t + 5) + 15 * u (t + 4) - 20 * u (t + 3)
  + 15 * u (t + 2) - 6 * u (t + 1) + u t

private theorem sq_shift (k c : Int) :
    (k + c) * (k + c) = k * k + 2 * c * k + c * c := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm k c, Int.mul_assoc 2 c k]
  omega

private theorem mul_sq_shift (a k c : Int) :
    a * (k + c) * (k + c) = a * k * k + (2 * c) * (a * k) + (c * c) * a := by
  rw [Int.mul_assoc a (k + c) (k + c), sq_shift k c]
  rw [Int.mul_add, Int.mul_add]
  have h1 : a * (k * k) = a * k * k := (Int.mul_assoc a k k).symm
  have h2 : a * (2 * c * k) = 2 * c * (a * k) := by
    rw [← Int.mul_assoc a (2 * c) k, Int.mul_comm a (2 * c), Int.mul_assoc (2 * c) a k]
  have h3 : a * (c * c) = c * c * a := Int.mul_comm a (c * c)
  rw [h1, h2, h3]

/-- 1. Expressive curvature preservation: quadratics keep non-zero acceleration 2a. -/
theorem quad_d2_eq_two_a (a b c t : Int) :
    d2 (fun k => a * k * k + b * k + c) t = 2 * a := by
  unfold d2
  dsimp only
  have h2 := mul_sq_shift a t 2
  have h1 := mul_sq_shift a t 1
  have hb2 : b * (t + 2) = b * t + 2 * b := by rw [Int.mul_add, Int.mul_comm b 2]
  have hb1 : b * (t + 1) = b * t + b := by rw [Int.mul_add, Int.mul_one]
  rw [h2, h1, hb2, hb1]
  omega

/-- 2. Forward kernel: every discrete parabola has exact zero 3rd-order jerk. -/
theorem quad_d3_zero (a b c t : Int) :
    d3 (fun k => a * k * k + b * k + c) t = 0 := by
  unfold d3
  dsimp only
  have h3 := mul_sq_shift a t 3
  have h2 := mul_sq_shift a t 2
  have h1 := mul_sq_shift a t 1
  have hb3 : b * (t + 3) = b * t + 3 * b := by rw [Int.mul_add, Int.mul_comm b 3]
  have hb2 : b * (t + 2) = b * t + 2 * b := by rw [Int.mul_add, Int.mul_comm b 2]
  have hb1 : b * (t + 1) = b * t + b := by rw [Int.mul_add, Int.mul_one]
  rw [h3, h2, h1, hb3, hb2, hb1]
  omega

/-- 3. Exact converse: Delta^3 u = 0 everywhere implies u is uniquely quadratic on Nat. -/
theorem d3_zero_implies_quad (u : Int → Int) (h : ∀ t : Int, d3 u t = 0) :
    ∀ n : Nat,
      2 * u (Int.ofNat n) =
        (u 2 - 2 * u 1 + u 0) * (Int.ofNat n) * (Int.ofNat n)
        + (-u 2 + 4 * u 1 - 3 * u 0) * (Int.ofNat n)
        + 2 * u 0 := by
  intro n
  induction n using Nat.strongRecOn with
  | ind n ih =>
    match n with
    | 0 =>
      change 2 * u 0 = (u 2 - 2 * u 1 + u 0) * 0 * 0 + (-u 2 + 4 * u 1 - 3 * u 0) * 0 + 2 * u 0
      rw [Int.mul_zero, Int.mul_zero]
      omega
    | 1 =>
      change 2 * u 1 = (u 2 - 2 * u 1 + u 0) * 1 * 1 + (-u 2 + 4 * u 1 - 3 * u 0) * 1 + 2 * u 0
      rw [Int.mul_one, Int.mul_one, Int.mul_one]
      omega
    | 2 =>
      change 2 * u 2 = (u 2 - 2 * u 1 + u 0) * 2 * 2 + (-u 2 + 4 * u 1 - 3 * u 0) * 2 + 2 * u 0
      omega
    | k + 3 =>
      have hk0 := ih k (by omega)
      have hk1 := ih (k + 1) (by omega)
      have hk2 := ih (k + 2) (by omega)
      have hd := h (Int.ofNat k)
      unfold d3 at hd
      have hq := quad_d3_zero (u 2 - 2 * u 1 + u 0) (-u 2 + 4 * u 1 - 3 * u 0) (2 * u 0) (Int.ofNat k)
      unfold d3 at hq
      dsimp only at hq
      have h1 : (Int.ofNat (k + 1)) = Int.ofNat k + 1 := rfl
      have h2 : (Int.ofNat (k + 2)) = Int.ofNat k + 2 := rfl
      have h3 : (Int.ofNat (k + 3)) = Int.ofNat k + 3 := rfl
      rw [h1] at hk1
      rw [h2] at hk2
      rw [h3]
      omega

/-- 4. Non-vacuity witness: C^1 piecewise-quadratic kink has strictly positive jerk energy E3 = 2. -/
def c1Kink (t : Int) : Int := if t ≤ 0 then 0 else t * t

theorem c1Kink_jerk_pos :
    d3 c1Kink (-2) * d3 c1Kink (-2) + d3 c1Kink (-1) * d3 c1Kink (-1) = 2 := by
  decide

/-- 5. Spectral kink targeting: stride-2 Anthill sawtooth (-1)^t has exact 64x jerk vs 16x acc / 4x vel. -/
def sawtooth (t : Int) : Int := if t % 2 = 0 then 1 else -1

private theorem ite_true_eq {P : Prop} [Decidable P] {a b : Int} (h : P) :
    (if P then a else b) = a := by
  split
  · rfl
  · contradiction

private theorem ite_false_eq {P : Prop} [Decidable P] {a b : Int} (h : ¬ P) :
    (if P then a else b) = b := by
  split
  · contradiction
  · rfl

theorem sawtooth_amplification (t : Int) :
    d1 sawtooth t * d1 sawtooth t = 4 ∧
    d2 sawtooth t * d2 sawtooth t = 16 ∧
    d3 sawtooth t * d3 sawtooth t = 64 := by
  unfold d1 d2 d3 sawtooth
  have hmod : t % 2 = 0 ∨ t % 2 = 1 := by omega
  rcases hmod with h0 | h1
  · have hm1 : (t + 1) % 2 ≠ 0 := by omega
    have hm2 : (t + 2) % 2 = 0 := by omega
    have hm3 : (t + 3) % 2 ≠ 0 := by omega
    rw [ite_true_eq h0, ite_false_eq hm1, ite_true_eq hm2, ite_false_eq hm3]
    exact ⟨rfl, rfl, rfl⟩
  · have hm0 : t % 2 ≠ 0 := by omega
    have hm1 : (t + 1) % 2 = 0 := by omega
    have hm2 : (t + 2) % 2 ≠ 0 := by omega
    have hm3 : (t + 3) % 2 = 0 := by omega
    rw [ite_false_eq hm0, ite_true_eq hm1, ite_false_eq hm2, ite_true_eq hm3]
    exact ⟨rfl, rfl, rfl⟩

private theorem d6_add (f g : Int → Int) (t : Int) :
    d6 (fun k => f k + g k) t = d6 f t + d6 g t := by
  unfold d6
  dsimp only
  omega

private theorem d6_mul_left (c : Int) (f : Int → Int) (t : Int) :
    d6 (fun k => c * f k) t = c * d6 f t := by
  unfold d6
  dsimp only
  rw [Int.mul_add, Int.mul_sub, Int.mul_add, Int.mul_sub, Int.mul_add, Int.mul_sub]
  have h1 : 6 * (c * f (t + 5)) = c * (6 * f (t + 5)) := by
    rw [← Int.mul_assoc, Int.mul_comm 6 c, Int.mul_assoc]
  have h2 : 15 * (c * f (t + 4)) = c * (15 * f (t + 4)) := by
    rw [← Int.mul_assoc, Int.mul_comm 15 c, Int.mul_assoc]
  have h3 : 20 * (c * f (t + 3)) = c * (20 * f (t + 3)) := by
    rw [← Int.mul_assoc, Int.mul_comm 20 c, Int.mul_assoc]
  have h4 : 15 * (c * f (t + 2)) = c * (15 * f (t + 2)) := by
    rw [← Int.mul_assoc, Int.mul_comm 15 c, Int.mul_assoc]
  have h5 : 6 * (c * f (t + 1)) = c * (6 * f (t + 1)) := by
    rw [← Int.mul_assoc, Int.mul_comm 6 c, Int.mul_assoc]
  rw [h1, h2, h3, h4, h5]

private theorem pow2_eq (k : Int) : k ^ 2 = k * k := by
  rw [Int.pow_succ, Int.pow_succ, Int.pow_zero, Int.one_mul]

private theorem pow3_eq (k : Int) : k ^ 3 = k * k * k := by
  rw [Int.pow_succ, pow2_eq]

private theorem pow4_eq (k : Int) : k ^ 4 = k * k * k * k := by
  rw [Int.pow_succ, pow3_eq]

private theorem pow5_eq (k : Int) : k ^ 5 = k * k * k * k * k := by
  rw [Int.pow_succ, pow4_eq]

private theorem pow2_shift (k c : Int) :
    (k + c) ^ 2 = k ^ 2 + (2 * c) * k + c ^ 2 := by
  rw [pow2_eq, pow2_eq, pow2_eq]
  exact sq_shift k c

private theorem pow3_shift (k c : Int) :
    (k + c) ^ 3 = k ^ 3 + (3 * c) * k ^ 2 + (3 * c ^ 2) * k + c ^ 3 := by
  rw [Int.pow_succ (k + c) 2, pow2_shift k c]
  rw [Int.mul_add, Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul]
  have h3 : k ^ 2 * k = k ^ 3 := (Int.pow_succ k 2).symm
  have h2a : k ^ 2 * c = c * k ^ 2 := Int.mul_comm (k ^ 2) c
  have h2b : 2 * c * k * k = 2 * c * k ^ 2 := by
    rw [Int.mul_assoc (2 * c) k k, ← pow2_eq]
  have h1a : 2 * c * k * c = 2 * c ^ 2 * k := by
    rw [Int.mul_assoc (2 * c) k c, Int.mul_comm k c, ← Int.mul_assoc (2 * c) c k,
        Int.mul_assoc 2 c c, ← pow2_eq]
  have h1b : c ^ 2 * k = c ^ 2 * k := rfl
  have h0 : c ^ 2 * c = c ^ 3 := (Int.pow_succ c 2).symm
  have hc2 : (3 * c) * k ^ 2 = c * k ^ 2 + 2 * c * k ^ 2 := by
    rw [← Int.add_mul]; congr 1; omega
  have hc1 : (3 * c ^ 2) * k = 2 * c ^ 2 * k + c ^ 2 * k := by
    rw [← Int.add_mul]; congr 1; omega
  rw [h3, h2a, h2b, h1a, h0, hc2, hc1]
  omega

private theorem pow4_shift (k c : Int) :
    (k + c) ^ 4 = k ^ 4 + (4 * c) * k ^ 3 + (6 * c ^ 2) * k ^ 2 + (4 * c ^ 3) * k + c ^ 4 := by
  rw [Int.pow_succ (k + c) 3, pow3_shift k c]
  rw [Int.mul_add, Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul]
  have h4 : k ^ 3 * k = k ^ 4 := (Int.pow_succ k 3).symm
  have h3a : k ^ 3 * c = c * k ^ 3 := Int.mul_comm (k ^ 3) c
  have h3b : 3 * c * k ^ 2 * k = 3 * c * k ^ 3 := by
    rw [Int.mul_assoc (3 * c) (k ^ 2) k, ← Int.pow_succ k 2]
  have h2a : 3 * c * k ^ 2 * c = 3 * c ^ 2 * k ^ 2 := by
    rw [Int.mul_assoc (3 * c) (k ^ 2) c, Int.mul_comm (k ^ 2) c,
        ← Int.mul_assoc (3 * c) c (k ^ 2), Int.mul_assoc 3 c c, ← pow2_eq]
  have h2b : 3 * c ^ 2 * k * k = 3 * c ^ 2 * k ^ 2 := by
    rw [Int.mul_assoc (3 * c ^ 2) k k, ← pow2_eq]
  have h1a : 3 * c ^ 2 * k * c = 3 * c ^ 3 * k := by
    rw [Int.mul_assoc (3 * c ^ 2) k c, Int.mul_comm k c,
        ← Int.mul_assoc (3 * c ^ 2) c k, Int.mul_assoc 3 (c ^ 2) c, ← Int.pow_succ c 2]
  have h0 : c ^ 3 * c = c ^ 4 := (Int.pow_succ c 3).symm
  have hc3 : (4 * c) * k ^ 3 = c * k ^ 3 + 3 * c * k ^ 3 := by
    rw [← Int.add_mul]; congr 1; omega
  have hc2 : (6 * c ^ 2) * k ^ 2 = 3 * c ^ 2 * k ^ 2 + 3 * c ^ 2 * k ^ 2 := by
    rw [← Int.add_mul]; congr 1; omega
  have hc1 : (4 * c ^ 3) * k = 3 * c ^ 3 * k + c ^ 3 * k := by
    rw [← Int.add_mul]; congr 1; omega
  rw [h4, h3a, h3b, h2a, h2b, h1a, h0, hc3, hc2, hc1]
  omega

private theorem pow5_shift (k c : Int) :
    (k + c) ^ 5 =
      k ^ 5 + (5 * c) * k ^ 4 + (10 * c ^ 2) * k ^ 3
      + (10 * c ^ 3) * k ^ 2 + (5 * c ^ 4) * k + c ^ 5 := by
  rw [Int.pow_succ (k + c) 4, pow4_shift k c]
  rw [Int.mul_add, Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul,
      Int.add_mul, Int.add_mul, Int.add_mul, Int.add_mul]
  have h5 : k ^ 4 * k = k ^ 5 := (Int.pow_succ k 4).symm
  have h4a : k ^ 4 * c = c * k ^ 4 := Int.mul_comm (k ^ 4) c
  have h4b : 4 * c * k ^ 3 * k = 4 * c * k ^ 4 := by
    rw [Int.mul_assoc (4 * c) (k ^ 3) k, ← Int.pow_succ k 3]
  have h3a : 4 * c * k ^ 3 * c = 4 * c ^ 2 * k ^ 3 := by
    rw [Int.mul_assoc (4 * c) (k ^ 3) c, Int.mul_comm (k ^ 3) c,
        ← Int.mul_assoc (4 * c) c (k ^ 3), Int.mul_assoc 4 c c, ← pow2_eq]
  have h3b : 6 * c ^ 2 * k ^ 2 * k = 6 * c ^ 2 * k ^ 3 := by
    rw [Int.mul_assoc (6 * c ^ 2) (k ^ 2) k, ← Int.pow_succ k 2]
  have h2a : 6 * c ^ 2 * k ^ 2 * c = 6 * c ^ 3 * k ^ 2 := by
    rw [Int.mul_assoc (6 * c ^ 2) (k ^ 2) c, Int.mul_comm (k ^ 2) c,
        ← Int.mul_assoc (6 * c ^ 2) c (k ^ 2), Int.mul_assoc 6 (c ^ 2) c, ← Int.pow_succ c 2]
  have h2b : 4 * c ^ 3 * k * k = 4 * c ^ 3 * k ^ 2 := by
    rw [Int.mul_assoc (4 * c ^ 3) k k, ← pow2_eq]
  have h1a : 4 * c ^ 3 * k * c = 4 * c ^ 4 * k := by
    rw [Int.mul_assoc (4 * c ^ 3) k c, Int.mul_comm k c,
        ← Int.mul_assoc (4 * c ^ 3) c k, Int.mul_assoc 4 (c ^ 3) c, ← Int.pow_succ c 3]
  have h0 : c ^ 4 * c = c ^ 5 := (Int.pow_succ c 4).symm
  have hc4 : (5 * c) * k ^ 4 = c * k ^ 4 + 4 * c * k ^ 4 := by
    rw [← Int.add_mul]; congr 1; omega
  have hc3 : (10 * c ^ 2) * k ^ 3 = 4 * c ^ 2 * k ^ 3 + 6 * c ^ 2 * k ^ 3 := by
    rw [← Int.add_mul]; congr 1; omega
  have hc2 : (10 * c ^ 3) * k ^ 2 = 6 * c ^ 3 * k ^ 2 + 4 * c ^ 3 * k ^ 2 := by
    rw [← Int.add_mul]; congr 1; omega
  have hc1 : (5 * c ^ 4) * k = 4 * c ^ 4 * k + c ^ 4 * k := by
    rw [← Int.add_mul]; congr 1; omega
  rw [h5, h4a, h4b, h3a, h3b, h2a, h2b, h1a, h0, hc4, hc3, hc2, hc1]
  omega

private theorem d6_const (c0 t : Int) : d6 (fun _ => c0) t = 0 := by
  unfold d6; dsimp only; omega

private theorem d6_id (t : Int) : d6 (fun k => k) t = 0 := by
  unfold d6; dsimp only; omega

private theorem d6_pow2 (t : Int) : d6 (fun k => k ^ 2) t = 0 := by
  unfold d6; dsimp only
  rw [pow2_shift t 6, pow2_shift t 5, pow2_shift t 4,
      pow2_shift t 3, pow2_shift t 2, pow2_shift t 1]
  omega

private theorem d6_pow3 (t : Int) : d6 (fun k => k ^ 3) t = 0 := by
  unfold d6; dsimp only
  rw [pow3_shift t 6, pow3_shift t 5, pow3_shift t 4,
      pow3_shift t 3, pow3_shift t 2, pow3_shift t 1]
  omega

private theorem d6_pow4 (t : Int) : d6 (fun k => k ^ 4) t = 0 := by
  unfold d6; dsimp only
  rw [pow4_shift t 6, pow4_shift t 5, pow4_shift t 4,
      pow4_shift t 3, pow4_shift t 2, pow4_shift t 1]
  omega

private theorem d6_pow5 (t : Int) : d6 (fun k => k ^ 5) t = 0 := by
  unfold d6; dsimp only
  rw [pow5_shift t 6, pow5_shift t 5, pow5_shift t 4,
      pow5_shift t 3, pow5_shift t 2, pow5_shift t 1]
  omega

/-- 6. Flash-Hogan quintic polynomials lie in the exact kernel of the 6th-order Euler-Lagrange operator -d6. -/
theorem quintic_euler_lagrange_zero (c0 c1 c2 c3 c4 c5 t : Int) :
    d6 (fun k => c0 + c1 * k + c2 * k^2 + c3 * k^3 + c4 * k^4 + c5 * k^5) t = 0 := by
  rw [d6_add (fun k => c0 + c1 * k + c2 * k^2 + c3 * k^3 + c4 * k^4) (fun k => c5 * k^5) t]
  rw [d6_add (fun k => c0 + c1 * k + c2 * k^2 + c3 * k^3) (fun k => c4 * k^4) t]
  rw [d6_add (fun k => c0 + c1 * k + c2 * k^2) (fun k => c3 * k^3) t]
  rw [d6_add (fun k => c0 + c1 * k) (fun k => c2 * k^2) t]
  rw [d6_add (fun _ => c0) (fun k => c1 * k) t]
  rw [d6_const c0 t, d6_mul_left c1 (fun k => k) t, d6_id t]
  rw [d6_mul_left c2 (fun k => k^2) t, d6_pow2 t]
  rw [d6_mul_left c3 (fun k => k^3) t, d6_pow3 t]
  rw [d6_mul_left c4 (fun k => k^4) t, d6_pow4 t]
  rw [d6_mul_left c5 (fun k => k^5) t, d6_pow5 t]
  rw [Int.mul_zero, Int.mul_zero, Int.mul_zero, Int.mul_zero, Int.mul_zero]
  rfl

/-- 7. Exact Discrete Euler-Lagrange Summation-by-Parts Identity on impulse test basis e_k. -/
def deltaBasis (k t : Int) : Int := if t = k then 1 else 0

theorem discrete_euler_lagrange_impulse (u : Int → Int) (k : Int) :
    d3 u (k - 3) * d3 (deltaBasis k) (k - 3)
    + d3 u (k - 2) * d3 (deltaBasis k) (k - 2)
    + d3 u (k - 1) * d3 (deltaBasis k) (k - 1)
    + d3 u k * d3 (deltaBasis k) k
    = -d6 u (k - 3) := by
  unfold d3 d6 deltaBasis
  have hn3 : k - 3 ≠ k := by omega
  have hn2 : k - 2 ≠ k := by omega
  have hn1 : k - 1 ≠ k := by omega
  have hp1 : k + 1 ≠ k := by omega
  have hp2 : k + 2 ≠ k := by omega
  have hp3 : k + 3 ≠ k := by omega
  have heq0 : k - 3 + 3 = k := by omega
  have heq1 : k - 3 + 2 = k - 1 := by omega
  have heq2 : k - 3 + 1 = k - 2 := by omega
  have heq3 : k - 2 + 3 = k + 1 := by omega
  have heq4 : k - 2 + 2 = k := by omega
  have heq5 : k - 2 + 1 = k - 1 := by omega
  have heq6 : k - 1 + 3 = k + 2 := by omega
  have heq7 : k - 1 + 2 = k + 1 := by omega
  have heq8 : k - 1 + 1 = k := by omega
  have heq9 : k - 3 + 6 = k + 3 := by omega
  have heq10 : k - 3 + 5 = k + 2 := by omega
  have heq11 : k - 3 + 4 = k + 1 := by omega
  rw [heq0, heq1, heq2, heq3, heq4, heq5, heq6, heq7, heq8, heq9, heq10, heq11]
  rw [ite_true_eq rfl, ite_false_eq hn3, ite_false_eq hn2, ite_false_eq hn1, ite_false_eq hp1, ite_false_eq hp2, ite_false_eq hp3]
  omega

/-- 8. Parseval White-Noise Obstruction for Proximal AdamW-Jerk vs Acc-Damp (cleared denominators):
    For any p > 0 and q > p (alpha = p/q in (0,1)), (1+alpha)/(1+3*alpha) > (1-alpha)/(1+alpha). -/
theorem parseval_whitenoise_obstruction (p q : Int) (hp : 0 < p) (_hpq : p < q) :
    (q + p) * (q + p) > (q - p) * (q + 3 * p) := by
  have h1 : (q + p) * (q + p) = q * q + 2 * (q * p) + p * p := by
    rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm p q]
    omega
  have h2 : (q - p) * (q + 3 * p) = q * q + 2 * (q * p) - 3 * (p * p) := by
    rw [Int.sub_mul, Int.mul_add, Int.mul_add, Int.mul_comm p q]
    have ha : q * (3 * p) = 3 * (q * p) := by
      rw [← Int.mul_assoc, Int.mul_comm q 3, Int.mul_assoc]
    have hb : p * (3 * p) = 3 * (p * p) := by
      rw [← Int.mul_assoc, Int.mul_comm p 3, Int.mul_assoc]
    rw [ha, hb]
    omega
  have hpos : 0 < p * p := Int.mul_pos hp hp
  rw [h1, h2]
  omega

end UniversalJerk
