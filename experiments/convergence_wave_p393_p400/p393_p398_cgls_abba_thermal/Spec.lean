/-
  Spec.lean — Clean-room Pure-Init Lean 4.36.0 Formalization
  Study: EXP-P393-P395-CGLS-GRIND-EXACT
  Zero Mathlib, zero external packages, zero Classical.choice, zero Quot.sound, zero sorry.

  Contents:
    Section 1: Core algebraic & data definitions (QRat, gaussSum, finSum, det3, IntPair, clampDec)
    Section 2: Alternating multilinearity of 3x3 column determinant (det3Cols)
    Section 3: Part B.1 — Arbitrary-Dimension Exact CGLS Residual Monotonicity & Global Optimality
    Section 4: Part A — All 30 Preregistered Diagnostic Theorems (T1..T4), proved constructively
    Section 5: Part B.2 — Co-Timed Multiplicative, ABBA Linear, & Thue-Morse Quadratic Cancellation
-/

namespace Spec

/-! ### Section 1: Core Definitions & Elementary Choice-Free Helpers -/

structure QRat where
  num : Int
  den : Int
  den_pos : 0 < den

def qratEq (p q : QRat) : Prop :=
  p.num * q.den = q.num * p.den

def qratLe (p q : QRat) : Prop :=
  p.num * q.den ≤ q.num * p.den

def qratAdd (p q : QRat) : QRat :=
  ⟨p.num * q.den + q.num * p.den, p.den * q.den, Int.mul_pos p.den_pos q.den_pos⟩

def qratMul (p q : QRat) : QRat :=
  ⟨p.num * q.num, p.den * q.den, Int.mul_pos p.den_pos q.den_pos⟩

def qratOne : QRat := ⟨1, 1, by decide⟩

def qratPow (p : QRat) : Nat → QRat
  | 0 => qratOne
  | n + 1 => qratMul p (qratPow p n)

def gaussSum : Nat → Nat
  | 0 => 0
  | n + 1 => gaussSum n + (n + 1)

def finSum (f : Nat → Nat) : Nat → Nat
  | 0 => 0
  | n + 1 => finSum f n + f n

def det3 (a11 a12 a13 a21 a22 a23 a31 a32 a33 : Int) : Int :=
  a11 * (a22 * a33 - a23 * a32)
  - a12 * (a21 * a33 - a23 * a31)
  + a13 * (a21 * a32 - a22 * a31)

def det3Rank2 (c1 c2 u1 u2 u3 v1 v2 v3 : Int) : Int :=
  det3
    (c1 * u1 * u1 + c2 * v1 * v1) (c1 * u1 * u2 + c2 * v1 * v2) (c1 * u1 * u3 + c2 * v1 * v3)
    (c1 * u2 * u1 + c2 * v2 * v1) (c1 * u2 * u2 + c2 * v2 * v2) (c1 * u2 * u3 + c2 * v2 * v3)
    (c1 * u3 * u1 + c2 * v3 * v1) (c1 * u3 * u2 + c2 * v3 * v2) (c1 * u3 * u3 + c2 * v3 * v3)

structure IntPair where
  fst : Int
  snd : Int

def clampDec (x lo hi : Int) : Int :=
  match Int.decLe x lo with
  | isTrue _ => lo
  | isFalse _ =>
    match Int.decLe hi x with
    | isTrue _ => hi
    | isFalse _ => x

/-- Choice-free sign split on Int via explicit `Int.decLe`. -/
theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases Int.decLe 0 x with
  | isTrue h => exact Int.mul_nonneg h h
  | isFalse h =>
    have hlt : x < 0 := Int.lt_of_not_ge h
    have hle : x ≤ 0 := Int.le_of_lt hlt
    have hneg : 0 ≤ -x := Int.neg_nonneg_of_nonpos hle
    have heq : (-x) * (-x) = x * x := Int.neg_mul_neg x x
    rw [← heq]
    exact Int.mul_nonneg hneg hneg

theorem int_sq_pos_of_ne_zero {x : Int} (hx : x ≠ 0) : 0 < x * x := by
  cases Int.decLe 0 x with
  | isTrue h =>
    have hpos : 0 < x := by
      cases Int.decLt 0 x with
      | isTrue hlt => exact hlt
      | isFalse hge =>
        have hle0 : x ≤ 0 := Int.le_of_not_gt hge
        exact False.elim (hx (Int.le_antisymm hle0 h))
    exact Int.mul_pos hpos hpos
  | isFalse h =>
    have hlt : x < 0 := Int.lt_of_not_ge h
    have hpos : 0 < -x := Int.neg_pos_of_neg hlt
    have heq : (-x) * (-x) = x * x := Int.neg_mul_neg x x
    rw [← heq]
    exact Int.mul_pos hpos hpos

theorem int_sq_eq_zero_iff (x : Int) : x * x = 0 ↔ x = 0 := by
  constructor
  · intro h
    cases Int.decEq x 0 with
    | isTrue hz => exact hz
    | isFalse hne =>
      have hpos : 0 < x * x := int_sq_pos_of_ne_zero hne
      rw [h] at hpos
      exact False.elim (Int.lt_irrefl 0 hpos)
  · intro h
    rw [h]
    exact Int.mul_zero 0

theorem int_two_mul (a : Int) : 2 * a = a + a := by
  rw [show (2 : Int) = 1 + 1 from rfl, Int.add_mul, Int.one_mul]

theorem int_sq_sub (a b : Int) : (a - b) * (a - b) = a * a - 2 * (a * b) + b * b := by
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub, Int.mul_comm b a, int_two_mul]
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg,
      Int.neg_add, Int.neg_neg, Int.neg_add]
  ac_rfl

theorem int_sq_add (a b : Int) : (a + b) * (a + b) = a * a + 2 * (a * b) + b * b := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add, Int.mul_comm b a, int_two_mul]
  ac_rfl

theorem int_sub_add_pair (a1 a2 b1 b2 : Int) :
    (a1 + a2) - (b1 + b2) = (a1 - b1) + (a2 - b2) := by
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.neg_add]
  ac_rfl

theorem int_det_combine (p1 p2 q1 q2 r1 r2 : Int) :
    (p1 + p2) - (q1 + q2) + (r1 + r2) = (p1 - q1 + r1) + (p2 - q2 + r2) := by
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.neg_add]
  ac_rfl

/-! ### Section 2: Alternating Multilinearity of 3x3 Column Determinant (Choice-Free) -/

structure Vec3 where
  x : Int
  y : Int
  z : Int

def v3Add (u v : Vec3) : Vec3 := ⟨u.x + v.x, u.y + v.y, u.z + v.z⟩
def v3Scale (s : Int) (u : Vec3) : Vec3 := ⟨s * u.x, s * u.y, s * u.z⟩

def det3Cols (a b c : Vec3) : Int :=
  det3 a.x b.x c.x a.y b.y c.y a.z b.z c.z

theorem det3Cols_add_1 (a1 a2 b c : Vec3) :
    det3Cols (v3Add a1 a2) b c = det3Cols a1 b c + det3Cols a2 b c := by
  dsimp only [det3Cols, det3, v3Add]
  have h1 : (a1.x + a2.x) * (b.y * c.z - c.y * b.z) =
      a1.x * (b.y * c.z - c.y * b.z) + a2.x * (b.y * c.z - c.y * b.z) := Int.add_mul _ _ _
  have h2 : b.x * ((a1.y + a2.y) * c.z - c.y * (a1.z + a2.z)) =
      b.x * (a1.y * c.z - c.y * a1.z) + b.x * (a2.y * c.z - c.y * a2.z) := by
    rw [Int.add_mul, Int.mul_add, int_sub_add_pair, Int.mul_add]
  have h3 : c.x * ((a1.y + a2.y) * b.z - b.y * (a1.z + a2.z)) =
      c.x * (a1.y * b.z - b.y * a1.z) + c.x * (a2.y * b.z - b.y * a2.z) := by
    rw [Int.add_mul, Int.mul_add, int_sub_add_pair, Int.mul_add]
  rw [h1, h2, h3]
  exact int_det_combine _ _ _ _ _ _

theorem det3Cols_add_2 (a b1 b2 c : Vec3) :
    det3Cols a (v3Add b1 b2) c = det3Cols a b1 c + det3Cols a b2 c := by
  dsimp only [det3Cols, det3, v3Add]
  have h1 : a.x * ((b1.y + b2.y) * c.z - c.y * (b1.z + b2.z)) =
      a.x * (b1.y * c.z - c.y * b1.z) + a.x * (b2.y * c.z - c.y * b2.z) := by
    rw [Int.add_mul, Int.mul_add, int_sub_add_pair, Int.mul_add]
  have h2 : (b1.x + b2.x) * (a.y * c.z - c.y * a.z) =
      b1.x * (a.y * c.z - c.y * a.z) + b2.x * (a.y * c.z - c.y * a.z) := Int.add_mul _ _ _
  have h3 : c.x * (a.y * (b1.z + b2.z) - (b1.y + b2.y) * a.z) =
      c.x * (a.y * b1.z - b1.y * a.z) + c.x * (a.y * b2.z - b2.y * a.z) := by
    rw [Int.mul_add, Int.add_mul, int_sub_add_pair, Int.mul_add]
  rw [h1, h2, h3]
  exact int_det_combine _ _ _ _ _ _

theorem det3Cols_add_3 (a b c1 c2 : Vec3) :
    det3Cols a b (v3Add c1 c2) = det3Cols a b c1 + det3Cols a b c2 := by
  dsimp only [det3Cols, det3, v3Add]
  have h1 : a.x * (b.y * (c1.z + c2.z) - (c1.y + c2.y) * b.z) =
      a.x * (b.y * c1.z - c1.y * b.z) + a.x * (b.y * c2.z - c2.y * b.z) := by
    rw [Int.mul_add, Int.add_mul, int_sub_add_pair, Int.mul_add]
  have h2 : b.x * (a.y * (c1.z + c2.z) - (c1.y + c2.y) * a.z) =
      b.x * (a.y * c1.z - c1.y * a.z) + b.x * (a.y * c2.z - c2.y * a.z) := by
    rw [Int.mul_add, Int.add_mul, int_sub_add_pair, Int.mul_add]
  have h3 : (c1.x + c2.x) * (a.y * b.z - b.y * a.z) =
      c1.x * (a.y * b.z - b.y * a.z) + c2.x * (a.y * b.z - b.y * a.z) := Int.add_mul _ _ _
  rw [h1, h2, h3]
  exact int_det_combine _ _ _ _ _ _

theorem det3Cols_scale_1 (s : Int) (a b c : Vec3) :
    det3Cols (v3Scale s a) b c = s * det3Cols a b c := by
  dsimp only [det3Cols, det3, v3Scale]
  have h1 : s * a.x * (b.y * c.z - c.y * b.z) = s * (a.x * (b.y * c.z - c.y * b.z)) := by ac_rfl
  have h2 : b.x * (s * a.y * c.z - c.y * (s * a.z)) = s * (b.x * (a.y * c.z - c.y * a.z)) := by
    have hm1 : s * a.y * c.z = s * (a.y * c.z) := by ac_rfl
    have hm2 : c.y * (s * a.z) = s * (c.y * a.z) := by ac_rfl
    rw [hm1, hm2, ← Int.mul_sub]
    ac_rfl
  have h3 : c.x * (s * a.y * b.z - b.y * (s * a.z)) = s * (c.x * (a.y * b.z - b.y * a.z)) := by
    have hm1 : s * a.y * b.z = s * (a.y * b.z) := by ac_rfl
    have hm2 : b.y * (s * a.z) = s * (b.y * a.z) := by ac_rfl
    rw [hm1, hm2, ← Int.mul_sub]
    ac_rfl
  rw [h1, h2, h3, ← Int.mul_sub, ← Int.mul_add]

theorem det3Cols_scale_2 (s : Int) (a b c : Vec3) :
    det3Cols a (v3Scale s b) c = s * det3Cols a b c := by
  dsimp only [det3Cols, det3, v3Scale]
  have h1 : a.x * (s * b.y * c.z - c.y * (s * b.z)) = s * (a.x * (b.y * c.z - c.y * b.z)) := by
    have hm1 : s * b.y * c.z = s * (b.y * c.z) := by ac_rfl
    have hm2 : c.y * (s * b.z) = s * (c.y * b.z) := by ac_rfl
    rw [hm1, hm2, ← Int.mul_sub]
    ac_rfl
  have h2 : s * b.x * (a.y * c.z - c.y * a.z) = s * (b.x * (a.y * c.z - c.y * a.z)) := by ac_rfl
  have h3 : c.x * (a.y * (s * b.z) - s * b.y * a.z) = s * (c.x * (a.y * b.z - b.y * a.z)) := by
    have hm1 : a.y * (s * b.z) = s * (a.y * b.z) := by ac_rfl
    have hm2 : s * b.y * a.z = s * (b.y * a.z) := by ac_rfl
    rw [hm1, hm2, ← Int.mul_sub]
    ac_rfl
  rw [h1, h2, h3, ← Int.mul_sub, ← Int.mul_add]

theorem det3Cols_scale_3 (s : Int) (a b c : Vec3) :
    det3Cols a b (v3Scale s c) = s * det3Cols a b c := by
  dsimp only [det3Cols, det3, v3Scale]
  have h1 : a.x * (b.y * (s * c.z) - s * c.y * b.z) = s * (a.x * (b.y * c.z - c.y * b.z)) := by
    have hm1 : b.y * (s * c.z) = s * (b.y * c.z) := by ac_rfl
    have hm2 : s * c.y * b.z = s * (c.y * b.z) := by ac_rfl
    rw [hm1, hm2, ← Int.mul_sub]
    ac_rfl
  have h2 : b.x * (a.y * (s * c.z) - s * c.y * a.z) = s * (b.x * (a.y * c.z - c.y * a.z)) := by
    have hm1 : a.y * (s * c.z) = s * (a.y * c.z) := by ac_rfl
    have hm2 : s * c.y * a.z = s * (c.y * a.z) := by ac_rfl
    rw [hm1, hm2, ← Int.mul_sub]
    ac_rfl
  have h3 : s * c.x * (a.y * b.z - b.y * a.z) = s * (c.x * (a.y * b.z - b.y * a.z)) := by ac_rfl
  rw [h1, h2, h3, ← Int.mul_sub, ← Int.mul_add]

theorem det3Cols_dup_12 (a c : Vec3) : det3Cols a a c = 0 := by
  dsimp only [det3Cols, det3]
  rw [Int.sub_self, Int.sub_self, Int.mul_zero, Int.add_zero]

theorem det3Cols_dup_23 (a b : Vec3) : det3Cols a b b = 0 := by
  dsimp only [det3Cols, det3]
  rw [Int.sub_self, Int.mul_zero, Int.zero_sub]
  exact Int.add_left_neg _

theorem det3Cols_dup_13 (a b : Vec3) : det3Cols a b a = 0 := by
  dsimp only [det3Cols, det3]
  rw [Int.sub_self, Int.mul_zero, Int.sub_zero]
  have hswap : a.y * b.z - b.y * a.z = -(b.y * a.z - a.y * b.z) := by
    rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg, Int.add_comm]
  rw [hswap, Int.mul_neg]
  exact Int.add_right_neg _

theorem det3Cols_span2_zero (u v : Vec3) (a1 b1 a2 b2 a3 b3 : Int) :
    det3Cols (v3Add (v3Scale a1 u) (v3Scale b1 v))
             (v3Add (v3Scale a2 u) (v3Scale b2 v))
             (v3Add (v3Scale a3 u) (v3Scale b3 v)) = 0 := by
  rw [det3Cols_add_1]
  rw [det3Cols_add_2, det3Cols_add_2]
  rw [det3Cols_add_3, det3Cols_add_3, det3Cols_add_3, det3Cols_add_3]
  rw [det3Cols_scale_1, det3Cols_scale_2, det3Cols_scale_3,
      det3Cols_scale_1, det3Cols_scale_2, det3Cols_scale_3,
      det3Cols_scale_1, det3Cols_scale_2, det3Cols_scale_3,
      det3Cols_scale_1, det3Cols_scale_2, det3Cols_scale_3,
      det3Cols_scale_1, det3Cols_scale_2, det3Cols_scale_3,
      det3Cols_scale_1, det3Cols_scale_2, det3Cols_scale_3,
      det3Cols_scale_1, det3Cols_scale_2, det3Cols_scale_3,
      det3Cols_scale_1, det3Cols_scale_2, det3Cols_scale_3]
  rw [det3Cols_dup_12 u u, det3Cols_dup_12 u v, det3Cols_dup_13 u v, det3Cols_dup_23 u v,
      det3Cols_dup_23 v u, det3Cols_dup_13 v u, det3Cols_dup_12 v u, det3Cols_dup_12 v v]
  repeat rw [Int.mul_zero]
  repeat rw [Int.add_zero]

/-! ### Section 3: Part B.1 — Arbitrary-Dimension Exact CGLS Residual Monotonicity & Global Optimality -/

def dot : List Int → List Int → Int
  | [], _ => 0
  | _, [] => 0
  | a :: as, b :: bs => a * b + dot as bs

def normSq (v : List Int) : Int := dot v v

def vscale (s : Int) : List Int → List Int
  | [] => []
  | a :: as => (s * a) :: vscale s as

def vadd : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a + b) :: vadd as bs

def vsub : List Int → List Int → List Int
  | [], _ => []
  | _, [] => []
  | a :: as, b :: bs => (a - b) :: vsub as bs

/-- Cleared-denominator optimal 1-step CGLS residual: `D * r - c * q`,
    where `D = normSq q` and `c = dot r q`. -/
def cglsStepResidual (r q : List Int) : List Int :=
  vsub (vscale (normSq q) r) (vscale (dot r q) q)

theorem vscale_length (s : Int) : ∀ v : List Int, (vscale s v).length = v.length
  | [] => rfl
  | _ :: vs => congrArg Nat.succ (vscale_length s vs)

theorem vsub_length : ∀ u v : List Int, u.length = v.length → (vsub u v).length = u.length
  | [], [], _ => rfl
  | _ :: us, _ :: vs, h =>
    congrArg Nat.succ (vsub_length us vs (Nat.succ.inj h))

theorem dot_comm : ∀ u v : List Int, dot u v = dot v u
  | [], [] => rfl
  | [], _ :: _ => rfl
  | _ :: _, [] => rfl
  | a :: as, b :: bs => by
    dsimp only [dot]
    rw [Int.mul_comm a b, dot_comm as bs]

theorem normSq_nonneg : ∀ v : List Int, 0 ≤ normSq v
  | [] => Int.le_refl 0
  | a :: as => by
    dsimp only [normSq, dot]
    exact Int.add_nonneg (int_sq_nonneg a) (normSq_nonneg as)

theorem dot_zero_of_normSq_zero : ∀ q r : List Int, r.length = q.length → normSq q = 0 → dot r q = 0
  | [], [], _, _ => rfl
  | a :: as, b :: bs, hlen, hnz => by
    dsimp only [normSq, dot] at hnz ⊢
    have ha0 : 0 ≤ a * a := int_sq_nonneg a
    have htail0 : 0 ≤ normSq as := normSq_nonneg as
    have ha_le : a * a ≤ 0 := by
      have hsum : a * a + normSq as ≤ 0 := Int.le_of_eq hnz
      have h1 : a * a + 0 ≤ a * a + normSq as := Int.add_le_add_left htail0 (a * a)
      rw [Int.add_zero] at h1
      exact Int.le_trans h1 hsum
    have ha_sq : a * a = 0 := Int.le_antisymm ha_le ha0
    have ha : a = 0 := (int_sq_eq_zero_iff a).mp ha_sq
    have htail : normSq as = 0 := by
      rw [ha_sq, Int.zero_add] at hnz
      exact hnz
    have hrec : dot bs as = 0 := dot_zero_of_normSq_zero as bs (Nat.succ.inj hlen) htail
    rw [ha, Int.mul_zero, hrec, Int.add_zero]

theorem dot_vscale_left (s : Int) : ∀ u v : List Int, dot (vscale s u) v = s * dot u v
  | [], _ => (Int.mul_zero s).symm
  | _ :: _, [] => (Int.mul_zero s).symm
  | a :: as, b :: bs => by
    dsimp only [vscale, dot]
    rw [Int.mul_add, Int.mul_assoc s a b, dot_vscale_left s as bs]

theorem dot_vscale_right (s : Int) (u v : List Int) : dot u (vscale s v) = s * dot u v := by
  rw [dot_comm u (vscale s v), dot_vscale_left, dot_comm]

theorem dot_vsub_left : ∀ u v w : List Int, u.length = v.length →
    dot (vsub u v) w = dot u w - dot v w
  | [], [], _, _ => (Int.sub_self 0).symm
  | _ :: _, _ :: _, [], _ => (Int.sub_self 0).symm
  | a :: as, b :: bs, c :: cs, hlen => by
    dsimp only [vsub, dot]
    rw [Int.sub_mul, dot_vsub_left as bs cs (Nat.succ.inj hlen)]
    exact (int_sub_add_pair (a * c) (dot as cs) (b * c) (dot bs cs)).symm

theorem dot_vsub_right (w u v : List Int) (hlen : u.length = v.length) :
    dot w (vsub u v) = dot w u - dot w v := by
  rw [dot_comm w (vsub u v), dot_vsub_left u v w hlen, dot_comm u w, dot_comm v w]

theorem normSq_vscale (s : Int) (v : List Int) : normSq (vscale s v) = s * s * normSq v := by
  dsimp only [normSq]
  rw [dot_vscale_left, dot_vscale_right, Int.mul_assoc]

theorem normSq_vsub (u v : List Int) (hlen : u.length = v.length) :
    normSq (vsub u v) = normSq u - 2 * dot u v + normSq v := by
  dsimp only [normSq]
  rw [dot_vsub_left u v (vsub u v) hlen]
  rw [dot_vsub_right u u v hlen, dot_vsub_right v u v hlen]
  rw [dot_comm v u, int_two_mul]
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg,
      Int.sub_eq_add_neg, Int.neg_add, Int.neg_neg, Int.neg_add]
  ac_rfl

/-- Exact orthogonality of the cleared-denominator 1-step CGLS residual to `q`. -/
theorem cgls_cleared_residual_orthog (r q : List Int) (hlen : r.length = q.length) :
    dot (cglsStepResidual r q) q = 0 := by
  dsimp only [cglsStepResidual]
  have hl : (vscale (normSq q) r).length = (vscale (dot r q) q).length := by
    rw [vscale_length, vscale_length, hlen]
  rw [dot_vsub_left _ _ q hl, dot_vscale_left, dot_vscale_left]
  change normSq q * dot r q - dot r q * normSq q = 0
  rw [Int.mul_comm (dot r q) (normSq q), Int.sub_self]

/-- Exact cleared-denominator 1-step CGLS energy identity (arbitrary dimension `n`):
    `||D*r - c*q||^2 = D * (||r||^2 * D - c^2)` where `D = ||q||^2`, `c = <r, q>`. -/
theorem cgls_cleared_energy_identity (r q : List Int) (hlen : r.length = q.length) :
    normSq (cglsStepResidual r q) =
      normSq q * (normSq r * normSq q - dot r q * dot r q) := by
  dsimp only [cglsStepResidual]
  have hl : (vscale (normSq q) r).length = (vscale (dot r q) q).length := by
    rw [vscale_length, vscale_length, hlen]
  rw [normSq_vsub _ _ hl, normSq_vscale, normSq_vscale]
  rw [dot_vscale_left, dot_vscale_right]
  have h1 : normSq q * normSq q * normSq r = normSq q * (normSq r * normSq q) := by ac_rfl
  have h2 : dot r q * dot r q * normSq q = normSq q * (dot r q * dot r q) := by ac_rfl
  rw [h1, h2, int_two_mul, Int.mul_sub]
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.neg_add]
  calc normSq q * (normSq r * normSq q) + (-(normSq q * (dot r q * dot r q)) + -(normSq q * (dot r q * dot r q))) + normSq q * (dot r q * dot r q)
      = normSq q * (normSq r * normSq q) + -(normSq q * (dot r q * dot r q)) + (-(normSq q * (dot r q * dot r q)) + normSq q * (dot r q * dot r q)) := by ac_rfl
    _ = normSq q * (normSq r * normSq q) + -(normSq q * (dot r q * dot r q)) := by
          rw [Int.add_left_neg, Int.add_zero]

/-- General arbitrary-dimension Cauchy-Schwarz inequality over `List Int`. -/
theorem cgls_cauchy_schwarz_general (r q : List Int) (hlen : r.length = q.length) :
    dot r q * dot r q ≤ normSq r * normSq q := by
  have hD0 : 0 ≤ normSq q := normSq_nonneg q
  cases Int.decEq (normSq q) 0 with
  | isTrue hzero =>
    have hdot0 : dot r q = 0 := dot_zero_of_normSq_zero q r hlen hzero
    rw [hdot0, hzero, Int.mul_zero, Int.mul_zero]
    exact Int.le_refl 0
  | isFalse hne =>
    have hDpos : 0 < normSq q := by
      cases Int.decLt 0 (normSq q) with
      | isTrue hlt => exact hlt
      | isFalse hge =>
        exact False.elim (hne (Int.le_antisymm (Int.le_of_not_gt hge) hD0))
    have hnn : 0 ≤ normSq (cglsStepResidual r q) := normSq_nonneg _
    rw [cgls_cleared_energy_identity r q hlen] at hnn
    have hdiff : 0 ≤ normSq r * normSq q - dot r q * dot r q := by
      cases Int.decLe 0 (normSq r * normSq q - dot r q * dot r q) with
      | isTrue hok => exact hok
      | isFalse hbad =>
        have hlt : normSq r * normSq q - dot r q * dot r q < 0 := Int.lt_of_not_ge hbad
        have hneg : 0 < -(normSq r * normSq q - dot r q * dot r q) := Int.neg_pos_of_neg hlt
        have hprod : 0 < normSq q * (-(normSq r * normSq q - dot r q * dot r q)) :=
          Int.mul_pos hDpos hneg
        rw [Int.mul_neg] at hprod
        have hlt0 : normSq q * (normSq r * normSq q - dot r q * dot r q) < 0 :=
          Int.neg_pos.mp hprod
        exact False.elim (Int.not_le_of_gt hlt0 hnn)
    exact Int.le_of_sub_nonneg hdiff

/-- Cleared-denominator 1-step CGLS energy monotonicity:
    `||D*r - c*q||^2 <= D^2 * ||r||^2` (i.e., `||r - alpha*q||^2 <= ||r||^2`). -/
theorem cgls_energy_monotone (r q : List Int) (hlen : r.length = q.length) :
    normSq (cglsStepResidual r q) ≤ normSq q * normSq q * normSq r := by
  rw [cgls_cleared_energy_identity r q hlen]
  have hD : 0 ≤ normSq q := normSq_nonneg q
  have hc2 : 0 ≤ dot r q * dot r q := int_sq_nonneg (dot r q)
  have hstep : normSq r * normSq q - dot r q * dot r q ≤ normSq r * normSq q := by
    have h1 : normSq r * normSq q + -(dot r q * dot r q) ≤ normSq r * normSq q + 0 :=
      Int.add_le_add_left (Int.neg_nonpos_of_nonneg hc2) _
    rw [Int.add_zero, ← Int.sub_eq_add_neg] at h1
    exact h1
  have hmul := Int.mul_le_mul_of_nonneg_left hstep hD
  have hrearr : normSq q * (normSq r * normSq q) = normSq q * normSq q * normSq r := by ac_rfl
  rw [hrearr] at hmul
  exact hmul

/-- Strict decrease iff `<r, q> != 0` when `||q||^2 > 0`. -/
theorem cgls_energy_strict_decrease_iff (r q : List Int)
    (hlen : r.length = q.length) (hDpos : 0 < normSq q) :
    normSq (cglsStepResidual r q) < normSq q * normSq q * normSq r ↔ dot r q ≠ 0 := by
  rw [cgls_cleared_energy_identity r q hlen]
  have hrearr : normSq q * normSq q * normSq r = normSq q * (normSq r * normSq q) := by ac_rfl
  rw [hrearr]
  constructor
  · intro hlt hzero
    rw [hzero, Int.mul_zero, Int.sub_zero] at hlt
    exact Int.lt_irrefl _ hlt
  · intro hne
    have hc2pos : 0 < dot r q * dot r q := int_sq_pos_of_ne_zero hne
    have hsub : normSq r * normSq q - dot r q * dot r q < normSq r * normSq q := by
      have h1 := Int.add_lt_add_left hc2pos (normSq r * normSq q - dot r q * dot r q)
      rw [Int.add_zero, Int.sub_add_cancel] at h1
      exact h1
    exact Int.mul_lt_mul_of_pos_left hsub hDpos

/-- Exact quadratic excess identity for ANY rational step `t = tNum / tDen`:
    `D * ||tDen*r - tNum*q||^2 = tDen^2 * (D*||r||^2 - c^2) + (tNum*D - tDen*c)^2`. -/
theorem cgls_step_excess_identity (r q : List Int) (hlen : r.length = q.length)
    (tNum tDen : Int) :
    normSq q * normSq (vsub (vscale tDen r) (vscale tNum q)) =
      tDen * tDen * (normSq q * normSq r - dot r q * dot r q) +
      (tNum * normSq q - tDen * dot r q) * (tNum * normSq q - tDen * dot r q) := by
  have hl : (vscale tDen r).length = (vscale tNum q).length := by
    rw [vscale_length, vscale_length, hlen]
  rw [normSq_vsub _ _ hl, normSq_vscale, normSq_vscale, dot_vscale_left, dot_vscale_right]
  rw [int_sq_sub (tNum * normSq q) (tDen * dot r q)]
  rw [Int.mul_add, Int.mul_sub, Int.mul_sub]
  have hL1 : normSq q * (tDen * tDen * normSq r) = tDen * tDen * (normSq q * normSq r) := by ac_rfl
  have hL2 : normSq q * (2 * (tDen * (tNum * dot r q))) = 2 * (tNum * normSq q * (tDen * dot r q)) := by ac_rfl
  have hL3 : normSq q * (tNum * tNum * normSq q) = tNum * normSq q * (tNum * normSq q) := by ac_rfl
  have hR2 : tDen * tDen * (dot r q * dot r q) = tDen * dot r q * (tDen * dot r q) := by ac_rfl
  rw [hL1, hL2, hL3, hR2]
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg]
  have hcancel : -(tDen * dot r q * (tDen * dot r q)) + tDen * dot r q * (tDen * dot r q) = 0 :=
    Int.add_left_neg _
  calc tDen * tDen * (normSq q * normSq r) + -(2 * (tNum * normSq q * (tDen * dot r q))) + tNum * normSq q * (tNum * normSq q)
      = tDen * tDen * (normSq q * normSq r) + -(2 * (tNum * normSq q * (tDen * dot r q))) + tNum * normSq q * (tNum * normSq q) + 0 := (Int.add_zero _).symm
    _ = tDen * tDen * (normSq q * normSq r) + -(2 * (tNum * normSq q * (tDen * dot r q))) + tNum * normSq q * (tNum * normSq q) + (-(tDen * dot r q * (tDen * dot r q)) + tDen * dot r q * (tDen * dot r q)) := by
          rw [hcancel]
    _ = tDen * tDen * (normSq q * normSq r) + -(tDen * dot r q * (tDen * dot r q)) + (tNum * normSq q * (tNum * normSq q) + -(2 * (tNum * normSq q * (tDen * dot r q))) + tDen * dot r q * (tDen * dot r q)) := by ac_rfl

/-- Exact global optimality of `alpha = <r, q> / ||q||^2` over ALL rational steps `t = tNum / tDen`. -/
theorem cgls_optimal_step_global_min (r q : List Int) (hlen : r.length = q.length)
    (tNum tDen : Int) :
    tDen * tDen * (normSq q * normSq r - dot r q * dot r q) ≤
      normSq q * normSq (vsub (vscale tDen r) (vscale tNum q)) := by
  rw [cgls_step_excess_identity r q hlen tNum tDen]
  have hsq : 0 ≤ (tNum * normSq q - tDen * dot r q) * (tNum * normSq q - tDen * dot r q) :=
    int_sq_nonneg _
  have h1 := Int.add_le_add_left hsq (tDen * tDen * (normSq q * normSq r - dot r q * dot r q))
  rw [Int.add_zero] at h1
  exact h1

/-- Uniqueness of the exact rational minimizer: equality holds iff `tNum * ||q||^2 = tDen * <r, q>`. -/
theorem cgls_optimal_step_unique_min (r q : List Int) (hlen : r.length = q.length)
    (tNum tDen : Int) :
    normSq q * normSq (vsub (vscale tDen r) (vscale tNum q)) =
      tDen * tDen * (normSq q * normSq r - dot r q * dot r q) ↔
    tNum * normSq q = tDen * dot r q := by
  rw [cgls_step_excess_identity r q hlen tNum tDen]
  constructor
  · intro heq
    have h0 : (tNum * normSq q - tDen * dot r q) * (tNum * normSq q - tDen * dot r q) = 0 := by
      have h1 : tDen * tDen * (normSq q * normSq r - dot r q * dot r q) +
          (tNum * normSq q - tDen * dot r q) * (tNum * normSq q - tDen * dot r q) =
          tDen * tDen * (normSq q * normSq r - dot r q * dot r q) + 0 := by
        rw [Int.add_zero]; exact heq
      exact Int.add_left_cancel h1
    have hd0 : tNum * normSq q - tDen * dot r q = 0 := (int_sq_eq_zero_iff _).mp h0
    exact Int.eq_of_sub_eq_zero hd0
  · intro heq
    have hd0 : tNum * normSq q - tDen * dot r q = 0 := Int.sub_eq_zero_of_eq heq
    rw [hd0, Int.mul_zero, Int.add_zero]

/-- Multi-step CGLS energy state `(r_scaled, scale_sq)` representing exact energy `normSq r / scale`. -/
def cglsMultiStep (r : List Int) (scale : Int) : List (List Int) → List Int × Int
  | [] => (r, scale)
  | q :: qs => cglsMultiStep (cglsStepResidual r q) (scale * (normSq q * normSq q)) qs

theorem cglsStepResidual_length (r q : List Int) (hlen : r.length = q.length) :
    (cglsStepResidual r q).length = r.length := by
  dsimp only [cglsStepResidual]
  have hl : (vscale (normSq q) r).length = (vscale (dot r q) q).length := by
    rw [vscale_length, vscale_length, hlen]
  rw [vsub_length _ _ hl, vscale_length]

theorem cglsMultiStep_scale_pos : ∀ (ls : List (List Int)) (r0 : List Int) (sc : Int),
    0 < sc → (∀ x ∈ ls, 0 < normSq x) → 0 < (cglsMultiStep r0 sc ls).2
  | [], _, sc, hsc, _ => hsc
  | x :: xs, r0, sc, hsc, hx => by
    dsimp only [cglsMultiStep]
    have hx0 := hx x (List.Mem.head xs)
    exact cglsMultiStep_scale_pos xs (cglsStepResidual r0 x) (sc * (normSq x * normSq x))
      (Int.mul_pos hsc (Int.mul_pos hx0 hx0))
      (fun y hy => hx y (List.Mem.tail x hy))

/-- Exact k-step CGLS monotonicity across ANY finite sequence of nonzero search images `qs`. -/
theorem cgls_kstep_monotone : ∀ (qs : List (List Int)) (r : List Int) (scale : Int),
    0 < scale →
    (∀ q ∈ qs, q.length = r.length ∧ 0 < normSq q) →
    normSq (cglsMultiStep r scale qs).1 * scale ≤
      normSq r * (cglsMultiStep r scale qs).2
  | [], r, scale, _, _ => Int.le_refl _
  | q :: qs, r, scale, hscale, hall => by
    dsimp only [cglsMultiStep]
    have hq := hall q (List.Mem.head qs)
    have hlen : r.length = q.length := hq.1.symm
    have hDpos : 0 < normSq q := hq.2
    have hD2pos : 0 < normSq q * normSq q := Int.mul_pos hDpos hDpos
    have hscale' : 0 < scale * (normSq q * normSq q) := Int.mul_pos hscale hD2pos
    have hlen_step : (cglsStepResidual r q).length = r.length := cglsStepResidual_length r q hlen
    have hall' : ∀ q' ∈ qs, q'.length = (cglsStepResidual r q).length ∧ 0 < normSq q' := by
      intro q' hmem
      have h' := hall q' (List.Mem.tail q hmem)
      exact ⟨Eq.trans h'.1 hlen_step.symm, h'.2⟩
    have ih := cgls_kstep_monotone qs (cglsStepResidual r q) (scale * (normSq q * normSq q)) hscale' hall'
    have h1step : normSq (cglsStepResidual r q) ≤ normSq q * normSq q * normSq r :=
      cgls_energy_monotone r q hlen
    have hres2_pos : 0 < (cglsMultiStep (cglsStepResidual r q) (scale * (normSq q * normSq q)) qs).2 :=
      cglsMultiStep_scale_pos qs (cglsStepResidual r q) (scale * (normSq q * normSq q)) hscale'
        (fun x hx => (hall' x hx).2)
    have hmul : normSq (cglsStepResidual r q) *
        (cglsMultiStep (cglsStepResidual r q) (scale * (normSq q * normSq q)) qs).2 ≤
        (normSq q * normSq q * normSq r) *
        (cglsMultiStep (cglsStepResidual r q) (scale * (normSq q * normSq q)) qs).2 :=
      Int.mul_le_mul_of_nonneg_right h1step (Int.le_of_lt hres2_pos)
    have hchain := Int.le_trans ih hmul
    have hL : normSq (cglsMultiStep (cglsStepResidual r q) (scale * (normSq q * normSq q)) qs).1 *
        (scale * (normSq q * normSq q)) =
        (normSq q * normSq q) *
        (normSq (cglsMultiStep (cglsStepResidual r q) (scale * (normSq q * normSq q)) qs).1 * scale) := by
      ac_rfl
    have hR : (normSq q * normSq q * normSq r) *
        (cglsMultiStep (cglsStepResidual r q) (scale * (normSq q * normSq q)) qs).2 =
        (normSq q * normSq q) *
        (normSq r * (cglsMultiStep (cglsStepResidual r q) (scale * (normSq q * normSq q)) qs).2) := by
      ac_rfl
    rw [hL, hR] at hchain
    cases Int.decLe
        (normSq (cglsMultiStep (cglsStepResidual r q) (scale * (normSq q * normSq q)) qs).1 * scale)
        (normSq r * (cglsMultiStep (cglsStepResidual r q) (scale * (normSq q * normSq q)) qs).2) with
    | isTrue hok => exact hok
    | isFalse hbad =>
      have hgt := Int.lt_of_not_ge hbad
      have hgt_m := Int.mul_lt_mul_of_pos_left hgt hD2pos
      exact False.elim (Int.not_le_of_gt hgt_m hchain)

/-! ### Section 4: Part A — All 30 Preregistered Diagnostic Theorems (Constructive, 0 Classical.choice) -/

-- T1: Nat/Int Linear & Order (8 theorems)

theorem t1_nat_add_comm_assoc : ∀ a b c : Nat, a + b + c = c + a + b := by
  intro a b c
  ac_rfl

theorem t1_nat_linear_ineq : ∀ a b : Nat, a ≤ b → 2 * a + 3 ≤ 2 * b + 5 := by
  intro a b h
  have h1 : 2 * a ≤ 2 * b := Nat.mul_le_mul_left 2 h
  have h2 : 2 * a + 3 ≤ 2 * b + 3 := Nat.add_le_add_right h1 3
  exact Nat.le_trans h2 (Nat.add_le_add_left (by decide : 3 ≤ 5) (2 * b))

theorem t1_int_linear_cancel : ∀ x y z : Int, x + y = z → z - y = x := by
  intro x y z h
  rw [← h, Int.add_sub_cancel]

theorem t1_int_trichotomy_bound : ∀ x : Int, 0 ≤ x ∨ x < 0 := by
  intro x
  cases Int.decLe 0 x with
  | isTrue h => exact Or.inl h
  | isFalse h => exact Or.inr (Int.lt_of_not_ge h)

theorem t1_int_abs_nonneg : ∀ x : Int, 0 ≤ (if x ≥ 0 then x else -x) := by
  intro x
  split
  · rename_i hge
    exact hge
  · rename_i hnot
    exact Int.neg_nonneg_of_nonpos (Int.le_of_lt (Int.lt_of_not_ge hnot))

theorem t1_nat_dec_concrete : 17 * 23 + 11 = 402 ∧ 100 ≤ 402 := by
  decide

theorem t1_int_dec_concrete : (-13 : Int) * 7 + 100 = 9 ∧ (0 : Int) < 9 := by
  decide

theorem t1_int_linear_system : ∀ x y : Int, x + y = 10 → x - y = 4 → x = 7 ∧ y = 3 := by
  intro x y h1 h2
  have h2x : x + x = 14 := by
    calc x + x
        = x + x + (y + -y) := by rw [Int.add_right_neg, Int.add_zero]
      _ = (x + y) + (x + -y) := by ac_rfl
      _ = (x + y) + (x - y) := by rw [← Int.sub_eq_add_neg]
      _ = 10 + 4 := by rw [h1, h2]
      _ = 14 := rfl
  have hx : x = 7 := by
    have htwo : 2 * x = 2 * 7 := by
      rw [int_two_mul]
      exact h2x
    exact Int.eq_of_mul_eq_mul_left (by decide : (2 : Int) ≠ 0) htwo
  have hy : y = 3 := by
    rw [hx] at h1
    exact Int.add_left_cancel h1
  exact ⟨hx, hy⟩

-- T2: QRat Field/Order, Quadratics, Div/Mod, Induction, Finite Sums (10 theorems)

theorem t2_int_sq_nonneg : ∀ x : Int, 0 ≤ x * x :=
  int_sq_nonneg

theorem t2_int_am_gm_2 : ∀ x y : Int, 2 * x * y ≤ x * x + y * y := by
  intro x y
  have hsq : 0 ≤ (x - y) * (x - y) := int_sq_nonneg (x - y)
  rw [int_sq_sub x y] at hsq
  have hre : x * x - 2 * (x * y) + y * y = (x * x + y * y) - 2 * x * y := by
    rw [Int.mul_assoc 2 x y, Int.sub_eq_add_neg, Int.sub_eq_add_neg]
    ac_rfl
  rw [hre] at hsq
  exact Int.le_of_sub_nonneg hsq

theorem t2_int_cauchy_2d :
    ∀ a b c d : Int, (a * c + b * d) * (a * c + b * d) ≤ (a * a + b * b) * (c * c + d * d) := by
  intro a b c d
  have h := cgls_cauchy_schwarz_general [a, b] [c, d] rfl
  dsimp only [normSq, dot] at h
  rw [Int.add_zero, Int.add_zero, Int.add_zero] at h
  exact h

theorem t2_int_schur_2x2 :
    ∀ a b c x y : Int, 0 < a → 0 ≤ a * c - b * b →
      0 ≤ a * (a * x * x + 2 * b * x * y + c * y * y) := by
  intro a b c x y _ hdet
  have hid : a * (a * x * x + 2 * b * x * y + c * y * y) =
      (a * x + b * y) * (a * x + b * y) + (a * c - b * b) * (y * y) := by
    rw [int_sq_add (a * x) (b * y), Int.sub_mul, Int.mul_add, Int.mul_add]
    have h1 : a * (a * x * x) = a * x * (a * x) := by ac_rfl
    have h2 : a * (2 * b * x * y) = 2 * (a * x * (b * y)) := by ac_rfl
    have h3 : a * (c * y * y) = a * c * (y * y) := by ac_rfl
    have h4 : b * y * (b * y) = b * b * (y * y) := by ac_rfl
    rw [h1, h2, h3, h4, Int.sub_eq_add_neg]
    calc a * x * (a * x) + 2 * (a * x * (b * y)) + a * c * (y * y)
        = a * x * (a * x) + 2 * (a * x * (b * y)) + a * c * (y * y) +
            (b * b * (y * y) + -(b * b * (y * y))) := by rw [Int.add_right_neg, Int.add_zero]
      _ = a * x * (a * x) + 2 * (a * x * (b * y)) + b * b * (y * y) +
            (a * c * (y * y) + -(b * b * (y * y))) := by ac_rfl
  rw [hid]
  exact Int.add_nonneg (int_sq_nonneg _) (Int.mul_nonneg hdet (int_sq_nonneg y))

theorem t2_nat_div_mod_id : ∀ n d : Nat, d > 0 → d * (n / d) + n % d = n := by
  intro n d _
  exact Nat.div_add_mod n d

theorem t2_int_emod_nonneg : ∀ a : Int, 0 ≤ a % 4 ∧ a % 4 < 4 := by
  intro a
  exact ⟨Int.emod_nonneg a (by decide : (4 : Int) ≠ 0),
         Int.emod_lt_of_pos a (by decide : (0 : Int) < 4)⟩

theorem t2_qrat_add_comm : ∀ p q : QRat, qratEq (qratAdd p q) (qratAdd q p) := by
  intro p q
  dsimp only [qratEq, qratAdd]
  rw [Int.add_comm (p.num * q.den) (q.num * p.den), Int.mul_comm q.den p.den]

theorem t2_qrat_mul_distrib :
    ∀ p q r : QRat, qratEq (qratMul p (qratAdd q r)) (qratAdd (qratMul p q) (qratMul p r)) := by
  intro p q r
  dsimp only [qratEq, qratAdd, qratMul]
  rw [Int.mul_add, Int.add_mul, Int.add_mul]
  have h1 : p.num * (q.num * r.den) * (p.den * q.den * (p.den * r.den)) =
      p.num * q.num * (p.den * r.den) * (p.den * (q.den * r.den)) := by ac_rfl
  have h2 : p.num * (r.num * q.den) * (p.den * q.den * (p.den * r.den)) =
      p.num * r.num * (p.den * q.den) * (p.den * (q.den * r.den)) := by ac_rfl
  rw [h1, h2]

theorem t2_nat_gauss_sum : ∀ n : Nat, 2 * gaussSum n = n * (n + 1) := by
  intro n
  induction n with
  | zero => rfl
  | succ k ih =>
    dsimp only [gaussSum]
    rw [Nat.mul_add, ih]
    calc k * (k + 1) + 2 * (k + 1)
        = (k + 2) * (k + 1) := (Nat.add_mul k 2 (k + 1)).symm
      _ = (k + 1) * (k + 2) := Nat.mul_comm _ _

theorem t2_nat_fin_sum_shift :
    ∀ n : Nat, finSum (fun k => k + 1) n = finSum (fun k => k) n + n := by
  intro n
  induction n with
  | zero => rfl
  | succ k ih =>
    dsimp only [finSum]
    rw [ih]

-- T3: Algebraic / Orthogonal / CGLS & Drift Identities (7 theorems)

theorem t3_brahmagupta_sq :
    ∀ a b c d : Int,
      (a * a + b * b) * (c * c + d * d) =
      (a * c - b * d) * (a * c - b * d) + (a * d + b * c) * (a * d + b * c) := by
  intro a b c d
  rw [int_sq_sub (a * c) (b * d), int_sq_add (a * d) (b * c)]
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  have h1 : a * c * (a * c) = a * a * (c * c) := by ac_rfl
  have h2 : b * d * (b * d) = b * b * (d * d) := by ac_rfl
  have h3 : a * d * (a * d) = a * a * (d * d) := by ac_rfl
  have h4 : b * c * (b * c) = b * b * (c * c) := by ac_rfl
  have hcross : a * c * (b * d) = a * d * (b * c) := by ac_rfl
  rw [h1, h2, h3, h4, hcross, Int.sub_eq_add_neg]
  calc a * a * (c * c) + a * a * (d * d) + (b * b * (c * c) + b * b * (d * d))
      = a * a * (c * c) + a * a * (d * d) + (b * b * (c * c) + b * b * (d * d)) +
          (-(2 * (a * d * (b * c))) + 2 * (a * d * (b * c))) := by
            rw [Int.add_left_neg, Int.add_zero]
    _ = a * a * (c * c) + -(2 * (a * d * (b * c))) + b * b * (d * d) +
          (a * a * (d * d) + 2 * (a * d * (b * c)) + b * b * (c * c)) := by ac_rfl

theorem t3_rank2_det3_zero :
    ∀ c1 c2 u1 u2 u3 v1 v2 v3 : Int, det3Rank2 c1 c2 u1 u2 u3 v1 v2 v3 = 0 := by
  intro c1 c2 u1 u2 u3 v1 v2 v3
  have hcol : det3Rank2 c1 c2 u1 u2 u3 v1 v2 v3 =
      det3Cols (v3Add (v3Scale (c1 * u1) ⟨u1, u2, u3⟩) (v3Scale (c2 * v1) ⟨v1, v2, v3⟩))
               (v3Add (v3Scale (c1 * u2) ⟨u1, u2, u3⟩) (v3Scale (c2 * v2) ⟨v1, v2, v3⟩))
               (v3Add (v3Scale (c1 * u3) ⟨u1, u2, u3⟩) (v3Scale (c2 * v3) ⟨v1, v2, v3⟩)) := by
    dsimp only [det3Rank2, det3Cols, v3Add, v3Scale]
    have hs : ∀ s a b : Int, s * a * b = s * b * a := fun _ _ _ => by ac_rfl
    rw [hs c1 u2 u1, hs c2 v2 v1, hs c1 u3 u1, hs c2 v3 v1, hs c1 u3 u2, hs c2 v3 v2]
  rw [hcol]
  exact det3Cols_span2_zero ⟨u1, u2, u3⟩ ⟨v1, v2, v3⟩
    (c1 * u1) (c2 * v1) (c1 * u2) (c2 * v2) (c1 * u3) (c2 * v3)

theorem t3_orthog_pythagoras :
    ∀ x1 x2 y1 y2 : Int, x1 * y1 + x2 * y2 = 0 →
      (x1 + y1) * (x1 + y1) + (x2 + y2) * (x2 + y2) =
      (x1 * x1 + x2 * x2) + (y1 * y1 + y2 * y2) := by
  intro x1 x2 y1 y2 horth
  rw [int_sq_add x1 y1, int_sq_add x2 y2]
  have h2z : 2 * (x1 * y1) + 2 * (x2 * y2) = 0 := by
    rw [← Int.mul_add, horth, Int.mul_zero]
  calc x1 * x1 + 2 * (x1 * y1) + y1 * y1 + (x2 * x2 + 2 * (x2 * y2) + y2 * y2)
      = (x1 * x1 + x2 * x2) + (y1 * y1 + y2 * y2) + (2 * (x1 * y1) + 2 * (x2 * y2)) := by ac_rfl
    _ = (x1 * x1 + x2 * x2) + (y1 * y1 + y2 * y2) := by rw [h2z, Int.add_zero]

theorem t3_cgls_1step_energy_2d :
    ∀ r1 r2 q1 q2 : Int,
      (q1 * q1 + q2 * q2) * ((r1 * r1 + r2 * r2) * (q1 * q1 + q2 * q2) - (r1 * q1 + r2 * q2) * (r1 * q1 + r2 * q2)) =
      ((q1 * q1 + q2 * q2) * r1 - (r1 * q1 + r2 * q2) * q1) * ((q1 * q1 + q2 * q2) * r1 - (r1 * q1 + r2 * q2) * q1) +
      ((q1 * q1 + q2 * q2) * r2 - (r1 * q1 + r2 * q2) * q2) * ((q1 * q1 + q2 * q2) * r2 - (r1 * q1 + r2 * q2) * q2) := by
  intro r1 r2 q1 q2
  have h := (cgls_cleared_energy_identity [r1, r2] [q1, q2] rfl).symm
  dsimp only [cglsStepResidual, vsub, vscale, normSq, dot] at h
  rw [Int.add_zero, Int.add_zero, Int.add_zero, Int.add_zero] at h
  exact h

theorem t3_cgls_residual_orthog :
    ∀ r1 r2 q1 q2 : Int,
      ((q1 * q1 + q2 * q2) * r1 - (r1 * q1 + r2 * q2) * q1) * q1 +
      ((q1 * q1 + q2 * q2) * r2 - (r1 * q1 + r2 * q2) * q2) * q2 = 0 := by
  intro r1 r2 q1 q2
  have h := cgls_cleared_residual_orthog [r1, r2] [q1, q2] rfl
  dsimp only [cglsStepResidual, vsub, vscale, normSq, dot] at h
  rw [Int.add_zero, Int.add_zero, Int.add_zero] at h
  exact h

theorem t3_mult_thermal_cancel :
    ∀ s tA tB : Int, 0 < s → (s * tA) * tB = (s * tB) * tA := by
  intro s tA tB _
  ac_rfl

theorem t3_abba_linear_drift_cancel :
    ∀ tA tB d0 m : Int,
      ((tA + d0) - (tB + (d0 + m))) + ((tA + (d0 + 3 * m)) - (tB + (d0 + 2 * m))) =
      2 * (tA - tB) := by
  intro tA tB d0 m
  have h3m : 3 * m = 2 * m + m := by
    rw [show (3 : Int) = 2 + 1 from rfl, Int.add_mul, Int.one_mul]
  have htwo : 2 * (tA - tB) = (tA - tB) + (tA - tB) := int_two_mul (tA - tB)
  rw [h3m, htwo]
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg,
      Int.neg_add, Int.neg_add, Int.neg_add, Int.neg_add]
  calc tA + d0 + (-tB + (-d0 + -m)) + (tA + (d0 + (2 * m + m)) + (-tB + (-d0 + -(2 * m))))
      = (tA + -tB) + (tA + -tB) + ((d0 + -d0) + (d0 + -d0) + (2 * m + -(2 * m)) + (-m + m)) := by ac_rfl
    _ = (tA + -tB) + (tA + -tB) := by
          rw [Int.add_right_neg, Int.add_right_neg, Int.add_left_neg,
              Int.add_zero, Int.add_zero, Int.add_zero, Int.add_zero]

-- T4: Structures, Propositions, Int.decLe Branching & List Induction (5 theorems)

theorem t4_struct_ext_pair : ∀ p q : IntPair, p.fst = q.fst → p.snd = q.snd → p = q := by
  intro p q h1 h2
  cases p with
  | mk pf ps =>
    cases q with
    | mk qf qs =>
      dsimp only at h1 h2
      rw [h1, h2]

theorem t4_prop_contrapositive_dec :
    ∀ a b : Int, (a ≤ b → a ≤ b + 1) ∧ (¬ (a ≤ b) → b < a) := by
  intro a b
  constructor
  · intro h
    exact Int.le_trans h (Int.le_add_of_nonneg_right (by decide : (0 : Int) ≤ 1))
  · intro h
    exact Int.lt_of_not_ge h

theorem t4_int_decle_clamp_bounds :
    ∀ x lo hi : Int, lo ≤ hi → lo ≤ clampDec x lo hi ∧ clampDec x lo hi ≤ hi := by
  intro x lo hi h
  dsimp only [clampDec]
  cases Int.decLe x lo with
  | isTrue h1 => exact ⟨Int.le_refl lo, h⟩
  | isFalse h1 =>
    cases Int.decLe hi x with
    | isTrue h2 => exact ⟨h, Int.le_refl hi⟩
    | isFalse h2 =>
      exact ⟨Int.le_of_lt (Int.lt_of_not_ge h1), Int.le_of_lt (Int.lt_of_not_ge h2)⟩

theorem t4_prop_and_or_distrib :
    ∀ P Q R : Prop, P ∧ (Q ∨ R) ↔ (P ∧ Q) ∨ (P ∧ R) := by
  intro P Q R
  constructor
  · intro h
    cases h.2 with
    | inl hq => exact Or.inl ⟨h.1, hq⟩
    | inr hr => exact Or.inr ⟨h.1, hr⟩
  · intro h
    cases h with
    | inl hpq => exact ⟨hpq.1, Or.inl hpq.2⟩
    | inr hpr => exact ⟨hpr.1, Or.inr hpr.2⟩

theorem t4_list_length_append :
    ∀ xs ys : List Int, (xs ++ ys).length = xs.length + ys.length := by
  intro xs ys
  exact List.length_append

/-! ### Section 5: Part B.2 — Co-Timed Multiplicative, ABBA Linear, & Thue-Morse Quadratic Cancellation -/

/-- Exact multiplicative invariance of a single co-timed paired ratio under positive scaling `s > 0`. -/
theorem cotimed_mult_ratio_exact (s tA tB : Int) (hs : 0 < s) (htB : 0 < tB) :
    qratEq ⟨s * tA, s * tB, Int.mul_pos hs htB⟩ ⟨tA, tB, htB⟩ := by
  dsimp only [qratEq]
  ac_rfl

def cotimedRatioProd (tA tB : Int) (htB : 0 < tB) :
    (ss : List Int) → (∀ s ∈ ss, 0 < s) → QRat
  | [], _ => qratOne
  | s :: ss, hall =>
    qratMul
      ⟨s * tA, s * tB, Int.mul_pos (hall s (List.Mem.head ss)) htB⟩
      (cotimedRatioProd tA tB htB ss (fun s' h => hall s' (List.Mem.tail s h)))

theorem qratEq_mul_congr {a b c d : QRat} (h1 : qratEq a b) (h2 : qratEq c d) :
    qratEq (qratMul a c) (qratMul b d) := by
  dsimp only [qratEq, qratMul] at h1 h2 ⊢
  calc a.num * c.num * (b.den * d.den)
      = (a.num * b.den) * (c.num * d.den) := by ac_rfl
    _ = (b.num * a.den) * (d.num * c.den) := by rw [h1, h2]
    _ = b.num * d.num * (a.den * c.den) := by ac_rfl

/-- Across ANY finite sequence of distinct positive thermal factors `s_0, ..., s_{k-1} > 0`
    (e.g., 1.6x GPU thermal ramp), the product of co-timed paired ratios equals `(T_A / T_B)^k`
    with ZERO drift. -/
theorem cotimed_mult_trial_prod_exact (tA tB : Int) (htB : 0 < tB) :
    ∀ (ss : List Int) (hall : ∀ s ∈ ss, 0 < s),
      qratEq (cotimedRatioProd tA tB htB ss hall) (qratPow ⟨tA, tB, htB⟩ ss.length)
  | [], _ => rfl
  | s :: ss, hall => by
    dsimp only [cotimedRatioProd, List.length, qratPow]
    have hs : 0 < s := hall s (List.Mem.head ss)
    exact qratEq_mul_congr
      (cotimed_mult_ratio_exact s tA tB hs htB)
      (cotimed_mult_trial_prod_exact tA tB htB ss (fun s' h => hall s' (List.Mem.tail s h)))

/-- Contrast: sequential (unpaired) measurement under distinct thermal states `sA != sB`
    strictly distorts the ratio whenever `tA > 0, tB > 0`. -/
theorem unpaired_sequential_mult_bias (sA sB tA tB : Int)
    (htA : 0 < tA) (htB : 0 < tB) (hne : sA ≠ sB) :
    (sA * tA) * tB ≠ (sB * tB) * tA := by
  intro heq
  have h1 : sA * (tA * tB) = sB * (tA * tB) := by
    calc sA * (tA * tB)
        = (sA * tA) * tB := by ac_rfl
      _ = (sB * tB) * tA := heq
      _ = sB * (tA * tB) := by ac_rfl
  have hpos : 0 < tA * tB := Int.mul_pos htA htB
  have hnz : tA * tB ≠ 0 := fun h0 => by
    rw [h0] at hpos; exact Int.lt_irrefl 0 hpos
  exact hne (Int.eq_of_mul_eq_mul_right hnz h1)

def linearDrift (d0 m k : Int) : Int := d0 + m * k

def quadDrift (d0 m c k : Int) : Int := d0 + m * k + c * (k * k)

/-- Interleaved 4-slot `ABAB` starting at arbitrary slot `k0`:
    cancels constant offset `d0`, but LEAKS linear slope `-2 * m`. -/
def ababBlockDiff (tA tB : Int) (drift : Int → Int) (k0 : Int) : Int :=
  ((tA + drift k0) - (tB + drift (k0 + 1))) +
  ((tA + drift (k0 + 2)) - (tB + drift (k0 + 3)))

/-- Palindromic 4-slot `ABBA` starting at arbitrary slot `k0`. -/
def abbaBlockDiff (tA tB : Int) (drift : Int → Int) (k0 : Int) : Int :=
  ((tA + drift k0) - (tB + drift (k0 + 1))) +
  ((tA + drift (k0 + 3)) - (tB + drift (k0 + 2)))

/-- Sum of `N` consecutive 4-slot `ABBA` blocks starting at slot `k0`. -/
def abbaNBlocksDiff (tA tB : Int) (drift : Int → Int) (k0 : Int) : Nat → Int
  | 0 => 0
  | n + 1 => abbaNBlocksDiff tA tB drift k0 n + abbaBlockDiff tA tB drift (k0 + 4 * (n : Int))

/-- 8-slot Thue-Morse `ABBABAAB` starting at arbitrary slot `k0`
    (A at offsets 0, 3, 5, 6; B at offsets 1, 2, 4, 7). -/
def thueMorse8Diff (tA tB : Int) (drift : Int → Int) (k0 : Int) : Int :=
  ((tA + drift k0) - (tB + drift (k0 + 1))) +
  ((tA + drift (k0 + 3)) - (tB + drift (k0 + 2))) +
  (((tA + drift (k0 + 5)) - (tB + drift (k0 + 4))) +
   ((tA + drift (k0 + 6)) - (tB + drift (k0 + 7))))

theorem pair_diff_split (tA tB d1 d2 : Int) :
    (tA + d1) - (tB + d2) = (tA - tB) + (d1 - d2) :=
  int_sub_add_pair tA d1 tB d2

theorem pair_diff_combine (x e1 e2 : Int) :
    (x + e1) + (x + e2) = 2 * x + (e1 + e2) := by
  rw [int_two_mul]
  ac_rfl

theorem linearDrift_diff (d0 m a b : Int) :
    linearDrift d0 m a - linearDrift d0 m b = m * (a - b) := by
  dsimp only [linearDrift]
  rw [Int.mul_sub, Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.neg_add]
  calc d0 + m * a + (-d0 + -(m * b))
      = (d0 + -d0) + (m * a + -(m * b)) := by ac_rfl
    _ = m * a + -(m * b) := by rw [Int.add_right_neg, Int.zero_add]

theorem abab_block_linear_residual (tA tB d0 m k0 : Int) :
    ababBlockDiff tA tB (linearDrift d0 m) k0 = 2 * (tA - tB) - 2 * m := by
  dsimp only [ababBlockDiff]
  rw [pair_diff_split, pair_diff_split, pair_diff_combine, linearDrift_diff, linearDrift_diff]
  have h1 : k0 - (k0 + 1) = -1 := by
    rw [Int.sub_eq_add_neg, Int.neg_add, ← Int.add_assoc, Int.add_right_neg, Int.zero_add]
  have h2 : (k0 + 2) - (k0 + 3) = -1 := by
    rw [show (3 : Int) = 2 + 1 from rfl, ← Int.add_assoc k0 2 1,
        Int.sub_eq_add_neg, Int.neg_add, ← Int.add_assoc, Int.add_right_neg, Int.zero_add]
  have htwo : 2 * m = m + m := int_two_mul m
  have hneg : -m + -m = -(m + m) := (@Int.neg_add m m).symm
  rw [h1, h2, Int.mul_neg, Int.mul_one, htwo, hneg, ← Int.sub_eq_add_neg]

/-- Palindromic 4-slot `ABBA` annihilates BOTH constant offset `d0` AND linear slope `m`
    identically (`= 0`) starting at ANY slot `k0`. -/
theorem abba_block_linear_exact_cancel (tA tB d0 m k0 : Int) :
    abbaBlockDiff tA tB (linearDrift d0 m) k0 = 2 * (tA - tB) := by
  dsimp only [abbaBlockDiff]
  rw [pair_diff_split, pair_diff_split, pair_diff_combine, linearDrift_diff, linearDrift_diff]
  have h1 : k0 - (k0 + 1) = -1 := by
    rw [Int.sub_eq_add_neg, Int.neg_add, ← Int.add_assoc, Int.add_right_neg, Int.zero_add]
  have h2 : (k0 + 3) - (k0 + 2) = 1 := by
    rw [show (3 : Int) = 2 + 1 from rfl, ← Int.add_assoc k0 2 1,
        Int.add_comm (k0 + 2) 1, Int.add_sub_cancel]
  rw [h1, h2, Int.mul_neg, Int.mul_one, Int.add_left_neg, Int.add_zero]

/-- Generalized `N`-block palindromic `ABBA` exact linear drift cancellation. -/
theorem abba_nblocks_linear_exact_cancel (tA tB d0 m k0 : Int) :
    ∀ n : Nat, abbaNBlocksDiff tA tB (linearDrift d0 m) k0 n = 2 * (n : Int) * (tA - tB)
  | 0 => by
    dsimp only [abbaNBlocksDiff]
    change (0 : Int) = 2 * 0 * (tA - tB)
    rw [Int.mul_zero, Int.zero_mul]
  | n + 1 => by
    dsimp only [abbaNBlocksDiff]
    rw [abba_nblocks_linear_exact_cancel tA tB d0 m k0 n, abba_block_linear_exact_cancel]
    have hcast : ((n + 1 : Nat) : Int) = (n : Int) + 1 := Int.natCast_succ n
    rw [hcast, Int.mul_add, Int.mul_one, Int.add_mul]

theorem quadDrift_diff (d0 m c a b : Int) :
    quadDrift d0 m c a - quadDrift d0 m c b = m * (a - b) + c * (a * a - b * b) := by
  dsimp only [quadDrift]
  have hlin := linearDrift_diff d0 m a b
  dsimp only [linearDrift] at hlin
  rw [int_sub_add_pair, hlin, ← Int.mul_sub c (a * a) (b * b)]

theorem int_sq_shift_diff (k a b : Int) :
    (k + a) * (k + a) - (k + b) * (k + b) = 2 * (a - b) * k + (a * a - b * b) := by
  rw [int_sq_add k a, int_sq_add k b]
  have h1 : 2 * (k * a) - 2 * (k * b) = 2 * (a - b) * k := by
    rw [← Int.mul_sub, ← Int.mul_sub]
    ac_rfl
  rw [← h1]
  rw [Int.sub_eq_add_neg, Int.sub_eq_add_neg, Int.sub_eq_add_neg,
      Int.neg_add, Int.neg_add]
  calc k * k + 2 * (k * a) + a * a + (-(k * k) + -(2 * (k * b)) + -(b * b))
      = (k * k + -(k * k)) + (2 * (k * a) + -(2 * (k * b)) + (a * a + -(b * b))) := by ac_rfl
    _ = 2 * (k * a) + -(2 * (k * b)) + (a * a + -(b * b)) := by rw [Int.add_right_neg, Int.zero_add]

/-- Honest Law-4 scope boundary: under quadratic drift `d(k) = d0 + m*k + c*k^2`,
    4-slot `ABBA` cancels `d0`, `m`, AND `k0`, leaving exact curvature residual `+4 * c`. -/
theorem abba_block_quad_residual (tA tB d0 m c k0 : Int) :
    abbaBlockDiff tA tB (quadDrift d0 m c) k0 = 2 * (tA - tB) + 4 * c := by
  dsimp only [abbaBlockDiff]
  rw [pair_diff_split, pair_diff_split, pair_diff_combine, quadDrift_diff, quadDrift_diff]
  have hlin1 : k0 - (k0 + 1) = -1 := by
    rw [Int.sub_eq_add_neg, Int.neg_add, ← Int.add_assoc, Int.add_right_neg, Int.zero_add]
  have hlin2 : (k0 + 3) - (k0 + 2) = 1 := by
    rw [show (3 : Int) = 2 + 1 from rfl, ← Int.add_assoc k0 2 1,
        Int.add_comm (k0 + 2) 1, Int.add_sub_cancel]
  have hq1 : k0 * k0 - (k0 + 1) * (k0 + 1) = -(2 * k0) + (-1) := by
    have h := int_sq_shift_diff k0 0 1
    rw [Int.add_zero] at h
    have hm : 2 * (0 - 1 : Int) * k0 = -(2 * k0) := by
      change (-2 : Int) * k0 = -(2 * k0)
      exact Int.neg_mul 2 k0
    rw [hm] at h
    exact h
  have hq2 : (k0 + 3) * (k0 + 3) - (k0 + 2) * (k0 + 2) = 2 * k0 + 5 := by
    have h := int_sq_shift_diff k0 3 2
    exact h
  rw [hlin1, hlin2, hq1, hq2, Int.mul_neg, Int.mul_one]
  have hsum : (-m + c * (-(2 * k0) + -1)) + (m + c * (2 * k0 + 5)) = 4 * c := by
    calc (-m + c * (-(2 * k0) + -1)) + (m + c * (2 * k0 + 5))
        = (-m + m) + (c * (-(2 * k0) + -1) + c * (2 * k0 + 5)) := by ac_rfl
      _ = c * ((-(2 * k0) + -1) + (2 * k0 + 5)) := by
            rw [Int.add_left_neg, Int.zero_add, ← Int.mul_add]
      _ = c * 4 := by
            apply congrArg (c * ·)
            calc (-(2 * k0) + -1) + (2 * k0 + 5)
                = (-(2 * k0) + 2 * k0) + (-1 + 5) := by ac_rfl
              _ = 4 := by rw [Int.add_left_neg, Int.zero_add]; rfl
      _ = 4 * c := Int.mul_comm c 4
  rw [hsum]

/-- 8-slot Thue-Morse `ABBABAAB` annihilates `d0`, `m`, AND quadratic curvature `c`
    identically (`= 0`) starting at ANY slot `k0`. -/
theorem thue_morse_8_quad_exact_cancel (tA tB d0 m c k0 : Int) :
    thueMorse8Diff tA tB (quadDrift d0 m c) k0 = 4 * (tA - tB) := by
  dsimp only [thueMorse8Diff]
  have hfirst : ((tA + quadDrift d0 m c k0) - (tB + quadDrift d0 m c (k0 + 1))) +
      ((tA + quadDrift d0 m c (k0 + 3)) - (tB + quadDrift d0 m c (k0 + 2))) =
      2 * (tA - tB) + 4 * c := abba_block_quad_residual tA tB d0 m c k0
  have hsecond : ((tA + quadDrift d0 m c (k0 + 5)) - (tB + quadDrift d0 m c (k0 + 4))) +
      ((tA + quadDrift d0 m c (k0 + 6)) - (tB + quadDrift d0 m c (k0 + 7))) =
      2 * (tA - tB) - 4 * c := by
    rw [pair_diff_split, pair_diff_split, pair_diff_combine, quadDrift_diff, quadDrift_diff]
    have hlin1 : (k0 + 5) - (k0 + 4) = 1 := by
      rw [show (5 : Int) = 4 + 1 from rfl, ← Int.add_assoc k0 4 1,
          Int.add_comm (k0 + 4) 1, Int.add_sub_cancel]
    have hlin2 : (k0 + 6) - (k0 + 7) = -1 := by
      rw [show (7 : Int) = 6 + 1 from rfl, ← Int.add_assoc k0 6 1,
          Int.sub_eq_add_neg, Int.neg_add, ← Int.add_assoc, Int.add_right_neg, Int.zero_add]
    have hq1 : (k0 + 5) * (k0 + 5) - (k0 + 4) * (k0 + 4) = 2 * k0 + 9 :=
      int_sq_shift_diff k0 5 4
    have hq2 : (k0 + 6) * (k0 + 6) - (k0 + 7) * (k0 + 7) = -(2 * k0) + (-13) := by
      have h := int_sq_shift_diff k0 6 7
      have hm : 2 * (6 - 7 : Int) * k0 = -(2 * k0) := by
        change (-2 : Int) * k0 = -(2 * k0)
        exact Int.neg_mul 2 k0
      rw [hm] at h
      exact h
    rw [hlin1, hlin2, hq1, hq2, Int.mul_neg, Int.mul_one]
    have hsum : (m + c * (2 * k0 + 9)) + (-m + c * (-(2 * k0) + -13)) = -(4 * c) := by
      calc (m + c * (2 * k0 + 9)) + (-m + c * (-(2 * k0) + -13))
          = (m + -m) + (c * (2 * k0 + 9) + c * (-(2 * k0) + -13)) := by ac_rfl
        _ = c * ((2 * k0 + 9) + (-(2 * k0) + -13)) := by
              rw [Int.add_right_neg, Int.zero_add, ← Int.mul_add]
        _ = c * (-4) := by
              apply congrArg (c * ·)
              calc (2 * k0 + 9) + (-(2 * k0) + -13)
                  = (2 * k0 + -(2 * k0)) + (9 + -13) := by ac_rfl
                _ = -4 := by rw [Int.add_right_neg, Int.zero_add]; rfl
        _ = -(4 * c) := by rw [Int.mul_neg, Int.mul_comm c 4]
    rw [hsum, ← Int.sub_eq_add_neg]
  rw [hfirst, hsecond]
  have hfour : 4 * (tA - tB) = 2 * (tA - tB) + 2 * (tA - tB) := by
    rw [show (4 : Int) = 2 + 2 from rfl, Int.add_mul]
  rw [hfour, Int.sub_eq_add_neg]
  calc (2 * (tA - tB) + 4 * c) + (2 * (tA - tB) + -(4 * c))
      = (2 * (tA - tB) + 2 * (tA - tB)) + (4 * c + -(4 * c)) := by ac_rfl
    _ = 2 * (tA - tB) + 2 * (tA - tB) := by rw [Int.add_right_neg, Int.add_zero]

end Spec
