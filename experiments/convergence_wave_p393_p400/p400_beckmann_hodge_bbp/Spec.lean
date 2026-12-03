namespace Spec

/-!
# `EXP-P400-BECKMANN-BBP-EXACT` — Pure-`Init` Lean 4.36.0 Formalization

Clean-room, zero-Mathlib, zero-`Classical.choice`, zero-`sorry` formalization of:

* **Part A — Discrete Beckmann–Kantorovich–Hodge–Farkas Duality:**
  - Finite directed graph incidence operators (`divAt`, `gradAt`, `gradFwdAt`) over arbitrary
    duplicate-free finite vertex lists `V : List Nat` (`Nodup V`) and arbitrary finite edge flows
    `F : List FlowEdge`.
  - Exact discrete integration by parts / adjoint identity (`beckmann_adjoint_eq`,
    `beckmann_adjoint_fwd`).
  - Exact conservation obstruction (`div_sum_zero`, `beckmann_impossibility_of_mass_mismatch`).
  - Exact discrete Hodge orthogonality `grad perp ker(div)` (`hodge_orthogonality_grad_ker_div`),
    cycle feasibility invariance (`beckmann_flow_add_cycle_feasible`), and discrete weighted
    Hodge–Dirichlet Pythagoras (`hodge_dirichlet_pythagoras`, `hodge_dirichlet_min_of_nonneg` —
    discrete counterpart of `P400 v4` App. C `Prop 4` / `Eq. 56`).
  - Exact scaled (`L >= 0`, covering arbitrary rational potentials via cleared denominators) and
    unit (`L = 1`) weak duality (`beckmann_weak_duality_scaled`, `beckmann_weak_duality_unit`),
    exact complementary-slackness equivalence (`beckmann_complementary_slackness_scaled_iff`,
    `beckmann_complementary_slackness_unit_iff`), exact hitting-time saturation `b . grad tau = -1`
    (`beckmann_hitting_time_saturation_iff`), global `L^1` optimality certificate
    (`beckmann_optimal_of_tight_dual`, `beckmann_optimal_on_graph_of_tight_dual`), bounded
    sign-aligned cycle-subtraction cost drop (`intAbs_sub_lt_of_sign_aligned_lt_twice`,
    `intAbs_sub_lt_of_bounded_sign_aligned_ne_zero`, `intAbs_sub_le_of_bounded_sign_aligned`,
    `beckmann_cycle_subtraction_strict_improvement`), and concrete multi-cycle strong-duality
    and curl-suboptimality witnesses (`witness_cycle4_strong_duality`,
    `witness_cycle4_curl_suboptimal`, `witness_bridge_two_cycles_strong_duality`).

* **Part B — Exact-Q BBP Phase-Transition Algebra (`G10_BBP` Foundation):**
  - Exact cleared-denominator integer and arbitrary-rational (`theta = p/q`, `s = a/b`) BBP
    supercritical separation identities (`bbp_supercritical_gap_identity`,
    `bbp_supercritical_gap_pos_iff`, `bbp_rat_supercritical_gap_identity`,
    `bbp_rat_supercritical_gap_pos_iff`).
  - Exact subcritical sticking boundary (`bbp_subcritical_sticking_boundary`), strict
    supercritical monotonicity (`bbp_monotone_supercritical`, `bbp_rat_monotone_supercritical`),
    exact derivative/overlap positivity (`bbp_derivative_num_pos_iff`, `bbp_overlap_pos_iff`,
    `bbp_rat_overlap_pos_iff`), strict `(0, 1)` left/right singular-vector overlap bounds and
    monotonicity (`bbp_left_overlap_bounds`, `bbp_right_overlap_bounds`,
    `bbp_left_overlap_monotone`), exact inverse-BBP quadratic discriminant factorization
    (`bbp_inverse_discriminant_factor`, `bbp_inverse_discriminant_pos_of_supercritical`), and
    exact noise-inflation supercritical outlier decay toward the bulk edge (`bbp_noise_inflation_reabsorption`,
    paired with boundary sticking at `theta = s` in `bbp_subcritical_sticking_boundary`).
-/

/-! ### Section 1: Pure-`Init` Finite Sums, `Nodup`, `Int` Absolute Value & Order Lemmas -/

def sumList {α : Type} (xs : List α) (f : α → Int) : Int :=
  match xs with
  | [] => 0
  | x :: rest => f x + sumList rest f

theorem sumList_nil {α : Type} (f : α → Int) : sumList ([] : List α) f = 0 := rfl

theorem sumList_cons {α : Type} (x : α) (xs : List α) (f : α → Int) :
    sumList (x :: xs) f = f x + sumList xs f := rfl

theorem sumList_append {α : Type} (xs ys : List α) (f : α → Int) :
    sumList (xs ++ ys) f = sumList xs f + sumList ys f := by
  induction xs with
  | nil =>
      change sumList ys f = 0 + sumList ys f
      omega
  | cons x rest ih =>
      change f x + sumList (rest ++ ys) f = (f x + sumList rest f) + sumList ys f
      rw [ih]
      omega

theorem sumList_add {α : Type} (xs : List α) (f g : α → Int) :
    sumList xs (fun x => f x + g x) = sumList xs f + sumList xs g := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
      change (f x + g x) + sumList rest (fun y => f y + g y) =
        (f x + sumList rest f) + (g x + sumList rest g)
      rw [ih]
      omega

theorem sumList_sub {α : Type} (xs : List α) (f g : α → Int) :
    sumList xs (fun x => f x - g x) = sumList xs f - sumList xs g := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
      change (f x - g x) + sumList rest (fun y => f y - g y) =
        (f x + sumList rest f) - (g x + sumList rest g)
      rw [ih]
      omega

theorem sumList_neg {α : Type} (xs : List α) (f : α → Int) :
    sumList xs (fun x => -f x) = -sumList xs f := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
      change -f x + sumList rest (fun y => -f y) = -(f x + sumList rest f)
      rw [ih]
      omega

theorem sumList_mul_left {α : Type} (c : Int) (xs : List α) (f : α → Int) :
    sumList xs (fun x => c * f x) = c * sumList xs f := by
  induction xs with
  | nil =>
      change (0 : Int) = c * 0
      rw [Int.mul_zero]
  | cons x rest ih =>
      change c * f x + sumList rest (fun y => c * f y) = c * (f x + sumList rest f)
      rw [ih, Int.mul_add]

theorem sumList_zero {α : Type} (xs : List α) : sumList xs (fun _ => 0) = 0 := by
  induction xs with
  | nil => rfl
  | cons _ rest ih =>
      change 0 + sumList rest (fun _ => 0) = 0
      rw [ih]
      rfl

theorem sumList_congr {α : Type} (xs : List α) (f g : α → Int)
    (h : ∀ x, x ∈ xs → f x = g x) : sumList xs f = sumList xs g := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
      have hx : f x = g x := h x (List.Mem.head rest)
      have hrest : sumList rest f = sumList rest g :=
        ih (fun y hy => h y (List.Mem.tail x hy))
      change f x + sumList rest f = g x + sumList rest g
      rw [hx, hrest]

theorem sumList_map {α β : Type} (xs : List α) (h : α → β) (f : β → Int) :
    sumList (xs.map h) f = sumList xs (fun x => f (h x)) := by
  induction xs with
  | nil => rfl
  | cons x rest ih =>
      change f (h x) + sumList (rest.map h) f = f (h x) + sumList rest (fun y => f (h y))
      rw [ih]

theorem sumList_nonneg {α : Type} (xs : List α) (f : α → Int)
    (h : ∀ x, x ∈ xs → 0 ≤ f x) : 0 ≤ sumList xs f := by
  induction xs with
  | nil =>
      change (0 : Int) ≤ 0
      omega
  | cons x rest ih =>
      have hx : 0 ≤ f x := h x (List.Mem.head rest)
      have hrest : 0 ≤ sumList rest f := ih (fun y hy => h y (List.Mem.tail x hy))
      change 0 ≤ f x + sumList rest f
      omega

theorem sumList_eq_zero_iff_of_nonneg {α : Type} (xs : List α) (f : α → Int)
    (h : ∀ x, x ∈ xs → 0 ≤ f x) :
    sumList xs f = 0 ↔ ∀ x, x ∈ xs → f x = 0 := by
  induction xs with
  | nil =>
      constructor
      · intro _ x hx
        cases hx
      · intro _
        rfl
  | cons x rest ih =>
      have hx_nn : 0 ≤ f x := h x (List.Mem.head rest)
      have hrest_nn_all : ∀ y, y ∈ rest → 0 ≤ f y := fun y hy => h y (List.Mem.tail x hy)
      have hrest_nn : 0 ≤ sumList rest f := sumList_nonneg rest f hrest_nn_all
      constructor
      · intro hsum y hy
        change f x + sumList rest f = 0 at hsum
        have hfx0 : f x = 0 := by omega
        have hsr0 : sumList rest f = 0 := by omega
        cases hy with
        | head => exact hfx0
        | tail _ hyrest => exact (ih hrest_nn_all).mp hsr0 y hyrest
      · intro hall
        have hfx0 : f x = 0 := hall x (List.Mem.head rest)
        have hsr0 : sumList rest f = 0 :=
          (ih hrest_nn_all).mpr (fun y hy => hall y (List.Mem.tail x hy))
        change f x + sumList rest f = 0
        omega

theorem sumList_le_of_le {α : Type} (xs : List α) (f g : α → Int)
    (hle : ∀ x, x ∈ xs → f x ≤ g x) :
    sumList xs f ≤ sumList xs g := by
  induction xs with
  | nil => exact Int.le_refl 0
  | cons x rest ih =>
      have hx : f x ≤ g x := hle x (List.Mem.head rest)
      have hrest : sumList rest f ≤ sumList rest g :=
        ih (fun y hy => hle y (List.Mem.tail x hy))
      change f x + sumList rest f ≤ g x + sumList rest g
      exact Int.add_le_add hx hrest

theorem sumList_lt_of_le_exists_lt {α : Type} (xs : List α) (f g : α → Int)
    (hle : ∀ x, x ∈ xs → f x ≤ g x)
    (hex : ∃ x, x ∈ xs ∧ f x < g x) :
    sumList xs f < sumList xs g := by
  induction xs with
  | nil =>
      cases hex with
      | intro x hx => cases hx.1
  | cons x rest ih =>
      have hx_le : f x ≤ g x := hle x (List.Mem.head rest)
      have hrest_le_all : ∀ y, y ∈ rest → f y ≤ g y := fun y hy => hle y (List.Mem.tail x hy)
      have hrest_le : sumList rest f ≤ sumList rest g :=
        sumList_le_of_le rest f g hrest_le_all
      cases hex with
      | intro z hz =>
          cases hz with
          | intro hmem hlt =>
              cases hmem with
              | head =>
                  change f x + sumList rest f < g x + sumList rest g
                  exact Int.add_lt_add_of_lt_of_le hlt hrest_le
              | tail _ hzrest =>
                  have hrest_lt : sumList rest f < sumList rest g :=
                    ih hrest_le_all ⟨z, hzrest, hlt⟩
                  change f x + sumList rest f < g x + sumList rest g
                  exact Int.add_lt_add_of_le_of_lt hx_le hrest_lt

/-- Duplicate-free finite vertex list predicate (`Pure-Init`). -/
inductive Nodup : List Nat → Prop where
  | nil : Nodup []
  | cons {a : Nat} {xs : List Nat} : a ∉ xs → Nodup xs → Nodup (a :: xs)

theorem sumList_indicator_not_mem (V : List Nat) (u : Nat) (g : Nat → Int) (hnot : u ∉ V) :
    sumList V (fun v => if u = v then g v else 0) = 0 := by
  induction V with
  | nil => rfl
  | cons a rest ih =>
      have hne : u ≠ a := fun heq => hnot (heq ▸ List.Mem.head rest)
      have hnot_rest : u ∉ rest := fun hmem => hnot (List.Mem.tail a hmem)
      have hhead : (if u = a then g a else 0) = 0 := by
        split
        · next heq => exact absurd heq hne
        · rfl
      have htail : sumList rest (fun v => if u = v then g v else 0) = 0 := ih hnot_rest
      change (if u = a then g a else 0) + sumList rest (fun v => if u = v then g v else 0) = 0
      rw [hhead, htail]
      rfl

theorem sumList_indicator_nodup (V : List Nat) (hnd : Nodup V) (u : Nat) (hu : u ∈ V)
    (g : Nat → Int) :
    sumList V (fun v => if u = v then g v else 0) = g u := by
  induction hnd with
  | nil => cases hu
  | @cons a rest ha hnd_rest ih =>
      change (if u = a then g a else 0) + sumList rest (fun v => if u = v then g v else 0) = g u
      cases hu with
      | head =>
          have hhead : (if u = u then g u else 0) = g u := by
            split
            · rfl
            · next hne => exact absurd rfl hne
          have htail : sumList rest (fun v => if u = v then g v else 0) = 0 :=
            sumList_indicator_not_mem rest u g ha
          rw [hhead, htail]
          omega
      | tail _ hurest =>
          have hne : u ≠ a := fun heq => ha (heq ▸ hurest)
          have hhead : (if u = a then g a else 0) = 0 := by
            split
            · next heq => exact absurd heq hne
            · rfl
          have htail : sumList rest (fun v => if u = v then g v else 0) = g u := ih hurest
          rw [hhead, htail]
          omega

def intAbs (x : Int) : Int := if 0 ≤ x then x else -x

def intSign (x : Int) : Int := if 0 < x then 1 else if x < 0 then -1 else 0

theorem intAbs_nonneg (x : Int) : 0 ≤ intAbs x := by
  unfold intAbs
  split <;> omega

theorem intAbs_eq_of_nonneg (x : Int) (h : 0 ≤ x) : intAbs x = x := by
  unfold intAbs
  split
  · rfl
  · omega

theorem intAbs_eq_of_neg (x : Int) (h : x < 0) : intAbs x = -x := by
  unfold intAbs
  split
  · omega
  · rfl

theorem intSign_pos (x : Int) (h : 0 < x) : intSign x = 1 := by
  unfold intSign
  split
  · rfl
  · omega

theorem intSign_neg (x : Int) (h : x < 0) : intSign x = -1 := by
  unfold intSign
  split
  · omega
  · rfl

theorem intSign_zero : intSign 0 = 0 := rfl

def sq (x : Int) : Int := x * x

theorem sq_nonneg (x : Int) : 0 ≤ sq x := by
  unfold sq
  by_cases h : 0 ≤ x
  · exact Int.mul_nonneg h h
  · have hneg : 0 ≤ -x := by omega
    have hmul : 0 ≤ (-x) * (-x) := Int.mul_nonneg hneg hneg
    rw [Int.neg_mul_neg] at hmul
    exact hmul

theorem sq_pos_of_ne_zero (x : Int) (hx : x ≠ 0) : 0 < sq x := by
  unfold sq
  by_cases h : 0 < x
  · exact Int.mul_pos h h
  · have hneg : 0 < -x := by omega
    have hmul : 0 < (-x) * (-x) := Int.mul_pos hneg hneg
    rw [Int.neg_mul_neg] at hmul
    exact hmul

theorem sq_pos_iff (x : Int) : 0 < sq x ↔ x ≠ 0 := by
  constructor
  · intro hpos heq
    rw [heq] at hpos
    change (0 : Int) < 0 * 0 at hpos
    omega
  · exact sq_pos_of_ne_zero x

theorem sq_add (x y : Int) : sq (x + y) = sq x + 2 * x * y + sq y := by
  unfold sq
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  have hxy : y * x = x * y := Int.mul_comm y x
  rw [hxy]
  have h2 : 2 * x * y = x * y + x * y := by
    change (1 + 1) * x * y = x * y + x * y
    rw [Int.add_mul, Int.one_mul, Int.add_mul]
  rw [h2]
  omega

theorem sq_sub (x y : Int) : sq (x - y) = sq x - 2 * x * y + sq y := by
  unfold sq
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have hxy : y * x = x * y := Int.mul_comm y x
  rw [hxy]
  have h2 : 2 * x * y = x * y + x * y := by
    change (1 + 1) * x * y = x * y + x * y
    rw [Int.add_mul, Int.one_mul, Int.add_mul]
  rw [h2]
  omega

theorem mul_eq_zero_iff (a b : Int) : a * b = 0 ↔ a = 0 ∨ b = 0 := Int.mul_eq_zero

theorem mul_le_mul_of_nonneg_right' {a b c : Int} (hab : a ≤ b) (hc : 0 ≤ c) :
    a * c ≤ b * c := by
  have hdiff : 0 ≤ (b - a) * c := Int.mul_nonneg (by omega) hc
  rw [Int.sub_mul] at hdiff
  omega

theorem mul_lt_mul_of_pos_right' {a b c : Int} (hab : a < b) (hc : 0 < c) :
    a * c < b * c := by
  have hdiff : 0 < (b - a) * c := Int.mul_pos (by omega) hc
  rw [Int.sub_mul] at hdiff
  omega

theorem mul_lt_mul_of_pos_left' {a b c : Int} (hab : a < b) (hc : 0 < c) :
    c * a < c * b := by
  have hdiff : 0 < c * (b - a) := Int.mul_pos hc (by omega)
  rw [Int.mul_sub] at hdiff
  omega

/-! ### Section 2: Part A — Discrete Beckmann–Kantorovich–Hodge–Farkas Duality -/

/-- Directed graph edge carrying an exact integer (or cleared-denominator rational) flux. -/
structure FlowEdge where
  src : Nat
  dst : Nat
  flux : Int
  deriving DecidableEq, Repr

/-- Outward divergence contribution of a single edge at vertex `v`. -/
def edgeDivAt (e : FlowEdge) (v : Nat) : Int :=
  (if e.src = v then e.flux else 0) - (if e.dst = v then e.flux else 0)

/-- Discrete divergence operator `(B f)_v = sum_{src=v} f_e - sum_{dst=v} f_e`. -/
def divAt (F : List FlowEdge) (v : Nat) : Int :=
  sumList F (fun e => edgeDivAt e v)

/-- Discrete adjoint gradient `(B^T phi)_e = phi(src) - phi(dst)`. -/
def gradAt (phi : Nat → Int) (e : FlowEdge) : Int :=
  phi e.src - phi e.dst

/-- Forward directional edge difference `phi(dst) - phi(src)` (used in `b . grad tau = -1`). -/
def gradFwdAt (phi : Nat → Int) (e : FlowEdge) : Int :=
  phi e.dst - phi e.src

/-- Discrete edge inner product `<g, F> = sum_e g(e) * f_e`. -/
def edgeInner (g : FlowEdge → Int) (F : List FlowEdge) : Int :=
  sumList F (fun e => g e * e.flux)

/-- Discrete Beckmann `L^1` transport cost `sum_e |f_e|`. -/
def beckmannCost (F : List FlowEdge) : Int :=
  sumList F (fun e => intAbs e.flux)

/-- Discrete Kantorovich dual objective `sum_{v in V} phi(v) * (mu0(v) - mu1(v))`. -/
def dualValue (V : List Nat) (phi mu0 mu1 : Nat → Int) : Int :=
  sumList V (fun v => phi v * (mu0 v - mu1 v))

/-- Every edge endpoint belongs to finite vertex set `V`. -/
def AllIn (V : List Nat) (F : List FlowEdge) : Prop :=
  ∀ e, e ∈ F → e.src ∈ V ∧ e.dst ∈ V

/-- Feasibility of Beckmann flux equation `div(F) = mu0 - mu1` on `V`. -/
def IsFeasible (V : List Nat) (mu0 mu1 : Nat → Int) (F : List FlowEdge) : Prop :=
  AllIn V F ∧ ∀ v, v ∈ V → divAt F v = mu0 v - mu1 v

/-- Divergence-free discrete cycle (`C in ker(div)`). -/
def IsCycle (V : List Nat) (C : List FlowEdge) : Prop :=
  AllIn V C ∧ ∀ v, v ∈ V → divAt C v = 0

/-- Scaled `L`-Lipschitz potential (`|phi(u) - phi(v)| <= L`, covering rational potentials via `L > 0`). -/
def IsLipschitz (L : Int) (phi : Nat → Int) (F : List FlowEdge) : Prop :=
  0 ≤ L ∧ ∀ e, e ∈ F → -L ≤ phi e.src - phi e.dst ∧ phi e.src - phi e.dst ≤ L

/-- Unit `1`-Lipschitz potential (`|phi(u) - phi(v)| <= 1`). -/
def IsUnitLipschitz (phi : Nat → Int) (F : List FlowEdge) : Prop :=
  IsLipschitz 1 phi F

/-- Edgewise primal-dual slack `L * |f_e| - (phi(src) - phi(dst)) * f_e`. -/
def edgeSlack (L : Int) (phi : Nat → Int) (e : FlowEdge) : Int :=
  L * intAbs e.flux - (phi e.src - phi e.dst) * e.flux

theorem edge_adjoint_eq (V : List Nat) (hnd : Nodup V) (phi : Nat → Int) (e : FlowEdge)
    (hsrc : e.src ∈ V) (hdst : e.dst ∈ V) :
    sumList V (fun v => phi v * edgeDivAt e v) = gradAt phi e * e.flux := by
  have hrewrite :
      sumList V (fun v => phi v * edgeDivAt e v) =
      sumList V (fun v =>
        (if e.src = v then phi v * e.flux else 0) -
        (if e.dst = v then phi v * e.flux else 0)) := by
    apply sumList_congr
    intro v _
    unfold edgeDivAt
    rw [Int.mul_sub]
    split <;> split
    · rfl
    · rw [Int.mul_zero]
    · rw [Int.mul_zero]
    · rw [Int.mul_zero]
  rw [hrewrite, sumList_sub]
  have hs_sum : sumList V (fun v => if e.src = v then phi v * e.flux else 0) =
      phi e.src * e.flux := sumList_indicator_nodup V hnd e.src hsrc (fun v => phi v * e.flux)
  have hd_sum : sumList V (fun v => if e.dst = v then phi v * e.flux else 0) =
      phi e.dst * e.flux := sumList_indicator_nodup V hnd e.dst hdst (fun v => phi v * e.flux)
  rw [hs_sum, hd_sum]
  unfold gradAt
  rw [Int.sub_mul]

/-- Theorem A1: Exact discrete integration by parts / incidence adjoint identity `<phi, div F> = <grad phi, F>`. -/
theorem beckmann_adjoint_eq (V : List Nat) (hnd : Nodup V) (phi : Nat → Int) (F : List FlowEdge)
    (hall : AllIn V F) :
    sumList V (fun v => phi v * divAt F v) = edgeInner (gradAt phi) F := by
  induction F with
  | nil =>
      have hzero : sumList V (fun v => phi v * divAt [] v) = sumList V (fun _ => 0) := by
        apply sumList_congr
        intro v _
        change phi v * 0 = 0
        exact Int.mul_zero (phi v)
      rw [hzero, sumList_zero]
      rfl
  | cons e rest ih =>
      have he_in : e.src ∈ V ∧ e.dst ∈ V := hall e (List.Mem.head rest)
      have hrest_in : AllIn V rest := fun e' he' => hall e' (List.Mem.tail e he')
      have hsplit :
          sumList V (fun v => phi v * divAt (e :: rest) v) =
          sumList V (fun v => phi v * edgeDivAt e v + phi v * divAt rest v) := by
        apply sumList_congr
        intro v _
        change phi v * (edgeDivAt e v + divAt rest v) =
          phi v * edgeDivAt e v + phi v * divAt rest v
        exact Int.mul_add (phi v) (edgeDivAt e v) (divAt rest v)
      rw [hsplit, sumList_add, edge_adjoint_eq V hnd phi e he_in.1 he_in.2, ih hrest_in]
      rfl

/-- Theorem A1b: Forward-gradient adjoint identity `<phi, div F> = -<gradFwd phi, F>`. -/
theorem beckmann_adjoint_fwd (V : List Nat) (hnd : Nodup V) (phi : Nat → Int) (F : List FlowEdge)
    (hall : AllIn V F) :
    sumList V (fun v => phi v * divAt F v) = -edgeInner (gradFwdAt phi) F := by
  rw [beckmann_adjoint_eq V hnd phi F hall]
  unfold edgeInner
  rw [← sumList_neg]
  apply sumList_congr
  intro e _
  unfold gradAt gradFwdAt
  rw [Int.sub_mul, Int.sub_mul]
  omega

/-- Theorem A2: Exact conservation law `sum_{v in V} (div F)_v = 0` for ALL edge flows `F`. -/
theorem div_sum_zero (V : List Nat) (hnd : Nodup V) (F : List FlowEdge) (hall : AllIn V F) :
    sumList V (fun v => divAt F v) = 0 := by
  have h1 := beckmann_adjoint_eq V hnd (fun _ => 1) F hall
  have hlhs : sumList V (fun v => 1 * divAt F v) = sumList V (fun v => divAt F v) := by
    apply sumList_congr
    intro v _
    exact Int.one_mul (divAt F v)
  have hrhs : edgeInner (gradAt (fun _ => 1)) F = 0 := by
    unfold edgeInner
    have hz : sumList F (fun e => gradAt (fun _ => 1) e * e.flux) = sumList F (fun _ => 0) := by
      apply sumList_congr
      intro e _
      change (1 - 1) * e.flux = 0
      exact Int.zero_mul e.flux
    rw [hz, sumList_zero]
  rw [hlhs, hrhs] at h1
  exact h1

/-- Theorem A2b: Exact conservation obstruction — mass mismatch proves impossibility of ANY Beckmann flow. -/
theorem beckmann_impossibility_of_mass_mismatch (V : List Nat) (hnd : Nodup V)
    (mu0 mu1 : Nat → Int) (hne : sumList V mu0 ≠ sumList V mu1) :
    ¬ ∃ F, IsFeasible V mu0 mu1 F := by
  intro hex
  cases hex with
  | intro F hF =>
      have hdiv0 : sumList V (fun v => divAt F v) = 0 := div_sum_zero V hnd F hF.1
      have hdiv_eq : sumList V (fun v => divAt F v) = sumList V (fun v => mu0 v - mu1 v) :=
        sumList_congr V (fun v => divAt F v) (fun v => mu0 v - mu1 v) hF.2
      rw [sumList_sub] at hdiv_eq
      omega

/-- Theorem A3: Exact discrete Hodge orthogonality `grad perp ker(div)` — `<grad phi, C> = 0` for all cycles `C` and potentials `phi`. -/
theorem hodge_orthogonality_grad_ker_div (V : List Nat) (hnd : Nodup V) (phi : Nat → Int)
    (C : List FlowEdge) (hC : IsCycle V C) :
    edgeInner (gradAt phi) C = 0 := by
  rw [← beckmann_adjoint_eq V hnd phi C hC.1]
  have hz : sumList V (fun v => phi v * divAt C v) = sumList V (fun _ => 0) := by
    apply sumList_congr
    intro v hv
    rw [hC.2 v hv, Int.mul_zero]
  rw [hz, sumList_zero]

theorem divAt_append (F G : List FlowEdge) (v : Nat) :
    divAt (F ++ G) v = divAt F v + divAt G v :=
  sumList_append F G (fun e => edgeDivAt e v)

/-- Theorem A3b: Adding any cycle preserves Beckmann feasibility and gradient pairing. -/
theorem beckmann_flow_add_cycle_feasible (V : List Nat) (hnd : Nodup V)
    (mu0 mu1 phi : Nat → Int) (F C : List FlowEdge)
    (hF : IsFeasible V mu0 mu1 F) (hC : IsCycle V C) :
    IsFeasible V mu0 mu1 (F ++ C) ∧
    edgeInner (gradAt phi) (F ++ C) = edgeInner (gradAt phi) F := by
  constructor
  · constructor
    · intro e he
      cases List.mem_append.mp he with
      | inl heF => exact hF.1 e heF
      | inr heC => exact hC.1 e heC
    · intro v hv
      rw [divAt_append, hF.2 v hv, hC.2 v hv]
      omega
  · unfold edgeInner
    rw [sumList_append]
    have h0 : edgeInner (gradAt phi) C = 0 := hodge_orthogonality_grad_ker_div V hnd phi C hC
    unfold edgeInner at h0
    omega

/-- Edge with conductance `nu` and rotational drift perturbation `r` (discrete `P400 v4` App. C `Prop 4`). -/
structure WeightedPertEdge where
  src : Nat
  dst : Nat
  nu : Int
  r : Int
  deriving DecidableEq, Repr

def rotFlux (W : List WeightedPertEdge) : List FlowEdge :=
  W.map (fun w => { src := w.src, dst := w.dst, flux := w.nu * w.r })

/-- Theorem A3c: Exact discrete weighted Hodge–Dirichlet Pythagoras (`P400 v4` App. C `Prop 4` / `Eq. 56`). -/
theorem hodge_dirichlet_pythagoras (V : List Nat) (hnd : Nodup V) (phi : Nat → Int)
    (W : List WeightedPertEdge) (hrot : IsCycle V (rotFlux W)) :
    sumList W (fun w => w.nu * sq (phi w.src - phi w.dst + w.r)) =
    sumList W (fun w => w.nu * sq (phi w.src - phi w.dst)) +
    sumList W (fun w => w.nu * sq w.r) := by
  have hexpand :
      sumList W (fun w => w.nu * sq (phi w.src - phi w.dst + w.r)) =
      sumList W (fun w =>
        (w.nu * sq (phi w.src - phi w.dst) + w.nu * sq w.r) +
        2 * ((phi w.src - phi w.dst) * (w.nu * w.r))) := by
    apply sumList_congr
    intro w _
    rw [sq_add, Int.mul_add, Int.mul_add]
    have hcross : w.nu * (2 * (phi w.src - phi w.dst) * w.r) =
        2 * ((phi w.src - phi w.dst) * (w.nu * w.r)) := by
      ac_rfl
    rw [hcross]
    omega
  rw [hexpand, sumList_add, sumList_add, sumList_mul_left]
  have hcross_eq :
      sumList W (fun w => (phi w.src - phi w.dst) * (w.nu * w.r)) =
      edgeInner (gradAt phi) (rotFlux W) := by
    unfold edgeInner rotFlux
    rw [sumList_map]
    rfl
  rw [hcross_eq, hodge_orthogonality_grad_ker_div V hnd phi (rotFlux W) hrot]
  omega

/-- Theorem A3d: Nonnegative-conductance Dirichlet minimality of curl-free gradient flow. -/
theorem hodge_dirichlet_min_of_nonneg (V : List Nat) (hnd : Nodup V) (phi : Nat → Int)
    (W : List WeightedPertEdge) (hrot : IsCycle V (rotFlux W))
    (hnu : ∀ w, w ∈ W → 0 ≤ w.nu) :
    sumList W (fun w => w.nu * sq (phi w.src - phi w.dst)) ≤
    sumList W (fun w => w.nu * sq (phi w.src - phi w.dst + w.r)) := by
  rw [hodge_dirichlet_pythagoras V hnd phi W hrot]
  have hrot_nn : 0 ≤ sumList W (fun w => w.nu * sq w.r) :=
    sumList_nonneg W (fun w => w.nu * sq w.r) (fun w hw =>
      Int.mul_nonneg (hnu w hw) (sq_nonneg w.r))
  omega

theorem edgeSlack_nonneg (L : Int) (phi : Nat → Int) (e : FlowEdge)
    (hlo : -L ≤ phi e.src - phi e.dst) (hhi : phi e.src - phi e.dst ≤ L) :
    0 ≤ edgeSlack L phi e := by
  unfold edgeSlack
  by_cases hf : 0 ≤ e.flux
  · rw [intAbs_eq_of_nonneg e.flux hf]
    have hmul : 0 ≤ (L - (phi e.src - phi e.dst)) * e.flux :=
      Int.mul_nonneg (by omega) hf
    rw [Int.sub_mul] at hmul
    omega
  · have hlt : e.flux < 0 := by omega
    rw [intAbs_eq_of_neg e.flux hlt]
    have hmul : 0 ≤ (L + (phi e.src - phi e.dst)) * (-e.flux) :=
      Int.mul_nonneg (by omega) (by omega)
    have hfac : (L + (phi e.src - phi e.dst)) * (-e.flux) =
        L * (-e.flux) - (phi e.src - phi e.dst) * e.flux := by
      rw [Int.add_mul, Int.mul_neg (phi e.src - phi e.dst) e.flux]
      omega
    omega

theorem edgeSlack_eq_zero_iff (L : Int) (phi : Nat → Int) (e : FlowEdge)
    (_hlo : -L ≤ phi e.src - phi e.dst) (_hhi : phi e.src - phi e.dst ≤ L) :
    edgeSlack L phi e = 0 ↔ (e.flux ≠ 0 → phi e.src - phi e.dst = L * intSign e.flux) := by
  unfold edgeSlack
  by_cases hf0 : e.flux = 0
  · rw [hf0]
    change L * intAbs 0 - (phi e.src - phi e.dst) * 0 = 0 ↔
      (0 ≠ 0 → phi e.src - phi e.dst = L * intSign 0)
    constructor
    · intro _ hne; exact absurd rfl hne
    · intro _; change L * 0 - (phi e.src - phi e.dst) * 0 = 0; rw [Int.mul_zero, Int.mul_zero]; rfl
  · by_cases hpos : 0 < e.flux
    · rw [intAbs_eq_of_nonneg e.flux (by omega), intSign_pos e.flux hpos, Int.mul_one]
      have hfac : L * e.flux - (phi e.src - phi e.dst) * e.flux =
          (L - (phi e.src - phi e.dst)) * e.flux := (Int.sub_mul L (phi e.src - phi e.dst) e.flux).symm
      rw [hfac, mul_eq_zero_iff]
      constructor
      · intro h _
        cases h with
        | inl h1 => omega
        | inr h2 => exact absurd h2 hf0
      · intro h
        left
        have hd := h hf0
        omega
    · have hneg : e.flux < 0 := by omega
      rw [intAbs_eq_of_neg e.flux hneg, intSign_neg e.flux hneg]
      have hLneg : L * (-1) = -L := by
        rw [Int.mul_neg, Int.mul_one]
      rw [hLneg]
      have hfac : L * (-e.flux) - (phi e.src - phi e.dst) * e.flux =
          (L + (phi e.src - phi e.dst)) * (-e.flux) := by
        rw [Int.add_mul, Int.mul_neg, Int.mul_neg]
        omega
      rw [hfac, mul_eq_zero_iff]
      constructor
      · intro h _
        cases h with
        | inl h1 => omega
        | inr h2 => omega
      · intro h
        left
        have hd := h hf0
        omega

/-- Exact identity relating primal-dual gap to sum of edgewise slacks. -/
theorem beckmann_duality_gap_eq_totalSlack (V : List Nat) (hnd : Nodup V)
    (L : Int) (phi mu0 mu1 : Nat → Int) (F : List FlowEdge)
    (hF : IsFeasible V mu0 mu1 F) :
    L * beckmannCost F - dualValue V phi mu0 mu1 = sumList F (edgeSlack L phi) := by
  have hdual : dualValue V phi mu0 mu1 = edgeInner (gradAt phi) F := by
    unfold dualValue
    have hcongr :
        sumList V (fun v => phi v * (mu0 v - mu1 v)) =
        sumList V (fun v => phi v * divAt F v) := by
      apply sumList_congr
      intro v hv
      rw [hF.2 v hv]
    rw [hcongr]
    exact beckmann_adjoint_eq V hnd phi F hF.1
  rw [hdual]
  unfold beckmannCost edgeInner edgeSlack
  rw [← sumList_mul_left, ← sumList_sub]
  rfl

/-- Theorem A4a: Exact scaled (`L`-Lipschitz) discrete Beckmann–Kantorovich weak duality. -/
theorem beckmann_weak_duality_scaled (V : List Nat) (hnd : Nodup V)
    (L : Int) (phi mu0 mu1 : Nat → Int) (F : List FlowEdge)
    (hF : IsFeasible V mu0 mu1 F) (hLip : IsLipschitz L phi F) :
    dualValue V phi mu0 mu1 ≤ L * beckmannCost F := by
  have hgap := beckmann_duality_gap_eq_totalSlack V hnd L phi mu0 mu1 F hF
  have hnn : 0 ≤ sumList F (edgeSlack L phi) :=
    sumList_nonneg F (edgeSlack L phi) (fun e he =>
      edgeSlack_nonneg L phi e (hLip.2 e he).1 (hLip.2 e he).2)
  omega

/-- Theorem A4b: Exact unit (`1`-Lipschitz) discrete Beckmann–Kantorovich weak duality (`P400 Eq. 15`). -/
theorem beckmann_weak_duality_unit (V : List Nat) (hnd : Nodup V)
    (phi mu0 mu1 : Nat → Int) (F : List FlowEdge)
    (hF : IsFeasible V mu0 mu1 F) (hLip : IsUnitLipschitz phi F) :
    dualValue V phi mu0 mu1 ≤ beckmannCost F := by
  have h := beckmann_weak_duality_scaled V hnd 1 phi mu0 mu1 F hF hLip
  rw [Int.one_mul] at h
  exact h

/-- Theorem A4c: Exact scaled complementary-slackness equivalence. -/
theorem beckmann_complementary_slackness_scaled_iff (V : List Nat) (hnd : Nodup V)
    (L : Int) (phi mu0 mu1 : Nat → Int) (F : List FlowEdge)
    (hF : IsFeasible V mu0 mu1 F) (hLip : IsLipschitz L phi F) :
    L * beckmannCost F = dualValue V phi mu0 mu1 ↔
    (∀ e, e ∈ F → e.flux ≠ 0 → phi e.src - phi e.dst = L * intSign e.flux) := by
  have hgap := beckmann_duality_gap_eq_totalSlack V hnd L phi mu0 mu1 F hF
  have hnn : ∀ e, e ∈ F → 0 ≤ edgeSlack L phi e := fun e he =>
    edgeSlack_nonneg L phi e (hLip.2 e he).1 (hLip.2 e he).2
  constructor
  · intro heq e he hne
    have hsum0 : sumList F (edgeSlack L phi) = 0 := by omega
    have hsl0 : edgeSlack L phi e = 0 :=
      (sumList_eq_zero_iff_of_nonneg F (edgeSlack L phi) hnn).mp hsum0 e he
    exact (edgeSlack_eq_zero_iff L phi e (hLip.2 e he).1 (hLip.2 e he).2).mp hsl0 hne
  · intro hall
    have hsum0 : sumList F (edgeSlack L phi) = 0 :=
      (sumList_eq_zero_iff_of_nonneg F (edgeSlack L phi) hnn).mpr (fun e he =>
        (edgeSlack_eq_zero_iff L phi e (hLip.2 e he).1 (hLip.2 e he).2).mpr (hall e he))
    omega

/-- Theorem A4d: Exact unit complementary-slackness equivalence (`phi(u) - phi(v) = sign(f_e)`). -/
theorem beckmann_complementary_slackness_unit_iff (V : List Nat) (hnd : Nodup V)
    (phi mu0 mu1 : Nat → Int) (F : List FlowEdge)
    (hF : IsFeasible V mu0 mu1 F) (hLip : IsUnitLipschitz phi F) :
    beckmannCost F = dualValue V phi mu0 mu1 ↔
    (∀ e, e ∈ F → e.flux ≠ 0 → phi e.src - phi e.dst = intSign e.flux) := by
  have h := beckmann_complementary_slackness_scaled_iff V hnd 1 phi mu0 mu1 F hF hLip
  rw [Int.one_mul] at h
  constructor
  · intro heq e he hne
    have hs := h.mp heq e he hne
    rw [Int.one_mul] at hs
    exact hs
  · intro hall
    apply h.mpr
    intro e he hne
    rw [Int.one_mul]
    exact hall e he hne

/-- Theorem A4e: Exact discrete hitting-time saturation `b . grad tau = -1` (`P400 v4` App. B). -/
theorem beckmann_hitting_time_saturation_iff (V : List Nat) (hnd : Nodup V)
    (tau mu0 mu1 : Nat → Int) (F : List FlowEdge)
    (hF : IsFeasible V mu0 mu1 F) (hLip : IsUnitLipschitz tau F) :
    beckmannCost F = dualValue V tau mu0 mu1 ↔
    (∀ e, e ∈ F → e.flux ≠ 0 → intSign e.flux * gradFwdAt tau e = -1) := by
  rw [beckmann_complementary_slackness_unit_iff V hnd tau mu0 mu1 F hF hLip]
  constructor
  · intro hall e he hne
    have hsat := hall e he hne
    unfold gradFwdAt
    by_cases hpos : 0 < e.flux
    · rw [intSign_pos e.flux hpos] at hsat ⊢
      omega
    · have hneg : e.flux < 0 := by omega
      rw [intSign_neg e.flux hneg] at hsat ⊢
      omega
  · intro hall e he hne
    have hsat := hall e he hne
    unfold gradFwdAt at hsat
    by_cases hpos : 0 < e.flux
    · rw [intSign_pos e.flux hpos] at hsat ⊢
      omega
    · have hneg : e.flux < 0 := by omega
      rw [intSign_neg e.flux hneg] at hsat ⊢
      omega

/-- `phi` is `1`-Lipschitz on every directed edge `(u, v)` of a graph edge list `E`. -/
def IsUnitLipschitzOnGraph (phi : Nat → Int) (E : List (Nat × Nat)) : Prop :=
  ∀ e, e ∈ E → -1 ≤ phi e.1 - phi e.2 ∧ phi e.1 - phi e.2 ≤ 1

/-- Flow `F` is supported on graph edge set `E` (every arc `(src, dst)` belongs to `E`). -/
def SupportedOnEdges (E : List (Nat × Nat)) (F : List FlowEdge) : Prop :=
  ∀ e, e ∈ F → (e.src, e.dst) ∈ E

/-- Theorem A5a: Zero duality gap certifies `L^1` optimality against any feasible flow `F'`
    on which `phi` is `1`-Lipschitz. -/
theorem beckmann_optimal_of_tight_dual (V : List Nat) (hnd : Nodup V)
    (phi mu0 mu1 : Nat → Int) (F F' : List FlowEdge)
    (hF' : IsFeasible V mu0 mu1 F')
    (hLip' : IsUnitLipschitz phi F')
    (htight : beckmannCost F = dualValue V phi mu0 mu1) :
    beckmannCost F ≤ beckmannCost F' := by
  have hweak := beckmann_weak_duality_unit V hnd phi mu0 mu1 F' hF' hLip'
  omega

/-- Theorem A5a': Graph-level global `L^1` optimality over ALL feasible flows `F'` supported on
    graph edge set `E`, given a single graph-wide `1`-Lipschitz potential `phi`. -/
theorem beckmann_optimal_on_graph_of_tight_dual (V : List Nat) (hnd : Nodup V)
    (E : List (Nat × Nat)) (phi mu0 mu1 : Nat → Int) (F F' : List FlowEdge)
    (hF' : IsFeasible V mu0 mu1 F')
    (hSupp' : SupportedOnEdges E F')
    (hGraphLip : IsUnitLipschitzOnGraph phi E)
    (htight : beckmannCost F = dualValue V phi mu0 mu1) :
    beckmannCost F ≤ beckmannCost F' := by
  have hLip' : IsUnitLipschitz phi F' :=
    ⟨by omega, fun e he => hGraphLip (e.src, e.dst) (hSupp' e he)⟩
  exact beckmann_optimal_of_tight_dual V hnd phi mu0 mu1 F F' hF' hLip' htight

/-- Paired edge carrying flow `f` and cycle perturbation `c` on the same directed arc. -/
structure FlowCyclePair where
  src : Nat
  dst : Nat
  f : Int
  c : Int
  deriving DecidableEq, Repr

def flowOf (P : List FlowCyclePair) : List FlowEdge :=
  P.map (fun p => { src := p.src, dst := p.dst, flux := p.f })

def cycleOf (P : List FlowCyclePair) : List FlowEdge :=
  P.map (fun p => { src := p.src, dst := p.dst, flux := p.c })

def subOf (P : List FlowCyclePair) : List FlowEdge :=
  P.map (fun p => { src := p.src, dst := p.dst, flux := p.f - p.c })

theorem divAt_subOf (P : List FlowCyclePair) (v : Nat) :
    divAt (subOf P) v = divAt (flowOf P) v - divAt (cycleOf P) v := by
  unfold divAt subOf flowOf cycleOf
  rw [sumList_map, sumList_map, sumList_map, ← sumList_sub]
  apply sumList_congr
  intro p _
  change ((if p.src = v then p.f - p.c else 0) - (if p.dst = v then p.f - p.c else 0)) =
    ((if p.src = v then p.f else 0) - (if p.dst = v then p.f else 0)) -
    ((if p.src = v then p.c else 0) - (if p.dst = v then p.c else 0))
  split <;> split <;> omega

theorem allIn_subOf_of_flowOf (V : List Nat) (P : List FlowCyclePair)
    (hF : AllIn V (flowOf P)) : AllIn V (subOf P) := by
  induction P with
  | nil =>
      intro e he
      cases he
  | cons p rest ih =>
      intro e he
      cases he with
      | head =>
          exact hF { src := p.src, dst := p.dst, flux := p.f } (List.Mem.head (flowOf rest))
      | tail _ herest =>
          exact ih (fun e' he' => hF e' (List.Mem.tail _ he')) e herest

/-- Cycle perturbation `c` is sign-aligned with flow `f` and bounded (`|c| ≤ |f|`,
    equivalently `0 ≤ c ≤ f` or `f ≤ c ≤ 0`), or vanishes (`c = 0`). -/
def IsBoundedSignAligned (f c : Int) : Prop :=
  c = 0 ∨ (intSign c = intSign f ∧ intAbs c ≤ intAbs f)

/-- Sharp scalar `L^1` contraction: subtracting a nonzero sign-aligned step `c` with `|c| < 2|f|`
    strictly reduces `|f - c| < |f|`. -/
theorem intAbs_sub_lt_of_sign_aligned_lt_twice (f c : Int)
    (hc : c ≠ 0) (hsign : intSign c = intSign f) (hbound : intAbs c < 2 * intAbs f) :
    intAbs (f - c) < intAbs f := by
  by_cases hcpos : 0 < c
  · rw [intSign_pos c hcpos] at hsign
    have hfpos : 0 < f := by
      by_cases hf1 : 0 < f
      · exact hf1
      · by_cases hf2 : f < 0
        · rw [intSign_neg f hf2] at hsign
          omega
        · have hf0 : f = 0 := by omega
          subst hf0
          rw [intSign_zero] at hsign
          omega
    rw [intAbs_eq_of_nonneg c (by omega), intAbs_eq_of_nonneg f (by omega)] at hbound
    rw [intAbs_eq_of_nonneg f (by omega)]
    unfold intAbs
    split <;> omega
  · have hcneg : c < 0 := by omega
    rw [intSign_neg c hcneg] at hsign
    have hfneg : f < 0 := by
      by_cases hf1 : 0 < f
      · rw [intSign_pos f hf1] at hsign
        omega
      · by_cases hf2 : f < 0
        · exact hf2
        · have hf0 : f = 0 := by omega
          subst hf0
          rw [intSign_zero] at hsign
          omega
    rw [intAbs_eq_of_neg c hcneg, intAbs_eq_of_neg f hfneg] at hbound
    rw [intAbs_eq_of_neg f hfneg]
    unfold intAbs
    split <;> omega

/-- Strict scalar `L^1` drop for any nonzero bounded sign-aligned perturbation (`|c| ≤ |f|`). -/
theorem intAbs_sub_lt_of_bounded_sign_aligned_ne_zero (f c : Int)
    (h : IsBoundedSignAligned f c) (hc : c ≠ 0) :
    intAbs (f - c) < intAbs f := by
  cases h with
  | inl hc0 => exact absurd hc0 hc
  | inr hsc =>
      rcases hsc with ⟨hsign, hle⟩
      have hfne : f ≠ 0 := by
        intro hf0
        subst hf0
        rw [intSign_zero] at hsign
        by_cases hcpos : 0 < c
        · rw [intSign_pos c hcpos] at hsign; omega
        · have hcneg : c < 0 := by omega
          rw [intSign_neg c hcneg] at hsign; omega
      have hfabs_pos : 0 < intAbs f := by
        unfold intAbs
        split <;> omega
      exact intAbs_sub_lt_of_sign_aligned_lt_twice f c hc hsign (by omega)

/-- Non-increasing scalar `L^1` cost under any bounded sign-aligned perturbation (`c = 0` or `|c| ≤ |f|`). -/
theorem intAbs_sub_le_of_bounded_sign_aligned (f c : Int)
    (h : IsBoundedSignAligned f c) :
    intAbs (f - c) ≤ intAbs f := by
  by_cases hc : c = 0
  · subst hc
    rw [Int.sub_zero]
    exact Int.le_refl (intAbs f)
  · have hlt := intAbs_sub_lt_of_bounded_sign_aligned_ne_zero f c h hc
    omega

/-- Theorem A5b: Subtracting a nonzero bounded sign-aligned cycle (`c = 0` or `sign(c) = sign(f)`
    with `|c| ≤ |f|` on every arc, and `c ≠ 0` on at least one arc) preserves feasibility and
    strictly decreases `L^1` Beckmann cost (derived genuinely from sign alignment & step bound). -/
theorem beckmann_cycle_subtraction_strict_improvement (V : List Nat)
    (mu0 mu1 : Nat → Int) (P : List FlowCyclePair)
    (hF : IsFeasible V mu0 mu1 (flowOf P))
    (hC : IsCycle V (cycleOf P))
    (halign : ∀ p, p ∈ P → IsBoundedSignAligned p.f p.c)
    (hnonzero : ∃ p, p ∈ P ∧ p.c ≠ 0) :
    IsFeasible V mu0 mu1 (subOf P) ∧ beckmannCost (subOf P) < beckmannCost (flowOf P) := by
  have hle : ∀ p, p ∈ P → intAbs (p.f - p.c) ≤ intAbs p.f :=
    fun p hp => intAbs_sub_le_of_bounded_sign_aligned p.f p.c (halign p hp)
  have hex : ∃ p, p ∈ P ∧ intAbs (p.f - p.c) < intAbs p.f := by
    rcases hnonzero with ⟨p, hp, hne⟩
    exact ⟨p, hp, intAbs_sub_lt_of_bounded_sign_aligned_ne_zero p.f p.c (halign p hp) hne⟩
  constructor
  · constructor
    · exact allIn_subOf_of_flowOf V P hF.1
    · intro v hv
      rw [divAt_subOf, hF.2 v hv, hC.2 v hv]
      exact Int.sub_zero (mu0 v - mu1 v)
  · unfold beckmannCost subOf flowOf
    rw [sumList_map, sumList_map]
    exact sumList_lt_of_le_exists_lt P (fun p => intAbs (p.f - p.c)) (fun p => intAbs p.f) hle hex

/-! ### Section 2.1: Concrete Multi-Cycle Strong-Duality & Curl-Suboptimality Witnesses -/

def cycle4Vertices : List Nat := [0, 1, 2, 3]

theorem cycle4Vertices_nodup : Nodup cycle4Vertices := by
  apply Nodup.cons
  · intro h
    cases h with
    | tail _ h1 =>
        cases h1 with
        | tail _ h2 =>
            cases h2 with
            | tail _ h3 => cases h3
  apply Nodup.cons
  · intro h
    cases h with
    | tail _ h1 =>
        cases h1 with
        | tail _ h2 => cases h2
  apply Nodup.cons
  · intro h
    cases h with
    | tail _ h1 => cases h1
  apply Nodup.cons
  · intro h
    cases h
  exact Nodup.nil

def cycle4Mu0 (v : Nat) : Int := if v = 0 then 2 else 0
def cycle4Mu1 (v : Nat) : Int := if v = 2 then 2 else 0
def cycle4Phi (v : Nat) : Int :=
  if v = 0 then 2 else if v = 1 then 1 else if v = 3 then 1 else 0

def cycle4OptFlow : List FlowEdge :=
  [ { src := 0, dst := 1, flux := 1 },
    { src := 1, dst := 2, flux := 1 },
    { src := 0, dst := 3, flux := 1 },
    { src := 3, dst := 2, flux := 1 } ]

def cycle4CurlFlow : List FlowEdge :=
  [ { src := 0, dst := 1, flux := 2 },
    { src := 1, dst := 2, flux := 2 },
    { src := 0, dst := 3, flux := 0 },
    { src := 3, dst := 2, flux := 0 } ]

def cycle4UnitCycle : List FlowEdge :=
  [ { src := 0, dst := 1, flux := 1 },
    { src := 1, dst := 2, flux := 1 },
    { src := 2, dst := 3, flux := 1 },
    { src := 3, dst := 0, flux := 1 } ]

/-- Witness A6a: Exact strong duality on a 4-cycle (`primal = dual = 4`, zero gap, `1`-Lipschitz). -/
theorem witness_cycle4_strong_duality :
    beckmannCost cycle4OptFlow = 4 ∧
    dualValue cycle4Vertices cycle4Phi cycle4Mu0 cycle4Mu1 = 4 ∧
    beckmannCost cycle4OptFlow = dualValue cycle4Vertices cycle4Phi cycle4Mu0 cycle4Mu1 ∧
    (∀ v, v ∈ cycle4Vertices → divAt cycle4OptFlow v = cycle4Mu0 v - cycle4Mu1 v) := by
  refine ⟨by decide, by decide, by decide, ?_⟩
  intro v hv
  cases hv with
  | head => decide
  | tail _ hv1 =>
      cases hv1 with
      | head => decide
      | tail _ hv2 =>
          cases hv2 with
          | head => decide
          | tail _ hv3 =>
              cases hv3 with
              | head => decide
              | tail _ hv4 => cases hv4

/-- Witness A6b: Adding a nonzero curl cycle preserves feasibility & `<grad phi, C> = 0` while strictly increasing `L^1` cost (`4 -> 8`). -/
theorem witness_cycle4_curl_suboptimal :
    (∀ v, v ∈ cycle4Vertices → divAt cycle4UnitCycle v = 0) ∧
    edgeInner (gradAt cycle4Phi) cycle4UnitCycle = 0 ∧
    beckmannCost cycle4OptFlow < beckmannCost (cycle4OptFlow ++ cycle4UnitCycle) := by
  refine ⟨?_, by decide, by decide⟩
  intro v hv
  cases hv with
  | head => decide
  | tail _ hv1 =>
      cases hv1 with
      | head => decide
      | tail _ hv2 =>
          cases hv2 with
          | head => decide
          | tail _ hv3 =>
              cases hv3 with
              | head => decide
              | tail _ hv4 => cases hv4

def bridgeVertices : List Nat := [0, 1, 2, 3, 4, 5]
def bridgeMu0 (v : Nat) : Int := if v = 0 then 2 else 0
def bridgeMu1 (v : Nat) : Int := if v = 5 then 2 else 0
def bridgePhi (v : Nat) : Int :=
  if v = 0 then 3 else if v = 1 then 2 else if v = 2 then 2
  else if v = 3 then 1 else if v = 4 then 1 else 0

def bridgeOptFlow : List FlowEdge :=
  [ { src := 0, dst := 2, flux := 2 },
    { src := 2, dst := 3, flux := 2 },
    { src := 3, dst := 5, flux := 2 } ]

/-- Witness A6c: Exact strong duality on a 6-vertex two-triangle bridge graph (`primal = dual = 6`). -/
theorem witness_bridge_two_cycles_strong_duality :
    beckmannCost bridgeOptFlow = 6 ∧
    dualValue bridgeVertices bridgePhi bridgeMu0 bridgeMu1 = 6 ∧
    (∀ v, v ∈ bridgeVertices → divAt bridgeOptFlow v = bridgeMu0 v - bridgeMu1 v) := by
  refine ⟨by decide, by decide, ?_⟩
  intro v hv
  cases hv with
  | head => decide
  | tail _ h1 =>
      cases h1 with
      | head => decide
      | tail _ h2 =>
          cases h2 with
          | head => decide
          | tail _ h3 =>
              cases h3 with
              | head => decide
              | tail _ h4 =>
                  cases h4 with
                  | head => decide
                  | tail _ h5 =>
                      cases h5 with
                      | head => decide
                      | tail _ h6 => cases h6

/-! ### Section 3: Part B — Exact-Q BBP Phase-Transition Algebra (`G10_BBP` Foundation) -/

/-- Theorem B1: Exact cleared-denominator BBP supercritical separation identity.
    For `gamma = s^2`, `theta * (lambda_out(theta, s^2) - lambda_+(s^2)) = (theta - s)^2`. -/
theorem bbp_supercritical_gap_identity (theta s : Int) :
    (1 + theta) * (theta + s * s) - theta * ((1 + s) * (1 + s)) = (theta - s) * (theta - s) := by
  have hL : (1 + theta) * (theta + s * s) = theta + s * s + theta * theta + theta * (s * s) := by
    rw [Int.add_mul, Int.one_mul, Int.mul_add]
    omega
  have hP : (1 + s) * (1 + s) = 1 + 2 * s + s * s := by
    have h := sq_add 1 s
    unfold sq at h
    rw [Int.one_mul, Int.mul_one] at h
    exact h
  have hM : theta * ((1 + s) * (1 + s)) = theta + 2 * (theta * s) + theta * (s * s) := by
    rw [hP, Int.mul_add, Int.mul_add, Int.mul_one]
    have h2 : theta * (2 * s) = 2 * (theta * s) := by ac_rfl
    rw [h2]
  have hR : (theta - s) * (theta - s) = theta * theta - 2 * (theta * s) + s * s := by
    have h := sq_sub theta s
    unfold sq at h
    have h2 : 2 * theta * s = 2 * (theta * s) := Int.mul_assoc 2 theta s
    rw [h2] at h
    exact h
  rw [hL, hM, hR]
  omega

theorem bbp_supercritical_gap_nonneg (theta s : Int) :
    0 ≤ (1 + theta) * (theta + s * s) - theta * ((1 + s) * (1 + s)) := by
  rw [bbp_supercritical_gap_identity]
  exact sq_nonneg (theta - s)

/-- Theorem B1b: Strict supercritical separation iff `theta != s` (cleared-denominator form). -/
theorem bbp_supercritical_gap_pos_iff (theta s : Int) :
    0 < (1 + theta) * (theta + s * s) - theta * ((1 + s) * (1 + s)) ↔ theta ≠ s := by
  rw [bbp_supercritical_gap_identity]
  have h := sq_pos_iff (theta - s)
  unfold sq at h
  rw [h]
  constructor
  · intro hne heq
    exact hne (by omega)
  · intro hne hsub
    exact hne (by omega)

/-- Theorem B1c: Subcritical sticking boundary — exact continuity at `theta = s = sqrt(gamma)`. -/
theorem bbp_subcritical_sticking_boundary (s : Int) :
    (1 + s) * (s + s * s) = s * ((1 + s) * (1 + s)) := by
  have h := bbp_supercritical_gap_identity s s
  have hz : (s - s) * (s - s) = 0 := by
    have : s - s = 0 := by omega
    rw [this]; rfl
  omega

/-- Theorem B2a: Exact cleared-denominator difference identity for `lambda_out(t2) - lambda_out(t1)`. -/
theorem bbp_monotone_difference_identity (t1 t2 s : Int) :
    t1 * ((1 + t2) * (t2 + s * s)) - t2 * ((1 + t1) * (t1 + s * s)) =
    (t2 - t1) * (t1 * t2 - s * s) := by
  have hexp : ∀ x : Int, (1 + x) * (x + s * s) = x + s * s + x * x + x * (s * s) := by
    intro x
    rw [Int.add_mul, Int.one_mul, Int.mul_add]
    omega
  rw [hexp t2, hexp t1]
  rw [Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have c1 : t1 * t2 = t2 * t1 := Int.mul_comm t1 t2
  have c2 : t1 * (t2 * t2) = t2 * (t1 * t2) := by ac_rfl
  have c3 : t2 * (t1 * t1) = t1 * (t1 * t2) := by ac_rfl
  have c4 : t1 * (t2 * (s * s)) = t2 * (t1 * (s * s)) := by ac_rfl
  rw [c2, c3, c4, ← c1]
  omega

/-- Theorem B2b: Strict monotonicity of BBP outlier on the supercritical branch `t2 > t1 >= s > 0`. -/
theorem bbp_monotone_supercritical (t1 t2 s : Int) (hs : 0 < s) (h1 : s ≤ t1) (h12 : t1 < t2) :
    t2 * ((1 + t1) * (t1 + s * s)) < t1 * ((1 + t2) * (t2 + s * s)) := by
  have hid := bbp_monotone_difference_identity t1 t2 s
  have ht1_pos : 0 < t1 := by omega
  have hmul1 : s * s ≤ t1 * s := mul_le_mul_of_nonneg_right' h1 (by omega)
  have hmul2 : t1 * s < t1 * t2 := mul_lt_mul_of_pos_left' (by omega) ht1_pos
  have hprod : 0 < (t2 - t1) * (t1 * t2 - s * s) := Int.mul_pos (by omega) (by omega)
  omega

/-- Theorem B2c: Exact derivative / overlap numerator factorization `theta^2 - s^2 = (theta - s)(theta + s)`. -/
theorem bbp_derivative_num_factor (theta s : Int) :
    theta * theta - s * s = (theta - s) * (theta + s) := by
  rw [Int.sub_mul, Int.mul_add, Int.mul_add]
  have h : s * theta = theta * s := Int.mul_comm s theta
  rw [h]
  omega

/-- Theorem B2d: Positive BBP sensitivity `d(lambda_out)/d(theta) > 0` iff `theta > s` (for `theta, s > 0`). -/
theorem bbp_derivative_num_pos_iff (theta s : Int) (ht : 0 < theta) (hs : 0 < s) :
    0 < theta * theta - s * s ↔ s < theta := by
  rw [bbp_derivative_num_factor]
  constructor
  · intro hpos
    by_cases h : s < theta
    · exact h
    · have hle : theta - s ≤ 0 := by omega
      have hmul : (theta - s) * (theta + s) ≤ 0 * (theta + s) :=
        mul_le_mul_of_nonneg_right' hle (by omega)
      rw [Int.zero_mul] at hmul
      omega
  · intro hlt
    exact Int.mul_pos (by omega) (by omega)

/-- Theorem B3a: Cleared rational BBP overlap positivity `1 - gamma / theta^2 > 0 <-> theta^2 > gamma`. -/
theorem bbp_overlap_pos_iff (theta gamma : Int) :
    0 < theta * theta - gamma ↔ gamma < theta * theta := by
  constructor
  · intro h; omega
  · intro h; omega

/-- Theorem B3b: Strict `(0, 1)` bounds on left singular-vector squared overlap `(theta^2 - s^2) / (theta * (theta + s^2))`. -/
theorem bbp_left_overlap_bounds (theta s : Int) (hs : 0 < s) (h : s < theta) :
    0 < theta * theta - s * s ∧ theta * theta - s * s < theta * (theta + s * s) := by
  have ht : 0 < theta := by omega
  constructor
  · exact (bbp_derivative_num_pos_iff theta s ht hs).mpr h
  · rw [Int.mul_add]
    have hss : 0 < s * s := Int.mul_pos hs hs
    have hts : 0 < theta * (s * s) := Int.mul_pos ht hss
    omega

/-- Theorem B3c: Strict `(0, 1)` bounds on right singular-vector squared overlap `(theta^2 - s^2) / (theta * (theta + 1))`. -/
theorem bbp_right_overlap_bounds (theta s : Int) (hs : 0 < s) (h : s < theta) :
    0 < theta * theta - s * s ∧ theta * theta - s * s < theta * (theta + 1) := by
  have ht : 0 < theta := by omega
  constructor
  · exact (bbp_derivative_num_pos_iff theta s ht hs).mpr h
  · rw [Int.mul_add, Int.mul_one]
    have hss : 0 < s * s := Int.mul_pos hs hs
    omega

/-- Theorem B3d: Exact cleared-denominator identity for left-overlap monotonicity. -/
theorem bbp_left_overlap_monotone_identity (t1 t2 g : Int) :
    (t2 * t2 - g) * (t1 * (t1 + g)) - (t1 * t1 - g) * (t2 * (t2 + g)) =
    g * (t2 - t1) * (t1 * t2 + t1 + t2 + g) := by
  rw [Int.sub_mul, Int.sub_mul, Int.mul_add, Int.mul_add]
  rw [Int.mul_add, Int.mul_add, Int.mul_add, Int.mul_add]
  rw [Int.mul_sub, Int.sub_mul]
  rw [Int.mul_add, Int.mul_add, Int.mul_add]
  rw [Int.mul_add, Int.mul_add, Int.mul_add]
  have e1 : (t2 * t2) * (t1 * t1) = (t1 * t1) * (t2 * t2) := Int.mul_comm _ _
  have e2 : (t2 * t2) * (t1 * g) = g * t2 * (t1 * t2) := by ac_rfl
  have e3 : (t1 * t1) * (t2 * g) = g * t1 * (t1 * t2) := by ac_rfl
  have e4 : g * (t1 * t1) = g * t1 * t1 := by ac_rfl
  have e5 : g * (t2 * t2) = g * t2 * t2 := by ac_rfl
  have e6 : g * (t1 * g) = g * t1 * g := by ac_rfl
  have e7 : g * (t2 * g) = g * t2 * g := by ac_rfl
  have e8 : g * t2 * t1 = g * t1 * t2 := by ac_rfl
  rw [e1, e2, e3, e4, e5, e6, e7, e8]
  omega

/-- Theorem B3e: Strict monotonicity of left BBP eigenvector overlap in `theta` for `t2 > t1 > 0`, `s > 0`. -/
theorem bbp_left_overlap_monotone (t1 t2 s : Int) (hs : 0 < s) (h1 : 0 < t1) (h12 : t1 < t2) :
    (t1 * t1 - s * s) * (t2 * (t2 + s * s)) < (t2 * t2 - s * s) * (t1 * (t1 + s * s)) := by
  have hid := bbp_left_overlap_monotone_identity t1 t2 (s * s)
  have hg : 0 < s * s := Int.mul_pos hs hs
  have ht2 : 0 < t2 := by omega
  have ht12 : 0 < t1 * t2 := Int.mul_pos h1 ht2
  have hpos1 : 0 < (s * s) * (t2 - t1) := Int.mul_pos hg (by omega)
  have hpos2 : 0 < (s * s) * (t2 - t1) * (t1 * t2 + t1 + t2 + s * s) :=
    Int.mul_pos hpos1 (by omega)
  omega

/-- Theorem B4a: Exact inverse BBP quadratic discriminant factorization
    `(rho - 1 - s^2)^2 - 4*s^2 = (rho - (1 + s)^2) * (rho - (1 - s)^2)`. -/
theorem bbp_inverse_discriminant_factor (rho s : Int) :
    (rho - 1 - s * s) * (rho - 1 - s * s) - 4 * (s * s) =
    (rho - (1 + s) * (1 + s)) * (rho - (1 - s) * (1 - s)) := by
  have hplus : (1 + s) * (1 + s) = 1 + 2 * s + s * s := by
    have h := sq_add 1 s
    unfold sq at h
    rw [Int.one_mul, Int.mul_one] at h
    exact h
  have hminus : (1 - s) * (1 - s) = 1 - 2 * s + s * s := by
    have h := sq_sub 1 s
    unfold sq at h
    rw [Int.one_mul, Int.mul_one] at h
    exact h
  rw [hplus, hminus]
  have hA : rho - (1 + 2 * s + s * s) = (rho - 1 - s * s) - 2 * s := by omega
  have hB : rho - (1 - 2 * s + s * s) = (rho - 1 - s * s) + 2 * s := by omega
  rw [hA, hB]
  have hdiff : ∀ X Y : Int, X * X - Y * Y = (X - Y) * (X + Y) := by
    intro X Y
    rw [Int.sub_mul, Int.mul_add, Int.mul_add]
    have hc : Y * X = X * Y := Int.mul_comm Y X
    rw [hc]
    omega
  have hc2 : (2 * s) * (2 * s) = 4 * (s * s) := by
    have h4 : (2 : Int) * 2 = 4 := rfl
    calc (2 * s) * (2 * s) = (2 * 2) * (s * s) := by ac_rfl
      _ = 4 * (s * s) := by rw [h4]
  rw [← hc2]
  exact hdiff (rho - 1 - s * s) (2 * s)

/-- Theorem B4b: Inverse BBP quadratic has strictly positive discriminant for all supercritical `rho > lambda_+(s^2)`. -/
theorem bbp_inverse_discriminant_pos_of_supercritical (rho s : Int) (hs : 0 < s)
    (hr : (1 + s) * (1 + s) < rho) :
    0 < (rho - 1 - s * s) * (rho - 1 - s * s) - 4 * (s * s) := by
  rw [bbp_inverse_discriminant_factor]
  have hgap : (1 - s) * (1 - s) < (1 + s) * (1 + s) := by
    have h1 := sq_add 1 s
    have h2 := sq_sub 1 s
    unfold sq at h1 h2
    rw [Int.one_mul, Int.mul_one] at h1 h2
    omega
  exact Int.mul_pos (by omega) (by omega)

/-! ### Section 3.1: Arbitrary-Rational (`Q_{>0}`) Cleared-Denominator BBP Theorems -/

/-- Theorem B5a: Exact rational (`theta = p/q`, `s = a/b`) BBP supercritical separation identity.
    Numerator of `lambda_out(p/q, a^2/b^2) - lambda_+(a^2/b^2)` equals `(p*b - a*q)^2`. -/
theorem bbp_rat_supercritical_gap_identity (p q a b : Int) :
    (q + p) * (p * (b * b) + q * (a * a)) - p * q * ((b + a) * (b + a)) =
    (p * b - a * q) * (p * b - a * q) := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  rw [Int.mul_add, Int.mul_add, Int.mul_add]
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have e1 : q * (p * (b * b)) = p * q * (b * b) := by ac_rfl
  have e2 : p * (q * (a * a)) = p * q * (a * a) := by ac_rfl
  have e3 : p * (p * (b * b)) = (p * b) * (p * b) := by ac_rfl
  have e4 : q * (q * (a * a)) = (a * q) * (a * q) := by ac_rfl
  have e5 : p * q * (b * a) = (p * b) * (a * q) := by ac_rfl
  have e6 : p * q * (a * b) = (p * b) * (a * q) := by ac_rfl
  have e7 : (a * q) * (p * b) = (p * b) * (a * q) := Int.mul_comm _ _
  rw [e1, e2, e3, e4, e5, e6, e7]
  omega

/-- Theorem B5b: Strict rational separation iff `p/q != a/b` (`p * b != a * q`). -/
theorem bbp_rat_supercritical_gap_pos_iff (p q a b : Int) :
    0 < (q + p) * (p * (b * b) + q * (a * a)) - p * q * ((b + a) * (b + a)) ↔ p * b ≠ a * q := by
  rw [bbp_rat_supercritical_gap_identity]
  have h := sq_pos_iff (p * b - a * q)
  unfold sq at h
  rw [h]
  constructor
  · intro hne heq
    exact hne (by omega)
  · intro hne hsub
    exact hne (by omega)

/-- Theorem B5c: Exact rational BBP overlap positivity `1 - (a/b)^2 / (p/q)^2 > 0 <-> a/b < p/q`. -/
theorem bbp_rat_overlap_pos_iff (p q a b : Int)
    (hp : 0 < p) (hq : 0 < q) (ha : 0 < a) (hb : 0 < b) :
    0 < (p * b) * (p * b) - (a * q) * (a * q) ↔ a * q < p * b := by
  have hpb : 0 < p * b := Int.mul_pos hp hb
  have haq : 0 < a * q := Int.mul_pos ha hq
  exact bbp_derivative_num_pos_iff (p * b) (a * q) hpb haq

/-- Theorem B5d: Exact cleared-denominator rational difference identity for `lambda_out(p2/q2) - lambda_out(p1/q1)`. -/
theorem bbp_rat_monotone_identity (p1 q1 p2 q2 a b : Int) :
    (p1 * q1) * ((q2 + p2) * (p2 * (b * b) + q2 * (a * a))) -
    (p2 * q2) * ((q1 + p1) * (p1 * (b * b) + q1 * (a * a))) =
    (p2 * q1 - p1 * q2) * ((p1 * p2) * (b * b) - (q1 * q2) * (a * a)) := by
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  rw [Int.add_mul, Int.mul_add, Int.mul_add]
  rw [Int.mul_add, Int.mul_add, Int.mul_add]
  rw [Int.mul_add, Int.mul_add, Int.mul_add]
  rw [Int.sub_mul, Int.mul_sub, Int.mul_sub]
  have c1 : (p1 * q1) * (q2 * (p2 * (b * b))) = (p2 * q2) * (q1 * (p1 * (b * b))) := by ac_rfl
  have c2 : (p1 * q1) * (p2 * (q2 * (a * a))) = (p2 * q2) * (p1 * (q1 * (a * a))) := by ac_rfl
  have m1 : (p1 * q1) * (p2 * (p2 * (b * b))) = (p2 * q1) * ((p1 * p2) * (b * b)) := by ac_rfl
  have m2 : (p1 * q1) * (q2 * (q2 * (a * a))) = (p1 * q2) * ((q1 * q2) * (a * a)) := by ac_rfl
  have m3 : (p2 * q2) * (p1 * (p1 * (b * b))) = (p1 * q2) * ((p1 * p2) * (b * b)) := by ac_rfl
  have m4 : (p2 * q2) * (q1 * (q1 * (a * a))) = (p2 * q1) * ((q1 * q2) * (a * a)) := by ac_rfl
  rw [c1, c2, m1, m2, m3, m4]
  omega

/-- Theorem B5e: Strict monotonicity of BBP outlier over arbitrary supercritical rationals `p2/q2 > p1/q1 >= a/b > 0`. -/
theorem bbp_rat_monotone_supercritical (p1 q1 p2 q2 a b : Int)
    (_hp1 : 0 < p1) (hq1 : 0 < q1) (hp2 : 0 < p2) (hq2 : 0 < q2) (ha : 0 < a) (hb : 0 < b)
    (hsup : a * q1 ≤ p1 * b) (hlt : p1 * q2 < p2 * q1) :
    (p2 * q2) * ((q1 + p1) * (p1 * (b * b) + q1 * (a * a))) <
    (p1 * q1) * ((q2 + p2) * (p2 * (b * b) + q2 * (a * a))) := by
  have hid := bbp_rat_monotone_identity p1 q1 p2 q2 a b
  have haq2_lt_p2b : a * q2 < p2 * b := by
    have hmul1 : (a * q1) * q2 ≤ (p1 * b) * q2 := mul_le_mul_of_nonneg_right' hsup (by omega)
    have hmul2 : (p1 * q2) * b < (p2 * q1) * b := mul_lt_mul_of_pos_right' hlt hb
    have r1 : (a * q1) * q2 = (a * q2) * q1 := by ac_rfl
    have r2 : (p1 * b) * q2 = (p1 * q2) * b := by ac_rfl
    have r3 : (p2 * q1) * b = (p2 * b) * q1 := by ac_rfl
    rw [r1, r2] at hmul1
    rw [r3] at hmul2
    have hcomb : (a * q2) * q1 < (p2 * b) * q1 := by omega
    by_cases hc : a * q2 < p2 * b
    · exact hc
    · have hle : p2 * b ≤ a * q2 := by omega
      have hbad : (p2 * b) * q1 ≤ (a * q2) * q1 := mul_le_mul_of_nonneg_right' hle (by omega)
      omega
  have h1 : (a * q1) * (a * q2) < (a * q1) * (p2 * b) :=
    mul_lt_mul_of_pos_left' haq2_lt_p2b (Int.mul_pos ha hq1)
  have h2 : (a * q1) * (p2 * b) ≤ (p1 * b) * (p2 * b) :=
    mul_le_mul_of_nonneg_right' hsup (Int.mul_nonneg (by omega) (by omega))
  have eqL : (a * q1) * (a * q2) = (q1 * q2) * (a * a) := by ac_rfl
  have eqR : (p1 * b) * (p2 * b) = (p1 * p2) * (b * b) := by ac_rfl
  rw [eqL] at h1
  rw [eqR] at h2
  have hprod : 0 < (p2 * q1 - p1 * q2) * ((p1 * p2) * (b * b) - (q1 * q2) * (a * a)) :=
    Int.mul_pos (by omega) (by omega)
  omega

/-- Theorem B5f: Exact noise-inflation supercritical outlier decay toward the bulk edge (`G10_BBP`
    overfitting law). At fixed saturated signal power `A > 0` and aspect ratio `gamma = (a/b)^2`,
    inflating memorization noise variance `v2 > v1 > 0` while remaining at or above the BBP threshold
    (`A / v2 >= a / b`, i.e. `theta >= s`) strictly lowers `lambda_out(A/v2, gamma) < lambda_out(A/v1, gamma)`
    toward the MP bulk edge `(1 + s)^2`. Exact boundary continuity at `theta = s` is proved in
    `bbp_subcritical_sticking_boundary`, and subcritical bulk sticking (`theta < s`, `lambda_1 = lambda_+`)
    is verified computationally across the exact-Q trajectory in `verify_p400.py`. -/
theorem bbp_noise_inflation_reabsorption (A v1 v2 a b : Int)
    (hA : 0 < A) (hv1 : 0 < v1) (hv12 : v1 < v2) (ha : 0 < a) (hb : 0 < b)
    (hsup : a * v2 ≤ A * b) :
    (A * v1) * ((v2 + A) * (A * (b * b) + v2 * (a * a))) <
    (A * v2) * ((v1 + A) * (A * (b * b) + v1 * (a * a))) := by
  have hv2 : 0 < v2 := by omega
  have hlt : A * v1 < A * v2 := mul_lt_mul_of_pos_left' hv12 hA
  exact bbp_rat_monotone_supercritical A v2 A v1 a b hA hv2 hA hv1 ha hb hsup hlt

end Spec
