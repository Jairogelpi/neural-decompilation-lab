import Theory.Qrnn
import Theory.OpenCheck
import Theory.General

/-!
# Open gates cost nothing, and which trained networks have a copy with a proof

`Cascade.mix` asks for gates under a number `ρ < 1`, and its bound has `1 / (1 - ρ)`: a network that remembers for long needs more digits, and one trained as usual had a bound of 96.
That factor is of the bound and not of the network. A sigmoid gate that is almost open also lets in almost nothing, and its error is a part of **what it lets in**:

  `|f - f'| ≤ (1 - f) (exp δ - 1)`, if what goes into the sigmoid moves by `δ` (`gate_near`).

So in `z' = f z + (1 - f) d` the new error is a mean of the old one and of a fixed one, with the same weights, and it never grows (`convex`). Nothing is asked of `f` but `0 ≤ f ≤ 1`.

* `convex`: each gate and drive can read **all** the old numbers, its own too, and what a chip rounds is inside. A network with gates that read their own memory, as a GRU, is of this form: `gru`.
* `sound_open`: what a yes of `checkOpen` means, for a quasi-recurrent network of letters.
* `every_copy`: any network with a closed bounded memory that forgets, trained in any way: all copies near enough are right for every stream, for ever.
* `every_windowed`: a network that reads a window of letters, as a transformer: all copies near enough are right for every window. Nothing else is asked.

These are about **copies**. That most networks have nothing shorter is in `Counting.lean`.
-/

open Real Finset

namespace Gates

open Cascade (Both)

/-- **The error of a gate is a part of what it lets in.** -/
theorem gate_near {a b δ : ℝ} (h : |a - b| ≤ δ) : |sigmoid a - sigmoid b| ≤ (1 - sigmoid a) * (exp δ - 1) := by
  have A := exp_pos a
  have B := exp_pos b
  obtain ⟨h1, h2⟩ := abs_le.1 h
  have D : 1 ≤ exp δ := Real.one_le_exp ((abs_nonneg _).trans h)
  have ab : exp a ≤ exp δ * exp b := by rw [← Real.exp_add]; exact Real.exp_le_exp.2 (by linarith)
  have ba : exp b ≤ exp δ * exp a := by rw [← Real.exp_add]; exact Real.exp_le_exp.2 (by linarith)
  have e : sigmoid a - sigmoid b = (1 + exp a)⁻¹ * ((exp a - exp b) / (1 + exp b)) := by
    have : sigmoid a - sigmoid b = (1 + exp b)⁻¹ - (1 + exp a)⁻¹ := by linarith [Qrnn.room a, Qrnn.room b]
    rw [this]; field_simp; ring
  rw [e, abs_mul, abs_of_pos (by positivity : 0 < (1 + exp a)⁻¹), Qrnn.room]
  refine mul_le_mul_of_nonneg_left ?_ (by positivity)
  rw [abs_div, abs_of_pos (by positivity : 0 < 1 + exp b), div_le_iff₀ (by positivity), abs_le]
  constructor
  · rcases le_total (exp a) (exp b) with c | c
    · nlinarith [mul_nonneg (sub_nonneg.2 D) (sub_nonneg.2 c)]
    · nlinarith [mul_nonneg (sub_nonneg.2 D) B.le]
  · nlinarith

/-- `z` goes as the gates say, and then it is rounded by `rnd`, that moves a number by `η` at most and does not take it out of [-1, 1]. -/
def Runs {X : Type*} (n : ℕ) (f d : Cascade.Part X) (rnd : ℕ → ℕ → ℝ → ℝ) (x : ℕ → X) (z s : ℕ → ℕ → ℝ) : Prop :=
  ∀ t, ∀ i < n, z (t + 1) i = rnd t i (f i (x t) (z (t + 1)) (s t) * s t i + (1 - f i (x t) (z (t + 1)) (s t)) * d i (x t) (z (t + 1)) (s t))

/-- **Open gates cost nothing.** The network is exact, the copy is rounded. `κ` is the error of the gate for each part that it lets in, `dd` that of the drive, `r` that of the rounding for
each part let in: only there does it matter how open a gate is, and with exact arithmetic `r = 0`. For every stream of every length, and after any changes of the memory within `E`. -/
theorem convex {X : Type*} {n : ℕ} {f d f' d' : Cascade.Part X} {E κ dd η r : ℕ → ℝ} {rnd : ℕ → ℕ → ℝ → ℝ}
    (part : ∀ i < n, ∀ x u v o p, Both E i u v → Both E n o p →
      (0 ≤ f i x u o ∧ f i x u o ≤ 1 ∧ 0 ≤ f' i x v p ∧ f' i x v p ≤ 1 ∧ |d i x u o| ≤ 1 ∧ |d' i x v p| ≤ 1) ∧
      |f i x u o - f' i x v p| ≤ (1 - f i x u o) * κ i ∧ |d i x u o - d' i x v p| ≤ dd i ∧ η i ≤ (1 - f i x u o) * r i)
    (round : ∀ t i v, |v| ≤ 1 → |rnd t i v - v| ≤ η i ∧ |rnd t i v| ≤ 1)
    (closes : ∀ i < n, dd i + 2 * κ i + r i ≤ E i)
    {x : ℕ → X} {z s z' s' : ℕ → ℕ → ℝ} (goes : Runs n f d (fun _ _ v => v) x z s) (goes' : Runs n f' d' rnd x z' s')
    (start : Both E n (z 0) (z' 0))
    (change : ∀ t, ∀ i < n, (s t i = z t i ∧ s' t i = z' t i) ∨ (|s t i - s' t i| ≤ E i ∧ |s t i| ≤ 1 ∧ |s' t i| ≤ 1)) :
    ∀ t, Both E n (z t) (z' t) := by
  intro t
  induction t with
  | zero => exact start
  | succ t ih =>
    have old : Both E n (s t) (s' t) := fun i hi => by
      rcases change t i hi with ⟨h, h'⟩ | h
      · rw [h, h']; exact ih i hi
      · exact h
    intro i
    induction i using Nat.strong_induction_on with
    | _ i up =>
      intro hi
      obtain ⟨e, b1, b2⟩ := old i hi
      obtain ⟨⟨g0, g1, g0', g1', h, h'⟩, A, B, C⟩ := part i hi (x t) _ _ _ _ (fun j hj => up j hj (hj.trans hi)) old
      have c := closes i hi
      have w := goes t i hi
      have w' := goes' t i hi
      set p := f i (x t) (z (t + 1)) (s t); set p' := f' i (x t) (z' (t + 1)) (s' t)
      set k := d i (x t) (z (t + 1)) (s t); set k' := d' i (x t) (z' (t + 1)) (s' t)
      have inside : ∀ {q a b : ℝ}, 0 ≤ q → q ≤ 1 → |a| ≤ 1 → |b| ≤ 1 → |q * a + (1 - q) * b| ≤ 1 := fun {q a b} q0 q1 ha hb => by
        have := Cascade.mix_box (f := q) (by rwa [abs_of_nonneg q0]) ha hb
        rwa [abs_of_nonneg q0] at this
      obtain ⟨R, R'⟩ := round t i _ (inside g0' g1' b2 h')
      rw [← w'] at R R'
      refine ⟨?_, by rw [w]; exact inside g0 g1 b1 h, R'⟩
      have q0 : 0 ≤ 1 - p := by linarith
      have split : z (t + 1) i - z' (t + 1) i =
          p * (s t i - s' t i) + (p - p') * (s' t i - k') + (1 - p) * (k - k') - (z' (t + 1) i - (p' * s' t i + (1 - p') * k')) := by rw [w]; ring
      have h1 : |p * (s t i - s' t i)| ≤ p * E i := by rw [abs_mul, abs_of_nonneg g0]; exact mul_le_mul_of_nonneg_left e g0
      have two : |s' t i - k'| ≤ 2 := (abs_sub _ _).trans (by linarith)
      have h2 : |(p - p') * (s' t i - k')| ≤ (1 - p) * κ i * 2 := by
        rw [abs_mul]; exact mul_le_mul A two (abs_nonneg _) ((abs_nonneg _).trans A)
      have h3 : |(1 - p) * (k - k')| ≤ (1 - p) * dd i := by rw [abs_mul, abs_of_nonneg q0]; exact mul_le_mul_of_nonneg_left B q0
      have h4 : (1 - p) * (dd i + 2 * κ i + r i) ≤ (1 - p) * E i := mul_le_mul_of_nonneg_left c q0
      rw [split]
      refine (abs_sub _ _).trans ?_
      have := abs_add_three (p * (s t i - s' t i)) ((p - p') * (s' t i - k')) ((1 - p) * (k - k'))
      nlinarith

/-! ## A GRU, as PyTorch makes it -/

/-- The gate, from what goes into it. -/
noncomputable def gruGate {X : Type*} (pz : ℕ → X → (ℕ → ℝ) → ℝ) : Cascade.Part X := fun i x _ o => sigmoid (pz i x o)
/-- The drive: `tanh (a x + reset * (c old))`. -/
noncomputable def gruDrive {X : Type*} (a : ℕ → X → ℝ) (pr c : ℕ → X → (ℕ → ℝ) → ℝ) : Cascade.Part X := fun i x _ o => tanh (a i x + sigmoid (pr i x o) * c i x o)

/-- **A GRU.** `δz, δr, δc, δa` say how far what goes into the gates and the drive moves when the memories are within `E` and the numbers of the copy are rounded; they are sums of
`|weight| E` and of what is rounded. If one inequality holds in each unit, the copy is right for every stream. How open a gate is does not appear. What can fail is the loop: each `E i` is on both sides,
so the weights between the units must be small enough. For a cascade there is no loop, and it can always be met. -/
theorem gru {X : Type*} {n : ℕ} {pz pr c pz' pr' c' : ℕ → X → (ℕ → ℝ) → ℝ} {a a' : ℕ → X → ℝ} {E δz δr δc δa C : ℕ → ℝ}
    (near : ∀ i < n, ∀ x o p, Both E n o p → |pz i x o - pz' i x p| ≤ δz i ∧ |pr i x o - pr' i x p| ≤ δr i ∧ |c i x o - c' i x p| ≤ δc i ∧ |c' i x p| ≤ C i ∧ |a i x - a' i x| ≤ δa i)
    (closes : ∀ i < n, δa i + δc i + δr i / 4 * C i + 2 * (exp (δz i) - 1) ≤ E i)
    {x : ℕ → X} {z s z' s' : ℕ → ℕ → ℝ} (goes : Runs n (gruGate pz) (gruDrive a pr c) (fun _ _ v => v) x z s)
    (goes' : Runs n (gruGate pz') (gruDrive a' pr' c') (fun _ _ v => v) x z' s') (start : Both E n (z 0) (z' 0))
    (change : ∀ t, ∀ i < n, (s t i = z t i ∧ s' t i = z' t i) ∨ (|s t i - s' t i| ≤ E i ∧ |s t i| ≤ 1 ∧ |s' t i| ≤ 1)) :
    ∀ t, Both E n (z t) (z' t) := by
  refine convex (κ := fun i => exp (δz i) - 1) (dd := fun i => δa i + δc i + δr i / 4 * C i) (η := fun _ => 0) (r := fun _ => 0) ?_ (fun t i v h => by simpa using h)
    (fun i hi => by simpa using closes i hi) goes goes' start change
  intro i hi x u v o p _ old
  obtain ⟨hz, hr, hc, hC, ha⟩ := near i hi x o p old
  refine ⟨⟨(sigmoid_pos _).le, (sigmoid_lt_one _).le, (sigmoid_pos _).le, (sigmoid_lt_one _).le, Qrnn.tanh_abs _, Qrnn.tanh_abs _⟩, gate_near hz, ?_, by simp⟩
  refine (Qrnn.tanh_lip _ _).trans ?_
  have split : a i x + sigmoid (pr i x o) * c i x o - (a' i x + sigmoid (pr' i x p) * c' i x p) =
      (a i x - a' i x) + sigmoid (pr i x o) * (c i x o - c' i x p) + (sigmoid (pr i x o) - sigmoid (pr' i x p)) * c' i x p := by ring
  rw [split]
  have h1 : |sigmoid (pr i x o) * (c i x o - c' i x p)| ≤ δc i := by
    rw [abs_mul]; exact (mul_le_of_le_one_left (abs_nonneg _) (Qrnn.sig_abs _)).trans hc
  have h2 : |(sigmoid (pr i x o) - sigmoid (pr' i x p)) * c' i x p| ≤ δr i / 4 * C i := by
    rw [abs_mul]; exact mul_le_mul ((Qrnn.sig_lip _ _).trans (by linarith)) hC (abs_nonneg _) (by linarith [(abs_nonneg _).trans hr])
  exact (abs_add_three _ _ _).trans (by linarith)

end Gates

/-! ## The network of letters -/

namespace Qrnn

variable (N P : Net) (E : Array ℚ) (eps : ℚ)

theorem kap_up {d : ℚ} (h0 : 0 ≤ d) (h1 : d ≤ 1) : exp (d : ℝ) - 1 ≤ (kap d : ℝ) := by
  have a0 : (0 : ℝ) ≤ d := by exact_mod_cast h0
  have a1 : (d : ℝ) ≤ 1 := by exact_mod_cast h1
  have := (abs_le.1 (Real.abs_exp_sub_one_sub_id_le (x := (d : ℝ)) (by rwa [abs_of_nonneg a0]))).2
  unfold kap; push_cast; nlinarith

/-- **What a yes of `checkOpen` means.** The same as `sound`, and nothing depends on how open the gates are. -/
theorem sound_open (h : checkOpen N P E eps = true) {x : ℕ → In N.K} {z s z' s' : ℕ → ℕ → ℝ}
    (goes : Gates.Runs (2 * N.m) (gate N N.K) (drive N N.K) (fun _ _ v => v) x z s)
    (goes' : Gates.Runs (2 * N.m) (gate P N.K) (drive P N.K) (fun _ _ v => v) x z' s')
    (start : Cascade.Both (Er E) (2 * N.m) (z 0) (z' 0))
    (change : ∀ t, ∀ i < 2 * N.m, (s t i = z t i ∧ s' t i = z' t i) ∨ (|s t i - s' t i| ≤ Er E i ∧ |s t i| ≤ 1 ∧ |s' t i| ≤ 1)) :
    ∀ t, ∀ c < N.K, |logit N (z t) c - logit P (z' t) c| ≤ eps := by
  simp only [checkOpen, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨-, hm⟩, hE⟩, h1⟩, h2⟩, hO⟩ := h
  let κ : ℕ → ℝ := fun i => if i < N.m then (kap (d1 N P (N.m + i)) : ℝ) else (kap (d2 N P E (N.m + (i - N.m))) : ℝ)
  let dd : ℕ → ℝ := fun i => if i < N.m then (d1 N P i : ℝ) else (d2 N P E (i - N.m) : ℝ)
  have box : ∀ (Q : Net) i y u o, 0 ≤ gate Q N.K i y u o ∧ gate Q N.K i y u o ≤ 1 ∧ |drive Q N.K i y u o| ≤ 1 := by
    intro Q i y u o
    unfold gate drive
    split_ifs <;> exact ⟨(sigmoid_pos _).le, (sigmoid_lt_one _).le, tanh_abs _⟩
  have both := Gates.convex (κ := κ) (dd := dd) (η := fun _ => 0) (r := fun _ => 0) (E := Er E) (n := 2 * N.m) ?_ (fun t i v h => by simpa using h) ?_ goes goes' start change
  · intro t c hc
    have bt := both t
    have hd := dot_near (n := 2 * N.m) (fun j => N.WO c j) (fun j => P.WO c j) (fun j hj => ⟨(bt j hj).1, (bt j hj).2.1⟩)
    have : ((dO N P E c : ℚ) : ℝ) ≤ eps := by exact_mod_cast hO c hc
    unfold dO Er at *
    push_cast [tot_eq] at this
    unfold logit
    rw [← hm]
    calc _ = |(∑ j ∈ range (2 * N.m), (N.WO c j : ℝ) * z t j - ∑ j ∈ range (2 * N.m), (P.WO c j : ℝ) * z' t j) + ((N.BO c : ℝ) - P.BO c)| := by ring_nf
      _ ≤ _ := (abs_add_le _ _).trans (by linarith)
  · intro i hi y u v o p hu ho
    refine ⟨⟨(box N i y u o).1, (box N i y u o).2.1, (box P i y v p).1, (box P i y v p).2.1, (box N i y u o).2.2, (box P i y v p).2.2⟩, ?_, ?_, by simp⟩
    · by_cases l : i < N.m
      · have near : |((pre1 N N.K (N.m + i) y : ℚ) : ℝ) - (pre1 P N.K (N.m + i) y : ℚ)| ≤ d1 N P (N.m + i) := by exact_mod_cast pre1_near N P N.K rfl (N.m + i) y
        rw [show gate N N.K i y u o = sigmoid (pre1 N N.K (N.m + i) y) from ite_eq_left l,
          show gate P N.K i y v p = sigmoid (pre1 P N.K (N.m + i) y) by rw [hm]; exact ite_eq_left (hm ▸ l),
          show κ i = kap (d1 N P (N.m + i)) from ite_eq_left l]
        exact (Gates.gate_near near).trans (mul_le_mul_of_nonneg_left (kap_up (d1_nonneg N P _) (h1 i l).1) (by linarith [sigmoid_lt_one ((pre1 N N.K (N.m + i) y : ℚ) : ℝ)]))
      · have hu' : ∀ j < N.m, |u j - v j| ≤ Er E j ∧ |u j| ≤ 1 := fun j hj => ⟨(hu j (by omega)).1, (hu j (by omega)).2.1⟩
        have ho' : ∀ j < N.m, |o j - p j| ≤ Er E j ∧ |o j| ≤ 1 := fun j hj => ⟨(ho j (by omega)).1, (ho j (by omega)).2.1⟩
        rw [show gate N N.K i y u o = sigmoid (pre2 N (N.m + (i - N.m)) u o) from ite_eq_right l,
          show gate P N.K i y v p = sigmoid (pre2 P (N.m + (i - N.m)) v p) by rw [hm]; exact ite_eq_right (hm ▸ l),
          show κ i = kap (d2 N P E (N.m + (i - N.m))) from ite_eq_right l]
        exact (Gates.gate_near (pre2_near N P E hm _ hu' ho')).trans (mul_le_mul_of_nonneg_left (kap_up (d2_nonneg N P E hE _) (h2 (i - N.m) (by omega)).1)
          (by linarith [sigmoid_lt_one (pre2 N (N.m + (i - N.m)) u o)]))
    · by_cases l : i < N.m
      · rw [show drive N N.K i y u o = tanh (pre1 N N.K i y) from ite_eq_left l, show drive P N.K i y v p = tanh (pre1 P N.K i y) from ite_eq_left (hm ▸ l),
          show dd i = d1 N P i from ite_eq_left l]
        exact (tanh_lip _ _).trans (by exact_mod_cast pre1_near N P N.K rfl i y)
      · have hu' : ∀ j < N.m, |u j - v j| ≤ Er E j ∧ |u j| ≤ 1 := fun j hj => ⟨(hu j (by omega)).1, (hu j (by omega)).2.1⟩
        have ho' : ∀ j < N.m, |o j - p j| ≤ Er E j ∧ |o j| ≤ 1 := fun j hj => ⟨(ho j (by omega)).1, (ho j (by omega)).2.1⟩
        rw [show drive N N.K i y u o = tanh (pre2 N (i - N.m) u o) from ite_eq_right l, show drive P N.K i y v p = tanh (pre2 P (i - N.m) v p) by rw [hm]; exact ite_eq_right (hm ▸ l),
          show dd i = d2 N P E (i - N.m) from ite_eq_right l]
        exact (tanh_lip _ _).trans (pre2_near N P E hm (i - N.m) hu' ho')
  · intro i hi
    by_cases l : i < N.m
    · rw [show κ i = kap (d1 N P (N.m + i)) from ite_eq_left l, show dd i = d1 N P i from ite_eq_left l]
      have := (h1 i l).2
      have : ((d1 N P i + 2 * kap (d1 N P (N.m + i)) : ℚ) : ℝ) ≤ Ev E i := by exact_mod_cast this
      push_cast at this; unfold Er; linarith
    · rw [show κ i = kap (d2 N P E (N.m + (i - N.m))) from ite_eq_right l, show dd i = d2 N P E (i - N.m) from ite_eq_right l]
      have := (h2 (i - N.m) (by omega)).2
      rw [show N.m + (i - N.m) = i by omega] at this ⊢
      have : ((d2 N P E (i - N.m) + 2 * kap (d2 N P E i) : ℚ) : ℝ) ≤ Ev E i := by exact_mod_cast this
      push_cast at this; unfold Er; linarith

end Qrnn

/-! ## Any network that forgets, and any network with a window -/

namespace Decompile

section Copy

variable {H X : Type*} [MetricSpace H] [CompactSpace H] [MetricSpace X] [CompactSpace X] {F : H → X → H}

/-- A step a little moved, up to `k` times: the memory is a little moved. -/
theorem near_steps (hF : Continuous fun p : H × X => F p.1 p.2) (k : ℕ) {δ : ℝ} (hδ : 0 < δ) :
    ∃ η > 0, ∀ F' : H → X → H, (∀ h x, dist (F h x) (F' h x) < η) → ∀ (v : List X) (h : H), v.length ≤ k → dist (run F h v) (run F' h v) < δ := by
  induction k generalizing δ with
  | zero => exact ⟨1, one_pos, fun F' _ v h hv => by simpa [List.length_eq_zero_iff.1 (Nat.le_zero.1 hv), run] using hδ⟩
  | succ k ih =>
    obtain ⟨δ', h', u⟩ := Metric.uniformContinuous_iff.1 (CompactSpace.uniformContinuous_of_continuous hF) (δ / 2) (half_pos hδ)
    obtain ⟨η, h1, n⟩ := ih h'
    refine ⟨min η (δ / 2), lt_min h1 (half_pos hδ), fun F' near v h hv => ?_⟩
    match v with
    | [] => simpa [run] using hδ
    | x :: v =>
      have a : dist (run F h v) (run F' h v) < δ' := n F' (fun h x => (near h x).trans_le (min_le_left _ _)) v h (by simpa using hv)
      have b : dist (F (run F h v) x) (F (run F' h v) x) < δ / 2 := u (a := (run F h v, x)) (b := (run F' h v, x)) (by rw [Prod.dist_eq]; exact max_lt a (by simpa using h'))
      have c := (near (run F' h v) x).trans_le (min_le_right _ _)
      calc dist (run F h (x :: v)) (run F' h (x :: v)) ≤ dist (F (run F h v) x) (F (run F' h v) x) + dist (F (run F' h v) x) (F' (run F' h v) x) := dist_triangle _ _ _
        _ < δ := by linarith

/-- **Any network that forgets has a copy with few digits, right for ever.** Trained in any way, with gates that read their own memory or not: a GRU, or an LSTM whose cell stays bounded.
All steps and answers near enough are within `ε` for every stream of every length, and again `k` inputs after the memory of one or both is changed for any other. -/
theorem every_copy (hF : Continuous fun p : H × X => F p.1 p.2) (forgets : Forgets F) {o : H → ℝ} (ho : Continuous o) {ε : ℝ} (hε : 0 < ε) :
    ∃ η > 0, ∃ k, ∀ (F' : H → X → H) (o' : H → ℝ), (∀ h x, dist (F h x) (F' h x) < η) → (∀ h, |o h - o' h| < η) →
      (∀ (h : H) (w : List X), |o (w.foldl F h) - o' (w.foldl F' h)| < ε) ∧
      ∀ (h h' : H) (w : List X), k ≤ w.length → |o (w.foldl F h) - o' (w.foldl F' h')| < ε := by
  obtain ⟨δ, hδ, u⟩ := Metric.uniformContinuous_iff.1 (CompactSpace.uniformContinuous_of_continuous ho) (ε / 2) (half_pos hε)
  obtain ⟨k, win⟩ := forgets.window hF (half_pos hδ)
  obtain ⟨η, hη, st⟩ := near_steps hF k (half_pos hδ)
  refine ⟨min η (ε / 2), lt_min hη (half_pos hε), k, fun F' o' near no => ?_⟩
  have step := st F' fun h x => (near h x).trans_le (min_le_left _ _)
  have out : ∀ a b : H, dist a b < δ → |o a - o' b| < ε := fun a b d => by
    have h1 : |o a - o b| < ε / 2 := by simpa [Real.dist_eq] using u d
    have h2 := (no b).trans_le (min_le_right _ _)
    calc _ ≤ |o a - o b| + |o b - o' b| := abs_sub_le _ _ _
      _ < ε := by linarith
  have far : ∀ (h h' : H) (w : List X), k ≤ w.length → |o (w.foldl F h) - o' (w.foldl F' h')| < ε := fun h h' w hw => by
    refine out _ _ ?_
    rw [foldl_eq_run, foldl_eq_run, ← List.take_append_drop k w.reverse, run_append, run_append]
    have l : (w.reverse.take k).length = k := by simpa using hw
    calc _ ≤ _ := dist_triangle _ (run F (run F' h' (w.reverse.drop k)) (w.reverse.take k)) _
      _ < δ / 2 + δ / 2 := add_lt_add (win _ _ _ l) (step _ _ l.le)
      _ = δ := add_halves δ
  refine ⟨fun h w => ?_, far⟩
  rcases le_total k w.length with c | c
  · exact far h h w c
  · refine out _ _ ?_
    rw [foldl_eq_run, foldl_eq_run]
    exact (step _ _ (by simpa using c)).trans (half_lt_self hδ)

end Copy

/-- **Any network with a window**, as a transformer: `X` are the windows, finitely many, and `W` the numbers of the network. All copies near enough are right for every window. It is only continuity.
What is worth something is that it can be checked with one look at each number: a network without memory is a cascade with all its gates at 0 (`Cascade.cascade`). -/
theorem every_windowed {W X : Type*} [PseudoMetricSpace W] [Finite X] {out : W → X → ℝ} (cont : ∀ x, Continuous fun w => out w x) (w : W) {ε : ℝ} (hε : 0 < ε) :
    ∃ δ > 0, ∀ w', dist w' w < δ → ∀ x, |out w' x - out w x| < ε := by
  have : ∀ᶠ w' in nhds w, ∀ x, |out w' x - out w x| < ε := Filter.eventually_all.2 fun x => by
    simpa [Real.dist_eq] using Metric.tendsto_nhds.1 ((cont x).tendsto w) ε hε
  obtain ⟨δ, h, k⟩ := Metric.eventually_nhds_iff.1 this
  exact ⟨δ, h, fun w' d => k d⟩

end Decompile

#print axioms Gates.gate_near
#print axioms Gates.convex
#print axioms Gates.gru
#print axioms Qrnn.sound_open
#print axioms Decompile.every_copy
#print axioms Decompile.every_windowed
