import Theory.QrnnCheck
import Theory.Cascade
import Mathlib.Analysis.SpecialFunctions.Sigmoid
import Mathlib.Analysis.Complex.ExponentialBounds
import Mathlib.Tactic

/-!
# A quasi-recurrent network of letters, checked by a program

Two layers of `m` units. A unit of the first layer reads the letter now and the one before; one of the second, the new and the old numbers of the first.
Its gate `f = sigmoid` and its drive `tanh` of a weighted sum; `z' = f z + (1 - f) tanh`. The answer is a weighted sum of all the units: the logits.

`sound`: if `check` says yes, then for **every** text of every length, and after any changes in the memory that keep each pair of numbers within `E`,
every logit of the program is within `eps` of that of the network. So on any text the program loses at most `2 eps` nats more at each letter.
-/

open Real Finset

namespace Qrnn

/-! ## Sums and largest values -/

theorem tot_eq (f : ℕ → ℚ) (n : ℕ) : ((tot f n : ℚ) : ℝ) = ∑ j ∈ range n, (f j : ℝ) := by
  induction n with
  | zero => simp [tot]
  | succ n ih => rw [tot, sum_range_succ, ← ih]; push_cast; ring

theorem mx_nonneg (f : ℕ → ℚ) (n : ℕ) : 0 ≤ mx f n := by
  induction n with
  | zero => simp [mx]
  | succ n ih => exact le_max_of_le_left ih

theorem le_mx (f : ℕ → ℚ) {i n : ℕ} (h : i < n) : f i ≤ mx f n := by
  induction n with
  | zero => omega
  | succ n ih =>
    rcases Nat.lt_succ_iff_lt_or_eq.1 h with h | h
    · exact le_max_of_le_left (ih h)
    · subst h; exact le_max_right _ _

theorem tot_nonneg {f : ℕ → ℚ} (h : ∀ j, 0 ≤ f j) (n : ℕ) : 0 ≤ tot f n := by
  induction n with
  | zero => simp [tot]
  | succ n ih => exact add_nonneg ih (h n)

/-! ## The functions -/

theorem sig_lip (a b : ℝ) : |sigmoid a - sigmoid b| ≤ |a - b| / 4 := by
  have h := Convex.norm_image_sub_le_of_norm_deriv_le (f := sigmoid) (s := Set.univ) (C := 1 / 4)
    (fun x _ => differentiableAt_sigmoid) (fun x _ => ?_) convex_univ (Set.mem_univ b) (Set.mem_univ a)
  · simp only [Real.norm_eq_abs] at h; linarith
  · rw [deriv_sigmoid, Real.norm_eq_abs]
    have h0 := sigmoid_pos x; have h1 := sigmoid_lt_one x
    rw [abs_of_nonneg (by nlinarith)]; nlinarith [sq_nonneg (sigmoid x - 1 / 2)]

theorem sig_abs (a : ℝ) : |sigmoid a| ≤ 1 := by rw [abs_of_pos (sigmoid_pos a)]; exact (sigmoid_lt_one a).le

theorem tanh_eq (x : ℝ) : tanh x = 2 * sigmoid (2 * x) - 1 := by
  rw [Real.tanh_eq_sinh_div_cosh, Real.sinh_eq, Real.cosh_eq, sigmoid_def]
  have hp := Real.exp_pos x
  have h1 : exp (-x) = (exp x)⁻¹ := Real.exp_neg x
  have h2 : exp (-(2 * x)) = ((exp x) ^ 2)⁻¹ := by rw [Real.exp_neg, show 2 * x = x + x by ring, Real.exp_add]; ring
  rw [h1, h2]
  field_simp
  ring

theorem tanh_lip (a b : ℝ) : |tanh a - tanh b| ≤ |a - b| := by
  rw [tanh_eq, tanh_eq]
  have := sig_lip (2 * a) (2 * b)
  rw [show 2 * sigmoid (2 * a) - 1 - (2 * sigmoid (2 * b) - 1) = 2 * (sigmoid (2 * a) - sigmoid (2 * b)) by ring, abs_mul,
    show 2 * a - 2 * b = 2 * (a - b) by ring, abs_mul] at *
  norm_num at *; linarith

theorem tanh_abs (a : ℝ) : |tanh a| ≤ 1 := (Real.abs_tanh_lt_one a).le

theorem exp_up (M : ℚ) : exp (M : ℝ) ≤ (up M : ℝ) := by
  unfold up
  split_ifs with h
  · simp only [Rat.cast_one]; exact Real.exp_le_one_iff.2 (by exact_mod_cast h)
  · have c : (M : ℝ) ≤ ((⌈M⌉₊ : ℕ) : ℝ) := by exact_mod_cast Nat.le_ceil M
    have e : exp 1 ≤ (e9 : ℝ) := by
      have := Real.exp_one_lt_d9; unfold e9; push_cast; norm_num at this ⊢; linarith
    calc exp (M : ℝ) ≤ exp ((⌈M⌉₊ : ℕ) : ℝ) := Real.exp_le_exp.2 c
      _ = exp 1 ^ ⌈M⌉₊ := by rw [← Real.exp_natCast_mul, mul_one]
      _ ≤ (e9 : ℝ) ^ ⌈M⌉₊ := pow_le_pow_left₀ (Real.exp_pos 1).le e _
      _ = _ := by push_cast; ring

/-- What `1 - gate` is at its largest. -/
theorem room (M : ℝ) : 1 - sigmoid M = (1 + exp M)⁻¹ := by rw [← sigmoid_neg, sigmoid_def, neg_neg]

/-! ## Weighted sums -/

theorem dot_near {n : ℕ} (a b : ℕ → ℚ) {u v e : ℕ → ℝ} (h : ∀ j < n, |u j - v j| ≤ e j ∧ |u j| ≤ 1) :
    |∑ j ∈ range n, (a j : ℝ) * u j - ∑ j ∈ range n, (b j : ℝ) * v j| ≤ ∑ j ∈ range n, |(b j : ℝ)| * e j + ∑ j ∈ range n, |(a j : ℝ) - b j| := by
  rw [← sum_sub_distrib, ← sum_add_distrib]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j hj => ?_)
  obtain ⟨h1, h2⟩ := h j (mem_range.1 hj)
  rw [show (a j : ℝ) * u j - b j * v j = b j * (u j - v j) + (a j - b j) * u j by ring]
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [abs_mul]; exact mul_le_mul_of_nonneg_left h1 (abs_nonneg _)
  · rw [abs_mul]; exact mul_le_of_le_one_right (abs_nonneg _) h2

theorem dot_le {n : ℕ} (a : ℕ → ℚ) {u : ℕ → ℝ} (h : ∀ j < n, |u j| ≤ 1) :
    ∑ j ∈ range n, (a j : ℝ) * u j ≤ ∑ j ∈ range n, |(a j : ℝ)| := by
  refine sum_le_sum fun j hj => (le_abs_self _).trans ?_
  rw [abs_mul]; exact mul_le_of_le_one_right (abs_nonneg _) (h j (mem_range.1 hj))

/-! ## The network as a cascade -/

/-- An input: the letter now, and the one before (none at the start). -/
abbrev In (K : ℕ) := Fin K × Option (Fin K)

variable (N P : Net) (E : Array ℚ) (eps : ℚ)

def pre1 (Q : Net) (K : ℕ) (r : ℕ) (x : In K) : ℚ := Q.W1 r x.1 + (x.2.map fun c => Q.W1 r (K + c)).getD 0 + Q.B1 r
noncomputable def pre2 (Q : Net) (r : ℕ) (u o : ℕ → ℝ) : ℝ :=
  ∑ j ∈ range Q.m, (Q.W2 r j : ℝ) * u j + ∑ j ∈ range Q.m, (Q.W2 r (Q.m + j) : ℝ) * o j + Q.B2 r

/-- The gate of unit `i`: units `0 … m-1` are the first layer, `m … 2m-1` the second. -/
noncomputable def gate (Q : Net) (K : ℕ) : Cascade.Part (In K) := fun i x u o =>
  if i < Q.m then sigmoid (pre1 Q K (Q.m + i) x) else sigmoid (pre2 Q (Q.m + (i - Q.m)) u o)
noncomputable def drive (Q : Net) (K : ℕ) : Cascade.Part (In K) := fun i x u o =>
  if i < Q.m then tanh (pre1 Q K i x) else tanh (pre2 Q (i - Q.m) u o)
/-- Logit `c`. -/
noncomputable def logit (Q : Net) (z : ℕ → ℝ) (c : ℕ) : ℝ := ∑ j ∈ range (2 * Q.m), (Q.WO c j : ℝ) * z j + Q.BO c

def Er (i : ℕ) : ℝ := (Ev E i : ℝ)

/-- What `check` says, in words. -/
theorem checked (h : check N P E eps = true) :
    N.K = P.K ∧ N.m = P.m ∧ (∀ i < 2 * N.m, 0 ≤ Ev E i) ∧
    (∀ k < N.m, d1 N P k + d1 N P (N.m + k) / 2 * (1 + up (M1 N (N.m + k))) ≤ Ev E k) ∧
    (∀ k < N.m, d2 N P E k + d2 N P E (N.m + k) / 2 * (1 + up (M2 N (N.m + k))) ≤ Ev E (N.m + k)) ∧
    (∀ c < N.K, dO N P E c ≤ eps) := by
  simp only [check, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨a, b⟩, c⟩, d⟩, e⟩, f⟩ := h
  exact ⟨a, b, c, d, e, f⟩

theorem pre1_near (K : ℕ) (hK : K = N.K) (r : ℕ) (x : In K) : |pre1 N K r x - pre1 P K r x| ≤ d1 N P r := by
  subst hK
  unfold pre1 d1
  have a := le_mx (fun c => |N.W1 r c - P.W1 r c|) x.1.isLt
  have b : |(x.2.map fun c => N.W1 r (N.K + c)).getD 0 - (x.2.map fun c => P.W1 r (N.K + c)).getD 0|
      ≤ mx (fun c => |N.W1 r (N.K + c) - P.W1 r (N.K + c)|) N.K := by
    rcases x.2 with _ | c
    · simpa using mx_nonneg _ _
    · simpa using le_mx (fun c => |N.W1 r (N.K + c) - P.W1 r (N.K + c)|) c.isLt
  calc _ = |(N.W1 r x.1 - P.W1 r x.1) + ((x.2.map fun c => N.W1 r (N.K + c)).getD 0 - (x.2.map fun c => P.W1 r (N.K + c)).getD 0)
        + (N.B1 r - P.B1 r)| := by ring_nf
    _ ≤ _ := (abs_add_three _ _ _).trans (by linarith)

theorem pre1_le (K : ℕ) (hK : K = N.K) (r : ℕ) (x : In K) : pre1 N K r x ≤ M1 N r := by
  subst hK
  unfold pre1 M1
  have a := le_mx (fun c => N.W1 r c) x.1.isLt
  have b : (x.2.map fun c => N.W1 r (N.K + c)).getD 0 ≤ mx (fun c => N.W1 r (N.K + c)) N.K := by
    rcases x.2 with _ | c
    · simpa using mx_nonneg _ _
    · simpa using le_mx (fun c => N.W1 r (N.K + c)) c.isLt
  linarith

theorem pre2_near (hm : N.m = P.m) (r : ℕ) {u v o p : ℕ → ℝ} (hu : ∀ j < N.m, |u j - v j| ≤ Er E j ∧ |u j| ≤ 1)
    (ho : ∀ j < N.m, |o j - p j| ≤ Er E j ∧ |o j| ≤ 1) : |pre2 N r u o - pre2 P r v p| ≤ d2 N P E r := by
  unfold pre2 d2 Er at *
  rw [← hm]
  have h1 := dot_near (fun j => N.W2 r j) (fun j => P.W2 r j) hu
  have h2 := dot_near (fun j => N.W2 r (N.m + j)) (fun j => P.W2 r (N.m + j)) ho
  push_cast [tot_eq]
  calc _ = |(∑ j ∈ range N.m, (N.W2 r j : ℝ) * u j - ∑ j ∈ range N.m, (P.W2 r j : ℝ) * v j)
        + (∑ j ∈ range N.m, (N.W2 r (N.m + j) : ℝ) * o j - ∑ j ∈ range N.m, (P.W2 r (N.m + j) : ℝ) * p j) + ((N.B2 r : ℝ) - P.B2 r)| := by ring_nf
    _ ≤ _ := (abs_add_three _ _ _).trans (by linarith)

theorem pre2_le (r : ℕ) {u o : ℕ → ℝ} (hu : ∀ j < N.m, |u j| ≤ 1) (ho : ∀ j < N.m, |o j| ≤ 1) : pre2 N r u o ≤ M2 N r := by
  unfold pre2 M2
  have h1 := dot_le (fun j => N.W2 r j) hu
  have h2 := dot_le (fun j => N.W2 r (N.m + j)) ho
  push_cast [tot_eq]; linarith

theorem d1_nonneg (r : ℕ) : 0 ≤ d1 N P r := by
  unfold d1; have := mx_nonneg (fun c => |N.W1 r c - P.W1 r c|) N.K
  have := mx_nonneg (fun c => |N.W1 r (N.K + c) - P.W1 r (N.K + c)|) N.K; have := abs_nonneg (N.B1 r - P.B1 r); linarith

theorem d2_nonneg (hE : ∀ i < 2 * N.m, 0 ≤ Ev E i) (r : ℕ) : 0 ≤ d2 N P E r := by
  unfold d2
  have t : ∀ g : ℕ → ℚ, (∀ j < N.m, 0 ≤ g j) → 0 ≤ tot g N.m := by
    intro g hg
    have : ∀ k ≤ N.m, 0 ≤ tot g k := by
      intro k hk
      induction k with
      | zero => simp [tot]
      | succ k ih => exact add_nonneg (ih (by omega)) (hg k (by omega))
    exact this _ le_rfl
  have := t _ fun j hj => mul_nonneg (abs_nonneg (P.W2 r j)) (hE j (by omega))
  have := t _ fun j hj => mul_nonneg (abs_nonneg (P.W2 r (N.m + j))) (hE j (by omega))
  have := t (fun j => |N.W2 r j - P.W2 r j|) fun j _ => abs_nonneg _
  have := t (fun j => |N.W2 r (N.m + j) - P.W2 r (N.m + j)|) fun j _ => abs_nonneg _
  have := abs_nonneg (N.B2 r - P.B2 r); linarith

/-- One unit closes: the gate is at most `sigmoid M`, and `dd + 2 df / (1 - ρ) ≤ E`. -/
theorem closes_one {dd df : ℚ} {M e : ℚ} (h0 : 0 ≤ df) (h : dd + df / 2 * (1 + up M) ≤ e) :
    (dd : ℝ) + 2 * ((df : ℝ) / 4) / (1 - sigmoid M) ≤ e := by
  rw [room, div_inv_eq_mul]
  have u := exp_up M
  have : (df : ℝ) / 2 * (1 + exp M) ≤ df / 2 * (1 + up M) := mul_le_mul_of_nonneg_left (by linarith) (by positivity)
  have : ((dd + df / 2 * (1 + up M) : ℚ) : ℝ) ≤ e := by exact_mod_cast h
  push_cast at this; linarith

/-- **What a yes means.** For every text, and after any changes of the memory that keep each pair within `E`, every logit of the program is within `eps`. -/
theorem sound (h : check N P E eps = true) {x : ℕ → In N.K} {z s z' s' : ℕ → ℕ → ℝ}
    (goes : Cascade.Mixes (2 * N.m) (gate N N.K) (drive N N.K) x z s) (goes' : Cascade.Mixes (2 * N.m) (gate P N.K) (drive P N.K) x z' s')
    (start : Cascade.Both (Er E) (2 * N.m) (z 0) (z' 0))
    (change : ∀ t, ∀ i < 2 * N.m, (s t i = z t i ∧ s' t i = z' t i) ∨ (|s t i - s' t i| ≤ Er E i ∧ |s t i| ≤ 1 ∧ |s' t i| ≤ 1)) :
    ∀ t, ∀ c < N.K, |logit N (z t) c - logit P (z' t) c| ≤ eps := by
  obtain ⟨hK, hm, hE, h1, h2, hO⟩ := checked N P E eps h
  let ρ : ℕ → ℝ := fun i => if i < N.m then sigmoid (M1 N (N.m + i)) else sigmoid (M2 N (N.m + (i - N.m)))
  let df : ℕ → ℝ := fun i => if i < N.m then (d1 N P (N.m + i) : ℝ) / 4 else (d2 N P E (N.m + (i - N.m)) : ℝ) / 4
  let dd : ℕ → ℝ := fun i => if i < N.m then (d1 N P i : ℝ) else (d2 N P E (i - N.m) : ℝ)
  have part : ∀ i < 2 * N.m, ∀ x u v o p, Cascade.Both (Er E) i u v → Cascade.Both (Er E) i o p →
      |gate N N.K i x u o| ≤ ρ i ∧ |gate P N.K i x v p| ≤ 1 ∧ |drive N N.K i x u o| ≤ 1 ∧ |drive P N.K i x v p| ≤ 1 ∧
      |gate N N.K i x u o - gate P N.K i x v p| ≤ df i ∧ |drive N N.K i x u o - drive P N.K i x v p| ≤ dd i := by
    intro i hi x u v o p hu ho
    by_cases l : i < N.m
    · have l' : i < P.m := hm ▸ l
      rw [show gate N N.K i x u o = sigmoid (pre1 N N.K (N.m + i) x) from ite_eq_left l,
        show gate P N.K i x v p = sigmoid (pre1 P N.K (N.m + i) x) by rw [hm]; exact ite_eq_left l',
        show drive N N.K i x u o = tanh (pre1 N N.K i x) from ite_eq_left l,
        show drive P N.K i x v p = tanh (pre1 P N.K i x) from ite_eq_left l',
        show ρ i = sigmoid (M1 N (N.m + i)) from ite_eq_left l, show df i = (d1 N P (N.m + i) : ℝ) / 4 from ite_eq_left l,
        show dd i = (d1 N P i : ℝ) from ite_eq_left l]
      refine ⟨by rw [abs_of_pos (sigmoid_pos _)]; exact sigmoid_le (by exact_mod_cast pre1_le N N.K rfl _ x),
        sig_abs _, tanh_abs _, tanh_abs _, ?_, ?_⟩
      · refine (sig_lip _ _).trans ?_
        have := pre1_near N P N.K rfl (N.m + i) x
        have : |((pre1 N N.K (N.m + i) x : ℚ) : ℝ) - (pre1 P N.K (N.m + i) x : ℚ)| ≤ d1 N P (N.m + i) := by exact_mod_cast this
        linarith
      · refine (tanh_lip _ _).trans ?_
        have := pre1_near N P N.K rfl i x
        exact_mod_cast this
    · have l' : ¬ i < P.m := hm ▸ l
      rw [show gate N N.K i x u o = sigmoid (pre2 N (N.m + (i - N.m)) u o) from ite_eq_right l,
        show gate P N.K i x v p = sigmoid (pre2 P (N.m + (i - N.m)) v p) by rw [hm]; exact ite_eq_right l',
        show drive N N.K i x u o = tanh (pre2 N (i - N.m) u o) from ite_eq_right l,
        show drive P N.K i x v p = tanh (pre2 P (i - N.m) v p) by rw [hm]; exact ite_eq_right l',
        show ρ i = sigmoid (M2 N (N.m + (i - N.m))) from ite_eq_right l, show df i = (d2 N P E (N.m + (i - N.m)) : ℝ) / 4 from ite_eq_right l,
        show dd i = (d2 N P E (i - N.m) : ℝ) from ite_eq_right l]
      have hu' : ∀ j < N.m, |u j - v j| ≤ Er E j ∧ |u j| ≤ 1 := fun j hj => ⟨(hu j (by omega)).1, (hu j (by omega)).2.1⟩
      have ho' : ∀ j < N.m, |o j - p j| ≤ Er E j ∧ |o j| ≤ 1 := fun j hj => ⟨(ho j (by omega)).1, (ho j (by omega)).2.1⟩
      refine ⟨by rw [abs_of_pos (sigmoid_pos _)]; exact sigmoid_le (pre2_le N _ (fun j hj => (hu' j hj).2) (fun j hj => (ho' j hj).2)),
        sig_abs _, tanh_abs _, tanh_abs _, ?_, ?_⟩
      · refine (sig_lip _ _).trans ?_
        have := pre2_near N P E hm (N.m + (i - N.m)) hu' ho'
        linarith
      · exact (tanh_lip _ _).trans (pre2_near N P E hm (i - N.m) hu' ho')
  have closes : ∀ i < 2 * N.m, dd i + 2 * df i / (1 - ρ i) ≤ Er E i := by
    intro i hi
    by_cases l : i < N.m
    · rw [show ρ i = sigmoid (M1 N (N.m + i)) from ite_eq_left l, show df i = (d1 N P (N.m + i) : ℝ) / 4 from ite_eq_left l,
        show dd i = (d1 N P i : ℝ) from ite_eq_left l]
      exact closes_one (d1_nonneg N P _) (h1 i l)
    · rw [show ρ i = sigmoid (M2 N (N.m + (i - N.m))) from ite_eq_right l, show df i = (d2 N P E (N.m + (i - N.m)) : ℝ) / 4 from ite_eq_right l,
        show dd i = (d2 N P E (i - N.m) : ℝ) from ite_eq_right l]
      rw [show Er E i = (Ev E (N.m + (i - N.m)) : ℝ) by unfold Er; rw [show N.m + (i - N.m) = i by omega]]
      exact closes_one (d2_nonneg N P E hE _) (h2 (i - N.m) (by omega))
  have both := Cascade.mix (fun i _ => by dsimp only [ρ]; split_ifs <;> exact sigmoid_lt_one _) part closes goes goes' start change
  intro t c hc
  have bt := both t
  have hd := dot_near (n := 2 * N.m) (fun j => N.WO c j) (fun j => P.WO c j) (fun j hj => ⟨(bt j hj).1, (bt j hj).2.1⟩)
  have : ((dO N P E c : ℚ) : ℝ) ≤ eps := by exact_mod_cast hO c hc
  unfold dO Er at *
  push_cast [tot_eq] at this
  unfold logit
  rw [← hm]
  calc _ = |(∑ j ∈ range (2 * N.m), (N.WO c j : ℝ) * z t j - ∑ j ∈ range (2 * N.m), (P.WO c j : ℝ) * z' t j) + ((N.BO c : ℝ) - P.BO c)| := by ring_nf
    _ ≤ _ := (abs_add_le _ _).trans (by linarith)

end Qrnn

#print axioms Qrnn.sound
