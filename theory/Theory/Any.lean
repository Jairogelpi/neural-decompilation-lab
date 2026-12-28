import Theory.Gates
import Theory.AnyCheck
import Mathlib.Algebra.Order.Chebyshev

/-!
# One checker for every kind of network

A gate is a mean of two things, the old and the new. Attention is a mean of many. In both the weights are a softmax, and the error of a softmax is a part **of each weight** (`mean_near`,
`Gates.gate_near`). So one rule for each operation is enough, and a network is a list of operations: quasi-recurrent, GRU, LSTM, transformer, plain recurrent, and any mixture of them.

`sound`: if `check` says yes, the copy is within `eps` in every answer, for every stream of every length, after any changes of the memory inside the bounds, and **with what the chip rounds** in each
operation, up to `η`. A network with a window has no memory, and then it is about every window.

For a network with memory `check` can say no: the loop must close.
-/

open Real Finset

namespace Any

/-! ## The operations -/

/-- What an operation gives. `x` are the letters of the input, `y` its numbers, `v` the nodes. -/
noncomputable def ev (x : ℕ → ℕ) (y v : ℕ → ℝ) : Op → ℝ
  | .real t => y t
  | .look t w => ((w.getD (x t) 0 : ℚ) : ℝ)
  | .lin a b => (a.map fun p => (p.2 : ℝ) * v p.1).sum + b
  | .mul i j => v i * v j
  | .relu i => max (v i) 0
  | .tanh i => Real.tanh (v i)
  | .sig i => sigmoid (v i)
  | .mix g o d => sigmoid (v g) * v o + (1 - sigmoid (v g)) * v d
  | .cell f i c g => sigmoid (v f) * v c + sigmoid (v i) * v g
  | .mean a => (a.map fun p => exp (v p.1) * v p.2).sum / (a.map fun p => exp (v p.1)).sum
  | .norm a k c _ _ => v k / √(c + (a.map fun j => v j ^ 2).sum / a.length)

/-! ## Two lemmas: a softmax, and a norm -/

theorem part_near {p p' D : ℝ} (_ : 0 ≤ p) (h1 : p' ≤ D * p) (h2 : p ≤ D * p') (hD : 1 ≤ D) : |p - p'| ≤ (D - 1) * p := by
  rw [abs_le]
  constructor
  · linarith
  · rcases le_total p p' with c | c
    · nlinarith
    · nlinarith

/-- **Attention.** The scores move by `δ`, the values by `e`. The mean moves by `e + (exp (2 δ) - 1) V`: neither the number of things that are looked at, nor how sharp the attention is, appear. -/
theorem mean_near {ι : Type*} [Fintype ι] [Nonempty ι] {s s' u u' : ι → ℝ} {δ e V : ℝ} (hs : ∀ i, |s i - s' i| ≤ δ) (hu : ∀ i, |u i - u' i| ≤ e) (hV : ∀ i, |u' i| ≤ V) :
    |(∑ i, exp (s i) * u i) / (∑ i, exp (s i)) - (∑ i, exp (s' i) * u' i) / ∑ i, exp (s' i)| ≤ e + (exp (2 * δ) - 1) * V := by
  have Z : 0 < ∑ i, exp (s i) := sum_pos (fun i _ => exp_pos _) univ_nonempty
  have Z' : 0 < ∑ i, exp (s' i) := sum_pos (fun i _ => exp_pos _) univ_nonempty
  have d0 : 0 ≤ δ := (abs_nonneg _).trans (hs (Classical.arbitrary ι))
  have up : ∀ i, exp (s i) ≤ exp δ * exp (s' i) := fun i => by rw [← Real.exp_add]; exact exp_le_exp.2 (by linarith [(abs_le.1 (hs i)).2])
  have up' : ∀ i, exp (s' i) ≤ exp δ * exp (s i) := fun i => by rw [← Real.exp_add]; exact exp_le_exp.2 (by linarith [(abs_le.1 (hs i)).1])
  have T : ∑ i, exp (s i) ≤ exp δ * ∑ i, exp (s' i) := by rw [mul_sum]; exact sum_le_sum fun i _ => up i
  have T' : ∑ i, exp (s' i) ≤ exp δ * ∑ i, exp (s i) := by rw [mul_sum]; exact sum_le_sum fun i _ => up' i
  set S := ∑ i, exp (s i)
  set S' := ∑ i, exp (s' i)
  have two : exp (2 * δ) = exp δ * exp δ := by rw [← Real.exp_add]; ring_nf
  have D0 := exp_pos δ
  have a1 : ∀ i, exp (s' i) / S' ≤ exp (2 * δ) * (exp (s i) / S) := fun i => by
    rw [two, div_le_iff₀ Z', show exp δ * exp δ * (exp (s i) / S) * S' = (exp δ * exp (s i)) * (exp δ * S') / S by ring, le_div_iff₀ Z]
    exact mul_le_mul (up' i) T Z.le (by positivity)
  have a2 : ∀ i, exp (s i) / S ≤ exp (2 * δ) * (exp (s' i) / S') := fun i => by
    rw [two, div_le_iff₀ Z, show exp δ * exp δ * (exp (s' i) / S') * S = (exp δ * exp (s' i)) * (exp δ * S) / S' by ring, le_div_iff₀ Z']
    exact mul_le_mul (up i) T' Z'.le (by positivity)
  have one : ∑ i, exp (s i) / S = 1 := by rw [← sum_div]; exact div_self Z.ne'
  have D1 : 1 ≤ exp (2 * δ) := Real.one_le_exp (by linarith)
  rw [sum_div, sum_div, ← sum_sub_distrib]
  calc _ ≤ ∑ i, |exp (s i) * u i / S - exp (s' i) * u' i / S'| := abs_sum_le_sum_abs _ _
    _ ≤ ∑ i, exp (s i) / S * (e + (exp (2 * δ) - 1) * V) := by
        refine sum_le_sum fun i _ => ?_
        rw [show exp (s i) * u i / S - exp (s' i) * u' i / S' = exp (s i) / S * (u i - u' i) + (exp (s i) / S - exp (s' i) / S') * u' i by ring]
        have p0 : 0 ≤ exp (s i) / S := by positivity
        have h1 : |exp (s i) / S * (u i - u' i)| ≤ exp (s i) / S * e := by rw [abs_mul, abs_of_nonneg p0]; exact mul_le_mul_of_nonneg_left (hu i) p0
        have h2 : |(exp (s i) / S - exp (s' i) / S') * u' i| ≤ (exp (2 * δ) - 1) * (exp (s i) / S) * V := by
          rw [abs_mul]; exact mul_le_mul (part_near p0 (a1 i) (a2 i) D1) (hV i) (abs_nonneg _) (mul_nonneg (by linarith) p0)
        exact (abs_add_le _ _).trans (by linarith)
    _ = _ := by rw [← sum_mul, one, one_mul]

theorem mean_big {ι : Type*} [Fintype ι] [Nonempty ι] {s u : ι → ℝ} {V : ℝ} (hV : ∀ i, |u i| ≤ V) : |(∑ i, exp (s i) * u i) / (∑ i, exp (s i))| ≤ V := by
  have Z : 0 < ∑ i, exp (s i) := sum_pos (fun i _ => exp_pos _) univ_nonempty
  rw [abs_div, abs_of_pos Z, div_le_iff₀ Z, mul_sum]
  refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
  rw [abs_mul, abs_of_pos (exp_pos _), mul_comm]; exact mul_le_mul_of_nonneg_right (hV i) (exp_pos _).le

/-- The size of some numbers, never under the root of `c`. -/
noncomputable def size {ι : Type*} [Fintype ι] (c : ℝ) (x : ι → ℝ) : ℝ := √(c + (∑ i, x i ^ 2) / Fintype.card ι)

theorem size_facts {ι : Type*} [Fintype ι] [Nonempty ι] {c s : ℝ} (hs : 0 < s) (hc : s * s ≤ c) (x : ι → ℝ) :
    s ≤ size c x ∧ size c x ^ 2 = c + (∑ i, x i ^ 2) / Fintype.card ι ∧ (∑ i, |x i|) / Fintype.card ι ≤ size c x := by
  have n : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have q : 0 ≤ (∑ i, x i ^ 2) / Fintype.card ι := div_nonneg (sum_nonneg fun i _ => sq_nonneg _) n.le
  have c0 : 0 < c := lt_of_lt_of_le (mul_pos hs hs) hc
  refine ⟨Real.le_sqrt_of_sq_le (by nlinarith), Real.sq_sqrt (by linarith), Real.le_sqrt_of_sq_le ?_⟩
  have := sq_sum_le_card_mul_sum_sq (s := (univ : Finset ι)) (f := fun i => |x i|)
  simp only [sq_abs, card_univ] at this
  rw [div_pow, div_le_iff₀ (by positivity)]
  have e : (c + (∑ i, x i ^ 2) / (Fintype.card ι : ℝ)) * (Fintype.card ι : ℝ) ^ 2 = c * (Fintype.card ι : ℝ) ^ 2 + Fintype.card ι * ∑ i, x i ^ 2 := by field_simp
  rw [e]; nlinarith [mul_pos c0 (pow_pos n 2)]

/-- **A norm, as in the layers of a transformer.** -/
theorem norm_near {ι : Type*} [Fintype ι] [Nonempty ι] {x x' : ι → ℝ} {c s q M : ℝ} (k : ι) (hs : 0 < s) (hc : s * s ≤ c) (hq : 0 ≤ q) (hn : (Fintype.card ι : ℝ) ≤ q * q)
    (h : ∀ i, |x i - x' i| ≤ M) : |x k / size c x - x' k / size c x'| ≤ (|x k - x' k| + q * M) / s ∧ |x k / size c x| ≤ q := by
  have n : (0 : ℝ) < Fintype.card ι := by exact_mod_cast Fintype.card_pos
  have c0 : 0 < c := lt_of_lt_of_le (mul_pos hs hs) hc
  have M0 : 0 ≤ M := (abs_nonneg _).trans (h k)
  have big : ∀ z : ι → ℝ, |z k / size c z| ≤ q := fun z => by
    obtain ⟨a, b, -⟩ := size_facts hs hc z
    have p : 0 < size c z := hs.trans_le a
    rw [abs_div, abs_of_pos p, div_le_iff₀ p]
    refine abs_le_of_sq_le_sq ?_ (by positivity)
    have one : z k ^ 2 ≤ ∑ i, z i ^ 2 := single_le_sum (f := fun i => z i ^ 2) (fun i _ => sq_nonneg _) (mem_univ k)
    have all : ∑ i, z i ^ 2 ≤ Fintype.card ι * size c z ^ 2 := by
      rw [b, mul_add, mul_div_cancel₀ _ n.ne']; nlinarith [mul_pos n c0]
    calc z k ^ 2 ≤ Fintype.card ι * size c z ^ 2 := one.trans all
      _ ≤ (q * q) * size c z ^ 2 := mul_le_mul_of_nonneg_right hn (sq_nonneg _)
      _ = _ := by ring
  refine ⟨?_, big x⟩
  obtain ⟨a, b, m⟩ := size_facts hs hc x
  obtain ⟨a', b', m'⟩ := size_facts hs hc x'
  have p : 0 < size c x := hs.trans_le a
  have p' : 0 < size c x' := hs.trans_le a'
  have near : |size c x' - size c x| ≤ M := by
    have e : (size c x' - size c x) * (size c x' + size c x) = (∑ i, (x' i - x i) * (x' i + x i)) / Fintype.card ι := by
      have : ∑ i, (x' i - x i) * (x' i + x i) = ∑ i, x' i ^ 2 - ∑ i, x i ^ 2 := by rw [← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
      rw [this, sub_div]; nlinarith [b, b']
    have t : |∑ i, (x' i - x i) * (x' i + x i)| ≤ M * (∑ i, |x' i| + ∑ i, |x i|) := by
      rw [← sum_add_distrib, mul_sum]
      refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
      rw [abs_mul, abs_sub_comm]; exact mul_le_mul (h i) (abs_add_le _ _) (abs_nonneg _) M0
    have sum0 : 0 < size c x' + size c x := by linarith
    have : |size c x' - size c x| * (size c x' + size c x) ≤ M * (size c x' + size c x) := by
      rw [← abs_of_pos sum0, ← abs_mul, e, abs_div, abs_of_pos n, abs_of_pos sum0, div_le_iff₀ n]
      have k1 := (div_le_iff₀ n).1 m
      have k2 := (div_le_iff₀ n).1 m'
      nlinarith
    exact le_of_mul_le_mul_right this sum0
  have split : x k / size c x - x' k / size c x' = (x k - x' k) / size c x + x' k / size c x' * ((size c x' - size c x) / size c x) := by field_simp; ring
  rw [split, add_div]
  refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
  · rw [abs_div, abs_of_pos p]; exact div_le_div_of_nonneg_left (abs_nonneg _) hs a
  · rw [abs_mul, abs_div (size c x' - size c x), abs_of_pos p, mul_div_assoc]
    exact mul_le_mul (big x') (div_le_div₀ M0 near hs a) (by positivity) hq

/-! ## Each rule is right -/

variable {E B η : ℕ → ℚ}

/-- Node `k` of both is near, and not large. -/
def Nr (E B : ℕ → ℚ) (v v' : ℕ → ℝ) (k : ℕ) : Prop := |v k - v' k| ≤ E k ∧ |v k| ≤ B k ∧ |v' k| ≤ B k

theorem done {e b h w a w' : ℝ} (h1 : |w - a| + h ≤ e) (h2 : |w| ≤ b) (h3 : |a| + h ≤ b) (r : |w' - a| ≤ h) : |w - w'| ≤ e ∧ |w| ≤ b ∧ |w'| ≤ b := by
  refine ⟨?_, h2, ?_⟩
  · have := abs_sub_le w a w'; rw [abs_sub_comm a w'] at this; linarith
  · have := abs_sub_abs_le_abs_sub w' a; linarith

theorem lin_near {v v' : ℕ → ℝ} : ∀ {a a' : List (ℕ × ℚ)}, a.map Prod.fst = a'.map Prod.fst → (∀ k ∈ a.map Prod.fst, Nr E B v v' k) →
    |(a.map fun p => (p.2 : ℝ) * v p.1).sum - (a'.map fun p => (p.2 : ℝ) * v' p.1).sum| ≤ (linE E B a a' : ℚ)
  | [], [], _, _ => by simp [linE]
  | [], _ :: _, h, _ => by simp at h
  | _ :: _, [], h, _ => by simp at h
  | p :: l, q :: l', h, near => by
    simp only [List.map_cons, List.cons.injEq] at h
    have ih := lin_near h.2 fun k hk => near k (by simp only [List.map_cons, List.mem_cons]; exact Or.inr hk)
    obtain ⟨n1, n2, -⟩ := near p.1 (by simp)
    simp only [List.map_cons, List.sum_cons, linE]
    rw [← h.1]
    push_cast
    rw [show (p.2 : ℝ) * v p.1 + (l.map fun p => (p.2 : ℝ) * v p.1).sum - ((q.2 : ℝ) * v' p.1 + (l'.map fun p => (p.2 : ℝ) * v' p.1).sum) =
      (q.2 : ℝ) * (v p.1 - v' p.1) + ((p.2 : ℝ) - q.2) * v p.1 + ((l.map fun p => (p.2 : ℝ) * v p.1).sum - (l'.map fun p => (p.2 : ℝ) * v' p.1).sum) by ring]
    refine (abs_add_three _ _ _).trans (add_le_add (add_le_add ?_ ?_) ih)
    · rw [abs_mul]; exact mul_le_mul_of_nonneg_left n1 (abs_nonneg _)
    · rw [abs_mul]; exact mul_le_mul_of_nonneg_left n2 (abs_nonneg _)

theorem lin_big {v : ℕ → ℝ} : ∀ {a : List (ℕ × ℚ)}, (∀ k ∈ a.map Prod.fst, |v k| ≤ B k) → |(a.map fun p => (p.2 : ℝ) * v p.1).sum| ≤ (linB B a : ℚ)
  | [], _ => by simp [linB]
  | p :: l, h => by
    have ih := lin_big (a := l) fun k hk => h k (by simp only [List.map_cons, List.mem_cons]; exact Or.inr hk)
    simp only [List.map_cons, List.sum_cons, linB]
    push_cast
    refine (abs_add_le _ _).trans (add_le_add ?_ ih)
    rw [abs_mul]; exact mul_le_mul_of_nonneg_left (h p.1 (by simp)) (abs_nonneg _)

theorem le_top (f : ℕ → ℚ) : ∀ {l : List ℕ} {i : ℕ}, i ∈ l → f i ≤ top f l
  | j :: l, i, h => by
    rcases List.mem_cons.1 h with h | h
    · subst h; exact le_max_left _ _
    · exact (le_top f h).trans (le_max_right _ _)

theorem top_nonneg (f : ℕ → ℚ) : ∀ l : List ℕ, 0 ≤ top f l
  | [] => le_rfl
  | _ :: l => (top_nonneg f l).trans (le_max_right _ _)

/-- The part that a gate lets in is not too small, if what goes into it is not large. -/
theorem lets_in {g : ℝ} {b : ℚ} (h : |g| ≤ b) : 1 ≤ (1 - sigmoid g) * (1 + (Qrnn.up b : ℝ)) := by
  have e := (exp_le_exp.2 ((le_abs_self g).trans h)).trans (Qrnn.exp_up b)
  rw [Qrnn.room, inv_mul_eq_div, le_div_iff₀ (by positivity)]
  linarith

theorem keep_enough {n g : ℕ} {a : ℝ} (h0 : 0 ≤ η n) (h : |a| ≤ B g) : (η n : ℝ) ≤ (1 - sigmoid a) * (keep B η n g : ℚ) := by
  unfold keep
  split_ifs with c
  · simp [c]
  · have := lets_in h
    have e : (0 : ℝ) ≤ η n := by exact_mod_cast h0
    push_cast
    nlinarith

/-- A sigmoid moves by a part of itself. -/
theorem sig_near {a b δ : ℝ} (h : |a - b| ≤ δ) : |sigmoid a - sigmoid b| ≤ sigmoid a * (exp δ - 1) := by
  have := Gates.gate_near (a := -a) (b := -b) (δ := δ) (by rwa [neg_sub_neg, abs_sub_comm])
  rw [sigmoid_neg, sigmoid_neg] at this
  rw [show sigmoid a - sigmoid b = -((1 - sigmoid a) - (1 - sigmoid b)) by ring, abs_neg]
  linarith

theorem mean2 {f a b c e : ℝ} (f0 : 0 ≤ f) (f1 : f ≤ 1) (h1 : a ≤ e) (h2 : b ≤ (1 - f) * c) (h3 : c ≤ e) : f * a + b ≤ e := by
  nlinarith [mul_le_mul_of_nonneg_left h1 f0, mul_le_mul_of_nonneg_left h3 (sub_nonneg.2 f1)]

theorem ok_sound {n : ℕ} {o o' : Op} (h : ok E B η n o o' = true) (h0 : 0 ≤ η n) (E0 : ∀ k ∈ o.refs, 0 ≤ E k) (B0 : ∀ k ∈ o.refs, 0 ≤ B k)
    {x : ℕ → ℕ} {y v v' : ℕ → ℝ} (hy : ∀ t, |y t| ≤ 1) (near : ∀ k ∈ o.refs, Nr E B v v' k) {w' : ℝ} (r : |w' - ev x y v' o'| ≤ η n) :
    |ev x y v o - w'| ≤ E n ∧ |ev x y v o| ≤ B n ∧ |w'| ≤ B n := by
  cases o <;> cases o' <;> try (simp [ok] at h; done)
  case real.real t t' =>
    simp only [ok, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    obtain ⟨⟨rfl, h1⟩, h2⟩ := h
    have h1 : (η n : ℝ) ≤ E n := by exact_mod_cast h1
    have h2 : 1 + (η n : ℝ) ≤ B n := by exact_mod_cast h2
    have h0 : (0 : ℝ) ≤ η n := by exact_mod_cast h0
    simp only [ev] at r ⊢
    exact done (by simpa using h1) ((hy t).trans (by linarith)) (by linarith [hy t]) r
  case look.look t u t' u' =>
    simp only [ok, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.all_eq_true] at h
    obtain ⟨⟨⟨⟨rfl, len⟩, h1⟩, h2⟩, all⟩ := h
    have h1 : (η n : ℝ) ≤ E n := by exact_mod_cast h1
    have h2 : (η n : ℝ) ≤ B n := by exact_mod_cast h2
    have h0 : (0 : ℝ) ≤ η n := by exact_mod_cast h0
    simp only [ev] at r ⊢
    by_cases c : x t < u.length
    · have c' : x t < u'.length := len ▸ c
      have mem : (u[x t], u'[x t]) ∈ u.zip u' := by
        rw [List.mem_iff_getElem]; exact ⟨x t, by simpa using ⟨c, c'⟩, by simp⟩
      obtain ⟨⟨a1, a2⟩, a3⟩ := all _ mem
      rw [List.getD_eq_getElem _ _ c]
      rw [List.getD_eq_getElem _ _ c'] at r
      exact done (by exact_mod_cast a1) (by exact_mod_cast a2) (by exact_mod_cast a3) r
    · have c' : ¬ x t < u'.length := len ▸ c
      rw [List.getD_eq_default _ _ (not_lt.1 c)]
      rw [List.getD_eq_default _ _ (not_lt.1 c')] at r
      exact done (by simpa using h1) (by simpa using h0.trans h2) (by simpa using h2) r
  case lin.lin a b a' b' =>
    simp only [ok, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    obtain ⟨⟨⟨same, h1⟩, h2⟩, h3⟩ := h
    have h1 : (linE E B a a' : ℝ) + |(b : ℝ) - b'| + η n ≤ E n := by exact_mod_cast h1
    have h2 : (linB B a : ℝ) + |(b : ℝ)| ≤ B n := by exact_mod_cast h2
    have h3 : (linB B a' : ℝ) + |(b' : ℝ)| + η n ≤ B n := by exact_mod_cast h3
    simp only [Op.refs] at near
    have l1 := lin_near same near
    have l2 := lin_big (B := B) (v := v) (a := a) fun k hk => (near k hk).2.1
    have l3 := lin_big (B := B) (v := v') (a := a') fun k hk => (near k (same ▸ hk)).2.2
    simp only [ev] at r ⊢
    refine done ?_ ((abs_add_le _ _).trans (by linarith)) (by linarith [abs_add_le (a'.map fun p => (p.2 : ℝ) * v' p.1).sum (b' : ℝ)]) r
    rw [add_sub_add_comm]
    linarith [abs_add_le ((a.map fun p => (p.2 : ℝ) * v p.1).sum - (a'.map fun p => (p.2 : ℝ) * v' p.1).sum) ((b : ℝ) - b')]
  case mul.mul i j i' j' =>
    simp only [ok, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    obtain ⟨⟨⟨rfl, rfl⟩, h1⟩, h2⟩ := h
    have h1 : (E i : ℝ) * B j + B i * E j + η n ≤ E n := by exact_mod_cast h1
    have h2 : (B i : ℝ) * B j + η n ≤ B n := by exact_mod_cast h2
    have h0 : (0 : ℝ) ≤ η n := by exact_mod_cast h0
    obtain ⟨i1, i2, i3⟩ := near i (by simp [Op.refs])
    obtain ⟨j1, j2, j3⟩ := near j (by simp [Op.refs])
    simp only [ev] at r ⊢
    have big : ∀ {p q : ℝ}, |p| ≤ B i → |q| ≤ B j → |p * q| ≤ B i * B j := fun hp hq => by rw [abs_mul]; exact mul_le_mul hp hq (abs_nonneg _) ((abs_nonneg _).trans hp)
    refine done ?_ ((big i2 j2).trans (by linarith)) (by linarith [big i3 j3]) r
    rw [show v i * v j - v' i * v' j = (v i - v' i) * v j + v' i * (v j - v' j) by ring]
    have a1 : |(v i - v' i) * v j| ≤ E i * B j := by rw [abs_mul]; exact mul_le_mul i1 j2 (abs_nonneg _) ((abs_nonneg _).trans i1)
    have a2 : |v' i * (v j - v' j)| ≤ B i * E j := by rw [abs_mul]; exact mul_le_mul i3 j1 (abs_nonneg _) ((abs_nonneg _).trans i3)
    linarith [abs_add_le ((v i - v' i) * v j) (v' i * (v j - v' j))]
  case relu.relu i i' =>
    simp only [ok, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    obtain ⟨⟨rfl, h1⟩, h2⟩ := h
    have h1 : (E i : ℝ) + η n ≤ E n := by exact_mod_cast h1
    have h2 : (B i : ℝ) + η n ≤ B n := by exact_mod_cast h2
    have h0 : (0 : ℝ) ≤ η n := by exact_mod_cast h0
    obtain ⟨i1, i2, i3⟩ := near i (by simp [Op.refs])
    simp only [ev] at r ⊢
    have big : ∀ p : ℝ, |max p 0| ≤ |p| := fun p => by
      rw [abs_of_nonneg (le_max_right _ _)]; exact max_le (le_abs_self _) (abs_nonneg _)
    exact done (by linarith [abs_max_sub_max_le_abs (v i) (v' i) 0]) ((big _).trans (by linarith)) (by linarith [big (v' i)]) r
  case tanh.tanh i i' =>
    simp only [ok, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    obtain ⟨⟨rfl, h1⟩, h2⟩ := h
    have h1 : (E i : ℝ) + η n ≤ E n := by exact_mod_cast h1
    have h2 : 1 + (η n : ℝ) ≤ B n := by exact_mod_cast h2
    have h0 : (0 : ℝ) ≤ η n := by exact_mod_cast h0
    obtain ⟨i1, -, -⟩ := near i (by simp [Op.refs])
    simp only [ev] at r ⊢
    exact done (by linarith [Qrnn.tanh_lip (v i) (v' i)]) ((Qrnn.tanh_abs _).trans (by linarith)) (by linarith [Qrnn.tanh_abs (v' i)]) r
  case sig.sig i i' =>
    simp only [ok, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    obtain ⟨⟨rfl, h1⟩, h2⟩ := h
    have h1 : (E i : ℝ) / 4 + η n ≤ E n := by exact_mod_cast h1
    have h2 : 1 + (η n : ℝ) ≤ B n := by exact_mod_cast h2
    have h0 : (0 : ℝ) ≤ η n := by exact_mod_cast h0
    obtain ⟨i1, -, -⟩ := near i (by simp [Op.refs])
    simp only [ev] at r ⊢
    exact done (by linarith [Qrnn.sig_lip (v i) (v' i)]) ((Qrnn.sig_abs _).trans (by linarith)) (by linarith [Qrnn.sig_abs (v' i)]) r
  case mix.mix g o d g' o' d' =>
    simp only [ok, Bool.and_eq_true, Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    obtain ⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, h1⟩, h⟩ := h
    obtain ⟨g1, g2, g3⟩ := near g (by simp [Op.refs])
    obtain ⟨o1, o2, o3⟩ := near o (by simp [Op.refs])
    obtain ⟨d1, d2, d3⟩ := near d (by simp [Op.refs])
    have κ := Qrnn.kap_up (E0 g (by simp [Op.refs])) h1
    -- the mean of the two, and the rounding, is inside in both ways
    have fits : ∀ a : ℝ, |a| ≤ B g → sigmoid a * E o + (1 - sigmoid a) * (E d + Qrnn.kap (E g) * (B o + B d)) + η n ≤ (E n : ℝ) ∧
        sigmoid a * B o + (1 - sigmoid a) * B d + η n ≤ (B n : ℝ) := fun a ha => by
      have f0 := (sigmoid_pos a).le
      have f1 := (sigmoid_lt_one a).le
      rcases h with ⟨⟨⟨h2, h3⟩, h4⟩, h5⟩ | ⟨h2, h3⟩
      · have h2 : (E o : ℝ) ≤ E n := by exact_mod_cast h2
        have h3 : (B o : ℝ) ≤ B n := by exact_mod_cast h3
        have h4 : (E d : ℝ) + Qrnn.kap (E g) * (B o + B d) + (keep B η n g : ℚ) ≤ E n := by exact_mod_cast h4
        have h5 : (B d : ℝ) + (keep B η n g : ℚ) ≤ B n := by exact_mod_cast h5
        have k := keep_enough h0 ha
        have := mean2 (b := (1 - sigmoid a) * (E d + Qrnn.kap (E g) * (B o + B d)) + η n) f0 f1 h2 (by rw [mul_add]; linarith) h4
        have := mean2 (b := (1 - sigmoid a) * B d + η n) f0 f1 h3 (by rw [mul_add]; linarith) h5
        constructor <;> linarith
      · have h2 : max (E o : ℝ) (E d + Qrnn.kap (E g) * (B o + B d)) + η n ≤ E n := by exact_mod_cast h2
        have h3 : max (B o : ℝ) (B d) + η n ≤ B n := by exact_mod_cast h3
        have := mean2 f0 f1 (le_max_left (E o : ℝ) (E d + Qrnn.kap (E g) * (B o + B d))) le_rfl (le_max_right _ _)
        have := mean2 f0 f1 (le_max_left (B o : ℝ) (B d)) le_rfl (le_max_right _ _)
        constructor <;> linarith
    obtain ⟨w1, w2⟩ := fits _ g2
    obtain ⟨-, w3⟩ := fits _ g3
    have h0 : (0 : ℝ) ≤ η n := by exact_mod_cast h0
    simp only [ev] at r ⊢
    have f0 := (sigmoid_pos (v g)).le
    have f1 := (sigmoid_lt_one (v g)).le
    have f0' := (sigmoid_pos (v' g)).le
    have f1' := (sigmoid_lt_one (v' g)).le
    have gn := (Gates.gate_near g1).trans (mul_le_mul_of_nonneg_left κ (sub_nonneg.2 f1))
    set f := sigmoid (v g)
    set f' := sigmoid (v' g)
    have big : ∀ {q a b : ℝ}, 0 ≤ q → q ≤ 1 → |a| ≤ B o → |b| ≤ B d → |q * a + (1 - q) * b| ≤ q * B o + (1 - q) * B d := fun {q a b} q0 q1 ha hb => by
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul, abs_mul, abs_of_nonneg q0, abs_of_nonneg (sub_nonneg.2 q1)]
      exact add_le_add (mul_le_mul_of_nonneg_left ha q0) (mul_le_mul_of_nonneg_left hb (sub_nonneg.2 q1))
    have two : |v' o - v' d| ≤ B o + B d := (abs_sub _ _).trans (add_le_add o3 d3)
    have e1 : |f * v o + (1 - f) * v d - (f' * v' o + (1 - f') * v' d)| ≤ f * E o + (1 - f) * (E d + Qrnn.kap (E g) * (B o + B d)) := by
      rw [show f * v o + (1 - f) * v d - (f' * v' o + (1 - f') * v' d) = f * (v o - v' o) + (1 - f) * (v d - v' d) + (f - f') * (v' o - v' d) by ring]
      refine (abs_add_three _ _ _).trans ?_
      have a1 : |f * (v o - v' o)| ≤ f * E o := by rw [abs_mul, abs_of_nonneg f0]; exact mul_le_mul_of_nonneg_left o1 f0
      have a2 : |(1 - f) * (v d - v' d)| ≤ (1 - f) * E d := by rw [abs_mul, abs_of_nonneg (sub_nonneg.2 f1)]; exact mul_le_mul_of_nonneg_left d1 (sub_nonneg.2 f1)
      have a3 : |(f - f') * (v' o - v' d)| ≤ (1 - f) * Qrnn.kap (E g) * (B o + B d) := by rw [abs_mul]; exact mul_le_mul gn two (abs_nonneg _) ((abs_nonneg _).trans gn)
      linarith
    refine ⟨?_, (big f0 f1 o2 d2).trans (by linarith), ?_⟩
    · have := abs_sub_le (f * v o + (1 - f) * v d) (f' * v' o + (1 - f') * v' d) w'
      rw [abs_sub_comm (f' * v' o + (1 - f') * v' d) w'] at this
      linarith
    · linarith [abs_sub_abs_le_abs_sub w' (f' * v' o + (1 - f') * v' d), big f0' f1' o3 d3]

  case cell.cell f i c g f' i' c' g' =>
    simp only [ok, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at h
    obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩ := h
    obtain ⟨f1, f2, f3⟩ := near f (by simp [Op.refs])
    obtain ⟨i1, -, -⟩ := near i (by simp [Op.refs])
    obtain ⟨c1, c2, c3⟩ := near c (by simp [Op.refs])
    obtain ⟨g1, g2, g3⟩ := near g (by simp [Op.refs])
    have κf := Qrnn.kap_up (E0 f (by simp [Op.refs])) h1
    have κi := Qrnn.kap_up (E0 i (by simp [Op.refs])) h2
    have h3 : (E c : ℝ) ≤ E n := by exact_mod_cast h3
    have h4 : (B c : ℝ) ≤ B n := by exact_mod_cast h4
    have h5 : (Qrnn.kap (E f) : ℝ) * B c + (1 + Qrnn.up (B f)) * (E g + Qrnn.kap (E i) * B g + η n) ≤ E n := by exact_mod_cast h5
    have h6 : (1 + (Qrnn.up (B f) : ℝ)) * (B g + η n) ≤ B n := by exact_mod_cast h6
    have l := lets_in f2
    have l' := lets_in f3
    have h0 : (0 : ℝ) ≤ η n := by exact_mod_cast h0
    have g0 : (0 : ℝ) ≤ B g := (abs_nonneg _).trans g2
    have e0 : (0 : ℝ) ≤ E g := (abs_nonneg _).trans g1
    have fn := (Gates.gate_near f1).trans (mul_le_mul_of_nonneg_left κf (by linarith [sigmoid_lt_one (v f)]))
    have inn := (sig_near i1).trans (mul_le_mul_of_nonneg_left κi (sigmoid_pos (v i)).le)
    simp only [ev] at r ⊢
    have p0 := (sigmoid_pos (v f)).le
    have p1 := (sigmoid_lt_one (v f)).le
    have p0' := (sigmoid_pos (v' f)).le
    have p1' := (sigmoid_lt_one (v' f)).le
    have q0 := (sigmoid_pos (v i)).le
    have q1 := (sigmoid_lt_one (v i)).le
    have q0' := (sigmoid_pos (v' i)).le
    have q1' := (sigmoid_lt_one (v' i)).le
    have k0 : (0 : ℝ) ≤ Qrnn.kap (E i) := by
      have := E0 i (by simp [Op.refs]); unfold Qrnn.kap; exact_mod_cast add_nonneg this (mul_nonneg this this)
    set p := sigmoid (v f)
    set p' := sigmoid (v' f)
    set q := sigmoid (v i)
    set q' := sigmoid (v' i)
    set U : ℝ := 1 + (Qrnn.up (B f) : ℝ)
    have big : ∀ {s t a b : ℝ}, 0 ≤ s → s ≤ 1 → 0 ≤ t → t ≤ 1 → 1 ≤ (1 - s) * U → |a| ≤ B c → |b| ≤ B g → |s * a + t * b| + η n ≤ B n := fun {s t a b} s0 s1 t0 t1 u ha hb => by
      have a1 : |s * a| ≤ s * B c := by rw [abs_mul, abs_of_nonneg s0]; exact mul_le_mul_of_nonneg_left ha s0
      have a2 : |t * b| ≤ B g := by rw [abs_mul, abs_of_nonneg t0]; exact (mul_le_of_le_one_left (abs_nonneg _) t1).trans hb
      have := mean2 (b := B g + η n) s0 s1 h4 (c := U * (B g + η n)) (by nlinarith [mul_le_mul_of_nonneg_right u (add_nonneg g0 h0)]) h6
      linarith [abs_add_le (s * a) (t * b)]
    refine ⟨?_, by linarith [big p0 p1 q0 q1 l c2 g2], ?_⟩
    · have tri := abs_sub_le (p * v c + q * v g) (p' * v' c + q' * v' g) w'
      rw [abs_sub_comm (p' * v' c + q' * v' g) w'] at tri
      have e1 : |p * v c + q * v g - (p' * v' c + q' * v' g)| ≤ p * E c + ((1 - p) * Qrnn.kap (E f) * B c + (E g + Qrnn.kap (E i) * B g)) := by
        rw [show p * v c + q * v g - (p' * v' c + q' * v' g) = p * (v c - v' c) + (p - p') * v' c + (q * (v g - v' g) + (q - q') * v' g) by ring]
        have a1 : |p * (v c - v' c)| ≤ p * E c := by rw [abs_mul, abs_of_nonneg p0]; exact mul_le_mul_of_nonneg_left c1 p0
        have a2 : |(p - p') * v' c| ≤ (1 - p) * Qrnn.kap (E f) * B c := by rw [abs_mul]; exact mul_le_mul fn c3 (abs_nonneg _) ((abs_nonneg _).trans fn)
        have a3 : |q * (v g - v' g)| ≤ E g := by rw [abs_mul, abs_of_nonneg q0]; exact (mul_le_of_le_one_left (abs_nonneg _) q1).trans g1
        have a4 : |(q - q') * v' g| ≤ Qrnn.kap (E i) * B g := by
          rw [abs_mul]; exact mul_le_mul (inn.trans (mul_le_of_le_one_left k0 q1)) g3 (abs_nonneg _) k0
        linarith [abs_add_three (p * (v c - v' c)) ((p - p') * v' c) (q * (v g - v' g) + (q - q') * v' g), abs_add_le (q * (v g - v' g)) ((q - q') * v' g)]
      have t0 : 0 ≤ (E g : ℝ) + Qrnn.kap (E i) * B g + η n := by positivity
      have := mean2 (b := (1 - p) * Qrnn.kap (E f) * B c + (E g + Qrnn.kap (E i) * B g) + η n) p0 p1 h3
        (c := Qrnn.kap (E f) * B c + U * (E g + Qrnn.kap (E i) * B g + η n)) (by nlinarith [mul_le_mul_of_nonneg_right l t0]) h5
      linarith
    · linarith [abs_sub_abs_le_abs_sub w' (p' * v' c + q' * v' g), big p0' p1' q0' q1' l' c3 g3]
  case mean.mean a a' =>
    simp only [ok, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, Bool.not_eq_true', List.isEmpty_eq_false_iff] at h
    obtain ⟨⟨⟨⟨rfl, ne⟩, h1⟩, h2⟩, h3⟩ := h
    have κ := Qrnn.kap_up (d := 2 * top E (a.map Prod.fst)) (mul_nonneg (by norm_num) (top_nonneg _ _)) h1
    have h2 : (top E (a.map Prod.snd) : ℝ) + Qrnn.kap (2 * top E (a.map Prod.fst)) * top B (a.map Prod.snd) + η n ≤ E n := by exact_mod_cast h2
    have h3 : (top B (a.map Prod.snd) : ℝ) + η n ≤ B n := by exact_mod_cast h3
    have h0 : (0 : ℝ) ≤ η n := by exact_mod_cast h0
    have t0 : (0 : ℝ) ≤ top B (a.map Prod.snd) := by exact_mod_cast top_nonneg B _
    have : Nonempty (Fin a.length) := ⟨⟨0, List.length_pos_iff.2 ne⟩⟩
    have m1 : ∀ i : Fin a.length, a[(i : ℕ)].1 ∈ a.map Prod.fst := fun i => List.mem_map_of_mem (List.getElem_mem _)
    have m2 : ∀ i : Fin a.length, a[(i : ℕ)].2 ∈ a.map Prod.snd := fun i => List.mem_map_of_mem (List.getElem_mem _)
    have n1 := fun i => near _ (List.mem_append_left _ (m1 i) : _ ∈ (Op.mean a).refs)
    have n2 := fun i => near _ (List.mem_append_right _ (m2 i) : _ ∈ (Op.mean a).refs)
    have cast : ∀ {f : ℕ → ℚ} {l : List ℕ} {k : ℕ} {z : ℝ}, k ∈ l → z ≤ f k → z ≤ (top f l : ℚ) := fun hk hz => hz.trans (by exact_mod_cast le_top _ hk)
    simp only [ev, ← Fin.sum_univ_fun_getElem] at r ⊢
    have big := mean_big (s := fun i : Fin a.length => v a[(i : ℕ)].1) (u := fun i => v a[(i : ℕ)].2) fun i => cast (m2 i) (n2 i).2.1
    have big' := mean_big (s := fun i : Fin a.length => v' a[(i : ℕ)].1) (u := fun i => v' a[(i : ℕ)].2) fun i => cast (m2 i) (n2 i).2.2
    have all := mean_near (s := fun i : Fin a.length => v a[(i : ℕ)].1) (s' := fun i => v' a[(i : ℕ)].1) (u := fun i => v a[(i : ℕ)].2) (u' := fun i => v' a[(i : ℕ)].2)
      (fun i => cast (m1 i) (n1 i).1) (fun i => cast (m2 i) (n2 i).1) (fun i => cast (m2 i) (n2 i).2.2)
    push_cast at κ
    have := mul_le_mul_of_nonneg_right κ t0
    beta_reduce at big big' all
    exact done (by linarith) (big.trans (by linarith)) (by linarith) r
  case norm.norm a k c s q a' k' c' s' q' =>
    simp only [ok, Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, List.contains_iff_mem] at h
    obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨rfl, rfl⟩, rfl⟩, rfl⟩, rfl⟩, mem⟩, h1⟩, h2⟩, h3⟩, h4⟩, h5⟩, h6⟩ := h
    have h1 : (0 : ℝ) < s := by exact_mod_cast h1
    have h2 : (s : ℝ) * s ≤ c := by exact_mod_cast h2
    have h3 : (0 : ℝ) ≤ q := by exact_mod_cast h3
    have h4 : (a.length : ℝ) ≤ q * q := by exact_mod_cast h4
    have h5 : ((E k : ℝ) + q * top E a) / s + η n ≤ E n := by exact_mod_cast h5
    have h6 : (q : ℝ) + η n ≤ B n := by exact_mod_cast h6
    have h0 : (0 : ℝ) ≤ η n := by exact_mod_cast h0
    obtain ⟨j, hj, e⟩ := List.mem_iff_getElem.1 mem
    let J : Fin a.length := ⟨j, hj⟩
    have : Nonempty (Fin a.length) := ⟨J⟩
    have all : ∀ i : Fin a.length, |v a[(i : ℕ)] - v' a[(i : ℕ)]| ≤ (top E a : ℚ) := fun i =>
      (near _ (List.mem_cons_of_mem _ (List.getElem_mem _))).1.trans (by exact_mod_cast le_top E (List.getElem_mem _))
    have hc : (Fintype.card (Fin a.length) : ℝ) ≤ q * q := by simpa using h4
    have big := norm_near (x := fun i : Fin a.length => v a[(i : ℕ)]) (x' := fun i => v' a[(i : ℕ)]) J h1 h2 h3 hc all
    have big' := norm_near (x := fun i : Fin a.length => v' a[(i : ℕ)]) (x' := fun i => v a[(i : ℕ)]) J h1 h2 h3 hc fun i => by rw [abs_sub_comm]; exact all i
    have eJ : a[(J : ℕ)] = k := e
    simp only [size, eJ, Fintype.card_fin] at big big'
    simp only [ev, ← Fin.sum_univ_fun_getElem] at r ⊢
    refine done ?_ (big.2.trans (by linarith)) (by linarith [big'.2]) r
    have := (near k (by simp [Op.refs])).1
    have : (|v k - v' k| + q * (top E a : ℚ)) / s ≤ ((E k : ℝ) + q * top E a) / s := div_le_div_of_nonneg_right (by linarith) h1.le
    linarith [big.1]

/-! ## The whole network -/

/-- One step: the first nodes are the memory `s`, each other node is its operation, up to `h`. -/
def Step (N : Net) (h : ℕ → ℝ) (x : ℕ → ℕ) (y s v : ℕ → ℝ) : Prop :=
  (∀ j < N.m, v j = s j) ∧ ∀ i < N.ops.size, |v (N.m + i) - ev x y v (N.ops.getD i (.real 0))| ≤ h (N.m + i)

/-- One step: if the memories are near, all the nodes are. -/
theorem nodes {N P : Net} (hm : N.m = P.m) (hs : N.ops.size = P.ops.size) (pos : ∀ i < N.m + N.ops.size, (0 ≤ E i ∧ 0 ≤ B i) ∧ 0 ≤ η i)
    (all : ∀ i < N.ops.size, (∀ j ∈ (N.ops.getD i (.real 0)).refs, j < N.m + i) ∧ ok E B η (N.m + i) (N.ops.getD i (.real 0)) (P.ops.getD i (.real 0)) = true)
    {x : ℕ → ℕ} {y s v s' v' : ℕ → ℝ} (hy : ∀ k, |y k| ≤ 1) (goes : Step N (fun _ => 0) x y s v) (goes' : Step P (fun k => η k) x y s' v') (old : ∀ j < N.m, Nr E B s s' j) :
    ∀ k < N.m + N.ops.size, Nr E B v v' k := by
  intro k
  induction k using Nat.strong_induction_on with
  | _ k ih =>
    intro hk
    rcases lt_or_ge k N.m with c | c
    · have := old k c
      unfold Nr at this ⊢
      rwa [goes.1 k c, goes'.1 k (hm ▸ c)]
    · obtain ⟨i, rfl⟩ := Nat.exists_eq_add_of_le c
      have hi : i < N.ops.size := by omega
      obtain ⟨before, good⟩ := all i hi
      have e : v (N.m + i) = ev x y v (N.ops.getD i (.real 0)) := sub_eq_zero.1 (abs_nonpos_iff.1 (goes.2 i hi))
      have r := goes'.2 i (hs ▸ hi)
      rw [← hm] at r
      have := ok_sound good (pos _ hk).2 (fun j hj => (pos j ((before j hj).trans hk)).1.1) (fun j hj => (pos j ((before j hj).trans hk)).1.2) hy
        (fun j hj => ih j (before j hj) ((before j hj).trans hk)) r
      unfold Nr
      rwa [e]

/-- **What a yes means.** The network is exact, and the copy errs by `η` at most in each operation. For every stream (`x` letters, `y` numbers in [-1, 1]) of every length, and after any changes
in the memory that keep each pair of numbers within its bounds, every answer of the copy is within `eps`. -/
theorem sound {N P : Net} {eps : ℚ} (h : check E B η N P eps = true) {x : ℕ → ℕ → ℕ} {y s v s' v' : ℕ → ℕ → ℝ} (hy : ∀ t k, |y t k| ≤ 1)
    (goes : ∀ t, Step N (fun _ => 0) (x t) (y t) (s t) (v t)) (goes' : ∀ t, Step P (fun k => η k) (x t) (y t) (s' t) (v' t))
    (start : ∀ j < N.m, Nr E B (s 0) (s' 0) j)
    (after : ∀ t, ∀ j < N.m, (s (t + 1) j = v t (N.next.getD j 0) ∧ s' (t + 1) j = v' t (P.next.getD j 0)) ∨ Nr E B (s (t + 1)) (s' (t + 1)) j) :
    ∀ t, ∀ o ∈ N.out, |v t o - v' t o| ≤ eps := by
  simp only [check, Bool.and_eq_true, beq_iff_eq, List.all_eq_true, List.mem_range, decide_eq_true_eq] at h
  obtain ⟨⟨⟨⟨⟨⟨⟨hm, hs⟩, hn⟩, -⟩, pos⟩, all⟩, back⟩, out⟩ := h
  have nodes := fun t => nodes hm hs pos all (hy t) (goes t) (goes' t)
  have mem : ∀ t, ∀ j < N.m, Nr E B (s t) (s' t) j := by
    intro t
    induction t with
    | zero => exact start
    | succ t ih =>
      intro j hj
      rcases after t j hj with ⟨a, a'⟩ | a
      · obtain ⟨⟨b1, b2⟩, b3⟩ := back j hj
        obtain ⟨n1, n2, n3⟩ := nodes t ih _ b1
        unfold Nr
        rw [a, a', ← hn]
        exact ⟨n1.trans (by exact_mod_cast b2), n2.trans (by exact_mod_cast b3), n3.trans (by exact_mod_cast b3)⟩
      · exact a
  intro t o ho
  obtain ⟨o1, o2⟩ := out o ho
  exact (nodes t (mem t) o o1).1.trans (by exact_mod_cast o2)

end Any

#print axioms Any.mean_near
#print axioms Any.sound
