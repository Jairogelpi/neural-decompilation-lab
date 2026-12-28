import Theory.Glass

/-!
# The check never fails for ever

`Glass.lean` says: if the check says yes, the program is right. Here: **every** glass network with `ρ < 1`, of any size, and **every** `eps > 0` have a
`δ` such that the check says yes to every program whose numbers are within `δ` of those of the network. So a program with few digits, and a proof of one
look at each unit, always exists. How many digits: `δ` is `eps` over a power of the number of units, at worst, so the digits grow in proportion to them.
-/

namespace Glass

structure Quad.Near (δ : ℚ) (k l : Quad) : Prop where
  h0 : |k.c0 - l.c0| ≤ δ
  h1 : |k.c1 - l.c1| ≤ δ
  h2 : |k.c2 - l.c2| ≤ δ
  h3 : |k.c3 - l.c3| ≤ δ
  h4 : |k.c4 - l.c4| ≤ δ
  h5 : |k.c5 - l.c5| ≤ δ

/-- The same wires, and all the numbers within `δ`. -/
structure Piece.Near (δ : ℚ) (u v : Piece) : Prop where
  p : u.p = v.p
  q : u.q = v.q
  wp1 : |v.wp| ≤ 1
  wq1 : |v.wq| ≤ 1
  wp : |u.wp - v.wp| ≤ δ
  wq : |u.wq - v.wq| ≤ δ
  a : u.a.Near δ v.a
  b : u.b.Near δ v.b

theorem near_le {a b δ S : ℚ} (h : |a - b| ≤ δ) (d1 : δ ≤ 1) (s : |a| ≤ S) : |b| ≤ S + 1 := by
  have := abs_sub_abs_le_abs_sub b a
  rw [abs_sub_comm] at this; linarith

theorem far_le {k l : Quad} {δ S ep eq T : ℚ} (h : k.Near δ l) (d1 : δ ≤ 1) (s : k.size ≤ S) (e0 : 0 ≤ ep) (q0 : 0 ≤ eq) (e1 : ep ≤ T) (q1 : eq ≤ T) :
    k.far l ep eq ≤ 6 * δ + 8 * (S + 1) * T := by
  obtain ⟨h0, h1, h2, h3, h4, h5⟩ := h
  have a0 := abs_nonneg k.c0
  have a1 := abs_nonneg k.c1
  have a2 := abs_nonneg k.c2
  have a3 := abs_nonneg k.c3
  have a4 := abs_nonneg k.c4
  have a5 := abs_nonneg k.c5
  simp only [Quad.size] at s
  have b1 := near_le (S := S) h1 d1 (by linarith)
  have b2 := near_le (S := S) h2 d1 (by linarith)
  have b3 := near_le (S := S) h3 d1 (by linarith)
  have b4 := near_le (S := S) h4 d1 (by linarith)
  have b5 := near_le (S := S) h5 d1 (by linarith)
  have S1 : 0 ≤ S + 1 := (abs_nonneg _).trans b1
  have t1 : (|l.c1| + |l.c3| + 2 * |l.c4|) * ep ≤ (4 * (S + 1)) * T := mul_le_mul (by linarith) e1 e0 (by linarith)
  have t2 : (|l.c2| + |l.c3| + 2 * |l.c5|) * eq ≤ (4 * (S + 1)) * T := mul_le_mul (by linarith) q1 q0 (by linarith)
  simp only [Quad.far]; linarith

theorem size_nonneg (k : Quad) : 0 ≤ k.size := by unfold Quad.size; positivity

/-- **For every network and every `eps` there is a number of digits that is enough.** -/
theorem always (N : Net) (r0 : 0 ≤ N.ρ) (r1 : N.ρ < 1) (w : ∀ i < N.units.size, |(N.piece i).wp| ≤ 1 ∧ |(N.piece i).wq| ≤ 1) {eps : ℚ} (pos : 0 < eps) :
    ∃ δ > 0, ∀ P : Net, N.ρ = P.ρ → N.units.size = P.units.size → (∀ i < N.units.size, (N.piece i).Near δ (P.piece i)) →
      (∀ i < N.units.size, |N.c.getD i 0 - P.c.getD i 0| ≤ δ) → |N.d - P.d| ≤ δ → ∃ E : Array ℚ, (∀ i, 0 ≤ E.getD i 0) ∧ check N P E eps = true := by
  classical
  set n := N.units.size with hn
  obtain ⟨S, S0, hS⟩ : ∃ S : ℚ, 0 ≤ S ∧ ∀ i < n, (N.piece i).a.size ≤ S ∧ (N.piece i).b.size ≤ S ∧ |N.c.getD i 0| ≤ S := by
    have f0 : ∀ i, 0 ≤ (N.piece i).a.size + (N.piece i).b.size + |N.c.getD i 0| := fun i => by have := size_nonneg (N.piece i).a; have := size_nonneg (N.piece i).b; positivity
    refine ⟨∑ i ∈ Finset.range n, ((N.piece i).a.size + (N.piece i).b.size + |N.c.getD i 0|), Finset.sum_nonneg fun i _ => f0 i, fun i hi => ?_⟩
    have := Finset.single_le_sum (fun i _ => f0 i) (Finset.mem_range.2 hi)
    have h1 := size_nonneg (N.piece i).a
    have h2 := size_nonneg (N.piece i).b
    have h3 := abs_nonneg (N.c.getD i 0)
    exact ⟨by linarith, by linarith, by linarith⟩
  have g : 0 < 1 - N.ρ := by linarith
  set C : ℚ := 22 + 16 * S with hC
  set B : ℚ := C + 2 * C / (1 - N.ρ) with hB
  have C1 : 1 ≤ C := by linarith
  have BC : C ≤ B := by have : 0 ≤ 2 * C / (1 - N.ρ) := by positivity
                        linarith
  have B1 : 1 ≤ B := C1.trans BC
  have B2 : (1 - N.ρ) * (B - C) = 2 * C := by rw [hB]; field_simp; ring
  set T : ℚ := n * (1 + (S + 1) * B ^ n) + 1 with hT
  have T0 : 0 < T := by positivity
  refine ⟨min 1 (eps / T), lt_min one_pos (by positivity), fun P hr hs near hc hd => ?_⟩
  set δ := min 1 (eps / T) with hδ
  have d0 : 0 < δ := lt_min one_pos (by positivity)
  have d1 : δ ≤ 1 := min_le_left _ _
  have dT : δ * T ≤ eps := by have := min_le_right 1 (eps / T); rwa [le_div_iff₀ T0] at this
  set E : Array ℚ := Array.ofFn (fun i : Fin n => δ * B ^ (i.val + 1)) with hE
  have get : ∀ i < n, E.getD i 0 = δ * B ^ (i + 1) := fun i hi => by simp [hE, Array.getD, hi]
  have E0 : ∀ i, 0 ≤ E.getD i 0 := fun i => by
    by_cases hi : i < n
    · rw [get i hi]; positivity
    · simp [hE, Array.getD, hi]
  refine ⟨E, E0, ?_⟩
  have wire0 : ∀ i j, 0 ≤ wire E i j := fun i j => by unfold wire; split_ifs <;> first | exact le_rfl | exact E0 _
  have wireB : ∀ i < n, ∀ j, wire E i j ≤ δ * B ^ i := fun i hi j => by
    unfold wire; split_ifs with a b
    · positivity
    · rw [get _ (b.trans hi)]; exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ B1 b) d0.le
    · positivity
  have ap : ∀ i < n, ∀ s : ℕ, ∀ x y : ℚ, |x - y| ≤ δ → |y| ≤ 1 → 0 ≤ apart E i s s x y ∧ apart E i s s x y ≤ 2 * (δ * B ^ i) := fun i hi s x y h y1 => by
    have p1 : δ ≤ δ * B ^ i := le_mul_of_one_le_right d0.le (one_le_pow₀ B1)
    have := mul_le_mul y1 (wireB i hi s) (wire0 i s) one_pos.le
    have := mul_nonneg (abs_nonneg y) (wire0 i s)
    simp only [apart, ite_true]
    exact ⟨by positivity, by linarith⟩
  simp only [check, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true, List.mem_range]
  refine ⟨⟨⟨⟨⟨r0, r1.le⟩, hr⟩, hs⟩, fun i hi => ?_⟩, ?_⟩
  · obtain ⟨sa, sb, _⟩ := hS i hi
    have q := near i hi
    have P1 := ap i hi (N.piece i).p _ _ q.wp q.wp1
    have Q1 := ap i hi (N.piece i).q _ _ q.wq q.wq1
    have p1 : δ ≤ δ * B ^ i := le_mul_of_one_le_right d0.le (one_le_pow₀ B1)
    have fa := far_le q.a d1 sa P1.1 Q1.1 P1.2 Q1.2
    have fb := far_le q.b d1 sb P1.1 Q1.1 P1.2 Q1.2
    have big : 6 * δ + 8 * (S + 1) * (2 * (δ * B ^ i)) ≤ C * (δ * B ^ i) := by rw [hC]; nlinarith
    set X := δ * B ^ i with hX
    have X0 : 0 < X := by positivity
    have e : E.getD i 0 = B * X := by rw [get i hi, pow_succ, hX]; ring
    simp only [okPiece, Bool.and_eq_true, Bool.or_eq_true, decide_eq_true_eq, ← q.p, ← q.q, e]
    refine ⟨⟨⟨⟨(w i hi).1, q.wp1⟩, (w i hi).2⟩, q.wq1⟩, Or.inr ⟨(fb.trans big).trans (mul_le_mul_of_nonneg_right BC X0.le), ?_⟩⟩
    have m : N.ρ * min 1 (N.piece i).a.size ≤ N.ρ := mul_le_of_le_one_right r0 (min_le_left _ _)
    have gap : 0 ≤ (B - C) * X := mul_nonneg (by linarith) X0.le
    calc 2 * (N.ρ * (N.piece i).a.far (P.piece i).a _ _) ≤ 2 * (1 * (C * X)) := by
          have h1 := fa.trans big
          have h2 := mul_le_mul_of_nonneg_left h1 r0
          have h3 := mul_le_mul_of_nonneg_right r1.le (by positivity : 0 ≤ C * X)
          linarith
      _ = (1 - N.ρ) * ((B - C) * X) := by rw [← mul_assoc (1 - N.ρ), B2]; ring
      _ ≤ (1 - N.ρ * min 1 (N.piece i).a.size) * ((B - C) * X) := mul_le_mul_of_nonneg_right (by linarith) gap
      _ ≤ _ := mul_le_mul_of_nonneg_left (by linarith [fb.trans big]) (by linarith)
  · rw [total_eq]
    have term : ∀ i ∈ Finset.range n, |N.c.getD i 0 - P.c.getD i 0| + |P.c.getD i 0| * E.getD i 0 ≤ δ * (1 + (S + 1) * B ^ n) := fun i hi => by
      have hi := Finset.mem_range.1 hi
      have c1 := near_le (hc i hi) d1 (hS i hi).2.2
      have e1 : E.getD i 0 ≤ δ * B ^ n := by rw [get i hi]; exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ B1 hi) d0.le
      have := mul_le_mul c1 e1 (E0 i) (by linarith)
      linarith [hc i hi]
    have := Finset.sum_le_sum term
    rw [Finset.sum_const, Finset.card_range, nsmul_eq_mul] at this
    calc _ ≤ n * (δ * (1 + (S + 1) * B ^ n)) + δ := add_le_add this hd
      _ = δ * T := by rw [hT]; ring
      _ ≤ eps := dT

/-- Both halves together: for every network and every `eps`, numbers near enough give a program that is right **for every stream of every length and every
list of changes in the memory**, and the check of one look at each unit says so. -/
theorem every_glass (N : Net) (r0 : 0 ≤ N.ρ) (r1 : N.ρ < 1) (w : ∀ i < N.units.size, |(N.piece i).wp| ≤ 1 ∧ |(N.piece i).wq| ≤ 1) {eps : ℚ} (pos : 0 < eps) :
    ∃ δ > 0, ∀ P : Net, N.ρ = P.ρ → N.units.size = P.units.size → (∀ i < N.units.size, (N.piece i).Near δ (P.piece i)) →
      (∀ i < N.units.size, |N.c.getD i 0 - P.c.getD i 0| ≤ δ) → |N.d - P.d| ≤ δ → (∃ E, check N P E eps = true) ∧
      ∀ (x : ℕ → ℝ), (∀ t, |x t| ≤ 1) → ∀ act : ℕ → ℕ → Option ℝ, (∀ t i v, act t i = some v → |v| ≤ 1) → ∀ t,
        |N.answer (N.mem x act t) - P.answer (P.mem x act t)| ≤ eps := by
  obtain ⟨δ, d0, h⟩ := always N r0 r1 w pos
  refine ⟨δ, d0, fun P a b c d e => ?_⟩
  obtain ⟨E, E0, ok⟩ := h P a b c d e
  exact ⟨⟨E, ok⟩, fun x hx act ha t => (sound N P ok E0 x hx act ha t).2⟩

end Glass

#print axioms Glass.every_glass
