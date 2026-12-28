import Theory.Any
import Theory.LiveCheck

/-! What a form with signs says of a number of the network, and that the rules of `LiveCheck.lean` are right for a sum, a product, a relu, a sigmoid and a tanh. `Live.lean` has the theorem. -/

open Real Finset

namespace Live

/-! ## Lists of unknowns -/

noncomputable def dot : List ℤ → (ℕ → ℝ) → ℝ
  | [], _ => 0
  | a :: l, z => a * z 0 + dot l (fun k => z (k + 1))

/-- The unknowns are in [-1, 1]. -/
def Small (z : ℕ → ℝ) : Prop := ∀ k, |z k| ≤ 1

theorem abs1_nonneg : ∀ g, 0 ≤ abs1 g
  | [] => le_rfl
  | a :: l => add_nonneg (abs_nonneg a) (abs1_nonneg l)

theorem dot_abs : ∀ {g : List ℤ} {z : ℕ → ℝ}, Small z → |dot g z| ≤ abs1 g
  | [], _, _ => by simp [dot, abs1]
  | a :: l, z, h => by
    have := dot_abs (g := l) (z := fun k => z (k + 1)) fun k => h (k + 1)
    simp only [dot, abs1]; push_cast
    refine (abs_add_le _ _).trans (add_le_add ?_ this)
    rw [abs_mul]; exact mul_le_of_le_one_right (abs_nonneg _) (h 0)

theorem dot_map (w : ℤ) : ∀ (g : List ℤ) (z : ℕ → ℝ), dot (g.map (w * ·)) z = w * dot g z
  | [], _ => by simp [dot]
  | a :: l, z => by simp only [List.map_cons, dot, dot_map w l]; push_cast; ring

theorem dot_axpy (w : ℤ) : ∀ (a b : List ℤ) (z : ℕ → ℝ), dot (axpy w a b) z = w * dot a z + dot b z
  | [], b, z => by simp [axpy, dot]
  | x :: a, [], z => by simp only [axpy, dot_map]; simp [dot]
  | x :: a, y :: b, z => by simp only [axpy, dot, dot_axpy w a b]; push_cast; ring

theorem len_axpy (w : ℤ) {u : ℕ} : ∀ {a b : List ℤ}, a.length ≤ u → b.length ≤ u → (axpy w a b).length ≤ u
  | [], b, _, h => by simpa [axpy] using h
  | x :: a, [], h, _ => by simpa [axpy] using h
  | x :: a, y :: b, h, h' => by
    obtain ⟨u, rfl⟩ : ∃ n, u = n + 1 := ⟨u - 1, by simp at h; omega⟩
    simp only [List.length_cons, add_le_add_iff_right] at h h'
    simpa [axpy] using len_axpy w h h'

theorem dot_append : ∀ (a b : List ℤ) (z : ℕ → ℝ), dot (a ++ b) z = dot a z + dot b (fun k => z (k + a.length))
  | [], b, z => by simp [dot]
  | x :: a, b, z => by
    simp only [List.cons_append, dot, dot_append a b, List.length_cons]
    simp only [add_assoc, add_comm, add_left_comm]

theorem dot_congr : ∀ {g : List ℤ} {z z' : ℕ → ℝ}, (∀ k < g.length, z k = z' k) → dot g z = dot g z'
  | [], _, _, _ => rfl
  | a :: l, z, z', h => by
    simp only [dot, h 0 (by simp)]
    rw [dot_congr (g := l) fun k hk => h (k + 1) (by simpa using hk)]

theorem dot_zeros : ∀ (n : ℕ) (z : ℕ → ℝ), dot (List.replicate n 0) z = 0
  | 0, _ => rfl
  | n + 1, z => by simp [List.replicate_succ, dot, dot_zeros n]

theorem dot_ofFn : ∀ {n : ℕ} (w : Fin n → ℤ) (g : Fin n → List ℤ) (z : ℕ → ℝ), dot (combine (List.ofFn w) (List.ofFn g)) z = ∑ i, (w i : ℝ) * dot (g i) z
  | 0, w, g, z => by simp [combine, dot]
  | n + 1, w, g, z => by
    simp only [List.ofFn_succ, combine, dot_axpy, Fin.sum_univ_succ]
    rw [dot_ofFn]

theorem len_ofFn {u : ℕ} : ∀ {n : ℕ} {w : Fin n → ℤ} {g : Fin n → List ℤ}, (∀ i, (g i).length ≤ u) → (combine (List.ofFn w) (List.ofFn g)).length ≤ u
  | 0, w, g, _ => by simp [combine]
  | n + 1, w, g, h => by
    simp only [List.ofFn_succ, combine]
    exact len_axpy _ (h 0) (len_ofFn fun i => h i.succ)

theorem most_nonneg : ∀ l, 0 ≤ most l
  | [] => le_rfl
  | _ :: l => (most_nonneg l).trans (le_max_right _ _)

theorem le_most : ∀ {l : List ℤ} {a : ℤ}, a ∈ l → a ≤ most l
  | b :: l, a, h => by
    rcases List.mem_cons.1 h with h | h
    · subst h; exact le_max_left _ _
    · exact (le_most h).trans (le_max_right _ _)

theorem le_most_ofFn {n : ℕ} (f : Fin n → ℤ) (i : Fin n) : f i ≤ most (List.ofFn f) := le_most (List.mem_ofFn.2 ⟨i, rfl⟩)

/-! ## What a form says -/

variable {D T : ℤ} {u : ℕ} {z : ℕ → ℝ}

/-- `f` is right about the number `v`. -/
structure Says (D : ℤ) (u : ℕ) (z : ℕ → ℝ) (f : Form) (v : ℝ) : Prop where
  len : f.g.length ≤ u
  lin : |D * v - (f.c + dot f.g z)| ≤ f.r
  all : |D * v - f.c| ≤ f.m

theorem form_says (hz : Small z) {c r : ℤ} {g : List ℤ} {v : ℝ} (len : g.length ≤ u) (h : |D * v - (c + dot g z)| ≤ r) : Says D u z (form c g r) v := by
  refine ⟨len, h, ?_⟩
  have := dot_abs (g := g) hz
  simp only [form]; push_cast
  rw [show D * v - (c : ℝ) = dot g z + (D * v - (c + dot g z)) by ring]
  exact (abs_add_le _ _).trans (add_le_add this h)

theorem floor_near {T : ℤ} (hT : 0 < T) (a : ℤ) : |(a : ℝ) - T * (a / T : ℤ)| ≤ T := by
  have h1 := Int.emod_nonneg a hT.ne'
  have h2 := Int.emod_lt_of_pos a hT
  have e : (a : ℝ) - T * (a / T : ℤ) = ((a % T : ℤ) : ℝ) := by rw [Int.emod_def]; push_cast; ring
  rw [e, abs_of_nonneg (by exact_mod_cast h1)]
  exact_mod_cast h2.le

theorem dot_floor {T : ℤ} (hT : 0 < T) : ∀ {g : List ℤ} {z : ℕ → ℝ}, Small z → |dot g z - T * dot (g.map (· / T)) z| ≤ T * g.length
  | [], _, _ => by simp [dot]
  | a :: l, z, h => by
    have ih := dot_floor hT (g := l) (z := fun k => z (k + 1)) fun k => h (k + 1)
    simp only [List.map_cons, dot, List.length_cons]; push_cast
    have e : |((a : ℝ) - T * (a / T : ℤ)) * z 0| ≤ T := by
      rw [abs_mul]; exact (mul_le_of_le_one_right (abs_nonneg _) (h 0)).trans (floor_near hT a)
    rw [show (a : ℝ) * z 0 + dot l (fun k => z (k + 1)) - T * ((a / T : ℤ) * z 0 + dot (l.map (· / T)) fun k => z (k + 1)) =
      ((a : ℝ) - T * (a / T : ℤ)) * z 0 + (dot l (fun k => z (k + 1)) - T * dot (l.map (· / T)) fun k => z (k + 1)) by ring]
    linarith [abs_add_le (((a : ℝ) - T * (a / T : ℤ)) * z 0) (dot l (fun k => z (k + 1)) - T * dot (l.map (· / T)) fun k => z (k + 1))]

theorem shrink_says (hz : Small z) {T : ℤ} (hT : 0 < T) {c r : ℤ} {g : List ℤ} {v : ℝ} (len : g.length ≤ u) (h : |T * (D * v) - (c + dot g z)| ≤ r) :
    Says D u z (shrink T c g r) v := by
  refine form_says hz (by simpa using len) ?_
  have T0 : (0 : ℝ) < T := by exact_mod_cast hT
  have a1 := floor_near hT c
  have a2 := dot_floor hT (g := g) hz
  have a3 : (r : ℝ) ≤ T * ((r / T : ℤ) + 1) := by exact_mod_cast (Int.lt_mul_ediv_self_add hT).le.trans (by rw [mul_add, mul_one])
  refine le_of_mul_le_mul_left ?_ T0
  rw [← abs_of_pos T0, ← abs_mul, abs_of_pos T0]
  push_cast
  rw [show (T : ℝ) * (D * v - ((c / T : ℤ) + dot (g.map (· / T)) z)) = (T * (D * v) - (c + dot g z)) + (c - T * (c / T : ℤ)) + (dot g z - T * dot (g.map (· / T)) z) by ring]
  refine (abs_add_three _ _ _).trans ?_
  push_cast at a3
  nlinarith

/-! ## Sums, products -/

theorem floor_real (q : ℚ) : ((⌊q⌋ : ℤ) : ℝ) ≤ (q : ℝ) := by exact_mod_cast Int.floor_le q
theorem lt_floor_real (q : ℚ) : (q : ℝ) < ((⌊q⌋ : ℤ) : ℝ) + 1 := by exact_mod_cast Int.lt_floor_add_one q
theorem ceil_real (q : ℚ) : (q : ℝ) ≤ ((⌈q⌉ : ℤ) : ℝ) := by exact_mod_cast Int.le_ceil q

theorem near_near (T : ℤ) (w : ℚ) : 2 * |(T : ℝ) * w - near T w| ≤ 1 := by
  have h1 : ((near T w : ℤ) : ℝ) ≤ ((w * T + 1 / 2 : ℚ) : ℝ) := floor_real _
  have h2 : ((w * T + 1 / 2 : ℚ) : ℝ) < (near T w : ℤ) + 1 := lt_floor_real _
  push_cast at h1 h2
  have : |(T : ℝ) * w - near T w| ≤ 1 / 2 := abs_le.2 ⟨by linarith, by linarith⟩
  linarith

theorem loss_near (T : ℤ) {l : List ℚ} {w : ℚ} (h : w ∈ l) : 2 * |(T : ℝ) * w - near T w| ≤ loss T l := by
  unfold loss
  split_ifs with c
  · have := of_decide_eq_true (List.all_eq_true.1 c w h)
    have : (w : ℝ) * T = near T w := by exact_mod_cast this
    simp [← this, mul_comm]
  · simpa using near_near T w

theorem loss_nonneg (T : ℤ) (l : List ℚ) : 0 ≤ loss T l := by unfold loss; split_ifs <;> simp

theorem lin_says {F : ℕ → Form} {v : ℕ → ℝ} {s : ℤ} (hs : 0 ≤ s) : ∀ {a : List (ℕ × ℚ)}, (∀ p ∈ a, 2 * |(T : ℝ) * p.2 - near T p.2| ≤ s) → (∀ k ∈ a.map Prod.fst, Says D u z (F k) (v k)) →
    (linG F (a.map fun p => (p.1, near T p.2))).length ≤ u ∧
      2 * |T * (D * (a.map fun p => (p.2 : ℝ) * v p.1).sum) - (linC F (a.map fun p => (p.1, near T p.2)) + dot (linG F (a.map fun p => (p.1, near T p.2))) z)| ≤ linR F s (a.map fun p => (p.1, near T p.2))
  | [], _, _ => by simp [linG, linC, linR, dot]
  | p :: l, hw, h => by
    obtain ⟨n, ih⟩ := lin_says hs (a := l) (fun q hq => hw q (List.mem_cons_of_mem _ hq)) fun k hk => h k (by simp only [List.map_cons, List.mem_cons]; exact Or.inr hk)
    have f := h p.1 (by simp)
    have w := hw p (by simp)
    simp only [List.map_cons, linG, linC, linR, List.sum_cons, dot_axpy]
    refine ⟨len_axpy _ f.len n, ?_⟩
    push_cast
    set q := near T p.2
    set S := (l.map fun p => (p.2 : ℝ) * v p.1).sum
    have big : |(D : ℝ) * v p.1| ≤ |((F p.1).c : ℝ)| + (F p.1).m := by have := abs_sub_abs_le_abs_sub (D * v p.1) ((F p.1).c : ℝ); linarith [f.all]
    have s0 : (0 : ℝ) ≤ s := by exact_mod_cast hs
    have a1 : 2 * |(T * (p.2 : ℝ) - q) * (D * v p.1)| ≤ s * (|((F p.1).c : ℝ)| + (F p.1).m) := by
      rw [abs_mul, ← mul_assoc]; exact mul_le_mul w big (abs_nonneg _) s0
    have a2 : |(q : ℝ) * (D * v p.1 - ((F p.1).c + dot (F p.1).g z))| ≤ |(q : ℝ)| * (F p.1).r := by rw [abs_mul]; exact mul_le_mul_of_nonneg_left f.lin (abs_nonneg _)
    rw [show (T : ℝ) * (D * (p.2 * v p.1 + S)) - (q * (F p.1).c + linC F (l.map fun p => (p.1, near T p.2)) + (q * dot (F p.1).g z + dot (linG F (l.map fun p => (p.1, near T p.2))) z)) =
      (T * (p.2 : ℝ) - q) * (D * v p.1) + q * (D * v p.1 - ((F p.1).c + dot (F p.1).g z)) + (T * (D * S) - (linC F (l.map fun p => (p.1, near T p.2)) + dot (linG F (l.map fun p => (p.1, near T p.2))) z)) by ring]
    linarith [abs_add_three ((T * (p.2 : ℝ) - q) * (D * v p.1)) (q * (D * v p.1 - ((F p.1).c + dot (F p.1).g z)))
      (T * (D * S) - (linC F (l.map fun p => (p.1, near T p.2)) + dot (linG F (l.map fun p => (p.1, near T p.2))) z))]

theorem half_up (a : ℤ) : (a : ℝ) / 2 ≤ ((a / 2 + 1 : ℤ) : ℝ) := by
  have : a ≤ 2 * (a / 2 + 1) := by omega
  have : (a : ℝ) ≤ 2 * ((a / 2 + 1 : ℤ) : ℝ) := by exact_mod_cast this
  linarith

theorem add_says (hz : Small z) {f g : Form} {x y : ℝ} (w : ℤ) (a : Says D u z f x) (b : Says D u z g y) : Says D u z (addF w f g) (w * x + y) := by
  refine form_says hz (len_axpy _ a.len b.len) ?_
  rw [dot_axpy]; push_cast
  rw [show (D : ℝ) * (w * x + y) - (w * f.c + g.c + (w * dot f.g z + dot g.g z)) = w * (D * x - (f.c + dot f.g z)) + (D * y - (g.c + dot g.g z)) by ring]
  refine (abs_add_le _ _).trans (add_le_add ?_ b.lin)
  rw [abs_mul]; exact mul_le_mul_of_nonneg_left a.lin (abs_nonneg _)

theorem mul_says (hz : Small z) (hD : 0 < D) {f g : Form} {x y : ℝ} (a : Says D u z f x) (b : Says D u z g y) : Says D u z (mulF D f g) (x * y) := by
  refine shrink_says hz hD (len_axpy _ b.len (by simpa using a.len)) ?_
  rw [dot_axpy, dot_map]; push_cast
  rw [show (D : ℝ) * (D * (x * y)) - (f.c * g.c + (f.c * dot g.g z + g.c * dot f.g z)) =
    f.c * (D * y - (g.c + dot g.g z)) + g.c * (D * x - (f.c + dot f.g z)) + (D * x - f.c) * (D * y - g.c) by ring]
  refine (abs_add_three _ _ _).trans (add_le_add_three ?_ ?_ ?_)
  · rw [abs_mul]; exact mul_le_mul_of_nonneg_left b.lin (abs_nonneg _)
  · rw [abs_mul]; exact mul_le_mul_of_nonneg_left a.lin (abs_nonneg _)
  · rw [abs_mul]; exact mul_le_mul a.all b.all (abs_nonneg _) ((abs_nonneg _).trans a.all)

theorem relu_says (hz : Small z) (hD : 0 < D) {f : Form} {x : ℝ} (a : Says D u z f x) : Says D u z (reluF f) (max x 0) := by
  have D0 : (0 : ℝ) < D := by exact_mod_cast hD
  have h := abs_le.1 a.all
  unfold reluF
  split_ifs with c1 c2
  · have c1 : (f.m : ℝ) ≤ f.c := by exact_mod_cast c1
    have : 0 ≤ x := le_of_mul_le_mul_left (by linarith : (D : ℝ) * 0 ≤ D * x) D0
    rwa [max_eq_left this]
  · have c2 : (f.c : ℝ) ≤ -f.m := by exact_mod_cast c2
    have : x ≤ 0 := le_of_mul_le_mul_left (by linarith : (D : ℝ) * x ≤ D * 0) D0
    rw [max_eq_right this]
    exact form_says hz (by simp) (by simp [dot])
  · refine form_says hz (by simp) ?_
    have e : (D : ℝ) * max x 0 = max (D * x) 0 := by rw [mul_max_of_nonneg _ _ D0.le, mul_zero]
    have := abs_max_sub_max_le_abs ((D : ℝ) * x) f.c 0
    simp only [dot, add_zero]
    rw [e]; push_cast
    exact this.trans a.all

/-! ## The exponential and the sigmoid, with whole numbers -/

theorem expQ_near {y : ℚ} (h : |y| ≤ 1) : |exp (y : ℝ) - (expQ y : ℚ)| ≤ 1 / 2 ^ 58 := by
  have h' : |(y : ℝ)| ≤ 1 := by exact_mod_cast h
  have b := Real.exp_bound h' (n := 20) (by norm_num)
  have p : |(y : ℝ)| ^ 20 ≤ 1 := pow_le_one₀ (abs_nonneg _) h'
  have b : |exp (y : ℝ) - ∑ m ∈ range 20, (y : ℝ) ^ m / (m.factorial : ℝ)| ≤ 1 / 2 ^ 60 := by
    refine b.trans ((mul_le_mul_of_nonneg_right p (by positivity)).trans ?_)
    norm_num [Nat.factorial]
  set S : ℚ := ∑ i ∈ range 20, y ^ i / (i.factorial : ℚ) with hS
  have e : (∑ m ∈ range 20, (y : ℝ) ^ m / (m.factorial : ℝ)) = (S : ℝ) := by rw [hS]; push_cast; rfl
  rw [e] at b
  set R : ℤ := ⌊S * 2 ^ 60⌋ with hR
  have h1 : (R : ℝ) ≤ (S : ℝ) * 2 ^ 60 := by have := floor_real (S * 2 ^ 60); rw [← hR] at this; push_cast at this; exact this
  have h2 : (S : ℝ) * 2 ^ 60 < (R : ℝ) + 1 := by have := lt_floor_real (S * 2 ^ 60); rw [← hR, Rat.cast_mul] at this; norm_num at this ⊢; linarith
  have e2 : ((expQ y : ℚ) : ℝ) = (R : ℝ) / 2 ^ 60 := by
    have : expQ y = (R : ℚ) / 2 ^ 60 := by rw [hR, hS, expQ]
    rw [this]; norm_num
  have c : |(S : ℝ) - (expQ y : ℚ)| ≤ 1 / 2 ^ 60 := by
    rw [e2, abs_le]
    constructor
    · have : (R : ℝ) / 2 ^ 60 ≤ S := by rw [div_le_iff₀ (by positivity)]; exact h1
      have : (0 : ℝ) ≤ 1 / 2 ^ 60 := by positivity
      linarith
    · have : (S : ℝ) ≤ ((R : ℝ) + 1) / 2 ^ 60 := by rw [le_div_iff₀ (by positivity)]; exact h2.le
      rw [add_div] at this; linarith
  have := abs_sub_le (exp (y : ℝ)) S (expQ y : ℚ)
  have : (1 : ℝ) / 2 ^ 60 + 1 / 2 ^ 60 ≤ 1 / 2 ^ 58 := by norm_num
  linarith

theorem expI_says (hD : 0 < D) (c : ℤ) : 0 ≤ (expI D c).1 ∧ ((expI D c).1 : ℝ) ≤ D * exp (c / D) ∧ D * exp ((c : ℝ) / D) ≤ (expI D c).1 + (expI D c).2 := by
  have D0 : (0 : ℝ) < D := by exact_mod_cast hD
  set x : ℚ := c / D with hx
  set M : ℕ := 2 ^ (Nat.log2 ⌈|x|⌉₊ + 1) with hM
  have M0 : (0 : ℚ) < M := by rw [hM]; positivity
  have big : |x| ≤ M := (Nat.le_ceil _).trans (by exact_mod_cast (Nat.lt_log2_self (n := ⌈|x|⌉₊)).le)
  have y1 : |x / M| ≤ 1 := by rw [abs_div, abs_of_pos M0, div_le_one M0]; exact big
  have near := abs_le.1 (expQ_near y1)
  set q := expQ (x / M) with hq
  have e : exp ((c : ℝ) / D) = exp ((x / M : ℚ) : ℝ) ^ M := by
    have M0' : (M : ℝ) ≠ 0 := by exact_mod_cast M0.ne'
    rw [← Real.exp_nat_mul]; congr 1; push_cast; rw [hx]; push_cast; field_simp
  have low : (0 : ℝ) ≤ (q : ℝ) - 1 / 2 ^ 58 := by
    have a1 : exp (-1 : ℝ) ≤ exp ((x / M : ℚ) : ℝ) := exp_le_exp.2 (by have := (abs_le.1 y1).1; exact_mod_cast this)
    have a2 : (1 : ℝ) / 3 ≤ exp (-1) := by
      rw [Real.exp_neg, ← one_div]; exact one_div_le_one_div_of_le (exp_pos _) (by linarith [Real.exp_one_lt_d9])
    have : (1 : ℝ) / 2 ^ 58 + 1 / 2 ^ 58 ≤ 1 / 3 := by norm_num
    linarith [near.2]
  have l1 : ((q : ℝ) - 1 / 2 ^ 58) ^ M ≤ exp ((x / M : ℚ) : ℝ) ^ M := pow_le_pow_left₀ low (by linarith [near.1]) _
  have l2 : exp ((x / M : ℚ) : ℝ) ^ M ≤ ((q : ℝ) + 1 / 2 ^ 58) ^ M := pow_le_pow_left₀ (exp_pos _).le (by linarith [near.2]) _
  set t : ℤ := ⌊(D : ℚ) * (q - 1 / 2 ^ 58) ^ M⌋ with ht
  set c' : ℤ := ⌈(D : ℚ) * (q + 1 / 2 ^ 58) ^ M⌉ with hc'
  have f1 : (t : ℝ) ≤ D * ((q : ℝ) - 1 / 2 ^ 58) ^ M := by have := floor_real ((D : ℚ) * (q - 1 / 2 ^ 58) ^ M); rw [← ht] at this; push_cast at this; exact this
  have f2 : (D : ℝ) * ((q : ℝ) + 1 / 2 ^ 58) ^ M ≤ (c' : ℝ) := by have := ceil_real ((D : ℚ) * (q + 1 / 2 ^ 58) ^ M); rw [← hc'] at this; push_cast at this; exact this
  have low' : (0 : ℚ) ≤ q - 1 / 2 ^ 58 := by
    have : ((0 : ℚ) : ℝ) ≤ ((q - 1 / 2 ^ 58 : ℚ) : ℝ) := by push_cast; exact low
    exact Rat.cast_le.1 this
  have D0' : (0 : ℚ) ≤ D := by exact_mod_cast hD.le
  have e1 : (expI D c).1 = t := rfl
  have e2 : (expI D c).2 = c' - t := rfl
  rw [e1, e2, e]
  refine ⟨Int.floor_nonneg.2 (mul_nonneg D0' (pow_nonneg low' _)), f1.trans (mul_le_mul_of_nonneg_left l1 D0.le), ?_⟩
  rw [Int.cast_sub]
  linarith [mul_le_mul_of_nonneg_left l2 D0.le]

theorem sigI_says (hD : 0 < D) (c : ℤ) : 0 ≤ (sigI D c).1 ∧ ((sigI D c).1 : ℝ) ≤ D * sigmoid (c / D) ∧ D * sigmoid ((c : ℝ) / D) ≤ (sigI D c).1 + (sigI D c).2 := by
  have D0 : (0 : ℝ) < D := by exact_mod_cast hD
  obtain ⟨h0, h1, h2⟩ := expI_says hD (-c)
  set lo := (expI D (-c)).1
  set w := (expI D (-c)).2
  have e1 : (sigI D c).1 = D * D / (D + lo + w) := rfl
  have e2 : (sigI D c).2 = D * D / (D + lo) + 1 - D * D / (D + lo + w) := rfl
  have h0' : (0 : ℝ) ≤ lo := by exact_mod_cast h0
  have E0 : (0 : ℝ) < D * exp ((-c : ℤ) / D : ℝ) := mul_pos D0 (exp_pos _)
  have s : (D : ℝ) * sigmoid (c / D) = D * D / (D + D * exp ((-c : ℤ) / D : ℝ)) := by
    rw [sigmoid_def, show (((-c : ℤ) : ℝ) / D) = -((c : ℝ) / D) by push_cast; ring]
    have : (0 : ℝ) < 1 + exp (-((c : ℝ) / D)) := by positivity
    field_simp
  have p1 : 0 < D + lo + w := by have : (0 : ℝ) < D + lo + w := by linarith
                                 exact_mod_cast this
  have p2 : 0 < D + lo := by linarith
  have p1' : (0 : ℝ) < D + lo + w := by exact_mod_cast p1
  have p2' : (0 : ℝ) < D + lo := by exact_mod_cast p2
  have a1 : ((D * D / (D + lo + w) : ℤ) : ℝ) ≤ D * D / (D + lo + w) := by
    rw [le_div_iff₀ p1']; exact_mod_cast Int.ediv_mul_le (D * D) p1.ne'
  have a2 : (D : ℝ) * D / (D + lo) ≤ ((D * D / (D + lo) : ℤ) : ℝ) + 1 := by
    rw [div_le_iff₀ p2']; have := (Int.lt_ediv_add_one_mul_self (D * D) p2).le; exact_mod_cast this
  have DD : (0 : ℝ) ≤ D * D := by positivity
  rw [e1, e2, s]
  refine ⟨Int.ediv_nonneg (mul_nonneg hD.le hD.le) p1.le, a1.trans (div_le_div_of_nonneg_left DD (by linarith) (by linarith)), ?_⟩
  push_cast
  have := div_le_div_of_nonneg_left DD p2' (by linarith : (D : ℝ) + lo ≤ D + D * exp ((-c : ℤ) / D : ℝ))
  push_cast at this
  linarith

/-- A curve that bends `K` at most is near its tangent. -/
theorem tangent {f f' : ℝ → ℝ} {K : ℝ} (hf : ∀ x, HasDerivAt f (f' x) x) (hK : ∀ a b, |f' a - f' b| ≤ K * |a - b|) (a b : ℝ) : |f b - f a - f' a * (b - a)| ≤ K / 2 * (b - a) ^ 2 := by
  have path : ∀ t : ℝ, HasDerivAt (fun t => f (a + t * (b - a)) - f a - t * (f' a * (b - a))) ((f' (a + t * (b - a)) - f' a) * (b - a)) t := fun t => by
    have h1 : HasDerivAt (fun t : ℝ => a + t * (b - a)) (b - a) t := by simpa using ((hasDerivAt_id t).mul_const (b - a)).const_add a
    have h2 := ((hf (a + t * (b - a))).comp t h1).sub_const (f a)
    have h3 := h2.sub ((hasDerivAt_id t).mul_const (f' a * (b - a)))
    exact h3.congr_deriv (by ring)
  have B : ∀ t : ℝ, HasDerivAt (fun t => K / 2 * (b - a) ^ 2 * t ^ 2) (K * (b - a) ^ 2 * t) t := fun t => by
    have := ((hasDerivAt_id t).pow 2).const_mul (K / 2 * (b - a) ^ 2)
    exact this.congr_deriv (by simp; ring)
  have := image_norm_le_of_norm_deriv_right_le_deriv_boundary (a := (0 : ℝ)) (b := 1) (fun t _ => (path t).continuousAt.continuousWithinAt) (fun t _ => (path t).hasDerivWithinAt)
    (B := fun t => K / 2 * (b - a) ^ 2 * t ^ 2) (B' := fun t => K * (b - a) ^ 2 * t) (by simp) B (fun t ht => ?_) (Set.right_mem_Icc.2 zero_le_one)
  · simpa using this
  · rw [Real.norm_eq_abs, abs_mul]
    have := mul_le_mul_of_nonneg_right (hK (a + t * (b - a)) a) (abs_nonneg (b - a))
    rw [show a + t * (b - a) - a = t * (b - a) by ring, abs_mul, abs_of_nonneg ht.1] at this
    refine this.trans (le_of_eq ?_)
    rw [← sq_abs (b - a)]; ring

theorem sig_deriv (x : ℝ) : HasDerivAt sigmoid (sigmoid x * (1 - sigmoid x)) x := by
  have := (differentiableAt_sigmoid (x := x)).hasDerivAt
  rwa [deriv_sigmoid] at this

/-- The slope of the sigmoid changes by a tenth at most. -/
theorem sig_bend (a b : ℝ) : |sigmoid a * (1 - sigmoid a) - sigmoid b * (1 - sigmoid b)| ≤ 1 / 10 * |a - b| := by
  have d : ∀ x : ℝ, HasDerivAt (fun x => sigmoid x * (1 - sigmoid x)) (sigmoid x * (1 - sigmoid x) * (1 - 2 * sigmoid x)) x := fun x => by
    have := (sig_deriv x).mul ((sig_deriv x).const_sub 1)
    exact this.congr_deriv (by ring)
  have h := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (s := Set.univ) (C := 1 / 10) (fun x _ => (d x).hasDerivWithinAt) (fun x _ => ?_) convex_univ (Set.mem_univ b) (Set.mem_univ a)
  · simpa only [Real.norm_eq_abs] using h
  · have h0 := sigmoid_pos x; have h1 := sigmoid_lt_one x
    rw [Real.norm_eq_abs, abs_le]
    set p := sigmoid x
    constructor
    · nlinarith [mul_nonneg h0.le (sq_nonneg (p - 789 / 1000)), mul_nonneg (sub_nonneg.2 h1.le) (sq_nonneg (p - 789 / 1000))]
    · nlinarith [mul_nonneg h0.le (sq_nonneg (p - 211 / 1000)), mul_nonneg (sub_nonneg.2 h1.le) (sq_nonneg (p - 211 / 1000))]

theorem sig_tangent (x y : ℝ) : |sigmoid y - sigmoid x - sigmoid x * (1 - sigmoid x) * (y - x)| ≤ (y - x) ^ 2 / 20 := by
  have := tangent sig_deriv sig_bend x y
  linarith

theorem sig_says (hz : Small z) (hD : 0 < D) {f : Form} {x : ℝ} (a : Says D u z f x) : Says D u z (sigF D f) (sigmoid x) := by
  have D0 : (0 : ℝ) < D := by exact_mod_cast hD
  obtain ⟨t0, t1, t2⟩ := sigI_says hD f.c
  set t := (sigI D f.c).1
  set e := (sigI D f.c).2
  refine shrink_says hz (by positivity) (by simpa using a.len) ?_
  rw [dot_map]; push_cast
  set y : ℝ := f.c / D
  set p := D * sigmoid y
  have t0' : (0 : ℝ) ≤ t := by exact_mod_cast t0
  have p1 : p ≤ D := by have := (sigmoid_lt_one y).le; nlinarith
  have p0 : 0 ≤ p := t0'.trans t1
  have tD : (t : ℝ) ≤ D := t1.trans p1
  have m0 : (0 : ℝ) ≤ f.m := (abs_nonneg _).trans a.all
  have r0 : (0 : ℝ) ≤ f.r := (abs_nonneg _).trans a.lin
  have q0 : (0 : ℝ) ≤ 20 * t * (D - t) := by have := sub_nonneg.2 tD; positivity
  set α := (D : ℝ) * x - f.c with hα
  have hx : x - y = α / D := by simp only [y, hα]; field_simp
  have tan := sig_tangent y x
  rw [hx] at tan
  have k1 : |20 * (D : ℝ) * D * (D * sigmoid x) - 20 * D * D * p - 20 * p * (D - p) * α| ≤ D * f.m * f.m := by
    have e1 : 20 * (D : ℝ) * D * (D * sigmoid x) - 20 * D * D * p - 20 * p * (D - p) * α = 20 * D * D * D * (sigmoid x - sigmoid y - sigmoid y * (1 - sigmoid y) * (α / D)) := by
      simp only [p]; field_simp
    rw [e1, abs_mul, abs_of_nonneg (by positivity)]
    have sq : α ^ 2 ≤ f.m * f.m := by rw [← sq_abs]; nlinarith [a.all, abs_nonneg α]
    calc 20 * (D : ℝ) * D * D * |sigmoid x - sigmoid y - sigmoid y * (1 - sigmoid y) * (α / D)| ≤ 20 * D * D * D * ((α / D) ^ 2 / 20) := mul_le_mul_of_nonneg_left tan (by positivity)
      _ = D * α ^ 2 := by field_simp
      _ ≤ D * (f.m * f.m) := mul_le_mul_of_nonneg_left sq D0.le
      _ = _ := by ring
  have k2 : |20 * (p * (D - p) - t * (D - t)) * α| ≤ 20 * D * e * f.m := by
    have e1 : p * (D - p) - t * (D - t) = (p - t) * (D - p - t) := by ring
    have b1 : |p - t| ≤ e := by rw [abs_of_nonneg (by linarith)]; linarith
    have b2 : |D - p - t| ≤ D := abs_le.2 ⟨by linarith, by linarith⟩
    have : |(p - t) * (D - p - t)| ≤ e * D := by rw [abs_mul]; exact mul_le_mul b1 b2 (abs_nonneg _) ((abs_nonneg _).trans b1)
    rw [abs_mul, abs_mul, e1, abs_of_pos (by norm_num : (0 : ℝ) < 20)]
    calc 20 * |(p - t) * (D - p - t)| * |α| ≤ 20 * (e * D) * f.m := mul_le_mul (by linarith) a.all (abs_nonneg _) (by linarith [(abs_nonneg _).trans this])
      _ = _ := by ring
  have k3 : |20 * (t : ℝ) * (D - t) * (α - dot f.g z)| ≤ 20 * t * (D - t) * f.r := by
    rw [abs_mul, abs_of_nonneg q0]; refine mul_le_mul_of_nonneg_left ?_ q0
    rw [hα, show (D : ℝ) * x - f.c - dot f.g z = D * x - (f.c + dot f.g z) by ring]; exact a.lin
  have k4 : |20 * (D : ℝ) * D * (p - t)| ≤ 20 * D * D * e := by
    rw [abs_mul, abs_of_nonneg (by positivity)]; exact mul_le_mul_of_nonneg_left (by rw [abs_of_nonneg (by linarith)]; linarith) (by positivity)
  rw [show 20 * (D : ℝ) * D * (D * sigmoid x) - (20 * D * D * t + 20 * t * (D - t) * dot f.g z) = (20 * D * D * (D * sigmoid x) - 20 * D * D * p - 20 * p * (D - p) * α) +
    20 * (p * (D - p) - t * (D - t)) * α + 20 * t * (D - t) * (α - dot f.g z) + 20 * D * D * (p - t) by ring]
  have s1 := abs_add_le ((20 * (D : ℝ) * D * (D * sigmoid x) - 20 * D * D * p - 20 * p * (D - p) * α) + 20 * (p * (D - p) - t * (D - t)) * α + 20 * t * (D - t) * (α - dot f.g z)) (20 * D * D * (p - t))
  have s2 := abs_add_three (20 * (D : ℝ) * D * (D * sigmoid x) - 20 * D * D * p - 20 * p * (D - p) * α) (20 * (p * (D - p) - t * (D - t)) * α) (20 * t * (D - t) * (α - dot f.g z))
  linarith

theorem tanh_says (hz : Small z) (hD : 0 < D) {f : Form} {x : ℝ} (a : Says D u z f x) : Says D u z (tanhF D f) (Real.tanh x) := by
  have one : Says D u z ⟨-D, [], 0, 0⟩ (-1) := ⟨by simp, by simp [dot], by simp⟩
  have := add_says hz 2 (sig_says hz hD (add_says hz 1 a a)) one
  rw [Qrnn.tanh_eq, show 2 * sigmoid (2 * x) - 1 = ((2 : ℤ) : ℝ) * sigmoid (((1 : ℤ) : ℝ) * x + x) + -1 by push_cast; rw [show 1 * x + x = 2 * x by ring]; ring]
  exact this

end Live
