import Theory.LiveRules

/-! Attention and the norm in `Live.lean`: what they give to first order in the errors, with their signs, and how large the rest can be. -/

open Real Finset

namespace Live

variable {D T : ℤ} {u : ℕ} {z : ℕ → ℝ}

/-! ## Attention -/

/-- Weights `E i exp (h i)`, that are known up to `δ` in the score, on numbers that are `d i` up to `ε`: how far the mean is from what is seen to first order. -/
theorem mean_first {ι : Type*} [Fintype ι] {t e d h k E : ι → ℝ} {δ ε : ℝ} (t0 : ∀ i, 0 ≤ t i) (lo : ∀ i, t i ≤ E i) (hi : ∀ i, E i ≤ t i + e i) (hh : ∀ i, |h i| ≤ δ) (hk : ∀ i, |k i| ≤ ε)
    (δ0 : 0 ≤ δ) (δ1 : δ ≤ 1) (ε0 : 0 ≤ ε) (S0 : 0 < ∑ i, t i) (Y0 : 0 < (∑ i, t i) - (∑ i, t i) * δ - ∑ i, (t i * δ ^ 2 + 3 * e i)) :
    |(∑ i, E i * exp (h i) * (d i + k i)) / (∑ i, E i * exp (h i)) - (∑ i, t i * (d i + k i + h i * d i)) / ∑ i, t i| ≤
      ((∑ i, t i) * δ * ε + ∑ i, (t i * δ ^ 2 + 3 * e i) * (|d i| + ε) + (|∑ i, t i * d i| + (∑ i, t i) * ε + δ * ∑ i, t i * |d i|) / (∑ i, t i) * ((∑ i, t i) * δ + ∑ i, (t i * δ ^ 2 + 3 * e i))) /
        ((∑ i, t i) - (∑ i, t i) * δ - ∑ i, (t i * δ ^ 2 + 3 * e i)) := by
  set S := ∑ i, t i
  set B := ∑ i, (t i * δ ^ 2 + 3 * e i)
  set b : ι → ℝ := fun i => E i * exp (h i) - t i * (1 + h i) with hb
  have e0 : ∀ i, 0 ≤ e i := fun i => by linarith [lo i, hi i]
  have b1 : ∀ i, |b i| ≤ t i * δ ^ 2 + 3 * e i := fun i => by
    have h1 : |h i| ≤ 1 := (hh i).trans δ1
    have a1 := Real.abs_exp_sub_one_sub_id_le h1
    have a2 : exp (h i) ≤ 3 := (exp_le_exp.2 (abs_le.1 h1).2).trans (by linarith [Real.exp_one_lt_d9])
    have a3 : h i ^ 2 ≤ δ ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hh i) 2
    rw [show b i = t i * (exp (h i) - 1 - h i) + (E i - t i) * exp (h i) by simp only [hb]; ring]
    refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [abs_mul, abs_of_nonneg (t0 i)]; exact mul_le_mul_of_nonneg_left (a1.trans a3) (t0 i)
    · rw [abs_mul, abs_of_nonneg (by linarith [lo i]), abs_of_pos (exp_pos _), mul_comm]
      exact mul_le_mul a2 (by linarith [hi i]) (by linarith [lo i]) (by norm_num)
  set P := ∑ i, t i * (d i + k i + h i * d i)
  have den : ∑ i, E i * exp (h i) = S + ∑ i, t i * h i + ∑ i, b i := by
    simp only [S, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by simp only [hb]; ring
  have num : ∑ i, E i * exp (h i) * (d i + k i) = P + ∑ i, t i * h i * k i + ∑ i, b i * (d i + k i) := by
    simp only [P, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by simp only [hb]; ring
  have c1 : |∑ i, t i * h i| ≤ S * δ := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    rw [sum_mul]; exact sum_le_sum fun i _ => by rw [abs_mul, abs_of_nonneg (t0 i)]; exact mul_le_mul_of_nonneg_left (hh i) (t0 i)
  have c2 : |∑ i, b i| ≤ B := (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => b1 i)
  have c3 : |∑ i, t i * h i * k i| ≤ S * δ * ε := by
    refine (abs_sum_le_sum_abs _ _).trans ?_
    rw [sum_mul, sum_mul]; refine sum_le_sum fun i _ => ?_
    rw [abs_mul, abs_mul, abs_of_nonneg (t0 i)]
    exact mul_le_mul (mul_le_mul_of_nonneg_left (hh i) (t0 i)) (hk i) (abs_nonneg _) (mul_nonneg (t0 i) δ0)
  have dk : ∀ i, |d i + k i| ≤ |d i| + ε := fun i => (abs_add_le _ _).trans (by linarith [hk i])
  have c4 : |∑ i, b i * (d i + k i)| ≤ ∑ i, (t i * δ ^ 2 + 3 * e i) * (|d i| + ε) := by
    refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => ?_)
    rw [abs_mul]; exact mul_le_mul (b1 i) (dk i) (abs_nonneg _) ((abs_nonneg _).trans (b1 i))
  have c5 : |P| ≤ |∑ i, t i * d i| + S * ε + δ * ∑ i, t i * |d i| := by
    rw [show P = ∑ i, t i * d i + ∑ i, t i * k i + ∑ i, t i * (h i * d i) by simp only [P, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring]
    refine (abs_add_three _ _ _).trans (add_le_add_three le_rfl ?_ ?_)
    · refine (abs_sum_le_sum_abs _ _).trans ?_
      rw [sum_mul]; exact sum_le_sum fun i _ => by rw [abs_mul, abs_of_nonneg (t0 i)]; exact mul_le_mul_of_nonneg_left (hk i) (t0 i)
    · refine (abs_sum_le_sum_abs _ _).trans ?_
      rw [mul_sum]; refine sum_le_sum fun i _ => ?_
      rw [abs_mul, abs_mul, abs_of_nonneg (t0 i)]
      have := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right (hh i) (abs_nonneg (d i))) (t0 i)
      linarith
  set Y := S - S * δ - B
  have big : Y ≤ ∑ i, E i * exp (h i) := by rw [den]; have := (abs_le.1 c1).1; have := (abs_le.1 c2).1; simp only [Y]; linarith
  have Y1 : 0 < ∑ i, E i * exp (h i) := Y0.trans_le big
  rw [show (∑ i, E i * exp (h i) * (d i + k i)) / (∑ i, E i * exp (h i)) - P / S =
    (∑ i, t i * h i * k i + ∑ i, b i * (d i + k i) - P / S * (∑ i, t i * h i + ∑ i, b i)) / ∑ i, E i * exp (h i) by
      rw [num]; field_simp; rw [den]; ring]
  rw [abs_div, abs_of_pos Y1]
  have c6 : |P / S * (∑ i, t i * h i + ∑ i, b i)| ≤ (|∑ i, t i * d i| + S * ε + δ * ∑ i, t i * |d i|) / S * (S * δ + B) := by
    rw [abs_mul, abs_div, abs_of_pos S0]
    exact mul_le_mul (div_le_div_of_nonneg_right c5 S0.le) ((abs_add_le _ _).trans (add_le_add c1 c2)) (abs_nonneg _) (div_nonneg ((abs_nonneg _).trans c5) S0.le)
  refine div_le_div₀ ?_ ?_ Y0 big
  · exact ((abs_nonneg _).trans (add_le_add_three c3 c4 c6 |>.trans' (abs_add_three _ _ _)))
  · refine (abs_sub _ _).trans ?_
    linarith [abs_add_le (∑ i, t i * h i * k i) (∑ i, b i * (d i + k i))]

theorem mean_says (hz : Small z) (hD : 0 < D) {n : ℕ} [NeZero n] {s w : Fin n → Form} {t e : Fin n → ℤ} {x y : Fin n → ℝ} (top : ℤ) (hs : ∀ i, Says D u z (s i) (x i)) (hw : ∀ i, Says D u z (w i) (y i))
    (ht : ∀ i, 0 ≤ t i ∧ (t i : ℝ) ≤ D * exp ((((s i).c - top : ℤ) : ℝ) / D) ∧ D * exp ((((s i).c - top : ℤ) : ℝ) / D) ≤ t i + e i) :
    Says D u z (meanF D s w t e) ((∑ i, exp (x i) * y i) / ∑ i, exp (x i)) := by
  have D0 : (0 : ℝ) < D := by exact_mod_cast hD
  have : Nonempty (Fin n) := ⟨0⟩
  unfold meanF
  extract_lets S m d δ ε κ b B Y
  have hε : ∀ i, |D * y i - (w i).c| ≤ ε := fun i => (hw i).all.trans (by exact_mod_cast le_most_ofFn (fun i => (w i).m) i)
  split_ifs with c
  · obtain ⟨c1, c2, c3⟩ := c
    have S0 : (0 : ℝ) < ∑ i, (t i : ℝ) := by have : (0 : ℝ) < (S : ℝ) := by exact_mod_cast c2
                                             simpa [S] using this
    set H : Fin n → ℝ := fun i => (D * x i - (s i).c) / D with hH
    set K : Fin n → ℝ := fun i => D * y i - (w i).c with hK
    have δr : (δ : ℝ) = (most (List.ofFn fun i => (s i).m) : ℝ) / D := by simp only [δ]; push_cast; rfl
    have hh : ∀ i, |H i| ≤ (δ : ℝ) := fun i => by
      rw [δr, hH]; simp only; rw [abs_div, abs_of_pos D0]
      exact div_le_div_of_nonneg_right ((hs i).all.trans (by exact_mod_cast le_most_ofFn (fun i => (s i).m) i)) D0.le
    have key := mean_first (t := fun i => (t i : ℝ)) (e := fun i => (e i : ℝ)) (d := fun i => (d i : ℝ)) (h := H) (k := K) (E := fun i => D * exp ((((s i).c - top : ℤ) : ℝ) / D)) (δ := δ) (ε := ε)
      (fun i => by exact_mod_cast (ht i).1) (fun i => (ht i).2.1) (fun i => (ht i).2.2) hh hε ((abs_nonneg _).trans (hh 0)) (by exact_mod_cast c1) (by exact_mod_cast most_nonneg _) S0
      (by have : (0 : ℝ) < (Y : ℚ) := by exact_mod_cast c3
          simpa [Y, S, B, b] using this)
    -- the weights of the network are those of the copy, moved
    have E1 : ∀ i, D * exp ((((s i).c - top : ℤ) : ℝ) / D) * exp (H i) = D * exp (-(top : ℝ) / D) * exp (x i) := fun i => by
      rw [mul_assoc, mul_assoc, ← Real.exp_add, ← Real.exp_add]; congr 2; simp only [hH]; push_cast; field_simp; ring
    have G0 : (0 : ℝ) < D * exp (-(top : ℝ) / D) := mul_pos D0 (exp_pos _)
    have X0 : 0 < ∑ i, exp (x i) := sum_pos (fun i _ => exp_pos _) univ_nonempty
    have ratio : (∑ i, D * exp ((((s i).c - top : ℤ) : ℝ) / D) * exp (H i) * ((d i : ℝ) + K i)) / (∑ i, D * exp ((((s i).c - top : ℤ) : ℝ) / D) * exp (H i)) = D * ((∑ i, exp (x i) * y i) / ∑ i, exp (x i)) - m := by
      simp only [E1]
      have q : ∀ i, (d i : ℝ) + K i = D * y i - m := fun i => by simp only [d, hK]; push_cast; ring
      simp only [q]
      have : ∑ i, D * exp (-(top : ℝ) / D) * exp (x i) * (D * y i - m) = D * exp (-(top : ℝ) / D) * (D * ∑ i, exp (x i) * y i - m * ∑ i, exp (x i)) := by
        rw [mul_sum, mul_sum, ← sum_sub_distrib, mul_sum]; exact sum_congr rfl fun i _ => by ring
      rw [this, ← mul_sum]; field_simp
    rw [ratio] at key
    have DS : 0 < D * S := mul_pos hD c2
    refine shrink_says hz DS (len_axpy _ (len_ofFn fun i => (hw i).len) (len_ofFn fun i => (hs i).len)) ?_
    rw [dot_axpy, dot_ofFn, dot_ofFn]
    set R : ℚ := (S * δ * ε + ∑ i, b i * (|(d i : ℚ)| + ε) + (|(κ : ℚ)| + S * ε + δ * ∑ i, (t i : ℚ) * |(d i : ℚ)|) / S * (S * δ + B)) / Y with hR
    have key : |D * ((∑ i, exp (x i) * y i) / ∑ i, exp (x i)) - m - (∑ i, (t i : ℝ) * (d i + K i + H i * d i)) / S| ≤ (R : ℚ) := by
      refine (le_of_eq ?_).trans (key.trans (le_of_eq ?_))
      · simp only [S]; push_cast; rfl
      · simp only [hR, S, Y, B, b, κ]; push_cast; rfl
    have ceil : (D : ℝ) * S * (R : ℚ) ≤ ((⌈(D : ℚ) * S * R⌉ : ℤ) : ℝ) := by exact_mod_cast Int.le_ceil ((D : ℚ) * S * R)
    have Sr : (0 : ℝ) < S := by exact_mod_cast c2
    have dK : ∀ i, |(t i : ℝ) * (K i - dot (w i).g z)| ≤ t i * (w i).r := fun i => by
      have t0 : (0 : ℝ) ≤ t i := by exact_mod_cast (ht i).1
      rw [abs_mul, abs_of_nonneg t0]; refine mul_le_mul_of_nonneg_left ?_ t0
      have := (hw i).lin; rwa [← sub_sub] at this
    have dH : ∀ i, |(t i : ℝ) * d i * (D * H i - dot (s i).g z)| ≤ t i * |(d i : ℝ)| * (s i).r := fun i => by
      have t0 : (0 : ℝ) ≤ t i := by exact_mod_cast (ht i).1
      rw [abs_mul, abs_mul, abs_of_nonneg t0]; refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      have := (hs i).lin; rw [← sub_sub] at this
      rwa [show D * H i = D * x i - (s i).c by simp only [hH]; field_simp]
    have a1 : |(D : ℝ) * ∑ i, (t i : ℝ) * (K i - dot (w i).g z)| ≤ D * ∑ i, (t i : ℝ) * (w i).r := by
      rw [abs_mul, abs_of_pos D0]; exact mul_le_mul_of_nonneg_left ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => dK i)) D0.le
    have a2 : |∑ i, (t i : ℝ) * d i * (D * H i - dot (s i).g z)| ≤ ∑ i, (t i : ℝ) * |(d i : ℝ)| * (s i).r := (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun i _ => dH i)
    have a3 := mul_le_mul_of_nonneg_left key (mul_pos D0 Sr).le
    rw [← abs_of_pos (mul_pos D0 Sr), ← abs_mul, abs_of_pos (mul_pos D0 Sr)] at a3
    set V := (∑ i, exp (x i) * y i) / ∑ i, exp (x i)
    have split : ((D * S : ℤ) : ℝ) * (D * V) - (((D * S * m + D * κ : ℤ) : ℝ) + (D * ∑ i, (t i : ℝ) * dot (w i).g z + ∑ i, ((t i * d i : ℤ) : ℝ) * dot (s i).g z)) =
        D * S * (D * V - m - (∑ i, (t i : ℝ) * (d i + K i + H i * d i)) / S) + D * ∑ i, (t i : ℝ) * (K i - dot (w i).g z) + ∑ i, (t i : ℝ) * d i * (D * H i - dot (s i).g z) := by
      have p1 : (D : ℝ) * S * (D * V - m - (∑ i, (t i : ℝ) * (d i + K i + H i * d i)) / S) = D * S * (D * V) - D * S * m - D * ∑ i, (t i : ℝ) * (d i + K i + H i * d i) := by field_simp
      have p2 : ∑ i, (t i : ℝ) * (d i + K i + H i * d i) = (κ : ℝ) + ∑ i, (t i : ℝ) * K i + ∑ i, (t i : ℝ) * d i * H i := by
        simp only [κ]; push_cast; simp only [← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring
      have p3 : ∑ i, (t i : ℝ) * (K i - dot (w i).g z) = ∑ i, (t i : ℝ) * K i - ∑ i, (t i : ℝ) * dot (w i).g z := by rw [← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
      have p4 : ∑ i, (t i : ℝ) * d i * (D * H i - dot (s i).g z) = D * ∑ i, (t i : ℝ) * d i * H i - ∑ i, (t i : ℝ) * d i * dot (s i).g z := by
        rw [mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
      rw [p1, p2, p3, p4]; push_cast; ring
    rw [split]
    refine (abs_add_three _ _ _).trans ?_
    push_cast at a1 a2 a3 ceil ⊢
    linarith
  · refine form_says hz (by simp) ?_
    have big : ∀ i, |D * y i - m| ≤ ((most (List.ofFn fun i => |d i|) + ε : ℤ) : ℝ) := fun i => by
      have h1 : |(d i : ℝ)| ≤ (most (List.ofFn fun i => |d i|) : ℤ) := by exact_mod_cast le_most_ofFn (fun i => |d i|) i
      rw [show D * y i - (m : ℝ) = d i + (D * y i - (w i).c) by simp only [d]; push_cast; ring]
      push_cast; exact (abs_add_le _ _).trans (add_le_add h1 (hε i))
    have X0 : 0 < ∑ i, exp (x i) := sum_pos (fun i _ => exp_pos _) univ_nonempty
    have := Any.mean_big (s := x) big
    simp only [dot, add_zero]
    rwa [show (∑ i, exp (x i) * (D * y i - m)) / ∑ i, exp (x i) = D * ((∑ i, exp (x i) * y i) / ∑ i, exp (x i)) - m by
      have : ∑ i, exp (x i) * (D * y i - m) = D * ∑ i, exp (x i) * y i - m * ∑ i, exp (x i) := by rw [mul_sum, mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
      rw [this]; field_simp] at this

/-! ## The norm -/

theorem size_up {n : ℕ} [NeZero n] {C M : ℝ} (hC : 0 < C) {x h : Fin n → ℝ} (hM : ∀ j, |h j| ≤ M) : Any.size C (fun j => x j + h j) ≤ Any.size C x + M := by
  have n0 : (0 : ℝ) < Fintype.card (Fin n) := by simpa using Nat.pos_of_ne_zero (NeZero.ne n)
  have : Nonempty (Fin n) := ⟨0⟩
  have M0 : 0 ≤ M := (abs_nonneg _).trans (hM 0)
  obtain ⟨a, b, c⟩ := Any.size_facts (Real.sqrt_pos.2 hC) (Real.mul_self_sqrt hC.le).le x
  have p : 0 ≤ Any.size C x := (Real.sqrt_nonneg _).trans a
  refine Real.sqrt_le_iff.2 ⟨by linarith, ?_⟩
  rw [add_sq, b, add_assoc, add_assoc, add_le_add_iff_left, div_le_iff₀ n0]
  have k := (div_le_iff₀ n0).1 c
  have e1 : ∑ j, (x j + h j) ^ 2 ≤ ∑ j, x j ^ 2 + 2 * M * ∑ j, |x j| + Fintype.card (Fin n) * M ^ 2 := by
    rw [mul_sum, ← sum_add_distrib, ← nsmul_eq_mul, ← card_univ, ← sum_const, ← sum_add_distrib]
    refine sum_le_sum fun j _ => ?_
    have h1 : x j * h j ≤ |x j| * M := (le_abs_self _).trans (by rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hM j) (abs_nonneg _))
    have h2 : h j ^ 2 ≤ M ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hM j) 2
    nlinarith
  have e2 : (∑ j, x j ^ 2) / (Fintype.card (Fin n) : ℝ) * Fintype.card (Fin n) = ∑ j, x j ^ 2 := by field_simp
  nlinarith [mul_le_mul_of_nonneg_left k (by linarith : (0 : ℝ) ≤ 2 * M)]

/-- `(p + q) / N`, where the size `N` is known by its square, to first order around `z`. -/
theorem norm_first {p q z N κ a w G M : ℝ} (z0 : 0 < z) (hN : |N - z| ≤ G) (hG : G < z) (sq : N ^ 2 = z ^ 2 + κ + 2 * a + w) (κ0 : 0 ≤ κ) (w0 : 0 ≤ w) (w1 : w ≤ M ^ 2) {mq : ℝ} (hq : |q| ≤ mq) :
    |(p + q) / N - (p / z + q / z - p * a / z ^ 3)| ≤ |p| * G ^ 2 / (z ^ 2 * (z - G)) + mq * G / (z * (z - G)) + |p| * (κ + M ^ 2 + G ^ 2) / (2 * z ^ 3) := by
  have G0 : 0 ≤ G := (abs_nonneg _).trans hN
  have zG : 0 < z - G := by linarith
  have N1 : z - G ≤ N := by have := (abs_le.1 hN).1; linarith
  have N0 : 0 < N := zG.trans_le N1
  have d2 : (N - z) ^ 2 ≤ G ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hN 2
  have e : (p + q) / N - (p / z + q / z - p * a / z ^ 3) = p * ((N - z) ^ 2 / (z ^ 2 * N)) - q * ((N - z) / (z * N)) - p * ((κ + w - (N - z) ^ 2) / (2 * z ^ 3)) := by
    have : a = (N ^ 2 - z ^ 2 - κ - w) / 2 := by linarith
    rw [this]; field_simp; ring
  rw [e]
  have t1 : |p * ((N - z) ^ 2 / (z ^ 2 * N))| ≤ |p| * G ^ 2 / (z ^ 2 * (z - G)) := by
    rw [abs_mul, abs_of_nonneg (by positivity : 0 ≤ (N - z) ^ 2 / (z ^ 2 * N)), mul_div_assoc]
    exact mul_le_mul_of_nonneg_left (div_le_div₀ (by positivity) d2 (by positivity) (mul_le_mul_of_nonneg_left N1 (by positivity))) (abs_nonneg _)
  have t2 : |q * ((N - z) / (z * N))| ≤ mq * G / (z * (z - G)) := by
    rw [abs_mul, abs_div, abs_of_pos (by positivity : 0 < z * N), mul_div_assoc]
    exact mul_le_mul hq (div_le_div₀ G0 hN (by positivity) (mul_le_mul_of_nonneg_left N1 z0.le)) (by positivity) ((abs_nonneg _).trans hq)
  have t3 : |p * ((κ + w - (N - z) ^ 2) / (2 * z ^ 3))| ≤ |p| * (κ + M ^ 2 + G ^ 2) / (2 * z ^ 3) := by
    rw [abs_mul, abs_div, abs_of_pos (by positivity : 0 < 2 * z ^ 3), mul_div_assoc]
    refine mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right (abs_le.2 ⟨?_, ?_⟩) (by positivity)) (abs_nonneg _) <;> nlinarith [sq_nonneg (N - z), sq_nonneg M, sq_nonneg G]
  have := abs_sub (p * ((N - z) ^ 2 / (z ^ 2 * N)) - q * ((N - z) / (z * N))) (p * ((κ + w - (N - z) ^ 2) / (2 * z ^ 3)))
  have := abs_sub (p * ((N - z) ^ 2 / (z ^ 2 * N))) (q * ((N - z) / (z * N)))
  linarith

/-- `z`, `κ`, `M` and `G` are here any numbers with what is needed of them. -/
theorem norm_core (hz : Small z) (hD : 0 < D) {n : ℕ} [NeZero n] {a : Fin n → Form} {k : Form} {x : Fin n → ℝ} {y : ℝ} {C κ G : ℚ} {ζ M : ℤ} (hC : 0 < C) (ha : ∀ j, Says D u z (a j) (x j)) (hk : Says D u z k y)
    (hκ : κ = C * D ^ 2 + (∑ j, (a j).c ^ 2) / n - ζ ^ 2) (hm : ∀ j, (a j).m ≤ M) (hG : G = M + κ / (2 * ζ)) (c1 : 0 < ζ) (c2 : 0 ≤ κ) (c3 : G < ζ) :
    Says D u z (shrink (n * ζ ^ 3) (D * k.c * n * ζ ^ 2) (axpy (D * n * ζ ^ 2) k.g ((combine (List.ofFn fun j => (a j).c) (List.ofFn fun j => (a j).g)).map (-(D * k.c) * ·)))
      (D * n * ζ ^ 2 * k.r + D * |k.c| * ∑ j, |(a j).c| * (a j).r +
        ⌈D * n * ζ ^ 3 * (|k.c| * G ^ 2 / (ζ ^ 2 * (ζ - G)) + k.m * G / (ζ * (ζ - G)) + |k.c| * (κ + M ^ 2 + G ^ 2) / (2 * ζ ^ 3))⌉)) (y / Any.size (C : ℝ) x) := by
  have D0 : (0 : ℝ) < D := by exact_mod_cast hD
  have C0 : (0 : ℝ) < C := by exact_mod_cast hC
  have : Nonempty (Fin n) := ⟨0⟩
  have n0' : 0 < (n : ℤ) := by exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne n)
  have n0 : (0 : ℝ) < n := by exact_mod_cast n0'
  -- in units of 1 / D
  set X : Fin n → ℝ := fun j => D * x j with hX
  have CD : (0 : ℝ) < C * D ^ 2 := by positivity
  have scale : Any.size (C * D ^ 2 : ℝ) X = D * Any.size (C : ℝ) x := by
    unfold Any.size
    rw [show (C : ℝ) * D ^ 2 + (∑ i, X i ^ 2) / (Fintype.card (Fin n) : ℝ) = D ^ 2 * (C + (∑ i, x i ^ 2) / (Fintype.card (Fin n) : ℝ)) by
      simp only [hX, mul_pow, ← mul_sum]; ring, Real.sqrt_mul (by positivity), Real.sqrt_sq D0.le]
  obtain ⟨s1, s2, -⟩ := Any.size_facts (Real.sqrt_pos.2 C0) (Real.mul_self_sqrt C0.le).le x
  have S0 : 0 < Any.size (C : ℝ) x := (Real.sqrt_pos.2 C0).trans_le s1
  set N := Any.size (C * D ^ 2 : ℝ) X with hN
  have N0 : 0 < N := by rw [scale]; positivity
  have val : D * (y / Any.size (C : ℝ) x) = D * ((D * y) / N) := by rw [scale]; field_simp
  have z0 : (0 : ℝ) < ζ := by exact_mod_cast c1
  have κ0 : (0 : ℝ) ≤ (κ : ℚ) := by exact_mod_cast c2
  have G1 : ((G : ℚ) : ℝ) < ζ := by exact_mod_cast c3
  have Gr : ((G : ℚ) : ℝ) = M + (κ : ℚ) / (2 * ζ) := by rw [hG]; push_cast; rfl
  set c' : Fin n → ℝ := fun j => (a j).c with hc'
  set h : Fin n → ℝ := fun j => D * x j - (a j).c with hh
  have hM : ∀ j, |h j| ≤ (M : ℝ) := fun j => (ha j).all.trans (by exact_mod_cast hm j)
  have M0 : (0 : ℝ) ≤ M := (abs_nonneg _).trans (hM 0)
  set ζ' := Any.size (C * D ^ 2 : ℝ) c' with hζ'
  have card : (Fintype.card (Fin n) : ℝ) = n := by simp
  obtain ⟨r1, r2, -⟩ := Any.size_facts (Real.sqrt_pos.2 CD) (Real.mul_self_sqrt CD.le).le c'
  obtain ⟨-, r2', -⟩ := Any.size_facts (Real.sqrt_pos.2 CD) (Real.mul_self_sqrt CD.le).le X
  have ζ0 : 0 < ζ' := (Real.sqrt_pos.2 CD).trans_le r1
  have κr : ζ' ^ 2 = (ζ : ℝ) ^ 2 + (κ : ℚ) := by rw [r2, card, hκ]; simp only [hc']; push_cast; ring
  have up1 : N ≤ ζ' + M := by
    have := size_up CD (x := c') (h := h) hM
    rwa [show (fun j => c' j + h j) = X by funext j; simp only [hc', hh, hX]; ring] at this
  have up2 : ζ' ≤ N + M := by
    have := size_up CD (x := X) (h := fun j => -h j) (M := M) fun j => by rw [abs_neg]; exact hM j
    rwa [show (fun j => X j + -h j) = c' by funext j; simp only [hc', hh, hX]; ring] at this
  have near : |ζ' - ζ| ≤ (κ : ℚ) / (2 * ζ) := by
    have le : (ζ : ℝ) ≤ ζ' := le_of_sq_le_sq (by rw [κr]; linarith) ζ0.le
    rw [abs_of_nonneg (by linarith), le_div_iff₀ (by positivity)]
    nlinarith
  have hNz : |N - ζ| ≤ (G : ℚ) := by
    rw [Gr]; have := abs_le.1 near; exact abs_le.2 ⟨by linarith, by linarith⟩
  set A := (∑ j, c' j * h j) / n with hA
  set W := (∑ j, h j ^ 2) / n with hW
  have sq : N ^ 2 = (ζ : ℝ) ^ 2 + (κ : ℚ) + 2 * A + W := by
    rw [← κr, r2, r2', card, hA, hW]
    have : ∑ j, X j ^ 2 = ∑ j, c' j ^ 2 + 2 * ∑ j, c' j * h j + ∑ j, h j ^ 2 := by
      rw [mul_sum, ← sum_add_distrib, ← sum_add_distrib]; exact sum_congr rfl fun j _ => by simp only [hc', hh, hX]; ring
    rw [this]; ring
  have W0 : 0 ≤ W := by positivity
  have W1 : W ≤ (M : ℝ) ^ 2 := by
    rw [hW, div_le_iff₀ n0]
    refine (sum_le_sum fun j _ => (by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hM j) 2 : h j ^ 2 ≤ (M : ℝ) ^ 2)).trans (le_of_eq ?_)
    simp [mul_comm]
  have key := norm_first (p := (k.c : ℝ)) (q := D * y - k.c) (mq := (k.m : ℝ)) z0 hNz G1 sq κ0 W0 W1 hk.all
  rw [add_sub_cancel] at key
  have nz : 0 < (n : ℤ) * ζ ^ 3 := by positivity
  refine shrink_says hz nz (len_axpy _ hk.len (by simpa using len_ofFn fun j => (ha j).len)) ?_
  rw [val, dot_axpy, dot_map, dot_ofFn]
  set R : ℚ := |(k.c : ℚ)| * G ^ 2 / (ζ ^ 2 * (ζ - G)) + k.m * G / (ζ * (ζ - G)) + |(k.c : ℚ)| * (κ + (M : ℚ) ^ 2 + G ^ 2) / (2 * ζ ^ 3) with hR
  have ceil := ceil_real ((D : ℚ) * n * ζ ^ 3 * R)
  have key : |D * y / N - (k.c / ζ + (D * y - k.c) / ζ - k.c * A / (ζ : ℝ) ^ 3)| ≤ (R : ℚ) := key.trans (le_of_eq (by simp only [hR]; push_cast; rfl))
  have pos : (0 : ℝ) < D * n * ζ ^ 3 := by positivity
  have a3 := mul_le_mul_of_nonneg_left key pos.le
  rw [← abs_of_pos pos, ← abs_mul, abs_of_pos pos] at a3
  have a1 : |(D : ℝ) * n * ζ ^ 2 * (D * y - (k.c + dot k.g z))| ≤ D * n * ζ ^ 2 * k.r := by
    rw [abs_mul, abs_of_pos (by positivity)]; exact mul_le_mul_of_nonneg_left hk.lin (by positivity)
  have a2 : |(D : ℝ) * k.c * ∑ j, c' j * (h j - dot (a j).g z)| ≤ D * |(k.c : ℝ)| * ∑ j, |c' j| * (a j).r := by
    rw [abs_mul, abs_mul, abs_of_pos D0]
    refine mul_le_mul_of_nonneg_left ((abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)) (by positivity)
    rw [abs_mul]; refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
    have := (ha j).lin; rwa [← sub_sub] at this
  have split : ((n * ζ ^ 3 : ℤ) : ℝ) * (D * (D * y / N)) - (((D * k.c * n * ζ ^ 2 : ℤ) : ℝ) + (((D * n * ζ ^ 2 : ℤ) : ℝ) * dot k.g z + ((-(D * k.c) : ℤ) : ℝ) * ∑ j, ((a j).c : ℝ) * dot (a j).g z)) =
      D * n * ζ ^ 3 * (D * y / N - (k.c / ζ + (D * y - k.c) / ζ - k.c * A / (ζ : ℝ) ^ 3)) + D * n * ζ ^ 2 * (D * y - (k.c + dot k.g z)) - D * k.c * ∑ j, c' j * (h j - dot (a j).g z) := by
    have p1 : (D : ℝ) * n * ζ ^ 3 * (D * y / N - (k.c / ζ + (D * y - k.c) / ζ - k.c * A / (ζ : ℝ) ^ 3)) = D * n * ζ ^ 3 * (D * y / N) - D * n * ζ ^ 2 * (D * y) + D * k.c * ∑ j, c' j * h j := by
      rw [hA]; field_simp; ring
    have p2 : ∑ j, c' j * (h j - dot (a j).g z) = ∑ j, c' j * h j - ∑ j, c' j * dot (a j).g z := by rw [← sum_sub_distrib]; exact sum_congr rfl fun j _ => by ring
    rw [p1, p2]; push_cast; ring
  rw [split]
  refine (abs_sub _ _).trans ((add_le_add (abs_add_le _ _) le_rfl).trans ?_)
  push_cast at a1 a2 a3 ceil ⊢
  linarith

theorem norm_says (hz : Small z) (hD : 0 < D) {n : ℕ} [NeZero n] {a : Fin n → Form} {k : Form} {x : Fin n → ℝ} {y : ℝ} {C : ℚ} (hC : 0 < C) (ha : ∀ j, Says D u z (a j) (x j)) (hk : Says D u z k y) (mem : ∃ j, x j = y) :
    Says D u z (normF D a k C) (y / Any.size (C : ℝ) x) := by
  have D0 : (0 : ℝ) < D := by exact_mod_cast hD
  have C0 : (0 : ℝ) < C := by exact_mod_cast hC
  have : Nonempty (Fin n) := ⟨0⟩
  have n0' : 0 < (n : ℤ) := by exact_mod_cast Nat.pos_of_ne_zero (NeZero.ne n)
  have n0 : (0 : ℝ) < n := by exact_mod_cast n0'
  -- in units of 1 / D
  set X : Fin n → ℝ := fun j => D * x j with hX
  have CD : (0 : ℝ) < C * D ^ 2 := by positivity
  have scale : Any.size (C * D ^ 2 : ℝ) X = D * Any.size (C : ℝ) x := by
    unfold Any.size
    rw [show (C : ℝ) * D ^ 2 + (∑ i, X i ^ 2) / (Fintype.card (Fin n) : ℝ) = D ^ 2 * (C + (∑ i, x i ^ 2) / (Fintype.card (Fin n) : ℝ)) by
      simp only [hX, mul_pow, ← mul_sum]; ring, Real.sqrt_mul (by positivity), Real.sqrt_sq D0.le]
  obtain ⟨s1, s2, -⟩ := Any.size_facts (Real.sqrt_pos.2 C0) (Real.mul_self_sqrt C0.le).le x
  have S0 : 0 < Any.size (C : ℝ) x := (Real.sqrt_pos.2 C0).trans_le s1
  set N := Any.size (C * D ^ 2 : ℝ) X with hN
  have N0 : 0 < N := by rw [scale]; positivity
  have val : D * (y / Any.size (C : ℝ) x) = D * ((D * y) / N) := by rw [scale]; field_simp
  unfold normF
  extract_lets q ζ κ M G
  split_ifs with c
  · obtain ⟨c1, c2, c3⟩ := c
    exact norm_core hz hD hC ha hk rfl (fun j => le_most_ofFn (fun j => (a j).m) j) rfl c1 c2 c3
  · refine form_says hz (by simp) ?_
    simp only [dot, add_zero]; push_cast
    rw [sub_zero, abs_mul, abs_of_pos D0]
    refine mul_le_mul_of_nonneg_left ?_ D0.le
    obtain ⟨j, rfl⟩ := mem
    rw [abs_div, abs_of_pos S0, div_le_iff₀ S0]
    refine abs_le_of_sq_le_sq ?_ (by positivity)
    have one : x j ^ 2 ≤ ∑ i, x i ^ 2 := single_le_sum (f := fun i => x i ^ 2) (fun i _ => sq_nonneg _) (mem_univ j)
    have n1 : (1 : ℝ) ≤ n := by exact_mod_cast n0'
    have card : (Fintype.card (Fin n) : ℝ) = n := by simp
    have q0 : 0 ≤ ∑ i, x i ^ 2 := sum_nonneg fun i _ => sq_nonneg _
    rw [mul_pow, s2, card]
    calc x j ^ 2 ≤ n * (∑ i, x i ^ 2) := one.trans (le_mul_of_one_le_left q0 n1)
      _ ≤ (n : ℝ) ^ 2 * (C + (∑ i, x i ^ 2) / n) := by
          rw [mul_add, show (n : ℝ) ^ 2 * ((∑ i, x i ^ 2) / n) = n * ∑ i, x i ^ 2 by field_simp]
          nlinarith [mul_pos (pow_pos n0 2) C0]

end Live
