import Theory.Reach

/-!
# The same network in other axes, with nothing rounded

`Reach.lean` covers the memory with cells along some axes. A network written in those axes is the same network and not one near it, if some whole
numbers are equal. So what is proved of one is proved of the other: of the numbers that were saved after training.
-/

namespace Decompile

/-- What is true of a machine is true of one that it follows step by step. -/
theorem Reading.pull {H H' Z X : Type*} {F : H → X → H} {o : H → ℝ} {F' : H' → X → H'} {o' : H' → ℝ} {f : Z → X → Z} {g : Z → X → ℝ} {Φ : H' → Z}
    {I : Set X} {K : Set H'} {N : H' → Set Z} {ε : ℝ} (r : Reading F' o' f g Φ I K N ε) (τ : H → H')
    (go : ∀ h x, τ (F h x) = F' (τ h) x) (say : ∀ h, o' (τ h) = o h) : Reading F o f g (Φ ∘ τ) I (τ ⁻¹' K) (N ∘ τ) ε where
  stay h hh x hx := by rw [Set.mem_preimage, go]; exact r.stay _ hh x hx
  read h hh := r.read _ hh
  step h hh z hz x hx := by simp only [Function.comp, go]; exact r.step _ hh z hz x hx
  near h hh z hz x hx := by rw [← say, go]; exact r.near _ hh z hz x hx

/-- The memory in the other axes. -/
noncomputable def turn (D : ℕ) (T : List (List ℤ)) (t : List ℤ) (h : ℕ → ℝ) : ℕ → ℝ := fun i => (dot (T.getD i []) h + t.getD i 0) / D

/-- `n'` is `n` in the other axes. Whole numbers, all equal: nothing is near. -/
def same (n n' : Net) (T : List (List ℤ)) (t : List ℤ) : Bool :=
  0 < n.D && n'.D == n.D && n'.X == n.X && n'.W.length == n.W.length && n.b.length == n.W.length && n'.b.length == n.W.length
    && n'.V.length == T.length && n'.o.length == T.length && t.length == T.length
    && (List.range n.W.length).all (fun j => comb (n'.W.getD j []) T == (n.W.getD j []).map ((n.D : ℤ) * ·)
      && dotZ (n'.W.getD j []) t + n.D * n'.b.getD j 0 == n.D * n.b.getD j 0)
    && (List.range T.length).all (fun i => comb (T.getD i []) n.V == (n'.V.getD i []).map ((n.D : ℤ) * ·)
      && dotZ (T.getD i []) n.o + n.D * t.getD i 0 == n.D * n'.o.getD i 0)
    && comb n'.c T == n.c.map ((n.D : ℤ) * ·) && dotZ n'.c t + n.D * n'.off == n.D * n.off
where
  dotZ : List ℤ → List ℤ → ℤ
    | a :: as, b :: bs => a * b + dotZ as bs
    | _, _ => 0

theorem dot_whole (a b : List ℤ) : dot a (fun i => ((b.getD i 0 : ℤ) : ℝ)) = (same.dotZ a b : ℤ) := by
  induction a generalizing b with
  | nil => cases b <;> simp [dot, same.dotZ]
  | cons a as ih => cases b with
    | nil =>
      have h0 : ∀ l : List ℤ, dot l (fun i => ((([] : List ℤ).getD i 0 : ℤ) : ℝ)) = 0 := fun l => by simpa using dot_zero l
      rw [h0]; simp [same.dotZ]
    | cons b bs => simp only [dot, same.dotZ, List.getD_cons_zero, List.getD_cons_succ]; rw [ih]; push_cast; ring

theorem dot_sum (a : List ℤ) (u v : ℕ → ℝ) : dot a (fun i => u i + v i) = dot a u + dot a v := by
  induction a generalizing u v with
  | nil => simp [dot]
  | cons a as ih => simp only [dot]; rw [ih (fun i => u (i + 1)) (fun i => v (i + 1))]; ring

theorem dot_over (a : List ℤ) (u : ℕ → ℝ) (D : ℝ) : dot a (fun i => u i / D) = dot a u / D := by
  rw [show (fun i => u i / D) = fun i => D⁻¹ * u i by funext i; ring, dot_smul]; ring

/-- One row through the other axes. -/
theorem through {D : ℕ} (D0 : 0 < D) {T : List (List ℤ)} {t a a' : List ℤ} {b b' : ℤ} (e : comb a' T = a.map ((D : ℤ) * ·))
    (e' : same.dotZ a' t + D * b' = D * b) (h : ℕ → ℝ) : dot a' (turn D T t h) + b' = dot a h + b := by
  have D1 : (D : ℝ) ≠ 0 := by exact_mod_cast D0.ne'
  have r : (same.dotZ a' t : ℝ) + D * b' = D * b := by exact_mod_cast e'
  unfold turn
  rw [dot_over, dot_sum, ← dot_comb, e, dot_map, dot_whole]
  push_cast; field_simp; linarith

theorem same_true {n n' : Net} {T : List (List ℤ)} {t : List ℤ} (ok : same n n' T t = true) :
    (∀ h x, turn n.D T t (n.step h x) = n'.step (turn n.D T t h) x) ∧ ∀ h, n'.answer (turn n.D T t h) = n.answer h := by
  simp only [same, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq, List.all_eq_true, List.mem_range] at ok
  obtain ⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨⟨D0, eD⟩, eX⟩, lW⟩, lb⟩, lb'⟩, lV⟩, lo⟩, lt⟩, units⟩, rows⟩, ec⟩, eo⟩ := ok
  have D1 : (n.D : ℝ) ≠ 0 := by exact_mod_cast D0.ne'
  have u : ∀ h x, n'.unit (turn n.D T t h) x = n.unit h x := by
    intro h x; funext j
    rw [Net.unit, Net.unit, eD, eX]
    rcases lt_or_ge j n.W.length with hj | hj
    · have := through D0 (units j hj).1 (units j hj).2 h
      congr 2; linarith
    · rw [List.getD_eq_default _ _ hj, List.getD_eq_default _ _ (by omega : n'.W.length ≤ j), List.getD_eq_default _ _ (by omega : n.b.length ≤ j),
        List.getD_eq_default _ _ (by omega : n'.b.length ≤ j)]; simp [dot]
  refine ⟨fun h x => ?_, fun h => ?_⟩
  · funext i
    rw [Net.step, u, eD]
    rcases lt_or_ge i T.length with hi | hi
    · obtain ⟨e1, e2⟩ := rows i hi
      have e2' : (same.dotZ (T.getD i []) n.o : ℝ) + n.D * t.getD i 0 = n.D * n'.o.getD i 0 := by exact_mod_cast e2
      rw [turn, show n.step h x = fun i => (dot (n.V.getD i []) (n.unit h x) + ((n.o.getD i 0 : ℤ) : ℝ)) / n.D from rfl, dot_over, dot_sum, ← dot_comb, e1,
        dot_map, dot_whole]
      push_cast; field_simp; linarith
    · rw [turn, List.getD_eq_default _ _ hi, List.getD_eq_default _ _ (by omega : t.length ≤ i), List.getD_eq_default _ _ (by omega : n'.V.length ≤ i),
        List.getD_eq_default _ _ (by omega : n'.o.length ≤ i)]; simp [dot]
  · rw [Net.answer, Net.answer, eD, through D0 ec eo h]

/-- **The network that was trained, number by number**, against the program, for every stream and every change between memories that it can reach. -/
theorem original_as_program {n n' : Net} {T : List (List ℤ)} {t : List ℤ} (e : same n n' T t = true) {k : Map} {h0 z0 : List ℤ}
    (ok : form n' k = true) (N b : ℕ) (all : k.num.prod ≤ N * b) (sh : ∀ i < N, k.share n' b i = true)
    (st : turn n.D T t (point n.D h0) ∈ k.cells n'.D ∧ point n'.D z0 ∈ k.around n'.D (turn n.D T t (point n.D h0))) (l : List (Move ℝ (ℕ → ℝ)))
    (fair : Fair n.step (k.step n'.D) (k.Φ n'.D ∘ turn n.D T t) {x : ℝ | |x| ≤ 1} (turn n.D T t ⁻¹' k.cells n'.D) (k.around n'.D ∘ turn n.D T t)
      (point n.D h0, point n'.D z0) l) (x : ℝ) (hx : |x| ≤ 1) :
    let now := l.foldl (move n.step (k.step n'.D) (k.Φ n'.D ∘ turn n.D T t)) (point n.D h0, point n'.D z0)
    |n.answer (n.step now.1 x) - k.answer n'.D now.2 x| ≤ k.eps / n'.D :=
  ((reach_sound ok N b all sh).pull (turn n.D T t) (same_true e).1 (same_true e).2).every_move (s := (point n.D h0, point n'.D z0)) l st.1 st.2 fair hx

/-- The first memory in the other axes, in whole numbers. -/
theorem turn_point {D : ℕ} (D0 : 0 < D) {T : List (List ℤ)} {t h0 u0 : List ℤ} (l : t.length = T.length) (l' : u0.length = T.length)
    (e : ∀ i < T.length, same.dotZ (T.getD i []) h0 + D * t.getD i 0 = D * u0.getD i 0) : turn D T t (point D h0) = point D u0 := by
  have D1 : (D : ℝ) ≠ 0 := by exact_mod_cast D0.ne'
  funext i
  rw [turn, point, show point D h0 = fun i => ((h0.getD i 0 : ℤ) : ℝ) / D from rfl, dot_over, dot_whole]
  rcases lt_or_ge i T.length with hi | hi
  · have : (same.dotZ (T.getD i []) h0 : ℝ) + D * t.getD i 0 = D * u0.getD i 0 := by exact_mod_cast e i hi
    field_simp; linarith
  · rw [List.getD_eq_default _ _ hi, List.getD_eq_default _ _ (by omega : t.length ≤ i), List.getD_eq_default _ _ (by omega : u0.length ≤ i)]; simp [same.dotZ]

end Decompile

#print axioms Decompile.original_as_program
#print axioms Decompile.turn_point
