import Theory.Linear

/-!
# Cells over the last inputs, and not over the memory

`Reach.lean` puts cells on the memory: their number is exponential in its size. But if a network forgets, its memory is decided by its last inputs.
Here the cells are lists of `k` inputs. `B` is a rough set of memories, for example a box. If `k` inputs lead from `B` into `B`, then every memory that
the network ever has comes from a memory of `B` with `k` inputs: `after_window`. So what is checked for those is true for ever: `window_reading`.
The work is the number of cells of `k` inputs, times the size of the network. The size of the memory is not in the exponent.

Known in control, for systems with finitely many inputs (`l`-complete abstractions, Moor and Raisch 1999). For filters it is the fading memory.
-/

namespace Decompile

variable {H X Z : Type*}

/-- The memories that the network has: from the real start, with inputs of `I`. -/
def reached (F : H → X → H) (h0 : H) (I : Set X) : Set H := {h | ∃ l : List X, (∀ x ∈ l, x ∈ I) ∧ l.foldl F h0 = h}

/-- What is looked at: `k` inputs from any memory of `B`, and fewer than `k` from the start. -/
def window (F : H → X → H) (h0 : H) (I : Set X) (B : Set H) (k : ℕ) : Set H :=
  {h | ∃ b ∈ B, ∃ l : List X, l.length = k ∧ (∀ x ∈ l, x ∈ I) ∧ l.foldl F b = h} ∪ {h | ∃ l : List X, l.length < k ∧ (∀ x ∈ l, x ∈ I) ∧ l.foldl F h0 = h}

theorem after_window {F : H → X → H} {h0 : H} {I : Set X} {B : Set H} {k : ℕ} (k0 : 0 < k) (closed : window F h0 I B k ⊆ B) :
    reached F h0 I ⊆ window F h0 I B k := by
  rintro h ⟨l, hl, rfl⟩
  induction n : l.length using Nat.strong_induction_on generalizing l with
  | _ n ih =>
    rcases lt_or_ge l.length k with c | c
    · exact Or.inr ⟨l, c, hl, rfl⟩
    · refine Or.inl ⟨(l.take (l.length - k)).foldl F h0, ?_, l.drop (l.length - k), by simp; omega, fun x hx => hl x (List.mem_of_mem_drop hx), ?_⟩
      · exact closed (ih _ (by simp; omega) _ (fun x hx => hl x (List.mem_of_mem_take hx)) rfl)
      · rw [← List.foldl_append, List.take_append_drop]

/-- **One look at `k + 1` inputs is a proof for every stream, and for every exchange of the memory with that of another past.** -/
theorem window_reading {F : H → X → H} {o : H → ℝ} {f : Z → X → Z} {g : Z → X → ℝ} {Φ : H → Z} {I : Set X} {N : H → Set Z} {ε : ℝ} {h0 : H} {B : Set H}
    {k : ℕ} (k0 : 0 < k) (closed : window F h0 I B k ⊆ B) (read : ∀ h ∈ window F h0 I B k, Φ h ∈ N h)
    (step : ∀ h ∈ window F h0 I B k, ∀ z ∈ N h, ∀ x ∈ I, f z x ∈ N (F h x)) (near : ∀ h ∈ window F h0 I B k, ∀ z ∈ N h, ∀ x ∈ I, |o (F h x) - g z x| ≤ ε) :
    Reading F o f g Φ I (reached F h0 I) N ε where
  stay := by
    rintro h ⟨l, hl, rfl⟩ x hx
    exact ⟨l ++ [x], by simpa using fun y hy => hy.elim (hl y) (fun e => e ▸ hx), by simp⟩
  read h hh := read h (after_window k0 closed hh)
  step h hh := step h (after_window k0 closed hh)
  near h hh := near h (after_window k0 closed hh)

end Decompile

#print axioms Decompile.window_reading
