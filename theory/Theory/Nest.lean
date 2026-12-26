import Mathlib.Data.List.Infix
import Mathlib.Tactic.Linarith

/-!
# Nests (INV-03, `research/INV-03/nest.py`)

A nest says where the memory can be, and it can depend on the inputs that came before (`N past memory`).
`runs h past` is the memory of the network after the inputs `past`.
-/

namespace Nest

variable {X U : Type*} (f : X → U → X) (h0 : X)

/-- The network does what it has to at every moment inside `v`, as it is known already. -/
def Held (K : List U → X → Prop) (past : List U) (x : X) (v : List U) : Prop :=
  ∀ p, p <+: v → K (past ++ p) (p.foldl f x)

/-- **The first nest.** The network is in it in its first `n` moments, and `n` inputs, whatever they are, take it into itself
(only for memories that also stay in what is already known, `K`). Then the network is in the nest for ever. -/
theorem nest_holds (K N : List U → X → Prop) (n : ℕ) (hn : 0 < n)
    (known : ∀ w : List U, K w (w.foldl f h0))
    (start : ∀ w : List U, w.length < n → N w (w.foldl f h0))
    (stay : ∀ (past : List U) (x : X) (v : List U), v.length = n → N past x → Held f K past x v →
      N (past ++ v) (v.foldl f x)) :
    ∀ w : List U, N w (w.foldl f h0) := by
  intro w
  induction hl : w.length using Nat.strong_induction_on generalizing w with
  | _ l ih =>
    by_cases h : w.length < n
    · exact start w h
    · have hs : w.take (w.length - n) ++ w.drop (w.length - n) = w := List.take_append_drop _ _
      have h1 : (w.take (w.length - n)).length < l := by simp; omega
      have h2 : (w.drop (w.length - n)).length = n := by simp; omega
      have h3 := stay _ _ _ h2 (ih _ h1 _ rfl) (fun p _ => by
        rw [← List.foldl_append]; exact known _)
      rwa [← List.foldl_append, hs] at h3

/-- **The ladder, and the table.** Once the network is known to be in `N` for ever, whatever `n` inputs do from `N` is true
of the network at every later moment. `G` can be a smaller nest, or "the output is near the table". -/
theorem ladder (K N G : List U → X → Prop) (n : ℕ)
    (known : ∀ w : List U, K w (w.foldl f h0))
    (inside : ∀ w : List U, N w (w.foldl f h0))
    (go : ∀ (past : List U) (x : X) (v : List U), v.length = n → N past x → Held f K past x v →
      G (past ++ v) (v.foldl f x)) :
    ∀ w : List U, n ≤ w.length → G w (w.foldl f h0) := by
  intro w h
  have hs : w.take (w.length - n) ++ w.drop (w.length - n) = w := List.take_append_drop _ _
  have h2 : (w.drop (w.length - n)).length = n := by simp; omega
  have h3 := go _ _ _ h2 (inside (w.take (w.length - n))) (fun p _ => by
    rw [← List.foldl_append]; exact known _)
  rwa [← List.foldl_append, hs] at h3

end Nest

#print axioms Nest.nest_holds
#print axioms Nest.ladder
