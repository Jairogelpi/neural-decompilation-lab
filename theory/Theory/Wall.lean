import Theory.Noise
import Mathlib.Data.Fintype.Pi
import Mathlib.Order.Interval.Set.Basic
import Mathlib.Topology.MetricSpace.Pseudo.Pi
import Mathlib.Data.Fin.Tuple.Basic
import Mathlib.SetTheory.Cardinal.Finite

/-!
# A wall: no finite table is always small

theory/COMMON.md, section 14. The network here keeps its last `m + 1` inputs, numbers from 0 to 1, and answers with the oldest.
It has `m + 1` numbers of memory, in a closed box, it is continuous, it forgets, and it stands noise. So all the good
theorems of `Noise.lean` are about it. But a finite machine that is near it, whoever found it and however, has at least
`2 ^ (m + 1)` states. The argument is the one of Myhill and Nerode.

The wall is for tables and for proofs by cells, not for programs with numbers: "keep the last inputs" is a short program.
-/

namespace Wall

open Noise

abbrev I := Set.Icc (0 : ℝ) 1

variable {m : ℕ}

/-- The new input goes in, the oldest goes out. -/
def step (s : Fin (m + 1) → I) (x : I) : Fin (m + 1) → I := Fin.cons x fun i : Fin m => s i.castSucc

def out (s : Fin (m + 1) → I) : I := s (Fin.last m)

theorem after_append {P X : Type*} (next : P → X → P) (p : P) (new past : List X) :
    after next p (new ++ past) = after next (after next p past) new := by
  induction new with
  | nil => rfl
  | cons x l ih => simp [after, ih]

/-- What it keeps is what came in. -/
theorem read (s₀ : Fin (m + 1) → I) (l : List I) (k : Fin (m + 1)) (h : k.val < l.length) : after step s₀ l k = l[k.val] := by
  induction l generalizing k with
  | nil => simp at h
  | cons x l ih =>
    refine Fin.cases ?_ (fun i => ?_) k (motive := fun k => ∀ h : k.val < (x :: l).length, after step s₀ (x :: l) k = (x :: l)[k.val]) h
    · intro _; rfl
    · intro h
      have := ih i.castSucc (by simpa using h)
      simpa [after, step] using this

/-- What it has in place `i` is in place `i + j` after `j` more inputs. -/
theorem later (s : Fin (m + 1) → I) (x : I) (j : ℕ) (i k : Fin (m + 1)) (h : i.val + j = k.val) :
    after step s (List.replicate j x) k = s i := by
  induction j generalizing k with
  | zero => exact congrArg s (Fin.ext (by simpa using h.symm))
  | succ j ih =>
    obtain ⟨k', rfl⟩ := Fin.exists_succ_eq.2 (show k ≠ 0 by rintro rfl; simp at h)
    have := ih k'.castSucc (by simp at h ⊢; omega)
    simpa [List.replicate_succ, after, step] using this

/-- It stands noise: an error of `δ` in each step moves the answer `(m + 1) δ` at most, for every length. -/
theorem stands (s₀ : Fin (m + 1) → I) {δ : ℝ} (hδ : 0 ≤ δ) : Stands step out s₀ δ ((m + 1) * δ) := by
  have all : ∀ past s, Noisy step s₀ δ past s → ∀ k : Fin (m + 1), dist (s k) (after step s₀ past k) ≤ (k.val + 1) * δ := by
    intro past s h
    induction h with
    | start => intro k; simp only [after, dist_self]; positivity
    | @next past s s' x _ hd ih =>
      intro k
      have one := (dist_le_pi_dist s' (step s x) k).trans hd
      refine (dist_triangle _ (step s x k) _).trans ?_
      refine Fin.cases ?_ (fun i => ?_) k (motive := fun k => dist (s' k) (step s x k) ≤ δ →
        dist (s' k) (step s x k) + dist (step s x k) (after step s₀ (x :: past) k) ≤ (k.val + 1) * δ) one
      · intro one; simpa [after, step] using one
      · intro one
        have := ih i.castSucc
        simp only [after, step, Fin.cons_succ, Fin.val_succ, Fin.val_castSucc, Nat.cast_add, Nat.cast_one] at this one ⊢
        linarith
  intro past s h
  simpa [out] using all past s h (Fin.last m)

/-- **Every finite machine near this network is huge**, whoever found it. -/
theorem table_is_big {P : Type*} [Finite P] (s₀ : Fin (m + 1) → I) (next : P → I → P) (answer : P → I) (p₀ : P) {ε : ℝ} (hε : ε < 1 / 2)
    (near : ∀ past, dist (out (after step s₀ past)) (answer (after next p₀ past)) ≤ ε) : 2 ^ (m + 1) ≤ Nat.card P := by
  let bit : Bool → I := fun b => if b then ⟨1, by simp⟩ else ⟨0, by simp⟩
  let word : (Fin (m + 1) → Bool) → List I := fun f => List.ofFn fun i => bit (f i)
  have kept : ∀ f k, after step s₀ (word f) k = bit (f k) := fun f k => by
    rw [read s₀ (word f) k (by simp [word, Nat.lt_succ_iff.1 k.isLt])]; simp only [word, List.getElem_ofFn]
  have inj : Function.Injective fun f => after next p₀ (word f) := by
    intro f g same
    funext i
    by_contra differ
    let more := List.replicate (m - i.val) (bit false)
    have seen : ∀ f, out (after step s₀ (more ++ word f)) = bit (f i) := fun f => by
      rw [after_append, out, later _ _ _ i _ (by simp; omega), kept]
    have a := near (more ++ word f)
    have b := near (more ++ word g)
    have same' : after next p₀ (more ++ word f) = after next p₀ (more ++ word g) := by
      rw [after_append, after_append]; exact congrArg (after next · more) same
    rw [seen, same'] at a
    rw [seen] at b
    have far : dist (bit (f i)) (bit (g i)) = 1 := by
      cases hf : f i <;> cases hg : g i <;> simp_all [bit, Subtype.dist_eq, Real.dist_eq]
    have := dist_triangle_right (bit (f i)) (bit (g i)) (answer (after next p₀ (more ++ word g)))
    linarith
  simpa using Nat.card_le_card_of_injective _ inj

end Wall

#print axioms Wall.stands
#print axioms Wall.table_is_big
