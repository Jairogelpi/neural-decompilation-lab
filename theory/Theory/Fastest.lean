import Mathlib.Data.Set.Card
import Mathlib.Data.Set.Card.Arithmetic
import Mathlib.Order.Disjointed
import Mathlib.Data.Set.Lattice.Indexed

/-!
# The search looks at as few boxes as any right method can

theory/COMMON.md, section 12. `System`: boxes `N` (where the network and the program can be together) and cells of inputs `C`; from a box and a cell, the boxes where it can go, and if the answers can be too far apart there.
To look at a box with a cell is one run of the network on that box, and that is what costs.

* `must_look`: a right method that says yes has looked at every box that can be reached, with every cell. If it leaves one out, a system that is equal in all that it looked at is wrong there.
* `reached_is_enough`: to look at those, and no others, is enough.
* `least_looks`: so the least number of looks is (boxes reached) times (cells).
* `each_box_once`, `next_layer`: the search by layers looks at each of them once, and needs nothing else to know the next ones.

It says nothing about the size of the boxes, nor about methods that use the formulas of the network and not only its boxes: those can need fewer looks.
-/

namespace Fastest

structure System (N C : Type*) where
  next : N → C → Set N
  bad : N → C → Prop

variable {N C : Type*} (A : System N C) (n₀ : N)

inductive Reach : N → Prop
  | start : Reach n₀
  | next {n m : N} (c : C) : Reach n → m ∈ A.next n c → Reach m

/-- No box with too different answers can be reached. -/
def Safe : Prop := ∀ n, Reach A n₀ n → ∀ c, ¬ A.bad n c

/-- Two systems that cannot be told apart by looking at `L`. -/
def Same (L : Set (N × C)) (B : System N C) : Prop := ∀ n c, (n, c) ∈ L → A.next n c = B.next n c ∧ (A.bad n c ↔ B.bad n c)

variable {A n₀}

/-- **Nothing can be left out.** `yes` is any method; when it says yes to `A` it has looked only at `L`, so it says yes to all the systems that are the same there. -/
theorem must_look {yes : System N C → Prop} (right : ∀ B, yes B → Safe B n₀) {L : Set (N × C)}
    (only : ∀ B, Same A L B → yes B) : ∀ n, Reach A n₀ n → ∀ c, (n, c) ∈ L := by
  intro n hn c
  by_contra out
  let B : System N C := ⟨A.next, fun m d => A.bad m d ∨ (m = n ∧ d = c)⟩
  have same : Same A L B := by
    refine fun m d h => ⟨rfl, ⟨Or.inl, ?_⟩⟩
    rintro (h' | ⟨rfl, rfl⟩)
    · exact h'
    · exact absurd h out
  have there : ∀ m, Reach A n₀ m → Reach B n₀ m := fun m h => by
    induction h with
    | start => exact .start
    | next d _ hm ih => exact .next d ih hm
  exact right B (only B same) n (there n hn) c (.inr ⟨rfl, rfl⟩)

/-- What the search looks at. -/
def looked (A : System N C) (n₀ : N) : Set (N × C) := {n | Reach A n₀ n} ×ˢ Set.univ

theorem reach_same {B : System N C} (h : Same A (looked A n₀) B) (n : N) : Reach A n₀ n ↔ Reach B n₀ n := by
  constructor <;> intro hn
  · induction hn with
    | start => exact .start
    | @next n m c hn hm ih => exact .next c ih ((h n c ⟨hn, trivial⟩).1 ▸ hm)
  · induction hn with
    | start => exact .start
    | @next n m c hn hm ih => exact .next c ih ((h n c ⟨ih, trivial⟩).1.symm ▸ hm)

/-- **And no more is needed**: what was looked at decides, yes or no. -/
theorem reached_is_enough {B : System N C} (h : Same A (looked A n₀) B) : Safe A n₀ ↔ Safe B n₀ := by
  constructor
  · intro s n hn c hb
    have hn' := (reach_same h n).2 hn
    exact s n hn' c ((h n c ⟨hn', trivial⟩).2.2 hb)
  · intro s n hn c hb
    exact s n ((reach_same h n).1 hn) c ((h n c ⟨hn, trivial⟩).2.1 hb)

/-- **The least number of looks** of any right method that says yes: the boxes that can be reached, times the cells. The search does exactly those. -/
theorem least_looks [Finite N] [Finite C] (safe : Safe A n₀) :
    IsLeast {k | ∃ (L : Set (N × C)) (yes : System N C → Prop), L.ncard = k ∧ (∀ B, yes B → Safe B n₀) ∧ ∀ B, Same A L B → yes B}
      ({n | Reach A n₀ n}.ncard * Nat.card C) := by
  have size : (looked A n₀).ncard = {n | Reach A n₀ n}.ncard * Nat.card C := by
    rw [looked, Set.ncard_prod, Set.ncard_univ]
  constructor
  · exact ⟨looked A n₀, fun B => Safe B n₀, size, fun _ h => h, fun B h => (reached_is_enough h).1 safe⟩
  · rintro k ⟨L, yes, rfl, right, only⟩
    rw [← size]
    exact Set.ncard_le_ncard (fun ⟨n, c⟩ h => must_look right only n h.1 c) (Set.toFinite _)

/-- The boxes known after some rounds. -/
def known (A : System N C) (n₀ : N) : ℕ → Set N
  | 0 => {n₀}
  | k + 1 => known A n₀ k ∪ {m | ∃ n ∈ known A n₀ k, ∃ c, m ∈ A.next n c}

/-- The new ones of each round: only these are looked at. -/
def layer (A : System N C) (n₀ : N) : ℕ → Set N
  | 0 => {n₀}
  | k + 1 => known A n₀ (k + 1) \ known A n₀ k

theorem known_up : Monotone (known A n₀) := monotone_nat_of_le_succ fun _ => Set.subset_union_left

/-- **To know the next round it is enough to look at the new boxes of this one.** -/
theorem next_layer (k : ℕ) : layer A n₀ (k + 1) = {m | ∃ n ∈ layer A n₀ k, ∃ c, m ∈ A.next n c} \ known A n₀ k := by
  ext m
  constructor
  · rintro ⟨h | ⟨n, hn, c, hm⟩, out⟩
    · exact absurd h out
    · refine ⟨⟨n, ?_, c, hm⟩, out⟩
      cases k with
      | zero => exact hn
      | succ k => exact ⟨hn, fun old => out (.inr ⟨n, old, c, hm⟩)⟩
  · rintro ⟨⟨n, hn, c, hm⟩, out⟩
    refine ⟨.inr ⟨n, ?_, c, hm⟩, out⟩
    cases k with
    | zero => exact hn
    | succ k => exact hn.1

/-- **Each box once**: no box is in two rounds, and together they are all that can be reached. -/
theorem each_box_once : Pairwise (Function.onFun Disjoint (layer A n₀)) ∧ ⋃ k, layer A n₀ k = {n | Reach A n₀ n} := by
  have inside : ∀ k, layer A n₀ k ⊆ known A n₀ k := fun k => by cases k with
    | zero => exact subset_rfl
    | succ k => exact Set.sdiff_subset
  have before : ∀ i j, i < j → Disjoint (layer A n₀ i) (layer A n₀ j) := by
    intro i j h
    obtain ⟨j, rfl⟩ : ∃ l, j = l + 1 := ⟨j - 1, by omega⟩
    exact Set.disjoint_left.2 fun n hi hj => hj.2 (known_up (by omega) (inside i hi))
  refine ⟨fun i j h => (Nat.lt_or_gt_of_ne h).elim (before i j) fun h => (before j i h).symm, ?_⟩
  have all : ∀ k, known A n₀ k ⊆ ⋃ i, layer A n₀ i := by
    intro k
    induction k with
    | zero => exact fun n h => Set.mem_iUnion.2 ⟨0, h⟩
    | succ k ih =>
      intro n h
      by_cases old : n ∈ known A n₀ k
      · exact ih old
      · exact Set.mem_iUnion.2 ⟨k + 1, h, old⟩
  have real : ∀ k n, n ∈ known A n₀ k → Reach A n₀ n := by
    intro k
    induction k with
    | zero => rintro n rfl; exact .start
    | succ k ih =>
      rintro n (h | ⟨m, hm, c, hn⟩)
      · exact ih n h
      · exact .next c (ih m hm) hn
  ext n
  constructor
  · intro h
    obtain ⟨k, hk⟩ := Set.mem_iUnion.1 h
    exact real k n (inside k hk)
  · intro h
    obtain ⟨k, hk⟩ : ∃ k, n ∈ known A n₀ k := by
      induction h with
      | start => exact ⟨0, rfl⟩
      | next c _ hm ih => obtain ⟨k, hk⟩ := ih; exact ⟨k + 1, .inr ⟨_, hk, c, hm⟩⟩
    exact all k hk

end Fastest

#print axioms Fastest.must_look
#print axioms Fastest.least_looks
#print axioms Fastest.next_layer
#print axioms Fastest.each_box_once
