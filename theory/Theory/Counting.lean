import Mathlib.Algebra.Order.Ring.GeomSum
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Set.Card
import Mathlib.Data.Real.Basic
import Mathlib.Tactic

/-!
# Most networks have no short program

"Open any trained network and get a short program" is false, in every language of programs: there are not enough short programs.
The argument is the usual one of counting (Kolmogorov). What it says here: that a program is readable depends on what the network learned, and no method can change it.
-/

namespace Counting

/-- There are fewer than `2 ^ k` programs with fewer than `k` bits. -/
theorem few_programs (k : ℕ) : {p : List Bool | p.length < k}.Finite ∧ {p : List Bool | p.length < k}.ncard < 2 ^ k := by
  classical
  let S : Finset (List Bool) := (Finset.range k).biUnion fun l => (Finset.univ : Finset (Fin l → Bool)).image List.ofFn
  have e : {p : List Bool | p.length < k} = ↑S := by
    ext p
    simp only [Set.mem_setOf_eq, S, Finset.coe_biUnion, Finset.coe_range, Set.mem_iUnion, Finset.coe_image, Finset.coe_univ, Set.image_univ, Set.mem_range, Set.mem_Iio, exists_prop]
    exact ⟨fun h => ⟨p.length, h, p.get, List.ofFn_get p⟩, fun ⟨l, h, f, hf⟩ => by rw [← hf]; simpa using h⟩
  rw [e, Set.ncard_coe_finset]
  refine ⟨S.finite_toSet, ?_⟩
  calc S.card ≤ ∑ l ∈ Finset.range k, 2 ^ l := Finset.card_biUnion_le.trans (Finset.sum_le_sum fun l _ => Finset.card_image_le.trans (by simp))
    _ < 2 ^ k := Nat.geomSum_lt le_rfl fun l h => Finset.mem_range.1 h

/-- **In any language, fewer than `2 ^ k` of the `2 ^ n` networks have a program of fewer than `k` bits.** `run` says what a program does, `near` what is near enough,
and no program is near to two of the networks. With `k = n - 10`: fewer than 1 in 1,024. -/
theorem most_need_their_size {B : Type*} {n k : ℕ} (run : List Bool → B) (near : B → B → Prop) (net : (Fin n → Bool) → B)
    (apart : ∀ b a a', near b (net a) → near b (net a') → a = a') :
    {a | ∃ p : List Bool, p.length < k ∧ near (run p) (net a)}.ncard < 2 ^ k := by
  classical
  refine lt_of_le_of_lt ?_ (few_programs k).2
  let p : (Fin n → Bool) → List Bool := fun a => if h : ∃ p : List Bool, p.length < k ∧ near (run p) (net a) then h.choose else []
  have ok : ∀ a, (∃ p : List Bool, p.length < k ∧ near (run p) (net a)) → (p a).length < k ∧ near (run (p a)) (net a) := fun a h => by
    simp only [p, dif_pos h]; exact h.choose_spec
  refine Set.ncard_le_ncard_of_injOn p (fun a h => (ok a h).1) (fun a h a' h' same => ?_) (few_programs k).1
  exact apart _ a a' (ok a h).2 (same ▸ (ok a' h').2)

/-- The smallest layer that there is: one number for each letter. Every language model has it. -/
def table {n : ℕ} (a : Fin n → Bool) (x : Fin n) : ℝ := if a x then 1 else 0

theorem table_apart {n : ℕ} (b : Fin n → ℝ) (a a' : Fin n → Bool) (h : ∀ x, |b x - table a x| < 1 / 2) (h' : ∀ x, |b x - table a' x| < 1 / 2) : a = a' := by
  funext x
  have p := abs_lt.1 (h x); have q := abs_lt.1 (h' x)
  unfold table at p q
  cases c : a x <;> cases c' : a' x <;> simp only [c, c', if_true, Bool.false_eq_true, if_false] at p q ⊢ <;> linarith [p.1, p.2, q.1, q.2]

/-- **There is a network with `n` numbers whose shortest program, in the language that one wants, has `n` bits or more.** So no method opens every network. -/
theorem some_network_is_its_own_program (n : ℕ) (run : List Bool → Fin n → ℝ) :
    ∃ a : Fin n → Bool, ∀ p : List Bool, (∀ x, |run p x - table a x| < 1 / 2) → n ≤ p.length := by
  by_contra! no
  have all : {a : Fin n → Bool | ∃ p : List Bool, p.length < n ∧ ∀ x, |run p x - table a x| < 1 / 2} = Set.univ :=
    Set.eq_univ_of_forall fun a => by obtain ⟨p, h, l⟩ := no a; exact ⟨p, l, h⟩
  have := most_need_their_size (k := n) run (fun b c => ∀ x, |b x - c x| < 1 / 2) table table_apart
  rw [all, Set.ncard_univ, Nat.card_eq_fintype_card] at this
  simp at this

end Counting

#print axioms Counting.most_need_their_size
#print axioms Counting.some_network_is_its_own_program
