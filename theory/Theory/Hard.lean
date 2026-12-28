import Mathlib.Basic.Real.Basic
import Mathlib.Tactic

/-!
# Why the general case is expensive

Known: to verify a ReLU network is NP-hard (Katz and others 2017). Here it is proved for our question, "is this program right?", with the shortest program there is: always 0.

From any formula of logic (a list of clauses) `Hard.net` makes a ReLU network with `7 + 9 clauses + 17 letters` operations. The program `0` is right in the whole box if and only if the formula
cannot be satisfied (`right_iff`), and the error is never small: it is 0 everywhere, or it is 1 somewhere. So a checker that always gives the right answer, for every network, decides SAT. That this
costs more than any power of the size is P ≠ NP, which nobody has proved, and it is not proved here.

A way out must give something up. `Any.check` looks once at each operation, and in exchange it can say no to a right program.
-/

namespace Hard

/-- A network with only sums and ReLU. -/
inductive Net
  | num (q : ℚ)
  | input (i : ℕ)
  | add (a b : Net)
  | mul (q : ℚ) (a : Net)
  | relu (a : Net)

namespace Net

noncomputable def eval (x : ℕ → ℝ) : Net → ℝ
  | num q => q
  | input i => x i
  | add a b => a.eval x + b.eval x
  | mul q a => q * a.eval x
  | relu a => max (a.eval x) 0

def size : Net → ℕ
  | num _ => 1
  | input _ => 1
  | add a b => a.size + b.size + 1
  | mul _ a => a.size + 1
  | relu a => a.size + 1

end Net

open Net

/-- A formula: each clause is a list of letters, `(i, true)` for variable `i` and `(i, false)` for its contrary. -/
abbrev Formula := List (List (ℕ × Bool))

/-- Some values of the variables make a letter true in every clause. -/
def Sat (F : Formula) : Prop := ∃ a : ℕ → Bool, ∀ c ∈ F, ∃ l ∈ c, a l.1 = l.2

def bit (i : ℕ) : Net := relu (input i)
def letter (l : ℕ × Bool) : Net := if l.2 then add (num 0) (mul 1 (bit l.1)) else add (num 1) (mul (-1) (bit l.1))
def sum : List Net → Net
  | [] => num 0
  | a :: l => add a (sum l)
/-- `min 1 (sum of its letters)` -/
def clause (c : List (ℕ × Bool)) : Net := add (num 1) (mul (-1) (relu (add (num 1) (mul (-1) (sum (c.map letter))))))
/-- how far a variable is from being 0 or 1: `min b (1 - b)` -/
def off (l : ℕ × Bool) : Net := add (bit l.1) (mul (-1) (relu (add (mul 2 (bit l.1)) (num (-1)))))
def net (F : Formula) : Net := relu (add (num (1 - F.length)) (add (sum (F.map clause)) (mul (-1) (sum (F.flatten.map off)))))

theorem eval_sum (x : ℕ → ℝ) : ∀ l : List Net, (sum l).eval x = (l.map (eval x)).sum
  | [] => by simp [sum, eval]
  | a :: l => by simp [sum, eval, eval_sum x l]

theorem size_sum : ∀ l : List Net, (sum l).size = 1 + (l.map fun a => a.size + 1).sum
  | [] => rfl
  | a :: l => by simp only [sum, size, size_sum l, List.map_cons, List.sum_cons]; omega

theorem size_letter (l) : (letter l).size = 5 := by unfold letter; split_ifs <;> rfl

theorem size_clause (c) : (clause c).size = 8 + 6 * c.length := by
  simp only [clause, size, size_sum, List.map_map]
  rw [List.map_congr_left (g := fun _ => 6) (fun l _ => by simp [size_letter])]
  simp; omega

/-- **The network is as long as the formula**, up to a fixed factor. -/
theorem size_net (F : Formula) : (net F).size = 7 + 9 * F.length + 17 * F.flatten.length := by
  have h1 : ((F.map clause).map fun a => a.size + 1).sum = 9 * F.length + 6 * F.flatten.length := by
    induction F with
    | nil => rfl
    | cons c F ih => simp only [List.map_cons, List.sum_cons, ih, size_clause, List.length_cons, List.flatten_cons, List.length_append]; omega
  have h2 : ((F.flatten.map off).map fun a => a.size + 1).sum = 11 * F.flatten.length := by
    rw [List.map_map, List.map_congr_left (f := (fun a => a.size + 1) ∘ off) (g := fun _ => 11) (fun l _ => rfl)]
    simp only [List.map_const', List.sum_replicate, smul_eq_mul]; omega
  simp only [net, size, size_sum, h1, h2]; omega

variable {x : ℕ → ℝ}

theorem bit_mem (hx : ∀ i, |x i| ≤ 1) (i : ℕ) : 0 ≤ (bit i).eval x ∧ (bit i).eval x ≤ 1 :=
  ⟨le_max_right _ _, max_le (abs_le.1 (hx i)).2 zero_le_one⟩

theorem letter_eval (l) : (letter l).eval x = if l.2 then (bit l.1).eval x else 1 - (bit l.1).eval x := by
  unfold letter; split_ifs <;> simp [eval, sub_eq_add_neg]

theorem clause_eval (c) : (clause c).eval x = min 1 ((c.map fun l => (letter l).eval x).sum) := by
  simp only [clause, eval, eval_sum, List.map_map, Function.comp_def]
  push_cast
  rcases le_total 1 ((c.map fun l => (letter l).eval x).sum) with h | h
  · rw [min_eq_left h, max_eq_right (by linarith)]; ring
  · rw [min_eq_right h, max_eq_left (by linarith)]; ring

theorem off_eval (l) : (off l).eval x = min ((bit l.1).eval x) (1 - (bit l.1).eval x) := by
  simp only [off, eval]
  push_cast
  rcases le_total (eval x (bit l.1)) (1 - eval x (bit l.1)) with h | h
  · rw [min_eq_left h, max_eq_right (by linarith)]; ring
  · rw [min_eq_right h, max_eq_left (by linarith)]; ring

theorem net_eval (F) : (net F).eval x = max (1 - F.length + ((F.map fun c => (clause c).eval x).sum - (F.flatten.map fun l => (off l).eval x).sum)) 0 := by
  simp only [net, eval, eval_sum, List.map_map, Function.comp_def]
  push_cast
  congr 1; ring

theorem off_nonneg (hx : ∀ i, |x i| ≤ 1) (l) : 0 ≤ (off l).eval x := by
  rw [off_eval]; exact le_min (bit_mem hx _).1 (sub_nonneg.2 (bit_mem hx _).2)

theorem sum_le_length {F : Formula} : (F.map fun c => (clause c).eval x).sum ≤ F.length := by
  induction F with
  | nil => simp
  | cons c F ih =>
    simp only [List.map_cons, List.sum_cons, List.length_cons]; push_cast
    have : (clause c).eval x ≤ 1 := by rw [clause_eval]; exact min_le_left _ _
    linarith

/-- If the formula cannot be satisfied, the network is 0 in the whole box. -/
theorem zero_of_not_sat {F : Formula} (h : ¬ Sat F) (hx : ∀ i, |x i| ≤ 1) : (net F).eval x = 0 := by
  rw [net_eval, max_eq_right]
  -- the nearest values of the variables leave a clause without a true letter
  simp only [Sat, not_exists, not_forall, not_and] at h
  obtain ⟨c, hc, no⟩ := h fun i => decide (1 / 2 < (bit i).eval x)
  -- each letter of that clause is worth what its variable is off
  have each : (c.map fun l => (letter l).eval x).sum = (c.map fun l => (off l).eval x).sum := by
    congr 1
    refine List.map_congr_left fun l hl => ?_
    have := no l hl
    rw [letter_eval, off_eval]
    cases e : l.2
    · simp only [e, decide_eq_false_iff_not, not_not] at this
      rw [min_eq_right (by linarith)]; simp
    · simp only [e, decide_eq_true_eq, not_lt] at this
      rw [min_eq_left (by linarith)]; simp
  obtain ⟨F1, F2, rfl⟩ := List.append_of_mem hc
  have s1 := sum_le_length (x := x) (F := F1)
  have s2 := sum_le_length (x := x) (F := F2)
  have s : (clause c).eval x ≤ (c.map fun l => (off l).eval x).sum := by rw [clause_eval, each]; exact min_le_right _ _
  have pos : ∀ G : Formula, 0 ≤ (G.flatten.map fun l => (off l).eval x).sum := fun G =>
    List.sum_nonneg (by simp only [List.mem_map]; rintro _ ⟨l, -, rfl⟩; exact off_nonneg hx l)
  have p1 := pos F1
  have p2 := pos F2
  simp only [List.map_append, List.map_cons, List.sum_append, List.sum_cons, List.flatten_append, List.flatten_cons, List.length_append, List.length_cons]
  push_cast
  linarith

/-- If it can, the network is 1 somewhere. -/
theorem one_of_sat {F : Formula} (h : Sat F) : ∃ x : ℕ → ℝ, (∀ i, |x i| ≤ 1) ∧ (net F).eval x = 1 := by
  obtain ⟨a, ha⟩ := h
  obtain ⟨z, hz⟩ : ∃ z : ℕ → ℝ, ∀ i, z i = if a i then 1 else 0 := ⟨_, fun _ => rfl⟩
  have b : ∀ i, (bit i).eval z = if a i then 1 else 0 := fun i => by simp only [bit, eval, hz]; split_ifs <;> simp
  have o : ∀ l, (off l).eval z = 0 := fun l => by rw [off_eval, b]; split_ifs <;> simp
  have n : ∀ l, 0 ≤ (letter l).eval z := fun l => by rw [letter_eval, b]; split_ifs <;> simp
  have c1 : ∀ c ∈ F, (clause c).eval z = 1 := fun c hc => by
    obtain ⟨l, hl, e⟩ := ha c hc
    have one : (letter l).eval z = 1 := by rw [letter_eval, b, e]; cases l.2 <;> simp
    rw [clause_eval, min_eq_left]
    exact one.ge.trans (List.single_le_sum (by simp only [List.mem_map]; rintro _ ⟨l, -, rfl⟩; exact n l) _ (List.mem_map_of_mem hl))
  refine ⟨z, fun i => by rw [hz]; split_ifs <;> simp, ?_⟩
  rw [net_eval, List.map_congr_left c1, List.map_congr_left (l := F.flatten) (g := fun _ => (0 : ℝ)) fun l _ => o l]
  simp only [List.map_const', List.sum_replicate]
  simp

/-- **The program `0` is right in the whole box if and only if the formula cannot be satisfied.** For any error allowed under 1. -/
theorem right_iff (F : Formula) {ε : ℝ} (h0 : 0 ≤ ε) (h1 : ε < 1) : (∀ x : ℕ → ℝ, (∀ i, |x i| ≤ 1) → |(net F).eval x - 0| ≤ ε) ↔ ¬ Sat F := by
  constructor
  · intro h s
    obtain ⟨x, hx, e⟩ := one_of_sat s
    have := h x hx
    rw [e] at this; norm_num at this; linarith
  · intro h x hx
    rw [zero_of_not_sat h hx]; simpa using h0

/-- So who decides every network decides every formula: this is the machine that does it. -/
theorem decides_sat (checker : Net → Bool) (right : ∀ N : Net, checker N = true ↔ ∀ x : ℕ → ℝ, (∀ i, |x i| ≤ 1) → |N.eval x - 0| ≤ 1 / 2) (F : Formula) :
    (!checker (net F)) = true ↔ Sat F := by
  rw [Bool.not_eq_true', ← Bool.not_eq_true, right, right_iff F (by norm_num) (by norm_num), not_not]

end Hard

#print axioms Hard.right_iff
#print axioms Hard.decides_sat
#print axioms Hard.size_net
