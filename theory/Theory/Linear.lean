import Theory.General
import Mathlib.LinearAlgebra.Matrix.DotProduct
import Mathlib.Algebra.Order.BigOperators.Group.Finset

/-!
# A network read as a linear machine

`Decompile.lean` writes the program inside the memory: `h = E z + rest`, and the rest has to stay in one box. Here it is the other way:
the program READS the memory, `z ≈ Φ h`, and its step is linear, `z' = A(x) z`. What the memory keeps and `Φ` does not read asks for
nothing. So the network does not have to forget it, and does not have to be moved.
Linear machines with matrices that depend on the input are known: weighted automata (Schützenberger 1961), state-affine systems (Sontag 1979),
and they are near every filter that forgets (Grigoryeva and Ortega 2018).
-/

open Finset Matrix

namespace Decompile

section Read

variable {H X Z : Type*} {F : H → X → H} {o : H → ℝ} {f : Z → X → Z} {g : Z → X → ℝ} {Φ : H → Z} {I : Set X} {K : Set H}
  {N : H → Set Z} {ε : ℝ}

/-- One step, from the memories of `K`. `N h` are the states of the program that count as near the memory `h`. -/
structure Reading (F : H → X → H) (o : H → ℝ) (f : Z → X → Z) (g : Z → X → ℝ) (Φ : H → Z) (I : Set X) (K : Set H) (N : H → Set Z)
    (ε : ℝ) : Prop where
  stay : ∀ h ∈ K, ∀ x ∈ I, F h x ∈ K
  read : ∀ h ∈ K, Φ h ∈ N h
  step : ∀ h ∈ K, ∀ z ∈ N h, ∀ x ∈ I, f z x ∈ N (F h x)
  near : ∀ h ∈ K, ∀ z ∈ N h, ∀ x ∈ I, |o (F h x) - g z x| ≤ ε

/-- What can be done at each moment. `put h`: the whole memory is changed for any other one of `K`, and the program reads it again.
`hide h`: the memory is changed for another one that the program does not tell from its own state, and the program is told NOTHING. -/
inductive Move (X H : Type*)
  | input (x : X)
  | put (h : H)
  | hide (h : H)

def move (F : H → X → H) (f : Z → X → Z) (Φ : H → Z) (s : H × Z) : Move X H → H × Z
  | .input x => (F s.1 x, f s.2 x)
  | .put h => (h, Φ h)
  | .hide h => (h, s.2)

/-- A list of moves, each one allowed when its turn comes. -/
def Fair (F : H → X → H) (f : Z → X → Z) (Φ : H → Z) (I : Set X) (K : Set H) (N : H → Set Z) : H × Z → List (Move X H) → Prop
  | _, [] => True
  | s, a :: l => (match a with
      | .input x => x ∈ I
      | .put h => h ∈ K
      | .hide h => h ∈ K ∧ s.2 ∈ N h) ∧ Fair F f Φ I K N (move F f Φ s a) l

/-- **The program is what the network does with its memory.** After any stream and any number of changes of the memory, at any time,
the next answer of the network is that of the program within `ε`. The network is the original one: nothing is asked of what is not read. -/
theorem Reading.every_move (r : Reading F o f g Φ I K N ε) (l : List (Move X H)) {s : H × Z} (hs : s.1 ∈ K) (hz : s.2 ∈ N s.1)
    (fair : Fair F f Φ I K N s l) {x : X} (hx : x ∈ I) : |o (F (l.foldl (move F f Φ) s).1 x) - g (l.foldl (move F f Φ) s).2 x| ≤ ε := by
  induction l generalizing s with
  | nil => exact r.near _ hs _ hz _ hx
  | cons a l ih =>
    obtain ⟨ha, hl⟩ := fair
    cases a with
    | input y => exact ih (r.stay _ hs _ ha) (r.step _ hs _ hz _ ha) hl
    | put h => exact ih ha (r.read _ ha) hl
    | hide h => exact ih ha.1 ha.2 hl

/-- What the program does not read, the network does not use: two memories that are read alike give near answers for every future. -/
theorem Reading.not_read_not_used (r : Reading F o f g Φ I K N ε) {h h' : H} (hh : h ∈ K) (hh' : h' ∈ K) (same : Φ h = Φ h') (w : List X)
    (hw : ∀ y ∈ w, y ∈ I) {x : X} (hx : x ∈ I) : |o (F (w.foldl F h) x) - o (F (w.foldl F h') x)| ≤ 2 * ε := by
  have go : ∀ (w : List X) (h : H) (z : Z), h ∈ K → z ∈ N h → (∀ y ∈ w, y ∈ I) → |o (F (w.foldl F h) x) - g (w.foldl f z) x| ≤ ε := by
    intro w; induction w with
    | nil => intro h z a b _; exact r.near _ a _ b _ hx
    | cons y w ih =>
      intro h z a b c
      exact ih _ _ (r.stay _ a _ (c y (by simp))) (r.step _ a _ b _ (c y (by simp))) fun u hu => c u (by simp [hu])
  have a := go w h _ hh (r.read _ hh) hw
  have b := go w h' _ hh' (r.read _ hh') hw
  rw [← same] at b
  rw [abs_le] at *
  constructor <;> linarith [a.1, a.2, b.1, b.2]

end Read

section Linear

variable {H X κ : Type*} [Fintype κ] {F : H → X → H} {o : H → ℝ} {Φ : H → κ → ℝ} {A : X → Matrix κ κ ℝ} {c : X → κ → ℝ} {I : Set X} {K : Set H}
  {ρ : H → κ → ℝ} {ε : ℝ}

/-- **What has to be checked when the program is linear.** `ρ h` is the error allowed at the memory `h`. No piece of the numbers of the program is
needed, however many they are: only of the memory and of the input. -/
theorem linear_reading (stay : ∀ h ∈ K, ∀ x ∈ I, F h x ∈ K) (pos : ∀ h ∈ K, ∀ i, 0 ≤ ρ h i)
    (step : ∀ h ∈ K, ∀ x ∈ I, ∀ i, |Φ (F h x) i - (A x *ᵥ Φ h) i| + ∑ j, |A x i j| * ρ h j ≤ ρ (F h x) i)
    (near : ∀ h ∈ K, ∀ x ∈ I, |o (F h x) - c x ⬝ᵥ Φ h| + ∑ j, |c x j| * ρ h j ≤ ε) :
    Reading F o (fun z x => A x *ᵥ z) (fun z x => c x ⬝ᵥ z) Φ I K (fun h => {z | ∀ i, |Φ h i - z i| ≤ ρ h i}) ε where
  stay := stay
  read h hh i := by simpa using pos h hh i
  step h hh z hz x hx i := by
    have e : (A x *ᵥ Φ h) i - (A x *ᵥ z) i = ∑ j, A x i j * (Φ h j - z j) := by
      simp only [mulVec, dotProduct, mul_sub, sum_sub_distrib]
    have b : |(A x *ᵥ Φ h) i - (A x *ᵥ z) i| ≤ ∑ j, |A x i j| * ρ h j := by
      rw [e]; refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
      rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hz j) (abs_nonneg _)
    exact (abs_sub_le _ ((A x *ᵥ Φ h) i) _).trans ((add_le_add le_rfl b).trans (step h hh x hx i))
  near h hh z hz x hx := by
    have e : c x ⬝ᵥ Φ h - c x ⬝ᵥ z = ∑ j, c x j * (Φ h j - z j) := by simp only [dotProduct, mul_sub, sum_sub_distrib]
    have b : |c x ⬝ᵥ Φ h - c x ⬝ᵥ z| ≤ ∑ j, |c x j| * ρ h j := by
      rw [e]; refine (abs_sum_le_sum_abs _ _).trans (sum_le_sum fun j _ => ?_)
      rw [abs_mul]; exact mul_le_mul_of_nonneg_left (hz j) (abs_nonneg _)
    exact (abs_sub_le _ (c x ⬝ᵥ Φ h) _).trans ((add_le_add le_rfl b).trans (near h hh x hx))

end Linear

/-- A finite table is a linear machine: one number for each state, that is 1 in the state where it is. -/
theorem table_is_linear {Z B : Type*} [Fintype Z] [DecidableEq Z] (f : Z → B → Z) (g : Z → B → ℝ) (z0 : Z) (w : List B) (b : B) :
    (fun z => g z b) ⬝ᵥ w.foldl (fun v b => (Matrix.of fun i j => if f j b = i then (1 : ℝ) else 0) *ᵥ v) (Pi.single z0 1) = g (w.foldl f z0) b := by
  induction w generalizing z0 with
  | nil => simp
  | cons a w ih =>
    have e : (Matrix.of fun i j => if f j a = i then (1 : ℝ) else 0) *ᵥ (Pi.single z0 1) = Pi.single (f z0 a) 1 := by
      ext i; simp [Pi.single_apply, eq_comm]
    rw [List.foldl_cons, e, ih, List.foldl_cons]

universe v

/-- **Nothing is lost by asking for a linear program.** Every machine that forgets, of any size, is as near as one wants to a linear one with
finitely many numbers, for every stream. -/
theorem every_machine_is_linear {H : Type*} {X : Type v} [MetricSpace H] [CompactSpace H] [MetricSpace X] [CompactSpace X] {F : H → X → H}
    (hF : Continuous fun p : H × X => F p.1 p.2) (forgets : Forgets F) {o : H → ℝ} (ho : Continuous o) (h0 : H) {ε : ℝ} (hε : 0 < ε) :
    ∃ (k : ℕ) (A : X → Matrix (Fin k) (Fin k) ℝ) (c : X → Fin k → ℝ) (v : Fin k → ℝ),
      ∀ (w : List X) (x : X), |o (F (w.foldl F h0) x) - c x ⬝ᵥ w.foldl (fun v x => A x *ᵥ v) v| ≤ ε := by
  classical
  obtain ⟨B, Z, _, _, r, f, g, z0, -, near, -⟩ := every_machine_that_forgets hF forgets ho h0 hε
  obtain ⟨k, ⟨e⟩⟩ := Finite.exists_equiv_fin Z
  let f' : Fin k → B → Fin k := fun i b => e (f (e.symm i) b)
  refine ⟨k, fun x => Matrix.of fun i j => if f' j (r x) = i then (1 : ℝ) else 0, fun x i => g (e.symm i) (r x), Pi.single (e z0) 1, fun w x => ?_⟩
  have t := table_is_linear f' (fun i b => g (e.symm i) b) (e z0) (w.map r) (r x)
  have s : ∀ (w : List X) (z : Z), e.symm ((w.map r).foldl f' (e z)) = w.foldl (fun z x => f z (r x)) z := by
    intro w; induction w with
    | nil => simp
    | cons a w ih => intro z; simp [f', ← ih]
  rw [List.foldl_map] at t
  rw [t, s]
  exact near w x

end Decompile

#print axioms Decompile.Reading.every_move
#print axioms Decompile.Reading.not_read_not_used
#print axioms Decompile.linear_reading
#print axioms Decompile.every_machine_is_linear
