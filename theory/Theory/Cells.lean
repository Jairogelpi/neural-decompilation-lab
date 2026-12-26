import Mathlib.Topology.MetricSpace.Pseudo.Defs
import Mathlib.Tactic.FieldSimp
import Theory.Certificates

/-!
# When small cells prove a program

SHARP.md, section 17: the cells that can be reached from the real start.
A right program is proved with cells small enough if it has some room: if it is still right when each step can be moved by `δ`.
A network and a program that forget have that room, and the last theorem says how small the cells must be.
The idea is known (Collins 2005; Asarin and Bouajjani 2001; Ratschan 2013). Here it is for our case.
-/

namespace Certificates

variable {S X ι : Type*} [PseudoMetricSpace S] {step : S → X → S} {err : S → ℝ} {ε δ : ℝ} {s₀ : S}

/-- What can be reached if the start and each step can be moved by `δ`. -/
inductive Moved (step : S → X → S) (δ : ℝ) (s₀ : S) : S → Prop
  | start {t} : dist s₀ t ≤ δ → Moved step δ s₀ t
  | next {s t} (x : X) : Moved step δ s₀ s → dist (step s x) t ≤ δ → Moved step δ s₀ t

/-- Which cells are reached. `succ i` are the cells that the bounds say that can follow `i`. -/
inductive Reached (succ : ι → Set ι) (i₀ : ι) : ι → Prop
  | start : Reached succ i₀ i₀
  | next {i j} : Reached succ i₀ i → j ∈ succ i → Reached succ i₀ j

omit [PseudoMetricSpace S] in
/-- The cells reached are a proof, if they are near: the bounds only have to forget no cell. -/
theorem cells_sound (cell : S → ι) (succ : ι → Set ι) (all : ∀ s x, cell (step s x) ∈ succ (cell s))
    (near : ∀ s, Reached succ (cell s₀) (cell s) → err s ≤ ε) :
    Invariant step err ε s₀ {s | Reached succ (cell s₀) (cell s)} where
  start := Reached.start
  kept := fun s hs x => hs.next (all s x)
  near := near

/-- Every point of a cell reached is one that small pushes can reach. `η`: size of a cell. `θ`: how far the bounds go too far. -/
theorem reached_moved (cell : S → ι) (succ : ι → Set ι) {η θ : ℝ} (hθ : 0 ≤ θ)
    (small : ∀ s t, cell s = cell t → dist s t ≤ η)
    (tight : ∀ i, ∀ j ∈ succ i, ∃ s x t, cell s = i ∧ cell t = j ∧ dist (step s x) t ≤ θ)
    {i : ι} (h : Reached succ (cell s₀) i) : ∀ s, cell s = i → Moved step (θ + η) s₀ s := by
  induction h with
  | start => exact fun s hs => Moved.start ((small _ _ hs.symm).trans (by linarith))
  | next _ hj ih =>
    intro s hs
    obtain ⟨p, x, t, hp, ht, hd⟩ := tight _ _ hj
    refine Moved.next x (ih p hp) ((dist_triangle _ t _).trans ?_)
    linarith [small t s (ht.trans hs.symm)]

/-- **With room, small cells always prove the program.** -/
theorem cells_prove (cell : S → ι) (succ : ι → Set ι) {η θ : ℝ} (hθ : 0 ≤ θ)
    (all : ∀ s x, cell (step s x) ∈ succ (cell s))
    (small : ∀ s t, cell s = cell t → dist s t ≤ η)
    (tight : ∀ i, ∀ j ∈ succ i, ∃ s x t, cell s = i ∧ cell t = j ∧ dist (step s x) t ≤ θ)
    (room : ∀ s, Moved step (θ + η) s₀ s → err s ≤ ε) :
    Invariant step err ε s₀ {s | Reached succ (cell s₀) (cell s)} :=
  cells_sound cell succ all fun s hs => room s (reached_moved cell succ hθ small tight hs s rfl)

/-- If one step brings states nearer, small pushes never take them far from a real run. -/
theorem moved_near_run {l : ℝ} (hl0 : 0 ≤ l) (hl : l < 1) (hδ : 0 ≤ δ)
    (forgets : ∀ s t x, dist (step s x) (step t x) ≤ l * dist s t) {s : S} (h : Moved step δ s₀ s) :
    ∃ xs : List X, dist (run step s₀ xs) s ≤ δ / (1 - l) := by
  have h1 : 0 < 1 - l := by linarith
  have key : l * (δ / (1 - l)) + δ = δ / (1 - l) := by field_simp; ring
  induction h with
  | start hd => exact ⟨[], hd.trans (by rw [le_div_iff₀ h1]; nlinarith)⟩
  | @next s t x _ hd ih =>
    obtain ⟨xs, hx⟩ := ih
    refine ⟨xs ++ [x], (dist_triangle _ (step s x) _).trans ?_⟩
    have : run step s₀ (xs ++ [x]) = step (run step s₀ xs) x := by simp [run]
    rw [this, ← key]
    exact add_le_add ((forgets _ _ _).trans (mul_le_mul_of_nonneg_left hx hl0)) hd

/-- **How small.** The program is right with `e` in place of `ε`, a step brings states nearer by `l < 1`, and the error of the output changes at most `κ` times the distance.
Then cells with `κ (θ + η) / (1 - l) ≤ ε - e` prove it, for every length. -/
theorem cells_prove_forgetting (cell : S → ι) (succ : ι → Set ι) {η θ l κ e : ℝ} (hη : 0 ≤ η) (hθ : 0 ≤ θ)
    (hl0 : 0 ≤ l) (hl : l < 1) (hκ : 0 ≤ κ)
    (all : ∀ s x, cell (step s x) ∈ succ (cell s))
    (small : ∀ s t, cell s = cell t → dist s t ≤ η)
    (tight : ∀ i, ∀ j ∈ succ i, ∃ s x t, cell s = i ∧ cell t = j ∧ dist (step s x) t ≤ θ)
    (forgets : ∀ s t x, dist (step s x) (step t x) ≤ l * dist s t)
    (smooth : ∀ s t, err t ≤ err s + κ * dist s t)
    (right : Safe step err e s₀) (size : κ * ((θ + η) / (1 - l)) ≤ ε - e) :
    Invariant step err ε s₀ {s | Reached succ (cell s₀) (cell s)} := by
  refine cells_prove cell succ hθ all small tight fun s hs => ?_
  obtain ⟨xs, hx⟩ := moved_near_run hl0 hl (by linarith) forgets hs
  linarith [smooth (run step s₀ xs) s, right xs, mul_le_mul_of_nonneg_left hx hκ]

end Certificates

#print axioms Certificates.cells_prove
#print axioms Certificates.cells_prove_forgetting
