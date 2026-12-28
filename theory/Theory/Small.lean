import Theory.Digits

/-!
# Without the compiler and without a reader

Here the networks are written in the file and the check is done by the kernel of Lean (`decide +kernel`): neither the compiler nor any program that reads a file is trusted. What is left to trust is the
kernel itself, and that these are the numbers one wants. They are small networks made by hand, one of each kind. In each one the network has 8 digits in one number and the copy 4; the chip of the copy may
err 5 parts in 10 million in each operation (some 8 times what a number of 32 bits rounds); and a wrong copy is rejected.
-/

namespace Small

open Any

/-- For each node: how far, and how large. Made by research/INV-06/nets.py, that is not trusted. -/
abbrev Table := List (ℚ × ℚ)
def far (l : Table) (i : ℕ) : ℚ := (l.getD i (0, 0)).1
def large (l : Table) (i : ℕ) : ℚ := (l.getD i (0, 0)).2
def chip (l : Table) (i : ℕ) : ℚ := large l i / (2 * 10 ^ 6)
def yes (N P : Net) (l : Table) (eps : ℚ) : Bool := check (far l) (large l) (chip l) N P eps

def exact : ℚ := 41421356 / 10 ^ 8
def short : ℚ := 4142 / 10 ^ 4
def wrong : ℚ := 5142 / 10 ^ 4

/-! ### A GRU of one unit and two letters. The memory is node 0. `sound` is about every stream of every length -/

def gru (u : ℚ) : Net where
  m := 1
  ops := #[.look 0 [13 / 10, -7 / 10], .lin [(0, 1 / 10), (1, 1)] 2, .look 0 [-1 / 2, 3 / 10], .lin [(0, 1 / 5), (3, 1)] 0, .sig 4, .mul 5 0, .look 0 [u, -9 / 10], .lin [(6, 1 / 4), (7, 1)] 0, .tanh 8,
    .mix 2 0 9]
  next := #[10]
  out := [10]

def gruB : Table := [(89 / 100000, 6 / 5), (13 / 250000, 7 / 5), (21 / 100000, 18 / 5), (51 / 1000000, 51 / 100), (29 / 100000, 19 / 25), (37 / 500000, 11 / 10), (11 / 10000, 7 / 5), (51 / 1000000, 91 / 100), (33 / 100000, 13 / 10), (17 / 50000, 11 / 10), (89 / 100000, 6 / 5)]

theorem gru_yes : yes (gru exact) (gru short) gruB (1 / 1000) = true := by decide +kernel
theorem gru_no : yes (gru exact) (gru wrong) gruB (1 / 1000) = false := by decide +kernel

/-! ### An LSTM of one unit. Node 0 is the answer and node 1 the cell -/

def lstm (u : ℚ) : Net where
  m := 2
  ops := #[.look 0 [7 / 10, -3 / 10], .lin [(0, 1 / 20), (2, 1)] 0, .look 0 [1 / 2, 1 / 5], .lin [(0, 1 / 20), (4, 1)] 0, .look 0 [u, -1], .lin [(0, 1 / 20), (6, 1)] 0, .tanh 7, .cell 3 5 1 8,
    .look 0 [1 / 4, 3 / 4], .sig 10, .tanh 9, .mul 11 12]
  next := #[13, 9]
  out := [13]

def lstmB : Table := [(13 / 2500, 13 / 10), (23 / 5000, 41 / 10), (51 / 1000000, 71 / 100), (19 / 50000, 39 / 50), (51 / 1000000, 51 / 100), (19 / 50000, 29 / 50), (13 / 250000, 11 / 10), (19 / 50000, 6 / 5), (39 / 100000, 11 / 10), (23 / 5000, 41 / 10), (1 / 100000, 19 / 25), (1 / 100000, 11 / 10), (47 / 10000, 11 / 10), (13 / 2500, 13 / 10)]

theorem lstm_yes : yes (lstm exact) (lstm short) lstmB (1 / 100) = true := by decide +kernel
theorem lstm_no : yes (lstm exact) (lstm wrong) lstmB (1 / 100) = false := by decide +kernel

/-! ### A transformer: a window of 2 letters, 2 numbers wide, one attention, one normalization, one ReLU. No memory -/

def transformer (u : ℚ) : Net where
  m := 0
  ops := #[.look 0 [u, -1 / 2], .look 0 [3 / 10, 4 / 5], .look 1 [u, -1 / 2], .look 1 [3 / 10, 4 / 5], .lin [(2, 1 / 2), (3, 1 / 4)] 0, .lin [(0, 2 / 5), (1, -3 / 5)] 0, .lin [(2, 2 / 5), (3, -3 / 5)] 0,
    .mul 4 5, .mul 4 6, .mean [(7, 0), (8, 2)], .mean [(7, 1), (8, 3)], .lin [(2, 1), (9, 1)] 0, .lin [(3, 1), (10, 1)] 0, .norm [11, 12] 11 1 1 (3 / 2), .norm [11, 12] 12 1 1 (3 / 2),
    .lin [(13, 3 / 5), (14, -2 / 5)] (1 / 10), .relu 15, .lin [(13, 3 / 10), (14, 1 / 5), (16, 1 / 2)] 0]
  next := #[]
  out := [17]

def transformerB : Table := [(51 / 1000000, 51 / 100), (51 / 1000000, 81 / 100), (51 / 1000000, 51 / 100), (51 / 1000000, 81 / 100), (39 / 1000000, 23 / 50), (3 / 25000, 7 / 10), (3 / 25000, 7 / 10), (83 / 1000000, 33 / 100), (83 / 1000000, 33 / 100), (7 / 50000, 13 / 25), (19 / 100000, 41 / 50), (1 / 5000, 11 / 10), (1 / 4000, 17 / 10), (29 / 50000, 8 / 5), (63 / 100000, 8 / 5), (41 / 50000, 9 / 5), (83 / 100000, 19 / 10), (11 / 12500, 9 / 5)]

theorem transformer_yes : yes (transformer exact) (transformer short) transformerB (1 / 500) = true := by decide +kernel
theorem transformer_no : yes (transformer exact) (transformer wrong) transformerB (1 / 500) = false := by decide +kernel

/-- **What `gru_yes` means**, all in one place: any stream of letters, of any length, and a chip that rounds. Only the kernel is trusted. -/
theorem gru_for_ever {x : ℕ → ℕ → ℕ} {y s v s' v' : ℕ → ℕ → ℝ} (hy : ∀ t k, |y t k| ≤ 1) (goes : ∀ t, Step (gru exact) (fun _ => 0) (x t) (y t) (s t) (v t))
    (goes' : ∀ t, Step (gru short) (fun k => chip gruB k) (x t) (y t) (s' t) (v' t)) (h0 : s 0 0 = 0) (h0' : s' 0 0 = 0) (keep : ∀ t, s (t + 1) 0 = v t 10) (keep' : ∀ t, s' (t + 1) 0 = v' t 10) (t : ℕ) :
    |v t 10 - v' t 10| ≤ 1 / 1000 := by
  have := sound (E := far gruB) (B := large gruB) (η := chip gruB) gru_yes hy goes goes'
    (fun j hj => by obtain rfl : j = 0 := by simpa [gru] using hj
                    unfold Nr; rw [h0, h0']; norm_num [far, large, gruB])
    (fun t j hj => by obtain rfl : j = 0 := by simpa [gru] using hj
                      exact Or.inl ⟨keep t, keep' t⟩) t 10 (by simp [gru])
  simpa using this

end Small

#print axioms Small.gru_for_ever
#print axioms Small.lstm_yes
#print axioms Small.transformer_yes
