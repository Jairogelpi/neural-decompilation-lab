# INV-01.07 · H1: can bounds refute false mechanisms without refuting the true one?

**Status:** 2026-12-23. Written and committed **before** running the evaluation networks. Where it comes from: [objective](../../papers/objective_2026-12-23.md), sections 3 and 6.

## 1. Question

Three programs compute the same function and add it up in different ways (g = 1 if c > 0):

| | Last step | Part that a group of units must add |
|---|---|---|
| **A** | g·f₁ + (1 − g)·f₀ | g·f₁ |
| **B** | f₀ + g·(f₁ − f₀) | f₀ |
| **C** | f₁ + (1 − g)·(f₀ − f₁) | f₁ |

Given a network and its function, `shares.fit` gives a lower bound of the largest error of each one, for **every** group of units of the last hidden layer. **Does it refute the false ones and not the true one**, when the mechanism is known to us and hidden from the analysis?

## 2. Networks

Built by hand, two hidden layers, inputs a, b, c as in T1. In each one:
- **Mechanism:** A, B and C in turn. f₁ and f₀ are two different operations among a + b, a − b and a·b, at random.
- **What could confuse the analysis:** each part split into 1–3 units with random weights; random scale and order; 0–8 unused units; 0–8 pairs of random units that cancel each other; noise of 1 % in every weight.
- The error of the network must be ≤ 0.1. If it is not, only the noise is drawn again, 20 % smaller.

| Arm | Networks | What changes |
|---|---|---|
| **main** | 100 | Nothing. The criterion applies only here |
| pairs16, pairs32, pairs64 | 20 each | That many cancelling pairs |
| rotated | 20 | One more layer that rotates the units, as in K3 |

The analysis receives the network, f₁ and f₀. It never receives the mechanism.

## 3. Reading, fixed now

A program is **refuted** if its bound is above 0.2, the limit used in F4 and in the first measurement.

- **Error of type 1:** the true program is refuted.
- **Error of type 2:** at least one false program is not refuted.

| Networks of `main` with an error | Conclusion |
|---|---|
| At most 5 of type 1 **and** at most 5 of type 2 | H1 holds in these networks |
| More than 5 of either | **H1 is refuted** as stated |

The 95 % Clopper–Pearson interval is given for both. With 5 of 100 it reaches 11 %, so passing does not prove a rate below 5 %.

**Predictions for the other arms**, without criterion:
- **Cancelling pairs: it will stop being useful.** Each pair lets the analysis add or remove a function for free. With enough of them any part can be formed. False programs will survive in most networks with 64 pairs.
- **Rotated: the true program will be refuted in 10 to 50 % of the networks**, as happened in K3.

## 4. What was seen before fixing this

- K1–K6, five trained and three untrained networks ([objective](../../papers/objective_2026-12-23.md), section 3).
- 16 development networks (indices from 1000) made with an earlier version of the generator, to check that it worked: 4 of `main`, all right; 4 with 16 pairs, one false program kept; 4 with 64 pairs, false programs kept in all; 4 rotated, the true program refuted in one.
- That version was changed for one reason: when the noise spoiled a network, it drew the mechanism again, and this favoured C.
- The same 16 with the final version: 4 of `main`, all right; 16 pairs, all right; 64 pairs, false programs kept in all; rotated, the true program refuted in one and a false one kept in none. **The predictions of section 3 come from these 32.**

## 5. What it cannot show

- These networks are made by us, and their mechanism **is** located in units. Trained networks may not have one of these three.
- A program that is not refuted is not confirmed.
- It covers only a last step that is a sum, and only the last hidden layer.
- The bound uses 3,000 points and floating point, with no proof of its rounding. It is a lower bound up to the precision of the solver.

## 6. Result (run after commit `c8fbe4b`)

`results/shares_h1.json`, 180 networks.

| Arm | Networks | Units | True program refuted | A false one not refuted |
|---|---|---|---|---|
| **main** | 100 | 7–31 | **0** | **0** |
| pairs16 | 20 | 38–49 | 0 | 3 |
| pairs32 | 20 | 71–81 | 0 | 11 |
| pairs64 | 20 | 134–144 | 0 | **20** |
| rotated | 20 | 10–26 | **8** | 0 |

**By the rule of section 3, H1 holds in these networks.** The 95 % interval is 0 to 3.6 % for each error. In `main` the largest bound of a true program is 0.08 and the smallest of a false one is 0.35: the limit of 0.2 is not a delicate choice there. Both predictions for the other arms hold as well (20 of 20 with 64 pairs; 40 % when rotated).

**What this is worth**
1. **Half of the criterion was almost guaranteed.** If the mechanism is a group of units, that group has a small error, and a lower bound over all groups cannot be above it. So "0 true programs refuted" follows from how the networks were built. We should have seen it before running. The informative half is the other one: no false program survived.
2. **Redundancy makes the bound useless.** With units that cancel, false programs survive. They are not refuted, and nothing says so unless one looks. So "not refuted" must be reported as *undecided*.
3. **A rotation causes false refutations.** With 8 of 20, "refuted" means "not held in units of this layer". It does **not** mean "the network does not compute it that way".

**Consequence for the five trained networks.** Their three programs were refuted (bounds of 0.40 or more). By point 3 the correct reading is: *no group of units of the last hidden layer holds those parts*. A mechanism spread over directions is still possible.

**Next.** H2 is the natural test, because it asks whether training can put the mechanism in units. Before it, the case of point 3 needs an answer: a bound over **directions** would cover rotations, but "present" in the first measurement shows that free directions accept almost anything. Something in between is missing, and we do not have it.
