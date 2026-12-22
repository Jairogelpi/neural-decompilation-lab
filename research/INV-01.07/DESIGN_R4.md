# INV-01.07 · Revision 4: is the unused branch stored? (one-page draft)

**Status:** 2026-12-22, approved for the controls and, if they pass, the pilot. Not implemented yet. No trained network has been touched. Revision 3 failed its controls; this replaces its question.

## 1. Question

> While c > 0, does layer 1 hold what is needed to produce a·b, although the network is answering a + b? And the reverse while c < 0?

It is asked **once per branch**. Programs are no longer ranked.

## 2. The test

Two blocks of k orthonormal directions in one layer: U (the unused branch) and G (the condition). Three independent inputs: x and s with c > 0, t with c < 0.

| Step | Intervention on x | If a·b is stored, the output is |
|---|---|---|
| 1 | U taken from s | Unchanged |
| 2 | U from s **and** G from t | a·b **of s** |

- **s also has c > 0.** The value inserted comes from a moment when it was not in use either. Otherwise the test could pass with something that exists only while in use.
- Only cases where a·b of s and of x differ by more than 0.15 count. The **storage score** is the share of them where both steps are right within 0.15. A layer that stores nothing scores close to 0.

## 3. What the paper check found

1. **The test cannot work in the last hidden layer, for any network.** The output is linear there, so the effect of G does not depend on what U contains. Step 1 forces U to have no effect; then step 2 cannot depend on s. The answer would always be "no", even if the branch is stored. The same holds for any layer followed only by linear operations (K3, layers 2 and 3). **So the question is asked only in layer 1 of our networks.**
2. **The table proposed in revision 3 was wrong for K4.** Its layer 2 is the last hidden one. K4 cannot be a control here.
3. **The test is an interaction.** If it passes, the output with both blocks changed, minus each one alone, plus the original, equals a·b(s) − a·b(x). Interactions come back, now between directions instead of units.
4. **It works where we know the answer.** With the known directions of K1, layer 1, both steps are right in 100 % of 20,000 cases, for both branches. In K4 layer 2 and K3 layer 2 the interaction is exactly 0, as point 1 says.
5. **It says less than "the result is stored".** With k > 1, U may carry the ingredients of a·b and not the product. Only k = 1 would support the stronger claim, and in the diagnosis one direction was not enough in layer 1.
6. **Most of the data already exists.** It is one part of the *select* pairs of the diagnosis (0.86). What is new: s and x on the same side, one question per branch, and controls with a known "no".

**Known risk.** A subspace can seem to carry a variable by waking a path that the network does not use ([Makelov et al.](https://arxiv.org/abs/2311.17030)), and learned directions can show effects that come from their objective ([2611.05033](https://arxiv.org/abs/2611.05033)). So far only the abstracts were read; both must be read in full before writing code.

## 4. Controls, required before any trained network

Two new hand-built networks with three hidden layers, tested in the second. The third layer selects, so point 1 does not apply.

| Network, layer | a·b stored while unused | a + b stored while unused |
|---|---|---|
| K1, 1 | Yes | Yes |
| **K5**, 2: a + b always kept, a·b switched off when unused | **No** | Yes |
| **K6**, 2: the reverse | Yes | **No** |

- Directions are **learned**, not given. "Yes" must score ≥ 0.80 and "No" ≤ 0.50. **If one fails, the work stops.**
- **The "No" cases are the hard part.** In K5, |a + b| is present and is related to a·b, so a learned block could write a rough guess into the switched-off units. This is exactly the known risk above.

## 5. Pilot on the five development networks (only if the controls pass)

- Layer 1, both branches, k = 4 (k = 1 and 8 as sensitivity), new inputs.
- **Stored:** median ≥ 0.80, and ≥ 0.10 above the same test with a false content (a − b, max, a or b in place of the unused branch) and above untrained networks. **Not stored:** ≤ 0.50. Anything else: undetermined.
- About 100 fits, less than one hour on the laptop, 0 $. No evaluation seed and no T2 network.

| Answer | What it changes |
|---|---|
| Stored in both | The network prepares both branches and chooses later. The program to extract has three parts: two operations and a selector |
| Not stored | The condition acts from the start. *Select* is the wrong program for layer 1 |
| Undetermined | Directions of this kind do not settle it. We would stop asking which program and move to another method |

## 6. Limits

We still supply the operations: this is not decompilation. "Stored" means "available to the network if the condition changes", nothing stronger. A quick search found no earlier test of the unused branch of a conditional, but it was one query: it does not support any claim of novelty.
