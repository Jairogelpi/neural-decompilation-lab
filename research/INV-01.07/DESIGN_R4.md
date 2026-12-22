# INV-01.07 · Revision 4: is the unused branch stored? (one-page draft)

**Status:** 2026-12-22. **Stopped: two of the six controls failed (§7).** The pilot on trained networks was not run. Revision 3 also failed its controls; this one had replaced its question.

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

**Known risk.** A subspace can seem to carry a variable by waking a path that the network does not use ([Makelov et al.](https://arxiv.org/abs/2311.17030)), and learned directions can show effects that come from their objective ([2611.05033](https://arxiv.org/abs/2611.05033)). The main text of both was read before writing code; the appendices only in part.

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

## 7. Result of the controls: two of six fail

`controls_r4.py`, about two minutes on a laptop, `results/controls_r4.json`. Storage score with k = 4, the main setting:

| Network, layer | Unused branch | Stored? | Score | Required | |
|---|---|---|---|---|---|
| K1, 1 | a·b | Yes | 1.00 | ≥ 0.80 | passes |
| K1, 1 | a + b | Yes | **0.27** | ≥ 0.80 | **fails** |
| K5, 2 | a·b | **No** | **0.55** | ≤ 0.50 | **fails** |
| K5, 2 | a + b | Yes | 1.00 | ≥ 0.80 | passes |
| K6, 2 | a·b | Yes | 1.00 | ≥ 0.80 | passes |
| K6, 2 | a + b | **No** | 0.14 | ≤ 0.50 | passes |

The two failures are different.

1. **K1, a false "no": the search did not find the directions.** With k = 1 and k = 8 the same case scores 1.00. With k = 1, another "yes" fails instead (K5, a + b: 0.06). Three random starts are not enough. More starts might fix this.
2. **K5, a false "yes": the fault is in the question, not in the search.** It scores 0.55 with k = 1, 4 and 8. The product units are exactly 0 while c > 0, so nothing is stored. But the layer keeps the size of a + b, and a·b can be guessed from it: a linear guess has a correlation of 0.85 and is right in 0.64 of the cases (`why_k5_fails.py`, exploratory). The learned directions read that guess and write it into the switched-off units, which the network never does. This is the illusion of Makelov et al., and §4 named it as the risk.

**The limit of 0.50 was mine and had no calculation behind it.** The figure of 0.64 could have been worked out before running, and it already announced the failure. The limit is not changed after seeing the result.

**The check from the paper does not rescue the test.** Removing from the inserted value what the next layer ignores lowers K5 to 0.20, but it also lowers a true "yes" (K1, a + b, k = 1) from 1.00 to 0.24. In trained networks the next layer reads every direction, so it would remove nothing.

## 8. Consequence

**In layer 1 of a trained network this test would probably say "yes" whatever the network does.** That layer is made of many simple functions of a and b, from which a·b can be guessed much better than in K5. A "yes" would not tell us whether the network uses it. We have not tested this; it is the reason not to insist.

Two designs in a row have failed on known networks for the same underlying reason: **what can be read or written with learned directions is not what the network does.** Following §5, the recommendation is to **stop asking which program the network runs by means of learned directions.**

What still stands is the diagnosis: with the right program, learned directions predict interventions better than with every rival tried. In the light of this result it must be read with more care: it shows that the program is *compatible* with the layer, not that the network works that way.

**Suggested next step (not designed yet):** learn nothing. In K1, reading the variables through the network's own weights gave 1.00 where the learned reader gave 0.77. The networks are small enough to be written exactly as a set of linear pieces. The question would become whether those pieces can be simplified into a short program, first in K1–K6, where the answer is known.
