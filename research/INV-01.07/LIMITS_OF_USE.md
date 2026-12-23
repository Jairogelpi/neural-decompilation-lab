# INV-01.07 · What can be told apart by looking at what a network uses?

**Status:** 2026-12-23. Statements and proofs, asked for in [EXTRACT](EXTRACT.md), section 14. No network was trained for sections 1 to 7; section 8 is a test with trained ones, written before running it: **four of the five predictions met, one not** (section 9). Checked with numbers and with formulas in place of networks (`limits_of_use.py`, `tests/test_inv0107.py`). **Not reviewed by anyone else. No claim of novelty:** no search was done for this document.

**In short**
- Our measures only see a layer **up to changes of linear coordinates, and without the directions that the rest ignores**. That is exactly what they see, no less (section 2).
- What hides a step is not that it is a sum. It is that **the values with the same result lie flat in the layer**. A sum can be visible and a curved step can be hidden (section 4). Two sentences of EXTRACT were too strong.
- "Finished" does not last: a layer can be finished and the next one not (section 5). Our own stored results already showed it, and we had not seen it.
- "Is a − b already calculated in this layer?" has no answer, unless single units are special (section 6).

## 1. Three questions

A layer h(x), and T, the rest of the network: y = T(h(x)).

| Question | Definition here | Depends on |
|---|---|---|
| **Stored:** is Q in the layer? | Q can be read from h(x), with a reader fixed before (for example, linear) | h only |
| **Used:** what does the rest do with the layer? | How T changes when the layer is changed | h, T, **and which changes are allowed** |
| **Calculated:** how was it obtained? | The operations before h | Neither: two networks with the same h and T, and different first layers, give the same answer to every question about h and T |

**"Used" always needs a list of allowed changes.** If only the layers of real inputs are allowed, T gives y and nothing else. So everything we have learned about the inside came from layers **that no input produces**.

**Affine measures.** All of ours give the rest of the network a combination of real layers, with weights that add up to 1:

| Measure | Combination |
|---|---|
| Exchange the layer | h(x′) |
| Rebuild it (H4_COST, EXTRACT) | Mean of the h of similar inputs |
| H4 | h(z) + h(x) − h(x′) |

Not covered: changing a single unit, reading h directly, training again.

## 2. What affine measures see

Let A be the smallest flat space (affine) that contains all the h(x). A direction n is **ignored** if T(p + n) = T(p) for every p in A. The **effective layer** E is A without the ignored directions.

**Claim 1.** Two networks give the same answer to all affine measures **if and only if** their effective layers are the same up to an affine change of coordinates, with every input in the same place and the same rest.

**Proof.**
- *If.* A combination with weights that add up to 1 is kept by affine changes, and T does not see the ignored directions.
- *Only if.* Write a combination as a list of inputs and weights, without looking at the network. Two lists α and β fall on the same point of E when T(γ + α − β) = T(γ) for every list γ. Those numbers are affine measures, so both networks agree on which lists are the same point. So both effective layers are the same set of lists with the same identifications. The match is affine, takes each input to itself, and keeps T. ∎

**Consequences.** These pairs cannot be told apart by any affine measure:

| One layer | Another layer | Why |
|---|---|---|
| h | h rotated or stretched | Coordinates |
| (a·b, c) | (a·b, c, a), and a is not used | Ignored direction |
| (a, b, s) and the rest does (a − b)·s | (a − b, s) | The direction (1, 1, 0) is ignored |
| (a·c, b·c) and the rest adds | y | The same |

**The unused, the rotated and the linear steps are one single limit.** We had written it three times as three limits.

*Known relatives:* two states are the same if nothing that comes later separates them. It is the idea behind minimal automata (Myhill–Nerode) and minimal realizations of linear systems (Kalman).

## 3. What rebuilding accepts

The method rebuilds the layer from a set P: E[h | P], the mean of the layers with the same P.

**Claim 2.** P is accepted, exactly, if and only if (1) P knows y, and (2) in each group of inputs with the same P, the mean of the layers still gives that y.

*Proof.* T(E[h | P]) is a function of P. If it is y, P knows y. The rest is the definition. ∎

- **If the layer is exchanged with one other input, instead of a mean, only (1) is left.** That test sees the function and nothing of the inside.
- **How much is lost.** If the rest multiplies two numbers u and v of the layer, the error in each group is exactly −Cov(u, v). In general, about half the curvature of T times the spread inside the group. So a set that loses something is accepted when the spread is small. This is why "worse" sets came under a fixed limit of 1 % (EXTRACT, section 9).

**Claim 3. There may be no least set, even without any error.** Two examples:
- *Minimal.* The layer is (u, v) with u and v equal to ±1, and T = (1 − u²)(1 − v²). For real inputs T is always 0. u is accepted, v is accepted, and what both know (nothing) is not: the mean is (0, 0) and T = 1.
- *With our functions.* The layer keeps a, b and c, and the rest does a·b + c. With a fixed, the values with the same y form a straight line. With b fixed, too. So (a, y) and (b, y) are both accepted, and y alone is not.

**So "no least set" can be the right answer and not a defect.** No limit repairs it.

**The first example also shows that "accepted" does not mean "used for real inputs".** There y never changes, and the method still says that u is needed.

## 4. Which steps are hidden: flat, not sum

Here the layer is read through some numbers u, linearly, and the rest does g(u). In our joined networks this is exact for layer 2, by construction.

**Claim 4.**
1. **Flat.** If the values of u with the same y form a convex set (within those that means can reach), y alone is accepted: "finished". *Proof:* the mean of a convex set stays in it. ∎ This covers any sum, **and also any increasing function of a sum**.
2. **Curved.** If g is a product of powers of the u, all positive, and y is not 0, then a set accepted must know every u. *Proof:* on a group, Σ kᵢ log uᵢ is constant. The logarithm is strictly concave, so if the u are not constant in the group, their mean gives a larger product. ∎ With different signs this holds for sets that know the signs. For the others it is checked only with the sets of our language.

**So EXTRACT, section 9, said too much.** "Adding is not a step" is true when the layer keeps the two parts so that they are read linearly. What matters is the shape:

| The layer keeps | The rest does | Answer |
|---|---|---|
| a, b | exp(a + b), clearly curved | **Finished** |
| exp a, exp b | a + b, a sum | **Nothing joined:** the sum is visible |
| log a, log b (a, b positive) | a·b, a product | **Finished** |

**And section 1 of EXTRACT too.** (a·b, s) and (y, s) forget the same inputs: that stays. But "H4 cannot tell them apart" is false in the simple case. If the layer keeps (y, s) and the rest reads y, then s is ignored, H4 does not see it, and EXTRACT says "finished". So when the answer is (a·b, s) and y alone was rejected, **something curved is still to be done**.
- *What remains of the limit:* a finished layer whose rest does strange things with s for values that no input produces. Claim 1 of [H4_CURVED](H4_CURVED.md) says that this cannot be removed.
- The mark "it may be already finished" is therefore too cautious.

**Three numbers in two.** Two continuous expressions cannot know three free numbers. A sign can be packed: b + sign(c) gives back both. So in the trap (a, b, s) "nothing joined" was possible, and in the trap (a, b, c) **it was impossible**: the best answer was "no set". Our expected answer there was also wrong. It does not change Y2, which counts proposals.

## 5. "Finished" does not last

**Claim 5.** A layer can be finished and the next one not.

*Proof.* A layer keeps (y, k). The next one, (y, k, |k|), and the rest gives y + |second| − third. For real inputs the last two cancel. From the first layer k is ignored. From the second one, two inputs with the same y and different k have a mean where |mean of k| is not the mean of |k|: the output breaks. ∎ Everything here can be done with ReLU units.

**In results that we already had** (`extract2.json`): of the 20 networks with a last step that is a sum, 20 are "finished" in layer 2, and in **layer 3 the parts are found again in 18**. In the trap (a − b)·s, layer 2 gives (a − b, s) and layer 3 "nothing joined", in 10 of 10. This was seen after proving the claim, not predicted before.

**So the answers of the layers, one after another, are not the steps of a program.** Each one speaks of a layer and of what comes after it for layers that nobody produces.

## 6. What this means for "stored + used + calculated"

- **Stored + used gives something new:** "a is in the layer and the rest ignores it". That is what separates (a·b, c, a) from (a·b, c).
- **It does not give "calculated".** A layer with a, b and s, and a layer with a − b, a and s, are the same in other coordinates. Asking which of them "has already subtracted" has no answer unless we say that single units are special. It is not a defect of the method, it is a question without content.
- **What does have content:** which curved steps are still to be done, up to linear changes.

## 7. Does it explain what we have seen?

The method was run with exact formulas in place of the layer and of the rest: 26 cases, 3 samples of inputs, two levels of allowed error (0 and 0.1 %). `limits_of_use.json`.

| Cases | Agree with the claims |
|---|---|
| s·a·b in three ways and the 18 functions of EXTRACT | 122 of 126 |
| 5 new ones | 30 of 30 |

**The two levels of error are the same samples, and always gave the same answer.** So it is safer to read 61 of 63 and 15 of 15.

**Both disagreements are of tolerance:**
- a·a·b, one sample of three: "no least set", the veto of EXTRACT section 13.
- Trap a·b·(b + c), one sample of three: it proposes (a·(b + c), b + sign(c)), the same invention as in the evaluation. In the other two samples, "no set".

**This shows a defect of the evaluations.** All the networks were examined with **the same sample of inputs**, and it is the one that gives the invention here. So the 8 inventions of that trap are not 8 independent failures, nor are the 10 failures of a·a·b. The verdicts do not change, but the counts say less than they seem to.

**What the claims do not explain**
- Whether the veto falls at 88 or 90 %. That is tolerance, not theory.
- What the free layers do, nor the 60 narrow networks. There u is not known.
- Part of the agreement was easy: the cases already seen were known when this was written.

## 8. Predictions that can fail

With **trained** networks, joined as before, layer 2:

| | The layer keeps | The rest does | Prediction | What the old text said |
|---|---|---|---|---|
| 1 | a, b | exp(a + b) | Finished | Not covered: the rest is not linear |
| 2 | exp a, exp b | a + b | Nothing joined | Finished: "adding is not a step" |
| 3 | a, b | (a + b)² | a + b | The same |
| 4 | a·b, c, a | (a·b)·c | a·b, c | Nothing said |
| 5 | a, b, c | a·b + c | No set (it cannot be said with these pairs) | Nothing said |

**How they can fail:** the formulas are exact everywhere. A trained network is only right near the inputs it has seen, and means can fall outside. The greatest risk is number 5, because c is never between −0.2 and 0.2.

**Test, written before running it.** No network of these five cases has been trained yet.
- 10 networks for each, seeds 8000 to 8009, **a different sample of inputs for each network**. Same rules and limits as in the second evaluation of EXTRACT.
- **Met** if at least 8 of 10 give the predicted answer, for each row apart. In 3 and 4 the set must say the same as the one in the table. Every network counts, also those that learn badly.
- **If 1 or 2 fail,** section 4 does not describe trained networks and we stop here. If only 3, 4 or 5 fail, that row is recorded as failed and its cause is looked for.
- It judges the theory, not the method, and it does not show that the method is useful.

## 9. Result

50 new networks, criteria published before (commit `9187816`). `limits_trained.json`.

| | The layer keeps; the rest does | Prediction | Agree | Needed 8 |
|---|---|---|---|---|
| 1 | a, b; exp(a + b) | Finished | 10 of 10 | Met |
| 2 | exp a, exp b; a + b | Nothing joined | 10 of 10 | Met |
| 3 | a, b; (a + b)² | a + b | 10 of 10 | Met |
| 4 | a·b, c, a; (a·b)·c | a·b, c | **1 of 10** | **Not met** |
| 5 | a, b, c; a·b + c | No set | 8 of 10 | Met, with no margin |

- **Section 4 holds in these trained networks:** a curved step was hidden in 10 of 10, and a sum was visible in 10 of 10.
- We said that the greatest risk was number 5. It was number 4.
- In the two failures of 5, the method proposes a pair that says a·b, c and the sign of b: an invention, as in the trap a·b·(b + c).

**Why 4 failed** (diagnosis, after the result, `limits_why.json`). In the 9 failures the answer is a·b, c **and the sign of a or of b**, packed in two numbers. The sign is not needed for the result. The error of the rest, as a share of the range of y (median of the 10 networks):

| Value of a given to the rest | Error |
|---|---|
| Its own | 0.10 % |
| Another one that is possible with that a·b | 0.10 % |
| Half of it | 0.44 % |
| Zero | 0.91 % |

- **For values that inputs can produce, the rest does ignore a.** But the mean of inputs with the same a·b and c has a near 0, because (a, b) and (−a, −b) cancel, and a = 0 with a·b ≠ 0 is impossible. Nobody taught the network what to do there. Giving the sign avoids those means.
- The claims are not refuted: they ask the rest to ignore a **everywhere in the flat space**. What failed is our assumption that a trained network does so.

## 10. What follows

**Deduction, from claim 2 and this result.** This way of looking has two options, and both are bad:

| Layers given to the rest | What is learned |
|---|---|
| Possible ones (of real inputs) | Only the function. Nothing of the inside |
| Impossible ones (means, sums) | Something of the inside, **mixed with what the network does where it was never trained** |

- **So the method fails precisely in the control of something stored and not used**, asked for in EXTRACT as a later phase. Here it had the easiest form, and 9 of 10 failed.
- A higher limit (the 1 % alone) would accept (a·b, c) in 7 of these 10 networks, and would also let in the inventions of number 5. It is not a matter of the limit.
- **What is not shown:** that every method has this problem. One that looks at the units and weights of the rest, and not only at what it answers, is outside these claims.

**Decision (2026-12-23):** close the extraction by rebuilding a whole layer, with what it did show (it names the way in simple prepared networks, and its programs are certified), and do not correct its rule again.
