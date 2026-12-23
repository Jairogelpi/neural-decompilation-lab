# INV-01.07 · Do two cases of a function use the same parts of the network? Design

**Status:** 2026-12-23. Second version of the design, after reading Csordás et al. in full (section 8), and development done (section 9). **It cannot be evaluated as designed:** the networks give the answer away. The evaluation was not run. **Closed.**

**Question.** For y = s·a·b, with s the sign of c, a network may do the work for c > 0 and for c < 0 with **the same units**, or with **different ones**. From outside both are the same function. Can we find the split when there is one, and prove it?

**Why this one.** The method we closed gave the rest of the network layers that no input can produce ([LIMITS_OF_USE](LIMITS_OF_USE.md), section 10). Here every claim is about **real inputs**.

**The question is not new.** Csordás et al. ([2010.02066](https://arxiv.org/abs/2010.02066), ICLR 2021) ask it for addition and multiplication in one network. They learn which weights each case needs, remove them, and see which case breaks. They measure accuracy on samples, and prove nothing for a whole domain. What we would add is the certificate and networks whose construction is known.

## 1. What is claimed

**Different parts:** the hidden units can be split into two groups, with no unit in both, so that

1. the network with only group 1 gives a·b for every input with c > 0;
2. the network with only group 2 gives −a·b for every input with c < 0;
3. **swapped, each group fails:** there is a real input with c > 0 where group 2 alone is wrong, and one with c < 0 where group 1 alone is wrong.

"Gives" means an error of at most 5 % of the range of y, **certified** with the verifier of INV-02. "Wrong" means more than 5 %, and one input proves it. We also report the typical error of the swapped groups. The constant of the output is kept in both groups.

Without point 3, two full copies of the function would count as "different parts".

If such a split is found, it is a proof, however it was found. **If none is found, nothing is proved:** the answer is "no split found", not "same parts". It is also the answer when a unit is shared but its weights are not, because we split units and not weights.

## 2. Method

1. For each unit, measure its use in each case: how much y changes, for real inputs of that case, when its weights change a little. The measure does not change if units are reordered or rescaled.
2. Put each unit in the group of the case that uses it more, relative to the total of that case.
3. Test the three points, first with samples and then with the verifier.

There is no threshold to adjust except the 5 %, which is the usual one.

## 3. Networks

Every network has two blocks of equal size, with no weights between them, and the units shuffled. **All have the same pattern of zeros**, so finding the blocks does not give the answer. *(Wrong: with a verifier it does. See section 9.)*

| 10 of each | What each block learns | Expected |
|---|---|---|
| **Different** | One sign of c, and 0 for the other | Split (the blocks) |
| **Trap 1:** active but not used | First a·b for all inputs, then a gate that only opens for its sign | Split (the blocks) |
| **Same** | Half of y, for all inputs | None |
| **Trap 2:** split by something else | One sign of **a**, and 0 for the other | None for c |

**"None" is only expected, not known.** Inside each block, some units may work only for c > 0 and others only for c < 0. Then a split exists that is not the blocks. This is likely enough to matter: Csordás et al. find that networks tend to separate different functions without being asked.

**Also 20 networks trained from zero, without blocks.** Nobody knows the answer: described, they decide nothing.

## 4. Rivals

All are judged by the same three points and the same verifier.

| Rival | How it splits the units |
|---|---|
| **Activity** | The same method, but the use of a unit is how active it is |
| **Learned split** | After Csordás et al.: the network is frozen, and a group for each unit is learned so that points 1 and 2 hold. Theirs learns one mask of weights per case, and the masks may overlap; ours is one choice per unit. **The strongest rival:** it looks directly for what we claim |

## 5. Criteria

What counts is the number of **certified splits**. A certified split cannot be a false alarm, so "no split" in the last two kinds earns nothing.

| | Met if | If not met |
|---|---|---|
| **P1** It finds them | Certified split in at least 18 of the 20 networks that have one (Different, Trap 1) | **We stop.** The rule is not corrected for another evaluation |
| **P2** Weights add something | More certified splits in those 20 than the activity rival (sign test, one-sided, p < 0.01) | The claim about weights is dropped |
| **P3** The answer means something | In Same and Trap 2, **no method** certifies a split in more than 2 of the 20 | "Different parts" does not tell how the network was made. We say so and stop |

**If the learned split certifies more of the 20 than our method, theirs is kept and ours is dropped.** With a tie ours is kept, because it trains nothing.

- **Development first:** 3 networks of each kind, other seeds. It checks that the networks learn, that the blocks pass the three points in Different and Trap 1, and that P2 and P3 can be met. The settings of the learned split are also fixed there. Everything is published before the evaluation.
- Every network counts, and each one has its own sample of inputs.

## 6. What can go wrong

- **The learned split may do as well or better.** Then our measure is not needed, and only the certificate is left as ours.
- **Same may have a split** (section 3). If development shows it, the networks must be changed before the evaluation, not the criterion.
- A block may give 0 by cancelling large numbers. Then a small change of its weights does change y, and the measure says "used" when it is not needed.
- **The networks from zero may give "no split" almost always.** In the closest case of Csordás et al. (addition and multiplication, feedforward), without the weights for addition, multiplication falls from 100 % to 69 %; without those for multiplication, addition falls to 20 %. The parts were not cleanly separate. Then the method would work only on what we prepare.

## 7. What it would not show

- That a multiplication happens in each group, or how. It gives `if c > 0: part 1, else: part 2`, not the program of each part.
- Anything about steps used by every input, such as the order in a·b·c.
- That the certificate is new. We have not searched for later work that uses or certifies this kind of split.

## 8. What changed after reading Csordás et al.

| Before | Now | Why |
|---|---|---|
| Two points in the claim | Third point: swapped groups fail | In one of their tests, a network still solved both tasks at about 90 % after removing the hidden weights found for one: it had spare copies |
| 36 right answers of 40 | 18 certified splits of 20 | **Our own mistake:** always saying "no split" already got 20 of 40, and a certified split is never wrong |
| "Same" has no split | Expected, and tested by P3 | Units may separate the cases inside each block |
| Rival "only answers" | Learned split | A rival that sees only answers cannot propose a split. Theirs can |

## 9. Development: 15 networks (2026-12-23)

Three of each kind and three from zero. Code: [same_parts.py](same_parts.py) and [same_parts_why.py](same_parts_why.py). Results: [same_parts_dev.json](results/same_parts_dev.json) and [same_parts_why.json](results/same_parts_why.json).

The networks learn (largest error 1.7 % of the range), and the true blocks are certified in the 6 networks that have a split, in seconds. The first four rows are the design. The others were tried **after** seeing that it failed, on the same networks.

| Way to split | Certified, of the 6 with a split | Certified, of the other 9 |
|---|---|---|
| Ours | **0** | 0 |
| Activity | 0 | 0 |
| Learned split | 0 | 0 |
| The true blocks (known answer) | 6 | 0 of 6 (from zero has no blocks) |
| Learned split, 4 times longer | 0 | 0 |
| Learned split, then changing units one by one | 0 | 0 |
| Ours, then changing units one by one | 3 | 0 |
| **Pieces:** units joined by weights that are not zero | **6** | 0 |

**What we learn**

1. **The networks are not a valid test.** We gave all of them the same zeros so that finding the blocks would not give the answer. But the two pieces are one candidate, and the verifier says if it is right. So a rival that only looks at zeros gets everything. This is an error of the design, not of the networks.
2. **Our measure does not find the split.** The greatest risk of section 6 is real: units of the block that should do nothing in a case take between 5 % and 51 % of the total use in that case. It puts 69 % to 82 % of the units in their block, and a few wrong ones break the result.
3. **The learned split fails by its search, not because there is no answer:** the true blocks have a smaller error, and it does not reach them. This is our adaptation, with one setting; it says nothing about the original method.
4. **The feared splits inside Same and Trap 2 did not appear.** The best attempt has a largest error of 18 %, and the limit is 5 %. No proof that there is none, and only 6 networks.
5. **In the networks from zero, the only natural ones, nothing comes close:** the best attempt has a largest error of 31 %. Three networks, and the search is weak, so this is a sign and not a result.
6. **The verifier is needed.** One split passed 100,000 samples (largest error 3.6 %), and the verifier found an input that breaks the limit.

**Reading.** Where there is a clean split, looking at zeros is enough. Where nobody prepared the network, we see no sign of one. Networks without zeros between blocks could be made, but they would again test only what we prepare.

**Closed (2026-12-23).** The rule is not corrected and the evaluation is not run. Open, and not started: whether networks trained from zero share units between the two cases, or the search is too weak to see a split.
