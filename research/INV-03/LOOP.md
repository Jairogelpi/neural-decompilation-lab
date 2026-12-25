# INV-03 · When a proof fails, what has to change? Design of a loop

**Status:** 2026-12-25. **Design. Not approved, no code, nothing run.** The table of section 4 comes from results already saved. The proof of section 2 has not been reviewed by anyone else.

**In short**
- We already have a loop, but only inside the proof: the box learns from what breaks it ([SHARP.md](SHARP.md)). When it finds no box, everything stops and nothing goes back to the program.
- What is missing is to know **who is to blame**: the program, or the way in which we try to prove it. Section 2 gives a rule.
- Before building anything there is a cheap test (step 0). It may show that the outer loop is not needed.

## 1. What there is and what is missing

| Part | Today |
|---|---|
| Finding the variables | Once ([hidden.py](hidden.py)). It stops at the first number of variables that follows the network within 0.1 |
| Writing the program | Once. SHARP.md makes it as exact as the network allows |
| Choosing the box | **A loop**: attack, keep what breaks it, choose again |
| The verifier says "counterexample" | It gives the point. **Nobody uses it** |
| No box, no region, or a real run that separates them | The end. **Nobody uses it** |

In the 35 development networks of SHARP.md where the versions can be compared, the old chain proves 19, and the inner loop by itself takes that to 28. To learn from failures did help there. That does not say that an outer loop will.

## 2. Who is to blame

The program P, the network and the limit ε are fixed. A *pair* is (state of the program, memory of the network). One input takes a pair to the next one. A proof is a set of pairs, a *relation*, that has the start, that no input leaves, and where the outputs differ by at most ε.

**Claim 22.** Exactly one of these is true:

- **(a)** no sequence of inputs separates the outputs by more than ε, and then a relation that proves it exists;
- **(b)** some finite sequence of allowed inputs does, and then no relation exists.

*Proof.* If (a), take all the pairs that can be reached from the start. It has the start, no input leaves it, and the outputs differ by at most ε in each one. If (b), every relation has the start and is closed, so it has the pair where the outputs separate, and that is not allowed. ∎

It is an elementary fact, not a discovery. But three things follow, and today our chain ignores them:

1. **Only a real sequence can blame the program.** A counterexample of the verifier is a pair inside our box, and it may be one that no sequence reaches. By itself it only blames the box.
2. **"No box found" is not "false program".** In case (a) there is a proof, perhaps with another shape.
3. **The proof does not certify the mechanism.** By (a), every program with the right outputs has a relation, whatever the network does inside. A proof says that the two never separate. It does not say that the network calculates in that way.

**What cannot be promised.** If (b) is true, a search that tries more and more sequences ends up finding one: the outputs are continuous, so near a sequence that separates them there are others with fractions that do too. If (a) is true, we only find out if the shape that we use is enough. So the loop may end without an answer.

## 3. The loop

**What each failure is.** Let s be the pair of the counterexample and s′ the next one.

| What we find about s | It means | Change |
|---|---|---|
| It is in a real run | s and s′ must be inside | The box grows there |
| From s, some inputs separate the outputs by more than ε | s must be outside | The box is cut there |
| Neither | If s is inside, s′ has to be too | The rule is kept, and the box is chosen again with all of them |
| Both: a real run separates them | Case (b) | **The program**, never the box |

These three kinds of example, inside, outside and "if this then that", are those of [ICE](https://doi.org/10.1007/978-3-319-08867-9_5) (2014).

**Order of each turn.** The cheap things that can blame the program go first:

1. **Attack from the start** ([modes_attack.py](modes_attack.py)) for a sequence with error over ε. If there is one: fit the program again with it. If it still fails, one variable more. If it fails with 3 variables, stop: *no program found in this language*, and we give the sequence.
2. **Room.** If the program is at more than ε/3 from the network, fit it with one variable more, and keep it if the distance falls to one half. *Reason:* a proof pays its own slack inside what the program leaves free.
3. **Region of the program.** If it does not close: other coordinates, then a finer grid.
4. **Box**, with the inner loop of SHARP.md, that now also receives the points of the verifier with the label of the table above.
5. **Shape.** If no box is found: the map E of degree 3; then 3 steps in place of 2. Then stop: *not decided*.

At most 4 turns, and a total time fixed for each network. "Time over" gives no information, so it changes nothing.

**What has to be trusted.** Only the verifier, that is not touched. The loop only proposes. To try many times cannot make a false proof if the verifier is right. **But it gives more chances to an error of the verifier**, so every proof found by the loop goes also to the attack of `audit` and to [checker.py](checker.py), that covers rounding.

## 4. What the saved data say

The 14 networks of [WHOLE_EVAL.md](WHOLE_EVAL.md) that were not proved. The verifier was also given their **true** law, that the method never sees:

| With the true law | Networks | Who seems to be at fault |
|---|---|---|
| **It is proved** | 1: damped swing 102 | Our program: its coordinates |
| Counterexample, in a box that had room at the points tried | 6: variance 101 and 104, modulated 100, 101, 102 and 104 | The box, probably. In *modulated*, also our program: it has 1 variable, and 2 were never tried |
| No box at all, not even at single points | 7: variance 102, running product 101, modulated 103, twice smoothed 100 and 101, damped swing 100 and 101 | Not known: the shape of the box, or the network |

**So to correct only the program would recover 1 of 14 for sure, and not most of them.** In the other 13 a better program is not enough by itself with that verifier. The box of SHARP.md has never been tried on these 14.

In a larger group the program weighs more: in [EXTREMES.md](EXTREMES.md) the true law was proved in 23 of the 76 good networks where ours was not. SHARP.md was built for those.

## 5. Hypothesis and what could explain the same

**Hypothesis.** To know who is to blame proves more networks than to try the same repairs, with the same time, without looking at the failure.

| Rival | How it is told apart |
|---|---|
| The chain of SHARP.md is enough, without going back | Arm A |
| Any repair helps, and to know which one adds nothing | Arm B |
| The networks do separate from every short program | The loop ends with a real sequence, and we count them |

## 6. Smallest experiment

**Development only.** The networks are the 14 of section 4: we have already looked at them. Nothing is trained.

| Arm | |
|---|---|
| **A** | The chain of SHARP.md as it is, one pass, with the variables found then |
| **B** | A, and then the repairs of section 3 **in a fixed order, the same for all, without looking at the failure** |
| **C** | The loop |

B and C have the same repairs, the same total time and the same cores. **Without B, a success of C would say nothing about the loop.**

**Step 0: only arm A.** It needs hardly any new code. If fewer than 5 networks are left without a proof, the outer loop is **not built**: there would be nothing left to see here.

**Step 1: B and C**, on those that are left.

| Outcome | Condition |
|---|---|
| **It goes on to a test** | C proves at least 3 more than B, and nothing false is accepted |
| **Dropped** | C proves the same as B or fewer |
| **Not decided** | 1 or 2 more |
| **Invalid** | A wrong program is accepted, or a real run passes 0.15 in a network proved |

**What must not be accepted.** For each network proved, the 4 wrong programs of WHOLE_EVAL.md, section 5, **straight to the verifier with the box of the proof**. In SHARP.md none reached it, and so they said little.

**Networks outside.** The 10 of *fold* and *fading maximum* also go through C. There the right answer was "no program". With more freedom the loop could find one within 0.15 and prove it. It would not be a false proof, but it would mean that the loop makes programs that explain nothing. We report how many terms they have.

**Step 2, with its own design and approval:** new networks of the six laws, once, with everything fixed. The 56 networks kept apart in SHARP.md are **not** used: they belong to that evaluation, that has not been run.

**What we expect** (written before): A proves between 3 and 6 of the 14. C gains over B only in *modulated*, by the rule of the room. If that is so, a simple rule, "try one variable more", would do the same as the loop, and we would say so.

## 7. What is not ours

| Work | What it has |
|---|---|
| [ICE](https://doi.org/10.1007/978-3-319-08867-9_5) (2014) | To learn a closed set from the three kinds of example of section 3 |
| [Zhu et al.](https://arxiv.org/abs/1907.07273) (2019) | A loop with counterexamples that looks for a **program and a closed set at the same time**, from a neural controller. The proof is of safety, not of nearness to the network |
| [Bisimulation learning](https://doi.org/10.1007/978-3-031-65633-0_8) (2024), and [with several resolutions](https://arxiv.org/abs/2509.17739) (2025) | To learn which states correspond, and to correct it with each counterexample |
| [Weiss et al.](https://arxiv.org/abs/1711.09576) (2018) | Counterexamples that decide how finely the memory of a recurrent network is cut |

Read: abstracts and search summaries only. **The loop is not new, and we do not present it as such.** In two quick searches we have not found it between a trained recurrent network and equations that nobody gave, with real numbers and every length. That is weak evidence. Zhu et al. has to be read in full before saying anything.

## 8. What it would not say

- That the program is the mechanism of the network (section 2, point 3).
- Anything about wide networks, more variables or other laws. The language is still given by us.
- That the loop works with modes. There the set is made of cells ([HYBRID.md](HYBRID.md), section 11) and what is missing seems to be time and room, not blame.

## 9. Cost

Step 0: 14 networks, one pass each. One or two runs of one hour on the machine of 8 cores. The times of SHARP.md are from 16 cores, so the limit for each network has to be fixed again **before** running. Step 1: not estimated until step 0 says how many are left.
