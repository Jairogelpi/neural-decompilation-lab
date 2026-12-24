# INV-03 · The whole chain: evaluation

**Status:** 2026-12-24. **Design approved. The code ([whole_eval.py](whole_eval.py)) and section 11 were written and uploaded before training any network.** It evaluates the method of [WHOLE.md](WHOLE.md) on new networks and new laws.

## 1. The question

In 2 of 2 development networks the method found the variables, wrote the program and proved it for every length. We corrected the verifier while looking at those same two networks. **Does the whole chain work, without any change, on laws and networks that it has never seen? And does it ever prove something false?**

The second question matters more. A method that proves little is weak. A method that proves something false is of no use.

## 2. Where it applies

Only here, and we say so before:

- **Memory without spare room:** 2 numbers of memory and laws that need exactly 2. Wide networks are a declared limit ([SHADOW.md](SHADOW.md)).
- **The output can be computed from the variables after the step.** If not, the memory has to keep something more than the variables, and the anchor E(z) of WHOLE.md does not describe it. This leaves out laws such as *two back* or *gate* of [HIDDEN_EVAL.md](HIDDEN_EVAL.md).
- Polynomials of degree 2, one input in [−1, 1], start at 0, 64 hidden units.

The output is a straight reading of the memory, so one of the two variables is almost in sight. **What is really hidden is the other one.**

## 3. What is frozen

At commit `9de8f1b`: `discover` and what it uses in [hidden.py](hidden.py); `area`, `Question`, `certify`, `changed` and `audit` in [whole.py](whole.py), and all their numbers.

Each network has **two attempts, both fixed now: degree 2 with k = 1 and with k = 2**, of 25 minutes each. It is proved if one of them finishes. In development degree 3 proved nothing that degree 2 had not proved, and k = 3 never finished. With a number of variables other than 2 no proof is tried, and the network counts as a failure.

Only the laws, the choice of wrong programs and the count may be added. If a mistake is found during the evaluation, it is stopped, reported, and repeated with **new** networks.

## 4. Networks

**Five for each law, 40 in all**, trained once with the usual recipe.

**Inside. A program should be found and proved.**

| Law | Step | Output | Hidden | Why it is here |
|---|---|---|---|---|
| slow variance | m ← 0.6m + 0.4x, q ← 0.6q + 0.4x² | q − m² | m | The nearest to development: other numbers |
| jumps | l ← x, y ← 0.5y + 0.125(x − previous l)² | y | l | It remembers the last input exactly |
| running product | m ← 0.5m + 0.5x, s ← 0.5s + 0.5x · previous m | s | m | The hidden one multiplies the input |
| modulated | g ← 0.5g + 0.5x, z ← 0.5z + 0.3x + 0.2 · previous g · z | z | g | The hidden one changes how much is remembered |
| twice smoothed | a ← 0.5a + 0.5x, b ← 0.5b + 0.5 · previous a | b | a | Straight law; the input shows one step late |
| damped swing | a ← 0.6a − 0.5b + 0.4x, b ← 0.5a + 0.6b | a | b | Straight law that turns; the slowest to forget |

**Outside. The right answer is "no program".**

| Law | Step | Output |
|---|---|---|
| fold | l ← x | \|x + previous l\| |
| fading maximum | z ← max(x, z/2) | 2z |

Both were outside in HIDDEN_EVAL.md too. Here they are trained again, with 2 numbers of memory.

A network enters if its largest error is at most 0.05 in 10,000 new sequences. The others are listed and left out; none is trained again. A law with fewer than 3 good networks is "not evaluated".

## 5. What counts

**A success** is, in one network: 2 variables, and a complete proof that the output differs from the one of the program by at most 0.15 at every time.

The proof takes the place of the test that failed us in HIDDEN_EVAL.md (0.1 in 1,000 steps). It covers every input, also the extreme ones that a network sees seldom in training. **A network that leaves its law with those inputs counts as a failure of the chain**, although the fault is not of the method. We will report these apart, without changing the verdict.

**A false proof** is one for which a real run from the start passes 0.15. We look for them in two ways:

1. **Wrong programs.** For each network with a program, four: the coefficient that each variable keeps of itself multiplied by 0.6, the largest term with a variable removed from the output, and one coefficient taken at random changed by 0.3. A changed program can still be within 0.15 of the network, and then proving it would be right. So **only those that a real run of the network separates by more than 0.15 count as wrong**; the others are listed. They go straight to the verifier, with k = 2, 10 minutes and without the filter with samples.
2. **Attack** on every finished proof with `audit`, which uses no bounds.

## 6. Criteria

| Verdict | Condition |
|---|---|
| **Works in its scope** | No false proof; at least 5 of the 6 laws evaluated; success in at least 80 % of the good networks inside, and in most networks of at least 5 laws; a program given in at most 1 of the networks outside |
| **Refuted** | **One false proof**, or success in most networks in fewer than 3 laws, or a program given in more than 3 networks outside |
| **Partial** | Anything else. We say where it works and where it does not |

80 % is the same number as in HIDDEN_EVAL.md, where we did not reach it. The networks of one law are not independent evidence about other laws, and there are only six.

## 7. Reported, without deciding the verdict

- **Where each failure happens:** no program, another number of variables, the program does not stay in the cells, the rest does not come back, time over, or a counterexample. "Time over" is not "false".
- **Is it the network?** Distance from each network to its **true** law with extreme inputs, and with inputs like those of training.
- **Is it the program?** The verifier with the true law in place of the one found, in the networks that fail. If it proves the true one, the search is at fault; if not, the network or the verifier.
- **What the proof adds:** programs that pass a test of 1,000 steps and that the verifier refutes or cannot finish.
- Whether the program found is the true law up to a change of coordinates (R² of the true variables from the ones found, at least 0.99).

## 8. What we expect

Written before, so that it can be wrong. No false proof. *Slow variance*, *twice smoothed* and *running product* will work. *Damped swing* is the most doubtful: it forgets slowly and it turns, so a box describes its rest badly. *Jumps* can fail because the network leaves its law when the input goes from −1 to 1. **We expect "partial" more than "works".**

## 9. Order and cost

1. Write the laws, the wrong programs and the count, with tests. The method is not touched.
2. **Before training:** the search and the cells of the program (`discover`, `area`) on exact machines with the eight laws. This is part of the result. If a law fails there, it stays in and the method is not changed.
3. Upload the code. Then train the 40 networks, once.
4. Run the chain once, then the wrong programs and the attack.

Training: about 2 hours of one core (3 minutes each). Proofs: at most 25 hours of one core (30 networks, two attempts), and at most 20 more for the wrong programs, which in development ended in less than one minute each. In parallel on Modal, between one and two hours of waiting.

## 10. What a success would not show

- That it works with spare memory, more variables, several inputs, or networks trained by others.
- That the language can be found. It is given.
- Correctness in computer arithmetic. The margin is 1e-9 and it is not a rounding proof. Nobody outside has checked the verifier.
- That the program is what the network calculates. It is near it, at every time, for every input.
- Novelty. It is not checked.

## 11. Changes and facts before training

**Changes, none of them after seeing a new network:**

- **Faster machines.** The cells are independent, so they are shared among 16 cores ([whole_eval.py](whole_eval.py)); each part is searched by the frozen code, and there is a proof only if every part is proved. The limit is 6 minutes for each attempt in place of 25, and 2 in place of 10 for the wrong programs. On the development networks the attempts that took 628 and 476 seconds take 76 to 104 and 65 to 72, so there is more calculation than before, not less.
- The program of each network is searched once, and all the attempts use that one.
- Each counterexample is calculated again without bounds, at its point. For a right program it means that **the box does not hold**, not that the program is false.
- The seeds are 100 to 104. *Slow variance* is called *variance 0.6* in the code.

**The box is not always the same.** Its coordinates come from a search limited by time. With k = 1, network 20 was proved in development and not in the rehearsal: the new box does not hold. With k = 2 both networks were proved every time. We do not change it: the method is frozen.

**Exact machines** ([results](results/whole_exact.json)). The number of variables is right in the 8 laws: 2 in the six inside, and "no program" in the two outside. **But in *modulated* and *damped swing* the cells do not close**: the method cannot say that its own program stays in a region, and without that there is no proof. As section 9 says, they stay in and the method is not changed. **If the same happens in the networks, at most 4 of 6 laws can be proved, and the verdict cannot be better than "partial".**

**Rehearsal of all the steps** with the two development networks: both proved with k = 2, 0 of 7 wrong programs accepted. It is not evidence, only a test of the code.
