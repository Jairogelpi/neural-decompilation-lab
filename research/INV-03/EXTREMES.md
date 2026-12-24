# INV-03 · Do networks fail because they never saw the extremes?

**Status:** 2026-12-24. **Run once. Verdict by the rules of section 4: NOT TESTED** (section 11): the wide training did not bring the networks near enough to their law. Sections 1 to 10 and the code ([extremes.py](extremes.py)) were uploaded, at `cd81104`, before training any network. It tests one explanation of the failures of [WHOLE_EVAL.md](WHOLE_EVAL.md). It is a comparison, not a new evaluation of the method.

## 1. The question

The proof covers every sequence of numbers in [−1, 1]. The networks are trained with numbers taken at random, so they almost never see several extreme numbers in a row. In WHOLE_EVAL.md, leaving out *modulated*, the proof was complete in 16 of 20 networks that stay within 0.06 of their true law with extreme inputs, and in 0 of 5 of the others.

We chose the 0.06 after seeing the data, and both things could have a common cause. **If we train on the extremes too, are more networks proved?**

**Is this making the network fit the verifier?** The verifier, its limits and the method are not touched, and the training does not know them. What changes is that the network is trained on all the domain that the proof speaks of. But a yes would hold only for networks trained so. It would not make the method better for a network that somebody gives us.

## 2. The comparison

Pairs of networks. In each pair, the same law, first weights, number of steps and size of batch. **Only the training inputs change:**

| Arm | Training sequences, of 10 numbers |
|---|---|
| **Ordinary** | All at random in [−1, 1], as until now |
| **Wide** | One third as in ordinary; one third at random, with each number moved to −1 or 1 with probability 1/2; one third with all the numbers at −1 or 1, changing sign at each step with probability 0.3 |

The second third is like the inputs that our search uses to accept programs. The last third is not used anywhere in the method.

**Four laws, 15 pairs each: 60 pairs, 120 networks**, with seeds from 200: *variance 0.6*, *running product*, *twice smoothed* and *damped swing*. In WHOLE_EVAL.md they gave 11 of 20.

Left out, and why: *jumps* was proved in 5 of 5, so there is nothing to gain; *modulated* failed for another reason, one variable was enough. So **this does not say anything about those two**.

The chain is the one of WHOLE_EVAL.md, frozen at `eab42a6`: 2 attempts, 16 cores, 6 minutes. The attempts are not k = 1 and 2, but k = 2 with two different boxes (section 10).

## 3. What is measured

1. **Main:** in how many pairs only the wide network is proved (gains), and in how many only the ordinary one (losses).
2. **Did the training do what it had to?** Distance from the network to its **true** law in 1,000 steps, with the inputs of the method. Share of networks over 0.06.

A network with an error over 0.05 in 10,000 ordinary sequences counts as **not proved**, in both arms. Leaving it out would break the pairs and could hide that wide training is harder.

## 4. Criteria

First, the check of the training. **If the share of networks over 0.06 in the wide arm is not half or less of that of the ordinary arm, the hypothesis has not been tested**, and we say only that.

If it is:

| Verdict | Condition |
|---|---|
| **Supported** | Gains minus losses of at least 9 pairs (15 points); exact sign test of one side with p < 0.05; and more gains than losses in at least 3 of the 4 laws |
| **Refuted** | Gains minus losses of 3 pairs or fewer (5 points): the networks follow their law and the proofs do not increase, so the obstacle is in our method |
| **Not decided** | Anything else |

**One false proof in any arm stops everything**, and it matters more than this question. All the finished proofs are attacked with `audit`. Each program also has one wrong version (a coefficient at random changed by 0.3), with the rule of WHOLE_EVAL.md, section 5.

**Can it see the effect?** By a rough calculation, if ordinary gives 55 % and wide 80 %, with 60 pairs we would say "supported" about 8 times in 10. With a real improvement of 15 points or less it would often be "not decided".

## 5. The rival explanation: length

The networks are trained with 10 steps and the proof is for all. In WHOLE_EVAL.md, of the 5 networks over 0.06, 3 were already over it in the first 10 steps, and 2 only in longer sequences (*variance* 101 and *damped swing* 101). Those two could be missing length, not extremes.

This comparison does not change the length. But we measure the distance in 10, 50 and 1,000 steps, and it can point to it:

| In the wide arm | It points to |
|---|---|
| Small distance in 10 steps and in 1,000 | The extremes were what was missing |
| Small in 10 and large in 1,000 | Length. It would need its own comparison |
| Large in 10 | The training does not learn the extremes, although it sees them |

## 6. Reported, without deciding

- Where each failure happens, as in WHOLE_EVAL.md, section 7, and the verifier with the true law in the networks that fail. **If with wide training the true law is proved and the program found is not, the search is at fault.**
- Error with ordinary inputs in each arm: what the wide training costs.
- Programs found and proofs, apart. Wide training can help the search (its limit of 0.1 is checked with extreme inputs) and not the proof.
- In all the networks, those proved by distance to the true law, with the same 0.06. It is the first test of that number with networks not used to choose it.

## 7. What we expect

Written before, so that it can be wrong. **"Supported", without much confidence.** The clearest gain, in *variance* and *running product*. Doubtful in *damped swing*, where length can matter more. In *twice smoothed* we expect little: two of its networks were within 0.06 and were not proved, so there is something there that this explanation does not cover.

## 8. Order and cost

1. Write the wide training and the count of section 4, with tests. The chain is not touched.
2. Upload the code. Train the 120 networks, once.
3. Run the chain once, then the attack and the wrong programs.

Training, about 6 hours of one core. Proofs: 240 attempts, that at the pace of WHOLE_EVAL.md (50 seconds on average with 16 cores) are some 55 hours of one core; at most 385 if all use up their time. In parallel on Modal, about half an hour.

## 9. What a "supported" would not show

- That the method works in networks already trained by others, that nobody trained on the extremes.
- That it reaches the 80 % of WHOLE_EVAL.md. **That verdict stays "partial".**
- Anything about new laws, wide networks, more variables or rounding.

## 10. Facts before training

- **"The same first weights" is not exact.** The usual training begins with five sets of weights and continues with the best. In a pair the five are the same, but each network chooses with its own inputs, so the choice can differ. It is one more effect of the training inputs.
- **The proof has luck in it.** The box comes from a search limited by time and from points at random. In a rehearsal, **neither of the two development networks was proved with k = 2, after being proved every time before**: one by 1.001 against 1, the other for lack of time. It is the same for the two arms, so it does not favour any, but it hides part of the effect.
- **So we change the two attempts, before training anything.** They were k = 1 and k = 2; now they are k = 2 with two boxes searched apart. In WHOLE_EVAL.md k = 1 proved nothing that k = 2 had not proved. The cost is the same. The verifier and its limits do not change. The 11 of 20 of WHOLE_EVAL.md can no longer be compared directly: the control is the ordinary arm.
- **It also says something about WHOLE_EVAL.md:** its 16 of 30 is the count of one run, and another run of the same networks would give a somewhat different one.
- A network that is not good counts as over 0.06 in the check of the training.
- In `whole_eval.py` only the list of wrong programs and the function that counts can now be chosen from outside.

## 11. Result

120 networks trained once, 119 good enough (one ordinary at 0.0501 counts as not proved). The chain was run once. [Training](results/extremes_train.json), [programs](results/extremes_programs.json), [proofs](results/extremes_proofs.json), [checks](results/extremes.json).

**Verdict: not tested.** The share of networks over 0.06 went from 13 of 60 to 7 of 60, and 6 or fewer were needed. It failed by one network, and we do not move the line. **With that check passed it would not be "supported" either:** 12 gains and 5 losses, a difference of 7 where 9 were needed, p = 0.07.

| Law | Proved, ordinary | Proved, wide | Gains, losses | Over 0.06, ordinary → wide |
|---|---|---|---|---|
| running product | 14 of 15 | 12 | 1, 3 | 0 → 0 |
| twice smoothed | 3 | 7 | 6, 2 | 1 → 0 |
| variance 0.6 | 1 | 4 | 3, 0 | 4 → 0 |
| damped swing | 0 | 2 | 2, 0 | 8 → 7 |
| **All** | **18 of 60** | **25 of 60** | **12, 5** | **13 → 7** |

**No false proof.** 100 wrong programs, 0 accepted (58 with a counterexample, 42 because the region was not closed or the start was outside the box); 13 more were still near their network and do not count. The attack on the 66 finished proofs broke none: largest condition 0.997, largest error in long runs 0.085.

### What was fixed before and did come out

- **The 0.06, tried on networks not used to choose it.** Over 0.06: **0 of 19** proved. At 0.06 or less: 43 of 100. To be near the law seems necessary, **and it is far from enough**.
- **Length, the rival of section 5.** In *damped swing* with wide training the median distance is 0.001 in 10 steps and 0.058 in 1,000. By the table of section 5 that points to length and not to extremes. In the other three laws the wide training brought it to 0.02 or less.
- **The wide training costs nothing** with ordinary inputs: the typical error is about the same or smaller in the four laws.

### The main finding: often it is our search that fails

In the networks not proved we tried the verifier with the **true** law. **It proved 23 of the 76 with a good network.** Section 6 said what that means: the search is at fault. It was not the question of this comparison, so it is a lead and not a verdict.

| | Proved with our program | Proved with ours or with the true law |
|---|---|---|
| twice smoothed (30) | 10 | 23 |
| damped swing (30) | 2 | 8 |
| variance 0.6 (29 good) | 5 | 8 |
| running product (30) | 26 | 27 |
| **All (119 good)** | **43** | **66** |

*Against it:* the true law had two more attempts, with other boxes, so a part of the 23 is luck.

**Why, in *twice smoothed*** (looked at afterwards): the typical network is at 0.002 of its true law, and the program that we take from it, at 0.04 to 0.09 of the network. **The network knows the law some 30 times better than the program that we write.** The search takes the shortest program within 0.1, and stops there. That limit was enough to say which variables there are, and it is a bad one to prove something afterwards: it spends most of the 0.15 before beginning.

In *damped swing* it is another thing: in 20 of 24 programs the region does not close. The verifier depends on the coordinates in which the program is written, and our search does not look at that.

### Our prediction

"Supported, without much confidence": wrong. We expected the gain in *variance* and *running product* and little in *twice smoothed*. It was the other way round in two of the three.

### What can be said

- Training on the extremes brings the networks nearer to their law in three of the four laws. That it gives more proofs is likely and **not established**.
- The part that fails most is not the one that we were looking at. It is the step between "which variables there are" and "a program good enough to be proved".
