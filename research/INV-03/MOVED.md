# Ordinary networks: move them a little until the program can be proved

2026-12-27. Theory: [theory/DECOMPILE.md](../../theory/DECOMPILE.md). Code: `moved/`.

## 1. The idea

The checker of [Decompile.lean](../../theory/Theory/Decompile.lean) accepted **0 of 36** attempts in 18 ordinary networks. In the worst case nothing can be done: to verify a ReLU network is NP-complete. But that is about a network that somebody gives and nobody may touch. Here we have the weights, so we may **move** the network to a place where the proof is easy, using as teacher **only its own answers**. The law of the task is not used, and neither are its data.

1. *Forget:* 4,000 steps that copy the answers of the original and push the rows of |V||W| under .3.
2. *Narrow:* read a program, an address and a box from the network, and train network and program together so that the distance that the checker will accept is small. Three times, reading again each time. Then the program is thrown away.
3. *Extract:* from the moved weights alone, find program, address and box again.
4. *Check:* the kernel of Lean. It trusts nothing of 1 to 3.

What is proved is about the **moved** network, which can be used instead of the original. About the original there are only tests: section 2.

Development: the 8 networks of `sealed_dev`. Without moving 1 of 8 closed. Moved, 8 of 8, with distances of .002 to .10, and answers moved by .002 to .048 in 10,000 streams.

## 2. Evaluation. Written before it is run

**Networks.** Main: the 34 ordinary ReLU networks (4 numbers of memory, 24 units) of `sealed_eval`, `nest_eval` and `common_eval`. They were trained for other questions, before this method existed, and this method has not seen them. Second group: the 18 of `ask_eval` and `search_eval`, where 0 of 36 closed. Exploratory, no criterion: the 6 that say the next value of a real series (`real_eval_nets`, `series_eval`).

**Method.** As in development, nothing touched. Two moved networks for each one (programs of 1 and of 2 numbers), and the one with the smallest *distance + movement* is kept.

**A network counts as decompiled if** all of these are true:
- the kernel of Lean accepts its theorem, for every stream and every allowed change of the memory;
- the proved distance is at most .15 **and** at most a third of the half range of the answers (so "always the same number" is not enough);
- in 10,000 streams of 40 inputs the moved network is at most .10 from the original.

| | Asked | Refuted if | Prediction |
|---|---|---|---|
| Main group decompiled | at least 1/2 | under 1/4 | 65 % |
| The same extraction without moving (Python only) | at most 1/5 | over 1/2: then moving is not what does it | 12 % |
| Second group decompiled | at least 1/2 | under 1/4 | 65 % |
| Wrong programs (one coefficient changed, and seen in a run to be out of the distance), 4 for each network | all rejected | one accepted: **everything is thrown away** | all |
| Program alone against moved network, 2,000 streams of 200 inputs, with changes of number and rest at random moments | never over the proved distance | once: the theorem or the code is wrong, and everything is thrown away | never |
| Original against moved, 100,000 **new** streams, limit 1.5 times the movement seen before | pass in 9 of 10 | | 95 % |

The last line with `tests` of [General.lean](../../theory/Theory/General.lean): if all 100,000 are right, then the part of streams (uniform inputs, one in four of only ±1) where the program is farther from the original than *distance + limit* is under .01 %, except with probability exp(-10) for each network.

## 3. Results

Run on 2026-12-27 as written above. The text of section 2 was not changed after the run began.

| | Main, 34 | Second, 18 | Real series, 6 |
|---|---|---|---|
| **Count: near enough, moved little, accepted by the kernel** | **18** | **7** | **0** |
| Accepted by the kernel of Lean, with any ε | 34 | 18 | 6 |
| The same without moving | 1 | 1 | 0 |
| ε of those that count | .003 to .139, median .042 | | none: .36 to 2.7 |
| Wrong programs accepted (4 for each) | 0 of 136 | 0 of 72 | 0 of 24 |
| Runs of the program, with changes, over what is proved | 0 | 0 | 0 |
| New streams over the limit, of 100,000 for each network | 0 | 0 | 0 |

**The main group passes the criterion by one network** (18, and 17 were asked). **The second does not pass** (7, and 9 were asked), and is not refuted (4 or fewer). The real series are a clear no.

The kernel needs 6 to 21 minutes for each network, 11 in the median.

**One thing was changed in the way of checking, and not in the method.** With one theorem for each network the kernel needed up to 31 GB, and 13 checks were stopped by the machine for lack of memory. None of them was an answer of Lean. The check was cut in 64 theorems, and `check_of_parts` proves that together they are the whole. All the networks were then run again in that way.

### What is learned

1. **To move the network is what loses most.** We had written here that the program was the limit. It was wrong: on the networks as they were trained, programs of the same kind were already near enough in 27 of 34 and 12 of 18 (seen in 2,000 streams, not proved), more than after moving them. The box asked the network to forget what the program does not need, and that broke the rest. [READOUT.md](READOUT.md) does it without moving. In the moved networks the proof itself loses little: the distance seen is 88 % of the distance proved (median).
2. **It fails in laws that have to remember two or three things.** The first step pushes the network to forget everything, also what the law needs. Then it moves a lot (up to 1.0).
3. **Real series: 0 of 6.** The certificates close and are worth nothing (.36 to 2.7). Why: [READOUT.md](READOUT.md), section 4.
4. Before moving, 1 of 34 was near enough.

### Tried after it, on the networks that failed (development, no evaluation)

To forget **only what the program does not use**: axes T that begin with the directions that are moved and felt, and a limit of .6 on the largest eigenvalue of |T V||W T⁻¹|, which is how much is kept of anything with the best ruler. Programs of up to 3 numbers. Seven networks, three settings (strong and weak push, 24 and 64 units).

| Network | Before | Best of the new |
|---|---|---|
| `sealed_eval_1` | .295 | .142 |
| `nest_eval_8` | .350 | .170 |
| `sealed_eval_4` | 1.106 | .427 |
| the other four | .25 to 2.7 | did not close, or worse |

It moves the networks less, and only one of the seven gets under .15. More units did not help. **Not solved.**

## 4. The operations inside a step (barrier 5)

`units.py` asks the step like a black box, and finds the units by their folds (the method is of Rolnick and Kording 2020; the theorem is `operations_seen`). A unit counts as found if direction, place and what it writes are right within 1 %, and the weights are only looked at to compare. A fold has to be seen on two lines: with one line, all the units were found but also 504 that did not exist.

In the 34 networks of the main group, 816 of 816 units found, and none that does not exist. In the 18 of the second, 432 of 432, and none.

It does not say on which side a unit is on: relu(u) and relu(−u) + u have the same fold. This is for one step, that takes the whole memory and gives the whole memory. From the answers alone it was not tried.

## 5. Limits

- Small networks (4 numbers of memory, 24 units) and one kind of step.
- The proof is about the moved network. About the original there are only streams of one kind, and nothing about its inner changes: the moved network may do the same in another way.
- The 34 networks were made by us for other questions, from laws of the same family as development.
- The changes of number and rest are proved inside their ranges only.

## 6. To run it

The networks and `sealed.py` are in the branch `inv-03-wide-night`: put it in another folder (`git worktree add ../night inv-03-wide-night`) and set `INV03=../night/research/INV-03`. Python needs numpy, scipy and torch.

```
bash moved/evaluate.sh out            # everything. 16 cores, about 25 minutes, and then Lean: 5 to 10 minutes for each network
cd ../../theory && lake env lean ../research/INV-03/moved/example.lean     # one network, by the kernel
python moved/score.py out main
python moved/units.py second
```
