# INV-03: ordinary networks with a larger memory

## 1. The idea

In [READOUT.md](READOUT.md) the cells were on the memory (4 numbers), or on the last inputs, from one rough box (32 numbers, but only if the network was trained to forget). In ordinary networks of 16 numbers the rough box grew for ever.

What grows is not the network. It is the box: it forgets that the memory depends on the last inputs. So here **each class of recent inputs has a set of its own**: a centre, a line for each of the last inputs, and a small ellipse. The classes are the nodes of a finite graph, and an input leads from one to the next. If every arrow ends inside the set of the next node, and the real start is a node, then every memory that the network ever has is in one of the sets.

- One look at a finite graph is a proof for streams of any length: [Ball.lean](../../theory/Theory/Ball.lean), `ball_sound`.
- The size of the memory is not in the exponent.
- Nothing is asked of the network in its training, and nothing in it is rounded.
- The program is the same as before: a linear machine that **reads** the memory.

The idea of an ellipse for each recent past, and the search that closes them (`onestep3.py`), come from another working session of this project. New here: the sets carry a short program, the real start is covered, and Lean has a checker and its proof.

## 2. Evaluation. Written before the networks are trained

**Networks.** 16 new ones, with 16 numbers of memory and 48 units, trained with `forget.py` with no push to forget and no decay (seed 20261229, 6,000 steps, step size .003): the recipe of the 8 used to make the method. All count, also those that learn badly. When this is written they do not exist.

**Method.** Nothing to choose: `closing.py` with 16, 16, 8, 4, 2, 1 pieces of the last six inputs and at most 45 rounds; `ball.py` with 3 inputs from the start and programs of 1, 2 and 3 numbers, the smallest bound; `ball_lean.py`. sha256 of `onestep3.py`, `closing.py`, `ball.py` and `ball_lean.py` together: `75c91572caf1434f1f164280439bb99c8d8108083db117e711a70929b5fdfe9a` (two of them had the line ends of Windows; with those of Linux, as they come from the repository: `eabf76005394f111f91acbad0c3f27f09945601c270078f12f12710e112e8419`).

**A network counts** if the bound for every stream is ≤ .15 and ≤ a third of the best constant answer, and the check of `BallCheck.lean`, compiled, says yes in all the classes.

**Criterion.** Useful if at least 5 of 16 count. Refuted if 1 or none. Between them, not decided. Before this: 0 of 6 ordinary networks closed.

**Controls.** For each network that counts, 8 programs with one number moved and 2 networks with one weight moved: none can be accepted.

**Prediction.** 6 of 16. Of the 8 networks used to make the method, 3 were under .15 when this was written, 2 were still running and 3 did not close: those whose laws remember most.

## 3. Results

**First evaluation: refuted, by its own criterion. 1 of 16 counts. At least 5 were asked and 6 predicted.**

| Networks | What happened |
|---|---|
| **3** | **Counts.** Bound .1346 for every stream; the largest distance seen is .038 and the best constant answer .63. Lean, compiled, accepts the 18,705 classes, one by one. The 8 wrong programs and the 2 networks with a weight moved are rejected |
| 1 | Closes, bound .120. Lean rejects 5 of the 37 classes where the program is worst. It does not count |
| 14 | Closes, bound .284, over the limit |
| 2, 7, 8, 12 | The search of the sets ends, but the second look at them says no |
| 13 | The search stops with an error |
| 0, 4, 5, 6, 9, 10, 11, 15 | The sets grow for ever, or had not closed after 45 rounds (9) |

**What came out of network 3.** Its law, that the search does not know, is `a' = .74 x - .26 a x`, answer `-.6 a² + .4 a x`. The program that was found has one number:

`z' = .026 + .713 x - .028 x² + .015 x³ + z (-.000 - .281 x + .004 x² + .013 x³)`, that is, **z' ≈ .71 x - .28 x z**,

and its answer is `-.001 + .007 x - .353 x² - .016 x³ + z (.021 + .428 x + .217 x² - .019 x³)`. It is the law of the network, a little moved, and written in another way in the answer, because the answer is read after the step. The network has 16 numbers of memory and 48 units, and was not trained for this.

**Why so few, looked at afterwards.** In three of the four networks that close and do not count the reason is ours, not the network's:

- **Too much room for rounding** (networks 7, 8 and 12). 2⁻¹⁴ was kept in each number of the memory for what is lost when numbers are rounded. In directions where the memory moves very little that is a lot. With 2⁻¹⁷ networks 7 and 8 close (.926 and .930 of the ellipse, 1.46 and 1.44 before).
- **Too small a margin** (network 1, and network 5 of those used to make the method). The bound of the search is up to 6 % smaller than the one that Lean finds for the same class, and .3 % was allowed. The sets are not the problem: there the ellipses are at .4 to .6 of what is allowed. **A sample of the classes had not shown it**: 45 classes had passed, and 5 of the first 8,400 of the full check did not.
- **An error** (network 13): the search stopped with a matrix that is not positive definite.
- Network 2 does not close because of its start, and more inputs from the start do not help. (The reason was found later: section 5.)
- The others (0, 4, 5, 6, 9, 10, 11 and 15) do not close, and we do not have a reason of ours for them. Almost all have laws that keep things for longer.

## 4. Second evaluation. Written before the networks are trained

The first one is over and its count does not change. This one asks if the method is of use without those faults.

**Networks.** 16 new ones, the same recipe, seed 20261230. All count. When this is written they do not exist.

**Method.** The first one with four changes, made by [second.sh](ball/second.sh): the sets grow 8 % at each round and not 15 %, with up to 60 rounds; a small number that avoids the error; 2⁻¹⁷ for rounding; and the bound is asked to Lean itself in the 48 worst classes of each kind, plus 1 %. [second_run.sh](ball/second_run.sh) runs it with nothing to choose. sha256 that `second.sh` prints: `dd24c468c287507f6f0e781fb6f97ba2d056af57d0ed9dc30de69f941b8852b0`. *Changed once after this was written*: it said 3 %, and in network 8 of the first evaluation, already used, that was too little. The new networks were being trained, and nobody had looked at them.

**A network counts**, the **criterion** and the **controls**: the same as in section 2. Useful if at least 5 of 16. Refuted if 1 or none.

**Prediction.** 6 of 16. With the 16 of the first evaluation, already seen, it would be 5 or 6: networks 1, 3, 7, 8, 12 and perhaps 13.

## 5. Results of the second

**Refuted again by its own criterion: 1 of 16. 6 were predicted.**

| Networks | What happened |
|---|---|
| **2** | **Counts.** Bound .1056, best constant answer .94, largest distance seen .031. Lean accepts the 18,705 classes, and rejects the 8 wrong programs and the 2 networks with a weight moved. Its law: `a' = -.13 a + .87 x`, answer `.48 a + .52 a x`. The program: `z' ≈ -.85 x - .13 z`, answer `≈ .42 x - .55 x z` (its number is that of the network with the other sign) |
| 4, 10, 15 | Close, with bounds of .078, .079 and .100. Lean rejects 1 of 141, 28 of 77 and 16 of 135 of the worst classes. They do not count |
| 14 | Closes, bound .156, over the limit of .15 |
| 0, 1 | Close, but no program of 1 to 3 numbers is near: .63 and .61 |
| 3, 9, 11, 12, 13 | The sets close. The way in from the real start does not |
| 5, 6, 7, 8 | The sets do not close. The four have laws that remember for longer (`.5 a` or more) |

**Two more faults of ours, found afterwards.**

- In 4, 10 and 15 it was the bound of the number of the program, and not that of the answer, that was too small, up to 14 %. Only the second was asked to Lean.
- In 3, 11, 12 and 13 a small number (10⁻⁵) was added to the first sets **in the units of the memory**. In networks that hardly move in some direction it is larger than the set where it has to fit. Measured in the axes of each network, those four close, and also network 2 of the first evaluation, that we had left without a reason. Network 9 still does not.

**What this says.** Twice the criterion was not met, and both times most of the losses were in our code and not in the idea. It is easy to say it afterwards. So it is tested once more, with new networks.

## 6. Third evaluation. Written before the networks are trained

**Networks.** 16 new ones, the same recipe, seed 20261231. All count. When this is written they do not exist.

**Method.** The second with three changes, made by [third.sh](ball/third.sh): the small number in the axes of the network; where an arrow leaves the set of the next class, that set grows, and its arrows are looked at again; and all the bounds are asked to Lean in the worst classes, plus 2 %. [third_run.sh](ball/third_run.sh) runs it with nothing to choose. sha256 that `third.sh` prints: `04704b3b5e06ca947487490281d5ce5e6096a5873bbb4439777f0f6abb1caab0`.

**A network counts**, the **criterion** and the **controls**: as in section 2. Useful if at least 5 of 16. Refuted if 1 or none.

**Prediction.** 6 of 16. With the 16 of the second evaluation, already seen, it would be 7.

It is the last one for this method. If it is refuted a third time, it stays so.

## 7. Results of the third

**Refuted a third time: 0 of 16 count. 6 were predicted.** As it was written before, there is no fourth.

| Networks | What happened |
|---|---|
| 3, 5, 6, 8 | Close, with bounds of .071, .047, .034 and .041 (best constant answers .55, .50, 1.00 and 1.00). Lean accepts the bounds of answer and number that were asked to it. But it rejects 8, 17, 3 and 18 of the first 60 classes: those of the first inputs after the real start. **They do not count** |
| 0, 14, 15 | Close, but the bound is over the limit: .169, .242 and .274. The distances seen are .031, .031 and .046: there it is our bound that is large |
| 1, 2, 4, 7, 9, 10, 11, 12, 13 | The sets do not close. In 10 and 13 they grow without end |

**The fault, found afterwards.** The sets of the first inputs were made with 5 % of room. The check in whole numbers needs a little more there, because those sets are very small. Only the bounds had been asked to Lean, and not this. With 30 % of room the bounds do not change, and Lean accepts (section 8). **Even so it would have been 4 of 16, under the 5 that were asked.**

**What the three together say.** The method is not something that can be used on any network of this kind and trusted to work. Each time there was a fault that a full check of one network, before the evaluation, would have shown. That is the lesson: *the whole chain, to the last class, on networks already used, before writing a prediction.*

## 8. After the evaluations: which networks have a proof

This is not an evaluation. The networks are used, and the method was mended after looking at them. **But a proof does not depend on how it was found**: when Lean accepts every class, the bound is true for that network, for every stream, whatever was tried before. What it cannot say is how often it will work on new networks.

[again3.py](ball/again3.py) makes the first sets again, and [late.sh](ball/late.sh) asks Lean for all the classes and all the wrong programs.

**15 of the 48 networks have a full proof.** In each one Lean accepts the 18,705 classes, and rejects the 8 programs with one number moved and the 2 networks with one weight moved: 150 controls, none accepted. Two of them (first 3, second 2) with the method that was written before. The other 13 after mending it. In one more (second 13) Lean rejects 4 classes, and it is left without proof.

In the program, `z` and `w` are its numbers after the last step, and terms under .05 are not shown (all are in [ball_proved.json](results/ball_proved.json), with the networks). The law is what the network was trained on: **the search does not know it**. "Seen" is the largest distance in 20,000 streams of 60 inputs with three exchanges of memory, with other code.

| Network | Law | Program: next numbers; answer | Proved, for every stream | Seen | Best constant |
|---|---|---|---|---|---|
| first, 1 | `a next = 0.03 a*x + 0.97 x; b next = 0.11 b + -0.12 b*x + 0.77 x; output = -0.55 a + 0.48 b*x` | `+0.11 z +0.75 x -0.14 x z`; answer `-0.53 x +0.48 x z` | 0.131 | 0.019 | 1.00 |
| first, 2 | `a next = -0.17 a + 0.1 a*x + 0.73 x; b next = -0.17 b + -0.17 b*x + 0.66 x*x; output = 1.42 b` | `+0.84 -0.17 z +0.13 x -0.17 x z -1.55 x²`; answer `-0.08 +0.10 z -0.07 x +0.11 x z +0.94 x²` | 0.047 | 0.013 | 0.59 |
| first, 3 | `a next = -0.26 a*x + 0.74 x; output = -0.6 a*a + 0.4 a*x` | `+0.71 x -0.28 x z`; answer `+0.43 x z -0.35 x² +0.22 x² z` | 0.135 | 0.034 | 0.63 |
| first, 7 | `a next = -0.05 a*x + 0.95 x; b next = 0.14 b*x + 0.86 x*x; c next = -0.25 c + 0.04 c*x + 0.71 x; output = -1.03 c` | `-0.25 z -0.74 x`; `+0.24 -0.54 x² +0.35 x² z +0.07 x² w -0.23 x³ z -0.09 x³ w`; answer `-0.24 z -0.73 x` | 0.074 | 0.009 | 0.97 |
| first, 8 | `a next = 0.16 a*x + 0.84 x; b next = 0.07 b + 0.93 x*x; output = -0.55 a + 0.45 b` | `+0.82 x +0.20 x z -0.06 x³ z`; `+0.93 -0.05 x +0.10 x z -1.68 x² -0.06 x² z +0.12 x² w -0.09 x³ z`; answer `-0.47 x -0.09 x z +0.42 x²` | 0.063 | 0.012 | 0.57 |
| second, 2 | `a next = -0.13 a + 0.87 x; output = 0.48 a + 0.52 a*x` | `-0.13 z -0.85 x`; answer `+0.06 z +0.42 x -0.55 x z` | 0.106 | 0.031 | 0.94 |
| second, 3 | `a next = 1 x; output = 0.45 a + -0.55 a*a` | `-0.54 +0.09 x +0.92 x²`; answer `+0.45 x -0.55 x²` | 0.024 | 0.011 | 0.55 |
| second, 4 | `a next = 1 x; output = -0.51 a*x + -0.49 a` | `+1.00 x`; `-0.60 -0.96 x +0.86 x² -0.05 x² z +1.16 x³ -0.07 x³ z`; answer `-0.49 x -0.52 x z` | 0.079 | 0.020 | 1.00 |
| second, 10 | `a next = -0.17 a + -0.14 a*x + 0.69 x; b next = -0.35 b + -0.13 b*x + 0.52 x*x; c next = 0.08 c*x + 0.92 x*x; output = -0.82 c + 0.36 a` | `-0.19 -0.14 z -0.05 w +0.60 x -0.16 x z +0.35 x² +0.06 x³ z`; `+0.76 +0.31 x -0.16 x z +0.12 x w -1.42 x² -0.10 x² z -0.10 x³ +0.11 x³ z -0.10 x³ w`; answer `-0.06 z +0.21 x -0.07 x z -0.75 x²` | 0.085 | 0.015 | 0.53 |
| second, 11 | `a next = -0.12 a*x + 0.88 x; output = 0.47 a*a + -0.53 a` | `-0.86 x -0.09 x z`; `-0.54 +0.32 x +0.84 x² +0.14 x² z -0.37 x³ -0.15 x³ z`; answer `-0.47 x -0.08 x z +0.37 x² +0.10 x² z` | 0.041 | 0.011 | 0.58 |
| second, 15 | `a next = 0.04 a + 0.11 a*x + 0.85 x; output = -0.44 a + -0.56 a*x` | `-0.84 x +0.09 x z`; `+0.51 +0.24 x -0.88 x² -0.22 x³`; answer `-0.37 x +0.61 x z` | 0.104 | 0.034 | 0.98 |
| third, 3 | `a next = 0.07 a*x + 0.93 x; output = -0.58 a*a + -0.42 a*x` | `-0.92 x +0.06 x z`; answer `+0.44 x z -0.51 x² +0.09 x² z` | 0.071 | 0.020 | 0.55 |
| third, 5 | `a next = -0.11 a + 0.89 x; output = 1.0 a*a` | `-0.12 z +0.88 x`; answer `-0.20 x z +0.79 x²` | 0.047 | 0.022 | 0.50 |
| third, 6 | `a next = 0.32 a + 0.68 x; b next = -0.2 b + 0.8 x; output = 1.0 b` | `-0.20 z -0.80 x`; answer `+0.20 z +0.80 x` | 0.034 | 0.007 | 1.00 |
| third, 8 | `a next = 0.05 a + 0.95 x; output = 1.0 a` | `+0.07 z +0.94 x`; answer `+0.95 x` | 0.041 | 0.008 | 1.00 |

**What can be read there.**

- Third 6: the law has two numbers and the answer uses only `b`. The program is `z' ≈ -.20 z - .80 x`, answer `-z'` (the sign is a free choice): the law of `b`, and **the number that no answer needs is gone**. First 7 is the same with three: what is left is `c`.
- Third 5: `a' = -.11 a + .89 x`, answer `a²`. The program says `z' ≈ -.12 z + .88 x`.
- Second 3: the answer needs only the last input, and the program says it: `.45 x - .55 x²`, the law exactly.
- When 2 numbers were chosen the second one is often of little use (second 4, 15): the smallest bound was asked, and not the shortest program.

This is seen, not proved: that the program is near the *law* is not a theorem. That it is near the *network* is.

## 9. What did not work

- **64 numbers of memory**: with 512 classes none of the ordinary networks tried closes. With 16,384 it was not tried.
- **Boxes with slanted sides** in place of ellipses: they blow up in the three networks tried.
- **Laws that remember for long** (`.5 a` and more): almost none closes. The classes are the last six inputs, and what is older has to fit in the ellipse.
- **Programs of 2 and 3 numbers** hardly help. In 11 networks looked at, the bound with 2 numbers was smaller than with 1 in four, by 8 % at most. So the program that is proved can be simpler than the law, also when the law has two numbers.
- **The common part of twin networks**, and **networks that learned real series**: [READOUT.md](READOUT.md), section 4.

### Why it fails, measured afterwards

[ball_hold.json](results/ball_hold.json), made by [hold.py](ball/hold.py) in the 48 networks of the three evaluations. **Seen, not proved.** Two different pasts, and then the same six inputs. The classes cannot tell those two pasts apart. How far are the answers, over half their range?

| | Networks | Proved |
|---|---:|---:|
| more than 0.6 % apart after six inputs | 24 | **0** |
| less | 24 | 15 |

So what decides is how long the network remembers, against the six inputs that a class sees. The line of 0.6 % was drawn after looking; with 1 % it is 0 of 23 and 15 of 25.

If the two pasts have in addition the same state of the program (three numbers), after **three** inputs the answers are at most 6.6 % apart in all the 48 networks, and after six 0.9 %. Without it: up to 193 % and 98 %. *Hypothesis, not tried:* classes made of the state of the program and the last few inputs would not need more inputs when the memory is longer. `ball_sound` accepts any graph of classes, so the theorem would not change.

## 10. Who checks what

- **The kernel of Lean**: `ball_sound`. If the check says yes in every class, then the program is within `eps` for every stream of every length, and again after any change of the memory for that of another past of the same network.
- **The compiled program of Lean** (`ballcheck`): that the check says yes in the 18,705 classes of one network. Here the compiler of Lean is trusted, and the lines that read the numbers of a file ([BallMain.lean](../../theory/BallMain.lean)). With the kernel it would take too long: it was not done.
- **Nobody has to trust** the search in Python, nor `ballcheck need`.
- The network is the one that was saved: its weights are floats, and floats are exact fractions. What a chip does when it rounds is not in the proof.

## 11. Limits

- Networks made by us, with one input and small laws. ReLU steps of one form.
- About 4.5 hours of one processor for each network.
- The bounds are 2 to 5 times the distances seen, in the networks within the limit, and up to 7 in the others.
- The program gives numbers near those of the network. It does not say that the network has learned the right law.

## 12. To run it

`PYTHONPATH=ball:readout`, `INV03` = this folder, and in `../../theory`: `lake build ballcheck`.

```
python readout/forget.py '{"laws": 16, "sizes": [[16, 48]], "seed": 20261231, "steps": 6000, "lr": 0.003, "force": 0, "decay": 0, "cores": 16, "out": "nets.json"}'
bash ball/third.sh method                                     # writes the third method and prints its sha256
bash ball/third_run.sh nets.json method out ballcheck 4 4     # sets, program, bounds and files for Lean
ballcheck out/3.head out/3.nodes 0 18705                      # every class: "wrong 0" is a proof
ballcheck out/3.wrong0 out/3.nodes 0 18705 stop               # a wrong program: it must be rejected
```
