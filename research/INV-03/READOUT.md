# INV-03: a program that READS the memory of an ordinary network

## 1. The idea

In [MOVED.md](MOVED.md) the program was written inside the memory, and all the rest of the memory had to stay in one box. For that the network had to be moved, and moving it was what lost most.

Here the direction is the other one.

| | MOVED | Here |
|---|---|---|
| The network | moved with its own answers | **as it was trained, number by number** |
| Between program and memory | memory = E(program) + rest | program ≈ Φ(memory) |
| What the memory keeps and the program does not use | has to stay in a box | **nothing is asked of it** |
| The program | sums of products, found by descent | **a linear machine**: next = A(x) · state, answer = c(x) · state, with cubic polynomials of the input |
| Where it is proved | one box | the cells of the memory that the network can reach, found from its real start |

How: monomials of the memory up to degree 2, least squares, balanced truncation to 1, 2 or 3 numbers. Then the machine is fitted again by a linear program that makes smallest **the bound that is proved**: the largest error of one step plus what it lets through of the errors that were there. The proof is [Reach.lean](../../theory/Theory/Reach.lean), and [Axes.lean](../../theory/Theory/Axes.lean) says that the network in the axes of the cells is the original one, with nothing rounded.

## 2. Evaluation. Written before the networks are looked at

**Networks.** 36 new ones, trained on 2026-12-27 with the usual recipe (`sealed.py`, ReLU, 4 numbers of memory, 24 units, seed 20261227). All count, also those that learned badly. Nobody has looked at their laws, their errors or anything else. They were trained before this was written, and only the number that were finished was seen.

**Method.** `readout_run.py`, with nothing to choose: programs of 1, 2 and 3 numbers with 48×32×24×12 cells and 32 pieces of the input; then the best of them with 80×48×32×16 and 64. The smallest bound counts. sha256 of `readout.py` and `readout_run.py` together before the run: `594ddffbebded30db4b8728add620e8be8323110da7a5e032a2f225d8796f582`.

**A network counts** if the bound for every stream is ≤ .15 and ≤ a third of the best constant answer (the same as in MOVED), and the checker of Lean says yes. Lean runs the check with its own evaluator, that is fast, and this trusts more than the kernel. How many are also accepted by the kernel is told apart.

**Criterion.** Useful if at least 12 of 36 count. Refuted if 4 or fewer. Between them, not decided. Without moving, the old way gave 1 of 34 and 1 of 18.

**Controls.** For each network 8 programs with one number moved: none can be accepted. 20,000 new streams with changes of the memory inside the cells, and with changes that the program is not told: none can be further than the bound.

**Prediction.** 13 of 36 count. 1 or 2 more numbers help in laws that remember two or three things, but the bound will be 2 to 4 times the distance seen, because the cells also cover memories that the network never has.

## 3. Results

**Useful: 16 of 36 count. 12 were asked and 13 predicted.** 18 are within the limit in the search. Lean confirms 16 of them. In the other two it is not a no: see below.

| Network | Law that it learned (not given to the search) | Numbers | Bound for every stream | Largest distance seen | Best constant answer | Lean |
|---|---|---|---|---|---|---|
| 4 | a next = -0.15 a*x + 0.85 x; b next = 1 a; c next = 0.25 c*x + 0.75 x; output = -1.0 c | 1 | 0.026 | 0.013 | 1.00 | yes, with 0.038 |
| 6 | a next = -0.47 a + -0.27 a*x + 0.26 x; b next = 1 x; c next = 0.39 c + 0.61 b; output = -1.0 c | 1 | 0.064 | 0.009 | 1.00 | yes, with 0.119 |
| 7 | a next = -0.25 a*x + 0.75 x; b next = 1 x*x; output = -1.43 b + 1.72 a*a | 1 | 0.120 | 0.046 | 0.65 | yes |
| 8 | a next = -0.04 a + 0.96 x; output = -0.61 a*a + -0.48 a*x | 2 | 0.035 | 0.015 | 0.54 | yes, with 0.046 |
| 13 | a next = -0.02 a + 0.98 x; output = -0.49 a + -0.51 a*a | 2 | 0.026 | 0.011 | 0.56 | yes |
| 14 | a next = -0.13 a + -0.04 a*x + 0.83 x; b next = 1 x*x; output = 1.0 b | 1 | 0.030 | 0.008 | 0.50 | yes, with 0.020 |
| 16 | a next = 1 x; b next = -0.04 b + 0.96 a; output = -0.5 b + 0.5 a*x | 2 | 0.051 | 0.019 | 1.00 | yes, with 0.062 |
| 17 | a next = -0.26 a + 0.18 a*x + 0.56 x; output = -1.43 a*a | 3 | 0.088 | 0.025 | 0.51 | yes |
| 18 | a next = -0.12 a + 0.88 x; b next = -0.25 b + -0.1 b*x + 0.65 a; output = -1.08 a*b | 3 | 0.145 | 0.062 | 0.90 | not confirmed |
| 19 | a next = 1 x; output = -1.0 a | 1 | 0.013 | 0.002 | 1.00 | yes, with 0.023 |
| 23 | a next = 0.01 a*x + 0.99 x; b next = -0.18 b + 0.12 b*x + 0.7 x*x; c next = 1 x; output = 1.0 c + -2.0 a | 3 | 0.026 | 0.005 | 1.00 | yes, with 0.045 |
| 24 | a next = 1 x; b next = 1 a*x; c next = 0.3 c + -0.27 c*x + 0.43 x*x; output = -1.01 c | 3 | 0.030 | 0.018 | 0.51 | yes, with 0.039 |
| 25 | a next = 0.2 a + 0.28 a*x + 0.52 x; b next = 1 x; output = -1.0 b | 1 | 0.014 | 0.002 | 1.00 | yes, with 0.009 |
| 26 | a next = 0.19 a + 0.01 a*x + 0.8 x; output = 0.62 a + 0.38 a*a | 2 | 0.015 | 0.009 | 0.63 | yes, with 0.024 |
| 28 | a next = -0.12 a + 0.07 a*x + 0.81 x; output = 1.03 a*x | 1 | 0.074 | 0.036 | 1.00 | yes, with 0.112 |
| 30 | a next = -0.12 a + 0.88 x; b next = 0.08 b + -0.03 b*x + 0.89 a; c next = 0.07 c*x + 0.93 x; output = 1.0 c | 1 | 0.021 | 0.010 | 1.00 | yes, with 0.050 |
| 31 | a next = 1 x; output = -0.41 a + -0.59 a*x | 2 | 0.087 | 0.034 | 1.01 | not confirmed |
| 34 | a next = -0.35 a + -0.12 a*x + 0.53 x; output = 0.77 a + 0.5 a*x | 1 | 0.069 | 0.024 | 0.76 | yes, with 0.133 |

- The bound is 1.6 to 7.3 times the distance seen, 2.6 in the middle.
- **Out of the limit:** 0 (0.16), 1 (0.17), 2 (0.23), 3 (1.06), 5 (0.55), 9 (0.35), 10 (0.97), 12 (0.23), 15 (0.92), 20 (0.19), 22 (0.17), 27 (0.30), 29 (0.15), 33 (0.47), 35 (0.27). In 11, 21 and 32 the cells never close.
- **Controls:** no wrong program is accepted, in the search (8 for each of the 33) nor by Lean (8 for each of the 16). No stream with changes in the memory goes over its bound.
- One of them, network 4, is also accepted by the kernel of Lean (`decide +kernel`), with a bound of .067. The other 15 trust the evaluator of Lean.

**What was changed after the design**, all of it because of time and none in the search: the runs were shared again among the processes, a limit of 5,400 s was put on each network, and Lean checks a smaller certificate (`split_save.py`) with cells of different sizes. It is of the same network, but its bound can be larger, and it is the one in the last column. "yes" alone: the first certificate. For 18 and 31 the smaller certificate goes over the limit (.19 and .16) and the first one is too large to check in the time that there was. These changes can only lower the count.

**Limits.** All are of 4 numbers of memory. The laws are of the same family as those used to make the method. A bound of .15 with answers of up to ±1 is not small.

## 4. Real series: why nothing can be copied there

The six networks that learned real series (sea, unemployment, interest, sunspots, Nile, inflation) are still at 0 of 6, with every program tried. Four questions were asked. All of this is development, with samples and without a proof.

| Question | Answer |
|---|---|
| Is it the form of the program? | It does not look so: linear machines of up to 14 numbers are still .26 to .8 away, in the four that were looked at |
| Is it that we ask for every stream, and a real series never jumps from −1 to 1? | **No.** With steps no larger than those of the series, the best error is still .27 to 1 in the three that were finished, and most fits become unstable. This was our guess and it was wrong |
| How many of the 24 folds of the network are needed? (`cases.py`: take them out one by one, fit again) | Networks that learned a law: 0 to 7 in 15 of 18 (the other three: 11, 12 and 14). **Networks of real series: 14 to 21** |
| Is that of any use? (`useful.py`: the last 20 % of each series, that nobody saw) | A line with the last **two** values and a constant, fitted to the series and not to the network, does better than the network in 3 of 6 (unemployment, interest, Nile), and is near in the others |

So the networks that learned a law have a short mechanism inside, and these do not seem to: a large part of what they do looks like learned noise. **Hypothesis**, with little data: 19 to 146 unseen points for each series, and taking folds out one by one gives an upper limit and not the smallest number. If it is right, "copy everything that the network does" is the wrong demand there. The right one would be to copy what helps to predict, and to say how much is left out.

### Twins. Written before the run

Train each of the six networks two more times: the same data, the same recipe, only the seed is new ([twins.py](ball/twins.py)). A mechanism of the series has to be in the three. What is in one and not in its twins cannot come from the data. So the distance between twins is a floor: to ask a program to be nearer to one network than that network is to its twins is to ask for its accidents.

**Prediction:** for any stream, the twins are further apart than .15 (the bound that we ask for) in at least 5 of the 6 series, and their errors in the unseen part are alike. **It would be wrong** if the twins are nearer than .15 in 2 or more: then there is something common to copy, and we have not found it. Exploratory: three networks for each series.

**Result: the prediction is right in 6 of 6.** Largest distances between two of the three networks of each series:

| Series | For any stream | Best constant answer | In the last 20 % of the series | Error of the three networks there | Error of two past values |
|---|---|---|---|---|---|
| Sea | .47 to .93 | 1.17 | .12 to .14 | .19 to .20 | .25 |
| Unemployment | 1.05 to 1.51 | .97 | .09 to .16 | .46 to .77 | .39 |
| Interest | 1.20 to 1.89 | 1.25 | .04 to .15 | 1.98 to 2.38 | 1.29 |
| Sunspots | .93 to 1.26 | 1.02 | .30 to .61 | .42 to .55 | .48 |
| Nile | 2.79 to 3.82 | 3.75 | .24 to .45 | 1.07 to 1.13 | .66 |
| Inflation | 1.57 to 2.22 | .83 | .35 to .75 | .53 to .74 | .78 |

The errors are divided by that of "the next is as the last". The program with two past values is fitted to the first 80 %.

- Three networks with the same data and the same recipe differ, for some stream, by more than the bound that we ask of a program, and in some series by more than the whole range of the answers. On the series itself they are much nearer.
- So **what such a network does far from its data is an accident of its seed**. A program that copies it for every stream has to copy that accident. In these six, "0 of 6" says more about the question than about the search.
- It does not say that a proof is impossible there. The accident is a mechanism too, only a long one.
- The distances are the largest seen in 2,000 random streams: the real ones can only be larger.

### What the twins have in common. Written before the run

If each network adds accidents of its own, the mechanism is what they share. [common.py](ball/common.py): five new networks for each series. A program with the last two values (a line, and then with squares and products) is fitted to the **mean answer of the five**, never to the series, and only where the training data are. Then it is looked at in the last 20 %, that nobody saw.

**The program is the common part of a series** if, there, (1) its distance to the networks is not larger than the distance of the networks among themselves, and (2) its error against the real values is not larger than that of the middle network. **Useful** if the line does both in at least 4 of 6. **Refuted** if in 1 or none. **Prediction:** 4. It is a test with samples, on real data, and not a proof for every stream.

**Result: refuted. 1 of 6, and 4 were predicted.**

| Series | Distance of the line to the networks | Of the networks among themselves | Error of the line | Error of the middle network | Both? |
|---|---|---|---|---|---|
| Sea | .085 | .031 | .26 | .20 | no |
| Unemployment | .058 | .039 | .69 | .60 | no |
| Interest | .035 | .048 | 1.61 | 1.90 | **yes** |
| Sunspots | .223 | .146 | .49 | .63 | no |
| Nile | .228 | .199 | .65 | 1.20 | no |
| Inflation | .165 | .119 | .77 | .59 | no |

- The networks share more than a line with two past values, also where there are data. With squares and products it does not change much: the distances go from .058 to .225.
- In 3 of 6 the line makes smaller errors than the middle network (interest, sunspots, Nile), but it is not a copy of what the networks do.
- So the twins say what must **not** be asked (accidents of the seed, far from the data), and what they have in common is still not found.

## 5. Large memories: cells on the inputs, and not on the memory

The cells of section 1 are on the memory, so their number is exponential in its size: with 32 numbers it is impossible. But if the network forgets, **the last inputs decide the memory**. So the cells can go there.

- Take a rough box of memories `B`. Follow it through `k` inputs, for each cell of those inputs. If all ends inside `B`, every memory that the network ever has is in one of those small sets (`after_window`), and what is checked there is true for ever (`window_reading`).
- Old inputs are cut in few pieces, because little is left of them. Here 1, 2, 8, 16, and 24 for the next one.
- The work is (cells of the inputs) × (size of the network). The size of the memory is not in the exponent. How long the network remembers is.
- [Wide.lean](../../theory/Theory/Wide.lean) has a checker for it, for ReLU networks of any size, with the exact weights. `wide_sound`: what it accepts is true for every stream, and for any number of exchanges of the memory with that of another past.

**Run (2026-12-28).** Two networks with 32 numbers of memory, trained with the push to forget. The checker of `Wide.lean`, run by the evaluator of Lean, says yes in all the 32 parts and in the two that remain (start, form and totals), with bounds of .0030 and .044. In each network 8 programs with one number moved are rejected. They were used to make the method: it shows that it works, not how often.

**What did not work here, and does in [BALL.md](BALL.md).** Networks trained without asking them to forget: six were tried, five with 16 numbers and one with 64, and the rough box does not close in any. Beginning from a small box for each recent past, and not from one large box (`past.py`), the first round gives sets of twice the size seen, and then they grow. With an ellipse and lines for each recent past some of those of 16 numbers close.

## 6. What is not new

Linear machines with matrices that depend on the input: Schützenberger 1961, Sontag 1979; that they are near every filter that forgets: [Grigoryeva and Ortega 2018](https://arxiv.org/abs/1712.00754). Getting them from a recurrent network: [Eyraud and Ayache 2020](https://arxiv.org/abs/2009.13101) and the works on spectral learning. Balanced truncation is classical. Finite abstractions made with the last inputs: [Moor and Raisch 1999](https://www.rt.tf.fau.de/FGdes/scl1999_moor_raisch.pdf), for systems with finitely many symbols. Bounds for contexts of any length: [Xie and Alanwar 2026](https://arxiv.org/abs/2611.39810), for state-space models with diagonal steps, without a program. Not found in our searches: these joined, with a theorem of a proof assistant about one trained network, its program, and every exchange of its memory. "Not found" is not "new", and the search of today was short.

## 7. Limits

- One input, ReLU steps of one form, small laws made by us.
- The program gives numbers near those of the network. It does not say that the network learned the right law.
- The evaluator of Lean is trusted where the kernel was not run. Which is which is said in section 3.
- For memories of 32 the changes that are proved are exchanges with memories that the network really has, and not any point of a box.
- `eps` can be large. A network with a large `eps` does not count, even if Lean accepts it.

## 8. To run it

Networks and `sealed.py`: as in [MOVED.md](MOVED.md), section 6. `PYTHONPATH=moved:readout`.

```
python readout/ordinary.py 20261227 36 6 nets.json            # train
python readout/readout_run.py nets.json out 4 0 1             # program and bound for each one
python readout/readout_lean.py eval out/4.pkl folder 4        # files for the evaluator of Lean, and the wrong programs
python readout/readout_lean.py kernel cert.pkl ../../theory/Theory/Proved 512 5      # the theorem for the kernel
python readout/wide.py large.json 0 1 "(1,2,8,16)" 24 1.1 folder 16                   # large memory
```
