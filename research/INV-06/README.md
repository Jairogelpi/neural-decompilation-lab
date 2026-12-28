# INV-06: one checker for every kind of network, and which part can be read

2026-12-28. Sections 1 and 2 were written before anything was trained; notes added later have a date. Theory: [Any.lean](../../theory/Theory/Any.lean), [Digits.lean](../../theory/Theory/Digits.lean), [Short.lean](../../theory/Theory/Short.lean), [Hard.lean](../../theory/Theory/Hard.lean), [Small.lean](../../theory/Theory/Small.lean).

## 1. The question

[INV-05](../INV-05/README.md) left six things open. Two of them are questions of measure, and no proof answers them:

- `Any.sound` is one checker for GRU, LSTM, transformers and mixtures, and `Digits.lean` gives the number of digits. **Is that number of any use in networks trained as usual?** A number of 32 bits has about 9 digits. A copy with more is right, but it is not shorter than the network.
- A copy is verified and nobody can read it. **How many units of a real network are a formula of 3 terms?** `Short.short_iff` says exactly when one unit is, in its own inputs. `Any.sound` and `Qrnn.sound_open` say when all of them together are a right program.

## 2. The run. Written before

[nets.py](nets.py) makes the network as a list of operations, looks for the digits, and asks `anycheck`, compiled from Lean. [read.py](read.py) is the second question. Text, training and test: those of [text.py](../INV-04/text.py). Limit for each logit: .1. The chip may err `10^-12` of the size of each operation.

**(a) Transformer**, trained as usual: 32 numbers wide, 2 layers, 2 heads, windows of 16 letters, ReLU, normalization as in PyTorch. Every text of up to 16 letters. The normalization divides by the root of `c` and the mean of the squares, with `c = 10^-5`, so our bound has to think of numbers that are almost all equal, and there it can make an error 316 times larger. So a second one is trained with `c = 1`, to know if that is the price of transformers or of that number.
**(b) GRU and LSTM**, trained as usual, 64 units: every text of up to 1, 2, 4, 8 letters.
**(c) GRU of 256 units with a closed loop**: as that of INV-04, and the loss has a price for the loop when it is over .8. Every text of every length.
**(d) What can be read**: the three letter models of INV-05, 512 units each. A unit has two rows, the drive and the gate. It is read if each one is a constant and 3 terms or fewer. Units are changed from the cheapest while the bound of the whole stays under .5 in each logit; Lean says yes or no at the end. Beside it, without proof: how many can be changed while the test loss goes up by .05 or less.
Control of (d): the same network with numbers drawn by chance, with the same weight in each row; and, for the measured part, 3 terms drawn by chance.
Eight wrong copies for each network of (a) and (c), seen to go beyond the limit.

| | Useful if | Refuted if | Prediction |
|---|---|---|---|
| (a) digits | 9 or fewer | over 9: the proof is right and the copy is not shorter | **refuted**, 18 to 28: each normalization can make an error 2,000 times larger |
| (a) digits with `c = 1` | 9 or fewer, and a loss at most .02 worse | over 9 | neither for sure: 8 to 14, and the same loss |
| (b) digits | 9 or fewer with 8 letters | over 9 with 8 letters | **refuted**: about 2 digits more for each letter |
| (c) closed loop | it closes and the test loss is 1.525 or less, the worst of the three models without a loop | it does not close, or over 1.65 | closes, with 5 to 7 digits. Loss about 1.6: neither |
| (d) units read, proved | 1 in 2 or more in the three | under 1 in 20 in the three | **refuted**: 5 or fewer of 512 |
| (d) units read, measured | | | 1 in 10 to 3 in 10. If it is much more than what is proved, the limit is of our bound; if not, it is of the network |
| wrong copies accepted | 0 | 1 or more: everything is thrown away | 0 |

## 3. What is proved in Lean

No `sorry`, usual axioms. Sections 3 to 7 were written after the run.

| It was open | Now | Where |
|---|---|---|
| No checker for a transformer, and an LSTM was out | **One checker for all of them.** A network is a list of operations, with memory or not, and there is one rule for each operation. A yes: each answer of the copy is within `eps`, for every stream of every length | `Any.sound` |
| Attention | The mean moves by `e + (exp 2δ - 1) V`. How many things are looked at, and how sharp the attention is, do not appear | `Any.mean_near` |
| The rounding of the chip was in the theorem and not in the checker | It is in the checker, one number for each operation | `Any.sound`, `η` |
| The copy exists, but with how many digits? | `digits N b T eps`, a formula with one look at each operation. For **every** network of this form, a GRU trained as usual too, and streams of up to `T` inputs. Nothing has to close | `Any.upto` |
| The same for every length | If the network forgets, the digits for the steps that it needs to forget are enough for ever, and after any change of the memory inside its box | `Any.every_stream` |
| Which part can be read | A unit has a formula of `k` terms within `e` on the whole box **if and only if** what is left without `k` terms weighs `e` or less. If it does not, no formula works, whatever its numbers | `Short.short_iff`, `spread` |
| The cost in the general case | From any formula of logic, a ReLU network as long as the formula: the program `0` is right for it if and only if the formula cannot be satisfied. So who checks every network without a mistake decides SAT | `Hard.right_iff`, `size_net`, `decides_sat` |
| The compiler of Lean and the reader of files are trusted | Not in `Small.lean` (a GRU, an LSTM and a transformer made by hand) nor in `Trained.lean` (a trained GRU with 1,704 numbers): the kernel does the sums, and the network is written in the file | `gru_for_ever`, `Trained.for_ever` |

## 4. Results

2026-12-28, one machine of 8 cores. [results/](results/).

| | Useful if | Predicted | **Result** |
|---|---|---|---|
| (a) Transformer, digits | 9 or fewer | 18 to 28 | **35. Refuted**, and worse than predicted |
| (a) The same with `c = 1` | 9 or fewer, loss at most .02 worse | 8 to 14, the same loss | **25, and the loss is .04 worse** (2.065 and 2.025). **Refuted** |
| (b) GRU, 1, 2, 4 and 8 letters | 9 or fewer with 8 letters | 2 more for each letter | 3, 5, 9 and **17. Refuted**, as predicted |
| (b) LSTM, the same | the same | the same | 3, 5, 7 and **13. Refuted** |
| (c) GRU with a closed loop | closes, and loss 1.525 or less | 5 to 7 digits, loss about 1.6 | It closes: **8 digits for every text of every length**. Loss **1.833. Refuted**: that of INV-05, not closed, had 1.428 |
| (d) Units read, proved | 1 in 2 | 5 or fewer of 512 | **0, 0 and 0. Refuted** |
| (d) Units read, measured | | 50 to 150 of 512 | **9, 13 and 15**. With terms drawn by chance, 8, 12 and 13. Worse than predicted |
| Wrong copies accepted | 0 | 0 | **0 of 160** |

So **the theorems hold for everything, and in networks trained as usual the numbers they give are not useful**, but for short windows. Lean said yes to every copy it was given.

**It is not only our bound.** In (d) the condition is exact. In the second layer the 3 largest terms leave out a weight of 46 or more in every drive and of 105 or more in every gate, in the three networks: on the box of its inputs, no formula of 3 terms is near any of those units, before the tanh or the sigmoid. And on real text, 3 chosen terms do no better than 3 drawn by chance: the few units that can be changed are those that hardly matter. **In these networks a neuron cannot be read in this way.** `other_words` says what is left: the same unit can be one term with other words. Which words is not known, and that is the next question.

**In (a) and (b) it is mostly our bound.** What is seen on random letters is far smaller than what is proved, as always with a bound of the worst case.

**Changed after the design, and why.**
- In the first run no copy was found for the transformers nor for a GRU of 2 letters. Two reasons. The rule of a gate made the rounding of the chip pay for how open the gate is, that is needed for ever and not in a window: `Any.ok` now has the two ways, and both are proved. And in a transformer 10^-12 of rounding is already too much for our bound. The digits of (a), and those of 8 letters in (b), are for a chip that does not err ([exact.py](exact.py)); **with 10^-12 there is no proof for them**.
- The first test losses were measured on fewer letters than in INV-04. Those of the table are measured as there.

## 5. What it means

1. To close the loop of a GRU by force works and costs too much: .41 nats a letter, against .08 to .10 for the models without a loop. Another price could do better: only one was tried.
2. A transformer has no loop, but each normalization can make an error 2,000 times larger in our bound. With `c = 1` ten digits are saved and it is not enough.
3. The question "how many digits" is closed. The question "which words" is open.

## 6. What is not new

A short search on 2026-12-28. "Not found" is not "new".

| Ours | Already known |
|---|---|
| Networks as a list of operations in Lean, with a checker that is proved | [TorchLean, George and others 2026](https://arxiv.org/abs/2602.22631). **The nearest**: attention, layers, intervals and certificates, all in Lean 4, and far more complete. Read: the introduction and the passages about recurrent networks, softmax and digits. There recurrent networks are unrolled to a fixed length, and the error of the parameters is for ReLU networks. A bound between a network and its copy for every length was not found there |
| Interval checking, proved | [Brucker and Stell 2026](https://arxiv.org/abs/2611.37975), in Isabelle, networks without memory. Only the abstract read |
| How far a copy with fewer digits can go | [QEBVerif, Zhang and others 2022](https://arxiv.org/abs/2212.02781). It gives exact answers with a solver. Only the abstract read |
| Rounding in transformers | [Budzinskiy and others 2026](https://arxiv.org/abs/2601.21623), a method for language models. Only the abstract read |
| To check a ReLU network is NP-hard | Katz and others 2017. Ours is another reduction, for the question "is this program right?", and it is in Lean |
| `short_iff` | Elementary: the worst corner of a box |
| Not found | That one rule covers attention and gates because in both the error is a part of each weight; and, for every length, a checker with the rounding inside for GRU and LSTM |

## 7. Limits

- The rules are for ReLU, tanh, sigmoid, products, sums, gates, attention and that normalization. GELU and others need a rule each.
- An LSTM **for every length** has a rule (`cell`), and the only one that closes is that of `Small.lean`, made by hand. Its rule pays for how open the gate that forgets is.
- That a trained network forgets is asked in `every_stream`, and not proved for any here. Nor is there a theorem for a trained GRU on the memories that it can really have: `Any.sound` is about all those in a box.
- **Added later the same day.** The digits of section 4 are those of this bound, and not those of the networks: [INV-07](../INV-07/README.md) needs 5 or 6 for the text that is read.
- P ≠ NP is not proved, and nobody has.
- What stays trusted: the kernel of Lean, that the numbers are those of the network, and, for `anycheck` and `qrnncheck`, the compiler and the reader. In `Trained.lean` only the first two.

## 8. To run it

```
python -m pytest tests/test_inv06.py
cd theory && lake build Theory anycheck qrnncheck
research/INV-06/run.sh
cd research/INV-06 && python exact.py results/gru.json ../../theory/.lake/build/bin/anycheck
python read.py ../INV-05/results/letters_0.json.pt ../../theory/.lake/build/bin/qrnncheck results/read_0.json
python kernel.py results/tiny.json 4 ../../theory/Theory/Trained.lean
```
