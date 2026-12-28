# INV-07: a copy that says itself how far it can be from the network

2026-12-28. INV-06 proved copies of trained networks, but with too many digits: a usual GRU 17 for 8 letters, an LSTM 13, a transformer 35 for 16. The question was whether that is of the networks or of our bound.

## It is of the bound

Two things made it large.

- **One bound for all the texts.** It must hold in the worst memory that anybody can write, and such a memory may not be reachable.
- **Sizes without signs.** The sizes of the memory step, multiplied for 120 letters, grow by 10^56 in the GRU. The same product **with signs** gets smaller: the network forgets, and the bound does not see it.

How few digits could there be? For one text, the worst error to first order is half of the last digit times the sum of |d answer / d weight| over all the weights. No guarantee for that text can ask for less. In the trained networks of INV-06 that is **3.3 to 4.6 digits** for an error of .1, and the same for 8, 32 and 100 letters.

## The change

Not one number for all the texts, but a program that reads **this** text and carries its own guarantee. Each number of the copy has a form: `network = c + g · z ± r`. The `z` are unknown, in [-1, 1], and **the same for all the nodes**, so that errors that cancel do cancel. It does not use the network while it reads. If the guarantee gets larger than what is asked, it says so: it is never wrong in silence.

- It has one rule for each operation: table, sum, product, relu, tanh, sigmoid, GRU gate, LSTM cell, attention, norm.
- At the end of a step, what each number of the memory lost becomes one more unknown. The oldest unknowns are merged; by then they are small.
- `theory/Theory/Live.lean` proves it: for every network made of these operations, every text of every length, and also with what the chip of the network rounds. The copy itself is only whole numbers, so it does not round anything that is not counted.
- `live.py` does the same with floats, to look for the digits fast. What counts is `livecheck`, the program of the theorem.

## Design, written before the runs that count

The digits were looked for in four places of the text to validate (letters 1,000, 200,000, 700,000 and 900,000). Those do not count.

- **Networks:** those of INV-06, trained as always and not changed: GRU 64, LSTM 64, transformer 32 with 2 layers. No other training.
- **Texts:** 20 places of the text **to test**, with a seed, never looked at. 100 letters for the GRU and the LSTM, 16 for the transformer (its whole window).
- **Digits:** 5 for the GRU and the LSTM, 6 for the transformer. Fixed now.
- **Criterion.** In 18 of 20 texts or more, for each of the three networks, the largest guarantee of all the answers is .1 or less. And in no text is an answer farther than its guarantee.
- **Control.** Eight wrong copies (one weight changed by 10 units of the last digit) read as if they were right: the real error must come out of the guarantee in some, or the guarantee is too loose to be of use. And what is a guarantee worth: it is compared with the error that is seen.
- **With Lean.** `livecheck` reads one text of each network again, with whole numbers, and gives .1 or less.
- **Prediction.** The GRU and the LSTM pass. The transformer passes, near the limit in some text. The guarantee is 50 to 1000 times the error that is seen. Few wrong copies come out: one weight in 30,000 moves the answer little, and a guarantee for the worst case hides it.

If it fails, what fails is said here and the numbers are not changed.

## Results

Written after the runs. The numbers of the design were not changed.

| Network | Digits | Letters | Texts with a guarantee of .1 or less | Guarantee: middle, largest | Error seen: middle, largest | Guarantee / error, middle |
|---|---|---|---|---|---|---|
| GRU 64 | 5 | 100 | **18 of 20** (18 were asked) | .034, *not sure* | .00013, .00017 | 240 |
| LSTM 64 | 5 | 100 | **20 of 20** | .018, .069 | .00018, .00031 | 84 |
| Transformer 32, 2 layers | 6 | 16 | **20 of 20** | .012, .017 | .00009, .00015 | 129 |

- **The criterion is met** in the three networks, in the GRU with nothing to spare. No answer was farther from the network than its guarantee.
- **The control is not met.** We wrote that in some of the wrong copies the error had to come out of the guarantee. It came out in **0 of 24**. A weight wrong by 10 units of its last digit moves the answer less than the guarantee allows. So the guarantee says how far the copy can be, and it **does not find a mistake in the copy**. The theorem asks for a right copy (each number within half a unit of the last digit), and that has to be checked number by number against the network, once. The control was also badly made: a copy with one number changed a little is not always a wrong program ([INV-08](../INV-08/README.md) found it).
- **The control, made again as it should have been** (`control.py`, after the run, so it does not repair the criterion). A copy is wrong if an answer is farther than .1 from the network, and not because one number is another. In the 8 texts of each network one weight was moved until that happened: 23 copies were wrong (in the transformer one weight moves nothing, also changed by 1,000). An answer went out of its guarantee in **23 of 23**. In the 24 copies with a small change it did in 0, and there the real error is .0004 at most: those copies are not wrong.
- **What finds a bad number is to look at the numbers.** The theorem asks that each number of the copy is within half a unit of the last digit of that of the network. That look says no to **48 of 48** changed copies and yes to the 24 right ones. It needs the network once, when the copy is made. While it reads, the copy alone cannot know that it was changed.
- **The program of the theorem**, with whole numbers and with what the chip rounds counted, on the first text of each network:

| Network | Letters | Largest guarantee | Largest error seen | Time |
|---|---|---|---|---|
| GRU | 100 | .0251 | .00016 | 632 s |
| LSTM | 100 | .0129 | .00018 | 1183 s |
| Transformer | 16 | .0135 | .00013 | 179 s |

- **The runs were made twice.** The first time the float version used the exact error of each row of weights, that a copy without its network does not know. The table is of the second time, with half a unit for each number, as in Lean. The first gave the same counts: 18, 20 and 20.
- **The prediction** was right, but for one thing: the one with little to spare was the GRU and not the transformer.

*After the run, exploratory.* The two texts lost by the GRU need one more digit: with 6 the guarantees are .0066 and .0079. More unknowns (100 and not 32) do not help. So a reader that says "not sure" can read again with one more digit.

## What is proved and what is not

- **Proved in Lean**, `Live.sound`: for every network made of these operations, every copy with each number within half a unit of the last digit, every text and every length: each answer that is said is as near to the network as its guarantee says. It holds for the network calculated with numbers that are rounded, up to the unit that is written in the file.
- **Not proved:** that the guarantee is small. It is small in the texts that were read. For a text not read, nobody knows before reading it. `Any.sound` ([INV-06](../INV-06/README.md)) is about all the texts at once, and there the digits are still 13 to 35.
- That the chip rounds each operation by 2^-40 at most is a fact about the chip, that is given and not proved.
- It is a copy that can be trusted and is small in digits. **It is not a program that can be read.** That is [INV-08](../INV-08/README.md).

## Nearest work

**Adapted**, and not new as an idea.

- [Xie and Alanwar 2026](https://arxiv.org/abs/2611.39810) is the nearest. They say that boxes grow without limit in a GRU and an LSTM while the network itself forgets, and they use zonotopes, exact to first order, with old unknowns merged. They bound a change in the embedding of one letter, with floats. Here the errors are in all the weights and at every step, the result is a copy with few digits that goes without the network, the arithmetic is of whole numbers and proved in Lean, and the same reader has attention and norm.
- The arithmetic with shared unknowns is known: affine arithmetic, and [Girard 2005](https://doi.org/10.1007/978-3-540-31954-2_19) for the merging. For transformers, LayerNorm and attention with zonotopes: [Zhang and others 2026](https://arxiv.org/abs/2609.26112) (we have read only the abstract). For recurrent networks: [POPQORN](https://arxiv.org/abs/1905.07387), [Prover](https://arxiv.org/abs/2005.13300) and [RNN-Guard](https://arxiv.org/abs/2304.07980) (abstracts only).
- Bounds between a network and its copy with few digits: [QEBVerif](https://arxiv.org/abs/2212.02781). Between two recurrent networks: [DiffRNN](https://arxiv.org/abs/2007.10135).
- Not found by us: a copy with few digits that carries its own proved guarantee while it reads, for the three kinds of network. "Not found" is not "new".

## Files

`live.py` the reader with floats. `run.py` the runs of the table. `control.py` the control made again. `lean.py` one text with `livecheck`. In `theory/`: `Theory/LiveCheck.lean` (the program), `LiveRules.lean` and `LiveMean.lean` (one theorem for each rule), `Live.lean` (the whole), `LiveMain.lean`. `results/` has the numbers; `gru_lost.json` is the look after the run.
