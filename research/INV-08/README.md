# INV-08: a program with short sentences, taken out of a trained network

2026-12-28. In INV-06 none of the 512 units of a letter model could be read: no formula of a constant and 3 terms, in the units of the network, says what a unit does. `Short.short_iff` proves that it is not a fault of the search: these units spread their weight.

## Is it of the network, or of what we asked?

We asked for the weights of the network, cut. That is a program that is *near in its numbers*. What is wanted is a program that is *near in what it does*, and with short sentences. So the numbers are let free, and the sentences are not: the network is the teacher, and the program begins as the network itself and loses its terms little by little, while it goes on doing what the network does.

A small program has a price, and nobody can avoid it: what a network knows about a language is thousands of small facts. So the question is not whether there is loss, but **whether with the same number of numbers a program of this kind says more than a plain table**, that anybody can read.

## Design, written before any run

- **Network:** the three letter models of INV-05 (`letters_0`, 2 layers of 256 units, 410,720 numbers, test loss 1.51). This run is with `letters_0`. It was trained as always and is not changed.
- **Program:** the same form, and in each drive and in each gate **a constant and 3 terms at most**; in each logit 24 terms at most. In all 5,376 terms and 1,120 constants. A term is "this letter is x", "the letter before is x", or a unit of the layer before, now or one letter before.
- **How:** the terms go from all to 3 in the first 60 % of 6,000 steps; the ones that stay are the ones with the largest weight times the usual size of what they multiply. The program sees text to train and what the network says about it.
- **Runs:** `near` begins as the network and has to say the same as it, **and unit by unit the same**. `free` begins as the network and only has to say the same. `alone` never sees the network: begins by chance and learns from the text. `eight` is `near` with 8 terms and 64.
- **Rival:** a table of n-grams with backoff (up to 5 letters), cut to **the same number of numbers**, 6,496, keeping the entries that matter most (Seymore and Rosenfeld 1996).

### Criterion

1. **It says more than the table.** The test loss of `near` is less than that of the table by .1 or more.
2. **It comes from the network.** `near` and `free` are nearer to the network (KL, on the text to test) than `alone`, by 10 % or more.
3. **It is proved.** A copy with 4 digits or less is within .1 in each logit, **for every text of every length**, and Lean says yes. Eight wrong copies: Lean says no to all.
4. **It calculates like the network.** One unit of the layers is changed for its value in another text, in the network and in the program. The change of the answer is the same in both: the median correlation over the units is .8 or more in `near`. Control: the same with the units of the program mixed up.

**Added the same day, with the runs begun and before any result.** What 3 proves is about the short program alone: that its copy with few digits is right for every text. It does **not** link it to the trained network. That link is measured (1, 2 and 4), and one part of it can be said with a theorem, `Decompile.rate`: in 20,000 places of the text to test, drawn one by one, how often the program says the same next letter as the network; and from that, how often at least, with a chance to be wrong of 1 in 1,000. It is about texts drawn in the same way, and not about every text.

If 4 fails, the program does the same as the network but it is not shown that it does it in the same way, and it must not be called a decompilation of its mechanism.

### Prediction

Loss of the network 1.51; `near` 1.95 to 2.1; `free` a little better than `near`; `alone` near `free`, or better in the loss, because it learns from the text; the table 2.2 to 2.3. So 1 passes. 2 passes. 3 passes with 3 digits. **4 fails**: about .5.

### The program as text

`write.py` writes the program as a file that needs nothing: no network, no library. Each unit is a register with its sentence, in words. It is run against the numbers that Lean has accepted.

### What it is not

Training with few terms is known: [Gao and others 2025](https://arxiv.org/abs/2511.13653) train transformers with few weights and find circuits that people can read; they tell what is lost, and only begin to use it for dense models. What is ours here is small: that the program begins as the network and loses its terms, the table with the same number of numbers as rival, and the proof for every text. That each sentence is short does not mean that a person understands the whole: **nobody has read it**, and this run does not measure that.

## Results: the four criteria fail

Written after the runs. Nothing of the design was changed.

| Program | Numbers | Test loss | Table with the same numbers | KL to the network | Same next letter as the network, seen; at least | Same effect of one unit, middle |
|---|---|---|---|---|---|---|
| the network | 410,720 | 1.51 | | 0 | | 1 |
| `near` | 6,496 | **2.62** | **2.28** | 1.250 | .479; .465 | **.09** |
| `free` | 6,496 | 2.70 | 2.28 | 1.243 | .457; .444 | .06 |
| `alone` | 6,496 | 2.77 | 2.28 | 1.306 | .444; .430 | 0 |
| `eight` | 15,456 | 2.13 | 2.05 | .796 | .614; .601 | .26 |

"At least" is `Decompile.rate`: 20,000 places drawn one by one, a chance of 1 in 1,000 to be wrong.

1. **It says less than the table**, by .35. It had to say more, by .1.
2. **It is hardly nearer to the network than the one that never saw it**: 4 to 5 %, and 10 % was asked.
3. **Not met, for two reasons.** It needs 5 digits and not 4. And in each of the four programs Lean said yes to 1 of the 8 wrong copies. That one is explained below: Lean said nothing false.
4. **It does not calculate like the network**: .09, and .8 was asked. With 8 terms, .26. So it must not be called a decompilation.

The prediction was wrong in 1, 2 and 3 (we said 1.95 to 2.1 for `near`, and 3 digits), and right in 4.

**The table that never saw the network is nearer to it than the program taken out of it** (KL 1.20 and 1.25; same next letter .46 and .36, in all the letters of whole texts; the table is measured in 60 of the 200 texts). [program_near.py](program_near.py) is the program as text: 446 registers. In 3,000 letters it gives the same as the numbers that Lean accepted (7e-15). Every line can be read, and the whole says little.

### The wrong copy that Lean accepted

It was the same weight in the four programs, one of the last layer. It was changed by 10 units of its last digit, and the answers were still inside what Lean was asked to say. So the sentence was true, and what was wrong was our control: **a copy with another number is not always a wrong program**. The same fault is in the control of [INV-07](../INV-07/README.md).

The right control, made after (`control.py`): a copy is wrong if on real text one of its answers goes farther than .1. Lean said **no to all, 8 of 8 in each of the four programs**, with both limits, and yes to the four right ones. This does not repair criterion 3, that was written before.

## Why it fails (exploratory, on the text to validate)

A sentence can be short in three ways, and none is enough here. The loss of the network in these places is 1.21 in the first and 1.28 in the second and third.

| What is cut | With 3 terms | With 10 | With 30 |
|---|---|---|---|
| Layer 2, always the same terms | 3.37 | 2.89 | 2.31 |
| Layer 2, **other terms in each letter**, the ones that weigh most there | 3.03 | 2.41 | 1.76 |

| Shared words, that are directions and not units (`words.py`) | 32 words | 64 | 128 |
|---|---|---|---|
| Layer 2, each sum with 3 of them | 2.42 | 2.33 | 2.08 |
| Layer 2, each sum with all of them | 1.76 | 1.46 | 1.32 |

- It is not that the terms change with the text: 10 terms chosen for each letter still lose 1.2.
- It is not that we looked at units and not at directions: with 64 good directions and 3 in each sum, it loses 1.05. The words were looked for by one method, from one start, and a better set may exist.
- So in this network the knowledge is **spread in the inside**, in the three ways that were tried.

## What is short: the text, not the inside (exploratory)

At 300 or 400 places of the text to validate we kept the last letters and changed all the past.

| Last letters kept | 4 | 8 | 16 | 32 | 64 | 128 |
|---|---|---|---|---|---|---|
| Same next letter with 8 other real pasts (`depth.py`; it counts a place from the first length that passes) | 55 % | 79 % | 90 % | 96 % | | |
| Same next letter for **every** past, by intervals (`rules.py`) | 0 % | .7 % | 10 % | **54 %** | **89 %** | 99.3 % |

The second row is about every memory of 512 numbers in [-1, 1] that the network could have before those letters, and the network has all its weights and was not changed. The intervals are of 64 bits and are not rounded outward, so it is a calculation and **not a proof in Lean**.

So for this network there are sentences of the kind "after these letters it says `e`, whatever came before", and a machine can find them. They are about the text, that people can read, and not about units. **What is missing is that they are too long:** a rule of 32 letters is used almost once. With real pasts 4 to 8 letters are often enough, so a large part of the length may be of the bound and not of the network. That is a hypothesis; INV-07 found the same for the digits.

## Next question

Not "which units can be read", but **"which letters decide, and can it be proved for all the others?"** A rule keeps some letters and leaves the rest free. The smallest step: at 100 places, the smallest set of letters that proves the answer, with the shared unknowns of INV-07 and not with intervals. It is refuted if the middle rule still needs more than 16 letters. The set of inputs that is enough to prove an answer is known, as *abductive explanations* ([Ignatiev and others 2019](https://arxiv.org/abs/1811.10656)) and for text [La Malfa and others 2021](https://arxiv.org/abs/2105.03640). What would have to be ours: networks with memory, every past of every length, and rules that are used again to make a program. Not designed and not run.

## Files

`short.py` the four trainings, `table.py` the rival, `judge.py` the four criteria, `write.py` the program as text. After the run: `control.py`, `context.py`, `words.py`, `depth.py`, `rules.py`. Numbers in `results/`.
