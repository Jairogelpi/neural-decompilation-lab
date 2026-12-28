# INV-05: open gates cost nothing

2026-12-28. Sections 1 to 3 were written before anything was trained or compiled; the notes with a date inside them say what was added after. Theory: [Gates.lean](../../theory/Theory/Gates.lean), [Counting.lean](../../theory/Theory/Counting.lean).

## 1. The question

The letter model of [INV-04](../INV-04/TEXT.md), trained as usual, had a bound of 96: useless with any number of digits. We said that the bound has to be trained, and that costs 2 to 6 % of loss. **Is that of the network, or of our bound?**

The old bound has two parts: a gate `f` moves by `δ/4` at most, and an error stays for `1/(1 - f)` steps. Each one is right alone. They are not large **together**: when a sigmoid gate is almost open, it hardly moves.

  `|f - f'| ≤ (1 - f)(exp δ - 1)`

So in `z' = f z + (1 - f) d` the new error is a mean of the old error and of a fixed one, `dd + 2 (exp δ - 1)`, with weights `f` and `1 - f`. A mean is not larger than the largest. **How open the gate is does not appear.**

## 2. What this says

Added after, the same day: all is proved in Lean, no `sorry`, usual axioms. In the first version only names and one step of a proof had to be changed, and no statement.

| | Before | With `convex` |
|---|---|---|
| Gates | under a number `ρ < 1`, and the bound has `1/(1 - ρ)` | any sigmoid |
| Who can be read by a gate | the units before it | all the old memory, its own too: a GRU has this form (`gru`) |
| Rounding of the chip | not there | there, as one number for each unit; only here an open gate costs |
| Network trained as usual | no useful bound | a bound, as good as its weights allow |

For a GRU what is left is the **loop**: the error of each unit comes back through the others. If an error of the memory can come back larger after one step (`loop` in [open.py](open.py) over 1), this proof does not close, with any number of digits.

Two more, that are short:
- `every_copy`: any network with a closed bounded memory that forgets has copies with few digits that are right for every stream, for ever, with **any** training. It says that they exist, and not how many digits.
- `every_windowed`: the same for a network with a window, as a transformer, and there nothing has to be asked.

And one in the other direction: `some_network_is_its_own_program`. For each `n` and each language of programs there is a network with `n` numbers with no program under `n` bits. Of the `2^n` networks of that family, fewer than 1 in 1,024 have one with fewer than `n - 10` bits. **So "open any network and get a short program" is false, and not only unsolved.** A readable program is a property of what was learned.

## 3. The run. Written before

**Networks.** The letter model of INV-04 (410,720 numbers), trained as usual (`price` 0), seeds 0, 1 and 2, with [text.py](../INV-04/text.py) not touched. And its GRU, seed 0.

**What is done.** [open.py](open.py) looks for the fewest digits, from 5 to 12, with a bound of .1 or less in every logit for every text, and `qrnncheck`, compiled from Lean, says yes or no. Eight wrong copies for each network, seen to go beyond the bound.

| | Useful if | Refuted if | Prediction |
|---|---|---|---|
| (a) Digits for a bound of .1, that Lean accepts | 8 or fewer in the 3 seeds | more than 12 in any | 7 or 8 |
| (b) Wrong copies accepted | 0 of 24 | 1 or more: everything is thrown away | 0 |
| (c) The old bound of the same copies | | under 1 in any seed: then there was nothing to solve | over 50 in the 3 |
| (d) Loop of the GRU | | | over 1: this proof does **not** open it. Over 1 also without its gates |

(d) has no criterion: it is to know what is left.

## 4. Results

Run on 2026-12-28 with the files as they were, on one machine of 16 cores, less than half an hour. [results/](results/). The networks themselves (`.pt`) are not in the repository.

| | Asked | Predicted | **Result** |
|---|---|---|---|
| (a) Digits for a bound of .1 that Lean accepts | 8 or fewer in the 3 | 7 or 8 | **6 in the 3**: .087, .089, .089. Better than predicted |
| (b) Wrong copies accepted | 0 of 24 | 0 | **0 of 24** |
| (c) Old bound of the same copies | not under 1 | over 50 | 96, 98.6, 97.3 |
| (d) Loop of the GRU | | over 1, also without its gates | **367, and 29 without its gates**: this proof does not open it |

**Useful, by its own criterion.** Three networks of 410,720 numbers, trained as usual: with 6 digits after the point, every logit is within .09 for every text of every length, checked by the program compiled from Lean in 3 seconds. The old bound of the same copies was 96 or more.

**What it changes.** The bound does not have to be trained, so its cost (1.9 to 5.6 % of loss, [TEXT.md](../INV-04/TEXT.md)) is not needed for a copy.

**What it does not.**
- What is seen on random letters is about .00002: the bound is still some 4,000 times larger.
- The GRU is still better: 1.428 nats a letter, against 1.506 to 1.525.
- In the GRU the gates are not the trouble. Without them the loop is already 29: it is the weights between the units. No finer look at the gates will close it. Something else is needed: only the memories that it can have, or several steps together, as in [BALL.md](../INV-03/BALL.md).
- The copy has as many numbers as the network. **It is verified and nobody can read it.**

## 5. What is not new

A short search on 2026-12-28. "Not found" is not "new".

| Ours | Already known |
|---|---|
| An error in a gated network stays bounded if one inequality of its weights holds | [Bonassi, Farina and Scattolini 2020](https://arxiv.org/abs/2011.06806), Theorem 2, for GRU networks with other inputs. **The nearest.** Its condition has the factor `1/(1 - σ)`, with `σ` the most open that the update gate can be. Here it does not appear, and that is the difference |
| The error of `1 - f` is relative | Plain once it is written: the logarithm of a sigmoid has slope 1 at most. Not found used for this |
| The same for a network with one gate | [De Carli and others 2026](https://arxiv.org/abs/2603.03017), Theorem 2, main text and proof read. There too the gate moves by 1/4 of its input, however open it is |
| Stability of a GRU as a convex combination | [Stipanović and others 2020](https://doi.org/10.1007/s10957-020-01776-w). Only a summary of its abstract was read; the paper is not open. The first idea is the same: a GRU is a mean of two systems. As far as the abstract says, it is used for the stability near the points where the network rests, and not for a copy with other numbers. **To be read before calling `convex` ours** |
| Low precision in the memory of recurrent models | [Li and others 2026](https://arxiv.org/abs/2610.15709), only the abstract read: a method, and as far as the abstract says not a bound for every stream |
| Most networks have no short program | The counting argument of Kolmogorov complexity |
| `every_copy`, `every_windowed` | Compactness and continuity. Nobody would be surprised |

## 6. Limits

**Added the same day:** the checker for LSTM and transformers, and the number of digits, are now made and proved: [INV-06](../INV-06/README.md). In networks trained as usual the digits are too many, but for short windows.

- It is about **copies**. Nothing here makes a program shorter.
- An LSTM is not of the form of `convex`: its two gates do not add up to 1. `every_copy` reaches it if its cell stays bounded.
- For a transformer only the existence is here. A checker needs a bound for each of its operations, and it is not made.
- Bounds of the worst case: what is seen is far smaller.

## 7. To run it

```
python -m pytest tests/test_inv05.py
cd theory && lake build
PROJECT=... research/INV-05/vm.sh
```
