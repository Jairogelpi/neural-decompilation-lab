# INV-04: a language model of letters, with a limit for every text

Exploratory. Prediction written on 2026-12-28 before the run.

**What.** [text.py](text.py): two quasi-recurrent layers of 256 (Bradbury and others, 2016), about 400,000 numbers, that say the next letter. Text: the source of the Python library, files kept apart for the test. The same network three times: trained as usual, and with the logarithm of its bound in what is trained, with weights .003 and .03. A GRU of about the same size to compare.

**What a bound would mean here.** If each logit of a copy is within `eps` of the network for every stream (`mix`, [Cascade.lean](../../theory/Theory/Cascade.lean)), then on **any** text, of any length, the copy loses at most `2 eps` nats more at each letter than the network. Not a mean on a test: any text, also one written to break it.

**Prediction.** (1) Trained as usual: with 5 digits after the point the bound is useless, over 1. (2) With .03: under .1 with 5 digits, and the test loss at most 5 % worse than the one trained as usual. (3) The loss seen of the copies moves less than a hundredth of what the bound allows. **Refuted** if in both priced networks the bound with 6 digits is over .1, or the loss is over 10 % worse.

## Results

Run on 2026-12-28, 6,000 steps each, files [results/text_*](results/). Losses on the test files, in nats a letter.

| Network | Test loss | Bound with 5 digits | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|
| GRU, 296,544 numbers | **1.428** | no bound | | | |
| Quasi-recurrent, trained as usual | 1.510 | 96 | 96 | 96 | 96 (with 12 digits too) |
| Quasi-recurrent, weight .003 | 1.539 (+1.9 %) | 2.0 | .20 | .020 | .0020 |
| Quasi-recurrent, weight .03 | 1.593 (+5.6 %) | .26 | **.026** | .0026 | |

| Prediction | Result |
|---|---|
| (1) Trained as usual, the bound with 5 digits is over 1 | **Yes**: 96, and more digits do not help. Some gates are so open that one error in the 12th digit is made 10³⁰ times larger |
| (2) Weight .03: under .1 with 5 digits, and the loss at most 5 % worse | **No**, by little in both: .26, and 5.6 % |
| (3) The loss of the copies moves less than a hundredth of what the bound allows | **Yes**: it moves by about 10⁻⁶ nats, and the bound allows .05 |
| Refuted if both priced networks have a bound over .1 with 6 digits, or a loss over 10 % worse | **Not refuted**: .026 with weight .03, and 5.6 % |

**What it means.** A language model of 410,720 numbers, trained with its bound, has a copy with 6 digits after the point whose logits are within .026 of the network on **every** text of every length. So on any text, also one made to break it, the copy loses at most .051 nats a letter more than the network. With the bound, the loss is 5.6 % worse (1.9 % with the smaller weight and 7 digits). The usual network has no such copy at any precision **by this bound**. *Corrected the same day:* it does have one. The fault was of the bound, and with a better one 6 digits are enough, with no loss: [INV-05](../INV-05/README.md). The two layers did not make the bound explode, once it was trained.

**What it does not mean.**
- The copy has 409,481 numbers: it is verified, **not** readable.
- These bounds are made by Python with floats. **The next section checks them with Lean.**
- The GRU is better than all three: 1.428. To have the bound costs 5 to 10 % of loss against it.
- Two layers, one seed, one text.

## Checked by Lean

Added after the run. `qrnncheck` ([QrnnMain.lean](../../theory/QrnnMain.lean), [QrnnCheck.lean](../../theory/Theory/QrnnCheck.lean)) reads the network as it was saved, each number as an exact fraction, and the copy. It checks the bound with fractions, with `e < 2.7182818286`. `Qrnn.sound` ([Qrnn.lean](../../theory/Theory/Qrnn.lean), no `sorry`, usual axioms) proves what a yes means. For **every** text of every length, and after any changes of the memory that keep each pair of numbers within its bound, every logit of the copy is within `eps` of that of the network. [qcert.py](qcert.py) makes the file; Python is not trusted. Trusted: the compiler of Lean, and the reader of the file. The bound of `exp` is coarser than the one of Python, so `eps` is a little larger.

| Network | Digits | `eps` proved | Seen on 300 random letters | Wrong copies accepted | Time |
|---|---:|---:|---:|---:|---:|
| weight .03 | 5 | .353 | .00025 | 0 of 8 | 2.9 s |
| weight .03 | 6 | **.0354** | .000022 | 0 of 8 | 2.9 s |
| weight .03 | 7 | .0035 | .0000023 | 0 of 8 | 2.8 s |
| weight .003 | 6 | .350 | .000021 | 0 of 8 | 2.8 s |
| weight .003 | 7 | .0354 | .0000030 | 0 of 8 | 2.8 s |
| weight .003 | 8 | .0035 | .00000025 | 0 of 8 | 2.8 s |
| trained as usual | 8 | 96 by Python, not asked to Lean. With a better bound, .087 with 6 digits: [INV-05](../INV-05/README.md) | | | |

A wrong copy has one number moved by 1 to 3, and is seen to change a logit by more than `eps`. The model of the network in numpy agrees with torch within 2·10⁻¹⁴.

So: **a language model of 410,720 numbers, with a copy that has 7 digits after the point, is proved by Lean to be within .0035 in every logit for every text**, at 1.9 % more loss than the same network trained without the bound. It takes three seconds.
