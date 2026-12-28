# INV-09: which letters decide what the network says, for every past

2026-12-28. INV-08 showed that the inside of a letter model does not become short in units, in terms that change, or in 64 shared directions. It also showed that a sentence about the **text** can hold for every past: in 89 % of the places the last 64 letters decide the next one, and in 54 % the last 32 (intervals). Those sentences are too long to make a program.

**Question.** At one place of a text, which is the smallest set of letters that decides the next one, whatever the other letters are and whatever came before? And is a long rule a fact of the network, or of our bound?

## A rule

A rule is a list of pairs (how many letters back, which letter) and one answer: *if these letters are there, the network says this next letter*. It is right if it holds for **every text of every length** with those letters in those places: the other letters are any of the 96, and so is all that comes before. A person can read it, and it needs no network to be used.

## Three depths, to know whose fault it is

For the last `n` letters with nothing free inside:

- `real`: the largest `n` for which we **find** a past made of letters that changes the answer. No right rule can be so short.
- `box`: the same with any memory of the box, also those that no text gives. No bound that begins from the box can be so short.
- `proved`: the smallest `n` that our bound proves.

`box` far from `proved`: the fault is of the bound. `real` far from `box`: of the box. `real` near `proved`: it is the network that needs the letters, and then the idea of short rules is wrong for it, and not the method.

## The bound

- The network is the one of INV-08 (`letters_0` of INV-05, 410,720 numbers), not changed.
- The memory before the rule is any of a box: each unit of layer 1 is a mean of values that its 96 x 96 pairs of letters give, and so it is between the least and the largest.
- The errors of layer 1 are **unknowns shared by all the units of layer 2** at all the steps, as in INV-07, with their signs. In layer 1 they are exact: its gates see only two letters.
- Each sigmoid and each tanh is a line and a rest over its whole range; where the interval is better than the line, the interval is taken. A unit of layer 2 only depends on itself and on layer 1, so its rest needs no unknown of its own.
- A free letter: each unit goes to the hull of what the 96 letters (or 96 x 96 pairs) can do, and what the letters do differently is one more unknown for each unit.
- The set is made smaller by taking letters away, first those that cost the least room. It is the smallest that this order finds, and not the smallest that exists: to find that is hard in general.

It is a calculation with 64 bits, with 1e-9 added to each rest. **It is not a proof in Lean.** Lean comes only if the criterion is met: a rule that is too long is not worth a proof.

### Mended on the text to validate, and written before the evaluation

The criterion was not touched. What was seen in 16 places of the text to validate, and what changed:

- With the bound above the middle suffix was 25 letters. The loss was not in the memory: it was in following each unit of layer 2 as a line. **The bound is now seen from the answer** (`dual.py`). The drives of layer 2 are given prices. For any prices, each unit can then be bounded alone and without a line, and what is left is one line in the memory of layer 1. The best prices are looked for by going up. The middle suffix went to 18.
- The least of that line is looked for over **texts** and not over a box: the letters before the rule are tried, all of them, one more only where it matters.
- When a rule is not proved, it is made into its **cases**: the letter before it is each one of the 96, or there is none (`Split`), up to 3 letters. It takes away 1 or 2 letters more, and it is slow: each place has 240 seconds for it, so the length found depends on the time that is given.
- To make letters free in the middle gave almost nothing (one letter in 9 places) and took most of the time. It was taken out: **a rule is now the last letters, all of them.** So `letters` is the length of a suffix, and not the smallest set. How many letters are needed for sure is still measured.

**Second prediction**, after looking at the text to validate: the middle rule has 17 letters (15 to 19), so criterion 1 is near a coin toss, and a little more likely to fail. `real` 8 or 9, `box` 12. 2 and 3 pass. The first prediction stays above.

## Design, written before any run

- The method is made and mended with places of the text **to validate**. Those numbers do not count. Then it is frozen.
- **Evaluation:** 100 places of the text **to test**, with a seed, not looked at before. Rules with letters up to 64 back. A place with no rule counts as infinite.

### Criterion

1. **Short.** The middle number of letters of a rule, over the 100 places, is **16 or less**.
2. **Right.** Each rule is tried with 2,000 texts: its letters stay, the others are drawn by chance or taken from real text, and so is the past. The answer changes in **none**.
3. **It says no to wrong rules.** For each place, one letter at a time is taken away from the rule, and we look for a text that changes the answer. For **no** set with such a text does the bound say yes.

### Measured, with no criterion

The three depths. How often each rule can be used again in two million letters of the text to train, and whether the network says there what the rule says (it has to, always). How many letters of a rule are needed for sure: when they are taken away, a text that changes the answer is found.

### Prediction

`real` 8 to 12 in the middle, `box` 14 to 18, `proved` 20 to 24 (it was 31 with intervals). The free letters inside are few, 2 to 5. So the middle rule has **18 to 20 letters, and 1 fails** by little. 2 and 3 pass. Most rules are used only once.

If 1 fails, what counts is why: `real` says it.

## Can a rule be used again? Written with the evaluation running and before any result of it

A rule of 16 letters that fits one place is a sentence learned by heart, and not a piece of a program. In the places of the text to validate, 1 rule in 7 was used again in two million letters. So a second look, **exploratory and with nothing proved** (`classes.py`): rules that speak of classes of letters (a digit, a quote, any letter) and of three things that a person sees (inside a string, a comment, a bracket). These words are given by us and not found by a machine.

- The network is asked at one million places of the text to train. From 2,400 of them a rule is made wide, letter by letter, while the network still says the same in 100, 95, 80 or 60 % of the places where it fits.
- Two lists with the same number of numbers (6,496, as in INV-08) are judged on 300,000 letters of the text to validate: one with the last n letters only, and one that can also use classes.
- **It is worth going on if** the list with classes says the same next letter as the network in .05 more of the places than the list of letters. If not, classes do not save the idea, and there is nothing to prove.
- *Prediction:* letters .50, classes .54. So it fails by little.

The nearest work is [Anchors](https://doi.org/10.1609/aaai.v32i1.11491) (Ribeiro, Singh and Guestrin 2018): rules that are enough with high probability, and their coverage. This look is that with a list of rules, and would only be ours if the rules were then proved.

## Results

2026-12-28. Written after the runs; nothing above was changed. The code was frozen before ([test.json](results/test.json) keeps its hashes). Four equal machines, 240 seconds for each place.

| 100 places of the text to test | Asked | Second prediction | **Result** |
|---|---|---|---|
| 1. Letters of the middle rule | 16 or less | 17, near a coin toss | **16. Met, exactly at the limit** |
| 2. Rules that fail with 2,000 texts each | 0 | 0 | **0 of 99**, and our search for a text against them found none |
| 3. Wrong rules accepted | 0 | 0 | **0 of 1,171** |

52 of the 100 rules have 16 letters or less; a quarter have 11 or less, and a quarter 28 or more. One place has no rule. `real` is 9 in the middle, and `box` 12. Without cases the middle is 17, and with the older bound 22. The first prediction (18 to 20, fails) was wrong.

**The middle hides two groups.** They were looked at after the run:

| The network says | Places | Letters in the middle | 16 or less | Used again |
|---|---|---|---|---|
| a space, mostly the indentation of a line | 36 | 10 or 11 | 31 | 18 |
| anything else | 64 | **22** | 21 | 6 |

So the criterion is met because of the indentation. For the rest of what the network says it would not be met.

**The rules are not pieces of a program.** In two million letters of the text to train, 75 of the 99 rules are never used, and 16 are used 10 times or more. Of the 14,698 uses, 14,565 are of rules that say a space. Where a rule was used (up to 100 uses looked at for each), the network always said what the rule says.

**Whose fault is the length?** A right rule has to be longer than `real`, so 10 letters in the middle are needed for sure. From `real` to what is proved there are 5 letters in the middle, and for those we do not know if it is the network or our bound.

### Rules with classes

| Numbers in the list | Last letters only | With classes too | Difference |
|---|---|---|---|
| about 1,500 | .572 | .577 | .005 |
| **6,496, that of the criterion** | **.637** | **.642** | **.004, and .05 was asked: fails** |
| about 12,000 (no more rules to add) | .679 | .684 | .005 |

It is how often the list says the same next letter as the network. Only 108 of the 1,663 rules use a class. The prediction was right that it fails, and wrong in the level (.50 and .54).

The first run of this look does not count: the general rules were put first and hid the others, in the two lists (.490 and .493). Now the last rule added speaks first. The criterion was not touched.

**Seen on the way:** 1,649 rules on the last letters say the same next letter as the network in 64 % of the places. The program of INV-08 that was nearest to the network, with as many numbers, was at 46 to 48 %, on another text, so the two are not strictly compared. The list copies answers, and it says nothing about how the network calculates.

## What it means

1. A right sentence about the text exists for almost each place, for every past. It is found by a machine, and it needs no network to be used.
2. Such sentences, one for each place, are not a program: three in four are never used again. To make them shorter one letter at a time does not change that.
3. Classes of letters chosen by us do not help. *Hypothesis:* what is used again is not in the last letters, but in something that the network keeps for long, and that has to be found in it and not given by us.

## Limits

- Numbers of 64 bits with a margin. **Nothing here is proved in Lean.**
- The length depends on the time given to each place, and it is that of a suffix, not of the smallest set.
- One network, and one kind of text (code).
- The groups by answer were made after seeing the results.

## To run it

`python -m pytest tests/test_inv09.py`. [rule.py](rule.py) and [dual.py](dual.py) are the bounds, [attack.py](attack.py) looks for texts against a rule, [run.py](run.py) is the evaluation, [split.py](split.py) the same on several machines, and [classes.py](classes.py) the lists. [look.json](results/look.json) is of the text to validate and does not count.

## Nearest work

**Adapted.** A set of inputs that is enough to prove an answer is known: *abductive explanations*, [Ignatiev and others 2019](https://arxiv.org/abs/1811.10656); for neural networks with a verifier, [VeriX](https://arxiv.org/abs/2212.01051) and [Bassan and Katz 2022](https://arxiv.org/abs/2210.13915); with abstract interpretation as here, [FAME 2026](https://arxiv.org/abs/2603.10661); for text, [La Malfa and others 2021](https://arxiv.org/abs/2105.03640). From their abstracts, all are about inputs of a fixed size. What is different here: a network with memory, every past of every length, and a rule that is used again in other places, as a piece of a program. Not found by us; "not found" is not "new".
