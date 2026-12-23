# The objective against the literature, and what could solve our five barriers

**Status:** 2026-12-23. The objective is the one written in `AGENTS.md`: automatic extraction, causal fidelity, independence and verification. One exploratory measurement is new here (section 3). No design was changed and no evaluation was run.

**Depth of reading:** P = parts of the main text, A = abstract or search summary only. About 20 searches. Not finding something is not evidence that it does not exist. Elicit was not available and one search engine reached its free limit.

## 1. Does anyone already meet the four objectives together?

We found nobody. Each pair exists:

| Work | Automatic | Causal | Independent program | Proof over a domain |
|---|---|---|---|---|
| [MIPS](https://arxiv.org/abs/2402.05110), A | Yes | No | Yes, Python | No |
| [Decompiling transformers to RASP](https://arxiv.org/abs/2602.08857), P | Yes | Causal pruning | Yes | Not seen |
| [Symbolic circuit distillation](https://github.com/neelsomani/symbolic-circuit-distillation), P (README) | Yes, from templates | Starts from a pruned circuit | Yes | Of a **surrogate**, on 5–10 tokens |
| [Formal mechanistic interpretability](https://arxiv.org/abs/2602.16823), ICLR 2026, P | Yes | Yes, **for every value in a range of interventions** | No: a circuit, not a program | Yes |
| [Compact proofs](https://arxiv.org/abs/2406.11779), A here; [group operations](https://arxiv.org/abs/2410.07476), P | No: people write the explanation | Partly | An idealised model | Yes, of accuracy |
| **INV-02 today** | Yes, in an easy case | **No** | Yes | Yes, provisional |

## 2. The five barriers

| Barrier | What the literature adds | Consequence |
|---|---|---|
| **1. Knowledge is not in single neurons** | [Weight-sparse transformers](https://arxiv.org/abs/2511.13653), A: networks trained with few weights have circuits about 16 times smaller, at a cost in performance. [Parameter decomposition](https://arxiv.org/abs/2610.20748), P | It may be a property of how we train, not of networks in general. That can be tested |
| **2. Too many interactions** | [Bilinear MLPs](https://arxiv.org/abs/2410.08417), A: interactions read from the weights, without listing them. A [reproduction](https://neurips.cc/virtual/2026/poster/157024), A, confirms the low rank in one of three models | Listing is avoidable when the structure of the network allows it |
| **3. We can create the mechanism we look for** | [Beckers et al.](https://arxiv.org/abs/1906.11583), A, defined the distance between a network and an algorithm by its **worst** intervention. Practice uses the average | See deduction 2 |
| **4. Equivalent is not original** | [Méloux et al.](https://arxiv.org/abs/2502.20914), P: in tiny networks, with **every** mapping tried, several algorithms still align perfectly. Fewer than 2 % of the networks have only one | Stronger tests do not give a unique answer. Looking for "the" program may be the wrong question |
| **5. Proving is expensive** | [CoVeNN](https://hocdot.github.io/assets/papers/duong2025compositional.pdf), P: splitting the network into parts verified about 7 times more problems. [Training for stable ReLUs](https://arxiv.org/abs/1809.03008), A: 4 to 13 times faster | Intermediate steps make proofs shorter, and a mechanism **is** a set of intermediate steps |

## 3. A measurement: can programs with the same output be told apart?

`research/INV-01.07/shares.py`, `results/shares.json`. Exploratory: no criterion was fixed before.

**Idea.** The output of the network is a sum over the units of its last hidden layer. A program whose last step is `part + rest` needs a group of units whose contributions add up to `part`. Instead of trying the 2³² groups, each unit gets a share between 0 and 1. The best shares are found by **one linear program**, and its error is a lower bound for every group. Nothing is learned and no intervention is made.

- **Used:** shares of what each unit really adds to the output.
- **Present:** any linear reading of the layer.
- The value is the smallest possible largest error, on 3,000 points. A large one refutes the program for that layer. **A small one confirms nothing.**

Three programs that compute the same function, and a part that no network uses (a·b while c > 0). Our limit is 0.2.

| | A: `if c: a+b else a*b` | B: `a*b + (…)` | C: `a+b + (…)` | Wrong part |
|---|---|---|---|---|
| **K1, K2, K5, K6**, used | **0.00** | 1.00 | 2.00 | 1.00 |
| **K4**, used | 0.50 | **0.02** | 2.00 | 0.50 |
| **K3** (K1 rotated), used | 0.22 | 0.76 | 2.00 | 0.72 |
| K3, present | 0.00 | 0.50 | 2.00 | 0.50 |
| **5 trained**, used | 0.40–0.51 | 0.74–0.99 | 0.67–1.36 | 0.74–0.99 |
| 5 trained, present | 0.14–0.24 | 0.18–0.24 | 0.13–0.20 | **0.23–0.26** |
| 3 untrained, present | 0.36–0.44 | 0.19–0.28 | 0.17–0.26 | 0.26–0.36 |

**Facts**
1. K1 and K4 have the same output and are told apart, each one towards the way it was built.
2. In the five trained networks the three programs are refuted at 0.2 **for every group of units** of that layer.
3. "Present" hardly discriminates. The wrong part is read almost as well as the right ones, and networks that were never trained give similar values.
4. K3 shows the limit: a rotation hides a true mechanism from the shares.

## 4. Principles and connections

1. **Existence can be fabricated; universality and refutation are much harder to fabricate.** "There is an intervention that works" gave our false "yes" in K5. "No group of units can do it" does not depend on a search that may find an artefact.
2. **Control theory.** What the input can move (reachable) and what the output can see (observable) are different things, as our "present" and "used" are. This is [already applied to networks](https://arxiv.org/abs/2511.12852), P, by local linearisation. The false direction of K5 joins one that is only reachable with one that is only observable.
3. **Decompilers of ordinary software** do not recover "the" source either: many sources give the same binary. They prove a step-by-step correspondence. That is the reasonable standard here.
4. **Partial identification**, from statistics: when the data do not fix one answer, report the set of answers that survive and what they have in common. The [link with sets of equally good models](https://arxiv.org/abs/2601.06730), A, exists. We did not find it applied to extracted programs.

## 5. Deductions

1. **The question has to change from "which program does the network run?" to "which programs are refuted, and what do the survivors share?"** It follows from Méloux et al. and from our own case A, B, C.
2. **The worst case protects from K5.** Let two inputs give the same state in a layer, and let v differ by Δ between them. Any intervention that only uses that state gives the same output for both, and the program asks for two outputs that differ by Δ (if it adds v). So one of them has an error of at least Δ/2, whatever the intervention learned. An average can hide this; a maximum cannot. *Limit:* it needs a layer that loses information. Our five trained networks do not lose it, so there it protects from nothing.
3. **For these trained networks, a step that adds two branches cannot be assigned to units.** It is not that we failed to find the group: it does not exist, for these programs and this layer.

## 6. Hypotheses

| | Hypothesis | Different from what exists | What would refute it | Smallest experiment |
|---|---|---|---|---|
| **H1** | Bounds by linear programming can refute mechanisms, **for all groups at once**, in networks whose mechanism is known but hidden from the analyst | Circuit methods look for a group that works. Here all are excluded. We did not find it published, after **one** search | It refutes the true program, or keeps a false one, in more than 5 % of new hand-built networks | 100 networks with a random mechanism (A, B or C) and random spare units, criterion fixed first |
| **H2** | Barrier 1 depends on training: with few weights, the same task gives networks where one program survives | Sparse circuits are known. Whether a program survives a bound over all groups is not, as far as we saw | In 5 sparse networks with error ≤ 0.2, all programs are still refuted | The 5 seeds of T1, dense against sparse, and the same measurement |
| **H3** | The right intermediate steps make the certificate cheaper, and wrong ones do not. Then the cost of the proof is evidence about the mechanism | Compact proofs do this for accuracy and by hand. Not for programs with the **same** output | In K1 and K4 the right program is not cheaper to certify by steps than the wrong one | K1 and K4, programs A and B, same verifier. In both the wrong steps may simply be false, which would make it a repetition of H1 |

**Order: H1, H2, H3.** H1 is cheap and can fail quickly. H2 decides whether trained networks can be decompiled this way at all.

**Against our own proposal**
- It only covers a last step that is a **sum**, and the last hidden layer. Conditions and products inside the network are out of reach today.
- It depends on units being the natural pieces. K3 shows it fails when they are not.
- K1–K6 were made by us. Separating them may be easy because of how they were made.
- A linear program over shares is a standard tool. If there is a contribution, it is in the use, and its novelty is **not established**.

## 7. How this fits with INV-02

INV-02 gives independence and verification, and says nothing about causes. This would add the missing test: **among the certified programs, which ones are refuted as mechanisms**. The verifier remains a tool, not the goal.

A decompiler would then return: a certified program, the domain, the equivalent programs that were refuted, and those that were not.
