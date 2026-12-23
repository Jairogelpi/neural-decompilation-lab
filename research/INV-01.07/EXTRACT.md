# INV-01.07 · H4.6: from a network to a program that runs without it. Design

**Status:** 2026-12-23. Design, revised the same day after an external review of the first version (commit `d3de555`). Development is done (section 7) and **the rules and limits below are now fixed. The evaluation has not been run.** Code: `extract.py`.

**Goal.** Go all the way once: network → middle step → program without the network → certificate. Until now half of the network was always inside, and the programs to choose from were written by us.

## 1. A limit found while writing this

**Deduction.** In y = s·a·b, s is 1 or −1, so s² = 1. Whoever knows (a·b, s) also knows (y, s), and the other way round. **The two forget exactly the same inputs.**

So H4 cannot tell "it has multiplied, and the sign is still to be applied" from "y is finished, and it also keeps the sign". What we called **B, multiply first**, only means: *in that layer there is the product up to a known sign, and the sign*. It is right that a and b are already joined. It is not shown that the sign comes later.

In general, **what a layer forgets gives its middle step only up to a change of names that loses nothing.** To go further we must look at how easy each version is to read (step 3 below).

## 2. What opening the network can add

For functions this small, a search that only sees inputs and outputs finds a right program too, and INV-02 already did it. **So a right program is not a success by itself.** What questions from outside cannot give is **which** of several right programs matches the inside. Two examples, used below:

| Function | One way | Another way |
|---|---|---|
| (a + b)·c | Join a + b, then multiply | a·c and b·c, then add |
| a·b·c | a·b, then c | b·c, then a |

Both ways give the same y. A method that does not open the network can only guess.

## 3. Method

**What "knows less" means.** Set P **knows** set Q if Q can be calculated from P. This is an order: no counting of variables. (a·b, c) knows (a·b, sign of c), and not the other way round, although both have two members. Two sets that know each other say the same.
- *In practice:* Q is estimated from the 20 inputs with the closest P. P knows Q if the error is at most 10 % of the size of Q in at least 90 % of the inputs. A few special points do not count: (a, y) gives s·b everywhere except near a = 0, so both say the same.
- **What the network uses of each input** is measured first: nothing, only its sign, or its value. "All the inputs" means that. Here c counts only by its sign.

For each layer:
1. **Find the middle step.** Try all the sets of one or two short expressions of the inputs (up to two operations among +, −, ×, and sign). Rebuild the layer from them, as in [H4_COST](H4_COST.md), section 2. Keep the set if the error of y on other inputs is at most 1 % of its range.
2. **Choose the least one:** the set that all the others that rebuild the layer know, also those that give back every input. So a set that carries something the network does not use is never chosen.
   - If y alone is enough, the layer is finished and does not count.
   - Sets with y inside are not chosen. If one says the same as the chosen set, the answer carries the mark **"it may be already finished"** (section 1). *In development every middle step found had it*, so it does not tell cases apart: it is a limit of the whole method.
   - If every set gives back all the inputs, nothing has been joined: abstain.
   - If there is no least one, abstain.
3. **Name.** Sets that say the same are all given, with how well a linear map reads each one from the layer. The program uses the shortest. *This reading does not change if the layer is rotated or stretched in any invertible linear way* (a test checks it). It does change with a curved transformation, so it is a clue and not a proof.
4. **Second half.** Search the shortest expression of the middle step, up to three operations, that follows **what the rest of the network does**, not the known y.
5. **Join both** in one program. The network is no longer inside.
6. **Certify** with the verifier of INV-02: the largest distance between program and network over the whole domain, at most 5 % of the range of y. Three answers: certified, counterexample, undetermined. The last one is counted apart.
7. **Check the middle step apart,** because the certificate only covers y. With inputs that were not used to choose it: its error, its largest error, and the error of the best set that does not know it.

**What step 7 does not give.** It says what that layer keeps, not how it was calculated nor what each part does. By section 1 of H4_COST, exchanging the whole layer would add nothing: it always works. In the joined networks there is a better judge, because the middle step is known.

**Rival.** The same operations and the same verifier, but it only sees inputs and outputs. It gives the shortest expression, with up to three operations, and as middle step the two halves of its last operation. It has to name one way without seeing which one is used. Its time is recorded.

## 4. Networks

**Development**, already seen: the 12 joined ones, the 10 where the order holds for all inputs, and 8 wide ones.

**Evaluation**, new seeds:

| Networks | Number | What we know |
|---|---|---|
| Joined, (a + b)·c, each of the two ways | 20 | The middle step of layer 2 |
| Joined, a·b·c, each of the two ways | 20 | The same |
| Joined, a² − b² through a² and b² | 10 | The same |
| **Trap:** joined, a² − b² through a + b and a − b | 10 | Layer 2 keeps a and b: **nothing is joined there** |
| **Trap:** joined, s·a·b through a, b and s | 10 | Layer 2 keeps everything: the same |
| Wide, from zero, s·a·b | 10 | **Unknown structure.** Described, it does not decide |
| Narrow (2 units), from zero, s·a·b | 60 | The same |

**Only layer 2 is judged in the joined networks.** Their other layers were trained freely, and nobody knows what they do.

**Changed after the review:** the wide networks were traps in the first version. That was wrong. We have never seen a middle step in them, but that does not show that there is none, and a finding there could not be called an invention.

## 5. Criteria

| | Criterion | If not met |
|---|---|---|
| **X1** | In at least 40 of the 50 joined networks: the right middle step **and** a certified program | We look at which step breaks it |
| **X2** | At most 1 of the 20 traps gets a middle step in layer 2 | The method invents structure: it cannot be used on networks we do not know |
| **X3** | More right middle steps than the rival in the same 50 networks (sign test on the networks where only one is right, one-sided, p < 0.01) | Opening the network has added nothing |

**Predictions:** the three are met. The rival names the right way in 20 to 30 of the 50, and finds a certified program almost always. In the narrow ones, a full program in 15 to 25 % of those with error at most 0.01.

**What it would not show, even if everything passes**
- That it works on networks nobody has prepared. The joined ones have a clean middle step by construction, and the narrow ones are the easiest that we have.
- That it works with functions outside the list of operations.
- How each half calculates inside.

## 6. What is known

- **MIPS** ([2402.05110](https://arxiv.org/abs/2402.05110)): simplifies a recurrent network, reads its hidden states and gives a program by symbolic regression. The general idea of this design is theirs or earlier.
- **AI Feynman 2.0** ([2006.10782](https://arxiv.org/abs/2006.10782)): finds how a function can be split, from the gradients of a network that has learned it. As we understand it, it studies the function and not the inside, so it does not say which way the network uses.
- The certificate is that of [INV-02](../INV-02/DESIGN.md), with its proof not reviewed by anyone else.

Only abstracts and search summaries were read. **No claim of novelty.** Before any, MIPS and AI Feynman 2.0 must be read in full.

## 7. Development

30 networks, all seen before. Results: `extract_dev.json`; the first attempt, `extract_dev_first.json`.

| Networks | Right middle step | Certified program | Rival: right middle step |
|---|---|---|---|
| 12 joined (layer 2) | 12 | 12 | 4 |
| 10 narrow, from zero | 10 | 8 | 0 |
| 8 wide, from zero | None proposed | – | – |

- **First programs that run without the network, with the middle step that the network keeps.** In 20 of 22, certified over the whole domain.
- **The other 2 are not a failure of the program:** the verifier finds a point where the network is more than 5 % away from s·a·b. The rival gets the same answer.
- **The rival finds the same function in 0.2 seconds,** and ours needs 1 to 5 minutes. It always names the way of A, because that is the first shortest expression. So all that opening the network adds is which way is used. That is the purpose of X3.
- **Wide networks:** in layers 2 and 3 there is almost always "no least set". That means "nothing that this language of pairs can say", not "nothing".

**It took three attempts, corrected with these same 30 networks:**

| Attempt | Joined, right in layer 2 | What was wrong |
|---|---|---|
| 1 | 4 of 12 | "To know c" asked for its value, when only its sign is used. "To know" was a mean error, and a few special points decided it |
| 2 | 12 of 12 | In the wide ones, and in some first layers, it proposed sets such as (a·b, c − sign(a)): two things packed in one number, one of them not used by the network |
| 3 | 12 of 12 | The least set is now compared with all the others, as the definition says |

The limits of acceptance (1 % and 5 %) were not changed. But the rules were made looking at one function, s·a·b, so **these figures do not measure how good the method is**. The evaluation uses other functions.

**The evaluation counts all the networks,** also those that learn badly. Its code has been checked on the formulas, but no network of the new functions has been trained yet.
