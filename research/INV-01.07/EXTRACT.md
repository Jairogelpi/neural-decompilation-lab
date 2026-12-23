# INV-01.07 · H4.6: from a network to a program that runs without it. Design

**Status:** 2026-12-23. Design. **Nothing has been programmed or run.** The limits marked (dev) can change during development; they will be fixed and published before the evaluation.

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

1. **Find the middle step.** For each layer, try sets of one or two short expressions of the inputs (up to two operations among +, −, ×, and sign). Rebuild the layer from them, as in [H4_COST](H4_COST.md), section 2. Keep the set if the error of y on new inputs is at most 1 % of its range (dev).
2. **Keep the one that knows the least.** One number before two; a number and a sign before two numbers. Sets that know the same count as one.
   - If the output alone is enough, that layer is finished and does not count.
   - If the set gives back all the inputs, nothing has been joined: **abstain**.
3. **Choose the name.** If several versions know the same, take the one that is easiest to read from the layer with a linear map. If there is no clear difference, all are given.
4. **Second half.** Search the shortest expression of the middle step that follows **what the rest of the network does**, not the known y. Up to three operations.
5. **Join both** in one program. The network is no longer inside.
6. **Certify**, with the verifier of INV-02: the largest distance between program and network over the whole domain, at most 5 % of the range of y. Three answers: certified, counterexample, undetermined. The last one is counted apart.

**The certificate covers what the program gives, not the middle step.** That one is measured on samples.

## 4. Networks

**Development**, already seen: the 12 joined ones, the 10 where the order holds for all inputs, and 8 wide ones.

**Evaluation**, new seeds, new functions except the last two lines:

| Networks | Number | Right answer |
|---|---|---|
| Joined, (a + b)·c, each of the two ways | 20 | Known |
| Joined, a·b·c, each of the two ways | 20 | Known |
| Joined, a² − b² through a² and b² | 10 | Known |
| **Trap:** joined, a² − b² through a + b and a − b | 10 | **Abstain:** that pair gives back a and b |
| **Trap:** wide, from zero, s·a·b | 10 | **Abstain:** no middle step has ever been seen in them |
| Narrow (2 units), from zero, s·a·b | 60 | Not known. Described, it does not decide |

## 5. Criteria

| | Criterion | If not met |
|---|---|---|
| **X1** | In at least 40 of the 50 joined networks: the right middle step **and** a certified program | We look at which step breaks it: finding the middle step, the second half or the certificate |
| **X2** | At most 1 of the 20 traps gets a middle step | The method invents structure: it cannot be used on networks we do not know |

Guessing between the two ways would give about 20 of the first 40.

**Predictions:** both met. In the narrow ones, a full program in 15 to 25 % of those with error at most 0.01.

**What it would not show, even if everything passes**
- That it works on networks nobody has prepared. The joined ones have a clean middle step by construction, and the narrow ones are the easiest that we have.
- That it works with functions outside the list of operations.
- How each half calculates inside.

## 6. What is known

- **MIPS** ([2402.05110](https://arxiv.org/abs/2402.05110)): simplifies a recurrent network, reads its hidden states and gives a program by symbolic regression. The general idea of this design is theirs or earlier.
- **AI Feynman 2.0** ([2006.10782](https://arxiv.org/abs/2006.10782)): finds how a function can be split, from the gradients of a network that has learned it. As we understand it, it studies the function and not the inside, so it does not say which way the network uses.
- The certificate is that of [INV-02](../INV-02/DESIGN.md), with its proof not reviewed by anyone else.

Only abstracts and search summaries were read. **No claim of novelty.** Before any, MIPS and AI Feynman 2.0 must be read in full.
