# INV-01.07 · H4.6: from a network to a program that runs without it. Design

**Status: closed on 2026-12-23** (section 15). Design, revised the same day after an external review of the first version (commit `d3de555`). Development is done (section 7) and the rules were fixed before the evaluation (commit `211f0db`). **Result: X1 and X3 failed, 0 of 50** (section 8). The causes are in section 9. A second attempt is in section 10. **Its evaluation also failed:** Y1 by one network, 55 of 70, and Y2 clearly, 18 of 40; Y3 was met (sections 11 to 13). What the method can tell apart is now stated and proved in [LIMITS_OF_USE](LIMITS_OF_USE.md), which **corrects sections 1 and 9**. Code: `extract.py`, `extract_why.py`.

**Goal.** Go all the way once: network → middle step → program without the network → certificate. Until now half of the network was always inside, and the programs to choose from were written by us.

## 1. A limit found while writing this

**Deduction.** In y = s·a·b, s is 1 or −1, so s² = 1. Whoever knows (a·b, s) also knows (y, s), and the other way round. **The two forget exactly the same inputs.**

So H4 cannot tell "it has multiplied, and the sign is still to be applied" from "y is finished, and it also keeps the sign". What we called **B, multiply first**, only means: *in that layer there is the product up to a known sign, and the sign*. It is right that a and b are already joined. It is not shown that the sign comes later.

In general, **what a layer forgets gives its middle step only up to a change of names that loses nothing.** To go further we must look at how easy each version is to read (step 3 below).

> **Corrected later** ([LIMITS_OF_USE](LIMITS_OF_USE.md), section 4): they forget the same inputs, but H4 does tell them apart when the rest simply reads y, because then it ignores s. The limit remains only for a rest that does strange things with s for values that no input produces.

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

## 8. Result of the evaluation

140 new networks, `extract.json`.

| Criterion | Needed | Result |
|---|---|---|
| **X1:** right middle step and certified program | 40 of 50 | **0. Not met** |
| **X2:** middle steps in the traps | At most 1 of 20 | 0. Met |
| **X3:** more right middle steps than the rival | p < 0.01 | **0 against 30. Not met** |

| Networks (10 each) | Our answer in layer 2 | Rival: right middle step |
|---|---|---|
| (a + b)·c, sum first | No least set, 10 | 10 |
| (a + b)·c, products first | **Finished**, 10 | 0 |
| a·b·c, ab first | No least set, 10 | 0 |
| a·b·c, bc first | No least set, 10 | 10 |
| a² − b², squares | **Finished**, 10 | 10 |
| Traps, 20 | Nothing joined, 20: the right answer | – |

- **The three predictions about X1 and X3 were wrong,** by a lot. What worked in 22 of 22 networks of s·a·b does not work in any of the new functions. The rules were fitted to one function, as section 7 warned.
- **The rival certified a program in the 50.** Its 30 right ways are not seen but guessed: it gives the same answer for the two ways of a function, and it is right in one of them.
- **X2 is met, but it is worth little:** a method that finds nothing also meets it.
- **Narrow, 60, described only:** a middle step in 10 (9 in layer 1, one more in layer 3) and a certified program in 5. The prediction was made on the networks with error at most 0.01, and the evaluation did not store that error: **it cannot be checked**. That is a mistake in the code.
- **Wide, 10:** no middle step proposed.

## 9. Why (diagnosis, after seeing the result)

Two networks of each case, layer 2, `extract_why.json`. There are two different causes.

**Cause 1. Products (30 networks): a defect of the rule.** The right set was there, and rebuilds the layer with an error of 0.13 to 0.16 % of the range. But between 2 and 15 worse sets, with 0.8 to 1 %, also get under the limit of 1 %. As the least set must be known by **all** the others, any one of them can block it. For example, (a + sign(c), a + b·c) blocks (a·b, c).
- In the 6 networks looked at, every blocking set has an error at least 5 times that of the right one.
- So a limit relative to the best set would let the right one through in those 6. This is seen afterwards: it is not a result.

**Cause 2. Sums (20 networks): a limit, and an error of the design.** There, y alone rebuilds the layer, with an error of 0.05 % of the range or less, and a linear map reads y from it exactly.

**Deduction.** If the rest of the network is linear on the values that the layer takes, replacing a layer by the mean of others with the same y gives y. So the layer looks finished, whatever the way. And a layer that keeps u and v so that a linear map can read them **already gives u + v to anyone who reads it**.

> **For a network, adding is not a step. It is part of reading.** A method that looks at what the rest of the network uses cannot see a last step that is a sum.

> **Corrected later** ([LIMITS_OF_USE](LIMITS_OF_USE.md), section 4): this holds only if the layer keeps the parts so that they are read linearly. In general, what hides a step is that the values with the same result lie flat in the layer. A sum can be visible, and a curved step hidden.

- The answer "finished" is therefore not false. What was false is our expected answer: those 20 networks could not be right, and **the highest possible X1 was 30 of 50, below the 40 required**. H4_COST already said that in the last hidden layer everything passes for this reason, and we did not apply it here.
- The products a·c and b·c are still **stored** there. To look at what is stored would tell the two ways apart, but [H4_CURVED](H4_CURVED.md) showed the price: it also sees what is not used.

**What stays**
- For s·a·b, the development result: a program without the network, certified. It is not a general method.
- With these small functions, looking from outside finds the program at once. Opening the network has not yet added anything in an evaluation.

**If it is taken up again:** a limit relative to the best set; "finished" as the right answer when the last step is a sum; store the error of each network; more than one function in development; and new functions and seeds for the evaluation.

## 10. Second attempt: development

**Changes in the rules**
1. **Relative limit.** A set is accepted if its error is at most twice that of the best set, and never above 1 %. A set clearly worse than the best one has lost something that the layer keeps.
2. **The errors of the network do not count.** The limit never goes below the error of the network in its own task. *Why:* in networks made by hand, with an error of 0.7 to 2.6 % that depends on the size of c, the best set was (a·b, c) and not (a·b, sign of c), because it copied even the mistakes. A test found this; the 58 networks below did not. It needs to know that error, so the method now needs some data of the task.
3. **"Finished" is the expected answer when the last step is a sum** (section 9).
4. The error of each network is stored.

**Networks:** the 30 of section 7 and 28 with the functions that failed in section 8, new seeds. `extract2_dev.json`; before change 2, `extract2_dev_first.json`, with the same answers.

| Networks | Expected answer in layer 2 (narrow: in some layer) | Certified program |
|---|---|---|
| With a middle step to find, 34 | 34 | 32 |
| Last step a sum, 8 | 8 "finished" | – |
| Traps, 8 | 8 "nothing joined" | – |
| Wide, 8, nobody knows | "Nothing joined" in the layers 1 to 3 | – |

- The rival names the right middle step in 12 of the 34.
- The 2 without certificate are those of section 7: the network itself is more than 5 % away at some point.
- **One strange proposal:** in the first layer of a network of a·b·c, (a·b, c − sign(a)). Nobody knows what that layer does, but no second half was found, so it gives no program.

**This does not show that the method is good.** The rule was corrected with these same functions. The factor 2 was chosen knowing that the wrong sets had at least 5 times more error.

## 11. Second evaluation, written before running it

**Functions never trained before,** 10 networks each, seeds 7000 to 7009. No network of them has been trained yet; only the formulas have been checked.

| Function | Middle step of layer 2 | Expected answer |
|---|---|---|
| (a − b)·s | a − b, s | That one |
| a·a·b | a², b | That one |
| (a − c)·(b + c) | a − c, b + c | That one |
| a·b·(b + c) | a·b, b + c | That one |
| a·b·(b + c) | a, b·(b + c) | That one |
| a·b·(a − b) | a·b, a − b | That one |
| a·b·(a − b) | a, b·(a − b) | That one |
| (a − b)·s | a·s, −b·s | **Finished** (last step, a sum) |
| a·b + c | a·b, c | **Finished** |
| (a − b)·s | a, b, s | **Nothing joined** |
| a·b·(b + c) | a, b, c | **Nothing joined** |

s is the sign of c. The first seven rows are 70 networks and the last four are 40.

| | Criterion | If not met |
|---|---|---|
| **Y1** | In at least 56 of the 70: right middle step and certified program | **We leave this way.** It would be the second evaluation failed |
| **Y2** | In at most 2 of the 40, a middle step is proposed in layer 2 | The method invents structure |
| **Y3** | More right middle steps than the rival in the 70 (sign test, one-sided, p < 0.01) | Opening the network has added nothing |

**Can they be met?** Yes, and this time it was checked: the seven middle steps can be written in the language, none ends in a sum, and the rival can be right in at most 50 of the 70, because it gives one answer for each function.

**Also reported, without deciding:** in how many of the 40 the answer is exactly the expected one, and the time of both.

**Predictions:** Y1 between 56 and 70, Y2 and Y3 met. The greatest risk is a·b·(a − b) through b·(a − b): given a, two values of b give the same number, and the difference is small near them.

**What it would not show:** the same as in section 5. The networks are still prepared by us, and the functions are so small that the rival finds the program from outside.

## 12. Result of the second evaluation

110 new networks, criteria published before (commit `f44970a`). `extract2.json`.

| Criterion | Needed | Result |
|---|---|---|
| **Y1:** right middle step and certified program | 56 of 70 | **55. Not met** |
| **Y2:** middle steps where none is expected | At most 2 of 40 | **18. Not met** |
| **Y3:** more right middle steps than the rival | p < 0.01 | **Met:** only ours 20, only the rival 5, p = 0.002 |

| Networks (10 each) | Expected answer | Rival: right middle step |
|---|---|---|
| (a − b)·s, difference first | 10 | 10 |
| a·a·b, a² first | **0** | 0 |
| (a − c)·(b + c) | 10 | 10 |
| a·b·(b + c), a·b first | 10 | 0 |
| a·b·(b + c), b·(b + c) first | 10 | 10 |
| a·b·(a − b), a·b first | 10 | 0 |
| a·b·(a − b), b·(a − b) first | **5** | 10 |
| Last step a sum, 20 | 20 "finished" | – |
| Trap (a − b)·s | **0:** it gives (a − b, s) | – |
| Trap a·b·(b + c) | **0:** 8 with a middle step and 2 "no set" | – |

- **55 is not 56.** The criterion is not met, and it is not rounded.
- **Y3 is the first time in an evaluation that opening the network adds something.** In a·b·(b + c) and a·b·(a − b), each prepared in two ways, the method names the right one in 35 of 40 networks. A method that only sees answers gives the same answer for both ways, and can be right in 20.
- When the right middle step was found, the program was always certified: 55 of 55.
- Our prediction of Y2 was wrong. That of Y1 too, by one.

## 13. Why (diagnosis, after seeing the result)

14 networks looked at, layer 2, `extract2_why.json`.

**1. a·a·b and a·b·(a − b): one set on the edge blocks the right one (15 networks failed).** In a·a·b it is (a³, b·sign of a). It says the same as (a², b), but with our tolerance it gives b in 88 % of the inputs, and 90 % is needed. So "all the others must know it" fails by a hair. It is the defect of section 9 in a smaller form: **a single set has a veto.**

**2. Trap a·b·(b + c): a real invention (8 networks).** The layer needs three numbers, and the language only has sets of two. The only one accepted, (a·(b + c), b + sign(c)), has an error of 0.99 to 1 %. With a, b and c the error is 0.24 %. **The limit was relative to the best set, and here the best set was bad.** It was never compared with giving the inputs themselves. 7 of the 8 give no certified program, because it is outside the verifier, and the other one has no second half.

**3. Trap (a − b)·s: our expected answer was wrong (10 networks).** By section 9, adding and subtracting are part of reading. A layer that keeps a, b and s, followed by something that only reads a − b, is for this method the same as one that keeps a − b. The method gave (a − b, s) in the 10, as it had to. **We had written this limit and did not apply it when choosing the traps.** Section 11 says that the criteria had been checked; it was done for Y1 and Y3, not for Y2.
- *It does not save Y2:* without those 10, there are 8 inventions in 30, still too many.

**Found later** ([LIMITS_OF_USE](LIMITS_OF_USE.md), section 7): all the networks were examined with the same sample of inputs, so these failures are not independent of each other. And in the trap a·b·(b + c) "nothing joined" was an impossible answer: the best one was "no set". The verdicts do not change.

## 14. Decision

**Section 11 says: if Y1 is not met, we leave this way. It is not met.** So there is no third correction of the rule followed by another evaluation. Two times a rule has been corrected, and two times the new functions have found another hole.

**What the two evaluations have in common** is not a limit badly chosen. In both, the expected answer was wrong for the same reason: **we do not have a statement of what this method can tell apart and what it cannot.** Without it, neither the traps nor the right answers can be chosen well.

**Proposal** (from an external review, and it is a different work, not a third attempt): first write that statement and prove it, without new networks. What is **stored**, what is **used** and what is **calculated** are three questions, and this method only answers the second. The known pieces are: the sign already applied (section 1), adding as part of reading (section 9), and the proofs of [INVARIANCE](INVARIANCE.md) and [H4_CURVED](H4_CURVED.md). Whether to go on is not decided here.

## 15. Closed

The statement was written and tested in [LIMITS_OF_USE](LIMITS_OF_USE.md). With something stored and not used, in its easiest form, the method adds it to the answer in 9 of 10 networks. The cause is in the way of looking: it gives the rest of the network layers that no input can produce. **Extraction by rebuilding a whole layer is closed.** Its rule is not corrected again.

**What stays**
- In simple networks prepared by us, it names the way used better than a rival that only sees answers (p = 0.002), and the 55 programs with the right middle step were certified.
- The two evaluations not met, as they are.

**What is not closed:** the goal. Methods that look at the units and weights of the rest are outside these proofs. That would be a new line, and it is not decided.
