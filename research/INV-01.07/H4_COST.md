# INV-01.07 · H4: is the order really used, and does the cheapest order win?

**Status:** 2026-12-23. **Development**, except section 5, an evaluation written before running it (commit `17e2f58`), and section 6, its result: **not met**. Section 7 is the diagnosis. Follows [H4_WHEN](H4_WHEN.md).

**In short.** The first layers can be replaced by the program, in the 4 networks with an order, and in only 1 of the 19 without one. H4c (the cheapest order wins) failed its first test.

**In the evaluation the replacement works in 16 of 29 networks, not in the 80 % required.** The cause is known: most of the others follow the program for one sign of c only, and H4 did not see it because it uses a median.

**Limit found later:** "multiply first" (B) says too much. Knowing (a·b, s) is the same as knowing (y, s), because s² = 1. So a and b are already joined in that layer, but the sign may have been applied too ([EXTRACT](EXTRACT.md), section 1).

## 1. What "used" can mean when we cut the network at one layer

**Deduction.** If the layer depends only on the variables of the program, h = φ(u, s), and the network is right, then the rest of the network turns φ(u, s) into y. For B, y = u·s. So the rest does the last step of the program **by necessity**.

Three consequences:
- Exchanging the whole layer between two inputs with the same variables always works, for the true program. It would be an empty proof of use.
- The part that can fail is the first one: that the layer depends **only** on those variables. This is what must be tested.
- It says nothing about how each part is done inside. That needs cuts inside the parts.

It is a small remark, close to Sutter et al. ([2507.08802](https://arxiv.org/abs/2507.08802)): with free enough maps, causal abstraction accepts any algorithm. Here the map cannot see what the program has forgotten, and that is what gives it content.

**The old condition ("use" ≤ 0.3) asks for more:** variables stored along straight lines. A layer of 2 units can store them along a curve. It still fails in most of these networks. It is not withdrawn; it measures another thing.

## 2. Test: replace the first layers by the program

1. Calculate the variables of the program from the input, by code.
2. Build the layer from them alone: the mean of the layers of the 20 inputs, out of 100,000, with the closest variables.
3. Let the rest of the network finish, and measure the error of y (which has standard deviation 0.33).

`y` keeps only the final result; it must fail if the calculation is not finished.

| Networks | Error with its program | Error with the best other one |
|---|---|---|
| 12 joined, known order (layer 2) | 0.001 to 0.002 | 0.29 to 0.33 |
| 4 from zero with an order found (that layer) | **0.002, 0.007, 0.050, 0.050** | 0.35, 0.33, 0.76, 0.16 |
| 19 from zero without an order (best program and layer of the first three) | 0.056 to 0.22 | |

So in the 4 networks, the first layers can be exchanged for "multiply a and b, and keep the sign". In two of them almost without loss; in the other two the program is only an approximation.

**The border is not sharp.** One network without an order (3 units, seed 1004) would also pass the rule of section 5, with B in layer 3: 0.056. H4 may be missing some.

**Limits**
- The table from variables to layer is taken from the network. The result is half program and half network: **not independent yet**.
- In the last hidden layer every program passes, because only y is read. It does not count.
- Same information as the first condition of H4, measured in another way: whole ranges and not four changes, and in the error of y.

## 3. H4c, first test

**A family where only A, B or C is cheap is less than it seems.** For y = s·a·b, A and C are the same case with a and b exchanged. A test with both would give a second success for free. And B is at the same time the cheapest and the one that multiplies the two free numbers, so that function cannot tell why it wins.

**Cost, defined:** the number of dimensions of the set of values that the middle step can take (with fine enough precision, the information grows with it). Not the number of variables.

**Design:** always y = 4·a·b·c, three multiplications of the same kind. Only the inputs change:

| Inputs | Middle step (a, b·c) | The other two |
|---|---|---|
| **Cheap bc:** b·c takes only four values | 1 dimension | 2 dimensions |
| **Independent:** each input alone as before, c does not depend on b | 2 | 2 |

H4c predicts: b and c joined first, in the first case and more than in the second.

**Result, 8 networks each**

| Inputs | Second layer | ab first | ac first | bc first | None |
|---|---|---|---|---|---|
| Cheap bc | 2 units | 0 | 0 | **0** | 8 |
| Cheap bc | 3 units | 1 | 0 | **0** | 7 |
| Independent | 2 units | 0 | 0 | 0 | 8 |
| Independent | 3 units | 0 | 0 | 1 | 7 |
| Both | 64 units | 0 | 0 | 0 | 16 |

**The prediction failed: 0 of 16.** The only order found with cheap bc is an expensive one.

**What it does not show:** that H4c is false. Only 2 of 48 networks show any order here, so the test had little to compare. But it has **no support** beyond the function that suggested it.

## 4. Where this leaves H4c

- "Few dimensions" is not enough to predict the order. Hypothesis, not tested: it also matters how hard the step is to calculate. In y = s·a·b, B also gives the network an easy last step: change a sign.
- **Known work:** Jacot ([2209.15055](https://arxiv.org/abs/2209.15055), [2305.19008](https://arxiv.org/abs/2305.19008)) defines the rank of a function by the narrowest middle step through which it can pass, and studies the balance between few dimensions and regularity. The basis of H4c is not new. We read only the abstracts; a full search is pending.
- **We do not go on with narrow layers for their own sake.** The question of the project is to extract from networks already trained. What this line gives it is a set of networks from zero with an order that nobody put there, to test the extraction.

## 5. Evaluation of the replacement, written before running it

**Networks:** the 120 narrow ones of [H4_WHEN](H4_WHEN.md), section 5, trained again with the same seeds. Which ones have an order is already known (29); the replacement has not been measured in them.

**Rule for each network with an order:** in that layer, the error with its program is at most 0.066 (a fifth of the size of y) and at most half of the error with any other program or with y alone.

| Criterion | If met | If not |
|---|---|---|
| The rule holds in at least 80 % of the networks with an order | The order found is a program that can replace the first layers | The four changes of H4 accept networks that the program does not describe: H4 needs a stricter first condition |

**Prediction:** 80 to 95 %. The limits were chosen after seeing the 4 networks of section 2, where all of them pass.

## 6. Result: not met

| Networks | With an order | The program can replace the first layers |
|---|---|---|
| Narrow, 2 units | 18 | 11 |
| Narrow, 3 units | 11 | 5 |
| **Total** | **29** | **16 (55 %)**, and 80 % was required |

- **The criterion and the prediction (80 to 95 %) failed.** The 4 development networks gave a wrong idea.
- As section 5 says, H4 needs a stricter first condition. The limits stay as they were.
- 6 of the 68 networks without an order pass the replacement in some layer.
- Training again with the same seed does not give exactly the same network: one of the 120 crossed the error limit (0.008 and 0.013). The 29 are the same ones.

## 7. Why (diagnosis, after seeing the result)

**The errors are not gradual:** 0.001 in some networks, 0.2 in others, and H4 gives about 0.02 to both. So we looked at each pair of inputs and not at the median.

| Kind | Networks | Replacement works in |
|---|---|---|
| **The program holds everywhere:** at most 5 % of the pairs fail | 10 (9 B, 1 C), all with 2 units | 10 |
| **It holds for one sign of c only:** no pair fails for one sign, 68 to 100 % fail for the other (worst change) | 15, all B | 5 |
| Other: one more almost like the previous ones (6 % and 94 %), and 3 mixed ones (A, C, C) | 4 | 1 |

**In the 15 networks of the second kind, on the good side of c, the replacement error is at most 0.003.** So the program is exact there, and false on the other side.

**Where H4 was wrong.** Its measure is the median over pairs. A program followed in a little more than half of the cases gets a perfect mark. This is a defect of the method, not a limit of the problem.

**Not the cause:** H4 only tries |a| and |b| from 0.3 up. The failures are as common below as above.

**What it changes in earlier results**
- "29 of 98 find an order" (H4_WHEN) is what the registered rule says, and it stays. But in only **10 of 98** the order holds for all inputs. Against 0 of 60, p = 0.007, with a count made after seeing the data.
- "No order" is also in doubt. A network with a different program for each sign may get no order from the median. This includes the wide ones. **Not checked.**
- The 12 joined networks of section 2 are not affected. The other networks where H4 kept a program have not been looked at again pair by pair.

**Hypothesis H4d: a network can have one program for each region of the inputs, and not one for all.** To extract it, regions and programs must be found together.
- *Known:* a ReLU network is made of linear pieces, and programs with branches are nothing new. Not searched whether this has been done for extraction.
- *What supports it:* the 15 networks, with one side exact.
- *What would refute it:* with new networks, that the pairs that fail do not form simple regions, or that the wide networks still show nothing when each sign is looked at alone.
- *Smallest experiment:* the same measure, without a median and for each region; then find the regions without telling them that it is the sign of c.
