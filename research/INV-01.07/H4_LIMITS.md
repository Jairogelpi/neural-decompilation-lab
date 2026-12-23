# INV-01.07 · H4: formal definition, limits, and first trained networks

**Status:** 2026-12-23. Sections 1 to 5 are **development**: no criterion was fixed before looking. Section 6 is an evaluation, committed before running; its result is in section 7. Follows [H4](H4.md).

## 1. What "forgotten" means (H4.1)

Let T be the rest of the network after a layer h with n units. Define

$$N_h=\{v\in\mathbb R^n:\;T(u+v)=T(u)\ \text{ for every } u\in\mathbb R^n\}$$

Two inputs are **the same at h**, x ~ x′, if h(x) − h(x′) is in N_h.

- **It is an equivalence relation**, because N_h is closed under sums and changes of sign.
- **N_h is a linear subspace in a ReLU network.** If v is in it, T repeats along that direction. A function made of finitely many straight pieces can only repeat if it is constant there, so every multiple of v is in N_h too.
- **It ignores** coordinates, cancelling pairs and unused units, as in [INVARIANCE.md](INVARIANCE.md).
- **What we measure is a necessary condition.** If x ~ x′, then d(x, x′) = 0. The opposite is not guaranteed: d only looks at 150 points z.

**Forgetting does not have to be permanent.** Being the same at one layer does not imply being the same at the next. A later layer may react to a difference in activations that no input produces. So "order" needs a check in each network: what is forgotten must stay forgotten.

## 2. How much error it stands (H4.2)

Hand-built networks with noise adjusted to give a certain error. 9 per cell; the true program is kept in:

| Error of the network (y has standard deviation 0.33) | base | rotated and redundant |
|---|---|---|
| 0.005 | 9 | 9 |
| 0.01 | 9 | 9 |
| 0.02 | 5 | 7 |
| 0.03 | 5 | 5 |
| 0.05 | 3 | 3 |

No false program is kept in any. **Up to 0.01 it works; from 0.02 it stops deciding.** Trained networks reach 0.001 to 0.004.

## 3. Programs that explain only half (H4.3)

**A second condition: use.** Moving the layer by h(x) − h(x′) must move the output as moving the variables of the program by the same difference. Relative error over 150 × 150 cases, limit 0.3, in the same layer as the first condition. If half of the output was already finished, that half no longer depends on the context, and the program predicts too much.

| Arm, 12 networks each | True kept, first condition | With both | A false one kept, first condition | With both |
|---|---|---|---|---|
| base, both, extra | 36 of 36 | 36 of 36 | 0 | 0 |
| mixture, random | — | — | 0 | 0 |
| **early** | — | — | **9** | **0** |
| folded | 3 | 0 | 0 | 0 |

In the true programs the error is at most 0.05; in `early`, at least 0.69. **Curved redundancy is still not solved**, and this condition makes it stricter.

## 4. Networks trained from zero (first look at H4.4)

30 networks with 2, 3 or 4 hidden layers and 32 to 128 units, all with error ≤ 0.004.

**No program is kept in any of the 30.** Before the last hidden layer, none of the four changes is forgotten: the smallest value for a flip is 0.77, where 1 is two random inputs. The table looks like that of the networks with random layers. `stretch` starts lower, near 0.4, because it changes the input less. **It goes down with depth** in the wide or deep networks, for example 0.37, 0.26, 0.18, and never below 0.17. It is a partial and gradual forgetting that none of our programs describes.

## 5. Is it the method or the networks?

**Positive control: trained weights with a known order.** One part is trained to give the variables of the middle step and another to give the last step. They are joined into one network of 4 layers of 64 units. Then it is trained as a whole for 10,000 steps, as it is or after 10 % of noise in every weight.

| | A | B | C | A false one kept |
|---|---|---|---|---|
| Joined | 4 of 4 | 4 of 4 | 4 of 4 | 0 |
| Trained on | 4 of 4 | 4 of 4 | 4 of 4 | 0 |
| Noise, then trained on | 4 of 4 | 4 of 4 | 3 of 4 | 0 |
| **Same size, from zero** (6 networks) | **no program kept** | | | 0 |

**What can be said**
- H4 works on trained weights when there is an order in stages.
- **Networks of the same size, with the same function and similar error, are different inside**, and H4 sees it. An order that was put there survives more training.
- In the networks trained from zero, none of our four programs describes a layer.

**What cannot be said**
- That they have no mechanism. They may use a program we did not propose, or an order that is not aligned with layers.
- That H4 is not failing there. Curved redundancy makes it refute the truth, and we do not know how much of it a trained network has. In the joined networks the middle step passes through 2 numbers, which may prevent it.

**Hypothesis H4b.** For this function, training from zero does not find stages: the network approximates y by pieces of the input space, and the output only comes together at the end. If so, there is no short program inside to extract, and extraction should look for the pieces or change the training. *Against it:* one function, small networks, one recipe. *What would refute it:* a change of coordinates, linear or not, in which a middle layer of these networks forgets one of the changes and that also predicts interventions on new inputs.

## 6. Evaluation, written before running

**Networks, new seeds (from 3000):** 30 joined and trained on (10 of each order), and 30 of 4 × 64 from zero.

**Method:** both conditions, with limits 0.25 and 0.3, unchanged. In addition, **without programs**: in each layer, the list of changes with d ≤ 0.125; the network is described by the first layer where the list is neither empty nor complete. The expected lists are A {flip_b}, B {flip_ab, stretch}, C {flip_a}.

| Criterion | If met | If not |
|---|---|---|
| At least 28 of 30 joined networks: only the true program is kept | H4 works on trained weights with stages | H4 is refuted for trained networks |
| At least 28 of 30 joined networks: the list without programs is the expected one | The order can be read without proposing it | Only checking proposed programs is possible |
| At least 28 of 30 networks from zero: nothing kept and no layer with a partial list | They have no stages that H4 can see | They have some, and they are described one by one |

**The limit of 0.125** was chosen with the data above. With 0.25, 12 of the 30 networks from zero would give the list {stretch}, which is the partial forgetting of section 4 and not a stage. Between 0.125 and 0.15 the list is the expected one in all the joined networks (36 of 36) and empty in all those from zero. With 0.1 it is right in 35 of 36. The margin is narrow.

**Even if all is met**, the four changes come from knowing the function. Finding them from the network is the next problem (H4.5), and curved redundancy must be solved before saying "this network has no order".

## 7. Result (run after commit `eb719cf`)

`results/h4_trained.json`, 60 new networks, errors of at most 0.0021.

| Criterion | Result | Needed |
|---|---|---|
| Joined: only the true program is kept | **30 of 30** | 28 |
| Joined: the list without programs is the expected one | **30 of 30** | 28 |
| From zero: nothing kept, no partial list | **30 of 30** | 28 |

**The three are met.** 30 of 30 means at least 88 % (95 % interval) for each one.

**Without criterion**
- After 10 % of noise and more training: the true program is kept in 27 of 30, no false one in any, and the list is right in 30 of 30. The three failures miss a limit by little.
- In no network was something forgotten and then seen again in a later layer.

**Strict reading**
1. **H4 separates two kinds of trained networks with the same function, the same size and similar error.** That is the result.
2. **The joined networks are an easy case.** Their middle step passes through two numbers, because we joined them there. More training kept it. It is not an order that training found by itself.
3. **"No stages" means "none that H4 sees".** The networks from zero have small partial forgetting: `stretch` goes down to 0.15, near the limit of 0.125, and the lowest score of a program is 0.45, which is "undecided" and not "refuted".
4. **Curved redundancy is still open.** With it H4 misses a true order, so H4b remains a hypothesis.
5. The list without programs still uses four changes that come from knowing the function.

**Next.** Decide between "there are no stages" and "H4 does not see them": add curved redundancy to the joined networks, where the order is known, find a measure that resists it, and only then look again at the networks from zero.
