# INV-01.07 · What can be recovered from a network without ambiguity?

**Status:** 2026-12-23. Definitions, short proofs and counterexamples. No code and no network. **Not reviewed by anyone else, no claim of novelty.** It continues [LIMITS_OF_USE](LIMITS_OF_USE.md).

**In short**
- With real inputs only, what a network **uses** is always a property of the function, never of the inside.
- What does belong to the inside, and has a clear answer, is **what each layer has already forgotten**.
- This says which inputs are joined and by which layer. It does not name an operation, and it does not say how it is done.
- So "certified factorization" can be a certificate of forgetting. It cannot be the detector of operations that we were looking for.

A layer is H(x), and G is the rest: N(x) = G(H(x)). P(x) is a candidate middle step, such as (a·b, s).

## 1. What does it mean that a network has done a step?

**Definition.** Layer H **is at step P** if two inputs have the same H exactly when they have the same P. It has two halves:

| Half | Condition | One pair of real inputs refutes it |
|---|---|---|
| **Keeps** P | Same H ⇒ same P | Same H, different P |
| **Has forgotten** the rest | Same P ⇒ same H | Same P, different H |

Only the second half is not enough: P = (a, b, c), everything, always passes it.

## 2. What does not change it?

Any one-to-one change of the layer, linear or not, and any one-to-one change of P.

**So an operation cannot be recovered, only a partition of the inputs.** (a·b, s) and (y, s) are the same P, because s² = 1. "It has multiplied" and "it has the answer and also the sign" are two names of the same thing. And a network that gets to a·b with a table and one that multiplies are at the same step.

## 3. What tells it apart from an equivalent one?

**Claim 1. There is no equivalence between "same layer" and "same output" that uses only real layers and what the rest does with them.**
*Proof.* The rest takes H(x) and gives G(H(x)). For real layers that is N(x) and nothing else. So if the rest does not separate two real layers, it is because their outputs are the same. ∎
Looking inside the rest does not help: that is to ask the same question about the next layer.

**Claim 2. The same holds if another real input z arrives later.** Say that x and x′ are equal in use if G(H(x), z) = G(H(x′), z) for every z. If the network computes f, this is f(x, z) = f(x′, z). It speaks of f, and not of the network. ∎
This is the idea of Myhill–Nerode. It gives something useful, the least that must be kept until z arrives, **but every correct network has the same one**.

**Consequence: A, B and C are never told apart by use with real inputs, only by what is forgotten, or by errors.** The three ways out were already tried:

| Way out of claim 1 | Where | What happened |
|---|---|---|
| Layers that no input produces | H4, EXTRACT | Mixed with what the network never learned |
| Errors: N is not exactly f | SHARED_ERRORS | A step without error leaves no trace |
| Looking at the layer and not at the rest | Forgetting | This document |

**Claim 3. Forgetting only grows.** If two inputs are the same in a layer, they are the same in all the later ones (without connections that jump). So each network has a chain, from "all different" to "same output", and it does not depend on coordinates. A, B and C give different chains. ∎

## 4. How can it be certified without inventing layers?

- **To refute:** one pair of real inputs, with exact arithmetic.
- **To certify:** a network with two copies of the first layers, one for x and one for x′, and the bound of the difference. For the changes of sign, x′ is a linear function of x, so the verifier of INV-02 should be able to do it. **Not tried.** For (t·a, b/t) it is not linear, and the verifier does not cover it.
- To compare two runs layer by layer is known: RaVeN (PLDI 2024) and Boetius and Leue ([2306.12495](https://arxiv.org/abs/2306.12495)) verify properties of pairs of inputs. Seen only in search summaries.

## 5. Counterexamples: what breaks it

| Case | What happens |
|---|---|
| Order B, and the layer also keeps a, which nobody uses | "Has forgotten a" is false, and rightly so. But we miss that the calculation is that of B |
| The layer is (a·b, s, a/1000), and the next one multiplies by 1000 | Any test with a margin says "a is forgotten", and it is false. **A margin has no meaning without saying how much the rest can amplify it** |
| The layer is (a·b, s) with an error of 0.1 % | Nothing is exactly the same. Without a margin, the answer is always "it has forgotten nothing" |
| A wide network that keeps everything until the end | The chain has one jump, in the last layer. It is true, and it gives no steps |

**The second and the third are the real problem:** without a margin nothing passes, and with one something false passes. A bound of how much the rest amplifies would repair the second. It has to hold for all layers near the real ones, and those are again layers that no input produces. This time they are only bounded and not interpreted, which is weaker and safer, but it can be too strict. **Open.**

Related: Sutter et al. ([2507.08802](https://arxiv.org/abs/2507.08802), only the abstract seen) prove that, if any map between network and algorithm is allowed, almost any network fits any algorithm. Our definition avoids part of it because it uses only equality, and pays for it: it does not name operations.

## 6. What follows for the objective

| Objective | Does it need the mechanism to be unique? |
|---|---|
| Extract a program automatically | No |
| Independent of the network | No |
| Verified on a domain | No |
| **Causal fidelity** | **Yes, and only one part has a clear answer: what each layer has forgotten** |

**Decision proposed**
1. **Not to build another detector of operations.** Sections 2 and 3 say that the question has no single answer.
2. **To keep forgetting as a possible certificate** to go with a program, not as the way to find it. Before any code, the margin of section 5 has to be solved.
3. **To ask first if a middle step is worth anything for the search:** a function that a direct search does not find, and the right middle step given for free. If the search does not improve even so, there is no reason to extract it.

**What could refute this document:** a measure that uses only real inputs, gives the same answer for all one-to-one changes of the layer, and tells apart two networks with the same chain and the same output. By claims 1 to 3 it would have to look at something that is not here, such as single units or weights.
