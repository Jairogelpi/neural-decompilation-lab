# INV-03 · Why the checker's answers hold in floating point

**Status:** 2026-12-24. A proof on paper of [checker.py](checker.py), by the same author as the code. **The code has not been run yet, nobody else has reviewed this, and no proof assistant has checked it.** The numbers [n] are those of the code. It follows [INV-02's](../INV-02/ROUNDING.md); here the network is recurrent and is taken **as it is run**.

## 1. What is claimed

If `check` answers **accepted**, then for every sequence of inputs in [−1, 1], of any length, the outputs of the network and of the program **as calculated** differ by at most ε at every time, as long as each step of each one makes an error of at most η in each number. The checker also bounds that error for float64 [15], and refuses if it can be over η.

**refuted** means that the *certificate* is false: at one point, calculated in fractions, a condition fails. It does not say that the program is.

**Assumptions.** Float64, rounding to nearest, sums in any order, with or without fused operations; results that underflow may become 0. Matrix products as sums of products. Numbers up to 10¹² and sizes up to 10,000 (checked). Python, numpy and the hardware work as documented. Both runs receive the same numbers as inputs.

**Notation.** u = 2⁻⁵³, γₙ = nu/(1 − nu). A sum of n products, in any order, has an error of at most γₙ times the sum of absolute values, plus the underflow.

## 2. The tools

**[1] `up(v, n)`.** v is an expression of terms ≥ 0, calculated with at most n roundings one after another. Then its exact value is at most v/(1 − u)ⁿ ≤ v(1 + (n + 1)·2u) for n ≤ 10⁹. The largest n is the number of symbols of a form. The limits that `Certificate` checks (1,000 steps, 10,000 units) keep it below 10⁸. The code gives v·(1 + 2(n + 2)u) + 10⁻²⁹⁰. The factor is an exact number of the machine. The product and the sum lose at most two roundings, less than the 2u left over.

*Underflow.* Each product can lose 2⁻¹⁰²² < 2.3·10⁻³⁰⁸, however large its factors are. Each number of a result here adds fewer than 10⁸ products, so the loss is below the 10⁻²⁹⁰ added at each operation. That goes to s, and later operations enlarge it like any other error. The exception is the products of variables of [15], up to four in a row without adding anything between them: there a loss can grow up to about 10⁻²⁷⁰, and so the result of [15] is never given below 10⁻²⁰⁰.

**[2] `gamma(n)`** = (n + 1)u ≥ γₙ if n(n + 1)u ≤ 1, true for n ≤ 10⁵.

**[3] Forms.** A quantity is c + Σ Gⱼeⱼ + t, with |eⱼ| ≤ 1 and |t| ≤ s. **c and G are the stored numbers, taken as exact.** What was lost to calculate them goes to s: an error δ in Gⱼ costs at most |δ|, because |eⱼ| ≤ 1. So errors do not multiply without being seen.

**[4] `linear`.** Exact: (c + Σ Gⱼeⱼ + t)W + b. The part of t costs s|W|. The rounding of cW + b costs γₙ₊₁(|c||W| + |b|), and that of each row GⱼW costs γₙ|Gⱼ||W|. All of it is below γₙ₊₂((|c| + Σ|Gⱼ|)|W| + |b|). If the true matrix is up to `bar` away, it costs the whole size times `bar`.

**[5] `add`.** One rounding for each number: at most u times the result.

**[6] `product`.** (c₁ + g₁ + t₁)(c₂ + g₂ + t₂), with |gᵢ| ≤ Rᵢ. The code keeps c₁c₂ + c₁g₂ + c₂g₁. What is left is at most R₁R₂ + (|c₁| + R₁)s₂ + (|c₂| + R₂)s₁ + s₁s₂. The rounding: γ₂ of what is kept.

**[7] `polynomial`.** Products one by one, and [4].

**[8] `loose`.** t with |t| ≤ s is s·e for some |e| ≤ 1. It is only another name.

**[9] `relu`.** For L in [0, 1], relu(a) − La on [low, high] is between 0 and max(−L·low, (1 − L)·high): it is convex, so the maximum is at an end, and it is not negative. So it is m + m·e if m is at least half of that maximum. **It holds for any L in [0, 1]**, so the rounding of L does not matter. If low ≥ 0, L = 1 and nothing is lost; if high ≤ 0, L = 0. low and high are moved outwards by more than their rounding.

**[10] `inverse`.** X is a calculated inverse and R = I − MX, bounded with [4]. If ρ is the largest sum of a row of |R| and ρ < 1, then M⁻¹ = X(I − R)⁻¹ = X + X·R(I − R)⁻¹. Each number of the last factor is at most ρ/(1 − ρ), so M⁻¹ is at most (sum of the row of |X|)·ρ/(1 − ρ) away. The code asks for ρ < 0.01 and uses 1.02ρ.

**[11] Decimals.** A coefficient is the decimal that Python prints for the stored number. Printing is exact when read back, so the decimal is at most half a step away: u times the number.

## 3. The conditions of claim 10

**[12]** For a part of the inputs, the forms are followed for k steps. After each step the code adds η to s for each number of the memory, the variables and both outputs. That is "with any error of at most η". The memory at the start is E(s) + w·diag(size)·M⁻¹, with |wⱼ| ≤ 1: **exactly** the rests with |(rest·M)ⱼ| ≤ sizeⱼ, by [10]. At the end, the size of (memory − E(s))·M must be at most `size`, and that of the difference of outputs at most ε.

**[13] The search.** A part is thrown away only if all the conditions hold in it. Otherwise it is cut at a number between its two ends, that belongs to both halves: they cover it. When nothing is left, all the inputs are covered. Where to cut is chosen without any guarantee, and needs none. With a NaN a comparison is false, so it never passes.

**[14] The region.** For each cell and each piece of [−1, 1], all the cells touched by the result, with η added, must be in the region. The edges are shared numbers, so there are no gaps. The start, 0, must be in it.

**The start.** The same search, from the first memory and z = 0, for 1, …, k steps.

**In other coordinates** (s = zQ): z = sQ⁻¹ by [10], the program is the one to read, and s after a step is zQ.

By claim 10 ([CHECKER.md](CHECKER.md)) this gives section 1. ∎

**[15] The error of a run.** The memory at any time is E(s) + rest, or the first one, so its size is bounded over the region and the box. The error of (h, x)W + b is at most γₙ₊₃ times its sum of absolute values; relu does not enlarge it; the second product adds its own. For the program, the coefficients cost u, each term at most 4 products, and the sum the number of terms. *This is not a circle.* The bound for step t + 1 needs only that the calculated values of time t are inside, and that comes from steps up to t. So both things advance together, one step at a time.

## 4. Audit on paper, before running

On 2026-12-24, after an outside reading that asked for it, each call was compared with its condition. By the same author, so it does not replace a review.

| Point | What was found |
|---|---|
| Counts given to `up` and `gamma` | Each one is at least the number of roundings of its line |
| Limits | **Gap, repaired:** the proof supposed a limit for n, and the number of steps k had none in the code |
| Underflow | **The argument was wrong, repaired:** it used the size of the factors. What matters is the number of products, except in [15] |
| Inverse | An ill-conditioned matrix gives a large ρ and is refused, not approximated. **Repaired:** it stopped the program with an error; now it is "don't know" |
| Decimals | What is proved is the coefficients of `law`, with all their digits. The short sentences printed in the logs can have fewer, and nothing is claimed of them |

None of the three gaps could change the answer in our networks (k ≤ 2, numbers of ordinary size).

## 5. What we do not know

- If the code does what this says. The tests compare it with fractions, and that is not a proof.
- A run in other formats (32 bits, 8 bits) has a larger η: it needs its own bound in place of [15].
- `cause` and the score are not bounded, on purpose. They choose where to cut.
