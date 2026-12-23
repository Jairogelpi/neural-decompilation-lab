# INV-02 · Step 3: do B, D and E find the program of K1–K6?

**Status:** 2026-12-23. Sections 1 to 3 were written before running. It is a control, not the evaluation, which is still not approved.

## 1. Methods, as implemented (`search.py`)

All three use the same loop and the same search of expressions, by size: propose the shortest program that fits the points seen so far, look for a point where it fails, add it and repeat.

| | Where the condition comes from | Who looks for the failing point |
|---|---|---|
| **B** | The points where one expression fails | 100,000 random questions. The final program is verified afterwards, only to report it |
| **D** | The same as B | The verifier. Around each counterexample, every input is scanned along a line |
| **E** | The folds of the first layer of the network, read from its weights: −b/w for the input with the largest weight in each unit, and the midpoints between neighbours | The same as D |

The idea of E, taking candidate conditions from the weights of the first layer that reads the inputs, is that of [neural-network-guided synthesis](https://arxiv.org/abs/2103.09414) (sections on extraction read in full on 2026-12-23). There the networks are designed for it and the formulas are over integers.

**Smaller than the language of `DESIGN.md` §4.** Expressions have at most three operations and the constants 0.5, 1 and 2; there is one `if` at most. B and D can propose conjunctions; **E proposes a single threshold**. F2 to F5 need two `if`s, fitted constants, and conjunctions in E.

## 2. What is run

- **K1–K6** at ε = 5 % (0.2) and 1 % (0.04) of the output range, 3 seeds.
- **The five development networks of INV-01.07** at 5 %, 3 seeds. Added because **K1–K6 may all compute the same function**; if so, B and D, which only see answers, face one case and not six. The same run checks it.
- One dedicated core on Modal, at most 120 s per run.
- For E, also the share of its candidate thresholds that fall in the gap −0.2 to 0.2. The gap is 20 % of the range of c, so a threshold drawn at random there works one time in five.

## 3. Reading, fixed now

**Recovered** = certified, with a + b on c > 0 and a·b on c < 0 (compared on points) and a threshold in the gap.

- **Pass:** B, D and E recover the program in K1–K6, in every seed, at 5 %.
- **Fail:** any miss. The cause is diagnosed before deciding whether to stop.
- ε = 1 % and the trained networks are reported and do not decide.
- **Times are descriptive.** This is not a test of Q2.

## 4. Result: pass, but the test was too easy

`results/step3.json`. 153 runs, 0.22 core-hours.

| | B | D | E |
|---|---|---|---|
| K1–K6, ε = 5 %: recovered | 18 of 18 | 18 of 18 | 18 of 18 |
| K1–K6, ε = 1 % | 18 of 18 | 18 of 18 | 18 of 18 |
| Trained networks, ε = 5 % | 15 of 15 | 15 of 15 | 15 of 15 |
| Median time, K1–K6 at 5 % | 0.31 s | 0.23 s | 0.23 s |
| Questions to the network | 100,000 | 500 | 500 |

**What it shows.** By the rule of section 3 the step passes. In the five trained networks the program `if c > t then a + b else a * b` was **discovered, not supplied**, and certified within 5 % over the whole domain. The operations were found among all the expressions of the language, which contains the answer.

**What it does not show**
1. **K1–K6 are one case, not six.** Their outputs differ by at most 9·10⁻¹⁵. B and D cannot tell them apart.
2. **Nothing distinguishes the methods.** The first proposal was right in all 153 runs, so the verifier never returned a counterexample and the loop of D was not exercised.
3. **The weights gave no advantage here.** 500 answers were enough to place the condition. This is the tie that `DESIGN.md` expected in the easy families; it says nothing about F4.
4. E did read useful conditions in the trained networks: 64 to 100 % of its thresholds on c fall in the gap, where chance gives 20 %.

**A fault to fix before measuring times.** K4 and K5 at ε = 1 % take 41 s with all three methods, and almost all of it is verification. The verifier spends a third of its time limit (40 of 120 s) in a light phase that does not finish, and then the second phase solves the case in about one second. Q2 compares times, so this would hide any difference. Changing it means repeating the 1,000 controls. **Fixed the same day: 3 to 4 s, and the controls pass** ([F4_PILOT.md](F4_PILOT.md)).

## 5. Next

1. Done: the order of the phases of the verifier, and its 1,000 controls.
2. Tried: **F4** networks (10 inputs, a rare branch behind k = 2, 4 or 6 thresholds). They do not learn the branch well enough, and D meets it at once, so F4 may not tell D from E either. **E does not get conjunctions until Q2 is reconsidered.**
3. Pilot, one audit, and the evaluation only with explicit approval.
