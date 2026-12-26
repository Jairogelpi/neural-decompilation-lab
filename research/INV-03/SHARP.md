# INV-03 · One program, two ways of writing it: to read it and to prove it

**Status:** 2026-12-24. Development, with networks already used in [EXTREMES.md](EXTREMES.md). **Evaluated once on the 56 held networks on 2026-12-25: it works, 32 proved against 19 of the old chain** (section 9). The method was frozen before (section 8). Sections 1 to 5 were written after looking at how near the new programs are (section 3) and before any proof with them. **The 6 networks of *variance 0.6* that had been left in development are proved too** (section 17).

## 1. The problem

In 23 of the 76 networks that were not proved, the true law was. Our search gave a worse program than the network deserved. The search had one rule, "the shortest program within 0.1", for three different things:

- **which terms** the program has;
- **how exact** its numbers are;
- **in which coordinates** it is written. Hidden variables have no coordinates of their own: if a and b do the job, so do a and b + 3a, or b + a², with other coefficients and exactly the same outputs.

## 2. The idea

**Use that freedom twice, and pay nothing for it.**

1. **First exact, then short.** All the terms, fitted to follow the network in whole sequences. Then a term is removed **only if the others, fitted again, follow the network as well as before**. A term that is there because of the coordinates disappears, because the fit moves to other coordinates by itself. A term that calculates something cannot disappear.
2. **Other coordinates for the proof.** The same program is written in the coordinates in which its own steps shrink most. A person reads the first form and the verifier uses the second.
3. **A box that learns from its failures.** Until now it was chosen with points of ordinary runs, and it failed in corners where no run had been. Now it is attacked before the proof, each point that breaks it is kept, and the box is chosen again.

The verifier (the bounds and the search that decides) is not touched.

**What is not ours.** That hidden variables can be changed without changing the output, and that this can make a model shorter: [Stepaniants et al., 2024](https://arxiv.org/abs/2304.04818), who call it model symmetries. To learn from counterexamples: [Abate et al., 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/a922b7121007768f78f770c404415375-Abstract-Conference.html) and many before. [Extract, Audit, Certify](https://doi.org/10.5281/zenodo.22804284) (2026) proves small recurrent networks for every length, with a finite set of inputs and a law given before. **What we have not found:** to use the freedom of the coordinates for two aims in the same network, one form to read and another to prove, with real numbers and a law that nobody gives. It was a short search, not a review. Novelty is **not established**.

## 3. Does the first part work? Looked at before building the rest

63 networks (seeds 200 to 207 and 1200 to 1207), without any proof ([numbers](results/sharp_look.json)). Typical largest distance to the network in 1,000 steps:

| Law | Program before | New program | The true law | Terms: before, new, true |
|---|---|---|---|---|
| variance 0.6 | 0.045 | **0.023** | 0.023 | 9, 9, 8 |
| running product | 0.041 | **0.030** | 0.044 | 6, 6, 6 |
| twice smoothed | 0.072 | **0.0016** | 0.0016 | 6, 6, 6 |
| damped swing | 0.036 | **0.0028** | 0.0028 | 8, **7**, 8 |

**In the 63 the new program is as near to the network as the true law**, that the method never sees. In *damped swing* it is an equal program with one term less than the one that we wrote.

What it does not solve: in *damped swing* the region does not close in any of the 16. That is what the second part is for.

## 4. Criteria

Developed with the 63 networks of above. Then, once, on **the other 56** of EXTREMES.md (seeds 208 to 214 and 1208 to 1214), without changes. They were trained, and proved or not, before; nobody has looked at them with this method. (Added on 2026-12-24: their results with the **old chain** were used, together with the others, in the first count of section 7. The method of this page does not come from there, so this evaluation does not change; the one of section 7 does.)

| | |
|---|---|
| **It works** | On the 56: at least 9 more networks proved than with the old chain (15 points), exact sign test p < 0.05, 0 wrong programs accepted and no proof broken by the attack |
| **It does not** | 3 more or fewer, or one false proof |
| **Not decided** | Anything else |

Each network has one attempt of 6 minutes with 16 cores. The old chain had two.

Also, to know which part does the work: new program with the old proof, and old program with the new proof.

## 5. What it cannot solve

- Networks that leave their law by more than 0.06: 0 of 19 proved, also with the true law. No program of this language will be near them.
- That the number of variables is wrong (*modulated*), wide networks, or rounding.

## 6. Development: promising and NOT finished

**The run stopped halfway: the Modal account reached its spend limit.** 177 of 252 jobs had ended ([log](results/sharp_dev_log.txt)); there is no results file and the attack was not run on them. The 56 held networks have not been touched.

First, a pilot with 8 networks, complete ([results](results/sharp_pilot.json), [attack](results/sharp_pilot_audit.json)): **7 of 8 proved**, 4 with the old chain, and the attack broke none of the 7.

Then the 63. In the 42 that finished with both parts new:

| Law | Finished | Old chain | New |
|---|---|---|---|
| variance 0.6 | 13 of 15 | 3 | **8** |
| running product | 16 of 16 | 15 | **16** |
| twice smoothed | 12 of 16 | 4 | **11** |
| damped swing | 1 of 16 | 0 | 0 |
| **All** | **42 of 63** | **22** | **35** |

13 gains and no loss. A proof takes 17 seconds typically, 114 at most. **0 of 48 wrong programs accepted**: in 45 no box was found and in 3 the region did not close.

**These numbers can change.** What was not finished is not a random part: almost all of *damped swing* is missing, which was the worst law. And the method was built looking at these networks.

**Which part does the work?** In the 35 networks where the three versions finished:

| Old chain | Only the program new | Only the proof new | Both |
|---|---|---|---|
| 19 | 21 | 28 | **30** |

So **the box that learns from its failures gives most of it**, and the more exact program, by itself, little. Section 2 put the program first, and in this it was wrong. What the exact program does give is a better thing to read: networks trained apart give the same formula. For *running product*, in two of the pilot, exactly a′ = 0.5a + x, b′ = 0.5b + a·x, output 0.125b + 0.25a·x.

**What is still not proved** (7 networks): no box is found. Three of them leave their law by more than 0.06, as expected. The other four are *variance*, and we do not know why yet.

**Two things that these numbers do not show** (added after a review, looking again at the code and the log):

- **The second way of writing the program is not tested at all, as far as our records show** (corrected on 2026-12-24; before, this said "almost", and counted two proofs of the pilot for it). The code changes the coordinates only when the region does not close in those to read. In the pilot that never happened: in the 8 networks the program proved is, number by number, the one to read. The two of *damped swing* have regions of 8,696 cells, and the usual grid has 6,400: **what closed them was the finer grid with more room**, that was added at the same time. In the run of the 63 the log does not say which of the two it was. So the 28 of 35 of "only the proof new" come from the box, not from the coordinates. The idea of section 2 that seemed most our own has no evidence.
- **"0 of 48 wrong programs accepted" is weak evidence about the verifier.** None of them reached it: in all, the search of the box gave up before. It shows that the whole chain rejects them. The verifier has to receive them directly, with a box that is not good, as in [WHOLE.md](WHOLE.md).

And about the four of *variance*: their programs are already as near to the network as the true law (0.01 to 0.05), and the old chain did not prove the true law there either. **So a more exact program would not solve them.** What fails is E, the box, or the region.

**Left to do:** the 75 jobs of development, the 4 of *variance*, freeze, and the 56 held networks, once.

## 7. Can we know before the proof which networks will be proved? (design)

**Status:** 2026-12-24. **Design, not approved. No code, nothing run.** Changed the same day, after looking for earlier work and after writing [LIMITS.md](LIMITS.md). It adds a question to the evaluation of section 4 and changes nothing in it: not the method, nor its criteria.

### The question

Two networks can be equally exact and one is proved and the other not. A tool that only tries does not explain why. If something measured **before** the proof tells them apart, we learn what makes a network easy to decompile.

**A reason to expect it** (deduction). Training rewards only the answers in the sequences it sees. It asks nothing of the states of the memory that they never reach. The proof has to cover some of those too. So the error of a network does not decide if it can be proved.

**Hypothesis.** A network is proved when its program explains almost all of its **memory**, not only its output. What it leaves unexplained is the **rest**: memory − E(z), with E and z as in claim 9 ([README.md](README.md)).

### Where it comes from, and what is wrong with that

Looking at proofs already saved, of the old chain ([extremes_proofs.json](results/extremes_proofs.json)). For each pair of networks of the same law, one proved and one not, we ask if the measure is smaller in the proved one. 0.50 is chance.

| Measure | Development networks only (107 pairs) |
|---|---|
| Growth: how slowly the network forgets | 0.46 |
| **Size of the rest** | **0.80** |

We expected the first to matter, and here it says nothing. But this is a clue, not a result:

- The measure was chosen after seeing these data. The pairs share networks, so they are far fewer than 107 independent cases.
- **The first time we counted with all the networks, the 56 held ones included** (0.80 of 428 pairs). So the 56 are **not clean for this question**, although nobody has seen their results with the new method.
- We have not compared it with the distance between network and program, which is the obvious rival.

### What is already known

Searched on 2026-12-24, after writing the first version of this section and before any code. The third column says how much was read: P, the paper in part; A, only the abstract.

| Work | What it says | Read | What it means here |
|---|---|---|---|
| [Gross et al., Compact Proofs](https://arxiv.org/abs/2406.11779) (NeurIPS 2024) | 151 small transformers and 102 ways of proving a bound of their accuracy. Proofs that use less understanding are longer, and a more faithful simplification gives tighter bounds. "Structureless" errors that pile up are the main obstacle | P | **The nearest one. The general idea of this section is theirs:** what is not explained is what makes a proof expensive |
| [Networks of group operations](https://arxiv.org/abs/2410.07476) (ICLR 2025) | 100 networks trained for the same task. The proof built on their explanation gives almost 100 % for about half and 0 % for the others. Looking at those, many do not fit the explanation: without them the mean goes from 50 % to 92 % | P | **Almost our hypothesis, already seen:** with the same task and training, the networks that are not proved are often those that the explanation does not describe. They found it looking at each one after the proof, not with a number before it |
| [Xiao et al.](https://arxiv.org/abs/1809.03008) (2018) | Networks with fewer ReLUs that can be on and off are verified 4 to 13 times faster, with almost the same accuracy | P | Two networks equally good can differ in how hard they are to verify: known. **And it is a rival that we had forgotten** |
| [Kaulen, König and Hoos](https://mlanthology.org/aaai/2025/kaulen2025aaai-dynamic) (AAAI 2025) | Predicts if a verification by parts will end in time, from features of the case and of the search | A | To predict the success of a proof is not new |
| [Guo, Tegmark et al., MIPS](https://arxiv.org/abs/2402.05110) (2024) | Turns recurrent networks into code: 32 of 62 tasks. Two causes of failure: noise and curvature too strong in the hidden state, and tasks with continuous variables | P | The same suspicion, about the extraction. They describe the failures; in what we read they do not predict them |
| [Dave, Kifer and Giles](https://arxiv.org/abs/2402.02627) (2024) | 3,600 recurrent networks turned into automata. The kind of cell and how well it was trained change how stable the extraction is | A | How far extraction depends on the training is already studied, with symbols |
| [Marraffa et al.](https://arxiv.org/abs/2510.13519) (2025) | Reduces trained recurrent networks to one or two variables on a surface that attracts them, and measures the distance to it (*manifold fitting error*) | P | **Our rest is a measure of the same family.** They use it to say how good the reduction is, not to predict a proof |
| [Turner, Dabholkar and Barak](https://proceedings.neurips.cc/paper/2021/hash/d530d454337fb09964237fecb4bea6ce-Abstract.html) (2021), and [a study of 3,400 networks](https://pmc.ncbi.nlm.nih.gov/articles/PMC13151944/) (2025) | Networks trained alike and equally good have different inner dynamics, that show outside the training. Harder tasks and larger networks make the dynamics more alike | P | The fact under "a reason to expect it" is known. They do not relate it to proofs |
| [Girard and Pappas](https://hal.archives-ouvertes.fr/hal-00307020) and those who follow them | A small system follows a large one with a bounded error for every time, if a function of the distance between them does not grow | Only what others say of it | Claim 9 belongs to this family |

**What is left as ours, if it works:** one **number, fixed before the proof**, that tells which of the networks trained for the same law will be proved, tested against rivals, in recurrent networks with real inputs and for every length. That the networks without a proof are often those badly explained was already seen in the work on group operations. **It is a small addition, not a new principle.**

We have not found this exact test. Two rounds: web search, and then open indexes (OpenAlex with ten questions, and the works that cite Compact Proofs and MIPS, by Semantic Scholar). It is **not** a review: titles were read quickly, and few texts in full.

**The second round also touches the whole of INV-03**, not only this section:

| Work | What it does | Read | Difference with ours |
|---|---|---|---|
| [Barkhuizen](https://doi.org/10.5281/zenodo.23972276) (November 2026, not reviewed) | Decides if a recurrent network is a given automaton, for every length. 674 networks, an **independent checker of a few hundred lines** and **bounds of the rounding** | P | Only networks built with a finite set of states, and inputs from a finite list. It says that it does not apply to a network with a continuous state |
| [Brandoit et al.](https://arxiv.org/abs/2609.32447) (September 2026) | The same kind of decision by induction, for every length, also with a finite set of states | Only what others say of it | The same |
| [Extract, Audit, Certify](https://doi.org/10.5281/zenodo.22804284) (September 2026) | Extracts an automaton and proves it with boxes that the network does not leave | A | Inputs from a finite list; two tasks |
| [Interval bounds over unbounded contexts](https://arxiv.org/abs/2611.39810) (November 2026) | When simple bounds are still useful for any length, in other recurrent networks | A | Bounds of the network, not a program |

**So a proof for every length, a small independent checker and bounds of the rounding are not new, not even together.** What we have not found is all of it with **states and inputs that are real numbers**, a network trained without any special design, and equations that nobody gives. There the answer cannot be exact: it is a distance of at most ε. Three of these four works are from the last four months, so this must be looked at again before publishing anything.

**A third round tried to break that last sentence:** eight searches only about states and inputs that are real numbers, and the works that cite [invariants of recurrent networks](https://arxiv.org/abs/2004.02462).

| Work | What it does | Read | What it takes from us |
|---|---|---|---|
| [Balanced reduction of recurrent equilibrium networks](https://arxiv.org/abs/2612.03479) (December 2026) | Makes a trained recurrent network smaller, with real states and inputs, and bounds the error at every time | P | **"A proof for every length with real numbers" is not new either.** What comes out is a smaller network, not equations. It asks for a special kind of network, stable by design, and odd functions such as tanh. The bound is a multiple of the total size of the inputs so far. So (our deduction) with inputs that never stop it does not give a fixed ε at each time |
| [Certified neural approximations](https://arxiv.org/abs/2505.15497) (2025) | Proves how near a network is to known equations, cutting the space in parts, and treats the error as a small push | A | The same tools as ours in the opposite direction: from known equations to a network |
| [Verification through a small hidden space](https://arxiv.org/abs/2512.13593) (2025) | Reduces a system to few variables and guarantees that the reduction contains the true behaviour | A | A small system that stands for a large one, with a guarantee: known. The result is a finite abstraction |
| [Agents with a recurrent network](https://doi.org/10.65109/vnpn5497) (2023) | Verifies ReLU recurrent networks without a limit of time | A | ReLU, real states and every length: known, for properties and not for programs |
| [DiffRNN](https://arxiv.org/abs/2007.10135) (2020) | Certifies that two similar recurrent networks give nearly the same | A | A proof of nearness between two recurrent systems: known |

**What is left standing after the three rounds:** from an ordinary ReLU recurrent network with real states and inputs, to get **equations that nobody gave, that a person can read**, and to prove a fixed distance ε for every length. Each piece is known. **What we have not found is the chain, and the chain is all that we could claim.** Not to find it is weak evidence: the names change from one field to another, and control theory in particular has been looked at very little.

**What the search changed in the design:** a third rival, the units that can be on and off; and one more measure that is only reported. By the work of Marraffa et al., a large rest can have two causes: the memory keeps something of its own, or it is a function of the program that a polynomial of degree 2 does not follow well. The second would be a fault of ours and not of the network. The rest with degree 4 tells them apart.

**Added after reading [Zhang and Xu](https://arxiv.org/abs/2609.23366) in full** ([LIMITS.md](LIMITS.md), section 7). The networks of this test have 2 numbers of memory and laws of 2 variables: **they have no spare memory**. So here the rest is not something that the network keeps apart. It is the error of the state of the program seen in the memory, a relative of the distance. **We now expect that neither candidate will be much better than the distance**, and the criteria stay as they were. If so, the hypothesis would not be answered but wrongly placed: it needs networks with spare memory.

### What is measured

All of it is calculated and **saved before the proof of that network starts**, with random numbers of its own, so that the proof does not change.

| | Definition |
|---|---|
| **Candidate 1: size** | The largest norm of the rest in 2,000 runs of 40 steps, with the program to read and E of degree 2. Smaller means "easier". One number, with nothing to adjust |
| **Candidate 2: effect on the future** | In the same runs, one step of each at random: the largest difference between the outputs of the network from its real memory and from E(z), during 50 futures of 20 steps, the same for all, divided by ε. It does not depend on how the memory is written ([LIMITS.md](LIMITS.md), section 5) |
| Rival 1 | The largest distance between the outputs of network and program in 1,000 steps (`distance`, [whole_eval.py](whole_eval.py)) |
| Rival 2 | Growth, as in [whole.py](whole.py) |
| Rival 3 | How many hidden units are on in some step and off in another, in the same runs as the candidates |
| Only reported | The rest with E of degree 4; the rest divided by the size of the memory; the same counts comparing only networks with the same training |

A linear change of the coordinates of the program does not change the rest, because E can absorb it. So it does not matter in which ones the proof is made.

**What is predicted:** proved or not, by the new method, in its only attempt. No proof for lack of time or of a region counts as not proved. A network for which a measure cannot be calculated counts as the most difficult one for that measure.

**Score:** the fraction of pairs in the right order, **always inside the same law**, a tie counting one half. Without that, it would be enough to know which laws are easy.

### Order

1. **Development networks**, when their run is finished. **The candidate with the best score there becomes the prediction, and the only one tested on the 56**; the other is only reported. If they differ by less than 0.02, the effect. The effect, as an idea, is refuted if in development it does not order better than the size and the distance. If the prediction is below 0.65 there, the hypothesis is dropped and the 56 are not used for it. The definitions are **not** changed to rescue it.
2. **The 56**, in the same single run of section 4.
3. Only if it passes: networks trained for this. It needs its own design and approval.

### Criteria on the 56

| Verdict | Condition |
|---|---|
| **Worth a clean test** | At least 0.70, p < 0.05, and at least 0.10 better than each of the three rivals |
| **Refuted here**, for networks without spare memory | At most 0.55, or not better than one of the rivals |
| **Not decided** | Anything else, or fewer than 40 pairs |

p: the labels "proved" are shuffled 100,000 times inside each law, and we count how often the score is as high. It treats networks, not pairs, as the cases.

**No result on the 56 can confirm the hypothesis**, because they helped to suggest it. That favours it, so if it fails even there, the failure does count.

**The likely problem is that there are too few pairs.** The better the method, the fewer networks are left without a proof: in development *running product* had none. With the proportions seen until now we expect some 60 pairs, almost all of *variance* and *twice smoothed*. It is possible that it ends in "not decided".

### What would make a success worth less

- **Part of it is expected.** The box has to contain the rest, so a larger rest gives a larger box and a more difficult proof. What is not given in advance is that this, and not the distance, the forgetting or the units that switch, is what separates trained networks.
- **The rest is not a property of the function.** The same network can be written with its memory multiplied by any invertible matrix, and the rest changes. It can only compare networks trained in the same way. Candidate 2 was added for this, before measuring it in any network. The clue of 0.80 is only of candidate 1.
- **It predicts the proof, not the extraction.** It needs the program.
- It does not say how the hidden units share the calculation. A small rest says that the memory **is** the state of the program, almost entirely.
- Four laws, small networks. Novelty is **not established**, and the general idea is not ours (see "What is already known").

### Cost

Rest and growth are already calculated in each proof, or nearly. The effect is some 4 million steps of the network, all of them in blocks. The distance is 1,500 runs of 1,000 steps for each network, on one core. We have not measured its time; we expect it to be small beside the proofs, and it will be measured in development first.

## 8. The evaluation of section 4, ready to run (2026-12-25)

**Status:** run on 2026-12-25; the results are in section 9. What follows was written before. The method, the networks and the criteria of section 4 do not change. What changes is the machine: Modal is stopped by its spend limit, and this runs on one machine of 8 cores that lasts one hour at most ([vm.sh](../INV-02/vm.sh)).

| | Before | Now |
|---|---|---|
| Cores and time for each proof | 16 and 360 s | **4 and 1,440 s**: the same work. Two proofs at a time |
| If it is cut | Everything is lost | Each result is saved as it ends, and the next run goes on from there. A job that is cut is run again, and does not count as a failure |
| Order | By network | First what decides (both parts new, and the wrong programs), then the two versions that say which part does the work |
| Wrong programs | They go through the whole chain, and none reached the verifier | Also **straight to the verifier**, with the map and the box of each finished proof. We say how many reached it |
| Verdict | By hand | Calculated ([sharp.py](sharp.py), `summary`), with a test of each border |

The end of `certify`, that decides, is now a function apart, `decide`, so that the wrong programs use the same one. With the box of a saved proof (*running product* 1204) it gives the same answer with the same 255,209 regions.

**Order**

1. `tests sharp_dev`, until none is left: the 75 jobs of section 6 that were not run, almost all of *damped swing*. Then `sharp_dev_audit`.
2. **Look at them and decide, in writing here, if anything changes. After that the method is frozen.** If it changes, the development is run again before going on.
3. `sharp_held`, until none is left: 56 networks, 224 jobs. Then `sharp_held_audit`, that gives the verdict. **Between the parts of this step nothing is changed**, whatever is seen.

The question of section 7 has to choose its candidate with the development networks. If we want to ask it, that choice goes in step 2, before step 3. It needs no change in the proofs: its measures come from the networks and the programs that are saved.

**Something that the comparison does not say.** The old chain ran on another machine, with two attempts of 360 s with 16 cores for each network. The new one has one attempt with the same work as one of those. That goes against the new chain and not for it.

**Cost.** In the log of the first run the time is explained by two things: some 1.7 s for each turn of the box, on one core, and some 250 seconds of one core for each million regions. With that:

| Step | Machines of one hour, about |
|---|---|
| Development and its attack | 2 or 3 |
| The 56 networks | 3 or 4 |
| Their attack, wrong programs and verdict | 1 |
| **All** | **6 to 8** |

*Damped swing* is what we know least: it has the largest regions and only 11 of its 64 jobs ended the first time. If many of its proofs use all their time, it can be more.

### Step 1, done, and the decision of step 2 (2026-12-25, written before running any of the 56)

Development, 63 networks, one attempt each. In brackets, the attempts made:

| Law | Old chain | **Both parts new** | New proof only | New program only | Wrong accepted |
|---|---|---|---|---|---|
| *running product* | 15 (16) | **16 (16)** | 16 (16) | 9 (16) | 0 |
| *twice smoothed* | 4 (16) | **14 (16)** | 14 (16) | 11 (14) | 0 |
| *variance 0.6* | 4 (15) | **9 (15)** | 7 (15) | 5 (15) | 0 |
| *damped swing* | 1 (16) | **8 (16)** | 9 (16) | 0 (3) | 0 |
| **All** | **24 (63)** | **47 (63)** | 46 (63) | not finished | **0** |

- 23 networks won and none lost. These are the networks used to build the method, so **this is not the evaluation**.
- **Almost all of the gain is of the new proof.** The more exact program adds one network net (3 won, 2 lost).
- Attack: 12 proofs tried, none broken; largest error in runs 0.037. **The other 35 could not be attacked**: they come from the first run, that saved only its log.
- Wrong programs in the whole chain: 62, and one more that was too near the network to count as wrong. Straight to the verifier: 12, none accepted. 9 were rejected by the verifier with a counterexample, and 3 before it.
- 15 jobs were **not run**, all of "new program only" (2 of *twice smoothed*, 13 of *damped swing*). They do not affect the decision.
- In the 15 networks of *damped swing* run today, the rest separates: below 0.1, 8 proved of 9; above 1.7, 0 of 6. In the other laws this is not seen.

**Decision: nothing changes. The method is frozen as it is, with both parts new, and the criteria are those of section 4.** The new proof alone would be simpler, but the criteria were written for both parts, and 47 against 46 is no reason to change.

**The machine changes, to end sooner:** one of 32 cores (c2d-highcpu-32) and eight proofs at a time, in place of one of 8 cores and two. Each proof still has 4 cores and 1,440 s. A core of this machine can be somewhat faster or slower than the ones of before; it was not measured.

**Section 7:** the prediction is candidate 1, the size of the rest, that each job saves. It is chosen **without having measured candidate 2 nor the rivals in development**, that section 7 asked for. So it is not the test that was designed there, and whatever comes out is only a clue.

## 9. Result on the 56 held networks (2026-12-25)

Run once, with the method frozen in section 8, on one machine of 32 cores, in some 85 minutes with its attack. Data: [sharp_held.json](results/sharp_held.json) and [sharp_held_audit.json](results/sharp_held_audit.json).

**Verdict by the criteria of section 4: it works.**

| Criterion | Needed | Result |
|---|---|---|
| Networks more than the old chain | 9 | **13** (32 against 19: 14 won, 1 lost) |
| Exact sign test | p < 0.05 | **p = 0.0005** |
| Wrong programs accepted | 0 | **0 of 55** (one more was too near the network to count as wrong) |
| Proofs broken by the attack | 0 | **0 of 32**; largest error in runs 0.055, with a limit of 0.15 |

Also, straight to the verifier: 32 changed programs, of which 28 were wrong and 4 still near the network. **None of the 28 was accepted**, and 26 reached the verifier. The nearest was at 0.152 of its network.

| Law, 14 networks each | Old chain | **Both parts new** | New proof only | New program only |
|---|---|---|---|---|
| *running product* | 11 | **13** | 13 | 8 |
| *twice smoothed* | 6 | **10** | 10 | 6 |
| *variance 0.6* | 1 | **5** | 4 | 3 |
| *damped swing* | 1 | **4** | 4 | 2 |
| **All** | **19** | **32** | **31** | **19** |

- **The gain is of the new proof.** Alone it proves 31. The more exact program alone proves 19, as many as the old chain.
- **It is lower than in development**: 57% against 75%. Part of the advantage there came from building the method with those networks.
- The network that was lost, *twice smoothed* 1209, ended without time and with 1.6% of the work done. The new proof with the old program does prove it.

### Why the other 24 are not proved

| Reason | Networks |
|---|---|
| No box found: the search ends before the verifier | 20 (10 of *damped swing*, 7 of *variance*, 2 of *twice smoothed*, 1 of *running product*) |
| No time left | 3 |
| A counterexample of the induction, that blames the box and not the program | 1 |

More cores could help 3 at most.

### The rest: a clue, not a test

By section 8 this is not the test designed in section 7: neither candidate 2 nor the rivals were measured.

- Inside each law, the rest puts 77% of 138 pairs in the right order (p = 0.0025, 10,000 shuffles).
- In *damped swing* it separates without overlap: the 4 proved have 0.11 or less, and the 10 not proved 2.02 or more. The two of *twice smoothed* without a box are also above 2.
- In *variance 0.6* the two groups are mixed, so something else decides there.

**Open question.** Those networks answer well, but their memory is far from any polynomial of degree 2 of the state of the program. Either they calculate in another way, or the map is too simple. This run does not tell them apart. **(Answered in section 10: neither. In the development networks it is only the start. And section 11: 8 of the 10 of *damped swing* do not answer well in extreme sequences, so they could not be proved.)**

### What this does not say

- Networks with 2 numbers of memory, laws of 2 variables that we chose, programs that are polynomials of degree 2, and the inputs of the domain of the proofs. Nothing about larger networks nor about spare memory.
- A network without a proof is not a wrong program.
- The 56 are now used: they cannot evaluate a later version of the method.

## 10. Why is the memory of some networks far from the program?

**Design, written on 2026-12-25 before running it** ([map_why.py](map_why.py)). The 63 development networks; the question is about the 7 of *damped swing* without a box. The 56 are not used.

**Seen before writing this, in data already saved:** those 7 are also the worst trained. Their training error is 0.0012 or more, and that of the other 9 is 0.0002 or less. So the rest may be only a sign of a network that did not finish learning.

| Test | What it tells |
|---|---|
| **Maps:** degree 2, 4 and 8, and a plane through the 16 nearest points, that supposes no shape. Half of the runs to fit, the other half to measure | If a richer map follows the memory |
| **Two ways:** two different pasts, with the last two inputs of the second chosen so that the program ends in exactly the same state. Only in the two linear laws | If the memory is a function of that state at all. Any map is wrong by half of the difference in one of the two |

The state is that of the **true law**, so that how exact our program is does not matter. It is repeated with the program that was read, where it was saved.

| Answer for the 7 | Condition, in at least 5 of them |
|---|---|
| **The map was too simple** | The 99% of the rest with the nearest points is less than a quarter of the one with degree 2, and the 99% of the two ways is below 0.1 |
| **The memory is not a function of the state** | The 99% of the two ways is above 0.5 |
| **Mixed** | Anything else |

Control: in the 9 others both should be near 0. A test with an artificial memory, folded in one case and with a number of its own in the other, tells them apart.

### Result (2026-12-25)

Data: [map_why.json](results/map_why.json). In the 7 networks, with the true law:

| | The 7 without a box | The other 9 |
|---|---|---|
| 99% of the rest, degree 2 | 1.70 to 2.70 | 0.02 or less |
| The same, nearest points | 0.03 or less | 0.01 or less |
| 99% of the two ways | **0.05 or less** | 0.01 or less |

**By the letter of the criteria the answer is "the map was too simple". It is the wrong reading, and the criteria had a hole:** they did not separate the first state from the others. In the 7, the part of the states with a large rest is 0.024, that is exactly 1 of 41: **the start and nothing else**.

| Largest rest of the 7, by step (degree 2) | |
|---|---|
| At the start | 1.70 to 2.70 |
| After one input | **0.10 to 0.17** |

- **Fact.** These networks start from a state that is far from the one they use later when the program is at the same point (z = 0). With the first input they are already near the map. The same happens in *twice smoothed* 207, the other network of development with a rest above 1.
- **Fact.** Fitting E without the start, the largest rest falls to 0.10 to 0.25 in four of the 7. In 203, 207 and 204 it stays at 0.40, 0.67 and 1.17, in a few states. This second calculation was made after seeing the first.
- **Correction of section 9.** It said that the memory of those networks is far from any polynomial of degree 2. **That is not so**: only their start is.
- The two causes proposed there were both wrong. Our own condition asks that the box contain the start, so the box has to be some 15 times larger than what the rest of the run needs.

**Deduction: that condition is not needed.** The proof already checks steps 1 to k from the start, one by one, and that they end inside the box. The induction goes from step t to step t + k. So every step from 1 on is covered, and the start itself can be outside.

**Hypothesis, not tested:** without that condition, and with E fitted from the first input on, some of these networks are proved. It would touch 8 networks of development. In the 56, 12 of the 24 not proved also have a rest above 2, but whether it is only in their start has not been looked at.

**Not explained:** why these are also the worst trained networks.

## 11. The proof with the start out of the box

**Design, written on 2026-12-25 before running it.** Development, with the 8 networks of section 10 whose start is far from the map: 7 of *damped swing* and *twice smoothed* 207. None of them was proved with the frozen method. This is a variant (`free` in [sharp.py](sharp.py)); the method evaluated in section 9 does not change.

**What changes**

1. E is fitted, and the box looked for, with the states after the first input.
2. The verifier does not ask that the start be in the box. The search asks instead that the states after inputs 1 to k be in it.

**Why it is still a proof** (deduction). Let I(t) be: after t inputs the memory is in the box around E(z), and the output is within ε. The verifier shows I(1), ..., I(k) from the real start, for all the inputs. It also shows that I(t) gives I(t + k), for every state in the box. So I(t) holds for all t ≥ 1, and there is no output before the first input. The start appears only in the first part.

**What could go wrong, and its control.** If the start is not looked at, a network that begins badly could pass. So each proof is repeated with the start of the network moved until its first outputs are wrong by more than ε. All must be rejected.

| Verdict | Condition |
|---|---|
| **The condition was the obstacle** | At least 4 of the 8 proved, and nothing false accepted |
| **It was not** | 1 or none, or anything false accepted |
| **In part** | 2 or 3 |

False: a wrong program (whole chain or straight to the verifier) or a bad start accepted, or a proof broken by the attack.

**Prediction:** 4 to 6. The ones in doubt are 203, 204 and 207 of *damped swing*, that have other strange states. Whatever comes out, it says nothing about new networks: for that, others have to be trained.

### Result (2026-12-25)

**Verdict: it was not. 0 of the 8 proved** ([sharp_free.json](results/sharp_free.json)), and the prediction (4 to 6) was wrong. The search of the box ends as before: the largest condition at points goes from 3.5 to 7.5 with the start inside, and from 3.6 to 9.3 with the start outside, in the 6 networks of *damped swing* where we have both. The 8 wrong programs were not accepted either, but they stopped at the same place, so they say little. The attack and the bad starts had no proof to work on.

The variant is still a valid proof and stays in the code, but **nothing shows that it helps**.

### What was really happening (looked at after this failure, not planned)

**In most of these networks the proof does not exist: they are wrong.** In a law whose state is linear, the inputs that take the state furthest in a direction are known. We give those to the network, and from the worst ones we climb ([extreme_runs.py](extreme_runs.py), [extreme_runs.json](results/extreme_runs.json)). A sequence that separates the network from **its own program** by more than 0.15 is a refutation: no method can prove that pair.

| *Damped swing* | Networks | Proved | **Refuted by a real sequence** | Not decided |
|---|---|---|---|---|
| Development | 16 | 8 | **6** | 2 (201 without time; 1202 reaches 0.1498) |
| The 56 | 14 | 4 | **8** | 2 (1210 and 1212, that reach 0.13) |

- **Fact.** The 14 refuted networks reach between 0.153 and 0.452. No proved network of the two laws goes over 0.023.
- **Fact.** So 8 of the 24 held networks without a proof **could not have one**. The method was right not to give it.
- **Correction of sections 9 and 10.** They said that these networks answer well. That was so in the sequences that we had tried, not in all.
- **The rest and the far start were signs, not causes.** They go together with networks that learned worse, and section 10 took one for the obstacle.
- In the 3 networks of *twice smoothed* without a box (207, 210, 1210) the largest found is 0.079. The method does fail there, or the search of sequences does. *Variance* and *running product* are not looked at: their state is not linear and this search does not serve.

**This does not change the verdict of section 9**, whose criteria counted proved networks, nor its numbers. It was seen after, and with the 56 already used.

**What we take from it.** "Not proved" mixed two answers that are opposite: *the network does not follow the program* and *we do not know*. A tool has to give three: **proved, refuted with a sequence that anyone can run, or not decided**. That is claim 22 of [LOOP.md](LOOP.md). We had it written and did not use it before looking for causes in the memory.

## 12. Three answers: proved, refuted or not decided

**Design, written on 2026-12-25 before running it** (`search` in [extreme_runs.py](extreme_runs.py)). All the networks, 63 and 56, each against the program read from it. For the 42 networks whose program is only in a log, it is read again; it has to be the same.

**The search** knows nothing of the law. Six times: the worst 30 of 4,000 sequences of 60 inputs (at random, with changes of sign, constant, waves), and 250 rounds of changing some inputs and keeping what is worse. Before writing this it was tried on 3 networks. In the 2 of *damped swing* it gave the same as the search that knows the law (0.1529 and 0.1988).

**Checks**

| | What has to happen |
|---|---|
| The search is good enough | It finds the 14 refutations of section 11 |
| The proofs hold | **No proved network is refuted.** One would be a false proof, and it would cancel the verdict of section 9. It is also the first attack on the 35 proofs of development that had none |

**What is asked:** of the 24 held networks not proved, how many are wrong and how many we do not know. In *variance 0.6* there are 9, and nothing was looked at. **Prediction:** 3 to 6 of those 9 are refuted, and at most 1 of the 5 of the other two laws.

"Not decided" does not mean that the network is right. The search can miss.

### Result (2026-12-25)

Data: [refute.json](results/refute.json), with the sequence of each network. The 119 programs are the same as before.

**Both checks pass.** The search finds the 14 refutations known, and in no network it is more than 0.005 below the search that knows the law. **None of the 79 proved networks is refuted**: the largest error found in them is 0.064, with a limit of 0.15. That includes the 35 proofs of development that had not been attacked. (This attacks what they claim, not their boxes, that were not saved.)

| | Networks | Proved | Refuted | Not decided |
|---|---|---|---|---|
| *running product* | 14 | 13 | 0 | 1 |
| *twice smoothed* | 14 | 10 | 0 | 4 |
| *variance 0.6* | 14 | 5 | 0 | **9** |
| *damped swing* | 14 | 4 | **8** | 2 |
| **The 56 held** | **56** | **32** | **8** | **16** |
| Development | 63 | 47 | 6 | 10 |

- **The prediction was wrong.** We expected 3 to 6 refuted in *variance 0.6*, and there is none. The largest error found in the 9 is 0.083, and in the 9 of development and 5 held that are proved it is 0.064. For the other two laws it was right: none refuted.
- **So the two laws with most failures fail for opposite reasons.** In *damped swing* most networks are wrong. In *variance 0.6* we see nothing wrong in the networks: **there it is our proof that does not reach.** 7 of the 9 held have no box, 1 ended without time and 1 with a counterexample of the induction.
- Of the 26 not decided in all, 3 are of *damped swing* and very near the limit (0.132, 0.133 and 0.150). They can be wrong with a sequence that we did not find.
- Of the 48 held networks that are not refuted, 32 are proved. This count was made after seeing the results; the figure of the evaluation is still 32 of 56.

**Next question:** why there is no box in *variance 0.6*, with the 6 networks of development.

## 13. Why is there no box in *variance 0.6*? Three changes, one at a time

**Design, written on 2026-12-25 before running it** ([box_why.py](box_why.py)). Development: the 6 networks of *variance 0.6* not proved. In none of them has a separating sequence been found. In 5 the search of the box fails, and network 200 has a box but no time.

| Change | Idea | Tried |
|---|---|---|
| **More steps** in each round | The network forgets, so what is outside has more time to come back. Each step adds one input to the search, and before, with other networks, k = 3 never ended ([WHOLE.md](WHOLE.md)) | k = 3 and 4 |
| **A richer map** E | A smaller rest needs a smaller box | degree 3 and 4 |
| **Fewer impossible states** | The region is a net of 80 x 80 cells that only grows, so it has states where the program never goes. There the network was never trained | cells of 1/2 and 1/4 of the side |

One case more, that is **not a proof**: only the cells where some real run has been. It says how much the third change could give at best.

**Order:** the box first, one core each. Then the verifier with 4 cores and 1,440 s for each that has one, with a wrong program for each, and the attack to what is proved.

**A change helps** if it finds a box in at least 3 of the 5 without one, and **reaches** if it proves at least 3 of the 6. With anything false accepted, it is thrown away. The best of three changes on 6 networks is chosen after looking, so whatever wins has to be tried with new networks.

**Prediction:** the smaller cells help most, because the worst points will be in cells never visited. More steps will find boxes but the verifier will not end. The richer map will give little.

### Result of section 13, the boxes (2026-12-25)

Data: [box_why.json](results/box_why.json). New boxes in the 5 networks without one: 4 steps, 2 (1201 and 202); 3 steps, 1 (202); cells of 1/2 and of 1/4, 1 (202); degree 3 and 4, none. **No change reaches the 3 that were asked, and the prediction was wrong:** with only the cells that a real run visits, 4 of the 5 are still without a box.

**Deduction.** So the states that the program never visits are not the main obstacle. What is left over are pairs: a state of the program, and a memory that the network never has *in that state*. One box for all the states cannot leave them out.

### Result of section 13, the proofs (2026-12-25)

Each box went through the compiled verifier of section 14, 300 s. **202 is proved with cells of 1/2**, and the attack did not break it (largest condition 0.96 of what is allowed, error in runs 0.060). In 200 no box ends in time or without a cell given up. In 1201 neither. So the changes prove **1 of 6**, and 3 were asked.

## 14. The shape: an ellipse, one polygon, or one polygon for each zone

**Design, written on 2026-12-25 before running it** ([shapes.py](shapes.py)). The same 6 networks of *variance 0.6*. The ellipse was proposed by the user from the theory of Lyapunov functions. It was thought for *damped swing*, where it cannot help: 8 of its 10 held networks without a proof are refuted.

| Shape of the rest h - E(z) | Steps |
|---|---|
| **Ellipse**, the same for all states | 2 and 3 |
| **One polygon** of 16 sides, the same for all states. Almost any convex shape, the ellipse too | 2 and 3 |
| **One polygon for each zone** of states, of 10 x 10 or 4 x 4 cells | 1 and 2 |

**How.** The ellipse is searched as the box was. The polygons are not searched: they start from the states of real runs and grow until nothing leaves them, with less and less left over (4 sizes). If an output goes out of the limit first, that says that the kind of shape does not serve, or that what is left over is still too much. **That is only a proposal.** A new verifier decides, with bounds: the first steps from the real start, and one round from every state of the shape. If it finds a state that leaves, the shape grows with it and it starts again. 4 cores and 1,440 s each.

**Controls.** The bounds are tested against points. A wrong program for each network and shape goes through the whole chain. What is proved is attacked with points and with the search of section 12.

**A shape helps** if it closes in at least 3 of the 5 networks without a box, and **reaches** if it proves at least 3 of the 6. With anything false accepted, the verifier is wrong and all of it is thrown away.

**Prediction:** zones close in 3 or more; the ellipse and the polygon in 2 or fewer. It is not sure that the verifier has time.

**Changed before seeing any shape, to end sooner.** The verifier is now compiled ([fast.py](fast.py)). It has the same bounds as the slow one, to 1 part in 10 million in a test with random regions, and it accepts a proof that the old one accepted. Each proof has 4 cores and **300 s**. The sizes of what is left over are 6 in place of 4, with looser ones first. The boxes of section 13 go through it too: that run was stopped with 2 proofs unfinished.

### Result of section 14 (2026-12-25): no shape helps enough

Data: [shapes.json](results/shapes.json), [shapes_why.json](results/shapes_why.json).

| Shape | Closes, of the 5 without a box | Proved, of the 6 |
|---|---|---|
| Ellipse | 1 (202) | 2 (200, 202) |
| One polygon | 1 (202) | 1 (200) |
| A polygon for each zone | 2 (202, 1201) | 0 |

**It does not help (3 were asked) and it does not reach (2 of 6, and 3 were asked).** The prediction for the zones was wrong. The good news is small: 200 and 202 had no proof before, and now they have one that the attack did not break. No wrong program was accepted: none of 48 closes a shape, and 4 went straight to the verifier. The boxes and shapes are 27 proofs tried on 3 networks, chosen after looking, so this counts nothing for new networks.

**An error found in the middle.** The first compiled verifier always cut the same side of a region and gave up in seconds. It accepted nothing false, but its "not decided" were worth nothing. All was run again after the change.

**Where they break.** With zones of 1, 2 or 4 cells, 1202, 1205 and 207 go out of the limit in most cases, while in real runs the error is 0.10 to 0.24 of it. With only the cells that real runs visit nothing goes out in 300 rounds, but nothing closes either.

## 15. Can any shape exist?

**Design, written on 2026-12-25 before running it** ([ceiling.py](ceiling.py)). A proof of the kinds of sections 13 and 14 says: from every state (z, h) of the relation, all the outputs that follow are inside the limit. So **one real future that goes out of the limit, from one state of the relation, refutes the whole relation**, with any geometry.

And some states have to be in it. With one shape for all the states of the program, the relation has every z of the region together with every rest h - E(z) that real runs have. With a shape for each zone, every z with every real rest *of its zone*. We take those pairs, z from one run and the rest from another, and search inputs that send them out of the limit. Rests are taken only at times that are multiples of 12, so that it holds for rounds of 1, 2, 3 and 4 steps.

- If a pair goes out: **no shape of that kind exists for that network and that E**. That is a refutation, by example.
- If none goes out: nothing is proved. The search only gives a lower bound.

**Control:** the pairs that are real, z and rest of the same run, cannot go out more than the largest error known.

**Prediction:** with one shape for all, a pair goes out in 1202, 1205 and 207 and in none of 200 and 202, which are proved. With zones of 4 cells and only real states, in none.

### Result of section 15 (2026-12-25): the shape was not the obstacle, it is the way of searching it

Data: [ceiling.json](results/ceiling.json). The largest error found, as a part of the limit. Over 1, no shape of that kind can exist.

| Pairs | 200 | 1201 | 202 | 1202 | 1205 | 207 |
|---|---|---|---|---|---|---|
| Real (control) | 0.30 | 0.13 | 0.40 | 0.15 | 0.17 | 0.37 |
| One shape, all the region | 0.40 | 0.24 | 0.51 | 0.90 | 0.63 | **1.59** |
| One shape, only real z | 0.44 | 0.13 | 0.55 | 0.28 | 0.25 | 0.59 |
| Zones of 10, only real z | 0.37 | 0.15 | 0.40 | 0.23 | 0.16 | 0.41 |
| Zones of 4, only real z | 0.37 | 0.13 | 0.40 | 0.21 | 0.17 | 0.41 |
| Zones of 1, only real z | 0.32 | 0.13 | 0.40 | 0.19 | 0.15 | 0.38 |

**Fact.** In 207 no single shape can exist with that region and that E: there is a state of the relation and 12 inputs that go out of the limit, replayed with other code. **The prediction was wrong for 1202 and 1205.** The control gives the same errors as the search of section 12.

**Deduction, proved in Lean** ([Certificates.lean](../../theory/Theory/Certificates.lean)). If the program is right, a relation that proves it always exists: all the states from which no future goes out of the limit. It is the largest one. A function V(h, z) with the conditions proposed by the user exists in the same cases and no more, so it is another way to write a relation and not a stronger proof.

**Hypothesis, not proved.** We look for the *smallest* relation: we start from real states and add what is left over in each round, and that is what goes out. The *largest* one has much more room, because what these shapes have to hold stays under 0.6 of the limit when z is real. So it should be easier to start from everything allowed and take away what ends badly. The search only gives lower bounds, so the room can be less than it seems.

**What would refute it:** that taking away also reaches the start of the network, in networks where no real sequence goes out, however small the regions are.

## 16. Taking away: the largest relation, without choosing a shape

**Design, written on 2026-12-25 before running it in the cloud** ([carve.py](carve.py)). The same 6 networks of *variance 0.6*: 200, 1201, 202, 1202, 1205, 207.

**How.** The states are pairs (z, rest) in a grid of 4 dimensions, where the rest is h - E(z). For each cell and each slice of the input, the bounds of section 14 say in which cells the next state can be, and if the output is near. This is calculated once. Then a cell goes away if its output can go out of the limit, or if it can go to a cell that is not there, and this is repeated until nothing goes. What is left is a relation that is kept. If the real start enters it in 1 to 3 steps, with near outputs, the program is proved for every length.

It is the way of computing the largest invariant set of control theory ([Ye, Zhang, Xu 2026](https://arxiv.org/abs/2608.07908) do it with boxes for neural networks with a control). What we have not seen is its use between a network and the program read from it.

**Grids.** From coarse to fine, and it stops at the first that proves: 80 cells of z a side with 24 and 40 of the rest, 160 with 40, the same with a grid 1.5 times larger, and 240 with 48.

**Controls.** (1) A wrong program for each network goes through the same, with its own region: the one of the right program proves nothing of it. (2) The relation is attacked with 200,000 points, half of them in the cells of its edge and half on the sides of the cells: none may leave it in one step, and no future may go out of the limit. (3) In a proved network, the real states are in the relation from the step where the start enters.

**It works** if it proves at least 4 of the 6: all the shapes of section 14 proved 2. **It is better than the shapes** if it proves some of 1201, 1202, 1205 and 207, that have no proof of any kind. With one wrong program accepted, or one point that leaves, it is thrown away.

**Prediction:** 5 of 6. 1202 is the one that I expect to fail, because in it the room with all the region was the smallest after 207, and 207 can lose the bad states of its region now.

**What would say that the idea is wrong:** that everything goes away also with the finest grid.

These networks were already used to choose the method, so the result says if it can be done, not how often it works with new networks.

**Changed after trials on the laptop with coarse grids, in which everything went away, and before the run in the cloud.** The criteria and the prediction are the same.
1. The next z was asked to be in cells of the region, and the bounds go a little out of its edge. It is not needed: that the program does not leave its region is proved apart.
2. The grid had 3 times the largest *real* rest. In 1201, one step from a rest of zero already gives 4 times it, for states of the region where no run goes. Now the grid goes, along each axis, until the output goes out of the limit.
3. The axes were those of the real rests. Now they are those in which one step shrinks the rest most.
4. The wrong program had the region of the right one. That region proves nothing of it, so now it has its own.

**Also changed before the run in the cloud, and written here only after it.**

5. The input is not cut in fixed slices calculated once. Each cell is divided only where the bounds doubt, up to 400 regions, and it is looked at again when something goes from where it goes.
6. Before the bounds, the centre of each cell with 17 inputs takes away, at low cost, what is surely bad.
7. The grids were others: 80 cells of z a side with 64 and 128 of the rest, and 160 with 128 and 192. Each try had 300 seconds.

### Result of section 16 (2026-12-25): 3 of 6 proved, one of them new. It is not enough by the criterion

Data: [carve.json](results/carve.json) and [carve_fine.json](results/carve_fine.json). One machine of 32 cores, less than one hour.

| Network | Any proof before | Left by the centres | Coarse grid (80, 64) | Finer rest (80, 128) |
|---|---|---|---|---|
| 200 | yes | 99.8 % | **proved**, 99.7 % left, 29 s | |
| 1201 | **no** | 69.2 % | **proved**, 65.7 % left, 27 s | |
| 202 | yes | 63.2 % | **proved**, 60.2 % left, 25 s | |
| 1202 | no | 30.7 % | everything went away | out of time |
| 1205 | no | 41.5 % | everything went away | out of time |
| 207 | no | 40.8 % | everything went away | out of time |

**Controls.** The 6 wrong programs, one for each network, were rejected. In the 3 proofs the start enters at step 1 and all the real states are in the relation. None of 200,000 points leaves it in any of the three, and the largest error of a future is 0.9996 of the limit.

**An error of ours in the attack.** The first one said that 55,000 to 95,000 points left. It threw points that were not of the relation: it treated the axes of the rest as perpendicular, and they are not. It was corrected, with a check that the points belong to the relation, and the three proofs were repeated. The good numbers are those of `again` in the data; `left_in_a_step` and `future` of `proofs` are of the wrong attack.

**By the criteria written before:**
- "It works" asked for 4 of 6: **not reached**.
- "Better than the shapes" asked for some of 1201, 1202, 1205 and 207: **yes, 1201**.
- The prediction, 5 of 6, **was wrong**.
- What would refute the idea, that everything goes away also with the finest grid, **was not tested**: we stopped the run before the two grids with 160 cells of z, because they did not fit in the hour.

**One try outside the design,** decided after seeing the results: 1205 with 160 cells of z and 64 of the rest. Everything went away too, after 19 passes and 373 seconds.

**What that try shows.** It almost stopped: at pass 6 only 0.07 % of the cells went, with half of them still there. Then the loss grew in every pass, about twice as large each time from pass 9 to 14, until nothing was left. With 80 cells of z and 128 of the rest it also slowed down first and then grew.

**Hypothesis, not proved.** What fails is a small part of the states, and each cell lost there takes with it all those that can reach it. If so, the cells have to be divided only there, at the pass where the loss is smallest, and a finer grid everywhere is a waste. The centres alone stop with 54 % left and all the real states in it, so there may be room, but that is not a proof.

**What would refute it:** to divide only those cells, and that the loss grows again from other places.

**What this does not say.** 1202, 1205 and 207 are not wrong: no sequence that separates them is known. They are not decided. These 6 networks were used to choose the method, so 3 of 6 is not a rate for new ones.

## 17. Smaller cells, but only where the network can go

**Design, written on 2026-12-26 before trying it on 1202, 1205 or 207** ([reach.py](reach.py)).

**The hypothesis of section 16 pointed to the wrong place.** It said to divide the cells where the loss is smallest. But a lost cell only matters if the network can get to it from its start. *Deduction:* with the same cells and the same steps, taking away loses the start exactly when some way goes from the start to a bad cell. If there is no such way, the cells that can be reached are a relation by themselves. So the cells to divide are those that can be reached, and the others can be forgotten.

**How.** It begins at the real start and marks every cell where one step can go, for every input, with the same bounds. Each marked cell is looked at once. A region is divided only if it would add new cells. If nothing more is added, no output can go out of the limit and no rest leaves the grid, the program is proved for every length.

To search from the start is a known way of checking systems, and we do not claim it as new. It is not the growth of sections 13 and 14: that one had to fill a whole shape each time, and this one adds only cells.

**Looked at before writing this,** only in the three networks already proved and with the coarse cells, on the laptop:

| Network | Cells reached | Left by taking away | Largest error of a future: reached, left |
|---|---|---|---|
| 200 | 1.5 % | 99.7 % | 0.39, 0.998 |
| 1201 | 2.7 % | 65.7 % | 0.78, 0.999 |
| 202 | 1.6 % | 60.2 % | 0.66, 0.9996 |

The three are proved again, all the real states are in the cells reached, and none of 200,000 points leaves them. Their 3 wrong programs were rejected.

**What will be run.** The 6 networks, from coarse to fine until each is proved: 80 cells of z a side with 64 of the rest, 160 with 128, 320 with 128, and 320 with 256. At most 600 seconds for each try and one hour of the machine of 32 cores. Then a wrong program for each network, with the cells of its proof or the finest tried.

**It works** if it proves at least 2 of 1202, 1205 and 207. With 1 of them it is only a step. With one wrong program accepted, one point that leaves or one real state outside, it is thrown away.

**Prediction:** the coarse cells prove none of the three, by the deduction above. With the finer ones 1202 and 1205 are proved, and 207 is the one in doubt.

**What would say that the idea is wrong:** that the search ends with the finest cells, in time, and still finds a bad cell in the three. An "out of time" says nothing.

These networks were used to choose the method: it will say if it can be done, not how often.

### First run of section 17 (2026-12-26): it does not count for 1202, 1205 and 207, a limit of ours stopped them

Data: [reach_limit.json](results/reach_limit.json). 200, 1201 and 202 were proved with the coarse cells, in 18, 4 and 4 seconds, and the 6 wrong programs were rejected. But 1202, 1205 and 207 stopped in a few seconds with all the cells, coarse and fine, for "too many regions": no cell could be divided in more than 4,000. That limit was not in the design, and the smaller the cells, the sooner it is reached.

**Why we know that it was the limit.** In 1202 the two cells that stopped the search end well when they can be divided more, and the largest error of random points there was 0.33 of the limit. Without that limit, on the laptop and with the coarse cells, the three networks stop for a real reason: the bounds say that an output can go out of the limit. That is what the prediction said of the coarse cells.

**Two of the 6 rejections are weak too:** the wrong programs of 1205 and 207 were stopped by the same limit. They have to be repeated.

**Changed for the next run:** the limit is now 2^15 regions, more than the 14 divisions in a row allow, so it cannot stop anything. Nothing else changes: same networks, cells, times, criterion and prediction.

### Result of section 17 (2026-12-26): the 6 networks proved, and it works by the criterion

Data: [reach.json](results/reach.json). About 6 minutes of calculation in a machine of 32 cores.

| Network | Any proof before section 16 | Cells of z a side, of the rest | Cells reached | Part of all | Largest error of a future | Time |
|---|---|---|---|---|---|---|
| 200 | yes | 80, 64 | 185,330 | 1.5 % | 0.39 | 18 s, with the compiling |
| 1201 | no, first in section 16 | 80, 64 | 333,230 | 2.7 % | 0.78 | 4 s |
| 202 | yes | 80, 64 | 200,524 | 1.6 % | 0.66 | 4 s |
| 1202 | **no** | 160, 128 | 1,752,948 | 0.9 % | 0.91 | 20 s |
| 1205 | **no** | 320, 128 | 5,043,101 | 0.6 % | 0.61 | 73 s |
| 207 | **no** | 320, 128 | 7,647,457 | 0.95 % | 0.83 | 109 s |

**Controls.** In the 6, all the real states are in the cells reached, and none of 200,000 points leaves them. The 6 wrong programs were rejected with the cells of the proof, all because an output can go out of the limit and none for a limit of ours.

**By what was written before.** It asked for 2 of 1202, 1205 and 207: **the 3 are proved**. The prediction was right for the coarse cells and for 1202 and 1205; 207, the one in doubt, came out too. The finest cells were not needed.

**What it shows.** In these networks neither the program, nor the bounds, nor the idea of a relation was the obstacle. It was to ask for a shape, or for cells where the network never goes. 207 is the network in which no single shape can exist (section 15).

**What "proved" means here.** For every sequence of inputs between -1 and 1, of any length, the output of the program is at less than 0.15 of that of the network. The bounds cover the rounding of the computer with a margin and not with a proof of each operation, and no other code has checked these proofs yet.

**What it does not show.**
- How often it works. These 6 networks were used to choose the method, and all are of one law. That needs new networks and the method frozen.
- That it goes on with more memory. The cells are of 4 dimensions, 2 of the program and 2 of the network. With more numbers of memory their count grows very fast.
- Much of wrong programs that are nearly right: there was one for each network, at 1.3 to 6.6 times the limit.

## 18. What a proof costs, and what to do next (2026-12-26)

**Status:** theory, three looks on the laptop at networks already used, and a plan. Not an evaluation. Nothing of the plan is approved. Data: [thin.json](results/thin.json), code: [thin.py](thin.py). The theorems are in [theory](../../theory/README.md).

**The question.** The cells of section 17 have 4 dimensions. With 16 numbers of memory a grid of that kind would have 18, and that is impossible. Does the cost follow the *memory* of the network, or *what it has to remember*?

**Hypothesis:** what it has to remember. The states that can be reached are a thin layer around the memory that the program predicts, E(z), and a grid only has to cover the layer.

| Look | Prediction, written before | Result |
|---|---|---|
| Network 202, cells half as large in the 4 dimensions | 4 to 6 times more cells if the 2 variables decide, 16 if all the memory does | **4.9 times** (200,524 to 978,823), an effective dimension of 2.3 |
| 202, 1201 and a wrong program, with **one box** of rests for each cell of z in place of any set of cells | 202 closes, 1201 in doubt, the wrong one rejected | **Both are proved**, the wrong one rejected. No point of 200,000 leaves |
| 16 networks with 16 numbers of memory, already trained: does a box grow in one step? | None written | It grows 3 to 5 times in 14 of 16. In 8 steps it is below 0.1 in 14 of 16, and 0.57 and 0.64 in *slow variance* |

**What follows**
1. *Fact.* The proof of a network can be a table: a small box for each of some 3,000 states of the program. A box in 16 dimensions is 32 numbers, not a grid.
2. *Fact.* In *lag*, *two back* and *gate* the memory is not a function of the variables: it also has to hold **the output**, that uses the variable before the step. So what has to be counted is the variables **and the output**, and E needs the last input too, as in [SHADOW.md](SHADOW.md).
3. *Deduction.* With 16 numbers a box that is made again at each step will hardly close, except in the easiest law. The step to look at has to be longer, about 4, or the set has to keep the relations between directions.

**Against it.** The first look is one network at two sizes. With much smaller cells the layer itself can show more dimensions. The growth was calculated at points and with a search of coordinates of some seconds, so better ones may exist.

### Plan

| | What | What it decides | Cost |
|---|---|---|---|
| **1** | The method of section 17, not touched, in the 20 networks still not decided: 9 of *variance*, 6 of *twice smoothed*, 4 of *damped swing*, 1 of *running product* | If "not decided" goes away also in other laws. Those near the limit (three of *damped swing* reach 0.13 to 0.1498) should stay | Minutes of one machine |
| **2** | One box for each state, over several steps, in the networks with 16 numbers of memory that we already have: first *average*, then *lag* and *two back*, *pair* and *variance*, and *centred lag* | **The hypothesis.** With the same memory and 1, 2 and 3 variables, the cost has to follow the variables. If the easiest law does not close, or the cost is the same in all, it is refuted | New code; then one or two hours |
| **3** | A small checker of the table of boxes, with error bars ([CHECKER.md](CHECKER.md)) | If the note about rounding can go away | On the laptop |
| **4** | New networks, method frozen, wrong programs near the limit. Three answers: proved, refuted, not decided | How often it works. The only part that can be called an evaluation | To be designed after 1 and 2 |

**What we would stop:** looking for operations inside one calculation (INV-01.07 shows that they have no single answer), other shapes of the rest, a function V(h, z), and finer grids everywhere.

## 19. The 20 networks still not decided (step 1 of the plan)

**Design, written on 2026-12-26 before the run.** All are networks already used, 16 of them held, so this is **exploratory**: it says if the method serves for other laws, not how often it works.

**The question of the project** is if what a network has learned can be extracted automatically and turned into a program that is independent, readable and verified. So each network is measured by the four aims, and not only by its proof:

| Aim | What is reported |
|---|---|
| **Extracted automatically** | The program was read from the network without knowing the law. How far it is from the true rule, both alone, as a part of the limit |
| **Readable** | The program in words and its number of terms, beside those of the true rule |
| **Independent** | The program runs without the network: both distances are measured so |
| **Causal** | In which part of the states the memory of the network can be **replaced** by the one that the program predicts, E(z), with a proof that the output stays within ε for ever. And how large the rest can be, as a part of the memory. This is about the state between steps, and not about what happens inside a step |
| **Verified** | Proved for every length, refuted, or not decided |

**One change in the method, made after trying three of them on the laptop.** In the most exact networks our grid of rests was tiny, up to 70 times too small, because it was made from their error. A single cell of the program already went out of it. Section 16 said that the grid goes until the output is at the limit, and there it did not. Now it does, and if a rest goes out of it and no output does, it is made twice as large. In the 6 of section 17 nothing changes.

**Seen before writing this,** with the coarse cells: *running product* 1213 and *twice smoothed* 1209 are proved. *Damped swing* 201 did not end in the time of the laptop.

**Run:** as section 17: from coarse to fine, 600 seconds at most for each try, one hour of the machine, and a wrong program for each.

**Criteria.** *It serves for other laws:* at least 6 of the 11 that are not *variance*. *It works in the whole:* at least 14 of the 20. Thrown away with one wrong program accepted, one point that leaves or one real state outside.

**Prediction:** 16 of 20: 8 of 9 of *variance*, the 6 of *twice smoothed*, *running product* and one of *damped swing*. The other three of *damped swing* reach 0.88 to 1.00 of the limit with real sequences, so they have almost no room, and theory says that such a case may stay without an answer.

**Result, 2026-12-26: 17 of 20 proved, and 8 of the 11 that are not *variance*. Both criteria are met.** The 20 wrong programs are rejected. In the 17, every real state is inside, and none of the 200,000 points of each one leaves. Data: `results/reach_all.json`.

| Law | Proved | Not decided |
|---|---|---|
| *variance 0.6* | 9 of 9 | |
| *twice smoothed* | 6 of 6 | |
| *running product* | 1 of 1 | |
| *damped swing* | 1 of 4 (201) | 1202, 1210, 1212 |

**The aims, in the 17 proved:**

| Aim | Result |
|---|---|
| Extracted automatically | On 4,000 sequences of 60 steps the program is at 0.09 of the limit from the true rule or less, and at 0.02 or less in 11 of 17. This is measured, not proved. The form was given by us: two variables and degree 2 |
| Readable | 6 to 9 terms, where the true rule has 6 or 8. In *variance* 7 of 9 programs have one term more: they use other variables than our rule |
| Independent | All run without the network |
| Causal | The memory can be replaced by the one of the program in 96 % of the states or more in 14 of 17. In the other three: 1213 76 %, 207 88 %, *twice smoothed* 210 **51 %**. The rest is 15 % of the memory at most. Only between steps, not inside a step |
| Verified | 17 for every length. The arithmetic is of 64 bits without error bars, and no independent checker has read the cells |

**Against the prediction (16):** one more. *Variance* was 9 and not 8. The three of *damped swing* that were in doubt are the three that stay.

**The three not decided are not refuted.** Up to level 2 an output can go out of the limit with these cells. Only 1202 tried level 3, and it ran out of time. Their programs already differ from the network by 0.88 to 1.00 of the limit with real sequences. *Hypothesis, written after the run:* a more exact program would do more than smaller cells. **Refuted the same day** (section 20): the three programs are the true rule to 0.5 % of the limit, for any input and any length. What goes away from the rule is the network.

**How strong are the wrong programs?** All differ from their network by more than the limit, measured before the try. The hardest is the one of 1211, at 1.04 times the limit. The one of 210 (*variance*) is a weak control: it is already 2 times the limit from the right program in the first step, and it is rejected before any cell.

**What it does not say:** how often the method works, because the networks were used before; and nothing about more than 2 numbers of memory.

## 20. The question was too hard: not *if* the program is right, but *where* (2026-12-26)

**Status:** exploratory. All the networks were used before, and the range 0.9 was chosen after looking. The predictions are in the first lines of [ledger.py](ledger.py) and [domain.py](domain.py), written before each run.

### Who fails in the three networks of *damped swing*?

These programs are linear, so their worst difference from the true rule, for any input and any length, is a sum that can be calculated ([domain_look.py](domain_look.py)).

| Network | Program against the true rule, exact | Network against the rule, worst found, inputs in ±1 | The same, inputs in ±0.9 |
|---|---|---|---|
| 1202 | 0.005 of the limit | 0.97 | 0.17 |
| 1210 | 0.001 | 0.88 | 0.08 |
| 1212 | 0.0007 | 0.87 | 0.07 |

**The program is the rule, and it is the network that goes away from it**, when all the inputs push in time, as in a swing. That takes the memory to 1.26, and random sequences reach 0.99. So our hypothesis of section 19 (a more exact program is needed) is false.

### The proof in a smaller domain

The method of section 17, not touched, with the inputs measured in units of 0.9 ([domain.py](domain.py), [data](results/domain.json)).

| Network | Inputs in ±1 (section 19) | Inputs in ±0.9 | Its wrong program |
|---|---|---|---|
| 1202 | Not decided | **Proved** at level 1, 9.5 million cells, 124 s | Rejected (2.4 times the limit) |
| 1210 | Not decided | **Proved** at level 1, 9.7 million cells, 133 s | Rejected (2.7) |
| 1212 | Not decided | **Proved** at level 1, 11.6 million cells, 145 s | Rejected (4.9) |

Every real state is inside and none of the 200,000 points of each leaves. **The prediction (the three, at level 0 or 1) was right.** The memory can be replaced by the one of the program in 98 % of the states.

**This does not make 20 of 20 in section 19.** With the inputs in ±1 they are still 17: here the question is easier, and we chose it after seeing where they fail. For this to be a method, the machine has to look for the largest domain by itself.

### The networks with 16 numbers of memory: what is needed for a proof

A look at the 55 that were already trained, on the laptop ([ledger.py](ledger.py), [data](results/ledger.json)). The error of the output is exactly a sum of past debts of the program, each at its price for this output. The equality holds to 2e-15 in the 81 networks.

| Prediction | Result |
|---|---|
| Without signs the sum is at most 2 times the real error in most networks | True in 36 of 55 |
| 4 directions of the memory or fewer are enough in half of the networks | True in 38 of 55, but it goes up to 11 |
| Where all the states together need more than 4, each state apart needs 4 or fewer | True in 17 of 17. **A part of it is only having fewer data:** the median goes from 7 to 5 with cells at random, and to 2 with the real ones |
| One box for each state, with axes of its own, closes in half of the networks or more | True: 53 of 55 in 6 or 8 steps |
| ... and in more networks than with the same axes for all | **False.** In 8 steps, 53 and 53. In 4 steps, 40 and 36 |

**What it says:** a different set of axes for each state is not worth it. What closes the box is to look at more steps at once: with 1 step it closes in 4 of 55, with 8 in 53.

**What it does not say:** that they can be proved. Only real pairs of states were asked, so a "no" is a real no and a "yes" is only a hope. A proof has to cover every input of those 6 or 8 steps, and there our bounds failed before ([SHADOW.md](SHADOW.md), section 9).

### What is known and what is not

Known: [directions that depend on the state](https://www.proceedings.com/content/068/068431-1242open.pdf) in recurrent networks, [errors that depend on the state](https://arxiv.org/abs/2509.17739) in abstractions, [formulas that generalise better than their network](https://arxiv.org/abs/2006.11287), [the largest verified set of inputs](https://arxiv.org/abs/2408.08824) of a network, and errors weighted by their effect on the output (dual weighted residuals). We have not found the whole chain: from a trained recurrent network, a program **and the domain where it is proved for every length**. It was a short search, by abstracts, so this is "not found" and not "new".
