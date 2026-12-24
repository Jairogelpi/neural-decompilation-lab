# INV-03 · The smallest complete example

**Status:** 2026-12-24. Design, written before training. Development on 2 networks, not an evaluation.

## 1. What we want

All the chain in one network, for the first time in the project: **hidden variables found without being told, a program written with them, and a proof that the network follows it for inputs of any length.** Until now we had each half in different networks.

## 2. The network

The *variance* of [HIDDEN.md](HIDDEN.md): it receives numbers in [−1, 1] and must give the recent variance. It needs the average and the average of the squares, and it shows neither. **Its memory has only 2 numbers**, with 64 hidden units, so there is no spare room. Training is the usual one. Two networks.

## 3. The steps

1. **Program.** The frozen method of [hidden.py](hidden.py). It gives the variables z, their law z′ = f(z, x) and the output g(z, x).
2. **Where the program can be.** The plane of z is cut into cells. From the cell of the start, all the cells that one step can reach are added, for every x, until no new one appears. The program never leaves them. This matters: the network was never trained on impossible pairs, such as a square of the average larger than the average of the squares.
3. **Where the memory of the network is.** memory = E(z) + rest, with E a polynomial fitted to sequences, and the rest in a box D.
4. **Proof.** For every cell, every allowed input and every rest in D: after k steps the new rest is in D, and the output differs from the program by at most 0.15. The real start is checked apart. By induction it holds at every time (claim 6 of [README.md](README.md), with several variables and with the cells of step 2 in place of an interval).

## 4. Criteria

| | |
|---|---|
| **Success** | 2 variables found, and the proof is complete in at least one of the two networks, within 25 minutes for each choice of degree of E and k. No wrong program accepted |
| **Failure** | No proof in either. Then we look for the cause: E, the cells, or a network that leaves its law |

**Wrong programs:** (a) one coefficient of the law changed, (b) one term removed. They go directly to the verifier, without a test on samples before.

The limit of 0.15 is the one of [TRAINED.md](TRAINED.md). **Rounding** is a margin of 1e-9 and not a proof, as in [difference.py](difference.py).

## 5. Version 1: failure, and why

Two variables were found in both networks, and the proof was not complete in either: with k = 1, 2 or 3 the rest does not come back into its box, not even at single points (best values 1.91 and 1.01; it must be below 1).

`whole_why` measured the cause, after the failure: **k was too small.** With 4 steps the values are 0.8 and 0.6, with 8 steps 0.2 and 0.4 (0.33 to 0.54 of these being the network itself leaving the program with extreme inputs). [Log](results/whole_why_log.txt); its longest cases, degree 6 with 6 and 8 steps, were not finished.

**Version 2, written before running it:** k from 3 to 6, degree of E 2 or 3; wrong programs with k = 4 and 6. Nothing else changes: same networks, same limits, same criteria.

**A mistake of ours in the first run of version 2.** The check of the real start has inputs that are fixed, and the search divided 0 by 0 and split those for ever. No proof could finish, right or wrong. Fixed, with a test, and all repeated ([run before the fix](results/whole_dev_version_2_before_fix.json)).

## 6. Version 2: failure, and the cause given in section 5 was wrong

After the fix, k = 5 and 6 (and k = 4 in one case) were not finished: even the first times from the real start have 4 or 5 free inputs, too many for their 120 seconds. We stopped it with 22 of 24 done, the two left being network 21 with k = 4 ([log](results/whole_dev_version_2_log.txt)).

**The values "at single points" of versions 1 and 2 were not at single points.** The filter before the proof took z and the inputs as points, but all the box of the rest at once, with approximate bounds. The slack of those bounds was read as a rest that does not come back. With real values, at the corners and inside the box ([log](results/whole_why_real_points_log.txt)):

| | k = 1 | k = 2 | k = 3 |
|---|---:|---:|---:|
| Network 20, degree 2 | 0.75 | 0.46 | 0.28 |
| Network 21, degree 2 | 0.83 | 0.53 | 0.38 |

All below 1: neither the network nor k was the obstacle in what we saw. **The filter rejected without having tried the proof.** The filter can only reject, so no false proof could come from it.

**Version 3, written before running it:** the filter and the size of the box use real values; k = 1, 2, 3; degree 2 or 3; wrong programs with k = 1 and 2. Same networks, limits and criteria.

## 7. Version 3: SUCCESS by the criteria of section 4, on two development networks

**In both networks the two hidden variables were found without being told, the program was written, and the proof is complete for inputs of any length.** At every time, and for every sequence of numbers in [−1, 1], the output of the network and the one of the program differ by at most 0.15.

| Network | degree 2, k = 1 | degree 2, k = 2 | degree 3, k = 1 | degree 3, k = 2 | k = 3 |
|---|---|---|---|---|---|
| 20 | **proved**, 190 s | **proved**, 628 s | **proved**, 406 s | **proved**, 1,080 s | not finished |
| 21 | not finished | **proved**, 476 s | not finished | **proved**, 809 s | not finished |

6 proofs in 12 attempts. The other 6 ran out of their 25 minutes; none gave a counterexample. ([Results](results/whole_dev.json).)

The programs, as they came out:

| | Network 20 | Network 21 |
|---|---|---|
| a′ | 0.5 a + x | 0.5 a + x |
| b′ | 0.5 b + 0.14 a² − 0.58 a·x + x² | 0.5 b + 0.07 a² − 0.29 a·x + x² |
| output | 0.16 b + 0.03 a² − 0.25 a·x + 0.25 x² | 0.19 b − 0.25 a·x + 0.25 x² |

a is twice the recent average. b is a mix of the average of the squares and a², a different one in each network: hidden variables are only defined up to a change of coordinates. The terms −0.25 a·x and 0.25 x² are those of the true variance.

**Checks** ([results](results/whole_check.json)):

- **Wrong programs.** In version 3 the filter stopped them before the verifier, and we had promised to send them directly. Repeated without the filter: 0 of 8 accepted, a counterexample in each.
- **Attack with separate code.** Without bounds: random points and climbing on the conditions of the 6 proofs. Largest value found 0.98, the limit is 1. In 1,000 runs of 5,000 steps, half of them choosing at each step the input that separates most, the error was at most 0.035 and 0.059.
- Tests: 161 passed, 1 expected failure (known).

## 8. What this does not say

- **Two development networks, one task, chosen by us, the smallest we could.** The verifier was corrected twice looking at these same networks. It is not an evaluation, and it does not say how often it works.
- **The task was not new to the method:** variance was already in the rehearsal of [HIDDEN.md](HIDDEN.md).
- **Of the two variables, only one is really out of sight.** The output is read from the memory in a straight line, so with 2 numbers of memory one direction is the output itself. What nobody can see from outside is the other one, the average. The method was told neither.
- **0.15 is a loose limit.** The outputs of this task go from 0 to 1. The error that we observe is 2.5 to 4 times smaller than the one proved.
- **Computer arithmetic is not covered.** There is a margin of 1e-9, not a rounding proof. Nobody outside has checked the verifier.
- **The proof is of nearness, not of identity.** The network does not calculate exactly this law, and other programs near it could also be proved.
- **It does not grow well.** With k = 3 no proof finished, and wide networks with spare memory are still a limit ([SHADOW.md](SHADOW.md)).
