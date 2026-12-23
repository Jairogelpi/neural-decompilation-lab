# INV-01.07 · H4d: one program for each region? Paused

**Status:** 2026-12-23. **Development, unfinished and paused** to go back to the starting question ([STORAGE](../INV-00/STORAGE.md)). No criterion was written and nothing here is an evaluation. Follows [H4_COST](H4_COST.md), section 7.

**What was tried.** Each input gets its own answer, without a median. Then every tree of at most two yes/no questions about a, b and c is tried, to separate the inputs with different answers. Code: `order_regions.py`.

| Networks | Result |
|---|---|
| 12 joined, known order | One region and the right program in 12 of 12 |
| 29 narrow, already seen | One region with a program in 10; a region cut by c with a program in 17. **The search was not told about c** |
| **8 wide, from zero** | **No program in any region, in any layer** |

**The third line answers a doubt of H4_COST:** in these 8, the median was not hiding a program for each sign.

**Known defects**
- In a network made by hand with the same order everywhere, the search invents regions. Its test is marked as a known failure.
- The cut falls near the border of c and not in the gap, so about 4 % of the inputs go to the wrong region.
- The measure uses points of all regions as background. Sometimes it denies a program that can replace the layers with error 0.001.

**To take it up again:** correct these three things first, then write a criterion and use new networks.
