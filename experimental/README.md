# Workgroup experiments

Run `python3 -S experimental/tiles.py` from the repository root with the [Linux prerequisites](../docs/guide.md). Add `cl` or `vk` to run a single backend. These are original, hand-written exercises for capabilities the automatic translator does not yet support. They are separate from the 414 comparisons in the standard suite.

- Matrix multiplication and transpose use 8×8 tiles, workgroup storage and barriers. The host zero-pads square inputs of sides 1, 7, 8, 9, 16, 23 and 33. Tests compare all output cells with an independent Python calculation, including padded regions.
- Reduction uses a 64-lane tree and multiple host-dispatched passes. Each partial sum and final total is checked at lengths 1, 2, 63, 64, 65, 257 and 4097.
- Inclusive prefix sum scans each block in shared memory, recursively scans the block totals and adds offsets in a separate dispatch. The host gathers the totals. Each stage is checked against Python accumulation.
- Bitonic sort orders each independent block of up to 64 values using 21 compare-exchange stages. This is a block sort only. Both new tests use the reduction lengths, with signed inputs and duplicates. A large sentinel pads partial sort blocks for the tested input range.
- Inputs use small integer values represented as float32 for exact comparison. General floating-point accuracy, rectangular matrices and performance remain untested.

All 70 size/backend combinations passed on Linux CPU software drivers (PoCL and Mesa llvmpipe). Physical GPU testing remains open for these experiments.
