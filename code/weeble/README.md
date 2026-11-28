# weeble (MuJoCo Go1 and G1) widening

The widened-weeble web demo and the LunarLander demo sources are **not included**: the sandbox that held them was reset before this repository was assembled, and the numbers in the papers come from the earlier runs. What is included:

- `../widen_mlp_numpy.py`: the exact rule, with a self-test for tanh and swish (weeble uses swish).
- The recipe used on the weeble policies (MLP with swish: Go1 48-512-256-128-24, widened 4x to 2048/1024/512): tile first-layer rows and biases k times; tile hidden-layer rows k times and columns k times divided by k; tile last-layer columns k times divided by k; leave the input normalizer unchanged.

Upstream project: https://github.com/mottopanikeiku/weeble (MIT; robot models BSD-3, Playground/Brax Apache-2.0). To rebuild the widened demo, apply the recipe to its policy JSON files and run its own WASM parity test (its file-hash assertion has to be disabled since the file changes). LunarLander weights: https://huggingface.co/sb3/ppo-LunarLander-v2 (the card states no license).
