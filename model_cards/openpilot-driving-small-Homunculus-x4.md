# openpilot-driving-small-Homunculus-x4

**Status: template card. The weights are not published in this repository.**

Base model: the small stateful openpilot driving model from https://huggingface.co/commaai/openpilot_driving_models (file 26ada517-d522-4c97-b358-c91c34bf40b1/16384/big_driving_supercombo.onnx, sha256 350a47ea36e554fb71634c7361b2c2a2a3da07ecb211a4c6cff3d2c3013d1d82); code https://github.com/commaai/openpilot

## Architecture change

34.3M parameters widened by 4x on 30 of 37 GELU-MLP blocks (hidden dimension only) to 108.2M. Depthwise-conv pairs, a Mul-conv pair, LayerNorm, attention and the residual stream were not widened in this prototype.

## Verification (measured)

- random inputs: output difference 0.031 on outputs of scale about 69, 4.9e-4 on the feature state
- control: the ORIGINAL run with ONNX optimizations off vs on differs by 0.0625 and 1.9e-3, so the widening gap is below the fp16 noise of the original
- the base model runs in onnxruntime-web (WASM) at 273 to 342 ms per frame
- the widened file is 217 MB and was never run in a browser here
- No driving demo exists: this is an exactness test only (open-loop on recorded video would be a separate build). These numbers come from logs of an earlier run; the artifacts were lost in a sandbox reset and are rebuildable.

## What it is

A **wider** copy of the base model that computes **the same function**, produced by exact duplication-tiling (no data, no training, no gradient steps). It is not a new or more capable model. Do not evaluate it expecting better accuracy, and do not market it as a different model size with new abilities.

## Intended use

Research on widening and warm starts: someone who later wants to train at the wider size can start from a point whose function is verified to equal the base model. Caveat (follows from identical gradients; our short numerical check of it is unconfirmed and needs a re-run): without symmetry-breaking noise, the duplicated units receive identical gradients and stay exact copies, so the added capacity is dead until you break the symmetry (the Net2Net recipe). A short earlier experiment (not part of this repository's scope) showed no measurable gain from the added capacity.

## Known limits

Single seed, no training. Tiling preserves the function and adds no skill. The duplication rule is Net2WiderNet from Net2Net (Chen, Goodfellow, Shlens, 2015, https://arxiv.org/abs/1511.05641).

## License notice

Model names, trademarks and weights belong to their owners. This model is derived from the small stateful openpilot driving model from https://huggingface.co/commaai/openpilot_driving_models, whose license applies: model card states MIT; openpilot code MIT. Verify the license text of the exact file you use. Check those terms (including rules on naming, attribution and redistribution of derivatives) before publishing anything derived. The name pattern `<base>-Homunculus-x<k>` is neutral and does not imply endorsement by the base model's owner. Commercial names are subject to their owners' licenses.
