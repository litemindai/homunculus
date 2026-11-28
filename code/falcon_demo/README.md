# Falcon in the browser (pure JavaScript)

`engine.js` is a from-scratch inference engine for Falcon-H1 (attention + Mamba2 + gated MLP), `tokenizer.js` is a JS tokenizer, `index.html` is the page (English UI, English prompts). The page downloads the official 182 MB weights from Hugging Face on click (with a fallback to the hf-mirror.com mirror if the first fetch fails), widens the model in the browser, and generates side by side with the original, showing the live logit gap and whether the two texts are identical.

`config.json` and `tokenizer.json` are not included (they belong to the base model); the page fetches them from Hugging Face. Serve this folder with any static server.

Measured (local headless Chrome, real download): 30/30 tokens identical, max logit diff 0.00e+00, 91.1M to 165.5M params, about 125 ms/token original and 226 ms/token widened (this machine; yours will differ). The browser test scripts (`test*.mjs`, `btest.js`, `jsall.sh`) compare the JS engine to HF transformers outputs; they need `node` and, for the browser one, `puppeteer-core` and the reference JSON files, which are not included.

Known issue: when we tried a hosted copy, the weights fetch failed in the testing browser (network-level `Failed to fetch`). The mirror fallback was added after that and its effect on the hosted copy was not confirmed.
