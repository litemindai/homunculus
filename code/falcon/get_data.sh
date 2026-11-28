#!/bin/sh
# Fetches the official Falcon-H1-Tiny-90M-Instruct files and Tiny Shakespeare into the current folder.
B=https://huggingface.co/tiiuae/Falcon-H1-Tiny-90M-Instruct/resolve/main
for f in model.safetensors config.json tokenizer.json tokenizer_config.json special_tokens_map.json generation_config.json chat_template.jinja; do
  [ -f "$f" ] || curl -L -o "$f" "$B/$f"
done
[ -f shakes.txt ] || curl -L -o shakes.txt https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt
