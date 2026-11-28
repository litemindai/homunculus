export LR=1e-3
for k in nonoise noise_0.1 orig; do
  python3 train.py $k 60 2>&1 | grep --line-buffered -v -E "Warning|Loading|transformers\]" > /tmp/trainB_$k.out
done
