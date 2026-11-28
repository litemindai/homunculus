for k in nonoise noise_0.1 random orig; do
  python3 train.py $k 60 2>&1 | grep -v -E "Warning|Loading|transformers\]" > /tmp/train_$k.out
done
