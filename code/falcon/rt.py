import torch, json, gc
from shrink import *
torch.set_grad_enabled(False)
sd0, cfg0 = load()
def maxdiff(a, b):
    assert set(a) == set(b), (set(a)^set(b)); m = 0; ne = 0
    for k in a:
        assert a[k].shape == b[k].shape, (k, a[k].shape, b[k].shape)
        d = (a[k]-b[k]).abs().max().item(); m = max(m, d); ne += int((a[k] != b[k]).sum())
    return m, ne
sd0 = {k: v for k, v in sd0.items() if k != 'lm_head.weight'}
for axes, k in [(['mlp'],2),(['attn'],2),(['heads'],2),(['dstate'],2),(['res'],2),(['mlp','attn','heads','dstate','res'],2),(['mlp'],3),(['res'],3),(['mlp','attn','heads','dstate'],4)]:
    s, c = widen(sd0, cfg0, axes, k)
    s2, c2 = unwiden(s, c, axes, k)
    s2 = {kk: v for kk, v in s2.items() if kk != 'lm_head.weight'}
    m, ne = maxdiff(sd0, s2)
    cfgok = all(getattr(c2, a) == getattr(cfg0, a) for a in ['hidden_size','intermediate_size','num_attention_heads','num_key_value_heads','mamba_d_ssm','mamba_n_heads','mamba_d_state','lm_head_multiplier'])
    print(f'{"+".join(axes)} k={k}: widen->shrink weights: max|diff| {m:.3e}, differing elements {ne} of {sum(v.numel() for v in sd0.values())}, config restored {cfgok}', flush=True)
    del s, s2; gc.collect()
