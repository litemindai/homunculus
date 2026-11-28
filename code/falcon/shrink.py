import torch, copy, gc, json, sys, random
from widen import *

# ---------- exact inverses (known k) ----------
def unwiden_mlp(sd, cfg, k):
    sd = dict(sd); h = cfg.intermediate_size // k
    for p in layers(cfg):
        sd[p+'feed_forward.gate_proj.weight'] = sd[p+'feed_forward.gate_proj.weight'][:h]
        sd[p+'feed_forward.up_proj.weight'] = sd[p+'feed_forward.up_proj.weight'][:h]
        d = sd[p+'feed_forward.down_proj.weight']; sd[p+'feed_forward.down_proj.weight'] = sum(d[:, i*h:(i+1)*h] for i in range(k))
    cfg = copy.deepcopy(cfg); cfg.intermediate_size = h; return sd, cfg
def unwiden_attn(sd, cfg, k):
    sd = dict(sd); nq = cfg.num_attention_heads//k; nkv = cfg.num_key_value_heads//k; hd = cfg.head_dim
    for p in layers(cfg):
        sd[p+'self_attn.q_proj.weight'] = sd[p+'self_attn.q_proj.weight'][:nq*hd]
        sd[p+'self_attn.k_proj.weight'] = sd[p+'self_attn.k_proj.weight'][:nkv*hd]
        sd[p+'self_attn.v_proj.weight'] = sd[p+'self_attn.v_proj.weight'][:nkv*hd]
        o = sd[p+'self_attn.o_proj.weight']; sd[p+'self_attn.o_proj.weight'] = sum(o[:, i*nq*hd:(i+1)*nq*hd] for i in range(k))
    cfg = copy.deepcopy(cfg); cfg.num_attention_heads = nq; cfg.num_key_value_heads = nkv; return sd, cfg
def unwiden_heads(sd, cfg, k):
    sd = dict(sd); D = cfg.mamba_d_ssm//k; N = cfg.mamba_n_groups*cfg.mamba_d_state; nm = cfg.mamba_n_heads//k
    for p in layers(cfg):
        z, x, B, C, dt = sd[p+'mamba.in_proj.weight'].split([D*k, D*k, N, N, nm*k], 0)
        sd[p+'mamba.in_proj.weight'] = torch.cat([z[:D], x[:D], B, C, dt[:nm]], 0)
        cw = sd[p+'mamba.conv1d.weight']; cb = sd[p+'mamba.conv1d.bias']
        sd[p+'mamba.conv1d.weight'] = torch.cat([cw[:D], cw[D*k:]], 0); sd[p+'mamba.conv1d.bias'] = torch.cat([cb[:D], cb[D*k:]], 0)
        for n in ('A_log','D','dt_bias'): sd[p+'mamba.'+n] = sd[p+'mamba.'+n][:nm]
        o = sd[p+'mamba.out_proj.weight']; sd[p+'mamba.out_proj.weight'] = sum(o[:, i*D:(i+1)*D] for i in range(k))
    cfg = copy.deepcopy(cfg); cfg.mamba_d_ssm = D; cfg.mamba_n_heads = nm; return sd, cfg
def unwiden_dstate(sd, cfg, k):
    sd = dict(sd); D = cfg.mamba_d_ssm; N = cfg.mamba_d_state//k
    for p in layers(cfg):
        z, x, B, C, dt = sd[p+'mamba.in_proj.weight'].split([D, D, N*k, N*k, cfg.mamba_n_heads], 0)
        sd[p+'mamba.in_proj.weight'] = torch.cat([z, x, B[:N], C[:N], dt], 0)
        cw = sd[p+'mamba.conv1d.weight']; cb = sd[p+'mamba.conv1d.bias']
        sd[p+'mamba.conv1d.weight'] = torch.cat([cw[:D], cw[D:D+N], cw[D+N*k:D+N*k+N]], 0)
        sd[p+'mamba.conv1d.bias'] = torch.cat([cb[:D], cb[D:D+N], cb[D+N*k:D+N*k+N]], 0)
        sd[p+'mamba.D'] = sd[p+'mamba.D']/k; sd[p+'mamba.out_proj.weight'] = sd[p+'mamba.out_proj.weight']*k
    cfg = copy.deepcopy(cfg); cfg.mamba_d_state = N; return sd, cfg
def unwiden_res(sd, cfg, k):
    sd = dict(sd); H = cfg.hidden_size//k
    sd['model.embed_tokens.weight'] = sd['model.embed_tokens.weight'][:, :H]; sd['model.final_layernorm.weight'] = sd['model.final_layernorm.weight'][:H]
    for p in layers(cfg):
        for n in ('input_layernorm','pre_ff_layernorm'): sd[p+n+'.weight'] = sd[p+n+'.weight'][:H]
        for n in ('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','mamba.in_proj','feed_forward.gate_proj','feed_forward.up_proj'): sd[p+n+'.weight'] = sd[p+n+'.weight'][:, :H]*k
        for n in ('self_attn.o_proj','mamba.out_proj','feed_forward.down_proj'): sd[p+n+'.weight'] = sd[p+n+'.weight'][:H]
    cfg = copy.deepcopy(cfg); cfg.hidden_size = H; cfg.lm_head_multiplier = cfg.lm_head_multiplier*k; return sd, cfg
UN = dict(mlp=unwiden_mlp, attn=unwiden_attn, heads=unwiden_heads, dstate=unwiden_dstate, res=unwiden_res)
def unwiden(sd, cfg, axes, k):
    for a in reversed(axes): sd, cfg = UN[a](sd, cfg, k)
    return sd, cfg
