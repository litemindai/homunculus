import torch, copy
from safetensors.torch import load_file
from transformers import AutoConfig, AutoModelForCausalLM

def load(path='.'):
    sd = {k: v.float() for k, v in load_file(path + '/model.safetensors').items()}
    return sd, AutoConfig.from_pretrained(path)

def layers(cfg):
    for l in range(cfg.num_hidden_layers): yield f'model.layers.{l}.'

def widen_mlp(sd, cfg, k):
    sd = dict(sd)
    for p in layers(cfg):
        sd[p+'feed_forward.gate_proj.weight'] = sd[p+'feed_forward.gate_proj.weight'].repeat(k,1)
        sd[p+'feed_forward.up_proj.weight'] = sd[p+'feed_forward.up_proj.weight'].repeat(k,1)
        sd[p+'feed_forward.down_proj.weight'] = sd[p+'feed_forward.down_proj.weight'].repeat(1,k)/k
    cfg = copy.deepcopy(cfg); cfg.intermediate_size *= k
    return sd, cfg

def widen_attn(sd, cfg, k):
    sd = dict(sd)
    for p in layers(cfg):
        for n in 'qkv': sd[p+f'self_attn.{n}_proj.weight'] = sd[p+f'self_attn.{n}_proj.weight'].repeat(k,1)
        sd[p+'self_attn.o_proj.weight'] = sd[p+'self_attn.o_proj.weight'].repeat(1,k)/k
    cfg = copy.deepcopy(cfg); cfg.num_attention_heads *= k; cfg.num_key_value_heads *= k
    return sd, cfg

def widen_ssm_heads(sd, cfg, k):
    sd = dict(sd); D = cfg.mamba_d_ssm; N = cfg.mamba_n_groups*cfg.mamba_d_state
    for p in layers(cfg):
        z, x, B, C, dt = sd[p+'mamba.in_proj.weight'].split([D, D, N, N, cfg.mamba_n_heads], 0)
        sd[p+'mamba.in_proj.weight'] = torch.cat([z.repeat(k,1), x.repeat(k,1), B, C, dt.repeat(k,1)], 0)
        cw = sd[p+'mamba.conv1d.weight']; cb = sd[p+'mamba.conv1d.bias']
        sd[p+'mamba.conv1d.weight'] = torch.cat([cw[:D].repeat(k,1,1), cw[D:]], 0)
        sd[p+'mamba.conv1d.bias'] = torch.cat([cb[:D].repeat(k), cb[D:]], 0)
        for n in ('A_log','D','dt_bias'): sd[p+'mamba.'+n] = sd[p+'mamba.'+n].repeat(k)
        sd[p+'mamba.out_proj.weight'] = sd[p+'mamba.out_proj.weight'].repeat(1,k)/k
    cfg = copy.deepcopy(cfg); cfg.mamba_d_ssm *= k; cfg.mamba_n_heads *= k
    return sd, cfg

def widen_dstate(sd, cfg, k):
    sd = dict(sd); D = cfg.mamba_d_ssm; N = cfg.mamba_n_groups*cfg.mamba_d_state
    for p in layers(cfg):
        z, x, B, C, dt = sd[p+'mamba.in_proj.weight'].split([D, D, N, N, cfg.mamba_n_heads], 0)
        sd[p+'mamba.in_proj.weight'] = torch.cat([z, x, B.repeat(k,1), C.repeat(k,1), dt], 0)
        cw = sd[p+'mamba.conv1d.weight']; cb = sd[p+'mamba.conv1d.bias']
        sd[p+'mamba.conv1d.weight'] = torch.cat([cw[:D], cw[D:D+N].repeat(k,1,1), cw[D+N:].repeat(k,1,1)], 0)
        sd[p+'mamba.conv1d.bias'] = torch.cat([cb[:D], cb[D:D+N].repeat(k), cb[D+N:].repeat(k)], 0)
        sd[p+'mamba.D'] = sd[p+'mamba.D']*k
        sd[p+'mamba.out_proj.weight'] = sd[p+'mamba.out_proj.weight']/k
    cfg = copy.deepcopy(cfg); cfg.mamba_d_state *= k
    return sd, cfg

def widen_res(sd, cfg, k):
    sd = dict(sd)
    sd['model.embed_tokens.weight'] = sd['model.embed_tokens.weight'].repeat(1,k)
    sd['model.final_layernorm.weight'] = sd['model.final_layernorm.weight'].repeat(k)
    for p in layers(cfg):
        for n in ('input_layernorm','pre_ff_layernorm'): sd[p+n+'.weight'] = sd[p+n+'.weight'].repeat(k)
        for n in ('self_attn.q_proj','self_attn.k_proj','self_attn.v_proj','mamba.in_proj','feed_forward.gate_proj','feed_forward.up_proj'):
            sd[p+n+'.weight'] = sd[p+n+'.weight'].repeat(1,k)/k
        for n in ('self_attn.o_proj','mamba.out_proj','feed_forward.down_proj'):
            sd[p+n+'.weight'] = sd[p+n+'.weight'].repeat(k,1)
    cfg = copy.deepcopy(cfg); cfg.hidden_size *= k; cfg.lm_head_multiplier = cfg.lm_head_multiplier / k
    return sd, cfg

AX = dict(mlp=widen_mlp, attn=widen_attn, heads=widen_ssm_heads, dstate=widen_dstate, res=widen_res)
def widen(sd, cfg, axes, k):
    for a in axes: sd, cfg = AX[a](sd, cfg, k)
    return sd, cfg

def build(sd, cfg):
    from transformers.models.falcon_h1.modeling_falcon_h1 import compute_mup_vector
    with torch.device('meta'):
        m = AutoModelForCausalLM.from_config(cfg, dtype=torch.float32)
    miss = m.load_state_dict(sd, strict=False, assign=True)
    m.tie_weights()
    for L in m.model.layers: L.mamba.register_buffer('mup_vector', compute_mup_vector(cfg), persistent=False)
    m.model.rotary_emb = type(m.model.rotary_emb)(config=cfg)
    return m.eval(), miss
