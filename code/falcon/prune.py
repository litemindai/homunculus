import torch, gc, json, sys, random, os, time
from widen import *
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
torch.set_grad_enabled(False); torch.manual_seed(0)
tok = AutoTokenizer.from_pretrained('.'); gcfg = GenerationConfig.from_pretrained('.')
ids = torch.tensor(tok(open('shakes.txt').read()).input_ids); n = len(ids); cut = int(n*0.9); tr, va = ids[:cut], ids[cut:]
SEQ = 64
g = torch.Generator().manual_seed(5)
CAL = torch.stack([tr[i:i+SEQ] for i in torch.randint(0, len(tr)-SEQ, (24,), generator=g)])
VAL = torch.stack([va[i:i+SEQ+1] for i in torch.randint(0, len(va)-SEQ-1, (16,), generator=g)])
P = ["The capital of France is","Once upon a time, a small robot","def fibonacci(n):\n    ","Explain why the sky is blue in one sentence.","2 + 2 =","The Falcon is a bird of prey that","Translate to French: Good morning, how are you?","Question: What is the largest planet in our solar system?\nAnswer:","import numpy as np\n\ndef softmax(x):","In 1969, humans first","The quick brown fox jumps over the lazy dog. The quick brown fox jumps over"]
PID = [tok(p).input_ids for p in P]
Q = ["Why is the sky blue? Answer in two sentences.", "Write a short poem (4 lines) about a falcon flying over the desert.", "What is the capital of Libya?"]
GT = [tok.apply_chat_template([{"role":"user","content":q}], tokenize=False, add_generation_prompt=True) for q in Q]
GEN_IN = [tok(t, add_special_tokens=False).input_ids for t in GT] + [tok(p).input_ids for p in P[:3]]
NEW = 24
def gen(m):
    m.generation_config = gcfg; out = []
    for i in GEN_IN: out.append(m.generate(torch.tensor([i]), max_new_tokens=NEW, do_sample=False)[0, len(i):].tolist())
    return out
def evaluate(m, ref):
    r = {}
    ce = 0
    for i in range(0, 16, 8):
        x = VAL[i:i+8]; lg = m(x[:, :-1]).logits
        ce += torch.nn.functional.cross_entropy(lg.reshape(-1, lg.shape[-1]), x[:, 1:].reshape(-1)).item()/2
    r['ce_shakes'] = ce
    kl = 0; agree = 0; cnt = 0
    for i, rl in zip(PID, ref['plogp']):
        lp = torch.log_softmax(m(torch.tensor([i])).logits[0], -1)
        kl += (rl.exp()*(rl-lp)).sum(-1).sum().item(); agree += int((lp.argmax(-1) == rl.argmax(-1)).sum()); cnt += len(i)
    r['kl_prompts'] = kl/cnt; r['top1_agree'] = agree/cnt
    G = gen(m); pre = []; ident = 0
    for a, b in zip(ref['gen'], G):
        j = next((x for x in range(min(len(a), len(b))) if a[x] != b[x]), min(len(a), len(b))); pre.append(j/max(1, len(a))); ident += int(a == b)
    r['gen_prefix_frac'] = sum(pre)/len(pre); r['gen_identical'] = ident; r['gen_total'] = len(G)
    r['gen_text'] = [tok.decode(x, skip_special_tokens=True) for x in G[:3]]
    return r
# ----- calibration stats -----
def calib_stats(sd, cfg):
    m, _ = build(dict(sd), cfg); acc = {}; hooks = []
    for L in range(cfg.num_hidden_layers):
        for nm, mod in (('mlp', m.model.layers[L].feed_forward.down_proj), ('mamba', m.model.layers[L].mamba.out_proj), ('attn', m.model.layers[L].self_attn.o_proj)):
            def hk(mod_, inp, key=(nm, L)):
                a = inp[0].abs().reshape(-1, inp[0].shape[-1]); acc.setdefault(key, [torch.zeros(a.shape[1]), 0]); acc[key][0] += a.sum(0); acc[key][1] += a.shape[0]
            hooks.append(mod.register_forward_pre_hook(hk))
    for i in range(0, 24, 8): m(CAL[i:i+8])
    for h in hooks: h.remove()
    S = {}
    for (nm, L), (s, c) in acc.items():
        W = {'mlp': sd[f'model.layers.{L}.feed_forward.down_proj.weight'], 'mamba': sd[f'model.layers.{L}.mamba.out_proj.weight'], 'attn': sd[f'model.layers.{L}.self_attn.o_proj.weight']}[nm]
        S[(nm, L)] = (s/c) * W.norm(dim=0)
    del m; gc.collect(); return S
# ----- pruning ops -----
def prune_mlp(sd, cfg, r, method, S, rng):
    sd = dict(sd); H = cfg.intermediate_size; keep_n = round(H*(1-r))
    for L in range(cfg.num_hidden_layers):
        p = f'model.layers.{L}.feed_forward.'; gt, up, dn = sd[p+'gate_proj.weight'], sd[p+'up_proj.weight'], sd[p+'down_proj.weight']
        if method == 'random': keep = torch.tensor(sorted(rng.sample(range(H), keep_n)))
        elif method == 'importance': keep = S[('mlp', L)].topk(keep_n).indices.sort().values
        elif method == 'merge':
            F = torch.nn.functional.normalize(torch.cat([gt, up], 1), dim=1); sim = F @ F.T; sim.fill_diagonal_(-2)
            alive = torch.ones(H, dtype=torch.bool); groups = {i: [i] for i in range(H)}
            for _ in range(H-keep_n):
                s2 = sim.clone(); s2[~alive] = -3; s2[:, ~alive] = -3
                idx = s2.argmax().item(); a, b = idx//H, idx % H     # merge b into a (keep the one with larger importance)
                if S[('mlp', L)][b] > S[('mlp', L)][a]: a, b = b, a
                groups[a] += groups.pop(b); alive[b] = False
            keep = torch.tensor(sorted(groups))
            dn = torch.stack([dn[:, groups[int(i)]].sum(1) for i in keep], 1)
            sd[p+'gate_proj.weight'], sd[p+'up_proj.weight'], sd[p+'down_proj.weight'] = gt[keep], up[keep], dn; continue
        sd[p+'gate_proj.weight'], sd[p+'up_proj.weight'], sd[p+'down_proj.weight'] = gt[keep], up[keep], dn[:, keep]
    cfg = copy.deepcopy(cfg); cfg.intermediate_size = keep_n; return sd, cfg
def prune_mamba(sd, cfg, r, method, S, rng):
    sd = dict(sd); nm = cfg.mamba_n_heads; dh = cfg.mamba_d_head; D = cfg.mamba_d_ssm; N = cfg.mamba_n_groups*cfg.mamba_d_state; kn = round(nm*(1-r))
    for L in range(cfg.num_hidden_layers):
        p = f'model.layers.{L}.mamba.'
        if method == 'random': hk = sorted(rng.sample(range(nm), kn))
        else: hk = S[('mamba', L)].reshape(nm, dh).sum(1).topk(kn).indices.sort().values.tolist()
        ch = torch.cat([torch.arange(h*dh, (h+1)*dh) for h in hk])
        z, x, B, C, dt = sd[p+'in_proj.weight'].split([D, D, N, N, nm], 0)
        sd[p+'in_proj.weight'] = torch.cat([z[ch], x[ch], B, C, dt[hk]], 0)
        cw, cb = sd[p+'conv1d.weight'], sd[p+'conv1d.bias']
        sd[p+'conv1d.weight'] = torch.cat([cw[ch], cw[D:]], 0); sd[p+'conv1d.bias'] = torch.cat([cb[ch], cb[D:]], 0)
        for a in ('A_log', 'D', 'dt_bias'): sd[p+a] = sd[p+a][hk]
        sd[p+'out_proj.weight'] = sd[p+'out_proj.weight'][:, ch]
    cfg = copy.deepcopy(cfg); cfg.mamba_n_heads = kn; cfg.mamba_d_ssm = kn*dh; return sd, cfg
def prune_attn(sd, cfg, r, method, S, rng):
    sd = dict(sd); nq = cfg.num_attention_heads; nkv = cfg.num_key_value_heads; hd = cfg.head_dim; nrep = nq//nkv; kr = round(nrep*(1-r))
    for L in range(cfg.num_hidden_layers):
        p = f'model.layers.{L}.self_attn.'; sc = S[('attn', L)].reshape(nq, hd).sum(1); hk = []
        for gi in range(nkv):
            hs = list(range(gi*nrep, (gi+1)*nrep))
            hk += sorted(rng.sample(hs, kr)) if method == 'random' else sorted(sorted(hs, key=lambda h: -sc[h].item())[:kr])
        ch = torch.cat([torch.arange(h*hd, (h+1)*hd) for h in hk])
        sd[p+'q_proj.weight'] = sd[p+'q_proj.weight'][ch]; sd[p+'o_proj.weight'] = sd[p+'o_proj.weight'][:, ch]
    cfg = copy.deepcopy(cfg); cfg.num_attention_heads = kr*nkv; return sd, cfg
OPS = {'mlp': prune_mlp, 'mamba': prune_mamba, 'attn': prune_attn}
def nparams(sd): return sum(v.numel() for k, v in sd.items() if k != 'lm_head.weight')
if __name__ == '__main__':
    sd0, cfg0 = load(); sd0.pop('lm_head.weight', None)
    if os.path.exists('prune_ref.pt'): ref = torch.load('prune_ref.pt')
    else:
        m = AutoModelForCausalLM.from_pretrained('.', dtype=torch.float32).eval()
        ref = {'plogp': [torch.log_softmax(m(torch.tensor([i])).logits[0], -1) for i in PID], 'gen': gen(m)}
        ref['orig_eval'] = evaluate(m, ref); torch.save(ref, 'prune_ref.pt'); del m; gc.collect()
        print('orig', {k: v for k, v in ref['orig_eval'].items() if k != 'gen_text'}, flush=True)
    S = calib_stats(sd0, cfg0)
    jobs = [a for a in sys.argv[1:]]
    for job in jobs:   # job = axis:method:rate  (axis may be all)
        axis, method, rate = job.split(':'); r = float(rate); rng = random.Random(0)
        t = time.time(); sd, cfg = sd0, cfg0
        for ax in (['mlp', 'attn', 'mamba'] if axis == 'all' else [axis]):
            sd, cfg = OPS[ax](sd, cfg, r, method if not (axis == 'all' and method == 'merge') else 'importance', S, rng)
        m, _ = build(sd, cfg); res = evaluate(m, ref); res.update(job=job, params=nparams(sd), frac=nparams(sd)/nparams(sd0), secs=time.time()-t)
        print(json.dumps(res, ensure_ascii=False), flush=True)
        with open('prune_results.jsonl', 'a') as f: f.write(json.dumps(res, ensure_ascii=False)+'\n')
        del m, sd; gc.collect()
