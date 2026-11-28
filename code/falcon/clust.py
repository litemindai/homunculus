from prune import *
def q4(W):  # symmetric int4 per output row, codes -7..7
    s = W.abs().amax(1, keepdim=True).clamp_min(1e-12)/7
    c = torch.round(W/s).clamp(-8, 7); return c, s
def quant_all(sd):
    sd = dict(sd)
    for k, v in sd.items():
        if v.ndim == 2 and 'layers.' in k and k.endswith('.weight'):
            c, s = q4(v); sd[k] = c*s
    return sd
def dup_count(sd0, cfg):
    out = {}
    tot = {'gu_codes': 0, 'gu_deq': 0, 'down_codes': 0, 'N': 0, 'gu_fp': 0}
    for L in range(cfg.num_hidden_layers):
        p = f'model.layers.{L}.feed_forward.'; gt, up, dn = sd0[p+'gate_proj.weight'], sd0[p+'up_proj.weight'], sd0[p+'down_proj.weight']
        H = gt.shape[0]
        cg, sg = q4(gt); cu, su = q4(up); cd, sdn = q4(dn.T.contiguous())
        codes = torch.cat([cg, cu], 1); deq = torch.cat([cg*sg, cu*su], 1)
        tot['gu_codes'] += H - len({tuple(r.tolist()) for r in codes}); tot['gu_deq'] += H - len({tuple(r.tolist()) for r in deq})
        tot['gu_fp'] += H - len({tuple(r.tolist()) for r in torch.cat([gt, up], 1)})
        tot['down_codes'] += H - len({tuple(r.tolist()) for r in cd}); tot['N'] += H
    return tot
def kmeans(X, K, it=15, seed=0):
    g = torch.Generator().manual_seed(seed); N = X.shape[0]
    C = X[torch.randperm(N, generator=g)[:1]]
    d = torch.cdist(X, C).squeeze(1)**2
    for _ in range(K-1):
        i = torch.multinomial(d/d.sum(), 1, generator=g); C = torch.cat([C, X[i]]); d = torch.minimum(d, ((X-X[i])**2).sum(1))
    for _ in range(it):
        a = torch.cdist(X, C).argmin(1)
        cnt = torch.zeros(K).index_add_(0, a, torch.ones(N)); Cn = torch.zeros_like(C).index_add_(0, a, X)
        ok = cnt > 0; C[ok] = Cn[ok]/cnt[ok, None]
    return torch.cdist(X, C).argmin(1)
def cluster_mlp(sd, cfg, r, feat):
    sd = dict(sd); H = cfg.intermediate_size; K = round(H*(1-r))
    for L in range(cfg.num_hidden_layers):
        p = f'model.layers.{L}.feed_forward.'; gt, up, dn = sd[p+'gate_proj.weight'], sd[p+'up_proj.weight'], sd[p+'down_proj.weight']
        X = torch.cat([gt, up] + ([dn.T*1.0] if feat == 'gud' else []), 1)
        a = kmeans(X, K); ks = sorted(set(a.tolist())); m = {k: i for i, k in enumerate(ks)}
        ng, nu, nd = [], [], []
        for k in ks:
            mem = (a == k).nonzero().flatten()
            ng.append(gt[mem].mean(0)); nu.append(up[mem].mean(0)); nd.append(dn[:, mem].sum(1))
        sd[p+'gate_proj.weight'], sd[p+'up_proj.weight'], sd[p+'down_proj.weight'] = torch.stack(ng), torch.stack(nu), torch.stack(nd, 1)
    return sd
RF = torch.stack([tr[i:i+SEQ] for i in torch.randint(0, len(tr)-SEQ, (96,), generator=torch.Generator().manual_seed(11))])
def acts(m, cfg, X):  # neuron activation profiles: list per layer [tokens, H]
    out = [[] for _ in range(cfg.num_hidden_layers)]; hs = []
    for L in range(cfg.num_hidden_layers):
        hs.append(m.model.layers[L].feed_forward.down_proj.register_forward_pre_hook(lambda mod, inp, L=L: out[L].append(inp[0].reshape(-1, inp[0].shape[-1]).clone())))
    for i in range(0, len(X), 8): m(X[i:i+8])
    for h in hs: h.remove()
    return [torch.cat(o) for o in out]
def cluster_act(sd, cfg, r, A):
    sd = dict(sd); H = cfg.intermediate_size; K = round(H*(1-r))
    for L in range(cfg.num_hidden_layers):
        p = f'model.layers.{L}.feed_forward.'; gt, up, dn = sd[p+'gate_proj.weight'], sd[p+'up_proj.weight'], sd[p+'down_proj.weight']
        a = kmeans(A[L].T.contiguous(), K); ks = sorted(set(a.tolist())); ng, nu, nd = [], [], []
        for k in ks:
            mem = (a == k).nonzero().flatten(); ng.append(gt[mem].mean(0)); nu.append(up[mem].mean(0)); nd.append(dn[:, mem].sum(1))
        sd[p+'gate_proj.weight'], sd[p+'up_proj.weight'], sd[p+'down_proj.weight'] = torch.stack(ng), torch.stack(nu), torch.stack(nd, 1)
    return sd
def refit(sd_new, cfg_new, m0, lam=1e-3):
    m1, _ = build(sd_new, cfg_new); nl = cfg_new.num_hidden_layers; G = [None]*nl; B = [None]*nl; hs = []; cap = {}
    for L in range(nl):
        hs.append(m1.model.layers[L].feed_forward.down_proj.register_forward_pre_hook(lambda mod, inp, L=L: cap.__setitem__(('h', L), inp[0].reshape(-1, inp[0].shape[-1]))))
        hs.append(m0.model.layers[L].feed_forward.down_proj.register_forward_hook(lambda mod, inp, out, L=L: cap.__setitem__(('y', L), out.reshape(-1, out.shape[-1]))))
    for i in range(0, len(RF), 8):
        x = RF[i:i+8]; m0(x); m1(x)
        for L in range(nl):
            h, y = cap[('h', L)], cap[('y', L)]
            G[L] = h.T@h if G[L] is None else G[L]+h.T@h; B[L] = h.T@y if B[L] is None else B[L]+h.T@y
    for h in hs: h.remove()
    sd = dict(sd_new)
    for L in range(nl):
        K = G[L].shape[0]; Gr = G[L]+lam*G[L].diagonal().mean()*torch.eye(K)
        sd[f'model.layers.{L}.feed_forward.down_proj.weight'] = torch.linalg.solve(Gr, B[L]).T.contiguous()
    del m1; gc.collect(); return sd
if __name__ == '__main__':
    sd0, cfg0 = load(); sd0.pop('lm_head.weight', None); ref = torch.load('prune_ref.pt')
    m0, _ = build(sd0, cfg0); A = None; S = None
    for job in sys.argv[1:]:   # method[+rf][+q4]:rate   method in gu gud act imp ; or q4
        t = time.time()
        if job == 'q4': sd, cfg = quant_all(sd0), cfg0
        else:
            f, r = job.split(':'); r = float(r); fl = f.split('+'); f = fl[0]; cfg = cfg0
            if f == 'act':
                A = A or acts(m0, cfg0, CAL); sd = cluster_act(sd0, cfg0, r, A)
            elif f == 'imp':
                S = S or calib_stats(sd0, cfg0); sd, cfg = prune_mlp(sd0, cfg0, r, 'importance', S, random.Random(0))
            else: sd = cluster_mlp(sd0, cfg0, r, f)
            if 'rf' in fl: sd = refit(sd, cfg, m0)
            if 'q4' in fl: sd = quant_all(sd)
        m, _ = build(sd, cfg); res = evaluate(m, ref); res.update(job='clust:'+job, params=nparams(sd), frac=nparams(sd)/nparams(sd0), secs=time.time()-t)
        print(json.dumps(res, ensure_ascii=False), flush=True)
        open('clust_results.jsonl', 'a').write(json.dumps(res, ensure_ascii=False)+'\n')
        del m, sd; gc.collect()
