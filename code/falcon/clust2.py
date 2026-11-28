from clust import *
import copy
def assign(method, L, sd0, cfg0, r, A, S, rng):
    p = f'model.layers.{L}.feed_forward.'; gt, up, dn = sd0[p+'gate_proj.weight'], sd0[p+'up_proj.weight'], sd0[p+'down_proj.weight']
    H = gt.shape[0]; K = round(H*(1-r))
    if method == 'imp': keep = S[('mlp', L)].topk(K).indices.sort().values; a = torch.full((H,), -1); a[keep] = torch.arange(K); return a, K
    if method == 'rand': keep = torch.tensor(sorted(rng.sample(range(H), K))); a = torch.full((H,), -1); a[keep] = torch.arange(K); return a, K
    if method in ('interp', 'interps'):
        order = torch.arange(H) if method == 'interp' else S[('mlp', L)].argsort(descending=True)
        a = torch.empty(H, dtype=torch.long); a[order] = (torch.arange(H)*K//H); return a, K
    if method == 'act': a = kmeans(A[L].T.contiguous(), K)
    else: a = kmeans(torch.cat([gt, up] + ([dn.T*1.0] if method == 'gud' else []), 1), K)
    ks = sorted(set(a.tolist())); mp = torch.full((H,), -1); 
    for i, k in enumerate(ks): mp[a == k] = i
    return mp, len(ks)
def build_from(sd0, cfg0, method, r, A, S):
    rng = random.Random(0); sd = dict(sd0); Ks = []; groups = []
    for L in range(cfg0.num_hidden_layers):
        a, K = assign(method, L, sd0, cfg0, r, A, S, rng); groups.append(a); Ks.append(K)
    Kmax = max(Ks)
    for L in range(cfg0.num_hidden_layers):
        p = f'model.layers.{L}.feed_forward.'; gt, up, dn = sd0[p+'gate_proj.weight'], sd0[p+'up_proj.weight'], sd0[p+'down_proj.weight']; a = groups[L]
        ng = torch.zeros(Kmax, gt.shape[1]); nu = torch.zeros(Kmax, gt.shape[1]); nd = torch.zeros(dn.shape[0], Kmax)
        for k in range(Ks[L]):
            mem = (a == k).nonzero().flatten()
            if method in ('imp', 'rand'): ng[k], nu[k], nd[:, k] = gt[mem[0]], up[mem[0]], dn[:, mem[0]]
            else: ng[k], nu[k], nd[:, k] = gt[mem].mean(0), up[mem].mean(0), dn[:, mem].sum(1)
        sd[p+'gate_proj.weight'], sd[p+'up_proj.weight'], sd[p+'down_proj.weight'] = ng, nu, nd
    cfg = copy.deepcopy(cfg0); cfg.intermediate_size = Kmax
    return sd, cfg, groups
def roundtrip(sd0, sd, groups):
    per = []
    for L, a in enumerate(groups):
        p = f'model.layers.{L}.feed_forward.'; gt, up, dn = sd0[p+'gate_proj.weight'], sd0[p+'up_proj.weight'], sd0[p+'down_proj.weight']
        ng, nu, nd = sd[p+'gate_proj.weight'], sd[p+'up_proj.weight'], sd[p+'down_proj.weight']
        H = gt.shape[0]; cnt = torch.bincount(a[a >= 0], minlength=nd.shape[1]).float().clamp_min(1)
        ok = a >= 0; ai = a.clamp_min(0)
        wg = torch.where(ok[:, None], ng[ai], torch.zeros(1)); wu = torch.where(ok[:, None], nu[ai], torch.zeros(1)); wd = torch.where(ok[None, :], nd[:, ai]/cnt[ai][None, :], torch.zeros(1))
        eg = torch.cat([gt-wg, up-wu], 1); e0 = torch.cat([gt, up], 1)
        per.append({'rel_gu': (eg.norm()/e0.norm()).item(), 'max_gu': eg.abs().max().item(), 'mean_gu': eg.abs().mean().item(), 'rel_down': ((dn-wd).norm()/dn.norm()).item(), 'max_down': (dn-wd).abs().max().item(), 'mean_down': (dn-wd).abs().mean().item()})
    return per
def svd_model(sd0, cfg0, r):
    sd = dict(sd0); H, d = cfg0.intermediate_size, cfg0.hidden_size; k = max(1, int((1-r)*H*d/(H+d))); per = []
    for L in range(cfg0.num_hidden_layers):
        e = {}
        for nm, key in (('gu_g', 'gate_proj'), ('gu_u', 'up_proj'), ('dn', 'down_proj')):
            W = sd0[f'model.layers.{L}.feed_forward.{key}.weight']; U, s, Vh = torch.linalg.svd(W, full_matrices=False)
            Wk = (U[:, :k]*s[:k])@Vh[:k]; sd[f'model.layers.{L}.feed_forward.{key}.weight'] = Wk; e[nm] = ((W-Wk).norm()/W.norm()).item(); e[nm+'_max'] = (W-Wk).abs().max().item()
        per.append({'rel_gu': (e['gu_g']+e['gu_u'])/2, 'rel_down': e['dn'], 'max_gu': max(e['gu_g_max'], e['gu_u_max']), 'max_down': e['dn_max']})
    return sd, per, k
if __name__ == '__main__':
    sd0, cfg0 = load(); sd0.pop('lm_head.weight', None); ref = torch.load('prune_ref.pt')
    m0, _ = build(sd0, cfg0); A = acts(m0, cfg0, CAL); S = calib_stats(sd0, cfg0); torch.save({str(k): v for k, v in S.items()}, 'S.pt')
    tot0 = nparams(sd0); L0 = cfg0.num_hidden_layers; H, d = cfg0.intermediate_size, cfg0.hidden_size
    for job in sys.argv[1:]:   # method[+rf]:rate | svd:rate | q4
        t = time.time(); f, r = job.split(':'); r = float(r); fl = f.split('+'); f = fl[0]; rt = None; extra = {}
        if f == 'svd':
            sd, rt, k = svd_model(sd0, cfg0, r); cfg = cfg0; frac = (tot0 - L0*3*(H*d - k*(H+d)))/tot0; extra['rank'] = k
        else:
            sd, cfg, groups = build_from(sd0, cfg0, f, r, A, S)
            if 'rf' in fl: sd = refit(sd, cfg, m0)
            rt = roundtrip(sd0, sd, groups); frac = nparams(sd)/tot0
            if cfg.intermediate_size != round(H*(1-r)): extra['K_uneven'] = cfg.intermediate_size
        m, _ = build(sd, cfg); res = evaluate(m, ref); res.update(job='c2:'+job, frac=frac, secs=time.time()-t, rt=rt, **extra)
        print(json.dumps({k: v for k, v in res.items() if k not in ('rt', 'gen_text')}), flush=True)
        open('clust2_results.jsonl', 'a').write(json.dumps(res, ensure_ascii=False)+'\n')
        del m, sd; gc.collect()
