from clust3 import *
def order_perm(A, mode, imp):
    # A: [tokens, H] activation profiles
    X = torch.nn.functional.normalize(A.T - A.T.mean(1, keepdim=True), dim=1)  # [H, tokens]
    if mode == 'pca':
        Xc = X - X.mean(0); U, s, V = torch.pca_lowrank(Xc, q=2, center=False); return (Xc@V[:, 0]).argsort()
    sim = X@X.T; H = X.shape[0]; cur = int(imp.argmax()); seen = torch.zeros(H, dtype=torch.bool); seen[cur] = True; o = [cur]
    for _ in range(H-1):
        s = sim[cur].clone(); s[seen] = -9; cur = int(s.argmax()); seen[cur] = True; o.append(cur)
    return torch.tensor(o)
def pool_matrix(H, K):  # [K,H] overlap of source cell i=[i,i+1) with bin j=[jH/K,(j+1)H/K) scaled to bin coords
    M = torch.zeros(K, H); w = H/K
    for j in range(K):
        a, b = j*w, (j+1)*w
        for i in range(int(a), min(H, int(b)+1)):
            ov = max(0, min(b, i+1)-max(a, i)); M[j, i] = ov
    return M
def interp_model(sd0, cfg0, r, A, S, mode, soft):
    sd = dict(sd0); H = cfg0.intermediate_size; K = round(H*(1-r))
    for L in range(24):
        p = f'model.layers.{L}.feed_forward.'; gt, up, dn = sd0[p+'gate_proj.weight'], sd0[p+'up_proj.weight'], sd0[p+'down_proj.weight']
        perm = order_perm(A[L], mode, S[('mlp', L)]); gt, up, dn = gt[perm], up[perm], dn[:, perm]
        if soft: M = pool_matrix(H, K)
        else:
            M = torch.zeros(K, H); M[(torch.arange(H)*K//H), torch.arange(H)] = 1.0
        Mn = M/M.sum(1, keepdim=True)
        sd[p+'gate_proj.weight'], sd[p+'up_proj.weight'], sd[p+'down_proj.weight'] = Mn@gt, Mn@up, dn@M.T
    cfg = copy.deepcopy(cfg0); cfg.intermediate_size = K; return sd, cfg
if __name__ == '__main__':
    sd0, cfg0 = load(); sd0.pop('lm_head.weight', None); ref = torch.load('prune_ref.pt'); m0, _ = build(sd0, cfg0)
    A = acts(m0, cfg0, CAL); S = {eval(k): v for k, v in torch.load('S.pt').items()}; tot0 = nparams(sd0)
    for job in sys.argv[1:]:   # pca|nn : hard|soft : rate
        t = time.time(); mode, sf, r = job.split(':'); r = float(r)
        sd, cfg = interp_model(sd0, cfg0, r, A, S, mode, sf == 'soft')
        mm, _ = build(sd, cfg); res = evaluate(mm, ref); res.update(job='c4:'+job, frac=nparams(sd)/tot0, secs=time.time()-t)
        print(json.dumps({k: v for k, v in res.items() if k != 'gen_text'}), flush=True)
        open('clust4_results.jsonl', 'a').write(json.dumps(res)+'\n'); del mm, sd; gc.collect()
