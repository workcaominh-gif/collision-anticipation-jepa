"""Alert-aware per-horizon collision head, on CPU from cached features (no GPU).

Nexar gives time_of_alert A (human "danger visible" time, median 1.43 s before the crash E).
A crash-video window ending at t < A - g that has E in (t, t+h] is unforeseeable -> MASKED from the loss
(instead of labelled positive). A 6th output d = "danger visible now" (A <= t < E) is trained too.

  python fcw_horizon_alert.py fit P     # curves for head P  (current feature only), label modes base / g0 / g0.5
  python fcw_horizon_alert.py fit Ih    # curves for head Ih (current + imagined(+h) + one-hot h)
  python fcw_horizon_alert.py analyze   # 2-fold cross-fit selection, eval sets 1/2, bootstrap, Nexar cuts, report, ckpt

Env: FEATS (feats_imag.npz), META (dir with positive.csv), OUTDIR (curves), same protocol as fcw_horizon_head.py crossfit.
"""
import json, os, sys, time
import numpy as np

HORIZONS = (1, 2, 3, 4, 5)
FEATS = os.environ.get("FEATS", "work/feats_imag.npz")
META = os.environ.get("META", "data/nexar-train-meta")
WORK = os.environ.get("WORK", "/tmp/alert_work")
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results", "fcw")
CKPT = os.path.join(HERE, "ckpt_local", "horizon_head_alert.pt")
MODES = {"base": None, "g0": 0.0, "g0.5": 0.5}
EPOCHS, LRS, SEEDS = 20, (1e-3, 3e-3), (0, 1)


def load():
    import pandas as pd
    z = np.load(FEATS); d = {k: z[k] for k in z.files}
    for k in ("feat", "cur", "imag"): d[k] = d[k].astype(np.float32)
    A = {}
    p = pd.read_csv(f"{META}/positive.csv")
    for r in p.to_dict("records"): A[os.path.splitext(str(r["file_name"]))[0]] = float(r["time_of_alert"])
    t, E, lab = d["t"], d["E"], d["label"]
    d["A"] = np.array([A.get(v, np.nan) if l else np.nan for v, l in zip(d["vid"], lab)])
    d["Y"] = np.stack([((lab == 1) & (E > t) & (E <= t + h)).astype(np.float32) for h in HORIZONS], 1)
    d["D"] = ((lab == 1) & (d["A"] <= t) & (t < E)).astype(np.float32)
    return d


def targets(d, mode):
    """returns Y6 (N,6) and weight mask W (N,6)"""
    Y6 = np.concatenate([d["Y"], d["D"][:, None]], 1); W = np.ones_like(Y6)
    g = MODES[mode]
    if g is not None:
        unf = (d["label"] == 1) & (d["t"] < d["A"] - g)
        W[:, :5][unf[:, None] & (d["Y"] > 0)] = 0.0
    return Y6, W


def make_head(variant, hidden=256, drop=0.2):
    import torch, torch.nn as nn
    din = 384 if variant == "P" else 384 * 2 + 6
    net = nn.Sequential(nn.LayerNorm(din), nn.Dropout(drop), nn.Linear(din, hidden), nn.GELU(), nn.Dropout(drop),
                        nn.Linear(hidden, 6 if variant == "P" else 1))

    class Head(nn.Module):
        def __init__(s):
            super().__init__(); s.net = net; s.variant = variant

        def forward(s, cur, imag):  # -> logits B x 6 (5 horizons + danger-now)
            if variant == "P": return s.net(cur)
            B = cur.shape[0]
            im = torch.cat([imag, torch.zeros(B, 1, 384, device=cur.device)], 1)  # row 6 (danger-now) sees no imagination
            eye = torch.eye(6, device=cur.device).unsqueeze(0).expand(B, -1, -1)
            return s.net(torch.cat([cur.unsqueeze(1).expand(-1, 6, -1), im, eye], 2)).squeeze(-1)
    return Head()


def train_one(variant, mode, lr, seed, d, tr, va, epochs, keep_val=True):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    Y6, W = targets(d, mode)
    g = torch.tensor
    Ct, It, Yt, Wt = g(d["cur"][tr]), g(d["imag"][tr]), g(Y6[tr]), g(W[tr])
    head = make_head(variant)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05)
    pos = (Yt * Wt).sum(0).clamp(min=1); neg = ((1 - Yt) * Wt).sum(0)
    pw = (neg / pos).sqrt().clamp(max=10.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=EPOCHS * (len(Ct) // 512 + 1))
    out = []
    if va is not None: Cv, Iv = g(d["cur"][va]), g(d["imag"][va])
    for ep in range(epochs):
        head.train(); p = torch.randperm(len(Ct))
        for s in range(0, len(Ct), 512):
            b = p[s:s + 512]
            l = torch.nn.functional.binary_cross_entropy_with_logits(head(Ct[b], It[b]), Yt[b], pos_weight=pw, reduction="none")
            loss = (l * Wt[b]).sum() / Wt[b].sum().clamp(min=1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        if va is not None:
            head.eval()
            with torch.no_grad(): out.append(torch.sigmoid(head(Cv, Iv)).numpy().astype(np.float32))
    return head, (np.stack(out) if out else None)


def split(d):
    tr = np.nonzero(d["split"] == "train")[0]; va = np.nonzero(d["split"] == "val")[0]
    rng = np.random.RandomState(0)
    tr_s = tr[(d["label"][tr] == 1) | (rng.rand(len(tr)) < 0.25)]  # same sampling as fcw_horizon_head.py
    return tr_s, va


def fit_stage(variant):
    import torch
    torch.set_num_threads(4)
    d = load(); tr_s, va = split(d); os.makedirs(WORK, exist_ok=True)
    t0 = time.time()
    for mode in MODES:
        C = []
        for lr in LRS:
            for seed in SEEDS:
                _, c = train_one(variant, mode, lr, seed, d, tr_s, va, EPOCHS)
                C.append(c.astype(np.float16)); print(variant, mode, lr, seed, f"{(time.time()-t0)/60:.1f} min", flush=True)
        np.save(f"{WORK}/curves_{variant}_{mode}.npy", np.stack(C))  # (runs, epochs, nval, 6)
    print("FIT DONE", flush=True)


# ------------------------------------------------------------------ metrics


def ap_fast(y, s):
    o = np.argsort(-s, kind="stable"); yy = y[o]
    tp = np.cumsum(yy); n = yy.sum()
    return float((tp / np.arange(1, len(yy) + 1))[yy > 0].sum() / n) if n > 0 else float("nan")


def mean_ap(Y, S, M=None):
    r = []
    for i in range(Y.shape[1]):
        m = np.ones(len(Y), bool) if M is None else M[:, i]
        if Y[m, i].sum() > 0: r.append(ap_fast(Y[m, i], S[m, i]))
    return float(np.mean(r))


def analyze():
    import torch
    from sklearn.metrics import average_precision_score
    torch.set_num_threads(4)
    d = load(); tr_s, va = split(d)
    vv = d["vid"][va]; tv, Ev, Av = d["t"][va], d["E"][va], d["A"][va]; lab = d["label"][va]
    Yv = d["Y"][va]; Dv = d["D"][va]
    old = 1 / (1 + np.exp(-d["logit"][va]))
    # eval masks: set1 = all windows; set2 = drop crash positives with t < A
    M1 = np.ones_like(Yv, bool); M2 = ~((Yv > 0) & (tv < Av)[:, None])
    uv = np.unique(vv); vlab = {u: int(lab[vv == u][0]) for u in uv}
    frng = np.random.RandomState(123); fold = {}
    for l in (0, 1):
        g = [u for u in uv if vlab[u] == l]; frng.shuffle(g)
        for k, u in enumerate(g): fold[u] = k % 2
    wf = np.array([fold[u] for u in vv])
    # out-of-fold scores per (variant, mode, selection criterion)
    curves = {(v, m): np.load(f"{WORK}/curves_{v}_{m}.npy").astype(np.float32) for v in ("P", "Ih") for m in MODES}
    oof, chosen = {}, {}
    for (v, m), C in curves.items():
        for crit, M in (("s1", M1), ("s2", M2)):
            if crit == "s2" and m == "base": continue
            o = np.zeros((len(va), 6), np.float32)
            for sel, ev in ((0, 1), (1, 0)):
                a, b = wf == sel, wf == ev
                best = (-1, None)
                for r in range(C.shape[0]):
                    for ep in range(C.shape[1]):
                        ap = mean_ap(Yv[a], C[r, ep][a][:, :5], M[a])
                        if ap > best[0]: best = (ap, (r, ep))
                r, ep = best[1]; o[b] = C[r, ep][b]
                chosen[f"{v}_{m}_{crit}_sel{sel}"] = dict(run=int(r), epoch=int(ep + 1), sel_meanAP=best[0])
            oof[(v, m, crit)] = o
    names = list(oof)
    nm = lambda k: f"{k[0]}|{k[1]}|{k[2]}"
    uvl = list(uv); groups = [np.nonzero(vv == u)[0] for u in uvl]
    brng = np.random.RandomState(0)
    boots = [np.concatenate([groups[i] for i in brng.randint(0, len(uvl), len(uvl))]) for _ in range(1000)]

    def pct(x): return [float(q) for q in np.nanpercentile(x, [2.5, 97.5])]
    res = {"per_horizon": {}, "chosen": chosen}
    scores_h = {"old": lambda i: old}
    for k in names: scores_h[nm(k)] = (lambda kk: (lambda i: oof[kk][:, i]))(k)
    for si, (sname, M) in enumerate((("set1_original_y", M1), ("set2_foreseeable", M2))):
        res["per_horizon"][sname] = {}
        for i, h in enumerate(HORIZONS):
            y = Yv[:, i]; m = M[:, i]
            r = dict(pos_windows=int(y[m].sum()), n_windows=int(m.sum()))
            for sn, f in scores_h.items(): r[sn] = ap_fast(y[m], f(i)[m])
            bs = {sn: [] for sn in scores_h}
            for ix in boots:
                mi = ix[m[ix]]
                if y[mi].sum() == 0: continue
                for sn, f in scores_h.items(): bs[sn].append(ap_fast(y[mi], f(i)[mi]))
            bs = {k: np.array(v) for k, v in bs.items()}
            r["CI"] = {}
            for sn in scores_h:
                if sn == "old": continue
                r["CI"][sn] = dict(vs_old=[r[sn] - r["old"], pct(bs[sn] - bs["old"])])
                kk = sn.split("|")
                if kk[1] != "base":
                    bsn = f"{kk[0]}|base|s1"; r["CI"][sn]["vs_base_labels"] = [r[sn] - r[bsn], pct(bs[sn] - bs[bsn])]
            res["per_horizon"][sname][f"{h}s"] = r
        res["per_horizon"][sname]["mean"] = {sn: float(np.mean([res["per_horizon"][sname][f"{h}s"][sn] for h in HORIZONS])) for sn in scores_h}
        print(sname, json.dumps(res["per_horizon"][sname]["mean"]), flush=True)
    # danger-visible-now output
    dres = {"prevalence": float(Dv.mean()), "pos_windows": int(Dv.sum()), "old_head": ap_fast(Dv, old)}
    for k in names: dres[nm(k)] = ap_fast(Dv, oof[k][:, 5])
    res["danger_now_AP"] = dres
    # Nexar-style cuts
    sel = {c: [] for c in (0.5, 1.0, 1.5)}; normal = []
    for u, g in zip(uvl, groups):
        if vlab[u] == 0: normal.append((u, g[np.argmax(tv[g])])); continue
        for c in sel:
            ok = g[tv[g] <= Ev[g][0] - c + 1e-6]
            if len(ok): sel[c].append((u, ok[np.argmax(tv[ok])]))
    cand = {"old_head": old}
    for k in names:
        cand[f"{nm(k)}|P2s"] = oof[k][:, 1]; cand[f"{nm(k)}|danger_now"] = oof[k][:, 5]
    def cutmean(sc, w):
        aps = []
        for c in sel:
            pi = [j for u, j in sel[c] for _ in range(w.get(u, 0))]; ni = [j for u, j in normal for _ in range(w.get(u, 0))]
            if not pi or not ni: continue
            aps.append(ap_fast(np.r_[np.ones(len(pi)), np.zeros(len(ni))], np.r_[sc[pi], sc[ni]]))
        return aps
    w1 = {u: 1 for u in uvl}
    cuts = {k: dict(AP_per_cut=dict(zip(map(str, sel), map(float, cutmean(s, w1)))), mean3=float(np.mean(cutmean(s, w1)))) for k, s in cand.items()}
    bm = {k: [] for k in cand}
    for _ in range(1000):
        w = {}
        for j in brng.randint(0, len(uvl), len(uvl)): w[uvl[j]] = w.get(uvl[j], 0) + 1
        for k, s in cand.items(): bm[k].append(np.mean(cutmean(s, w)))
    for k in cand:
        if k != "old_head": cuts[k]["delta_vs_old_mean3"] = [cuts[k]["mean3"] - cuts["old_head"]["mean3"], pct(np.array(bm[k]) - np.array(bm["old_head"]))]
    cuts["n_collision_per_cut"] = {str(c): len(v) for c, v in sel.items()}; cuts["n_normal"] = len(normal)
    res["nexar_style_cuts"] = cuts
    # ship best aware head: best by set2 mean AP among aware models, retrain on train with config chosen on all val
    mset = res["per_horizon"]["set2_foreseeable"]["mean"]
    best = max((k for k in names if k[1] != "base"), key=lambda k: mset[nm(k)])
    v, m, crit = best; C = curves[(v, m)]; M = M1 if crit == "s1" else M2
    bi = max(((r, ep) for r in range(C.shape[0]) for ep in range(C.shape[1])), key=lambda p: mean_ap(Yv, C[p[0], p[1]][:, :5], M))
    lr = LRS[bi[0] // len(SEEDS)]; seed = SEEDS[bi[0] % len(SEEDS)]
    head, _ = train_one(v, m, lr, seed, d, tr_s, None, bi[1] + 1)
    os.makedirs(os.path.dirname(CKPT), exist_ok=True)
    torch.save(dict(state_dict=head.state_dict(), variant=v, label_mode=m, lr=lr, seed=seed, epochs=int(bi[1] + 1),
                    outputs="5 horizons (1..5 s) + danger-visible-now", hidden=256, drop=0.2), CKPT)
    res["shipped"] = dict(model=nm(best), lr=lr, seed=seed, epochs=int(bi[1] + 1))
    json.dump(res, open(f"{RES}/horizon_alert_val.json", "w"), indent=1)
    print("ANALYZE DONE", res["shipped"], flush=True)


if __name__ == "__main__":
    fit_stage(sys.argv[2]) if sys.argv[1] == "fit" else analyze()
