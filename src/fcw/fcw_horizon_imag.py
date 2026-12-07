"""Does the per-horizon collision head get better when it reads the A+ predictor's IMAGINED future tokens?

  python fcw_horizon_imag.py features   # one decode of every train/val video (same windows as fcw_horizon_head.py);
                                        # per window: pooled 384-d feature, original head logit, current tokens mean (384),
                                        # imagined tokens for +1..+5 s mean-pooled over the 64 tokens (5 x 384)
                                        # -> work/feats_imag/feats_imag.npz
  python fcw_horizon_imag.py train      # heads P / I / Ih / Io, 2-fold cross-fit on the 150 val videos, bootstrap, audit

Imagination is fed exactly as pretrain() does: zc = tokens(net, window)  (bf16 autocast, the student itself, not the EMA),
zp = Predictor(nh=5)(zc, h-1) for h = 1..5. Never modifies anything of fcw_horizon_head.py / its files. test-* untouched.
"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np

CODE = "third_party"
RAW = "data/nexar_raw"
import subprocess
FEATS = "work/feats_imag/feats_imag.npz"
OUT = "work/out_imag"
CKPT = "work/out/versionAplus_final.pt"
PRED = "work/out_imag/pred_stage1.pt"
HORIZONS = (1, 2, 3, 4, 5)
FPS, STRIDE, FR = 8, 4, 16
sys.path.insert(0, "work")


def meta_table():
    import pandas as pd
    split = json.load(open(f"{CODE}/split.json"))
    rows = {}
    for label, name in ((1, "positive"), (0, "negative")):
        m = pd.read_csv(f"{RAW}/train/{name}/metadata.csv")
        col = "file_name" if "file_name" in m.columns else m.columns[0]
        for r in m.to_dict("records"):
            vid = os.path.splitext(os.path.basename(str(r[col])))[0]
            ev = r.get("time_of_event")
            rows[vid] = dict(label=label, E=float(ev) if label and ev == ev else None,
                             path=f"{RAW}/train/{name}/{os.path.basename(str(r[col]))}")
    return {v: dict(r, split=split[v]) for v, r in rows.items() if v in split and split[v] in ("train", "val")}


def decode(item):
    vid, path = item
    cmd = ["ffmpeg", "-loglevel", "error", "-threads", "2", "-i", path, "-vf", "fps=8,scale=224:224:flags=area",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    n = len(raw) // (224 * 224 * 3)
    return vid, np.frombuffer(raw[: n * 224 * 224 * 3], np.uint8).reshape(n, 224, 224, 3)


def features():
    import torch
    import torch.nn.functional as F
    torch.set_num_threads(4)
    sys.path.insert(0, CODE)
    import fcw_student as S, fcw_jepa_self as J
    dev = torch.device("cuda")
    model = J.load_student(CKPT, dev).eval()
    net = model.net
    net.with_cp = False
    pred = J.Predictor(nh=5).to(dev)
    pred.load_state_dict(torch.load(PRED, map_location=dev)); pred.eval()
    meta = meta_table(); ids = sorted(meta)
    print(len(ids), "videos", flush=True)
    C, Fe, L, IM, V, T, E, SP, LB = [], [], [], [], [], [], [], [], []
    t0 = time.time()
    with Pool(12) as pool, torch.no_grad():
        for k, (vid, arr) in enumerate(pool.imap(decode, [(i, meta[i]["path"]) for i in ids])):
            m = meta[vid]
            ends = np.arange(FR - 1, len(arr), STRIDE)
            if m["label"]:
                ends = ends[ends / FPS < m["E"]]
            if len(ends) == 0:
                continue
            for s in range(0, len(ends), 96):
                e = ends[s:s + 96]
                x = torch.from_numpy(np.stack([arr[i - FR + 1:i + 1] for i in e])).to(dev)
                xp = S.prep(x)
                with torch.autocast("cuda", dtype=torch.float16):
                    f = net.forward_features(xp)
                    lg = net.head(f).float().reshape(-1)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    zc = J.tokens(net, xp)
                    zp = torch.stack([pred(zc, h).float().mean(1) for h in range(5)], 1)  # B x 5 x 384
                Fe.append(f.float().cpu().numpy().astype(np.float16)); L.append(lg.cpu().numpy())
                C.append(zc.mean(1).cpu().numpy().astype(np.float16)); IM.append(zp.cpu().numpy().astype(np.float16))
            n = len(ends)
            V += [vid] * n; T.append(ends / FPS); E += [m["E"] if m["E"] is not None else -1.0] * n
            SP += [m["split"]] * n; LB += [m["label"]] * n
            if k % 25 == 0:
                print(k, vid, n, f"{(time.time() - t0) / 60:.1f} min", flush=True)
    os.makedirs(os.path.dirname(FEATS), exist_ok=True)
    np.savez(FEATS, feat=np.concatenate(Fe), logit=np.concatenate(L), cur=np.concatenate(C), imag=np.concatenate(IM),
             vid=np.array(V), t=np.concatenate(T), E=np.array(E), split=np.array(SP), label=np.array(LB))
    print("FEATURES DONE", len(V), "windows", flush=True)


# ----------------------------------------------------------------------------- heads


def load_feats():
    z = np.load(FEATS)
    d = {k: z[k] for k in z.files}
    for k in ("feat", "cur", "imag"):
        d[k] = d[k].astype(np.float32)
    t, E, lab = d["t"], d["E"], d["label"]
    d["Y"] = np.stack([((lab == 1) & (E > t) & (E <= t + h)).astype(np.float32) for h in HORIZONS], 1)
    return d


def make_head(variant, hidden=256, drop=0.2):
    import torch, torch.nn as nn
    din = {"P": 384, "I": 384 * 6, "Io": 384 * 5, "Ih": 384 * 2 + 5}[variant]
    net = nn.Sequential(nn.LayerNorm(din), nn.Dropout(drop), nn.Linear(din, hidden), nn.GELU(), nn.Dropout(drop),
                        nn.Linear(hidden, 5 if variant != "Ih" else 1))

    class Head(nn.Module):
        def __init__(s):
            super().__init__(); s.net = net; s.variant = variant

        def forward(s, cur, imag):  # cur B x 384, imag B x 5 x 384 -> logits B x 5
            if variant == "P":
                return s.net(cur)
            if variant == "I":
                return s.net(torch.cat([cur, imag.flatten(1)], 1))
            if variant == "Io":
                return s.net(imag.flatten(1))
            B = cur.shape[0]  # Ih: horizon-matched, shared MLP + one-hot horizon
            eye = torch.eye(5, device=cur.device).unsqueeze(0).expand(B, -1, -1)
            x = torch.cat([cur.unsqueeze(1).expand(-1, 5, -1), imag, eye], 2)
            return s.net(x).squeeze(-1)
    return Head()


def mean_ap(Y, S):
    from sklearn.metrics import average_precision_score
    return float(np.mean([average_precision_score(Y[:, i], S[:, i]) for i in range(Y.shape[1]) if Y[:, i].sum() > 0]))


def fit_curve(variant, lr, seed, d, tr, va, dev, perm, epochs=30):
    """Per-epoch val scores (epochs x n_val x 5); imagined variants also with the imagined vectors shuffled over val windows."""
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    g = lambda a: torch.tensor(a, device=dev)
    Ct, It, Yt = g(d["cur"][tr]), g(d["imag"][tr]), g(d["Y"][tr])
    Cv, Iv = g(d["cur"][va]), g(d["imag"][va]); Ivs = Iv[g(perm)]
    head = make_head(variant).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05)
    pos = Yt.sum(0).clamp(min=1); pw = ((len(Yt) - pos) / pos).sqrt().clamp(max=10.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=epochs * (len(Ct) // 512 + 1))
    out, outs = [], []
    for ep in range(epochs):
        head.train(); p = torch.randperm(len(Ct), device=dev)
        for s in range(0, len(Ct), 512):
            b = p[s:s + 512]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(Ct[b], It[b]), Yt[b], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        head.eval()
        with torch.no_grad():
            out.append(torch.sigmoid(head(Cv, Iv)).cpu().numpy())
            if variant != "P":
                outs.append(torch.sigmoid(head(Cv, Ivs)).cpu().numpy())
    sd = {k: v.clone() for k, v in head.state_dict().items()}
    return np.stack(out), (np.stack(outs) if outs else None)


def train():
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    torch.set_num_threads(4)
    dev = torch.device("cuda")
    d = load_feats()
    tr = np.nonzero(d["split"] == "train")[0]; va = np.nonzero(d["split"] == "val")[0]
    rng = np.random.RandomState(0)
    tr_s = tr[(d["label"][tr] == 1) | (rng.rand(len(tr)) < 0.25)]  # same sampling as fcw_horizon_head.py
    vv = d["vid"][va]; Yv = d["Y"][va]; old = 1 / (1 + np.exp(-d["logit"][va]))
    uv = np.unique(vv); vlab = {u: int(d["label"][va][vv == u][0]) for u in uv}
    frng = np.random.RandomState(0); fold = {}
    for lab in (0, 1):
        g = [u for u in uv if vlab[u] == lab]; frng.shuffle(g)
        for k, u in enumerate(g): fold[u] = k % 2
    wf = np.array([fold[u] for u in vv])
    perm = np.random.RandomState(7).permutation(len(va))  # imagined vectors shuffled across ALL val windows
    info = dict(train_videos=int(len(set(d["vid"][tr]))), val_videos=int(len(uv)), train_windows_used=int(len(tr_s)),
                val_windows=int(len(va)), val_pos_videos=int(sum(vlab.values())),
                val_pos_windows_per_horizon=[int(Yv[:, i].sum()) for i in range(5)],
                fold_videos=[int(sum(1 for u in uv if fold[u] == k)) for k in (0, 1)])
    print(info, flush=True)
    variants = ("P", "I", "Ih", "Io")
    curves = {v: [] for v in variants}
    for v in variants:
        for lr in (1e-3, 3e-3):
            for seed in (0, 1, 2):
                c, cs = fit_curve(v, lr, seed, d, tr_s, va, dev, perm)
                curves[v].append((lr, seed, c, cs))
                print(v, lr, seed, f"final-ep mean AP {mean_ap(Yv, c[-1]):.4f}", flush=True)
    oof = {v: np.zeros_like(Yv) for v in variants}; oof_sh = {v: np.zeros_like(Yv) for v in variants}; chosen = {}
    for v in variants:
        for sel, ev in ((0, 1), (1, 0)):
            a, b = wf == sel, wf == ev
            best = (-1, None)
            for ci, (lr, seed, C, _) in enumerate(curves[v]):
                for ep in range(C.shape[0]):
                    ap = mean_ap(Yv[a], C[ep][a])
                    if ap > best[0]: best = (ap, (ci, ep))
            ci, ep = best[1]; oof[v][b] = curves[v][ci][2][ep][b]
            if curves[v][ci][3] is not None: oof_sh[v][b] = curves[v][ci][3][ep][b]
            chosen[f"{v}_sel{sel}_eval{ev}"] = dict(lr=curves[v][ci][0], seed=curves[v][ci][1], epoch=ep + 1, sel_meanAP=best[0])
    sc = dict(P=oof["P"], I=oof["I"], Ih=oof["Ih"], Io=oof["Io"], old=np.repeat(old[:, None], 5, 1))
    groups = [np.nonzero(vv == u)[0] for u in uv]
    brng = np.random.RandomState(0)
    boots = [np.concatenate([groups[i] for i in brng.randint(0, len(uv), len(uv))]) for _ in range(1000)]
    ap = lambda y, s: average_precision_score(y, s)
    res = {}
    for i, h in enumerate(HORIZONS):
        y = Yv[:, i]; r = dict(pos_windows=int(y.sum()), prevalence=float(y.mean()))
        for k, s in sc.items():
            r[k] = dict(AP=float(ap(y, s[:, i])), AUC=float(roc_auc_score(y, s[:, i])))
        bs = {k: [] for k in sc}
        for ix in boots:
            if y[ix].sum() == 0: continue
            for k, s in sc.items(): bs[k].append(ap(y[ix], s[ix, i]))
        bs = {k: np.array(v) for k, v in bs.items()}
        for k in ("I", "Ih", "Io"):
            for base in ("P", "old"):
                df = bs[k] - bs[base]
                r[f"d{k}_minus_{base}"] = dict(dAP=r[k]["AP"] - r[base]["AP"], CI95=[float(x) for x in np.percentile(df, [2.5, 97.5])])
        df = bs["P"] - bs["old"]
        r["dP_minus_old"] = dict(dAP=r["P"]["AP"] - r["old"]["AP"], CI95=[float(x) for x in np.percentile(df, [2.5, 97.5])])
        res[f"{h}s"] = r; print(h, json.dumps(r), flush=True)
    mean = {k: float(np.mean([res[f"{h}s"][k]["AP"] for h in HORIZONS])) for k in sc}
    print("mean AP", mean, flush=True)
    imag_vars = ("I", "Ih", "Io"); best_v = max(imag_vars, key=lambda v: mean[v])
    audit = {}
    for v in imag_vars:
        audit[v] = {f"{h}s": dict(AP=float(ap(Yv[:, i], oof[v][:, i])), AP_shuffled=float(ap(Yv[:, i], oof_sh[v][:, i]))) for i, h in enumerate(HORIZONS)}
        audit[v]["mean"] = dict(AP=float(np.mean([audit[v][f"{h}s"]["AP"] for h in HORIZONS])),
                                AP_shuffled=float(np.mean([audit[v][f"{h}s"]["AP_shuffled"] for h in HORIZONS])))
    # final head to ship: best imagination variant, config chosen on ALL val (as in fcw_horizon_head.train) -> weights only
    ci, ep = max(((ci, ep) for ci in range(len(curves[best_v])) for ep in range(30)),
                 key=lambda p: mean_ap(Yv, curves[best_v][p[0]][2][p[1]]))
    lr, seed = curves[best_v][ci][0], curves[best_v][ci][1]
    torch.manual_seed(seed)
    print("retrain best", best_v, lr, seed, "epochs", ep + 1, flush=True)
    sd = retrain(best_v, lr, seed, ep + 1, d, tr_s, dev)
    os.makedirs(OUT, exist_ok=True)
    torch.save(dict(state_dict=sd, variant=best_v, lr=lr, seed=seed, epochs=ep + 1, horizons=HORIZONS, hidden=256, drop=0.2,
                    inputs="cur = mean of 64 current tokens (384); imag = predictor(+1..+5 s) mean over tokens (5x384)"), f"{OUT}/horizon_head_imag.pt")
    json.dump(dict(info=info, mean_AP=mean, best_imag_variant=best_v, per_horizon=res, audit_shuffled_imagination=audit, chosen=chosen,
                   encoder_sha256="48f362c1...5083 == aplus/student_stage1.pt (state dict identical file)",
                   note="all numbers out-of-fold on the 150 val videos (2-fold cross-fit, config by half-selection); test-* untouched"),
              open(f"{OUT}/horizon_imag_val.json", "w"), indent=1)
    print("TRAIN DONE", flush=True)


def retrain(variant, lr, seed, epochs, d, tr, dev):
    import torch
    torch.manual_seed(seed)
    g = lambda a: torch.tensor(a, device=dev)
    Ct, It, Yt = g(d["cur"][tr]), g(d["imag"][tr]), g(d["Y"][tr])
    head = make_head(variant).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=0.05)
    pos = Yt.sum(0).clamp(min=1); pw = ((len(Yt) - pos) / pos).sqrt().clamp(max=10.0)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=30 * (len(Ct) // 512 + 1))
    for ep in range(epochs):
        head.train(); p = torch.randperm(len(Ct), device=dev)
        for s in range(0, len(Ct), 512):
            b = p[s:s + 512]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(Ct[b], It[b]), Yt[b], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return {k: v.cpu() for k, v in head.state_dict().items()}


if __name__ == "__main__":
    {"features": features, "train": train}[sys.argv[1]]()
