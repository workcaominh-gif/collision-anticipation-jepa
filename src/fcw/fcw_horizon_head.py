"""Per-horizon collision head ("collision within 1..5 s") on the FROZEN Version A+ encoder.

Stages (run on code dir third_party, split data/split.json):
  python fcw_horizon_head.py features   # decode every train/val video whole (8 fps, 224 px), 16-frame windows,
                                        # stride 0.5 s, cache the encoder's pooled feature (384-d, the exact input of the
                                        # original crash head) + the original head's logit -> work/feats/feats.npz
  python fcw_horizon_head.py train      # train small heads on train ids, select on val ids, evaluate on val ids only

The original crash head (Student.net.head) is never modified; the new head is an extra output.
test-public / test-private are never read.
"""
import glob, json, os, subprocess, sys, time
from multiprocessing import Pool
import numpy as np

CODE = "third_party"
RAW = "data/nexar_raw"
FEATS = "work/feats/feats.npz"
OUT = "work/out"
CKPT = "work/out/versionAplus_final.pt"
HORIZONS = (1, 2, 3, 4, 5)
FPS, STRIDE, FR = 8, 4, 16  # stride 4 frames = 0.5 s
CTX = (4, 8, 16)  # context offsets in frames (0.5, 1, 2 s earlier) for the optional context head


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
    torch.set_num_threads(4)
    sys.path.insert(0, CODE)
    import fcw_student as S, fcw_jepa_self as J
    dev = torch.device("cuda")
    model = J.load_student(CKPT, dev).eval()
    meta = meta_table()
    ids = sorted(meta)
    print(len(ids), "videos", flush=True)
    F, L, V, T, E, SP, LB = [], [], [], [], [], [], []
    t0 = time.time()
    with Pool(12) as pool, torch.no_grad():
        for k, (vid, arr) in enumerate(pool.imap(decode, [(i, meta[i]["path"]) for i in ids])):
            m = meta[vid]
            ends = np.arange(FR - 1, len(arr), STRIDE)
            if m["label"]:
                ends = ends[ends / FPS < m["E"]]
            if len(ends) == 0:
                continue
            for s in range(0, len(ends), 48):
                e = ends[s:s + 48]
                x = torch.from_numpy(np.stack([arr[i - FR + 1:i + 1] for i in e])).to(dev)
                with torch.autocast("cuda", dtype=torch.float16):
                    f = model.net.forward_features(S.prep(x))
                    lg = model.net.head(f).float().reshape(-1)
                F.append(f.float().cpu().numpy().astype(np.float16)); L.append(lg.cpu().numpy())
            n = len(ends)
            V += [vid] * n; T.append(ends / FPS); E += [m["E"] if m["E"] is not None else -1.0] * n
            SP += [m["split"]] * n; LB += [m["label"]] * n
            if k % 25 == 0:
                print(k, vid, n, f"{(time.time() - t0) / 60:.1f} min", flush=True)
    os.makedirs(os.path.dirname(FEATS), exist_ok=True)
    np.savez(FEATS, feat=np.concatenate(F), logit=np.concatenate(L), vid=np.array(V), t=np.concatenate(T),
             E=np.array(E), split=np.array(SP), label=np.array(LB))
    print("FEATURES DONE", len(V), "windows", flush=True)


# ----------------------------------------------------------------------------- head


def load_feats():
    z = np.load(FEATS)
    d = {k: z[k] for k in z.files}
    d["feat"] = d["feat"].astype(np.float32)
    # horizon labels y_h = 1 if t < E <= t+h (positives only; windows with t >= E were dropped)
    t, E, lab = d["t"], d["E"], d["label"]
    d["Y"] = np.stack([((lab == 1) & (E > t) & (E <= t + h)).astype(np.float32) for h in HORIZONS], 1)
    # context features: the window feature 0.5/1/2 s earlier in the same video (the first window repeats itself)
    idx = np.arange(len(t))
    ctx = []
    for off in CTX:
        j = idx - off // STRIDE
        ok = (j >= 0)
        j = np.where(ok, j, idx)
        ok = ok & (d["vid"][j] == d["vid"])
        ctx.append(d["feat"][np.where(ok, j, idx)])
    d["ctx"] = np.concatenate(ctx, 1)
    return d


def make_head(cfg, din):
    import torch.nn as nn
    import torch

    class Head(nn.Module):
        def __init__(s):
            super().__init__()
            h, p = cfg["hidden"], cfg["drop"]
            s.net = nn.Sequential(nn.LayerNorm(din), nn.Dropout(p), nn.Linear(din, h), nn.GELU(), nn.Dropout(p),
                                  nn.Linear(h, len(HORIZONS)))
            s.mono = cfg["mono"]

        def forward(s, x):  # logits (B, 5); mono: cumulative sum of non-negative increments -> nondecreasing in h
            z = s.net(x)
            if s.mono:
                z = z[:, :1] * 0 + torch.cumsum(torch.nn.functional.softplus(z), 1) - 4.0
            return z
    return Head()


def fit(cfg, d, tr, va, seed, dev, epochs=30):
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    X = d["ctx_in"] if cfg["ctx"] else d["feat"]
    Xt = torch.tensor(X[tr], device=dev); Yt = torch.tensor(d["Y"][tr], device=dev)
    Xv = torch.tensor(X[va], device=dev)
    head = make_head(cfg, X.shape[1]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    pos = Yt.sum(0).clamp(min=1); pw = ((len(Yt) - pos) / pos).sqrt().clamp(max=cfg["pw_cap"])  # sqrt-balanced pos_weight
    steps = epochs * (len(Xt) // 512 + 1); sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=steps)
    best = (-1, None, 0)
    for ep in range(epochs):
        head.train(); perm = torch.randperm(len(Xt), device=dev)
        for s in range(0, len(Xt), 512):
            b = perm[s:s + 512]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(Xt[b]), Yt[b], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        head.eval()
        with torch.no_grad():
            sv = torch.sigmoid(head(Xv)).cpu().numpy()
        ap = mean_ap(d["Y"][va], sv)
        if ap > best[0]:
            best = (ap, {k: v.clone() for k, v in head.state_dict().items()}, ep + 1)
    return best, head


def mean_ap(Y, S):
    from sklearn.metrics import average_precision_score
    return float(np.mean([average_precision_score(Y[:, i], S[:, i]) for i in range(Y.shape[1]) if Y[:, i].sum() > 0]))


def train():
    import torch
    from sklearn.metrics import average_precision_score, roc_auc_score
    torch.set_num_threads(4)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    d = load_feats()
    d["ctx_in"] = np.concatenate([d["feat"], d["ctx"]], 1)
    tr = np.nonzero(d["split"] == "train")[0]; va = np.nonzero(d["split"] == "val")[0]
    # train sampling: keep every window of positive videos; subsample negative-video windows to 25% (fixed seed), pos_weight does the rest
    rng = np.random.RandomState(0)
    keep = (d["label"][tr] == 1) | (rng.rand(len(tr)) < 0.25)
    tr_s = tr[keep]
    info = dict(train_videos=int(len(set(d["vid"][tr]))), val_videos=int(len(set(d["vid"][va]))),
                train_windows=int(len(tr)), train_windows_used=int(len(tr_s)), val_windows=int(len(va)),
                val_pos_videos=int(len(set(d["vid"][va][d["label"][va] == 1]))),
                val_pos_windows_per_horizon=[int(d["Y"][va][:, i].sum()) for i in range(5)],
                feature="fc_norm(mean over 16x14x14 tokens) of frozen A+ VideoMAEv2 ViT-S = 384-d input of the original head")
    print(info, flush=True)
    grid = [dict(hidden=h, drop=p, lr=lr, wd=0.05, mono=m, ctx=c, pw_cap=10.0)
            for c in (False, True) for m in (False, True) for h in (256,) for p in (0.2,) for lr in (1e-3, 3e-3)]
    results, best_all = [], None
    for cfg in grid:
        for seed in (0, 1, 2):
            (ap, sd, ep), head = fit(cfg, d, tr_s, va, seed, dev)
            results.append(dict(cfg=cfg, seed=seed, val_meanAP=ap, epoch=ep))
            print(cfg, seed, f"valAP {ap:.4f} ep {ep}", flush=True)
            if best_all is None or ap > best_all[0]:
                best_all = (ap, sd, cfg, seed, ep)
    ap, sd, cfg, seed, ep = best_all
    head = make_head(cfg, (d["ctx_in"] if cfg["ctx"] else d["feat"]).shape[1]).to(dev); head.load_state_dict(sd); head.eval()
    X = d["ctx_in"] if cfg["ctx"] else d["feat"]
    with torch.no_grad():
        Sv = torch.sigmoid(head(torch.tensor(X[va], device=dev))).cpu().numpy()
    # also the best plain (no-context) config for transparency
    plain = max((r for r in results if not r["cfg"]["ctx"]), key=lambda r: r["val_meanAP"])
    Yv = d["Y"][va]; base = 1 / (1 + np.exp(-d["logit"][va])); vids = d["vid"][va]
    uv = np.unique(vids); groups = [np.nonzero(vids == u)[0] for u in uv]
    brng = np.random.RandomState(0); per = {}
    boots = [np.concatenate([groups[i] for i in brng.randint(0, len(uv), len(uv))]) for _ in range(1000)]
    for i, h in enumerate(HORIZONS):
        y, a, b = Yv[:, i], Sv[:, i], base
        ap_n, ap_o = average_precision_score(y, a), average_precision_score(y, b)
        diffs = []
        for ix in boots:
            if y[ix].sum() == 0: continue
            diffs.append(average_precision_score(y[ix], a[ix]) - average_precision_score(y[ix], b[ix]))
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        per[f"{h}s"] = dict(pos_windows=int(y.sum()), prevalence=float(y.mean()),
                            new_AP=float(ap_n), new_AUC=float(roc_auc_score(y, a)),
                            old_AP=float(ap_o), old_AUC=float(roc_auc_score(y, b)),
                            const_AP=float(y.mean()), const_AUC=0.5,
                            dAP=float(ap_n - ap_o), dAP_CI95=[float(lo), float(hi)], boot_n=len(diffs))
        print(h, per[f"{h}s"], flush=True)
    os.makedirs(OUT, exist_ok=True)
    torch.save(dict(state_dict=sd, config=cfg, din=int(X.shape[1]), horizons=HORIZONS, seed=seed, epoch=ep,
                    feature="A+ encoder pooled 384-d" + (" + feats 0.5/1/2 s earlier" if cfg["ctx"] else "")),
               f"{OUT}/horizon_head.pt")
    json.dump(dict(info=info, selected=dict(cfg=cfg, seed=seed, epoch=ep, val_meanAP=ap), best_plain=plain,
                   per_horizon=per, all_runs=results,
                   note="selection and evaluation both on the val ids (config grid x 3 seeds, epoch by val mean AP): optimistic by a small selection bias; test-public/private untouched"),
              open(f"{OUT}/horizon_head.json", "w"), indent=1)
    print("TRAIN DONE", flush=True)


def fit_curve(cfg, d, tr, va, seed, dev, epochs=30):
    """Like fit(), but returns the val-window scores after EVERY epoch (epochs x n_val x 5), for cross-fitting."""
    import torch
    torch.manual_seed(seed); np.random.seed(seed)
    X = d["ctx_in"] if cfg["ctx"] else d["feat"]
    Xt = torch.tensor(X[tr], device=dev); Yt = torch.tensor(d["Y"][tr], device=dev); Xv = torch.tensor(X[va], device=dev)
    head = make_head(cfg, X.shape[1]).to(dev)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    pos = Yt.sum(0).clamp(min=1); pw = ((len(Yt) - pos) / pos).sqrt().clamp(max=cfg["pw_cap"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=epochs * (len(Xt) // 512 + 1))
    out = []
    for ep in range(epochs):
        head.train(); perm = torch.randperm(len(Xt), device=dev)
        for s in range(0, len(Xt), 512):
            b = perm[s:s + 512]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(head(Xt[b]), Yt[b], pos_weight=pw)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        head.eval()
        with torch.no_grad():
            out.append(torch.sigmoid(head(Xv)).cpu().numpy())
    return np.stack(out)


def crossfit():
    import torch
    from sklearn.metrics import average_precision_score
    torch.set_num_threads(4)
    dev = torch.device("cuda")
    d = load_feats(); d["ctx_in"] = np.concatenate([d["feat"], d["ctx"]], 1)
    tr = np.nonzero(d["split"] == "train")[0]; va = np.nonzero(d["split"] == "val")[0]
    rng = np.random.RandomState(0)
    tr_s = tr[(d["label"][tr] == 1) | (rng.rand(len(tr)) < 0.25)]
    vv = d["vid"][va]; Yv = d["Y"][va]; old = 1 / (1 + np.exp(-d["logit"][va]))
    uv = np.unique(vv); vlab = {u: int(d["label"][va][vv == u][0]) for u in uv}
    frng = np.random.RandomState(123); fold = {}
    for lab in (0, 1):
        g = [u for u in uv if vlab[u] == lab]; frng.shuffle(g)
        for k, u in enumerate(g): fold[u] = k % 2
    wf = np.array([fold[u] for u in vv])
    grid = [dict(hidden=256, drop=0.2, lr=lr, wd=0.05, mono=m, ctx=c, pw_cap=10.0)
            for c in (False, True) for m in (False, True) for lr in (1e-3, 3e-3)]
    curves = [(cfg, seed, fit_curve(cfg, d, tr_s, va, seed, dev)) for cfg in grid for seed in (0, 1, 2)]
    print("curves done", flush=True)
    oof = np.zeros_like(Yv); chosen = {}
    for sel, ev in ((0, 1), (1, 0)):
        a, b = wf == sel, wf == ev
        best = (-1, None)
        for ci, (cfg, seed, C) in enumerate(curves):
            for ep in range(C.shape[0]):
                ap = mean_ap(Yv[a], C[ep][a])
                if ap > best[0]: best = (ap, (ci, ep))
        ci, ep = best[1]; oof[b] = curves[ci][2][ep][b]
        chosen[f"select_on_fold{sel}_eval_on_fold{ev}"] = dict(cfg=curves[ci][0], seed=curves[ci][1], epoch=ep + 1, sel_meanAP=best[0])
    groups = [np.nonzero(vv == u)[0] for u in uv]
    brng = np.random.RandomState(0)
    boots = [np.concatenate([groups[i] for i in brng.randint(0, len(uv), len(uv))]) for _ in range(1000)]
    res = dict(folds=dict(n_videos=[int(sum(1 for u in uv if fold[u] == k)) for k in (0, 1)]), chosen=chosen, per_horizon={})
    for i, h in enumerate(HORIZONS):
        y = Yv[:, i]; an, ao = average_precision_score(y, oof[:, i]), average_precision_score(y, old)
        df = [average_precision_score(y[ix], oof[ix, i]) - average_precision_score(y[ix], old[ix]) for ix in boots if y[ix].sum() > 0]
        res["per_horizon"][f"{h}s"] = dict(oof_new_AP=float(an), old_AP=float(ao), dAP=float(an - ao), dAP_CI95=[float(x) for x in np.percentile(df, [2.5, 97.5])])
        print(h, res["per_horizon"][f"{h}s"], flush=True)
    # ---- Nexar-style cuts (val videos): collision videos: last window with end <= E - cut; normal: last window of the video
    tv, Ev = d["t"][va], d["E"][va]
    sel = {c: [] for c in (0.5, 1.0, 1.5)}; normal = []
    for u, g in zip(uv, groups):
        if vlab[u] == 0: normal.append(g[np.argmax(tv[g])]); continue
        for c in sel:
            ok = g[tv[g] <= Ev[g][0] - c + 1e-6]
            if len(ok): sel[c].append((u, ok[np.argmax(tv[ok])]))
    scores = {"a_old_head": old, "b_new_P2s": oof[:, 1], "c_avg": (old + oof[:, 1]) / 2}
    def cut_aps(name, vset):  # vset: set of video ids to include (bootstrap handled by weights below)
        pass
    def mean3(sc, vids_w):  # vids_w: dict video -> multiplicity
        aps = []
        for c in sel:
            P = [(u, w) for u, w in ((u, vids_w.get(u, 0)) for u, _ in sel[c]) if w]
            idx = {u: j for u, j in sel[c]}
            pi = np.concatenate([[idx[u]] * w for u, w in P]).astype(int) if P else np.array([], int)
            ni = np.concatenate([[normal[k]] * vids_w.get(uv_n[k], 0) for k in range(len(normal))]).astype(int)
            if len(pi) == 0 or len(ni) == 0: continue
            y = np.r_[np.ones(len(pi)), np.zeros(len(ni))]; s = np.r_[sc[pi], sc[ni]]
            aps.append(average_precision_score(y, s))
        return aps
    uv_n = [u for u in uv if vlab[u] == 0]
    base = {u: 1 for u in uv}
    cuts = {}
    for k, sc in scores.items():
        aps = mean3(sc, base); cuts[k] = dict(AP_per_cut=dict(zip(map(str, sel), map(float, aps))), mean3=float(np.mean(aps)))
    cuts["n_collision_videos_per_cut"] = {str(c): len(v) for c, v in sel.items()}; cuts["n_normal_videos"] = len(normal)
    brng = np.random.RandomState(1); d_ba, d_ca = [], []
    for _ in range(1000):
        pick = brng.randint(0, len(uv), len(uv)); w = {}
        for j in pick: w[uv[j]] = w.get(uv[j], 0) + 1
        m = {k: np.mean(mean3(sc, w)) for k, sc in scores.items()}
        d_ba.append(m["b_new_P2s"] - m["a_old_head"]); d_ca.append(m["c_avg"] - m["a_old_head"])
    cuts["delta_b_minus_a_mean3"] = dict(value=cuts["b_new_P2s"]["mean3"] - cuts["a_old_head"]["mean3"], CI95=[float(x) for x in np.percentile(d_ba, [2.5, 97.5])])
    cuts["delta_c_minus_a_mean3"] = dict(value=cuts["c_avg"]["mean3"] - cuts["a_old_head"]["mean3"], CI95=[float(x) for x in np.percentile(d_ca, [2.5, 97.5])])
    res["nexar_style_cuts"] = cuts
    print(json.dumps(cuts, indent=1), flush=True)
    j = json.load(open(f"{OUT}/horizon_head.json")); j["crossfit_2fold_val"] = res; json.dump(j, open(f"{OUT}/horizon_head.json", "w"), indent=1)
    print("CROSSFIT DONE", flush=True)


if __name__ == "__main__":
    {"features": features, "train": train, "crossfit": crossfit}[sys.argv[1]]()
