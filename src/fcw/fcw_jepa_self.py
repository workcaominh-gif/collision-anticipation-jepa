"""Latent world model in the student's OWN feature space (V-JEPA recipe, NO outside teacher), then collision risk from it.

Stage 1  python fcw_jepa_self.py pretrain --init student.pt --out DIR [--minutes 180]
  context  = the student's tokens for a 16-frame window (8 fps, 2 s), pooled to 4 x 4 x 4 = 64 tokens x 384, layer-normalised
  target   = an EMA copy of the student encoder (stop-grad) on the window that ends +1, +2, +3 s later (separate pass: no leakage)
  predictor= 4-layer transformer, horizon embedding, context tokens + learned query tokens -> 64 future tokens
  loss     = smooth-L1(prediction, target tokens) + small anchor (student's present tokens vs the frozen INITIAL student)
  data     = Nexar TRAIN-folder videos only (split.json 'train'), last 24 s decoded at 8 fps (decode_long.py);
             the gate uses split.json 'val' videos (held-out train folds), never the official test.
  gate     = predicted-vs-actual cosine against the copy-current baseline, logged for +1/+2/+3 s (pass: >=10% lower error at +1 s).
Stage 2  python fcw_jepa_self.py stage2 --init stage1_student.pt --pred stage1_pred.pt --mode R1|R2|R3|R4 --seed 0 --out DIR
  risk head over [current tokens | predicted +1/+2/+3 s tokens]; time-horizon loss (collision within 1/2/3 s) + main risk loss.
  R1 random (capacity-matched) predictor, risk loss only; R2 pretrained predictor, risk only; R3 = R2 + future loss; R4 = predicted tokens only.
  Audits at the end of each run on the val folds: reversed frames, shuffled frames, predictor tokens zeroed.
Report   python fcw_jepa_self.py report --runs DIR1,DIR2 --out report_jepa_self  (official test, ONCE)
"""

import argparse
import copy
import glob
import json
import math
import os
import pickle
import random
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "third_party")
import fcw_student as S  # noqa: E402

LONG = "work/nexar_long224"
SPLIT = "data/split.json"
HZ = (8, 16, 24)  # frames ahead at 8 fps: +1, +2, +3 s
UNION = 40  # context window frames 0..15, target windows end at 15 + 8h  (= 16 + 8 * max horizon)
HORIZONS = (1, 2, 3)  # seconds
HW = (1.0, 1.0, 1.0)  # loss weight per horizon


def configure(horizons=(1, 2, 3), weights=None):
    """Set the horizon globals (pretrain only; stage2 / report keep the 3-horizon defaults)."""
    global HZ, UNION, HORIZONS, HW
    horizons = tuple(int(h) for h in horizons)
    assert horizons == tuple(range(1, len(horizons) + 1)), "horizons must be 1..N seconds"
    weights = tuple(float(w) for w in weights) if weights else (1.0,) * len(horizons)
    assert len(weights) == len(horizons), "--hz-weights needs one weight per horizon"
    HORIZONS, HW = horizons, weights
    HZ = tuple(8 * h for h in horizons)
    UNION = 16 + 8 * max(horizons)
NTOK, DIM = 64, 384
MOM0, MOM1 = 0.996, 0.9999


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def drive_copy(paths, dest):
    """Optional off-box mirroring of checkpoints: set MIRROR_CMD (a shell command prefix, e.g. 'rclone copy') to enable."""
    cmd = os.environ.get("MIRROR_CMD")
    if not cmd:
        return
    for p in paths:
        subprocess.run(cmd.split() + [str(p), str(dest)], capture_output=True)


# ----------------------------------------------------------------------------- data


def parse_sources(spec, default_split=None):
    """'DIR[:SPLITFILE][@WEIGHT],...' -> [(dir, splitfile or None, weight)]"""
    out = []
    for e in [e for e in spec.split(",") if e.strip()]:
        w = 1.0
        if "@" in e:
            e, ws_ = e.rsplit("@", 1); w = float(ws_)
        sp = None
        if ":" in e:
            e, sp = e.split(":", 1)
        out.append((e, sp, w))
    return out


class LongClips(torch.utils.data.IterableDataset):
    """Random UNION-frame windows from long 8 fps jpg caches. part: 'train' or 'val'.
    sources: 'DIR[:SPLITFILE][@WEIGHT],...' (default: the Nexar cache + split.json, weight 1). A source with a split file keeps the
    stems whose entry == part; a source without one uses every pkl. A source is drawn by weight, then a file inside it.
    Files with fewer frames than the union window are skipped (counted in the log)."""

    def __init__(self, part, seed=0, fixed=0, sources=None, sources_file=""):
        self.union = UNION; self.part = part; self.sources_file = sources_file
        if sources_file and os.path.exists(sources_file):
            sources = open(sources_file).read().strip() or sources
        spec = parse_sources(sources) if sources else [(LONG, SPLIT, 1.0)]
        self.groups, self.weights = [], []
        for d, spf, w in spec:
            fs = sorted(glob.glob(f"{d}/*.pkl"))
            if spf and os.path.exists(spf):
                sp = json.load(open(spf))
                fs2 = [f for f in fs if sp.get(Path(f).stem) == part]
                fs = fs2 if (fs2 or not sources_file) else fs  # live mode: a growing folder whose split file lags uses every finished pkl
            if fs:
                self.groups.append(fs); self.weights.append(w)
            else:
                print(f"WARNING: no {part} clips in {d}", flush=True)
        self.files = [f for g in self.groups for f in g]
        self.seed, self.fixed = seed, fixed
        assert self.files, f"no long clips for {part}"

    def pick(self, rng, groups=None):
        groups = self.groups if groups is None else groups
        if len(groups) == 1:  # same rng stream as the single-source original
            return rng.choice(groups[0])
        k = rng.choices(range(len(groups)), weights=[self.weights[i] for i in range(len(groups))])[0]
        return rng.choice(groups[k])

    @staticmethod
    def sample(f, rng, union=None):
        union = union or UNION
        z = pickle.load(open(f, "rb"))
        n = len(z["jpg"])
        if n < union:
            return None  # too short for the union window
        s = rng.randint(0, n - union)  # context end e = s + 15, last target end e + 8 * max_h = s + union - 1
        fr = [cv2.imdecode(np.frombuffer(z["jpg"][k], np.uint8), cv2.IMREAD_COLOR)[:, :, ::-1] for k in range(s, s + union)]
        return torch.from_numpy(np.ascontiguousarray(np.stack(fr)))

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        if self.fixed:
            for i in range(wid, self.fixed, nw):
                rng = random.Random(self.seed * 100003 + i)
                v = self.sample(self.files[i % len(self.files)], rng, self.union)
                if v is None:  # keep the batch count: fall back to the next long-enough file
                    for j in range(1, len(self.files)):
                        v = self.sample(self.files[(i + j) % len(self.files)], rng, self.union)
                        if v is not None:
                            break
                yield v
            return
        rng = random.Random(self.seed * 7919 + wid * 104729 + int(time.time()))
        groups = [list(g) for g in self.groups]
        skipped = 0; last_reload = time.time(); spec_now = None
        while True:
            if self.sources_file and time.time() - last_reload > 90:  # waterfall: pick up new sources / new files / new weights without a restart
                last_reload = time.time()
                try:
                    spec = open(self.sources_file).read().strip()
                    ng, nw_ = [], []
                    for d, spf, w in parse_sources(spec):
                        if w <= 0:
                            continue
                        fs = sorted(x for x in glob.glob(f"{d}/*.pkl"))
                        if spf and os.path.exists(spf):
                            sp = json.load(open(spf)); fs2 = [x for x in fs if sp.get(Path(x).stem) == self.part]
                            fs = fs2 if fs2 else fs  # a growing folder whose split file lags: use every finished pkl
                        if fs:
                            ng.append(fs); nw_.append(w)
                    if ng:
                        groups, self.weights = ng, nw_
                        if spec != spec_now and wid == 0:
                            print(f"worker 0: sources now {[(Path(g[0]).parent.parent.name, len(g), w) for g, w in zip(ng, nw_)]}", flush=True)
                        spec_now = spec
                except Exception as e:  # never kill training over the live list
                    print(f"worker {wid}: sources reload failed: {e}", flush=True)
            f = self.pick(rng, groups)
            v = self.sample(f, rng, self.union)
            if v is None:
                skipped += 1
                for g in groups:
                    if f in g and len(g) > 1:
                        g.remove(f)
                print(f"worker {wid}: skipped {skipped} file(s) shorter than {self.union} frames (last: {Path(f).name})", flush=True)
                continue
            yield v


def prep_union(x, train):
    """uint8 B x 40 x 224 x 224 x 3 on the device -> float B x 3 x 40 x 224 x 224; one flip / photometric draw per sample."""
    x = x.float() / 255
    if train:
        flip = torch.rand(x.shape[0], device=x.device) < 0.5
        x = torch.where(flip.view(-1, 1, 1, 1, 1), torch.flip(x, dims=[3]), x)
        x = S.photometric(x)
    return ((x - S.MEAN.to(x.device)) / S.STD.to(x.device)).permute(0, 4, 1, 2, 3)


def window(xf, h):
    """h = 0: the context window; h = 1..len(HZ): the window ending +h s later."""
    a = 0 if h == 0 else HZ[h - 1]
    return xf[:, :, a:a + S.FRAMES]


# ----------------------------------------------------------------------------- model parts


def tokens(net, x):
    """VideoMAE-v2 ViT tokens before the final pooling, pooled to 4 x 4 x 4 and layer-normalised: B x 64 x 384."""
    t = net.patch_embed(x)
    t = t + net.pos_embed.expand(t.size(0), -1, -1).type_as(t).to(t.device)
    for blk in net.blocks:
        t = torch.utils.checkpoint.checkpoint(blk, t, use_reentrant=False) if (net.with_cp and torch.is_grad_enabled()) else blk(t)
    B, N, C = t.shape
    t = t.view(B, N // 196, 14, 14, C).permute(0, 4, 1, 2, 3)
    t = F.adaptive_avg_pool3d(t.float(), (4, 4, 4)).flatten(2).transpose(1, 2)
    return F.layer_norm(t, (C,))


class Predictor(nn.Module):
    def __init__(self, dim=DIM, depth=4, heads=6, ff=1024, ntok=NTOK, nh=3):  # nh = number of horizons (hz embedding rows)
        super().__init__()
        self.ntok = ntok
        self.inp = nn.Linear(dim, dim)
        self.pos = nn.Parameter(torch.randn(1, ntok, dim) * 0.02)
        self.q = nn.Parameter(torch.randn(1, ntok, dim) * 0.02)
        self.hz = nn.Embedding(nh, dim)
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(dim, heads, ff, 0.0, "gelu", batch_first=True, norm_first=True)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, ctx, h):  # ctx B x 64 x dim; h in {0, 1, 2} (+1, +2, +3 s)
        c = self.inp(ctx) + self.pos
        q = (self.q + self.pos + self.hz.weight[h].view(1, 1, -1)).expand(ctx.size(0), -1, -1)
        x = torch.cat([c, q], 1)
        for b in self.blocks:
            x = b(x)
        return self.out(self.norm(x[:, self.ntok:]))


def expand_pred_sd(sd, nh):
    """Predictor state dict with fewer horizon rows -> nh rows: old rows copied, new rows = the last old row."""
    sd = dict(sd)
    w = sd["hz.weight"]
    if w.shape[0] > nh:
        raise ValueError(f"checkpoint has {w.shape[0]} horizon rows, run wants {nh}")
    if w.shape[0] < nh:
        sd["hz.weight"] = torch.cat([w, w[-1:].expand(nh - w.shape[0], -1)], 0).contiguous()
    return sd


def load_student(path, device):
    m = S.Student(None, code_dir="third_party").to(device)
    if path:
        m.load_state_dict(torch.load(path, map_location=device))
    return m


def frozen(net):
    net = copy.deepcopy(net).eval()
    net.with_cp = False
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def cos(a, b):
    return F.cosine_similarity(a.float(), b.float(), dim=-1).mean().item()


@torch.no_grad()
def gate(net, ema, pred, device, n=240, batch=8, sources=None):
    """Predicted-vs-actual cosine against the copy-current baseline on held-out train-fold (val) videos, every horizon."""
    net.eval(); pred.eval()
    ds = LongClips("val", seed=1, fixed=n, sources=sources)
    dl = torch.utils.data.DataLoader(ds, batch_size=batch, num_workers=2)
    hs = range(1, len(HZ) + 1)
    acc = {h: dict(p=0.0, c=0.0, lp=0.0, lc=0.0) for h in hs}
    cnt = 0
    for x in dl:
        xf = prep_union(x.to(device), False)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            zc = tokens(net, window(xf, 0))
            for h in hs:
                zt = tokens(ema, window(xf, h))
                zp = pred(zc, h - 1).float()
                acc[h]["p"] += cos(zp, zt) * len(x); acc[h]["c"] += cos(zc, zt) * len(x)
                acc[h]["lp"] += F.smooth_l1_loss(zp, zt).item() * len(x); acc[h]["lc"] += F.smooth_l1_loss(zc, zt).item() * len(x)
        cnt += len(x)
    out = {}
    for h, a in acc.items():
        cp, cc = a["p"] / cnt, a["c"] / cnt
        out[f"+{h}s"] = dict(cos_pred=cp, cos_copy=cc, err_pred=1 - cp, err_copy=1 - cc,
                             rel_gain=((1 - cc) - (1 - cp)) / max(1 - cc, 1e-6),
                             l1_pred=a["lp"] / cnt, l1_copy=a["lc"] / cnt)
    out["gate_pass_+1s"] = bool(out["+1s"]["rel_gain"] >= 0.10)
    net.train(); pred.train()
    return out


# ----------------------------------------------------------------------------- stage 1


def pretrain(a):
    # 2-GPU: torchrun --nproc_per_node 2 ... pretrain  (manual gradient all-reduce; rank 0 decides stop/lr, gates, saves, logs)
    import torch.distributed as dist
    ws = int(os.environ.get("WORLD_SIZE", "1")); rank = int(os.environ.get("RANK", "0")); lr_ = int(os.environ.get("LOCAL_RANK", "0"))
    if ws > 1:
        torch.cuda.set_device(lr_); dist.init_process_group("nccl")
    dev = torch.device(f"cuda:{lr_}" if torch.cuda.is_available() else "cpu")
    global log
    if rank != 0:
        log = lambda *x: None
    if a.mem_fraction:
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed); random.seed(a.seed)
    nh = len(HZ)
    model = load_student(a.init, dev)
    net = model.net
    net.with_cp = a.cp
    anchor = frozen(net)  # always the ORIGINAL student given by --init
    s1 = Path(a.init_stage1) if getattr(a, "init_stage1", "") else None
    if s1 is not None:  # continue from a finished Stage 1: student + predictor, fresh optimizer / clock; EMA starts at that student
        sd = torch.load(s1 / "student_stage1.pt", map_location=dev)
        net.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("net.")})
    ema = frozen(net)
    pred = Predictor(nh=nh).to(dev)
    if s1 is not None:
        pred.load_state_dict(expand_pred_sd(torch.load(s1 / "pred_stage1.pt", map_location=dev), nh))
        log(f"init from stage 1 {s1} (anchor = {a.init or 'random init'})")
    opt = torch.optim.AdamW([{"params": net.parameters(), "lr": a.lr, "base": a.lr},
                             {"params": pred.parameters(), "lr": a.lr * 20, "base": a.lr * 20}], weight_decay=0.05)
    state = dict(step=0, elapsed=0.0, history=[], gates=[], gates2=[])
    ck = out / "ckpt.pt"
    if ck.exists():
        z = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(z["net"]); ema.load_state_dict(z["ema"])
        same_nh = z["pred"]["hz.weight"].shape[0] == nh
        pred.load_state_dict(expand_pred_sd(z["pred"], nh))
        if same_nh:
            opt.load_state_dict(z["opt"])
        else:
            log(f"horizon rows {z['pred']['hz.weight'].shape[0]} -> {nh}: predictor rows expanded, optimizer state reset")
        state = z["state"]; state.setdefault("gates2", []); log(f"resumed at step {state['step']}, {state['elapsed'] / 60:.1f} min done")
    total = a.minutes * 60
    dl = torch.utils.data.DataLoader(LongClips("train", seed=a.seed + state["step"] + 1000 * rank, sources=getattr(a, "long_dirs", "") or None, sources_file=getattr(a, "sources_file", "")), batch_size=a.batch, num_workers=a.workers,
                                     prefetch_factor=4, persistent_workers=True)

    def save(final=False):
        if rank != 0:
            return
        torch.save(dict(net=net.state_dict(), ema=ema.state_dict(), pred=pred.state_dict(), opt=opt.state_dict(), state=state), str(ck) + ".tmp")
        os.replace(str(ck) + ".tmp", ck)
        torch.save({"net." + k: v for k, v in net.state_dict().items()}, out / "student_stage1.pt")
        torch.save(pred.state_dict(), out / "pred_stage1.pt")
        (out / "history.json").write_text(json.dumps(state))
        if a.mirror and (final or not a.no_mirror_mid):
            drive_copy([out / "student_stage1.pt", out / "pred_stage1.pt", out / "history.json"], a.mirror)

    def run_gate(tag):
        if rank != 0:
            return
        def fmt(g):
            return " | ".join(f"{k} pred {v['cos_pred']:.4f} copy {v['cos_copy']:.4f} err-gain {v['rel_gain'] * 100:+.1f}%"
                              for k, v in g.items() if k.startswith("+")) + f" | pass +1s: {g['gate_pass_+1s']}"
        g = gate(net, ema, pred, dev, n=a.gate_n)
        state["gates"].append(dict(step=state["step"], tag=tag, **g))
        log(f"GATE {tag} step {state['step']}: " + fmt(g))
        if getattr(a, "gate_dirs", ""):
            g2 = gate(net, ema, pred, dev, n=a.gate_n, sources=a.gate_dirs)
            state["gates2"].append(dict(step=state["step"], tag=tag, **g2))
            log(f"GATE2 {tag} step {state['step']} [{a.gate_dirs}]: " + fmt(g2))

    if state["step"] == 0:
        run_gate("init")
    if ws > 1:
        log(f"2-GPU data parallel: world {ws}, per-GPU batch {a.batch} (effective {a.batch * ws})")
    t0, last_ck, last_gate = time.time() - state["elapsed"], time.time(), time.time()
    net.train(); pred.train()
    run = dict(f=0.0, a=0.0, n=0, cp=0.0, cc=0.0)
    runh = torch.zeros(nh, device=dev); nh_steps = 0
    wsum = float(sum(HW))
    for x in dl:
        elapsed = time.time() - t0
        frac = elapsed / total
        if ws > 1:  # rank 0's clock decides, so both GPUs take the same lr / momentum and stop on the same step
            sync = torch.tensor([frac, float(bool(a.max_steps and state["step"] >= a.max_steps))], device=dev); dist.broadcast(sync, 0)
            frac = float(sync[0]); elapsed = frac * total
            if sync[1] > 0:
                break
        if frac >= 1:
            break
        warm = min(1.0, state["step"] / 300)
        lrs = 0.5 * (1 + math.cos(math.pi * frac)) * warm
        for g in opt.param_groups:
            g["lr"] = g["base"] * max(lrs, 0.02)
        mom = MOM1 - (MOM1 - MOM0) * 0.5 * (1 + math.cos(math.pi * frac))
        xf = prep_union(x.to(dev, non_blocking=True), True)
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            zc = tokens(net, window(xf, 0))
            with torch.no_grad():
                za = tokens(anchor, window(xf, 0))
                zt = [tokens(ema, window(xf, h)) for h in range(1, nh + 1)]
            lf = 0.0
            lh = []
            for h in range(1, nh + 1):
                zp = pred(zc, h - 1).float()
                l_h = F.smooth_l1_loss(zp, zt[h - 1])
                lh.append(l_h.detach())
                lf = lf + l_h * HW[h - 1] / wsum
            la = F.smooth_l1_loss(zc, za)
            loss = lf + a.anchor * la
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if ws > 1:
            gs = [p.grad for p in list(net.parameters()) + list(pred.parameters()) if p.grad is not None]
            flat = torch._utils._flatten_dense_tensors(gs); dist.all_reduce(flat); flat /= ws
            for g_, f_ in zip(gs, torch._utils._unflatten_dense_tensors(flat, gs)):
                g_.copy_(f_)
        nn.utils.clip_grad_norm_(list(net.parameters()) + list(pred.parameters()), 3.0)
        opt.step()
        with torch.no_grad():
            pe, pn = list(ema.parameters()), list(net.parameters())
            torch._foreach_mul_(pe, mom); torch._foreach_add_(pe, [p.detach() for p in pn], alpha=1 - mom)
        state["step"] += 1
        run["f"] += lf.item(); run["a"] += la.item(); run["n"] += 1
        runh += torch.stack(lh); nh_steps += 1
        if state["step"] % 500 == 0:
            log("horizons " + " ".join(f"+{h}s {v:.4f}" for h, v in zip(HORIZONS, (runh / nh_steps).tolist())) + f" (w {','.join(f'{w:g}' for w in HW)})")
            state["history"].append(dict(step=state["step"], per_horizon=(runh / nh_steps).tolist()))
            runh.zero_(); nh_steps = 0
        if state["step"] % 100 == 0:
            state["history"].append(dict(step=state["step"], min=elapsed / 60, future=run["f"] / run["n"], anchor=run["a"] / run["n"], mom=mom))
            log(f"step {state['step']} {elapsed / 60:.1f}/{a.minutes:.0f} min: future {run['f'] / run['n']:.4f} anchor {run['a'] / run['n']:.4f} ema {mom:.5f}")
            run = dict(f=0.0, a=0.0, n=0, cp=0.0, cc=0.0)
        if a.max_steps and state["step"] >= a.max_steps and ws == 1:
            break
        if time.time() - last_gate > a.gate_every * 60:
            state["elapsed"] = time.time() - t0; run_gate("mid"); last_gate = time.time()
        if time.time() - last_ck > a.ckpt_every * 60:
            state["elapsed"] = time.time() - t0; save(); last_ck = time.time()
    state["elapsed"] = time.time() - t0
    if rank == 0:
        run_gate("final")
        save(final=True)
        (out / "STAGE1_DONE").write_text(json.dumps(state["gates"][-1]))
        log(f"STAGE1 DONE -> {out}")
    if ws > 1:
        dist.barrier()
        dist.destroy_process_group()


# ----------------------------------------------------------------------------- stage 2


class RiskModel(nn.Module):
    """Encoder + predictor + head. Head input: [current | predicted +1 | +2 | +3] tokens (64 each) with a group embedding,
    2 transformer layers and a CLS token -> 4 logits: main risk, collision within 1 s, 2 s, 3 s."""

    def __init__(self, student, pred, use_pred=True, use_cur=True, depth=2):
        super().__init__()
        self.student, self.pred = student, pred
        self.use_pred, self.use_cur = use_pred, use_cur
        self.group = nn.Parameter(torch.randn(4, 1, DIM) * 0.02)
        self.cls = nn.Parameter(torch.zeros(1, 1, DIM))
        self.blocks = nn.ModuleList([nn.TransformerEncoderLayer(DIM, 6, 1024, 0.1, "gelu", batch_first=True, norm_first=True)
                                     for _ in range(depth)])
        self.norm = nn.LayerNorm(DIM)
        self.fc = nn.Linear(DIM, 4)
        self.audit = None  # None | 'zero_pred'

    def encode(self, x):
        return tokens(self.student.net, x)

    def head(self, zc, zp):
        parts = []
        if self.use_cur:
            parts.append(zc + self.group[0])
        if self.use_pred:
            for k in range(3):
                parts.append(torch.zeros_like(zc) if self.audit == "zero_pred" else zp[k] + self.group[k + 1])
        t = torch.cat([self.cls.expand(zc.size(0), -1, -1)] + parts, 1)
        for b in self.blocks:
            t = b(t)
        return self.fc(self.norm(t[:, 0]))

    def logits(self, x):
        zc = self.encode(x)
        zp = [self.pred(zc, k) for k in range(3)] if self.use_pred else None
        return self.head(zc, zp), zc

    def forward(self, x):  # S.validate / S.score_test use this: the main risk logit
        return self.logits(x)[0][:, 0]


class Reverse(nn.Module):
    """Audit wrapper: reverse or shuffle the frame order before the model."""

    def __init__(self, m, kind):
        super().__init__(); self.m, self.kind = m, kind

    def forward(self, x):
        idx = torch.arange(x.shape[2] - 1, -1, -1) if self.kind == "reverse" else torch.randperm(x.shape[2], generator=torch.Generator().manual_seed(0))
        return self.m(x[:, :, idx.to(x.device)])


def stage2(a):
    dev = torch.device("cuda")
    if a.mem_fraction:
        torch.cuda.set_per_process_memory_fraction(a.mem_fraction)
        _o = S.score_windows
        S.score_windows = lambda m, i, d, batch=6: _o(m, i, d, batch=batch)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    name = f"s2_{a.mode}_s{a.seed}"
    if (out / f"{name}.json").exists():
        log(f"{name} already done"); return
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    student = load_student(a.init, dev)
    pred = Predictor().to(dev)
    if a.mode != "R1":  # R1: same-size predictor, random weights (capacity-matched, no future knowledge)
        pred.load_state_dict(torch.load(a.pred, map_location=dev))
    model = RiskModel(student, pred, use_pred=True, use_cur=a.mode != "R4").to(dev)
    model.student.net.with_cp = a.cp
    future = a.mode == "R3"
    ema = frozen(student.net) if future else None
    clips = S.load_cache(a.cache, "train"); val = S.load_cache(a.cache, "val")
    if a.max_steps:
        val = val[:80]
    plan = S._plan(clips)
    enc = [p for n, p in model.named_parameters() if n.startswith("student.")]
    rest = [p for n, p in model.named_parameters() if not n.startswith("student.")]
    opt = torch.optim.AdamW([{"params": enc, "lr": a.lr, "base": a.lr}, {"params": rest, "lr": a.lr * 10, "base": a.lr * 10}], weight_decay=0.05)
    steps_epoch = math.ceil(sum(p[3] for p in plan) / a.batch); total = a.epochs * steps_epoch
    long_iter = None
    if future:
        long_iter = iter(torch.utils.data.DataLoader(LongClips("train", seed=a.seed + 99), batch_size=4, num_workers=2))
    best, step, t0 = dict(score=-1, epoch=0), 0, time.time()
    for epoch in range(a.epochs):
        model.train()
        samples = [(c, random.choice(ends), y) for c, ends, y, draws in plan for _ in range(draws)]
        random.shuffle(samples)
        run = 0.0
        for s in range(0, len(samples), a.batch):
            if a.max_steps and s // a.batch >= a.max_steps:
                break
            part = samples[s:s + a.batch]
            warm = steps_epoch
            sc = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g in opt.param_groups:
                g["lr"] = g["base"] * max(sc, 0.01)
            x = torch.from_numpy(np.stack([S._window(np.load(c["array"], mmap_mode="r"), e) for c, e, _ in part])).to(dev)
            y = torch.tensor([v for _, _, v in part], device=dev)
            tte = torch.tensor([-c["times"][e] for c, e, v in part], device=dev)
            aux = torch.stack([(y > 0.5) & (tte <= h) for h in (1.0, 2.0, 3.0)], 1).float()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                lg, zc = model.logits(S.prep(x, True))
                lg = lg.float()
                loss = F.binary_cross_entropy_with_logits(lg[:, 0], y) + 0.5 * F.binary_cross_entropy_with_logits(lg[:, 1:], aux)
                if future:
                    xl = prep_union(next(long_iter).to(dev), True)
                    zl = tokens(model.student.net, window(xl, 0))
                    with torch.no_grad():
                        zt = [tokens(ema, window(xl, h)) for h in (1, 2, 3)]
                    lf = sum(F.smooth_l1_loss(model.pred(zl, h - 1).float(), zt[h - 1]) for h in (1, 2, 3)) / 3
                    loss = loss + a.future_w * lf
            opt.zero_grad(set_to_none=True); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
            if future:
                with torch.no_grad():
                    pe = list(ema.parameters()); torch._foreach_mul_(pe, 0.999)
                    torch._foreach_add_(pe, [p.detach() for p in model.student.net.parameters()], alpha=0.001)
            run += loss.item() * len(part); step += 1
        m = S.validate(model, val, dev)
        log(f"{name} epoch {epoch + 1}/{a.epochs} loss {run / len(samples):.4f} val mAP {m['mAP_nexar']:.4f} AUC {m['AUC']:.4f} ({(time.time() - t0) / 60:.1f} min)")
        if m["mAP_nexar"] > best["score"]:
            best.update(score=m["mAP_nexar"], epoch=epoch + 1, val=m)
            torch.save(model.state_dict(), out / f"{name}.pt")
    model.load_state_dict(torch.load(out / f"{name}.pt", map_location=dev))
    best["audits"] = {}
    for kind in ("reverse", "shuffle"):
        best["audits"][kind] = S.validate(Reverse(model, kind), val, dev)["mAP_nexar"]
    model.audit = "zero_pred"; best["audits"]["zero_pred"] = S.validate(model, val, dev)["mAP_nexar"]; model.audit = None
    best.update(mode=a.mode, seed=a.seed, minutes=round((time.time() - t0) / 60, 1), init=a.init)
    (out / f"{name}.json").write_text(json.dumps(best))
    log(f"{name} DONE best epoch {best['epoch']} val mAP {best['score']:.4f} audits {best['audits']}")
    # keep only the best seed's weights per mode (disk is tight)
    mine = [dict(json.loads(p.read_text()), p=p) for p in out.glob(f"s2_{a.mode}_s*.json")]
    top = max(mine, key=lambda r: r["score"])
    for r in mine:
        w = r["p"].with_suffix(".pt")
        if r is not top and w.exists():
            w.unlink()


# ----------------------------------------------------------------------------- report (official test, once)


def _scores(model, clips, dev):
    return S.score_test(model, clips, dev)


def report(a):
    import pandas as pd
    from sklearn.metrics import average_precision_score as AP, roc_auc_score
    dev = torch.device("cuda")
    sol = pd.read_csv("data/nexar_raw/solution.csv")
    test = S.load_cache(a.cache, "test-public") + S.load_cache(a.cache, "test-private")
    scores = {}
    base = load_student(a.baseline, dev); scores["baseline_0.907"] = _scores(base, test, dev); del base
    for run in a.runs.split(","):
        out = Path(run)
        if (out / "student_stage1.pt").exists():  # Stage-1 student with its own (untouched) crash head: did learning the future alone help?
            m = load_student(str(out / "student_stage1.pt"), dev); scores[f"{out.name}/stage1_own_head"] = _scores(m, test, dev); del m
        for mode in ("R1", "R2", "R3", "R4"):
            js = [dict(json.loads(p.read_text()), p=p) for p in out.glob(f"s2_{mode}_s*.json")]
            if not js:
                continue
            top = max(js, key=lambda r: r["score"])  # selected on val folds only
            student = load_student(None, dev)
            m = RiskModel(student, Predictor().to(dev), use_cur=mode != "R4").to(dev)
            m.load_state_dict(torch.load(top["p"].with_suffix(".pt"), map_location=dev))
            scores[f"{out.name}/{mode}"] = _scores(m, test, dev)
            scores[f"{out.name}/{mode}"]["_sel"] = dict(seed=top["seed"], val_mAP=top["score"], audits=top.get("audits"), seeds={r["seed"]: r["score"] for r in js})
    ids = {f"{int(i):05d}": k for k, i in enumerate(sol.id)}

    def metrics(s, idx):
        d = sol.iloc[idx].copy(); d["score"] = d.id.map(lambda i: s.get(f"{int(i):05d}", 0.0))
        r = {}
        for u in ("Public", "Private"):
            p = d[d.Usage == u]; r[u.lower()] = float(np.mean([AP(g.target, g.score) for _, g in p.groupby("group") if g.target.nunique() > 1]))
        r["all_mAP"] = float(np.mean([AP(g.target, g.score) for _, g in d.groupby("group") if g.target.nunique() > 1]))
        r["all_AP"] = float(AP(d.target, d.score)); r["AUC"] = float(roc_auc_score(d.target, d.score))
        return r
    full = np.arange(len(sol)); rng = np.random.default_rng(0)
    boots = [rng.choice(full, len(full)) for _ in range(a.boot)]
    res = {}
    bb = [metrics(scores["baseline_0.907"], b) for b in boots]
    for k, s in scores.items():
        sc = {kk: v for kk, v in s.items() if kk != "_sel"}
        r = dict(metrics(sc, full)); r["official"] = S.official(sc, "data/nexar_raw/solution.csv")
        bs = [metrics(sc, b) for b in boots]
        r["ci95"] = {m: [float(np.percentile([x[m] for x in bs], 2.5)), float(np.percentile([x[m] for x in bs], 97.5))] for m in bs[0]}
        r["paired_vs_0.907"] = {m: dict(diff=float(r[m] - res.get("baseline_0.907", r)[m]) if k != "baseline_0.907" else 0.0,
                                        ci95=[float(np.percentile([x[m] - y[m] for x, y in zip(bs, bb)], 2.5)), float(np.percentile([x[m] - y[m] for x, y in zip(bs, bb)], 97.5))])
                                for m in ("public", "private", "all_mAP", "all_AP", "AUC")}
        r["sel"] = s.get("_sel"); res[k] = r
    Path(a.out + ".json").write_text(json.dumps(res, indent=1))
    L = ["# JEPA-self (own-latent world model) -> collision risk: official test, scored once", "",
         "| model | public mAP | private mAP | all mAP | all AP | AUC | d public [CI] | d private [CI] | val mAP (sel seed) | audits rev/shuf/zero |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in res.items():
        p = r["paired_vs_0.907"]; sel = r["sel"] or {}; au = sel.get("audits") or {}
        L.append(f"| {k} | {r['public']:.4f} | {r['private']:.4f} | {r['all_mAP']:.4f} | {r['all_AP']:.4f} | {r['AUC']:.4f} | "
                 f"{p['public']['diff']:+.4f} [{p['public']['ci95'][0]:+.4f},{p['public']['ci95'][1]:+.4f}] | {p['private']['diff']:+.4f} [{p['private']['ci95'][0]:+.4f},{p['private']['ci95'][1]:+.4f}] | "
                 f"{sel.get('val_mAP', float('nan')):.4f} (s{sel.get('seed', '-')}) | {au.get('reverse', 0):.3f}/{au.get('shuffle', 0):.3f}/{au.get('zero_pred', 0):.3f} |")
    Path(a.out + ".md").write_text("\n".join(L) + "\n")
    log("report written", a.out)


# ----------------------------------------------------------------------------- self-test (CPU, tiny stand-in student)


def run_selftest():
    import shutil
    import tempfile
    global LONG, SPLIT
    tmp = Path(tempfile.mkdtemp(prefix="jepa_selftest_"))
    rs = np.random.RandomState(0)

    def fake_pkl(path, nframes):
        jp = []
        for _ in range(nframes):
            im = cv2.resize(rs.randint(0, 255, (14, 14, 3), dtype=np.uint8), (224, 224), interpolation=cv2.INTER_LINEAR)
            jp.append(cv2.imencode(".jpg", im)[1].tobytes())
        pickle.dump(dict(jpg=jp), open(path, "wb"))

    nx, vn = tmp / "nexar", tmp / "vn" / "pkl"
    nx.mkdir(parents=True); vn.mkdir(parents=True)
    split = {}
    for i in range(4):
        fake_pkl(nx / f"n{i}.pkl", 60); split[f"n{i}"] = "train" if i < 3 else "val"
    fake_pkl(nx / "n_short.pkl", 20); split["n_short"] = "train"
    for i in range(3):
        fake_pkl(vn / f"v{i}.pkl", 60)
    (nx / "split.json").write_text(json.dumps(split))
    (tmp / "split_vn.json").write_text(json.dumps({"v0": "train", "v1": "train", "v2": "val"}))
    LONG, SPLIT = str(nx), str(nx / "split.json")
    ok = []

    def check(name, cond, extra=""):
        ok.append(bool(cond)); print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""), flush=True)

    # 1. defaults
    configure()
    check("defaults: UNION == 40", UNION == 40, f"UNION={UNION}")
    check("defaults: 3 horizon rows", Predictor().hz.weight.shape[0] == 3 and HZ == (8, 16, 24))
    configure((1, 2, 3, 4, 5), (1, 1, 1, .5, .5))
    check("horizons 1..5: UNION == 56, HZ", UNION == 56 and HZ == (8, 16, 24, 32, 40), f"UNION={UNION}")
    configure()

    # 2. horizon-row expansion
    old = Predictor(nh=3).state_dict()
    new = expand_pred_sd(old, 5)
    pr = Predictor(nh=5); pr.load_state_dict(new)
    w0, w1 = old["hz.weight"], pr.hz.weight
    check("expansion: shape 5 x dim, old rows kept, new rows = last old row",
          w1.shape[0] == 5 and torch.equal(w1[:3], w0) and torch.equal(w1[3], w0[2]) and torch.equal(w1[4], w0[2]), str(tuple(w1.shape)))

    # 3. source-weighted sampling
    src = f"{nx}:{nx / 'split.json'}@3,{tmp / 'vn' / 'pkl'}:{tmp / 'split_vn.json'}@1"
    ds = LongClips("train", sources=src)
    rng = random.Random(1)
    nxs = sum(1 for _ in range(2000) if "nexar" in ds.pick(rng))
    check("sampling 3:1 over 2000 draws", abs(nxs / 2000 - 0.75) < 0.04, f"nexar share {nxs / 2000:.3f}")
    check("split files respected (vn train = v0,v1; short file listed)", len(ds.groups[1]) == 2 and any("n_short" in f for f in ds.groups[0]))
    ds1 = LongClips("train")
    check("default source = Nexar train, single group", len(ds1.groups) == 1 and len(ds1.files) == 4)

    # 4. short-file skipping + shapes at 5 horizons
    configure((1, 2, 3, 4, 5), (1, 1, 1, .5, .5))
    ds = LongClips("train", sources=src)
    it = iter(ds); xs = [next(it) for _ in range(40)]
    check("sample shape 56 x 224 x 224 x 3 uint8, short files skipped", all(x.shape == (56, 224, 224, 3) and x.dtype == torch.uint8 for x in xs))

    # 5. tiny stand-in student
    class TinyNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.patch_embed = nn.Sequential(nn.Conv3d(3, DIM, (2, 16, 16), (2, 16, 16)), nn.Flatten(2), nn.Identity())
            self.pos_embed = nn.Parameter(torch.zeros(1, 8 * 196, DIM))
            self.blocks = nn.ModuleList([nn.Sequential(nn.LayerNorm(DIM), nn.Linear(DIM, DIM))])
            self.with_cp = False

        def forward_pe(self, x):
            return self.patch_embed(x).transpose(1, 2)

    class TinyStudent(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = TinyNet()
            self.net.patch_embed = _PE()

    class _PE(nn.Module):
        def __init__(self):
            super().__init__()
            self.c = nn.Conv3d(3, DIM, (2, 16, 16), (2, 16, 16))

        def forward(self, x):
            return self.c(x).flatten(2).transpose(1, 2)

    torch.manual_seed(0)
    global load_student
    real_load = load_student
    load_student = lambda path, device: TinyStudent().to(device)  # noqa: E731
    try:
        def args(**kw):
            a = build_parser().parse_args(["pretrain", "--out", kw.pop("out")])
            a.batch, a.workers, a.minutes, a.gate_n, a.max_steps = 2, 2, 60, 4, 3
            a.long_dirs = src; a.gate_dirs = f"{tmp / 'vn' / 'pkl'}:{tmp / 'split_vn.json'}"
            for k, v in kw.items():
                setattr(a, k, v)
            return a

        # a) 3 steps, horizons 1..5, weights, two sources, second gate
        o5 = tmp / "run5"
        configure((1, 2, 3, 4, 5), (1, 1, 1, .5, .5))
        pretrain(args(out=str(o5)))
        sd5 = torch.load(o5 / "pred_stage1.pt")
        ck = torch.load(o5 / "ckpt.pt", weights_only=False)
        check("3 steps at horizons 1..5 ran; saved predictor has 5 rows", ck["state"]["step"] == 3 and sd5["hz.weight"].shape == (5, DIM))
        g = ck["state"]["gates"][-1]
        check("gate reports every horizon, pass rule on +1s", all(f"+{h}s" in g for h in range(1, 6)) and "gate_pass_+1s" in g)
        check("second (Vietnamese held-out) gate ran", len(ck["state"]["gates2"]) >= 1 and "+5s" in ck["state"]["gates2"][-1])
        # b) 3-horizon run, then resume with 5 horizons
        o3 = tmp / "run3"
        configure()
        pretrain(args(out=str(o3), max_steps=2, gate_dirs=""))
        sd3 = torch.load(o3 / "pred_stage1.pt")
        check("3-horizon run saves 3 rows (default behaviour)", sd3["hz.weight"].shape == (3, DIM))
        configure((1, 2, 3, 4, 5), (1, 1, 1, .5, .5))
        pretrain(args(out=str(o3), max_steps=4, gate_dirs=""))
        ckr = torch.load(o3 / "ckpt.pt", weights_only=False)
        check("resume 3 -> 5 rows: step continues to 4, rows expanded", ckr["state"]["step"] == 4 and ckr["pred"]["hz.weight"].shape[0] == 5)
        # c) init from a 3-row stage 1, anchor stays the original student
        oi = tmp / "runinit"
        s1 = tmp / "s1_3rows"; s1.mkdir()
        shutil.copy(o3 / "student_stage1.pt", s1 / "student_stage1.pt")
        torch.save(sd3, s1 / "pred_stage1.pt")
        pretrain(args(out=str(oi), max_steps=2, gate_dirs="", init_stage1=str(s1)))
        cki = torch.load(oi / "ckpt.pt", weights_only=False)
        check("--init-stage1 from 3 rows -> 5 rows, fresh clock/optimizer, step 2",
              cki["state"]["step"] == 2 and cki["pred"]["hz.weight"].shape[0] == 5)
    finally:
        load_student = real_load
        configure()
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"SELFTEST {'OK' if all(ok) else 'FAILED'}: {sum(ok)}/{len(ok)} checks", flush=True)
    if not all(ok):
        sys.exit(1)


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["pretrain", "stage2", "report", "selftest"])
    p.add_argument("--init", default=""); p.add_argument("--pred", default=""); p.add_argument("--out", default="")
    p.add_argument("--minutes", type=float, default=180); p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--batch", type=int, default=8); p.add_argument("--workers", type=int, default=6)
    p.add_argument("--anchor", type=float, default=0.25); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt-every", dest="ckpt_every", type=float, default=15); p.add_argument("--gate-every", dest="gate_every", type=float, default=30)
    p.add_argument("--gate-n", dest="gate_n", type=int, default=240); p.add_argument("--max-steps", dest="max_steps", type=int, default=0)
    p.add_argument("--mem-fraction", dest="mem_fraction", type=float, default=0); p.add_argument("--cp", action="store_true")
    p.add_argument("--mirror", default=""); p.add_argument("--no-mirror-mid", dest="no_mirror_mid", action="store_true")
    p.add_argument("--mode", default="R2"); p.add_argument("--epochs", type=int, default=8); p.add_argument("--future-w", dest="future_w", type=float, default=0.5)
    p.add_argument("--cache", default="work/clips224")
    p.add_argument("--runs", default=""); p.add_argument("--boot", type=int, default=300)
    p.add_argument("--baseline", default="ckpt/student_vits_jepa_prod.pt")
    # pretrain extras (all default to the original behaviour)
    p.add_argument("--sources-file", dest="sources_file", default="", help="live source list (same syntax as --long-dirs); workers re-read it every 90 s")
    p.add_argument("--long-dirs", dest="long_dirs", default="", help="DIR[:SPLITFILE][@WEIGHT],... (default: the Nexar cache + split.json)")
    p.add_argument("--gate-dirs", dest="gate_dirs", default="", help="optional second gate: DIR[:SPLITFILE],... (held-out)")
    p.add_argument("--horizons", default="1,2,3", help="seconds ahead: 1,2,3 or 1,2,3,4,5")
    p.add_argument("--hz-weights", dest="hz_weights", default="", help="loss weight per horizon (default all 1)")
    p.add_argument("--init-stage1", dest="init_stage1", default="", help="DIR with student_stage1.pt + pred_stage1.pt to continue from")
    return p


if __name__ == "__main__":
    a = build_parser().parse_args()
    if a.cmd == "selftest":
        run_selftest()
        sys.exit(0)
    assert a.out, "--out is required"
    if a.cmd == "pretrain":
        configure(a.horizons.split(","), [float(w) for w in a.hz_weights.split(",")] if a.hz_weights else None)
    {"pretrain": pretrain, "stage2": stage2, "report": report}[a.cmd](a)
