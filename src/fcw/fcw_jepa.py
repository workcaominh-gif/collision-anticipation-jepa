"""V-JEPA-style future prediction for the FCW student (20/11/2026, mentor's advice: predict the future in feature space).

The student (VideoMAE V2 ViT-S, 16 frames at 8 fps) sees the past 2 s and learns to predict the frozen V-JEPA 2 encoder's
feature (BADAS-Open's backbone, the pooled input of its classifier) for the 2 s window that ends 1 s and 2 s LATER. No crash
labels are needed, so every cached clip counts: Nexar train (never val/test) and the Vietnamese clips (train part only).
The pretrained student is then fine-tuned with the usual recipe (extra_kd.py train_full, vn_finetune.py run).

  python fcw_jepa.py targets  --cache work/clips224 --vn-cache work/vn224 --vn VN_DIR --out OUT/jepa   # teacher features
  python fcw_jepa.py pretrain --cache ... --vn-cache ... --vn VN_DIR --out OUT/jepa --student OUT/student_vits_kd.pt
                              [--epochs 2 --minutes 55 --mirror DRIVE_DIR]    # resumable; checkpoint after every epoch

Pairs: a past window ending at frame e (e >= 15) and future windows ending at e + 8 (1 s) and e + 16 (2 s), where those
frames exist in the cached clip. Loss: 1 - cosine(predictor(student feature, horizon), teacher feature), plus a small
term keeping the student's present feature close to the teacher's present feature (so the backbone does not drift).
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, "third_party")
import fcw_student as S  # noqa: E402

HORIZONS = (8, 16)  # frames ahead at 8 fps: 1 s and 2 s


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def clips_for(a):
    """Unlabelled clips: Nexar 'train' cache and the Vietnamese clips of the manifest's train part."""
    out = [c for c in S.load_cache(a.cache, "train")]
    if a.vn and Path(a.vn_cache).exists():
        import vn_finetune as V
        vn = V.attach(S.load_cache(a.vn_cache, "vn"), V.read_manifest(a.vn))
        out += [c for c in vn if c["part"] == "train"]
    return out


def pairs_for(clips, stride=4):
    """(clip, past end, future end, horizon index) for every past end (every `stride` frames) with a future window."""
    out = []
    for c in clips:
        n = c["frames"]
        for e in range(S.FRAMES - 1, n, stride):
            for h, d in enumerate(HORIZONS):
                if e + d < n:
                    out.append((c, e, e + d, h))
    return out


class Teacher:
    """BADAS-Open's V-JEPA 2 model; the pooled feature is the input of its last Linear layer (the classifier)."""

    def __init__(self):
        import torch
        sys.path.insert(0, "third_party/badas")
        from badas_loader import load_badas_model
        self.m = load_badas_model()
        self.torch = torch
        last = [mod for mod in self.m.model.modules() if isinstance(mod, torch.nn.Linear)][-1]
        self.feat = None
        last.register_forward_hook(lambda mod, inp, out: setattr(self, "feat", inp[0].detach()))

    def features(self, windows):
        """windows: list of uint8 16 x 224 x 224 x 3 -> float16 numpy N x D."""
        torch = self.torch
        inputs = self.m.processor(videos=[np.asarray(w) for w in windows], return_tensors="pt")
        x = inputs["pixel_values_videos"] if "pixel_values_videos" in inputs else list(inputs.values())[0]
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            self.m.model(x.to(self.m.device))
        f = self.feat.float()
        if f.dim() == 3:
            f = f.mean(1)
        return torch.nn.functional.normalize(f, dim=-1).half().cpu().numpy()


def targets(a):
    """Teacher features for every window end used as a past or future window. Resumable (one .npy per clip)."""
    out = Path(a.out); (out / "feat").mkdir(parents=True, exist_ok=True)
    clips = clips_for(a)
    ends_by = {}
    for c, e, f, h in pairs_for(clips):
        ends_by.setdefault(c["array"], set()).update((e, f))
    todo = [c for c in clips if not (out / "feat" / (Path(c["array"]).stem + ".npz")).exists() and c["array"] in ends_by]
    log(f"clips {len(clips)}, to score {len(todo)}, windows {sum(len(v) for v in ends_by.values())}")
    T = Teacher(); started = time.time()
    for k, c in enumerate(todo):
        arr = np.load(c["array"], mmap_mode="r")
        ends = sorted(ends_by[c["array"]])
        feats = []
        for s in range(0, len(ends), a.batch):
            feats.append(T.features([S._window(arr, e) for e in ends[s:s + a.batch]]))
        np.savez(out / "feat" / (Path(c["array"]).stem + ".npz"), ends=np.array(ends), feat=np.concatenate(feats))
        if (k + 1) % 50 == 0 or k + 1 == len(todo):
            rate = (k + 1) / (time.time() - started)
            log(f"{k + 1}/{len(todo)} clips, {rate:.2f}/s, {(len(todo) - k - 1) / rate / 60:.0f} min left")
        if time.time() - started > a.minutes * 60:
            log(f"{a.minutes}-minute cap: run again to resume"); return
    log("targets done")


def pretrain(a):
    import copy
    import torch
    import torch.nn as nn
    out, dev = Path(a.out), torch.device("cuda")
    feats = {}
    for p in (out / "feat").glob("*.npz"):
        z = np.load(p); feats[p.stem] = dict(zip(z["ends"].tolist(), z["feat"]))
    clips = [c for c in clips_for(a) if Path(c["array"]).stem in feats]
    pairs = [(c, e, f, h) for c, e, f, h in pairs_for(clips) if e in feats[Path(c["array"]).stem] and f in feats[Path(c["array"]).stem]]
    dim = len(next(iter(next(iter(feats.values())).values())))
    log(f"pretrain: {len(clips)} clips, {len(pairs)} pairs, teacher dim {dim}")
    if a.init:  # fresh start from video weights (e.g. VideoMAE V2 K710), not from a trained student
        model = S.Student(a.init, code_dir="third_party").to(dev)
        log(f"init {a.init}: tensors loaded {model.loaded}")
    else:
        model = S.Student(None, code_dir="third_party").to(dev)
        model.load_state_dict(torch.load(a.student, map_location=dev))
    model.net.with_cp = True

    def aug(x):  # --no-flip: the targets come from the unflipped clip, so only brightness / contrast / gamma / noise
        if not a.no_flip:
            return S.prep(x, True)
        x = S.photometric(x.float() / 255)
        return ((x - S.MEAN.to(x.device)) / S.STD.to(x.device)).permute(0, 4, 1, 2, 3)
    width = model.net.norm.normalized_shape[0] if hasattr(model.net, "norm") and hasattr(model.net.norm, "normalized_shape") else 384
    pred = nn.Sequential(nn.Linear(width + len(HORIZONS), 1024), nn.GELU(), nn.Linear(1024, dim)).to(dev)  # future
    proj = nn.Linear(width, dim).to(dev)                                                                      # present
    params = [{"params": model.parameters(), "lr": a.lr}, {"params": list(pred.parameters()) + list(proj.parameters()), "lr": a.lr * 10}]
    opt = torch.optim.AdamW(params, weight_decay=0.05)
    scaler = torch.amp.GradScaler()
    batch = 8; steps_epoch = math.ceil(len(pairs) / batch); total = a.epochs * steps_epoch
    ck, done_file = out / "jepa_ckpt.pt", out / "student_vits_jepa.pt"
    state = dict(epoch=0, step=0, history=[])
    mirror = Path(a.mirror) if a.mirror else None
    if mirror is not None and not ck.exists() and (mirror / ck.name).exists():
        import shutil; shutil.copy(mirror / ck.name, ck); log("restored checkpoint from mirror")
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    if ck.exists():
        z = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(z["model"]); pred.load_state_dict(z["pred"]); proj.load_state_dict(z["proj"]); opt.load_state_dict(z["opt"])
        scaler.load_state_dict(z["scaler"]); state = z["state"]; log(f"resumed after epoch {state['epoch']}")
    arrays = {}
    started, run_epochs = time.time(), 0
    while state["epoch"] < a.epochs:
        model.train(); pred.train(); proj.train()
        order = list(range(len(pairs))); random.Random(state["epoch"]).shuffle(order)
        run_f = run_p = 0.0; n = 0
        for s in range(0, len(order), batch):
            step = state["step"]
            warm = steps_epoch // 10
            scale = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))
            for g, base in zip(opt.param_groups, (a.lr, a.lr * 10)):
                g["lr"] = base * max(scale, 0.01)
            part = [pairs[i] for i in order[s:s + batch]]
            x = []
            for c, e, f, h in part:
                arr = arrays.get(c["array"])
                if arr is None:
                    arr = arrays[c["array"]] = np.load(c["array"], mmap_mode="r")
                x.append(S._window(arr, e))
            x = torch.from_numpy(np.stack(x)).to(dev)
            hz = torch.zeros(len(part), len(HORIZONS), device=dev)
            for i, (_, _, _, h) in enumerate(part):
                hz[i, h] = 1
            tf = torch.from_numpy(np.stack([feats[Path(c["array"]).stem][f] for c, e, f, h in part]).astype(np.float32)).to(dev)
            tp = torch.from_numpy(np.stack([feats[Path(c["array"]).stem][e] for c, e, f, h in part]).astype(np.float32)).to(dev)
            with torch.autocast("cuda"):
                z = model.features(aug(x)).float()
                if z.dim() == 3:
                    z = z.mean(1)
                pf = nn.functional.normalize(pred(torch.cat([z, hz], 1)).float(), dim=-1)
                pp = nn.functional.normalize(proj(z).float(), dim=-1)
                lf = (1 - (pf * tf).sum(-1)).mean()
                lp = (1 - (pp * tp).sum(-1)).mean()
                loss = lf + a.present * lp
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(list(model.parameters()) + list(pred.parameters()) + list(proj.parameters()), 5.0)
            scaler.step(opt); scaler.update(); state["step"] += 1
            run_f += lf.item() * len(part); run_p += lp.item() * len(part); n += len(part)
            if state["step"] % 500 == 0:
                log(f"  step {state['step']}/{total}: future loss {run_f / n:.4f}, present loss {run_p / n:.4f}")
            if time.time() - started > a.minutes * 60:
                log(f"time cap inside epoch {state['epoch'] + 1}: this epoch is redone on resume"); return
        state["epoch"] += 1; run_epochs += 1
        state["history"].append(dict(epoch=state["epoch"], future=run_f / max(n, 1), present=run_p / max(n, 1)))
        torch.save(dict(model=model.state_dict(), pred=pred.state_dict(), proj=proj.state_dict(), opt=opt.state_dict(),
                        scaler=scaler.state_dict(), state=state), ck)
        torch.save(model.state_dict(), done_file)
        if mirror is not None:
            import shutil; mirror.mkdir(parents=True, exist_ok=True)
            for p in (ck, done_file):
                shutil.copy(p, mirror / p.name)
        log(f"jepa epoch {state['epoch']}/{a.epochs}: future loss {run_f / max(n, 1):.4f} (1 - cosine), present {run_p / max(n, 1):.4f}"
            f" | {(time.time() - started) / 60:.1f} min this run")
    log(f"PRETRAIN DONE -> {done_file}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["targets", "pretrain"])
    p.add_argument("--cache", default="work/clips224"); p.add_argument("--vn-cache", default="work/vn224")
    p.add_argument("--vn", default=""); p.add_argument("--out", required=True)
    p.add_argument("--student", default=""); p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--epochs", type=int, default=2); p.add_argument("--present", type=float, default=0.5)
    p.add_argument("--batch", type=int, default=16); p.add_argument("--minutes", type=float, default=55)
    p.add_argument("--mirror", default="")
    p.add_argument("--init", default="", help="start from these video weights instead of --student")
    p.add_argument("--no-flip", action="store_true", help="no horizontal flip in pretraining (targets are unflipped)")
    a = p.parse_args()
    {"targets": targets, "pretrain": pretrain}[a.cmd](a)
