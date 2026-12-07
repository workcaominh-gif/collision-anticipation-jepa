"""V-JEPA-style "imagination" demo of the FCW student: what does the A+ predictor expect to see, and where is it surprised?

Follows fcw_jepa_self.pretrain() / fcw_horizon_imag.py exactly:
  context  zc = tokens(net, 16-frame window)            (64 tokens x 384: 4x4x4 pooled, layer-normed)
  imagined zp = Predictor(nh=5)(zc, h-1), h = 1..3 s     (pred_stage1.pt)
  actual   za = tokens(net, window ending +h s later)    (the SAME encoder, no EMA copy: the EMA is not in student_stage1.pt)
Two encoders feed the same (A+-trained) predictor: A+ (student_stage1.pt) and A+VN-2 Arm 1 (`.net` of the checkpoint).
Windows: 8 fps grid anchored at the last frame (epoch_demo.decode_grid), 16 frames, 224 x 224 squash; context ends every 4 frames (0.5 s).
Per window: surprise map = ||zp(+1s) - za(+1s)|| per token, mean of the 4 time slots -> 4 x 4; copy map = ||zc - za(+1s)||.
Curves: cosine(zp, za) and cosine(zc, za) (mean over the 64 tokens) for h = 1, 2, 3 s. Stats over ALL VN test clips (usable, not foreign).

  python jepa_viz.py --weights-dir W --arm1 aplusvn2_arm1.pt --out-dir OUT [--max-clips 3]
Run with no_grad, fp16 autocast, batch <= 8. Writes OUT/jepa_imagination.mp4, jepa_stats.json, jepa_stats.md, frame.png.
"""
import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np, cv2

HERE = Path(__file__).resolve().parent
FPS_G, FR, STRIDE, HS = 8, 16, 4, (1, 2, 3)
CHOSEN = []  # clip ids of the private Vietnamese test set (not distributed); pass --clips
CHOSEN_WHY = {}
HCOL = {1: (40, 140, 255), 2: (90, 200, 90), 3: (255, 170, 60)}  # BGR


def decode_grid(path):
    """-> uint8 n x 224 x 224 x 3 RGB on the 8 fps grid anchored at the last frame, grid times (s), display frames BGR (as epoch_demo)."""
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; frames = []
    while True:
        ok, f = cap.read()
        if not ok: break
        frames.append(f)
    cap.release(); last = len(frames) - 1
    idx = sorted({int(round(last - k * fps / FPS_G)) for k in range(int(last / fps * FPS_G) + 2) if last - k * fps / FPS_G >= -0.5})
    idx = [max(0, i) for i in idx]
    sq = np.stack([cv2.cvtColor(cv2.resize(frames[i], (224, 224), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for i in idx])
    return sq, [i / fps for i in idx], [frames[i] for i in idx]


def load_models(a, dev):
    import torch
    sys.path[:0] = [a.code_dir, str(HERE.parent), str(HERE)]
    import fcw_student as S, fcw_jepa_self as J
    sd = torch.load(Path(a.weights_dir) / "student_stage1.pt", map_location="cpu")
    aplus = S.Student(None, code_dir=a.code_dir); aplus.load_state_dict(sd); aplus = aplus.to(dev).eval(); aplus.net.with_cp = False
    import aplusvn2 as A2
    arm1 = A2.load_model(a.arm1, False, a.code_dir, dev).eval(); arm1.net.with_cp = False
    pred = J.Predictor(nh=5).to(dev); pred.load_state_dict(torch.load(Path(a.weights_dir) / "pred_stage1.pt", map_location=dev)); pred.eval()
    return S, J, {"A+": aplus.net, "Arm 1": arm1.net}, pred


def analyse(S, J, net, pred, arr, dev, batch=8):
    """tokens on the 4-frame lattice of context ends; -> dict h -> arrays (cos_pred, cos_copy, map_pred 4x4, map_copy 4x4) per context window."""
    import torch
    n = len(arr); ends = list(range(FR - 1, n, STRIDE))
    Z = []
    with torch.no_grad():
        for s in range(0, len(ends), batch):
            x = np.stack([arr[e - FR + 1:e + 1] for e in ends[s:s + batch]])
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                Z.append(J.tokens(net, S.prep(torch.from_numpy(x).to(dev))).float())
        Z = torch.cat(Z)
        out = {"ends": ends}
        for h in HS:
            st = 2 * h  # +h s = 8h frames = 2h lattice steps
            m = len(ends) - st
            if m <= 0:
                out[h] = None; continue
            zc, za = Z[:m], Z[st:st + m]
            with torch.autocast(dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                zp = torch.cat([pred(zc[s:s + batch], h - 1).float() for s in range(0, m, batch)])
            cp = torch.nn.functional.cosine_similarity(zp, za, dim=-1).mean(1)
            cc = torch.nn.functional.cosine_similarity(zc, za, dim=-1).mean(1)
            mp = (zp - za).norm(dim=-1).view(m, 4, 4, 4).mean(1)
            mc = (zc - za).norm(dim=-1).view(m, 4, 4, 4).mean(1)
            out[h] = dict(cp=cp.cpu().numpy(), cc=cc.cpu().numpy(), mp=mp.cpu().numpy(), mc=mc.cpu().numpy())
    return out


# ----------------------------------------------------------------------------- drawing


def text(img, s, org, scale=0.45, col=(255, 255, 255), th=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), th + 1, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def fit(img, w, h, heat=None, vmax=1.0, border=None):
    """letterbox img (BGR) into w x h; heat = 4x4 error map overlaid on the picture (inferno, alpha grows with error)."""
    s = min(w / img.shape[1], h / img.shape[0]); fw, fh = int(img.shape[1] * s), int(img.shape[0] * s)
    fr = cv2.resize(img, (fw, fh), interpolation=cv2.INTER_AREA)
    if heat is not None:
        up = cv2.resize(heat.astype(np.float32), (fw, fh), interpolation=cv2.INTER_CUBIC)
        nm = np.clip(up / vmax, 0, 1)
        col = cv2.applyColorMap((nm * 255).astype(np.uint8), cv2.COLORMAP_INFERNO).astype(np.float32)
        al = (0.15 + 0.65 * nm)[..., None]
        fr = (fr.astype(np.float32) * (1 - al) + col * al).astype(np.uint8)
    if border is not None: cv2.rectangle(fr, (0, 0), (fw - 1, fh - 1), border, 4)
    out = np.full((h, w, 3), 20, np.uint8); y0, x0 = (h - fh) // 2, (w - fw) // 2
    out[y0:y0 + fh, x0:x0 + fw] = fr
    return out


def plot(w, h, times, res, ev, ylo, yhi, upto, cur_t, dur):
    """res: analyse() output of one encoder. Solid = predicted, dashed = copy baseline; x = time of the context end."""
    img = np.full((h, w, 3), 18, np.uint8); x0, x1, y0, y1 = 44, w - 10, 26, h - 30
    X = lambda t: int(x0 + (x1 - x0) * t / max(dur, 1e-6)); Y = lambda v: int(y1 - (y1 - y0) * (v - ylo) / max(yhi - ylo, 1e-6))
    cv2.rectangle(img, (x0, y0), (x1, y1), (60, 60, 60), 1)
    for v in np.linspace(ylo, yhi, 4): text(img, f"{v:.2f}", (2, Y(v) + 4), 0.34, (170, 170, 170))
    if ev is not None: cv2.line(img, (X(ev), y0), (X(ev), y1), (0, 0, 230), 2); text(img, f"event {ev:.1f}s", (max(X(ev) - 62, x0 + 2), y1 - 6), 0.38, (110, 110, 255))
    for h_ in HS:
        r = res[h_]
        if r is None: continue
        for key, dash in (("cc", True), ("cp", False)):
            m = min(upto + 1, len(r[key]))
            pts = [(X(times[res["ends"][i]]), Y(float(r[key][i]))) for i in range(m)]
            for k, (p, q) in enumerate(zip(pts, pts[1:])):
                if dash and k % 2: continue
                cv2.line(img, p, q, HCOL[h_], 1 if dash else 2, cv2.LINE_AA)
    xc = X(cur_t); cv2.line(img, (xc, y0), (xc, y1), (255, 255, 255), 1)
    text(img, "cos(imagined, actual)  solid;  cos(copy now, actual)  dashed", (x0, 14), 0.36, (210, 210, 210))
    for k, h_ in enumerate(HS): text(img, f"+{h_}s", (x1 - 120 + 40 * k, y0 + 14), 0.42, HCOL[h_])
    text(img, "time of the context end (s)", (x0 + 120, h - 10), 0.36, (170, 170, 170))
    return img


def make_card(W, H, lines, scale=0.75):
    img = np.full((H, W, 3), 24, np.uint8)
    for k, (s, sc, col) in enumerate(lines): text(img, s, (40, 90 + 44 * k), sc, col, 2 if sc > 0.7 else 1)
    return img


def render_clip(clip, enc_res, frames, times, vmax, W, H, ev, ylim):
    n = len(times); ends = enc_res["A+"]["ends"]; out = []
    row_h = 362; top = 58
    nwin = len([e for e in ends if e + 8 <= n - 1])
    for k in range(FR - 4, ends[nwin - 1] + 1):
        m = min((k - (FR - 4)) // STRIDE, nwin - 1); i = ends[m]
        canvas = np.full((H, W, 3), 14, np.uint8)
        text(canvas, f"{clip['clip']}  -  {clip['class']}" + (f" ({clip['hit']})" if clip["hit"] else "") + f"   |   t = {times[k]:.2f} s   |   predictor input: last 2 s ending at the left frame",
             (14, 22), 0.5, (255, 255, 255))
        text(canvas, "left: what happens now | middle: frame +1 s later; heat = how WRONG the imagined +1 s was (bright = surprise) | right: curves, higher = better imagination",
             (14, 44), 0.4, (190, 190, 190))
        for r, (name, lab, col) in enumerate((("A+", "ENCODER A+  (student_stage1.pt)  -> A+ predictor", (200, 120, 40)),
                                              ("Arm 1", "ENCODER ARM 1  (A+VN-2 arm1, fine-tuned)  -> same A+ predictor", (60, 90, 230)))):
            y = top + r * row_h
            cv2.rectangle(canvas, (8, y), (W - 8, y + 22), col, -1); cv2.putText(canvas, lab, (14, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            res = enc_res[name]; p1 = res[1]
            kn = min(k + 8, n - 1)
            e_now = ev is not None and abs(times[k] - ev) < 1 / 16 + 1e-3; e_nxt = ev is not None and abs(times[kn] - ev) < 1 / 16 + 1e-3
            canvas[y + 28:y + 28 + 225, 10:410] = fit(frames[k], 400, 225, border=(0, 0, 230) if e_now else None)
            canvas[y + 28:y + 28 + 225, 420:820] = fit(frames[kn], 400, 225, heat=p1["mp"][m], vmax=vmax, border=(0, 0, 230) if e_nxt else None)
            text(canvas, f"frame now (t={times[k]:.2f}s)", (14, y + 270), 0.42)
            text(canvas, f"frame at +1 s (t={times[kn]:.2f}s) + SURPRISE", (424, y + 270), 0.42)
            # copy baseline map, small
            canvas[y + 280:y + 280 + 72, 424:424 + 128] = fit(frames[kn], 128, 72, heat=p1["mc"][m], vmax=vmax)
            text(canvas, "copy-baseline error (same scale)", (558, y + 300), 0.38, (200, 200, 200))
            text(canvas, f"mean err  imagined {p1['mp'][m].mean():.1f}   copy {p1['mc'][m].mean():.1f}", (558, y + 322), 0.38, (255, 255, 255))
            sl = []
            for h_ in HS:
                rr = res[h_]
                if rr is not None and m < len(rr["cp"]): sl.append(f"+{h_}s  imag {rr['cp'][m]:.3f}  copy {rr['cc'][m]:.3f}  ({rr['cp'][m] - rr['cc'][m]:+.3f})")
                else: sl.append(f"+{h_}s  (clip ends before the +{h_}s frame)")
            for j, s in enumerate(sl): text(canvas, s, (14, y + 296 + 20 * j), 0.4, HCOL[HS[j]])
            canvas[y + 28:y + 28 + row_h - 34, 830:W - 10] = plot(W - 10 - 830, row_h - 34, times, res, ev, ylim[0], ylim[1], m, times[i], times[-1])
        out.append(canvas)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights-dir", required=True); ap.add_argument("--arm1", required=True); ap.add_argument("--out-dir", required=True)
    ap.add_argument("--vn-root", default="data/vn-finetune"); ap.add_argument("--code-dir", default="third_party")
    ap.add_argument("--clips", default=",".join(CHOSEN)); ap.add_argument("--max-clips", type=int, default=0)
    a = ap.parse_args()
    import torch
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu"); torch.set_num_threads(4)
    S, J, nets, pred = load_models(a, dev)
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(Path(a.vn_root) / "manifest.jsonl")]
    test = [r for r in rows if r["split"] == "test" and not int(r["foreign"]) and int(r["usable"])]
    chosen = a.clips.split(",")
    if a.max_clips: test = [r for r in test if r["clip"] in chosen] + [r for r in test if r["clip"] not in chosen][:a.max_clips]
    print(len(test), "test clips", flush=True)
    res = {k: {} for k in nets}; allv = []
    for n_, r in enumerate(test):
        arr, times, _ = decode_grid(str(Path(a.vn_root) / r["file"]))
        for k, net in nets.items():
            res[k][r["clip"]] = analyse(S, J, net, pred, arr, dev)
        if n_ % 40 == 0: print(n_, r["clip"], len(arr), flush=True)
    # ---- stats table
    meta = {r["clip"]: r for r in test}
    def agg(k, sel):
        o = {}
        for h in HS:
            cp = np.concatenate([res[k][c][h]["cp"] for c in sel if res[k][c][h] is not None] or [np.zeros(0)])
            cc = np.concatenate([res[k][c][h]["cc"] for c in sel if res[k][c][h] is not None] or [np.zeros(0)])
            if not len(cp): continue
            cl = [(res[k][c][h]["cp"].mean(), res[k][c][h]["cc"].mean()) for c in sel if res[k][c][h] is not None]
            o[h] = dict(n_windows=int(len(cp)), n_clips=len(cl), cos_pred=float(cp.mean()), cos_copy=float(cc.mean()), gain=float((cp - cc).mean()),
                        rel_err_gain=float(((1 - cc) - (1 - cp)).mean() / (1 - cc).mean()), frac_win_pred_beats_copy=float((cp > cc).mean()),
                        clipmean_gain=float(np.mean([p - c for p, c in cl])), frac_clips_pred_beats_copy=float(np.mean([p > c for p, c in cl])))
        return o
    stats = {}
    for k in nets:
        stats[k] = {"ALL": agg(k, list(meta))}
        for cls in ("crash", "near_miss", "normal"):
            sel = [c for c in meta if meta[c]["class"] == cls]
            if sel: stats[k][cls] = agg(k, sel)
    json.dump(dict(n_test_clips=len(meta), stats={k: {g: {str(h): v for h, v in d.items()} for g, d in s.items()} for k, s in stats.items()}), open(out / "jepa_stats.json", "w"), indent=1)
    md = ["| encoder | group | +h | windows (clips) | cos imagined | cos copy | gain (imag - copy) | err-reduction vs copy | windows imag > copy | clips imag > copy |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k in nets:
        for g in ("ALL", "crash", "near_miss", "normal"):
            for h, v in stats[k].get(g, {}).items():
                md.append(f"| {k} | {g} | +{h}s | {v['n_windows']} ({v['n_clips']}) | {v['cos_pred']:.4f} | {v['cos_copy']:.4f} | {v['gain']:+.4f} | {v['rel_err_gain'] * 100:+.1f}% | {v['frac_win_pred_beats_copy'] * 100:.0f}% | {v['frac_clips_pred_beats_copy'] * 100:.0f}% |")
    (out / "jepa_stats.md").write_text("\n".join(md) + "\n"); print("\n".join(md), flush=True)
    # ---- video
    pm = np.concatenate([res["A+"][c][1]["mp"].ravel() for c in meta if res["A+"][c][1] is not None])
    vmax = float(np.percentile(pm, 99))
    print("heat vmax (99th pct of A+ imagined +1s token error)", vmax, flush=True)
    W, H = 1280, 58 + 2 * 362 + 4
    vid = []; first_png = None
    for cid in chosen:
        if cid not in meta: print("missing", cid); continue
        r = meta[cid]; arr, times, frames = decode_grid(str(Path(a.vn_root) / r["file"]))
        ev = float(r["event_time"]) if r["class"] != "normal" else None
        allc = np.concatenate([res[k][cid][h][key] for k in nets for h in HS if res[k][cid][h] is not None for key in ("cp", "cc")])
        ylim = (max(float(allc.min()) - 0.03, -1.0), min(float(allc.max()) + 0.03, 1.0))
        card = make_card(W, H, [(f"{cid}", 0.9, (255, 255, 255)), (f"{r['class']}" + (f" ({r['hit']})" if r["hit"] else "") + f"   event at {ev:.1f} s" if ev is not None else "normal drive, no event", 0.7, (200, 200, 255)),
                                (CHOSEN_WHY.get(cid, ""), 0.6, (200, 200, 200)),
                                ("Top: A+ encoder + A+ predictor.  Bottom: Arm 1 (fine-tuned) encoder + the SAME A+ predictor.", 0.55, (200, 200, 200)),
                                ("Bright heat on the +1 s frame = the model did NOT expect it.", 0.55, (200, 200, 200))])
        vid += [card] * 12
        fr = render_clip(r, {k: res[k][cid] for k in nets}, frames, times, vmax, W, H, ev, ylim)
        vid += fr
        if first_png is None or cid == chosen[0]: first_png = fr[min(len(fr) - 1, int(len(fr) * 0.8))]
    lines = [("Mean gain over the copy baseline, ALL VN test clips (cos imagined - cos copy)", 0.7, (255, 255, 255))]
    for k in nets:
        v = stats[k]["ALL"]
        lines.append((f"{k:6s}  " + "   ".join(f"+{h}s: {v[h]['gain']:+.4f} (err {v[h]['rel_err_gain'] * 100:+.0f}%)" for h in HS if h in v), 0.65, (255, 220, 180)))
    lines.append((f"{len(meta)} test clips; windows every 0.5 s; target = same encoder on the real future window", 0.5, (200, 200, 200)))
    vid += [make_card(W, H, lines)] * 40
    if first_png is not None: cv2.imwrite(str(out / "frame.png"), first_png)
    mp4 = out / "jepa_imagination.mp4"
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS_G), "-i", "-",
                          "-c:v", "libx264", "-crf", "26", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
    for f in vid: p.stdin.write(np.ascontiguousarray(f).tobytes())
    p.stdin.close(); p.wait()
    print("wrote", mp4, mp4.stat().st_size / 1e6, "MB;", len(vid), "frames", flush=True)


if __name__ == "__main__":
    main()
