"""Score short dashcam clips with a collision-anticipation checkpoint and render an mp4 with the risk drawn live.

  python scripts/demo_risk.py --weights release/versionAplus_fp16.pt --code-dir third_party \
      --clip media/clips/clip_00665.mp4 --event 8.0 --alert 6.256 --out media/demo_00665.mp4

Windows are 16 frames at 8 fps, 224 x 224 squash, one window ending at every 8 fps grid frame (risk is shown from t = 1.9 s).
`--event` / `--alert` (seconds) are only drawn as markers.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "fcw"))
import fcw_student as S  # noqa: E402


def load(weights, code_dir, device):
    m = S.Student(None, code_dir=code_dir)
    sd = torch.load(weights, map_location="cpu", weights_only=False)
    sd = {k: v.float() for k, v in sd.items()}
    m.load_state_dict(sd, strict=True)
    return m.to(device).eval()


def grid_frames(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(f)
    cap.release()
    last = len(frames) - 1
    idx = sorted({int(round(last - k * fps / S.FPS)) for k in range(int(last / fps * S.FPS) + 1) if last - k * fps / S.FPS >= 0})
    return frames, fps, idx


@torch.no_grad()
def risks(model, frames, idx, device):
    sq = np.stack([cv2.cvtColor(cv2.resize(frames[i], (S.SIZE, S.SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB) for i in idx])
    out = []
    for e in range(S.FRAMES - 1, len(idx)):
        x = torch.from_numpy(sq[e - S.FRAMES + 1 : e + 1][None]).to(device)
        out.append(float(torch.sigmoid(model(S.prep(x)).float())[0]))
    return np.array(out)


def draw(frame, t, ts, r, thr, event, alert, W=960):
    h, w = frame.shape[:2]
    H = int(W * h / w)
    img = cv2.resize(frame, (W, H))
    bar = np.full((170, W, 3), 24, np.uint8)
    x0, x1, y0, y1 = 30, W - 30, 20, 150
    dur = ts[-1] + 0.2
    X = lambda s: int(x0 + (x1 - x0) * s / dur)
    Y = lambda v: int(y1 - (y1 - y0) * v)
    cv2.line(bar, (x0, Y(thr)), (x1, Y(thr)), (80, 80, 200), 1)
    for a, b, rr, rb in zip(ts[:-1], ts[1:], r[:-1], r[1:]):
        if a <= t:
            cv2.line(bar, (X(a), Y(rr)), (X(b), Y(rb)), (60, 170, 255), 2)
    for s, col, name in ((alert, (120, 220, 120), "annotator alert"), (event, (60, 60, 230), "collision")):
        if s is not None:
            cv2.line(bar, (X(s), y0), (X(s), y1), col, 1)
            cv2.putText(bar, name, (X(s) + 4, y0 + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1, cv2.LINE_AA)
    cur = r[max(0, np.searchsorted(ts, t, side="right") - 1)] if t >= ts[0] else 0.0
    warn = cur >= thr
    cv2.putText(img, f"risk {cur:.2f}", (20, H - 24), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (60, 60, 255) if warn else (255, 255, 255), 2, cv2.LINE_AA)
    if warn:
        cv2.rectangle(img, (0, 0), (W - 1, H - 1), (60, 60, 255), 6)
    return np.vstack([img, bar])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--code-dir", default="third_party", help="folder with VideoMAE V2 modeling_finetune.py")
    ap.add_argument("--clip", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--event", type=float)
    ap.add_argument("--alert", type=float)
    ap.add_argument("--thr", type=float, default=0.9)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    dev = torch.device(a.device)
    model = load(a.weights, a.code_dir, dev)
    frames, fps, idx = grid_frames(a.clip)
    r = risks(model, frames, idx, dev)
    ts = np.array([idx[e] / fps for e in range(S.FRAMES - 1, len(idx))])
    np.savez(os.path.splitext(a.out)[0] + "_risk.npz", t=ts, risk=r)
    h, w = frames[0].shape[:2]
    tmp = tempfile.mkdtemp()
    raw = os.path.join(tmp, "raw.mp4")
    vw = None
    for i, f in enumerate(frames):
        im = draw(f, i / fps, ts, r, a.thr, a.event, a.alert)
        if vw is None:
            vw = cv2.VideoWriter(raw, cv2.VideoWriter_fourcc(*"mp4v"), fps, (im.shape[1], im.shape[0]))
        vw.write(im)
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", raw, "-vcodec", "libx264", "-crf", "28", "-preset", "slow", "-pix_fmt", "yuv420p", a.out], check=True)
    print("wrote", a.out, "peak risk %.3f" % r.max())


if __name__ == "__main__":
    main()
