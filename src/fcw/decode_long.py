"""Decode the last 24 s of every Nexar TRAIN-folder video (split.json train+val ids only; never test) to 224x224 at 8 fps,
JPEG q85, one pickle per video: work/nexar_long224/{id}.pkl = dict(id, split, fps=8, jpg=[bytes...])."""
import json, os, pickle, subprocess, sys, glob
import numpy as np, cv2
from multiprocessing import Pool
OUT = "work/nexar_long224"; RAW = "data/nexar_raw/train"; SEC = 24
split = json.load(open("data/split.json"))
def one(i):
    out = f"{OUT}/{i}.pkl"
    if os.path.exists(out): return i, "skip"
    p = glob.glob(f"{RAW}/*/{i}.mp4")
    if not p or split[i] not in ("train", "val"): return i, "none"
    cmd = ["ffmpeg", "-loglevel", "error", "-threads", "2", "-sseof", f"-{SEC}", "-i", p[0], "-vf", "fps=8,scale=224:224:flags=area",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    raw = subprocess.run(cmd, capture_output=True).stdout
    n = len(raw) // (224 * 224 * 3)
    if n < 64: return i, f"short{n}"
    a = np.frombuffer(raw[: n * 224 * 224 * 3], np.uint8).reshape(n, 224, 224, 3)
    jpg = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes() for f in a]
    tmp = out + ".tmp"; pickle.dump(dict(id=i, split=split[i], fps=8, jpg=jpg), open(tmp, "wb")); os.rename(tmp, out)
    return i, n
if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    ids = sorted(i for i in split if split[i] in ("train", "val"))
    print(len(ids), "videos", flush=True)
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 14) as pool:
        for k, (i, r) in enumerate(pool.imap_unordered(one, ids)):
            if k % 50 == 0 or not isinstance(r, int): print(k, i, r, flush=True)
    print("DONE", flush=True)
