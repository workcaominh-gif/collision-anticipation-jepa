"""Make a weights-only fp16 state_dict from a training checkpoint and check it reproduces the fp32 output (tolerance 1e-3).

  python scripts/slim_checkpoint.py --src versionAplus_final.pt --dst release/versionAplus_fp16.pt --code-dir third_party
"""
import argparse
import hashlib
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src", "fcw"))
import fcw_student as S  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--code-dir", default="third_party")
    a = ap.parse_args()
    sd = torch.load(a.src, map_location="cpu", weights_only=False)
    half = {k: (v.half() if v.is_floating_point() else v) for k, v in sd.items()}
    os.makedirs(os.path.dirname(os.path.abspath(a.dst)), exist_ok=True)
    torch.save(half, a.dst)
    ref = S.Student(None, code_dir=a.code_dir, drop_path=0.0)
    ref.load_state_dict(sd, strict=True)
    new = S.Student(None, code_dir=a.code_dir, drop_path=0.0)
    new.load_state_dict({k: v.float() for k, v in torch.load(a.dst, map_location="cpu").items()}, strict=True)
    g = torch.Generator().manual_seed(0)
    x = S.prep((torch.rand(1, 16, 224, 224, 3, generator=g) * 255).to(torch.uint8))
    with torch.no_grad():
        pa, pb = [torch.sigmoid(m.eval()(x)).item() for m in (ref, new)]
    print("risk fp32 %.6f  fp16-weights %.6f  |diff| %.2e  %s" % (pa, pb, abs(pa - pb), "OK" if abs(pa - pb) < 1e-3 else "FAIL"))
    print(a.dst, os.path.getsize(a.dst), hashlib.sha256(open(a.dst, "rb").read()).hexdigest())


if __name__ == "__main__":
    main()
