"""TruFor (grip-unina) localization on Apple Silicon: integrity score + heatmap PNG.
Research / non-commercial use only (TruFor license).

usage: python trufor_run.py <img_or_dir> [--device mps|cpu] [--out trufor_out] [--max-side 2048]
"""
import argparse
import codecs
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

TF = Path(__file__).resolve().parent / "trufor" / "TruFor_train_test"
sys.path.insert(0, str(TF))
from lib.config import config, update_config  # noqa: E402
from lib.utils import get_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("inp")
ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
ap.add_argument("--out", default="trufor_out")
ap.add_argument("--max-side", type=int, default=2048, help="downscale huge images to bound memory")
args = ap.parse_args()
INP, OUT = Path(args.inp).resolve(), Path(args.out).resolve()  # before chdir

cfg_args = argparse.Namespace(experiment="trufor_ph3", opts=[
    "TEST.MODEL_FILE", str(TF / "pretrained_models/weights/trufor.pth.tar")])
import os  # noqa: E402
os.chdir(TF)  # config resolves pretrained Noiseprint++/SegFormer paths relative to project root
update_config(config, cfg_args)

# checkpoint holds only tensors + numpy scalars (checked with pickletools) -> weights_only load
torch.serialization.add_safe_globals([codecs.encode, np.dtype,
                                      (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"),
                                      *[getattr(np.dtypes, n) for n in dir(np.dtypes) if n.endswith("DType")]])
ckpt = torch.load(config.TEST.MODEL_FILE, map_location="cpu", weights_only=True)
model = get_model(config)
model.load_state_dict(ckpt["state_dict"])
model = model.to(args.device).eval()

inp = INP
files = [inp] if inp.is_file() else sorted(p for p in inp.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
out = OUT; out.mkdir(parents=True, exist_ok=True)
res = []
with torch.no_grad():
    for i, p in enumerate(files):
        img = Image.open(p).convert("RGB")
        if max(img.size) > args.max_side:
            s = args.max_side / max(img.size); img = img.resize((round(img.width * s), round(img.height * s)))
        x = torch.tensor(np.array(img).transpose(2, 0, 1), dtype=torch.float)[None] / 256.0
        t = time.perf_counter()
        pred, conf, det, _ = model(x.to(args.device))
        score = torch.sigmoid(det).item()
        heat = F.softmax(pred[0], dim=0)[1].float().cpu().numpy()
        if args.device == "mps":
            torch.mps.synchronize()
        ms = (time.perf_counter() - t) * 1000
        rel = p.relative_to(inp) if inp.is_dir() else Path(p.name)
        hp = out / (str(rel).replace("/", "__") + ".heat.png")
        Image.fromarray((heat * 255).astype(np.uint8)).resize(img.size).save(hp)
        res.append({"file": str(rel), "trufor_score": round(score, 4), "heat_mean": round(float(heat.mean()), 4),
                    "latency_ms": round(ms), "size": list(img.size)})
        print(json.dumps(res[-1]))
(out / "trufor.jsonl").write_text("\n".join(json.dumps(r) for r in res) + "\n")
lat = sorted(r["latency_ms"] for r in res[1:] or res)
print(f"median latency {lat[len(lat) // 2]} ms on {args.device}")
