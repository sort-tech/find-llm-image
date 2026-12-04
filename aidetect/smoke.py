"""Smoke test: run C2PA + every model on a folder of images, print scores and latency.

usage: python smoke.py <image_dir> [--device mps|cpu] [--models smaug,siglip_dinov2,ateeqq] [--out results.jsonl]
Label is taken from the parent folder name (real/ ai/ c2pa/ ...) for a quick sanity read.
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch

import detectors as D

EXT = {".jpg", ".jpeg", ".png", ".webp"}

ap = argparse.ArgumentParser()
ap.add_argument("img_dir")
ap.add_argument("--device", default=None)
ap.add_argument("--models", default="smaug,siglip_dinov2,ateeqq")
ap.add_argument("--out", default="results.jsonl")
ap.add_argument("--repeat", type=int, default=1)
args = ap.parse_args()

device = D.pick_device(args.device)
files = sorted(p for p in Path(args.img_dir).rglob("*") if p.suffix.lower() in EXT)
print(f"device={device} images={len(files)}")

models = {}
for key in args.models.split(","):
    t = time.time()
    models[key] = D.REGISTRY[key](device)
    print(f"loaded {key} in {time.time() - t:.1f}s")

# warm-up (MPS kernels compile on first call)
if files:
    w = D.load_image(files[0])
    for m in models.values():
        m(w)
    D.sync(device)

lat = {k: [] for k in ["c2pa", *models]}
rows = []
for p in files:
    t = time.perf_counter(); c = D.check_c2pa(p); lat["c2pa"].append((time.perf_counter() - t) * 1000)
    img = D.load_image(p)
    h = D.heuristics(p, img)
    scores = {}
    for key, m in models.items():
        for _ in range(args.repeat):
            t = time.perf_counter(); s = m(img); D.sync(device)
            lat[key].append((time.perf_counter() - t) * 1000)
        scores[m.name] = round(s, 4)
    fused = D.fuse(scores, h)
    if c["present"] and c["valid"] and c["ai_signal"]:
        fused = {**fused, "verdict": "AI_GENERATED", "fast_path": True}
    row = {"file": str(p.relative_to(args.img_dir)), "label": p.parent.name, "c2pa": c,
           "models": scores, "heuristics": h, **fused}
    rows.append(row)
    print(f"{row['file'][:48]:48s} {row['label']:8s} " +
          " ".join(f"{k}={v:.3f}" for k, v in scores.items()) +
          f"  -> {row['verdict']}{' (c2pa)' if row.get('fast_path') else ''}"
          f"{' [born-digital]' if h['born_digital_warning'] else ''}")

with open(args.out, "w") as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")

print("\nlatency ms/image (median / p90):")
for k, v in lat.items():
    if v:
        v = sorted(v)
        print(f"  {k:14s} {statistics.median(v):8.1f} / {v[int(0.9 * (len(v) - 1))]:8.1f}")
if device == "mps":
    print(f"mps allocated: {torch.mps.driver_allocated_memory() / 1e9:.2f} GB")
