"""Fetch a small labelled sample from OpenFake (HF datasets-server) + C2PA fixtures + synthetic UI images.

usage: python fetch_samples.py <out_dir> [--n 30]
NOTE: OpenFake is the training source of Smaug/Bombek1 -> scores here are optimistic (in-distribution).
"""
import argparse
import io
import json
import random
import urllib.request
from pathlib import Path

from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("out")
ap.add_argument("--n", type=int, default=30, help="rows per config")
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()
out = Path(args.out)
rnd = random.Random(args.seed)
DS = "https://datasets-server.huggingface.co/rows?dataset=ComplexDataLab/OpenFake"


def get(url, timeout=60):
    req = urllib.request.Request(url, headers={"User-Agent": "aidetect-smoke/0.1"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


meta = []
for config, total in (("core", 91397), ("reddit", 36087)):
    got = 0
    while got < args.n:
        off = rnd.randrange(0, total - 10)
        rows = json.loads(get(f"{DS}&config={config}&split=test&offset={off}&length=10"))["rows"]
        for r in rows[:3]:
            row = r["row"]
            lab = "ai" if row["label"] == "fake" else "real"
            d = out / f"openfake_{config}" / lab
            d.mkdir(parents=True, exist_ok=True)
            try:
                b = get(row["image"]["src"])
                Image.open(io.BytesIO(b)).verify()
            except Exception as e:
                print("skip", e); continue
            ext = ".png" if b[:4] == b"\x89PNG" else ".jpg"
            name = f"{row['model'].replace('/', '_')}_{row['row_id'][-8:]}{ext}"
            (d / name).write_bytes(b)
            meta.append({"file": str((d / name).relative_to(out)), "label": lab, "model": row["model"],
                         "type": row["type"], "release_date": row["release_date"]})
            got += 1
        print(config, got)

# C2PA fixtures from c2pa-rs
d = out / "c2pa"; d.mkdir(parents=True, exist_ok=True)
for f in ("CA.jpg", "C.jpg", "cloud.jpg", "CIE-sig-CA.jpg"):
    try:
        (d / f).write_bytes(get(f"https://raw.githubusercontent.com/contentauth/c2pa-rs/main/sdk/tests/fixtures/{f}"))
        meta.append({"file": f"c2pa/{f}", "label": "c2pa"})
    except Exception as e:
        print("c2pa fixture", f, e)

# Born-digital (synthetic UI / chart) -> must NOT be flagged as AI
d = out / "born_digital"; d.mkdir(parents=True, exist_ok=True)
for i in range(4):
    im = Image.new("RGB", (1280, 800), "white"); g = ImageDraw.Draw(im)
    g.rectangle([0, 0, 1280, 60], fill=(40, 90, 200)); g.text((20, 20), f"Dashboard {i}", fill="white")
    for j in range(8):
        h = rnd.randint(50, 500)
        g.rectangle([100 + j * 130, 700 - h, 180 + j * 130, 700], fill=(rnd.randint(0, 255), 120, 180))
        g.text((100 + j * 130, 710), f"Q{j}", fill="black")
    for k in range(12):
        g.text((1050, 100 + k * 40), f"item {k}: {rnd.randint(0, 999)}", fill=(60, 60, 60))
    im.save(d / f"ui_{i}.png")
    meta.append({"file": f"born_digital/ui_{i}.png", "label": "real"})

(out / "meta.jsonl").write_text("\n".join(json.dumps(m) for m in meta) + "\n")
print("done", len(meta))
