"""Metrics from smoke.py results: AUC, TPR/FPR at guide thresholds, per model and fused.

usage: python evaluate.py results.jsonl
Labels: folder 'ai' -> 1, 'real'/'born_digital' -> 0, others (c2pa) skipped.
"""
import json
import sys

from sklearn.metrics import roc_auc_score

rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if r["label"] in ("ai", "real", "born_digital")]
y = [1 if r["label"] == "ai" else 0 for r in rows]
print(f"n={len(rows)}  ai={sum(y)}  real={len(y) - sum(y)}\n")


def report(name, s, thr=0.5):
    auc = roc_auc_score(y, s)
    tp = sum(1 for a, b in zip(y, s) if a and b >= thr); fp = sum(1 for a, b in zip(y, s) if not a and b >= thr)
    print(f"{name:22s} AUC={auc:.3f}  @{thr:.2f}: TPR={tp / sum(y):.2f} FPR={fp / (len(y) - sum(y)):.2f}")


for m in rows[0]["models"]:
    report(m, [r["models"][m] for r in rows])
report("fused (guide)", [r["score"] for r in rows], 0.75)
report("max(smaug,siglip)", [max(r["models"]["smaug_v1"], r["models"]["siglip_dinov2"]) for r in rows], 0.75)
report("mean(3 models)", [sum(r["models"].values()) / len(r["models"]) for r in rows], 0.75)

print("\nverdict distribution:")
for lab in ("ai", "real", "born_digital"):
    vs = [r["verdict"] for r in rows if r["label"] == lab]
    if vs:
        print(f"  {lab:12s}", {v: vs.count(v) for v in ("AI_GENERATED", "UNCERTAIN", "REAL")})

by_src = {}
for r in rows:
    if r["label"] == "ai":
        src = r["file"].split("/")[0]
        by_src.setdefault(src, []).append(r["verdict"] == "AI_GENERATED")
print("\nAI recall (verdict=AI_GENERATED) by source:", {k: f"{sum(v)}/{len(v)}" for k, v in by_src.items()})
print("models disagree (|A-B|>=0.3):", sum(r["models_disagree"] for r in rows), "/", len(rows))
