"""AI image detection pipeline prototype (layered hybrid design).

Stage 1: C2PA manifest check
Stage 3: Smaug + SigLIP2/DINOv2 (+ Ateeqq light filter)
Stage 4: weighted fusion + 3-level verdict
"""
import io
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"


def pick_device(dev=None):
    if dev:
        return dev
    return "mps" if torch.backends.mps.is_available() else "cpu"


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


# ---------------------------------------------------------------- Stage 1: C2PA
AI_HINTS = ("trainedAlgorithmicMedia", "compositeWithTrainedAlgorithmicMedia",
            "algorithmicMedia", "DALL", "OpenAI", "Firefly", "Imagen", "Gemini",
            "Midjourney", "Stable Diffusion", "GPT-4o", "gpt-image")


def check_c2pa(path):
    """Return dict(present, valid, generator, ai_signal, error)."""
    out = {"present": False, "valid": False, "generator": None, "ai_signal": False}
    try:
        import c2pa
        with c2pa.Reader(str(path)) as r:
            data = json.loads(r.json())
    except Exception as e:  # no manifest is the common case
        msg = str(e)
        if "ManifestNotFound" not in msg and "JumbfNotFound" not in msg and "no JUMBF" not in msg:
            out["error"] = msg[:200]
        return out
    out["present"] = True
    active = data.get("manifests", {}).get(data.get("active_manifest"), {})
    vs = data.get("validation_status") or []
    out["valid"] = not any(s.get("code", "").endswith(("mismatch", "invalid", "untrusted"))
                           or "failure" in s.get("code", "") for s in vs)
    out["validation_codes"] = [s.get("code") for s in vs][:8]
    gen = active.get("claim_generator") or ""
    gi = active.get("claim_generator_info") or []
    if gi:
        gen = gen or gi[0].get("name", "")
    out["generator"] = gen or None
    blob = json.dumps(active)
    out["ai_signal"] = any(h in blob for h in AI_HINTS)
    return out


# ---------------------------------------------------------------- Stage 2 heuristics
def heuristics(path, img):
    a = np.asarray(img.convert("L").resize((512, 512)), dtype=np.int16)
    gx = np.abs(np.diff(a, axis=1)); gy = np.abs(np.diff(a, axis=0))
    flat = float(((gx[:-1, :] < 2) & (gy[:, :-1] < 2)).mean())         # flat-colour ratio
    sharp = float(((gx > 60).mean() + (gy > 60).mean()) / 2)            # hard edge density
    q = None
    try:
        im = Image.open(path)
        if im.format == "JPEG" and getattr(im, "quantization", None):
            q0 = im.quantization[0]
            q = int(max(1, min(100, 100 - (sum(q0) / len(q0) - 1) * 1.0)))  # rough estimate
    except Exception:
        pass
    w, h = img.size
    bpp = os.path.getsize(path) * 8 / (w * h)
    return {
        "flat_ratio": round(flat, 3),
        "hard_edge_density": round(sharp, 4),
        "born_digital_warning": flat > 0.45 and sharp > 0.02,
        "estimated_jpeg_quality": q,
        "bits_per_pixel": round(bpp, 3),
        "low_quality": (q is not None and q < 75) or bpp < 0.8 or min(w, h) < 512,
        "size": [w, h],
    }


# ---------------------------------------------------------------- Stage 3 models
class Smaug:
    name = "smaug_v1"

    def __init__(self, device):
        sys.path.insert(0, str(MODELS / "Smaug-AI-Image-Detector"))
        from smaug_image_detect import SmaugImageDetect
        self.det = SmaugImageDetect.from_pretrained(str(MODELS / "Smaug-AI-Image-Detector"), device=device)

    def __call__(self, img):
        return float(self.det(img, crops=3))


class SiglipDino:
    name = "siglip_dinov2"

    def __init__(self, device):
        sys.path.insert(0, str(MODELS / "ai-image-detector-siglip-dinov2"))
        import model as bm
        ckpt_path = MODELS / "ai-image-detector-siglip-dinov2" / "pytorch_model.pt"
        # Only plain tensor/numpy globals are inside (checked with pickletools) -> weights_only load.
        import numpy as _np
        import codecs
        torch.serialization.add_safe_globals([_np.dtype, _np._core.multiarray.scalar, codecs.encode,
                                              *[getattr(_np.dtypes, n) for n in dir(_np.dtypes)
                                                if n.endswith("DType")]])
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        cfg = ckpt.get("config", {})
        m = bm.create_model_with_lora(image_size=cfg.get("image_size", 392))
        # transformers>=5 dropped the `vision_model.` wrapper inside SiglipVisionModel
        sd = {k.replace("siglip.base_model.model.vision_model.", "siglip.base_model.model."): v
              for k, v in ckpt["model_state_dict"].items()}
        missing, unexpected = m.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"state_dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        self.m = m.to(device).eval()
        from transformers import AutoProcessor
        self.proc = AutoProcessor.from_pretrained("google/siglip2-so400m-patch14-384")
        self.tf = bm.create_transforms(cfg.get("image_size", 392))
        self.device = device

    @torch.no_grad()
    def __call__(self, img):
        sp = self.proc(images=img, return_tensors="pt")["pixel_values"].to(self.device, torch.bfloat16)
        dp = self.tf(img).unsqueeze(0).to(self.device)
        logits, _, _ = self.m(sp, dp)
        return float(torch.sigmoid(logits.float()).item())


class Ateeqq:
    name = "ateeqq_light"

    def __init__(self, device):
        from transformers import AutoImageProcessor, SiglipForImageClassification
        p = MODELS / "ai-vs-human-image-detector"
        self.proc = AutoImageProcessor.from_pretrained(str(p))
        self.m = SiglipForImageClassification.from_pretrained(str(p)).to(device).eval()
        self.ai_idx = self.m.config.label2id["ai"]
        self.device = device

    @torch.no_grad()
    def __call__(self, img):
        x = self.proc(images=img, return_tensors="pt").to(self.device)
        return float(self.m(**x).logits.softmax(-1)[0, self.ai_idx].item())


REGISTRY = {"smaug": Smaug, "siglip_dinov2": SiglipDino, "ateeqq": Ateeqq}


# ---------------------------------------------------------------- Stage 4 fusion
def fuse(scores, h):
    sa, sb = scores.get("smaug_v1"), scores.get("siglip_dinov2")
    degraded = sa is None or sb is None
    if degraded:
        s = sa if sa is not None else sb
    elif h["low_quality"]:
        s = 0.45 * sa + 0.55 * sb
    else:
        s = 0.65 * sa + 0.35 * sb
    hi = 0.88 if h["born_digital_warning"] else 0.75
    verdict = "AI_GENERATED" if s >= hi else "UNCERTAIN" if s >= 0.35 else "REAL"
    disagree = (not degraded) and abs(sa - sb) >= 0.30
    return {"score": round(s, 4), "verdict": verdict, "degraded": degraded, "models_disagree": disagree}


def load_image(path):
    return ImageOps.exif_transpose(Image.open(path)).convert("RGB")
