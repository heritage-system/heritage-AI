# app/content_filter.py
from __future__ import annotations
from typing import Dict, Tuple
import os, numpy as np
from PIL import Image

# =================== Config (một chỗ duy nhất) ===================
CONTENT_FILTER_CLIP_ID = os.getenv("CONTENT_FILTER_CLIP", "openai/clip-vit-base-patch32")
CF_PHOTO_MARGIN  = float(os.getenv("CF_PHOTO_MARGIN",  "0.12"))
CF_PHOTO_MIN     = float(os.getenv("CF_PHOTO_MIN",     "0.60"))
CF_NONPHOTO_MAX  = float(os.getenv("CF_NONPHOTO_MAX",  "0.35"))
CF_EDGE_VLOW     = float(os.getenv("CF_EDGE_VLOW",     "0.03"))
CF_PAL_GUARD_MIN = float(os.getenv("CF_PAL_GUARD_MIN", "140"))

# Các lớp phi-ảnh chụp (dùng chung giữa modules khác)
NON_LABELS = (
    "anime/cartoon", "game_key_visual", "gacha_banner",
    "digital_art", "meme", "logo", "screenshot"
)

# =================== (optional) CLIP ===================
_HAS_CLIP = False
try:
    from transformers import CLIPProcessor, CLIPModel
    _clip_model = CLIPModel.from_pretrained(CONTENT_FILTER_CLIP_ID)
    _clip_proc  = CLIPProcessor.from_pretrained(CONTENT_FILTER_CLIP_ID)
    _HAS_CLIP = True
except Exception:
    _clip_model = _clip_proc = None


def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


def _palette_loss16(pil: Image.Image) -> float:
    q = pil.convert("P", palette=Image.ADAPTIVE, colors=16).convert("RGB")
    a = np.asarray(pil.convert("RGB"), dtype=np.float32)
    b = np.asarray(q, dtype=np.float32)
    return float(((a - b) ** 2).mean())


def _heuristic_domain2(pil: Image.Image) -> Tuple[str, float, Dict[str, float]]:
    # --- features
    g = np.array(pil.convert("L"), dtype=np.uint8)
    try:
        import cv2
        edges = cv2.Canny(g, 100, 200)
        edge_density = edges.mean() / 255.0
    except Exception:
        edge_density = float(
            (np.abs(np.diff(g, axis=0)).mean() + np.abs(np.diff(g, axis=1)).mean()) / 510.0
        )

    rgb = np.asarray(pil.convert("RGB"))
    q = (rgb // 32).reshape(-1, 3)                 # 8x8x8 bins
    uniq = np.unique(q, axis=0).shape[0]
    sparsity = uniq / 512.0                         # 0..1 (anime lower)

    pal_loss = _palette_loss16(pil)                 # anime lower

    # U-shaped edge cue: very low (blur) or very high (line art) → cartoon
    edge_low  = max(0.0, (0.03 - edge_density) / 0.03)
    edge_high = max(0.0, (edge_density - 0.10) / 0.12)
    edge_cartoon = min(1.0, max(edge_low, edge_high))

    pal_cartoon   = 1.0 - min(pal_loss / 200.0, 1.0)  # <200 → more cartoon
    color_cartoon = 1.0 - sparsity                    # fewer color bins → cartoon

    cartoon = float(np.clip(0.45*color_cartoon + 0.35*edge_cartoon + 0.20*pal_cartoon, 0., 1.))
    photo   = 1.0 - cartoon

    dist = {
        "photo": photo,
        "anime/cartoon": cartoon,
        "digital_art": cartoon,
        "meme": 0.0,
        "logo": 0.0,
        "screenshot": 0.0,
        "_edge_density": float(edge_density),
        "_palette_loss16": float(pal_loss),
    }
    label = "photo" if photo >= cartoon else "anime/cartoon"
    conf  = float(dist[label])
    return label, conf, dist


def classify_domain(pil: Image.Image) -> Tuple[bool, str, float, Dict[str, float]]:
    """
    Minimal gate: fuse heuristic (+ CLIP if available), then:
      - If max(non-photo probs) < THRESH -> photo
      - Else -> non-photo (label = argmax non-photo)
    THRESH can be tuned via env CF_NONPHOTO_OK_MAX (default 0.795).
    """
    prompts = [
        "a real-world photograph of a building or place taken by a camera outdoors",
        "an anime illustration, cel-shaded 2D character art, waifu, manga style",
        "a game key visual or splash art poster",
        "a gacha banner or promotional wallpaper for a video game",
        "a meme image with big bold caption text at top/bottom",
        "a simple company logo or icon on a plain background, vector art",
        "a computer screenshot of a website or app UI",
        "digital illustration or CG render, not a real photograph",
    ]
    short = ["photo","anime/cartoon","game_key_visual","gacha_banner",
             "meme","logo","screenshot","digital_art"]

    # --- heuristic baseline
    _, _, h_dist = _heuristic_domain2(pil)
    dist: Dict[str, float] = {
        "photo":            float(h_dist.get("photo", 0.0)),
        "anime/cartoon":    float(h_dist.get("anime/cartoon", 0.0)),
        "digital_art":      float(h_dist.get("digital_art", h_dist.get("anime/cartoon", 0.0))),
        "meme":             0.0,
        "logo":             0.0,
        "screenshot":       0.0,
        "game_key_visual":  0.0,
        "gacha_banner":     0.0,
        "_edge_density":    float(h_dist.get("_edge_density", 0.0)),
        "_palette_loss16":  float(h_dist.get("_palette_loss16", 0.0)),
    }

    # --- fuse CLIP (if available)
    if _HAS_CLIP:
        inputs = _clip_proc(text=prompts, images=pil, return_tensors="pt", padding=True)
        out = _clip_model(**inputs)
        probs = _softmax(out.logits_per_image.detach().cpu().numpy().reshape(-1))
        clip = {short[i]: float(probs[i]) for i in range(len(short))}
        for k in NON_LABELS:
            dist[k] = max(dist.get(k, 0.0), clip.get(k, 0.0))
        strongest_non = max(dist[k] for k in NON_LABELS)
        dist["photo"] = min(clip.get("photo", dist["photo"]), 1.0 - strongest_non)

    # --- single decision rule (no size/tiers)
    NONPHOTO_OK_MAX = float(os.getenv("CF_NONPHOTO_OK_MAX", "0.795"))
    nonmax = max(float(dist.get(k, 0.0)) for k in NON_LABELS)

    if nonmax < NONPHOTO_OK_MAX:
        # Accept as photo; keep 'photo' label, confidence = photo prob
        return True, "photo", float(dist.get("photo", 1.0 - nonmax)), dist

    # Otherwise classify as the strongest non-photo class
    label = max(NON_LABELS, key=lambda k: dist.get(k, 0.0))
    return False, label, float(dist.get(label, 0.0)), dist
