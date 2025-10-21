# app/model_clip.py
import math
from typing import List
import numpy as np
from PIL import Image, ImageOps
import torch
from transformers import CLIPModel, CLIPProcessor
from transformers import AutoProcessor, AutoTokenizer, CLIPModel
# OpenCV là tùy chọn: dùng để CLAHE nếu có
try:
    import cv2
except Exception:
    cv2 = None

_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Đặt tên biến tránh đè
_CLIP = CLIPModel.from_pretrained(
    "openai/clip-vit-base-patch32", use_safetensors=True
).to(_DEVICE)
_CLIP_PROC = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


def _clip_embed(pil: Image.Image) -> np.ndarray:
    inputs = _CLIP_PROC(images=pil, return_tensors="pt").to(_DEVICE)
    with torch.no_grad():
        feats = _CLIP.get_image_features(**inputs)
    emb = feats[0].detach().cpu().numpy()
    emb = emb / np.linalg.norm(emb)
    return emb.astype("float32")


def image_to_embedding(pil_image: Image.Image) -> np.ndarray:
    """Giữ API cũ để tương thích."""
    return _clip_embed(pil_image)


# ---------------- Low-light helpers ----------------

def _mean_brightness(pil: Image.Image) -> float:
    arr = np.asarray(pil.convert("L"), dtype=np.float32) / 255.0
    return float(arr.mean())

def _clahe_rgb(pil: Image.Image) -> Image.Image:
    """Ưu tiên CLAHE nếu có OpenCV; nếu không, trả về ảnh gốc."""
    if cv2 is None:
        return pil
    lab = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    l2 = clahe.apply(l)
    lab2 = cv2.merge([l2, a, b])
    rgb = cv2.cvtColor(lab2, cv2.COLOR_LAB2RGB)
    return Image.fromarray(rgb)

def _gamma_up(pil: Image.Image, target_mean: float = 0.60) -> Image.Image:
    """Tăng sáng bằng gamma sao cho mean xấp xỉ target_mean."""
    m = _mean_brightness(pil) + 1e-6
    if m >= target_mean:
        return pil
    # gamma > 1 sẽ làm ảnh sáng hơn (áp dụng trên không gian 0..1)
    # chọn gamma bằng tỷ lệ log để tránh gắt
    gamma = max(0.7, min(3.5, math.log(target_mean) / math.log(m)))
    arr = np.asarray(pil).astype(np.float32) / 255.0
    arr = np.power(arr, 1.0 / gamma)
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


# ---------------- Crop generators ----------------

def _center_crop(pil: Image.Image, scale: float) -> Image.Image:
    w, h = pil.size
    cw, ch = int(w * scale), int(h * scale)
    left = (w - cw) // 2
    top = (h - ch) // 2
    return pil.crop((left, top, left + cw, top + ch))

def _rect_crop_norm(pil: Image.Image, cx: float, cy: float, nw: float, nh: float) -> Image.Image:
    """Crop theo tọa độ chuẩn hóa (0..1)."""
    W, H = pil.size
    w, h = int(W * nw), int(H * nh)
    x0 = max(0, int(cx * W - w // 2))
    y0 = max(0, int(cy * H - h // 2))
    x1 = min(W, x0 + w)
    y1 = min(H, y0 + h)
    return pil.crop((x0, y0, x1, y1))


# ---------------- Robust embeddings (TTA) ----------------

def robust_image_embeddings(
    pil_image: Image.Image,
    max_crops: int = 12,
    do_flip: bool = True,
    night_enhance: bool = True,
) -> List[np.ndarray]:
    """
    Trả về list embedding cho nhiều biến thể của ảnh truy vấn:
    - Full, center crop (0.85/0.70), 4 góc (0.70),
      dải ngang & dọc (0.60 x 1.0 / 1.0 x 0.60)
    - Ảnh lật cho một vài biến thể (giới hạn để không quá nặng)
    - Tự tăng sáng (CLAHE/Gamma) khi ảnh tối
    """
    imgs: List[Image.Image] = []
    base = pil_image

    # Bộ cơ bản
    imgs.append(base)
    imgs.append(_center_crop(base, 0.85))
    imgs.append(_center_crop(base, 0.70))
    for (cx, cy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]:
        imgs.append(_rect_crop_norm(base, cx, cy, 0.70, 0.70))
    # Dải ngang/dọc trung tâm
    imgs.append(_rect_crop_norm(base, 0.5, 0.5, 0.60, 1.00))
    imgs.append(_rect_crop_norm(base, 0.5, 0.5, 1.00, 0.60))

    # Áp tăng sáng nếu thật sự tối
    if night_enhance and _mean_brightness(base) < 0.42:
        bright = _clahe_rgb(base)
        imgs.append(bright)
        imgs.append(_center_crop(bright, 0.70))
        # Nếu chưa đủ, bổ sung 1 gamma-up nhẹ
        imgs.append(_gamma_up(base, target_mean=0.58))

    # Lật gương cho một vài biến thể đầu tiên
    if do_flip:
        for im in imgs[:3]:
            imgs.append(ImageOps.mirror(im))

    # Khử trùng lặp & cắt bớt theo max_crops
    uniq: List[Image.Image] = []
    seen = set()
    for im in imgs:
        key = (im.size, im.getbbox())
        if key in seen:
            continue
        seen.add(key)
        uniq.append(im)
        if len(uniq) >= max_crops:
            break

    # Tính embedding
    embs = [_clip_embed(im) for im in uniq]
    return embs
