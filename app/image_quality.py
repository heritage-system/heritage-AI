# app/image_quality.py
from __future__ import annotations
from typing import Tuple
import numpy as np
from PIL import Image

try:
    import cv2
except Exception:
    cv2 = None

# --- core scores -------------------------------------------------------------

def _to_gray_np(pil: Image.Image) -> np.ndarray:
    # uint8 → best for OpenCV filters
    return np.array(pil.convert("L"), dtype=np.uint8)

def blur_score_laplacian(pil: Image.Image) -> float:
    """
    Variance of the Laplacian — higher = sharper. Scale-dependent but very robust.
    Typical ranges:
      * very blurry: < 20    * usable: 100–300+   * sharp: 1000+
    """
    g = _to_gray_np(pil)
    if cv2 is None:
        # fallback Laplacian via NumPy if OpenCV is missing
        k = np.array([[0,  1, 0],
                      [1, -4, 1],
                      [0,  1, 0]], dtype=np.float32)
        lap = abs(np.real(np.fft.ifft2(np.fft.fft2(g) * np.fft.fft2(k, g.shape))))
        return float(lap.var())
    return float(cv2.Laplacian(g, cv2.CV_64F).var())

def blur_score_tenengrad(pil: Image.Image, ksize: int = 3) -> float:
    """
    Tenengrad (mean gradient magnitude^2).
    Larger = sharper. Less scale-sensitive than Laplacian.
    """
    g = _to_gray_np(pil)
    if cv2 is None:
        # simple Sobel replacement if OpenCV not available
        sx = np.array([[-1, 0, 1],
                       [-2, 0, 2],
                       [-1, 0, 1]], dtype=np.float32)
        sy = sx.T
        gx = abs(np.real(np.fft.ifft2(np.fft.fft2(g) * np.fft.fft2(sx, g.shape))))
        gy = abs(np.real(np.fft.ifft2(np.fft.fft2(g) * np.fft.fft2(sy, g.shape))))
        g2 = gx * gx + gy * gy
        return float(g2.mean())
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=ksize)
    g2 = gx * gx + gy * gy
    return float(np.mean(g2))

# --- convenience -------------------------------------------------------------

def is_blurry(
    pil: Image.Image,
    method: str = "laplacian",
    thresh: float | None = None
) -> Tuple[bool, float, float]:
    """
    Returns: (is_blurry, score, threshold_used)
    Default thresholds are conservative and work well for 720–1080p images.
    """
    w, h = pil.size
    largest = max(w, h)
    if method == "tenengrad":
        score = blur_score_tenengrad(pil)
        # Tenengrad is usually ≫ 1e3 for sharp images of this size
        t = 5_000.0 if thresh is None else float(thresh)
    else:
        score = blur_score_laplacian(pil)
        # Laplacian-variance heuristic (works well for ~1k px on long side)
        # scale-aware: t grows ~quadratically with size
        base = 120.0
        scale = largest / 1000.0
        t = (base * (scale ** 2)) if thresh is None else float(thresh)

    return (score < t), float(score), float(t)
