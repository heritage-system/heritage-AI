# app/image_enhance.py
from __future__ import annotations
from typing import Tuple, Optional
import os
import numpy as np
from PIL import Image, ImageFilter, ImageOps
def _ensure_torchvision_compat():
    try:
        import importlib, sys, types
        # If the old module doesn't exist, alias the new functional API to it
        importlib.import_module("torchvision.transforms.functional_tensor")
    except Exception:
        try:
            import torchvision.transforms.functional as F
            shim = types.ModuleType("torchvision.transforms.functional_tensor")
            shim.__dict__.update(F.__dict__)
            sys.modules["torchvision.transforms.functional_tensor"] = shim
        except Exception:
            pass
# Optional heavy backends (loaded lazily)
_HAS_TORCH = False
try:
    import torch  # type: ignore
    _HAS_TORCH = True
except Exception:
    pass

def _pil_to_np_rgb(pil: Image.Image) -> np.ndarray:
    return np.array(pil.convert("RGB"))

def _np_to_pil_rgb(arr: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), "RGB")

# ---------- lightweight fallback (always available) -------------------------
def _unsharp_mask(pil: Image.Image, radius=2.5, amount=1.75, threshold=2) -> Image.Image:
    """Fast, conservative sharpening (doesn't hallucinate details)."""
    return pil.filter(ImageFilter.UnsharpMask(radius=radius, percent=int(amount * 100), threshold=threshold))

def _contrast_pop(pil: Image.Image, clip_limit=3.0, tile=(8, 8)) -> Image.Image:
    """Local contrast improve via CLAHE (PIL-compatible)."""
    try:
        import cv2
        yuv = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2YUV)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile)
        yuv[:, :, 0] = clahe.apply(yuv[:, :, 0])
        rgb = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB)
        return _np_to_pil_rgb(rgb)
    except Exception:
        # Fallback: simple contrast autopercent
        return ImageOps.autocontrast(pil, cutoff=1)

def _fast_enhance(pil: Image.Image) -> Image.Image:
    pil = _contrast_pop(pil)
    pil = _unsharp_mask(pil, radius=1.8, amount=1.65, threshold=2)
    return pil

# ---------- Real-ESRGAN / GFPGAN (preferred when available) -----------------
def _try_realesrgan(pil: Image.Image, scale: int = 2) -> Optional[Image.Image]:
    """
    Upscale + restore with Real-ESRGAN (requires model weights).
    Set REALESRGAN_MODEL to a .pth (e.g. 'realesr-general-x4v3.pth').
    """
    if not _HAS_TORCH:
        return None
    _ensure_torchvision_compat() 
    try:
        from realesrgan import RealESRGANer  # type: ignore
        from basicsr.archs.rrdbnet_arch import RRDBNet  # type: ignore

        model_path = os.getenv("REALESRGAN_MODEL")  # e.g. /weights/realesr-general-x4v3.pth
        if not model_path:
            print("Real-ESRGAN: REALESRGAN_MODEL not set"); return None
        if not os.path.exists(model_path):
            print(f"Real-ESRGAN: model not found at {model_path}"); return None

        # default general x4 model; will still work when scale=2 (RealESRGAN handles it)
        net = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        upsampler = RealESRGANer(
            scale=4,
            model_path=model_path,
            model=net,
            tile=0, tile_pad=10, pre_pad=0, half=True if torch.cuda.is_available() else False,
        )
        out, _ = upsampler.enhance(_pil_to_np_rgb(pil), outscale=scale)
        return _np_to_pil_rgb(out)
    except Exception as e:
        print("Real-ESRGAN failed:", repr(e)); return None

def _try_gfpgan_facefix(pil: Image.Image, bg_upscale: int = 2) -> Optional[Image.Image]:
    """
    Face restoration; pairs nicely with Real-ESRGAN. Needs GFPGAN model.
    Set GFPGAN_MODEL to 'GFPGANv1.4.pth' (or similar).
    """
    if not _HAS_TORCH:
        return None
    _ensure_torchvision_compat() 
    try:
        from gfpgan import GFPGANer  # type: ignore

        model_path = os.getenv("GFPGAN_MODEL")  # e.g. /weights/GFPGANv1.4.pth
        if not model_path or not os.path.exists(model_path):
            return None

        restorer = GFPGANer(
            model_path=model_path, upscale=bg_upscale,
            arch="clean", channel_multiplier=2, bg_upsampler=None
        )
        _, _, restored = restorer.enhance(_pil_to_np_rgb(pil), has_aligned=False, only_center_face=False, paste_back=True)
        return _np_to_pil_rgb(restored)
    except Exception:
        return None

# ---------- public API -------------------------------------------------------
def enhance_image(
    pil: Image.Image,
    purpose: str = "display",     # "display" | "search"
    prefer_faces: bool = True,
    upscale: int = 2
) -> Tuple[Image.Image, str]:
    """
    Returns: (enhanced_pil, backend_used)
    Backends (in order): [GFPGAN(+RealESRGAN)], RealESRGAN, fallback sharpen.
    For purpose='search', we avoid heavy hallucination (milder look).
    """
    if purpose == "search":
        # minimal changes so CLIP embeddings remain faithful
        return _fast_enhance(pil), "fast_unsharp"

    # display-quality path: try strong AI models first
    if prefer_faces:
        face = _try_gfpgan_facefix(pil, bg_upscale=upscale)
        if face is not None:
            return face, "gfpgan"

    sr = _try_realesrgan(pil, scale=upscale)
    if sr is not None:
        return sr, "realesrgan"

    # fallback
    return _fast_enhance(pil), "fast_unsharp"
