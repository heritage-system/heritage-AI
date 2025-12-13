# app/content_filter.py
from __future__ import annotations
from typing import Dict, Tuple
import os, re, unicodedata
import numpy as np
from PIL import Image

# =================== Config ===================
CONTENT_FILTER_CLIP_ID = os.getenv("CONTENT_FILTER_CLIP", "openai/clip-vit-base-patch32")
CF_PHOTO_MARGIN  = float(os.getenv("CF_PHOTO_MARGIN",  "0.12"))
CF_PHOTO_MIN     = float(os.getenv("CF_PHOTO_MIN",     "0.60"))
CF_NONPHOTO_MAX  = float(os.getenv("CF_NONPHOTO_MAX",  "0.35"))
CF_EDGE_VLOW     = float(os.getenv("CF_EDGE_VLOW",     "0.03"))
CF_PAL_GUARD_MIN = float(os.getenv("CF_PAL_GUARD_MIN", "140"))

_CAPTION_READY = False
_CAPTION_DEVICE = "cpu"
_CAPTION_MAX_NEW_TOKENS = int(os.getenv("CAPTION_MAX_NEW_TOKENS", "48"))
CAPTION_MODEL_ID = os.getenv("CAPTION_MODEL_ID", "Salesforce/blip-image-captioning-base")

# Ngưỡng & danh mục cho nhận diện hoạt động
ACTIVITY_CLIP_MIN = float(os.getenv("ACTIVITY_CLIP_MIN", "0.25"))
ACTIVITY_KEYWORDS = [
    (("ruoc", "kieu", "khiêng kieu", "rong kieu"),           "Nhóm người khiêng kiệu trong đám rước"),
    (("hau dong", "len dong"),                               "Nhóm người thực hiện nghi lễ hầu đồng"),
    (("dang huong", "thap nhang", "nhang", "incense"),       "Nhóm người dâng hương trước bàn thờ"),
    (("quan ho", "hat doi", "liu lo", "li u lo"),            "Nhóm người hát quan họ đối đáp"),
    (("mua lan", "lan su rong"),                             "Nhóm người múa lân"),
    (("mua sap", "bamboo pole"),                             "Nhóm người múa sạp"),
    (("tro choi dan gian", "keo co", "nhay bao"),            "Nhóm người chơi trò chơi dân gian"),
    (("dieu hanh", "ruoc doan", "parade"),                   "Nhóm người diễu hành trên phố"),
    (("danh trong", "trong dong", "drum"),                   "Nhóm người đánh trống truyền thống"),
    (("cheo thuyen", "thuyen", "ghe", "song", "river"),      "Nhóm người chèo thuyền trên sông"),
    (("choi trau", "choi bo", "buffalo fight"),              "Con trâu đang được đem chọi "),
    (("mua roi nuoc", "water puppet"),                       "Màn múa rối nước trên mặt nước"),
    (("cung bai", "te le", "nghi le te", "altar", "ban tho"),"Nhóm người cúng bái trước bàn thờ"),
    (("vong tron", "vong tron quanh ban tho", "circle"),     "Nhóm người tạo thành vòng tròn quanh bàn thờ"),
      (("xoe", "vong xoe", "nhay vong", "nam tay thanh vong",
      "hold hands circle", "circle dance"),
     "Nhóm người nắm tay nhảy vòng tròn"),
    
    # Đồng diễn trên sân khấu lớn ngoài trời (LED, khai mạc festival)
    (("dong dien", "dong dien tap the", "mass performance",
      "san khau ngoai troi", "man hinh led", "led screen",
      "khai mac", "festival stage", "grand opening"),
     "Biểu diễn tập thể trên sân khấu ngoài trời"),
       (
        # tiếng Việt không dấu + tiếng Anh cơ bản
        ("dau vat", "vat co truyen", "vat dan gian", "do vat",
         "vat nhau", "hai nguoi vat", "wrestling", "wrestlers", "grappling"),
        "Hai người đang vật nhau"
    ),
     
]

ACTIVITY_LABELS_EN = [
    ("Nhóm người khiêng kiệu trong đám rước",        "people carrying a palanquin in a procession"),
    ("Nhóm người thực hiện nghi lễ trang trọng",        "spirit medium ritual with colorful costumes and offerings"),
    ("Nhóm người dâng hương trước bàn thờ",          "people offering incense at an altar"),
    ("Nhóm người hát quan họ đối đáp",               "two groups performing Vietnamese quan ho folk duet"),
    ("Nhóm người múa lân",                           "lion dance performance with costume"),
    ("Nhóm người múa sạp",                           "bamboo pole folk dance performance"),
    ("Nhóm người chơi trò chơi dân gian",            "people playing Vietnamese folk games"),
    ("Nhóm người diễu hành trên phố",                "parade with people marching on a street"),
    ("Nhóm người đánh trống truyền thống",           "people beating large traditional drums"),
    ("Nhóm người chèo thuyền trên sông",             "people rowing boats on a river"),
    ("Con trâu đang được đem chọi",                  "two buffaloes fighting each other in an arena"),
    ("Màn múa rối nước trên mặt nước",               "water puppet show performed on water"),
    ("Nhóm người cúng bái trước bàn thờ",            "people praying and making ritual offerings at an altar"),
    ("Nhóm người tạo thành vòng tròn quanh bàn thờ", "people forming a circle around an altar table"),
      ("Nhóm người nắm tay nhảy vòng tròn",
     "large crowd holding hands dancing in circles at a festival"),

    ("Biểu diễn tập thể trên sân khấu ngoài trời",
     "mass synchronized performance on a large outdoor stage with big LED screens"),
    (
        "Hai người đang vật nhau",
        "two men wrestling in a traditional outdoor ring with a large crowd watching"
    ),
]


# Regex loại bỏ “văn hướng dẫn” khi caption bị echo
INSTR_RE = re.compile(
    r"(?i)("
    r"vi[eê]́t\s*m[oô]\s*t[aă]|viet\s*mo\s*ta|"
    r"b[aă]ng\s*(a)?tieng\s*viet|b[aă]ng\s*ti[eế]ng\s*vi[eệ]t|"
    r"g[oồ]m\s*i[t́]?\s*nh[aắ]t|gom\s*it\s*nhat|"
    r"c[aâ]u\s*[123]\s*[:\-–]?|\b\d+\s*cau\b|"
    r"60\s*tu|ro\s*rang|ng[aă]n|"
    r"tr[aá]nh\s*kh[aă]ng\s*[đd]inh|khang\s*dinh|"
    r"t[eê]n\s*d[iị]a\s*danh|d[iị]a\s*danh|"
    r"n[eê]́u\s*kh[oô]ng\s*ch[aă]c|neu\s*khong\s*chac|"
    r"ngoai\s*troi\s*/\s*trong\s*nha|ban\s*ngay\s*/\s*ban\s*[đd]em|"
    r"[đd]oi\s*tuong\s*/\s*ho[aạ]t\s*[đd]ong\s*chinh|uoc\s*luong"
    r")"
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

# =================== Utils ===================
def _softmax(x: np.ndarray) -> np.ndarray:
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()

def _palette_loss16(pil: Image.Image) -> float:
    q = pil.convert("P", palette=Image.ADAPTIVE, colors=16).convert("RGB")
    a = np.asarray(pil.convert("RGB"), dtype=np.float32)
    b = np.asarray(q, dtype=np.float32)
    return float(((a - b) ** 2).mean())

def _normalize_ascii(s: str | None) -> str:
    if not s:
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s

# =================== Day/Night & Indoor/Outdoor ===================
def _guess_day_night(pil: Image.Image) -> str:
    g = np.array(pil.convert("L"), dtype=np.uint8)
    return "ban đêm" if float(g.mean()) < 100.0 else "ban ngày"

def _guess_indoor_outdoor(pil: Image.Image) -> str:
    rgb = np.asarray(pil.convert("RGB"))
    h, w, _ = rgb.shape

    top_h = max(1, h // 4)
    top = rgb[:top_h, :, :]

    top_bright = float(top.mean())
    bottom_bright = float(rgb[h - top_h :, :, :].mean())
    top_brighter = 1.0 if (top_bright > bottom_bright + 12.0) else 0.0

    hsv = np.asarray(pil.convert("HSV"))
    H = hsv[..., 0].astype(np.int16)
    S = hsv[..., 1].astype(np.int16)
    V = hsv[..., 2].astype(np.int16)

    top_H = H[:top_h, :]
    top_S = S[:top_h, :]
    top_V = V[:top_h, :]
    sky_color = (
        (((top_H >= 140) & (top_H <= 210) & (top_S >= 40)) | (top_S <= 35))
        & (top_V >= 160)
    )
    sky_frac = float(sky_color.mean())

    try:
        import cv2
        edges_top = cv2.Canny(cv2.cvtColor(top, cv2.COLOR_RGB2GRAY), 100, 200)
        sky_smooth = 1.0 - float(edges_top.mean()) / 255.0
    except Exception:
        sky_smooth = 0.5

    veg_mask = ((H >= 35) & (H <= 100) & (S >= 60) & (V >= 60))
    veg_frac = float(veg_mask.mean())

    warm_mask = (((H >= 0) & (H <= 50))) & (S >= 30) & (V >= 110)
    warm_frac = float(warm_mask.mean())

    line_score = 0.0
    try:
        import cv2
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        ed = cv2.Canny(gray, 80, 160)
        lines = cv2.HoughLinesP(ed, 1, np.pi/180, threshold=150,
                                minLineLength=max(20, w//10), maxLineGap=10)
        if lines is not None:
            hv = 0
            for l in lines[:200]:
                x1, y1, x2, y2 = l[0]
                dx, dy = abs(x2 - x1), abs(y2 - y1)
                if dx < 3 or dy < 3 or abs(dx - dy) < 3:
                    hv += 1
            line_score = min(1.0, hv / 60.0)
    except Exception:
        pass

    outdoor_score = (
        0.50 * min(1.0, sky_frac * (0.6 + 0.4 * sky_smooth)) +
        0.25 * min(1.0, veg_frac * 2.0) +
        0.10 * top_brighter +
        0.05 * (1.0 - min(1.0, line_score)) +
        0.10 * (1.0 - min(1.0, warm_frac * 2.0))
    )

    return "ngoài trời (ước lượng)" if outdoor_score >= 0.5 else "trong nhà hoặc không rõ (ước lượng)"

def _ensure_vi_triplet(pil: Image.Image, base: str | None) -> str:
    place = _guess_indoor_outdoor(pil)
    time_str = _guess_day_night(pil)
    obj = (base or "").strip()
    if not obj:
        obj = "một nhóm người hoặc hoạt động văn hóa (ước lượng)"
    s1 = f"Cảnh chụp {place} tại một địa điểm công cộng."
    s2 = f"Thời gian ước lượng là {time_str}."
    s3 = obj if obj.endswith((".", "!", "?")) else (obj + ".")
    return f"{s1} {s2} {s3}"

# =================== Photo vs Non-photo gate ===================
NON_LABELS = (
    "anime/cartoon", "game_key_visual", "gacha_banner",
    "digital_art", "meme", "logo", "screenshot"
)

def _heuristic_domain2(pil: Image.Image) -> Tuple[str, float, Dict[str, float]]:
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
    q = (rgb // 32).reshape(-1, 3)
    uniq = np.unique(q, axis=0).shape[0]
    sparsity = uniq / 512.0

    pal_loss = _palette_loss16(pil)

    edge_low  = max(0.0, (0.03 - edge_density) / 0.03)
    edge_high = max(0.0, (edge_density - 0.10) / 0.12)
    edge_cartoon = min(1.0, max(edge_low, edge_high))

    pal_cartoon   = 1.0 - min(pal_loss / 200.0, 1.0)
    color_cartoon = 1.0 - sparsity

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

    if _HAS_CLIP:
        inputs = _clip_proc(text=prompts, images=pil, return_tensors="pt", padding=True)
        out = _clip_model(**inputs)
        probs = _softmax(out.logits_per_image.detach().cpu().numpy().reshape(-1))
        clip = {short[i]: float(probs[i]) for i in range(len(short))}
        for k in NON_LABELS:
            dist[k] = max(dist.get(k, 0.0), clip.get(k, 0.0))
        strongest_non = max(dist[k] for k in NON_LABELS)
        dist["photo"] = min(clip.get("photo", dist["photo"]), 1.0 - strongest_non)

    NONPHOTO_OK_MAX = float(os.getenv("CF_NONPHOTO_OK_MAX", "0.795"))
    nonmax = max(float(dist.get(k, 0.0)) for k in NON_LABELS)

    if nonmax < NONPHOTO_OK_MAX:
        return True, "photo", float(dist.get("photo", 1.0 - nonmax)), dist

    label = max(NON_LABELS, key=lambda k: dist.get(k, 0.0))
    return False, label, float(dist.get(label, 0.0)), dist

# =================== Caption ===================
try:
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor

    _cap_proc  = BlipProcessor.from_pretrained(CAPTION_MODEL_ID)
    _cap_model = BlipForConditionalGeneration.from_pretrained(
        CAPTION_MODEL_ID,
        use_safetensors=True,
        low_cpu_mem_usage=True
    )

    _CAPTION_DEVICE = "cuda" if (torch.cuda.is_available() and os.getenv("CAPTION_USE_CUDA","0")=="1") else "cpu"
    _cap_model = _cap_model.to(_CAPTION_DEVICE).eval()
    _CAPTION_READY = True
except Exception as _e:
    _cap_model = _cap_proc = None
    print(f"[caption] disabled: {_e}")

@torch.no_grad() if 'torch' in globals() else (lambda f: f)
def describe_image(pil: Image.Image, prompt: str | None = None,
                   max_new_tokens: int = _CAPTION_MAX_NEW_TOKENS,
                   num_beams: int = 3) -> str | None:
    if not _CAPTION_READY:
        return None
    try:
        if prompt and prompt.strip():
            inputs = _cap_proc(images=pil, text=prompt.strip(), return_tensors="pt")
        else:
            inputs = _cap_proc(images=pil, return_tensors="pt")
        if _CAPTION_DEVICE == "cuda":
            inputs = {k: v.to("cuda") for k, v in inputs.items()}
        out = _cap_model.generate(**inputs, max_new_tokens=max_new_tokens, num_beams=num_beams)
        text = _cap_proc.decode(out[0], skip_special_tokens=True).strip()
        return text or None
    except Exception as e:
        print(f"[caption] error: {e}")
        return None

def _sanitize_caption(cap: str | None, prompt: str | None) -> str | None:
    t = (cap or "").strip()
    if not t:
        return None

    n_t = _normalize_ascii(t)
    n_p = _normalize_ascii(prompt)

    # Cắt phần đầu nếu giống prompt
    if n_p and n_t.startswith(n_p[: max(10, int(len(n_p) * 0.6))]):
        if t.lower().startswith((prompt or "").strip().lower()):
            t = t[len((prompt or "").strip()):].lstrip(" :,-–—")
        else:
            cut = int(len(prompt or "") * 0.8)
            t = t[cut:].lstrip(" :,-–—")
        n_t = _normalize_ascii(t)

    # Loại cụm hướng dẫn + rút gọn
    t = INSTR_RE.sub("", t)
    t = re.sub(r"\([^)]*\)", "", t)
    t = re.sub(r"\s{2,}", " ", t).strip(" ,;:-–—")

    return t or None

# Wrapper sinh mô tả tiếng Việt ≥3 câu
def describe_image_vi_triplet(pil: Image.Image, user_prompt: str | None = None) -> str:
    """
    Tạo 3 câu: (1) bối cảnh trong/ngoài trời, (2) thời gian ước lượng,
    (3) hoạt động chính. Không gọi BLIP với default prompt để tránh echo.
    Ưu tiên đoán hoạt động bằng _guess_activity (CLIP/keyword).
    """
    # Lấy activity từ CLIP zero-shot + keyword (dùng user_prompt làm gợi ý nếu có)
    act = _guess_activity(pil, caption_hint=user_prompt)

    # Ghép triplet: place/time + activity (fallback câu chung nếu không chắc)
    return _ensure_vi_triplet(pil, act)

# =================== Activity (giữ nguyên API) ===================
def _guess_activity(pil: Image.Image, caption_hint: str | None = None) -> str | None:
    """Đoán hoạt động đang diễn ra trong ảnh; ưu tiên CLIP, fallback từ khóa."""
    # Fallback: dò keyword trong caption gợi ý
    n = _normalize_ascii(caption_hint)
    if n:
        for keys, label in ACTIVITY_KEYWORDS:
            if any(k in n for k in keys):
                return label

    # Zero-shot CLIP
    if _HAS_CLIP:
        try:
            texts = [f"{vi}. {en}" for (vi, en) in ACTIVITY_LABELS_EN]
            inputs = _clip_proc(text=texts, images=pil, return_tensors="pt", padding=True)
            out = _clip_model(**inputs)
            probs = _softmax(out.logits_per_image.detach().cpu().numpy().reshape(-1))
            j = int(np.argmax(probs))
            if float(probs[j]) >= ACTIVITY_CLIP_MIN:
                return ACTIVITY_LABELS_EN[j][0]
        except Exception:
            pass

    return None
