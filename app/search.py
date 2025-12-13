# app/search.py
import os, pickle
from typing import Dict, Any, List, Tuple

import faiss
import numpy as np
from app.model_clip import image_to_embedding, robust_image_embeddings
from app.database import fetch_heritage_info_bulk
from app.image_quality import is_blurry
from app.image_enhance import enhance_image
from app.content_filter import classify_domain, NON_LABELS
from app.database import fetch_heritage_search_bulk
from app.content_filter import classify_domain, NON_LABELS, describe_image,describe_image_vi_triplet

# =================== Config (tập trung, không lặp) ===================
NONPHOTO_DROP        = os.getenv("NONPHOTO_DROP", "1") == "1"
NONPHOTO_MINCONF     = float(os.getenv("NONPHOTO_MINCONF", "0.55"))
NONPHOTO_MIN_LONG    = int(os.getenv("NONPHOTO_MIN_LONG", "384"))

ENHANCE_ON_BLUR      = os.getenv("ENHANCE_ON_BLUR", "1") == "1"
REJECT_BLURRY        = os.getenv("REJECT_BLURRY", "1") == "1"
BLUR_METHOD          = os.getenv("BLUR_METHOD", "laplacian")
BLUR_THRESH_ENV      = os.getenv("BLUR_THRESH")  # optional

IMG_INDEX_PATH       = "indices/image_index.faiss"
IMAGE_META           = "mappings/image_meta.pkl"

ENHANCE_PURPOSE      = os.getenv("ENHANCE_PURPOSE", "search")  # "search" | "display" | "sr"
ENHANCE_UPSCALE      = int(os.getenv("ENHANCE_UPSCALE", "2"))
ENHANCE_PREFER_FACES = os.getenv("ENHANCE_PREFER_FACES", "0") == "1"

EARLYDROP_RATIO      = float(os.getenv("BLUR_EARLYDROP_RATIO", "0.225"))
EARLYDROP_ABS_ENV    = os.getenv("BLUR_EARLYDROP_ABS")  # optional
EARLYDROP_TABLE_ENV  = os.getenv("BLUR_EARLYDROP_TABLE")  # e.g. "1280:12,1000:26,800:76,0:0"
BLUR_EPS             = float(os.getenv("BLUR_EPS", "1e-6"))

# preload
img_idx   = faiss.read_index(IMG_INDEX_PATH)
image_meta = pickle.load(open(IMAGE_META, "rb"))


# =================== Helpers ===================
def _gather_candidates(D: np.ndarray, I: np.ndarray) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for score, idx in zip(D, I):
        meta = image_meta[int(idx)]
        out.append({
            "score": float(score),
            "media_id": int(meta["media_id"]),
            "heritage_id": int(meta["heritage_id"]),
            "url": meta["url"],
            "is_video": bool(meta.get("is_video", False)),
            "frame_idx": meta.get("frame_idx"),
            "note": meta.get("note"),
            "meta_index": int(idx),
        })
    return out


def _earlydrop_from_table(longest: int) -> float | None:
    if not EARLYDROP_TABLE_ENV:
        return None
    rules: List[Tuple[int, float]] = []
    for spec in EARLYDROP_TABLE_ENV.split(","):
        spec = spec.strip()
        if not spec or ":" not in spec:
            continue
        lo, thr = spec.split(":", 1)
        rules.append((int(lo), float(thr)))
    for min_long, thr in sorted(rules, key=lambda x: x[0], reverse=True):
        if longest >= min_long:
            return thr
    return None


# =================== Main ===================
def search_image(
    pil_image,
    top_k: int = 20,
    aggregate_topk: int = 10,
    score_threshold: float = 0.65,
    robust: bool = True,
    max_crops: int = 12,
    do_flip: bool = True,
    night_enhance: bool = True,
    caption_prompt: str | None = None,   # <--- NEW
):
   # ---------- 0) Blur check + (optional) enhance FIRST ----------
    w, h = pil_image.size
    thresh_val = float(BLUR_THRESH_ENV) if BLUR_THRESH_ENV is not None else None

    is_blur0, s0, t0 = is_blurry(pil_image, method=BLUR_METHOD, thresh=thresh_val)
    L = max(w, h)
    table_thr = _earlydrop_from_table(L)
    early_drop_t = table_thr if table_thr is not None else (EARLYDROP_RATIO * t0)
    if EARLYDROP_ABS_ENV is not None:
        early_drop_t = max(early_drop_t, float(EARLYDROP_ABS_ENV))

# Hard-drop super blurry before any enhance
    if s0 < (early_drop_t - BLUR_EPS):
        raise EarlyDropError(s0, early_drop_t, t0)

    if is_blur0:
        if ENHANCE_ON_BLUR:
            fixed, backend = enhance_image(
            pil_image,
            purpose=ENHANCE_PURPOSE,
            prefer_faces=ENHANCE_PREFER_FACES,
            upscale=ENHANCE_UPSCALE,
        )
            is_blur1, s1, t1 = is_blurry(fixed, method=BLUR_METHOD, thresh=thresh_val)
            print(f"🔧 Enhanced with {backend} | blur before={s0:.2f} thr={t0:.2f} → after={s1:.2f} thr={t1:.2f}")
            pil_image = fixed

        # Block only if still blurry after enhancement
            if REJECT_BLURRY and is_blur1:
                raise StillBlurryError(s1, max(t1, early_drop_t), backend)
        elif REJECT_BLURRY:
            # Not enhancing but blurry -> block softly
            print(f"⚠️  Input appears blurry (score={s0:.2f} < {t0:.2f}, method={BLUR_METHOD}).")
            return []
# If not blurry, just continue without printing anything


    # ---------- 1) Domain filter (sau khi đã xử lý blur) ----------
    is_photo, label, conf, dist = classify_domain(pil_image)
    input_desc = describe_image_vi_triplet(pil_image, user_prompt=caption_prompt)
    nonphoto_conf = max(float(dist.get(k, 0.0)) for k in NON_LABELS)

    print(
        f"[content-filter] is_photo={is_photo} label={label} conf={conf:.3f} "
        f"nonphoto={nonphoto_conf:.3f} edge={float(dist.get('_edge_density',1.0)):.3f} "
        f"palLoss16={float(dist.get('_palette_loss16',999.0)):.1f} size={w}x{h}"
    )

    # chỉ cần không phải ảnh là dừng
    if NONPHOTO_DROP and (not is_photo):
        return {
            "error": {
                "code": "NON_PHOTOGRAPHIC",
                "label": label,
                "confidence": round(nonphoto_conf, 3),
                "message": "This looks like anime/digital art or a non-photo. Please upload a real-world photo of the heritage site.",
                "probs": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in dist.items()},
                "size": [w, h],
            }
        }

    if max(w, h) < NONPHOTO_MIN_LONG:
        return {
            "error": {
                "code": "IMAGE_TOO_SMALL",
                "message": f"Image too small (max side {max(w,h)} < {NONPHOTO_MIN_LONG}).",
                "size": [w, h],
            }
        }

    # ---------- 3) Tính embedding truy vấn ----------
    if robust:
        Q_list = robust_image_embeddings(
            pil_image, max_crops=max_crops, do_flip=do_flip, night_enhance=night_enhance
        )
    else:
        Q_list = [image_to_embedding(pil_image)]

    Q = np.stack(Q_list).astype("float32")

    # ---------- 4) FAISS search ----------
    D, I = img_idx.search(Q, top_k)

    # ---------- 5) Pool theo meta_index ----------
    pooled_by_meta: Dict[int, Dict[str, Any]] = {}
    for qi in range(D.shape[0]):
        for hit in _gather_candidates(D[qi], I[qi]):
            m = hit["meta_index"]
            if m not in pooled_by_meta or hit["score"] > pooled_by_meta[m]["score"]:
                pooled_by_meta[m] = hit

    candidates = list(pooled_by_meta.values())

    # ---------- 6) Gộp theo heritage_id ----------
    agg: Dict[int, Dict[str, Any]] = {}
    for hit in candidates:
        hid = hit["heritage_id"]
        if hid not in agg:
            agg[hid] = {"heritage_id": hid, "best_score": hit["score"], "evidence": [hit]}
        else:
            if hit["score"] > agg[hid]["best_score"]:
                agg[hid]["best_score"] = hit["score"]
            agg[hid]["evidence"].append(hit)

    results = sorted(agg.values(), key=lambda x: x["best_score"], reverse=True)

    # ---------- 7) Lọc ngưỡng + enrich ----------
    # filtered = [r for r in results if r["best_score"] >= score_threshold][:aggregate_topk]
    # heritage_ids = [r["heritage_id"] for r in filtered]
    # info_map = fetch_heritage_info_bulk(heritage_ids) if heritage_ids else {}

    # out: List[Dict[str, Any]] = []
    # for r in filtered:
    #     hid = r["heritage_id"]
    #     info = info_map.get(hid, {})
    #     out.append({
    #         "heritage_id": hid,
    #         "score": float(r["best_score"]),
    #         "name": info.get("name"),
    #         "description": info.get("description"),
    #         "avatar_url": info.get("avatar_url"),
    #         "evidence": r["evidence"],
    #     })
    # return {"matches": out}
    filtered = [r for r in results if r["best_score"] >= score_threshold][:aggregate_topk]
    heritage_ids = [r["heritage_id"] for r in filtered]

    detail_map = fetch_heritage_search_bulk(heritage_ids) if heritage_ids else {}

    matches: List[Dict[str, Any]] = []
    for r in filtered:
        hid = r["heritage_id"]
        item = detail_map.get(hid)
        if not item:
            continue

    # Option A: TRẢ ĐÚNG HeritageSearchResponse (không kèm score/evidence)
        #matches.append(item)

    # Option B (tuỳ chọn): vẫn kèm aiScore/aiEvidence mà không phá UI
        item["score"] = float(r["best_score"])
        
        #item["evidence"] = r["evidence"]
        matches.append(item)

    return {"matches": matches, "inputDescription": input_desc}



# =================== Errors ===================
class EarlyDropError(Exception):
    def __init__(self, score: float, threshold: float, t0: float, message: str | None = None):
        self.score = float(score)
        self.threshold = float(threshold)
        self.t0 = float(t0)
        self.message = message or f"Too blurry before enhance: score={score:.2f} < early_drop={threshold:.2f} (t0={t0:.2f})"
        super().__init__(self.message)


class StillBlurryError(Exception):
    def __init__(self, score_after: float, threshold_after: float, backend: str, message: str | None = None):
        self.score = float(score_after)
        self.threshold = float(threshold_after)
        self.backend = backend
        self.message = message or (
            f"Still blurry after enhance (score={score_after:.2f} < {threshold_after:.2f}, backend={backend})."
        )
        super().__init__(self.message)
