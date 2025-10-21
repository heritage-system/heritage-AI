# build_indices.py  (NO OCR)
import os, pickle, faiss, requests, math
from io import BytesIO
from PIL import Image
import numpy as np
from tqdm import tqdm
from urllib.parse import urlsplit, urlunsplit

# app modules
from app.database import fetch_media_images, fetch_heritage_texts, extract_frames_from_video
from app.model_clip import image_to_embedding
from app.model_text import text_to_embedding

# ======================= CONFIG =======================
IMG_INDEX_PATH = "indices/image_index.faiss"
TXT_INDEX_PATH = "indices/text_index.faiss"
IMAGE_META = "mappings/image_meta.pkl"
TEXT_META = "mappings/text_meta.pkl"

os.makedirs("indices", exist_ok=True)
os.makedirs("mappings", exist_ok=True)

# Control video sampling
FRAME_EVERY_SEC = float(os.getenv("FRAME_EVERY_SEC", "2.5"))   # lấy 1 frame mỗi 2.5s
MAX_FRAMES_PER_VIDEO = int(os.getenv("MAX_FRAMES_PER_VIDEO", "40"))  # cap số frame/video

# ======================================================

def download_image(url, timeout=12, allow_insecure=True):
    from urllib.parse import urlsplit, urlunsplit
    from io import BytesIO
    import certifi, urllib3, warnings

    parts = urlsplit(url)
    referer = urlunsplit((parts.scheme, parts.netloc, "/", "", ""))
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Referer": referer,
        "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
    }

    try:
        # ✅ use CA bundle
        r = requests.get(url, headers=headers, timeout=timeout, verify=certifi.where())
        r.raise_for_status()
    except requests.exceptions.SSLError as e:
        if not allow_insecure:
            raise
        # optional: log once, but suppress the warning for this single request
        host = parts.netloc
        print(f"⚠️ TLS verify failed for {host}. Falling back to insecure download.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", urllib3.exceptions.InsecureRequestWarning)
            r = requests.get(url, headers=headers, timeout=timeout, verify=False)
            r.raise_for_status()

    return Image.open(BytesIO(r.content)).convert("RGB")


def build_image_video_index(max_frames_per_video=MAX_FRAMES_PER_VIDEO, every_sec=FRAME_EVERY_SEC):
    """
    Build only the IMAGE/VIDEO frame vector index (no OCR).
    """
    image_embs = []
    image_meta = []

    rows = fetch_media_images()
    for media_id, heritage_id, url, media_type, desc in tqdm(rows, desc="media rows"):
        if not url:
            continue
        print(f"Processing media {media_id}, type={media_type}, url={url}")
        url_l = (url or "").lower()
        is_youtube = ("youtube.com/watch" in url_l) or ("youtu.be/" in url_l)
        if media_type and media_type.upper() == "IMAGE" and is_youtube:
            media_type = "VIDEO"  # normalize

        if "example.com" in url_l:
            continue

        try:
            if media_type and media_type.upper() == "IMAGE":
                try:
                    img = download_image(url)
                except Exception as e:
                    print("❌ image download failed:", url, e)
                    continue

                try:
                    emb = image_to_embedding(img)   # float32, normalized inside or normalize below
                    image_embs.append(emb)
                    image_meta.append({
                        "media_id": int(media_id),
                        "heritage_id": int(heritage_id),
                        "url": url,
                        "is_video": False,
                        "frame_idx": None,
                        "note": desc
                    })
                except Exception as e:
                    print(f"❌ image embed failed for {url}: {e}")

            elif media_type and media_type.upper() == "VIDEO":
                frames = extract_frames_from_video(
                    url, every_sec=1, max_frames=None
                )
                if not frames:
                    print(f"⚠️ No frames extracted for video: {url}")
                    continue
                print(f"✅ Extracted {len(frames)} frames from video: {url}")

                for idx, pil in enumerate(frames):
                    try:
                        emb = image_to_embedding(pil)
                        image_embs.append(emb)
                        image_meta.append({
                            "media_id": int(media_id),
                            "heritage_id": int(heritage_id),
                            "url": url,
                            "is_video": True,
                            "frame_idx": int(idx),
                            "note": desc
                        })
                    except Exception as e:
                        print(f"❌ Frame {idx} embed failed for {url}: {e}")
            else:
                continue

        except Exception as e:
            print("❌ Error processing media:", url, e)
            continue

    if not image_embs:
        print("No image/video vectors to index.")
        return

    X = np.stack(image_embs).astype("float32")
    dim = X.shape[1]
    print(f"Indexing {len(X)} image/frame vectors (dim={dim})")
    faiss.normalize_L2(X)
    idx = faiss.IndexFlatIP(dim)  # cosine via normalized vectors
    idx.add(X)
    faiss.write_index(idx, IMG_INDEX_PATH)
    pickle.dump(image_meta, open(IMAGE_META, "wb"))
    print("Saved image index and meta.")
    print("Total embeddings:", len(image_embs))

def build_text_index():
    """
    Build text index from heritage name + description ONLY (no OCR).
    """
    text_embs = []
    text_meta = []

    rows = fetch_heritage_texts()
    for hid, name, description in rows:
        text = ((name or "") + " " + (description or "")).strip()
        if not text:
            continue
        emb = text_to_embedding(text)
        text_embs.append(emb)
        text_meta.append({
            "source": "HERITAGE",
            "heritage_id": int(hid),
            "text_preview": text[:400]
        })

    if not text_embs:
        print("No text embeddings found.")
        return

    Y = np.stack(text_embs).astype("float32")
    dim = Y.shape[1]
    print(f"Indexing {len(Y)} text vectors (dim={dim})")
    faiss.normalize_L2(Y)
    idx = faiss.IndexFlatIP(dim)
    idx.add(Y)
    faiss.write_index(idx, TXT_INDEX_PATH)
    pickle.dump(text_meta, open(TEXT_META, "wb"))
    print("Saved text index and meta.")

if __name__ == "__main__":
    build_image_video_index()   # uses env FRAME_EVERY_SEC & MAX_FRAMES_PER_VIDEO
    build_text_index()
    print("✅ FAISS indices built & saved (image + text (no OCR)).")
