# app/database.py
import math
import re
from typing import Dict, List, Optional, Tuple
import os
import pyodbc
import os, tempfile, subprocess, shutil
from subprocess import CalledProcessError
from PIL import Image
import cv2
from typing import Dict, List, Optional, Tuple  # make sure List, Dict are imported
# ---- OPTIONAL media deps (only needed if you index videos) ----
import tempfile
import requests
from io import BytesIO
from PIL import Image
from urllib.parse import urlparse, parse_qs
# OpenCV có thể không cài sẵn -> bắt lỗi mềm
try:
    import cv2  # type: ignore
except Exception:
    cv2 = None

# pytube chỉ cần cho YouTube; nếu thiếu sẽ bỏ qua video YouTube
try:
    from pytube import YouTube  # type: ignore
except Exception:
    YouTube = None

# CONN_STR = (os.getenv("SQLSERVER_CONN_STR") or "").strip()
CONN_STR = (os.getenv("SQLSERVER_CONN_STR") or "").strip()
# Ẩn mật khẩu khi log: thay phần sau Pwd=/Password= bằng ****
_MASK_RE = re.compile(r'(?i)((?:Pwd|Password)\s*=\s*)(?:\{[^}]*\}|[^;]*)')

def _mask_conn(s: str) -> str:
    return _MASK_RE.sub(r'\1****', s)

if not CONN_STR:
    raise RuntimeError(
        "Thiếu biến môi trường SQLSERVER_CONN_STR (full ODBC connection string). "
        "Ví dụ: Driver={ODBC Driver 17 for SQL Server};Server=tcp:host,1433;Database=DB;Uid=USER;Pwd={p@ss;with;semi};Encrypt=yes;TrustServerCertificate=no;Connection Timeout=30;"
    )

def get_connection():
    # Nếu cần debug:
    # print(f"Connecting with: {_mask_conn(CONN_STR)}")
    return pyodbc.connect(CONN_STR)
def _canon_youtube(url: str) -> str:
    u = urlparse(url)
    host = u.netloc.lower()
    if "youtube.com" in host or "youtu.be" in host:
        vid = None
        if "youtu.be" in host:
            vid = u.path.lstrip("/").split("/")[0] or None
        else:
            q = parse_qs(u.query)
            if "v" in q and q["v"]:
                vid = q["v"][0]
        if vid:
            return f"https://www.youtube.com/watch?v={vid}"
    return url

def _yt_id(url: str) -> str | None:
    u = urlparse(url)
    if "youtu.be" in u.netloc.lower():
        return u.path.lstrip("/").split("/")[0] or None
    return parse_qs(u.query).get("v", [None])[0]

# ===================== MEDIA HELPERS =====================

def extract_frames_from_video(
    url: str,
    max_frames: Optional[int] = None,   # optional safety cap
    every_sec: float = 2.0,             # sample one frame every N seconds
    start_sec: float = 0.0,
    end_sec: Optional[float] = None,
):
    """
    Download one video (never playlists) at <=480p, cache it, then sample frames
    based on time: one frame every `every_sec` seconds. Use `max_frames` as an
    optional safety cap to avoid exploding the index on very long videos.
    """
    frames = []
    tmp_path = None
    try:
        is_yt = ("youtube.com" in url.lower()) or ("youtu.be" in url.lower())
        if is_yt:
            url = _canon_youtube(url)

        ytdlp = shutil.which("yt-dlp")
        ffmpeg = shutil.which("ffmpeg") or shutil.which("ffmpeg.exe")
        video_path = None

        # cache path (per video id) to avoid re-downloads
        cache_dir = os.path.join(tempfile.gettempdir(), "yt_cache")
        os.makedirs(cache_dir, exist_ok=True)
        vid = _yt_id(url) if is_yt else None
        tmp_path = os.path.join(cache_dir, f"{(vid or 'tmp')}.mp4")

        need_download = True
        if os.path.exists(tmp_path) and os.path.getsize(tmp_path) > 100_000:
            need_download = False
        # BEFORE: your command likely prefers HLS/DASH and triggers itag 94
# AFTER: prefer progressive MP4 first; fallback to <=480p avc1+m4a if needed

        fmt = os.getenv(
            "YTDLP_FORMAT",
            # Progressive mp4 ≤360p, fallback itag 18, rồi đến 480p avc1+m4a
            "b[ext=mp4][vcodec*=avc1][protocol!=m3u8][height<=360]"
            "/18/"
            "bv*[ext=mp4][vcodec*=avc1][height<=480]+ba[ext=m4a]"
        )

        if is_yt and ytdlp:
            if need_download:
                cmd = [
                    ytdlp,
                    "--no-playlist",
                    "--no-continue",
                    "--force-overwrites",
                    "--force-ipv4",
                    "-N", os.getenv("YTDLP_THREADS", "4"),
                    "-o", tmp_path,
                    "--merge-output-format", "mp4",
                    "-f", fmt,
                    url,
                ]
                try:
                    # thử dùng yt-dlp như bình thường
                    subprocess.run(cmd, check=True)
                except CalledProcessError as e:
                    print(f"⚠️ yt-dlp failed for {url} ({e}). Trying pytube fallback...")

                    # nếu không có pytube thì bó tay, skip video
                    if YouTube is None:
                        print("⚠️ pytube not available; skipping this YouTube video.")
                        return []

                    # fallback: dùng pytube tải video
                    try:
                        yt = YouTube(url)
                        s = (
                            yt.streams.filter(
                                progressive=True,
                                file_extension="mp4",
                                res="480p",
                            ).first()
                            or yt.streams.filter(
                                progressive=True,
                                file_extension="mp4",
                                res="360p",
                            ).first()
                            or yt.streams.filter(
                                progressive=True,
                                file_extension="mp4",
                            )
                            .order_by("resolution")
                            .desc()
                            .first()
                        )
                        if s is None:
                            print("⚠️ No suitable progressive stream found via pytube.")
                            return []
                        tmp_path = s.download(
                            output_path=cache_dir,
                            filename=f"{vid or 'tmp'}.mp4",
                        )
                    except Exception as e2:
                        print(f"⚠️ pytube download failed for {url}: {e2}")
                        return []
                video_path = tmp_path


        else:
            # Non-YouTube: http(s) mp4 or local path
            if url.startswith("http"):
                if need_download:
                    r = requests.get(url, stream=True, timeout=25)
                    r.raise_for_status()
                    with open(tmp_path, "wb") as f:
                        for ch in r.iter_content(1024 * 1024):
                            f.write(ch)
                video_path = tmp_path
            else:
                video_path = url  # local path

        if cv2 is None:
            print("⚠️ OpenCV not installed, cannot read frames")
            return []

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print("⚠️ Cannot open video:", video_path)
            return []

        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        if fps <= 0:
            # fallback (common for some HLS remuxes)
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
            # assume 25 fps if we can’t read fps but we have a frame count
            fps = 25.0 if total > 0 else 30.0

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        duration = total_frames / fps if total_frames > 0 else None

        # compute frame interval from time
        interval_frames = max(1, int(round(fps * every_sec)))

        # compute frame range to scan
        start_frame = max(0, int(math.floor(start_sec * fps)))
        if end_sec is not None and duration is not None:
            end_frame = min(total_frames - 1, int(math.floor(end_sec * fps)))
        else:
            end_frame = total_frames - 1 if total_frames > 0 else float("inf")

        # Avoid random seeks: advance sequentially until start_frame
        current_idx = 0
        while current_idx < start_frame:
            ok, _ = cap.read()
            if not ok:
                break
            current_idx += 1

        # Now sample sequentially by interval
        next_keep = start_frame
        kept = 0
        while current_idx <= end_frame:
            ok, frame = cap.read()
            if not ok:
                break

            if current_idx >= next_keep:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                kept += 1
                next_keep += interval_frames

                if max_frames is not None and kept >= max_frames:
                    break

            current_idx += 1

        cap.release()
        return frames

    except Exception as e:
        print(f"❌ Error processing video {url}: {e}")
        return []

# ===================== DATA FETCH HELPERS =====================
def fetch_media_images():
    """Return list of (id, heritage_id, url, media_type, description)."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""
        SELECT id, heritage_id, url, media_type, description
        FROM HeritageMedias
        WHERE media_type IN ('IMAGE', 'VIDEO')
    """)
    rows = cur.fetchall()
    conn.close()
    return rows

def fetch_heritage_texts():
    """Return list of (heritage_id, name, description)."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT id, name, description FROM Heritages")
    rows = cur.fetchall()
    conn.close()
    return rows

__all__ = [
    "get_connection",
    "extract_frames_from_video",
    "fetch_media_images",
    "fetch_heritage_texts",
     "fetch_heritage_info_bulk",   # <-- add this
]
def fetch_heritage_info_bulk(heritage_ids: List[int]) -> Dict[int, Dict[str, Optional[str]]]:
    """
    Return {id: {"name": str|None, "description": str|None, "avatar_url": str|None}}
    Avatar = the first IMAGE url in HeritageMedias for that heritage.
    """
    if not heritage_ids:
        return {}

    ids = list({int(x) for x in heritage_ids if x is not None})
    if not ids:
        return {}

    out: Dict[int, Dict[str, Optional[str]]] = {}
    conn = get_connection()
    try:
        cur = conn.cursor()
        CHUNK = 900  # stay under SQL Server's 2100-parameter limit
        for i in range(0, len(ids), CHUNK):
            chunk = ids[i:i + CHUNK]
            placeholders = ",".join("?" for _ in chunk)

            sql = f"""
            SELECT h.id, h.name, h.description, avatar.url AS avatar_url
            FROM Heritages h
            OUTER APPLY (
                SELECT TOP 1 m.url
                FROM HeritageMedias m
                WHERE m.heritage_id = h.id
                  AND m.url IS NOT NULL AND m.url <> ''
                  AND UPPER(m.media_type) = 'IMAGE'
                ORDER BY m.id ASC
            ) AS avatar
            WHERE h.id IN ({placeholders})
            """

            cur.execute(sql, chunk)
            for hid, name, desc, avatar_url in cur.fetchall():
                out[int(hid)] = {
                    "name": name,
                    "description": desc,
                    "avatar_url": avatar_url
                }
        return out
    finally:
        conn.close()
