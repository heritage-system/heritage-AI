# app/main.py
from fastapi import FastAPI, UploadFile, File, Query
from PIL import Image, UnidentifiedImageError
from fastapi.middleware.cors import CORSMiddleware
import io
from fastapi import Request
from fastapi.responses import JSONResponse
from app.search import search_image
from app.search import search_image, EarlyDropError, StillBlurryError

app = FastAPI()
@app.get("/ping")
def ping():
    return {"status": "ok"}

@app.post("/invocations")
async def invocations(req: Request):
    """
    Chuẩn hóa 1 cổng inference cho SageMaker.
    Bạn có thể định nghĩa input JSON như:
    { "task": "search_text", "query": "phong cảnh chùa cổ" }
    hoặc { "task": "enhance", "image_b64": "..." } v.v.
    """
    payload = await req.json()
    task = (payload.get("task") or "").lower()
    # TODO: gọi hàm thực của bạn theo task
    # ví dụ:
    # if task == "search_text": return JSONResponse(search.search_text(payload["query"]))
    # if task == "enhance":     return JSONResponse(image_enhance.run(payload))
    return JSONResponse({"echo": payload, "note": "wire /invocations to your real functions"})
app.add_middleware(
    CORSMiddleware,
     allow_origins=[
         "http://localhost:3000",
         "https://heritage-web-ashy.vercel.app",
         "https://cultural-heritage-system.runasp.net",
         "https://localhost:7166",
         # nếu sau này dùng ngrok, có thể thêm:
         # "https://<subdomain>.ngrok-free.app",
     ],
    #     allow_origins=[
    #     "*",
    #     # nếu sau này dùng ngrok, có thể thêm:
    #     # "https://<subdomain>.ngrok-free.app",
    # ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)



@app.post("/predict")
async def predict(
    file: UploadFile = File(...),
    top_k: int = Query(20, ge=1),
    results: int = Query(5, ge=1),
    threshold: float = Query(0.65, ge=-1.0, le=1.0),
    robust: bool = Query(True),
    max_crops: int = Query(12, ge=1, le=32),
    do_flip: bool = Query(True),
    night_enhance: bool = Query(True),
):
    content = await file.read()
    try:
        pil = Image.open(io.BytesIO(content)).convert("RGB")
    except UnidentifiedImageError:
        return JSONResponse(
            status_code=400,
            content={
                "matches": [],
                "error": "INVALID_IMAGE",
                "message": "Could not decode image. Please upload a valid PNG/JPG/WebP."
            },
        )

    try:
        payload = search_image(
            pil,
            top_k=top_k,
            aggregate_topk=results,
            score_threshold=threshold,
            robust=robust,
            max_crops=max_crops,
            do_flip=do_flip,
            night_enhance=night_enhance,
        )
        if isinstance(payload, dict):
            return payload
        return {"matches": payload}

    except EarlyDropError as e:
        return {
            "matches": [],
            "inputDescription": None,
            "error": "BLUR_EARLY_DROP",
            "message": e.message,
            "score_before": e.score,
            "early_drop_threshold": e.threshold,
            "size_based_t0": e.t0,
        }

    except StillBlurryError as e:
        return {
            "matches": [],
            "inputDescription": None,
            "error": "BLUR_AFTER_ENHANCE",
            "message": e.message,
            "score_after": e.score,
            "threshold_after": e.threshold,
            "backend": e.backend,
        }
