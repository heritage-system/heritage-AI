from fastapi import FastAPI, Request
app = FastAPI()

@app.get("/ping")
def ping():
    return {"status": "ok"}

@app.post("/invocations")
async def inv(req: Request):
    try:
        body = await req.json()
    except Exception:
        body = {}
    return {"echo": body, "message": "hello from minimal container"}
