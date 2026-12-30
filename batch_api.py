import io
import time
from typing import List

from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image
from rembg import new_session, remove

app = FastAPI(title="PixelSense Studios — Batch Background Removal API")

SESSION = new_session("u2net")


def remove_background_bytes(image_bytes: bytes) -> dict:
    start = time.perf_counter()
    img = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    out = remove(img, session=SESSION)
    buf = io.BytesIO()
    out.save(buf, format="PNG")
    elapsed = time.perf_counter() - start
    return {
        "input_size": list(img.size),
        "output_bytes": len(buf.getvalue()),
        "latency_sec": round(elapsed, 3),
    }


@app.get("/health")
def health():
    return {"status": "ok", "model": "u2net"}


@app.post("/batch-remove")
async def batch_remove(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    t0 = time.perf_counter()
    results = []
    for f in files:
        raw = await f.read()
        info = remove_background_bytes(raw)
        info["filename"] = f.filename
        results.append(info)

    total_sec = time.perf_counter() - t0
    avg_sec = total_sec / len(results)

    return {
        "count": len(results),
        "total_sec": round(total_sec, 3),
        "avg_sec_per_image": round(avg_sec, 3),
        "passed_sla_under_3s": avg_sec < 3.0,
        "results": results,
    }
