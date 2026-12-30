import glob
import os
import time
import zipfile
import requests

API_URL = "http://127.0.0.1:8000/batch-remove"
ZIP_PATH = "data/raw/p104_test_images.zip"
EXTRACT_DIR = "data/raw/p104_test_images"

if os.path.exists(ZIP_PATH) and not os.path.exists(EXTRACT_DIR):
    with zipfile.ZipFile(ZIP_PATH, "r") as zf:
        zf.extractall(EXTRACT_DIR)

image_paths = sorted(
    p for p in glob.glob(f"{EXTRACT_DIR}/**/*", recursive=True)
    if p.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))
)

if not image_paths:
    raise FileNotFoundError(
        f"No images found in {EXTRACT_DIR}. Place or extract p104_test_images.zip first."
    )

handles = []
try:
    files = []
    for p in image_paths:
        fh = open(p, "rb")
        handles.append(fh)
        files.append(("files", (os.path.basename(p), fh, "image/jpeg")))

    t0 = time.perf_counter()
    resp = requests.post(API_URL, files=files, timeout=300)
    wall_sec = time.perf_counter() - t0
    resp.raise_for_status()
    data = resp.json()

    print("=== Week 3 Batch API Benchmark ===")
    print(f"Images processed : {data['count']}")
    print(f"Server total (s) : {data['total_sec']}")
    print(f"Client wall  (s) : {wall_sec:.3f}")
    print(f"Avg sec / image  : {data['avg_sec_per_image']}")
    print(f"SLA (< 3s/image) : {'PASS' if data['passed_sla_under_3s'] else 'FAIL'}")
finally:
    for fh in handles:
        fh.close()
