import time
from pathlib import Path
import pandas as pd
from PIL import Image
from rembg import remove

RAW_DIR = Path("data/raw")
OUT_DIR = Path("outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

rows = []
for img_path in sorted(RAW_DIR.glob("*.png")):
    with Image.open(img_path) as im:
        width, height = im.size
        mode = im.mode
        rgb_bytes = img_path.read_bytes()

    t0 = time.perf_counter()
    out_bytes = remove(rgb_bytes)
    elapsed = time.perf_counter() - t0

    out_path = OUT_DIR / f"{img_path.stem}_nobg.png"
    out_path.write_bytes(out_bytes)

    rows.append({
        "filename": img_path.name,
        "file_kb": round(img_path.stat().st_size / 1024, 2),
        "dimensions": f"{width}x{height}",
        "mode": mode,
        "processing_sec": round(elapsed, 3),
        "output_kb": round(out_path.stat().st_size / 1024, 2),
    })
    print(f"Processed {img_path.name} ({width}x{height}, {mode}) in {elapsed:.3f}s")

df = pd.DataFrame(rows)
df.to_csv(OUT_DIR / "baseline_log.csv", index=False)
print("\n--- Baseline Summary ---")
print(df.to_string(index=False))
print(f"\nTotal images: {len(df)} | Avg time/image: {df['processing_sec'].mean():.3f}s")
