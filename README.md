# PixelSense Studios — Background Removal Pipeline

Automated batch image background removal API and ML pipeline (FastAPI, rembg, scikit-learn).

## Weekly Deliverables
- **Week 1 — Baseline & Augmentation:** [Week1_PixelSense_Baseline_Summary.txt](Week1_PixelSense_Baseline_Summary.txt) · `baseline_rembg.py` · `baseline_ml.py` · `augment_baseline.py`
- **Week 2 — Model Training & Evaluation:** [Week2_PixelSense_Summary.txt](Week2_PixelSense_Summary.txt) · `week2_train_eval.py`
- **Week 3 — Batch Upload API (< 3s/image):** `batch_api.py` · `benchmark_batch.py`

## Week 3 Metric Table
| Batch Size | Total Time (s) | Avg / Image (s) | < 3s/img SLA | Notes |
| --- | --- | --- | --- | --- |
| p104 test batch | *fill after run* | *fill after run* | Pass / Fail | Warm u2net session |

## Run Week 3 Locally
1. `pip install fastapi uvicorn python-multipart requests pillow rembg`
2. `uvicorn batch_api:app --host 127.0.0.1 --port 8000`
3. In a second terminal: `python benchmark_batch.py`

## Known Limits
- Cold start loads the u2net model once at API startup.
- Sequential loop processes images one-by-one; concurrent worker pools or GPU inference can lower latency further for large batches.
- **Week 4 — Final Delivery & Presentation:** [WEEK4_REFLECTION.md](WEEK4_REFLECTION.md) · [PRESENTATION_OUTLINE.md](PRESENTATION_OUTLINE.md)
