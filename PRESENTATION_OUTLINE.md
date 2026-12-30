# PixelSense Studios — 10-Minute Demo Outline

1. **Problem & Acceptance Criteria (1 min):** Automated background removal for 50 test images, `>= 90%` correct removals, batch API upload, `< 3 sec/image`.
2. **Architecture Walkthrough (2 min):** Week 1 baseline (`baseline_rembg.py`, `baseline_ml.py`), Week 2 training/eval (`week2_train_eval.py`), Week 3 FastAPI service (`batch_api.py`).
3. **Live Demo (4 min):** Start `uvicorn batch_api:app --host 127.0.0.1 --port 8000`, run `python benchmark_batch.py`, show JSON response (`count`, `total_sec`, `avg_sec_per_image`, `passed_sla_under_3s`).
4. **Results & Limits (2 min):** Summarize benchmark latency table and known limits (CPU sequential loop, startup model load).
5. **Next Steps & Takeaways (1 min):** Async workers, GPU inference, automated mask accuracy tests.
