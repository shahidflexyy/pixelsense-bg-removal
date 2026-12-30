# PixelSense Studios — One-Page Project Reflection

## Project Overview
Built an automated background removal pipeline and FastAPI batch processing service (`batch_api.py`, `rembg`, `scikit-learn`) to handle 50+ product images at `< 3 sec/image`.

## Key Assumptions
- Test images follow standard formats (JPG/PNG/WebP) and fit comfortably in memory during batch upload.
- Preloading the `u2net` session once at startup avoids repeated cold-start model loading per request.
- Benchmark timing reflects local CPU execution; production GPU/worker deployment will lower latency further.

## What I Would Do With More Time
- Replace sequential batch processing with async worker queues (Celery/Redis) or parallel thread/process pools.
- Add automated accuracy scoring against ground-truth alpha masks to verify the `>= 90%` removal criterion continuously.
- Containerize the API with Docker and add upload size validation plus structured logging/monitoring.

## What I Learned
- Structuring end-to-end ML deliverables from baseline scripts (`Week 1`) to model training/eval (`Week 2`) and serving APIs (`Week 3`).
- Measuring real latency bottlenecks (`warm vs. cold start`, payload read time vs. inference time) with repeatable benchmark scripts.
- Packaging code, README instructions, and reproducible test commands so a stakeholder can run and evaluate the solution independently.
