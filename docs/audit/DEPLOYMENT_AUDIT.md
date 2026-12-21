# VASTCARE — Deployment Audit (Phase 0)

- **Render Service:** `vastcare-vernacular-llm` (`render.yaml`, `plan: free`, `autoDeploy: true`, `healthCheckPath: /health/ready`).
- **GitHub Origin:** `https://github.com/viswatejam702-tech/vastcare-vernacular-llm.git` (`main`, HEAD `ede8cdc`).
- **Verified Live URL:** `https://vastcare-vernacular-llm.onrender.com/` → **HTTP 200** (`56,435` bytes).
- **Runtime Note:** Training infrastructure is strictly decoupled from serving — Render free-tier runs CPU-only FastAPI inference/studio without requiring a persistent GPU.
