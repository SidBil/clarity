# deployment/ — Deployment and Infrastructure

Deployment is straightforward because inference is a single forward pass + rule-based checks. No evaluator model needs to be served alongside the generator.

---

## Files to Create

### `Dockerfile`
- **Purpose:** Container image for the inference server.
- **Requirements:**
  - Base image: `nvidia/cuda:12.1-runtime-ubuntu22.04` (or appropriate CUDA version)
  - Python dependencies from `requirements.txt`
  - spaCy model: `python -m spacy download en_core_web_sm`
  - Coreferee: `python -m coreferee install en`
  - Copy **merged and AWQ-quantized** model checkpoint
  - Entry point: `python -m vllm.entrypoints.openai.api_server --model ./checkpoints/final-model --quantization awq --max-model-len 1024 --port 8000`

### `docker-compose.yaml`
- **Services:**
  - `simplification-server`: vLLM inference server (GPU container). Includes rule-based safety net.
  - `monitoring`: Grafana + Prometheus for metric visualization.
  - `cache`: Optional Redis for caching repeated inputs.
- **Note:** Unlike multi-model architectures, **no separate evaluator service is needed.** The evaluator is a training tool only.

### `kubernetes/` (optional)
- `deployment.yaml` — Pod spec with GPU resource requests.
- `service.yaml` — Load balancer / ClusterIP.
- `hpa.yaml` — Horizontal Pod Autoscaler based on request latency.
- `configmap.yaml` — Mount inference config.

### `monitoring/`

#### `grafana_dashboard.json`
- Pre-built dashboard with panels:
  - Mean faithfulness score per hour (alert: < 0.80)
  - Mean FKGL reduction per hour (alert: < 1.0)
  - Rule-based fallback rate (alert: > 15%)
  - P95 latency per request (alert: > 3s)
  - Request throughput
  - GPU memory utilization

#### `prometheus_alerts.yaml`
- Alerting rules for the above thresholds.

### `cloud/`
- Notes on provisioning GPU instances for training and inference.
- Training: Lambda Labs or RunPod, A100 instances.
- Inference: T4 16GB (minimum with AWQ) or A10G 24GB (recommended).

---

## AWQ Quantization for Deployment

Before deploying, quantize the trained model with AWQ (Activation-aware Weight Quantization):
- Reduces memory footprint ~4x with negligible quality loss.
- Allows a 7B model to serve from a single T4 16GB GPU.
- vLLM natively supports AWQ: `--quantization awq`.

```bash
python -m vllm.entrypoints.openai.api_server \
    --model ./checkpoints/final-model \
    --quantization awq \
    --max-model-len 1024 \
    --port 8000
```

## Deployment Checklist

1. Train all steps and select best checkpoint.
2. Merge LoRA adapters into base model (`model.merge_and_save()`).
3. Apply AWQ quantization.
4. Build Docker image with quantized checkpoint.
5. Smoke tests: entity preservation on 50 technical sentences, negation checks, latency benchmarks.
6. Deploy to staging with monitoring.
7. Run human evaluation on production-like sample.
8. Promote to production.
9. Schedule recurring human feedback collection (quarterly).

## Expected Inference Performance

| Metric | Target |
|--------|--------|
| Sentence-level latency | < 500ms |
| P95 latency | < 3 seconds |
| Throughput | 3,000–5,000 tokens/sec on A10G |
| Rule-based fallback rate | < 5% general text, < 15% technical |
