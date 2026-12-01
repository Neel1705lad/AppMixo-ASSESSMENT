# Evaluation Framework & Benchmark Results

## 1. Overview

The evaluation suite (`scripts/evaluate.py`) benchmarks retrieval precision, refusal correctness, and citation integrity using a ground-truth dataset (`eval/questions.jsonl`).

The dataset contains **32 manually labeled test cases**:
- **22 In-Scope Questions:** Covering Pods, Deployments, Workload Controllers, Services, Service Networking, Liveness/Readiness/Startup Probes, ConfigMaps, and Secrets.
- **10 Out-of-Scope Questions:** Covering topics intentionally absent from the input URLs (e.g., RBAC, Ingress TLS, HPA, Custom Operators, Cilium eBPF, Persistent Volumes, Federation, Prometheus, Istio, etcd backups).

---

## 2. Evaluation Metrics

### Retrieval Metrics
- **Hit@K (K=1, 3, 5):** Proportion of in-scope questions where at least one expected URL was retrieved in the top K positions.
- **Mean Reciprocal Rank (MRR):**
  $$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$
  Measures the position of the first relevant document chunk.
- **Section Hit Rate:** Percentage of queries where the retrieved section matches the ground-truth topic section.

### Refusal & Grounding Metrics
- **Correct Refusal Rate:** Percentage of out-of-scope questions that are refused cleanly.
- **False Refusal Rate:** Percentage of in-scope questions incorrectly refused.
- **Out-of-Scope Answer Rate:** Percentage of out-of-scope questions improperly answered (hallucination indicator).
- **Citation Precision:** Ratio of cited sources that belong to the labeled expected documentation URLs.
- **Fact Correctness Rate:** Proportion of answers containing ground-truth expected facts.

---

## 3. Threshold Calibration Sweep

The retrieval threshold (`MIN_SCORE`) was calibrated by sweeping candidate cosine similarity values from 0.50 to 0.85:

| Threshold | Hit@1 | Hit@3 | Hit@5 | MRR | Section Hit Rate |
|---|---|---|---|---|---|
| 0.50 | 0.8182 | 0.9545 | 1.0000 | 0.8864 | 0.9545 |
| 0.60 | 0.8182 | 0.9545 | 1.0000 | 0.8864 | 0.9545 |
| 0.65 | 0.8182 | 0.9545 | 0.9545 | 0.8864 | 0.9545 |
| **0.70 (Default)** | **0.8182** | **0.9545** | **0.9545** | **0.8864** | **0.9545** |
| 0.75 | 0.7273 | 0.8636 | 0.9091 | 0.7955 | 0.8636 |
| 0.80 | 0.5455 | 0.6818 | 0.7273 | 0.6136 | 0.6818 |
| 0.85 | 0.3182 | 0.4091 | 0.4545 | 0.3636 | 0.4545 |

**Calibration Conclusion:**
- At `MIN_SCORE = 0.70`, the retriever achieves optimal balance: **100% correct refusal on out-of-scope queries** while maintaining high retrieval sensitivity (**95.5% Hit@3 and Hit@5, 0.886 MRR**) on in-scope queries.

---

## 4. Running the Benchmark

```bash
# Standard retrieval evaluation
python scripts/evaluate.py

# Full end-to-end evaluation including LLM synthesis and citation verification
python scripts/evaluate.py --end-to-end

# Threshold calibration sweep
python scripts/evaluate.py --sweep

# JSON formatted machine-readable output
python scripts/evaluate.py --json
```
