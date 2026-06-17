# Agentic RAG & GenAI Ops Platform

An end-to-end, containerized Agentic RAG (Retrieval-Augmented Generation) system designed to index, query, and evaluate context-grounded AI workloads leveraging the SQuAD v2 dataset.

It features a modular Python multi-agent orchestration pipeline, a responsive zinc-themed HTML/CSS/JS SaaS-grade analytics dashboard, integrated Prometheus scraping metrics, load stress testing, and Kubernetes orchestration templates.

---

## Architecture Overview

```mermaid
graph TD
    User([User Query]) --> API[FastAPI Server :8000]
    API --> Mode{API Mode}
    
    subgraph Vector Search Index
        Mode -->|Retrieved Mode| VS[VectorStore TF-IDF]
        VS --> Corpus[(SQuAD v2 CSV)]
    end
    
    subgraph Agentic Orchestration Pipeline
        Mode -->|Provided Context| Router[Router Agent]
        VS -->|Top Context| Router
        Router -->|Unanswerable| Skip[Output: Unanswerable Response]
        Router -->|Answerable| Generator[Generator Agent]
        Generator --> Critic[Critic Agent]
        Critic -->|Hallucination Detected| Correct[Synthesize Corrected Answer]
        Critic -->|Grounded| Final[Output: Grounded Answer]
    end
    
    API --> UI[SPA Frontend Dashboard]
    API --> Prom["/api/metrics Scraper"]
```

1. **Semantic Text Retrieval:** Converts contexts into TF-IDF term vectors utilizing lowercased ASCII unicode-normalization to resolve queries against similar words (e.g. matching "Beyonce" queries to "Beyoncé" paragraphs).
2. **Multi-Agent Orchestrator:** Implements a three-step reasoning pattern:
   - **Router Agent:** Evaluates if the context contains enough factual evidence to answer the query, classifying unanswerable questions.
   - **Generator Agent:** Extracts and synthesizes a direct, concise response from the grounded text.
   - **Critic Agent:** Verifies if the answer is grounded in the text to prevent hallucinations.
3. **Observability & GenAI Ops:** Exposes Prometheus metrics tracking token use, API costs, latency, and router accuracy.

---

## Project Structure

```text
├── backend/
│   ├── tests/
│   │   └── test_agent.py        # Python unit tests
│   ├── agent.py                 # Multi-step Agent (Router, Generator, Critic)
│   ├── fine_tune.py             # QLoRA fine-tuning script strategy
│   ├── load_test.py             # Asynchronous capacity & stress load testing
│   ├── main.py                  # FastAPI application server
│   └── vector_store.py          # TF-IDF index & retrieval caching
├── frontend/
│   ├── app.js                   # Interactivity & ECharts rendering
│   ├── index.html               # Main dashboard DOM layout
│   └── style.css                # Zinc variables & dark/light theme CSS
├── kubernetes/
│   ├── deployment.yaml          # Pod templates, replicas, resource limits
│   ├── hpa.yaml                 # Horizontal Pod Autoscaling rules
│   ├── network-policy.yaml      # Secure network ingress/egress rules
│   └── service.yaml             # Load Balancer ClusterIP configuration
├── .github/workflows/
│   └── ci-cd.yml                # CI/CD workflow (black/flake8, test, trivy scan)
├── Dockerfile                   # Multi-stage optimized container image builder
├── requirements.txt             # Backend Python dependencies
└── README.md                    # Project documentation
```

---

## Local Quickstart

### 1. Set Up Virtual Environment & Dependencies
Ensure you have Python 3.11+ installed. Run:
```bash
# Initialize venv
python -m venv .venv

# Activate venv (Windows)
.venv\Scripts\activate

# Install requirements
.venv\Scripts\pip install -r requirements.txt
```

### 2. Start the FastAPI Server
Launch the server locally:
```bash
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```
Navigate to `http://127.0.0.1:8000` in your web browser to open the interactive dashboard.

### 3. Execution Modes
- **Simulation Mode (Default):** Runs offline using the dataset for fast lookups. No API keys needed.
- **Real LLM Mode:** Click the **Use Real LLM** button on the dashboard, input your `GEMINI_API_KEY`, and submit queries. The platform will dynamically switch to calling Gemini 1.5 Flash via REST endpoints.

---

## Testing & MLOps Verification

### Run Unit Tests
```bash
.venv\Scripts\python -m unittest discover -s backend/tests
```

### Run Performance Stress Testing
Verify pod throughput and evaluate latency distribution:
```bash
.venv\Scripts\python backend/load_test.py
```
This asynchronous script sends 100 concurrent requests, compiling p50/p90/p95/p99 metrics and recommending minimum pod replication constraints.

---

## Containerization & Deployment

### Build Docker Image
Bake the vector indexing cache directly into the image to minimize container start times:
```bash
docker build -t agentic-rag:v1.0.0 .
```

### Kubernetes Orchestration
Apply the resource limits, network policies, and horizontal autoscaling metrics to your cluster:
```bash
kubectl apply -f kubernetes/deployment.yaml
kubectl apply -f kubernetes/service.yaml
kubectl apply -f kubernetes/hpa.yaml
kubectl apply -f kubernetes/network-policy.yaml
```
Metrics can be scraped by Prometheus from the deployment endpoint at `http://agentic-rag-service:8000/api/metrics`.
