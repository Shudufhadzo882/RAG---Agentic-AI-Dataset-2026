import os
import time
import pandas as pd
from fastapi import FastAPI, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import Response, FileResponse
from pydantic import BaseModel, Field
from typing import Optional, List, Dict, Any

from backend.vector_store import VectorStore
from backend.agent import AgenticRAG, get_sim_data, CSV_PATH

# Initialize Vector Store and Agentic RAG
vector_store = VectorStore()
agent = AgenticRAG()

# Initialize FastAPI App
app = FastAPI(
    title="Agentic RAG Platform API",
    description="Backend API for the Agentic RAG system with MLOps tracking",
    version="1.0.0"
)

# Enable CORS for local development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Prometheus metrics setup
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST

REQUEST_COUNTER = Counter("rag_requests_total", "Total RAG queries processed", ["mode", "status"])
LATENCY_HISTOGRAM = Histogram("rag_latency_seconds", "RAG pipeline execution latency in seconds", ["mode"])
COST_COUNTER = Counter("rag_cost_usd_total", "Total accumulated API cost in USD", ["mode"])
ROUTING_ACCURACY = Gauge("rag_routing_accuracy", "Accuracy of answerability routing agent")

# Pydantic Schemas
class QueryRequest(BaseModel):
    query: str = Field(..., example="When did Beyonce start becoming popular?")
    retrieval_mode: str = Field("retrieved", description="'retrieved' (use vector store) or 'provided' (use provided context)")
    provided_context: Optional[str] = Field(None, description="Direct context to ground the QA on, if retrieval_mode is 'provided'")

class QueryResponse(BaseModel):
    query: str
    context: str
    answer: str
    is_unanswerable: bool
    steps: List[Dict[str, Any]]
    metrics: Dict[str, Any]

class EvaluateRequest(BaseModel):
    sample_size: int = Field(50, ge=5, le=1000)

class EvaluationSummary(BaseModel):
    sample_size: int
    routing_accuracy: float
    routing_precision: float
    routing_recall: float
    routing_f1: float
    average_latency: float
    total_tokens: int
    total_cost: float
    hallucination_rate: float
    results: List[Dict[str, Any]]

class ToggleModeResponse(BaseModel):
    mode: str
    api_key_set: bool

@app.post("/api/query", response_model=QueryResponse)
def run_query(req: QueryRequest):
    """
    Run a single query through the Agentic RAG system.
    """
    try:
        # Determine context
        if req.retrieval_mode == "retrieved":
            # Search from vector store
            search_results = vector_store.retrieve(req.query, top_k=1)
            if search_results:
                context = search_results[0]["retrieval_context"]
            else:
                context = "No relevant context found in vector store index."
        else:
            if not req.provided_context:
                raise HTTPException(status_code=400, detail="provided_context is required when retrieval_mode is 'provided'")
            context = req.provided_context

        # Execute agent workflow
        res = agent.run(req.query, context)
        
        # Track metrics in Prometheus
        mode = res["metrics"]["mode"]
        status = "success" if len(res["answer"]) > 0 else "empty"
        REQUEST_COUNTER.labels(mode=mode, status=status).inc()
        LATENCY_HISTOGRAM.labels(mode=mode).observe(res["metrics"]["latency_seconds"])
        COST_COUNTER.labels(mode=mode).inc(res["metrics"]["cost_usd"])
        
        return {
            "query": res["query"],
            "context": res.get("context", context),
            "answer": res["answer"],
            "is_unanswerable": res["is_unanswerable"],
            "steps": res["steps"],
            "metrics": res["metrics"]
        }
    except Exception as e:
        REQUEST_COUNTER.labels(mode=agent.mode, status="error").inc()
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/api/evaluate", response_model=EvaluationSummary)
def run_evaluation(req: EvaluateRequest):
    """
    Runs a batch evaluation benchmark on a random sample of the SQuAD v2 dataset
    to measure routing accuracy, latency, and costs.
    """
    df = get_sim_data()
    if df.empty:
        raise HTTPException(status_code=500, detail="Dataset not loaded for evaluation.")

    # Sample rows deterministically
    sample_df = df.sample(n=req.sample_size, random_state=42)
    
    results = []
    total_latency = 0.0
    total_tokens = 0
    total_cost = 0.0
    
    # Counters for confusion matrix of routing (predicting is_unanswerable)
    # Target in SQuAD is is_unanswerable (True = unanswerable, False = answerable)
    tp, fp, tn, fn = 0, 0, 0, 0
    hallucination_cases = 0
    grounded_checks = 0

    for idx, row in sample_df.iterrows():
        query = str(row["user_query"])
        context = str(row["retrieval_context"])
        true_unanswerable = bool(row["is_unanswerable"])
        
        # Run agent
        res = agent.run(query, context)
        pred_unanswerable = bool(res["is_unanswerable"])
        
        # Collect metric data
        total_latency += res["metrics"]["latency_seconds"]
        total_tokens += res["metrics"]["token_count"]
        total_cost += res["metrics"]["cost_usd"]
        
        # Routing evaluation (predicting is_unanswerable = True)
        if true_unanswerable and pred_unanswerable:
            tp += 1  # Correctly flagged as unanswerable
        elif not true_unanswerable and pred_unanswerable:
            fp += 1  # Wrongly flagged as unanswerable
        elif not true_unanswerable and not pred_unanswerable:
            tn += 1  # Correctly answered
        elif true_unanswerable and not pred_unanswerable:
            fn += 1  # Attempted to answer unanswerable query

        # Grounded check metrics
        is_grounded = True
        for step in res["steps"]:
            if "Critic" in step["name"] and "False" in step["decision"]:
                is_grounded = False
                break
        
        if not pred_unanswerable:
            grounded_checks += 1
            if not is_grounded:
                hallucination_cases += 1
        
        # Shorten reasoning and answers for summary payload
        short_steps = []
        for step in res["steps"]:
            short_steps.append({
                "name": step["name"],
                "status": step["status"],
                "latency": step["latency"],
                "decision": step["decision"]
            })

        results.append({
            "query": query,
            "ground_truth_answer": str(row["ground_truth_answer"]) if not true_unanswerable else "Unanswerable",
            "predicted_answer": res["answer"],
            "true_unanswerable": true_unanswerable,
            "predicted_unanswerable": pred_unanswerable,
            "latency": res["metrics"]["latency_seconds"],
            "steps": short_steps
        })

    # Calculations
    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    
    avg_latency = total_latency / total if total > 0 else 0.0
    hallucination_rate = hallucination_cases / grounded_checks if grounded_checks > 0 else 0.0

    # Set gauge routing accuracy
    ROUTING_ACCURACY.set(accuracy)

    return {
        "sample_size": req.sample_size,
        "routing_accuracy": round(accuracy, 4),
        "routing_precision": round(precision, 4),
        "routing_recall": round(recall, 4),
        "routing_f1": round(f1, 4),
        "average_latency": round(avg_latency, 3),
        "total_tokens": total_tokens,
        "total_cost": round(total_cost, 5),
        "hallucination_rate": round(hallucination_rate, 4),
        "results": results
    }

@app.get("/api/data-summary")
def get_data_summary():
    """
    Returns high-level statistics about the RAG corpus.
    """
    df = get_sim_data()
    if df.empty:
        return {"error": "Dataset not loaded."}

    total_records = len(df)
    unanswerable_count = int(df["is_unanswerable"].sum())
    answerable_count = total_records - unanswerable_count
    
    # Reload original dataset briefly to get unique articles
    unique_articles = 0
    try:
        raw_df = pd.read_csv(CSV_PATH, usecols=["article_title"], encoding="utf-8")
        unique_articles = int(raw_df["article_title"].nunique())
    except:
        pass

    return {
        "total_records": total_records,
        "answerable_queries": answerable_count,
        "unanswerable_queries": unanswerable_count,
        "unique_articles": unique_articles,
        "unique_contexts": len(vector_store.contexts_df) if vector_store.contexts_df is not None else 0,
        "dataset_name": "SQuAD_v2_train_official"
    }

@app.get("/api/metrics")
def get_prometheus_metrics():
    """
    Endpoint for Prometheus metrics scraping.
    """
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)

@app.get("/api/mode")
def get_mode():
    """
    Returns current active mode.
    """
    return {
        "mode": agent.mode,
        "api_key_set": "GEMINI_API_KEY" in os.environ
    }

@app.post("/api/toggle-mode", response_model=ToggleModeResponse)
def toggle_mode(body: Dict[str, Any]):
    """
    Simulates toggling API mode by setting/clearing fake keys or real keys.
    """
    enable_real = body.get("enable_real", False)
    if enable_real:
        # We can inject a dummy/mock key if the user wants to test the codepath,
        # but to avoid actual failures, the agent checks and routes.
        # If they actually provided an API key in body, we set it:
        provided_key = body.get("api_key")
        if provided_key:
            os.environ["GEMINI_API_KEY"] = provided_key
        else:
            # Set a dummy key to trigger "real" API mode
            os.environ["GEMINI_API_KEY"] = "mock_key_for_testing"
    else:
        if "GEMINI_API_KEY" in os.environ:
            del os.environ["GEMINI_API_KEY"]
            
    agent.mode = "real" if os.environ.get("GEMINI_API_KEY") else "simulated"
    return {
        "mode": agent.mode,
        "api_key_set": "GEMINI_API_KEY" in os.environ
    }

# Serve Frontend static files
FRONTEND_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.exists(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
else:
    # If frontend doesn't exist yet, we'll serve a simple message at root
    @app.get("/")
    def read_root():
        return {"message": "Agentic RAG API is running. Frontend static directory not created yet."}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)
