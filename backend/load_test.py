import asyncio
import time
import httpx
import numpy as np
import sys

# Test configuration
URL = "http://127.0.0.1:8000/api/query"
CONCURRENCY = 15  # Number of concurrent workers
TOTAL_REQUESTS = 100  # Total requests to send
TEST_QUERIES = [
    "When did Beyonce start becoming popular?",
    "What areas did Beyonce compete in when she was growing up?",
    "When did Beyonce leave Destiny's Child and become a solo singer?",
    "In what city was Beyonce raised?",
    "What is Beyonce's favorite food?",  # Unanswerable
    "How old was Beyonce when she won her first Grammy?", # Unanswerable
    "Who managed Beyonce's girl group?",
    "What was the name of Beyonce's debut solo album?"
]

async def send_request(client: httpx.AsyncClient, query_id: int, results: list):
    query = TEST_QUERIES[query_id % len(TEST_QUERIES)]
    payload = {
        "query": query,
        "retrieval_mode": "retrieved"
    }
    
    start_time = time.time()
    try:
        response = await client.post(URL, json=payload, timeout=10.0)
        latency = time.time() - start_time
        
        if response.status_code == 200:
            results.append({
                "status": "success",
                "latency": latency,
                "mode": response.json().get("metrics", {}).get("mode", "unknown")
            })
        else:
            results.append({
                "status": "failed",
                "error_code": response.status_code,
                "latency": latency
            })
    except Exception as e:
        latency = time.time() - start_time
        results.append({
            "status": "error",
            "error_msg": str(e),
            "latency": latency
        })

async def worker(client: httpx.AsyncClient, queue: asyncio.Queue, results: list):
    while not queue.empty():
        query_id = await queue.get()
        await send_request(client, query_id, results)
        queue.task_done()

async def run_load_test():
    print("=" * 60)
    print("AGENTIC RAG CAPACITY & LOAD TESTING SUITE")
    print("=" * 60)
    print(f"Target Endpoint: {URL}")
    print(f"Concurrency level (Virtual Users): {CONCURRENCY}")
    print(f"Total requests to distribute: {TOTAL_REQUESTS}")
    print("Starting load test...")
    
    # Initialize request queue
    queue = asyncio.Queue()
    for i in range(TOTAL_REQUESTS):
        queue.put_nowait(i)
        
    results = []
    start_time = time.time()
    
    # Run async HTTP client
    limits = httpx.Limits(max_keepalive_connections=CONCURRENCY, max_connections=CONCURRENCY)
    async with httpx.AsyncClient(limits=limits) as client:
        # Spawn workers
        workers = [
            asyncio.create_task(worker(client, queue, results))
            for _ in range(CONCURRENCY)
        ]
        # Wait for queue to empty
        await queue.join()
        # Cancel workers
        for w in workers:
            w.cancel()
            
    total_duration = time.time() - start_time
    
    # Parse results
    success_latencies = [r["latency"] for r in results if r["status"] == "success"]
    failed_count = sum(1 for r in results if r["status"] != "success")
    
    print("\n" + "=" * 60)
    print("LOAD TEST PERFORMANCE REPORT")
    print("=" * 60)
    print(f"Total Test Duration: {total_duration:.3f} seconds")
    print(f"Total Requests Processed: {len(results)}")
    print(f"Successful Requests: {len(success_latencies)}")
    print(f"Failed/Error Requests: {failed_count}")
    
    if len(success_latencies) > 0:
        rps = len(results) / total_duration
        avg_lat = np.mean(success_latencies)
        p50 = np.percentile(success_latencies, 50)
        p90 = np.percentile(success_latencies, 90)
        p95 = np.percentile(success_latencies, 95)
        p99 = np.percentile(success_latencies, 99)
        
        print(f"Throughput: {rps:.2f} RPS (Requests per Second)")
        print(f"Mean Latency: {avg_lat * 1000:.1f} ms")
        print(f"p50 Latency (Median): {p50 * 1000:.1f} ms")
        print(f"p90 Latency: {p90 * 1000:.1f} ms")
        print(f"p95 Latency: {p95 * 1000:.1f} ms")
        print(f"p99 Latency: {p99 * 1000:.1f} ms")
        
        # Capacity Planning suggestion
        print("\n" + "=" * 60)
        print("CAPACITY PLANNING SUMMARY")
        print("=" * 60)
        print(f"Current service capability is {rps:.2f} queries per second per pod.")
        print(f"To support a target peak load of 100 QPS, recommended replication count:")
        pods_needed = int(np.ceil(100 / rps))
        print(f"- Minimum active replicas: {pods_needed} (based on current load configuration)")
        print(f"Resource Recommendation: 1 Core CPU, 2GB RAM per replica.")
    else:
        print("\nError: No successful requests completed during the test. Check if server is running.")

if __name__ == "__main__":
    # Ensure Windows event loop policy allows fast networking
    if sys.platform == 'win32':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(run_load_test())
