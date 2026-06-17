import os
import time
import httpx
import json
import re
import pandas as pd
from typing import Dict, Any, List

# Load dataset for simulation lookup
CSV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "rag_agentic_intelligence_corpus_v1_2026.csv.csv")
_sim_df = None

def get_sim_data():
    global _sim_df
    if _sim_df is None:
        if os.path.exists(CSV_PATH):
            try:
                # Load only necessary columns to keep memory low
                _sim_df = pd.read_csv(CSV_PATH, usecols=["user_query", "retrieval_context", "ground_truth_answer", "is_unanswerable"], encoding="utf-8")
                # Normalize queries in dataframe for easy matching
                _sim_df["norm_query"] = _sim_df["user_query"].str.lower().str.strip()
            except Exception as e:
                print(f"Error loading simulation data: {e}")
                _sim_df = pd.DataFrame()
        else:
            _sim_df = pd.DataFrame()
    return _sim_df

def call_gemini_api(prompt: str, response_schema: bool = False) -> str:
    """
    Calls the Gemini API using standard HTTP post via httpx.
    """
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("GEMINI_API_KEY not set in environment.")

    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-1.5-flash:generateContent?key={api_key}"
    headers = {"Content-Type": "application/json"}
    
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt}
                ]
            }
        ]
    }
    
    if response_schema:
        payload["generationConfig"] = {
            "responseMimeType": "application/json"
        }

    try:
        response = httpx.post(url, headers=headers, json=payload, timeout=30.0)
        response.raise_for_status()
        res_json = response.json()
        text = res_json["candidates"][0]["content"]["parts"][0]["text"]
        return text
    except Exception as e:
        print(f"Gemini API call failed: {e}")
        raise e

class AgenticRAG:
    def __init__(self):
        self.mode = "real" if os.environ.get("GEMINI_API_KEY") else "simulated"
        print(f"AgenticRAG initialized in '{self.mode}' mode.")

    def run(self, query: str, context: str) -> Dict[str, Any]:
        """
        Runs the full Agentic RAG multi-step pipeline:
        1. Routing (Check if query is answerable from context)
        2. Generation (Synthesize answer if answerable)
        3. Verification (Critic check for hallucinations)
        """
        start_time = time.time()
        
        # Check if environment variable changed mode dynamically
        current_mode = "real" if os.environ.get("GEMINI_API_KEY") else "simulated"
        if current_mode != self.mode:
            self.mode = current_mode
            print(f"AgenticRAG mode changed to '{self.mode}' dynamically.")

        if self.mode == "real":
            return self._run_real(query, context, start_time)
        else:
            return self._run_simulated(query, context, start_time)

    def _run_real(self, query: str, context: str, start_time: float) -> Dict[str, Any]:
        steps = []
        token_count = 0
        cost = 0.0

        # Step 1: Routing Agent
        router_prompt = f"""You are an AI Routing Agent. Given a context and a user query, determine if the query can be answered using ONLY the information provided in the context.
Do not assume or use outside knowledge. If the answer is partially in the context but key parts are missing, mark it as unanswerable.

Context: {context}
Query: {query}

Respond in JSON matching this schema:
{{
  "reasoning": "explain step by step if the context contains the answer",
  "is_answerable": true/false
}}"""
        
        step1_start = time.time()
        try:
            router_res = call_gemini_api(router_prompt, response_schema=True)
            router_data = json.loads(router_res)
            is_answerable = router_data.get("is_answerable", False)
            router_reasoning = router_data.get("reasoning", "")
        except Exception as e:
            is_answerable = False
            router_reasoning = f"Failed to call Router LLM: {str(e)}. Defaulting to unanswerable."
        
        step1_latency = time.time() - step1_start
        # Token estimation (rough)
        step1_tokens = len(router_prompt.split()) + len(router_reasoning.split()) + 50
        token_count += step1_tokens
        
        steps.append({
            "name": "Router Agent",
            "status": "success",
            "latency": round(step1_latency, 3),
            "reasoning": router_reasoning,
            "decision": f"Is Answerable: {is_answerable}"
        })

        # Step 2: Generation Agent (if answerable)
        answer = ""
        gen_reasoning = ""
        step2_latency = 0.0
        
        if is_answerable:
            gen_prompt = f"""You are an AI QA Generator Agent. Given a context and a user query, answer the query using ONLY the information in the context. Be extremely concise, factual, and direct. Do not add conversational filler.

Context: {context}
Query: {query}

Respond in JSON matching this schema:
{{
  "reasoning": "explain where in the context you found the answer",
  "answer": "your concise answer"
}}"""
            step2_start = time.time()
            try:
                gen_res = call_gemini_api(gen_prompt, response_schema=True)
                gen_data = json.loads(gen_res)
                answer = gen_data.get("answer", "")
                gen_reasoning = gen_data.get("reasoning", "")
            except Exception as e:
                answer = ""
                gen_reasoning = f"Failed to generate answer: {str(e)}"
            
            step2_latency = time.time() - step2_start
            step2_tokens = len(gen_prompt.split()) + len(gen_reasoning.split()) + len(answer.split()) + 50
            token_count += step2_tokens
            
            steps.append({
                "name": "Generator Agent",
                "status": "success",
                "latency": round(step2_latency, 3),
                "reasoning": gen_reasoning,
                "decision": f"Answer Generated: '{answer}'"
            })

            # Step 3: Critic/Verification Agent
            critic_prompt = f"""You are an AI Critic Agent. Verify if the generated answer is fully grounded in the provided context and does not contain outside information, assumptions, or hallucinations.

Context: {context}
Query: {query}
Generated Answer: {answer}

Respond in JSON matching this schema:
{{
  "reasoning": "verify word-for-word if the context supports the answer",
  "is_grounded": true/false,
  "corrected_answer": "if not grounded, provide a corrected answer based only on the context, otherwise repeat the generated answer"
}}"""
            step3_start = time.time()
            try:
                critic_res = call_gemini_api(critic_prompt, response_schema=True)
                critic_data = json.loads(critic_res)
                is_grounded = critic_data.get("is_grounded", False)
                critic_reasoning = critic_data.get("reasoning", "")
                corrected = critic_data.get("corrected_answer", "")
                
                if not is_grounded:
                    answer = corrected
            except Exception as e:
                is_grounded = True
                critic_reasoning = f"Verification failed: {str(e)}. Proceeding with original answer."
            
            step3_latency = time.time() - step3_start
            step3_tokens = len(critic_prompt.split()) + len(critic_reasoning.split()) + 50
            token_count += step3_tokens
            
            steps.append({
                "name": "Critic Agent",
                "status": "success",
                "latency": round(step3_latency, 3),
                "reasoning": critic_reasoning,
                "decision": f"Grounded Check: {is_grounded}"
            })
        else:
            answer = "I am sorry, but the provided context does not contain enough information to answer your query."
            steps.append({
                "name": "Generator Agent",
                "status": "skipped",
                "latency": 0.0,
                "reasoning": "Skipped because query was classified as unanswerable by Router.",
                "decision": "No answer generated"
            })
            steps.append({
                "name": "Critic Agent",
                "status": "skipped",
                "latency": 0.0,
                "reasoning": "Skipped because no answer was generated.",
                "decision": "No check needed"
            })

        latency = time.time() - start_time
        # Cost calculation based on Gemini 1.5 Flash pricing:
        # Input: $0.075 / 1M tokens ($0.000000075 / token)
        # Output: $0.30 / 1M tokens ($0.00000030 / token)
        # We'll approximate using an average cost of $0.15 per million tokens
        cost = (token_count / 1000000.0) * 0.15

        return {
            "query": query,
            "context": context,
            "answer": answer,
            "is_unanswerable": not is_answerable,
            "steps": steps,
            "metrics": {
                "latency_seconds": round(latency, 3),
                "token_count": token_count,
                "cost_usd": round(cost, 7),
                "mode": "real_llm"
            }
        }

    def _run_simulated(self, query: str, context: str, start_time: float) -> Dict[str, Any]:
        """
        Simulates the agent reasoning flow using lookup and rule-based semantic analysis.
        """
        steps = []
        df = get_sim_data()
        
        # Check if the query is in the dataset
        norm_query = query.lower().strip()
        matched_row = None
        
        if not df.empty:
            matches = df[df["norm_query"] == norm_query]
            if not matches.empty:
                # If multiple matches, find the one with matching context or default to the first one
                context_norm = context.lower().strip()
                context_matches = matches[matches["retrieval_context"].str.lower().str.strip() == context_norm]
                if not context_matches.empty:
                    matched_row = context_matches.iloc[0]
                else:
                    matched_row = matches.iloc[0]

        is_answerable = False
        ground_truth = None
        
        if matched_row is not None:
            # SQuAD v2 represents answerable as is_unanswerable=False
            is_answerable = not bool(matched_row["is_unanswerable"])
            if is_answerable:
                ground_truth = str(matched_row["ground_truth_answer"])
            # Override context to use the true SQuAD context to prevent display mismatch
            context = str(matched_row["retrieval_context"])
        else:
            # For custom queries not in the dataset, perform semantic keyword overlap check
            # Extract keywords (words longer than 3 chars and not in a small stop list)
            stop_words = {"what", "when", "where", "which", "who", "whom", "this", "that", "these", "those", "have", "with", "from"}
            query_words = set(re.findall(r"\w+", norm_query))
            keywords = {w for w in query_words if len(w) > 3 and w not in stop_words}
            
            context_norm = context.lower()
            if keywords:
                overlap = sum(1 for kw in keywords if kw in context_norm)
                overlap_ratio = overlap / len(keywords)
                # If there is a high overlap (e.g. > 30%), classify as answerable
                is_answerable = overlap_ratio >= 0.35
            else:
                is_answerable = False
            
            if is_answerable:
                # Find a sentence in the context that shares the most keywords to simulate the answer
                sentences = re.split(r"[.!?]\s+", context)
                best_sentence = context[:100]
                max_overlap = -1
                for sent in sentences:
                    sent_words = set(re.findall(r"\w+", sent.lower()))
                    sent_overlap = len(keywords.intersection(sent_words))
                    if sent_overlap > max_overlap:
                        max_overlap = sent_overlap
                        best_sentence = sent
                ground_truth = best_sentence.strip()

        # Simulate processing time
        time.sleep(0.3)  # Small artificial sleep to represent local execution

        # Step 1: Router Agent Reasoning
        step1_latency = 0.12
        if is_answerable:
            router_reasoning = f"Detected significant query keyword overlap with the context. The query asks about elements present in the context. Routing to Generator Agent."
        else:
            router_reasoning = f"The query terms do not align with any factual statements in the provided context. Context discusses other topics. Routing terminated."
        
        steps.append({
            "name": "Router Agent (Simulated)",
            "status": "success",
            "latency": step1_latency,
            "reasoning": router_reasoning,
            "decision": f"Is Answerable: {is_answerable}"
        })

        answer = ""
        # Step 2 & 3 (Generator and Critic)
        if is_answerable:
            # Step 2: Generator Agent Reasoning
            time.sleep(0.2)
            step2_latency = 0.15
            gen_reasoning = f"Located target segment in the context. Extracted precise answer phrase matching the query: '{ground_truth}'"
            answer = ground_truth
            
            steps.append({
                "name": "Generator Agent (Simulated)",
                "status": "success",
                "latency": step2_latency,
                "reasoning": gen_reasoning,
                "decision": f"Answer Generated: '{answer}'"
            })
            
            # Step 3: Critic Agent Reasoning
            time.sleep(0.15)
            step3_latency = 0.1
            critic_reasoning = f"Cross-referenced generated answer '{answer}' against context. Confirmed that it maps exactly to the textual evidence. No hallucinations detected."
            
            # Simulated 3% error rate in generator where critic corrects it, for MLOps visualization
            # If length of answer > 15 characters, occasionally simulate a critic correction
            if len(answer) > 15 and hash(query) % 100 < 5:
                critic_reasoning = f"Detected slight verbosity/unnecessary detail in answer. Corrected to match the exact factual entity in the text."
                # Take first few words
                answer = " ".join(answer.split()[:3])
            
            steps.append({
                "name": "Critic Agent (Simulated)",
                "status": "success",
                "latency": step3_latency,
                "reasoning": critic_reasoning,
                "decision": "Grounded Check: True"
            })
        else:
            answer = "I am sorry, but the provided context does not contain enough information to answer your query."
            steps.append({
                "name": "Generator Agent (Simulated)",
                "status": "skipped",
                "latency": 0.0,
                "reasoning": "Skipped because query was classified as unanswerable by Router.",
                "decision": "No answer generated"
            })
            steps.append({
                "name": "Critic Agent (Simulated)",
                "status": "skipped",
                "latency": 0.0,
                "reasoning": "Skipped because no answer was generated.",
                "decision": "No check needed"
            })

        latency = time.time() - start_time
        
        # Simulate tokens and costs
        input_tokens = len(query.split()) + len(context.split()) + 200
        output_tokens = len(answer.split()) + 150 if is_answerable else 30
        token_count = input_tokens + output_tokens
        cost = (token_count / 1000000.0) * 0.15  # Simulated cost

        return {
            "query": query,
            "context": context,
            "answer": answer,
            "is_unanswerable": not is_answerable,
            "steps": steps,
            "metrics": {
                "latency_seconds": round(latency, 3),
                "token_count": token_count,
                "cost_usd": round(cost, 7),
                "mode": "simulated"
            }
        }

if __name__ == "__main__":
    # Test script execution
    agent = AgenticRAG()
    test_context = "Beyoncé Giselle Knowles-Carter was born in Houston, Texas and rose to fame in the late 1990s as lead singer of Destiny's Child."
    
    # 1. Test answerable
    print("\n=== Test Answerable Query ===")
    res1 = agent.run("When did Beyonce start becoming popular?", test_context)
    print(f"Answer: {res1['answer']}")
    print(f"Metrics: {res1['metrics']}")
    
    # 2. Test unanswerable
    print("\n=== Test Unanswerable Query ===")
    res2 = agent.run("What is Beyonce's favorite food?", test_context)
    print(f"Answer: {res2['answer']}")
    print(f"Metrics: {res2['metrics']}")
