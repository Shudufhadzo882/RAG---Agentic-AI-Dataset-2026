import os
import pickle
import pandas as pd
import numpy as np
import unicodedata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

CSV_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "rag_agentic_intelligence_corpus_v1_2026.csv.csv")
CACHE_PATH = os.path.join(os.path.dirname(__file__), "vector_store_cache.pkl")

def normalize_text(text: str) -> str:
    """
    Normalizes unicode text by stripping accents and converting to lowercase.
    E.g., "Beyoncé" -> "beyonce"
    """
    if not isinstance(text, str):
        return ""
    # Normalize to NFKD form and filter combining characters
    nfkd_form = unicodedata.normalize('NFKD', text)
    return "".join([c for c in nfkd_form if not unicodedata.combining(c)]).lower()

class VectorStore:
    def __init__(self):
        self.vectorizer = None
        self.tfidf_matrix = None
        self.contexts_df = None
        self.load_or_build()

    def load_or_build(self):
        if os.path.exists(CACHE_PATH):
            print(f"Loading vector store cache from {CACHE_PATH}...")
            try:
                with open(CACHE_PATH, "rb") as f:
                    data = pickle.load(f)
                    self.vectorizer = data["vectorizer"]
                    self.tfidf_matrix = data["tfidf_matrix"]
                    self.contexts_df = data["contexts_df"]
                print("Vector store loaded successfully.")
                return
            except Exception as e:
                print(f"Failed to load cache: {e}. Rebuilding...")

        print("Building vector store from CSV...")
        if not os.path.exists(CSV_PATH):
            raise FileNotFoundError(f"Source CSV dataset not found at {CSV_PATH}")

        # Load SQuAD v2 dataset
        df = pd.read_csv(CSV_PATH, encoding="utf-8")
        
        # Deduplicate to find unique retrieval contexts
        unique_contexts = df.drop_duplicates(subset=["retrieval_context"]).copy()
        unique_contexts = unique_contexts[["retrieval_context", "article_title", "paragraph_index", "source_url"]].reset_index(drop=True)
        
        print(f"Found {len(unique_contexts)} unique paragraphs out of {len(df)} total rows.")
        
        # Create normalized contexts for vector search indexing
        normalized_contexts = unique_contexts["retrieval_context"].apply(normalize_text)
        
        # Fit TF-IDF Vectorizer on normalized text
        vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
        tfidf_matrix = vectorizer.fit_transform(normalized_contexts)
        
        self.vectorizer = vectorizer
        self.tfidf_matrix = tfidf_matrix
        self.contexts_df = unique_contexts

        # Save to cache
        print(f"Saving vector store cache to {CACHE_PATH}...")
        try:
            with open(CACHE_PATH, "wb") as f:
                pickle.dump({
                    "vectorizer": self.vectorizer,
                    "tfidf_matrix": self.tfidf_matrix,
                    "contexts_df": self.contexts_df
                }, f)
            print("Vector store cache saved.")
        except Exception as e:
            print(f"Failed to save cache: {e}")

    def retrieve(self, query: str, top_k: int = 3):
        """
        Retrieves the top_k most similar contexts based on TF-IDF cosine similarity.
        """
        if self.vectorizer is None or self.tfidf_matrix is None:
            raise ValueError("Vector store is not initialized.")

        # Normalize query text
        normalized_query = normalize_text(query)
        query_vec = self.vectorizer.transform([normalized_query])
        
        # Compute cosine similarity
        similarities = cosine_similarity(query_vec, self.tfidf_matrix).flatten()
        
        # Get top_k indices sorted by similarity score descending
        top_indices = np.argsort(similarities)[::-1][:top_k]
        
        results = []
        for idx in top_indices:
            score = float(similarities[idx])
            row = self.contexts_df.iloc[idx]
            results.append({
                "retrieval_context": row["retrieval_context"],
                "article_title": row["article_title"],
                "paragraph_index": int(row["paragraph_index"]),
                "source_url": row["source_url"],
                "similarity_score": score
            })
        return results

if __name__ == "__main__":
    # Test script execution
    store = VectorStore()
    test_query = "When did Beyonce start becoming popular?"
    results = store.retrieve(test_query, top_k=2)
    print(f"\nTest Retrieval for query: '{test_query}'")
    for r in results:
        print(f"- Title: {r['article_title']} | Score: {r['similarity_score']:.4f}")
        print(f"  Context: {r['retrieval_context'][:150]}...")
