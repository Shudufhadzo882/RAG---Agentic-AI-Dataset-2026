import unittest
import os
import sys

# Ensure backend folder is in path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

from backend.vector_store import VectorStore, normalize_text
from backend.agent import AgenticRAG

class TestVectorStore(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.store = VectorStore()

    def test_normalize_text(self):
        self.assertEqual(normalize_text("Beyoncé Giselle"), "beyonce giselle")
        self.assertEqual(normalize_text("Frédéric Chopin"), "frederic chopin")
        self.assertEqual(normalize_text(""), "")

    def test_retrieval_returns_correct_keys(self):
        results = self.store.retrieve("When did Beyonce start becoming popular?", top_k=2)
        self.assertTrue(len(results) > 0)
        
        first = results[0]
        self.assertIn("retrieval_context", first)
        self.assertIn("article_title", first)
        self.assertIn("paragraph_index", first)
        self.assertIn("similarity_score", first)

class TestAgenticRAG(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = AgenticRAG()

    def test_agent_run_simulated_answerable(self):
        context = "Beyoncé Giselle Knowles-Carter rose to fame in the late 1990s as lead singer of Destiny's Child."
        query = "When did Beyonce start becoming popular?"
        
        res = self.agent.run(query, context)
        self.assertEqual(res["query"], query)
        self.assertIn("in the late 1990s", res["answer"].lower())
        self.assertFalse(res["is_unanswerable"])
        
        # Verify steps exist
        self.assertEqual(len(res["steps"]), 3)
        self.assertEqual(res["steps"][0]["name"], "Router Agent (Simulated)")
        self.assertEqual(res["steps"][1]["name"], "Generator Agent (Simulated)")
        self.assertEqual(res["steps"][2]["name"], "Critic Agent (Simulated)")

    def test_agent_run_simulated_unanswerable(self):
        context = "Beyoncé Giselle Knowles-Carter was born in Houston, Texas."
        query = "What is Beyonce's favorite food?"
        
        res = self.agent.run(query, context)
        self.assertTrue(res["is_unanswerable"])
        self.assertIn("not contain enough information", res["answer"])
        self.assertEqual(res["steps"][0]["name"], "Router Agent (Simulated)")
        self.assertEqual(res["steps"][1]["status"], "skipped")

if __name__ == "__main__":
    unittest.main()
