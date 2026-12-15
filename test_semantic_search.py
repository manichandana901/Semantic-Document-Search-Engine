import unittest
from semantic_search import DOCUMENTS, cosine, embed, lexical_score, semantic_search, vector_metrics_demo

class SemanticSearchTests(unittest.TestCase):
    def test_eight_fictional_documents_have_required_metadata(self):
        self.assertEqual(len(DOCUMENTS), 8)
        for doc in DOCUMENTS:
            self.assertTrue(doc.title and doc.category and doc.date and doc.text)

    def test_semantic_search_returns_requested_number(self):
        self.assertEqual(len(semantic_search("learn programming with code", limit=2)), 2)

    def test_related_query_ranks_programming_document(self):
        results = semantic_search("coding and writing software programs", limit=1)
        self.assertEqual(results[0][1].title, "Python for Beginners")

    def test_unrelated_query_returns_results_without_crashing(self):
        self.assertEqual(len(semantic_search("astronomy telescope galaxies", limit=3)), 3)

    def test_empty_embedding_cosine_is_zero(self):
        self.assertEqual(cosine({}, embed("python coding")), 0.0)

    def test_lexical_and_semantic_scores_are_computable(self):
        query = "coding software"
        doc = "Learn Python basics, variables, loops and functions."
        self.assertGreaterEqual(lexical_score(query, doc), 0.0)
        self.assertGreaterEqual(cosine(embed(query), embed(doc)), 0.0)

    def test_vector_metric_example(self):
        rows = vector_metrics_demo()
        self.assertAlmostEqual(rows[0]["cosine_similarity"], 0.7071, places=4)
        self.assertEqual(rows[0]["euclidean_distance"], 1.0)
        self.assertEqual(rows[1]["cosine_similarity"], 0.0)

if __name__ == "__main__":
    unittest.main()
