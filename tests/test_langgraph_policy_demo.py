import unittest

from src.langgraph_policy_demo import build_graph


class LangGraphPolicyDemoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Both tests use the same real local policy index.
        cls.graph = build_graph()

    def test_supported_question_returns_original_passage_and_source(self):
        question = "How many days of annual leave do I get?"
        result = self.graph.invoke({"question": question})

        self.assertEqual(result, {
            "question": question,
            "response": "Full-time employees receive 18 paid working days of annual leave per calendar year.",
            "source": "annual_leave_policy.txt",
            "heading": "Annual leave allowance",
        })

    def test_unsupported_question_returns_refusal_without_source(self):
        question = "Does the company reimburse commuting costs?"
        result = self.graph.invoke({"question": question})

        self.assertEqual(result, {
            "question": question,
            "response": "I couldn't find a supported answer in the fictional HR policies.",
        })
