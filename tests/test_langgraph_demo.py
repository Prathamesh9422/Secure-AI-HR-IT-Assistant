import unittest

from src.langgraph_demo import build_graph


class LangGraphDemoTest(unittest.TestCase):
    def test_fixed_question_returns_expected_response(self):
        question = "How many annual leave days do full-time employees get?"
        result = build_graph().invoke({"question": question})

        # The graph keeps the input and adds the node's response.
        self.assertEqual(result, {
            "question": question,
            "response": "Full-time employees receive 18 paid working days of annual leave per calendar year.",
        })
