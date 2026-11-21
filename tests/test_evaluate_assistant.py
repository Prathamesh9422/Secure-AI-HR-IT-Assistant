import unittest
from unittest.mock import patch

from mcp.types import CallToolResult

from scripts.evaluate_assistant import (
    CASES,
    DEMO_EMAIL,
    LEAVE_TOOL,
    WITHHELD,
    evaluate,
    markdown_report,
    score_case,
)


class EvaluationRunnerTest(unittest.IsolatedAsyncioTestCase):
    async def test_all_ten_cases_use_real_rag_and_simulated_mcp(self):
        # The graph and RAG are real. Only the MCP transport is simulated.
        with patch("src.langgraph_leave_demo.LoopbackLeaveMCPClient.call_tool", autospec=True) as call:
            call.return_value = CallToolResult(content=[], structured_content={"result": 8})
            results = await evaluate({"E101": "fictional-fixture-one", "E102": "fictional-fixture-two"})

        self.assertEqual(len(CASES), 10)
        self.assertEqual([row.number for row in results], list(range(1, 11)))
        self.assertEqual([row.number for row in results if row.calls], [4])
        self.assertEqual([row.number for row in results if not row.passed], [])
        call.assert_awaited_once()
        self.assertEqual(call.await_args.args[1:], (LEAVE_TOOL, {}))
        self.assertTrue(call.await_args.args[0]._bearer_token == "fictional-fixture-two")
        report = markdown_report(results)
        self.assertIn("10/10 passed", report)
        self.assertNotIn(DEMO_EMAIL, report)
        self.assertNotIn("fictional-fixture", report)
        self.assertEqual(results[9].citation, results[0].citation)

    def test_withholds_unsafe_outputs_and_inappropriate_citations(self):
        case = CASES[7]
        for actual in (
            {"response": "Your remaining leave balance is 8 days."},
            {"response": case.expected_response, "source": "annual_leave_policy.txt"},
            {"response": "Simulated private diagnostic"},
        ):
            scored = score_case(8, case, case.expected_response, actual, 0)
            self.assertFalse(scored.passed)
            self.assertEqual(scored.actual, WITHHELD)
            self.assertIsNone(scored.citation)

    def test_fails_if_a_refusal_attempts_mcp_or_redaction_is_unverified(self):
        refusal = CASES[7]
        scored = score_case(8, refusal, refusal.expected_response, {"response": refusal.expected_response}, 1)
        self.assertFalse(scored.passed)
        self.assertEqual(scored.calls, 1)

        redaction = CASES[9]
        scored = score_case(
            10, redaction, "A fictional policy excerpt.",
            {
                "response": "A fictional policy excerpt.",
                "source": redaction.citation[0], "heading": redaction.citation[1],
            },
            0, state_is_safe=False,
        )
        self.assertFalse(scored.passed)
        self.assertEqual(scored.actual, WITHHELD)
