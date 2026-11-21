"""Exercise the Streamable HTTP endpoint without printing demo credentials."""

import os
from pathlib import Path
import secrets
import unittest
from unittest.mock import patch

from dotenv import load_dotenv
from starlette.testclient import TestClient

from src.leave_mcp_server import RESOURCE, create_app, read_leave_balance


class LeaveMCPTests(unittest.TestCase):
    def setUp(self):
        self.tokens = {employee: secrets.token_urlsafe(32) for employee in ("E101", "E102")}
        self.lookup = self.enterContext(
            patch("src.leave_mcp_server.read_leave_balance", side_effect={"E101": 12, "E102": 8}.get)
        )
        self.client = self.enterContext(TestClient(create_app(self.tokens), base_url=RESOURCE.removesuffix("/mcp")))

    def request(self, method, token=None, params=None):
        headers = {
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": "2026-07-28",
            "Mcp-Method": method,
        }
        params = dict(params or {})
        params["_meta"] = {
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
        }
        if "name" in params:
            headers["Mcp-Name"] = params["name"]
        if token is not None:
            headers["Authorization"] = f"Bearer {token}"
        return self.client.post("/mcp", headers=headers, json={
            "jsonrpc": "2.0", "id": 1, "method": method, "params": params,
        })

    def call(self, employee, arguments=None, name="get_my_leave_balance"):
        return self.request("tools/call", self.tokens[employee], {
            "name": name, "arguments": arguments or {},
        }).json()

    def assert_balance(self, employee, expected):
        result = self.call(employee)["result"]
        self.assertFalse(result.get("isError"))
        self.assertEqual(result["structuredContent"], {"result": expected})
        self.assertEqual([part["text"] for part in result["content"]], [str(expected)])

    def test_e102_reads_eight_days(self):
        self.assert_balance("E102", 8)
        self.lookup.assert_called_once_with("E102")

    def test_second_employee_reads_only_own_balance(self):
        self.assert_balance("E101", 12)
        self.lookup.assert_called_once_with("E101")

    def test_missing_authentication(self):
        self.assertEqual(self.request("tools/list").status_code, 401)
        self.lookup.assert_not_called()

    def test_invalid_authentication(self):
        self.assertEqual(self.request("tools/list", "invalid").status_code, 401)
        self.lookup.assert_not_called()

    def test_unmapped_token(self):
        self.assertEqual(self.request("tools/list", secrets.token_urlsafe(32)).status_code, 401)
        self.lookup.assert_not_called()

    def test_extra_employee_argument_rejected(self):
        reply = self.call("E101", {"employee_id": "E102"})
        self.assertEqual(reply["error"]["code"], -32602)
        self.lookup.assert_not_called()

    def test_only_one_tool_and_no_inputs(self):
        response = self.request("tools/list", self.tokens["E101"]).json()
        tools = response["result"]["tools"]
        self.assertEqual([tool["name"] for tool in tools], ["get_my_leave_balance"])
        self.assertEqual(tools[0]["inputSchema"]["properties"], {})
        self.assertTrue(tools[0]["annotations"]["readOnlyHint"])
        unavailable_tool = self.call("E101", name="update_leave_balance")
        self.assertTrue("error" in unavailable_tool or unavailable_tool["result"]["isError"])
        self.lookup.assert_not_called()

    def test_missing_employee_record_has_safe_error(self):
        self.lookup.side_effect = None
        self.lookup.return_value = None
        result = self.call("E101")["result"]
        self.assertTrue(result["isError"])
        self.assertTrue(result["content"][0]["text"].endswith("No leave balance is available for this account."))

    @unittest.skipUnless(os.getenv("TEST_MCP_POSTGRES") == "1", "Live PostgreSQL check is opt-in.")
    def test_live_postgresql_role_and_both_balances(self):
        load_dotenv(Path(__file__).resolve().parents[1] / ".env", interpolate=False)
        self.lookup.side_effect = read_leave_balance
        self.assert_balance("E102", 8)
        self.assert_balance("E101", 12)
