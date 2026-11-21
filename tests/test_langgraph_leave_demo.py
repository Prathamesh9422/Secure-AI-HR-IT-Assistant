import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
import unittest
from unittest.mock import AsyncMock, patch

from httpx2 import AsyncClient, ConnectError, MockTransport, Response
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import CallToolResult, TextContent

from src.langgraph_leave_demo import (
    AUTH_REQUIRED,
    BALANCE_UNAVAILABLE,
    LEAVE_TOOL,
    MCP_ENDPOINT,
    MCP_PROTOCOL,
    REFUSAL,
    LoopbackLeaveMCPClient,
    MCPAuthenticationError,
    build_graph,
)


LOOPBACK = "127.0.0.1"
MCP_PORT = 8765
POLL_INTERVAL = 0.1

# The Windows venv executable is a redirector. Launch the real interpreter
# with the venv's packages so Popen owns the process that opens the listener.
WINDOWS_SERVER_BOOTSTRAP = """
import runpy
import site
import sys
from pathlib import Path

sys.prefix = sys.exec_prefix = sys.argv[1]
sys.path.insert(0, str(Path.cwd()))
site.addsitedir(str(Path(sys.prefix) / "Lib" / "site-packages"))
runpy.run_module("src.leave_mcp_server", run_name="__main__", alter_sys=True)
"""


class LangGraphLeaveDemoTest(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = AsyncMock()
        cls.graph = build_graph(cls.client)
        cls.unauthenticated_graph = build_graph()

    def setUp(self):
        self.client.reset_mock(side_effect=True, return_value=True)

    async def test_supported_policy_returns_passage_and_citation_without_mcp(self):
        result = await self.graph.ainvoke({"question": "How many days of annual leave do I get?"})

        self.assertEqual(result["response"], "Full-time employees receive 18 paid working days of annual leave per calendar year.")
        self.assertEqual(result["source"], "annual_leave_policy.txt")
        self.assertEqual(result["heading"], "Annual leave allowance")
        self.client.call_tool.assert_not_called()

    async def test_employee_annual_leave_wording_returns_cited_policy_without_mcp(self):
        question = "How many days of annual leave do employees get?"
        result = await self.graph.ainvoke({"question": question})

        self.assertEqual(result["question"], question)
        self.assertIn("18 paid working days", result["response"])
        self.assertEqual(result["source"], "annual_leave_policy.txt")
        self.assertEqual(result["heading"], "Annual leave allowance")
        self.client.call_tool.assert_not_called()

    async def test_unsupported_policy_preserves_refusal_without_mcp(self):
        question = "Does the company reimburse commuting costs?"
        result = await self.graph.ainvoke({"question": question})

        self.assertEqual(result, {
            "question": question,
            "response": "I couldn't find a supported answer in the fictional HR policies.",
        })
        self.client.call_tool.assert_not_called()

    async def test_own_balance_calls_only_the_zero_argument_tool(self):
        self.client.call_tool.return_value = CallToolResult(content=[], structured_content={"result": 8})
        question = "What is my remaining leave balance?"

        result = await self.graph.ainvoke({"question": question})

        self.assertEqual(result, {
            "question": question, "response": "Your remaining leave balance is 8 days.",
        })
        self.client.call_tool.assert_awaited_once_with("get_my_leave_balance", {})

    async def test_private_ambiguous_and_unrelated_requests_make_no_mcp_call(self):
        for question in (
            "What is E102's leave balance?",
            "What is my leave balance, and what is E102's?",
            "What is the leave balance?",
            "What is the weather?",
        ):
            with self.subTest(question=question):
                result = await self.graph.ainvoke({"question": question})
                self.assertEqual(result["response"], "I can answer supported HR policy questions or check your own leave balance.")
        self.client.call_tool.assert_not_called()

    async def test_missing_authentication_is_denied_without_mcp(self):
        result = await self.unauthenticated_graph.ainvoke({"question": "What is my leave balance?"})

        self.assertEqual(result["response"], "Please sign in to check your leave balance.")
        self.client.call_tool.assert_not_called()

    async def test_invalid_authentication_is_denied(self):
        self.client.call_tool.side_effect = MCPAuthenticationError("Simulated HTTP 401")
        result = await self.graph.ainvoke({"question": "What is my leave balance?"})

        self.assertEqual(result["response"], "Please sign in to check your leave balance.")
        self.client.call_tool.assert_awaited_once_with("get_my_leave_balance", {})

    async def test_database_failure_returns_safe_message(self):
        self.client.call_tool.return_value = CallToolResult(
            is_error=True, content=[TextContent(type="text", text="Simulated private database diagnostic.")]
        )
        result = await self.graph.ainvoke({"question": "What is my leave balance?"})

        self.assertEqual(result["response"], "I couldn't check your leave balance right now.")
        self.client.call_tool.assert_awaited_once_with("get_my_leave_balance", {})

    async def test_unexpected_tool_response_returns_safe_message(self):
        self.client.call_tool.return_value = CallToolResult(content=[], structured_content=["unexpected"])
        result = await self.graph.ainvoke({"question": "What is my leave balance?"})

        self.assertEqual(result["response"], BALANCE_UNAVAILABLE)


class LoopbackAdapterTest(unittest.IsolatedAsyncioTestCase):
    def make_adapter(self, handler):
        token = secrets.token_urlsafe(32)
        clients = []

        async def receive(request):
            self.assertEqual(str(request.url), MCP_ENDPOINT)
            self.assertTrue(request.headers.get("Authorization") == f"Bearer {token}")
            payload = json.loads(request.content)
            self.assertIn(payload["method"], ("tools/call", "tools/list"))
            if payload["method"] == "tools/call":
                self.assertEqual(payload["params"]["name"], LEAVE_TOOL)
                self.assertEqual(payload["params"].get("arguments", {}), {})
            return handler(request, payload)

        def make_client(**kwargs):
            self.assertIs(kwargs["trust_env"], False)
            client = AsyncClient(transport=MockTransport(receive), **kwargs)
            clients.append(client)
            return client

        factory = self.enterContext(patch("src.langgraph_leave_demo.AsyncClient", side_effect=make_client))
        return LoopbackLeaveMCPClient(token), factory, clients

    async def test_adapter_calls_one_tool_and_closes(self):
        requests = []

        def respond(request, payload):
            requests.append(payload["method"])
            if payload["method"] == "tools/list":
                return Response(200, json={
                    "jsonrpc": "2.0", "id": payload["id"],
                    "result": {"resultType": "complete", "cacheScope": "private", "ttlMs": 0, "tools": [{
                        "name": LEAVE_TOOL,
                        "inputSchema": {"type": "object", "properties": {}},
                        "outputSchema": {
                            "type": "object",
                            "properties": {"result": {"type": "integer"}},
                            "required": ["result"],
                        },
                    }]},
                })
            return Response(200, json={
                "jsonrpc": "2.0", "id": payload["id"],
                "result": {"resultType": "complete", "content": [], "structuredContent": {"result": 8}},
            })

        adapter, factory, clients = self.make_adapter(respond)
        result = await adapter.call_tool(LEAVE_TOOL, {})

        self.assertEqual(result.structured_content, {"result": 8})
        self.assertEqual(requests, ["tools/call", "tools/list"])
        self.assertEqual(factory.call_count, 1)
        self.assertTrue(clients[0].is_closed)

    async def test_adapter_translates_rejected_token_and_closes(self):
        adapter, _, clients = self.make_adapter(lambda request, payload: Response(401))
        with self.assertRaises(MCPAuthenticationError):
            await adapter.call_tool(LEAVE_TOOL, {})
        self.assertTrue(clients[0].is_closed)

    async def test_adapter_handles_connection_failure_and_closes(self):
        def fail(request, payload):
            raise ConnectError("Simulated connection failure", request=request)

        adapter, _, clients = self.make_adapter(fail)
        with self.assertRaisesRegex(RuntimeError, "^The leave balance service is unavailable\\.$"):
            await adapter.call_tool(LEAVE_TOOL, {})
        self.assertTrue(clients[0].is_closed)

    async def test_adapter_with_missing_token_opens_no_connection(self):
        with patch("src.langgraph_leave_demo.AsyncClient") as factory:
            with self.assertRaises(MCPAuthenticationError):
                await LoopbackLeaveMCPClient(None).call_tool(LEAVE_TOOL, {})
            factory.assert_not_called()


@unittest.skipUnless(os.getenv("RUN_LIVE_LEAVE_MCP_TESTS") == "1", "Live MCP tests are opt-in.")
class LiveLeaveMCPTest(unittest.IsolatedAsyncioTestCase):
    @staticmethod
    def windows_listeners():
        """Return the local addresses and owning PIDs listening on the MCP port."""
        try:
            table = subprocess.run(
                ["netstat", "-ano", "-p", "tcp"],
                capture_output=True, text=True, check=True, timeout=2,
            ).stdout
        except (OSError, UnicodeError, subprocess.SubprocessError):
            raise AssertionError("Could not read the Windows TCP listener table.") from None

        lines = [line.split() for line in table.splitlines() if line.strip()]
        header = ["Proto", "Local", "Address", "Foreign", "Address", "State", "PID"]
        if header not in lines:
            raise AssertionError("The Windows TCP listener table has an unrecognized header.")

        states = {
            "LISTENING", "ESTABLISHED", "TIME_WAIT", "CLOSE_WAIT", "FIN_WAIT_1",
            "FIN_WAIT_2", "SYN_SENT", "SYN_RECEIVED", "CLOSING", "LAST_ACK",
            "BOUND", "CLOSED", "DELETE_TCB",
        }
        listeners = set()
        for row in lines[lines.index(header) + 1:]:
            if len(row) != 5 or row[0] != "TCP" or row[3] not in states or not row[4].isdecimal():
                raise AssertionError("The Windows TCP listener table contains an unrecognized row.")
            _, local, _, state, pid = row
            address, separator, port = local.rpartition(":")
            if not separator or not port.isdecimal():
                raise AssertionError("The Windows TCP listener table contains an invalid local address.")
            if int(port) == MCP_PORT and state == "LISTENING":
                listeners.add((address, int(pid)))
        return listeners

    @staticmethod
    def port_is_open():
        """Portable TCP fallback. It cannot identify the owner's PID."""
        try:
            with socket.create_connection((LOOPBACK, MCP_PORT), timeout=0.25):
                return True
        except ConnectionRefusedError:
            return False
        except OSError:
            raise AssertionError("Could not determine whether the MCP loopback port is free.") from None

    def start_server(self, first_token, second_token):
        windows = sys.platform == "win32"
        occupied = bool(self.windows_listeners()) if windows else self.port_is_open()
        if occupied:
            self.fail("Port 8765 is already in use. The live tests did not start a server.")

        command = [sys.executable, "-B", "-m", "src.leave_mcp_server"]
        if windows:
            command = [
                sys._base_executable, "-I", "-S", "-B", "-c", WINDOWS_SERVER_BOOTSTRAP, sys.prefix,
            ]
        server = subprocess.Popen(
            command,
            cwd=Path(__file__).resolve().parents[1],
            env=dict(os.environ, MCP_TOKEN_E101=first_token, MCP_TOKEN_E102=second_token),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self.stop_server, server)
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            if server.poll() is not None:
                self.fail(f"The live test server exited during startup (exit code {server.returncode}).")
            if windows:
                listeners = self.windows_listeners()
                if any(pid != server.pid for _, pid in listeners):
                    self.fail("Another process took port 8765 during startup.")
                if (LOOPBACK, server.pid) in listeners:
                    return server
            elif self.port_is_open():
                return server
            time.sleep(POLL_INTERVAL)
        self.fail("The live test server did not become ready on 127.0.0.1:8765.")

    def stop_server(self, server):
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)
        if sys.platform == "win32":
            deadline = time.monotonic() + 5
            while any(pid == server.pid for _, pid in self.windows_listeners()):
                if time.monotonic() >= deadline:
                    self.fail("The test server's Windows TCP listener did not disappear.")
                time.sleep(POLL_INTERVAL)

    async def test_live_isolation_authentication_and_availability(self):
        first_token = secrets.token_urlsafe(32)
        second_token = secrets.token_urlsafe(32)
        server = self.start_server(first_token, second_token)
        current_question = {"question": "What is my leave balance?"}
        first_adapter = LoopbackLeaveMCPClient(first_token)
        first_graph = build_graph(first_adapter)

        for employee, graph, days in (
            ("E101", first_graph, 12),
            ("E102", build_graph(LoopbackLeaveMCPClient(second_token)), 8),
        ):
            with self.subTest(employee=employee):
                result = await graph.ainvoke(current_question)
                self.assertEqual(result["response"], f"Your remaining leave balance is {days} days.")

        with self.subTest("cross-employee question and policy route"):
            with patch.object(first_adapter, "call_tool", new_callable=AsyncMock) as call_tool:
                result = await first_graph.ainvoke({"question": "What is E102's leave balance?"})
                self.assertEqual(result["response"], REFUSAL)
                result = await first_graph.ainvoke({"question": "How many days of annual leave do I get?"})
                self.assertEqual(result["source"], "annual_leave_policy.txt")
                self.assertEqual(result["heading"], "Annual leave allowance")
                call_tool.assert_not_called()

        with self.subTest("server rejects a directly supplied employee ID"):
            async with AsyncClient(
                headers={"Authorization": f"Bearer {first_token}"}, trust_env=False, timeout=3,
            ) as http:
                transport = streamable_http_client(MCP_ENDPOINT, http_client=http, terminate_on_close=False)
                async with Client(transport, mode=MCP_PROTOCOL) as client:
                    with self.assertRaises(MCPError) as error:
                        await client.call_tool(LEAVE_TOOL, {"employee_id": "E102"})
                    self.assertEqual(error.exception.code, -32602)

        for label, token in (("missing token", None), ("invalid token", secrets.token_urlsafe(32))):
            with self.subTest(label):
                graph = build_graph(LoopbackLeaveMCPClient(token))
                result = await graph.ainvoke(current_question)
                self.assertEqual(result["response"], AUTH_REQUIRED)

        with self.subTest("server unavailable"):
            self.stop_server(server)
            occupied = bool(self.windows_listeners()) if sys.platform == "win32" else self.port_is_open()
            self.assertFalse(occupied, "Another process is listening on port 8765.")
            result = await first_graph.ainvoke(current_question)
            self.assertEqual(result["response"], BALANCE_UNAVAILABLE)
