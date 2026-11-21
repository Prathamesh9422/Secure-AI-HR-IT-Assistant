"""Route fictional HR questions to policy retrieval, MCP, or a refusal."""

import asyncio
from functools import cache
import re
from typing import Protocol

from httpx2 import AsyncClient, Response, Timeout
from langchain_core.documents import Document
from langgraph.graph import END, START, StateGraph
from langsmith import tracing_context
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import CallToolResult

from src.guardrails import SAFE_FAILURE, approved_it_passage, approved_passage, check_question
from src.it_support import IT_REFUSAL, IT_TOPICS, build_it_index, it_section, retrieve_it
from src.langgraph_policy_demo import REFUSAL as POLICY_REFUSAL, PolicyState
from src.policy_demo import SUPPORTED_QUESTIONS, LocalEmbeddings, build_index, find_section, normalize_question, retrieve


REFUSAL = "I can answer supported HR policy questions or check your own leave balance."
AUTH_REQUIRED = "Please sign in to check your leave balance."
BALANCE_UNAVAILABLE = "I couldn't check your leave balance right now."
MCP_ENDPOINT = "http://127.0.0.1:8765/mcp"
MCP_PROTOCOL = "2026-07-28"
LEAVE_TOOL = "get_my_leave_balance"

OWN_BALANCE_QUESTIONS = {
    "what is my leave balance",
    "what is my remaining leave balance",
    "how many leave days do i have left",
}
# Send these policy-shaped questions to RAG even if its current coverage is limited.
OTHER_POLICY_QUESTIONS = {
    "does the company reimburse commuting costs",
    "what is the attendance policy",
    "what is the annual leave policy",
    "what is the maternity leave policy",
}


class MCPAuthenticationError(Exception):
    """A caller's authentication was rejected by the MCP client."""


class LeaveMCPClient(Protocol):
    """The part of the SDK client interface used by this workflow."""

    async def call_tool(self, name: str, arguments: dict) -> CallToolResult:
        ...


class LoopbackLeaveMCPClient:
    """Use one credential supplied privately by the caller."""

    def __init__(self, bearer_token: str | None):
        self._bearer_token = bearer_token

    async def call_tool(self, name: str, arguments: dict) -> CallToolResult:
        if name != LEAVE_TOOL or arguments != {}:
            raise ValueError("Only the zero-argument leave balance tool is supported.")
        if not self._bearer_token or not re.fullmatch(r"[A-Za-z0-9_-]{43}", self._bearer_token):
            raise MCPAuthenticationError()

        rejected = False

        async def check_authentication(response: Response) -> None:
            nonlocal rejected
            # The SDK can turn HTTP errors into protocol errors without the status.
            rejected = rejected or response.status_code in (401, 403)

        try:
            async with asyncio.timeout(8), AsyncClient(
                headers={"Authorization": f"Bearer {self._bearer_token}"},
                trust_env=False,
                timeout=Timeout(6, connect=2),
                event_hooks={"response": [check_authentication]},
            ) as http_client:
                transport = streamable_http_client(
                    MCP_ENDPOINT, http_client=http_client, terminate_on_close=False,
                )
                async with Client(transport, mode=MCP_PROTOCOL, input_required_max_rounds=0) as client:
                    return await client.call_tool(LEAVE_TOOL, {})
        except Exception:
            if rejected:
                raise MCPAuthenticationError() from None
            raise RuntimeError("The leave balance service is unavailable.") from None


def policy_section(question: str) -> tuple[str, str] | None:
    return find_section(question, SUPPORTED_QUESTIONS)


def route_question(state: PolicyState) -> str:
    question = normalize_question(state["question"])
    # A full match keeps named employees and mixed requests out of the MCP route.
    if question in OWN_BALANCE_QUESTIONS:
        return "personal_balance"
    if question in OTHER_POLICY_QUESTIONS or policy_section(question):
        return "policy"
    if it_section(question):
        return "it"
    if IT_TOPICS.search(question):
        return "it_refusal"
    return "refusal"


def validated_excerpt(passages, citation, validate, refusal: str) -> dict[str, str]:
    if not isinstance(passages, list):
        return {"response": SAFE_FAILURE}
    if not passages:
        return {"response": refusal}
    passage = passages[0]
    if not isinstance(passage, Document):
        return {"response": SAFE_FAILURE}
    text = passage.page_content
    source = passage.metadata.get("source")
    heading = passage.metadata.get("section")
    if (source, heading) != citation or not validate(text, source, heading):
        return {"response": SAFE_FAILURE}
    return {"response": text, "source": source, "heading": heading}


class GuardedLeaveGraph:
    """The entry point checks input before handing it to LangGraph."""

    def __init__(self, graph):
        self._graph = graph

    async def ainvoke(self, state: PolicyState) -> PolicyState:
        question, rejection = check_question(state.get("question"))
        if question is None:
            return {"response": rejection or SAFE_FAILURE}
        route = route_question({"question": question})
        if route == "refusal":
            return {"response": REFUSAL}
        if route == "it_refusal":
            return {"response": IT_REFUSAL}

        # Only the checked question enters the graph, even if extra fields were supplied.
        try:
            with tracing_context(enabled=False):
                result = await self._graph.ainvoke({"question": question})
            response = result.get("response")
            if not isinstance(response, str):
                return {"response": SAFE_FAILURE}

            if route in ("policy", "it"):
                if route == "policy":
                    refusal, citation, validate = POLICY_REFUSAL, policy_section(question), approved_passage
                else:
                    refusal, citation, validate = IT_REFUSAL, it_section(question), approved_it_passage
                if response in (refusal, SAFE_FAILURE):
                    return {"question": question, "response": response}
                source, heading = result.get("source"), result.get("heading")
                if (source, heading) == citation and validate(response, source, heading):
                    return {"question": question, "response": response, "source": source, "heading": heading}
            elif response in (AUTH_REQUIRED, BALANCE_UNAVAILABLE) or re.fullmatch(
                r"Your remaining leave balance is (?:1 day|(?:0|[2-9]|[1-9][0-9]+) days)\.", response,
            ):
                return {"question": question, "response": response}
        except Exception:
            # Return a fixed message without exposing an internal traceback.
            pass
        return {"response": SAFE_FAILURE}


def build_graph(mcp_client: LeaveMCPClient | None = None):
    @cache
    def embeddings():
        return LocalEmbeddings()

    @cache
    def policy_collection():
        # Build the existing in-memory index only if a policy is requested.
        return build_index(embeddings())

    @cache
    def it_collection():
        return build_it_index(embeddings())

    def policy(state: PolicyState) -> dict[str, str]:
        question = state["question"]
        return validated_excerpt(
            retrieve(policy_collection(), question), policy_section(question), approved_passage, POLICY_REFUSAL,
        )

    def it_help(state: PolicyState) -> dict[str, str]:
        question = state["question"]
        return validated_excerpt(
            retrieve_it(it_collection(), question), it_section(question), approved_it_passage, IT_REFUSAL,
        )

    async def personal_balance(state: PolicyState) -> dict[str, str]:
        # The caller supplies an authenticated client separately from graph state.
        if mcp_client is None:
            return {"response": AUTH_REQUIRED}
        try:
            result = await mcp_client.call_tool(LEAVE_TOOL, {})
        except MCPAuthenticationError:
            return {"response": AUTH_REQUIRED}
        except Exception:
            # Never expose transport diagnostics or credentials in a response.
            return {"response": BALANCE_UNAVAILABLE}

        if (
            not isinstance(result, CallToolResult)
            or result.is_error
            or result.result_type != "complete"
            or not isinstance(result.structured_content, dict)
        ):
            return {"response": BALANCE_UNAVAILABLE}
        balance = result.structured_content.get("result")
        if type(balance) is not int or balance < 0:
            return {"response": BALANCE_UNAVAILABLE}
        unit = "day" if balance == 1 else "days"
        return {"response": f"Your remaining leave balance is {balance} {unit}."}

    graph = StateGraph(PolicyState)
    graph.add_node("policy", policy)
    graph.add_node("it_help", it_help)
    graph.add_node("personal_balance", personal_balance)
    graph.add_conditional_edges(START, route_question, {
        "policy": "policy",
        "it": "it_help",
        "it_refusal": END,
        "personal_balance": "personal_balance",
        "refusal": END,
    })
    graph.add_edge("policy", END)
    graph.add_edge("it_help", END)
    graph.add_edge("personal_balance", END)
    return GuardedLeaveGraph(graph.compile())
