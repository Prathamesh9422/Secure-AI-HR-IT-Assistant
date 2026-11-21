"""Local Streamlit interface for the guarded fictional HR assistant."""

import asyncio
import re

from httpx2 import AsyncClient, Response, Timeout
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
import streamlit as st

from src.guardrails import MAX_QUESTION_LENGTH, SAFE_FAILURE
from src.langgraph_leave_demo import (
    LEAVE_TOOL,
    MCP_ENDPOINT,
    MCP_PROTOCOL,
    LoopbackLeaveMCPClient,
    build_graph,
)


TITLE = "Secure AI-Powered HR & IT Assistant"
TOKEN_REJECTED = "That demo token was not accepted."
SIGN_IN_UNAVAILABLE = "I couldn't verify the demo token right now. Check that the local MCP server is running."
HIDDEN_QUESTION = "Question submitted"


async def verify_demo_token(token: str) -> str | None:
    """Check authorization using MCP metadata without reading employee records."""
    if not re.fullmatch(r"[A-Za-z0-9_-]{43}", token):
        return TOKEN_REJECTED

    rejected = False

    async def check_status(response: Response) -> None:
        nonlocal rejected
        rejected = rejected or response.status_code in (401, 403)

    try:
        async with asyncio.timeout(8), AsyncClient(
            headers={"Authorization": f"Bearer {token}"},
            trust_env=False,
            timeout=Timeout(6, connect=2),
            event_hooks={"response": [check_status]},
        ) as http:
            transport = streamable_http_client(MCP_ENDPOINT, http_client=http, terminate_on_close=False)
            async with Client(transport, mode=MCP_PROTOCOL) as client:
                tools = await client.list_tools()
                if [tool.name for tool in tools.tools] == [LEAVE_TOOL]:
                    return None
    except Exception:
        # Library exceptions can contain network details. Show only fixed copy.
        pass
    return TOKEN_REJECTED if rejected else SIGN_IN_UNAVAILABLE


def sign_out() -> None:
    for key in ("demo_token", "demo_token_input", "sign_in_error", "chat_history"):
        st.session_state.pop(key, None)


def sign_in() -> None:
    # The callback runs before Streamlit redraws the form.
    token = st.session_state.pop("demo_token_input", "").strip()
    sign_out()
    try:
        error = asyncio.run(verify_demo_token(token))
    except Exception:
        error = SIGN_IN_UNAVAILABLE
    if error is None:
        st.session_state["demo_token"] = token
    else:
        st.session_state["sign_in_error"] = error


def answer_question(question: str) -> dict[str, str]:
    token = st.session_state.get("demo_token")
    try:
        if token:
            graph = build_graph(LoopbackLeaveMCPClient(token))
        else:
            if "public_graph" not in st.session_state:
                st.session_state["public_graph"] = build_graph()
            graph = st.session_state["public_graph"]
        result = asyncio.run(graph.ainvoke({"question": question}))
        # Only use the checked question returned by the guarded graph.
        turn = {"question": result.get("question", HIDDEN_QUESTION), "response": result["response"]}
        if "source" in result and "heading" in result:
            turn.update(source=result["source"], heading=result["heading"])
        return turn
    except Exception:
        return {"question": HIDDEN_QUESTION, "response": SAFE_FAILURE}


def display_turn(turn: dict[str, str]) -> None:
    with st.chat_message("user"):
        st.text(turn["question"])
    with st.chat_message("assistant"):
        st.text(turn["response"])
        if "source" in turn and "heading" in turn:
            st.text(f"Source: {turn['source']} · {turn['heading']}")


def main() -> None:
    st.set_page_config(page_title=TITLE, layout="centered")
    st.title(TITLE)
    st.caption("Ask about fictional HR policies, password reset, VPN, or Wi-Fi. Sign in to check your own demo leave balance.")

    with st.sidebar:
        st.header("Demo sign-in")
        if "demo_token" in st.session_state:
            st.success("Signed in for this session.")
            st.button("Sign out", on_click=sign_out)
        else:
            with st.form("demo_sign_in", clear_on_submit=True):
                st.text_input("Demo token", type="password", key="demo_token_input")
                st.form_submit_button("Sign in", on_click=sign_in)
            if "sign_in_error" in st.session_state:
                st.error(st.session_state["sign_in_error"])

    history = st.session_state.setdefault("chat_history", [])
    for turn in history:
        display_turn(turn)

    question = st.chat_input("Ask an HR or IT question", max_chars=MAX_QUESTION_LENGTH)
    if question:
        turn = answer_question(question)
        history.append(turn)
        display_turn(turn)


if __name__ == "__main__":
    main()
