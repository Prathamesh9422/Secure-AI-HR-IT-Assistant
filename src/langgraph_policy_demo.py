"""Answer fictional HR policy questions with a one-node LangGraph."""

import argparse
from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph

from src.policy_demo import LocalEmbeddings, build_index, retrieve


REFUSAL = "I couldn't find a supported answer in the fictional HR policies."


class PolicyState(TypedDict):
    question: str
    response: NotRequired[str]
    source: NotRequired[str]
    heading: NotRequired[str]


def build_graph():
    # Build one index that all questions in this run can share.
    collection = build_index(LocalEmbeddings())

    def retrieve_policy(state: PolicyState) -> dict[str, str]:
        passages = retrieve(collection, state["question"])
        if not passages:
            return {"response": REFUSAL}

        passage = passages[0]
        return {
            "response": passage.page_content,
            "source": passage.metadata["source"],
            "heading": passage.metadata["section"],
        }

    graph = StateGraph(PolicyState)
    graph.add_node("retrieve_policy", retrieve_policy)
    graph.add_edge(START, "retrieve_policy")
    graph.add_edge("retrieve_policy", END)
    return graph.compile()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", nargs="+", help="Quote each question in PowerShell.")
    graph_questions = parser.parse_args().questions
    graph = build_graph()

    for question in graph_questions:
        result = graph.invoke({"question": question})
        print(f"\nQuestion: {question}")
        if "source" in result:
            print(f"Source: {result['source']} | {result['heading']}")
        print(result["response"])


if __name__ == "__main__":
    main()
