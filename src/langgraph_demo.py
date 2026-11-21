from typing import NotRequired, TypedDict

from langgraph.graph import END, START, StateGraph


QUESTION = "How many annual leave days do full-time employees get?"


class DemoState(TypedDict):
    question: str
    response: NotRequired[str]


def answer_question(state: DemoState) -> dict[str, str]:
    # Return only the part of the state that this node updates.
    if state["question"] == QUESTION:
        return {"response": "Full-time employees receive 18 paid working days of annual leave per calendar year."}
    return {"response": "This demo only answers the sample annual-leave question."}


def build_graph():
    # The two edges form a single path through the graph.
    graph = StateGraph(DemoState)
    graph.add_node("answer_question", answer_question)
    graph.add_edge(START, "answer_question")
    graph.add_edge("answer_question", END)
    return graph.compile()


if __name__ == "__main__":
    result = build_graph().invoke({"question": QUESTION})
    print(result["question"])
    print(result["response"])
