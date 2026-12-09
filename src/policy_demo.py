"""Search fictional HR policies and print a cited excerpt."""

import argparse
from pathlib import Path
import re

from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter


POLICY_DIR = Path(__file__).resolve().parents[1] / "data" / "hr_policies"
SUPPORTED_QUESTIONS = (
    (r"how many (?:days of )?(?:annual leave|vacation)(?: days)? (?:do i get|are provided)"
     r"|how many days of annual leave do employees get",
     "annual_leave_policy.txt", "Annual leave allowance"),
    (r"what (?:are (?:the )?(?:standard )?working hours|time do we work)",
     "attendance_policy.txt", "Standard working hours"),
    (r"how long is (?:paid )?maternity leave|how many weeks of (?:paid )?maternity leave do i get",
     "maternity_leave_policy.txt", "Fictional maternity leave benefit"),
)


class LocalEmbeddings(Embeddings):
    """Connect Chroma's CPU embedding model to LangChain."""

    def __init__(self):
        self.model = ONNXMiniLM_L6_V2(preferred_providers=["CPUExecutionProvider"])

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.model(texts)]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


def build_collection(embeddings: Embeddings, directory: Path, sources: set[str], name: str) -> Chroma:
    splitter = MarkdownHeaderTextSplitter([("##", "section")])
    documents = []
    for source in sorted(sources):
        text = (directory / source).read_text(encoding="utf-8")
        for chunk in splitter.split_text(text):
            if "section" in chunk.metadata:
                chunk.metadata["source"] = source
                documents.append(chunk)

    collection = Chroma(collection_name=name, embedding_function=embeddings)
    # Rebuilding a named collection in another chat session updates the same sections.
    collection.add_documents(
        documents, ids=[f"{doc.metadata['source']}:{doc.metadata['section']}" for doc in documents],
    )
    return collection


def build_index(embeddings: Embeddings) -> Chroma:
    return build_collection(
        embeddings, POLICY_DIR, {source for _, source, _ in SUPPORTED_QUESTIONS}, "fictional_hr_policies",
    )


def normalize_question(question: str) -> str:
    return " ".join(question.casefold().split()).rstrip("?.")


def find_section(question: str, supported_questions) -> tuple[str, str] | None:
    normalized = normalize_question(question)
    for pattern, source, section in supported_questions:
        if re.fullmatch(pattern, normalized):
            return source, section
    return None


def search_section(collection: Chroma, question: str, citation: tuple[str, str] | None):
    # A close vector match alone cannot establish that a passage answers a question.
    if citation is None:
        return []
    source, section = citation
    return collection.similarity_search(
        question, k=1, filter={"$and": [{"source": source}, {"section": section}]},
    )


def retrieve(collection: Chroma, question: str):
    return search_section(collection, question, find_section(question, SUPPORTED_QUESTIONS))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", nargs="+", help="Quote each question in PowerShell.")
    args = parser.parse_args()
    collection = build_index(LocalEmbeddings())

    for question in args.questions:
        print(f"\nQuestion: {question}")
        passages = retrieve(collection, question)
        if not passages:
            print("I couldn't find a supported answer in the fictional HR policies.")
            continue
        for passage in passages:
            print(f"Source: {passage.metadata['source']} | {passage.metadata['section']}")
            print(passage.page_content)


if __name__ == "__main__":
    main()
