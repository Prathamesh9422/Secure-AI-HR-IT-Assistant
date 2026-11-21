"""Retrieval for the fictional IT help collection."""

from pathlib import Path
import re

from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

from src.policy_demo import build_collection, find_section, search_section


IT_HELP_DIR = Path(__file__).resolve().parents[1] / "data" / "it_help"
IT_REFUSAL = "I couldn't find a supported answer in the fictional IT help articles."
IT_QUESTIONS = (
    (r"how do i reset my password", "password_reset.txt", "Reset your password"),
    (r"how do i connect to (?:the )?vpn", "vpn_help.txt", "Connect to the VPN"),
    (r"how do i troubleshoot wi[- ]?fi", "wifi_troubleshooting.txt", "Troubleshoot Wi-Fi"),
)
IT_TOPICS = re.compile(r"\b(?:password|vpn|wi[- ]?fi)\b")


def it_section(question: str) -> tuple[str, str] | None:
    return find_section(question, IT_QUESTIONS)


def build_it_index(embeddings: Embeddings) -> Chroma:
    return build_collection(
        embeddings, IT_HELP_DIR, {source for _, source, _ in IT_QUESTIONS}, "fictional_it_help",
    )


def retrieve_it(collection: Chroma, question: str):
    return search_section(collection, question, it_section(question))
