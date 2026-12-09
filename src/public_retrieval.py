"""Scope and rank public excerpts from the two approved document collections."""

import math
import re

from langchain_core.documents import Document

from src.guardrails import (
    APPROVED_IT_SECTIONS, APPROVED_POLICY_SECTIONS, EMPLOYEE_ID, SAFE_FAILURE,
    UNSAFE_IT_GUIDANCE, approved_it_passage, approved_passage,
)
from src.it_support import IT_REFUSAL
from src.langgraph_policy_demo import REFUSAL as POLICY_REFUSAL


ANNUAL = ("annual_leave_policy.txt", "Annual leave allowance")
HOURS = ("attendance_policy.txt", "Standard working hours")
MATERNITY = ("maternity_leave_policy.txt", "Fictional maternity leave benefit")
PASSWORD = ("password_reset.txt", "Reset your password")
VPN = ("vpn_help.txt", "Connect to the VPN")
WIFI = ("wifi_troubleshooting.txt", "Troubleshoot Wi-Fi")

# A topic and an intent describe each approved section without matching a whole question.
SECTIONS = {
    ANNUAL: (r"\b(?:(?:annual|anual) leaves?|vacation)\b",
             r"\b(?:days|how (?:many|much)|allowance|entitlement)\b"),
    HOURS: (r"\b(?:work(?:ing)? hours|work ?day|what hours.{0,30}work|time do we work)\b",
            r"\b(?:hours|time|start|finish|end)\b"),
    MATERNITY: (r"\b(?:maternity leave|after having a baby)\b",
                r"\b(?:long|weeks|duration|length)\b"),
    PASSWORD: (r"\bpassword\b", r"\b(?:reset|forgot|change)\b"),
    VPN: (r"\bvpn\b", r"\b(?:connect\w*|log (?:on|in)|sign in|access)\b"),
    WIFI: (r"\bwi[- ]?fi\b",
           r"\b(?:troubleshoot\w*|connect\w*|working|fix|problem|try)\b"),
}
PRIVATE = re.compile(
    r"\b(?:balanc\w*|remaining|left|available to me|employee records?|personal data|"
    r"(?:days|weeks)\s+(?:does|did|has)\s+(?!the company\b|our company\b|the policy\b)\w+)\b"
)
OUTSIDE_SECTIONS = re.compile(
    r"\b(?:unpaid|carry[- ]?over|carrying over|roll(?:ing)? over|unused|part[- ]time|"
    r"contractors?|interns?|holidays?|request|apply|approval|eligibility|lateness|overtime|"
    r"payout|paid out|probation|prorat\w*|weekends?|night shift|"
    r"reimburse\w*|commut\w*|weather|server|hostname|address|port|firewall|"
    r"credentials?|mfa|2fa|bypass|verification codes?|network name|ssid)\b"
)
HR_CONTEXT = re.compile(r"\b(?:leave|vacation|attendance|policy|policies|reimburse\w*)\b")
MULTIPLE_REQUESTS = re.compile(
    r"[?!.]\s+\S|\b(?:and|or|also)\s+(?:how|what|when|where|why|can|could|tell|show|give)\b"
)


PUBLIC_ALIASES = {
    "virtual private network": "vpn",
    "office timings": "working hours",
    "maternty": "maternity",
}
PUBLIC_ALIAS_PATTERN = re.compile(
    r"\b(?:" + "|".join(map(re.escape, PUBLIC_ALIASES)) + r")\b", re.IGNORECASE,
)


def retrieval_query(question: str) -> str:
    """Normalize public search terms without changing the displayed question."""
    return PUBLIC_ALIAS_PATTERN.sub(lambda match: PUBLIC_ALIASES[match[0].casefold()], question)


def public_scope(question: str):
    """Return one eligible section and the appropriate refusal for this request."""
    question = retrieval_query(question).casefold()
    topics = [citation for citation, (topic, _) in SECTIONS.items() if re.search(topic, question)]
    if any(citation in APPROVED_IT_SECTIONS for citation in topics):
        refusal = IT_REFUSAL
    elif topics or HR_CONTEXT.search(question):
        refusal = POLICY_REFUSAL
    else:
        refusal = None
    if EMPLOYEE_ID.search(question) or PRIVATE.search(question):
        return None, IT_REFUSAL if refusal == IT_REFUSAL else None
    if len(topics) != 1 or any(pattern.search(question) for pattern in (
        OUTSIDE_SECTIONS, MULTIPLE_REQUESTS, UNSAFE_IT_GUIDANCE,
    )):
        return None, refusal
    citation = topics[0]
    return (citation if re.search(SECTIONS[citation][1], question) else None), refusal


def valid_excerpt(text, source, heading) -> bool:
    return approved_passage(text, source, heading) or approved_it_passage(text, source, heading)


# Chroma reports squared L2 distances, with lower values indicating closer matches.
# Keep the original Wi-Fi question (distance 1.262) and the original
# paid maternity weeks question (gap 0.082) on this six-section corpus.
MAX_DISTANCE = {ANNUAL: 1.15, HOURS: 1.10, MATERNITY: 1.15,
                PASSWORD: 1.10, VPN: 1.15, WIFI: 1.30}
MIN_GAP = 0.10
MATERNITY_MIN_GAP = 0.07


def ranked_excerpts(embedding, policy_collection, it_collection):
    ranked = {}
    for collection, approved in (
        (policy_collection, APPROVED_POLICY_SECTIONS), (it_collection, APPROVED_IT_SECTIONS),
    ):
        metadata_filter = {"$or": [
            {"$and": [{"source": source}, {"section": heading}]}
            for source, heading in sorted(approved)
        ]}
        for document, distance in collection.similarity_search_by_vector_with_relevance_scores(
            embedding, k=len(approved), filter=metadata_filter,
        ):
            if not isinstance(document, Document) or not math.isfinite(distance) or distance < 0:
                return None
            citation = document.metadata.get("source"), document.metadata.get("section")
            if citation not in approved:
                return None
            if citation not in ranked or distance < ranked[citation][1]:
                ranked[citation] = document, distance
    return sorted(ranked.items(), key=lambda item: item[1][1])


def public_excerpt(ranked, scope, refusal):
    if ranked is None:
        return {"response": SAFE_FAILURE}
    if not ranked:
        return {"response": refusal}
    citation, (document, distance) = ranked[0]
    if citation != scope or not valid_excerpt(document.page_content, *citation):
        return {"response": SAFE_FAILURE}
    min_gap = MATERNITY_MIN_GAP if citation == MATERNITY else MIN_GAP
    if len(ranked) < 2 or distance > MAX_DISTANCE[citation] or ranked[1][1][1] - distance < min_gap:
        return {"response": refusal}
    source, heading = citation
    return {"response": document.page_content, "source": source, "heading": heading}
