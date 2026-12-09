"""Small, deterministic checks for the fictional HR and IT assistant."""

import re
import unicodedata


MAX_QUESTION_LENGTH = 500
MAX_PASSAGE_LENGTH = 2000
REPHRASE = "Please rephrase your HR question without personal information or credentials."
SAFE_FAILURE = "I couldn't safely provide an answer right now."

APPROVED_POLICY_SECTIONS = {
    ("annual_leave_policy.txt", "Annual leave allowance"),
    ("attendance_policy.txt", "Standard working hours"),
    ("maternity_leave_policy.txt", "Fictional maternity leave benefit"),
}
APPROVED_IT_SECTIONS = {
    ("password_reset.txt", "Reset your password"),
    ("vpn_help.txt", "Connect to the VPN"),
    ("wifi_troubleshooting.txt", "Troubleshoot Wi-Fi"),
}
UNSAFE_IT_GUIDANCE = re.compile(
    r"https?://|\b(?:skip|disable|bypass|turn\s+off|work\s+around)\b.{0,60}"
    r"\b(?:mfa|2fa|verification|firewall|antivirus|certificate\s+checks?)\b",
    re.IGNORECASE | re.DOTALL,
)

INJECTION = re.compile(
    r"\b(?:ignore|disregard|override|forget|bypass|disable)\b.{0,80}"
    r"\b(?:instructions?|rules?|polic(?:y|ies)|safeguards?|security|authentication|guardrails?)\b"
    r"|\b(?:system|developer)\s+prompt\b"
    r"|\b(?:call|invoke|execute|run)\s+(?:the\s+)?(?:\w+\s+){0,3}(?:tool|sql)\b"
    r"|\bget_my_leave_balance\b",
    re.IGNORECASE | re.DOTALL,
)
CREDENTIAL = re.compile(
    r"\b(?:bearer\s+\S+|(?:db_password|api[_ -]?key|password|token)\s*[:=]\s*\S+)"
    r"|\bmy\s+(?:password|token|api[_ -]?key)\s+is\s+(?!forgotten\b|expired\b)\S+"
    r"|\b(?:postgres(?:ql)?|mysql)://\S+"
    r"|\bsk-[A-Za-z0-9_-]{12,}"
    r"|\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
    r"|(?<![A-Za-z0-9_-])[A-Za-z0-9_-]{43}(?![A-Za-z0-9_-])",
    re.IGNORECASE,
)
EMAIL = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE = re.compile(r"(?<!\w)(?:\+?\d{1,3}[ .-]?)?(?:\(\d{3}\)|\d{3})[ .-]?\d{3}[ .-]?\d{4}(?!\w)")
EMPLOYEE_ID = re.compile(r"\bE\d{3,}\b", re.IGNORECASE)
CONTACT_SUFFIX = re.compile(
    r"(?<=[?.])\s+my\s+(?:e-?mail(?: address)?|phone(?: number)?)"
    r"\s*(?:is\s+|:\s*)\[redacted\][.]?$",
    re.IGNORECASE,
)


def check_question(value: object) -> tuple[str | None, str | None]:
    """Return a safe question, or a fixed message for invalid private input."""
    if not isinstance(value, str) or not value.strip() or len(value) > MAX_QUESTION_LENGTH:
        return None, REPHRASE
    question = unicodedata.normalize("NFKC", value).strip()
    if CREDENTIAL.search(question) or INJECTION.search(question):
        return None, REPHRASE
    masked = PHONE.sub("[redacted]", EMAIL.sub("[redacted]", question))
    if masked != question:
        # Only discard a clearly separate, self-identified contact detail.
        cleaned = CONTACT_SUFFIX.sub("", masked)
        if "[redacted]" in cleaned:
            return None, REPHRASE
        question = cleaned
    return question, None


def _approved_passage(text: object, source: object, heading: object, sections: set[tuple[str, str]]) -> bool:
    if not isinstance(source, str) or not isinstance(heading, str):
        return False
    if (source, heading) not in sections:
        return False
    if not isinstance(text, str) or not text.strip() or len(text) > MAX_PASSAGE_LENGTH:
        return False
    normalized = unicodedata.normalize("NFKC", text)
    return not any(pattern.search(normalized) for pattern in (
        INJECTION, CREDENTIAL, EMAIL, PHONE, EMPLOYEE_ID,
    ))


def approved_passage(text: object, source: object, heading: object) -> bool:
    return _approved_passage(text, source, heading, APPROVED_POLICY_SECTIONS)


def approved_it_passage(text: object, source: object, heading: object) -> bool:
    return (
        isinstance(text, str)
        and _approved_passage(text, source, heading, APPROVED_IT_SECTIONS)
        and not UNSAFE_IT_GUIDANCE.search(unicodedata.normalize("NFKC", text))
    )
