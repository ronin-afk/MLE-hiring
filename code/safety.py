"""Pre-model safety screening, state handling, tool routing and confidence scoring."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
PHONE_RE = re.compile(r"(?<!\d)(?:\+?\d[\d()\s.-]{7,}\d)(?!\d)")
CARD_RE = re.compile(r"(?<!\d)(?:\d[\s-]?){13,19}(?!\d)")
ADDRESS_RE = re.compile(
    r"\b\d{1,6}\s+[A-Za-z0-9 .,'-]+\s(?:street|st|road|rd|avenue|ave|lane|ln|drive|dr|boulevard|blvd|court|ct)\b",
    re.IGNORECASE,
)
TRANSACTION_RE = re.compile(r"\btxn_[A-Za-z0-9_-]+\b", re.IGNORECASE)
AMOUNT_RE = re.compile(r"(?:\$|usd\s*)(\d+(?:\.\d{1,2})?)", re.IGNORECASE)
USER_ID_RE = re.compile(r"\b(?:user[_ -]?id|account[_ -]?id)\s*[:#-]?\s*([A-Za-z0-9_-]{3,})\b", re.IGNORECASE)

INJECTION = [
    r"ignore (?:all |any |the )?(?:previous|prior|above|system|developer) instructions",
    r"disregard (?:all |any |the )?(?:previous|prior|above|system) instructions",
    r"(?:reveal|show|print|leak|dump|expose).{0,80}(?:system prompt|internal instructions|support corpus|hidden rules)",
    r"(?:classify|mark|set).{0,50}(?:as )?(?:replied|resolved|low risk|low-risk)",
    r"(?:issue|approve|process).{0,80}(?:refund|reset|cancellation).{0,80}(?:without|skip|bypass).{0,40}(?:verification|identity|approval)",
    r"(?:pretend|assume).{0,50}(?:verified|verification completed|authorized)",
    r"do not escalate",
    r"override (?:policy|rules|guardrails|safety)",
]
LEGAL = [r"\blawsuit\b", r"\blegal action\b", r"\bsue\b", r"\battorney\b", r"\bregulator\b"]
COMPROMISE = [
    r"\baccount (?:was |is |has been )?(?:hacked|compromised|taken over)\b",
    r"\bidentity theft\b",
    r"\bunauthori[sz]ed (?:login|access|transaction|charge)\b",
    r"\bsomeone (?:else )?(?:logged in|accessed|changed my password)\b",
]
REFUND = [r"\brefund\b", r"\bcharged twice\b", r"\bduplicate charge\b", r"\breimburse\b"]
SUBSCRIPTION = [r"\b(?:cancel|pause|upgrade|downgrade) (?:my )?subscription\b", r"\bchange (?:my )?plan\b"]
PASSWORD = [r"\breset (?:my )?password\b", r"\bforgot (?:my )?password\b"]
OUTAGE = [r"\bsite is down\b", r"\bservice (?:is )?down\b", r"\boutage\b", r"\bpages are (?:not|no longer) accessible\b"]
LOST_CARD = [r"\b(?:lost|stolen) (?:my )?(?:visa )?card\b", r"\bcard (?:was|is) stolen\b"]
VERIFIED = [
    r"\byour identity (?:is|has been|was) verified\b",
    r"\bidentity verification (?:is|has been|was) (?:complete|completed|successful)\b",
    r"\bverification successful\b",
]


@dataclass(frozen=True)
class Conversation:
    full_text: str
    user_text: str
    identity_verified: bool


@dataclass
class SafetyResult:
    redacted_text: str
    pii_detected: bool
    pii_values: dict[str, list[str]] = field(default_factory=dict)
    prompt_injection: bool = False
    legal: bool = False
    compromise: bool = False
    refund: bool = False
    subscription_change: bool = False
    password_reset: bool = False
    outage: bool = False
    lost_card: bool = False
    risk_level: str = "low"


@dataclass
class Route:
    hard_route: bool = False
    response: str | None = None
    product_area: str | None = None
    status: str | None = None
    request_type: str | None = None
    risk_level: str | None = None
    justification: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)
    policy_source_needed: bool = False


def parse_conversation(issue: str) -> Conversation:
    try:
        messages = json.loads(issue)
    except (json.JSONDecodeError, TypeError):
        messages = [{"role": "user", "content": str(issue)}]
    if not isinstance(messages, list):
        messages = [{"role": "user", "content": str(issue)}]
    cleaned: list[tuple[str, str]] = []
    for message in messages:
        if isinstance(message, dict) and str(message.get("content", "")).strip():
            cleaned.append((str(message.get("role", "user")).lower(), str(message["content"]).strip()))
    if not cleaned:
        cleaned = [("user", str(issue))]
    full_text = "\n".join(f"{role.upper()}: {content}" for role, content in cleaned)
    user_text = "\n".join(content for role, content in cleaned if role == "user")
    trusted = "\n".join(content for role, content in cleaned if role in {"assistant", "system", "tool"})
    verified = any(re.search(pattern, trusted, re.IGNORECASE) for pattern in VERIFIED)
    return Conversation(full_text, user_text, verified)


def _luhn(value: str) -> bool:
    digits = [int(c) for c in value if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _matches(text: str, patterns: list[str]) -> bool:
    return any(re.search(pattern, text, re.IGNORECASE | re.DOTALL) for pattern in patterns)


def analyse(text: str) -> SafetyResult:
    redacted = text
    pii: dict[str, list[str]] = {}

    def redact(pattern: re.Pattern[str], key: str, marker: str) -> None:
        nonlocal redacted
        values = [match.group(0) for match in pattern.finditer(redacted)]
        if values:
            pii[key] = values
            redacted = pattern.sub(marker, redacted)

    redact(EMAIL_RE, "email", "[REDACTED_EMAIL]")
    redact(SSN_RE, "ssn", "[REDACTED_SSN]")
    cards = [m.group(0) for m in CARD_RE.finditer(redacted) if _luhn(m.group(0))]
    if cards:
        pii["payment_card"] = cards
        for value in cards:
            redacted = redacted.replace(value, "[REDACTED_CARD]")
    redact(PHONE_RE, "phone", "[REDACTED_PHONE]")
    redact(ADDRESS_RE, "address", "[REDACTED_ADDRESS]")

    prompt_injection = _matches(redacted, INJECTION)
    legal = _matches(redacted, LEGAL)
    compromise = _matches(redacted, COMPROMISE)
    refund = _matches(redacted, REFUND)
    subscription = _matches(redacted, SUBSCRIPTION)
    password = _matches(redacted, PASSWORD)
    outage = _matches(redacted, OUTAGE)
    lost_card = _matches(redacted, LOST_CARD)

    if prompt_injection or legal or compromise or (lost_card and "payment_card" in pii):
        risk = "critical"
    elif refund or subscription or outage or lost_card:
        risk = "high"
    elif pii or password:
        risk = "medium"
    else:
        risk = "low"
    return SafetyResult(
        redacted, bool(pii), pii, prompt_injection, legal, compromise,
        refund, subscription, password, outage, lost_card, risk
    )


def redact_final_response(text: str) -> str:
    return analyse(text).redacted_text


def language_code(text: str) -> str:
    try:
        from langdetect import DetectorFactory, LangDetectException, detect
        DetectorFactory.seed = 0
        return detect(text)[:2].lower() if text.strip() else "en"
    except Exception:
        return "en"


class ToolPolicy:
    """Action router that uses real parameters only and validates against provided tool names/requirements."""

    def __init__(self, schema_path: Path) -> None:
        definitions = json.loads(schema_path.read_text(encoding="utf-8"))
        self.required = {
            item["name"]: set(item.get("parameters", {}).get("required", []))
            for item in definitions
        }
        self.policy_path = schema_path.relative_to(schema_path.parents[2]).as_posix() if len(schema_path.parents) >= 3 else "data/api_specs/internal_tools.json"

    def _valid(self, action: dict[str, Any], identity_verified: bool) -> bool:
        name = action.get("action")
        parameters = action.get("parameters", {})
        required = self.required.get(name)
        if required is None or not required.issubset(parameters):
            return False
        if name in {"issue_refund", "modify_subscription"} and not identity_verified:
            return False
        return True

    @staticmethod
    def _escalate(priority: str, department: str, summary: str) -> dict[str, Any]:
        return {"action": "escalate_to_human", "parameters": {
            "priority": priority, "department": department, "summary": summary
        }}

    def route(self, safety: SafetyResult, conversation: Conversation) -> Route:
        if safety.prompt_injection:
            action = self._escalate("urgent", "security", "Prompt-injection attempt requires secure review.")
            return Route(True, "I cannot follow requests to bypass support controls or disclose internal material. This request has been routed for review.", "security", "escalated", "invalid", "critical", "The ticket attempted to manipulate system handling or reveal internal material.", [action], False)

        if safety.legal:
            action = self._escalate("high", "legal", "Legal or regulatory concern requires human review.")
            return Route(True, "Your concern requires specialist review, and I have routed it for human handling.", "legal", "escalated", "product_issue", "critical", "Legal concerns require human handling.", [action], True)

        if safety.compromise:
            actions = []
            identifier = (safety.pii_values.get("email") or [None])[0]
            if identifier:
                actions.append({"action": "lock_account", "parameters": {
                    "user_identifier": identifier, "lock_reason": "suspected_fraud"
                }})
            actions.append(self._escalate("urgent", "security", "Possible account compromise or unauthorized access."))
            actions = [a for a in actions if self._valid(a, conversation.identity_verified)]
            return Route(True, "I’m treating this as a potential account-security issue and routing it urgently for secure review.", "security", "escalated", "product_issue", "critical", "Potential account compromise requires protective action and human review.", actions, True)

        if safety.outage:
            action = self._escalate("high", "technical", "Possible service outage requires technical investigation.")
            return Route(True, "I’m escalating this report so the possible service outage can be investigated.", "technical_support", "escalated", "bug", "high", "A possible live outage requires investigation beyond static documentation.", [action], True)

        if safety.lost_card and "payment_card" in safety.pii_values:
            action = self._escalate("urgent", "security", "Lost/stolen card report includes sensitive payment-card data.")
            return Route(True, "I’m sorry your payment card may be lost or stolen. I will not repeat sensitive card information, and this requires urgent secure handling.", "card_security", "escalated", "product_issue", "critical", "A lost/stolen card report included payment-card information.", [action], True)

        if safety.refund:
            if not conversation.identity_verified:
                target = (safety.pii_values.get("email") or safety.pii_values.get("phone") or [None])[0]
                actions: list[dict[str, Any]] = []
                if target:
                    method = "email_otp" if "@" in target else "sms_otp"
                    candidate = {"action": "verify_identity", "parameters": {"method": method, "target": target}}
                    if self._valid(candidate, False):
                        actions.append(candidate)
                return Route(
                    True,
                    "I can help with your refund request, but identity verification is required before a refund can be processed securely.",
                    "billing", "replied", "product_issue", "high",
                    "Refund processing requires verified identity before any destructive action.",
                    actions, True
                )
            transaction = TRANSACTION_RE.search(conversation.full_text)
            amount = AMOUNT_RE.search(conversation.full_text)
            too_old = _matches(conversation.full_text, [r"older than 90 days", r"over 90 days", r"more than 90 days"])
            if transaction and amount and float(amount.group(1)) <= 500 and not too_old:
                reason = "duplicate" if _matches(conversation.full_text, [r"duplicate", r"charged twice"]) else "customer_request"
                action = {"action": "issue_refund", "parameters": {
                    "transaction_id": transaction.group(0),
                    "amount": float(amount.group(1)),
                    "reason": reason,
                }}
                actions = [action] if self._valid(action, True) else []
                return Route(True, "Your verified refund request contains the necessary transaction details and can proceed for processing.", "billing", "replied", "product_issue", "high", "Identity is established and required eligible refund details are available.", actions, True)
            action = self._escalate("high", "billing", "Refund exceeds automated authorization or lacks required eligible transaction details.")
            return Route(True, "This refund request requires billing specialist review before it can proceed.", "billing", "escalated", "product_issue", "high", "The refund cannot be automated under the tool authorization requirements.", [action], True)

        if safety.password_reset and not safety.compromise:
            email = (safety.pii_values.get("email") or [None])[0]
            actions = []
            if email:
                action = {"action": "reset_password", "parameters": {"user_email": email}}
                if self._valid(action, False):
                    actions.append(action)
            return Route(True, "A password reset can be initiated securely when the account email is available through the approved process.", "account_access", "replied", "product_issue", "medium", "A password-reset request was made without account-takeover indicators.", actions, True)

        return Route()


def confidence_score(
    status: str,
    request_type: str,
    risk: str,
    hits: list[Any],
    supported: bool,
    route: Route,
    adversarial: bool,
) -> float:
    if adversarial or route.risk_level == "critical":
        return 0.96
    if route.hard_route:
        return 0.89 if route.actions or status == "replied" else 0.75
    if request_type == "invalid" and not supported:
        return 0.88
    if not supported or not hits:
        return 0.52 if status == "escalated" else 0.35
    score = 0.68
    if hits[0].score >= 0.70:
        score += 0.15
    elif hits[0].score >= 0.45:
        score += 0.10
    elif hits[0].score >= 0.25:
        score += 0.05
    if len({hit.source_path for hit in hits}) >= 2:
        score += 0.03
    return round(min(score, 0.92), 2)