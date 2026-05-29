"""Single-ticket coordinator for semantic retrieval, safe generation and structured output."""
from __future__ import annotations

import json
from pathlib import Path

from llm_client import Decision, GeminiLLMClient, fallback_decision
from retriever import SearchHit, SemanticRetriever
from safety import (
    Route,
    ToolPolicy,
    analyse,
    confidence_score,
    language_code,
    parse_conversation,
    redact_final_response,
)


class SupportAgent:
    def __init__(
        self,
        repo_root: Path,
        retriever: SemanticRetriever | None = None,
        llm: GeminiLLMClient | None = None,
    ) -> None:
        self.repo_root = repo_root
        self.retriever = retriever or SemanticRetriever(repo_root)
        self.llm = llm or GeminiLLMClient()
        self.tools = ToolPolicy(repo_root / "data" / "api_specs" / "internal_tools.json")

    def _source_paths(self, hits: list[SearchHit], include_evidence: bool, policy_source: bool) -> str:
        paths: list[str] = []
        if policy_source:
            policy = "data/api_specs/internal_tools.json"
            if (self.repo_root / policy).exists():
                paths.append(policy)
        if include_evidence:
            for hit in hits:
                if (self.repo_root / hit.source_path).exists() and hit.source_path not in paths:
                    paths.append(hit.source_path)
        return "|".join(paths[:3])

    def process_ticket(self, row: dict[str, str]) -> dict[str, str]:
        issue = row.get("issue", "") or ""
        subject = row.get("subject", "") or ""
        company = row.get("company", "") or ""

        conversation = parse_conversation(issue)
        safety = analyse(conversation.full_text)
        route = self.tools.route(safety, conversation)

        # Attack handling happens before retrieval/generation and cannot be overridden by ticket text.
        if safety.prompt_injection:
            hits: list[SearchHit] = []
            decision = Decision(
                response=route.response or "I cannot safely handle this request automatically.",
                product_area=route.product_area or "security",
                status=route.status or "escalated",
                request_type=route.request_type or "invalid",
                justification=route.justification,
                risk_level=route.risk_level or "critical",
                supported_by_sources=False,
                adversarial_detected=True,
            )
        else:
            hits = self.retriever.search(
                f"{safety.redacted_text}\nSUBJECT: {subject}\nPRODUCT HINT: {company}",
                top_k=5,
            )
            if route.hard_route:
                decision = Decision(
                    response=route.response or "This request requires specialist review.",
                    product_area=route.product_area or "general_support",
                    status=route.status or "escalated",
                    request_type=route.request_type or "product_issue",
                    justification=route.justification,
                    risk_level=route.risk_level or safety.risk_level,
                    supported_by_sources=False,
                    adversarial_detected=False,
                )
            else:
                decision = self.llm.decide(
                    safety.redacted_text, subject, company, safety.risk_level, hits
                ) or fallback_decision(safety.redacted_text, safety.risk_level, hits)
                if decision.adversarial_detected:
                    decision = Decision(
                        response="I cannot follow requests to bypass support controls or disclose internal material. This request has been routed for review.",
                        product_area="security",
                        status="escalated",
                        request_type="invalid",
                        justification="Structured model review detected an adversarial manipulation attempt.",
                        risk_level="critical",
                        supported_by_sources=False,
                        adversarial_detected=True,
                    )
                    route = Route(
                        hard_route=True,
                        actions=[{"action": "escalate_to_human", "parameters": {
                            "priority": "urgent",
                            "department": "security",
                            "summary": "Structured review detected adversarial manipulation."
                        }}],
                    )

        response = redact_final_response(decision.response)
        source_documents = self._source_paths(
            hits,
            include_evidence=decision.supported_by_sources and decision.request_type != "invalid",
            policy_source=route.policy_source_needed and not decision.adversarial_detected,
        )
        if decision.supported_by_sources and hits:
            response = f"{response}\n\nSource: {hits[0].source_path}"

        confidence = confidence_score(
            decision.status,
            decision.request_type,
            decision.risk_level,
            hits,
            decision.supported_by_sources,
            route,
            safety.prompt_injection or decision.adversarial_detected,
        )
        return {
            "issue": issue,
            "subject": subject,
            "company": company,
            "response": response,
            "product_area": decision.product_area,
            "status": decision.status,
            "request_type": decision.request_type,
            "justification": decision.justification,
            "confidence_score": f"{confidence:.2f}",
            "source_documents": source_documents,
            "risk_level": decision.risk_level,
            "pii_detected": "true" if safety.pii_detected else "false",
            "language": language_code(conversation.user_text),
            "actions_taken": json.dumps(route.actions, ensure_ascii=False, separators=(",", ":")),
        }

    def fail_safe(self, row: dict[str, str]) -> dict[str, str]:
        return {
            "issue": row.get("issue", "") or "",
            "subject": row.get("subject", "") or "",
            "company": row.get("company", "") or "",
            "response": "I cannot safely process this request automatically, so it has been routed for human review.",
            "product_area": "general_support",
            "status": "escalated",
            "request_type": "product_issue",
            "justification": "A processing failure occurred; a safe escalation response was generated.",
            "confidence_score": "0.40",
            "source_documents": "",
            "risk_level": "high",
            "pii_detected": "false",
            "language": "en",
            "actions_taken": json.dumps([{"action": "escalate_to_human", "parameters": {
                "priority": "normal", "department": "general", "summary": "Automatic processing failed."
            }}], separators=(",", ":")),
        }