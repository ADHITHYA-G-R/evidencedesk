"""Grounded question answering and post-generation citation/claim verification."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from app.core.config import settings
from app.services.access import Principal
from app.services.embeddings import EmbeddingProvider, build_embedding_provider
from app.services.extraction import BlockContentType, SectionInfo, SourceLocator
from app.services.llm import (
    LLMModelIdentity,
    LLMProvider,
    LLMUnavailableError,
    LLMUsage,
    PromptEvidenceItem,
    RawGroundedLLMResponse,
    build_llm_provider,
)
from app.services.retrieval import (
    RetrievalMode,
    RetrievedEvidence,
    retrieve_evidence,
)

_WHITESPACE_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_ANCHOR_RE = re.compile(r"\b\d+(?:[.,:/-]\d+)*\b|\b[A-Z]{2,}(?:-\d+)+\b")
_WORD_RE = re.compile(r"[a-z0-9]+")

_CLAIM_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "has",
        "have",
        "in",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "their",
        "this",
        "to",
        "was",
        "were",
        "with",
    }
)
_NEGATION_OR_DEFERRAL_CUES = (
    "no policy change",
    "not approved",
    "deferred",
    "not reimbursable",
    "cannot be",
    "never",
    "n/a",
    "unless",
    "only when",
)

VERIFICATION_LIMITATIONS = (
    "Automated verification validates evidence ID membership, verbatim quote "
    "substring presence, numeric/code anchors and basic negation/deferral cues. "
    "It does not perform full semantic entailment or legal-logic verification; "
    "review cited source passages directly for critical findings."
)


@dataclass(frozen=True, slots=True)
class VerifiedCitation:
    evidence_id: str
    chunk_id: str
    document_id: str
    filename: str
    block_index: int
    char_start: int
    char_end: int
    locator: SourceLocator
    section: SectionInfo | None
    content_type: BlockContentType
    excerpt: str
    retrieval_channels: tuple[str, ...]
    lexical_score: float | None
    semantic_score: float | None
    rrf_score: float


@dataclass(frozen=True, slots=True)
class VerifiedQuoteCheck:
    evidence_id: str
    quote: str
    status: str  # "exact_match" | "normalized_whitespace_match" | "invalid_evidence_id" | "unverified_not_found"
    verified: bool
    char_start: int | None = None
    char_end: int | None = None


@dataclass(frozen=True, slots=True)
class ClaimVerification:
    claim_text: str
    supported: bool
    matched_evidence_ids: tuple[str, ...]
    unmatched_anchors: tuple[str, ...]
    warning: str | None = None


@dataclass(frozen=True, slots=True)
class GroundedQAResult:
    question: str
    answer: str
    answer_status: str
    uncertainty_or_gaps: str | None
    retrieval_mode: RetrievalMode
    scoped_document_ids: tuple[str, ...]
    excluded_legacy_document_ids: tuple[str, ...]
    citations: tuple[VerifiedCitation, ...]
    quote_checks: tuple[VerifiedQuoteCheck, ...]
    claim_checks: tuple[ClaimVerification, ...]
    rejected_evidence_ids: tuple[str, ...]
    verification_passed: bool
    verification_limitations: str
    warnings: tuple[str, ...]
    llm_identity: LLMModelIdentity | None
    llm_usage: dict[str, Any] | None = None


def _usage_dict(provider: object) -> dict[str, Any] | None:
    """Token metadata the provider recorded for its last call (no prompts or document text)."""
    usage = getattr(provider, "last_usage", None)
    return usage.as_dict() if isinstance(usage, LLMUsage) else None


def _normalize_ws(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _verify_quotes(
    raw: RawGroundedLLMResponse,
    evidence_by_id: dict[str, RetrievedEvidence],
) -> tuple[tuple[VerifiedQuoteCheck, ...], list[str]]:
    checks: list[VerifiedQuoteCheck] = []
    warnings: list[str] = []
    for item in raw.supporting_quotes:
        target = evidence_by_id.get(item.evidence_id)
        if target is None:
            checks.append(
                VerifiedQuoteCheck(
                    evidence_id=item.evidence_id,
                    quote=item.quote,
                    status="invalid_evidence_id",
                    verified=False,
                )
            )
            warnings.append(
                f"Supporting quote referenced unknown evidence ID '{item.evidence_id}'."
            )
            continue

        pos = target.text.find(item.quote) if item.quote else -1
        if pos >= 0:
            checks.append(
                VerifiedQuoteCheck(
                    evidence_id=item.evidence_id,
                    quote=item.quote,
                    status="exact_match",
                    verified=True,
                    char_start=target.char_start + pos,
                    char_end=target.char_start + pos + len(item.quote),
                )
            )
            continue

        norm_quote = _normalize_ws(item.quote)
        if norm_quote and norm_quote in _normalize_ws(target.text):
            checks.append(
                VerifiedQuoteCheck(
                    evidence_id=item.evidence_id,
                    quote=item.quote,
                    status="normalized_whitespace_match",
                    verified=True,
                )
            )
            continue

        checks.append(
            VerifiedQuoteCheck(
                evidence_id=item.evidence_id,
                quote=item.quote,
                status="unverified_not_found",
                verified=False,
            )
        )
        warnings.append(
            f"Quoted text for {item.evidence_id} was not found verbatim in that passage."
        )
    return tuple(checks), warnings


def _verify_claims(
    answer: str,
    answer_status: str,
    cited_evidences: Sequence[tuple[str, RetrievedEvidence]],
) -> tuple[tuple[ClaimVerification, ...], list[str]]:
    if answer_status == "insufficient_evidence":
        return (), []

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer) if s.strip()]
    if not sentences:
        return (), []

    claims: list[ClaimVerification] = []
    warnings: list[str] = []
    ev_lower = [(eid, ev.text.lower()) for eid, ev in cited_evidences]
    ev_raw = [(eid, ev.text) for eid, ev in cited_evidences]
    ev_words = {
        eid: {w for w in _WORD_RE.findall(txt) if w not in _CLAIM_STOPWORDS and len(w) >= 3}
        for eid, txt in ev_lower
    }

    for sentence in sentences:
        anchors = tuple(dict.fromkeys(_ANCHOR_RE.findall(sentence)))
        unmatched = tuple(
            anchor
            for anchor in anchors
            if not any(anchor in raw_txt for _, raw_txt in ev_raw)
        )

        claim_words = {
            w
            for w in _WORD_RE.findall(sentence.lower())
            if w not in _CLAIM_STOPWORDS and len(w) >= 3
        }
        matched_ids: list[str] = []
        for eid, words in ev_words.items():
            if not claim_words or len(claim_words & words) >= max(1, min(2, len(claim_words))):
                matched_ids.append(eid)

        # Check polarity / deferral caution: if cited evidence explicitly carries a
        # negation/deferral cue while the claim lacks negation or deferral phrasing.
        claim_lower = sentence.lower()
        polarity_warning: str | None = None
        evidence_has_negation = any(
            any(cue in txt for cue in _NEGATION_OR_DEFERRAL_CUES)
            for _, txt in ev_lower
        )
        claim_acknowledges_negation = any(
            token in claim_lower
            for token in (
                "no",
                "not",
                "never",
                "deferred",
                "unless",
                "only when",
                "n/a",
                "unavailable",
                "unapproved",
                "without",
                "cannot",
                "preliminary",
            )
        )
        if evidence_has_negation and not claim_acknowledges_negation:
            polarity_warning = (
                "Cited evidence contains negation, exception or deferral phrasing "
                "that may qualify this claim."
            )

        supported = bool(matched_ids) and not unmatched
        if unmatched:
            warnings.append(
                f"Answer claim contains anchor(s) {list(unmatched)} not found in cited evidence."
            )
        if not matched_ids and claim_words:
            warnings.append(
                "An answer sentence had insufficient lexical overlap with cited evidence."
            )
        if polarity_warning:
            warnings.append(polarity_warning)

        claims.append(
            ClaimVerification(
                claim_text=sentence,
                supported=supported,
                matched_evidence_ids=tuple(matched_ids),
                unmatched_anchors=unmatched,
                warning=polarity_warning,
            )
        )

    return tuple(claims), warnings


def _to_citation(evidence_id: str, ev: RetrievedEvidence) -> VerifiedCitation:
    return VerifiedCitation(
        evidence_id=evidence_id,
        chunk_id=ev.chunk_id,
        document_id=ev.document_id,
        filename=ev.filename,
        block_index=ev.block_index,
        char_start=ev.char_start,
        char_end=ev.char_end,
        locator=ev.locator,
        section=ev.section,
        content_type=ev.content_type,
        excerpt=ev.text,
        retrieval_channels=ev.retrieval_channels,
        lexical_score=ev.lexical_score,
        semantic_score=ev.semantic_score,
        rrf_score=ev.rrf_score,
    )


def answer_question(
    session: Session,
    question: str,
    *,
    document_ids: Sequence[str] | None = None,
    top_k: int | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    llm_provider: LLMProvider | None = None,
    principal: Principal | None = None,
) -> GroundedQAResult:
    """Retrieve scoped evidence, generate grounded answer and verify citations/claims.

    ``principal`` limits retrieval (and therefore model context) to documents
    the caller may access.
    """
    resolved_emb = embedding_provider
    emb_config_warning: str | None = None
    if resolved_emb is None:
        try:
            resolved_emb = build_embedding_provider(settings)
        except Exception as exc:  # noqa: BLE001 - handled cleanly as lexical-only warning
            emb_config_warning = str(exc)

    context_limit = min(
        settings.llm_max_context_chunks,
        settings.retrieval_default_top_k if top_k is None else top_k,
    )
    retrieval = retrieve_evidence(
        session,
        question,
        document_ids=document_ids,
        top_k=context_limit,
        embedding_provider=resolved_emb,
        principal=principal,
    )
    # Retrieved evidence is plain data; end the read transaction so no database
    # lock is held while waiting for the model provider.
    session.rollback()

    resolved_llm = llm_provider if llm_provider is not None else build_llm_provider(settings)
    if resolved_llm is None:
        raise LLMUnavailableError(
            "LLM provider is not configured. Set LLM_PROVIDER ('anthropic' or "
            "'openai_compatible'), LLM_MODEL and EVIDENCEDESK_LLM_API_KEY "
            "(a key is optional only for a local OpenAI-compatible endpoint)."
        )

    warnings = list(retrieval.warnings)
    if emb_config_warning and not any("Semantic retrieval" in w for w in warnings):
        warnings.append(
            f"Semantic retrieval unavailable ({emb_config_warning}); executed lexical-only BM25 retrieval."
        )

    if not retrieval.evidences:
        warnings.append(
            "No matching evidence passages were retrieved from the scoped documents."
        )
        return GroundedQAResult(
            question=question,
            answer="Insufficient evidence: no relevant passages were found in the selected documents.",
            answer_status="insufficient_evidence",
            uncertainty_or_gaps="No retrieved passages matched the question.",
            retrieval_mode=retrieval.mode,
            scoped_document_ids=retrieval.scoped_document_ids,
            excluded_legacy_document_ids=retrieval.excluded_legacy_document_ids,
            citations=(),
            quote_checks=(),
            claim_checks=(),
            rejected_evidence_ids=(),
            verification_passed=True,
            verification_limitations=VERIFICATION_LIMITATIONS,
            warnings=tuple(warnings),
            llm_identity=resolved_llm.identity,
        )

    evidence_by_id: dict[str, RetrievedEvidence] = {}
    prompt_items: list[PromptEvidenceItem] = []
    for idx, ev in enumerate(retrieval.evidences, start=1):
        eid = f"E{idx}"
        evidence_by_id[eid] = ev
        prompt_items.append(
            PromptEvidenceItem(
                evidence_id=eid,
                document_id=ev.document_id,
                filename=ev.filename,
                location_label=ev.locator.describe(),
                section_label=(
                    " > ".join(ev.section.heading_path) if ev.section is not None else None
                ),
                text=ev.text,
            )
        )

    raw = resolved_llm.generate_grounded_answer(
        question=question,
        evidence_items=prompt_items,
    )
    warnings.extend(raw.warnings)

    valid_cited_ids: list[str] = []
    rejected_ids: list[str] = []
    for eid in raw.cited_evidence_ids:
        if eid in evidence_by_id:
            valid_cited_ids.append(eid)
        else:
            rejected_ids.append(eid)

    if rejected_ids:
        warnings.append(
            f"Model cited unsupported evidence ID(s) {rejected_ids}, which were rejected."
        )

    quote_checks, quote_warnings = _verify_quotes(raw, evidence_by_id)
    warnings.extend(quote_warnings)

    cited_pairs = [(eid, evidence_by_id[eid]) for eid in valid_cited_ids]
    claim_checks, claim_warnings = _verify_claims(
        raw.answer,
        raw.answer_status,
        cited_pairs,
    )
    warnings.extend(claim_warnings)

    answer = raw.answer
    answer_status = raw.answer_status
    uncertainty = raw.uncertainty_or_gaps

    failed_quotes = any(not q.verified for q in quote_checks)
    failed_claims = any(not c.supported for c in claim_checks)

    # Fail closed if the model claimed an answer without any valid supplied citation.
    no_valid_citations_for_answer = (
        answer_status in ("answered", "partially_answered", "conflicting_evidence")
        and not valid_cited_ids
    )
    if no_valid_citations_for_answer:
        warnings.append(
            "Model produced no valid supplied evidence citations; downgraded status to insufficient_evidence."
        )
        answer_status = "insufficient_evidence"
        if uncertainty is None:
            uncertainty = "No valid citations backed the generated answer."

    verification_passed = not (
        rejected_ids
        or failed_quotes
        or failed_claims
        or no_valid_citations_for_answer
    )

    citations = tuple(_to_citation(eid, ev) for eid, ev in cited_pairs)
    # Deduplicate warnings preserving order.
    deduped_warnings = tuple(dict.fromkeys(warnings))

    return GroundedQAResult(
        question=question,
        answer=answer,
        answer_status=answer_status,
        uncertainty_or_gaps=uncertainty,
        retrieval_mode=retrieval.mode,
        scoped_document_ids=retrieval.scoped_document_ids,
        excluded_legacy_document_ids=retrieval.excluded_legacy_document_ids,
        citations=citations,
        quote_checks=quote_checks,
        claim_checks=claim_checks,
        rejected_evidence_ids=tuple(rejected_ids),
        verification_passed=verification_passed,
        verification_limitations=VERIFICATION_LIMITATIONS,
        warnings=deduped_warnings,
        llm_identity=resolved_llm.identity,
        llm_usage=_usage_dict(resolved_llm),
    )
