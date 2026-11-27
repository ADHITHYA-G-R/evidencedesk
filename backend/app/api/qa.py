"""Grounded natural-language question-answering endpoint."""

from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.orm import Session

from app.api.deps import get_current_principal
from app.db.session import get_db
from app.services.access import Principal
from app.schemas.qa import (
    QACitationResponse,
    QAClaimCheckResponse,
    QALLMModelInfo,
    QAQuoteCheckResponse,
    QuestionAnswerRequest,
    QuestionAnswerResponse,
)
from app.services.llm import (
    LLMCredentialsError,
    LLMGenerationError,
    LLMOutputFormatError,
    LLMUnavailableError,
)
from app.services.qa import GroundedQAResult, answer_question
from app.services.retrieval import DocumentScopeError, InvalidQueryError

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/qa", tags=["qa"])


def _to_qa_response(result: GroundedQAResult) -> QuestionAnswerResponse:
    return QuestionAnswerResponse(
        question=result.question,
        answer=result.answer,
        answer_status=result.answer_status,
        uncertainty_or_gaps=result.uncertainty_or_gaps,
        retrieval_mode=result.retrieval_mode.value,
        scoped_document_ids=list(result.scoped_document_ids),
        excluded_legacy_document_ids=list(result.excluded_legacy_document_ids),
        citations=[
            QACitationResponse(
                evidence_id=c.evidence_id,
                chunk_id=c.chunk_id,
                document_id=c.document_id,
                filename=c.filename,
                block_index=c.block_index,
                char_start=c.char_start,
                char_end=c.char_end,
                location_label=c.locator.describe(),
                locator=c.locator.to_dict(),
                section=None if c.section is None else c.section.to_dict(),
                content_type=c.content_type.value,
                excerpt=c.excerpt,
                retrieval_channels=list(c.retrieval_channels),
                lexical_score=c.lexical_score,
                semantic_score=c.semantic_score,
                rrf_score=c.rrf_score,
            )
            for c in result.citations
        ],
        quote_checks=[
            QAQuoteCheckResponse(
                evidence_id=q.evidence_id,
                quote=q.quote,
                status=q.status,
                verified=q.verified,
                char_start=q.char_start,
                char_end=q.char_end,
            )
            for q in result.quote_checks
        ],
        claim_checks=[
            QAClaimCheckResponse(
                claim_text=c.claim_text,
                supported=c.supported,
                matched_evidence_ids=list(c.matched_evidence_ids),
                unmatched_anchors=list(c.unmatched_anchors),
                warning=c.warning,
            )
            for c in result.claim_checks
        ],
        rejected_evidence_ids=list(result.rejected_evidence_ids),
        verification_passed=result.verification_passed,
        verification_limitations=result.verification_limitations,
        warnings=list(result.warnings),
        llm_model=(
            None
            if result.llm_identity is None
            else QALLMModelInfo(
                provider=result.llm_identity.provider,
                model_name=result.llm_identity.model_name,
            )
        ),
    )


@router.post(
    "",
    response_model=QuestionAnswerResponse,
    status_code=status.HTTP_200_OK,
)
def ask_grounded_question(
    payload: QuestionAnswerRequest,
    database: Session = Depends(get_db),
    principal: Principal = Depends(get_current_principal),
) -> QuestionAnswerResponse:
    """Answer a question strictly from retrieved evidence in scoped documents."""
    try:
        result = answer_question(
            database,
            payload.question,
            document_ids=payload.document_ids,
            top_k=payload.top_k,
            principal=principal,
        )
    except InvalidQueryError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from None
    except DocumentScopeError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc),
        ) from None
    except LLMUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from None
    except (LLMCredentialsError, LLMGenerationError, LLMOutputFormatError) as exc:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=str(exc),
        ) from None
    except Exception:
        logger.exception("Unhandled failure in /qa endpoint")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Question answering failed.",
        ) from None

    return _to_qa_response(result)
