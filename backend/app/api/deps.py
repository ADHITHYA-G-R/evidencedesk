"""Request-level authentication and authorization dependencies."""

from __future__ import annotations

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from app.db.models.document import Document
from app.db.session import get_db
from app.services.access import Principal, can_access_document
from app.services.auth import principal_for, resolve_session_user

_bearer = HTTPBearer(auto_error=False)


def get_current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    database: Session = Depends(get_db),
) -> Principal:
    """Resolve the bearer session to a principal; 401 when absent or invalid."""
    principal: Principal | None = None
    if credentials is not None and credentials.scheme.lower() == "bearer":
        user = resolve_session_user(database, credentials.credentials)
        if user is not None:
            principal = principal_for(user)
    # End the lookup transaction so the request does not hold the SQLite write
    # lock while route handlers run long operations.
    database.rollback()
    if principal is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required.",
            headers={"WWW-Authenticate": "Bearer"},
        )
    return principal


def require_admin(principal: Principal = Depends(get_current_principal)) -> Principal:
    if not principal.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Administrator role required.",
        )
    return principal


def document_not_found(document_id: str) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=f"Document '{document_id}' was not found.",
    )


def require_document_access(
    database: Session, principal: Principal, document_id: str
) -> Document:
    """Load a document the principal may access, else 404 (existence not disclosed)."""
    document = database.get(Document, document_id)
    if document is None or not can_access_document(principal, document):
        raise document_not_found(document_id)
    return document
