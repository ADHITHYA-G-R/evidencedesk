"""Document-level authorization: who may see which documents.

Rules (deny by default; evaluated on the server before any document, chunk,
evidence or model context is read):

* ``admin`` users may access every document.
* ``organization`` documents are visible to every active user.
* ``department`` documents are visible to their owner and to users whose
  department equals the document's department (case-insensitive).
* ``restricted`` documents are visible to their owner (and admins) only.
* Documents with no owner and no explicit level (created before access control)
  are ``restricted``, i.e. admins only, until an admin reclassifies them.

Inaccessible documents are reported exactly like missing ones (404) so their
existence is not disclosed.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import and_, func, or_, true
from sqlalchemy.sql.elements import ColumnElement

from app.db.models.document import Document

ACCESS_LEVELS = ("organization", "department", "restricted")


@dataclass(frozen=True, slots=True)
class Principal:
    """The authenticated caller."""

    user_id: str | None
    username: str
    role: str
    department: str | None = None
    display_name: str | None = None

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"


def _norm(value: str | None) -> str | None:
    if value is None:
        return None
    cleaned = value.strip().lower()
    return cleaned or None


def can_access_document(principal: Principal, document: Document) -> bool:
    if principal.is_admin:
        return True
    level = document.access_level or "restricted"
    if level == "organization":
        return True
    if principal.user_id is not None and document.owner_user_id == principal.user_id:
        return True
    if level == "department":
        user_department = _norm(principal.department)
        return user_department is not None and user_department == _norm(document.department)
    return False


def can_manage_document(principal: Principal, document: Document) -> bool:
    """Delete, reclassify: owner or admin."""
    if principal.is_admin:
        return True
    return principal.user_id is not None and document.owner_user_id == principal.user_id


def accessible_documents_clause(principal: Principal) -> ColumnElement[bool]:
    """SQL predicate equivalent to ``can_access_document``."""
    if principal.is_admin:
        return true()
    conditions: list[ColumnElement[bool]] = [Document.access_level == "organization"]
    if principal.user_id is not None:
        conditions.append(Document.owner_user_id == principal.user_id)
    user_department = _norm(principal.department)
    if user_department is not None:
        conditions.append(
            and_(
                Document.access_level == "department",
                func.lower(func.trim(Document.department)) == user_department,
            )
        )
    return or_(*conditions)


def default_access_for_upload(principal: Principal) -> tuple[str, str | None]:
    """(access_level, department) for a new upload when the client does not choose."""
    if principal.department and principal.department.strip():
        return "department", principal.department.strip()
    return "restricted", None
