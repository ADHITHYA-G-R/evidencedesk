"""Keeps the typed frontend client in step with the FastAPI contract.

Parses frontend/src/lib/api.ts and types.ts (no Node toolchain needed) and
checks that every called route exists with the right method and that the
TypeScript interfaces declare exactly the fields the response models return.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from app.main import app
from app.schemas import auth as auth_schemas
from app.schemas import documents as document_schemas
from app.schemas import investigations as investigation_schemas
from app.schemas import system as system_schemas

FRONTEND_LIB = Path(__file__).resolve().parents[2] / "frontend" / "src" / "lib"

pytestmark = pytest.mark.skipif(not (FRONTEND_LIB / "api.ts").exists(), reason="frontend sources not present")

INTERFACE_MODELS = {
    "UserResponse": auth_schemas.UserResponse,
    "LoginResponse": auth_schemas.LoginResponse,
    "CurrentUser": auth_schemas.CurrentUserResponse,
    "CreateUserRequest": auth_schemas.CreateUserRequest,
    "UpdateUserRequest": auth_schemas.UpdateUserRequest,
    "DocumentSummary": document_schemas.DocumentSummaryResponse,
    "DocumentListResponse": document_schemas.DocumentListResponse,
    "BatchUploadResponse": document_schemas.BatchDocumentUploadResponse,
    "SupportedFormat": document_schemas.SupportedFormatResponse,
    "EvidenceBlock": document_schemas.EvidenceBlockResponse,
    "EvidenceChunk": document_schemas.EvidenceChunkResponse,
    "DocumentEvidence": document_schemas.DocumentEvidenceResponse,
    "EvidenceSnapshot": investigation_schemas.EvidenceSnapshotResponse,
    "InvestigationEntry": investigation_schemas.InvestigationEntryResponse,
    "Finding": investigation_schemas.FindingResponse,
    "ScopeDocument": investigation_schemas.ScopeDocumentResponse,
    "InvestigationSummary": investigation_schemas.InvestigationSummaryResponse,
    "InvestigationList": investigation_schemas.InvestigationListResponse,
    "InvestigationDetail": investigation_schemas.InvestigationDetailResponse,
    "FindingList": investigation_schemas.FindingListResponse,
    "InvestigationReport": investigation_schemas.InvestigationReportResponse,
    "ProviderStatus": system_schemas.ProviderStatus,
    "SystemStatus": system_schemas.SystemStatusResponse,
    "EmbeddingCoverage": system_schemas.EmbeddingCoverage,
    "LLMModelOption": system_schemas.LLMModelOption,
    "LLMModelList": system_schemas.LLMModelListResponse,
    "Overview": system_schemas.OverviewResponse,
}

# The processing response is consumed partially; the client only declares what it reads.
PARTIAL_INTERFACES = {"DocumentProcessResponse": document_schemas.DocumentProcessResponse}


def _interfaces(source: str) -> dict[str, set[str]]:
    result: dict[str, set[str]] = {}
    for match in re.finditer(r"^export interface (\w+) \{\n(.*?)^\}", source, re.S | re.M):
        fields: set[str] = set()
        depth = 0
        for line in match.group(2).splitlines():
            if depth == 0:
                field = re.match(r"^  (\w+)\??:", line)
                if field:
                    fields.add(field.group(1))
            depth += line.count("{") - line.count("}")
        result[match.group(1)] = fields
    return result


def _client_calls(source: str) -> list[tuple[str, str]]:
    calls = []
    pattern = re.compile(r"request<[^>]*(?:>[^>(]*)?>\(\s*[`\"]([^`\"]+)[`\"](?:,\s*\{([^}]*))?")
    for match in pattern.finditer(source):
        path = re.sub(r"\$\{[^}]+\}", "{}", match.group(1))
        method_match = re.search(r'method:\s*"(\w+)"', match.group(2) or "")
        calls.append((method_match.group(1) if method_match else "GET", path))
    return calls


def test_every_client_call_targets_an_existing_route() -> None:
    routes = {
        (method.upper(), re.sub(r"\{[^}]+\}", "{}", path))
        for path, operations in app.openapi()["paths"].items()
        for method in operations
    }
    calls = _client_calls((FRONTEND_LIB / "api.ts").read_text(encoding="utf-8"))
    assert len(calls) >= 25, calls
    missing = [call for call in calls if call not in routes]
    assert not missing, f"frontend calls routes the backend does not serve: {missing}"


def test_typescript_interfaces_match_response_models() -> None:
    interfaces = _interfaces((FRONTEND_LIB / "types.ts").read_text(encoding="utf-8"))
    for name, model in INTERFACE_MODELS.items():
        assert name in interfaces, f"types.ts is missing interface {name}"
        expected = set(model.model_fields)
        assert interfaces[name] == expected, (
            f"{name} differs from {model.__name__}: "
            f"missing {sorted(expected - interfaces[name])}, unknown {sorted(interfaces[name] - expected)}"
        )
    for name, model in PARTIAL_INTERFACES.items():
        unknown = interfaces[name] - set(model.model_fields)
        assert not unknown, f"{name} declares fields the backend never returns: {sorted(unknown)}"
