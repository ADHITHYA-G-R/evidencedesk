"""Administrative command line.

Usage (from ``backend/``, with ``EVIDENCEDESK_DATABASE_URL`` set and the
schema migrated):

    python -m app.cli create-user --username admin --role admin [--department Finance]

The password is read interactively (not echoed) or, for automation, from the
environment variable named by ``--password-env``. Passwords are never accepted
as command-line arguments, so they do not end up in shell history.
"""

from __future__ import annotations

import argparse
import getpass
import os
import sys

from app.db.init_db import DatabaseSchemaError, verify_database_schema
from app.db.session import SessionLocal, engine
from app.services.auth import UserValidationError, create_user


def _read_password(env_name: str | None) -> str:
    if env_name:
        value = os.environ.get(env_name)
        if not value:
            raise SystemExit(f"Environment variable {env_name} is not set or empty.")
        return value
    first = getpass.getpass("Password (min 10 characters): ")
    second = getpass.getpass("Repeat password: ")
    if first != second:
        raise SystemExit("Passwords do not match.")
    return first


def _create_user(args: argparse.Namespace) -> int:
    try:
        verify_database_schema(engine)
    except DatabaseSchemaError as exc:
        print(f"Schema check failed: {exc}", file=sys.stderr)
        return 1
    password = _read_password(args.password_env)
    with SessionLocal() as session:
        try:
            user = create_user(
                session,
                username=args.username,
                password=password,
                role=args.role,
                department=args.department,
                display_name=args.display_name,
            )
        except UserValidationError as exc:
            print(f"Could not create user: {exc}", file=sys.stderr)
            return 1
    print(f"Created {user.role} '{user.username}' (id {user.id}).")
    return 0


def _list_models(_args: argparse.Namespace) -> int:
    from app.core.config import settings
    from app.services.llm import LLMError
    from app.services.llm_anthropic import build_anthropic_provider

    if (settings.llm_provider or "").strip().lower() != "anthropic":
        print("LLM_PROVIDER is not 'anthropic'; nothing to list.", file=sys.stderr)
        return 1
    try:
        models = build_anthropic_provider(settings, require_model=False).list_models()
    except LLMError as exc:
        print(f"Could not list models: {exc}", file=sys.stderr)
        return 1
    configured = (settings.llm_model or "").strip()
    print(f"{len(models)} model(s) available to this API key (metadata request; no inference):")
    for model in models:
        marker = "*" if model.id == configured else " "
        structured = {True: "yes", False: "no", None: "unknown"}[model.structured_outputs]
        print(
            f" {marker} {model.id:<32} {model.display_name or '':<28} "
            f"context={model.max_input_tokens or '?'} max_output={model.max_output_tokens or '?'} "
            f"structured_outputs={structured} lifecycle={model.lifecycle or '?'}"
        )
    if not configured:
        print("LLM_MODEL is not set. Choose one of the IDs above and set it in .env.")
    elif configured not in {m.id for m in models}:
        print(f"WARNING: configured LLM_MODEL '{configured}' is not in this list.", file=sys.stderr)
        return 1
    else:
        print("* = configured LLM_MODEL")
    return 0


def _embed_missing(args: argparse.Namespace) -> int:
    from sqlalchemy import func, select

    from app.core.config import settings
    from app.db.models.chunk import DocumentChunk
    from app.db.models.document import Document, DocumentStatus
    from app.db.models.embedding import ChunkEmbedding
    from app.services.embeddings import EmbeddingError, build_embedding_provider
    from app.services.retrieval.semantic import persist_document_embeddings

    try:
        verify_database_schema(engine)
    except DatabaseSchemaError as exc:
        print(f"Schema check failed: {exc}", file=sys.stderr)
        return 1
    try:
        provider = build_embedding_provider(settings)
    except EmbeddingError as exc:
        print(f"Embedding provider unavailable: {exc}", file=sys.stderr)
        return 1
    if provider is None:
        from app.core.config_diagnostics import describe_settings

        source = next(r.source for r in describe_settings(settings) if r.env_name == "EMBEDDING_PROVIDER")
        print(
            f"EMBEDDING_PROVIDER resolved to '{settings.embedding_provider}' (source: {source}); nothing to do. "
            "Run 'python -m app.cli config-check' to see where each setting comes from.",
            file=sys.stderr,
        )
        return 1
    identity = provider.identity
    print(f"Embedding model: {identity.provider}:{identity.model_name} ({identity.model_version})")

    done = skipped = failed = 0
    with SessionLocal() as session:
        documents = session.scalars(
            select(Document)
            .where(
                Document.status == DocumentStatus.PROCESSED,
                Document.provenance_version.is_not(None),
            )
            .order_by(Document.created_at)
        ).all()
        ids = [(doc.id, doc.filename) for doc in documents]
        session.rollback()
        for document_id, filename in ids:
            document = session.get(Document, document_id)
            if document is None or document.requires_reprocessing:
                skipped += 1
                continue
            chunk_total = session.scalar(
                select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == document_id)
            )
            stored = session.scalar(
                select(func.count(ChunkEmbedding.id)).where(
                    ChunkEmbedding.document_id == document_id,
                    ChunkEmbedding.provider == identity.provider,
                    ChunkEmbedding.model_name == identity.model_name,
                    ChunkEmbedding.model_version == identity.model_version,
                    ChunkEmbedding.processing_signature == document.processing_signature(),
                )
            )
            session.rollback()
            if not args.force and chunk_total and stored >= chunk_total:
                skipped += 1
                print(f"  skip   {filename} ({stored}/{chunk_total} chunks already embedded)")
                continue
            try:
                document = session.get(Document, document_id)
                count = persist_document_embeddings(session, document=document, provider=provider)
            except Exception as exc:  # noqa: BLE001 - per-document failure is reported, run continues
                session.rollback()
                failed += 1
                print(f"  FAILED {filename}: {type(exc).__name__}: {exc}", file=sys.stderr)
                continue
            done += 1
            print(f"  embed  {filename}: {count} chunk(s)")
    print(f"Embedded {done} document(s); skipped {skipped}; failed {failed}.")
    return 1 if failed else 0


def _config_check(_args: argparse.Namespace) -> int:
    from app.core.config import DOTENV_PATH, ENV_FILE_PATH, ENV_FILE_VARIABLE, settings
    from app.core.config_diagnostics import describe_settings, diagnose

    if ENV_FILE_PATH is None:
        print(f".env file: none ({ENV_FILE_VARIABLE}=none)")
    else:
        selected = f" [selected by {ENV_FILE_VARIABLE}]" if ENV_FILE_PATH != DOTENV_PATH else ""
        print(f".env file: {ENV_FILE_PATH} ({'found' if ENV_FILE_PATH.is_file() else 'not found'}){selected}")
    print("Precedence: process environment > .env > default. Secret values are never shown.\n")
    for report in describe_settings(settings):
        print(f"  {report.env_name:<38} {report.display_value:<48} [{report.source}]")
    findings = diagnose(settings)
    print()
    if not findings:
        print("No configuration problems found.")
    for finding in findings:
        print(f"{finding.level.upper():<8} {finding.message}")
    return 1 if any(finding.level == "error" for finding in findings) else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser(
        "config-check",
        help="Show the effective configuration, where each value came from, and any problems (no secrets).",
    )
    sub.add_parser(
        "list-models",
        help="List the Anthropic models the configured API key can use (no inference, free).",
    )
    embed = sub.add_parser(
        "embed-missing",
        help="Generate stored embeddings for processed documents that lack them (local model).",
    )
    embed.add_argument("--force", action="store_true", help="Re-embed even if vectors already exist.")
    create = sub.add_parser("create-user", help="Create an administrator or analyst account.")
    create.add_argument("--username", required=True)
    create.add_argument("--role", choices=["admin", "analyst"], required=True)
    create.add_argument("--department", default=None)
    create.add_argument("--display-name", dest="display_name", default=None)
    create.add_argument(
        "--password-env",
        dest="password_env",
        default=None,
        help="Read the password from this environment variable instead of prompting.",
    )
    args = parser.parse_args(argv)
    if args.command == "config-check":
        return _config_check(args)
    if args.command == "create-user":
        return _create_user(args)
    if args.command == "list-models":
        return _list_models(args)
    if args.command == "embed-missing":
        return _embed_missing(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
