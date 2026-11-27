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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    sub = parser.add_subparsers(dest="command", required=True)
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
    if args.command == "create-user":
        return _create_user(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
