"""Authentication (login/logout/me) and administrator user management."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.deps import get_current_principal, require_admin
from app.db.models.user import User
from app.db.session import get_db
from app.schemas.auth import (
    CreateUserRequest,
    CurrentUserResponse,
    LoginRequest,
    LoginResponse,
    UpdateUserRequest,
    UserResponse,
)
from app.services.access import Principal
from app.services.auth import (
    AccountLockedError,
    InvalidCredentialsError,
    UserValidationError,
    authenticate,
    create_user,
    hash_password,
    revoke_session,
    revoke_user_sessions,
    validate_password,
)

router = APIRouter(tags=["auth"])
_bearer = HTTPBearer(auto_error=False)


def _user_response(user: User) -> UserResponse:
    return UserResponse(
        id=user.id,
        username=user.username,
        display_name=user.display_name,
        role=user.role,
        department=user.department,
        is_active=user.is_active,
        created_at=user.created_at,
        last_login_at=user.last_login_at,
    )


@router.post("/auth/login", response_model=LoginResponse)
def login(payload: LoginRequest, database: Session = Depends(get_db)) -> LoginResponse:
    try:
        issued = authenticate(database, username=payload.username, password=payload.password)
    except AccountLockedError as exc:
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=str(exc)) from None
    except InvalidCredentialsError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from None
    return LoginResponse(
        access_token=issued.token,
        expires_at=issued.expires_at,
        user=_user_response(issued.user),
    )


@router.post("/auth/logout", status_code=status.HTTP_204_NO_CONTENT)
def logout(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    database: Session = Depends(get_db),
) -> None:
    if credentials is not None:
        revoke_session(database, credentials.credentials)


@router.get("/auth/me", response_model=CurrentUserResponse)
def me(principal: Principal = Depends(get_current_principal)) -> CurrentUserResponse:
    return CurrentUserResponse(
        id=principal.user_id,
        username=principal.username,
        display_name=principal.display_name,
        role=principal.role,
        department=principal.department,
    )


@router.get("/users", response_model=list[UserResponse])
def list_users(
    database: Session = Depends(get_db),
    _admin: Principal = Depends(require_admin),
) -> list[UserResponse]:
    users = database.scalars(select(User).order_by(User.username)).all()
    return [_user_response(user) for user in users]


@router.post("/users", response_model=UserResponse, status_code=status.HTTP_201_CREATED)
def create_user_route(
    payload: CreateUserRequest,
    database: Session = Depends(get_db),
    _admin: Principal = Depends(require_admin),
) -> UserResponse:
    try:
        user = create_user(
            database,
            username=payload.username,
            password=payload.password,
            role=payload.role,
            department=payload.department,
            display_name=payload.display_name,
        )
    except UserValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
    return _user_response(user)


@router.patch("/users/{user_id}", response_model=UserResponse)
def update_user_route(
    user_id: str,
    payload: UpdateUserRequest,
    database: Session = Depends(get_db),
    admin: Principal = Depends(require_admin),
) -> UserResponse:
    user = database.get(User, user_id)
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found.")
    if admin.user_id == user.id and (payload.is_active is False or payload.role == "analyst"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Administrators cannot deactivate or demote their own account.",
        )
    revoke = False
    if payload.role is not None and payload.role != user.role:
        user.role = payload.role
        revoke = True
    if payload.department is not None:
        new_department = payload.department.strip() or None
        revoke = revoke or new_department != user.department
        user.department = new_department
    if payload.display_name is not None:
        user.display_name = payload.display_name.strip() or None
    if payload.is_active is not None and payload.is_active != user.is_active:
        user.is_active = payload.is_active
        revoke = True
    if payload.password is not None:
        try:
            validate_password(payload.password)
        except UserValidationError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from None
        user.password_hash = hash_password(payload.password)
        user.failed_login_count = 0
        user.locked_until = None
        revoke = True
    database.commit()
    if revoke:
        revoke_user_sessions(database, user.id)
    database.refresh(user)
    return _user_response(user)
