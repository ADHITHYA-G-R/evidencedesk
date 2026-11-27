"""Schemas for authentication and user administration."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=256)


class UserResponse(BaseModel):
    id: str
    username: str
    display_name: str | None = None
    role: str
    department: str | None = None
    is_active: bool
    created_at: datetime | None = None
    last_login_at: datetime | None = None


class LoginResponse(BaseModel):
    access_token: str
    token_type: Literal["bearer"] = "bearer"
    expires_at: datetime
    user: UserResponse


class CurrentUserResponse(BaseModel):
    id: str | None
    username: str
    display_name: str | None = None
    role: str
    department: str | None = None


class CreateUserRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=64)
    password: str = Field(..., min_length=10, max_length=256)
    role: Literal["admin", "analyst"]
    department: str | None = Field(default=None, max_length=128)
    display_name: str | None = Field(default=None, max_length=128)


class UpdateUserRequest(BaseModel):
    role: Literal["admin", "analyst"] | None = None
    department: str | None = Field(default=None, max_length=128)
    display_name: str | None = Field(default=None, max_length=128)
    is_active: bool | None = None
    password: str | None = Field(default=None, min_length=10, max_length=256)
