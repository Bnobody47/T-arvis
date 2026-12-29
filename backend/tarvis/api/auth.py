"""Sign in, sign out, and account management."""

from __future__ import annotations

from typing import Any, Literal, Optional

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from tarvis.api.deps import Admin, CleanText, RecordId, User, session_token
from tarvis.core import config
from tarvis.db import users

router = APIRouter(tags=["accounts"])


class LoginRequest(BaseModel):
    username: CleanText = Field(min_length=1, max_length=64)
    password: str = Field(min_length=1, max_length=128)


class PasswordChange(BaseModel):
    current_password: str = Field(min_length=1, max_length=128)
    new_password: str = Field(min_length=1, max_length=128)


class NewUser(BaseModel):
    username: CleanText = Field(min_length=2, max_length=64)
    password: str = Field(min_length=1, max_length=128)
    role: Literal["admin", "member"] = "member"
    workspace: Optional[CleanText] = Field(default=None, max_length=64)


class UserChange(BaseModel):
    role: Optional[Literal["admin", "member"]] = None
    is_active: Optional[bool] = None
    password: Optional[str] = Field(default=None, min_length=1, max_length=128)


def _start_session(response: Response, user_id: int) -> str:
    token = users.create_session(user_id)
    response.set_cookie(
        config.SESSION_COOKIE_NAME,
        token,
        max_age=config.AUTH_SESSION_TTL_HOURS * 3600,
        httponly=True,
        secure=config.COOKIE_SECURE,
        samesite="strict",
        path="/",
    )
    return token


@router.post("/auth/login")
def login(payload: LoginRequest, request: Request, response: Response) -> dict[str, Any]:
    client_ip = request.client.host if request.client else "unknown"
    if users.login_blocked(payload.username, client_ip):
        raise HTTPException(
            429, f"Too many failed attempts. Try again in {config.LOGIN_WINDOW_MINUTES} minutes."
        )
    user = users.authenticate_user(payload.username, payload.password)
    if user is None:
        users.record_login_failure(payload.username, client_ip)
        raise HTTPException(401, "Wrong username or password.")
    users.clear_login_failures(payload.username, client_ip)
    return {"token": _start_session(response, user["id"]), "user": user}


@router.post("/auth/logout")
def logout(request: Request, response: Response) -> dict[str, bool]:
    users.delete_session(session_token(request)[0])
    response.delete_cookie(config.SESSION_COOKIE_NAME, path="/")
    return {"logged_out": True}


@router.get("/auth/me")
def me(user: User) -> dict[str, Any]:
    return {"user": user.public()}


@router.post("/auth/password")
def change_password(payload: PasswordChange, user: User, response: Response) -> dict[str, bool]:
    if user.id is None:
        raise HTTPException(400, "Login is switched off.")
    if users.authenticate_user(user.username, payload.current_password) is None:
        raise HTTPException(400, "The current password is wrong.")
    try:
        users.update_user(user.id, password=payload.new_password)
    except users.UserError as exc:
        raise HTTPException(400, str(exc)) from exc
    _start_session(response, user.id)
    return {"changed": True}


@router.get("/users")
def list_users(_admin: Admin) -> dict[str, Any]:
    return {"users": users.list_users()}


@router.post("/users", status_code=201)
def create_user(payload: NewUser, admin: Admin) -> dict[str, Any]:
    try:
        user = users.create_user(
            payload.username,
            payload.password,
            role=payload.role,
            workspace=payload.workspace or admin.workspace,
        )
    except users.UserError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {"user": user}


@router.patch("/users/{user_id}")
def change_user(user_id: RecordId, payload: UserChange, _admin: Admin) -> dict[str, Any]:
    try:
        user = users.update_user(user_id, **payload.model_dump())
    except users.UserError as exc:
        raise HTTPException(409, str(exc)) from exc
    if user is None:
        raise HTTPException(404, "User not found.")
    return {"user": user}
