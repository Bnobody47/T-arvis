"""Who is calling, what they may see, and the input types every route shares."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Annotated, Any, Optional

from fastapi import Depends, HTTPException, Path, Request
from pydantic import AfterValidator, BaseModel, Field

from tarvis.core import config
from tarvis.db import users

MAX_ID = 2_147_483_647
CLIENT_HEADER = "x-requested-with"

RecordId = Annotated[int, Path(ge=1, le=MAX_ID)]
OptionalId = Annotated[Optional[int], Field(default=None, ge=1, le=MAX_ID)]
# PostgreSQL text cannot hold NUL characters.
CleanText = Annotated[str, AfterValidator(lambda s: s.replace("\x00", ""))]


class ChatMessage(BaseModel):
    role: str = Field(pattern="^(user|assistant)$")
    content: CleanText = Field(min_length=1, max_length=4000)


class QuestionRequest(BaseModel):
    query: CleanText = Field(max_length=2000)
    document_id: OptionalId
    limit: Optional[int] = Field(default=None, ge=1, le=50)
    use_ai: Optional[bool] = Field(default=None, description="false = exact words only")
    history: Optional[list[ChatMessage]] = Field(default=None, max_length=20)
    conversation_id: OptionalId
    skip_save_user: bool = Field(default=False, description="Set when regenerating the last answer.")


@dataclass(frozen=True)
class CurrentUser:
    id: Optional[int]
    username: str
    role: str
    workspace: str

    @property
    def is_admin(self) -> bool:
        return self.role == "admin"

    @property
    def scope(self) -> Optional[str]:
        """Workspace filter for reads. None only while login is switched off."""
        return self.workspace if config.AUTH_ENABLED else None

    def can_manage(self, document: dict[str, Any]) -> bool:
        return self.is_admin or (self.id is not None and document["owner_user_id"] == self.id)

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "username": self.username,
            "role": self.role,
            "workspace": self.workspace,
            "auth_enabled": config.AUTH_ENABLED,
        }


def session_token(request: Request) -> tuple[str, bool]:
    """Returns (token, came_from_cookie)."""
    scheme, _, value = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() == "bearer" and value.strip():
        return value.strip(), False
    return request.cookies.get(config.SESSION_COOKIE_NAME, ""), True


def get_current_user(request: Request) -> CurrentUser:
    if not config.AUTH_ENABLED:
        return CurrentUser(None, "local", "admin", config.DEFAULT_WORKSPACE)
    token, from_cookie = session_token(request)
    row = users.get_user_by_session_token(token)
    if row is None:
        raise HTTPException(401, "Please sign in.", headers={"WWW-Authenticate": "Bearer"})
    # Browsers attach cookies to requests made by other sites, but those sites cannot add this header.
    if from_cookie and request.method not in ("GET", "HEAD") and CLIENT_HEADER not in request.headers:
        raise HTTPException(403, "This request did not come from the T-arvis app.")
    request.state.user_id = row["id"]
    return CurrentUser(row["id"], row["username"], row["role"], row["workspace"])


User = Annotated[CurrentUser, Depends(get_current_user)]


def require_admin(user: User) -> CurrentUser:
    if not user.is_admin:
        raise HTTPException(403, "Only an admin can do this.")
    return user


Admin = Annotated[CurrentUser, Depends(require_admin)]
