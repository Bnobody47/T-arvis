"""Tests of the multi-user foundation: queue, ownership, login, limits and input checks."""

from __future__ import annotations

import threading

from fastapi.testclient import TestClient
import psycopg
import pymupdf
import pytest
from support import drain_queue, upload_file

from tarvis.ai import gate
from tarvis.ai import service as ai
from tarvis.api.deps import CLIENT_HEADER
from tarvis.core import config
from tarvis.db import jobs, users
from tarvis.db.pool import get_connection
from tarvis.db.vectors import get_vector_coverage
from tarvis.worker import run_one

PASSWORD = "correct-horse-battery"


def pdf(text: str) -> dict:
    with pymupdf.open() as doc:
        doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 750), text)
        return {"file": ("Policy.pdf", doc.tobytes(), "application/pdf")}


def expire_leases() -> None:
    with get_connection() as conn:
        conn.execute("UPDATE indexing_jobs SET lease_expires_at = NOW() - INTERVAL '1 second';")


def make_jobs_due() -> None:
    with get_connection() as conn:
        conn.execute("UPDATE indexing_jobs SET run_after = NOW();")


@pytest.fixture()
def ai_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "SEARCH_MODE", "ai")
    monkeypatch.setattr(config, "EMBEDDING_DIM", 4)
    monkeypatch.setattr(ai, "generate_embeddings", lambda texts, **_: [[1.0, 0, 0, 0] for _ in texts])


@pytest.fixture()
def people(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> dict[str, dict[str, str]]:
    """Auth headers: ana (admin) and ben and cal share a workspace; dee is in another one."""
    monkeypatch.setattr(config, "AUTH_ENABLED", True)
    headers = {}
    for name, role, workspace in (
        ("ana", "admin", "one"),
        ("ben", "member", "one"),
        ("cal", "member", "one"),
        ("dee", "member", "two"),
    ):
        user = users.create_user(name, PASSWORD, role=role, workspace=workspace)
        headers[name] = {"Authorization": f"Bearer {users.create_session(user['id'])}"}
    return headers


# --- Queue ---------------------------------------------------------------------------------------


def test_upload_returns_before_processing(client: TestClient) -> None:
    response = client.post("/documents", files=pdf("Leave is 16 days."))
    assert response.status_code == 202
    assert response.json()["document"]["index_status"] == "queued"
    assert client.post("/search", json={"query": "leave"}).json()["results"] == []
    assert drain_queue() == 1
    assert len(client.post("/search", json={"query": "leave"}).json()["results"]) == 1


def test_job_of_a_dead_worker_is_taken_over(client: TestClient) -> None:
    client.post("/documents", files=pdf("Leave is 16 days."))
    job = jobs.claim("worker-that-dies")
    assert job is not None
    assert jobs.claim("worker-2") is None  # still leased
    expire_leases()
    assert run_one("worker-2")
    assert client.get("/documents").json()["documents"][0]["index_status"] == "ready"
    # The first worker comes back and can no longer change the result.
    assert not jobs.renew_lease(job["id"], "worker-that-dies")
    jobs.fail(job, "worker-that-dies", "late", retry=False)
    assert client.get(f"/jobs/{job['id']}").json()["job"]["status"] == "completed"


def test_job_that_keeps_killing_workers_is_given_up(client: TestClient) -> None:
    client.post("/documents", files=pdf("Leave is 16 days."))
    for _ in range(config.JOB_MAX_ATTEMPTS):
        assert jobs.claim("crasher") is not None
        expire_leases()
    assert jobs.claim("crasher") is None
    assert client.get("/documents").json()["documents"][0]["index_status"] == "failed"


def test_workers_never_share_a_job(client: TestClient) -> None:
    for n in range(12):
        client.post("/documents", files=pdf(f"Document number {n}."))
    claimed: list[int] = []

    def work(name: str) -> None:
        while job := jobs.claim(name):
            claimed.append(job["id"])

    threads = [threading.Thread(target=work, args=(f"w{i}",)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(claimed) == sorted(set(claimed)) and len(claimed) == 12


def test_ollama_outage_keeps_keyword_search_and_recovers(
    client: TestClient, ai_mode: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    def down(*_a, **_k):
        raise ai.OllamaError("Ollama is not running")

    working = ai.generate_embeddings
    monkeypatch.setattr(ai, "generate_embeddings", down)
    client.post("/documents", files=pdf("Leave is 16 days."))
    drain_queue()
    doc = client.get("/documents").json()["documents"][0]
    assert doc["index_status"] == "indexing" and doc["chunk_count"] == 1
    assert client.post("/search", json={"query": "leave", "use_ai": False}).json()["results"]

    for _ in range(config.JOB_MAX_ATTEMPTS):
        make_jobs_due()
        drain_queue()
    doc = client.get("/documents").json()["documents"][0]
    assert doc["index_status"] == "partial" and "Ollama" in doc["error_message"]

    monkeypatch.setattr(ai, "generate_embeddings", working)
    assert client.post("/embeddings/backfill").json() == {"queued": 1}
    drain_queue()
    assert client.get("/documents").json()["documents"][0]["index_status"] == "ready"
    assert get_vector_coverage()["missing_chunks"] == 0


def test_unreadable_file_fails_without_retry_and_can_be_deleted(client: TestClient) -> None:
    broken = {"file": ("Broken.pdf", b"%PDF-1.7 nothing useful here", "application/pdf")}
    client.post("/documents", files=broken)
    assert drain_queue() == 1
    doc = client.get("/documents").json()["documents"][0]
    assert doc["index_status"] == "failed" and doc["error_message"]
    assert client.delete(f"/documents/{doc['id']}").status_code == 200
    assert list(config.ORIGINALS_DIR.iterdir()) == []


def test_deleting_a_document_while_it_is_processed(client: TestClient) -> None:
    doc = client.post("/documents", files=pdf("Leave is 16 days.")).json()["document"]
    from tarvis.ingestion.processing import run_job

    job = jobs.claim("w")
    client.delete(f"/documents/{doc['id']}")
    run_job(job, "w")
    assert client.get("/documents").json()["documents"] == []


# --- People --------------------------------------------------------------------------------------


def test_chats_are_private_and_documents_are_managed_by_owner_or_admin(client: TestClient, people) -> None:
    doc = upload_file(client, files=pdf("Leave is 16 days."), headers=people["ben"]).json()["document"]
    url = f"/documents/{doc['id']}"
    chat = client.post("/conversations", headers=people["ben"], json={}).json()["conversation"]["id"]

    for other in ("ana", "cal", "dee"):
        assert client.get("/conversations", headers=people[other]).json()["conversations"] == []
        assert client.get(f"/conversations/{chat}", headers=people[other]).status_code == 404
        assert client.delete(f"/conversations/{chat}", headers=people[other]).status_code == 404
        question = {"query": "leave", "conversation_id": chat}
        assert client.post("/chat/stream", headers=people[other], json=question).status_code == 404

    seen_by_cal = client.get("/documents", headers=people["cal"]).json()["documents"][0]
    assert seen_by_cal["can_manage"] is False
    assert "original_path" not in seen_by_cal and "file_hash" not in seen_by_cal
    assert client.delete(url, headers=people["cal"]).status_code == 403
    assert client.post(f"{url}/reprocess", headers=people["cal"]).status_code == 403
    assert client.get(url, headers=people["dee"]).status_code == 404
    new_chat = {"document_id": doc["id"]}
    assert client.post("/conversations", headers=people["dee"], json=new_chat).status_code == 404
    assert client.delete(url, headers=people["ana"]).status_code == 200


def test_same_file_in_two_workspaces(client: TestClient, people) -> None:
    file = pdf("Shared handbook.")
    assert client.post("/documents", headers=people["ben"], files=file).status_code == 202
    assert client.post("/documents", headers=people["cal"], files=file).status_code == 409
    assert client.post("/documents", headers=people["dee"], files=file).status_code == 202
    # A refused duplicate leaves no file behind.
    assert len(list(config.ORIGINALS_DIR.iterdir())) == 2


def test_vector_search_stays_inside_the_workspace(client: TestClient, people, ai_mode) -> None:
    upload_file(client, files=pdf("Secret of workspace one."), headers=people["ben"])
    upload_file(client, files=pdf("Secret of workspace two."), headers=people["dee"])
    from tarvis.db.vectors import search_chunks_semantic

    for workspace, word in (("one", "one"), ("two", "two")):
        hits = search_chunks_semantic([1, 0, 0, 0], config.EMBEDDING_MODEL, workspace=workspace)
        assert len(hits) == 1 and hits[0]["content"].endswith(f"{word}.")


def test_login_cookie_csrf_logout(client: TestClient, people) -> None:
    response = client.post("/auth/login", json={"username": "BEN", "password": PASSWORD})
    cookie = response.headers["set-cookie"].lower()
    assert "httponly" in cookie and "samesite=strict" in cookie
    assert client.get("/auth/me").json()["user"]["username"] == "ben"
    assert client.post("/conversations", json={}).status_code == 403
    assert client.post("/conversations", json={}, headers={CLIENT_HEADER: "tarvis"}).status_code == 201
    client.post("/auth/logout")
    assert client.get("/auth/me").status_code == 401


def test_login_is_blocked_after_repeated_failures(client: TestClient, people) -> None:
    for _ in range(config.LOGIN_MAX_FAILURES):
        assert client.post("/auth/login", json={"username": "ben", "password": "x"}).status_code == 401
    good = {"username": "ben", "password": PASSWORD}
    assert client.post("/auth/login", json=good).status_code == 429
    # Someone else on the same network can still sign in.
    assert client.post("/auth/login", json={"username": "cal", "password": PASSWORD}).status_code == 200


def test_account_management(client: TestClient, people) -> None:
    ana, ben = people["ana"], people["ben"]
    assert client.get("/users", headers=ben).status_code == 403
    listed = {u["username"]: u for u in client.get("/users", headers=ana).json()["users"]}
    assert all("password_hash" not in u for u in listed.values())
    weak = {"username": "eli", "password": "short"}
    assert client.post("/users", headers=ana, json=weak).status_code == 409
    assert client.post("/users", headers=ben, json={**weak, "password": PASSWORD}).status_code == 403

    me = f"/users/{listed['ana']['id']}"
    assert client.patch(me, headers=ana, json={"role": "member"}).status_code == 409  # last admin
    assert client.patch(me, headers=ana, json={"is_active": False}).status_code == 409
    him = f"/users/{listed['ben']['id']}"
    assert client.patch(him, headers=ana, json={"is_active": False}).status_code == 200
    assert client.get("/auth/me", headers=ben).status_code == 401  # signed out at once
    assert client.post("/auth/login", json={"username": "ben", "password": PASSWORD}).status_code == 401


def test_password_change_signs_out_other_devices(client: TestClient, people) -> None:
    change = {"current_password": "wrong", "new_password": "another-long-secret"}
    assert client.post("/auth/password", headers=people["cal"], json=change).status_code == 400
    change["current_password"] = PASSWORD
    assert client.post("/auth/password", headers=people["cal"], json=change).status_code == 200
    assert client.get("/auth/me", headers=people["cal"]).status_code == 401  # old token
    assert client.get("/auth/me").status_code == 200  # new cookie


# --- Limits and bad input ------------------------------------------------------------------------


def test_answer_slots_are_limited_and_always_released(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "LLM_MAX_PER_USER", 1)
    with gate.answer_slot(1):
        with pytest.raises(gate.AssistantBusy), gate.answer_slot(1):
            pass
        with gate.answer_slot(2):
            pass
    monkeypatch.setattr(config, "LLM_MAX_CONCURRENT", 0)
    monkeypatch.setattr(config, "LLM_MAX_WAITING", 0)
    with pytest.raises(gate.AssistantBusy), gate.answer_slot(3):
        pass
    monkeypatch.undo()
    with gate.answer_slot(1), gate.answer_slot(3):
        pass
    assert gate._total == 0 and not gate._per_user


@pytest.mark.parametrize(
    ("path", "body", "expected"),
    [
        ("/conversations", {"document_id": 999}, 404),
        ("/conversations", {"document_id": 99999999999}, 422),
        ("/search", {"query": "a\x00b"}, 200),
        ("/search", {"query": "word " * 60000}, 422),
        ("/search", {"query": "x", "document_id": 99999999999}, 422),
        ("/search", {"query": "x", "document_id": 999}, 200),
        ("/search", {"query": "   "}, 400),
        ("/chat/stream", {"query": "x", "conversation_id": 999}, 404),
    ],
)
def test_bad_input_never_causes_a_server_error(client: TestClient, path, body, expected) -> None:
    assert client.post(path, json=body).status_code == expected


def test_oversized_ids_in_paths(client: TestClient) -> None:
    for path in ("/documents/99999999999", "/conversations/99999999999", "/jobs/99999999999"):
        assert client.get(path).status_code == 422


def test_probes(client: TestClient) -> None:
    assert client.get("http://testserver/health/live").status_code == 200
    assert client.get("http://testserver/health/ready").json() == {"status": "ready"}


def test_dropped_database_connections_are_replaced(client: TestClient) -> None:
    assert client.get("/documents").status_code == 200
    with psycopg.connect(config.DATABASE_URL) as other:
        other.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity "
            "WHERE datname = current_database() AND pid <> pg_backend_pid();"
        )
    assert client.get("/documents").status_code == 200


def test_database_outage_asks_to_try_again(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    def down(*_args, **_kwargs):
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr("tarvis.db.documents.get_connection", down)
    response = client.get("/documents")
    assert response.status_code == 503
    assert response.headers["Retry-After"] and "try again" in response.json()["detail"]
