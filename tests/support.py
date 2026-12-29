"""Helpers shared by the tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from fastapi.testclient import TestClient

from tarvis.core import config
from tarvis.worker import run_one


def drain_queue(limit: int = 50) -> int:
    """Do the worker's job in this process until nothing is ready to run."""
    done = 0
    while done < limit and run_one("test-worker"):
        done += 1
    return done


@dataclass
class Outcome:
    status_code: int
    body: dict[str, Any]

    def json(self) -> dict[str, Any]:
        return self.body


def upload_file(client: TestClient, **kwargs: Any) -> Outcome:
    """Upload a file, let the worker finish it, and report the end result.

    201 = stored and searchable, 422 = the worker could not read it, otherwise the API's own error.
    """
    response = client.post("/documents", **kwargs)
    if response.status_code != 202:
        return Outcome(response.status_code, response.json())
    drain_queue()
    url = f"/documents/{response.json()['document']['id']}"
    doc = client.get(url, headers=kwargs.get("headers")).json()["document"]
    if doc["index_status"] == "failed":
        client.delete(url, headers=kwargs.get("headers"))
        return Outcome(422, {"detail": doc["error_message"]})
    return Outcome(
        201,
        {
            "mode": config.SEARCH_MODE,
            "document": doc,
            "job": response.json()["job"],
            "chunks_created": doc["chunk_count"],
            "warnings": doc["extraction_warnings"] or [],
        },
    )
