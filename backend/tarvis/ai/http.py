"""Calls to the model server over connections that are kept open and shared by all threads."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

import httpx

CONNECT_SECONDS = 5.0


@lru_cache(maxsize=1)
def _client() -> httpx.Client:
    # Only failed connection attempts are retried; a request that was sent is never repeated.
    return httpx.Client(transport=httpx.HTTPTransport(retries=2))


def _limits(timeout: float) -> httpx.Timeout:
    return httpx.Timeout(timeout, connect=min(timeout, CONNECT_SECONDS))


def get(url: str, *, timeout: float) -> httpx.Response:
    return _client().get(url, timeout=_limits(timeout))


def post(url: str, *, json: Any, timeout: float) -> httpx.Response:
    try:
        return _client().post(url, json=json, timeout=_limits(timeout))
    except httpx.ConnectTimeout as exc:
        raise httpx.ConnectError(str(exc)) from exc


@contextmanager
def stream(method: str, url: str, *, json: Any, timeout: float) -> Iterator[httpx.Response]:
    try:
        with _client().stream(method, url, json=json, timeout=_limits(timeout)) as response:
            yield response
    except httpx.ConnectTimeout as exc:
        raise httpx.ConnectError(str(exc)) from exc
