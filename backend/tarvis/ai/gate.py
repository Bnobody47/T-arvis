"""Limits how many answers run at once, so a rush of questions cannot starve the rest of the API."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
import threading
from typing import Optional

from tarvis.core import config


class AssistantBusy(Exception):
    """The waiting line is full, or this user already has enough questions running."""


_slots = threading.BoundedSemaphore(config.LLM_MAX_CONCURRENT)
_lock = threading.Lock()
_per_user: Counter[int] = Counter()
_total = 0


@contextmanager
def answer_slot(user_id: Optional[int]) -> Iterator[None]:
    global _total
    with _lock:
        if user_id is not None and _per_user[user_id] >= config.LLM_MAX_PER_USER:
            raise AssistantBusy("You already have questions running. Please wait for them to finish.")
        if _total >= config.LLM_MAX_CONCURRENT + config.LLM_MAX_WAITING:
            raise AssistantBusy("Many people are asking questions right now. Please try again in a minute.")
        _total += 1
        if user_id is not None:
            _per_user[user_id] += 1
    try:
        if not _slots.acquire(timeout=config.OLLAMA_TIMEOUT_SECONDS):
            raise AssistantBusy("The assistant is taking longer than usual. Please try again in a minute.")
        try:
            yield
        finally:
            _slots.release()
    finally:
        with _lock:
            _total -= 1
            if user_id is not None:
                _per_user[user_id] -= 1
                if not _per_user[user_id]:
                    del _per_user[user_id]
