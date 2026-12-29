"""Speed under load, measured on a running stack: python tests/stack/load.py [--users 20]

One large file is indexed while many people search and ask. Needs pymupdf (requirements-dev.txt).
Use a test stack: it keeps the system busy for a minute and adds accounts named load-…, which it
disables at the end. The document it adds is removed again.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import statistics
import threading
import time
import uuid

import pymupdf
import smoke


def big_pdf(pages: int) -> bytes:
    doc = pymupdf.open()
    mark = uuid.uuid4().hex[:6]
    for i in range(pages):
        text = " ".join(f"word{i}x{j}{mark} machine report item" for j in range(110))
        doc.new_page().insert_textbox(pymupdf.Rect(50, 50, 550, 780), text, fontsize=10)
    return doc.tobytes()


def report(name: str, times: list[float], failed: int) -> None:
    times.sort()
    if not times:
        print(f"{name}: all {failed} failed")
        return
    p95 = times[int(len(times) * 0.95) - 1] if len(times) > 1 else times[0]
    print(
        f"{name}: {len(times)} ok, {failed} failed, median {statistics.median(times) * 1000:.0f} ms, "
        f"95% under {p95 * 1000:.0f} ms, slowest {times[-1] * 1000:.0f} ms"
    )


def crowd(name: str, users: int, seconds: float, action) -> None:
    times, errors, end = [], [], time.time() + seconds

    def person(number: int) -> None:
        while time.time() < end:
            start = time.perf_counter()
            try:
                action(number)
                times.append(time.perf_counter() - start)
            except Exception as error:
                errors.append(str(error)[:160])

    with ThreadPoolExecutor(users) as pool:
        list(pool.map(person, range(users)))
    report(f"{name}, {users} at once", times, len(errors))
    print(f"  {len(times) / seconds:.0f} per second" + (f", first error: {errors[0]}" if errors else ""))


def sign_in_people(count: int) -> tuple[list[int], list[str]]:
    """One account per person, because each person may only have a few questions running."""
    password = uuid.uuid4().hex
    me = json.loads(smoke.request("GET", "/auth/me"))["user"]
    ids, tokens = [], []
    for n in range(count):
        name = f"load-{uuid.uuid4().hex[:4]}-{n}"
        body = {"username": name, "password": password, "role": "member", "workspace": me["workspace"]}
        ids.append(json.loads(smoke.request("POST", "/users", body))["user"]["id"])
        tokens.append(
            json.loads(smoke.request("POST", "/auth/login", {"username": name, "password": password}))["token"]
        )
    return ids, tokens


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument("--pages", type=int, default=150)
    parser.add_argument("--seconds", type=float, default=8)
    args = parser.parse_args()
    login = {"username": smoke.ENV["ADMIN_USERNAME"], "password": smoke.ENV["ADMIN_PASSWORD"]}
    smoke.token = json.loads(smoke.request("POST", "/auth/login", login))["token"]

    content = big_pdf(args.pages)
    waits: list[float] = []
    done = threading.Event()

    def poke() -> None:
        while not done.is_set():
            start = time.perf_counter()
            smoke.request("GET", "/documents")
            waits.append(time.perf_counter() - start)
            time.sleep(0.1)

    watcher = threading.Thread(target=poke)
    watcher.start()
    start = time.perf_counter()
    try:
        document_id = smoke.upload("load.pdf", content)
        print(f"{args.pages} pages: upload answered after {time.perf_counter() - start:.1f} s")
        while True:
            docs = json.loads(smoke.request("GET", "/documents"))["documents"]
            status = next(d["index_status"] for d in docs if d["id"] == document_id)
            if status in ("ready", "partial", "failed"):
                break
            time.sleep(0.3)
        print(f"{args.pages} pages: {status} after {time.perf_counter() - start:.1f} s")
    finally:
        done.set()
        watcher.join()
    report("other requests meanwhile", waits, 0)

    ids, tokens = sign_in_people(args.users)
    try:
        words = {"query": "machine report", "use_ai": False}

        def search(number: int, body: dict) -> bytes:
            return smoke.request("POST", "/chat/stream", body, auth=tokens[number])

        crowd("exact search", args.users, args.seconds, lambda n: search(n, words))

        def ask(number: int) -> None:
            question = {"query": f"what is word{number}x3 machine report item"}
            events = [json.loads(x) for x in search(number, question).splitlines()]
            problem = next((e for e in events if e["type"] == "error"), None)
            assert problem is None, problem

        crowd("smart answers", args.users, args.seconds, ask)
    finally:
        smoke.request("DELETE", f"/documents/{document_id}")
        for user_id in ids:
            smoke.request("PATCH", f"/users/{user_id}", {"is_active": False})


if __name__ == "__main__":
    main()
