"""Checks a running stack from the outside. Uses only the standard library.

Run start.ps1 or start.sh first, then: python tests/stack/smoke.py
It adds two documents and removes them again.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
import uuid

ENV = dict(re.findall(r"^(\w+)=(.*)$", (Path(__file__).parents[2] / ".env").read_text(), re.M))
PORT = os.environ.get("HTTP_PORT") or ENV.get("HTTP_PORT", "8088")
SITE = f"http://127.0.0.1:{PORT}"
token = ""


def request(method: str, path: str, body=None, content_type="application/json", expect=(200, 201, 202), auth=None):
    data = json.dumps(body).encode() if isinstance(body, dict) else body
    headers = {"Content-Type": content_type}
    if auth or token:
        headers["Authorization"] = f"Bearer {auth or token}"
    req = urllib.request.Request(f"{SITE}/api/v1{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=90) as response:
            status, raw = response.status, response.read()
    except urllib.error.HTTPError as error:
        status, raw = error.code, error.read()
    assert status in expect, f"{method} {path}: {status} {raw[:300]!r}"
    return raw


def make_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<</Type/Catalog/Pages 2 0 R>>",
        b"<</Type/Pages/Kids[3 0 R]/Count 1>>",
        b"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        b"<</Length %d>>stream\n%s\nendstream" % (len(stream), stream),
        b"<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    body = b"%PDF-1.4\n" + b"".join(b"%d 0 obj%s endobj\n" % (n, o) for n, o in enumerate(objects, 1))
    return body + b"trailer<</Root 1 0 R/Size 6>>\n%%EOF"


def upload(name: str, content: bytes) -> int:
    boundary = uuid.uuid4().hex
    head = f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\n\r\n'
    body = head.encode() + content + f"\r\n--{boundary}--\r\n".encode()
    raw = request("POST", "/documents", body, f"multipart/form-data; boundary={boundary}")
    return json.loads(raw)["document"]["id"]


def main() -> None:
    global token
    with urllib.request.urlopen(SITE, timeout=20) as page:
        assert b"T-arvis" in page.read() and "Content-Security-Policy" in page.headers
    request("GET", "/documents", expect=(401,))
    login = {"username": ENV["ADMIN_USERNAME"], "password": ENV["ADMIN_PASSWORD"]}
    token = json.loads(request("POST", "/auth/login", login))["token"]

    mark = uuid.uuid4().hex[:8]
    ids = [
        upload(f"smoke-{mark}-a.pdf", make_pdf(f"Smoke {mark}: employees receive 16 days of annual leave.")),
        upload(f"smoke-{mark}-b.pdf", make_pdf(f"Smoke {mark}: the excavator is repaired by the lessor.")),
    ]
    try:
        deadline = time.time() + 60
        while True:
            docs = {d["id"]: d["index_status"] for d in json.loads(request("GET", "/documents"))["documents"]}
            if all(docs[i] == "ready" for i in ids):
                break
            assert time.time() < deadline and "failed" not in docs.values(), f"not indexed: {docs}"
            time.sleep(0.5)
        question = {"query": "who repairs the excavator", "document_id": ids[1]}
        events = [json.loads(line) for line in request("POST", "/chat/stream", question).splitlines()]
        assert events[0]["retrieval_mode"] == "hybrid", events[0]
        assert "lessor" in "".join(e.get("text", "") for e in events), events
        assert events[-1]["type"] == "done"
    finally:
        for document_id in ids:
            request("DELETE", f"/documents/{document_id}")
    print("smoke test passed")


if __name__ == "__main__":
    main()
