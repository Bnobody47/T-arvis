"""Checks a running stack from the outside. Uses only the standard library.

Run start.ps1 or start.sh first, then: python tests/stack/smoke.py
It adds a PDF, a .docx and a .doc file, asks about all of them in one chat and removes them again.
"""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import re
import time
import urllib.error
import urllib.request
import uuid
import zipfile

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


def make_docx(text: str) -> bytes:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(
            "word/document.xml",
            '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>'
            f"<w:p><w:r><w:t>{text}</w:t></w:r></w:p></w:body></w:document>",
        )
    return archive.getvalue()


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
    # Different bytes each time, because the same file cannot be added twice.
    old_word = (Path(__file__).parents[1] / "files" / "lease.doc").read_bytes() + mark.encode()
    ids = [
        upload(f"smoke-{mark}-a.pdf", make_pdf(f"Smoke {mark}: employees receive 16 days of annual leave.")),
        upload(f"smoke-{mark}-b.docx", make_docx(f"Smoke {mark}: the excavator is repaired by Dashen Motors.")),
        upload(f"smoke-{mark}-c.doc", old_word),
    ]
    chat = None
    try:
        deadline = time.time() + 60
        while True:
            docs = {d["id"]: d["index_status"] for d in json.loads(request("GET", "/documents"))["documents"]}
            if all(docs[i] == "ready" for i in ids):
                break
            assert time.time() < deadline and "failed" not in docs.values(), f"not indexed: {docs}"
            time.sleep(0.5)
        chat = json.loads(request("POST", "/conversations", {"title": f"smoke {mark}"}))["conversation"]["id"]
        # No file is named or selected, so each answer has to be found among all of them.
        for query, found, document_id in (
            ("how many days of annual leave do employees receive", "16 days", ids[0]),
            ("which company repairs the excavator", "Dashen Motors", ids[1]),
            ("deposit for the Toyota van plate AA-55128", "62,000 Birr", ids[2]),
        ):
            question = {"query": query, "conversation_id": chat}
            events = [json.loads(line) for line in request("POST", "/chat/stream", question).splitlines()]
            assert events[0]["retrieval_mode"] == "hybrid", events[0]
            passages = [(r["document_id"], r["content"]) for r in events[0]["results"]]
            assert any(i == document_id and found in text for i, text in passages), (query, passages)
            assert any(e.get("text") for e in events) and events[-1]["type"] == "done", events
    finally:
        if chat:
            request("DELETE", f"/conversations/{chat}")
        for document_id in ids:
            request("DELETE", f"/documents/{document_id}")
    print("smoke test passed")


if __name__ == "__main__":
    main()
