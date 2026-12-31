"""A tiny stand-in for Ollama, so the full stack can be tested without a model.

Embeddings count words; answers repeat the start of the first passage. It says nothing about the
quality of real answers.
"""

import argparse
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import re
import time

DIM = 1024


def embed(text: str) -> list[float]:
    vector = [0.0] * DIM
    for word in re.findall(r"\w+", text.lower()):
        vector[int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM] += 1.0
    vector[0] += 0.01
    return vector


class Handler(BaseHTTPRequestHandler):
    answer_seconds = 0.0

    def log_message(self, *_args) -> None:
        pass

    def reply(self, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        self.reply({"models": [{"name": "gemma4:e2b"}, {"name": "bge-m3:latest"}]})

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/embed":
            return self.reply({"embeddings": [embed(text) for text in body["input"]]})
        time.sleep(self.answer_seconds)
        prompt = body["messages"][-1]["content"]
        passage = re.search(r"\[(S\d+)\] \([^)]*\)\n(.*?)(?:\n\n|\Z)", prompt, re.S)
        text = passage.group(2).replace("\n", " ")[:200].rstrip(" ,:") if passage else "none"
        answer = json.dumps({"answer": text, "sources": [passage.group(1) if passage else "S1"], "status": "answered"})
        self.reply(
            {
                "message": {"content": answer},
                "done": True,
                "done_reason": "stop",
                "eval_count": 5,
                "prompt_eval_count": 5,
            }
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=11499)
    parser.add_argument("--answer-seconds", type=float, default=0.0)
    args = parser.parse_args()
    Handler.answer_seconds = args.answer_seconds
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()
