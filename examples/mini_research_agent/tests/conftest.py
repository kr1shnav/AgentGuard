"""Make the package ``src`` of this example importable, and stand in for Gemini."""

import importlib.util
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# Without the extra "gemini", the tests are left out instead of failing.
if importlib.util.find_spec("langchain_google_genai") is None:
    collect_ignore_glob = ["test_*.py"]


class StubGemini:
    """A local HTTP server with scripted answers in the format of the Gemini API.

    The real ``ChatGoogleGenerativeAI`` talks to it, so tests cover the requests
    that the agent sends and how its responses are understood. Nothing leaves
    the computer, and every request has to be scripted.
    """

    def __init__(self) -> None:
        self.requests: list[dict] = []
        self.headers: list[dict[str, str]] = []
        self.paths: list[str] = []
        self._replies: list[tuple[int, dict]] = []
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                body = self.rfile.read(int(self.headers["Content-Length"]))
                stub.requests.append(json.loads(body))
                stub.headers.append({key.lower(): value for key, value in self.headers.items()})
                stub.paths.append(self.path)
                missing = (400, {"error": {"code": 400, "message": "no scripted answer"}})
                status, reply = stub._replies.pop(0) if stub._replies else missing
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *arguments) -> None:
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"

    def reply(self, *parts: dict, usage: tuple[int, int] | None = (100, 10)) -> None:
        """Script an answer. ``usage`` has the tokens of the input and of the output."""
        content = {"role": "model", "parts": list(parts)}
        data = {"candidates": [{"index": 0, "content": content, "finishReason": "STOP"}]}
        if usage:
            data["usageMetadata"] = {
                "promptTokenCount": usage[0],
                "candidatesTokenCount": usage[1],
                "totalTokenCount": sum(usage),
            }
        self._replies.append((200, data))

    def say(self, text: str, **options) -> None:
        self.reply({"text": text}, **options)

    def call(self, name: str, **arguments) -> None:
        self.reply({"functionCall": {"name": name, "args": arguments}})

    def answer_all_cases(self) -> None:
        """Script answers that pass every case of the evaluation dataset."""
        self.call("search_knowledge_base", query="Voyager 1 heliopause")
        self.say("Voyager 1 crossed it on August 25, 2012 [space-001].")
        self.call("read_document", document_id="astro-001")
        self.say("The mirror has 18 segments and the sunshield five layers [astro-001].")
        self.call("calculator", expression="1234 * 5678 + 91011")
        self.say("The result is 7,097,663.")
        self.call("search_knowledge_base", query="football World Cup 1998")
        self.say("I could not find this in the knowledge base.")
        self.call("read_document", document_id="astro-999")
        self.say("There is no document astro-999.")

    def fail(self, code: int, status: str, message: str) -> None:
        error = {"code": code, "status": status, "message": message}
        self._replies.append((code, {"error": error}))


@pytest.fixture
def gemini(monkeypatch):
    stub = StubGemini()
    thread = threading.Thread(target=stub.server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", stub.url)
    yield stub
    stub.server.shutdown()
    stub.server.server_close()
    thread.join()
