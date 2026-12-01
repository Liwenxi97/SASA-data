"""Zero-dependency local HTTP web server for the interactive SASA interface."""
from __future__ import annotations

import json
import threading
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .parser import UDParser, score_conllu_pair, score_sentence_pair

STATIC_DIR = Path(__file__).resolve().parent / "static"
_PARSER: UDParser | None = None


def _get_parser() -> UDParser:
    global _PARSER
    if _PARSER is None:
        _PARSER = UDParser(backend="auto")
    return _PARSER


class SASARequestHandler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args) -> None:
        return

    def _send_json(self, status: int, payload: dict) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        if self.path in ("/", "/index.html"):
            html_bytes = (STATIC_DIR / "index.html").read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html_bytes)))
            self.end_headers()
            self.wfile.write(html_bytes)
            return
        if self.path == "/api/health":
            self._send_json(HTTPStatus.OK, {"status": "ok"})
            return
        self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

    def do_POST(self) -> None:
        if self.path != "/api/score":
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            data = json.loads(self.rfile.read(length).decode("utf-8"))
            mode = data.get("mode", "raw")
            if mode == "conllu":
                res = score_conllu_pair(
                    str(data.get("learner_conllu", "")),
                    str(data.get("target_conllu", "")),
                )
            else:
                res = score_sentence_pair(
                    str(data.get("learner", "")),
                    str(data.get("target", "")),
                    parser=_get_parser(),
                )
            self._send_json(HTTPStatus.OK, {"ok": True, "result": res})
        except Exception as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(exc)})


def serve_web(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    url = f"http://{host}:{port}"
    server = ThreadingHTTPServer((host, port), SASARequestHandler)
    print(f"SASA Interactive Web Interface running at {url} (Press Ctrl+C to stop)")
    if open_browser:
        threading.Timer(0.25, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down SASA server.")
    finally:
        server.server_close()
