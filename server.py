"""Lightweight HTTP server and REST API for the FAQ Chatbot web UI."""

from __future__ import annotations

import argparse
import json
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from chatbot import FAQChatbot

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_FAQ_PATH = BASE_DIR / "data" / "faqs.json"
STATIC_INDEX = BASE_DIR / "static" / "index.html"


def make_handler(bot: FAQChatbot):
    """Create an HTTP request handler bound to the initialized FAQChatbot."""

    class ChatHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_html(self, html_path: Path) -> None:
            content = html_path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self) -> None:
            if self.path in {"/", "/index.html"}:
                if not STATIC_INDEX.exists():
                    self.send_error(HTTPStatus.NOT_FOUND, "index.html not found")
                    return
                self._send_html(STATIC_INDEX)
                return

            if self.path == "/api/faqs":
                categories = {
                    cat: [
                        {"id": item.id, "question": item.question, "category": item.category}
                        for item in items
                    ]
                    for cat, items in bot.get_categories().items()
                }
                self._send_json({
                    "product": bot.product_name,
                    "total": len(bot.faqs),
                    "categories": categories,
                })
                return

            if self.path == "/api/health":
                self._send_json({"status": "ok", "product": bot.product_name})
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

        def do_POST(self) -> None:
            if self.path != "/api/chat":
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
                return

            try:
                content_length = int(self.headers.get("Content-Length", "0"))
                raw_body = self.rfile.read(content_length).decode("utf-8")
                data = json.loads(raw_body) if raw_body else {}
            except (ValueError, UnicodeDecodeError):
                self._send_json({"error": "Invalid JSON body"}, status=HTTPStatus.BAD_REQUEST)
                return

            query = str(data.get("message", ""))
            result = bot.answer(query)
            self._send_json({
                "answered": result.answered,
                "reply": result.reply,
                "confidence": result.confidence,
                "matched_question": result.matched_faq.question if result.matched_faq else None,
                "matched_category": result.matched_faq.category if result.matched_faq else None,
                "processed_tokens": result.processed_tokens,
                "suggestions": [
                    {"id": s.id, "question": s.question, "category": s.category}
                    for s in result.suggestions
                ],
            })

        def log_message(self, format: str, *args: Any) -> None:
            # Keep server output concise
            print(f"[{self.address_string()}] {format % args}")

    return ChatHandler


def run_server(host: str = "127.0.0.1", port: int = 8000, faq_path: Path = DEFAULT_FAQ_PATH) -> None:
    """Start the threaded HTTP chat server."""
    bot = FAQChatbot(faq_path)
    server = ThreadingHTTPServer((host, port), make_handler(bot))
    print(f"NovaCloud FAQ Chatbot UI running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server...")
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the FAQ Chatbot web UI server")
    parser.add_argument("--host", default="127.0.0.1", help="Host interface to bind")
    parser.add_argument("--port", type=int, default=8000, help="Port to listen on")
    parser.add_argument("--faqs", type=Path, default=DEFAULT_FAQ_PATH, help="Path to FAQ JSON file")
    args = parser.parse_args()
    run_server(host=args.host, port=args.port, faq_path=args.faqs)


if __name__ == "__main__":
    main()
