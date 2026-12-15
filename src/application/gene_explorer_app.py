"""Local HTTP application for exploring the locked skeletal-muscle gene network."""

from __future__ import annotations

import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .gene_explorer import (
    get_module_explorer,
    list_modules,
    load_explorer_data,
    search_gene,
    search_suggestions,
)


STATIC_DIR = Path(__file__).resolve().parent / "static"
MAX_REQUEST_BYTES = 8_192


class ExplorerHandler(BaseHTTPRequestHandler):
    server_version = "GeneExplorer/1.0"

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8")

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler interface
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._serve_static("index.html", "text/html; charset=utf-8")
        elif parsed.path == "/styles.css":
            self._serve_static("styles.css", "text/css; charset=utf-8")
        elif parsed.path == "/app.js":
            self._serve_static("app.js", "text/javascript; charset=utf-8")
        elif parsed.path == "/api/health":
            try:
                data = load_explorer_data()
                self._json(200, {
                    "status": "ok",
                    "genes": len(data.genes),
                    "samples": data.normalized_expression.shape[1],
                    "modules": len(data.module_summaries),
                    "primary_method": "Pearson",
                    "threshold_abs_r": data.threshold,
                })
            except Exception as error:  # return a clear app error without a traceback
                self.log_error("Health check failed: %s", error)
                self._json(503, {"status": "error", "message": "Analysis data could not be loaded."})
        elif parsed.path == "/api/suggest":
            query = parse_qs(parsed.query, keep_blank_values=True).get("q", [""])[0]
            try:
                self._json(200, {"suggestions": search_suggestions(query)})
            except Exception as error:
                self.log_error("Gene suggestions failed: %s", error)
                self._json(503, {"message": "Gene lookup is temporarily unavailable."})
        elif parsed.path == "/api/modules":
            try:
                self._json(200, {"modules": list_modules()})
            except Exception as error:
                self.log_error("Module list failed: %s", error)
                self._json(503, {"message": "Module data are temporarily unavailable."})
        else:
            self._json(404, {"message": "Page not found."})

    def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler interface
        route = urlparse(self.path).path
        if route not in {"/api/gene", "/api/module"}:
            self._json(404, {"message": "Page not found."})
            return
        raw_length = self.headers.get("Content-Length", "0")
        try:
            length = int(raw_length)
        except ValueError:
            self._json(400, {"message": "Invalid request length."})
            return
        if length <= 0 or length > MAX_REQUEST_BYTES:
            self._json(413 if length > MAX_REQUEST_BYTES else 400,
                       {"message": "Request must contain a small JSON gene query."})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._json(400, {"message": "Request body must be valid UTF-8 JSON."})
            return
        if not isinstance(payload, dict):
            self._json(400, {"message": "Request body must be a JSON object."})
            return
        if route == "/api/gene":
            try:
                result = search_gene(payload.get("gene"), payload.get("network_threshold"))
            except Exception as error:
                self.log_error("Gene query failed: %s", error)
                self._json(503, {"message": "Gene lookup is temporarily unavailable."})
                return
            status_code = 200 if result["status"] == "ok" else 400 if result["status"] == "invalid" else 404
            self._json(status_code, result)
            return

        try:
            result = get_module_explorer(
                payload.get("module_id"), payload.get("threshold"), payload.get("top_genes", 15)
            )
        except ValueError as error:
            self._json(400, {"message": str(error)})
            return
        except Exception as error:
            self.log_error("Module query failed: %s", error)
            self._json(503, {"message": "Module data are temporarily unavailable."})
            return
        self._json(200, result)

    def _serve_static(self, filename: str, content_type: str) -> None:
        path = STATIC_DIR / filename
        if not path.is_file():
            self._json(404, {"message": "The application interface is missing."})
            return
        self._send(200, path.read_bytes(), content_type)

    def log_message(self, format: str, *args: Any) -> None:
        # Keep normal access logs concise while preserving errors via log_error.
        message = format % args
        if " 500 " in message or " 503 " in message:
            super().log_message(format, *args)


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), ExplorerHandler)
    server.daemon_threads = True
    print(f"Gene explorer: http://{host}:{port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping gene explorer.", flush=True)
    finally:
        server.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the local skeletal-muscle gene explorer")
    parser.add_argument("--host", default="127.0.0.1", help="Interface to bind (default: localhost only)")
    parser.add_argument("--port", type=int, default=8000, help="Port to serve (default: 8000)")
    args = parser.parse_args()
    serve(args.host, args.port)


if __name__ == "__main__":
    main()
