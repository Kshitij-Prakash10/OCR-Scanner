"""A minimal HTTP server for the OCR API (ocr_scanner.api): `ocr-scanner serve [--host H] [--port P]`.

    POST /api/ocr         multipart field `image` (JPEG, PNG or WebP, at most 10 MB); optional scanner=1, deskew=1
    GET  /api/ocr/status  whether text can be read here, and with which pipeline

Needs the [server] extra (flask, waitress). It runs on waitress (connection limits and timeouts) when that
is installed, else on Flask's development server. The models load on the first POST and always run on
one worker thread (see ocr_scanner.api). Requests to /api/ from another website (an Origin header that is
not this server) are refused, and when the server listens only on this computer, requests addressed to
any other host name are refused too (DNS rebinding). Errors are JSON ({"error": "..."}).
"""
from __future__ import annotations

import argparse
import logging
from typing import Iterable, Optional
from urllib.parse import urlsplit

MAX_REQUEST_BYTES = 11 * 1024 * 1024  # bytes; the OCR endpoint accepts files up to 10 MB
# waitress's own body limit: above MAX_REQUEST_BYTES, so that bodies up to it get the app's JSON 413 (Flask
# refuses them from the Content-Length) rather than waitress's plain-text one. Bodies are still bounded.
SERVER_MAX_BODY_BYTES = 32 * 1024 * 1024
LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")
SERVER_THREADS = 8
CHANNEL_TIMEOUT = 60  # seconds an idle or half-sent connection is kept

log = logging.getLogger("ocr_scanner.server")


def _hostname(netloc: str) -> str:
    try:
        return (urlsplit("//" + netloc).hostname or "").lower()
    except ValueError:
        return ""


def create_app(allowed_hosts: Optional[Iterable[str]] = None):
    """The Flask app with the OCR blueprint. allowed_hosts: host names requests may be addressed to (None: any)."""
    from flask import Flask, Response, jsonify, request
    from werkzeug.exceptions import HTTPException

    from ocr_scanner.api import ocr_bp

    hosts = None if allowed_hosts is None else {h.lower() for h in allowed_hosts}
    app = Flask(__name__, static_folder=None)
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_BYTES
    app.register_blueprint(ocr_bp)

    @app.before_request
    def same_site_only():
        if hosts is not None and _hostname(request.host) not in hosts:
            return Response("This server only answers requests addressed to this computer.", status=421,
                            mimetype="text/plain")
        origin = request.headers.get("Origin")
        if origin and request.path.startswith("/api/"):
            o = urlsplit(origin)
            if o.scheme not in ("http", "https") or o.netloc.lower() != request.host.lower():
                return jsonify({"error": "Requests from other websites are not accepted."}), 403
        return None

    @app.errorhandler(HTTPException)
    def http_error(err):
        if err.code == 413:
            message = f"The upload is too large (at most {MAX_REQUEST_BYTES // (1024 * 1024)} MB per request)."
        elif err.code == 404:
            message = "Not found."
        else:
            message = err.description or err.name
        resp = jsonify({"error": message})
        resp.status_code = err.code or 500
        if getattr(err, "valid_methods", None):
            resp.headers["Allow"] = ", ".join(err.valid_methods)
        return resp

    @app.errorhandler(Exception)
    def unexpected_error(err):
        if isinstance(err, HTTPException):
            return http_error(err)
        log.exception("Unexpected error on %s", request.path)
        return jsonify({"error": "Internal server error."}), 500

    @app.after_request
    def headers(resp):
        resp.headers.setdefault("X-Content-Type-Options", "nosniff")
        resp.headers.setdefault("Cache-Control", "no-store")
        return resp

    return app


def waitress_options() -> dict:
    """The settings main() starts waitress with (besides host and port)."""
    return {"threads": SERVER_THREADS, "channel_timeout": CHANNEL_TIMEOUT,
            "max_request_body_size": SERVER_MAX_BODY_BYTES, "ident": None}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ocr-scanner serve", description="Serve the OCR HTTP API.")
    ap.add_argument("--host", default="127.0.0.1", help="address to listen on (default 127.0.0.1: this computer only)")
    ap.add_argument("--port", type=int, default=8000)
    a = ap.parse_args(argv)
    if not 0 < a.port < 65536:
        ap.error("--port must be 1..65535")
    try:
        import flask  # noqa: F401
    except ImportError:
        print("ocr-scanner serve needs the [server] extra: pip install 'ocr-scanner[server]'")
        return 2
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    app = create_app(allowed_hosts=LOOPBACK_HOSTS if a.host in LOOPBACK_HOSTS else None)
    from ocr_scanner.api import availability, pipeline_info
    ok, reason = availability()
    print(f"OCR API on http://{a.host}:{a.port}/api/ocr  ({'ready' if ok else 'not available: ' + str(reason)}; "
          f"pipeline {pipeline_info()['pipeline']})")
    try:
        from waitress import serve
    except ImportError:
        print("Note: waitress is not installed, so Flask's development server is used.")
        app.run(host=a.host, port=a.port, debug=False, threaded=True)
        return 0
    serve(app, host=a.host, port=a.port, **waitress_options())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
