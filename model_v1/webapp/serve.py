#!/usr/bin/env python3
"""
Local Offline Static Server for Solvency II 3D Market Risk Failure Explorer.

Serves `/Users/mp/scr_thesis/model_v1/` as root so `/webapp/` loads directly
and fetches live JSON outputs from `/outputs/surface_3d_bundle.json` and
`/outputs/composite_validation.json` without duplicating data files.

Usage:
    /Users/mp/scr_thesis/.venv/bin/python model_v1/webapp/serve.py
    /Users/mp/scr_thesis/.venv/bin/python model_v1/webapp/serve.py --port 8055 --no-browser
"""

from __future__ import annotations

import argparse
import functools
import http.server
import mimetypes
import signal
import sys
import threading
import time
import webbrowser
from pathlib import Path


WEBAPP_DIR = Path(__file__).resolve().parent
MODEL_ROOT_DIR = WEBAPP_DIR.parent


class ModelV1RequestHandler(http.server.SimpleHTTPRequestHandler):
    """Static handler rooted at model_v1/ with clean cache control & MIME types."""

    extensions_map = {
        **http.server.SimpleHTTPRequestHandler.extensions_map,
        ".js": "application/javascript; charset=utf-8",
        ".mjs": "application/javascript; charset=utf-8",
        ".css": "text/css; charset=utf-8",
        ".json": "application/json; charset=utf-8",
        ".html": "text/html; charset=utf-8",
        ".svg": "image/svg+xml",
    }

    quiet_logs: bool = False

    def do_GET(self) -> None:
        # Redirect root URL cleanly to /webapp/
        if self.path in ("/", "/index.html"):
            self.send_response(302)
            self.send_header("Location", "/webapp/")
            self.end_headers()
            return
        super().do_GET()

    def end_headers(self) -> None:
        path_no_query = self.path.split("?", 1)[0]
        if path_no_query.startswith("/webapp/vendor/"):
            # Large vendored Plotly bundle can be cached locally for instant reloads
            self.send_header("Cache-Control", "public, max-age=86400")
        else:
            # Never serve stale JSON bundles or app code
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
            self.send_header("Pragma", "no-cache")
            self.send_header("Expires", "0")
        super().end_headers()

    def log_message(self, format: str, *args) -> None:
        if not self.quiet_logs:
            super().log_message(format, *args)


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def create_server(
    host: str = "127.0.0.1",
    port: int = 8050,
    quiet: bool = False,
) -> ReusableThreadingHTTPServer:
    """Create and bind a ThreadingHTTPServer rooted at model_v1/."""
    mimetypes.init()
    handler_cls = type(
        "ConfiguredModelV1Handler",
        (ModelV1RequestHandler,),
        {"quiet_logs": quiet},
    )
    handler = functools.partial(handler_cls, directory=str(MODEL_ROOT_DIR))
    return ReusableThreadingHTTPServer((host, port), handler)


def _open_browser_delayed(url: str, delay: float = 0.35) -> None:
    time.sleep(delay)
    try:
        webbrowser.open(url)
    except Exception:
        pass


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Serve Solvency II 3D Market Risk Failure Explorer (offline-ready)."
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Port number (default: 8050)")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the default browser",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress per-request HTTP access logs",
    )
    args = parser.parse_args()

    bundle_path = MODEL_ROOT_DIR / "outputs" / "surface_3d_bundle.json"
    val_path = MODEL_ROOT_DIR / "outputs" / "composite_validation.json"
    plotly_path = WEBAPP_DIR / "vendor" / "plotly.min.js"

    server = create_server(host=args.host, port=args.port, quiet=args.quiet)
    actual_port = server.server_address[1]
    url = f"http://{args.host}:{actual_port}/webapp/"

    def _handle_sigterm(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_sigterm)

    print("═" * 74)
    print("  Solvency II Standard Formula — 3D Market Risk Failure Explorer")
    print("═" * 74)
    print(f"  App URL      : {url}")
    print(f"  Static Root  : {MODEL_ROOT_DIR}")
    print(f"  Bundle JSON  : {'OK' if bundle_path.exists() else 'MISSING'} ({bundle_path.name})")
    print(f"  Valid. JSON  : {'OK' if val_path.exists() else 'MISSING'} ({val_path.name})")
    print(f"  Offline JS   : {'OK' if plotly_path.exists() else 'MISSING (CDN fallback)'}")
    print("  Press Ctrl+C to stop.")
    print("═" * 74, flush=True)

    if not args.no_browser:
        threading.Thread(target=_open_browser_delayed, args=(url,), daemon=True).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server cleanly...", flush=True)
    finally:
        server.server_close()

    return 0


if __name__ == "__main__":
    sys.exit(main())
