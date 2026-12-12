"""Minimal localhost static server used by the verifier.

ES modules and fetch() do not work from file://, so every check serves the
project on 127.0.0.1 with a random free port for the duration of the check.
"""

from __future__ import annotations

import contextlib
import http.server
import socketserver
import threading
from pathlib import Path
from typing import Iterator, Tuple


class _QuietHandler(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args) -> None:  # silence the test log
        pass


class _Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


@contextlib.contextmanager
def serve(directory: Path) -> Iterator[Tuple[str, int]]:
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise FileNotFoundError(f"not a directory: {directory}")

    handler = lambda *args, **kwargs: _QuietHandler(  # noqa: E731
        *args, directory=str(directory), **kwargs
    )
    with _Server(("127.0.0.1", 0), handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            host, port = httpd.server_address[:2]
            yield f"http://{host}:{port}", int(port)
        finally:
            httpd.shutdown()
            httpd.server_close()
            thread.join(timeout=3)
