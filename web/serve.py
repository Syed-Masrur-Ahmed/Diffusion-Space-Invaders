"""Serve web/ on localhost with the headers that let ONNX Runtime Web use several WASM threads.

    python web/serve.py            # then open http://localhost:8765 (site) or /dev.html (benchmarks)

Multi-threaded WASM needs SharedArrayBuffer, which browsers only allow on cross-origin isolated pages
(COOP same-origin + COEP require-corp). The CDN script is loaded with crossorigin, so it still loads.
"""

import functools
import http.server
from pathlib import Path


class Handler(http.server.SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        super().end_headers()


if __name__ == "__main__":
    handler = functools.partial(Handler, directory=str(Path(__file__).resolve().parent))
    print("serving web/ at http://localhost:8765 (Ctrl+C stops)")
    http.server.ThreadingHTTPServer(("localhost", 8765), handler).serve_forever()
