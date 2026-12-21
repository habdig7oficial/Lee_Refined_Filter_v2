"""Static server for the demo with the headers that make the page cross-origin isolated
(needed by the threaded build: SharedArrayBuffer). Usage: python3 serve.py [port], then open
http://localhost:8000/www/ in a WebGPU browser (Chrome / Edge 113+, Safari 26+, Firefox 141+)."""
import functools
import http.server
import pathlib
import sys


class Handler(http.server.SimpleHTTPRequestHandler):
    extensions_map = {**http.server.SimpleHTTPRequestHandler.extensions_map, ".wasm": "application/wasm", ".js": "text/javascript"}

    def end_headers(self):
        self.send_header("Cross-Origin-Opener-Policy", "same-origin")
        self.send_header("Cross-Origin-Embedder-Policy", "require-corp")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()


port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
root = pathlib.Path(__file__).resolve().parent
print(f"serving {root} on http://localhost:{port}/www/")
http.server.ThreadingHTTPServer(("localhost", port), functools.partial(Handler, directory=str(root))).serve_forever()
