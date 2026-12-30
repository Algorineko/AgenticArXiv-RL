"""Single-request localhost API for template rewriting with a local model."""

import json
from http.server import HTTPServer, BaseHTTPRequestHandler
from expansion.enrich import generate


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        import os

        endpoint = os.environ.pop("CHAT_URL")
        answer = generate(payload["messages"][0]["content"])
        os.environ["CHAT_URL"] = endpoint
        body = json.dumps(dict(choices=[dict(message=dict(content=answer))])).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    import os
    from threading import Thread
    from expansion.rewrite import variants
    from expansion.enrich import root

    if (root / "wording.json").exists():
        print(variants())
    else:
        with HTTPServer(("127.0.0.1", 0), Handler) as server:
            server.timeout = 90
            os.environ.pop("CHAT_URL", None)
            # The local generator must not call this endpoint recursively.
            import expansion.enrich as backend

            backend.local()
            os.environ["CHAT_URL"] = (
                "http://127.0.0.1:" + str(server.server_port) + "/v1/chat/completions"
            )
            os.environ["CHAT_MODEL"] = os.environ["LOCAL_QWEN"]
            os.environ["CHAT_KEY"] = ""
            worker = Thread(target=server.handle_request, daemon=True)
            worker.start()
            print(variants())
            worker.join()
