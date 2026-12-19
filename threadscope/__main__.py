import argparse
import json
import os
import secrets
import socket
import sys
from pathlib import Path

from .mining import analyse


def app_for(report, token):
    from fastapi import FastAPI, Header, HTTPException
    from fastapi.responses import HTMLResponse
    from starlette.middleware.trustedhost import TrustedHostMiddleware

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(
        TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
    )

    @app.middleware("http")
    async def private(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'none'; connect-src 'self'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'"
        )
        return response

    @app.get("/")
    def home():
        return HTMLResponse(Path(__file__).with_name("dashboard.html").read_text("utf-8"))

    @app.get("/api/report")
    def data(authorization: str = Header(default="")):
        if not secrets.compare_digest(authorization, "Bearer " + token):
            raise HTTPException(403)
        return report

    return app


def saved_report(path):
    """Return a report written by --output, or None if this is an export."""
    if not path.is_file():
        return None
    with path.open("rb") as f:
        if f.read(9) != b'{"stats":':
            return None
        f.seek(0)
        return json.load(f)


def check_port(port):
    """Fail before a long analysis, not after it."""
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise ValueError(f"Port {port} is already in use. Try --port {port + 1}")


def main():
    # Windows consoles often default to an encoding without arrows or emoji.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    try:
        run()
    except (OSError, ValueError) as e:
        sys.exit(f"threadscope: {e}")


def run():
    p = argparse.ArgumentParser(description="Analyse a local ChatGPT export")
    p.add_argument("command", choices=["serve", "analyse"])
    p.add_argument(
        "source", type=Path, help="export ZIP, folder, JSON file or saved report"
    )
    p.add_argument("--semantic", action="store_true")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--topics", type=int)
    group.add_argument("--density", type=int, metavar="MIN_CLUSTER_SIZE")
    p.add_argument("--threshold", type=float)
    p.add_argument("--include-long", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument(
        "--open", action="store_true", help="open the dashboard in a browser"
    )
    a = p.parse_args()
    if a.topics is not None and a.topics < 1:
        p.error("Choose at least one topic")
    if a.command == "serve":
        check_port(a.port)
    if a.output and a.output.exists():
        p.error(f"{a.output} already exists")
    result = saved_report(a.source)
    if result is None:
        result = analyse(
            a.source,
            a.semantic,
            a.topics,
            a.threshold,
            a.include_long,
            a.density,
            progress=lambda message: print(message, file=sys.stderr, flush=True),
        )
    print(
        len(result["rows"]),
        "messages |",
        len(result["questions"]),
        "repeated question groups |",
        result["stats"],
    )
    if a.output:
        with os.fdopen(
            os.open(a.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600),
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(result, f, ensure_ascii=False)
    if a.command == "serve":
        import uvicorn

        key = secrets.token_urlsafe()
        url = f"http://127.0.0.1:{a.port}/#{key}"
        print(f"Private dashboard {url}", flush=True)
        if a.open:
            import threading
            import webbrowser

            threading.Timer(1, webbrowser.open, [url]).start()
        uvicorn.run(
            app_for(result, key), host="127.0.0.1", port=a.port, access_log=False
        )
    elif not a.output:
        for field in ["corrections", "topics", "questions", "sequences"]:
            print(field.upper())
            for group in result[field][:10]:
                print(group["threads"], group["label"][:120])


if __name__ == "__main__":
    main()
