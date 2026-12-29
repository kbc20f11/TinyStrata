"""Serve TinyStrata's optional browser UI and relay its API over loopback."""
from __future__ import annotations

import argparse
import http.client
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import select
import socket
import sys
import threading
import time
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from ui.chat_history import HistoryStore, handle_history
from ui.calculator import calculate
from ui.launch import backend_revision
from ui.sandbox_runtime import RuntimeCache
from ui.startup import StartupStatus
from ui.tool_settings import ToolSettings
from ui.web_search import SearchError, SearchService
from ui.web_page import TIMEOUT as PAGE_TIMEOUT, PageError, PageService, WebRequestGate

APP_ID = "tinystrata-ui"
WEB = Path(__file__).resolve().parent / "web"
HOP_HEADERS = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
               "te", "trailer", "transfer-encoding", "upgrade", "proxy-connection"}
API_ROUTES = {"/health", "/metrics", "/mcp", "/settings", "/config", "/load", "/unload",
              "/props", "/slots", "/models"}


def port_number(value):
    port = int(value)
    if not 1 <= port <= 65535:
        raise argparse.ArgumentTypeError("expected a port from 1 to 65535")
    return port


def _setup_running(path):
    """Only a definitive absence lets the user retry. Never act on a process."""
    import psutil

    try:
        for proc in psutil.process_iter(["name"]):
            if (proc.info["name"] or "").casefold() != path.name.casefold():
                continue
            try:
                exe = proc.exe()
                if not exe or Path(exe) == path:
                    return True
            except psutil.NoSuchProcess:
                continue
    except (OSError, psutil.Error):
        return True
    return False


class UIServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False

    def __init__(self, port, api_port, data_dir=None, *, retry_api_key=None):
        self.api_port = api_port
        # Freeze this at startup: edited on-disk sources must not make an old
        # Python process claim that its loaded backend is already up to date.
        self.backend_revision = backend_revision(ROOT)
        self.data_dir = Path(data_dir or ROOT.with_name(ROOT.name + "-work") / "runtime" / "ui").resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.chat_history = HistoryStore(self.data_dir / "chat-history.sqlite3")
        self.tool_settings = ToolSettings(self.data_dir / "search-settings.json")
        self.search = SearchService()
        self.pages = PageService()
        self.web_gate = WebRequestGate()
        self.sandbox_runtime = RuntimeCache(self.data_dir / "python-runtime")
        self.updater = self.update_pipe = None
        self.update_lock = threading.Lock()
        self.update_exe = None
        self.next_update_probe = 0
        super().__init__(("127.0.0.1", port), Handler)
        self.startup = StartupStatus(ROOT, self.data_dir, self.server_port, api_port,
                                     retry_api_key=retry_api_key)

    def enable_updates(self, handle):
        import msvcrt
        from portable_ui import WORK, installed_backend
        from serve import PRODUCT_PRERELEASE, PRODUCT_VERSION
        from ui.desktop_update import DesktopUpdate

        self.update_pipe = os.fdopen(msvcrt.open_osfhandle(handle, os.O_WRONLY | os.O_BINARY), "wb", buffering=0)
        self.updater = DesktopUpdate(WORK / "runtime" / "ui" / "updates", installed_backend(), PRODUCT_VERSION,
                                     prerelease=PRODUCT_PRERELEASE)
        self.updater.start()

    def update_status(self):
        with self.update_lock:
            if not self.updater:
                return {"state": "unsupported"}
            # Setup's ready event closes this UI on success. If the exact EXE
            # disappeared first, the launch failed or the user cancelled it.
            if self.update_exe and time.monotonic() >= self.next_update_probe:
                self.next_update_probe = time.monotonic() + 2
                if not _setup_running(self.update_exe):
                    self.update_exe = None
                    self.updater.install_failed()
            return self.updater.public()

    def update_action(self, body):
        with self.update_lock:
            if self.update_exe:
                raise RuntimeError("更新を実行しています。")
            if body == {"action": "check"}:
                return self.updater.check()
            if (set(body) == {"action", "enabled"} and body["action"] == "auto"
                    and type(body["enabled"]) is bool):
                return self.updater.set_auto(body["enabled"])
            if body != {"action": "install"}:
                raise ValueError("更新操作が正しくありません。")
            item = self.updater.prepare_install()
            # No caller-supplied URL, path, command, hash or version reaches the host.
            request = f"{item['version']} {item['sha256']}\n".encode("ascii")
            try:
                if self.update_pipe.write(request) != len(request):
                    raise OSError("Incomplete update request")
            except (OSError, ValueError):
                self.updater.install_failed()
                raise OSError("Setup unavailable") from None
            self.update_exe = self.updater.directory / item["version"] / "TinyStrataUISetup.exe"
            self.next_update_probe = time.monotonic() + 10
            return self.updater.public()

    def server_close(self):
        try:
            if self.updater:
                self.updater.close()
            if self.update_pipe:
                self.update_pipe.close()
            self.web_gate.close()
            self.search.close()
        finally:
            try:
                self.pages.close()
            finally:
                super().server_close()


class Handler(SimpleHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "TinyStrataUI/1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(WEB), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        super().end_headers()

    def local_request(self):
        hosts = {f"127.0.0.1:{self.server.server_port}", f"localhost:{self.server.server_port}"}
        if self.headers.get("Host", "").lower() not in hosts:
            self.send_error(403, "Use this UI's loopback address")
            return False
        origin = self.headers.get("Origin", "").rstrip("/").lower()
        if origin and origin not in {"http://" + host for host in hosts}:
            self.send_error(403, "Use this UI's own page")
            return False
        return True

    def dispatch(self):
        if not self.local_request():
            return
        parsed = urlsplit(self.path)
        if parsed.scheme or parsed.netloc:
            self.send_error(400, "Expected a local request path")
            return
        path = parsed.path
        if path.startswith("/local-ui/") or path.startswith("/sandbox-runtime/"):
            self.connection.settimeout(20)
            if self.command in {"POST", "PUT", "PATCH", "DELETE"} and self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
                self.close_connection = True
                self.json_response(415, {"error": {"message": "Expected application/json"}})
                return
            try:
                if self.startup_status(path):
                    return
                if handle_history(self, path):
                    return
                if self.local_tools(path):
                    return
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, socket.timeout):
                self.close_connection = True
                return
            self.send_error(404)
            return
        if path == "/local-ui-health" and self.command in {"GET", "HEAD"}:
            body = json.dumps({"app": APP_ID, "pid": os.getpid(), "status": "ok",
                               "api_port": self.server.api_port,
                               "backend_revision": self.server.backend_revision,
                               "python_executable": str(Path(sys.executable).resolve()),
                               "source_dir": str(ROOT), "data_dir": str(self.server.data_dir),
                               "api": f"http://127.0.0.1:{self.server.api_port}/v1"}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)
        elif path in {"/monitor", "/monitor.html"} and self.command in {"GET", "HEAD"}:
            self.send_response(302)
            self.send_header("Location", "/#monitor")
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif path in API_ROUTES or path.startswith(("/v1/", "/api/", "/tool-media/")):
            self.relay()
        elif self.command in {"GET", "HEAD"}:
            self.asset(path)
        else:
            self.send_error(405)

    def json_response(self, status, value, extra_headers=None):
        data = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        for key, value in (extra_headers or {}).items():
            self.send_header(key, str(value))
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def startup_status(self, path):
        if path == "/local-ui/startup" and self.command in {"GET", "HEAD"}:
            self.json_response(200, self.server.startup.status())
            return True
        if path != "/local-ui/startup/retry" or self.command != "POST":
            return False
        try:
            if self.json_body(maximum=256):
                raise ValueError("The retry request must be empty")
        except ValueError as error:
            self.json_response(400, {"error": {"message": str(error)}})
            return True
        try:
            accepted = self.server.startup.retry()
        except OSError:
            self.json_response(503, {"error": {"message": "TinyStrata could not start again"}})
        else:
            if accepted:
                self.json_response(202, {"phase": "starting"})
            else:
                self.json_response(409, {"error": {"message": "Retry is not available for this startup"}})
        return True

    def json_body(self, maximum=131072):
        if self.headers.get("Transfer-Encoding", "identity").lower() != "identity":
            self.close_connection = True
            raise ValueError("Content-Length is required")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= maximum:
                raise ValueError()
            data = self.rfile.read(length)
            if len(data) != length:
                raise ValueError()
            body = json.loads(data)
        except (ValueError, UnicodeError, RecursionError):
            self.close_connection = True
            raise ValueError("Invalid JSON request") from None
        if not isinstance(body, dict):
            raise ValueError("Expected a JSON object")
        return body

    def cancellable(self, function):
        """Notice a browser abort while a bounded provider/download is running."""
        cancel, box = threading.Event(), {}
        def work():
            try:
                box["value"] = function(cancel)
            except Exception as error:
                box["error"] = error
        worker = threading.Thread(target=work, daemon=True)
        worker.start()
        try:
            while worker.is_alive():
                worker.join(0.2)
                if not worker.is_alive():
                    break
                readable, _, _ = select.select([self.connection], [], [], 0)
                if readable and not self.connection.recv(1, socket.MSG_PEEK):
                    self.close_connection = True
                    cancel.set()
                    return None
            if "error" in box:
                raise box["error"]
            return box.get("value")
        finally:
            cancel.set()

    def desktop_update(self):
        if self.command in {"GET", "HEAD"}:
            self.json_response(200, self.server.update_status())
            return
        if self.command != "POST" or not self.server.updater:
            self.close_connection = True
            self.send_error(405)
            return
        if (self.headers.get("Origin") != f"http://127.0.0.1:{self.server.server_port}"
                or self.headers.get("Sec-Fetch-Site") != "same-origin"):
            self.close_connection = True
            self.send_error(403)
            return
        body = self.json_body(256)
        try:
            result = self.server.update_action(body)
        except RuntimeError as error:
            self.json_response(409, {"error": {"message": str(error)}})
        except OSError:
            self.json_response(503, {"error": {"message": "更新の準備に失敗しました。"}})
        else:
            self.json_response(200, result)

    def local_tools(self, path):
        def web_request(service, value, cancel, *, page=False):
            settings = self.server.tool_settings.read()
            deadline = time.monotonic() + PAGE_TIMEOUT if page else None
            with self.server.web_gate.acquire(settings["max_concurrency"], cancel):
                return service(value, settings=settings, cancel=cancel, **({"deadline": deadline} if page else {}))

        try:
            if path == "/local-ui/update":
                self.desktop_update()
            elif path == "/local-ui/settings":
                if self.command in {"GET", "HEAD"}:
                    self.json_response(200, self.server.tool_settings.public())
                elif self.command == "PUT":
                    self.json_response(200, self.server.tool_settings.update(self.json_body()))
                else:
                    self.send_error(405)
            elif path == "/local-ui/calculate" and self.command == "POST":
                body = self.json_body(12288)
                if set(body) != {"expression"}:
                    raise ValueError("Expected only an arithmetic expression")
                self.json_response(200, calculate(body["expression"]))
            elif path == "/local-ui/search" and self.command == "POST":
                body = self.json_body(4096)
                if set(body) - {"query"}:
                    raise ValueError("Expected only a search query")
                result = self.cancellable(lambda cancel: web_request(self.server.search.search, body.get("query"), cancel))
                if result is not None:
                    self.json_response(200, result)
            elif path == "/local-ui/webpage" and self.command == "POST":
                body = self.json_body(12288)
                if set(body) != {"url"}:
                    raise ValueError("Expected only a public webpage URL")
                result = self.cancellable(lambda cancel: web_request(self.server.pages.read, body["url"], cancel, page=True))
                if result is not None:
                    self.json_response(200, result)
            elif path == "/local-ui/sandbox" and self.command in {"GET", "HEAD"}:
                self.json_response(200, self.server.sandbox_runtime.status())
            elif path == "/local-ui/sandbox/prepare" and self.command == "POST":
                self.json_body(256)
                result = self.cancellable(self.server.sandbox_runtime.prepare)
                if result is not None:
                    self.json_response(200, result)
            elif path.startswith("/sandbox-runtime/") and self.command in {"GET", "HEAD"}:
                parts = path.removeprefix("/sandbox-runtime/").split("/")
                target = self.server.sandbox_runtime.asset(*parts) if len(parts) == 2 else None
                if target is None:
                    self.send_error(404)
                else:
                    with target.open("rb") as source:
                        self.send_response(200)
                        self.send_header("Content-Type", "application/wasm" if target.suffix == ".wasm" else self.guess_type(str(target)))
                        self.send_header("Content-Length", str(target.stat().st_size))
                        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
                        self.end_headers()
                        if self.command != "HEAD":
                            self.copyfile(source, self.wfile)
            else:
                return False
        except PageError as error:
            self.json_response(429 if error.code == "busy" else 400 if error.code in {"invalid_url", "blocked_address"} else 503,
                               {"error": error.to_dict()})
        except SearchError as error:
            self.json_response(429 if error.code in {"rate_limited", "busy", "quota_exceeded"} else 400 if error.code == "invalid_query" else 503,
                               {"error": error.to_dict()}, {"Retry-After": error.retry_after} if error.retry_after is not None else None)
        except ValueError as error:
            self.json_response(400, {"error": {"message": str(error)}})
        except (OSError, TimeoutError):
            self.json_response(503, {"error": {"message": "The local tool is unavailable; try again later"}})
        return True

    def asset(self, path):
        if path == "/":
            relative = "index.html"
        elif path == "/startup":
            relative = "startup.html"
        elif path == "/sw.js":
            relative = "sw.js"       # Retire the earlier local chat UI's root worker.
        elif path.startswith("/web/"):
            relative = unquote(path[5:])
        elif path.startswith("/fonts/"):
            relative = "fonts/" + unquote(path[7:])
        else:
            self.send_error(404)
            return
        # Open the checked path directly: SimpleHTTPRequestHandler would decode
        # a second time, which could turn an encoded filename into traversal.
        try:
            target = (WEB / relative).resolve()
            if not target.is_relative_to(WEB.resolve()) or not target.is_file():
                self.send_error(404)
                return
            source = target.open("rb")
        except (OSError, ValueError):
            self.send_error(404)
            return
        with source:
            try:
                self.send_response(200)
                self.send_header("Content-Type", self.guess_type(str(target)))
                if path == "/sw.js":
                    self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(os.fstat(source.fileno()).st_size))
                self.end_headers()
                if self.command != "HEAD":
                    self.copyfile(source, self.wfile)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                self.close_connection = True

    def relay(self):
        if self.headers.get("Transfer-Encoding", "identity").lower() != "identity":
            self.send_error(400, "Content-Length is required")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 <= length <= 64 * 1024 * 1024:
                raise ValueError
        except ValueError:
            self.send_error(400, "Invalid Content-Length")
            return
        self.connection.settimeout(900)
        body = self.rfile.read(length) if length else None
        if body is not None and len(body) != length:
            self.close_connection = True
            return
        nominated = {part.strip().lower() for part in self.headers.get("Connection", "").split(",")}
        blocked = HOP_HEADERS | nominated | {"content-length"}
        headers = {key: value for key, value in self.headers.items() if key.lower() not in blocked}
        # The API's mutation checks require the page's Host and Origin to agree.
        headers["Host"] = self.headers["Host"]
        headers["Connection"] = "close"
        if body is not None:
            headers["Content-Length"] = str(len(body))
        upstream = http.client.HTTPConnection("127.0.0.1", self.server.api_port, timeout=900)
        response, sent = None, False
        try:
            upstream.request(self.command, self.path, body=body, headers=headers)
            response = upstream.getresponse()
            self.send_response(response.status, response.reason)
            nominated = {part.strip().lower() for part in response.getheader("Connection", "").split(",")}
            for key, value in response.getheaders():
                if key.lower() not in HOP_HEADERS | nominated | {"server", "date"}:
                    self.send_header(key, value)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            sent = True
            if self.command != "HEAD":
                # read1 returns available SSE bytes rather than waiting for a
                # full buffer, so the UI can update while generation is active.
                while chunk := response.read1(65536):
                    self.wfile.write(chunk)
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True
        except (OSError, http.client.HTTPException) as error:
            self.log_error("TinyStrata relay: %s", error)
            if not sent:
                self.send_error(502, "TinyStrata is unavailable; run run-ui.bat")
            self.close_connection = True
        finally:
            if response is not None:
                response.close()
            upstream.close()

    do_GET = do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = dispatch


def main():
    from ui.stdio import configure_utf8_stdio

    configure_utf8_stdio()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=port_number, default=3000)
    parser.add_argument("--api-port", type=port_number, default=18080)
    parser.add_argument("--data-dir", type=Path, help="Private UI history, settings and Python runtime directory")
    args = parser.parse_args()
    if args.port == args.api_port:
        parser.error("the UI and API must use different ports")
    # Search and page workers inherit this environment. Only the original
    # launcher can need the TinyStrata key again, on a browser startup retry.
    os.environ.pop("STRATA_API_KEY", None)
    retry_api_key = os.environ.pop("TINYSTRATA_API_KEY", None)
    update_pipe = os.environ.pop("TINYSTRATA_UPDATE_PIPE", None)
    with UIServer(args.port, args.api_port, args.data_dir, retry_api_key=retry_api_key) as server:
        if update_pipe and os.name == "nt":
            server.enable_updates(int(update_pipe))
        print(f"TinyStrata: http://127.0.0.1:{server.server_port}", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
