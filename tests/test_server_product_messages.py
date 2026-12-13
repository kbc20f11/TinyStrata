"""TinyStrata-facing API labels and guidance must stay separate from native diagnostics."""
import http.client
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from serve import mcp, server


class ServerProductMessages(unittest.TestCase):
    def setUp(self):
        tok = server.ByteTokenizer()
        self.engine = server.MockEngine(tok, "確認済み", max_context=8192)
        self.engine.info = {"engine": "0.1.73", "version": "0.1.73"}
        template = server.ChatTemplate(server.ROOT / "serve/chat_template.jinja")
        svc = server.Service(self.engine, tok, template, model_name="test-model")
        self.http = server.Server(("127.0.0.1", 0), server.make_handler(svc))
        thread = threading.Thread(target=self.http.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(self.http.shutdown)

    def request(self, path, body=None, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.http.server_port, timeout=5)
        try:
            conn.request("POST" if body is not None else "GET", path, json.dumps(body) if body is not None else None,
                         {"Content-Type": "application/json", **headers})
            response = conn.getresponse()
            return response.status, json.loads(response.read())
        finally:
            conn.close()

    def test_product_label_does_not_replace_native_diagnostics(self):
        status, props = self.request("/props")
        self.assertEqual(status, 200)
        self.assertEqual(props["build_info"], "TinyStrata v1.0.0.0")
        self.assertEqual(props["model_alias"], "test-model")
        status, metrics = self.request("/metrics")
        self.assertEqual(status, 200)
        self.assertEqual(metrics["engine"]["version"], "0.1.73")
        self.assertEqual(metrics["engine"]["engine"], "0.1.73")
        self.engine.info.clear()
        self.assertEqual(self.request("/props")[1]["build_info"], props["build_info"])

    def test_redirected_windows_diagnostics_do_not_interrupt_an_http_response(self):
        with io.TextIOWrapper(io.BytesIO(), encoding="cp1252", errors="strict") as output:
            with redirect_stdout(output):
                status, result = self.request("/props", Host="untrusted.invalid")
            self.assertEqual(status, 403)
            self.assertIn("DNS リバインディング", result["error"]["message"])
            self.assertIn(b"untrusted.invalid", output.buffer.getvalue())
            self.assertEqual(output.encoding, "cp1252")
        self.assertEqual(self.request("/props")[0], 200)

    def test_rejections_keep_access_checks_and_allow_a_corrected_request(self):
        status, result = self.request("/props", Host="untrusted.invalid")
        self.assertEqual(status, 403)
        self.assertIn("DNS リバインディング", result["error"]["message"])
        status, result = self.request("/unload", {"model": "test-model"}, Origin="https://untrusted.invalid")
        self.assertEqual(status, 403)
        self.assertIn("trusted_origins", result["error"]["message"])
        body = {"model": "test-model", "messages": [{"role": "user", "content": "照合してください。" * 100}],
                "chat_template_kwargs": {"enable_thinking": False}}
        status, result = self.request("/v1/chat/completions", dict(body, max_tokens=8192))
        self.assertEqual(status, 400)
        self.assertIn("fit_max_tokens", result["error"]["message"])
        self.assertNotIn("strata-<model>", result["error"]["message"])
        status, result = self.request("/v1/chat/completions", dict(body, max_tokens=128))
        self.assertEqual(status, 200)
        self.assertEqual(result["choices"][0]["message"]["content"], "確認済み")


class McpProductMessages(unittest.TestCase):
    def test_http_initialize_identifies_tinystrata_and_keeps_peer_metadata(self):
        calls = []

        class Peer(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.headers, request))
                if "id" not in request:
                    self.send_response(202)
                    self.end_headers()
                    return
                results = {"initialize": {"protocolVersion": mcp.PROTOCOL,
                                          "serverInfo": {"name": "fixture", "version": "2.5.1"}},
                           "tools/list": {"tools": [{"name": "echo"}]},
                           "tools/call": {"content": [{"type": "text", "text": "照合結果 15 件"}]}}
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(json.dumps({"jsonrpc": "2.0", "id": request["id"],
                                             "result": results[request["method"]]}).encode())

        http = HTTPServer(("127.0.0.1", 0), Peer)
        thread = threading.Thread(target=http.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        self.addCleanup(http.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(http.shutdown)
        cfg = {"url": f"http://127.0.0.1:{http.server_port}/mcp"}
        client = mcp.McpServer("fixture", cfg, {"start_timeout_s": 3})
        self.addCleanup(client.close)
        self.assertTrue(client.start(), client.error)
        self.assertEqual(client.info["version"], "2.5.1")
        result = client.call("echo", {"text": "照合結果 15 件"}, 3)
        self.assertEqual(result["content"][0]["text"], "照合結果 15 件")
        self.assertEqual([req["method"] for _, req in calls],
                         ["initialize", "notifications/initialized", "tools/list", "tools/call"])
        self.assertEqual(calls[0][1]["params"]["clientInfo"],
                         {"name": "tinystrata", "title": "TinyStrata", "version": "1.0.0.0"})
        self.assertEqual(calls[-1][0]["MCP-Protocol-Version"], mcp.PROTOCOL)
        self.assertEqual(calls[-1][0]["User-Agent"], "TinyStrata/1.0.0.0")
        override = mcp.HttpTransport("fixture", dict(cfg, headers={"User-Agent": "custom"}))
        self.assertEqual(override._headers()["User-Agent"], "custom")

    def test_legacy_sse_rejection_explains_supported_transport(self):
        with self.assertRaisesRegex(SystemExit, "TinyStrata.*Streamable HTTP"):
            mcp.servers_from({"fixture": {"url": "https://example.invalid", "type": "sse"}}, "config")


class NativeErrorMessages(unittest.TestCase):
    def test_start_failure_keeps_native_log_and_displays_the_relevant_cause(self):
        def start(description, command, **kwargs):
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            python = str(Path(sys.base_prefix) / "python.exe") if os.name == "nt" else sys.executable
            code = ("import sys\n"
                    "print('ERR mtp: cannot open 日本語/dense.txt (run tools/mtp_rt.py)')\n"
                    "print('strata generate: this engine has no code for GPU (sm_86): unsupported - rebuild it for "
                    "this card (setup does: START-HERE.bat --setup)', file=sys.stderr)\n"
                    "sys.exit(1)")
            return subprocess.Popen([python, "-I", "-X", "utf8", "-c", code], **kwargs)

        with tempfile.TemporaryDirectory() as folder, patch.object(server, "popen", side_effect=start):
            log = Path(folder) / "engine.log"
            with self.assertRaises(server.EngineDied) as error:
                server.StrataEngine("fixture", ["--max-context", "8192"], log=str(log))
            self.assertIn("START-HERE.bat", log.read_text(encoding="utf-8"))
            self.assertIn("sm_86", str(error.exception))
            self.assertIn("日本語/dense.txt", str(error.exception))
            self.assertNotRegex(str(error.exception), r"START-HERE|mtp_rt\.py|--setup")

    def test_mtp_summary_preserves_current_vram_figures_and_original_log(self):
        previous = b"strata mtp: the draft head over 42 tokens needs 999 MiB of VRAM.\n"
        current = (b"strata mtp: the draft head over 512 tokens needs 78 MiB of VRAM, 12 MiB free.\n"
                   b"strata mtp: hint: a smaller draft vocabulary needs less VRAM: START-HERE.bat --draft-vocab en "
                   b"or ./setup.sh --draft-vocab en (strata-*.json)\n"
                   b"ERR mtp: the draft head does not fit\n")
        with tempfile.TemporaryDirectory() as folder:
            log = Path(folder) / "engine.log"
            log.write_bytes(previous + current)
            for summarize in (server.start_failure_hint, server.start_log_tail):
                text = summarize(log, len(previous))
                self.assertIn("78 MiB", text)
                self.assertIn("12 MiB", text)
                self.assertNotIn("999 MiB", text)
                self.assertNotRegex(text, r"START-HERE|setup\.sh|draft-vocab|strata-\*")
            self.assertEqual(log.read_bytes(), previous + current)

    def test_native_diagnostics_keep_paths_and_device_names(self):
        for raw, keep in (
            ("mtp: cannot open 日本語/dense.txt (run tools/mtp_rt.py)", "日本語/dense.txt"),
            ("this engine has no code for GPU (sm_86): unsupported - rebuild it for this card "
             "(setup does: START-HERE.bat --setup)", "sm_86"),
            ("gfx1200 is not an architecture this Strata engine was compiled for (gfx1201); "
             "compile it for this card (./setup.sh --backend hip, docs/AMD_HIP.md)", "gfx1200"),
            ("a DLL it imports is missing from the engine's folder (rocm_kpack.dll); "
             "run START-HERE.bat again (0.1.40.3 and later copy them)", "rocm_kpack.dll"),
            ("VRAM short by 95 MiB, the English draft subset (setup --draft-vocab en; "
             "the draft head takes 550 MiB now)", "550 MiB"),
        ):
            text = server.native_error_summary(raw)
            self.assertIn(keep, text)
            self.assertNotRegex(text, r"START-HERE|setup\.sh|draft-vocab|mtp_rt\.py|docs/")
        other = "ERR 未知の診断例 C:/日本語/setup.sh 番号 12345"
        self.assertEqual(server.native_error_summary(other), other)

    def test_launch_policy_refusal_and_support_destination(self):
        for code in (4551, 1260):
            error = OSError()
            error.winerror = code
            with patch.object(server, "start_contained", side_effect=error), self.assertRaises(OSError) as raised:
                server.popen("画像エンコーダー", ["tinystrata-vision.exe"])
            self.assertIn(str(code), str(raised.exception))
            self.assertIn("管理者", str(raised.exception))
            self.assertNotRegex(str(raised.exception), "turn .* off|無効|オフ|setup")
        engine = object.__new__(server.StrataEngine)
        engine.log_path = None
        engine.proc = SimpleNamespace(poll=lambda: 1)
        engine.last_err = "ERR init: test"
        for message in (server.start_exit_note(0xC000001D), engine.death_note()):
            self.assertIn("https://github.com/kbc20f11/TinyStrata/issues", message)
            self.assertNotIn("Niko1221", message)

    def test_memory_advice_does_not_point_to_an_unrelated_installer(self):
        stream = io.StringIO()
        memory = SimpleNamespace(total=16 << 30, available=2 << 30)
        with patch("psutil.virtual_memory", return_value=memory), redirect_stdout(stream):
            server.warn_tight_ram(13 * 1024)
            server.warn_budget_over_ram(["--resident-budget-gib", "14"])
        text = stream.getvalue() + server.desktop_vram_note("hip", 64, [], True)
        self.assertIn("13.0 GiB", text)
        self.assertIn("14 GiB", text)
        self.assertIn("64 MiB", text)
        self.assertNotRegex(text, r"START-HERE|setup|IQ2_XS")


if __name__ == "__main__":
    unittest.main()
