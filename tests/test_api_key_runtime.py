"""Local HTTP authentication across the three chat protocols and shared settings."""
from contextlib import ExitStack
import http.client
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import patch

from serve import server


QUESTION = "納品日はいつですか？"
ANSWER = "8月14日です。"
CHAT = {"messages": [{"role": "user", "content": QUESTION}], "max_tokens": 128}
ROUTES = {
    "/v1/chat/completions": CHAT,
    "/v1/messages?beta=true": CHAT,
    "/v1/responses": {"input": QUESTION, "max_output_tokens": 128},
}


class ApiKeyRuntime(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "テスト設定.json"
        self.path.write_text("{}", encoding="utf-8")
        self.listener = ExitStack()
        self.addCleanup(self.listener.close)

    def start(self, saved=None, dedicated=None, upstream="fixture-upstream"):
        self.listener.close()
        if saved is not None:
            self.path.write_text(json.dumps({"api_key": saved}), encoding="utf-8")
        argv = ["serve.server", "--engine", "mock", "--script", "</think>\n\n" + ANSWER,
                "--config", str(self.path), "--tokenizer", str(self.path.parent / "unused"),
                "--host", "127.0.0.1", "--port", "0"]

        # Run the normal startup path through key resolution, then serve its
        # actual handler on an OS-assigned port without hardware telemetry.
        class Ready(Exception):
            pass

        with patch.dict(os.environ), patch.object(sys, "argv", argv), \
                patch("serve.stdio.configure_utf8_stdio"), \
                patch.object(server, "serve", side_effect=Ready) as start:
            for name, value in (("STRATA_API_KEY", upstream), ("TINYSTRATA_API_KEY", dedicated)):
                os.environ.pop(name, None)
                if value is not None:
                    os.environ[name] = value
            with self.assertRaises(Ready):
                server.main()
        self.svc = start.call_args.args[0]
        listener = self.listener.enter_context(server.Server(("127.0.0.1", 0), server.make_handler(self.svc)))
        self.port = listener.server_port
        thread = threading.Thread(target=listener.serve_forever, args=(.01,), daemon=True)
        thread.start()
        self.listener.callback(thread.join, 3)
        self.listener.callback(listener.shutdown)

    def request(self, path, headers=None, body=None, expected=200):
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request("POST" if body is not None else "GET", path,
                               None if body is None else json.dumps(body),
                               {"Content-Type": "application/json", **(headers or {})})
            response = connection.getresponse()
            raw = response.read().decode()
            self.assertEqual(response.status, expected, raw[:250])
            self.assertNotIn("fixture-", raw)
            self.assertEqual(response.headers.get_content_charset(), "utf-8")
            if expected == 401:
                self.assertEqual(response.headers.get_content_type(), "application/json")
                self.assertEqual(json.loads(raw)["error"]["type"], "authentication_error")
            elif body and body.get("stream"):
                self.assertEqual(response.headers.get_content_type(), "text/event-stream")
            return raw
        finally:
            connection.close()

    def test_utf8_bearer_and_x_api_key(self):
        # Some Japanese characters end with a UTF-8 byte that looks like
        # whitespace when Python's HTTP parser maps it to Latin-1.
        keys = ["試験用-東京", "開発-α-🔑", "テストだ", "テストぅ", "café"]
        self.start(saved=keys)
        for key in keys:
            with self.subTest(last_byte=key.encode()[-1]):
                self.request("/v1/models", {"Authorization": b"Bearer " + key.encode()})
                self.request("/v1/models", {"x-api-key": key.encode()})
        self.request("/v1/models", {"Authorization": "Bearer café"})
        self.request("/v1/models", {"Authorization": "Bearer " + "別の値".encode().decode("latin-1")}, expected=401)

    def test_local_defaults_and_upstream_only(self):
        for upstream in (None, "fixture-upstream"):
            with self.subTest(upstream=bool(upstream)):
                self.start(upstream=upstream)
                self.assertIs(json.loads(self.request("/health"))["api_key"], False)
                raw = self.request("/v1/chat/completions", body=CHAT)
                self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], ANSWER)

    def test_chat_protocols_reject_before_generation_then_accept_both_keys(self):
        self.start(saved="fixture-saved", dedicated="fixture-a, fixture-b")
        for path, payload in ROUTES.items():
            with self.subTest(path=path):
                body = {"model": self.svc.model, **payload}
                stream = dict(body, stream=True)
                with patch.object(self.svc.engine, "generate") as generate:
                    for headers in ({}, {"Authorization": "Bearer fixture-upstream"},
                                    {"x-api-key": "fixture-saved"}, {"Authorization": "Bearer fixture-wrong"}):
                        self.request(path, headers, stream, 401)
                        self.request(path, headers, body, 401)
                    generate.assert_not_called()
                result = json.loads(self.request(path, {"Authorization": "Bearer fixture-a"}, body))
                self.assertIn(ANSWER, json.dumps(result, ensure_ascii=False))
                events = self.request(path, {"x-api-key": "fixture-b"}, stream)
                data = [json.loads(line[6:]) for line in events.splitlines()
                        if line.startswith("data: ") and line != "data: [DONE]"]
                if path == "/v1/chat/completions":
                    self.assertIn("data: [DONE]", events)
                    text = "".join(choice["delta"].get("content") or ""
                                   for event in data for choice in event["choices"])
                elif path.startswith("/v1/messages"):
                    self.assertEqual(data[-1]["type"], "message_stop")
                    text = "".join(event["delta"].get("text", "") for event in data
                                   if event["type"] == "content_block_delta")
                else:
                    self.assertEqual(data[-1]["type"], "response.completed")
                    text = "".join(event["delta"] for event in data if event["type"] == "response.output_text.delta")
                self.assertEqual(text, ANSWER)

    def test_shared_defaults_require_auth_and_leave_saved_keys_untouched(self):
        keys = ["fixture-first", "fixture-second"]
        self.start(saved=keys)
        first = {"x-api-key": keys[0]}
        second = {"Authorization": "Bearer " + keys[1]}
        self.assertIs(json.loads(self.request("/health"))["api_key"], True)
        for path in ("/settings", "/v1/status", "/status", "/props", "/slots", "/mcp"):
            with self.subTest(path=path):
                self.request(path, expected=401)
                self.request(path, first)
        body = {"defaults": {"temperature": 0.25}}
        self.request("/settings", {"x-api-key": "fixture-upstream"}, body, 401)
        self.assertFalse(json.loads(self.request("/settings", first))["shared"])
        self.request("/settings", second, body)
        self.request("/settings", body={"defaults": None}, expected=401)
        self.assertEqual(json.loads(self.request("/settings", first))["defaults"], body["defaults"])
        self.assertEqual(json.loads(self.path.read_text(encoding="utf-8")), {"api_key": keys})

        # A process-level override is temporary. Shared sampling settings must
        # survive both restarts without granting access with an obsolete key.
        self.start(dedicated="fixture-override")
        override = {"Authorization": "bearer fixture-override"}
        self.request("/settings", first, expected=401)
        self.assertEqual(json.loads(self.request("/settings", override))["defaults"], body["defaults"])
        self.start()
        self.request("/settings", override, expected=401)
        self.assertEqual(json.loads(self.request("/settings", second))["defaults"], body["defaults"])
        self.request("/settings", first, {"defaults": None})
        self.assertFalse(json.loads(self.request("/settings", second))["shared"])

    def test_token_count_uses_the_same_key_without_generating(self):
        self.start(saved=["fixture-single,key", "fixture-second"])
        with patch.object(self.svc.engine, "generate") as generate:
            for path, field in (("/v1/chat/token-count", "prompt_tokens"),
                                ("/v1/messages/count_tokens", "input_tokens")):
                with self.subTest(path=path):
                    self.request(path, body=CHAT, expected=401)
                    self.request(path, {"x-api-key": "fixture-single"}, CHAT, 401)
                    count = json.loads(self.request(path, {"X-Api-Key": "fixture-single,key"}, CHAT))
                    self.assertGreater(count[field], 0)
            generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
