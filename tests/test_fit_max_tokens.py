"""Request-local output limits through the real HTTP handlers and chat template."""
import http.client
import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from serve import frontend, server
from serve.model_switch import ModelBundle, ModelSwitcher
from serve.qwen4_runtime import MODEL as QWEN4


TOOL = {"name": "lookup", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}


class FitMaxTokens(unittest.TestCase):
    def start(self, *, context=65536, model=QWEN4, fit=False, force=False, script="OK"):
        tok = server.ByteTokenizer()
        self.engine = server.MockEngine(tok, script, max_context=context)
        self.engine.generate = Mock(wraps=self.engine.generate)
        template = server.ChatTemplate(server.ROOT / "serve/chat_template.jinja")
        self.svc = server.Service(self.engine, tok, template, model_name=model, fit_max_tokens=fit,
                                  force_fit_max_tokens=force)
        self.http = server.Server(("127.0.0.1", 0), server.make_handler(self.svc))
        thread = threading.Thread(target=self.http.serve_forever, args=(0.01,), daemon=True)
        thread.start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(self.http.shutdown)

    def post(self, req, *, status=200, path="/v1/chat/completions"):
        conn = http.client.HTTPConnection("127.0.0.1", self.http.server_port, timeout=5)
        try:
            conn.request("POST", path, json.dumps(req), {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = response.read()
            self.assertEqual(response.status, status, data)
            if response.getheader("Content-Type", "").startswith("text/event-stream"):
                frames = [line[6:] for line in data.splitlines() if line.startswith(b"data: ")]
                self.assertEqual(frames.pop(), b"[DONE]")
                return [json.loads(frame) for frame in frames]
            return json.loads(data)
        finally:
            conn.close()

    def chat(self, prompt_tokens=None, **options):
        message = {"role": "user", "content": "照合してください。"}
        req = {"model": self.svc.model, "messages": [message], "reasoning_effort": "none", **options}
        if prompt_tokens is not None:
            # Measure the template overhead separately. Each ASCII byte then adds one token.
            base = self.post(req, path="/v1/chat/token-count")["prompt_tokens"]
            message["content"] += "x" * (prompt_tokens - base)
        return req

    def test_video_is_not_silently_omitted_from_count_or_generation(self):
        self.start()
        req = self.chat(max_tokens=50)
        req["messages"][0]["content"] = [
            {"type": "text", "text": "何が映っていますか？"},
            {"type": "video_url", "video_url": {"url": "https://example.invalid/private.mp4"}},
        ]
        for path in ("/v1/chat/token-count", "/v1/chat/completions"):
            for stream in (False, True):
                error = self.post({**req, "stream": stream}, status=400, path=path)["error"]["message"]
                self.assertIn("messages[0].content[1]", error)
                self.assertIn("video_url", error)
                self.assertNotIn("private.mp4", error)
        self.engine.generate.assert_not_called()
        req["messages"][0]["content"].pop()
        self.post(req)
        self.engine.generate.assert_called_once()

    def test_same_input_and_limit_at_64k_and_128k(self):
        self.start()
        self.post(self.chat(max_tokens=32000, fit_max_tokens=True))
        self.assertEqual(self.engine.generate.call_args.args[1], 32000)
        req = self.chat(35508, fit_max_tokens=True)
        for context, expected in ((65536, 30020), (131072, 32000)):
            self.engine.max_context = context
            for field in ("max_tokens", "max_completion_tokens"):
                with self.subTest(context=context, field=field):
                    result = self.post({**req, field: 32000})
                    self.assertEqual(result["usage"]["prompt_tokens"], 35508)
                    self.assertEqual(self.engine.generate.call_args.args[1], expected)
                    self.assertEqual(result["choices"][0]["message"]["content"], "OK")

    def test_omitted_and_false_keep_the_server_policy_between_requests(self):
        for configured in (False, True):
            self.start(context=4096, fit=configured)
            req = self.chat(3072, max_tokens=1024)
            for options in ({}, {"fit_max_tokens": True}, {"fit_max_tokens": False}, {}):
                with self.subTest(configured=configured, options=options):
                    if configured or options.get("fit_max_tokens"):
                        self.post({**req, **options})
                        self.assertEqual(self.engine.generate.call_args.args[1], 1016)
                    else:
                        self.assertIn("context", self.post({**req, **options}, status=400)["error"]["message"])
                    self.assertIs(self.svc.fit_max_tokens, configured)

    def test_launch_option_survives_reload_and_switch_but_profile_setting_stays_local(self):
        for force in (False, True):
            self.start(context=4096, fit=not force, force=force)
            self.post(self.chat(3072, max_tokens=8192))
            self.assertEqual(self.engine.generate.call_args.args[1], 1016)
            with patch("serve.model_switch.ModelProfiles") as profiles:
                profiles.return_value.current_id = QWEN4
                switcher = ModelSwitcher(self.svc, {}, Path("fixture.json"), Mock())
            # Replacing the live service's fields is common to a context reload and a model switch.
            for model, context, configured in ((QWEN4, 6144, not force), ("qwen3.6-35b-a3b", 8192, False)):
                with self.subTest(force=force, model=model):
                    engine = server.MockEngine(self.svc.tok, "OK", max_context=context)
                    engine.generate = Mock(wraps=engine.generate)
                    fresh = server.Service(engine, self.svc.tok, self.svc.template, model_name=model,
                                           fit_max_tokens=configured)
                    bundle = ModelBundle(model, {"fit_max_tokens": configured}, Path("fixture.json"), fresh)
                    with patch.object(frontend, "ENV_TO_USER", False), patch.object(frontend, "_TOOL_ORDERS", {}):
                        switcher._publish(bundle)
                    self.assertEqual(self.svc.model, model)
                    req = self.chat(3072, max_tokens=8192)
                    for options in ({}, {"fit_max_tokens": False}):
                        self.post({**req, **options}, status=200 if force or configured else 400)
                    if not force and not configured:
                        engine.generate.assert_not_called()
                        self.post({**req, "fit_max_tokens": True})
                    self.assertEqual(engine.generate.call_args.args[1], context - 3072 - 8)

    def test_overlapping_request_cannot_inherit_an_opt_in(self):
        self.start(context=4096)
        req = self.chat(3072, max_tokens=1024)
        running, release = threading.Event(), threading.Event()
        generate = self.engine.generate

        def paused(*args, **kwargs):
            running.set()
            release.wait(4)
            return generate(*args, **kwargs)

        self.engine.generate = paused
        with ThreadPoolExecutor(max_workers=1) as pool:
            first = pool.submit(self.post, {**req, "fit_max_tokens": True})
            try:
                self.assertTrue(running.wait(3))
                self.post(req, status=400)
            finally:
                release.set()
            self.assertEqual(first.result()["choices"][0]["message"]["content"], "OK")
        generate.assert_called_once()

    def test_only_json_booleans_are_accepted_even_when_the_limit_fits(self):
        self.start()
        for value in (None, 0, 1, "true", "false", [], {}):
            with self.subTest(value=value):
                error = self.post(self.chat(max_tokens=12, fit_max_tokens=value), status=400)["error"]
                self.assertIn("fit_max_tokens", error["message"])
        self.engine.generate.assert_not_called()

    def test_smaller_caps_precedence_default_and_remainder(self):
        self.start(context=4096)
        self.svc.default_max_tokens = 256
        req = self.chat(3072, fit_max_tokens=True)
        for options, expected in (({}, 256), ({"max_tokens": 0}, 1016), ({"max_tokens": -1}, 1016),
                                  ({"max_tokens": 1016}, 1016), ({"max_tokens": 63}, 63),
                                  ({"max_tokens": 8192, "max_completion_tokens": 17}, 17)):
            with self.subTest(options=options):
                self.post({**req, **options})
                self.assertEqual(self.engine.generate.call_args.args[1], expected)

    def test_no_room_rejected_before_stream_and_one_token_retry(self):
        self.start(context=4096)
        for prompt in (4088, 4089, 4097):
            with self.subTest(prompt=prompt):
                req = self.chat(prompt, max_tokens=32, fit_max_tokens=True, stream=True)
                self.assertIn("context", self.post(req, status=400)["error"]["message"])
        self.engine.generate.assert_not_called()
        frames = self.post(self.chat(4087, max_tokens=32, fit_max_tokens=True, stream=True,
                                     stream_options={"include_usage": True}))
        self.assertEqual(frames[-1]["usage"]["completion_tokens"], 1)
        self.assertEqual(frames[-2]["choices"][0]["finish_reason"], "length")
        self.assertEqual(self.engine.generate.call_args.args[1], 1)

    def test_limit_after_image_expansion_and_tool_template(self):
        self.start(context=4096, model="qwen3.6-35b-a3b")
        with tempfile.TemporaryDirectory() as directory:
            encoded = Path(directory) / "test.sve"
            encoded.write_bytes(b"fixture")
            self.svc.vision = SimpleNamespace(dir=encoded.parent, max_tokens=1024, encode=lambda src: (encoded, 257))
            req = self.chat(max_tokens=4096, fit_max_tokens=True, tools=[{"type": "function", "function": TOOL}])
            req["messages"][0]["content"] = [{"type": "text", "text": "照合してください。"},
                                              {"type": "image_url", "image_url": {"url": "data:image/png;base64,eA=="}}]
            result = self.post(req)
            ids, limit = self.engine.generate.call_args.args[:2]
            prompt = self.engine.tok.decode(ids)
            self.assertEqual(prompt.count("<|image_pad|>"), 257)
            self.assertIn("lookup", prompt)
            self.assertEqual(result["usage"]["prompt_tokens"], len(ids))
            self.assertEqual(limit, 4096 - 8 - len(ids))

    def test_mcp_followup_fits_again_after_tool_result(self):
        call = "<tool_call><function=lookup><parameter=city>Tokyo</parameter></function></tool_call>"
        self.start(context=4096, script=[call, "OK"])
        hub = self.svc.mcp = Mock(settings={"max_rounds": 1})
        hub.template_tools.return_value = [TOOL]
        hub.routes.return_value = {}
        hub.call.return_value = {"ok": True, "text": "r" * 1500, "chars": 1500, "truncated": False, "ms": 0}
        result = self.post(self.chat(max_tokens=2800, fit_max_tokens=True, strata_mcp=True))
        first, second = self.engine.generate.call_args_list
        self.assertEqual(first.args[1], 2800)
        self.assertLess(second.args[1], 2800)
        self.assertEqual(len(second.args[0]) + second.args[1], 4096 - 8)
        self.assertEqual(result["choices"][0]["message"]["content"], "OK")

    def test_recheck_after_auto_context_shrinks_before_generation(self):
        self.start(context=8192)
        self.engine.context_auto = True
        self.svc.ensure_loaded = lambda: setattr(self.engine, "max_context", 4096)
        req = self.chat(3072, max_tokens=2048)
        self.post({**req, "fit_max_tokens": True})
        self.assertEqual(self.engine.generate.call_args.args[1], 1016)
        self.engine.max_context = 8192
        self.post(req, status=400)
        self.engine.generate.assert_called_once()

    def test_clover_diffusion_reserves_a_whole_preview_block(self):
        self.start(context=4096, model="clover-35b-a3b-preview")
        req = self.chat(4048, max_tokens=40, clover_mode="diffusion", clover_block_size=32)
        self.post(req, status=400)
        self.post({**req, "fit_max_tokens": True})
        self.assertEqual(self.engine.generate.call_args.args[1], 32)
        self.engine.max_context = 4079
        self.post({**req, "fit_max_tokens": True}, status=400)
        self.engine.generate.assert_called_once()

    def test_does_not_opt_in_other_api_routes(self):
        self.start(context=4096)
        options = {"model": self.svc.model, "fit_max_tokens": True}
        responses = {**options, "input": "hello", "max_output_tokens": 4096}
        messages = {**options, "messages": [{"role": "user", "content": "hello"}], "max_tokens": 4096}
        for path, req in (("/v1/responses", responses), ("/v1/messages", messages)):
            with self.subTest(path=path):
                self.assertIn("context", self.post(req, path=path, status=400)["error"]["message"])
        self.engine.generate.assert_not_called()


if __name__ == "__main__":
    unittest.main()
