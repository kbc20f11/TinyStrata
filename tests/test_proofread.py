"""The CPU proofreader is an explicit, authenticated adjunct, never a chat postprocessor."""
import contextlib
import http.client
import json
import subprocess
import threading
import time
import unittest
from unittest.mock import Mock, patch

from serve import proofread as pr, server

MODEL = pr.qwen4_runtime.MODEL
BODY = {"model": MODEL, "query": "短く説明してください。", "text": "窓を slightly 開けます。"}
CLEAN = "窓を少し開けます。"


class CPU:
    def __init__(self, path):
        self.ready = self.closed = False

    def alive(self):
        return not self.closed

    def close(self):
        self.closed = True

    def wait_ready(self, stop):
        self.ready = True

    def invoke(self, messages, schema, limit):
        return json.dumps({"apply": True} if "apply" in schema["properties"]
                          else {"sentence": CLEAN[:-1]})


class ProofreadTests(unittest.TestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        enter = self.stack.enter_context
        enter(patch.object(pr.proofread_model, "supported", side_effect=lambda b: b in ("hip", "cuda")))
        self.weights = enter(patch.object(pr.proofread_model, "model_ready", return_value=True))
        self.runtime = enter(patch.object(pr.proofread_runtime, "runtime_ready", return_value=True))
        self.spawn = enter(patch.object(pr, "_CPU", side_effect=CPU))
        self.helper = pr.Proofreader("config.json", "cuda")
        self.addCleanup(self.helper.unload)
        tok = server.ByteTokenizer()
        engine = server.MockEngine(tok, BODY["text"], max_context=8192)
        svc = self.svc = server.Service(engine, tok, server.ChatTemplate(server.ROOT / "serve/chat_template.jinja"),
                                       model_name=MODEL)
        svc.proofreader = self.helper
        self.http = server.Server(("127.0.0.1", 0), server.make_handler(svc))
        thread = threading.Thread(target=self.http.serve_forever, args=(.01,), daemon=True)
        thread.start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(self.http.shutdown)

    def request(self, body=None, path="/v1/proofread", status=200, **headers):
        conn = http.client.HTTPConnection("127.0.0.1", self.http.server_port, timeout=4)
        try:
            conn.request("GET" if body is None else "POST", path,
                         None if body is None else json.dumps(body), {"Content-Type": "application/json", **headers})
            r = conn.getresponse()
            data = json.loads(r.read())
            self.assertEqual(r.status, status, data)
            return data
        finally:
            conn.close()

    def test_authentication_and_invalid_payload(self):
        self.svc.api_key = "test-key"
        self.request(status=401)
        self.request(BODY, status=401)
        self.request({"model": MODEL}, "/v1/proofread/load", status=401)
        self.assertTrue(self.request(Authorization="Bearer test-key")["ready"])
        self.svc.api_key = ""
        for fields in ({"model": "unknown"}, {"protected_terms": [""]}, {"sources": [12]},
                       {"text": None}, {"text": "x" * 131073}, {"tools": []}, {"messages": []}):
            self.request({**BODY, **fields}, status=400)
        self.spawn.assert_not_called()

    def test_no_global_postprocessing_even_when_pinned(self):
        for pinned in (False, True):
            if pinned:
                self.request({"model": MODEL}, "/v1/proofread/load")
                for _ in range(100):
                    if self.request()["loaded"]:
                        break
                    time.sleep(.01)
                self.assertTrue(self.request()["loaded"])
            raw = self.request({"model": MODEL, "enable_thinking": False, "max_tokens": 512,
                                "messages": [{"role": "user", "content": "例文"}]},
                               "/v1/chat/completions")
            self.assertEqual(raw["choices"][0]["message"]["content"], BODY["text"])
            for _ in range(2):
                changed = self.request(BODY)
                self.assertEqual((changed["status"], changed["text"], changed["changed"]), ("changed", CLEAN, True))
                self.assertEqual(self.request()["loaded"], pinned)
        self.assertEqual(self.spawn.call_count, 3)
        self.assertFalse(self.request({"model": MODEL}, "/v1/proofread/unload")["loaded"])

    def test_input_format_is_not_an_output_instruction(self):
        for query in ("このCSV資料の概要を説明して", "JSON形式の資料を要約してください",
                      "英語を使わずに説明してください", "英語ではなく日本語で答えて",
                      "翻訳は不要です", "英語について要約して", "明細を仕訳してください"):
            with self.subTest(query=query):
                result = self.request({**BODY, "query": query})
                self.assertEqual((result["status"], result["text"]), ("changed", CLEAN))

    def test_skip_without_starting_a_model(self):
        for fields in ({"text": '["日本語 slightly"]'}, {"text": "<tool_call>説明 slightly</tool_call>"},
                       {"query": "翻訳してください"}, {"query": "英語 で回答して"},
                       {"query": "英語の文章に変換"}, {"query": "JSON形式で"},
                       {"query": "日本語のJSONを作成"}, {"query": "XML形式にして"},
                       {"query": "このCSV資料を英訳してください"}, {"query": "Return valid JSON"},
                       {"query": "英語ではなく中国語で回答して"}, {"query": "原文を引用してください"},
                       {"query": "この資料の日本語訳をお願いします"}, {"query": "TSV出力"},
                       {"protected_terms": ["slightly"]}, {"sources": ["社名は Slightly です"]},
                       {"text": "ご確認ください。"}):
            body = {**BODY, **fields}
            result = self.request(body)
            self.assertIn(result["status"], ("unchanged", "skipped"))
            self.assertEqual(result["text"], body["text"])
        self.spawn.assert_not_called()

    def test_intel_never_checks_assets_or_loads_cpu(self):
        self.svc.proofreader = pr.Proofreader("config.json", "sycl")
        self.assertFalse(self.request()["supported"])
        self.assertFalse(self.request({"model": MODEL}, "/v1/proofread/load")["ready"])
        self.assertEqual(self.request(BODY)["status"], "unavailable")
        for mock in (self.weights, self.runtime, self.spawn):
            mock.assert_not_called()

    def test_missing_assets_and_failed_startup_keep_original_retry(self):
        self.weights.return_value = False
        self.assertFalse(self.request()["ready"])
        self.assertEqual(self.request(BODY)["text"], BODY["text"])
        self.spawn.assert_not_called()
        self.weights.return_value = True
        self.spawn.side_effect = OSError("no RAM")
        failed = self.request(BODY)
        self.assertEqual((failed["status"], failed["text"]), ("failed", BODY["text"]))
        self.spawn.side_effect = CPU
        self.assertEqual(self.request(BODY)["text"], CLEAN)

    def test_process_stop_failure_does_not_hold_slot_or_prevent_gpu_unload(self):
        cpu = CPU(None)
        cpu.close = Mock(side_effect=subprocess.TimeoutExpired("cpu", 1))
        self.spawn.side_effect = [cpu, CPU(None)]
        self.request(BODY)
        self.assertIs(self.helper._worker, cpu)
        self.assertFalse(self.helper._slot.locked())
        self.request({"model": MODEL}, "/v1/proofread/unload", status=503)
        self.svc.engine.unload = Mock()
        self.svc.engine.alive = lambda: True
        with self.assertRaises(server.EngineStuck):
            self.svc.unload()
        self.svc.engine.unload.assert_called_once()
        cpu.close = lambda: setattr(cpu, "closed", True)
        self.assertEqual(self.svc.unload(), "unloaded")
        self.assertTrue(cpu.closed)
        self.assertEqual(self.request(BODY)["text"], CLEAN)

    def test_off_during_load_cannot_resurrect_the_helper(self):
        started = threading.Event()
        worker = CPU(None)

        def wait_ready(stop):
            started.set()
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline and not stop():
                time.sleep(.01)

        worker.wait_ready = wait_ready
        self.spawn.side_effect = [worker, CPU(None)]
        self.request({"model": MODEL}, "/v1/proofread/load")
        self.assertTrue(started.wait(1))
        self.assertTrue(self.helper.unload())
        self.assertTrue(worker.closed)
        self.assertTrue(self.helper._slot.acquire(timeout=1))
        self.helper._slot.release()
        self.assertFalse(self.request()["loaded"])
        self.assertEqual(self.request(BODY)["text"], CLEAN)


if __name__ == "__main__":
    unittest.main()
