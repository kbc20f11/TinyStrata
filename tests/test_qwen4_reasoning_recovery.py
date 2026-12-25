"""Qwen4's effort sentence differs from the long Qwen3.6 system instruction."""
import sys
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import server


class Qwen4ReasoningRecovery(unittest.TestCase):
    def setUp(self):
        self.tok = server.ByteTokenizer()

    def prompt(self, effort, tail=False, tools=False):
        line = f"Reasoning effort is set to {effort}."
        header = "\n\n# Tools\n\nlookup" if tools else ""
        turns = (server.EFFORT_TURN.format(line + header)
                 + server.EFFORT_TURN.format("Reasoning effort is set to high.")
                 + "<|im_start|>user\nReasoning effort is set to xhigh.<|im_end|>\n"
                   "<|im_start|>assistant\n<think>")
        if tail:
            turns = server.qwen4_tail_effort(turns, True)
        return self.tok.encode(turns, parse_special=True)

    def test_only_native_effort_is_changed(self):
        generated = self.tok.encode("計算結果を確認。Reasoning effort is set to high.")
        for tail in (False, True):
            for tools in (False, True):
                for level in ("high", "xhigh", "low", "off"):
                    with self.subTest(tail=tail, tools=tools, effort=level):
                        ids = self.prompt(level, tail, tools)
                        want = self.prompt("low", tail, tools) + generated if level in ("high", "xhigh") else None
                        self.assertEqual(server.qwen4_recovery_prompt(
                            self.tok, ids, generated, effort_end=tail), want)

    def test_literals_and_custom_instructions_are_never_directives(self):
        line = "Reasoning effort is set to high."
        for tail in (False, True):
            for ids in (self.tok.encode(self.tok.decode(self.prompt("xhigh", tail)), parse_special=False),
                        self.tok.encode(server.EFFORT_TURN.format(line + " Keep this text."), parse_special=True),
                        self.tok.encode("<|im_start|>user\n" + line + "<|im_end|>\n", parse_special=True)):
                self.assertIsNone(server.qwen4_recovery_prompt(self.tok, ids, [], effort_end=tail))

    def test_loop_resumes_once_and_keeps_the_original_budget(self):
        repeated = "xy" * 1100
        for tail in (False, True):
            for model, mode, resume in ((server.qwen4.MODEL, "recover", True),
                                        (server.qwen4.MODEL, "stop", False),
                                        (server.qwen4.MODEL, False, False),
                                        ("qwen3.6-35b-a3b", "recover", False)):
                with self.subTest(tail=tail, model=model, mode=mode):
                    ids = self.prompt("xhigh", tail)
                    low = self.prompt("low", tail)
                    engine = server.MockEngine(self.tok, [repeated, "</think>回答"])
                    svc = server.Service(engine, self.tok, SimpleNamespace(), model)
                    svc.reasoning_loop_recovery, svc.effort_end = mode, tail
                    svc.embeddings.turn_at = 100
                    requests = []
                    generate = engine.generate

                    def record(prompt, limit, sampling, cancel):
                        requests.append((list(prompt), limit, sampling["_tinystrata_turn_at"]))
                        yield from generate(prompt, limit, sampling, cancel)

                    engine.generate = record
                    events = list(svc.run(ids, True, None, 3072, {}, threading.Event()))
                    self.assertEqual(requests[0], (ids, 3072, 100))
                    self.assertEqual(len(requests), 2 if resume else 1)
                    self.assertEqual(events[-1][1]["reasoning_recoveries"], int(resume))
                    if resume:
                        past = self.tok.encode(repeated)[:server.LOOP_TAIL_CHARS]
                        at = 100 if tail else 100 + len(low) - len(ids)
                        self.assertEqual(requests[1], (low + past, 3072 - len(past), at))
                        answer = "".join(e.text for k, e in events if k == "event" and e.kind == "content")
                        self.assertEqual(answer, "回答")
