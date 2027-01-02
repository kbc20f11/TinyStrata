import json
import threading
import unittest
from types import SimpleNamespace

from serve import server
from serve.frontend import CALL_START, OutputParser, forced_call


TOOLS = [
    {"name": name, "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}
    for name in ("read_shipment", "read_invoice")
]
PREFIX = "I will check the shipment."
MALFORMED = "<tool_call>\n<unknown>\n</tool_call>"
CALL = ("<tool_call>\n<function=read_shipment>\n"
        "<parameter=id>\nLH-128-A\n</parameter>\n</function>\n</tool_call>")


class TestFunctionEnvelope(unittest.TestCase):
    def test_next_wrapper_cannot_replace_the_first_calls_arguments(self):
        second = CALL.replace("read_shipment", "read_invoice").replace("LH-128-A", "INV-002")
        body = CALL.removesuffix("</tool_call>") + "\r\n " + second
        expected = [("read_shipment", {"id": "LH-128-A"}), ("read_invoice", {"id": "INV-002"})]
        for streaming in (False, True):
            for recover in (False, True):
                for split in range(len(body) + 1):
                    parser = OutputParser(thinking=False, tools=TOOLS, stream_tools=streaming,
                                          recover=recover, repair_tail=True)
                    events = parser.feed(body[:split]) + parser.feed(body[split:]) + parser.finish("stop")
                    calls = [ev.call for ev in events if ev.kind == "tool_call"]
                    self.assertEqual([(c.name, c.arguments) for c in calls], expected, split)
                    if streaming:
                        for call in calls:
                            data = "".join(e.text for e in events if e.kind == "tool_args" and e.call.id == call.id)
                            self.assertEqual(json.loads(data), call.arguments)

    def parse(self, text, split, **kwargs):
        parser = OutputParser(thinking=False, tools=TOOLS, stream_tools=True, **kwargs)
        return parser.feed(text[:split]) + parser.feed(text[split:]) + parser.finish("stop")

    def test_repair_only_a_complete_declared_call_at_every_split(self):
        for text in (CALL_START + CALL, PREFIX + CALL_START + "\n" + CALL_START + CALL,
                     *(CALL.replace("<function=", opening) for opening in ("<function =", "<function:", "<=", "<"))):
            for split in range(len(text) + 1):
                with self.subTest(text=text, split=split):
                    events = self.parse(text, split, repair_tail=True)
                    self.assertEqual([e.call.name for e in events if e.kind == "tool_start"], ["read_shipment"])
                    self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"id": "LH-128-A"}])
                    self.assertEqual("".join(e.text for e in events if e.kind == "content"),
                                     PREFIX if text.startswith(PREFIX) else "")

    def test_unknown_quoted_and_damaged_calls_never_start(self):
        repeated = CALL_START + CALL
        for text in (CALL.replace("read_shipment", "other"), repeated.replace("read_shipment", "other"),
                     repeated.replace("id>", "amount>"), repeated[:-1], repeated.replace("</function>", ""),
                     "「" + repeated + "」", "~~~\n" + repeated + "\n~~~", "```\n" + repeated + "\n```"):
            for split in range(len(text) + 1):
                with self.subTest(text=text, split=split):
                    events = self.parse(text, split, repair_tail=True)
                    self.assertFalse(any(e.kind.startswith("tool") for e in events))
                    self.assertEqual("".join(e.text for e in events), text)

    def test_recovery_and_a_following_normal_call(self):
        text = CALL_START + CALL + CALL.replace("read_shipment", "read_invoice")
        for option in ("recover", "repair_tail"):
            parser = OutputParser(thinking=False, tools=TOOLS, stream_tools=True, **{option: True})
            events = [e for c in text for e in parser.feed(c)] + parser.finish("stop")
            self.assertEqual([e.call.name for e in events if e.kind == "tool_call"],
                             ["read_shipment", "read_invoice"])


class GeneratedPrefixTokenizer(server.ByteTokenizer):
    """The model can choose a different token boundary from encode()."""

    def token_bytes(self, token):
        if token == 999:
            return PREFIX.encode()
        return self.SPECIALS[token - 256].encode() if token >= 256 else bytes([token])


class QwenToolTailRecovery(unittest.TestCase):
    def reply(self, scripts, *, limit=512, raw_prompt=None, stop=None):
        tok = server.ByteTokenizer()
        prompt = (raw_prompt if raw_prompt is not None else
                  "<|im_start|>system\nUse the offered shipment tools.<|im_end|>\n"
                  "<|im_start|>user\nCheck shipment LH-128-A.<|im_end|>\n<|im_start|>assistant\n")
        ids = tok.encode(prompt, parse_special=True)
        engine = server.MockEngine(tok, scripts)
        svc = server.Service(engine, tok, SimpleNamespace(call_format="function"))
        response = server.openai_collect(server.openai_chunks(
            svc, {"model": svc.model, "stop": stop}, ids, False, TOOLS, limit, threading.Event()
        ))["choices"][0]
        return response, engine

    def test_required_leaves_multi_tool_name_to_qwen(self):
        self.assertEqual(forced_call("required", TOOLS), CALL_START + "\n")
        named = CALL_START + "\n<function=read_shipment>\n"
        self.assertEqual(forced_call("required", TOOLS[:1]), named)
        self.assertEqual(forced_call({"type": "function", "function": {"name": "read_shipment"}}, TOOLS), named)

    def test_repeated_openers_do_not_require_a_retry(self):
        response, engine = self.reply([CALL_START + CALL, "unexpected second pass"])
        self.assertEqual(engine.turns, 1)
        self.assertEqual(response["finish_reason"], "tool_calls")
        self.assertEqual(response["message"]["tool_calls"][0]["function"]["name"], "read_shipment")

    def test_complete_undeclared_call_is_text_without_another_generation(self):
        text = CALL.replace("read_shipment", "other")
        response, engine = self.reply([text, "unexpected second pass"])
        self.assertEqual(engine.turns, 1)
        self.assertEqual(response["finish_reason"], "stop")
        self.assertEqual(response["message"]["content"], text)
        self.assertFalse(response["message"].get("tool_calls"))

    def test_unannounced_terminal_markup_can_recover_into_a_real_call(self):
        for malformed in (CALL_START, MALFORMED, CALL_START + "\n<function=read_ship"):
            with self.subTest(malformed=malformed):
                response, engine = self.reply([PREFIX + malformed, CALL])
                self.assertEqual(engine.turns, 2)
                self.assertTrue(engine.tok.decode(engine.last_prompt).endswith(PREFIX))
                self.assertEqual(response["finish_reason"], "tool_calls")
                message = response["message"]
                self.assertEqual(message["content"], PREFIX)
                self.assertEqual(message["tool_calls"][0]["function"]["name"], "read_shipment")
                self.assertEqual(json.loads(message["tool_calls"][0]["function"]["arguments"]), {"id": "LH-128-A"})

    def test_quotes_code_and_nonterminal_markup_stay_in_the_answer(self):
        for answer in ('Show "' + MALFORMED.replace("\n", "") + '"', "The tag is " + CALL_START,
                       "引用「" + CALL.replace("\n", "") + "」",
                       "print('don\\'t " + CALL.replace("\n", "") + "')",
                       "Example:\n\n```xml\n" + MALFORMED + "\n```", PREFIX + MALFORMED + "\nThe record is ready.",
                       "Here is an example:\n\n> " + CALL.replace("\n", "\n> ")):
            with self.subTest(answer=answer):
                response, engine = self.reply([answer, CALL])
                self.assertEqual(engine.turns, 1)
                self.assertEqual(response["message"]["content"], answer)
                self.assertNotIn("tool_calls", response["message"])

    def test_a_bad_retry_does_not_start_a_third_pass(self):
        for retry in ("", MALFORMED):
            with self.subTest(retry=retry):
                response, engine = self.reply([PREFIX + MALFORMED, retry, CALL])
                self.assertEqual(engine.turns, 2)
                self.assertEqual(response["message"]["content"], PREFIX + MALFORMED)
                self.assertNotIn("tool_calls", response["message"])

    def test_previous_calls_exhausted_budgets_and_explicit_stops_never_retry(self):
        for first, args in ((CALL + MALFORMED, {}), (PREFIX + MALFORMED, {"limit": 34}),
                            (PREFIX + MALFORMED, {"stop": "shipment."}),
                            (PREFIX + MALFORMED, {"stop": "<unknown>"}),
                            (PREFIX + MALFORMED, {"raw_prompt": "prompt without a system turn"})):
            with self.subTest(first=first, args=args):
                _, engine = self.reply([first, CALL], **args)
                self.assertEqual(engine.turns, 1)

    def test_retry_keeps_the_model_selected_token_boundary(self):
        tok = GeneratedPrefixTokenizer()
        prompt = tok.encode("<|im_start|>system\nUse tools.<|im_end|>", parse_special=True)
        generated = [999] + tok.encode(MALFORMED)
        resumed = server.tool_tail_recovery_prompt(tok, prompt, generated, MALFORMED)
        self.assertEqual(resumed[-1:], [999])


class TerminalToolCalls(unittest.TestCase):
    # Strata #10174 and #10203. Exercise the narrower path used by the app with
    # tool_call_recovery off, including each possible two-piece stream.
    tool = {"name": "read", "parameters": {"type": "object", "required": ["path"],
             "properties": {"path": {"type": "string"}, "limit": {"type": "integer"}}}}
    args = {"path": "倉庫/report.txt", "limit": 3}
    prefix = "Check the records. <actokens>19</actokens>"
    full = ("<tool_call><function=read><parameter=path>倉庫/report.txt</parameter>"
            "<parameter=limit>3</parameter></function></tool_call>")
    loose = ("<tool_call>\n<function=read>\n<parameter=path>\n倉庫/report.txt\n"
             "<parameter=limit>\n3\n</tool_call>")

    def parse(self, text, reasoning, *, reason="stop", allowed=True, tool=True, every_cut=False, recover=False):
        for stream in (False, True):
            chunks = [list(text), [text]]
            if every_cut:
                chunks.extend([text[:i], text[i:]] for i in range(1, len(text)))
            for pieces in chunks:
                parser = OutputParser(thinking=reasoning, tools=[self.tool] if tool else [],
                                      stream_tools=stream, repair_tail=True, allow_tool_calls=allowed, recover=recover)
                events = []
                for piece in pieces:
                    events.extend(parser.feed(piece))
                self.assertFalse(any(e.kind == "tool_call" for e in events))
                if reasoning:
                    self.assertFalse(any(e.kind.startswith("tool_") for e in events))
                events.extend(parser.finish(reason))
                calls = [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"]
                if calls and stream and not reasoning:
                    self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")),
                                     calls[0][1])
                yield calls, "".join(e.text for e in events if e.kind == "reasoning"), "".join(
                    e.text for e in events if e.kind == "content")

    def test_complete_declared_call_at_the_end_of_reasoning(self):
        for prefix, recover in ((self.prefix, False), ("Check the records: ", True), ("確認する：", True)):
            for got in self.parse(prefix + self.full, True, every_cut=True, recover=recover):
                self.assertEqual(got, ([("read", self.args)], prefix, ""))

    def test_examples_quoted_calls_and_later_prose_stay_reasoning(self):
        for prefix in ("I could run ", "Here is an example.", "Example: ", "呼び出しの例です。", "使用例：",
                       "Read:", "引用：", "説明：", "使い方：", "Do not run:", "Example:\nRead:", "Sample:",
                       "<actokens>?</actokens>", "引用：<actokens>2</actokens>", "「" + self.prefix,
                       "> " + self.prefix, "Use `" + self.prefix,
                       "Example\n```xml\n" + self.prefix, "\n    " + self.prefix):
            for calls, reasoning, _ in self.parse(prefix + self.full, True):
                self.assertEqual((calls, reasoning), ([], prefix + self.full))
        for suffix in (" and then...", "</think>回答"):
            for calls, reasoning, answer in self.parse(self.prefix + self.full + suffix, True):
                self.assertEqual((calls, reasoning + answer), ([], self.prefix + self.full + suffix.replace("</think>", "")))
        for bad in (self.full.replace("read", "other"), self.full.replace("path", "unknown"),
                    self.full.replace("3", "invalid"), self.full.replace("倉庫/report.txt", ""),
                    "<tool_call><function=read></function></tool_call>", self.full[:-1]):
            for calls, reasoning, _ in self.parse(self.prefix + bad, True):
                self.assertEqual((calls, reasoning), ([], self.prefix + bad))

    def test_unclosed_parameters_need_a_complete_outer_wrapper(self):
        for body in (self.loose, self.loose.replace("\n", "\r\n"),
                     self.loose.replace("</tool_call>", "</function>\n</tool_call>")):
            for got in self.parse(body, False, every_cut=True):
                self.assertEqual(got, ([("read", self.args)], "", ""))
        for prefix in ("Usage:\n  ", "例：\n\n  ", "引用\n\t"):
            for calls, _, _ in self.parse(prefix + self.loose, False, every_cut=True):
                self.assertEqual(calls, [])
        for bad in (self.loose[:-1], self.loose + "\nmore", "Usage:\n" + self.loose,
                    self.loose.replace("read", "unknown"), self.loose.replace("limit", "other"),
                    self.loose.replace("limit", "path"), self.loose.replace("3", "[1,"),
                    self.loose.replace("倉庫/report.txt", "</parameter"),
                    self.loose.replace("<parameter=path>\n倉庫/report.txt\n", "")):
            for calls, _, _ in self.parse(bad, False):
                self.assertEqual(calls, [])

    def test_cut_or_unavailable_is_never_repaired(self):
        for text, reasoning in ((self.prefix + self.full, True), (self.loose, False)):
            for options in ({"reason": "length"}, {"reason": "cancel"}, {"reason": "error"},
                            {"allowed": False}, {"tool": False}):
                for calls, _, _ in self.parse(text, reasoning, **options):
                    self.assertEqual(calls, [])

    def test_nonfinite_argument_never_becomes_a_call(self):
        self.tool = {"name": "read", "parameters": {"properties": {
            "path": {"type": "string"}, "limit": {"type": "number"}}}}
        for value in ("NaN", "Infinity", "1e999"):
            for text, reasoning in ((self.prefix + self.full, True), (self.loose, False)):
                for calls, _, _ in self.parse(text.replace("3", value), reasoning):
                    self.assertEqual(calls, [])

    def test_closed_value_keeps_literal_syntax_and_streams_before_finish(self):
        for nl in ("\n", "\r\n"):
            value = ("行" + nl) * 3000 + nl.join(("<parameter=limit>", "3", "</tool_call>", "説明"))
            parser = OutputParser(thinking=False, tools=[self.tool], stream_tools=True, repair_tail=True)
            text = nl.join(("<tool_call>", "<function=read>", "<parameter=path>", value))
            events = []
            for i in range(0, len(text), 7):
                events.extend(parser.feed(text[i:i + 7]))
            first = "".join(e.text for e in events if e.kind == "tool_args")
            self.assertIn("行", json.loads(first + '"}')["path"])
            events += parser.feed(nl.join(("", "</parameter>", "</function>", "</tool_call>")))
            events += parser.finish("stop")
            self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"path": value}])
            self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args")), {"path": value})


if __name__ == "__main__":
    unittest.main()
