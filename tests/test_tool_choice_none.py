"""Tool visibility and Qwen4's control-token handling across all three chat APIs."""
import json
from io import BytesIO
from pathlib import Path
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

from serve import inkling_dialect, server
from serve.frontend import ChatTemplate, OutputParser


TOOL = {"name": "lookup", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}
CHAT = {"messages": [{"role": "user", "content": "Give an example."}], "reasoning_effort": "none",
        "tools": [{"type": "function", "function": TOOL}], "tool_choice": "none"}
CALL = "<tool_call><function=lookup><parameter=city>Tokyo</parameter></function></tool_call>"


class ChannelTokenizer(server.ByteTokenizer):
    SPECIALS = server.ByteTokenizer.SPECIALS + sorted(inkling_dialect.ALL_CHANNEL_TAGS)
    special_tokens = {s: 256 + i for i, s in enumerate(SPECIALS)}


class QwenTokenizer(server.ByteTokenizer):
    SPECIALS = server.ByteTokenizer.SPECIALS + ["<tool_call>", "</tool_call>"]
    special_tokens = {s: 256 + i for i, s in enumerate(SPECIALS)}


class ToolChoiceNone(unittest.TestCase):
    def setUp(self):
        self.serve(server.ByteTokenizer(), CALL)

    def serve(self, tok, script, **kwargs):
        self.engine = server.MockEngine(tok, script)
        template = ChatTemplate(Path(__file__).resolve().parents[1] / "serve/chat_template.jinja")
        self.svc = server.Service(self.engine, tok, template, **kwargs)
        self.handler = object.__new__(server.make_handler(self.svc))
        self.handler.headers = {"Content-Type": "application/json"}
        self.handler._watch_client = lambda cancel: None
        self.handler._sse = lambda: None
        self.handler._json = Mock()

    def request(self, route, req, stream=False):
        self.handler.wfile = BytesIO()
        self.handler._json.reset_mock()
        route({**req, "stream": stream})
        if stream:
            return [json.loads(line[6:]) for line in self.handler.wfile.getvalue().decode().splitlines()
                    if line.startswith("data: ") and line != "data: [DONE]"]
        status, body = self.handler._json.call_args.args
        self.assertEqual(status, 200, body)
        return body

    def assert_text(self, route, req, expected):
        result = self.request(route, req)
        stream = self.request(route, req, True)
        for body in (result, stream):
            self.assertNotRegex(json.dumps(body), r'"(?:tool_calls|tool_use|function_call|input_json_delta)"')
        if route == self.handler._openai:
            text = result["choices"][0]["message"]["content"]
            chunks = (c["choices"][0]["delta"].get("content", "") for c in stream)
        elif route == self.handler._responses:
            text = result["output"][0]["content"][0]["text"]
            chunks = (c["delta"] for c in stream if c["type"] == "response.output_text.delta")
        else:
            text = result["content"][0]["text"]
            chunks = (c["delta"]["text"] for c in stream if c.get("delta", {}).get("type") == "text_delta")
        self.assertEqual(text, expected)
        self.assertEqual("".join(chunks), expected)

    def test_terminal_qwen_repairs_on_each_wire_format(self):
        # A thought running into a call and a complete wrapper with no parameter
        # closers. Neither recovery should need a second pass through the engine.
        prefix = "ok</think>\n<tool_call>\n<function=lookup>\n<parameter=city>\nTokyo"
        # The tokenizer knows the native ID, but the model can spell the closer with ordinary tokens.
        plain_end = QwenTokenizer()
        plain_end.SPECIALS = [s for s in plain_end.SPECIALS if s != "</tool_call>"]
        for tokenizer, script in ((server.ByteTokenizer(), "Check the weather. <actokens>19</actokens>" + CALL),
                                  (server.ByteTokenizer(), prefix + "\n</tool_call>"),
                                  (plain_end, prefix + "\n</tool_call>"),
                                  (plain_end, prefix.replace("\n", "\r\n") + "\r\n</function>\r\n</tool_call>"),
                                  (QwenTokenizer(), prefix + "</tool_call>")):
            self.serve(tokenizer, [script] * 6, model_name=server.qwen4.MODEL)
            requests = (
                (self.handler._openai, {"messages": CHAT["messages"], "tools": CHAT["tools"]}),
                (self.handler._responses, {"input": "Check the weather.", "tools": [{"type": "function", **TOOL}]}),
                (self.handler._anthropic, {"messages": CHAT["messages"],
                                           "tools": [{"name": "lookup", "input_schema": TOOL["parameters"]}]}),
            )
            for route, req in requests:
                with self.subTest(script=script, route=route.__name__):
                    result = self.request(route, req)
                    stream = self.request(route, req, True)
                    if route == self.handler._openai:
                        choice, = result["choices"]
                        self.assertEqual(choice["finish_reason"], "tool_calls")
                        self.assertEqual(stream[-1]["choices"][0]["finish_reason"], "tool_calls")
                        call, = choice["message"]["tool_calls"]
                        name, args = call["function"]["name"], json.loads(call["function"]["arguments"])
                        parts = [tc["function"] for ev in stream for tc in ev["choices"][0]["delta"].get("tool_calls", [])]
                        streamed = "".join(part.get("arguments", "") for part in parts)
                    elif route == self.handler._responses:
                        call, = [item for item in result["output"] if item["type"] == "function_call"]
                        name, args = call["name"], json.loads(call["arguments"])
                        streamed = "".join(e["delta"] for e in stream if e["type"] == "response.function_call_arguments.delta")
                    else:
                        self.assertEqual(result["stop_reason"], "tool_use")
                        call, = [item for item in result["content"] if item["type"] == "tool_use"]
                        name, args = call["name"], call["input"]
                        streamed = "".join(e["delta"]["partial_json"] for e in stream
                                           if e.get("delta", {}).get("type") == "input_json_delta")
                    self.assertEqual((name, args), ("lookup", {"city": "Tokyo"}))
                    self.assertEqual(json.loads(streamed), args)
            self.assertEqual(self.engine.turns, 6)

    def test_qwen4_native_end_after_open_argument(self):
        close = "</tool_call>"
        end_id = QwenTokenizer.special_tokens[close]
        for kind, value, expected in (("string", 'end = "</tool_call>"', 'end = "</tool_call>"'),
                                      ("string", "東京\r\n二行目  \r", "東京\r\n二行目  \r"),
                                      (["string", "null"], "京都", "京都"), ("integer", "12", 12)):
            tool = {"name": "lookup", "parameters": {"properties": {"city": {"type": kind}}, "required": ["city"]}}
            text = "<tool_call>\r\n<function=lookup>\r\n<parameter=city>\r\n" + value
            for width in range(1, len(text) + 1):
                parser = OutputParser(thinking=False, tools=[tool], stream_tools=True, repair_tail=True,
                                      qwen4_end_id=end_id)
                events = []
                for i in range(0, len(text), width):
                    events += parser.feed(text[i:i + width])
                events += parser.feed(close, token_id=end_id) + parser.feed("\r\n")
                self.assertFalse(any(e.kind == "tool_call" for e in events))
                events += parser.finish("stop")
                self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"city": expected}])
                streamed = "".join(e.text for e in events if e.kind == "tool_args")
                self.assertEqual(json.loads(streamed), {"city": expected})

    def test_qwen4_native_end_requires_unambiguous_terminal_call(self):
        close = "</tool_call>"
        end_id = QwenTokenizer.special_tokens[close]
        prefix = "<tool_call>\n<function=lookup>\n<parameter=city>\n東京"
        for stream in (False, True):
            for reason, token, suffix in (("stop", None, ""), ("length", end_id, ""), ("cancel", end_id, ""),
                                          ("error", end_id, ""), ("stop", end_id, "続き"), ("stop", end_id, close)):
                parser = OutputParser(thinking=False, tools=[TOOL], stream_tools=stream, repair_tail=True,
                                      qwen4_end_id=end_id)
                events = parser.feed(prefix) + parser.feed(close, token_id=token)
                events += parser.feed(suffix, token_id=end_id) + parser.finish(reason)
                self.assertFalse(any(e.kind == "tool_call" for e in events))
            for text in (prefix, prefix + close, prefix + "\n" + close + "\n続き",
                         prefix + "参考" + close + "\n" + close, "例。\n" + prefix + "\n" + close,
                         "```xml\n" + prefix + "\n" + close):
                parser = OutputParser(thinking=False, tools=[TOOL], stream_tools=stream, repair_tail=True,
                                      qwen4_end_id=end_id)
                events = parser.feed(text) + parser.finish("stop")
                self.assertFalse(any(e.kind == "tool_call" for e in events))
            # Even a special token inside a normally delimited value stays part of the argument.
            parser = OutputParser(thinking=False, tools=[TOOL], stream_tools=stream, repair_tail=True,
                                  qwen4_end_id=end_id)
            events = parser.feed(prefix) + parser.feed(close, token_id=end_id)
            events += parser.feed("駅\n</parameter>\n</function>\n") + parser.feed(close, token_id=end_id)
            events += parser.finish("stop")
            self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [{"city": "東京" + close + "駅"}])
            if stream:
                args = "".join(e.text for e in events if e.kind == "tool_args")
                self.assertEqual(json.loads(args), {"city": "東京" + close + "駅"})

    def test_no_structured_calls_in_any_wire_format(self):
        responses = {"input": "Give an example.", "reasoning": {"effort": "none"},
                     "tools": [{"type": "function", **TOOL}], "tool_choice": "none"}
        anthropic = {"messages": CHAT["messages"], "thinking": {"type": "disabled"},
                     "tools": [{"name": "lookup", "input_schema": TOOL["parameters"]}],
                     "tool_choice": {"type": "none"}}
        for route, req in ((self.handler._openai, CHAT), (self.handler._responses, responses),
                           (self.handler._anthropic, anthropic)):
            with self.subTest(route=route.__name__):
                self.assert_text(route, req, CALL)
        self.assertEqual(self.request(self.handler._count_tokens, anthropic)["input_tokens"],
                         len(self.engine.last_prompt))

    def test_qwen4_no_offered_tools_keeps_xml_on_all_routes(self):
        for tok in (server.ByteTokenizer(), QwenTokenizer()):
            self.serve(tok, CALL, model_name=server.qwen4.MODEL)
            self.svc.tool_call_recovery = True
            for route, req in (
                (self.handler._openai, {"messages": CHAT["messages"], "reasoning_effort": "none"}),
                (self.handler._responses, {"input": "Give an example.", "reasoning": {"effort": "none"}}),
                (self.handler._anthropic, {"messages": CHAT["messages"], "thinking": {"type": "disabled"}}),
            ):
                for options in ({}, {"tools": []}):
                    with self.subTest(tokenizer=type(tok).__name__, route=route.__name__, options=options):
                        self.assert_text(route, {**req, **options}, CALL)
            self.assert_text(self.handler._openai, CHAT, CALL)

    def test_qwen4_xml_requires_a_tool_not_a_parameter_schema(self):
        # Other Qwen models keep the original unadvertised XML behavior.
        req = {"messages": CHAT["messages"], "reasoning_effort": "none"}
        result = self.request(self.handler._openai, req)
        self.assertEqual(result["choices"][0]["finish_reason"], "tool_calls")
        self.serve(QwenTokenizer(), CALL, model_name=server.qwen4.MODEL)
        req["tools"] = [{"type": "function", "function": {"name": "lookup"}}]
        result = self.request(self.handler._openai, req)
        message = result["choices"][0]["message"]
        call, = message["tool_calls"]
        self.assertEqual(call["function"]["name"], "lookup")
        self.assertEqual(json.loads(call["function"]["arguments"]), {"city": "Tokyo"})
        stream = self.request(self.handler._openai, req, True)
        self.assertEqual(stream[-1]["choices"][0]["finish_reason"], "tool_calls")

    def test_qwen4_native_orphan_is_removed_only_when_terminal(self):
        for newline in ("\n", "\r\n"):
            with self.subTest(newline=newline):
                self.check_native_orphan(newline)

    def check_native_orphan(self, newline):
        tail = newline.join(("", "</parameter>", "</function>", "</tool_call>"))
        req = {**CHAT, "tool_choice": "auto"}
        self.serve(QwenTokenizer(), "Story." + tail + newline, model_name=server.qwen4.MODEL)
        self.assert_text(self.handler._openai, req, "Story.")
        self.assert_text(self.handler._responses, {"input": "Give an example.", "reasoning": {"effort": "none"},
                                                 "tools": [{"type": "function", **TOOL}]}, "Story.")
        self.assert_text(self.handler._anthropic, {"messages": CHAT["messages"], "thinking": {"type": "disabled"},
                                                  "tools": [{"name": "lookup", "input_schema": TOOL["parameters"]}]},
                         "Story.")
        self.assert_text(self.handler._openai, {**req, "stop": "</function>"}, "Story." + tail.split("</function>")[0])
        self.assert_text(self.handler._openai, {**req, "max_tokens": len(self.engine.script) - 1}, "Story." + tail + newline)
        self.assert_text(self.handler._openai, CHAT, "Story." + tail + newline)
        for text in ("Story." + tail + "\nMore", "Example:\n```xml" + tail, "Example:\n~~~xml" + tail,
                     "引用「" + tail, "> Example" + tail, "Story.\n</function>\n</tool_call>"):
            with self.subTest(text=text):
                self.serve(QwenTokenizer(), text, model_name=server.qwen4.MODEL)
                self.assert_text(self.handler._openai, req, text)
        # Same decoded bytes, including the exact triplet, without a special end token.
        self.serve(QwenTokenizer(), "", model_name=server.qwen4.MODEL)
        self.engine.script = self.svc.tok.encode("Story." + tail) + self.engine.script
        self.assert_text(self.handler._openai, req, "Story." + tail)

    def test_native_orphan_after_reasoning_holds_at_each_split(self):
        end_id = QwenTokenizer.special_tokens["</tool_call>"]
        for newline in ("\n", "\r\n"):
            prefix = newline.join(("検討</think>回答。", "</parameter>", "</function>", ""))
            for split in range(len(prefix) + 1):
                parser = OutputParser(thinking=True, tools=[TOOL], stream_tools=True, qwen4_end_id=end_id)
                events = parser.feed(prefix[:split]) + parser.feed(prefix[split:])
                events += parser.feed("</tool_call>", token_id=end_id)
                parser.discard_orphan_tail()
                events += parser.finish()
                self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "検討")
                self.assertEqual("".join(e.text for e in events if e.kind == "content"), "回答。")

    def test_mcp_not_started_or_offered_even_for_token_count(self):
        hub = self.svc.mcp = Mock(threads=[])
        hub.template_tools.return_value = [TOOL]
        plain = self.svc.chat_token_count(CHAT)
        request = {**CHAT, "strata_mcp": True}
        self.assertEqual(self.svc.chat_token_count(request), plain)
        self.request(self.handler._openai, request)
        self.assertEqual(len(self.engine.last_prompt), plain["prompt_tokens"])
        hub.wait.assert_not_called()
        hub.template_tools.assert_not_called()
        hub.call.assert_not_called()
        self.assertTrue(request["strata_mcp"])

    def test_no_reasoning_rescue_or_markup_repair_with_tools_disabled(self):
        example = CALL + "</think>\n\n" + CALL
        for i in range(len(example) + 1):
            parser = OutputParser(thinking=True, tools=[TOOL], stream_tools=True, recover=True,
                                  repair_tail=True, allow_tool_calls=False)
            events = parser.feed(example[:i]) + parser.feed(example[i:]) + parser.finish()
            self.assertEqual({e.kind for e in events}, {"reasoning", "content"})
            for kind in ("reasoning", "content"):
                self.assertEqual("".join(e.text for e in events if e.kind == kind), CALL)

    def test_call_formats_keep_defaults_and_respect_explicit_none(self):
        examples = {
            "function": CALL,
            "gemma": '<|tool_call>call:lookup{city:<|"|>Tokyo<|"|>}<tool_call|>',
            "lfm2": "<|tool_call_start|>[lookup(city='Tokyo')]<|tool_call_end|>",
            "inkling2": '<|message_model|>lookup<|content_invoke_tool_json|>{"name":"lookup","args":'
                        '{"city":"Tokyo"}}<|end_message|>',
        }
        for family, script in examples.items():
            with self.subTest(family=family):
                tok = ChannelTokenizer()
                svc = server.Service(server.MockEngine(tok, script), tok, SimpleNamespace(call_format=family))
                for choice in ("auto", "none"):
                    events = [x for kind, x in svc.run(tok.encode("prompt"), False, [TOOL], 512,
                              {"tool_choice": choice}, threading.Event()) if kind == "event"]
                    calls = [e.kind for e in events if e.kind.startswith("tool_")]
                    if choice == "auto":
                        self.assertIn("tool_call", calls)
                    else:
                        self.assertFalse(calls)
                        self.assertIn("Tokyo", "".join(e.text for e in events if e.kind == "content"))


if __name__ == "__main__":
    unittest.main()
