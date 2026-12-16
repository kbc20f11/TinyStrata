"""Explicit tool_choice=none must hold even if the model emits valid tool syntax."""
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


class ToolChoiceNone(unittest.TestCase):
    def setUp(self):
        tok = server.ByteTokenizer()
        self.engine = server.MockEngine(tok, CALL)
        template = ChatTemplate(Path(__file__).resolve().parents[1] / "serve/chat_template.jinja")
        self.svc = server.Service(self.engine, tok, template)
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

    def test_no_structured_calls_in_any_wire_format(self):
        responses = {"input": "Give an example.", "reasoning": {"effort": "none"},
                     "tools": [{"type": "function", **TOOL}], "tool_choice": "none"}
        anthropic = {"messages": CHAT["messages"], "thinking": {"type": "disabled"},
                     "tools": [{"name": "lookup", "input_schema": TOOL["parameters"]}],
                     "tool_choice": {"type": "none"}}
        for route, req in ((self.handler._openai, CHAT), (self.handler._responses, responses),
                           (self.handler._anthropic, anthropic)):
            with self.subTest(route=route.__name__):
                result = self.request(route, req)
                stream = self.request(route, req, True)
                self.assertIn(CALL, json.dumps(result))
                self.assertTrue(stream)
                for body in (result, stream):
                    self.assertNotRegex(json.dumps(body), r'"(?:tool_calls|tool_use|function_call|input_json_delta)"')
                if route == self.handler._openai:
                    chunks = (c["choices"][0]["delta"].get("content", "") for c in stream)
                elif route == self.handler._responses:
                    chunks = (c["delta"] for c in stream if c["type"] == "response.output_text.delta")
                else:
                    chunks = (c["delta"]["text"] for c in stream if c.get("delta", {}).get("type") == "text_delta")
                self.assertEqual("".join(chunks), CALL)
        self.assertEqual(self.request(self.handler._count_tokens, anthropic)["input_tokens"],
                         len(self.engine.last_prompt))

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
