"""Missing Inkling channel boundaries, with real control IDs and literal token pieces."""
import json
from io import BytesIO
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

from serve import inkling_dialect as wire, server
from serve.frontend import InklingOutputParser


TOOL = {"name": "orders", "parameters": {"type": "object"}}
ARGS = {"id": "納品-007", "price": 500, "confirm": False}
CALL = json.dumps({"name": "orders", "args": ARGS}, ensure_ascii=False)
SPECIAL = wire.ALL_CHANNEL_TAGS


def decode(parts, finish="stop"):
    parser = InklingOutputParser([TOOL])
    events = []
    for token in parts:
        piece, special = token if isinstance(token, tuple) else (token, token in SPECIAL)
        events.extend(parser.feed_token(piece, special))
    return events + parser.finish(finish)


def text(events, kind):
    return "".join(ev.text for ev in events if ev.kind == kind)


class ChannelTokenizer(server.ByteTokenizer):
    SPECIALS = [*server.ByteTokenizer.SPECIALS, *sorted(SPECIAL.difference(server.ByteTokenizer.SPECIALS))]
    special_tokens = {tag: 256 + i for i, tag in enumerate(SPECIALS)}


class InklingBoundaries(unittest.TestCase):
    def check_call(self, events, hidden="", visible="", args=ARGS):
        self.assertEqual(text(events, "reasoning"), hidden)
        self.assertEqual(text(events, "content"), visible)
        tools = [ev for ev in events if ev.kind.startswith("tool_")]
        self.assertEqual([ev.kind for ev in tools], ["tool_start", "tool_args", "tool_call"])
        self.assertEqual(len({ev.call.id for ev in tools}), 1)
        self.assertEqual(json.loads(tools[1].text), args)
        self.assertEqual((tools[2].call.name, tools[2].call.arguments), ("orders", args))

    def test_recover_at_control_tokens_only(self):
        reasoning = [wire.MSG_MODEL, wire.CONTENT_THINK, "内部メモ"]
        answer = [wire.CONTENT_TEXT, "照会します"]
        for start, hidden, visible in (
            (["ord", "ers"], "", "orders"),
            (reasoning, "内部メモ", ""),
            (answer, "", "照会します"),
            (reasoning + [wire.END_MSG, "\n", "orders"], "内部メモ", "orders"),
            (answer + [wire.END_MSG, " ", "orders"], "", "照会しますorders"),
        ):
            for opener in (wire.CONTENT_TOOL_JSON, wire.CONTENT_TOOL_TEXT):
                with self.subTest(start=start, opener=opener):
                    self.check_call(decode([*start, opener, *CALL, wire.END_MSG]), hidden, visible)
        self.check_call(decode([*reasoning, wire.MSG_MODEL, "orders", wire.CONTENT_TOOL_JSON,
                                json.dumps({"arguments": ARGS}), wire.END_MSG]), "内部メモ")
        self.check_call(decode([*answer, wire.CONTENT_XML,
                                '<invoke name="orders"><param name="id">納品</param></invoke>', wire.END_MSG]),
                        visible="照会します", args={"id": "納品"})

    def test_separators_and_reopened_thought(self):
        events = decode([wire.CONTENT_THINK, "前", wire.END_MSG, "\r", "\n", wire.MSG_MODEL,
                         wire.CONTENT_THINK, "後", wire.END_MSG, "  ", "回答", wire.END_MSG])
        self.assertEqual(text(events, "reasoning"), "前後")
        self.assertEqual(text(events, "content"), "回答")

    def test_literal_tags_and_plain_tool_frames_never_execute(self):
        plain = wire.MSG_MODEL + "orders" + wire.CONTENT_TOOL_JSON + CALL + wire.END_MSG
        frame = "<tool_call>" + CALL + "</tool_call>"
        for sample in (plain, frame):
            for i in range(len(sample) + 1):
                events = decode([wire.CONTENT_TEXT, (sample[:i], False), (sample[i:], False), wire.END_MSG])
                self.assertEqual({ev.kind for ev in events}, {"content"})
                self.assertEqual(text(events, "content"), sample)
        for tag in SPECIAL:
            events = decode([wire.CONTENT_THINK, "考察", (tag, False), "続き", wire.END_MSG,
                             wire.CONTENT_TEXT, "結論", wire.END_MSG])
            self.assertEqual(text(events, "reasoning"), "考察" + tag + "続き")
            self.assertEqual(text(events, "content"), "結論")

    def test_examples_do_not_recover_missing_boundaries(self):
        for opener, closer in (("例 `", "`"), ("例「", "」"), ("例\n```json\n", "\n```"), ("> ", "")):
            for channel, kind in ((wire.CONTENT_TEXT, "content"), (wire.CONTENT_THINK, "reasoning")):
                with self.subTest(opener=opener, channel=channel):
                    for boundary in ([], [wire.END_MSG]):
                        example = [opener, *boundary, wire.MSG_MODEL, "orders", wire.CONTENT_TOOL_JSON, CALL, closer]
                        events = decode([channel, *example, wire.END_MSG])
                        self.assertEqual({ev.kind for ev in events}, {kind})
                        self.assertEqual(text(events, kind), "".join(example))

    def test_quoted_terminator_does_not_expose_the_rest_of_a_thought(self):
        example = ["例 `", wire.MSG_MODEL, "orders", wire.CONTENT_TOOL_JSON, CALL, wire.END_MSG, "` 以降も非公開"]
        events = decode([wire.CONTENT_THINK, *example, wire.END_MSG, wire.CONTENT_TEXT, "結論", wire.END_MSG])
        self.assertEqual(text(events, "reasoning"), "".join(example))
        self.assertEqual(text(events, "content"), "結論")
        self.assertFalse(any(ev.kind.startswith("tool_") for ev in events))

    def test_truncated_or_malformed_payload_cannot_be_reparsed_as_a_call(self):
        for reason in ("length", "cancel", "disconnect", "error"):
            for payload in (CALL, CALL[:-1], "<tool_call>" + CALL + "</tool_call>"):
                events = decode([wire.CONTENT_THINK, "秘密", wire.CONTENT_TOOL_JSON, payload], reason)
                self.assertEqual(text(events, "reasoning"), "秘密")
                self.assertEqual(text(events, "content"), payload)
                self.assertFalse(any(ev.kind.startswith("tool_") for ev in events))
        for payload in (CALL[:-1], "<tool_call>" + CALL + "</tool_call>"):
            events = decode([wire.CONTENT_TEXT, wire.CONTENT_TOOL_JSON, payload, wire.END_MSG])
            self.assertEqual(text(events, "content"), payload)
            self.assertFalse(any(ev.kind.startswith("tool_") for ev in events))
        for xml in ('<invoke name="orders"></tool_call>', 'example: <invoke name="orders"></invoke>'):
            events = decode([wire.CONTENT_THINK, "秘密", wire.CONTENT_XML, xml, wire.END_MSG])
            self.assertEqual(text(events, "content"), xml)
            self.assertFalse(any(ev.kind.startswith("tool_") for ev in events))

    def test_independent_calls_and_undeclared_tool(self):
        events = decode([wire.CONTENT_TEXT, "確認", wire.CONTENT_TOOL_JSON, CALL, wire.END_MSG,
                         wire.MSG_MODEL, "orders", wire.CONTENT_TOOL_JSON, '{"args":{"id":"002"}}', wire.END_MSG,
                         wire.CONTENT_TOOL_JSON, '{"name":"unlisted","args":{}}', wire.END_MSG])
        calls = [ev.call for ev in events if ev.kind == "tool_call"]
        self.assertEqual([c.arguments for c in calls], [ARGS, {"id": "002"}])
        self.assertNotEqual(calls[0].id, calls[1].id)

    def test_nested_tags_in_arguments_and_quoted_string_input(self):
        value = wire.MSG_MODEL + wire.CONTENT_THINK + wire.CONTENT_TEXT + "</tool_call>"
        parts = [wire.CONTENT_TOOL_JSON, '{"name":"orders","args":{"note":"', wire.MSG_MODEL,
                 wire.CONTENT_THINK, wire.CONTENT_TEXT, '</tool_call>"}}', wire.END_MSG]
        self.check_call(decode(parts), args={"note": value})
        example = "書式 " + wire.CONTENT_TOOL_JSON + CALL + " 例"
        raw = wire.CONTENT_THINK + example + wire.END_MSG + wire.CONTENT_TEXT + "結論" + wire.END_MSG
        for i in range(len(raw) + 1):
            parser = InklingOutputParser([TOOL])
            events = parser.feed(raw[:i]) + parser.feed(raw[i:]) + parser.finish("stop")
            self.assertEqual(text(events, "reasoning"), example)
            self.assertEqual(text(events, "content"), "結論")
            self.assertFalse(any(ev.kind.startswith("tool_") for ev in events))

    def test_service_distinguishes_literal_bytes_from_control_ids_and_honors_choice(self):
        tok = ChannelTokenizer()
        script = wire.CONTENT_THINK + "非公開" + wire.CONTENT_TOOL_JSON + CALL + wire.END_MSG
        engine = server.MockEngine(tok, script)
        svc = server.Service(engine, tok, SimpleNamespace(call_format="inkling2"), model_name="inkling-2-mini")
        for choice, special in (("auto", True), ("none", True), ("auto", False)):
            with self.subTest(choice=choice, special=special):
                engine.script = tok.encode(script, parse_special=special) + tok.encode(server.IM_END, parse_special=True)
                reply = list(svc.run(tok.encode("注文確認"), True, [TOOL], 512, {"tool_choice": choice},
                                     threading.Event()))
                events = [event for kind, event in reply if kind == "event"]
                if special and choice == "auto":
                    self.check_call(events, "非公開")
                else:
                    self.assertFalse(any(ev.kind.startswith("tool_") for ev in events))
                    if special:
                        self.assertNotIn("非公開", text(events, "content"))
                    else:
                        self.assertEqual(text(events, "content"), script)

    def test_openai_handler_has_same_call_in_stream_and_single_response(self):
        tok = ChannelTokenizer()
        script = wire.CONTENT_THINK + "内部" + wire.CONTENT_TOOL_JSON + CALL + wire.END_MSG
        template = SimpleNamespace(call_format="inkling2", render=lambda *args, **kw: "注文確認")
        svc = server.Service(server.MockEngine(tok, script), tok, template, model_name="inkling-2-mini")
        handler = object.__new__(server.make_handler(svc))
        handler.headers = {"Content-Type": "application/json"}
        handler._watch_client = lambda cancel: None
        handler._json, handler._sse, handler.wfile = Mock(), Mock(), BytesIO()
        req = dict(messages=[{"role": "user", "content": "注文確認"}], max_tokens=512,
                   tools=[{"type": "function", "function": TOOL}])
        handler._openai(req)
        status, response = handler._json.call_args.args
        self.assertEqual(status, 200)
        choice, = response["choices"]
        self.assertEqual(choice["finish_reason"], "tool_calls")
        self.assertFalse(choice["message"]["content"])
        self.assertEqual(choice["message"]["reasoning_content"], "内部")
        call, = choice["message"]["tool_calls"]
        self.assertEqual(call["function"]["name"], "orders")
        self.assertEqual(json.loads(call["function"]["arguments"]), ARGS)
        handler._openai(dict(req, stream=True))
        chunks = [json.loads(line[6:])["choices"][0] for line in handler.wfile.getvalue().splitlines()
                  if line.startswith(b"data: {")]
        self.assertEqual(chunks[-1]["finish_reason"], "tool_calls")
        calls = [tc["function"] for chunk in chunks for tc in chunk["delta"].get("tool_calls", [])]
        self.assertEqual([tc["name"] for tc in calls if tc.get("name")], ["orders"])
        self.assertEqual(json.loads("".join(tc.get("arguments", "") for tc in calls)), ARGS)
        self.assertFalse(any(x["delta"].get("content") for x in chunks))


if __name__ == "__main__":
    unittest.main()
