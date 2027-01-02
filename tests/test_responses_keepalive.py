"""Responses wire regression for tool arguments buffered by the assembler."""
import base64
from io import BytesIO
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from serve import server
from serve.frontend import ChatTemplate, Event, ToolCall
from serve.responses import Assembler, ENCRYPTED_PREFIX, collect, input_messages


class ResponseStream(unittest.TestCase):
    def test_partial_snapshots_and_done_events_do_not_share_mutable_items(self):
        asm = Assembler({}, "demo", 7, {}, True)
        events = asm.start()
        for index, kind in enumerate(("reasoning", "content", "reasoning", "content")):
            prefix = f"{index}行目"
            events += asm.feed(Event(kind, prefix))
            progress = asm.in_progress()
            events.append(progress)
            events += asm.feed(Event(kind, "の続き"))
            events += asm.feed(Event(kind, "。"))
            expected = prefix + "の続き。"
            self.assertEqual(asm.snapshot()["output"][index]["content"][0]["text"], expected)
            self.assertEqual(progress["response"]["output"][index]["content"][0]["text"], prefix)
            self.assertEqual(progress["response"]["output"][index]["status"], "in_progress")
        events += asm.finish({"finish": "stop"})
        self.assertEqual([e["sequence_number"] for e in events], list(range(len(events))))
        self.assertEqual(events[0]["response"]["output"], [])
        done = [e for e in events if e["type"] == "response.output_item.done"]
        self.assertEqual([e["output_index"] for e in done], list(range(4)))
        self.assertEqual([e["item"] for e in done], collect(events)["output"])
        for index, event in enumerate(done):
            item = event["item"]
            text = f"{index}行目の続き。"
            self.assertEqual(item["content"][0]["text"], text)
            if item["type"] == "reasoning":
                encoded = item["encrypted_content"].removeprefix(ENCRYPTED_PREFIX)
                self.assertEqual(json.loads(base64.b64decode(encoded)), {"text": text})

    def test_long_arguments_and_following_whole_calls(self):
        asm = Assembler({}, "demo", 0, {"edit": (None, "edit", "custom")}, False)
        call = ToolCall("save", {"body": "長文📄" * 8192, "path": "文書.txt"})
        args = json.dumps(call.arguments, ensure_ascii=False)
        asm.feed(Event("tool_start", call=call))
        deltas = []
        for start in range(0, len(args), 3):
            delta, = asm.feed(Event("tool_args", args[start:start + 3], call))
            deltas.append(delta["delta"])
            if start == 4095:
                partial = asm.in_progress()["response"]["output"][0]
        self.assertEqual("".join(deltas), args)
        self.assertEqual(asm.feed(Event("tool_call", call=call))[0]["arguments"], args)
        self.assertEqual(partial["arguments"], args[:4098])
        asm.feed(Event("tool_call", call=ToolCall("save", {"body": "次"})))
        asm.feed(Event("tool_call", call=ToolCall("edit", {"input": "更新"})))
        first, second, third = collect(asm.finish({"finish": "stop"}))["output"]
        self.assertEqual(first["arguments"], args)
        self.assertEqual(json.loads(second["arguments"]), {"body": "次"})
        self.assertEqual(third["input"], "更新")

    def test_partial_output_survives_failure_and_length_limit(self):
        for failure in (False, True):
            for kind in ("content", "reasoning", "tool_args"):
                with self.subTest(failure=failure, kind=kind):
                    asm = Assembler({}, "demo", 0, {}, False)
                    call = ToolCall("save", {})
                    if kind == "tool_args":
                        asm.feed(Event("tool_start", call=call))
                    asm.feed(Event(kind, "断", call))
                    asm.feed(Event(kind, "片", call))
                    final = asm.failed("stopped") if failure else asm.finish({"finish": "length"})[-1]
                    item, = final["response"]["output"]
                    self.assertEqual(item["status"], "incomplete")
                    text = item["arguments"] if kind == "tool_args" else item["content"][0]["text"]
                    self.assertEqual(text, "断片")


class ResponseToolHistory(unittest.TestCase):
    def test_explanation_after_calls_preserves_result_order(self):
        calls = [{"type": "function_call", "name": name, "arguments": "{}", "call_id": name}
                 for name in ("buyer", "price")]
        results = [{"type": "function_call_output", "call_id": name, "output": value}
                   for name, value in (("price", "2,500円"), ("buyer", "鈴木"))]
        explanation = {"role": "assistant", "content": [{"type": "output_text", "text": "確認します。"}]}
        messages = input_messages({"input": [{"role": "assistant", "content": "注文の詳細を"},
                                             *calls, explanation, *results]})
        self.assertEqual([m["role"] for m in messages], ["assistant", "tool", "tool"])
        self.assertEqual([m["content"] for m in messages], ["注文の詳細を\n確認します。", "鈴木", "2,500円"])
        self.assertEqual([c["function"]["name"] for c in messages[0]["tool_calls"]], ["buyer", "price"])

    def test_new_reasoning_keeps_a_separate_assistant_message(self):
        messages = input_messages({"input": [
            {"type": "function_call", "name": "lookup", "arguments": "{}", "call_id": "a"},
            {"type": "reasoning", "content": [{"type": "reasoning_text", "text": "next"}]},
            {"role": "assistant", "content": "another turn"}]})
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[1], {"role": "assistant", "content": "another turn", "reasoning_content": "next"})


class ResponseKeepalive(unittest.TestCase):
    def run_tool(self, kind, stream=True):
        name = "update_document"
        body = "First line.\nSecond line."
        arguments = {"input": body}
        partial = ToolCall(name, {}, "call_test")
        finished = ToolCall(name, arguments, partial.id)
        tokenizer = server.ByteTokenizer()
        template = Path(__file__).resolve().parents[1] / "serve/chat_template.jinja"
        service = server.Service(server.MockEngine(tokenizer, ""), tokenizer, ChatTemplate(template), model_name="test")
        clock = 0.0

        def run(*_args):
            nonlocal clock
            yield "event", Event("tool_start", call=partial)
            clock = 11.0
            yield "event", Event("tool_args", '{"input":', partial)
            clock = 22.0
            yield "event", Event("tool_args", json.dumps(body) + "}", partial)
            clock = 23.0
            yield "event", Event("tool_call", call=finished)
            yield "done", {"finish": "stop", "completion_tokens": 8}

        service.run = run
        handler = object.__new__(server.make_handler(service))
        handler.headers = {}
        handler.wfile = BytesIO()
        handler._watch_client = lambda _cancel: None
        handler._sse = lambda: None
        handler._json = lambda status, response: setattr(handler, "json_response", (status, response))
        tool = {"type": kind, "name": name, "description": "Update the document."}
        if kind == "function":
            tool["parameters"] = {"type": "object", "properties": {"input": {"type": "string"}}}
        request = {"model": "test", "input": "Update the document.", "tools": [tool], "stream": stream}
        with patch.object(server.time, "monotonic", side_effect=lambda: clock):
            handler._responses(request)
        if not stream:
            status, response = handler.json_response
            self.assertEqual(status, 200)
            return body, response
        wire = handler.wfile.getvalue().decode()
        events = [json.loads(line[6:]) for line in wire.splitlines() if line.startswith("data: ")]
        return body, wire, events

    def test_custom_tool_keeps_stream_active_while_input_is_buffered(self):
        body, wire, events = self.run_tool("custom")
        buffer_start = wire.index("event: response.output_item.added\n")
        buffer_end = wire.index("event: response.custom_tool_call_input.delta\n")
        buffered = wire[buffer_start:buffer_end]
        self.assertIn(": keep-alive\n\n", buffered)
        self.assertIn("event: response.in_progress\n", buffered)
        self.assertEqual([event["delta"] for event in events
                          if event["type"] == "response.custom_tool_call_input.delta"], [body])
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertEqual([event["sequence_number"] for event in events], list(range(len(events))))

    def test_function_arguments_continue_to_stream_without_extra_heartbeats(self):
        body, wire, events = self.run_tool("function")
        self.assertNotIn(": keep-alive", wire)
        self.assertEqual([event["type"] for event in events].count("response.in_progress"), 1)
        arguments = "".join(event["delta"] for event in events
                            if event["type"] == "response.function_call_arguments.delta")
        self.assertEqual(json.loads(arguments), {"input": body})
        self.assertEqual(events[-1]["type"], "response.completed")

    def test_nonstreaming_custom_tool_response_keeps_the_complete_input(self):
        body, response = self.run_tool("custom", stream=False)
        self.assertEqual(response["status"], "completed")
        self.assertEqual([item["input"] for item in response["output"] if item["type"] == "custom_tool_call"], [body])


if __name__ == "__main__":
    unittest.main()
