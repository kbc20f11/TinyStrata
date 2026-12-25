"""Validate tool declarations before the response stream begins."""
import unittest
from unittest.mock import patch

from serve import frontend, mcp, responses


class ToolSchemaTests(unittest.TestCase):
    def test_nonfinite_tool_arguments_remain_json_text(self):
        # Strings, finite numbers and arbitrarily large integer IDs keep their types.
        for token in ("NaN", "-Infinity", "Infinity", "1e999", "-1.0e+400"):
            with self.subTest(token=token):
                self.assertEqual(frontend.coerce_tool_value(token, "number"), token)
                self.assertEqual(frontend.parse_gemma_tool_call("call:f{x:" + token + "}").arguments["x"], token)
                self.assertEqual(frontend.parse_lfm2_tool_calls("[f(x=" + token + ")]")[0].arguments["x"], token)
                body = '{"name":"f","arguments":{"items":[1.25,9007199254740993,' + token + ']}}'
                call = frontend.json_tool_call(body, {"f": {}})
                self.assertEqual(call.arguments["items"], [1.25, 9007199254740993, token])
        self.assertEqual(frontend.coerce_tool_value("1e2", "number"), 100)
        self.assertEqual(frontend.coerce_tool_value("1e2", "string"), "1e2")

    def test_bad_properties_on_all_routes(self):
        for props in ([], ["city"], "city", None, True, {"city": ["string"]}):
            params = {"type": "object", "properties": props}
            fn = {"name": "lookup", "parameters": params}
            with self.subTest(props=props):
                with self.assertRaisesRegex(ValueError, r"tools\[0\].*properties"):
                    frontend.openai_to_messages({"messages": [], "tools": [{"type": "function", "function": fn}]})
                with self.assertRaisesRegex(ValueError, "input_schema.*properties"):
                    frontend.anthropic_to_messages({"messages": [], "tools": [{"name": "lookup", "input_schema": params}]})
                with self.assertRaisesRegex(responses.ResponsesError, "properties") as exc:
                    responses.request_tools({"tools": [{"type": "function", **fn}]})
                self.assertEqual(exc.exception.param, "tools[0].parameters")

    def test_responses_namespace_and_additional_tools(self):
        tool = {"type": "function", "name": "lookup", "parameters": {"properties": [1]}}
        group = {"type": "namespace", "name": "weather", "tools": [tool]}
        with self.assertRaises(responses.ResponsesError) as exc:
            responses.request_tools({"input": [{"type": "additional_tools", "tools": [group]}]})
        self.assertEqual(exc.exception.param, "tools[0].tools[0].parameters")

    def test_mcp_discovery_skips_only_invalid_tools(self):
        bad = {"name": "bad", "inputSchema": {"properties": ["city"]}}
        good = {"name": "lookup", "inputSchema": {"properties": {"city": {"type": "string"}}}}
        server = mcp.McpServer("weather", {}, mcp.DEFAULTS)
        with patch.object(mcp, "StdioTransport") as transport, patch.object(mcp, "print_diagnostic"):
            transport.return_value.request.side_effect = [
                {}, {"tools": [bad], "nextCursor": "page-2"}, {"tools": [good]}]
            self.assertTrue(server.start())
        self.assertEqual(server.tools, [good])

    def test_boolean_subschemas_dont_declare_a_type(self):
        props = {"a": True, "b": False, "s": {"type": "string"}}
        fn = {"name": "lookup", "parameters": {"type": "object", "properties": props}}
        _, tools, _ = frontend.openai_to_messages({"messages": [], "tools": [fn]})
        body = "<function=lookup><parameter=a>7</parameter><parameter=s>7</parameter></function>"
        expected = {"a": 7, "s": "7"}
        self.assertEqual(frontend.parse_tool_call(body, fn).arguments, expected)
        self.assertEqual(frontend.parse_gemma_tool_call("call:lookup{a:7,s:7}", fn).arguments, expected)
        parser = frontend.OutputParser(thinking=False, tools=tools, stream_tools=True)
        events = parser.feed(f"<tool_call>{body}</tool_call>") + parser.finish()
        self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"], [expected])
