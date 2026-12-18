"""Stream boundaries around inline code, Markdown examples and real Qwen tool calls."""
import unittest

from serve.frontend import OutputParser


END = "</think>"
PLAN = "Review `amount = subtotal - discounts;`"
TOOLS = [{"name": "read", "parameters": {
    "type": "object", "properties": {"document": {"type": "string"}}, "required": ["document"],
}}]
CALL = ("<tool_call>\n<function=read>\n<parameter=document>\nA-17\n</parameter>\n"
        "</function>\n</tool_call>")


class ReasoningBoundary(unittest.TestCase):
    def check(self, text, reasoning, answer="", documents=(), *, finish="stop", allow_tools=True):
        for cut in range(-1, len(text) + 1):
            chunks = text if cut < 0 else (text[:cut], text[cut:])
            parser = OutputParser(thinking=True, tools=TOOLS, stream_tools=True, recover=True,
                                  allow_tool_calls=allow_tools)
            events = [e for chunk in chunks for e in parser.feed(chunk)]
            self.assertFalse(any(e.kind.startswith("tool_") for e in events), (text, cut))
            events += parser.finish(finish)
            calls = [(e.kind, e.call.name, e.call.arguments) for e in events if e.kind.startswith("tool_")]
            self.assertEqual(calls, [("tool_call", "read", {"document": doc}) for doc in documents], (text, cut))
            for kind, expected in (("reasoning", reasoning), ("content", answer)):
                self.assertEqual("".join(e.text for e in events if e.kind == kind), expected, (text, cut))

    def test_two_calls_after_inline_statement(self):
        text = PLAN + END + CALL + CALL.replace("A-17", "B-28")
        self.assertEqual(len(text) + 1, 230)
        self.check(text, PLAN, documents=("A-17", "B-28"))

    def test_newline_still_streams_calls(self):
        text = PLAN + END + "\n" + CALL + CALL.replace("A-17", "B-28")
        for cut in range(len(text) + 1):
            parser = OutputParser(thinking=True, tools=TOOLS, stream_tools=True, recover=True)
            events = parser.feed(text[:cut]) + parser.feed(text[cut:])
            self.assertTrue(any(e.kind == "tool_start" for e in events), cut)
            events += parser.finish("stop")
            self.assertEqual([e.call.arguments for e in events if e.kind == "tool_call"],
                             [{"document": "A-17"}, {"document": "B-28"}], cut)

    def test_code_answer(self):
        answer = "```python\nprint(amount)\n```"
        for plan in (PLAN, "Use ``a ` b;``", "Mention ``` as punctuation.\n",
                     "The marker ``` is inline.\r\n", "Consider `x = 1; `"):
            self.check(plan + END + "\n\n" + answer, plan, answer)

    def test_literal_end_inside_draft_code(self):
        answer = "```xml\n<result/>\n```"
        for fence in ("```", "~~~", "````", "~~~~"):
            inner = "```\n" if len(fence) > 3 else ""
            plan = fence + "xml\n" + inner + END + CALL + "\n" + inner + fence
            for sep in ("", "\n", "\r\n"):
                self.check(plan + sep + END + answer, plan + sep, answer)

    def test_fence_in_prose_list_and_block_quote(self):
        for prefix, indent in (("- ", "  "), ("1. ", "   "), ("> ", "> "), ("> - ", ">   ")):
            for marker in ("```", "~~~"):
                plan = prefix + marker + "xml\n" + indent + END + CALL + "\n" + indent + marker
                self.check(plan + END + "結果", plan, "結果")
        for plan in ("Use ``` for code.\nThen use `a;`", 'Review `a = ";`'):
            self.check(plan + END + "結果", plan, "結果")
            self.check(plan + END + CALL, plan, documents=("A-17",))

    def test_quoted_tool_examples_never_dispatch(self):
        tail = END + CALL
        for plan in ("Example `" + tail + "`", "Example ``" + tail + "``",
                     "Example `prefix " + tail + "`", "Example `" + END + "\n" + CALL + "`",
                     "A quote: \"" + PLAN + tail + "\"", "> " + PLAN + tail,
                     "Example `\n" + tail + "`", "Example ``\n" + tail + "``",
                     "例「" + tail + "」", "Example: \"tag " + tail + "\"",
                     "Example:\n\n    " + PLAN + tail, "Example: \\" + "`" + tail):
            self.check(plan + "\n" + END + "result", plan + "\n", "result")

    def test_reject_ambiguous_and_incomplete_calls(self):
        for call in (CALL[:-1], CALL + CALL[:-3], CALL + "\nexample only",
                     CALL.replace("read", "other"), CALL.replace("document", "unknown"),
                     CALL.replace("</function>", ""), CALL + CALL.replace("document", "unknown")):
            text = PLAN + END + call
            self.check(text, text)
        for finish in ("length", "cancel", "error"):
            text = PLAN + END + CALL
            self.check(text, text, finish=finish)

    def test_tools_disabled(self):
        self.check(PLAN + END + CALL, PLAN, CALL, allow_tools=False)

    def test_forced_boundary_closes_an_unfinished_fence(self):
        parser = OutputParser(thinking=True, tools=TOOLS)
        draft = "~~~\n" + END + CALL
        events = parser.feed(draft) + parser.feed(END, injected_close=True) + parser.feed("answer") + parser.finish()
        self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), draft)
        self.assertEqual("".join(e.text for e in events if e.kind == "content"), "answer")
        self.assertFalse(any(e.kind.startswith("tool_") for e in events))


if __name__ == "__main__":
    unittest.main()
