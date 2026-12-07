import json
import threading
import unittest
from types import SimpleNamespace

from serve import server
from serve.frontend import CALL_START, forced_call


TOOLS = [
    {"name": name, "parameters": {"type": "object", "properties": {"id": {"type": "string"}}}}
    for name in ("read_shipment", "read_invoice")
]
PREFIX = "I will check the shipment."
MALFORMED = "<tool_call>\n<unknown>\n</tool_call>"
CALL = ("<tool_call>\n<function=read_shipment>\n"
        "<parameter=id>\nLH-128-A\n</parameter>\n</function>\n</tool_call>")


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


if __name__ == "__main__":
    unittest.main()
