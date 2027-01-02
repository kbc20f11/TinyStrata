import threading
import unittest
from types import SimpleNamespace

from serve import inkling_dialect, server
from serve.frontend import forced_call
from serve.qwen4_runtime import MODEL as QWEN4


class InklingTokenizer(server.ByteTokenizer):
    SPECIALS = [*server.ByteTokenizer.SPECIALS,
                *sorted(inkling_dialect.ALL_CHANNEL_TAGS.difference(server.ByteTokenizer.SPECIALS))]

    @property
    def special_tokens(self):
        return {tag: 256 + i for i, tag in enumerate(self.SPECIALS)}


class ThinkingBudgetReserve(unittest.TestCase):
    THOUGHT = 'Checking the record in order. ' * 32

    def run_reply(self, scripts, limit, *, budget=8192, actual_limit=None, tools=None, force=None,
                  model=QWEN4, dialect='function', close_retry=False):
        prompt = '<|channel>thought\n' if dialect == 'gemma' else 'records'
        tok = InklingTokenizer() if dialect == 'inkling2' else server.ByteTokenizer()
        ids = tok.encode(prompt, parse_special=True)
        engine = server.MockEngine(tok, scripts)
        if actual_limit is not None:
            engine.context_auto = True
            engine.max_context = len(ids) + server.CTX_SLACK + actual_limit
        svc = server.Service(engine, tok, SimpleNamespace(call_format=dialect), model_name=model,
                             fit_max_tokens=actual_limit is not None)
        svc.reasoning_budget_tokens = 8192
        svc.reasoning_close_retry = close_retry
        result = list(svc.run(ids, True, tools, limit, {'reasoning_budget_tokens': budget},
                              threading.Event(), force=force))
        events = [event for kind, event in result if kind == 'event']
        reason = ''.join(event.text for event in events if event.kind == 'reasoning')
        content = ''.join(event.text for event in events if event.kind == 'content')
        done = next(event for kind, event in result if kind == 'done')
        return reason, content, done, events

    def test_answer_uses_its_entire_reserve_with_the_full_wrap(self):
        answer = ('Shipment LH-128-A; owner Sato; deadline April 6, 16:00 JST; '
                  'amount JPY 84,200; invoice after quality approval.')
        limit = 2 * (len(answer) + 1)
        reason, content, done, _ = self.run_reply([self.THOUGHT, answer], limit)
        self.assertTrue(reason.endswith(server.QWEN4_REASONING_WRAP_UP.split('</think>')[0]))
        self.assertEqual((content, done['finish'], done['completion_tokens']), (answer, 'stop', limit))

    def test_budget_wrap_matches_the_next_turn_template(self):
        for model, close in ((QWEN4, '</think>'), ('qwen3.6-35b-a3b', '\n</think>\n\n')):
            with self.subTest(model=model):
                reason, content, done, _ = self.run_reply([self.THOUGHT, 'OK'], 320, budget=12, model=model)
                self.assertEqual(content, 'OK')
                self.assertEqual(reason, self.THOUGHT[:12] + server.REASONING_WRAP_TEXT + close.split('<')[0])
                self.assertEqual(done['reasoning_tokens'], 12 + len(server.REASONING_WRAP_TEXT + close.rstrip()))

    def test_small_effective_limit_uses_only_the_dialect_close(self):
        answer = 'LH-128-A | Sato | JPY 84,200'
        for limit, actual_limit in ((64, None), (1024, 64)):
            with self.subTest(limit=limit, actual_limit=actual_limit):
                reason, content, done, _ = self.run_reply([self.THOUGHT, answer], limit,
                                                           actual_limit=actual_limit)
                self.assertNotIn('time to give my answer', reason)
                self.assertEqual((content, done['finish']), (answer, 'stop'))
                self.assertLessEqual(done['completion_tokens'], 64)

    def test_bare_qwen4_close_after_a_quote_is_not_literal_text(self):
        reason, content, done, _ = self.run_reply(['x' * 22 + '"' + self.THOUGHT, 'LH-128-A'], 64)
        self.assertEqual(reason, 'x' * 22 + '"\n')
        self.assertEqual((content, done['finish']), ('LH-128-A', 'stop'))

    def test_short_budget_close_after_open_backtick_keeps_code_answer(self):
        thought, answer = 'Check the record `', '`LH-128-A`'
        for model in (QWEN4, 'qwen3.6-35b-a3b'):
            with self.subTest(model=model):
                reason, content, done, _ = self.run_reply([thought + self.THOUGHT, answer], 64,
                                                          budget=len(thought), model=model)
                self.assertEqual((reason, content, done['finish']), (thought + '\n', answer, 'stop'))
                self.assertEqual(done['reasoning_tokens'], len(thought + '\n</think>'))

    def test_clover_generates_a_separate_answer_after_early_stop(self):
        for config, expected in (({"arch": "clover_moe"}, "answer"),
                                 ({"arch": "clover_moe", "reasoning_close_retry": False}, ""),
                                 ({"arch": "qwen35moe"}, ""),
                                 ({"arch": "qwen35moe", "reasoning_close_retry": True}, "answer")):
            with self.subTest(config=config):
                tok = server.ByteTokenizer()
                engine = server.MockEngine(tok, ["private", "answer"])
                svc = server.Service(engine, tok, SimpleNamespace(call_format="function"),
                                     model_name="clover-35b-a3b-preview", generation_defaults=config)
                events = [e for k, e in svc.run([1], True, None, 64, {}, threading.Event()) if k == "event"]
                self.assertEqual("".join(e.text for e in events if e.kind == "reasoning").strip(), "private")
                self.assertEqual("".join(e.text for e in events if e.kind == "content"), expected)

    def test_retry_close_is_structural_but_a_generated_quote_stays_literal(self):
        thought = 'Quoted `</think>` is literal. Check `'
        for model in (QWEN4, 'qwen3.6-35b-a3b'):
            for answer in ('`LH-128-A`', 'LH-128-A', '```text\nLH-128-A\n```'):
                with self.subTest(model=model, answer=answer):
                    reason, content, done, _ = self.run_reply([thought, answer], 256, budget=0,
                                                              model=model, close_retry=True)
                    expected = thought if model == QWEN4 else thought + '\n'
                    self.assertEqual((reason, content, done['finish']), (expected, answer, 'stop'))
                    self.assertEqual(done['reasoning_tokens'], len(expected + '</think>'))

    def test_retry_keeps_a_tag_held_for_lookahead_out_of_the_answer(self):
        thought, answer = 'Quoted `\n</think>\n', '`LH-128-A`'
        reason, content, _, _ = self.run_reply([thought, answer], 256, budget=0, close_retry=True)
        self.assertEqual((reason, content), (thought, answer))

    def test_late_utf8_boundary_uses_the_bare_close_to_keep_the_reserve(self):
        wrap_cost = len(server.ByteTokenizer().encode(server.QWEN4_REASONING_WRAP_UP, parse_special=True))
        thought = 'x' * (128 - wrap_cost - 1) + '課'
        answer = 'LH-128-A'
        reason, content, done, _ = self.run_reply([thought + self.THOUGHT, answer], 256)
        self.assertEqual(reason, thought + '\n')
        self.assertEqual((content, done['finish']), (answer, 'stop'))

    def test_zero_can_disable_the_configured_thinking_budget(self):
        reason, content, done, _ = self.run_reply(['Checking the record.</think>LH-128-A'], 64, budget=0)
        self.assertEqual((reason, content, done['finish']), ('Checking the record.', 'LH-128-A', 'stop'))

    def test_tool_opening_fits_with_a_bare_close_in_a_tight_limit(self):
        tools = [{'name': 'tracking', 'parameters': {'type': 'object', 'properties': {
            'shipment': {'type': 'string'}}, 'required': ['shipment']}}]
        force = forced_call({'type': 'function', 'function': {'name': 'tracking'}}, tools)
        followup = '<parameter=shipment>\nLH-128-A\n</parameter>\n</function>\n</tool_call>'
        reason, _, _, events = self.run_reply([self.THOUGHT, followup], 160, tools=tools, force=force)
        self.assertNotIn('time to give my answer', reason)
        calls = [event.call for event in events if event.kind == 'tool_call']
        self.assertEqual([(call.name, call.arguments) for call in calls],
                         [('tracking', {'shipment': 'LH-128-A'})])

    def test_gemma_and_inkling_keep_their_own_closing_markers(self):
        for dialect, model, thought, answer in (
            ('gemma', 'gemma-4-26b-a4b-it', self.THOUGHT, 'LH-128-A'),
            ('inkling2', 'inkling-2-mini', inkling_dialect.MSG_MODEL + inkling_dialect.CONTENT_THINK + self.THOUGHT,
             inkling_dialect.MSG_MODEL + inkling_dialect.CONTENT_TEXT + 'LH-128-A' + inkling_dialect.END_MSG),
        ):
            with self.subTest(dialect=dialect):
                reason, content, _, _ = self.run_reply([thought, answer], 64, model=model, dialect=dialect)
                self.assertNotIn('time to give my answer', reason)
                self.assertNotIn('</think>', reason)
                self.assertEqual(content, 'LH-128-A')


if __name__ == '__main__':
    unittest.main()
