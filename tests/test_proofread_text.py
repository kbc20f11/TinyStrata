"""Language detection, protection and conservative assembly on completed prose."""
import json
import unittest
from unittest.mock import Mock

from serve.proofread_text import candidates, proofread, protected_ranges


def responses(*values):
    return Mock(side_effect=[json.dumps(item, ensure_ascii=False) for item in values])


class JapaneseAnswer(unittest.TestCase):
    def test_multiline_quotes_indented_code_and_names(self):
        text = '王伟さんの説明は「発注日を\n**slightly**変更します。」です。\n    # early なら中断'
        self.assertEqual(candidates(text, ''), [])

    def test_only_suspicious_prose_is_analyzed(self):
        answer = (
            '登録は Orion と QuickBase を使い、常勤or非常勤で判断します。\n'
            '権限を付与して作業は完了です。給与、賞与、貸与品、与信、影響を与える。\n'
            '金額は税込132,000円。速度 62.4 km、風速 12 m/s。APIとGitHub、-flag、--help。\n'
            '【1】「因此」『this』“that” "also" [details](https://example.org/search) です。\n'
            '> この例では夜里を残す\n'
            '記号は `end`、連絡先は test@example.org です。\n'
            '```python\nprint("英語 sometimes あり")\n```\n'
            '申請はorionで行います。窓は slowly 開けてください。予約时刻は来週です。\n'
            '受付はすでに-fullです。車両の待ち時間也会発生していました。')
        spans = candidates(answer, ['Ｏｒｉｏｎの手順。勤務は常勤or非常勤。作業完 了。'])
        self.assertEqual([answer[a:b] for a, b in spans], ['slowly', '时', '-full', '也会'])

    def test_protected_terms_even_lowercase_and_nearby_particles(self):
        text = '製品はorchidです。確認を slowly 進めます。'
        mask = protected_ranges(text, ['orchid', '確認を', '品はor'])
        spans = candidates(text, [], protected=mask)
        self.assertEqual([text[a:b] for a, b in spans], ['slowly'])
        invoke = responses({'sentence': '確認はゆっくり進めます'}, {'apply': True})
        self.assertEqual(proofread(text, spans, invoke, protected=mask), text)
        self.assertEqual(invoke.call_count, 1)

    def test_protected_words_do_not_freeze_unrelated_substrings(self):
        text = '選択はa or bです。記録をstoreします。'
        mask = protected_ranges(text, ['or'])
        spans = candidates(text, [], protected=mask)
        self.assertEqual([text[a:b] for a, b in spans], ['store'])
        invoke = responses({'sentence': '記録を保存します'}, {'apply': True})
        self.assertEqual(proofread(text, spans, invoke, protected=mask), text.replace('store', '保存'))

    def test_repeated_words_are_reviewed_at_their_own_offsets(self):
        text = '一次筛选を実施。二次筛选を予定。'
        invoke = responses({'sentence': '一次選考を実施'}, {'sentence': '二次選考を予定'},
                           {'apply': True}, {'apply': True})
        self.assertEqual(proofread(text, candidates(text, ''), invoke), '一次選考を実施。二次選考を予定。')
        invoke = responses({'sentence': '一次選考を実施'}, {'sentence': '二次選考を予定'},
                           {'apply': False}, {'apply': True})
        self.assertEqual(proofread(text, candidates(text, ''), invoke), '一次選考を実施。二次筛选を予定。')

    def test_translate_negative_without_losing_its_meaning(self):
        for text in ('記載は資料上没有。', '記載は資料上没有ありません。'):
            invoke = responses({'sentence': '記載は資料上ありません'}, {'apply': True})
            self.assertEqual(proofread(text, candidates(text, ''), invoke), '記載は資料上ありません。')
            invoke = responses({'sentence': '記載は資料上あります'}, {'apply': True})
            self.assertEqual(proofread(text, candidates(text, ''), invoke), text)

    def test_word_level_repairs_keep_neighboring_details(self):
        text = '中途终止時の取扱いは**別途協議**。'
        invoke = responses({'sentence': '中途終了時の取り扱いは別途協議'}, {'apply': True})
        self.assertEqual(proofread(text, candidates(text, ''), invoke), '中途終了時の取り扱いは**別途協議**。')
        for text, revised in [('※原文ママ（projはProjectの誤記の可能性あり）。', '※原文ママ'),
                              ('誤認識较多き箇所。', '誤認識が较多な箇所')]:
            invoke = responses({'sentence': revised}, {'apply': True})
            self.assertEqual(proofread(text, candidates(text, ''), invoke), text)
            self.assertEqual(invoke.call_count, 1)

    def test_sources_checked_before_request_and_outside_proofreader(self):
        original = '会議は夜里に変更します。\n  **時間**：19時に结束する予定です [2]。\n`other`'
        spans = candidates(original, ['秘匿資料の見出しは夜里'])
        self.assertEqual([original[a:b] for a, b in spans], ['结束'])
        invoke = responses({'sentence': '時間：19時に終了する予定です [2]'}, {'apply': True})
        self.assertEqual(proofread(original, spans, invoke), original.replace('结束する', '終了する'))
        self.assertEqual(invoke.call_count, 2)
        self.assertNotIn('秘匿資料', str(invoke.call_args_list))
        self.assertNotIn('夜里', str(invoke.call_args_list))
        self.assertIn('固有名詞', invoke.call_args_list[0].args[0][0]['content'])

    def test_conditions_citations_and_unrelated_edits_blocked_before_review(self):
        original = '原価50円の見直しを please お願いします [2]。'
        spans = candidates(original, '')
        for revised in ('原価60円の見直しをお願いします [2]', '原価50円の見直しをお願いします',
                        '原価50円の見直しを禁止します [2]', '価格50円の見直しをお願いします [2]',
                        '原価50円の見直しを ask お願いします [2]', '', None):
            with self.subTest(revised=revised):
                invoke = responses({'sentence': revised}, {'apply': True})
                self.assertEqual(proofread(original, spans, invoke), original)
                self.assertEqual(invoke.call_count, 1)

    def test_second_check_must_explicitly_approve(self):
        text = '窓を slightly 開けてください。'
        for value in (False, 1, 'true', None):
            invoke = responses({'sentence': '窓を少し開けてください'}, {'apply': value})
            self.assertEqual(proofread(text, candidates(text, ''), invoke), text)
            self.assertEqual(invoke.call_count, 2)

    def test_stop_does_not_publish_partial_edits(self):
        text = '会議は夜里に変更します。計画はslowly進めます。'
        for limit in range(5):
            invoke = responses({'sentence': '会議は夜間に変更します'}, {'sentence': '計画はゆっくり進めます'},
                               {'apply': True}, {'apply': True})
            self.assertEqual(proofread(text, candidates(text, ''), invoke,
                                       lambda: invoke.call_count >= limit), text)
            self.assertEqual(invoke.call_count, limit)


if __name__ == "__main__":
    unittest.main()
