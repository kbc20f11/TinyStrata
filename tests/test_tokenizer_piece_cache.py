"""Long pre-tokenizer runs must not keep their text and token IDs across requests."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.tokenizer import BYTE_TO_UNICODE, PRE_PATTERNS, SPACE, Tokenizer


def tokenizer(pre):
    if pre == "gemma4":
        # Exercise raw BPE, including UTF-8 byte fallback for unseen characters.
        tokens = [f"<0x{i:02X}>" for i in range(256)] + ["a", "b", SPACE, "\n"]
        types = [6] * 256 + [1] * 4
    else:
        tokens = [BYTE_TO_UNICODE[i] for i in range(256)]
        types = [1] * 256
    return Tokenizer(tokens + ["ab", "<end>"], ["a b"], types + [1, 3], pre=pre)


class PieceCacheTests(unittest.TestCase):
    def test_long_runs_keep_exact_ids_without_retaining_history(self):
        for pre in PRE_PATTERNS:
            tok = tokenizer(pre)
            for text, ids in (("ab" * 2048, [tok.ids["ab"]] * 2048),
                              (" " * 4096, [tok.ids[SPACE] if tok.raw else 32] * 4096),
                              ("\n" * 4096, [tok.ids["\n"] if tok.raw else 10] * 4096),
                              ("資料" * 256, list("資料".encode()) * 256)):
                with self.subTest(pre=pre, text=text[:2]):
                    for _ in range(2):
                        self.assertEqual(tok.encode(text), ids)
                    self.assertEqual(tok.decode(ids), text)
                    self.assertEqual(len(tok._piece_ids), 0)

    def test_limit_counts_characters_of_each_piece_before_byte_mapping(self):
        for pre in ("qwen4", "gemma4"):
            with self.subTest(pre=pre):
                tok = tokenizer(pre)
                pieces = ["日" * n for n in (127, 128, 129)]
                text = "<end>".join(pieces)
                expected = []
                for piece in pieces:
                    if expected:
                        expected.append(tok.ids["<end>"])
                    expected.extend(piece.encode())
                self.assertEqual(tok.encode(text, parse_special=True), expected)
                self.assertEqual(set(tok._piece_ids), set(pieces[:2]))
                self.assertEqual(tok.encode(text, parse_special=True), expected)

    def test_long_miss_does_not_fill_the_last_slot_or_displace_short_hits(self):
        for pre in ("qwen4", "gemma4"):
            with self.subTest(pre=pre):
                tok = tokenizer(pre)
                tok.PIECE_CACHE_MAX = 2
                first = tok.encode("ab")
                saved = tok._piece_ids["ab"]
                tok.encode("a" * 4096)
                tok.encode("b")
                tok.encode("a")
                self.assertEqual(set(tok._piece_ids), {"ab", "b"})
                self.assertEqual(tok.encode("ab"), first)
                self.assertIs(tok._piece_ids["ab"], saved)


if __name__ == "__main__":
    unittest.main()
