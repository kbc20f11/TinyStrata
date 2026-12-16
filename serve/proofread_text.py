"""Conservative, local repair of stray foreign words in Japanese Qwen4 answers.

Only the sentence around a candidate is sent to the proofreader. Offsets always
refer to the original answer, even when a previous sentence has been edited.
"""
from collections.abc import Iterable
import difflib
import json
import re
import unicodedata


_BOUNDARY = re.compile(r"[。！？\r\n]")
_KANA = re.compile(r"[ぁ-んァ-ヶ]")
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_WORD = re.compile(r"(?<![A-Za-z0-9_'./-])[A-Za-z]+(?:['’-][A-Za-z]+)*(?![A-Za-z0-9_'/-])")
# A stray word can be attached directly to a Japanese inflection. Keep the
# hyphen inside the editable span, without matching flags or model names.
_ATTACHED = re.compile(r"(?<=[ぁ-ん])-[a-z]{2,}(?![A-Za-z0-9_'/-])")
_GLOSS = re.compile(r"(?<=[ぁ-んァ-ヶ一-龥]（)[a-z]+(?=）)")
_SOURCE_WORD = re.compile(r"[A-Za-z][A-Za-z0-9-]*")
# These phrases contain glyphs shared with Japanese. Rare kanji alone are
# not a reliable signal, so the model must still confirm a proposed change.
_CHINESE = re.compile(
    r"或者|其他|这个|这些|因此|对于|进行|关于|起来|什么|怎么|如何|那里|就是|一样|不能|没[有能]|已经|结束|应该|例子|"
    r"[后了]|(?<![付給貸授寄関供贈賞投譲])与(?![信党え])"
)
_EXTRA_PHRASES = re.compile("|".join(sorted("""
    也就是 在那里 在这里 在那裡 在這裡 在这里面 因此而 這個 這些 這種 我們 你們 他們 她們 這樣 那麼 怎麼
    還是要 但是呢 雖然 實際上 事實上 也可以 也可能是 可能会 並不代表 并不代表 不是因為 也不是 就可以 不用担心
    就是要 就好像 另一方面来 事情的原因 天气 雨云 云团 云层 火花塞 感觉 這時候 換句話說 只要是 因為
    它的 它們 看起來 看起來像 這是 這也 並沒有 就在 没有 是一個 這一句 只能說 也能看出 既可以 也包括
    以及 就是 也是 不能 例子 多久 而且 可是 不再 一方面 从而 除此之外 后者 先前的 所有的 的方式 看上去
    一旦发现 即使是 可能性是 除了 這樣一來 夜里 家里 夜裡 家裡 水里面 水裡面 白天 很少地区的 很少地區的
    其中的 家族的人数 家族的人數 也会 也會 之后 的人了 周末 也不能 信息
""".split(), key=len, reverse=True)))

# Constants, citations, literal quotations, Markdown, names and conditions
# must survive both candidate selection and final reassembly.
_PROTECTED = re.compile(
    r"```[\s\S]*?(?:```|\Z)|~~~[\s\S]*?(?:~~~|\Z)|`[^`\r\n]+`"
    r"|(?m:^(?:[ \t]{0,3}>| {4}|\t)[^\r\n]*)"
    r"|!?\[[^\]\r\n]*\](?:\([^\r\n)]*\))?|【\d+】"
    r"|(?:https?://|www\.)[^\s<>」』、。]+|(?<![A-Za-z0-9_.+-])[A-Za-z0-9_.+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
    r"|「[^」]*」|『[^』]*』|“[^”]*”|\"[^\"\r\n]*\""
    r"|[\u3400-\u4dbf\u4e00-\u9fff]{1,6}(?:さん|様|さま|氏|先生|社長|部長|課長)"
    r"|\d+(?:[,，.．:：/／-]\d+)*[ \u3000]*(?:[％%℃°]|mm|cm|km|m/s|hPa|MiB|GiB|kg|m|"
    r"円|万円|億円|分|秒|時間|時|月|日|年|度|ミリ(?:メートル)?|キロ(?:メートル)?|メートル|件|倍|回|割|人|個|トークン)?"
    r"|ありません|なくな[るりっ]|ではなく|じゃなく|できな[いくか]|しな[いくか]|ならな[いくか]|られな[いくか]|"
    r"なかった|ません|せず|ない|なく|禁止|不可|未満|以上|以下|超過|必要|不要"
    r"|(?<![A-Za-z0-9])(?:curl|wget|systemd|kubectl|git|npm|pip|bash|PowerShell|Windows|GitHub|Docker|Python|"
    r"[A-Z]{2,}[A-Z0-9_-]*)(?![A-Za-z0-9])"
    r"|<[^<>\r\n]+>|[*_~#|`<>]"
)


def _sentence(text, start, end, radius):
    left = _BOUNDARY.split(text[max(0, start - radius):start])[-1]
    right = _BOUNDARY.split(text[end:end + radius])[0]
    return left, right


def _in_sources(source, words, phrases, pairs):
    """Collect only matches, keeping at most one source document in memory."""
    found = set()
    for document in ([source] if isinstance(source, str) else source):
        doc = unicodedata.normalize("NFKC", document)
        if words:
            for match in _SOURCE_WORD.finditer(doc):
                term = match[0]
                # Short Latin tokens are often symbols or conjunctions copied
                # from a source. Longer ones may be names even if recased.
                if len(term) == 2 or not term.islower():
                    word = term.casefold()
                    if word in words:
                        found.add(word)
                        words.discard(word)
                        if not words:
                            break
        if phrases:
            found.update(p for p in phrases if p in doc)
            phrases.difference_update(found)
        if pairs:
            compact = re.sub(r"[ \t]+", "", doc)
            found.update(pair for pair in pairs if pair in compact)
            pairs.difference_update(found)
        if not words and not pairs and not phrases:
            break
    return found


def protected_ranges(text: str, terms: Iterable[str]) -> bytearray:
    """Explicit document terms protect even lowercase names and overlapping occurrences."""
    mask = bytearray(len(text))
    terms = set(terms)
    # An ASCII source word such as "or" must not mask the middle of "store".
    words = {term for term in terms if _SOURCE_WORD.fullmatch(term)}
    if words:
        for match in _SOURCE_WORD.finditer(text):
            if match[0] in words:
                mask[match.start():match.end()] = b"\1" * len(match[0])
    for term in terms - words:
        if not term:
            continue
        start = text.find(term)
        while start >= 0:
            mask[start:start+len(term)] = b"\1" * len(term)
            start = text.find(term, start+1)
    return mask


def candidates(text: str, source: str | Iterable[str], *, protected=None) -> list[tuple[int, int]]:
    """Identify suspicious words in Japanese prose, without normalizing its offsets."""
    if not _KANA.search(text):
        return []
    # Capitalized words can be names. Exclude them before reading any sources
    # or invoking the model, even when the answer places them mid-sentence.
    markers = {m.span() for m in _WORD.finditer(text)
               if len(m[0]) > 1 and m[0].islower() and not _GLOSS.match(text, m.start())}
    markers.update(m.span() for m in _ATTACHED.finditer(text))
    markers.update(m.span() for m in _CHINESE.finditer(text))
    for m in _HAN.finditer(text):
        if not m[0].encode("cp932", errors="ignore") or m[0] in "匀愠皂羡赶":
            markers.add(m.span())
    extra = {m.span() for m in _EXTRA_PHRASES.finditer(text)} - markers
    if not markers and not extra:
        return []

    literals = iter(_PROTECTED.finditer(text))
    current = next(literals, None)
    spans = []
    for a, b in sorted(markers | extra):
        while current and current.end() <= a:
            current = next(literals, None)
        if (current and current.start() < b) or (protected and any(protected[a:b])):
            continue
        left, right = _sentence(text, a, b, 85)
        if _KANA.search(left + right) or _HAN.search(left + right):
            spans.append((a, b))
    if not spans:
        return []
    words = {text[a:b].removeprefix("-").casefold() for a, b in spans if text[a:b].isascii()}
    phrases = {text[a:b] for a, b in spans if (a, b) in extra}
    phrases.update(text[a:b] for a, b in spans if text[a] == "-")
    pairs = {text[a-1:b] for a, b in spans if b == a+1 and a and _HAN.fullmatch(text[a-1])}
    known = _in_sources(source, words, phrases, pairs) if words or phrases or pairs else set()
    # Merge adjacent detections inside a word before sending it to the CPU.
    merged = []
    for a, b in spans:
        term = text[a:b].casefold()
        if (term in known or term.removeprefix("-") in known) and ((a, b) in extra or term.isascii()):
            continue
        if merged and merged[-1][1] >= a:
            merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
        else:
            merged.append((a, b))
    return [(a, b) for a, b in merged if not (b == a + 1 and a and text[a-1:b] in known)]


_WRITE = (
    "【原文】の一文を日本語として読み、【対象】の英語・中国語が誤って混ざっている場合は"
    "助詞や活用を含めて自然に直した一文を返してください。意味と数値を保ち、変更は対象のすぐ周囲に限ります。"
    "対象が固有名詞、技術語、意図的な外国語、引用、自然な日本語の場合は一字も直さず原文を返します。"
    "会社名・団体名・製品名・サービス名・人名・地名などの固有名詞、イニシャル、技術名、略称は清書の対象外です。"
    "英字や中国語表記でも訳したり削除したりせず、原文の表記を保ってください。"
    "同じ文に不要な外国語も混ざっている場合は、名称をそのまま残し、不要な箇所だけを直してください。"
    "助詞に挟まった英語の一般名詞は、文脈に合う日本語に直してください。太字の記号や引用番号は維持してください。"
)
_WRITE_FORMAT = "【対象】{}\n【原文】\n{}"
_WRITE_EXAMPLES = [
    ("slightly", "窓を slightly 開けてください", "窓を少し開けてください"),
    ("结束", "説明会を19時に结束する予定です", "説明会を19時に終了する予定です"),
    ("inspect", "出荷前にinspect（点検）して記録します", "出荷前に点検して記録します"),
    ("ArrayBuffer", "返り値の型は ArrayBuffer です", "返り値の型は ArrayBuffer です"),
]
_REVIEW = (
    "日本語の校正結果を審査してください。まず【変更後】だけを読んで、語尾や助詞の重複、"
    "同じ意味の繰り返し、不自然な訳語があればfalseとします。次に変更前と比較し、"
    "意味、対象、条件、否定、数値・単位、日付、固有名詞、引用、技術用語が維持され、"
    "変更の理由が誤混入の解消である場合だけtrueです。迷う場合はfalseです。"
)
_REVIEW_FORMAT = "変更前: {}\n変更後: {}"
_REVIEW_EXAMPLES = [
    ("出荷前にinspect（点検）します。", "出荷前に点検します。", True),
    ("作業室をcleanする前に、電源を切ります。", "作業室を掃除しする前に、電源を切ります。", False),
    ("電線の重さは 5 kg です。", "電線の太さは 5 kg です。", False),
    ("計画をcarefully検討します。", "計画を注意深く検討します。", True),
]


def _ask(invoke, first, second, *, review=False):
    if review:
        system, form, examples = _REVIEW, _REVIEW_FORMAT, _REVIEW_EXAMPLES
        key, kind, limit = "apply", "boolean", 20
    else:
        system, form, examples = _WRITE, _WRITE_FORMAT, _WRITE_EXAMPLES
        key, kind, limit = "sentence", "string", 200
    schema = {"type": "object", "properties": {key: {"type": kind}}, "required": [key],
              "additionalProperties": False}
    messages = [{"role": "system", "content": system}]
    for a, b, example in examples:
        messages.append({"role": "user", "content": form.format(a, b)})
        messages.append({"role": "assistant", "content": json.dumps({key: example}, ensure_ascii=False)})
    messages.append({"role": "user", "content": form.format(first, second)})
    raw = invoke(messages, schema, limit)
    try:
        value = json.loads(raw)
    except (ValueError, TypeError):
        return None
    return value[key] if isinstance(value, dict) and value.keys() == {key} else None


# A Chinese negative can be translated, or duplicated immediately before its
# Japanese equivalent. Count the meaning once without masking the editable word.
_INVARIANTS = re.compile(_PROTECTED.pattern + r"|没有(?!ありません|ない)")


def _signature(text):
    return ["ありません" if m[0] == "没有" else m[0].rstrip() for m in _INVARIANTS.finditer(text)]


def _proposal(text, start, end, invoke):
    target = text[start:end]
    if re.search(r"[A-Z]", target):
        return None
    left, right = _sentence(text, start, end, 85)
    original = left + target + right
    revised = _ask(invoke, target, original.strip())
    if not isinstance(revised, str) or not revised.strip():
        return None
    revised = revised.strip()
    # The model sometimes drops all bold delimiters. Restore exact deletions
    # only; the remaining change must still pass the same local edit checks.
    if "**" in original and "**" not in revised:
        before = original.strip()
        revised = "".join(
            "**" if op == "delete" and before[a:b] == "**" else revised[c:d]
            for op, a, b, c, d in difflib.SequenceMatcher(None, before, revised, autojunk=False).get_opcodes())
    revised = original[:len(original)-len(original.lstrip())] + revised + original[len(original.rstrip()):]
    if revised == original or _signature(original) != _signature(revised):
        return None
    # Keep the smallest changed range. Reject changes to other terms, names
    # or wording elsewhere in the sentence, even if the reviewer approved.
    a = 0
    while a < min(len(original), len(revised)) and original[a] == revised[a]:
        a += 1
    b = 0
    while b < min(len(original), len(revised)) - a and original[-1-b] == revised[-1-b]:
        b += 1
    i, j = start - len(left) + a, end + len(right) - b
    replacement = revised[a:len(revised)-b]
    if i >= end or j <= start or start-i > 16 or j-end > 16:
        return None
    # A translation can share a prefix or suffix with the original phrase.
    # Check the whole term in that case. Repeated words have distinct offsets.
    if start < i:
        replacement = text[start:i] + replacement
        i = start
    if j < end:
        replacement += text[j:end]
        j = end
    prefix, suffix = text[i:start], text[end:j]
    # An explanatory gloss can retain the exact English term in parentheses.
    # Preserve the Japanese suffix immediately before the gloss verbatim.
    translated = replacement
    if target.isascii() and replacement.endswith(f"（{target}）"):
        translated = replacement[:-(len(target)+2)]
        if not re.fullmatch(r"[ぁ-んァ-ヶ一-龥]+", translated) or not translated.endswith(suffix.strip()):
            return None
        suffix = ""
    # The detector may only flag one glyph inside a longer word. Let the
    # reviewer judge the surrounding phrase, keeping names and markup intact.
    if re.search(r"[^\sぁ-んァ-ヶ一-龥（）()]", prefix.rstrip().removesuffix("——") + suffix):
        return None
    if not replacement.strip() and text[i:j].strip() != target:
        return None
    if target in translated or len(replacement) > max(36, j-i+16) or re.search(r"[A-Za-z\r\n]", translated):
        return None
    return i, j, replacement


def proofread(text: str, spans, invoke, stopped=lambda: False, *, protected=None) -> str:
    """Apply only unambiguous, reviewed changes. Never return partial work on stop."""
    proposals = []
    for a, b in spans:
        if stopped():
            return text
        if 0 <= a < b <= len(text):
            change = _proposal(text, a, b, invoke)
            if change and not (protected and any(protected[change[0]:change[1]])):
                proposals.append(change)
    result = text
    for i, (a, b, new) in reversed(list(enumerate(proposals))):
        if stopped():
            return text
        if any(a < end and b > start for k, (start, end, _) in enumerate(proposals) if k != i):
            continue
        left, right = _sentence(text, a, b, 125)
        if _ask(invoke, left + text[a:b] + right, left + new + right, review=True) is True:
            result = result[:a] + new + result[b:]
    return result if not stopped() and _signature(text) == _signature(result) else text
