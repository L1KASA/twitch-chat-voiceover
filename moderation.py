# -*- coding: utf-8 -*-
import re
import unicodedata as ud
from pathlib import Path

DEFAULT_STEMS_PATH = Path(__file__).with_name('banned_stems.txt')

MAX_GAP = 2
MAX_VARIANTS = 64
CROSS_TRAIL = 2

_LEET_OPTIONS = {
    '0': ['о'], '1': ['и'], '3': ['е', 'з'], '4': ['а'], '5': ['с'],
    '6': ['б'], '7': ['т'], '8': ['в'], '9': ['д'], '@': ['а'], '$': ['с'],
}
_LATIN_OPTIONS = {
    'a': ['а'], 'b': ['б', 'в'], 'c': ['с', 'ц'], 'd': ['д'], 'e': ['е'],
    'f': ['ф'], 'g': ['г'], 'h': ['н', 'х'], 'i': ['и'], 'j': ['дж', 'й'],
    'k': ['к'], 'l': ['л'], 'm': ['м'], 'n': ['н', 'п'], 'o': ['о'],
    'p': ['п', 'р'], 'q': ['к'], 'r': ['р', 'г'], 's': ['с'], 't': ['т'],
    'u': ['у', 'и'], 'v': ['в'], 'w': ['в'], 'x': ['кс', 'х'], 'y': ['ы', 'у'],
    'z': ['з'],
}
_EXTRA_LATIN = {
    'ɓ': 'b', 'ƀ': 'b', 'ɗ': 'd', 'đ': 'd', 'ɖ': 'd', 'ƌ': 'd',
    'ø': 'o', 'ı': 'i', 'ł': 'l', 'ħ': 'h', 'ŧ': 't', 'ƶ': 'z',
    'Ɗ': 'd', 'ə': 'e', 'ɛ': 'e', 'ɔ': 'o', 'ʙ': 'b',
}
_CYR_RE = re.compile(r'[а-яё]')


def _collapse(s):
    for _ in range(3):
        new = re.sub(r'(.{2,4})\1+', r'\1', s)
        if new == s:
            break
        s = new
    s = re.sub(r'(.)\1+', r'\1', s)
    return s


def _char_variants(ch):
    if ch in _LEET_OPTIONS:
        return _LEET_OPTIONS[ch]
    if 'а' <= ch <= 'я' or ch == 'ё':
        return ['е' if ch == 'ё' else ch]
    if 'a' <= ch <= 'z':
        return _LATIN_OPTIONS.get(ch, [ch])
    if ch.isalpha():
        base = _EXTRA_LATIN.get(ch)
        if base is None:
            nfd = ud.normalize('NFD', ch)
            if nfd and 'a' <= nfd[0].lower() <= 'z':
                base = nfd[0].lower()
        if base:
            return _LATIN_OPTIONS.get(base, [base])
    return ['']


def _token_variants(token):
    token = ud.normalize('NFKC', token).lower()
    variants = ['']
    for ch in token:
        opts = _char_variants(ch)
        variants = [v + o for v in variants for o in opts][:MAX_VARIANTS]
        if not variants:
            return []
    result = []
    seen = set()
    for v in variants:
        v = _collapse(v)
        if v and v not in seen:
            seen.add(v)
            result.append(v)
    return result


def _tokenize(text):
    text = ud.normalize('NFKC', text).lower()
    out = []
    for raw in text.split():
        variants = _token_variants(raw)
        if variants:
            out.append(variants)
    return out


def build_skeleton(text):
    tokens = _tokenize(text)
    canonical = [v[0] for v in tokens]
    spans = []
    pos = 0
    for token in canonical:
        spans.append((pos, pos + len(token)))
        pos += len(token)
    return ''.join(canonical), spans, tokens


def _subseq_span(hay, stem):
    allowed = max(2, len(stem) // 2)
    for start, ch in enumerate(hay):
        if ch != stem[0]:
            continue
        prev = start
        skipped = 0
        ok = True
        for target in stem[1:]:
            upper = min(len(hay), prev + MAX_GAP + 2)
            nxt = -1
            for j in range(prev + 1, upper):
                if hay[j] == target:
                    nxt = j
                    break
            if nxt < 0:
                ok = False
                break
            skipped += nxt - prev - 1
            if skipped > allowed:
                ok = False
                break
            prev = nxt
        if ok:
            return start, prev + 1
    return None


def _in_single_token(span, spans):
    s, e = span
    for ts, te in spans:
        if s >= ts and e <= te:
            return True
    return False


def _ends_near_token(span, spans):
    _, e = span
    for ts, te in spans:
        if ts < e <= te:
            return (te - e) <= CROSS_TRAIL
    return True


def _allowed_span(span, spans):
    return _in_single_token(span, spans) or _ends_near_token(span, spans)


def match_banned(text, stems):
    if not stems or not text:
        return None
    tokens = _tokenize(text)
    if not tokens:
        return None
    for variants in tokens:
        for variant in variants:
            for stem in stems:
                if stem in variant:
                    return stem
    for variants in tokens:
        for variant in variants:
            for stem in stems:
                span = _subseq_span(variant, stem)
                if span is not None and _allowed_span(span, [(0, len(variant))]):
                    return stem
    canonical = [v[0] for v in tokens]
    spans = []
    pos = 0
    for token in canonical:
        spans.append((pos, pos + len(token)))
        pos += len(token)
    joined = ''.join(canonical)
    for stem in stems:
        start = 0
        while True:
            idx = joined.find(stem, start)
            if idx < 0:
                break
            span = (idx, idx + len(stem))
            if _allowed_span(span, spans):
                return stem
            start = idx + 1
    for stem in stems:
        span = _subseq_span(joined, stem)
        while span is not None:
            if _allowed_span(span, spans):
                return stem
            start = span[0] + 1
            sub = _subseq_span(joined[start:], stem)
            if sub is None:
                break
            span = (sub[0] + start, sub[1] + start)
    return None


def is_blocked(text, stems):
    return match_banned(text, stems) is not None


def _normalize_stem(stem):
    tokens = _tokenize(stem)
    if not tokens:
        return None
    return _collapse(''.join(v[0] for v in tokens))


def load_stems(path=DEFAULT_STEMS_PATH):
    path = Path(path)
    if not path.is_file():
        return frozenset()
    result = set()
    try:
        lines = path.read_text(encoding='utf-8-sig').splitlines()
    except OSError:
        return frozenset()
    for line in lines:
        line = line.split('#', 1)[0].strip().lower()
        if not line:
            continue
        norm = _normalize_stem(line)
        if norm and len(norm) >= 4:
            result.add(norm)
    return frozenset(result)
