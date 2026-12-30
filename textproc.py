# -*- coding: utf-8 -*-
import re
import unicodedata as ud

MAX_CHARS = 160
MAX_WORDS = 25

_CYR = 'А-Яа-яЁё'
_WORD_RE = re.compile(r'[А-Яа-яЁёA-Za-z0-9+]+(?:-[А-Яа-яЁёA-Za-z0-9+]+)*')
_VOWEL_LETTERS = set('аеёиоуыэюяАЕЁИОУЫЭЮЯ')
_STRESS_MARK_RE = re.compile(r'([аеёиоуыэюяАЕЁИОУЫЭЮЯ])\u0301')
_SPELLED_OUT_RE = re.compile(
    r'(?<![А-Яа-яЁёA-Za-z-])(?:[А-Яа-яЁёA-Za-z]-){2,}[А-Яа-яЁёA-Za-z](?![А-Яа-яЁёA-Za-z-])'
)
_URL_RE = re.compile(r'(?i)(?:https?://|www\.|t\.me/)\S+')
_ALLOWED_PUNCT = set('.,!?;:()"«»\'')
_TO_SPACE_PUNCT = set('—–/\\|_=+*#@%&^~`<>[]{}')
_SINGLE_OK = {'а', 'и', 'в', 'к', 'с', 'о', 'у', 'я'}

_EXTRA_LATIN = {
    'ɓ': 'b', 'ƀ': 'b', 'ɗ': 'd', 'đ': 'd', 'ɖ': 'd', 'ƌ': 'd',
    'ø': 'o', 'ı': 'i', 'ł': 'l', 'ħ': 'h', 'ŧ': 't', 'ƶ': 'z',
}

_CONFUSABLE_LATIN = {
    'a': 'а', 'b': 'б', 'c': 'с', 'e': 'е', 'h': 'н', 'k': 'к',
    'm': 'м', 'n': 'п', 'o': 'о', 'p': 'р', 'r': 'г', 't': 'т',
    'u': 'и', 'x': 'х', 'y': 'у',
}

_TRANSLIT_DIGRAPHS = {
    'sch': 'щ', 'dzh': 'дж', 'sh': 'ш', 'ch': 'ч', 'zh': 'ж',
    'kh': 'х', 'ts': 'ц', 'ya': 'я', 'yo': 'ё', 'yu': 'ю',
    'ye': 'е', 'ph': 'ф', 'th': 'т',
}
_TRANSLIT_SINGLE = {
    'a': 'а', 'b': 'б', 'c': 'ц', 'd': 'д', 'e': 'е', 'f': 'ф',
    'g': 'г', 'h': 'х', 'i': 'и', 'j': 'дж', 'k': 'к', 'l': 'л',
    'm': 'м', 'n': 'н', 'o': 'о', 'p': 'п', 'q': 'к', 'r': 'р',
    's': 'с', 't': 'т', 'u': 'у', 'v': 'в', 'w': 'в', 'x': 'кс',
    'y': 'ы', 'z': 'з',
}


def _is_cyr(ch):
    return ('А' <= ch <= 'я') or ch in 'Ёё'


def _latin_base(ch):
    if ch in _EXTRA_LATIN:
        return _EXTRA_LATIN[ch]
    decomposed = ud.normalize('NFD', ch)
    if decomposed and 'a' <= decomposed[0].lower() <= 'z':
        return decomposed[0]
    return None


def _clean_chars(text):
    text = ud.normalize('NFC', text)
    out = []
    chars = list(text)
    for i, ch in enumerate(chars):
        if _is_cyr(ch):
            out.append(ch)
        elif ch.isdigit():
            out.append(ch)
        elif ch.isascii() and ch.isalpha():
            out.append(ch)
        elif ch.isspace():
            out.append(' ')
        elif ch == '+' and i + 1 < len(chars) and chars[i + 1] in _VOWEL_LETTERS:
            out.append('+')
        elif ch in '.!?;:()"«»\'-':
            out.append(ch)
        elif ch in ',\u2026':
            out.append(',' if ch == ',' else '...')
        elif ch in _TO_SPACE_PUNCT:
            out.append(' ')
        elif ud.category(ch) in ('Mn', 'Mc', 'Me', 'Cc', 'Cf', 'Cs', 'Co', 'Cn'):
            continue
        elif ud.category(ch).startswith('L'):
            base = _latin_base(ch)
            if base is not None:
                out.append(base)
        else:
            out.append(' ')
    return ''.join(out)


def _translit_latin(word):
    lower = word.lower()
    result = []
    i = 0
    while i < len(lower):
        for size in (3, 2):
            chunk = lower[i:i + size]
            if len(chunk) == size and chunk in _TRANSLIT_DIGRAPHS:
                result.append(_TRANSLIT_DIGRAPHS[chunk])
                i += size
                break
        else:
            ch = lower[i]
            if ch in _TRANSLIT_SINGLE:
                result.append(_TRANSLIT_SINGLE[ch])
            elif ch.isdigit():
                result.append(ch)
            i += 1
    return ''.join(result)


def _process_part(part):
    has_cyr = any(_is_cyr(c) for c in part)
    has_lat = any(c.isascii() and c.isalpha() for c in part)
    if has_cyr and not has_lat:
        return part
    if has_lat and not has_cyr:
        return _translit_latin(part)
    mapped = []
    for ch in part:
        if _is_cyr(ch) or ch.isdigit() or ch == '+':
            mapped.append(ch)
        else:
            low = ch.lower()
            target = _CONFUSABLE_LATIN.get(low)
            if target is None:
                return ''
            mapped.append(target.upper() if ch.isupper() else target)
    return ''.join(mapped)


def _process_word(match):
    word = match.group(0)
    parts = word.split('-')
    processed = [_process_part(p) for p in parts]
    if any(not p for p in processed):
        return ' '
    if len(processed) == 1:
        result = processed[0]
    else:
        result = '-'.join(processed)
    bare = result.replace('+', '')
    if not bare:
        return ' '
    if len(bare) == 1:
        ch = bare.lower()
        if ch.isalpha() and ch not in _SINGLE_OK:
            return ' '
    return result


def strip_ctcp_action(text):
    if text.startswith('\x01ACTION '):
        text = text[len('\x01ACTION '):]
    text = text.replace('\x01', '')
    return text


def sanitize_text(text, max_chars=MAX_CHARS, max_words=MAX_WORDS):
    if not isinstance(text, str):
        return None
    text = strip_ctcp_action(text)
    if text.lstrip().startswith(('!', '/')):
        return None
    text = _URL_RE.sub(' ', text)
    text = _STRESS_MARK_RE.sub(r'+\1', text)
    text = _clean_chars(text)
    text = _SPELLED_OUT_RE.sub(lambda m: m.group(0).replace('-', ''), text)
    text = _WORD_RE.sub(_process_word, text)
    text = re.sub(r'([А-Яа-яЁёA-Za-z])\1{2,}', r'\1\1', text)
    text = re.sub(r'([,.!?;:])\1+', r'\1', text)
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\s+([,.!?;:)])', r'\1', text)
    if not text:
        return None
    words = text.split(' ')
    if len(words) > max_words:
        words = words[:max_words]
    text = ' '.join(words)
    if len(text) > max_chars:
        cut = text[:max_chars]
        if ' ' in cut:
            cut = cut[:cut.rfind(' ')]
        cut = cut.rstrip(' ,;:-')
        if cut and cut[-1] not in '.!?':
            cut = cut.rstrip(' .,;:')
        text = cut
    if not re.search(r'[А-Яа-яЁё]{2,}', text.replace('+', '')):
        return None
    if not any(c.isalnum() for c in text):
        return None
    return text or None
