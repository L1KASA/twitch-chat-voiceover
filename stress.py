# -*- coding: utf-8 -*-
import json
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('RUACCENT_CACHE', str(ROOT / 'cache' / 'ruaccent'))

VOWEL_LETTERS = set('аеёиоуыэюяАЕЁИОУЫЭЮЯ')
VOWEL_PHONEMES = set('aɑɐʌəeɛiɪoɵuʊyɨʉæœø')
STRESS_MARKS = {'ˈ', 'ˌ'}
_CLAUSE_SPLIT = re.compile(r'(?<=[.!?…])\s+')
_WORD_KEY_RE = re.compile(r'[^а-яё-]+')


def _load_pronunciation_overrides():
    try:
        data = json.loads((ROOT / 'pronunciation_overrides.json').read_text(encoding='utf-8-sig'))
        return {key.lower(): value for key, value in data.items() if isinstance(value, dict)}
    except (OSError, ValueError, TypeError):
        return {}


PRONUNCIATION_OVERRIDES = _load_pronunciation_overrides()


def parse_stress_index(marked_word):
    count = 0
    for i, ch in enumerate(marked_word):
        if ch == '+':
            j = i + 1
            if j < len(marked_word) and marked_word[j] in VOWEL_LETTERS:
                return count
        elif ch in VOWEL_LETTERS:
            count += 1
    lower = marked_word.lower()
    if 'ё' in lower:
        count = 0
        for ch in lower:
            if ch == 'ё':
                return count
            if ch in VOWEL_LETTERS:
                count += 1
    return None


def _source_vowels(marked_word):
    result = []
    previous = ''
    for ch in marked_word.lower():
        if ch in VOWEL_LETTERS:
            result.append((ch, previous))
        if ch.isalpha():
            previous = ch
    return result


def _strong_vowel(letter, previous):
    if letter == 'е':
        return 'ɛ' if previous in 'жшц' else 'e'
    if letter == 'и':
        return 'y' if previous in 'жшц' else 'i'
    return {
        'а': 'ɑ', 'я': 'ɑ', 'о': 'o', 'ё': 'ɵ',
        'у': 'u', 'ю': 'u', 'ы': 'y', 'э': 'ɛ',
    }.get(letter)


def _weak_vowel(letter, previous, position, stress_index):
    if letter in 'ая':
        return 'ʌ' if position + 1 == stress_index else 'a'
    if letter == 'о':
        return 'ʌ'
    if letter in 'еи':
        return 'y' if previous in 'жшц' else 'i'
    return {
        'ё': 'ɵ', 'у': 'u', 'ю': 'u', 'ы': 'y', 'э': 'ɛ',
    }.get(letter)


def _primary_stress_index(phonemes, start=0, end=None):
    index = 0
    pending = False
    for phoneme in phonemes:
        if phoneme == 'ˈ':
            pending = True
        elif phoneme in VOWEL_PHONEMES:
            if pending and index >= start and (end is None or index < end):
                return index
            pending = False
            index += 1
    return None


def _component_vowel_range(marked_word):
    parts = marked_word.split('-') if marked_word else []
    if len(parts) < 2:
        return 0, None
    start = 0
    for part in parts:
        count = len(_source_vowels(part))
        if '+' in part:
            return start, start + count
        start += count
    return 0, None


def _apply_pronunciation_overrides(phonemes, marked_word=None):
    if not PRONUNCIATION_OVERRIDES:
        return phonemes
    rules = dict(PRONUNCIATION_OVERRIDES.get('*', {}))
    if marked_word:
        key = _WORD_KEY_RE.sub('', marked_word.lower())
        rules.update(PRONUNCIATION_OVERRIDES.get(key, {}))
    if not rules:
        return phonemes
    result = []
    i = 0
    while i < len(phonemes):
        phoneme = phonemes[i]
        combined = phoneme + phonemes[i + 1] if i + 1 < len(phonemes) else ''
        if combined in rules:
            result.append(rules[combined])
            i += 2
        else:
            result.append(rules.get(phoneme, phoneme))
            i += 1
    return result


def apply_stress(phonemes, index, marked_word=None):
    phonemes = list(phonemes)
    if index is None:
        return phonemes
    vowel_positions = [i for i, p in enumerate(phonemes) if p in VOWEL_PHONEMES]
    if index < 0 or index >= len(vowel_positions):
        return phonemes
    component_start, component_end = _component_vowel_range(marked_word)
    old_index = _primary_stress_index(phonemes, component_start, component_end)
    keep_marks = set()
    if component_end is not None:
        for i, phoneme in enumerate(phonemes):
            if phoneme not in STRESS_MARKS:
                continue
            vowel_index = next((n for n, pos in enumerate(vowel_positions) if pos > i), None)
            if vowel_index is not None and not component_start <= vowel_index < component_end:
                keep_marks.add(i)
    cleaned = [p for i, p in enumerate(phonemes) if p not in STRESS_MARKS or i in keep_marks]
    cleaned_vowels = [i for i, p in enumerate(cleaned) if p in VOWEL_PHONEMES]
    target = cleaned_vowels[index]
    if marked_word is not None and old_index != index:
        source_vowels = _source_vowels(marked_word)
        if len(source_vowels) == len(cleaned_vowels):
            letter, previous = source_vowels[index]
            strong = _strong_vowel(letter, previous)
            if strong is not None:
                cleaned[target] = strong
            if (old_index is not None and component_start <= old_index < len(cleaned_vowels)
                    and (component_end is None or old_index < component_end)):
                letter, previous = source_vowels[old_index]
                weak = _weak_vowel(letter, previous, old_index, index)
                if weak is not None:
                    cleaned[cleaned_vowels[old_index]] = weak
    cleaned.insert(target, 'ˈ')
    return _apply_pronunciation_overrides(cleaned, marked_word)


def _split_groups(phonemes):
    groups = []
    current = []
    for p in phonemes:
        if p == ' ':
            if current:
                groups.append(current)
                current = []
        else:
            current.append(p)
    if current:
        groups.append(current)
    return groups


def _strip_plus(text):
    return text.replace('+', '')


def _flatten_groups(groups):
    flat = []
    for group in groups:
        if flat and flat[-1] != ' ':
            flat.append(' ')
        flat.extend(group)
    return flat


def _without_stress(phonemes):
    return [p for p in phonemes if p not in STRESS_MARKS]


def _find_word_sequence(words, needle, used):
    for start in range(len(words) - len(needle) + 1):
        positions = list(range(start, start + len(needle)))
        if any(pos in used for pos in positions):
            continue
        if all(_without_stress(words[pos]) == _without_stress(part)
               for pos, part in zip(positions, needle)):
            return positions
    return None


def phonemize_text(voice, text, accentizer=None):
    if accentizer is None and '+' not in text:
        return [_apply_pronunciation_overrides(list(group)) for group in voice.phonemize(text)]
    result = []
    for clause in _CLAUSE_SPLIT.split(text.strip()):
        clause = clause.strip()
        if not clause:
            continue
        try:
            marked = accentizer.process_all(clause) if accentizer is not None else clause
        except Exception:
            marked = clause
        plain = _strip_plus(marked)
        if not plain.strip():
            continue
        groups = list(voice.phonemize(plain))
        raw_words = _split_groups(_flatten_groups(groups))
        if not raw_words:
            result.extend(groups)
            continue
        adjusted_words = [list(word) for word in raw_words]
        used = set()
        for marked_token, plain_token in zip(marked.split(), plain.split()):
            index = parse_stress_index(marked_token)
            if index is None or ('-' in marked_token and '+' not in marked_token):
                continue
            try:
                token_words = _split_groups(_flatten_groups(voice.phonemize(plain_token)))
            except Exception:
                continue
            positions = _find_word_sequence(raw_words, token_words, used)
            if not positions:
                continue
            if len(positions) == 1:
                pos = positions[0]
                adjusted_words[pos] = apply_stress(adjusted_words[pos], index, marked_token)
            else:
                parts = marked_token.split('-')
                if len(parts) == len(positions):
                    for pos, part in zip(positions, parts):
                        adjusted_words[pos] = apply_stress(
                            adjusted_words[pos], parse_stress_index(part), part,
                        )
            used.update(positions)
        result.append(_apply_pronunciation_overrides(_flatten_groups(adjusted_words)))
    return result


def synthesize_chunks(voice, text, accentizer=None, max_seconds=None):
    import numpy as np
    from piper.config import SynthesisConfig
    syn_config = SynthesisConfig()
    sample_rate = voice.config.sample_rate
    max_samples = int(max_seconds * sample_rate) if max_seconds is not None else None
    total = 0
    for phonemes in phonemize_text(voice, text, accentizer):
        if not phonemes:
            continue
        ids = voice.phonemes_to_ids(phonemes)
        if not ids:
            continue
        audio = voice.phoneme_ids_to_audio(ids, syn_config)
        max_val = np.max(np.abs(audio))
        if max_val < 1e-8:
            audio = np.zeros_like(audio)
        else:
            audio = audio / max_val
        audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
        if max_samples is not None:
            remaining = max_samples - total
            if remaining <= 0:
                break
            if len(audio) > remaining:
                audio = audio[:remaining]
        if not len(audio):
            continue
        total += len(audio)
        yield sample_rate, audio


def load_accentizer(model='small', threads=2, use_dictionary=False, custom_dict=None, custom_ngrams=None,
                    overrides_path=ROOT / 'stress_overrides.json'):
    words = {}
    ngrams = {}
    if overrides_path is not None:
        try:
            data = json.loads(Path(overrides_path).read_text(encoding='utf-8-sig'))
            words.update(data.get('words', {}))
            for key, rules in data.get('ngrams', {}).items():
                ngrams.setdefault(key, {}).update(rules)
        except (OSError, ValueError, TypeError):
            pass
    words.update(custom_dict or {})
    for key, rules in (custom_ngrams or {}).items():
        ngrams.setdefault(key, {}).update(rules)
    try:
        from ruaccent import RUAccent
        accentizer = RUAccent()
        accentizer.load(
            model=model, threads=threads, use_dictionary=use_dictionary,
            custom_dict=words, custom_ngrams=ngrams,
        )
        return accentizer
    except Exception:
        return None
