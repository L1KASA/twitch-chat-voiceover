# -*- coding: utf-8 -*-
import os
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault('RUACCENT_CACHE', str(ROOT / 'cache' / 'ruaccent'))

VOWEL_LETTERS = set('аеёиоуыэюяАЕЁИОУЫЭЮЯ')
VOWEL_PHONEMES = set('aɑɐʌəeɛiɪoɵuʊyɨʉæœø')
STRESS_MARKS = {'ˈ', 'ˌ'}
_CLAUSE_SPLIT = re.compile(r'(?<=[.!?…])\s+')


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


def apply_stress(phonemes, index):
    phonemes = list(phonemes)
    if index is None:
        return phonemes
    vowel_positions = [i for i, p in enumerate(phonemes) if p in VOWEL_PHONEMES]
    if index < 0 or index >= len(vowel_positions):
        return phonemes
    cleaned = [p for p in phonemes if p not in STRESS_MARKS]
    cleaned_vowels = [i for i, p in enumerate(cleaned) if p in VOWEL_PHONEMES]
    target = cleaned_vowels[index]
    cleaned.insert(target, 'ˈ')
    return cleaned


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


def phonemize_text(voice, text, accentizer=None):
    text = _strip_plus(text) if accentizer is None else text
    if accentizer is None:
        return list(voice.phonemize(_strip_plus(text)))
    result = []
    for clause in _CLAUSE_SPLIT.split(text.strip()):
        clause = clause.strip()
        if not clause:
            continue
        try:
            marked = accentizer.process_all(clause)
        except Exception:
            marked = clause
        plain = _strip_plus(marked)
        if not plain.strip():
            continue
        groups = list(voice.phonemize(plain))
        marked_tokens = marked.split()
        plain_tokens = plain.split()
        if len(groups) != 1 or len(marked_tokens) != len(plain_tokens):
            result.extend(groups)
            continue
        ph_words = _split_groups(groups[0])
        if len(ph_words) != len(plain_tokens):
            result.extend(groups)
            continue
        adjusted = []
        for i, (token, ph_word) in enumerate(zip(marked_tokens, ph_words)):
            if i:
                adjusted.append(' ')
            adjusted.extend(apply_stress(ph_word, parse_stress_index(token)))
        result.append(adjusted)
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


def load_accentizer(model='small', threads=2):
    try:
        from ruaccent import RUAccent
        accentizer = RUAccent()
        accentizer.load(model=model, threads=threads)
        return accentizer
    except Exception:
        return None
