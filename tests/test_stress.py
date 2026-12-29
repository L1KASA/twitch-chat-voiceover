# -*- coding: utf-8 -*-
import unittest
from types import SimpleNamespace

import numpy as np
from piper.phonemize_espeak import EspeakPhonemizer

from stress import apply_stress, parse_stress_index, phonemize_text, synthesize_chunks


class DummyVoice:
    def __init__(self):
        self._ph = EspeakPhonemizer()
        self.config = SimpleNamespace(sample_rate=22050)

    def phonemize(self, text):
        return self._ph.phonemize('ru', text)


class DummyAccentizer:
    def __init__(self, mapping=None):
        self.mapping = mapping or {}

    def process_all(self, text):
        return self.mapping.get(text, text)


def stress_positions(phonemes):
    result = []
    count = 0
    for p in phonemes:
        if p in {'ˈ', 'ˌ'}:
            result.append((count, 'stress'))
        elif p in 'аеёиоуыэюя':
            count += 1
    return result


class StressIndexTest(unittest.TestCase):
    def test_parse_stress_index(self):
        self.assertEqual(parse_stress_index('з+амок'), 0)
        self.assertEqual(parse_stress_index('зам+ок'), 1)
        self.assertEqual(parse_stress_index('мук+а'), 1)
        self.assertEqual(parse_stress_index('м+ука'), 0)
        self.assertEqual(parse_stress_index('+игра'), 0)
        self.assertEqual(parse_stress_index('прив+ет'), 1)
        self.assertEqual(parse_stress_index('зел+ёный'), 1)
        self.assertEqual(parse_stress_index('вс+ё'), 0)
        self.assertIsNone(parse_stress_index('привет'))
        self.assertEqual(parse_stress_index('ёлка'), 0)

    def test_apply_stress(self):
        self.assertEqual(apply_stress(['z', 'a', 'm', 'ˈ', 'o', 'k'], 0), ['z', 'ˈ', 'a', 'm', 'o', 'k'])
        self.assertEqual(apply_stress(['m', 'ˈ', 'u', 'k', 'a'], 1), ['m', 'u', 'k', 'ˈ', 'a'])
        self.assertEqual(apply_stress(['p', 'r', 'i', 'v', 'ˈ', 'e', 't'], 1), ['p', 'r', 'i', 'v', 'ˈ', 'e', 't'])
        self.assertEqual(apply_stress(['z', 'a', 'm', 'ˈ', 'o', 'k'], None), ['z', 'a', 'm', 'ˈ', 'o', 'k'])


class PhonemizeTest(unittest.TestCase):
    def test_za_mok_vs_zamok(self):
        voice = DummyVoice()
        first = phonemize_text(voice, 'з+амок', DummyAccentizer({'з+амок': 'з+амок'}))[0]
        second = phonemize_text(voice, 'зам+ок', DummyAccentizer({'зам+ок': 'зам+ок'}))[0]
        self.assertEqual(first, ['z', 'ˈ', 'a', 'm', 'o', 'k'])
        self.assertEqual(second, ['z', 'a', 'm', 'ˈ', 'o', 'k'])

    def test_sentence_stress(self):
        voice = DummyVoice()
        acc = DummyAccentizer({
            'ты раньше играла в киберпанк?': 'ты р+аньше игр+ала в киберп+анк?',
        })
        groups = phonemize_text(voice, 'ты раньше играла в киберпанк?', acc)
        self.assertEqual(len(groups), 1)
        words = []
        cur = []
        for p in groups[0]:
            if p == ' ':
                words.append(cur)
                cur = []
            else:
                cur.append(p)
        words.append(cur)
        self.assertEqual(len(words), 5)
        self.assertEqual(words[1], ['r', 'ˈ', 'ɑ', 'n', 'ʃ', 'y'])
        self.assertEqual(words[2], ['ɪ', 'ɡ', 'r', 'ˈ', 'ɑ', 'ɭ', 'a'])
        self.assertEqual(words[4], ['k', 'ʲ', 'i', 'b', 'ʲ', 'i', 'r', 'p', 'ˈ', 'ɑ', 'n', 'k', '?'])

    def test_numbers_do_not_break_alignment(self):
        voice = DummyVoice()
        acc = DummyAccentizer({'у меня 2 экрана': 'у мен+я 2 экр+ана'})
        groups = phonemize_text(voice, 'у меня 2 экрана', acc)
        self.assertEqual(len(groups), 1)
        self.assertIn(' ', groups[0])

    def test_accentizer_none_fallback(self):
        voice = DummyVoice()
        groups = phonemize_text(voice, 'зам+ок', None)
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0], voice.phonemize('замок')[0])

    def test_clause_split_and_alignment(self):
        voice = DummyVoice()
        acc = DummyAccentizer({
            'привет...': 'прив+ет...',
            'как дела?!': 'как дел+а?!',
        })
        groups = phonemize_text(voice, 'привет... как дела?!', acc)
        self.assertEqual(len(groups), 2)

    def test_synthesize_chunks(self):
        class SynthVoice(DummyVoice):
            def phonemes_to_ids(self, phonemes):
                return [1] * len(phonemes)

            def phoneme_ids_to_audio(self, ids, syn_config=None):
                return np.array([0.0, 0.5, -0.25], dtype=np.float32)

        chunks = list(synthesize_chunks(SynthVoice(), 'привет', DummyAccentizer()))
        self.assertEqual(len(chunks), 1)
        rate, audio = chunks[0]
        self.assertEqual(rate, 22050)
        self.assertEqual(audio.dtype, np.float32)
        self.assertAlmostEqual(float(np.max(np.abs(audio))), 1.0)

    def test_synthesize_chunks_max_seconds(self):
        class SynthVoice(DummyVoice):
            def phonemes_to_ids(self, phonemes):
                return [1] * len(phonemes)

            def phoneme_ids_to_audio(self, ids, syn_config=None):
                return np.linspace(-1.0, 1.0, 100, dtype=np.float32)

        chunks = list(synthesize_chunks(SynthVoice(), 'привет', DummyAccentizer(), max_seconds=10 / 22050))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(len(chunks[0][1]), 10)


if __name__ == '__main__':
    unittest.main()
