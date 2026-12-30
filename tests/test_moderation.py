# -*- coding: utf-8 -*-
import tempfile
import unittest
from pathlib import Path

from moderation import build_skeleton, is_blocked, load_stems, match_banned

STEMS = load_stems()


class ModerationTest(unittest.TestCase):
    def test_default_stems_loaded(self):
        self.assertIn('негр', STEMS)
        self.assertIn('пидор', STEMS)

    def test_amenye_gry(self):
        self.assertTrue(is_blocked('Амене гры', STEMS))

    def test_slur_variants(self):
        for text in [
            'негры', 'негров', 'нееегры', 'неееегры',
            'не гры', 'н е г р ы', 'н-е-г-р-ы', 'н_е_г_р_ы', 'не.гры',
            'nегры', 'нeгры', 'негpы', 'n3гры', 'н3гры', 'negry', 'n3gry',
            'не\u0301гры', 'нёгры', 'НЕГРЫ',
        ]:
            with self.subTest(text=text):
                self.assertTrue(is_blocked(text, STEMS), text)

    def test_zalgo(self):
        raw = 'п\u0337\u0322\u031bр\u0338\u0328\u031bи\u0336\u0327\u031bв\u0337\u0322\u031bе\u0338\u0328\u031bт\u0336\u0327\u031b, не\u0301гры'
        self.assertTrue(is_blocked(raw, STEMS))

    def test_noise_insertions(self):
        for text in [
            'пи ббб до ббб ра вава сы',
            'пивавадор', 'пи-ва-дор', 'п и д о р', 'пид0р', 'пuдор',
            'пидо расы',
        ]:
            with self.subTest(text=text):
                self.assertTrue(is_blocked(text, STEMS), text)

    def test_false_positives(self):
        for text in [
            'мне грызут', 'пирожок', 'проводник', 'поединок', 'педикюр',
            'привет', 'экономика', 'негатив', 'как дела?',
        ]:
            with self.subTest(text=text):
                self.assertFalse(is_blocked(text, STEMS), text)

    def test_profanity_optional(self):
        profanity = {'бляд'}
        self.assertTrue(is_blocked('блядь', profanity))
        self.assertTrue(is_blocked('б л я д ь', profanity))
        self.assertFalse(is_blocked('блядь', STEMS))

    def test_missing_file(self):
        self.assertEqual(load_stems(Path(tempfile.gettempdir()) / 'nope_12345.txt'), frozenset())

    def test_skeleton(self):
        skeleton, spans, _ = build_skeleton('Амене гры')
        self.assertEqual(skeleton, 'аменегры')
        self.assertEqual(spans, [(0, 5), (5, 8)])

    def test_match_returns_stem(self):
        self.assertEqual(match_banned('Амене гры', STEMS), 'негр')
        self.assertIsNone(match_banned('привет', STEMS))


if __name__ == '__main__':
    unittest.main()
