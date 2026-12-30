# -*- coding: utf-8 -*-
import unittest

from textproc import sanitize_text, strip_ctcp_action


class SanitizeTest(unittest.TestCase):
    def test_homoglyphs(self):
        self.assertEqual(sanitize_text('тåк'), 'так')
        self.assertEqual(sanitize_text('Mỳзыкå дòлɓит'), 'Музыка долбит')
        self.assertEqual(sanitize_text('Чтō?'), 'Что?')
        self.assertEqual(sanitize_text('кринжèвęė'), 'кринжевее')
        self.assertEqual(sanitize_text('кибéрпáнк?'), 'киберпанк?')
        self.assertEqual(sanitize_text('ты рáньше и́грáлa в кибéрпáнк?'), 'ты раньше +играла в киберпанк?')

    def test_exotic_latin_dropped(self):
        self.assertIsNone(sanitize_text('Ɗæ'))

    def test_latin_translit(self):
        self.assertEqual(sanitize_text('ne gri'), 'не гри')
        self.assertEqual(sanitize_text('privet'), 'привет')
        self.assertEqual(sanitize_text('negry'), 'негры')

    def test_zalgo(self):
        raw = 'п\u0337\u0322\u031bр\u0338\u0328\u031bи\u0336\u0327\u031bв\u0337\u0322\u031bе\u0338\u0328\u031bт\u0336\u0327\u031b, к\u0337\u0322\u031bа\u0338\u0328\u031bк\u0336\u0327\u031b д\u0337\u0322\u031bе\u0338\u0328\u031bл\u0336\u0327\u031bа\u0338\u0328\u031b?'
        self.assertEqual(sanitize_text(raw), 'привет, как дела?')

    def test_only_single_letters(self):
        self.assertIsNone(sanitize_text('и\u0301\u030f е\u0301\u030f а\u0301\u030f о\u0301\u030f у\u0301\u030f ы\u0301\u030f э\u0301\u030f ю\u0301\u030f я\u0301\u030f'))

    def test_repeats(self):
        self.assertEqual(sanitize_text('привеееееет'), 'привеет')

    def test_hard_soft_sign_alone(self):
        self.assertIsNone(sanitize_text('Ъ Ъ Ъ Ъ Ъ'))

    def test_spelled_out(self):
        self.assertEqual(sanitize_text('п-р-и-в-е-т'), 'привет')

    def test_emoji_and_punct_only(self):
        self.assertIsNone(sanitize_text('😀😀'))
        self.assertIsNone(sanitize_text('-=.'))
        self.assertIsNone(sanitize_text('-=.'))

    def test_urls_and_commands(self):
        self.assertEqual(sanitize_text('https://example.com привет'), 'привет')
        self.assertIsNone(sanitize_text('!команда'))
        self.assertIsNone(sanitize_text('/me привет'))
        self.assertIsNone(sanitize_text('!\u200bкоманда'))

    def test_ctcp_action(self):
        self.assertEqual(strip_ctcp_action('\x01ACTION привет\x01'), 'привет')
        self.assertEqual(sanitize_text('\x01ACTION привет\x01'), 'привет')
        self.assertEqual(sanitize_text('\x01ACTION танцует\x01'), 'танцует')

    def test_truncation(self):
        text = 'привет ' * 80
        result = sanitize_text(text)
        self.assertIsNotNone(result)
        self.assertLessEqual(len(result), 160)
        self.assertFalse(result.endswith(' '))

    def test_yo_preserved(self):
        self.assertEqual(sanitize_text('всё хорошо'), 'всё хорошо')
        self.assertEqual(sanitize_text('все хорошо'), 'все хорошо')

    def test_explicit_stress_preserved(self):
        self.assertEqual(sanitize_text('за\u0301мок'), 'з+амок')
        self.assertEqual(sanitize_text('замо\u0301к'), 'зам+ок')
        self.assertEqual(sanitize_text('му\u0301ка'), 'м+ука')
        self.assertEqual(sanitize_text('мука\u0301'), 'мук+а')
        self.assertEqual(sanitize_text('и\u0301гра'), '+игра')
        self.assertEqual(sanitize_text('я\u0301блоко'), '+яблоко')
        self.assertEqual(sanitize_text('т+ы'), 'т+ы')
        self.assertEqual(sanitize_text('ты\u0301'), 'т+ы')

    def test_plain_plus_dropped(self):
        self.assertEqual(sanitize_text('2+2 привет'), '2 2 привет')

    def test_digits_and_prepositions(self):
        self.assertEqual(sanitize_text('у меня 2 экрана'), 'у меня 2 экрана')
        self.assertEqual(sanitize_text('из-за тебя'), 'из-за тебя')


if __name__ == '__main__':
    unittest.main()
