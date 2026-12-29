# -*- coding: utf-8 -*-
import unittest

from antiflood import RateLimiter


class RateLimiterTest(unittest.TestCase):
    def test_user_cooldown(self):
        lim = RateLimiter(user_cooldown=10.0, global_interval=1.0, global_burst=100.0)
        self.assertTrue(lim.allow('User', 'привет', now=1000.0))
        self.assertFalse(lim.allow('user', 'другое', now=1005.0))
        self.assertTrue(lim.allow('user', 'другое', now=1010.5))

    def test_global_bucket(self):
        lim = RateLimiter(user_cooldown=0.0, global_interval=1.5, global_burst=3.0)
        self.assertTrue(lim.allow('u1', 'раз', now=1000.0))
        self.assertTrue(lim.allow('u2', 'два', now=1000.1))
        self.assertTrue(lim.allow('u3', 'три', now=1000.2))
        self.assertFalse(lim.allow('u4', 'четыре', now=1000.3))
        self.assertTrue(lim.allow('u4', 'четыре', now=1001.7))

    def test_dedupe(self):
        lim = RateLimiter(user_cooldown=0.0, global_interval=0.1, global_burst=100.0, dedupe_window=30.0)
        self.assertTrue(lim.allow('u1', 'Одинаковый текст', now=1000.0))
        self.assertFalse(lim.allow('u2', 'одинаковый текст', now=1005.0))
        self.assertTrue(lim.allow('u2', 'одинаковый текст', now=1030.5))

    def test_filtered_message_does_not_consume_token(self):
        lim = RateLimiter(user_cooldown=10.0, global_interval=1.0, global_burst=1.0)
        lim.allow('u1', 'первое', now=1000.0)
        self.assertFalse(lim.allow('u2', 'второе', now=1000.1))
        self.assertTrue(lim.allow('u2', 'второе', now=1001.2))


if __name__ == '__main__':
    unittest.main()
