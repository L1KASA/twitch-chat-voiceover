# -*- coding: utf-8 -*-
import queue
import time
import unittest

from antiflood import RateLimiter
from app import App, MAX_QUEUE


class FakeVar:
    def __init__(self, value):
        self.value = value

    def get(self):
        return self.value


def make_app():
    app = object.__new__(App)
    app.ready = True
    app.jobs = queue.Queue(MAX_QUEUE)
    app.volume = FakeVar(0.5)
    app.generation = 0
    app.stems = {'негр', 'пидор'}
    app.limiter = RateLimiter()
    app.last_flood_log = 0.0
    app.lines = []
    app.write = lambda text: app.lines.append(str(text))
    return app


class EnqueueTest(unittest.TestCase):
    def test_sanitizes_and_queues(self):
        app = make_app()
        app.enqueue('тåк', 'u1')
        self.assertEqual(app.jobs.qsize(), 1)
        generation, text, user, volume = app.jobs.get_nowait()
        self.assertEqual(text, 'так')
        self.assertEqual(user, 'u1')
        self.assertEqual(volume, 0.5)

    def test_moderation_blocks(self):
        app = make_app()
        app.enqueue('Амене гры', 'u1')
        app.enqueue('пи ббб до ббб ра вава сы', 'u2')
        self.assertEqual(app.jobs.qsize(), 0)
        self.assertTrue(all('скрыто модерацией' in line for line in app.lines))

    def test_commands_and_junk_skipped(self):
        app = make_app()
        app.enqueue('!команда', 'u1')
        app.enqueue('-=.', 'u1')
        app.enqueue('😀😀', 'u1')
        self.assertEqual(app.jobs.qsize(), 0)
        self.assertEqual(app.lines, [])

    def test_user_cooldown(self):
        app = make_app()
        app.enqueue('первое', 'u1')
        app.enqueue('второе', 'u1')
        self.assertEqual(app.jobs.qsize(), 1)
        _, text, _, _ = app.jobs.get_nowait()
        self.assertEqual(text, 'первое')

    def test_test_button_not_rate_limited(self):
        app = make_app()
        app.enqueue('первое', 'Тест')
        app.enqueue('второе', 'Тест')
        self.assertEqual(app.jobs.qsize(), 2)

    def test_queue_full(self):
        app = make_app()
        app.jobs = queue.Queue(1)
        app.enqueue('первое', 'u1')
        app.enqueue('второе', 'u2')
        self.assertEqual(app.jobs.qsize(), 1)
        self.assertTrue(any('Очередь заполнена' in line for line in app.lines))

    def test_not_ready(self):
        app = make_app()
        app.ready = False
        app.enqueue('привет', 'u1')
        self.assertEqual(app.jobs.qsize(), 0)


if __name__ == '__main__':
    unittest.main()
