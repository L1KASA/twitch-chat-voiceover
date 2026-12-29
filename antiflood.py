# -*- coding: utf-8 -*-
import time


class RateLimiter:
    def __init__(self, user_cooldown=10.0, global_interval=1.5, global_burst=3.0,
                 dedupe_window=30.0, max_users=2000):
        self.user_cooldown = user_cooldown
        self.global_interval = max(0.01, global_interval)
        self.global_burst = max(1.0, global_burst)
        self.dedupe_window = dedupe_window
        self.max_users = max_users
        self.tokens = float(self.global_burst)
        self.last_refill = None
        self.last_user = {}
        self.recent = {}

    def _purge(self, now):
        cutoff = now - self.dedupe_window
        for key, ts in list(self.recent.items()):
            if ts < cutoff:
                del self.recent[key]
        if len(self.last_user) > self.max_users:
            user_cutoff = now - self.user_cooldown
            for key, ts in list(self.last_user.items()):
                if ts < user_cutoff:
                    del self.last_user[key]

    def _refill(self, now):
        if self.last_refill is None:
            self.last_refill = now
            return
        elapsed = max(0.0, now - self.last_refill)
        self.tokens = min(self.global_burst, self.tokens + elapsed / self.global_interval)
        self.last_refill = now

    def allow(self, user, text, now=None):
        now = time.monotonic() if now is None else now
        text_key = (text or '').strip().casefold()
        user_key = (user or '').strip().casefold()
        self._purge(now)
        if text_key and text_key in self.recent:
            return False
        last = self.last_user.get(user_key)
        if last is not None and now - last < self.user_cooldown:
            return False
        self._refill(now)
        if self.tokens < 1.0:
            return False
        self.tokens -= 1.0
        if user_key:
            self.last_user[user_key] = now
        if text_key:
            self.recent[text_key] = now
        return True
