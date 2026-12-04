"""Bounded, single-use scene descriptions for frozen inference."""

import hashlib
import secrets
import threading
import time
from collections import OrderedDict


class PreparedScenes:
    def __init__(self, limit=32, ttl=300):
        self.limit = limit
        self.ttl = ttl
        self.entries = OrderedDict()
        self.lock = threading.Lock()

    def put(self, image_jpeg, route, description):
        with self.lock:
            now = time.monotonic()
            self.entries = OrderedDict((k, v) for k, v in self.entries.items() if v[0] > now)
            while len(self.entries) >= self.limit:
                self.entries.popitem(last=False)
            token = secrets.token_urlsafe(24)
            self.entries[token] = (now + self.ttl, self._digest(image_jpeg), route, description)
            return token

    def take(self, token, image_jpeg, route):
        with self.lock:
            entry = self.entries.pop(token, None)
        if entry is None or entry[0] <= time.monotonic():
            raise ValueError("Prepared scene is missing, expired, or already used")
        if entry[1:3] != (self._digest(image_jpeg), route):
            raise ValueError("Prepared scene does not match the exact image and route")
        return entry[3]

    @staticmethod
    def _digest(image_jpeg):
        return hashlib.sha256(image_jpeg.encode("ascii")).digest()
