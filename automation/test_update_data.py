#!/usr/bin/env python3
"""Checks that a download which stalls or breaks half way is tried again.

Run: python3 automation/test_update_data.py
"""

from __future__ import annotations

import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import update_dlt_data as update  # noqa: E402

BODY = b'{"ok": true}'


class Handler(BaseHTTPRequestHandler):
    plan: list[str] = []
    calls = 0
    release = threading.Event()

    def do_GET(self):  # noqa: N802
        kind = Handler.plan[min(Handler.calls, len(Handler.plan) - 1)]
        Handler.calls += 1
        self.send_response(404 if kind == "missing" else 200)
        self.send_header("Content-Length", str(len(BODY)))
        self.end_headers()
        if kind in ("stall", "cut"):
            self.wfile.write(BODY[:5])
            self.wfile.flush()
            if kind == "stall":
                Handler.release.wait(5)
            self.close_connection = True
        elif kind == "garbled":
            self.wfile.write(b"x" * len(BODY))
        else:
            self.wfile.write(BODY)

    def log_message(self, *_):
        pass


class Retry(unittest.TestCase):
    def setUp(self):
        Handler.calls = 0
        Handler.release.clear()
        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.addCleanup(Handler.release.set)
        self.url = f"http://127.0.0.1:{server.server_port}/"
        waits = mock.patch.object(
            update, "RETRY_WAITS", (0, 0, 0), create=True
        )
        waits.start()
        self.addCleanup(waits.stop)

    def fetch(self, *plan):
        Handler.plan = list(plan)
        session = update.build_session(0)
        session.trust_env = False
        return update.fetch_json(session, self.url, 0.3)

    def test_recovers_from_a_half_finished_download(self):
        self.assertEqual(
            self.fetch("stall", "cut", "garbled", "good"), {"ok": True}
        )
        self.assertEqual(Handler.calls, 4)

    def test_gives_up_with_the_original_error(self):
        with self.assertRaises(requests.RequestException):
            self.fetch("stall")
        self.assertEqual(Handler.calls, 4)

    def test_a_refusal_is_not_repeated(self):
        with self.assertRaises(requests.HTTPError):
            self.fetch("missing")
        self.assertEqual(Handler.calls, 1)


if __name__ == "__main__":
    unittest.main()
