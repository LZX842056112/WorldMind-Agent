"""Regression tests for the dashboard transport."""

from __future__ import annotations

import http.client
import io
import json
import socket
import sys
import unittest
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

SRC = Path(__file__).resolve().parents[1]

from worldmind.chroma import dashboard
from worldmind.chroma.config import load_config
from worldmind.chroma.events import ControlQueue, EventBus, StepGate
from worldmind.chroma.live_frame import FrameStore


class TestDashboardTransport(unittest.TestCase):
    def _start(self, store: FrameStore | None = None):
        cfg = load_config().data
        with socket.socket() as probe:
            probe.bind((dashboard.HOST, 0))
            cfg.dashboard.port = probe.getsockname()[1]

        bus = EventBus()
        controls = ControlQueue(bus, StepGate(), "test-local")
        result = dashboard.DashboardServer.start(cfg, bus, controls, store)
        self.assertTrue(result.ok, result.message)
        self.addCleanup(dashboard.DashboardServer.stop, result.data)
        return result.data, bus

    def _get_frame(self, handle, validator: str | None = None):
        headers = {} if validator is None else {"If-None-Match": validator}
        with closing(http.client.HTTPConnection(dashboard.HOST, handle.port, timeout=3)) as client:
            client.request("GET", "/api/frame", headers=headers)
            response = client.getresponse()
            return response.status, response.headers, response.read()

    def test_unchanged_frame_sends_no_body(self):
        store = FrameStore()
        handle, _ = self._start(store)
        self.assertEqual(self._get_frame(handle, "*")[0], 204)

        store.put(b"first-frame")
        status, headers, body = self._get_frame(handle)
        self.assertEqual((status, body), (200, b"first-frame"))
        self.assertEqual(headers["X-Frame-Sequence"], "1")
        validator = headers["ETag"]
        self.assertTrue(validator)

        for match in (validator, f'W/{validator}, "other-frame"'):
            with self.subTest(match=match):
                status, headers, body = self._get_frame(handle, match)
                self.assertEqual((status, body), (304, b""))
                self.assertEqual(headers["ETag"], validator)

        store.put(b"second-frame")
        status, headers, body = self._get_frame(handle, validator)
        self.assertEqual((status, body), (200, b"second-frame"))
        self.assertEqual(headers["X-Frame-Sequence"], "2")
        self.assertNotEqual(headers["ETag"], validator)

    def test_frame_validator_is_scoped_to_the_server(self):
        first = FrameStore()
        first.put(b"one")
        first_handle, _ = self._start(first)
        validator = self._get_frame(first_handle)[1]["ETag"]
        self.assertTrue(validator)

        second = FrameStore()
        second.put(b"two")
        second_handle, _ = self._start(second)
        status, headers, body = self._get_frame(second_handle, validator)
        self.assertEqual((status, body), (200, b"two"))
        self.assertEqual(headers["X-Frame-Sequence"], "1")
        self.assertNotEqual(headers["ETag"], validator)

    def test_server_only_binds_once(self):
        real_bind = socket.socket.bind
        binds = []

        def track_bind(sock, address):
            binds.append(address)
            return real_bind(sock, address)

        with patch.object(socket.socket, "bind", track_bind):
            handle, _ = self._start()
        self.assertEqual(binds.count((dashboard.HOST, handle.port)), 1)

    def test_encoded_sse_payload_is_written_directly(self):
        stream = io.BytesIO()
        handler = SimpleNamespace(wfile=stream)
        packet = b'{"type":"state","state":2}'
        with patch.object(json, "dumps", side_effect=AssertionError("already encoded")):
            dashboard._Handler._write_sse(handler, packet)
        self.assertEqual(stream.getvalue(), b"data: " + packet + b"\n\n")

    def test_sse_still_sends_snapshot_and_live_event(self):
        handle, bus = self._start()
        with closing(http.client.HTTPConnection(dashboard.HOST, handle.port, timeout=3)) as client:
            client.request("GET", "/api/events")
            response = client.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.readline().removeprefix(b"data: "))["type"],
                             "snapshot")
            bus.publish({"type": "state", "state": 2, "label": "待机"})
            for _ in range(12):
                line = response.readline()
                if line.startswith(b"data: "):
                    event = json.loads(line.removeprefix(b"data: "))
                    if event["type"] == "state":
                        self.assertEqual(event["label"], "待机")
                        break
            else:
                self.fail("expected a state event after the snapshot")
