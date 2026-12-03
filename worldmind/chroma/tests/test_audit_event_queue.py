"""Regression checks for atomic controls and shared event encoding."""

from __future__ import annotations

import json
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

SRC = Path(__file__).resolve().parents[1]

from worldmind.chroma import events


class TestAtomicControls(unittest.TestCase):
    def setUp(self):
        self.gate = events.StepGate()
        self.control = events.ControlQueue(events.EventBus(), self.gate, "tok")
        self.control.set_state(events.STATE_IDLE)

    def test_concurrent_starts_accept_only_one_request(self):
        first_check = threading.Event()
        second_check = threading.Event()

        class InterleavedStates(tuple):
            def __contains__(self, state):
                if threading.current_thread().name == "first-start":
                    first_check.set()
                    second_check.wait(0.3)
                else:
                    second_check.set()
                return super().__contains__(state)

        results = []
        first = threading.Thread(name="first-start", target=lambda: results.append(
            self.control.submit("START", "tok")))
        second = threading.Thread(name="second-start", target=lambda: results.append(
            self.control.submit("START", "tok")))
        with patch.object(events, "STARTABLE_STATES",
                          InterleavedStates(events.STARTABLE_STATES)):
            first.start()
            self.assertTrue(first_check.wait(1.0))
            second.start()
            first.join(2.0)
            second.join(2.0)
        self.assertFalse(first.is_alive())
        self.assertFalse(second.is_alive())
        accepted = [result for result in results if result.ok]
        self.assertEqual(len(accepted), 1)
        self.assertEqual(accepted[0].data["state"], events.STATE_IDLE)
        self.assertEqual(self.control.wait_for_start(0), "start")
        self.assertEqual(self.control.wait_for_start(0), "timeout")

    def test_begin_run_cannot_clear_an_accepted_stop(self):
        self.assertTrue(self.control.submit("START", "tok").ok)
        self.assertEqual(self.control.wait_for_start(0), "start")
        self.assertTrue(self.control.submit("STOP", "tok").ok)
        self.control.begin_run()
        self.assertTrue(self.control.stop_requested)
        self.assertTrue(self.gate.stopping)
        self.assertEqual(self.control.state, events.STATE_STOPPING)
        self.assertEqual(self.control.wait_for_start(0), "stop")

    def test_quiet_wait_calls_tick_once(self):
        tick = Mock()
        self.assertEqual(self.control.wait_for_start(0.01, tick=tick), "timeout")
        tick.assert_called_once_with()

    def test_tick_failure_still_waits_and_calls_once(self):
        tick = Mock(side_effect=RuntimeError("render failed"))
        self.assertEqual(self.control.wait_for_start(0.01, tick=tick), "timeout")
        tick.assert_called_once_with()


class TestEncodedEvents(unittest.TestCase):
    def test_encoded_subscribers_share_one_utf8_serialization(self):
        bus = events.EventBus()
        plain = bus.subscribe()
        encoded_one = bus.subscribe(encoded=True)
        encoded_two = bus.subscribe(encoded=True)
        with patch.object(events.json, "dumps", wraps=json.dumps) as dumps:
            self.assertTrue(bus.publish({"type": "state", "label": "待机"}))
        dumps.assert_called_once()
        payload = plain.get_nowait()
        blob = encoded_one.get_nowait()
        self.assertIsInstance(payload, dict)
        self.assertIsInstance(blob, bytes)
        self.assertIs(blob, encoded_two.get_nowait())
        self.assertEqual(json.loads(blob), payload)
        self.assertIn("待机".encode("utf-8"), blob)
        self.assertEqual(bus.subscriber_count, 3)
        bus.unsubscribe(encoded_two)
        self.assertEqual(bus.subscriber_count, 2)
        bus.disable()
        self.assertIsNone(plain.get_nowait())
        self.assertIsNone(encoded_one.get_nowait())

    def test_encoded_queue_remains_bounded(self):
        bus = events.EventBus(queue_size=8)
        queue = bus.subscribe(encoded=True)
        for index in range(8):
            self.assertTrue(bus.publish({"type": "state", "index": index}))
        self.assertFalse(bus.publish({"type": "state", "index": 8}))
        self.assertEqual(queue.qsize(), 8)
        self.assertEqual(bus.dropped, 1)

    def test_full_queues_do_not_block_delivery_to_other_subscribers(self):
        bus = events.EventBus(queue_size=8)
        slow_plain = bus.subscribe()
        ready = bus.subscribe(encoded=True)
        slow_encoded = bus.subscribe(encoded=True)
        for index in range(8):
            self.assertTrue(bus.publish({"type": "state", "index": index}))
            ready.get_nowait()

        self.assertFalse(bus.publish({"type": "state", "index": 8}))
        self.assertFalse(ready.empty())
        self.assertEqual(json.loads(ready.get_nowait())["index"], 8)
        self.assertEqual(slow_plain.qsize(), 8)
        self.assertEqual(slow_encoded.qsize(), 8)
        self.assertEqual(bus.dropped, 2)

    def test_utf8_size_limit_applies_before_dispatch(self):
        bus = events.EventBus()
        queue = bus.subscribe(encoded=True)
        self.assertFalse(bus.publish({"type": "state", "label": "果" * 1400}))
        self.assertTrue(queue.empty())


if __name__ == "__main__":
    unittest.main()
