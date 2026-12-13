"""Cancellation at FIFO handoff and the idle deadline after a cold load."""
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from serve import server


class ServiceAdmission(unittest.TestCase):
    def setUp(self):
        tok = server.ByteTokenizer()
        self.engine = server.MockEngine(tok, ["first", "second"])
        self.svc = server.Service(self.engine, tok, SimpleNamespace(call_format="function"))
        self.cancel = threading.Event()

    def generate(self):
        return self.svc.run([49, 50, 51], False, [], 64, {"return_live_stats": True}, self.cancel)

    def assert_cancelled(self, stream):
        events = list(stream)
        self.assertEqual([kind for kind, _ in events], ["stats", "done"])
        self.assertTrue(events[0][1]["done"])
        self.assertEqual(events[0][1]["generated"], 0)
        self.assertEqual(events[1][1]["finish"], "cancel")
        self.assertEqual(events[1][1]["completion_tokens"], 0)
        self.assertFalse(self.svc.status["busy"])
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertFalse(self.svc.history)
        self.assertFalse(self.engine.last_prompt)
        self.assertIsNone(self.svc.last_request_at)

    def test_cancel_before_admission_skips_the_lock_and_load(self):
        self.cancel.set()
        with patch.object(self.svc, "fifo") as fifo, patch.object(self.svc, "ensure_loaded") as load:
            for batch in (0, 2):
                with self.subTest(batch=batch):
                    self.engine.batch = batch
                    self.assert_cancelled(self.generate())
            fifo.acquire.assert_not_called()
            load.assert_not_called()

    def test_cancel_during_handoff_releases_before_completion_and_next_turn_runs(self):
        lock = self.svc.fifo

        def acquire(**kwargs):
            acquired = lock.acquire(**kwargs)
            self.cancel.set()
            return acquired

        for batch in (0, 2):
            with self.subTest(batch=batch), patch.object(self.svc, "fifo", wraps=lock) as fifo, \
                    patch.object(self.svc, "loaded", return_value=False), patch.object(self.svc, "ensure_loaded") as load:
                self.engine.batch = batch
                fifo.acquire.side_effect = acquire
                self.assert_cancelled(self.generate())
                fifo.release.assert_called_once_with()
                load.assert_not_called()
                self.assertFalse(lock.locked())
                self.cancel.clear()
        self.engine.batch = 0
        reply = list(self.generate())
        self.assertEqual(reply[-1][1]["finish"], "stop")
        self.assertEqual("".join(ev.text for kind, ev in reply if kind == "event"), "first")

    def test_parallel_only_uses_fifo_for_restart(self):
        self.engine.batch = 2
        self.engine.alive = Mock(return_value=False)

        def restart():
            self.assertTrue(self.svc.fifo.locked())
            self.assertEqual(self.svc.status["queued"], 1)
            self.engine.alive.return_value = True

        self.engine.restart = Mock(side_effect=restart)
        stream = self.generate()
        self.assertEqual(next(stream)[0], "stats")
        self.assertFalse(self.svc.fifo.locked())
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertEqual(list(stream)[-1][1]["finish"], "stop")
        with patch.object(self.svc, "fifo") as fifo:
            self.assertEqual(list(self.generate())[-1][1]["finish"], "stop")
            fifo.acquire.assert_not_called()
        self.engine.restart.assert_called_once_with()

    def test_cancel_after_keepalive_does_not_queue_again(self):
        with patch.object(self.svc, "fifo") as fifo:
            fifo.acquire.side_effect = [False, True]
            stream = self.generate()
            self.assertEqual(next(stream), ("ping", None))
            self.assertEqual(self.svc.status["queued"], 1)
            self.cancel.set()
            self.assert_cancelled(stream)
            fifo.acquire.assert_called_once_with(timeout=server.QUEUE_BEAT_S)
            fifo.release.assert_not_called()

    def test_image_turn_checks_cancel_before_and_after_acquire(self):
        for already_cancelled in (True, False):
            with self.subTest(already_cancelled=already_cancelled), patch.object(self.svc, "fifo") as fifo:
                self.cancel.clear()
                if already_cancelled:
                    self.cancel.set()
                fifo.acquire.side_effect = lambda **kw: self.cancel.set() or True
                with self.assertRaises(server.ClientGone), self.svc._turn(self.cancel):
                    self.fail("image encoding started for a cancelled request")
                self.assertEqual(fifo.acquire.call_count, int(not already_cancelled))
                self.assertEqual(fifo.release.call_count, int(not already_cancelled))

    def test_idle_interval_begins_when_the_load_finishes(self):
        self.engine.alive = Mock(return_value=False)
        self.engine.unload = Mock()
        with patch.object(server.time, "time", return_value=100) as now:
            def restart():
                now.return_value += 60
                self.engine.alive.return_value = True

            self.engine.restart = restart
            self.svc.load()
            self.assertEqual(self.svc.unload(idle_for=30), "busy")
            now.return_value = 189.99
            self.assertEqual(self.svc.unload(idle_for=30), "busy")
            self.engine.unload.assert_not_called()
            now.return_value = 190
            self.assertEqual(self.svc.unload(idle_for=30), "unloaded")
            self.engine.unload.assert_called_once_with()

    def test_failed_load_is_not_recorded_as_success(self):
        self.engine.alive = Mock(return_value=False)
        with patch.object(server.time, "time", return_value=100) as now:
            def fail():
                now.return_value += 60
                raise server.EngineDied("load failed")

            self.engine.restart = fail
            with self.assertRaises(server.EngineDied):
                self.svc.load()
            self.assertEqual(self.svc.last_request_at, 100)
            self.assertEqual(self.svc.status["queued"], 0)
            self.assertFalse(self.svc.fifo.locked())


if __name__ == "__main__":
    unittest.main()
