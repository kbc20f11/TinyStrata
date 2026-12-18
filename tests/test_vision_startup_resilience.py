"""Image-worker failures stay local to their Service; no native engine or GPU.

The READY tests run pipe-driven Python children, never a listener or model.
Run: python -m unittest discover -s tests -p test_vision_startup_resilience.py -v
"""
import base64
from contextlib import redirect_stdout
import http.client
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest import mock

from serve import server as api
from serve import hip_runtime
from serve.frontend import ChatTemplate


ROOT = Path(__file__).resolve().parents[1]


class ReadyProtocol(unittest.TestCase):
    def test_device_limits_reported_by_managed_model_engines(self):
        for message in ("no VRAM for K cache (64 MiB more)", "global KV allocation in VRAM failed",
                        "Inkling device KV does not fit in available VRAM",
                        "not enough free VRAM for the 2x prefill staging buffers required by host experts",
                        "the GPU has too little free VRAM for the prompt path",
                        "the routed experts (3600 MiB) do not fit in VRAM"):
            with self.subTest(message=message):
                self.assertTrue(api.gpu_memory_shortage(message))

    def test_inkling_image_outgrows_workspace_and_text_survives(self):
        engine = api.StrataEngine("inkling", [], lazy=True)
        engine.proc = SimpleNamespace(stdout=StringIO("ERR image: Inkling GPU out of memory\nT 77\n"))
        engine.lines, engine.slot_q = api.queue.Queue(), []
        engine._pump()
        self.assertEqual(engine.vision_paused_reason, "low_vram")
        self.assertIn("VRAM不足", engine.lines.get_nowait())
        self.assertEqual(engine.lines.get_nowait(), "T 77\n")

    def test_gpu_memory_errors_exclude_host_allocations_per_line(self):
        for message in ("cudaMallocHost failed: out of memory",
                        "CUDA failed to allocate pinned host memory: out of memory",
                        "ggml_cuda_host_malloc: out of memory", "hipHostMalloc: out of memory"):
            with self.subTest(message=message):
                self.assertFalse(api.gpu_memory_shortage(message))
                self.assertTrue(api.gpu_memory_shortage(message + "\ncudaMalloc failed: out of memory"))

    def test_gpu_memory_diagnostic_retained_only_from_this_start(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "vision.log"
            path.write_bytes(b"cudaMalloc failed: out of memory\n" + b"cleanup\n" * 12)
            with path.open("rb") as log:
                report = api.vision_start_error("ERR cannot load", log)
                self.assertTrue(api.gpu_memory_shortage(report))
                self.assertNotIn("cudaMalloc", report)
                report = api.vision_start_error("ERR cannot load", log, log_start=path.stat().st_size)
                self.assertFalse(api.gpu_memory_shortage(report))

    def test_nonfatal_cache_warnings_do_not_mask_unrelated_errors(self):
        self.assertFalse(api.gpu_memory_shortage(
            "strata generate: short of GPU memory: the cache (38 slots) is too small to lend\n"
            "optional CUDA allocation ran out of memory\nmissing weights"))

    def child(self, body):
        proc = subprocess.Popen([sys.executable, "-u", "-c", body], stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                text=True, encoding="utf-8", bufsize=1,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        def cleanup():
            if proc.poll() is None:
                proc.kill()
            proc.wait(timeout=3)
            for stream in (proc.stdin, proc.stdout):
                stream.close()
        self.addCleanup(cleanup)
        return proc

    def worker(self, proc):
        worker = object.__new__(api.Vision)
        worker.proc = proc
        worker.spawn = ([], StringIO(), None)
        return worker

    def test_stdout_banners_do_not_consume_the_later_encode_reply(self):
        proc = self.child("import sys\nprint('driver banner', flush=True)\nprint('READY-made banner', flush=True)\n"
                          "print('ERRoneous driver notice', flush=True)\nprint('READY 128', flush=True)\n"
                          "for line in sys.stdin:\n print('DONE fake.sve 1', flush=True)\n")
        worker, strays = self.worker(proc), []
        self.assertEqual(worker._await_ready(3, strays).strip(), "READY 128")
        self.assertEqual(strays, ["driver banner", "READY-made banner", "ERRoneous driver notice"])
        self.assertIn("driver banner", worker.spawn[1].getvalue())
        proc.stdin.write("ENC image.png out.sve\n")
        proc.stdin.flush()
        self.assertEqual(worker._readline(2, "encode").strip(), "DONE fake.sve 1")

    def test_noisy_stdout_has_one_total_deadline_and_bounded_diagnostics(self):
        proc = self.child("import time\nwhile True:\n print('not READY', flush=True)\n time.sleep(.001)\n")
        worker, strays = self.worker(proc), []
        start = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "READY was not received"):
            worker._await_ready(.4, strays)
        self.assertLess(time.monotonic() - start, 2)
        self.assertTrue(strays)
        self.assertLessEqual(len(strays), worker.STRAY_KEEP)
        self.assertLessEqual(worker.spawn[1].getvalue().count("before READY"), worker.STRAY_KEEP)
        proc.wait(timeout=2)

    def test_dead_parent_with_held_stdout_does_not_wait_for_full_deadline(self):
        # An in-memory pipe deliberately never returns. No orphan process is
        # required to model an inherited stdout handle held by a descendant.
        release = api.threading.Event()
        stdout = SimpleNamespace(readline=lambda: (release.wait(3) and "") or "")
        proc = SimpleNamespace(stdout=stdout, poll=lambda: 7)
        worker = self.worker(proc)
        worker.READY_GRACE_S = .1
        start = time.monotonic()
        try:
            self.assertEqual(worker._await_ready(2, []), "")
            self.assertLess(time.monotonic() - start, 1)
        finally:
            release.set()

    def test_start_failure_keeps_stdout_and_current_stderr_tail(self):
        with tempfile.TemporaryDirectory() as directory:
            log_path = Path(directory) / "image.log"
            log_path.write_text("stale prior failure\n", encoding="utf-8")
            with log_path.open("a+", encoding="utf-8") as log:
                with log_path.open("a", encoding="utf-8") as text_engine:
                    text_engine.write("text-only engine started: previous session\n")
                worker = object.__new__(api.Vision)
                worker.dir = Path(directory)
                worker.spawn = ([], log, None)
                body = "import sys\nprint('driver banner', flush=True)\nprint('current reason', file=sys.stderr, flush=True)\nprint('ERR startup failed', flush=True)\nsys.exit(7)\n"
                def spawn(_what, _args, **kwargs):
                    proc = subprocess.Popen([sys.executable, "-u", "-c", body], **kwargs,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                    self.addCleanup(proc.stdin.close)
                    self.addCleanup(proc.stdout.close)
                    return proc
                with mock.patch.object(api, "popen", side_effect=spawn):
                    with self.assertRaisesRegex(RuntimeError, "ERR startup failed") as caught:
                        worker._start()
                self.assertIn("driver banner", str(caught.exception))
                self.assertIn("current reason", str(caught.exception))
                self.assertIn("text-only engine started: previous session", log_path.read_text(encoding="utf-8"))
                self.assertNotIn("previous session", str(caught.exception))
                self.assertNotIn("stale prior failure", str(caught.exception))
                self.assertIn("7", str(caught.exception))
                self.assertIsNone(worker.proc)
                self.assertTrue(worker.stopped)

    def test_close_reports_a_live_process_and_retains_it_for_retry(self):
        proc = mock.Mock()
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired("vision encoder", 10)
        worker = self.worker(proc)
        worker.lock = api.threading.Lock()
        worker.stopped = False
        worker._count_pending = None

        with self.assertRaises(api.EngineStuck):
            worker.close()
        self.assertIs(worker.proc, proc)
        proc.kill.assert_called()
        with mock.patch.object(worker, "_start") as start, self.assertRaises(api.EngineStuck):
            worker.restart()
        start.assert_not_called()
        self.assertIs(worker.proc, proc)

        def exit_process(*, timeout):
            proc.poll.return_value = 0
            return 0

        proc.wait.side_effect = exit_process
        worker.unload()
        self.assertIsNone(worker.proc)
        self.assertTrue(worker.stopped)
        self.assertFalse(worker.alive())

    def test_unload_reaps_an_unavailable_vision_process_after_engine_exit(self):
        proc = self.child("import sys\nprint('READY 128', flush=True)\n"
                          "sys.exit(0 if sys.stdin.readline().strip() == 'QUIT' else 1)\n")
        worker = self.worker(proc)
        self.assertEqual(worker._await_ready(3, []).strip(), "READY 128")
        worker.stopped = True  # Prior shutdown marked it unavailable but left its process alive.
        svc = service(worker)
        self.assertFalse(svc.loaded())
        self.assertFalse(worker.alive())
        self.assertIsNone(proc.poll())
        with redirect_stdout(StringIO()):
            self.assertEqual(svc.unload(), "unloaded")
        self.assertEqual(proc.poll(), 0)
        self.assertIsNone(worker.proc)
        self.assertEqual(svc.unload(), "not loaded")

    def test_engine_termination_failures_do_not_mark_it_unloaded(self):
        engine = object.__new__(api.StrataEngine)
        proc = engine.proc = mock.Mock()
        engine.info, engine.pump, engine.log, engine.unloaded = {}, None, None, False
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired("engine", 20)
        proc.terminate.side_effect = PermissionError("terminate failed")
        proc.kill.side_effect = PermissionError("kill failed")

        with self.assertRaises(api.EngineStuck):
            engine.unload()
        self.assertFalse(engine.unloaded)
        self.assertIs(engine.proc, proc)
        proc.kill.assert_called_once()
        proc.poll.return_value = 0
        engine.unload()
        self.assertTrue(engine.unloaded)
        self.assertIsNone(engine.proc)


class FakeVision:
    def __init__(self, events, fail=True, gpu=True):
        self.events, self.fail, self.gpu = events, fail, gpu
        self.running, self.startup_error = False, ""

    def alive(self):
        return self.running

    def restart(self):
        self.events.append("vision.restart")
        if self.fail:
            raise RuntimeError("image allocation refused")
        self.running = True

    def unload(self):
        self.events.append("vision.unload")
        self.running = False


class RecoveringEngine(api.MockEngine):
    def __init__(self, tok, events, loaded=False):
        super().__init__(tok, "text remains available")
        self.events, self.running = events, loaded
        self.info = {"vision": 1, "images": True}

    def alive(self):
        return self.running

    def restart(self):
        self.events.append("engine.restart")
        self.running = True

    def unload(self):
        self.events.append("engine.unload")
        self.running = False


def service(vision=None, *, loaded=False, events=None, generation_defaults=None):
    events = [] if events is None else events
    tok = api.ByteTokenizer()
    engine = RecoveringEngine(tok, events, loaded)
    return api.Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vision,
                       generation_defaults=generation_defaults)


class ServiceResilience(unittest.TestCase):
    def test_unload_releases_live_vision_after_the_engine_has_exited(self):
        events = []
        vision = FakeVision(events, fail=False)
        vision.running = True
        svc = service(vision, events=events)

        self.assertFalse(svc.loaded())
        with redirect_stdout(StringIO()):
            self.assertEqual(svc.unload(), "unloaded")
        self.assertFalse(vision.alive())
        self.assertEqual(svc.unload(), "not loaded")
        self.assertEqual(events, ["vision.unload"])

    def test_waiting_unload_leaves_vision_available_to_queued_work(self):
        vision = FakeVision([], fail=False)
        vision.running = True
        svc = service(vision)
        svc.status["queued"] = 1
        self.assertEqual(svc.unload(), "busy")
        self.assertTrue(vision.alive())

        def release_queue(_seconds):
            self.assertTrue(vision.alive())
            svc.status["queued"] = 0

        with mock.patch.object(api.time, "sleep", side_effect=release_queue), redirect_stdout(StringIO()):
            self.assertEqual(svc.unload_waiting(1), "unloaded")
        self.assertFalse(vision.alive())

    def test_unload_attempts_vision_cleanup_even_if_the_engine_is_stuck(self):
        vision = FakeVision([], fail=False)
        vision.running = True
        svc = service(vision)
        # Readiness can already be false while the native process is still alive.
        svc.engine.proc = SimpleNamespace(poll=lambda: None)
        with mock.patch.object(svc.engine, "unload", side_effect=api.EngineStuck("engine is still running")) as stop:
            with self.assertRaisesRegex(api.EngineStuck, "engine is still running"):
                svc.unload()
        stop.assert_called_once()
        self.assertFalse(vision.alive())

    def test_unload_can_reload_the_engine_and_image_worker(self):
        events = []
        vision = FakeVision(events, fail=False)
        vision.running = True
        svc = service(vision, loaded=True, events=events)
        with redirect_stdout(StringIO()):
            self.assertEqual(svc.unload(), "unloaded")
            self.assertFalse(svc.loaded())
            self.assertFalse(vision.alive())
            self.assertCountEqual(events, ["engine.unload", "vision.unload"])
            svc.load()
        self.assertTrue(svc.loaded())
        self.assertTrue(vision.alive())

    def test_unload_endpoints_return_failure_until_vision_has_stopped(self):
        for path in ("/unload", "/v1/unload"):
            with self.subTest(path=path):
                vision = FakeVision([], fail=False)
                vision.running = True
                svc = service(vision, loaded=True)
                handler = object.__new__(api.make_handler(svc))
                handler.path = path
                handler.headers = {"Content-Type": "application/json"}
                handler.watch_done = None
                handler._control_body = lambda: True
                handler._body = lambda: b"{}"
                handler._json = mock.Mock()

                with mock.patch.object(vision, "unload", side_effect=api.EngineStuck("encoder is still running")):
                    handler.do_POST()
                status, response = handler._json.call_args.args
                self.assertEqual(status, 503)
                self.assertIn("encoder is still running", response["error"]["message"])
                self.assertTrue(vision.alive())
                self.assertFalse(svc.loaded())

                with redirect_stdout(StringIO()):
                    handler.do_POST()
                status, response = handler._json.call_args.args
                self.assertEqual(status, 200)
                self.assertEqual(response["status"], "unloaded")
                self.assertFalse(vision.alive())

    def test_retired_resize_endpoint_cannot_mutate_or_queue_a_reserve(self):
        for backend in ("cuda", "hip", "sycl"):
            for loaded in (False, True):
                with self.subTest(backend=backend, loaded=loaded):
                    events = []
                    svc = service(loaded=loaded, events=events)
                    svc.backend = backend
                    handler = object.__new__(api.make_handler(svc))
                    handler.path = "/v1/vram"
                    handler.headers = {"Content-Type": "application/json"}
                    handler.watch_done = None
                    handler._body = lambda: b'{"reserve_mib":1024}'
                    for request in (handler.do_GET, handler.do_POST):
                        handler._json = mock.Mock()
                        request()
                        self.assertEqual(handler._json.call_args.args[0], 404)
                    self.assertEqual(svc.loaded(), loaded)
                    self.assertEqual(events, [])

    def test_native_inkling_vision_status_follows_loaded_capability(self):
        with tempfile.TemporaryDirectory() as directory:
            projector = Path(directory) / "Inkling-2-Mini-Vision.strata"
            projector.write_bytes(b"configured native image fixture")
            cfg = {"arch": "inkling2_loop", "inkling_vision": str(projector)}
            svc = service(generation_defaults=cfg)
            svc.engine.info["images"] = 1  # retained INFO from a prior load
            pending = svc.v1_status()["vision"]
            self.assertEqual(pending, {"enabled": False, "configured": True, "available": False, "error": None})
            self.assertFalse(svc.metrics()["engine"]["images"])
            image = base64.b64encode((ROOT / "benchmark/image.png").read_bytes()).decode("ascii")
            request = {"messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
                {"type": "text", "text": "Describe the image."}]}]}
            self.assertEqual(svc.chat_token_count(request)["images_counted"], 1)
            self.assertFalse(svc.loaded())

            svc.engine.running = True
            self.assertTrue(svc.v1_status()["vision"]["available"])
            self.assertTrue(svc.metrics()["engine"]["images"])

            svc.engine.info["images"] = 0
            failed = svc.v1_status()["vision"]
            self.assertTrue(failed["configured"])
            self.assertFalse(failed["available"])
            self.assertIn("native Inkling image encoder", failed["error"])
            self.assertEqual(svc.vision_off_reason(), failed["error"])
            with self.assertRaisesRegex(ValueError, "native Inkling image encoder"):
                svc.chat_token_count(request)
            svc.load(retry_vision=True)  # Native failures don't use the separate sidecar retry path.
            self.assertTrue(svc.loaded())

            disabled = service(loaded=True, generation_defaults={"arch": "inkling2_loop"})
            self.assertFalse(disabled.v1_status()["vision"]["configured"])
            self.assertFalse(disabled.v1_status()["vision"]["available"])

    def test_eager_child_oserror_keeps_a_retryable_encoder_instance(self):
        with tempfile.TemporaryDirectory() as directory, \
                mock.patch.object(api.Vision, "work_dir", return_value=Path(directory)), \
                mock.patch.object(api, "popen", side_effect=OSError("missing image executable")), \
                redirect_stdout(StringIO()):
            worker = api.Vision({"exe": "missing", "model": "model", "mmproj": "projector"})
        self.assertIn("missing image executable", worker.startup_error)
        self.assertFalse(worker.alive())

    def test_malformed_configuration_still_fails_closed(self):
        with self.assertRaises(KeyError):
            api.Vision({"exe": "missing"})

    def test_failed_lazy_encoder_does_not_disable_text_or_retry_every_turn(self):
        events = []
        vision = FakeVision(events)
        svc = service(vision, events=events)
        with redirect_stdout(StringIO()):
            svc.load()
            svc.load()
        self.assertEqual(events, ["vision.restart", "engine.restart"])
        self.assertTrue(svc.loaded())
        self.assertFalse(svc.vision_available())
        self.assertIn("image allocation refused", svc.vision_off_reason())
        messages = [{"role": "user", "content": "hello"}]
        ids, _, _ = svc.prepare(messages, None, {}, max_new=32)
        self.assertTrue(ids)
        self.assertTrue(list(svc.engine.generate(ids, 32, {}, api.threading.Event())))
        image = [{"role": "user", "content": [{"type": "image", "source": "data:image/png;base64,AA=="}]}]
        with self.assertRaisesRegex(ValueError, "image allocation refused"):
            svc.prepare(image, None, {}, max_new=32)
        # Native INFO still says image-capable; worker availability wins.
        self.assertFalse(svc.metrics()["engine"]["images"])
        self.assertFalse(svc.v1_status()["vision"]["enabled"])
        self.assertEqual(svc.v1_status()["vision"]["error"], "image allocation refused")

    def test_explicit_load_retries_before_engine_and_recovers_capabilities(self):
        events = []
        vision = FakeVision(events)
        svc = service(vision, events=events)
        with redirect_stdout(StringIO()):
            svc.load()
            events.clear()
            vision.fail = False
            svc.load(retry_vision=True)
        self.assertEqual(events, ["engine.unload", "vision.restart", "engine.restart"])
        self.assertEqual(svc.vision_error, "")
        self.assertTrue(svc.vision_available())
        self.assertTrue(svc.v1_status()["vision"]["enabled"])

    def test_failed_retry_reloads_text_engine_after_temporarily_unloading_it(self):
        events = []
        vision = FakeVision(events)
        vision.startup_error = "first failure"
        svc = service(vision, loaded=True, events=events)
        with redirect_stdout(StringIO()):
            svc.load(retry_vision=True)
        self.assertEqual(events, ["engine.unload", "vision.restart", "engine.restart"])
        self.assertTrue(svc.loaded())
        self.assertFalse(svc.vision_available())

    def test_retry_blocked_by_load_policy_keeps_the_failure_reason(self):
        vision = FakeVision([])
        vision.startup_error = "first failure"
        svc = service(vision)
        with mock.patch.object(svc, "check_load_policy", side_effect=api.GpuBusy("GPU busy")):
            with self.assertRaises(api.GpuBusy):
                svc.load(retry_vision=True)
        self.assertEqual(svc.vision_error, "first failure")
        self.assertFalse(svc.vision_available())

    def test_cpu_encoder_retries_without_restarting_the_text_engine(self):
        events = []
        vision = FakeVision(events, gpu=False)
        vision.startup_error = "first failure"
        svc = service(vision, loaded=True, events=events)
        with redirect_stdout(StringIO()):
            svc.load(retry_vision=True)
            self.assertEqual(svc.vision_error, "image allocation refused")
            self.assertFalse(svc.vision_available())
            self.assertTrue(svc.loaded())
            svc.load()
            self.assertEqual(events, ["vision.restart"])
            vision.fail = False
            svc.load(retry_vision=True)
        self.assertEqual(events, ["vision.restart", "vision.restart"])
        self.assertEqual(svc.vision_error, "")
        self.assertTrue(vision.alive())
        self.assertTrue(svc.vision_available())
        self.assertTrue(svc.loaded())

    def test_failure_is_not_stale_across_services_or_model_replacement(self):
        bad, good = FakeVision([]), FakeVision([], fail=False)
        bad.startup_error = "one model failed"
        left, right = service(bad), service(good)
        self.assertFalse(left.vision_available())
        self.assertTrue(right.vision_available())
        left.vision = good
        self.assertTrue(left.vision_available())
        self.assertEqual(left.vision_error, "")

    def test_public_capabilities_match_worker_failure(self):
        vision = FakeVision([])
        vision.startup_error = "encoder stopped"
        svc = service(vision, loaded=True)
        handler = object.__new__(api.make_handler(svc))
        handler.headers = {}
        handler._json = lambda status, value: setattr(handler, "result", (status, value))
        for route in ("/health", "/v1/models", "/props"):
            handler.path = route
            handler.do_GET()
            status, value = handler.result
            self.assertEqual(status, 200)
            if route == "/health":
                self.assertFalse(value["images"])
            elif route == "/v1/models":
                self.assertEqual(value["data"][0]["architecture"]["input_modalities"], ["text"])
            else:
                self.assertFalse(value["modalities"]["vision"])


class PausedVisionHTTP(unittest.TestCase):
    """A loaded text engine can keep its GPU image worker deliberately stopped."""

    def setUp(self):
        self.events = []
        tok = api.ByteTokenizer()
        engine = RecoveringEngine(tok, self.events, loaded=True)
        engine.vision_paused_reason = "low_vram"
        self.cfg = {"arch": api.qwen4.ARCH, "backend": "cuda", "vision_mode": "gpu", "vision": {"gpu": True}}
        self.svc = api.Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"),
                               model_name=api.qwen4.MODEL, vision=FakeVision(self.events, fail=False),
                               generation_defaults=self.cfg)
        self.http = api.Server(("127.0.0.1", 0), api.make_handler(self.svc))
        worker = api.threading.Thread(target=self.http.serve_forever, args=(.01,), daemon=True)
        worker.start()
        self.addCleanup(self.http.server_close)
        self.addCleanup(worker.join, 3)
        self.addCleanup(self.http.shutdown)

    def request(self, path, body=None, status=200):
        conn = http.client.HTTPConnection(*self.http.server_address, timeout=5)
        try:
            if body is None:
                conn.request("GET", path)
            else:
                conn.request("POST", path, json.dumps({"model": self.svc.model, **body}),
                             {"Content-Type": "application/json"})
            response = conn.getresponse()
            data = response.read()
            self.assertEqual(response.status, status, data[:500])
            return json.loads(data)
        finally:
            conn.close()

    def test_text_stays_available_without_retrying_or_persisting_the_pause(self):
        health = self.request("/health")
        self.assertTrue(health["loaded"])
        self.assertFalse(health["images"])
        self.assertEqual(health["vision_paused_reason"], "low_vram")
        vision = self.request("/v1/status")["vision"]
        self.assertTrue(vision["configured"])
        self.assertFalse(vision["available"])
        self.assertEqual(vision["paused_reason"], "low_vram")
        self.assertEqual(self.request("/v1/models")["data"][0]["architecture"]["input_modalities"], ["text"])
        self.assertFalse(self.request("/props")["modalities"]["vision"])
        with mock.patch("serve.model_setup.save_settings") as save:
            for turn in ("hello", "next question"):
                answer = self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": turn}],
                                                                "reasoning_effort": "none"})
                self.assertEqual(answer["choices"][0]["message"]["content"], "text remains available")
            save.assert_not_called()
        self.assertEqual(self.events, [])
        self.assertFalse(self.svc.vision.alive())
        self.assertEqual(self.cfg["vision_mode"], "gpu")
        self.assertTrue(self.cfg["vision"]["gpu"])

    def test_subsequent_load_can_restore_the_configured_image_worker(self):
        engine = self.svc.engine
        self.request("/v1/unload", {})

        def restart():
            self.events.append("engine.restart")
            engine.running = True
            engine.vision_paused_reason = None

        self.events.clear()
        with mock.patch.object(engine, "restart", side_effect=restart):
            self.request("/v1/load", {})
        self.assertEqual(self.events, ["vision.restart", "engine.restart"])
        health = self.request("/health")
        self.assertTrue(health["images"])
        self.assertIsNone(health.get("vision_paused_reason"))
        self.assertEqual(self.request("/v1/models")["data"][0]["architecture"]["input_modalities"], ["text", "image"])

    def test_images_are_rejected_before_sse_download_or_tool_image_substitution(self):
        url = "https://example.invalid/image.png"
        image = {"type": "image_url", "image_url": {"url": url}}
        picture = {"role": "user", "content": [image]}
        text = {"role": "user", "content": "What color is it?"}
        history = [picture, {"role": "assistant", "content": "A ball."}, text]
        call = {"role": "assistant", "tool_calls": [{"id": "read", "type": "function",
                                                     "function": {"name": "read", "arguments": "{}"}}]}
        tool = {"role": "tool", "tool_call_id": "read", "content": [image]}
        anthropic = {"type": "image", "source": {"type": "url", "url": url}}
        result = {"type": "tool_result", "tool_use_id": "read", "content": [anthropic]}
        response_image = {"type": "input_image", "image_url": url}
        with mock.patch.object(api.Vision, "download") as download:
            for path, body in [
                ("/v1/chat/completions", {"messages": [picture], "stream": True}),
                ("/v1/chat/completions", {"messages": history}),
                ("/v1/chat/completions", {"messages": [text, call, tool]}),
                ("/v1/chat/token-count", {"messages": [picture]}),
                ("/v1/messages", {"messages": [{"role": "user", "content": [anthropic]}], "max_tokens": 32}),
                ("/v1/messages", {"messages": [text, {"role": "user", "content": [result]}], "max_tokens": 32}),
                ("/v1/messages/count_tokens", {"messages": [{"role": "user", "content": [anthropic]}]}),
                ("/v1/responses", {"input": [{"role": "user", "content": [response_image]}]}),
                ("/v1/responses", {"input": [text, {"type": "function_call", "name": "read", "call_id": "read"},
                                              {"type": "function_call_output", "call_id": "read", "output": [response_image]}]}),
            ]:
                with self.subTest(path=path, body=body):
                    response = self.request(path, body, 400)
                    self.assertIn("VRAM不足", response["error"]["message"])
            download.assert_not_called()
        self.assertEqual(self.svc.engine.last_prompt, [])
        self.assertEqual(self.events, [])

    def test_lazy_start_can_pause_vision_after_an_image_was_attached(self):
        engine = self.svc.engine
        engine.running = False
        engine.vision_paused_reason = None

        def restart():
            engine.running = True
            self.svc.vision.unload()
            engine.vision_paused_reason = "low_vram"

        image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
        with mock.patch.object(engine, "restart", side_effect=restart):
            result = self.request("/v1/chat/completions", {"messages": [{"role": "user", "content": [image]}]}, 400)
        self.assertIn("VRAM不足", result["error"]["message"])
        self.assertTrue(self.svc.loaded())
        self.assertEqual(engine.last_prompt, [])


class StartupGuards(unittest.TestCase):
    def test_default_quiet_env_does_not_mutate_or_override_user_setting(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            original = {"PATH": "keep"}
            self.assertEqual(api.quiet_child_env(original)["GGML_NO_BACKTRACE"], "1")
            self.assertNotIn("GGML_NO_BACKTRACE", original)
            for value in ("0", "", "custom"):
                self.assertEqual(api.quiet_child_env({"GGML_NO_BACKTRACE": value})["GGML_NO_BACKTRACE"], value)

    def test_zero_disables_presence_based_native_flags_only(self):
        flags = ("STRATA_PARK_ASYNC", "STRATA_CKPT_ASYNC", "STRATA_Q8_SM60",
                 "STRATA_PREFILL_TIMING", "STRATA_DRAFT_TIMING", "STRATA_DF2_TIMING",
                 "STRATA_INK_PROF")
        original = {key: "0" for key in flags}
        cfg = {"arch": "gemma4", "env": {**original, "STRATA_HIP_WMMA": "0", "STRATA_ROUTE_WIN": "0"}}
        child = api.child_env(cfg)
        for key in flags:
            self.assertNotIn(key, child)
            self.assertEqual(cfg["env"][key], "0")
        self.assertEqual(child["STRATA_HIP_WMMA"], "0")
        self.assertEqual(child["STRATA_ROUTE_WIN"], "0")
        enabled = {key: "1" for key in flags}
        enabled["STRATA_INK_PROF"] = "2"
        self.assertEqual({key: value for key, value in api.quiet_child_env(enabled).items()
                          if key in flags}, enabled)

    def test_developer_backtrace_escape_and_false_values(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            self.assertNotIn("GGML_NO_BACKTRACE", api.quiet_child_env({"STRATA_BACKTRACE": "1"}))
            for value in ("", "0", "off", "false", "NO"):
                self.assertEqual(api.quiet_child_env({"STRATA_BACKTRACE": value})["GGML_NO_BACKTRACE"], "1")
        with mock.patch.dict(os.environ, {"STRATA_BACKTRACE": "yes"}, clear=True):
            self.assertNotIn("GGML_NO_BACKTRACE", api.quiet_child_env({}))

    def test_vision_sdk_mismatch_remains_an_error_before_any_spawn(self):
        with tempfile.TemporaryDirectory() as directory:
            left, right = Path(directory) / "a.dll", Path(directory) / "b.dll"
            left.write_bytes(b"same core")
            right.write_bytes(b"same core")
            runtimes = [hip_runtime.HipRuntime(str(left), ("sdk-A",), False),
                        hip_runtime.HipRuntime(str(right), ("sdk-B",), False)]
            cfg = {"backend": "hip", "exe": "engine.exe", "vision": {"exe": "image.exe", "gpu": True}}
            with mock.patch.object(hip_runtime, "resolve_hip_runtime", side_effect=runtimes), \
                    mock.patch.object(api, "popen") as spawn:
                with self.assertRaisesRegex(ValueError, "different HIP SDK dependencies"):
                    api.Vision(cfg["vision"], env=api.vision_env(cfg, {}))
            spawn.assert_not_called()

    def test_http_bind_does_not_perform_reverse_dns(self):
        server = object.__new__(api.Server)
        server.server_address = ("127.0.0.1", 18080)
        with mock.patch.object(api.socketserver.TCPServer, "server_bind") as bind, \
                mock.patch.object(api.socket, "getfqdn", side_effect=AssertionError("reverse DNS")):
            server.server_bind()
        bind.assert_called_once_with(server)
        self.assertEqual((server.server_name, server.server_port), ("127.0.0.1", 18080))


if __name__ == "__main__":
    unittest.main()
