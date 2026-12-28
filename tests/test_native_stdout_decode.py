"""Native output, including diagnostics and terminal failures, reaches the right waiters."""
import http.client
import json
import os
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from serve import server


DIRECT_PYTHON = str(Path(sys.base_prefix) / "python.exe") if os.name == "nt" else sys.executable


CHILD = r'''
import pathlib, struct, sys, time
mode = sys.argv[1]
out = sys.stdout.buffer
def emit(value):
    out.write(value)
    out.flush()
if mode == "startup-error":
    emit("ERR init: model の読み込みに失敗\n".encode())
    sys.exit(1)
if mode == "loading-progress":
    for i in range(8):
        print(f"loading model shard {i}", file=sys.stderr, flush=True)
        time.sleep(0.1)
elif mode == "reading-shards":
    for _ in range(8):
        pathlib.Path(__file__).read_bytes()
        time.sleep(0.1)
elif mode == "stalled":
    sys.stdin.readline()
    sys.exit(1)
elif mode == "slow-ready":
    time.sleep(0.6)
if mode.startswith("vision"):
    emit(b"READY \xff " + "日本語".encode() + b"\n")
    for line in sys.stdin:
        if line.startswith("QUIT"):
            break
        _, image, output = line.split()
        pathlib.Path(output).write_bytes(struct.pack("<5i4f", 0x31455653, 2, 2, 1, 2, 1, 2, 3, 4))
        emit(b"OK 2 \xfe " + "画像".encode() + b"\n")
else:
    emit(b"diagnostic before READY: \xff\n")
    emit(b"INFO label=" + "日本語".encode() + (b" batch_slots=2" if mode.startswith("slots") else b"") + b"\n")
    if mode == "inkling-memory":
        emit(b"INFO expert_slots=624 expert_total=3072 kv=k8v8\n")
        emit(b"INFO expert_cache_bytes=2822926912 expert_cache_mib=2692 "
             b"expert_cache_full_bytes=14035509248 expert_cache_full_mib=13385 kv_logical_bytes=2344353792 "
             b"kv_mapped_bytes=2344353792 kv_host_bytes=0 kv_committed_rows=131072 kv_grow=0\n")
    emit(b"READY 131072 stop\n" if mode == "inkling-memory" else b"READY 8192 stop\n")
    for index, line in enumerate(sys.stdin):
        if line.startswith("QUIT"):
            break
        if mode == "faults":
            errors = ["prompt exceeds context", "eval: out of memory", "cannot open /tmp/device lost/data",
                      "router: an illegal memory access was encountered"]
            emit(("ERR " + errors[index] + "\n").encode())
            continue  # A damaged engine can keep accepting requests.
        if mode == "reloaded":
            if index == 1:
                emit(b"T 65\nERR eval: hipErrorIllegalAddress\nDONE 1 3 1.0 2.0 stop\n")
                continue
            emit(b"T 79\nT 75\nDONE 2 3 1.0 2.0 stop 0 0 0 0 0 0 0 0.0 3 0\n")
            continue
        if mode.startswith("slots:"):
            emit(("ERR " + mode.partition(":")[2] + "\nDONE 0 1 0 1 error\nBDONE 0 0 error 1\n").encode())
            continue
        if mode == "fatal-exit":
            emit(b"ERR fatal GPU error: qsa_block_scores_tc: lost context\n")
            sys.exit(3)
        emit(b"T 101\n")
        emit(b"diagnostic between tokens: \xfe " + "日本語".encode() + b"\n")
        if mode == "inkling-memory":
            emit(b"INFO expert_slots=625 expert_cache_bytes=2827405904 expert_cache_mib=2696 kv_used_tokens=5\n")
        if mode != "eof":
            emit(b"T 202\nDONE 2 3 1.0 2.0 stop 0 0 0 0 0 0 0 0.0 3 0\n")
        break
'''


class NativeExitDiagnosis(unittest.TestCase):
    def test_sticky_device_errors_are_distinct_from_user_input_and_ordinary_refusals(self):
        for message in ("ERR eval: an illegal memory access was encountered", "ERR eval: unspecified launch failure",
                        "ERR cudaStreamSynchronize: device-side assert triggered", "ERR kernel: hipErrorLaunchFailure",
                        "ERR level_zero backend failed with error: 20", "ERR eval: ZE_RESULT_ERROR_DEVICE_LOST",
                        "ERR SYCL kernel or command failed", "ERR eval: uncorrectable ECC error encountered"):
            with self.subTest(message=message):
                self.assertTrue(server.fatal_gpu_error(message))
        for message in ("ERR eval: invalid argument", "ERR SYCL kernel or command failed: out of memory",
                        "ERR sycl kernel or command failed: UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY",
                        "ERR level_zero backend failed with error: 201", "ERR cudaErrorMemoryAllocation",
                        "ERR prompt mentions: device lost", "ERR invalid image: illegal memory access",
                        "ERR cannot read D:/data/hipErrorIllegalAddress.txt", "ERR bad shm name: device lost",
                        "ERR image: /tmp/ZE_RESULT_ERROR_DEVICE_LOST/model", "INFO eval: illegal address"):
            with self.subTest(message=message):
                self.assertFalse(server.fatal_gpu_error(message))

    def test_failed_termination_keeps_ownership_and_blocks_replacement(self):
        engine = object.__new__(server.StrataEngine)
        proc = Mock(stdout=["ERR eval: device lost\n"])
        proc.poll.return_value = None
        proc.wait.side_effect = subprocess.TimeoutExpired("fixture", 2)
        engine.proc, engine.pump = proc, None
        engine.lines, engine.slot_q, engine.info = queue.Queue(), [], {}
        engine._pump()
        self.assertFalse(engine.alive())
        self.assertIsNone(engine.lines.get_nowait())
        proc.terminate.assert_called_once()
        proc.kill.assert_called_once()
        with patch.object(server, "popen") as spawn, self.assertRaises(server.EngineStuck):
            engine.restart(tries=1)
        self.assertIs(engine.proc, proc)
        proc.stdin.write.assert_not_called()
        spawn.assert_not_called()

    def test_windows_exits_use_current_status_and_memory_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / "engine.log"
            previous = b"ERR GPU is out of memory\n"
            engine = object.__new__(server.StrataEngine)
            engine.log_path = str(log)
            engine.log_start = len(previous)
            for code, current, expected in (
                (0xC0000005, b"strata ready\n", "access violation"),
                (None, b"strata ready\n", "exit status is unavailable"),
                (0xC000012D, b"", "commit limit"),
                (None, b"Intel: out of memory\n", "Intel: out of memory"),
                (1, b"ERR model configuration is invalid\n", "ERR model configuration is invalid"),
            ):
                with self.subTest(code=code, current=current):
                    log.write_bytes(previous + current)
                    engine.proc = SimpleNamespace(poll=lambda: code)
                    with patch.object(server.os, "name", "nt"):
                        diagnosis = engine.death_note()
                    self.assertIn(expected, diagnosis)
                    self.assertNotIn("The usual cause", diagnosis)
                    if code == 0xC0000005 or current == b"strata ready\n":
                        self.assertNotIn("out of memory", diagnosis.lower())


class NativeStdoutDecode(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="tinystrata-native-stdout-")
        self.addCleanup(self.temporary.cleanup)
        self.child = Path(self.temporary.name) / "child.py"
        self.child.write_text(CHILD, encoding="utf-8")
        self.processes = []
        self.addCleanup(self.close_processes)

    def close_processes(self):
        for process in self.processes:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)
            for stream in (process.stdin, process.stdout):
                if stream is not None and not stream.closed:
                    try:
                        stream.close()
                    except (OSError, ValueError):
                        pass

    def spawn(self, mode):
        # Keep the production text-pipe options, replacing only the executable.
        def start(description, command, **kwargs):
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            process = subprocess.Popen([DIRECT_PYTHON, "-I", "-B", str(self.child), mode], **kwargs)
            self.processes.append(process)
            return process
        return patch.object(server, "popen", side_effect=start)

    def native(self, mode):
        with self.spawn(mode), patch.object(server, "ENGINE_READY_S", 3):
            engine = server.StrataEngine("fixture-native", ["--max-context", "8192"])
        self.addCleanup(engine.close)
        return engine

    def test_bad_utf8_before_ready_and_between_tokens_keeps_request_working(self):
        engine = self.native("native")
        self.assertEqual(engine.max_context, 8192)
        self.assertEqual(engine.info["label"], "日本語")
        self.assertEqual(list(engine.generate([1, 2, 3], 2, {}, threading.Event())), [101, 202])
        engine.pump.join(timeout=3)
        self.assertFalse(engine.pump.is_alive())
        self.assertIsNone(engine.lines.get(timeout=1))

    def test_inkling_memory_info_is_numeric_and_updates_before_done(self):
        engine = self.native("inkling-memory")
        self.assertEqual(engine.info["kv"], "k8v8")
        self.assertEqual(engine.info["expert_slots"], 624)
        self.assertEqual(engine.info["expert_cache_bytes"], 2822926912)
        self.assertEqual(engine.info["expert_cache_mib"], 2692)
        self.assertEqual(engine.info["expert_cache_full_bytes"], 14035509248)
        self.assertEqual(engine.info["kv_logical_bytes"], engine.info["kv_mapped_bytes"])
        self.assertEqual(engine.info["kv_host_bytes"], 0)
        self.assertEqual(engine.info["kv_committed_rows"], 131072)
        self.assertEqual(engine.info["kv_grow"], 0)
        self.assertEqual(list(engine.generate([1, 2, 3], 2, {}, threading.Event())), [101, 202])
        self.assertEqual(engine.info["expert_slots"], 625)
        self.assertEqual(engine.info["expert_cache_bytes"], 2827405904)
        self.assertEqual(engine.info["kv_used_tokens"], 5)

    def test_stdout_startup_error_survives_child_exit(self):
        with self.spawn("startup-error"), patch.object(server, "ENGINE_READY_S", 3):
            with self.assertRaisesRegex(server.EngineDied, "init: model の読み込みに失敗"):
                server.StrataEngine("fixture-native", ["--max-context", "8192"])
        self.assertEqual(len(self.processes), 1)

    def test_loading_log_progress_allows_a_child_to_pass_the_idle_window(self):
        log = str(Path(self.temporary.name) / "engine.log")
        # Verify stderr alone can renew the wait when process counters are unavailable.
        with self.spawn("loading-progress"), patch.object(server, "ENGINE_READY_S", 0.5), \
                patch.dict(sys.modules, {"psutil": None}):
            engine = server.StrataEngine("fixture-native", ["--max-context", "8192"], log=log)
        self.addCleanup(engine.close)
        self.assertIn("loading model shard 7", Path(log).read_text(encoding="utf-8"))
        self.assertEqual(engine.max_context, 8192)
        self.assertEqual(list(engine.generate([1, 2, 3], 2, {}, threading.Event())), [101, 202])

    def test_idle_startup_ends_one_process_and_preserves_the_diagnostic(self):
        log = str(Path(self.temporary.name) / "engine.log")
        with self.spawn("stalled"), patch.object(server, "ENGINE_READY_S", 0.3), \
                patch.dict(sys.modules, {"psutil": None}):
            with self.assertRaisesRegex(server.EngineDied, "0.3 s without loading progress"):
                server.StrataEngine("fixture-native", ["--max-context", "8192"], log=log)
        self.assertEqual(len(self.processes), 1)
        self.assertIsNotNone(self.processes[0].poll())
        self.assertTrue(self.processes[0].stdout.closed)

    @unittest.skipUnless(os.name == "nt", "Windows counts reads of file data already cached by the OS")
    def test_logless_child_stays_alive_while_its_disk_read_counter_advances(self):
        with self.spawn("reading-shards"), patch.object(server, "ENGINE_READY_S", 0.5):
            engine = server.StrataEngine("fixture-native", ["--max-context", "8192"])
        self.addCleanup(engine.close)
        self.assertEqual(engine.max_context, 8192)

    def test_explicitly_disabled_startup_timeout_never_probes_the_process(self):
        with patch.dict(os.environ, {"STRATA_ENGINE_READY_S": "0"}):
            disabled = server._timeout_env("STRATA_ENGINE_READY_S", 0.3)
        with self.spawn("slow-ready"), patch.object(server, "ENGINE_READY_S", disabled), \
                patch.object(server.StrataEngine, "_startup_progress") as probe:
            engine = server.StrataEngine("fixture-native", ["--max-context", "8192"])
        self.addCleanup(engine.close)
        probe.assert_not_called()
        self.assertEqual(engine.max_context, 8192)

    def test_bad_utf8_then_eof_raises_instead_of_leaving_a_request_waiting(self):
        engine = self.native("eof")
        request = engine.generate([1, 2, 3], 2, {}, threading.Event())
        self.assertEqual(next(request), 101)
        with self.assertRaises(server.EngineDied):
            next(request)
        engine.pump.join(timeout=3)
        self.assertFalse(engine.pump.is_alive())
        self.assertFalse(engine.alive())

    def test_only_a_fatal_gpu_error_restarts_the_worker_on_the_next_http_request(self):
        engine = self.native("faults")
        original = engine.proc
        svc = server.Service(engine, server.ByteTokenizer(), server.ChatTemplate(server.ROOT / "serve/chat_template.jinja"))
        api = server.Server(("127.0.0.1", 0), server.make_handler(svc))
        thread = threading.Thread(target=api.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(api.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(api.shutdown)

        def request(stream=False):
            body = {"messages": [{"role": "user", "content": "回答してください"}],
                    "max_tokens": 8, "stream": stream, "chat_template_kwargs": {"enable_thinking": False}}
            connection = http.client.HTTPConnection("127.0.0.1", api.server_port, timeout=8)
            try:
                connection.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
                response = connection.getresponse()
                data = response.read()
                return response.status, data.decode() if stream else json.loads(data)
            finally:
                connection.close()

        with self.spawn("reloaded"):
            for reason in ("prompt exceeds context", "out of memory", "cannot open"):
                status, reply = request()
                self.assertEqual(status, 400, reply)
                self.assertIn(reason, reply["error"]["message"])
                self.assertTrue(svc.loaded())
                self.assertIs(engine.proc, original)
            status, reply = request()
            self.assertEqual(status, 503, reply)
            self.assertFalse(svc.loaded())
            self.assertEqual(len(self.processes), 1)
            self.assertIn("illegal memory access", engine.death_note())
            self.assertIsNotNone(original.wait(timeout=3))
            status, reply = request()
            self.assertEqual(status, 200, reply)
            self.assertEqual(reply["choices"][0]["message"]["content"], "OK")
            self.assertEqual(len(self.processes), 2)
            self.assertTrue(svc.loaded())
            self.assertIsNone(engine.last_err)
            status, events = request(stream=True)
            self.assertEqual(status, 200)  # SSE headers had already gone out.
            self.assertIn('"server_error"', events)
            self.assertTrue(events.rstrip().endswith("data: [DONE]"))
            self.assertFalse(svc.loaded())
            self.assertEqual(len(self.processes), 2)
            status, reply = request()
            self.assertEqual(status, 200, reply)
            self.assertEqual(reply["choices"][0]["message"]["content"], "OK")
            self.assertEqual(len(self.processes), 3)

    def test_canonical_fatal_exit_is_engine_death_even_before_eof(self):
        engine = self.native("fatal-exit")
        with self.assertRaisesRegex(server.EngineDied, "fatal GPU error: qsa_block_scores_tc: lost context"):
            list(engine.generate([1], 4, {}, threading.Event()))
        self.assertIn("lost context", engine.death_note())
        self.assertEqual(engine.proc.poll(), 3)
        self.assertFalse(engine.alive())

    def test_only_explicit_fatal_protocol_details_replace_the_generic_exit_code(self):
        engine = object.__new__(server.StrataEngine)
        engine.proc = Mock()
        engine.proc.wait.return_value = 1
        for detail in (None, "cannot open /private/device lost/data", "bad prompt: fatal GPU error: text"):
            engine.last_err = detail
            self.assertEqual(str(engine._unexpected_stop()), "the engine stopped unexpectedly (exit code 1)")
        engine.last_err = "fatal GPU error: qsa_select: invalid argument"
        self.assertEqual(str(engine._unexpected_stop()), engine.last_err)

    def test_session_commands_on_a_closed_pipe_report_engine_death(self):
        engine = object.__new__(server.StrataEngine)
        engine.wlock = threading.Lock()
        engine.last_err = ""
        for action in ("save", "restore"):
            for proc in (None, Mock()):
                with self.subTest(action=action, detached=proc is None):
                    engine.proc = proc
                    if proc is not None:
                        proc.stdin.flush.side_effect = ValueError("closed file")
                    with self.assertRaises(server.EngineDied):
                        engine.session_file(action, "session.bin")
                    self.assertFalse(engine.wlock.locked())
                    with self.assertRaises(ValueError):
                        engine.session_file(action, "bad\nname")

    def test_session_restore_reports_the_gpu_failure_and_releases_the_child(self):
        engine = self.native("fatal-exit")
        with self.assertRaisesRegex(server.EngineDied, "fatal GPU error: qsa_block_scores_tc: lost context"):
            engine.session_file("restore", "session.bin")
        self.assertFalse(engine.alive())
        self.assertIn("lost context", engine.death_note())
        self.assertIsNotNone(engine.proc.wait(timeout=3))

    def test_fatal_error_wakes_all_slots_and_discards_trailing_done(self):
        for failure in ("fatal GPU error: device fault", "expert upload: hipErrorIllegalAddress",
                        "level_zero backend failed with error: 20 (UR_RESULT_ERROR_DEVICE_LOST)",
                        "verify: the GPU stopped waiting for the plan for its GPU share",
                        "verify batch: timed out at layer 2"):
            with self.subTest(failure=failure):
                engine = self.native("slots:" + failure)
                engine._send("TEST")
                for lines in [engine.lines, *engine.slot_q]:
                    self.assertIsNone(lines.get(timeout=2))
                engine.pump.join(timeout=3)
                self.assertFalse(engine.pump.is_alive())
                self.assertIsNotNone(engine.proc.poll())
                self.assertIn(failure, engine.death_note())

    def test_replacement_and_valid_unicode_reach_queue_and_eof_releases_slots(self):
        engine = self.native("slots")
        self.assertEqual(engine.batch, 2)
        engine.proc.stdin.write("TEST\n")
        engine.proc.stdin.flush()
        lines = []
        while True:
            line = engine.lines.get(timeout=3)
            if line is None:
                break
            lines.append(line)
        self.assertEqual(lines[0], "T 101\n")
        self.assertEqual(lines[1], "diagnostic between tokens: \ufffd 日本語\n")
        self.assertTrue(lines[-1].startswith("DONE "))
        for slot in engine.slot_q:
            self.assertIsNone(slot.get(timeout=1))
        engine.pump.join(timeout=3)
        self.assertFalse(engine.pump.is_alive())

    def test_vision_ready_and_vector_reply_tolerate_invalid_utf8_suffixes(self):
        with self.spawn("vision"):
            vision = server.Vision({"exe": "fixture-vision", "mmproj": "fixture.gguf", "model": "fixture.gguf"})
        self.addCleanup(vision.shutdown)
        self.assertTrue(vision.alive())
        path, tokens = vision.encode(b"\x89PNG\r\n\x1a\nfixture")
        self.assertEqual(tokens, 2)
        self.assertEqual(struct.unpack("<5i4f", path.read_bytes()), (0x31455653, 2, 2, 1, 2, 1, 2, 3, 4))


class ReadyDeadline(unittest.TestCase):
    def setUp(self):
        self.now = 0.0
        self.sample = (0, 0)
        clock = patch.object(server.time, "monotonic", lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def test_log_growth_and_reads_can_each_renew_the_idle_window(self):
        deadline = server._ReadyDeadline(10, lambda: self.sample)
        self.assertEqual(deadline.wait_seconds(), 5)
        self.now, self.sample = 5, (500, 0)
        self.assertEqual(deadline.wait_seconds(), 5)
        self.now, self.sample = 10, (500, 100)
        self.assertEqual(deadline.wait_seconds(), 5)
        self.now = 15
        self.assertEqual(deadline.wait_seconds(), 5)
        self.now = 20
        self.assertEqual(deadline.wait_seconds(), 0)
        self.assertIn("10 s without loading progress", deadline.timeout_reason())

    def test_missing_counters_and_recovering_old_values_do_not_renew_the_window(self):
        self.sample = (500, 100)
        deadline = server._ReadyDeadline(10, lambda: self.sample)
        self.now, self.sample = 5, (10, None)
        self.assertEqual(deadline.wait_seconds(), 5)
        self.now, self.sample = 10, (500, 100)
        self.assertEqual(deadline.wait_seconds(), 0)

    def test_even_continuous_progress_stops_at_the_total_limit(self):
        with patch.object(server, "READY_CEILING_S", 5):
            deadline = server._ReadyDeadline(2, lambda: self.sample)
        for elapsed in range(1, 8):
            self.now, self.sample = elapsed, (elapsed, 0)
            self.assertEqual(deadline.wait_seconds(), 1)
        self.now, self.sample = 8, (8, 0)
        self.assertEqual(deadline.wait_seconds(), 0)
        self.assertIn("8 s startup limit", deadline.timeout_reason())

    def test_non_finite_timeout_keeps_default_limit(self):
        for value in ("nan", "inf", "-inf"):
            with self.subTest(value=value), patch.dict(os.environ, {"STRATA_ENGINE_READY_S": value}):
                self.assertEqual(server._timeout_env("STRATA_ENGINE_READY_S", 900), 900)


if __name__ == "__main__":
    unittest.main()
