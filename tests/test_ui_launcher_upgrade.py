"""UI-only update ownership tests; no model, production port or GPU is used."""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ui import launch


class LauncherUpgradeTests(unittest.TestCase):
    def test_explicit_intel_images_forward_only_to_selected_model(self):
        for family in launch.INTEL_PROFILES:
            for selected in (None, "gpu", "no"):
                with self.subTest(family=family, vision=selected):
                    args = argparse.Namespace(api_port=9, port=19191, model_family=family,
                                              backend="sycl", intel_profile=None, vision=selected)
                    item = launch.Launcher(args, self.source, self.work)
                    config = launch.profile_path(item.runtime, family, "sycl")
                    child = mock.Mock()
                    child.wait.return_value = 0
                    with mock.patch.object(item, "spawn", return_value=child) as spawn:
                        item.prepare_api(config)
                    arguments = spawn.call_args.args[1]
                    if selected is None:
                        self.assertNotIn("--vision", arguments)
                    else:
                        self.assertEqual(arguments[arguments.index("--vision") + 1],
                                         "no" if family == "lfm2" else selected)
                    item.save_settings()
                    # Each model configuration owns its mode; a global UI
                    # setting must not overwrite other model selections.
                    self.assertNotIn("vision", launch.read_json(item.state_dir / "settings.json"))

    def test_explicit_intel_image_change_does_not_restart_running_api(self):
        args = argparse.Namespace(api_port=9, port=19191, model_family="qwen36", backend="sycl",
                                  intel_profile=None, vision="gpu")
        item = launch.Launcher(args, self.source, self.work)
        config = launch.profile_path(item.runtime, "qwen36", "sycl")
        config.parent.mkdir(parents=True)
        retained = '{"vision_mode":"no","api_key":"retained","args":["--max-context","auto"]}'
        config.write_text(retained, encoding="utf-8")
        health = {"status":"ok", "service":"tinystrata", "model":"qwen3.6-35b-a3b", "backend":"sycl",
                  "experimental":True, "intel_profile":"b390-qwen36"}
        with mock.patch.object(launch, "port_occupied", return_value=True), \
             mock.patch.object(launch, "request_json", return_value=health), \
             mock.patch.object(item, "spawn") as spawn:
            with self.assertRaisesRegex(RuntimeError, "Stop this installation"):
                item.ensure_api()
        spawn.assert_not_called()
        self.assertEqual(config.read_text(encoding="utf-8"), retained)

    def test_intel_cpu_images_are_rejected_while_lfm_stays_text_only(self):
        for family in launch.INTEL_PROFILES:
            args = argparse.Namespace(api_port=9, port=19191, model_family=family, backend="sycl",
                                      intel_profile=None, vision="cpu")
            if family == "lfm2":
                self.assertEqual(launch.Launcher(args, self.source, self.work).vision, "no")
            else:
                with self.assertRaisesRegex(ValueError, "Intel images require"):
                    launch.Launcher(args, self.source, self.work)

    def test_generic_intel_profile_survives_settings_and_matching_api_reuse(self):
        args = argparse.Namespace(api_port=9, port=19191, model_family="tiel", backend="sycl", intel_profile="generic")
        item = launch.Launcher(args, self.source, self.work)
        item.save_settings()
        restarted = launch.Launcher(argparse.Namespace(api_port=9, port=19191, model_family=None, backend="sycl", intel_profile=None), self.source, self.work)
        self.assertEqual(restarted.intel_profile, "generic")
        health = {"status": "ok", "service": "tinystrata", "model": "tiel-coder-35b-a3b", "backend": "sycl", "experimental": True, "intel_profile": "generic"}
        with mock.patch.object(launch, "port_occupied", return_value=True), mock.patch.object(launch, "request_json", return_value=health), mock.patch.object(item, "spawn") as spawn:
            item.ensure_api()
        spawn.assert_not_called()
        self.assertEqual(item.intel_profile, "generic")
        self.assertFalse(item.selected_api_identity({**health, "intel_profile": "b390-tiel-coder"}))

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="tinystrata-ui-upgrade-")
        self.addCleanup(self.temp.cleanup)
        self.source = Path(self.temp.name) / "source"
        self.source.mkdir()
        self.work = Path(self.temp.name) / "work"
        args = argparse.Namespace(api_port=9, port=19191, model_family="clover")
        self.launcher = launch.Launcher(args, self.source, self.work)


    def test_tiel_family_alias_has_independent_model_and_config(self):
        for selected in ("tiel", "tiel-coder"):
            args = argparse.Namespace(api_port=9, port=19191, model_family=selected)
            launcher = launch.Launcher(args, self.source, self.work)
            self.assertEqual(launcher.family, "tiel")
            self.assertEqual(launch.PROFILES[launcher.family], ("tiel-coder-35b-a3b", "config-tiel-coder.json"))
            launcher.save_settings()
            self.assertEqual(launch.read_json(launcher.state_dir / "settings.json")["model_family"], "tiel")

    def test_qwen4_cli_standalone_profile_passes_vision_choice_and_records_its_own_process(self):
        self.launcher.save_settings()  # Existing profile saves its own API port.
        for selected in ("qwen4", "qwen4-35b-a3b"):
            for mode in (None, "gpu", "cpu", "no"):
                with self.subTest(selected=selected, vision=mode):
                    args = argparse.Namespace(api_port=None, port=19191, model_family=selected,
                                              backend="cuda", vision=mode)
                    item = launch.Launcher(args, self.source, self.work)
                    config = launch.profile_path(item.runtime, item.family, item.backend)
                    self.assertEqual(item.family, "qwen4")
                    self.assertEqual(item.api_port, 18087)
                    self.assertEqual(config.name, "config-qwen4.json")
                    child = mock.Mock()
                    child.wait.return_value = 0
                    with mock.patch.object(item, "spawn", return_value=child) as spawn:
                        item.prepare_api(config)
                    arguments = spawn.call_args.args[1]
                    self.assertEqual(arguments[arguments.index("--port") + 1], "18087")
                    if mode is None:
                        self.assertNotIn("--vision", arguments)
                    else:
                        self.assertEqual(arguments[arguments.index("--vision") + 1], mode)
        for name in ("requirements.txt", "run.py"):
            (self.source / name).write_text("fixture", encoding="utf-8")
        with mock.patch.object(launch, "process_started", return_value="created"):
            item.save_api_process(argparse.Namespace(pid=123), config)
        state = launch.read_json(item.runtime / "server-state-qwen4.json")
        self.assertEqual((state["port"], state["config"]), (18087, str(config)))
        self.assertFalse((item.runtime / "server-state.json").exists())

    def test_qwen4_can_follow_an_explicit_or_saved_shared_api(self):
        for backend in ("cuda", "hip"):
            with self.subTest(backend=backend):
                args = argparse.Namespace(api_port=18080, port=19191, model_family="qwen4", backend=backend)
                item = launch.Launcher(args, self.source, self.work)
                item.save_settings()
                restarted = launch.Launcher(argparse.Namespace(api_port=None, port=19191, model_family=None,
                                                                backend=backend), self.source, self.work)
                self.assertEqual((restarted.family, restarted.api_port), ("qwen4", 18080))
                health = {"status": "ok", "service": "tinystrata", "model": "qwen4-35b-a3b", "backend": backend}
                with mock.patch.object(launch, "port_occupied", return_value=True), \
                     mock.patch.object(launch, "request_json", return_value=health), \
                     mock.patch.object(restarted, "spawn") as spawn:
                    restarted.ensure_api(no_start=True)
                spawn.assert_not_called()

    def test_qwen4_intel_uses_dedicated_bootstrap_and_only_follows_its_api(self):
        args = argparse.Namespace(api_port=18085, port=3005, model_family="qwen4", backend="sycl")
        item = launch.Launcher(args, self.source, self.work)
        self.assertEqual(item.intel_profile, "b390-qwen4")
        self.assertEqual(launch.profile_path(item.runtime, item.family, item.backend).name, "config-qwen4-sycl.json")
        health = {"status": "ok", "service": "tinystrata", "model": "qwen4-35b-a3b", "backend": "sycl",
                  "intel_profile": "b390-qwen4", "experimental": True}
        self.assertTrue(item.selected_api_identity(health))
        self.assertFalse(item.selected_api_identity({**health, "intel_profile": "generic"}))
        self.assertFalse(item.selected_api_identity({**health, "backend": "cuda"}))
        with self.assertRaises(ValueError):
            launch.Launcher(argparse.Namespace(**{**vars(args), "intel_profile": "generic"}), self.source, self.work)

    def test_existing_tiel_api_is_followed_by_model_identity(self):
        health = {"status": "ok", "service": "strata", "model": "tiel-coder-35b-a3b", "loaded": True}
        with mock.patch.object(launch, "port_occupied", return_value=True), \
             mock.patch.object(launch, "request_json", return_value=health), \
             mock.patch.object(self.launcher, "spawn") as spawn:
            self.launcher.ensure_api()
        self.assertEqual(self.launcher.family, "tiel")
        spawn.assert_not_called()

    def test_tiel_process_state_is_separate_from_qwen(self):
        self.launcher.family = "tiel"
        (self.source / "requirements.txt").write_text("fixture requirements", encoding="utf-8")
        (self.source / "run.py").write_text("# fixture launcher", encoding="utf-8")
        config = self.launcher.runtime / ".tinystrata" / "config-tiel-coder.json"
        with mock.patch.object(launch, "process_started", return_value="created"):
            self.launcher.save_api_process(argparse.Namespace(pid=123), config)
        state = launch.read_json(self.launcher.runtime / "server-state-tiel-coder.json")
        self.assertEqual(state["config"], str(config))
        self.assertEqual(state["api_source_fingerprint"], launch.api_source_fingerprint(self.source))
        self.assertFalse((self.launcher.runtime / "server-state.json").exists())

    def test_desktop_intel_state_preserves_separate_profile_and_source_receipt(self):
        args = argparse.Namespace(api_port=18085, port=3005, model_family="tiel", backend="sycl")
        item = launch.Launcher(args, self.source, self.work)
        for name in ("requirements.txt", "run.py", "serve/server.py", "serve/chat.jinja"):
            path = self.source / name
            path.parent.mkdir(exist_ok=True)
            path.write_text(name, encoding="utf-8")
        before = launch.api_source_fingerprint(self.source)
        config = launch.profile_path(item.runtime, "tiel", "sycl")
        with mock.patch.object(launch, "process_started", return_value="created"):
            item.save_api_process(argparse.Namespace(pid=123), config)
        state = launch.read_json(item.runtime / "server-state-tiel-coder-sycl.json")
        self.assertEqual(state["config"], str(config))
        self.assertEqual(state["api_source_fingerprint"], before)
        self.assertFalse((item.runtime / "server-state-tiel-coder.json").exists())
        (self.source / "serve/chat.jinja").write_text("changed template", encoding="utf-8")
        self.assertNotEqual(launch.api_source_fingerprint(self.source), before)

    def test_owned_current_backend_reused_without_process_action(self):
        with mock.patch.object(self.launcher, "existing_ui", return_value={"pid": 42}), \
             mock.patch.object(self.launcher, "current_ui", return_value=True), \
             mock.patch.object(launch, "stop_owned_ui") as stop, \
             mock.patch.object(self.launcher, "spawn") as spawn:
            self.launcher.ensure_ui()
        stop.assert_not_called()
        spawn.assert_not_called()

    def test_missing_or_changed_process_record_never_stops_process(self):
        for state in (None, [], {"pid": 12, "command": []}, {"pid": True, "command": []}):
            if state is not None:
                self.launcher.write_state("ui-process.json", state)
            with mock.patch.object(launch, "stop_owned_ui") as stop, self.assertRaises(RuntimeError):
                self.launcher.restart_previous_ui({"pid": 42})
            stop.assert_not_called()

    def test_other_python_script_cannot_be_restarted(self):
        command = [str(self.launcher.python), "-B", str(self.source / "serve" / "server.py"),
                   "--port", str(self.launcher.port), "--api-port", "9"]
        self.launcher.write_state("ui-process.json", {"pid": 42, "command": command})
        with mock.patch.object(launch, "stop_owned_ui") as stop, self.assertRaises(RuntimeError):
            self.launcher.restart_previous_ui({"pid": 42})
        stop.assert_not_called()

    def test_backend_match_requires_correct_source_data_and_private_python(self):
        valid = {"backend_revision": "revision", "source_dir": str(self.source),
                 "data_dir": str(self.launcher.state_dir), "python_executable": str(self.launcher.python)}
        with mock.patch.object(launch, "backend_revision", return_value="revision"):
            self.assertTrue(self.launcher.current_ui(valid))
            for field in valid:
                invalid = {**valid, field: "different"}
                self.assertFalse(self.launcher.current_ui(invalid))
            legacy = {key: value for key, value in valid.items() if key != "python_executable"}
            self.assertFalse(self.launcher.current_ui(legacy))
            for value in (None, 42, []):
                self.assertFalse(self.launcher.current_ui({**valid, "python_executable": value}))

    def test_incomplete_source_update_preserves_old_ui(self):
        with mock.patch.object(self.launcher, "existing_ui", return_value={"pid": 42}), \
             mock.patch.object(self.launcher, "current_ui", return_value=False), \
             mock.patch.object(self.launcher, "restart_previous_ui") as restart, \
             self.assertRaises(OSError):
            self.launcher.ensure_ui()
        restart.assert_not_called()

    def make_fake_python(self):
        self.launcher.python.parent.mkdir(parents=True, exist_ok=True)
        self.launcher.python.write_bytes(b"test-only; never executed")

    def test_spawn_log_failure_stops_only_new_child_and_preserves_record(self):
        self.make_fake_python()
        self.launcher.write_state("api-process.json", {"pid": 12, "command": ["previous"]})
        record = self.launcher.state_dir / "api-process.json"
        previous = record.read_bytes()
        child = mock.Mock(pid=42)
        child.poll.return_value = None
        with mock.patch.object(launch.subprocess, "Popen", return_value=child), \
             mock.patch.object(self.launcher, "log", side_effect=OSError("log disk full")), \
             mock.patch.object(self.launcher, "write_state") as write, \
             self.assertRaisesRegex(OSError, "log disk full"):
            self.launcher.spawn(None, ["-m", "serve.server"], "api")
        child.terminate.assert_called_once_with()
        child.wait.assert_called_once_with(timeout=5)
        child.kill.assert_not_called()
        write.assert_not_called()
        self.assertEqual(record.read_bytes(), previous)

    def test_spawn_state_failure_stops_new_child_and_keeps_previous_record(self):
        self.make_fake_python()
        self.launcher.write_state("ui-process.json", {"pid": 12, "command": ["previous"]})
        record = self.launcher.state_dir / "ui-process.json"
        previous = record.read_bytes()
        child = mock.Mock(pid=42)
        child.poll.return_value = None
        with mock.patch.object(launch.subprocess, "Popen", return_value=child), \
             mock.patch.object(launch, "process_started", return_value="new-child-created"), \
             mock.patch.object(self.launcher, "log"), \
             mock.patch.object(self.launcher, "write_state", side_effect=OSError("state denied")), \
             self.assertRaisesRegex(OSError, "state denied"):
            self.launcher.spawn(None, ["ui.py"], "ui")
        child.terminate.assert_called_once_with()
        child.wait.assert_called_once_with(timeout=5)
        self.assertEqual(record.read_bytes(), previous)

    def test_spawn_publication_failure_escalates_only_the_owned_handle(self):
        self.make_fake_python()
        child = mock.Mock(pid=42)
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired("owned child", 5), 0]
        with mock.patch.object(launch.subprocess, "Popen", return_value=child), \
             mock.patch.object(self.launcher, "log", side_effect=OSError("log failed")), \
             self.assertRaisesRegex(OSError, "log failed"):
            self.launcher.spawn(None, [], "api")
        child.terminate.assert_called_once_with()
        child.kill.assert_called_once_with()
        self.assertEqual(child.wait.call_count, 2)

    def test_popen_failure_never_publishes_replacement_state(self):
        self.make_fake_python()
        with mock.patch.object(launch.subprocess, "Popen", side_effect=OSError("cannot spawn")), \
             mock.patch.object(self.launcher, "write_state") as write, \
             self.assertRaisesRegex(OSError, "cannot spawn"):
            self.launcher.spawn(None, [], "api")
        write.assert_not_called()

    def test_replacement_import_failure_keeps_old_ui_running(self):
        self.make_fake_python()
        with mock.patch.object(self.launcher, "existing_ui", return_value={"pid": 42}), \
             mock.patch.object(self.launcher, "current_ui", return_value=False), \
             mock.patch.object(launch, "backend_revision", return_value="new"), \
             mock.patch.object(launch.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "", "SyntaxError: fixture")), \
             mock.patch.object(self.launcher, "restart_previous_ui") as restart, \
             mock.patch.object(self.launcher, "spawn") as spawn, \
             self.assertRaisesRegex(RuntimeError, "previous UI was left running"):
            self.launcher.ensure_ui()
        restart.assert_not_called()
        spawn.assert_not_called()

    def test_replacement_import_timeout_keeps_old_ui_running(self):
        self.make_fake_python()
        with mock.patch.object(self.launcher, "existing_ui", return_value={"pid": 42}), \
             mock.patch.object(self.launcher, "current_ui", return_value=False), \
             mock.patch.object(launch, "backend_revision", return_value="new"), \
             mock.patch.object(launch.subprocess, "run", side_effect=subprocess.TimeoutExpired("import fixture", 30)), \
             mock.patch.object(self.launcher, "restart_previous_ui") as restart, \
             self.assertRaisesRegex(RuntimeError, "previous UI was left running"):
            self.launcher.ensure_ui()
        restart.assert_not_called()

    def test_replacement_import_uses_installed_python_without_starting_server(self):
        self.make_fake_python()
        with mock.patch.object(launch.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "", "")) as run:
            self.launcher.validate_ui_backend()
        command = run.call_args.args[0]
        self.assertEqual(command[:4], [str(self.launcher.python), "-I", "-B", "-c"])
        self.assertIn("import_module('ui.server')", command[4])
        self.assertNotIn("serve_forever", command[4])
        self.assertEqual(command[5], str(self.source))
        self.assertEqual(run.call_args.kwargs["timeout"], 30)

    def test_replacement_import_passes_before_previous_ui_stops(self):
        order = []
        with mock.patch.object(self.launcher, "existing_ui", return_value={"pid": 42}), \
             mock.patch.object(self.launcher, "current_ui", return_value=False), \
             mock.patch.object(launch, "backend_revision", return_value="new"), \
             mock.patch.object(self.launcher, "validate_ui_backend", side_effect=lambda: order.append("validated")), \
             mock.patch.object(self.launcher, "restart_previous_ui", side_effect=lambda health: order.append("stopped")), \
             mock.patch.object(self.launcher, "spawn", side_effect=RuntimeError("end mocked path")), \
             self.assertRaisesRegex(RuntimeError, "end mocked path"):
            self.launcher.ensure_ui()
        self.assertEqual(order, ["validated", "stopped"])

    def test_process_match_requires_image_command_parent_and_listener(self):
        command = [sys.executable, "-B", str(self.source / "ui" / "server.py")]
        metadata = {"executable": sys.executable, "command": subprocess.list2cmdline(command),
                    "parent": 44, "owners": [42]}
        self.assertTrue(launch.matching_ui_process(metadata, 42, command, 44))
        for field, value in (("executable", str(self.source / "unknown.exe")), ("command", "other"),
                             ("parent", 99), ("owners", [99]), ("owners", [42, 99])):
            self.assertFalse(launch.matching_ui_process({**metadata, field: value}, 42, command, 44))

    @unittest.skipUnless(os.name == "nt", "Windows venv command-line integration")
    def test_venv_redirector_may_rewrite_only_the_verified_interpreter_argument(self):
        command = [sys.executable, "-B", str(self.source / "日本語 UI" / "server.py"),
                   "--port", "19191", "--api-port", "19192", "--data-dir", str(self.work)]
        base = sys._base_executable
        rewritten = '"' + base + '" ' + subprocess.list2cmdline(command[1:])
        metadata = {"executable": base, "command": rewritten, "parent": 44, "owners": [42]}
        self.assertTrue(launch.matching_ui_process(metadata, 42, command, 44))
        self.assertFalse(launch.matching_ui_process({**metadata, "parent": 99}, 42, command, 44))
        self.assertFalse(launch.matching_ui_process({**metadata, "command": rewritten.replace("19192", "19193")},
                                                  42, command, 44))
        self.assertFalse(launch.matching_ui_process({**metadata, "command": rewritten.replace("server.py", "other.py")},
                                                  42, command, 44))

    @unittest.skipUnless(os.name == "nt", "Windows physical interpreter image integration")
    def test_store_alias_uses_loaded_image_without_accepting_another_python_file(self):
        import psutil
        image = psutil.Process(os.getpid()).exe()
        command = [sys.executable, "-B", str(self.source / "ui/server.py")]
        actual = [image, *command[1:]]
        metadata = {"executable": image, "command": subprocess.list2cmdline(actual), "parent": 44, "owners": [42]}
        with mock.patch.object(sys, "_base_executable", str(self.source / "app-alias/python.exe")):
            self.assertTrue(launch.matching_ui_process(metadata, 42, command, 44))
            unrelated = self.source / "python.exe"
            unrelated.write_bytes(b"not the loaded interpreter")
            self.assertFalse(launch.matching_ui_process({**metadata, "executable": str(unrelated)}, 42, command, 44))

    def test_ready_ui_ownership_failure_is_not_replaced_by_a_timeout(self):
        child = mock.Mock(pid=42)
        child.poll.return_value = None
        with mock.patch.object(self.launcher, "existing_ui", side_effect=[None, {"pid": 43}]), \
             mock.patch.object(self.launcher, "spawn", return_value=child), \
             mock.patch.object(self.launcher, "current_ui", return_value=True), \
             mock.patch.object(launch, "windows_ui_metadata", return_value={}), \
             mock.patch.object(launch, "matching_ui_process", return_value=False), \
             mock.patch.object(launch.time, "sleep") as sleep, \
             self.assertRaisesRegex(RuntimeError, "listener did not match"):
            self.launcher.ensure_ui()
        sleep.assert_not_called()

    def test_ready_ui_record_error_is_not_replaced_by_a_timeout(self):
        child = mock.Mock(pid=42)
        child.poll.return_value = None
        with mock.patch.object(self.launcher, "existing_ui", side_effect=[None, {"pid": 42}]), \
             mock.patch.object(self.launcher, "spawn", return_value=child), \
             mock.patch.object(self.launcher, "current_ui", return_value=True), \
             mock.patch.object(launch, "windows_ui_metadata", return_value={}), \
             mock.patch.object(launch, "matching_ui_process", return_value=True), \
             mock.patch.object(launch, "process_started", return_value="created"), \
             mock.patch.object(self.launcher, "write_state", side_effect=PermissionError("state.json denied")), \
             self.assertRaisesRegex(RuntimeError, "ready, but its process record could not be saved.*state.json denied"):
            self.launcher.ensure_ui()

    def test_started_wrong_backend_reports_the_mismatched_identity(self):
        child = mock.Mock(pid=42)
        child.poll.return_value = None
        health = {"pid": 42, "backend_revision": "old", "source_dir": str(self.source),
                  "data_dir": str(self.launcher.state_dir), "python_executable": str(self.launcher.python)}
        with mock.patch.object(self.launcher, "existing_ui", side_effect=[None, health]), \
             mock.patch.object(self.launcher, "spawn", return_value=child), \
             mock.patch.object(launch, "backend_revision", return_value="new"), \
             mock.patch.object(self.launcher, "write_state") as publish, \
             self.assertRaisesRegex(RuntimeError, "different installation or backend.*backend revision"):
            self.launcher.ensure_ui()
        publish.assert_not_called()

    def test_live_startup_failure_preserves_attempt_traceback_and_exit_code(self):
        ui = self.source / "ui"
        ui.mkdir()
        (ui / "server.py").write_text("raise RuntimeError('今回の起動に失敗しました')\n", encoding="utf-8")
        self.launcher.python = Path(sys.executable).resolve()
        error_log = self.launcher.state_dir / "ui.stderr.log"
        error_log.write_text("PREVIOUS ATTEMPT: unrelated old error\n", encoding="utf-8")
        with mock.patch.object(self.launcher, "existing_ui", return_value=None), \
             self.assertRaisesRegex(RuntimeError, "exit code 1") as raised:
            self.launcher.ensure_ui()
        self.assertIn("今回の起動に失敗しました", str(raised.exception))
        self.assertNotIn("unrelated old error", str(raised.exception))
        self.assertIn("unrelated old error", error_log.read_text(encoding="utf-8"))
        self.assertEqual(self.launcher.ui_process.wait(timeout=3), 1)

    def test_ui_failure_keeps_verified_api_selection_for_desktop_retry(self):
        (self.source / "ui/web").mkdir(parents=True)
        (self.source / "ui/server.py").write_text("# fixture\n", encoding="utf-8")
        (self.source / "ui/web/index.html").write_text("fixture", encoding="utf-8")
        args = ["launch.py", "--source-dir", str(self.source), "--work-dir", str(self.work),
                "--api-port", "19192", "--port", "19193", "--no-browser"]
        def follow_api(instance, no_start):
            instance.family = "gemma4"
        with mock.patch.object(sys, "argv", args), \
             mock.patch.object(launch.Launcher, "existing_ui", return_value=None), \
             mock.patch.object(launch.Launcher, "ensure_api", autospec=True, side_effect=follow_api), \
             mock.patch.object(launch.Launcher, "ensure_ui", side_effect=RuntimeError("UI import failed")), \
             mock.patch.object(launch.webbrowser, "open") as browser, \
             mock.patch("builtins.print"):
            self.assertEqual(launch.main(), 1)
        settings = launch.read_json(self.launcher.state_dir / "settings.json")
        self.assertEqual((settings["model_family"], settings["api_port"], settings["port"]),
                         ("gemma4", 19192, 19193))
        browser.assert_not_called()

    def test_cold_desktop_opens_wait_page_before_checking_api(self):
        item = self.launcher
        args = argparse.Namespace(no_browser=False, startup_retry=False)
        events = []

        def record_browser(url):
            state = launch.read_json(item.state_dir / "startup.json")
            self.assertEqual(state["phase"], "starting")
            self.assertEqual((state["port"], state["api_port"], state["pid"]), (item.port, item.api_port, os.getpid()))
            events.append(url)
            return True

        with mock.patch.object(item, "existing_ui"), \
             mock.patch.object(item, "ensure_ui", side_effect=lambda: events.append("ui")), \
             mock.patch.object(item, "ensure_api", side_effect=lambda _: events.append("api")), \
             mock.patch.object(item, "save_settings", side_effect=lambda: events.append("settings")), \
             mock.patch.object(launch, "port_occupied", return_value=False), \
             mock.patch.object(launch.webbrowser, "open", side_effect=record_browser):
            self.assertEqual(item.start(args, mode="portable"), 0)
        self.assertEqual(events, ["ui", f"{item.url}/startup", "api", "settings"])
        self.assertEqual(launch.read_json(item.state_dir / "startup.json")["phase"], "ready")

    def test_warm_desktop_opens_chat_without_wait_page(self):
        item = self.launcher
        args = argparse.Namespace(no_browser=False, startup_retry=False)
        with mock.patch.object(item, "existing_ui"), mock.patch.object(item, "ensure_ui"), \
             mock.patch.object(item, "ensure_api"), mock.patch.object(item, "save_settings"), \
             mock.patch.object(launch, "port_occupied", return_value=True), \
             mock.patch.object(launch.webbrowser, "open") as browser:
            self.assertEqual(item.start(args, mode="source"), 0)
        browser.assert_called_once_with(item.url)
        self.assertFalse((item.state_dir / "startup.json").exists())

    def test_browser_reports_failure_and_retry_reuses_the_same_tab(self):
        item = self.launcher
        args = argparse.Namespace(no_browser=False, startup_retry=False, model_family="clover", vision="gpu")
        with mock.patch.object(item, "existing_ui"), mock.patch.object(item, "ensure_ui"), \
             mock.patch.object(item, "ensure_api", side_effect=RuntimeError("private diagnostic")), \
             mock.patch.object(launch, "port_occupied", return_value=False), \
             mock.patch.object(launch.webbrowser, "open", return_value=True) as browser:
            self.assertEqual(item.start(args, mode="source"), 0)
        state = launch.read_json(item.state_dir / "startup.json")
        self.assertEqual(state["phase"], "failed")
        self.assertEqual(state["reason"], "api")
        self.assertEqual(state["retry"], {"mode": "source", "family": "clover", "vision": "gpu"})
        self.assertNotIn("private diagnostic", json.dumps(state))
        browser.assert_called_once_with(f"{item.url}/startup")

        args.no_browser = args.startup_retry = True
        with mock.patch.object(item, "existing_ui"), mock.patch.object(item, "ensure_ui"), \
             mock.patch.object(item, "ensure_api"), mock.patch.object(item, "save_settings"), \
             mock.patch.object(launch.webbrowser, "open") as browser:
            self.assertEqual(item.start(args, mode="source"), 0)
        browser.assert_not_called()
        self.assertEqual(launch.read_json(item.state_dir / "startup.json")["phase"], "ready")

    def test_only_eager_api_start_publishes_model_loading(self):
        item = self.launcher
        config = launch.profile_path(item.runtime, item.family, item.backend)
        config.parent.mkdir(parents=True)
        health = {"status": "ok", "service": "tinystrata", "model": "clover-35b-a3b-preview", "loaded": False}
        child = mock.Mock(pid=42)
        child.poll.return_value = None
        for settings, phase in [({}, "loading"), ({"model_bootstrap": True}, "starting"), ({"lazy_load": True}, "starting")]:
            with self.subTest(settings=settings):
                config.write_text(json.dumps(settings), encoding="utf-8")
                item._startup_deadline = time.time() + 300
                item._startup_api = item._startup_api_identity = None
                with mock.patch.object(item, "prepare_api"), mock.patch.object(item, "spawn", return_value=child), \
                     mock.patch.object(item, "save_api_process"), \
                     mock.patch.object(item, "publish_startup") as publish, \
                     mock.patch.object(launch, "process_started", return_value="test-started"), \
                     mock.patch.object(launch, "port_occupied", return_value=False), \
                     mock.patch.object(launch, "request_json", return_value=health):
                    item.ensure_api()
                    publish.assert_called_once_with(phase)

    @unittest.skipUnless(os.name == "nt", "Windows startup process identity")
    def test_reattaches_after_launcher_exits_before_api_listens(self):
        item = self.launcher
        item.write_state("startup.json", {"phase": "loading", "port": item.port, "api_port": item.api_port,
                                          "api_pid": 42, "api_started": "start-of-original-api"})
        health = {"status": "ok", "service": "tinystrata", "model": "clover-35b-a3b-preview", "loaded": True}
        with mock.patch.object(launch, "process_started", return_value="start-of-original-api") as started, \
             mock.patch.object(launch, "port_occupied", return_value=False), \
             mock.patch.object(launch, "request_json", return_value=health), \
             mock.patch.object(item, "spawn") as spawn:
            item.recover_startup_api()
            item.ensure_api()
        spawn.assert_not_called()
        self.assertTrue(all(call == mock.call(42) for call in started.call_args_list))

    def test_health_reports_frozen_startup_revision(self):
        from ui import server
        with mock.patch.object(server, "backend_revision", return_value="startup-revision"):
            instance = server.UIServer(0, 9, self.work / "http-state")
        thread = threading.Thread(target=instance.serve_forever, kwargs={"poll_interval": .05}, daemon=True)
        thread.start()
        try:
            with mock.patch.object(server, "backend_revision", side_effect=AssertionError("Must not hash edited files during health")), \
                 mock.patch.object(server.Handler, "log_message"):
                health = launch.request_json(instance.server_port, "/local-ui-health")
            self.assertEqual(health["backend_revision"], "startup-revision")
            self.assertEqual(Path(health["source_dir"]), ROOT)
            self.assertEqual(Path(health["data_dir"]), self.work / "http-state")
            self.assertEqual(Path(health["python_executable"]), Path(sys.executable).resolve())
        finally:
            instance.shutdown()
            thread.join(3)
            instance.server_close()

    @unittest.skipUnless(os.name == "nt", "Windows process ownership integration")
    def test_real_temporary_legacy_ui_upgrade_and_reuse(self):
        ui = self.source / "ui"
        ui.mkdir()
        for name in launch.UI_BACKEND_FILES:
            shutil.copy2(ROOT / "ui" / name, ui / name)
        support = self.source / "serve"
        support.mkdir()
        for name in ("__init__.py", "winjob.py"):
            shutil.copy2(ROOT / "serve" / name, support / name)
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.launcher.port = probe.getsockname()[1]
        self.assertNotIn(self.launcher.port, (3000, 8080, 18080))
        self.launcher.python = Path(sys.executable).resolve()
        script = ui / "server.py"
        new_source = script.read_bytes()
        # This process is the old backend already in memory. Replacing its file
        # below models an installer update without touching a real installation.
        script.write_text('''import argparse, json, os
from http.server import BaseHTTPRequestHandler, HTTPServer
p=argparse.ArgumentParser(); p.add_argument('--port',type=int); p.add_argument('--api-port',type=int); a=p.parse_args()
class H(BaseHTTPRequestHandler):
 def log_message(self,*args): pass
 def do_GET(self):
  data=json.dumps({'app':'tinystrata-ui','pid':os.getpid(),'api_port':a.api_port}).encode()
  self.send_response(200); self.send_header('Content-Length',str(len(data))); self.end_headers(); self.wfile.write(data)
class S(HTTPServer):
 allow_reuse_address=False
S(('127.0.0.1',a.port),H).serve_forever()
''', encoding="utf-8")
        command = [str(self.launcher.python), "-B", str(script), "--port", str(self.launcher.port), "--api-port", "9"]
        child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        new_health = None
        try:
            deadline = time.monotonic() + 10
            last_error = None
            while time.monotonic() < deadline:
                try:
                    health = self.launcher.existing_ui()
                    if health and type(health.get("pid")) is int:
                        break
                except RuntimeError as error:
                    last_error = str(error)
                if child.poll() is not None:
                    self.fail(f"Temporary UI exited: {child.stderr.read().decode(errors='replace')}")
                time.sleep(.05)
            else:
                self.fail(f"Temporary legacy UI did not start: {last_error}")
            self.launcher.write_state("ui-process.json", {"pid": child.pid, "command": command})
            script.write_bytes(new_source)
            with mock.patch.object(launch.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, '{"owners":[]}', "")):
                with self.assertRaises(RuntimeError):
                    launch.stop_owned_ui(health["pid"], command, None, self.launcher.port, launcher_pid=child.pid)
            self.assertIsNone(child.poll(), "An unverified listener must remain running")
            metadata = launch.windows_ui_metadata(health["pid"], self.launcher.port)
            self.assertTrue(launch.matching_ui_process(metadata, health["pid"], command, child.pid),
                            json.dumps({"metadata": metadata, "expected": command, "base": sys._base_executable}))
            self.launcher.ensure_ui()
            new_health = self.launcher.existing_ui()
            self.assertNotEqual(new_health["pid"], child.pid)
            self.assertTrue(self.launcher.current_ui(new_health))
            self.assertEqual(child.wait(timeout=5), 0)
            self.assertEqual(Path(new_health["data_dir"]), self.launcher.state_dir)
            saved = launch.read_json(self.launcher.state_dir / "ui-process.json")
            self.assertEqual(saved["pid"], new_health["pid"])
            self.assertTrue(saved["started"])
            self.launcher.ensure_ui()
            self.assertEqual(self.launcher.existing_ui()["pid"], new_health["pid"])
        finally:
            if child.poll() is None:
                child.terminate()
                child.wait(timeout=5)
            child.stderr.close()
            if new_health is not None:
                saved = launch.read_json(self.launcher.state_dir / "ui-process.json")
                launch.stop_owned_ui(saved["pid"], saved["command"], saved["started"], self.launcher.port)
                self.launcher.ui_process.wait(timeout=5)


if __name__ == "__main__":
    unittest.main()
