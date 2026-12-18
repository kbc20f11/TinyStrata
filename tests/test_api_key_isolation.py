"""Exercise both product entry points without loading a GPU or touching real credentials."""
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest import mock

import run
from serve import mcp, server


ROOT = Path(__file__).resolve().parents[1]


class ApiKeys(unittest.TestCase):
    def start(self, *, upstream="foreign", dedicated=None, saved=None, cli=None, invalid=False):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "config.json"
        cfg = {} if saved is None else {"api_key": saved}
        path.write_text(json.dumps(cfg), encoding="utf-8")
        env = {k: v for k, v in os.environ.items() if k.upper() not in ("STRATA_API_KEY", "TINYSTRATA_API_KEY")}
        env["STRATA_API_KEY"] = upstream
        if dedicated is not None:
            env["TINYSTRATA_API_KEY"] = dedicated
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        cmd = [sys.executable, "-B", "-m", "serve.server", "--config", str(path), "--port", str(self.port)]
        if cli is not None:
            cmd.append("--api-key=" + cli)
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

        def stop():
            if proc.poll() is None:
                proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
            proc.stderr.close()
        self.addCleanup(stop)
        if invalid:
            self.assertEqual(proc.wait(timeout=12), 2)
            return
        limit = time.monotonic() + 12
        while proc.poll() is None and time.monotonic() < limit:
            try:
                status, health = self.request("/health")
                self.assertEqual(status, 200)
                self.assertEqual(health["api_key"], bool(cli or dedicated or saved))
                self.assertEqual(json.loads(path.read_text(encoding="utf-8")), cfg)
                return
            except OSError:
                time.sleep(.04)
        self.fail("isolated API failed to start")

    def request(self, path="/v1/models", key=None, *, bearer=False):
        con = http.client.HTTPConnection("127.0.0.1", self.port, timeout=.25 if path == "/health" else 3)
        try:
            headers = {}
            if key:
                if bearer:
                    headers["Authorization"] = "Bearer " + key
                else:
                    headers["x-api-key"] = key
            con.request("GET", path, headers=headers)
            resp = con.getresponse()
            return resp.status, json.loads(resp.read())
        finally:
            con.close()

    def test_strata_key_does_not_enable_auth(self):
        self.start()
        self.assertEqual(self.request()[0], 200)

    def test_blank_strata_key_does_not_block_startup(self):
        self.start(upstream="  ")
        self.assertEqual(self.request()[0], 200)

    def test_saved_keys_beat_foreign_key(self):
        self.start(saved=["saved-a", "saved-b"])
        self.assertEqual(self.request()[0], 401)
        self.assertEqual(self.request(key="foreign")[0], 401)
        self.assertEqual(self.request(key="saved-a")[0], 200)
        self.assertEqual(self.request(key="saved-b", bearer=True)[0], 200)

    def test_dedicated_env_has_precedence_over_saved(self):
        self.start(dedicated="dedicated, additional", saved="saved")
        for key in (None, "foreign", "saved"):
            self.assertEqual(self.request(key=key)[0], 401)
        self.assertEqual(self.request(key="dedicated", bearer=True)[0], 200)
        self.assertEqual(self.request(key="additional")[0], 200)

    def test_cli_has_precedence(self):
        self.start(dedicated="dedicated", saved="saved", cli="explicit")
        for key in (None, "foreign", "dedicated", "saved"):
            self.assertEqual(self.request(key=key)[0], 401)
        self.assertEqual(self.request(key="explicit")[0], 200)

    def test_blank_environment_key_cannot_silently_disable_auth(self):
        self.start(dedicated="   ", invalid=True)

    def test_blank_cli_cannot_silently_disable_auth(self):
        self.start(cli="", saved="saved", invalid=True)

    def test_launcher_rejects_blank_cli_before_saving(self):
        with mock.patch.object(run, "prepare") as prepare, mock.patch("sys.stderr"), \
                mock.patch.object(sys, "argv", ["run.py", "--configure-only", "--api-key= , "]):
            with self.assertRaises(SystemExit) as error:
                run.main()
            self.assertEqual(error.exception.code, 2)
            prepare.assert_not_called()

    def test_launcher_passes_explicit_key_only_through_saved_config(self):
        with mock.patch.dict(os.environ, {"TINYSTRATA_API_KEY": "dedicated"}), \
                mock.patch.object(sys, "argv", ["run.py", "--api-key=explicit"]), \
                mock.patch("serve.install_guard.assert_installation_ready"), \
                mock.patch.object(run.importlib.util, "find_spec", return_value=object()), \
                mock.patch.object(run, "prepare", return_value=({}, "config.json")) as prepare, \
                mock.patch.object(subprocess, "call", return_value=0) as call:
            self.assertEqual(run.main(), 0)
            self.assertEqual(prepare.call_args.args[0].api_key, "explicit")
            self.assertNotIn("TINYSTRATA_API_KEY", call.call_args.kwargs["env"])
            self.assertNotIn("explicit", str(call.call_args.args[0]))
            self.assertEqual(os.environ["TINYSTRATA_API_KEY"], "dedicated")

    def test_launcher_forwards_fit_max_tokens_only_when_requested(self):
        for options in ([], ["--fit-max-tokens"]):
            with self.subTest(options=options), \
                    mock.patch.object(sys, "argv", ["run.py", "--api-key=explicit", *options]), \
                    mock.patch("serve.install_guard.assert_installation_ready"), \
                    mock.patch.object(run.importlib.util, "find_spec", return_value=object()), \
                    mock.patch.object(run, "prepare", return_value=({"port": 18087}, "config.json")), \
                    mock.patch.object(subprocess, "call", return_value=0) as call:
                self.assertEqual(run.main(), 0)
                command = call.call_args.args[0]
                self.assertEqual(command[command.index("-m") + 1], "serve.server")
                self.assertEqual(command.count("--fit-max-tokens"), len(options))
                self.assertNotIn("explicit", str(command))

    def test_external_listener_cannot_silently_lose_existing_authentication(self):
        with mock.patch.dict(os.environ, {"STRATA_API_KEY": "foreign"}, clear=False), \
                mock.patch.object(sys, "argv", ["serve.server", "--host", "0.0.0.0"]), \
                mock.patch("sys.stderr"), mock.patch.object(server, "Server") as listener:
            os.environ.pop("TINYSTRATA_API_KEY", None)
            with self.assertRaises(SystemExit) as error:
                server.main()
            self.assertEqual(error.exception.code, 2)
            listener.assert_not_called()

    def test_external_workers_do_not_inherit_keys(self):
        keys = {"STRATA_API_KEY": "foreign", "TINYSTRATA_API_KEY": "dedicated"}
        with mock.patch.dict(os.environ, keys), \
                mock.patch.object(mcp, "start_contained", side_effect=OSError()) as start, \
                mock.patch.object(subprocess, "run", return_value=SimpleNamespace(returncode=0)) as hook:
            with self.assertRaises(mcp.McpError):
                mcp.StdioTransport("tool", {"command": "tool", "env": {"TOOL_MODE": "test"}}).start()
            server.Service.check_load_policy(SimpleNamespace(before_load=["hook"], before_load_timeout_s=3,
                                                           min_free_vram_mib=0))
            for cmd in (start, hook):
                self.assertFalse(keys.keys() & cmd.call_args.kwargs["env"].keys())
            self.assertEqual(start.call_args.kwargs["env"]["TOOL_MODE"], "test")

    def test_engine_and_vision_do_not_inherit_api_credentials(self):
        keys = {"STRATA_API_KEY": "foreign", "TINYSTRATA_API_KEY": "dedicated"}
        with mock.patch.dict(os.environ, keys):
            cfg = {"env": {"tinystrata_api_key": "ignored", "STRATA_BATCH_TRACE": "1"}}
            for env in (server.child_env(cfg), server.vision_env(cfg, keys)):
                self.assertFalse(set(map(str.upper, env)) & keys.keys())
            self.assertEqual(server.child_env(cfg)["STRATA_BATCH_TRACE"], "1")


if __name__ == "__main__":
    unittest.main()
