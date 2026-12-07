"""Qwen4 draft-only update verification and fallback."""

from dataclasses import replace
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from serve import model_download as download
from serve import model_setup as setup
from serve import qwen4_runtime as qwen4


class OverlayDownloadTests(unittest.TestCase):
    def setUp(self):
        self.path = Path(self.enterContext(TemporaryDirectory())) / "draft.bin"
        self.body = b"official draft bytes"
        self.start = 32
        self.end = self.start + len(self.body)
        self.expected_range = f"bytes {self.start}-{self.end - 1}/{download.FIXED_QWEN4_MODEL.size}"
        self.enterContext(patch.multiple(
            download, _QWEN4_MTP_START=self.start, _QWEN4_MTP_END=self.end,
            QWEN4_MTP_OVERLAY_SIZE=len(self.body),
            QWEN4_MTP_OVERLAY_SHA256=hashlib.sha256(self.body).hexdigest(),
        ))

    def response(self, body, *, status=206, content_range=None):
        response = io.BytesIO(body)
        response.status = status
        response.headers = {"Content-Range": self.expected_range if content_range is None else content_range}
        return response

    def test_downloads_only_the_pinned_and_verified_draft_range(self):
        with patch.object(download.urllib.request, "urlopen", return_value=self.response(self.body)) as open_url:
            download.download_qwen4_mtp_overlay(self.path)
        request = open_url.call_args.args[0]
        self.assertIn(f"/resolve/{download.QWEN4_MTP_REVISION}/UD-IQ3_XXS/", request.full_url)
        self.assertEqual(request.get_header("Range"), f"bytes={self.start}-{self.end - 1}")
        self.assertEqual(self.path.read_bytes(), self.body)

    def test_rejects_a_full_response_or_a_mismatched_range_before_writing(self):
        cases = [
            self.response(self.body, status=200),
            self.response(self.body, content_range=f"bytes {self.start + 1}-{self.end}/{download.FIXED_QWEN4_MODEL.size}"),
        ]
        for response in cases:
            with self.subTest(status=response.status, content_range=response.headers["Content-Range"]):
                with patch.object(download.urllib.request, "urlopen", return_value=response):
                    with self.assertRaisesRegex(ValueError, "unexpected byte range"):
                        download.download_qwen4_mtp_overlay(self.path)
                self.assertFalse(self.path.exists())

    def test_rejects_truncated_overlong_and_wrong_digest_data(self):
        cases = [
            (self.body[:-1], "incomplete"),
            (self.body + b"!", "exceeded"),
            (b"!" + self.body[1:], "SHA-256"),
        ]
        for index, (body, error) in enumerate(cases):
            with self.subTest(error=error):
                with patch.object(download.urllib.request, "urlopen", return_value=self.response(body)):
                    with self.assertRaisesRegex(ValueError, error):
                        download.download_qwen4_mtp_overlay(self.path.with_name(f"draft-{index}.bin"))


class ManagedDraftUpdateTests(unittest.TestCase):
    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory()))
        self.config = base / "config-qwen4.json"
        directory = base / "model-files"
        directory.mkdir()
        for key, data in (("FIXED_QWEN4_MODEL", b"verified model"), ("FIXED_QWEN4_ENGRAM", b"verified Engram")):
            spec = getattr(download, key)
            self.enterContext(patch.object(download, key, replace(
                spec, size=len(data), sha256=hashlib.sha256(data).hexdigest(),
            )))
            (directory / spec.filename).write_bytes(data)
        self.model = directory / download.FIXED_QWEN4_MODEL.filename
        self.engram = directory / download.FIXED_QWEN4_ENGRAM.filename
        self.cfg = {"arch": "qwen4exp", "backend": "cuda", "model_source": "managed", "args": ["--model", str(self.model)]}
        self.trunk = setup.qwen4_pack_path(self.config)
        self.trunk.mkdir(parents=True)
        self.legacy = setup.qwen4_mtp_pack_path(self.config)
        self.updated = setup.qwen4_mtp_pack_path(self.config, updated=True)
        self.tools = base / "tools"
        self.tools.mkdir()
        (self.tools / "prepare_qwen4_mtp.py").touch()
        shortlist = b"pinned shortlist"
        (self.tools / qwen4.MTP_SHORTLIST).write_bytes(shortlist)
        self.enterContext(patch.multiple(
            setup, _QWEN4_MTP_SHORTLIST_SIZE=len(shortlist),
            _QWEN4_MTP_SHORTLIST_SHA256=hashlib.sha256(shortlist).hexdigest(),
        ))
        self.enterContext(patch.object(setup, "prepare_qwen4_pack", return_value=self.trunk))
        self.converter = self.enterContext(patch.object(setup.subprocess, "run", side_effect=self.convert))

    @staticmethod
    def convert(command, **_kwargs):
        stage = Path(command[command.index("--out") + 1])
        stage.mkdir()
        weights = b"old draft"
        if "--mtp-overlay" in command:
            weights = Path(command[command.index("--mtp-overlay") + 1]).read_bytes()
        for name in qwen4.MTP_PACK_FILES:
            (stage / name).write_bytes(weights)
        return SimpleNamespace(returncode=0, stdout="")

    def prepare(self, *, refresh_mtp=False):
        return setup.prepare_qwen4_artifacts(
            self.cfg, self.config, self.model, self.engram, tool_dir=self.tools, refresh_mtp=refresh_mtp,
        )

    def test_publishes_updated_draft_separately_and_reuses_its_receipt(self):
        with patch.object(download, "download_qwen4_mtp_overlay", side_effect=lambda path: path.write_bytes(b"new draft")) as fetch:
            self.assertEqual(self.prepare(), (self.trunk, self.legacy))
            self.assertEqual(self.prepare(refresh_mtp=True), (self.trunk, self.updated))
            self.assertEqual(self.prepare(refresh_mtp=True), (self.trunk, self.updated))
        fetch.assert_called_once()
        self.assertEqual(self.converter.call_count, 2)
        self.assertEqual((self.legacy / "dense.bin").read_bytes(), b"old draft")
        self.assertEqual((self.updated / "dense.bin").read_bytes(), b"new draft")
        self.assertEqual(self.model.read_bytes(), b"verified model")
        self.assertEqual(self.engram.read_bytes(), b"verified Engram")
        marker = json.loads((self.updated / setup.QWEN4_MTP_MANIFEST).read_text(encoding="utf-8"))
        self.assertEqual(marker["sources"]["draft_sha256"], download.QWEN4_MTP_OVERLAY_SHA256)

    def test_failed_update_retains_existing_draft_and_removes_staging_files(self):
        self.assertEqual(self.prepare(), (self.trunk, self.legacy))
        receipt = self.legacy / setup.QWEN4_MTP_MANIFEST
        before = receipt.read_bytes()
        self.converter.side_effect = lambda *_args, **_kwargs: SimpleNamespace(returncode=1, stdout="bad overlay")
        with patch.object(download, "download_qwen4_mtp_overlay", side_effect=lambda path: path.write_bytes(b"new draft")):
            with patch("builtins.print"):
                self.assertEqual(self.prepare(refresh_mtp=True), (self.trunk, self.legacy))
        self.assertEqual(receipt.read_bytes(), before)
        self.assertEqual((self.legacy / "dense.bin").read_bytes(), b"old draft")
        self.assertFalse(self.updated.exists())
        self.assertFalse(list(self.trunk.glob("qwen4-mtp-*")))
