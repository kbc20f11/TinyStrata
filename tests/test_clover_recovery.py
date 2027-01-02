"""Small, offline fixtures for the pinned Clover recovery path."""
import hashlib
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

from serve import clover_recovery as recovery, model_download as md


class CloverRecovery(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.source = b"metadata-AA-wrong-BB"
        self.expected = b"header-AA-F32-BB"
        manifest = md._Manifest("repo", "revision", "model.gguf", len(self.expected),
                                hashlib.sha256(self.expected).hexdigest(), "https://example.invalid/model")
        self.job = md.FixedModelDownloader(self.folder, _manifest=manifest, _chunk_size=1, _reserve_bytes=0)
        self.plan = [b"header-", (9, 12), b"F32", (17, 20)]

    def response(self, offset, end):
        response = BytesIO(self.source[offset:end + 1])
        response.status = 206
        response.headers = {"Content-Range": f"bytes {offset}-{end}/{len(self.source)}"}
        return response

    def transfer(self):
        blocked = HTTPError("https://example.invalid/model", 403, "Forbidden", {}, None)
        with patch.object(md, "FIXED_CLOVER_MODEL", self.job.manifest), \
             patch.object(recovery, "_IQ3", recovery.replace(recovery._IQ3, size=len(self.source))), \
             patch.object(recovery, "_plan", return_value=self.plan), \
             patch.object(self.job, "_transfer", side_effect=blocked), \
             patch.object(md.FixedModelDownloader, "_open_response", side_effect=self.response):
            return self.job._download()

    def test_resume_at_every_output_byte_including_replaced_tensors(self):
        for offset in range(len(self.expected) + 1):
            with self.subTest(offset=offset):
                self.job.partial.write_bytes(self.expected[:offset])
                path = self.transfer()
                self.assertEqual(path.read_bytes(), self.expected)
                path.unlink()

    def test_bad_reconstruction_never_published(self):
        self.plan[2] = b"bad"
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            self.transfer()
        self.assertFalse(self.job.target.exists())
        self.assertTrue(self.job.partial.exists())

    def test_timeout_resumes_in_output_coordinates(self):
        offsets = []
        original = self.response

        def interrupted(offset, end):
            offsets.append(offset)
            stream = original(offset, end)
            if len(offsets) == 1:
                read = stream.read

                def disconnect(size):
                    if stream.tell() == 1:
                        raise TimeoutError()
                    return read(size)

                stream.read = disconnect
            return stream

        self.response = interrupted
        self.assertEqual(self.transfer().read_bytes(), self.expected)
        self.assertEqual(offsets, [9, 10])

    def test_cancel_stops_before_publication(self):
        original = self.response

        def cancel(offset, end):
            self.job._cancel.set()
            return original(offset, end)
        self.response = cancel
        with self.assertRaises(md._Cancelled):
            self.transfer()
        self.assertFalse(self.job.target.exists())

    def test_other_models_do_not_fall_back(self):
        error = HTTPError("https://example.invalid/model", 403, "Forbidden", {}, None)
        with patch.object(self.job, "_transfer", side_effect=error), patch.object(recovery, "recover") as recover:
            with self.assertRaises(HTTPError):
                self.job._download()
            recover.assert_not_called()

    def test_header_change_rejected_before_parsing(self):
        with patch.object(recovery, "_range", return_value=b"unexpected"):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                next(recovery._plan(self.job, None, None))
