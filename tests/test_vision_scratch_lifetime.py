"""Resident encoder file lifetimes, including real Windows sharing violations.

The pipe-driven child substitutes image computation; the protocol, filesystem,
Windows handles, retries and cache publication use the production Vision code.
"""
import base64
import copy
import hashlib
import http.client
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import threading
import unittest
from unittest import mock
import zlib

from serve import server as api
from serve.frontend import ChatTemplate


ROOT = Path(__file__).resolve().parents[1]


def picture(index):
    """A distinct valid PNG for every image in a cache-pressure request."""
    def chunk(name, data):
        return struct.pack('>I', len(data)) + name + data + struct.pack('>I', zlib.crc32(name + data))

    return (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', 16, 16, 8, 2, 0, 0, 0)) +
            chunk(b'IDAT', zlib.compress((b'\0' + index.to_bytes(3, 'big') * 16) * 16)) + chunk(b'IEND', b''))


ENCODER = r'''
import ctypes, hashlib, pathlib, sys
mode = sys.argv[1]
handles = []
if sys.platform == 'win32':
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.CreateFileW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
        ctypes.c_void_p]
    kernel.CreateFileW.restype = ctypes.c_void_p
    kernel.CloseHandle.argtypes = [ctypes.c_void_p]
count = 0
for command in sys.stdin:
    if command.strip() == 'QUIT': break
    _, source, output = command.split()
    source, output = pathlib.Path(source), pathlib.Path(output)
    data = source.read_bytes()
    with open('attempts.txt', 'a', encoding='utf-8') as attempts:
        attempts.write(source.name + '\n')
    if 'held' in mode and sys.platform == 'win32':
        # Permit readers, but deliberately withhold FILE_SHARE_DELETE/WRITE.
        handle = kernel.CreateFileW(str(source.resolve()), 0x80000000, 1,
                                   None, 3, 0x80, None)
        if handle == ctypes.c_void_p(-1).value: raise ctypes.WinError(ctypes.get_last_error())
        handles.append(handle)
    count += 1
    if mode == 'history' and data.endswith(b'corrupt'):
        print('ERR cannot read the image ' + source.name, flush=True)
    elif mode == 'history' and data.endswith(b'limit'):
        print('ERR image needs 5000 tokens; vision capacity is 4096', flush=True)
    elif 'error' in mode and count == 1:
        output.write_bytes(b'incomplete')
        print('ERR unsupported image', flush=True)
    elif mode == 'bad-count':
        output.write_bytes(b'incomplete')
        print('OK not-a-number', flush=True)
    else:
        output.write_bytes(b'SVE-fixture:' + hashlib.sha256(data).digest())
        print('OK 257', flush=True)
if sys.platform == 'win32':
    for handle in handles: kernel.CloseHandle(handle)
'''


class VisionScratchLifetime(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.directory = Path(self.temporary.name)
        self.addCleanup(self.temporary.cleanup)
        # stb_image-supported header avoids optional conversion dependencies.
        self.image = b'\x89PNG\r\n\x1a\n' + b'representative-image-data' * 16384

    def worker(self, mode='normal', protocol='enc'):
        proc = subprocess.Popen([sys.executable, '-u', '-c', ENCODER, mode],
                                cwd=self.directory, stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                text=True, encoding='utf-8', bufsize=1,
                                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        def close():
            if proc.poll() is None:
                try:
                    proc.stdin.write('QUIT\n'); proc.stdin.flush()
                    proc.wait(timeout=3)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    proc.kill(); proc.wait(timeout=3)
            for stream in (proc.stdin, proc.stdout, proc.stderr): stream.close()
        self.addCleanup(close)
        cfg = {'exe': 'unused', 'mmproj': 'unused', 'model': 'unused', 'input_protocol': protocol}
        with mock.patch.object(api.Vision, 'work_dir', return_value=self.directory):
            worker = api.Vision(cfg, lazy=True)
        worker.proc, worker.stopped = proc, False
        return worker

    def attempts(self):
        return (self.directory / 'attempts.txt').read_text(encoding='utf-8').splitlines()

    def canonical(self, image=None):
        key = hashlib.sha256(self.image if image is None else image).hexdigest()[:32]
        return self.directory / (key + '.sve')

    def check_result(self, worker, image=None):
        image = self.image if image is None else image
        output, rows = worker.encode(image)
        self.assertEqual(output, self.canonical(image))
        self.assertEqual(rows, 257)
        self.assertEqual(output.read_bytes(), b'SVE-fixture:' + hashlib.sha256(image).digest())
        return output, rows

    def test_complete_file_is_cached_for_both_encoder_protocols(self):
        for protocol in ('enc', 'enc-tabs'):
            with self.subTest(protocol=protocol):
                worker = self.worker(protocol=protocol)
                before = len(self.attempts()) if (self.directory / 'attempts.txt').exists() else 0
                expected = self.check_result(worker)
                self.assertEqual(worker.encode(self.image), expected)
                self.assertEqual(len(self.attempts()), before + 1)
                self.assertEqual(list(self.directory.glob('*.part')), [])
                self.assertEqual(list(self.directory.glob('*.img')), [])

    def test_evicted_file_reencodes_only_that_image_before_copying(self):
        worker = self.worker()
        service = self.service(worker)
        self.addCleanup(service.drop_embeddings)
        images = [picture(1), picture(2), picture(3), picture(2)]
        expected = self.prepare_images(service, images)
        self.assertEqual(len(self.attempts()), 3)
        self.canonical(images[1]).unlink()
        self.assertEqual(self.prepare_images(service, images), expected)
        self.assertEqual(self.prepare_images(service, images), expected)
        self.assertEqual(len(self.attempts()), 4)
        self.assertEqual(worker._cache_pins, {})

    def test_missing_work_dir_restarts_reader_without_reusing_stale_paths(self):
        original, replacement = self.directory / "initial", self.directory / "recovered"
        original.mkdir()
        cfg = {"exe": "unused", "mmproj": "unused", "model": "unused"}
        with mock.patch.object(api.Vision, "work_dir", return_value=original):
            worker = api.Vision(cfg, lazy=True)
        worker.spawn = ([sys.executable, "-u", "-c", "print('READY', flush=True)\n" + ENCODER, "normal"], None, None)
        service = self.service(worker)
        self.addCleanup(service.drop_embeddings)
        service.load()
        first = worker.proc
        self.addCleanup(first.stdout.close)
        self.addCleanup(worker.close)
        images = [picture(21), picture(32)]
        expected = self.prepare_images(service, images)
        service.drop_embeddings()
        if os.name == "nt":  # Windows holds a running process's working directory open.
            worker.unload()
        for path, _ in worker.cache.values():
            path.unlink()
        (original / "attempts.txt").unlink()
        original.rmdir()
        self.assertTrue(service._vision_down())
        self.assertFalse(original.exists())
        replacement.mkdir()
        with mock.patch.object(api.Vision, "work_dir", return_value=replacement):
            service.load()
        self.addCleanup(worker.proc.stdout.close)
        self.addCleanup(worker.close)
        self.assertIsNotNone(first.poll())
        self.assertTrue(worker.alive())
        self.assertEqual(worker.cache, {})
        self.assertEqual(self.prepare_images(service, images), expected)
        self.assertEqual(self.prepare_images(service, images), expected)
        self.assertEqual(len((replacement / "attempts.txt").read_text(encoding="utf-8").splitlines()), 2)
        self.assertFalse(original.exists())

    @unittest.skipUnless(os.name == 'nt', 'requires Windows file sharing semantics')
    def test_encoder_retained_input_does_not_fail_success_or_retry(self):
        worker = self.worker('held')
        expected = self.check_result(worker)
        scratch = next(self.directory.glob('*.img'))
        # This is a real sharing violation, not a mocked unlink exception.
        with self.assertRaises(PermissionError): scratch.unlink()
        self.assertEqual(worker.encode(self.image), expected)
        self.assertEqual(len(self.attempts()), 1)
        worker.cache.clear()
        self.assertEqual(self.check_result(worker), expected)
        self.assertEqual(len(set(self.attempts())), 2)
        self.assertEqual(list(self.directory.glob('*.part')), [])

    @unittest.skipUnless(os.name == 'nt', 'requires Windows file sharing semantics')
    def test_failed_encode_keeps_its_error_and_retries_with_a_new_locked_input(self):
        worker = self.worker('held-error', 'enc-tabs')
        with self.assertRaisesRegex(ValueError, 'unsupported image'):
            worker.encode(self.image)
        self.assertEqual(worker.cache, {})
        self.assertFalse(self.canonical().exists())
        self.assertEqual(list(self.directory.glob('*.part')), [])
        self.check_result(worker)
        self.assertEqual(len(set(self.attempts())), 2)

    def test_malformed_success_does_not_publish_partial_output(self):
        worker = self.worker('bad-count')
        with self.assertRaises(ValueError): worker.encode(self.image)
        self.assertEqual(worker.cache, {})
        self.assertFalse(self.canonical().exists())
        self.assertEqual(list(self.directory.glob('*.part')), [])

    def test_failed_publication_retains_the_prior_file_and_can_retry(self):
        worker = self.worker()
        self.canonical().write_bytes(b'prior-complete-result')
        with mock.patch.object(api.os, 'replace', side_effect=PermissionError('output in use')):
            with self.assertRaisesRegex(PermissionError, 'output in use'):
                worker.encode(self.image)
        self.assertEqual(worker.cache, {})
        self.assertEqual(self.canonical().read_bytes(), b'prior-complete-result')
        self.assertEqual(list(self.directory.glob('*.part')), [])
        self.check_result(worker)
        self.assertEqual(len(set(self.attempts())), 2)

    def test_pipe_failure_is_not_replaced_by_cleanup_failure(self):
        worker = self.worker()
        worker.proc.stdin.close()
        original = Path.unlink
        def denied(path, *args, **kwargs):
            if path.suffix in ('.img', '.part'): raise PermissionError('cleanup denied')
            return original(path, *args, **kwargs)
        with mock.patch.object(Path, 'unlink', denied):
            with self.assertRaisesRegex(ValueError, 'closed file'):
                worker.encode(self.image)
        self.assertEqual(worker.cache, {})

    def test_concurrent_requests_share_the_completed_cache_entry(self):
        worker = self.worker()
        results, failures = [], []
        def run():
            try: results.append(worker.encode(self.image))
            except Exception as error: failures.append(error)
        threads = [threading.Thread(target=run) for _ in range(4)]
        for thread in threads: thread.start()
        for thread in threads: thread.join(timeout=5)
        self.assertFalse(any(thread.is_alive() for thread in threads))
        self.assertEqual(failures, [])
        self.assertEqual(len(results), 4)
        self.assertTrue(all(result == results[0] for result in results))
        self.assertEqual(len(self.attempts()), 1)

    def test_cancellation_before_the_next_image_preserves_completed_results(self):
        worker = self.worker()
        cancel = threading.Event()
        encode = worker.encode
        def first(source, keep=()):
            result = encode(source, keep=keep)
            cancel.set()
            return result
        with mock.patch.object(worker, 'encode', first):
            with self.assertRaises(api.ClientGone):
                worker.encode_all([self.image, self.image + b'next'], cancel=cancel)
        self.assertEqual(len(self.attempts()), 1)
        self.assertEqual(len(worker.cache), 1)
        self.check_result(worker)

    @staticmethod
    def service(worker):
        tokenizer = api.ByteTokenizer()
        return api.Service(api.MockEngine(tokenizer, 'ok', max_context=131072), tokenizer,
                           ChatTemplate(ROOT / 'serve' / 'chat_template.jinja'), vision=worker)

    @staticmethod
    def prepare_images(service, pictures):
        content = [{'type': 'image', 'source': 'data:image/png;base64,' + base64.b64encode(data).decode('ascii')}
                   for data in pictures]
        service.prepare([{'role': 'user', 'content': content}], None, {'enable_thinking': False}, max_new=32)
        return service.embeddings.path.read_bytes()

    @staticmethod
    def history(*sources):
        return [{'role': 'user', 'content': [{'type': 'text', 'text': '資料の図を読んで'}] +
                 [{'type': 'image', 'source': src} for src in sources]},
                {'role': 'assistant', 'content': '先月の表です。'},
                {'role': 'user', 'content': '今月分は？'}]

    def test_history_preserves_other_images_order_pins_and_originals(self):
        worker = self.worker('history')
        worker.CACHE_LIMIT = 1
        service = self.service(worker)
        self.addCleanup(service.drop_embeddings)
        inputs = [picture(1), picture(2) + b'corrupt', picture(3)]
        urls = {f'https://example.invalid/{i}': data for i, data in enumerate(inputs)}
        messages = self.history(*urls, 'data:image/png;base64,x')
        messages[-1]['content'] = [{'type': 'text', 'text': '今月分は？'},
                                    {'type': 'image', 'source': 'data:image/png;base64,' +
                                     base64.b64encode(picture(4)).decode()}]
        original = copy.deepcopy(messages)
        with mock.patch.object(api.Vision, 'download', side_effect=urls.__getitem__) as get:
            ids, _, _ = service.prepare(messages, None, {}, 32)
        self.assertEqual([c.args[0] for c in get.call_args_list], list(urls))
        self.assertEqual(len(self.attempts()), 4)  # failed decode once, three successes once each
        self.assertEqual(service.embeddings.path.read_bytes(), b''.join(
            b'SVE-fixture:' + hashlib.sha256(picture(i)).digest() for i in (1, 3, 4)))
        self.assertEqual(worker._cache_pins, {})
        self.assertEqual(messages, original)
        self.assertEqual(service.embeddings.omitted_history_images, 2)
        prompt = service.tok.decode(ids)
        self.assertEqual(prompt.count(api.OMITTED_HISTORY_IMAGE), 2)
        self.assertIn('先月の表です。', prompt)
        self.assertIn('今月分は？', prompt)
        self.assertNotIn('example.invalid', prompt)
        self.assertNotIn('corrupt', prompt)
        self.assertGreater(service.embeddings.turn_at, 0)

    def test_deleted_file_recovers_and_later_uses_repaired_original(self):
        service = self.service(self.worker())
        self.addCleanup(service.drop_embeddings)
        path = self.directory / '資料.png'
        messages = self.history(str(path))
        original = copy.deepcopy(messages)
        ids, _, _ = service.prepare(messages, None, {}, 32)
        self.assertIn(api.OMITTED_HISTORY_IMAGE, service.tok.decode(ids))
        self.assertIsNone(service.embeddings.path)
        self.assertEqual(messages, original)
        path.write_bytes(picture(1))
        with mock.patch.object(service, 'encode_prompt', wraps=service.encode_prompt) as render:
            ids, _, _ = service.prepare(messages, None, {}, 32)
        self.assertEqual(render.call_count, 1)
        self.assertEqual(service.embeddings.omitted_history_images, 0)
        self.assertNotIn(api.OMITTED_HISTORY_IMAGE, service.tok.decode(ids))
        self.assertTrue(service.embeddings.path.is_file())
        self.assertEqual(len(self.attempts()), 1)
        self.assertEqual(messages, original)

    def test_limits_encoder_and_network_failures_are_not_omissions(self):
        worker = self.worker('history')
        service = self.service(worker)
        url = 'https://example.invalid/unavailable'
        for code in (404, 410, 403, 500):
            error = api.urllib.error.HTTPError(url, code, 'test', {}, None)
            with self.subTest(code=code), mock.patch.object(api.urllib.request, 'urlopen', side_effect=error):
                if code in (404, 410):
                    ids, _, _ = service.prepare(self.history(url), None, {}, 32)
                    self.assertIn(api.OMITTED_HISTORY_IMAGE, service.tok.decode(ids))
                    with self.assertRaises(ValueError):
                        service.prepare(self.history(url)[:1], None, {}, 32)
                else:
                    with self.assertRaisesRegex(ValueError, str(code)):
                        service.prepare(self.history(url), None, {}, 32)
        with mock.patch.object(api.urllib.request, 'urlopen') as open_url:
            open_url.return_value.__enter__.return_value.headers = {'Content-Length': str(api.IMAGE_URL_MAX + 1)}
            with self.assertRaisesRegex(ValueError, 'over'):
                service.prepare(self.history(url), None, {}, 32)
            open_url.side_effect = TimeoutError('timeout')
            with self.assertRaisesRegex(ValueError, 'timeout'):
                service.prepare(self.history(url), None, {}, 32)
        with self.assertRaisesRegex(ValueError, 'network paths'):
            service.prepare(self.history('file://host/share/missing.png'), None, {}, 32)
        with mock.patch.object(Path, 'stat', side_effect=PermissionError('access refused')):
            with self.assertRaisesRegex(ValueError, 'access refused'):
                service.prepare(self.history('private.png'), None, {}, 32)
        source = 'data:image/png;base64,' + base64.b64encode(picture(1) + b'limit').decode()
        with self.assertRaisesRegex(ValueError, 'vision capacity'):
            service.prepare(self.history(source), None, {}, 32)
        with mock.patch.object(worker, 'encode', side_effect=ValueError('the vision encoder failed')):
            with self.assertRaisesRegex(ValueError, 'encoder failed'):
                service.prepare(self.history(source), None, {}, 32)
        self.assertFalse(worker._cache_pins)
        service.engine.max_context = 20
        with self.assertRaisesRegex(ValueError, 'context window'):
            service.prepare(self.history('data:image/png;base64,x'), None, {}, 32)

    def test_current_image_and_cancellation_still_fail_with_bad_history(self):
        worker = self.worker('history')
        service = self.service(worker)
        src = 'data:image/png;base64,' + base64.b64encode(picture(2) + b'corrupt').decode()
        messages = self.history(src)
        messages[-1] = copy.deepcopy(messages[0])
        with self.assertRaisesRegex(ValueError, 'could not be read'):
            service.prepare(messages, None, {}, 32)
        cancel = threading.Event()
        def disconnect(*args):
            cancel.set()
            raise api.UnreadableImage('unreadable')
        with mock.patch.object(api.Vision, 'download', side_effect=disconnect) as download:
            with self.assertRaises(api.ClientGone):
                service.prepare(self.history('https://example.invalid/a', 'https://example.invalid/b'),
                                None, {}, 32, cancel=cancel)
        self.assertEqual(download.call_count, 1)
        self.assertFalse(worker._cache_pins)

    def test_inkling_header_failure_is_recoverable_but_size_limit_is_not(self):
        service = self.service(None)
        service.engine.info = {'image_pad': service.tok.encode(api.IMAGE_PAD, parse_special=True)[0]}
        with mock.patch.object(service, 'inkling_vision_available', return_value=True):
            for raw, oversized in [(b'\x89PNG\r\n\x1a\n', False),
                                   (picture(1)[:16] + struct.pack('>I', 65537) + picture(1)[20:], True)]:
                source = 'data:image/png;base64,' + base64.b64encode(raw).decode()
                if oversized:
                    with self.assertRaisesRegex(ValueError, 'size limit'):
                        service.prepare(self.history(source), None, {}, 32)
                else:
                    ids, _, _ = service.prepare(self.history(source), None, {}, 32)
                    self.assertIn(api.OMITTED_HISTORY_IMAGE, service.tok.decode(ids))
                    self.assertEqual(service.embeddings.inkling_extra_tokens, 0)
                    self.assertIsNone(service.embeddings.inkling_paths)

    def test_answered_images_with_encoder_off_are_not_fetched_or_deleted(self):
        service = self.service(None)
        self.addCleanup(service.drop_embeddings)
        image = 'data:image/png;base64,' + base64.b64encode(picture(1)).decode()
        messages = self.history(image, 'https://example.invalid/old.png')
        original = copy.deepcopy(messages)
        with mock.patch.object(api.Vision, 'download', side_effect=AssertionError('unexpected fetch')):
            ids, _, _ = service.prepare(messages, None, {}, 32)
        self.assertEqual(service.embeddings.omitted_history_images, 2)
        self.assertEqual(service.tok.decode(ids).count(api.OMITTED_HISTORY_IMAGE), 2)
        self.assertIn('先月の表です。', service.tok.decode(ids))
        self.assertIn('今月分は？', service.tok.decode(ids))
        self.assertEqual(original, messages)
        cancel = threading.Event()
        cancel.set()
        with self.assertRaises(api.ClientGone):
            service.prepare(messages, None, {}, 32, cancel=cancel)
        for unanswered in ('', '  ', None):
            with self.assertRaisesRegex(ValueError, 'without the vision encoder'):
                service.prepare([messages[0], {'role': 'assistant', 'content': unanswered}, messages[2]],
                                None, {}, 32)
        service.engine.vision_paused_reason = 'low_vram'
        with self.assertRaisesRegex(ValueError, 'VRAM'):
            service.prepare(messages, None, {}, 32)
        service.engine.vision_paused_reason = None
        service.engine._tinystrata_arch = 'lfm2moe'
        with self.assertRaisesRegex(ValueError, 'without the vision encoder'):
            service.prepare(messages, None, {}, 32)
        service.engine._tinystrata_arch = 'qwen35moe'
        service.vision = self.worker()
        service.vision.startup_error = 'encoder failure'
        with self.assertRaisesRegex(ValueError, 'encoder failure'):
            service.prepare(messages, None, {}, 32)
        service.vision.startup_error = ''
        service.prepare(self.history(image), None, {}, 32)
        self.assertEqual(service.embeddings.omitted_history_images, 0)
        self.assertTrue(service.embeddings.path.is_file())

    def test_omission_header_on_success_only_across_http_apis(self):
        self.check_omission_header(self.service(self.worker()))

    def test_encoder_off_omits_only_answered_images_across_http_apis(self):
        self.check_omission_header(self.service(None))

    def check_omission_header(self, service):
        service.cors_origins = ['https://client.invalid']
        server = api.Server(('127.0.0.1', 0), api.make_handler(service))
        thread = threading.Thread(target=server.serve_forever, args=(.01,), daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(thread.join, 3)
        self.addCleanup(server.shutdown)

        def request(path, body, expected, omitted=None):
            conn = http.client.HTTPConnection(*server.server_address, timeout=5)
            try:
                conn.request('POST', path, json.dumps({'model': service.model, **body}),
                             {'Content-Type': 'application/json', 'Origin': 'https://client.invalid'})
                response = conn.getresponse()
                data = response.read()
                self.assertEqual(response.status, expected, data[:500])
                self.assertEqual(response.getheader('X-TinyStrata-Omitted-History-Images'), omitted)
                self.assertEqual(response.getheader('Access-Control-Expose-Headers'),
                                 'X-TinyStrata-Omitted-History-Images' if omitted else None)
                self.assertNotIn(api.OMITTED_HISTORY_IMAGE.encode(), data)
                return data
            finally:
                conn.close()

        invalid = 'data:image/png;base64,x'
        for path, key, part in [
            ('/v1/chat/completions', 'messages', {'type': 'image_url', 'image_url': {'url': invalid}}),
            ('/v1/messages', 'messages', {'type': 'image', 'source': {
                'type': 'base64', 'media_type': 'image/png', 'data': 'x'}}),
            ('/v1/responses', 'input', {'type': 'input_image', 'image_url': invalid}),
        ]:
            messages = self.history()
            messages[0]['content'] = [part]
            for stream in (True, False):
                with self.subTest(path=path, stream=stream):
                    body = {'stream': stream}
                    if path == '/v1/messages':
                        body['max_tokens'] = 32
                    elif path == '/v1/chat/completions':
                        body['reasoning_effort'] = 'none'
                    data = request(path, {key: messages, **body}, 200, '1')
                    self.assertIn(api.OMITTED_HISTORY_IMAGE, service.tok.decode(service.engine.last_prompt))
                    if service.vision is None and not stream and key == 'messages':
                        count_path, count_key = ('/v1/chat/token-count', 'prompt_tokens') if path == '/v1/chat/completions' \
                            else ('/v1/messages/count_tokens', 'input_tokens')
                        count = request(count_path, {key: messages, **body}, 200)
                        self.assertEqual(json.loads(count)[count_key], len(service.engine.last_prompt))
                    if stream:
                        self.assertIn(b'data: ', data)
                    elif path == '/v1/chat/completions':
                        self.assertEqual(json.loads(data)['choices'][0]['message']['content'], 'ok')
                    request(path, {key: messages[:1], **body}, 400)
                    # Separate messages can contain one question. No assistant has answered the image yet.
                    request(path, {key: [messages[0], messages[2]], **body}, 400)
                    if path == '/v1/chat/completions':
                        developer = {'role': 'developer', 'content': '簡潔に回答すること。'}
                        request(path, {key: [messages[0], developer], **body}, 400)
                        call = {'role': 'assistant', 'content': '', 'tool_calls': [
                            {'type': 'function', 'id': 'lookup1', 'function': {'name': 'lookup', 'arguments': '{}'}}]}
                        result = {'role': 'tool', 'tool_call_id': 'lookup1', 'content': 'found'}
                        request(path, {key: [messages[0], call, result, developer], **body}, 400)
                    request(path, {key: [*messages[:2], messages[0], messages[2]], **body}, 400)
                    request(path, {key: messages[2:], **body}, 200)
        local = {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'private.png'}}]}
        request('/v1/chat/completions', {'messages': [local, *messages[1:]]}, 400)

    def test_parallel_requests_can_copy_under_cache_pressure(self):
        worker = self.worker(protocol='enc-tabs')
        worker.CACHE_LIMIT = 4
        service = self.service(worker)
        first = [(ROOT / 'benchmark' / 'image.png').read_bytes(), *map(picture, range(3))]
        second = [first[0], picture(3), picture(4)]
        copying, resume, second_done = threading.Event(), threading.Event(), threading.Event()
        results, errors = {}, []
        write = api.write_temporary

        def wait_at_copy(path, parts):
            if threading.current_thread().name == 'first-vision-request':
                copying.set()
                if not resume.wait(10):
                    raise AssertionError('The fixture did not release the first copy')
            write(path, parts)

        def run(name, inputs):
            try:
                results[name] = self.prepare_images(service, inputs)
            except Exception as error:
                errors.append(error)
            finally:
                service.drop_embeddings()
                if name == 'second':
                    second_done.set()

        a = threading.Thread(target=run, args=('first', first), name='first-vision-request', daemon=True)
        b = threading.Thread(target=run, args=('second', second), daemon=True)
        with mock.patch.object(api, 'write_temporary', side_effect=wait_at_copy):
            a.start()
            try:
                self.assertTrue(copying.wait(10))
                b.start()
                self.assertTrue(second_done.wait(10), 'The second request must not wait for the first copy')
                self.assertTrue(all(self.canonical(data).is_file() for data in first))
            finally:
                resume.set()
                a.join(10)
                if b.ident is not None:
                    b.join(10)
        self.assertFalse(a.is_alive() or b.is_alive())
        self.assertEqual(errors, [])
        for name, inputs in (('first', first), ('second', second)):
            self.assertEqual(results[name], b''.join(b'SVE-fixture:' + hashlib.sha256(data).digest() for data in inputs))
        self.assertEqual(len(self.attempts()), 6)
        self.assertEqual(len(worker.cache), 4)
        self.assertEqual(worker._cache_pins, {})

    def test_oversize_request_cancellation_releases_pins_and_trims(self):
        worker = self.worker()
        worker.CACHE_LIMIT = 4
        cancel = threading.Event()
        seen = 0
        encode = worker.encode

        def cancel_after_overflow(source, keep=()):
            nonlocal seen
            result = encode(source, keep=keep)
            seen += 1
            if seen == 5:
                cancel.set()
            return result

        with mock.patch.object(worker, 'encode', side_effect=cancel_after_overflow):
            with self.assertRaises(api.ClientGone), worker.retain_encoded([picture(i) for i in range(6)], cancel):
                self.fail('Cancelled request continued to copy')
        self.assertEqual(len(worker.cache), 4)
        self.assertEqual(len(list(self.directory.glob('*.sve'))), 4)
        self.assertEqual(worker._cache_pins, {})

    def test_failed_copy_releases_pins_and_allows_retry(self):
        worker = self.worker()
        worker.CACHE_LIMIT = 4
        service = self.service(worker)
        inputs = list(map(picture, range(6)))

        def failed_copy(path, parts):
            path.write_bytes(b'partial')
            raise OSError('fixture disk write failed')

        try:
            with mock.patch.object(api, 'write_temporary', side_effect=failed_copy):
                with self.assertRaisesRegex(OSError, 'fixture disk write failed'):
                    self.prepare_images(service, inputs)
            self.assertEqual(worker._cache_pins, {})
            self.assertEqual(len(worker.cache), 4)
        finally:
            service.drop_embeddings()

        try:
            self.assertEqual(self.prepare_images(service, inputs[-1:]), b'SVE-fixture:' + hashlib.sha256(inputs[-1]).digest())
            self.assertEqual(len(self.attempts()), 6)
        finally:
            service.drop_embeddings()


if __name__ == '__main__':
    unittest.main()
