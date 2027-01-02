"""Reconstruct only the pinned Clover IQ3 when the original object is unavailable.

AtomicChat's replacement omits 120 F32 tensors and transforms 30 ssm_a
tensors. The original F32 values are also in the previous Diffuspace Q4.
Fetch only its directory and those small ranges, never Q4 Expert weights.
All offsets below belong to SHA-256 pinned GGUF v3 headers. The caller
still verifies the complete original LFS digest before installation.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import replace
import hashlib
from http.client import IncompleteRead
import struct

from serve.model_download import FIXED_CLOVER_MODEL, FixedModelDownloader, _LEGACY_CLOVER_MODEL

_REVISION = "787146f6cac308f0832abcc42c02f17ef645c70e"
_IQ3 = replace(FIXED_CLOVER_MODEL, revision=_REVISION, size=15_512_189_824,
               sha256="fc394f5163a77edb52a65d2eb4fbab7a38d3dfe20e81ca9775293ca4885ec2a7",
               url=FIXED_CLOVER_MODEL.url.replace(FIXED_CLOVER_MODEL.revision, _REVISION))
_Q4 = replace(_LEGACY_CLOVER_MODEL, url="https://huggingface.co/{0.repo}/resolve/{0.revision}/{0.filename}"
              .format(_LEGACY_CLOVER_MODEL))
_IQ3_DATA = 10_989_952
_Q4_DATA = 10_997_408
_Q4_INDEX = 10_943_613


def _check(data, expected):
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("Clover recovery source SHA-256 mismatch.")
    return data


def _range(job, source, start, stop):
    job._check_cancelled()
    with source._open_response(start, stop - 1) as response:
        source._response_bounds(response, start, stop - 1)
        data = response.read(stop - start + 1)
    if len(data) != stop - start:
        raise OSError("Incomplete Clover recovery range.")
    return data


def _directory(data, count, base, size):
    """Read tensor descriptors from an already authenticated GGUF directory."""
    rows = []
    p = 0
    for _ in range(count):
        start = p
        length, = struct.unpack_from("<Q", data, p)
        name = data[p + 8:p + 8 + length].decode("utf-8")
        p += 8 + length
        dims, = struct.unpack_from("<I", data, p)
        p += 4 + 8 * dims
        kind, offset = struct.unpack_from("<IQ", data, p)
        rows.append((name, data[start:p + 4], kind, base + offset))
        p += 12
    ends = [row[3] for row in rows[1:]] + [size]
    return {name: (info, kind, start, end) for (name, info, kind, start), end in zip(rows, ends)}


def _plan(job, iq3, q4):
    header = _check(_range(job, iq3, 0, _IQ3_DATA),
                    "102a3623951a48c8b147ea18a9b8a435320dc70ba2bf34521720a0bf4d2c4ab6")
    index = _check(_range(job, q4, _Q4_INDEX, _Q4_DATA),
                   "7110825d23711fbbf7a3d3f624194c7a90f00c5af6121b0bee75734334a613d1")
    current = _directory(header[10_943_677:], 733, _IQ3_DATA, _IQ3.size)
    original = _directory(index, 853, _Q4_DATA, _Q4.size)
    # Remove the final expert_shared_count metadata field, restore the
    # original tensor order and recompute offsets with IQ3 Expert sizes.
    result = bytearray(header[:10_943_631])
    struct.pack_into("<QQ", result, 8, len(original), 57)
    groups = {}
    plan = []
    pos = 0
    for name, previous in original.items():
        group = None
        if name not in current or name.endswith(".ssm_a"):
            info, kind, start, end = previous
            if kind != 0:
                raise ValueError("Expected a Clover F32 tensor.")
            # Coalesce the five nearby tensors in each recurrent layer.
            group = name.split(".")[1]
            groups[group] = (groups.get(group, (start,))[0], end)
        else:
            info, _, start, end = current[name]
        result.extend(info + struct.pack("<Q", pos))
        plan.append((group, start, end))
        pos += end - start
    result.extend(bytes(-len(result) % 32))
    _check(result, "feb7015cc57813d035a43b8520a649763aa944bfeda4f2c8a205bd918f65313d")
    if len(result) + pos != job.manifest.size:
        raise ValueError("Unexpected Clover model size.")
    def read_group(group):
        return _range(job, q4, *groups[group])

    with ThreadPoolExecutor(max_workers=job._RANGE_WORKERS) as pool:
        blocks = dict(zip(groups, pool.map(read_group, groups)))
    _check(b"".join(blocks.values()), "183f08cf6a5a027e26b3c2a3ed77c522f7f1c7619cf7eeb9e9656d52ae62b2a9")
    yield bytes(result)
    for group, start, end in plan:
        if group is None:
            yield start, end
        else:
            base = groups[group][0]
            yield blocks[group][start - base:end - base]


def _write(job, source, plan, offset):
    """Resume in output coordinates. Stream the ordered IQ3 spans in one GET."""
    with ExitStack() as stack:
        output = stack.enter_context(job.partial.open("ab"))
        if output.tell() != offset:
            raise ValueError("Clover partial file changed during recovery.")
        stream = None
        for item in plan:
            job._check_cancelled()
            length = len(item) if isinstance(item, bytes) else item[1] - item[0]
            if offset >= length:
                offset -= length
                continue
            if isinstance(item, bytes):
                output.write(item[offset:])
                job._update(count=output.tell())
            else:
                start, end = item
                start += offset
                if stream is None:
                    stream = stack.enter_context(source._open_response(start, source.manifest.size - 1))
                    source._response_bounds(stream, start, source.manifest.size - 1)
                    cursor = start
                # The only IQ3 rows skipped are the transformed ssm_a.
                gap = start - cursor
                if gap < 0 or gap > 128 or (gap and len(stream.read(gap)) != gap):
                    raise OSError("Unexpected Clover tensor gap.")
                while start < end:
                    job._check_cancelled()
                    data = stream.read(min(job._chunk_size, end - start))
                    if not data:
                        raise OSError("Clover transfer ended early. Retry to resume.")
                    output.write(data)
                    start += len(data)
                    job._update(count=output.tell())
                cursor = end
            offset = 0


def recover(job):
    iq3, q4 = (FixedModelDownloader(job.directory, _manifest=m, _timeout=job._timeout) for m in (_IQ3, _Q4))
    # Keep the small authenticated fragments across transient network
    # failures. The .part is always a prefix of the original, even if a
    # connection drops in the middle of a tensor.
    plan = None
    for attempt in range(3):
        job._check_cancelled()
        try:
            if plan is None:
                plan = list(_plan(job, iq3, q4))
            offset = job.partial.stat().st_size if job.partial.exists() else 0
            _write(job, iq3, plan, offset)
            return
        except (TimeoutError, ConnectionError, IncompleteRead):
            if attempt == 2:
                raise
