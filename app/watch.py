import gzip
import hashlib
import struct
import zlib

import numpy as np

# The app's chunk format (AndroidApp core/watch/AccelChunk.java): gzip of a
# little-endian header, then x, y, z for each sample as int16 counts.
MAGIC = b"CLA1"
HEADER = struct.Struct("<4sqhhi")  # magic, start_ms, rate, counts_per_g, samples
MAX_SAMPLES = 200 * 3600  # an hour at 200 Hz, as the app allows
COUNTS = np.dtype("<i2")


class BadChunk(ValueError):
    pass


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def gunzip_limited(data: bytes, limit: int) -> bytes:
    """Unpack gzip, refusing anything that unpacks to more than limit bytes."""
    unpacker = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
    try:
        raw = unpacker.decompress(data, limit + 1)
    except zlib.error as error:
        raise BadChunk("not gzip") from error
    if len(raw) > limit:
        raise BadChunk("too large")
    return raw


def read_chunk(data: bytes) -> tuple[dict, np.ndarray]:
    """Read a chunk's header, and its samples as an (n, 3) array of int16 counts.

    The header is {"start_ms", "rate_hz", "counts_per_g", "samples"}.
    """
    raw = gunzip_limited(data, HEADER.size + MAX_SAMPLES * 6)
    if len(raw) < HEADER.size:
        raise BadChunk("short chunk")
    magic, start_ms, rate, counts_per_g, n = HEADER.unpack_from(raw)
    if magic != MAGIC or n < 0 or n > MAX_SAMPLES or rate <= 0 or counts_per_g <= 0:
        raise BadChunk("not a CLA1 chunk")
    if len(raw) != HEADER.size + n * 6:
        raise BadChunk("wrong length")

    xyz = np.frombuffer(raw, dtype=COUNTS, offset=HEADER.size).reshape(n, 3)
    return {"start_ms": start_ms, "rate_hz": rate, "counts_per_g": counts_per_g, "samples": n}, xyz


def decode_chunk(data: bytes) -> dict:
    """Read a chunk's header and work out the mean movement size in g.

    Returns {"start_ms", "rate_hz", "counts_per_g", "samples", "mean_magnitude_g"}.
    """
    header, xyz = read_chunk(data)
    n = header["samples"]
    mean = float(np.sqrt((xyz.astype(float) ** 2).sum(axis=1)).mean()) / header["counts_per_g"] if n else None
    return {**header, "mean_magnitude_g": mean}


def encode_chunk(start_ms: int, rate_hz: int, counts_per_g: int, xyz) -> bytes:
    """Pack samples (x, y, z, x, y, z, ... or an (n, 3) array of counts) the way
    the app does. Used by tests and the /dev page."""
    body = np.asarray(xyz, dtype=COUNTS).reshape(-1)
    n = len(body) // 3
    return gzip.compress(HEADER.pack(MAGIC, start_ms, rate_hz, counts_per_g, n) + body.tobytes())
