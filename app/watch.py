import gzip
import hashlib
import math
import struct
import zlib
from array import array
from sys import byteorder

# The app's chunk format (AndroidApp core/watch/AccelChunk.java): gzip of a
# little-endian header, then x, y, z for each sample as int16 counts.
MAGIC = b"CLA1"
HEADER = struct.Struct("<4sqhhi")  # magic, start_ms, rate, counts_per_g, samples
MAX_SAMPLES = 200 * 3600  # an hour at 200 Hz, as the app allows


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


def decode_chunk(data: bytes) -> dict:
    """Read a chunk's header and work out the mean movement size in g.

    Returns {"start_ms", "rate_hz", "counts_per_g", "samples", "mean_magnitude_g"}.
    """
    raw = gunzip_limited(data, HEADER.size + MAX_SAMPLES * 6)
    if len(raw) < HEADER.size:
        raise BadChunk("short chunk")
    magic, start_ms, rate, counts_per_g, n = HEADER.unpack_from(raw)
    if magic != MAGIC or n < 0 or n > MAX_SAMPLES or counts_per_g <= 0:
        raise BadChunk("not a CLA1 chunk")
    if len(raw) != HEADER.size + n * 6:
        raise BadChunk("wrong length")

    xyz = array("h")
    xyz.frombytes(raw[HEADER.size:])
    if byteorder == "big":
        xyz.byteswap()

    total = 0.0
    for i in range(0, len(xyz), 3):
        total += math.sqrt(xyz[i] * xyz[i] + xyz[i + 1] * xyz[i + 1] + xyz[i + 2] * xyz[i + 2])
    mean = total / n / counts_per_g if n else None

    return {
        "start_ms": start_ms,
        "rate_hz": rate,
        "counts_per_g": counts_per_g,
        "samples": n,
        "mean_magnitude_g": mean,
    }


def encode_chunk(start_ms: int, rate_hz: int, counts_per_g: int, xyz: list[int]) -> bytes:
    """Pack samples the way the app does. Used by tests and the /dev page."""
    n = len(xyz) // 3
    body = array("h", xyz)
    if byteorder == "big":
        body.byteswap()
    return gzip.compress(HEADER.pack(MAGIC, start_ms, rate_hz, counts_per_g, n) + body.tobytes())
