"""Incremental H.264 decoding into the model's two most recent RGB frames."""

import base64
from collections import OrderedDict, deque
from hashlib import sha256
from threading import Lock

MAX_STREAM_DECODERS = 4
MAX_VIDEO_BASE64_BYTES = 11_000_000
MAX_WIDTH = 1280
MAX_HEIGHT = 960


class _StreamDecoder:
    def __init__(self):
        self.lock = Lock()
        self.codec = None
        self.hashes = []
        self.frames = deque(maxlen=2)

    def reset(self):
        self.codec = None
        self.hashes = []
        self.frames = deque(maxlen=2)

    def decode(self, units):
        import av

        if sum(map(len, units)) > MAX_VIDEO_BASE64_BYTES:
            raise ValueError("Video input too large")
        hashes = [sha256(u.encode("ascii")).digest() for u in units]
        with self.lock:
            reuse = (
                self.codec is not None
                and len(hashes) >= len(self.hashes)
                and hashes[: len(self.hashes)] == self.hashes
            )
            if not reuse:
                self.codec = av.CodecContext.create("h264", "r")
                self.codec.thread_count = 1
                self.frames = deque(maxlen=2)
                start = 0
            else:
                start = len(self.hashes)
            try:
                for unit in units[start:]:
                    packet = av.Packet(base64.b64decode(unit, validate=True))
                    for frame in self.codec.decode(packet):
                        if frame.width > MAX_WIDTH or frame.height > MAX_HEIGHT:
                            raise ValueError("Invalid video size")
                        self.frames.append(frame.to_ndarray(format="rgb24"))
                if (
                    len(self.frames) != 2
                    or self.frames[0].shape != self.frames[1].shape
                ):
                    raise ValueError("Expected two matching frames")
                self.hashes = hashes
                return list(self.frames)
            except Exception:
                self.reset()
                raise


_pool_lock = Lock()
_decoders: OrderedDict[str, _StreamDecoder] = OrderedDict()


def _get_decoder(stream_id):
    with _pool_lock:
        dec = _decoders.get(stream_id)
        if dec is not None:
            _decoders.move_to_end(stream_id)
            return dec
        while len(_decoders) >= MAX_STREAM_DECODERS:
            _decoders.popitem(last=False)
        dec = _StreamDecoder()
        _decoders[stream_id] = dec
        return dec


def decode_pair(units, stream_id=None):
    """Decode bounded H.264 prefix into two RGB frames, reusing decoder state per stream."""
    if stream_id:
        return _get_decoder(stream_id).decode(units)
    return _StreamDecoder().decode(units)
