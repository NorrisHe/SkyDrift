"""Decode the gateway's bounded H.264 prefix into the model's two RGB frames."""

import base64
from collections import deque


def decode_pair(units):
    import av

    codec = av.CodecContext.create("h264", "r")
    codec.thread_count = 1
    frames = deque(maxlen=2)
    if sum(map(len, units)) > 11_000_000:
        raise ValueError("Video input too large")
    for unit in units:
        packet = av.Packet(base64.b64decode(unit, validate=True))
        for frame in codec.decode(packet):
            if frame.width > 1280 or frame.height > 960:
                raise ValueError("Invalid video size")
            frames.append(frame.to_ndarray(format="rgb24"))
    if len(frames) != 2 or frames[0].shape != frames[1].shape:
        raise ValueError("Expected two matching frames")
    return list(frames)
