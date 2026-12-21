"""H.264 access units over a private, SSH-forwarded WebSocket."""

import asyncio
import re
import time
from collections import deque

from fastapi import HTTPException, WebSocket, WebSocketDisconnect

streams = {}


async def upload(socket: WebSocket, stream_id: str):
    import av

    if (
        not re.fullmatch("[a-f0-9]{32}", stream_id)
        or stream_id in streams
        or len(streams) >= 4
    ):
        await socket.close()
        return
    frames = streams[stream_id] = deque(maxlen=2)
    try:
        await socket.accept()
        codec = av.CodecContext.create("h264", "r")
        codec.thread_count = 1
        while True:
            data = await socket.receive_bytes()
            stamp = int.from_bytes(data[:8], "big")
            if not 8 < len(data) <= 4_000_000 or (frames and stamp <= frames[-1][0]):
                await socket.close(code=1008)
                return
            decoded = await asyncio.to_thread(codec.decode, av.Packet(data[8:]))
            for frame in decoded:
                if frame.width > 1280 or frame.height > 960:
                    await socket.close(code=1009)
                    return
                rgb = await asyncio.to_thread(frame.to_ndarray, format="rgb24")
                frames.append((stamp, time.monotonic(), rgb))
            await socket.send_bytes(data[:8])
    except WebSocketDisconnect:
        pass
    finally:
        streams.pop(stream_id, None)


def recent(stream_id, after):
    stream = streams.get(stream_id)
    if stream is None:
        raise HTTPException(410, "Video disconnected")
    pair = tuple(stream)
    if len(pair) < 2 or pair[0][0] <= after or time.monotonic() - pair[0][1] > 0.7:
        raise HTTPException(409, "Waiting for fresh video")
    return pair[-1][0], [item[2] for item in pair]
