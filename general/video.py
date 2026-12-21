"""Windows desktop duplication to a low-latency H.264 WebSocket."""

import time
import uuid
from fractions import Fraction
from threading import Event, Thread

import win32api
from checkpoint import Halt


class DesktopStream:
    def __init__(self, port):
        self.port = port
        self.id = uuid.uuid4().hex
        self.stop = Event()
        self.ready = Event()
        self.frames = self.bytes = self.last = 0
        self.thread = Thread(target=self.run, daemon=True)
        self.thread.start()
        if not self.ready.wait(15) or not self.last:
            self.close()
            raise Halt(getattr(self, "error", "Video startup timeout"))

    def check(self):
        if self.stop.is_set() or time.monotonic() - self.last > 1:
            raise Halt(getattr(self, "error", "Video stalled"))

    def observation(self, after_ns=None):
        self.check()
        if self.bounds != tuple(win32api.GetSystemMetrics(i) for i in range(76, 80)):
            raise Halt("Display changed")
        return (
            {
                "stream_id": self.id,
                "after_ns": after_ns if after_ns is not None else time.monotonic_ns(),
            },
            self.size,
            self.bounds,
        )

    def run(self):
        camera = None
        try:
            import ctypes

            import av
            import dxcam
            import pythoncom
            from websockets.sync.client import connect

            pythoncom.CoInitialize()
            ctypes.windll.user32.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
            if win32api.GetSystemMetrics(80) != 1:
                raise Halt("Video requires one active display")
            self.bounds = tuple(win32api.GetSystemMetrics(i) for i in range(76, 80))
            w, h = self.bounds[2:]
            scale = min(1280 / w, 960 / h, 1)
            self.size = tuple(max(32, round(dim * scale / 32) * 32) for dim in (w, h))
            camera = dxcam.create(output_color="BGRA")
            enc = av.CodecContext.create("libx264", "w")
            enc.width, enc.height = self.size
            enc.time_base = Fraction(1, 15)
            enc.pix_fmt = "yuv420p"
            enc.options = {
                "preset": "veryfast",
                "tune": "zerolatency",
                "crf": "17",
                "g": "30",
                "bf": "0",
            }
            with connect(
                f"ws://127.0.0.1:{self.port}/stream/{self.id}",
                proxy=None,
                close_timeout=1,
            ) as ws:
                while not self.stop.is_set():
                    start = time.monotonic()
                    stamp = time.monotonic_ns().to_bytes(8, "big")
                    pixels = camera.grab(new_frame_only=False)
                    if (
                        pixels is None
                        or pixels.shape[:2] != (h, w)
                        or not pixels[:, :, :3].any()
                    ):
                        raise Halt("Desktop unavailable")
                    frame = av.VideoFrame.from_ndarray(pixels, format="bgra").reformat(
                        *self.size, format="yuv420p"
                    )
                    frame.pts = self.frames
                    for packet in enc.encode(frame):
                        ws.send(stamp + bytes(packet))
                        if ws.recv(timeout=1) != stamp:
                            raise Halt("Video acknowledgement mismatch")
                        self.frames += 1
                        self.bytes += packet.size
                        self.last = time.monotonic()
                        if self.frames >= 2:
                            self.ready.set()
                    self.stop.wait(max(0, 0.066 - time.monotonic() + start))
        except Exception as exc:  # noqa: BLE001 - propagate capture failure to input guard
            self.error = str(exc)
        finally:
            self.stop.set()
            self.ready.set()
            if camera is not None:
                camera.release()

    def close(self):
        self.stop.set()
        self.thread.join(timeout=3)
