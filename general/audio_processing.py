"""WebRTC APM on matched 10 ms Windows capture and render blocks."""

import queue
import threading
import time

import sounddevice as sd
from livekit import rtc

RATE = 16000
SAMPLES = RATE // 100
SILENCE = bytes(SAMPLES * 2)
WARMUP_BLOCKS = 130  # 1.3 s for WebRTC NS and AGC to learn the room noise floor.


class Processor:
    def __init__(self, delay_ms, echo=True):
        self.apm = rtc.AudioProcessingModule(
            echo_cancellation=echo,
            noise_suppression=True,
            auto_gain_control=True,
            high_pass_filter=True,
        )
        self.echo = echo
        if echo:
            self.apm.set_stream_delay_ms(delay_ms)

    def process(self, mic, render):
        if self.echo:
            self.apm.process_reverse_stream(rtc.AudioFrame(render, RATE, 1, SAMPLES))
        near = rtc.AudioFrame(mic, RATE, 1, SAMPLES)
        self.apm.process_stream(near)
        return near.data.tobytes()


class Playback:
    """Only the audio callback advances the current utterance."""

    def __init__(self):
        self.clip = None
        self.drain_until = 0
        self.latency = 0

    def speak(self, voice, text):
        import win32com.client as com

        stream = com.Dispatch("SAPI.SpMemoryStream")
        fmt = com.Dispatch("SAPI.SpAudioFormat")
        fmt.Type = 18  # SAFT16kHz16BitMono
        stream.Format = fmt
        voice.AllowAudioOutputFormatChangesOnNextSet = False
        voice.AudioOutputStream = stream
        voice.Speak(text, 16)  # Treat text as plain text, never XML.
        data = bytes(stream.GetData())
        self.clip = iter(
            data[i : i + 320].ljust(320, b"\0") for i in range(0, len(data), 320)
        )

    def clear(self):
        self.clip = None

    def finished(self):
        return self.clip is None and time.monotonic() >= self.drain_until

    def render(self):
        clip = self.clip
        if clip is not None:
            block = next(clip, None)
            if block is not None:
                self.drain_until = time.monotonic() + self.latency + 0.01
                return block
            if clip is self.clip:
                self.clip = None
        return SILENCE


class Microphone:
    def __init__(self, playback, deliver, notify):
        self.playback = playback
        self.deliver = deliver
        self.notify = notify
        self.pending = queue.Queue(maxsize=25)
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.overrun = False
        options = {
            "samplerate": RATE,
            "blocksize": SAMPLES,
            "channels": 1,
            "dtype": "int16",
            "latency": "low",
        }
        stream = sd.RawStream if playback else sd.RawInputStream
        callback = self.duplex if playback else self.input
        try:
            host = next(h for h in sd.query_hostapis() if h["name"] == "Windows WASAPI")
            devices = (host["default_input_device"], host["default_output_device"])
            self.device = stream(
                **options,
                callback=callback,
                device=devices if playback else devices[0],
                extra_settings=sd.WasapiSettings(auto_convert=True),
            )
        except (StopIteration, sd.PortAudioError, ValueError):
            self.device = stream(**options, callback=callback)
        latency = self.device.latency
        if playback:
            playback.latency = latency[1]
            latency = sum(latency)
        self.delay_ms = round(latency * 1000)
        self.processor = Processor(self.delay_ms, bool(playback))
        self.worker = threading.Thread(target=self.process, daemon=True)
        self.worker.start()
        self.device.start()
        self.ready.wait(timeout=2.5)

    def input(self, data, frames, clock, status):
        self.enqueue(data, SILENCE, status)

    def duplex(self, data, out, frames, clock, status):
        reference = self.playback.render()
        out[:] = reference
        self.enqueue(data, reference, status)

    def enqueue(self, data, render, status):
        try:
            self.pending.put_nowait((bytes(data), render, bool(status) or self.overrun))
            self.overrun = False
        except queue.Full:
            self.overrun = True

    def process(self):
        first = None
        warmup = WARMUP_BLOCKS
        try:
            while not self.stop.is_set():
                try:
                    mic, render, gap = self.pending.get(timeout=0.1)
                except queue.Empty:
                    continue
                if gap and warmup <= 0:
                    first = None
                    self.deliver(b"", b"")
                try:
                    clean = self.processor.process(mic, render)
                except RuntimeError as exc:
                    self.notify("error", error={"message": str(exc)})
                    return
                if warmup > 0:
                    warmup -= 1
                    if warmup == 0:
                        self.ready.set()
                    continue
                if first is None:
                    first = clean, mic
                else:
                    self.deliver(first[0] + clean, first[1] + mic)
                    first = None
        finally:
            self.ready.set()

    def close(self):
        self.device.close()
        self.stop.set()
        self.ready.set()
        self.worker.join(2)
