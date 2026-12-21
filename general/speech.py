"""20 ms PCM speech turns and interruptible Windows SAPI playback."""

import base64
import json
import queue
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import deque

import numpy as np
import webrtcvad
from checkpoint import Halt, Session


class Speaker:
    def __init__(self, notify, duplex=False):
        self.playback = None
        if duplex:
            from audio_processing import Playback

            self.playback = Playback()
        self.notify = notify
        self.commands = queue.Queue()
        self.thread = threading.Thread(target=self.play, daemon=True)
        self.thread.start()

    def play(self):
        import pythoncom
        import win32com.client

        pythoncom.CoInitialize()
        active = None
        try:
            voice = win32com.client.Dispatch("SAPI.SpVoice")
            for token in voice.GetVoices():
                if "Chinese" in token.GetDescription():
                    voice.Voice = token
                    break
            while True:
                try:
                    item = self.commands.get(timeout=0.02)
                except queue.Empty:
                    if active and (
                        self.playback.finished()
                        if self.playback
                        else voice.WaitUntilDone(0)
                    ):
                        self.notify("output_audio_buffer.stopped", response_id=active)
                        active = None
                    continue
                if active:
                    if self.playback:
                        self.playback.clear()
                    else:
                        voice.Speak("", 3)
                    self.notify("output_audio_buffer.cleared", response_id=active)
                    active = None
                if item is None:
                    return
                if item:
                    active, text = item
                    if self.playback:
                        self.playback.speak(voice, text)
                    else:
                        voice.Speak(text, 1 | 16)
                    self.notify("output_audio_buffer.started", response_id=active)
        except Exception as exc:  # noqa: BLE001
            self.notify("error", error={"message": str(exc)})
        finally:
            pythoncom.CoUninitialize()

    def close(self):
        self.commands.put(None)
        self.thread.join(2)


class Listener:
    def __init__(self, channel, microphone):
        self.channel = channel
        self.q = queue.Queue(maxsize=1500)
        self.stop = threading.Event()
        self.version = 0
        self.device = None
        self.blocks = 0
        self.thread = threading.Thread(target=self.listen, daemon=True)
        if microphone:
            from audio_processing import Microphone

            playback = channel.speaker.playback if channel.speaker else None
            self.device = Microphone(playback, self.capture, channel.notify)
            channel.notify(
                "input_audio_buffer.processing",
                aec=bool(playback),
                ns=True,
                agc=True,
                delay_ms=self.device.delay_ms,
            )
        self.thread.start()

    def capture(self, data, raw):
        self.blocks += 1
        try:
            self.q.put_nowait((data, raw))
        except queue.Full:
            self.stop.set()

    def listen(self):
        vad = webrtcvad.Vad(2)
        pre = deque(maxlen=16)
        votes = deque(maxlen=5)
        chunks = []
        quiet = 0
        had_active = False
        target = None
        while not self.stop.is_set():
            try:
                frame = self.q.get(timeout=0.1)
            except queue.Empty:
                continue
            # Require energy before automatic gain as well as after AEC.
            # Keep unmodified pre-roll and quiet syllables once a turn starts.
            audible = True
            if isinstance(frame, tuple):
                frame, raw = frame
                if raw:
                    audible = (
                        np.mean(np.frombuffer(raw, dtype="<i2").astype(np.float32) ** 2)
                        > 45**2
                    )
            if len(frame) != 640:
                chunks.clear()
                pre.clear()
                votes.clear()
                self.channel.notify("error", error={"message": "Audio discontinuity"})
                continue
            rms = np.mean(
                np.square(np.frombuffer(frame, dtype="<i2").astype(np.float32))
            )
            speech = vad.is_speech(frame, 16000) and rms > 180**2
            if not chunks:
                pre.append(frame)
                votes.append(speech and audible)
                if sum(votes) < 4:
                    continue
                chunks = list(pre)
                quiet = 0
                with self.channel.lock:
                    if self.channel.closed:
                        return
                    self.version += 1
                    if self.channel.speaker:
                        self.channel.speaker.commands.put(False)
                    had_active = False
                    if self.channel.active:
                        _, session = self.channel.active
                        # Soft-freeze OS action dispatch until /intent decides whether
                        # this utterance is a real interruption or a backchannel/side-chat.
                        session.freeze(True)
                        had_active = True
                    self.channel.notify(
                        "input_audio_buffer.speech_started",
                        soft_frozen=had_active,
                    )
                    target = self.channel.latest
            else:
                chunks.append(frame)
                quiet = 0 if speech else quiet + 1
                if quiet < 25 and len(chunks) < 1400:
                    continue
                self.channel.notify(
                    "input_audio_buffer.speech_stopped", duration_ms=len(chunks) * 20
                )
                if quiet >= 25 and len(chunks) >= 36:
                    threading.Thread(
                        target=self.route,
                        args=(b"".join(chunks), self.version, target, had_active),
                        daemon=True,
                    ).start()
                else:
                    with self.channel.lock:
                        if self.channel.active:
                            self.channel.active[1].freeze(False)
                    self.channel.notify("input_audio_buffer.discarded")
                chunks = []
                votes.clear()
                pre.clear()

    def route(self, pcm, version, target, had_active=False):
        c = self.channel
        try:
            request = urllib.request.Request(
                f"http://127.0.0.1:{c.args.media_port}/intent",
                json.dumps(
                    {"pcm": base64.b64encode(pcm).decode(), "active": bool(had_active)}
                ).encode(),
                {"Content-Type": "application/json"},
            )
            deadline = time.monotonic() + 15
            while not self.stop.is_set() and version == self.version:
                try:
                    with urllib.request.urlopen(request, timeout=15) as reply:
                        intent = json.load(reply)
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code != 429 or time.monotonic() >= deadline:
                        raise
                    time.sleep(0.1)
            else:
                return
            with c.lock:
                if self.stop.is_set() or version != self.version or target != c.latest:
                    return
                eid = "voice_" + uuid.uuid4().hex
                if intent in ("BACKCHANNEL", "IGNORE"):
                    if c.active:
                        c.active[1].freeze(False)
                    c.notify("input_audio_buffer.committed", intent=intent)
                elif intent == "PAUSE":
                    if c.active:
                        rid, session = c.active
                        if session.interrupt(True):
                            c.finish(rid, "paused", "barge_in")
                    c.notify("input_audio_buffer.committed", intent=intent)
                elif intent == "CANCEL":
                    cancelled = False
                    if c.active:
                        rid, session = c.active
                        if session.interrupt(False):
                            c.finish(rid, "cancelled", "barge_in")
                            cancelled = True
                    else:
                        with Session(c.args.session).edit() as state:
                            if state.get("status") in ("paused", "budget"):
                                notes = state.get("notes", [])
                                state.clear()
                                state.update(status="cancelled", notes=notes)
                                cancelled = True
                    c.notify("input_audio_buffer.committed", intent=intent)
                    if cancelled:
                        c.notify("session.cancelled")
                elif intent == "TASK":
                    if c.active:
                        rid, session = c.active
                        if session.interrupt(True):
                            c.finish(rid, "paused", "barge_in")
                    c.notify("input_audio_buffer.committed", intent=intent)
                    c.create({"type": "response.create", "event_id": eid}, pcm=pcm)
                elif intent == "RESUME":
                    if c.active:
                        c.active[1].freeze(False)
                        c.notify("input_audio_buffer.committed", intent=intent)
                    else:
                        c.notify("input_audio_buffer.committed", intent=intent)
                        c.handle({"type": "response.resume", "event_id": eid})
        except (OSError, ValueError, Halt) as exc:
            if not self.stop.is_set():
                c.notify("error", error={"message": str(exc)})
        finally:
            with c.lock:
                if version == self.version and c.active:
                    c.active[1].freeze(False)

    def close(self):
        self.stop.set()
        if self.device:
            self.device.close()
            self.channel.notify("input_audio_buffer.closed", blocks=self.blocks)
        self.thread.join(2)
