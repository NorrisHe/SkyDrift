# /// script
# requires-python = ">=3.12"
# dependencies = ["pywin32","pillow","comtypes","av>=16","dxcam>=0.3","websockets>=15","sounddevice","webrtcvad-wheels","numpy","livekit>=1.4,<2"]
# ///
"""Local desktop event channel. One UTF-8 JSON object per line."""

import argparse
import base64
import ctypes
import json
import socket
import subprocess
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from threading import RLock

import desktop
from checkpoint import Halt, Session
from safety import SafetyHalt


class Channel:
    def __init__(self, args, write):
        self.args = args
        self.write = write
        self.lock = RLock()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.active = None
        self.responses = {}
        self.requests = {}
        self.seq = 0
        self.latest = None
        self.speaker = self.listener = None
        self.closed = False

    def notify(self, kind, **data):
        with self.lock:
            self.emit(kind, **data)

    def emit(self, kind, **data):
        self.seq += 1
        self.write(
            dict(
                type=kind,
                event_id="evt_" + uuid.uuid4().hex,
                sequence_number=self.seq,
                **data,
            )
        )

        if (
            kind == "response.output_text.done"
            and self.speaker
            and data["text"]
            and not data.get("mute")
        ):
            self.speaker.commands.put((data["response_id"], data["text"]))

    def handle(self, event):
        with self.lock:
            if not isinstance(event, dict):
                raise TypeError("Expected a JSON object")
            kind = event.get("type")
            eid = event.get("event_id")
            if not isinstance(eid, str) or not 0 < len(eid) <= 128:
                raise ValueError("Supply a unique event_id")
            if kind == "input_audio_buffer.append":
                if not self.listener or not self.args.audio_input:
                    raise ValueError("Enable --audio-input for streamed PCM")
                audio = base64.b64decode(event.get("audio", ""), validate=True)
                if (
                    not audio
                    or len(audio) % 640
                    or len(audio) > 640 * 50
                    or self.listener.q.qsize() + len(audio) // 640 > 1499
                ):
                    raise ValueError(
                        "Expected 1 to 50 complete 20 ms PCM blocks with available buffer space"
                    )
                for offset in range(0, len(audio), 640):
                    self.listener.q.put_nowait(audio[offset : offset + 640])
                return
            if eid in self.requests:
                original, rid = self.requests[eid]
                if original != event:
                    raise ValueError("event_id already used")
                self.emit(
                    "response.snapshot", request_id=eid, response=self.responses[rid]
                )
                return
            rid = event.get("response_id")
            if kind in ("response.create", "response.replace", "response.resume"):
                self.create(event)
                return
            if not isinstance(rid, str) or rid not in self.responses:
                raise ValueError("Unknown response_id")
            response = self.responses[rid]
            if kind == "response.get":
                self.emit("response.snapshot", request_id=eid, response=response)
            elif kind == "response.reply":
                if (
                    response["status"] == "in_progress"
                    or response["reply"] != "deferred"
                    or response.get("delivered")
                ):
                    raise ValueError("No deferred reply ready")
                self.reply(response, eid)
            elif kind in ("response.cancel", "response.pause"):
                if not self.active or self.active[0] != rid:
                    raise ValueError("Response is no longer active")
                pause = kind == "response.pause"
                if not self.active[1].interrupt(pause):
                    raise ValueError("Task already ended or changed")
                self.finish(
                    rid,
                    "paused" if pause else "cancelled",
                    "paused" if pause else "cancelled",
                    eid,
                )
            else:
                raise ValueError("Unsupported event type")

    def create(self, event, pcm=None):
        eid = event["event_id"]
        replace = event["type"] == "response.replace"
        resume = event["type"] == "response.resume"
        if replace:
            if not self.active or self.active[0] != event.get("response_id"):
                raise ValueError("Replacement requires the active response_id")
        elif self.active:
            raise ValueError(
                "Desktop busy. Use response.replace with the active response_id"
            )
        if resume and "response_id" in event and event["response_id"] != self.latest:
            raise ValueError("Cannot resume an older response")
        body = event.get("response", {})
        if not isinstance(body, dict) or set(body) - {"input", "reply"}:
            raise ValueError("Expected response.input and optional response.reply")
        goal = body.get("input")
        if resume:
            if goal is not None:
                raise ValueError("Resume uses the saved goal")
        elif pcm is None and (
            not isinstance(goal, str)
            or not goal.strip()
            or len(goal) > 2000
            or "\x00" in goal
        ):
            raise ValueError("Expected a nonempty text goal up to 2000 characters")
        mode = body.get("reply", "immediate")
        if mode not in ("immediate", "async", "deferred", "silent"):
            raise ValueError("Unknown reply mode")
        rid = "resp_" + uuid.uuid4().hex
        args = argparse.Namespace(
            **vars(self.args),
            goal=goal,
            pcm=pcm,
            resume=resume,
            start=None,
            progress=lambda i, action: self.progress(rid, i, action),
        )
        session = Session(args.session)
        root, pcm = desktop.prepare_task(args, session)
        if replace:
            self.finish(self.active[0], "cancelled", "replaced", eid)
        if len(self.requests) >= 128:
            _, old = self.requests.pop(next(iter(self.requests)))
            del self.responses[old]
        self.requests[eid] = (event, rid)
        self.active = (rid, session)
        self.latest = rid
        response = {
            "id": rid,
            "request_id": eid,
            "status": "in_progress",
            "reply": mode,
            "output": [],
            "steps": 0,
        }
        self.responses[rid] = response
        self.emit("response.created", request_id=eid, response=response.copy())
        if mode == "async":
            self.emit(
                "response.output_text.done",
                response_id=rid,
                request_id=eid,
                phase="acknowledgement",
                text="任务已接收，完成后会自动回复。",
            )
        self.pool.submit(self.work, rid, args, session, root, pcm)

    def progress(self, rid, index, action):
        with self.lock:
            if self.active and self.active[0] == rid:
                self.responses[rid]["steps"] += 1
                self.emit(
                    "response.progress", response_id=rid, index=index, action=action
                )

    def work(self, rid, args, session, root, pcm):
        desktop.user.SetThreadDpiAwarenessContext(ctypes.c_void_p(-4))
        report = None
        try:
            report = desktop.execute_task(args, session, root, pcm)
            reason = report["status"]
            status = {"model_done": "completed", "budget": "incomplete"}.get(
                reason, "paused"
            )
        except SafetyHalt as exc:
            reason = str(exc)
            status = "paused"
            self.notify(
                "response.safety_blocked",
                response_id=rid,
                category=exc.category,
                target=exc.target,
                reason=reason,
            )
        except Halt as exc:
            reason = str(exc)
            status = "failed" if reason.startswith("SSH") else "paused"
        except Exception as exc:  # noqa: BLE001 - every accepted request needs a terminal event
            status, reason = "failed", str(exc)[:300]
        with self.lock:
            if self.active and self.active[0] == rid:
                if report:
                    self.responses[rid]["trace"] = str(root / "trace.json")
                    self.responses[rid]["duration_ms"] = report["totalMs"]
                self.finish(rid, status, reason)

    def reply(self, response, eid):
        response["delivered"] = True
        self.emit(
            "response.output_text.done",
            response_id=response["id"],
            request_id=eid,
            phase="result",
            mute=response["reason"] in ("barge_in", "replaced", "disconnected"),
            text=response["output"][0]["content"][0]["text"],
        )

    def finish(self, rid, status, reason, eid=None):
        self.active = None
        response = self.responses[rid]
        text = {
            "completed": "模型报告任务已完成",
            "paused": "任务已暂停",
            "cancelled": "任务已取消",
            "failed": "任务失败",
            "incomplete": "已达到操作步数上限",
        }[status]
        if reason == "replaced":
            text = "旧任务已被新任务替换"
        elif reason not in ("model_done", "paused", "cancelled", "budget"):
            text += " (" + reason + ")"
        text += f"，已执行 {response['steps']} 步。"
        response.update(
            status=status,
            reason=reason,
            output=[
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": text}],
                }
            ],
        )
        eid = eid or response["request_id"]
        if response["reply"] in ("immediate", "async"):
            self.reply(response, eid)
        else:
            # The client can inspect the result without speaking or displaying it.
            response = {**response, "output": []}
        self.emit("response.done", request_id=eid, response=response.copy())

    def close(self):
        with self.lock:
            self.closed = True
            if self.listener:
                self.listener.stop.set()
            if self.active:
                rid, session = self.active
                if session.interrupt(True):
                    self.finish(rid, "paused", "disconnected")
        self.pool.shutdown()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", required=True)
    parser.add_argument("--live", action="store_true", required=True)
    parser.add_argument("--keyboard-only", action="store_true")
    parser.add_argument("--host", default="skydrift-host", help="SSH host or alias")
    parser.add_argument("--steps", type=int, choices=range(1, 51), default=12)
    parser.add_argument("--delay", type=int, choices=range(31), default=0)
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--speak", action="store_true")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--microphone", action="store_true")
    source.add_argument("--audio-input", action="store_true")
    args = parser.parse_args()
    sys.stdin.reconfigure(encoding="utf8")
    channel = Channel(args, lambda obj: print(json.dumps(obj), flush=True))
    with ExitStack() as stack:
        if args.microphone or args.audio_input or args.video:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                args.media_port = sock.getsockname()[1]
            tunnel = subprocess.Popen(
                [
                    "ssh",
                    "-N",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ExitOnForwardFailure=yes",
                    "-L",
                    f"127.0.0.1:{args.media_port}:127.0.0.1:18934",
                    args.host,
                ],
                stdin=subprocess.DEVNULL,
            )
            stack.callback(tunnel.wait)
            stack.callback(tunnel.terminate)
            for _ in range(80):
                if tunnel.poll() is not None:
                    raise Halt("SSH failed")
                try:
                    with socket.create_connection(
                        ("127.0.0.1", args.media_port), timeout=0.1
                    ):
                        break
                except OSError:
                    time.sleep(0.1)
            else:
                raise Halt("SSH timeout")
        if args.video:
            from video import DesktopStream

            args.stream = DesktopStream(args.media_port)
            stack.callback(args.stream.close)
        if args.speak:
            from speech import Speaker

            channel.speaker = Speaker(channel.notify, duplex=args.microphone)
            stack.callback(channel.speaker.close)
        channel.emit("session.created", session=args.session)
        if args.video:
            channel.notify("video.started", size=args.stream.size, codec="h264")
        if args.microphone or args.audio_input:
            from speech import Listener

            channel.listener = Listener(channel, args.microphone)
            stack.callback(channel.listener.close)
            channel.notify("input_audio_buffer.ready", microphone=args.microphone)
        receive(channel)
        if args.video:
            channel.notify(
                "video.stopped", frames=args.stream.frames, bytes=args.stream.bytes
            )


def receive(channel):
    try:
        for line in sys.stdin:
            event = None
            try:
                event = json.loads(line)
                channel.handle(event)
            except (TypeError, ValueError, Halt, OSError) as exc:
                with channel.lock:
                    channel.emit(
                        "error",
                        request_id=event.get("event_id")
                        if isinstance(event, dict)
                        else None,
                        error={"message": str(exc)},
                    )
    finally:
        channel.close()


if __name__ == "__main__":
    main()
