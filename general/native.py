"""Shared native Omni request and JSON action decoder."""

import base64
import json
import re
import time
import urllib.error
import urllib.request


def infer(prompt, pcm, frame, port):
    body = {
        "instruction": prompt,
        "single_action": True,
        "pcm": pcm,
    }
    video = isinstance(frame, dict)
    body.update(frame if video else {"frame": base64.b64encode(frame).decode()})
    endpoint = "video" if video else "visual"
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/{endpoint}",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    deadline = time.monotonic() + 20
    while True:
        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                return json.load(response)
        except urllib.error.HTTPError as exc:
            if video and exc.code == 409 and time.monotonic() < deadline:
                time.sleep(0.04)
                continue
            if exc.code != 429 or time.monotonic() >= deadline:
                raise
            time.sleep(0.5)


def decode(raw):
    fenced = re.fullmatch(
        r"```(?:json)?\s*(.*?)\s*```", raw.strip(), re.DOTALL | re.IGNORECASE
    )
    if fenced:
        raw = fenced[1]
    # Handle a model emitting multiple arrays, but re-observe after each action.
    try:
        actions = json.loads(raw)
    except json.JSONDecodeError:
        actions = json.loads("[" + raw + "]")
    if actions == {"done": []}:
        return ["done"]
    if (
        isinstance(actions, list)
        and actions
        and all(isinstance(a, list) for a in actions)
    ):
        return actions[0]
    return actions
