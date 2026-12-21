# Desktop sessions

Follow the [setup instructions](../README.md) first. Run these commands from
the repository root on an unlocked Windows desktop. Starting or resuming a
named task requires `--live`. For a preview, omit `--session` and `--live`.

## Start, pause and resume

~~~powershell
uv run general/desktop.py --session work --remember "Project code is LIME"
uv run general/desktop.py --session work --live --delay 4 --goal "Type the project code in this blank note and save it."
~~~

Switch to the target window during the countdown. Press Esc or move the
pointer to interrupt. From a second terminal you can also run these commands
individually. Bringing the terminal forward can itself pause the task.

~~~powershell
uv run general/desktop.py --session work --pause
uv run general/desktop.py --session work --status
uv run general/desktop.py --session work --live --delay 4 --resume
~~~

Resume checks the foreground window handle, process and title, then takes a
new screenshot. Return to the original tab first. Identical titles can still
hide a document change. A renamed document or an older checkpoint without
a title may require a new goal. Pausing preserves changes already made.

On a normal pause during typing, the checkpoint records how many characters
Windows received. Resume asks the model to check the caret and complete the
missing text. Verify the result if focus moved or the app transformed input.
An abrupt process exit may leave the character count unknown.
A late inference response is discarded. The server may finish computing it.

A new live goal or PCM file under the same name replaces the old task.
Restate the complete new goal. Only explicit notes carry over. Use
`--keyboard-only` again on replacement. Resume retains that restriction.
Use `--cancel` to discard unfinished work while keeping notes or `--forget`
to clear both. Neither command removes screenshots, audio or traces in
`bin`, or changes documents. Avoid running multiple live sessions at once.

Session JSON is plaintext in `%LOCALAPPDATA%\SkyDrift\sessions`. A named
session sends its notes, recent actions and task facts to the configured
Omni host as context alongside audio and screenshots. Do not store secrets.
Up to 12 explicit notes of 200 characters each are retained. The model's
own observations expire at completion, replacement or cancellation.
PCM tasks need the saved audio under `bin` to resume.

## Update saved notes

Use a named note for a fact that changes. Keys are case-insensitive and accept
up to 48 letters, digits, dots, underscores or hyphens. Plain notes remain
separate. Editing notes pauses a running task so stale responses are dropped.
Use `--resume --live` when ready. Removing a note leaves task history intact.

~~~powershell
uv run general/desktop.py --session work --remember "project=LIME"
uv run general/desktop.py --session work --remember "project=BLUE"
uv run general/desktop.py --session work --status
uv run general/desktop.py --session work --forget-key project
~~~

## Persistent local event channel

Launch one process per desktop from the repository root. Use a trusted client
with piped stdin and stdout. The process has live keyboard and mouse access.
Choose `--keyboard-only` to restrict pointer actions. Keep the input pipe open.
EOF pauses the current task. Run only one live driver on a Windows desktop.

~~~powershell
uv run general/realtime.py --session work --live --delay 4
~~~

Write one UTF-8 JSON object per line and read events concurrently. The first
event is `session.created`. Every client event needs a unique `event_id`.
Each server event carries its own event ID and an increasing sequence number.
The first request below returns `response.created` with a response ID before
speech synthesis or inference. Substitute the returned ID in later events.

~~~jsonl
{"type":"response.create","event_id":"a","response":{"input":"Save the current note","reply":"async"}}
{"type":"response.get","event_id":"b","response_id":"resp_EXAMPLE"}
{"type":"response.pause","event_id":"c","response_id":"resp_EXAMPLE"}
{"type":"response.resume","event_id":"d","response_id":"resp_EXAMPLE","response":{"reply":"deferred"}}
~~~

Resume creates a new ID. Omit the previous ID to resume a session after
restarting the process. Use the new ID to collect a deferred reply.

~~~jsonl
{"type":"response.reply","event_id":"e","response_id":"resp_NEW"}
~~~

| Reply mode | When the client emits `response.output_text.done` |
| --- | --- |
| immediate (default) | One result as soon as the task ends |
| async | An acknowledgement followed by the result |
| deferred | On the first `response.reply` after completion |
| silent | Never. Use `response.get` to inspect the result |

The text event's `phase` is `acknowledgement` or `result`. Each delivered
action produces `response.progress`. A single `response.done` ends the run.
Its status is completed, incomplete, cancelled, paused or failed. Completed
means the model declared completion. Verify the actual output independently.
The trace path and loop duration are included when a run report is available.
A snapshot from `response.get` includes any stored output even in silent mode.

Use `response.cancel` with the active ID to discard unfinished work.
Use `response.replace` with that ID and a fresh response.input to replace it.
A second create while busy is rejected. A retry of the same create, replace
or resume event returns its snapshot. Reusing the ID with changed data yields
an error. The last 128 accepted requests are held in process memory. After
a restart only the named session checkpoint survives.

## Live speech and desktop video

Use headphones and one active display. Focus the intended app before speaking.
Video requires PyAV and WebSocket support on the inference host.

~~~powershell
uv run general/realtime.py --session work --live --video --microphone --speak
~~~

Choose any combination of `--video`, `--microphone` and `--speak`. Keep stdin
open during capture. Close it or stop the client to end capture.

- `--video` shares the entire display, even between tasks, through an SSH
  tunnel. DXGI feeds low-latency H.264 at a target of 10 fps, fitted to
  1280 x 960 and aligned to 32 pixels. The server keeps the latest two RGB
  frames in memory. Each decision waits for two fresh frames and passes
  them as a video to Omni. Capture continues during inference. A broken stream
  stops dispatch. Video mode does not send PNGs or write PNG evidence.
- `--microphone` listens continuously on the default input. Local WebRTC VAD
  detects speech, stops playback and temporarily blocks desktop input. After
  500 ms of silence, Omni classifies the utterance. It can pause, resume,
  cancel or replace a task. Brief acknowledgements and unrelated speech
  release the block. Keep each turn under 28 seconds. Nearby speech can
  trigger actions because the client has no wake word or speaker verification.
- `--speak` reads acknowledgement and result text with Windows SAPI. Install
  a Chinese desktop voice for Chinese replies. The events
  `output_audio_buffer.started`, `.cleared` and `.stopped` track playback.
- With both microphone and speech enabled, SkyDrift uses Windows duplex
  capture and playback, preferably WASAPI. The same 16 kHz mono samples
  sent to the output are fed to WebRTC APM in 10 ms blocks for acoustic
  echo cancellation. The reference covers SkyDrift speech only. Sound from
  other programs can still trigger interruptions. Noise suppression, high-pass
  filtering and automatic gain control also run in microphone-only mode.
  The `input_audio_buffer.processing` event reports the enabled stages and
  estimated device delay. The app respects the system mute setting.
- A host application can substitute `--audio-input` for the microphone and send
  `input_audio_buffer.append` events with a unique `event_id` and Base64 audio.
  Use mono signed PCM16 little-endian at 16 kHz, 1 to 50 blocks of 20 ms per
  event. Include trailing silence for turn detection. Listen for
  `input_audio_buffer.speech_started`, `.speech_stopped` and `.committed`.

Only enable live control where sharing the display and speech with the host
is appropriate. The desktop run directory can retain task audio and action
traces. Pausing a task leaves the selected media streams open.
