# Desktop sessions

Follow the [setup instructions](../README.md) first. Add `--ip` and `--peer` to network commands for a remote gateway. Run these commands from
the repository root on an unlocked Windows desktop. Starting or resuming a
named task requires `--live`. For a preview, omit `--session` and `--live`.

## Start, pause and resume

~~~powershell
.\bin\skydrift.exe --session work --remember "Project code is LIME"
.\bin\skydrift.exe --session work --live --delay 4 --goal "Type the project code in this blank note and save it."
~~~

Switch to the target window during the countdown. Press Esc or move the
pointer to interrupt. From a second terminal you can also run these commands
individually. Bringing the terminal forward can itself pause the task.

~~~powershell
.\bin\skydrift.exe --session work --pause
.\bin\skydrift.exe --session work --status
.\bin\skydrift.exe --session work --live --delay 4 --resume
~~~

Resume checks the foreground window handle, process and title, then takes a
new screenshot. Return to the original tab first. Identical titles can still
hide a document change. A renamed document or an older checkpoint without
a title may require a new goal. Pausing preserves changes already made.

When typing stops mid-action, the client records the intended text and the number of characters delivered when available. Verify the caret and text before resuming. A late inference response is discarded. The server may finish computing it.

A new live goal or PCM file under the same name replaces the old task.
Restate the complete new goal. Only explicit notes carry over. Use
`--keyboard-only` again on replacement. Resume retains that restriction.
Use `--cancel` to discard unfinished work while keeping notes or `--forget`
to clear both. Neither command undoes desktop input or deletes documents. Use one live session per desktop.

Session files are plaintext under `%LOCALAPPDATA%\SkyDrift\sessions`.
The Go client uses `desktop-<name>.json`. If absent, it reads the original
`session-<name>.json` without modifying it. Stop the old client first.
Resume requires the same window. Text goals are synthesized again. For
voice goals, restore the original `bin/desktop-*/goal.pcm` before resuming.
After a successful import the new file takes precedence. Forgetting a task
does not erase the original file or recording. A paused session keeps
the audio needed to resume. Notes and recent actions accompany requests.
Keep secrets out of notes. The client retains at most 12 notes of 200
characters each.

## Update saved notes

Use a named note for a fact that changes. Keys are case-insensitive and accept
up to 48 letters, digits, dots, underscores or hyphens. Plain notes remain
separate. Editing notes pauses a running task so stale responses are dropped.
Use `--resume --live` when ready. Removing a note leaves task history intact.

~~~powershell
.\bin\skydrift.exe --session work --remember "project=LIME"
.\bin\skydrift.exe --session work --remember "project=BLUE"
.\bin\skydrift.exe --session work --status
.\bin\skydrift.exe --session work --forget-key project
~~~

## Persistent local event channel

Launch one process per desktop from the repository root. Use a trusted client
with piped stdin and stdout. The process has live keyboard and mouse access.
Choose `--keyboard-only` to restrict pointer actions. Keep the input pipe open.
EOF pauses the current task. Run only one live driver on a Windows desktop.

~~~powershell
.\bin\skydrift.exe --realtime --session work --live --delay 4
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
The response includes the number of decisions and a termination reason.
A snapshot from `response.get` includes any stored output even in silent mode.

Use `response.cancel` with the active ID to discard unfinished work.
Use `response.replace` with that ID and a fresh response.input to replace it.
A second create while busy is rejected. A retry of the same create, replace
or resume event returns its snapshot. Reusing the ID with changed data yields
an error. The last 128 accepted requests are held in process memory. After
a restart only the named session checkpoint survives.

## Live speech and desktop video

~~~powershell
.\bin\skydrift.exe --session work --live --video --microphone --speak
~~~

Keep stdin open. Each option can be used independently with `--realtime`.
Selecting `--microphone` or `--audio-input` already starts realtime mode.

- `--video` shares one entire active display continuously, including while
  paused. Windows Media Foundation encodes H.264 at a target of 10 fps.
  The Go gateway keeps a bounded group of frames. Each decision requires
  two new frames. The GPU worker decodes the group and uses the latest pair.
- `--microphone` captures mono speech at 16 kHz. Speech interrupts playback
  and freezes input until the model classifies the turn. Keep turns under
  28 seconds and allow up to 650 ms of silence (400 ms default, 180–260 ms for short commands). There is no wake word or speaker
  verification. Nearby speech may trigger actions.
- `--speak` uses Windows SAPI. The Go audio processor uses a playback
  reference, adaptive echo filtering, noise gating and gain control.
  Only audio played by this client is available as an echo reference.
  Use headphones when testing voice interruptions.
- `--audio-input` accepts `input_audio_buffer.append` events with a unique
  `event_id` and Base64 `audio`. Send 1 to 50 complete 20 ms blocks of
  16 kHz mono PCM16LE per event. End each turn with one second of silence
  within the 28-second limit. A stream that stops after at least 500 ms of
  silence also ends the turn after 150 ms without another chunk.

Closing stdin stops the session. Use Ctrl+C to interrupt a running client.
