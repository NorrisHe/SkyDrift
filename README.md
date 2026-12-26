# SkyDrift

SkyDrift controls a Windows desktop from speech or text. The Windows client
and gateway are Go binaries. Python runs the inference worker and optional test harness.

- The client captures the desktop, reads Windows UI Automation controls,
  checks proposed actions and sends keyboard or mouse input.
- KCP exchanges WebRTC connection information. Ordered Pion WebRTC data
  channels carry audio, screenshots, continuous H.264 video and replies.
- The gateway checks video freshness and calls the local streaming ASR and Basalt worker.
  Only the client can commit desktop actions.

## Build

Use Go 1.26.2 or later. Build the Windows x64 client in PowerShell.

~~~powershell
$env:CGO_ENABLED = '0'
go build -trimpath -ldflags="-s -w" -o bin/skydrift.exe ./cmd/skydrift
~~~

Distribute `skydrift.exe` on its own. It uses Windows UI Automation,
SAPI and WinMM. Video also requires Windows Media Foundation.

Build the gateway on the Linux GPU host or cross-compile it for the target
architecture with `GOOS=linux` and `GOARCH=amd64` or `GOARCH=arm64`.

~~~bash
CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o bin/gateway ./cmd/gateway
~~~

## Inference host

Use Qwen3-ASR-1.7B in a realtime-enabled SGLang-Omni installation and
a vision-capable Basalt Qwen4-35B-A3B pack. Start these processes in separate
terminals. Keep all model endpoints on loopback.

~~~bash
OMNI_ROOT=/path/to/sglang-omni ASR_MODEL=/path/to/Qwen3-ASR-1.7B bash deploy/run-asr.sh
basalt serve --model /path/to/Qwen4-35B-A3B-NVFP4.basalt --alias qwen4-35b-a3b --host 127.0.0.1 --port 18932 --kv nvfp4 --ple-io ram --max-context 16384 --max-running 2 --vision dynamic
python -m pip install numpy pillow fastapi 'pydantic>=2' uvicorn av httpx 'websockets>=14'
python -m uvicorn --app-dir deploy basalt_worker:app --host 127.0.0.1 --port 18934
~~~

Use Python 3.11+ and one worker process. Realtime mode sends PCM16LE chunks
during speech. The complete PCM is authoritative at commit. A missing stream
falls back to whole-utterance recognition. Only final transcripts are classified.
The worker caches up to 32 transcripts by audio digest for reuse within five
minutes. Video prewarming puts the image before the task text. After a successful
client SSIM check, the gateway can reuse one pinned frame group per stream.
With realtime video, the client takes a read-only UI snapshot at speech onset.
Partial ASR segments can start one candidate action at a time. After 80 ms of
quiet the client starts classification. Resumed speech invalidates the request.
Microphone turns default to 400 ms. A confirmed short control can end at
180 ms and a short navigation command at 260 ms. An unfinished clause can
extend the wait to 650 ms. These are heuristic thresholds. A late classifier
cannot shorten time already spent waiting. Continuous PCM input retains
its one-second boundary for pauses between synthesized sentences.

Drafts expire after eight seconds and are consumed once. Reuse requires the
same PCM digest, stream, pinned timestamp, encoded image digest, live instruction
and matching final transcript. Only a closed set of navigation commands
ignores case and terminal punctuation. Spelled names and email cues trigger
an independent final ASR pass over the original PCM. This adds latency.
A miss falls back to foreground generation. The
client still validates actions before execution.

Rebuild both Go binaries together. The legacy Omni worker remains in deploy/omni.py.

Start the gateway. Set the variables to the two trusted peers' Tailscale IPv4 addresses.

~~~bash
./bin/gateway --ip "$GATEWAY_IP" --peer "$DESKTOP_IP"
~~~

Both binaries default to loopback. Remote use requires direct UDP connectivity
between the peers, including KCP signaling on port 18935 and dynamic WebRTC
ports. Use a trusted private network with access restricted to these peers.
The signaling channel relies on the underlying network for authentication.

### Post-action video pipeline

The Windows video client briefly increases capture frequency after an input.
During the 250 ms settling interval it can ask the Basalt worker to start the
next prediction. Only a confirming request can receive an action. It requires
a newer frame with matching image digest, instruction, audio and transcript
on the same stream and step to reuse work. Otherwise inference runs again.
The gateway keeps the latest utterance per active video stream so subsequent
steps can send its SHA-256 digest over WebRTC. On a miss the client resends
the audio. Deploy the gateway and worker together before updating clients.

See [long-task replay](e2e/longtasks/README.md) for the sequential control.

For an optional GB10 build, see [MoE routing](deploy/moe/README.md).

## Windows client

Set the corresponding PowerShell environment variables. Close sensitive
windows before starting. Preview sends audio, a screenshot and UI metadata
to the model and prints its first proposed action without sending input.

~~~powershell
$network = @('--ip', $env:DESKTOP_IP, '--peer', $env:GATEWAY_IP)
.\bin\skydrift.exe @network --goal "Open Notepad"
~~~

To enable input, open a blank document and focus it during the countdown.

~~~powershell
.\bin\skydrift.exe @network --live --delay 5 --goal "Type Hello in this document"
~~~

For a continuous voice session, use an isolated desktop and headphones.

~~~powershell
.\bin\skydrift.exe @network --session work --live --video --microphone --speak
~~~

Press Esc or move the pointer to interrupt input. Verify the outcome in the
application. Stopping the client leaves previous actions in place. Nearby
speech can trigger actions. Video shares the entire display until you close
the session. Read [Desktop sessions](docs/SESSIONS.md) for storage, resume
and JSONL controls.

## Other commands

`cmd/server` provides local event replay. `cmd/voice` provides the separate
PCM-to-notes and Paint protocols. Its optional ASR and planner workers use
`deploy/run-asr.sh` and `deploy/planner.py`. Set `OMNI_ROOT` to the SGLang-Omni
installation and `ASR_MODEL` and `PLANNER_MODEL` to their model directories.

## Windows tests

Compile each package to a stable path before running it. Tests use local
network sockets, synthetic frames and audio, and an in-memory speech stream.
Normal tests require no GPU, microphone or desktop input.

~~~powershell
$packages = go list -f '{{if or .TestGoFiles .XTestGoFiles}}{{.ImportPath}}{{end}}' ./...
if ($LASTEXITCODE) { throw 'go list failed' }
foreach ($package in $packages) {
    $exe = Join-Path $PWD ("bin/tests/" + $package + ".test.exe")
    go test -c -o $exe $package
    if ($LASTEXITCODE) { throw "Build failed: $package" }
    & $exe '-test.count=1' '-test.timeout=2m'
    if ($LASTEXITCODE) { throw "Test failed: $package" }
}
~~~

## Worker tests

With the worker dependencies installed, run the offline tests from the repository root.

~~~bash
python -m unittest discover -s deploy
~~~

## License

SkyDrift is licensed under [Apache-2.0](LICENSE). External inference engines,
model weights and test fixtures are distributed separately under their own licenses.
