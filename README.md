# SkyDrift

SkyDrift controls a Windows desktop from speech or text. The Windows client
and gateway are Go binaries. Python runs only on the inference host.

- The client captures the desktop, reads Windows UI Automation controls,
  checks proposed actions and sends keyboard or mouse input.
- KCP exchanges WebRTC connection information. Ordered Pion WebRTC data
  channels carry audio, screenshots, continuous H.264 video and replies.
- The gateway checks video freshness and calls a local Qwen3-Omni worker.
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

Use a CUDA GPU, CUDA-enabled PyTorch, Transformers with Qwen3-Omni support
and a local Qwen3-Omni-30B-A3B-Instruct checkpoint. Run the worker from
the repository root in the model environment.

~~~bash
python -m pip install numpy pillow fastapi uvicorn av
export OMNI_MODEL=/path/to/Qwen3-Omni-30B-A3B-Instruct
python deploy/omni.py
~~~

Keep the worker on loopback port 18934. In a second terminal start the
gateway. Set the variables to the two trusted peers' Tailscale IPv4 addresses.

~~~bash
./bin/gateway --ip "$GATEWAY_IP" --peer "$DESKTOP_IP"
~~~

Both binaries default to loopback. Remote use requires direct UDP connectivity
between the peers, including KCP signaling on port 18935 and dynamic WebRTC
ports. Use a trusted private network with access restricted to these peers.
The signaling channel relies on the underlying network for authentication.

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
