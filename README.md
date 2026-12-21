# SkyDrift

SkyDrift lets you control a Windows desktop by voice or text. The client
sends audio, screenshots and UI metadata to Qwen3-Omni over SSH. It checks
each proposed action locally before sending keyboard or mouse input.

## Inference host

Use a Linux host with an NVIDIA GPU, CUDA-enabled PyTorch, Transformers with
Qwen3-Omni support, and a local Qwen3-Omni-30B-A3B-Instruct checkpoint.
Activate the Python environment and run these commands from the repository root.

~~~bash
python -m pip install numpy pillow fastapi 'uvicorn[standard]' av
export OMNI_MODEL=/path/to/Qwen3-Omni-30B-A3B-Instruct
python deploy/omni.py
~~~

Keep the service bound to `127.0.0.1:18934`. Configure SSH key access from
Windows to a trusted host. The client opens a tunnel using the SSH alias
`skydrift-host` by default. Define this alias in your SSH configuration or
pass `--host HOST` to either client.

## Windows client

Install uv, Python 3.12 or later and OpenSSH. Close sensitive windows and
run the preview from the repository root. It converts your goal to speech,
sends the observation to the host and prints the first proposed action
without controlling the desktop.

~~~powershell
uv run general/desktop.py --goal "Open Notepad"
~~~

For live input, open a blank document and focus it during the countdown.

~~~powershell
uv run general/desktop.py --live --delay 5 --goal "Type Hello in this document"
~~~

Press Esc or move the pointer to interrupt. Stopping the client leaves
previous actions in place. Verify the result in the application.

For continuous voice control, run the following on an isolated desktop.
Nearby speech can trigger actions without a wake word.

~~~powershell
uv run general/realtime.py --session work --live --video --microphone --speak
~~~

See [Desktop sessions](general/SESSIONS.md) for pause, resume, memory and
the JSONL event interface. Screenshots, audio and traces can remain in
`bin/`. Session state is plaintext under `%LOCALAPPDATA%\SkyDrift\sessions`.
Keep these files private.

## Go services

The Go tools are independent of the Python desktop client. Use
`go run ./cmd/server -h` for the local event server and `go run ./cmd/voice -h`
for the voice client and gateway. The separate ASR and planner services use
`deploy/run-asr.sh` and `deploy/planner.py`. Set `OMNI_ROOT` to the SGLang-Omni
installation and `ASR_MODEL` and `PLANNER_MODEL` to the local model directories.

## Tests

Run on Windows with Go 1.26.2 or later and uv. These checks require no model
server or live desktop input.

~~~powershell
go test ./...
uv run --with pywin32 --with pillow --with comtypes python general/test_desktop.py
~~~
