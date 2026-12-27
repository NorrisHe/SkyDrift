# SkyDrift

Low-latency voice and vision agent for Windows desktops.

## Architecture

| Path | Runs on | Role |
|---|---|---|
| `cmd/skydrift`, `internal/desktop` | Windows | Native GUI + click-through floating HUD, full-screen transparent annotation overlay (circle/box/arrow/path/text/recolor), embedded GTCRN neural denoiser + 3D-Speaker CAM++ voiceprint lock + WASAPI Loopback system AEC, H.264 screen stream + SSIM reuse, UI Automation tree, safety guards, and input execution. |
| `cmd/gateway`, `internal/rtc` | Linux GPU | KCP signaling + ordered Pion WebRTC data channels, H.264 frame buffering, and LRU peer tracking. |
| `worker/` | Linux GPU | FastAPI worker (`basalt_worker.py`) orchestrating streaming ASR (`run-asr.sh`), Basalt VLM, H.264 decoding, adaptive thinking, and speculative prefill with animated-stream backoff. |
| `tests/e2e/` | Windows | Optional Playwright long-task benchmark runner. |

## Quick Start

Requires Go 1.26.2+, Python 3.11+, a Linux GPU host, and a Windows x64 desktop reachable over a trusted private network (for example Tailscale UDP).

### 1. Linux GPU host

Install worker dependencies and build the gateway (or cross-compile with `GOOS=linux GOARCH=arm64` / `amd64`):

```bash
pip install numpy pillow fastapi 'pydantic>=2' uvicorn av httpx 'websockets>=14'
CGO_ENABLED=0 go build -trimpath -ldflags="-s -w" -o bin/gateway ./cmd/gateway
```

Start the four services (keep the three model endpoints on `127.0.0.1`):

```bash
# 1) Streaming ASR (:18931) via realtime-enabled SGLang-Omni
OMNI_ROOT=/path/to/sglang-omni ASR_MODEL=/path/to/Qwen3-ASR-1.7B bash worker/run-asr.sh

# 2) Vision LLM (:18932) via Basalt (stock binary works; see optional MoE patch below for lower latency on small prefills)
basalt serve --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --alias qwen4-35b-a3b --host 127.0.0.1 --port 18932 \
  --kv nvfp4 --ple-io ram --max-context 16384 --max-running 3 --vision dynamic

# 3) Python inference worker (:18934)
python -m uvicorn --app-dir worker basalt_worker:app --host 127.0.0.1 --port 18934

# 4) WebRTC gateway (:18935)
./bin/gateway --ip "$GATEWAY_IP" --peer "$DESKTOP_IP"
```

#### Optional: Basalt MoE routing patch

Stock Basalt works out of the box, but its default MoE thresholds (`FP4_MIN_TOKENS=1024`, `g_stream_all_min=2048`) fall back to CPU routing on typical SkyDrift prefill lengths. From a built Basalt CUDA 13 Release checkout at revision `03718b9a0848be2d71a2899b89dfb80c096b8758`, run:

```bash
python3 /path/to/SkyDrift/worker/patch_basalt_moe.py
```

This lowers both thresholds to `256` and links an isolated `bin/basalt-skydrift` binary without touching the stock `bin/basalt` or source tree. Launch `bin/basalt-skydrift` with the exact same `serve` arguments.

### 2. Windows desktop client

Build the standalone GUI executable (`CGO_ENABLED=0`; uses native Windows WebView2, UI Automation, WinMM, SAPI, and Media Foundation):

```powershell
$env:CGO_ENABLED = '0'
go build -trimpath -ldflags="-s -w -H=windowsgui" -o bin/skydrift.exe ./cmd/skydrift
```

Double-click `bin\skydrift.exe` (or run `.\bin\skydrift.exe --ui`) to open the console, configure `DESKTOP_IP` and `GATEWAY_IP`, and connect. Minimize to the tray to use the topmost capture-excluded floating HUD. Press `Esc` or move the pointer to interrupt execution immediately.

## CLI & Sessions

Preview a single proposed action without sending input, or run live tasks directly from PowerShell:

```powershell
$net = @('--ip', $env:DESKTOP_IP, '--peer', $env:GATEWAY_IP)
.\bin\skydrift.exe @net --goal "Open Notepad"
.\bin\skydrift.exe @net --live --delay 4 --goal "Type Hello"
.\bin\skydrift.exe @net --session work --live --video --microphone
```

- **Session checkpoints**: Stored in `%LOCALAPPDATA%\SkyDrift\sessions\desktop-<name>.json`. Manage with `--status`, `--pause`, `--resume --live`, `--cancel`, `--forget`, `--remember "key=val"`, and `--forget-key key`.
- **Realtime JSONL mode**: Pass `--realtime` (implied by `--microphone` or `--audio-input`) to exchange JSONL events over stdin/stdout (`response.create`, `response.get`, `response.pause`, `response.resume`, `response.cancel`, `response.replace`, `input_audio_buffer.append`). Closing stdin stops the session.
- **Safety & audio**: Only the client executes desktop input. Resume checks foreground window handle and process. `--speak` enables Windows SAPI replies with client-side 3A DSP (AEC/NS/AGC); headphones are still recommended for voice barge-in.

## Verification

### Go unit & integration tests (Windows, no GPU or desktop input required)

```powershell
$packages = go list -f '{{if or .TestGoFiles .XTestGoFiles}}{{.ImportPath}}{{end}}' ./...
foreach ($package in $packages) {
    $exe = Join-Path $PWD ("bin/tests/" + $package + ".test.exe")
    go test -c -o $exe $package
    & $exe '-test.count=1' '-test.timeout=2m'
}
```

### Worker offline tests

```bash
python -m unittest discover -s worker/tests -t worker
```

### Optional Playwright long-task replay

Requires `DESKTOP_IP` and `GATEWAY_IP`. The self-contained `essay` task (open Notepad, write a ~500-character story, rename the protagonist via `Ctrl+H`, save) runs without external pages; `mail`, `wiki`, and `mine` also require `SGLIVE_PAGES` and 16 kHz mono PCM16LE fixtures in `SKY_PCM`:

```powershell
go build -o bin/ahead_bridge.exe ./tests/e2e
uv run --with playwright --with numpy --with pillow --with av --with httpx python tests/e2e/run.py bin/results.json essay
```

## License

SkyDrift is licensed under [Apache-2.0](LICENSE). External inference engines and model weights are distributed under their own licenses.
