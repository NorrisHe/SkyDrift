# SkyDrift

Low-latency voice and vision agent for Windows desktops.

## Highlights

- **Native Windows GUI & Capture-Excluded HUD**: Single zero-CGO executable (`-H=windowsgui`) with a WebView2 telemetry console, system-tray minimize, and a topmost Dynamic Island-style floating HUD hidden from screen capture (`WDA_EXCLUDEFROMCAPTURE`) and temporarily click-through (`WS_EX_TRANSPARENT`) during AI pointer/scroll actions.
- **Full-Screen Screen Annotation Overlay**: Transparent, click-through GDI overlay driven by `["annotate", {...}]` and `["clear"]` actions supporting `circle`, `box`, `arrow`, `path`, multi-line `text` callouts (up to 600 runes), and screen tinting/recoloring (`style`).
- **Interactive Timeline Waterfall**: Per-turn and per-step latency breakdown (`VAD` / `Intent` / `SSIM` / `VLM` / `Exec`) with clickable detail drawers showing the ASR transcript, full output Action JSON (with one-click copy), target window, and cache hit tags.
- **Embedded Local Audio Shield (Zero-CGO ONNX)**:
  - **WASAPI Loopback System AEC**: Captures default speaker output in real time (resampled to 16 kHz mono) and feeds a 512-tap NLMS echo canceller alongside SAPI playback cancellation.
  - **GTCRN Neural Speech Enhancement**: Embedded 523 KB streaming 16 kHz denoiser (`internal/desktop/models/gtcrn_simple.onnx`) runs ahead of VAD to suppress external speaker music and background chatter.
  - **3D-Speaker CAM++ Voiceprint Lock**: Embedded 27 MB speaker verification model (`internal/desktop/models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx`, Kaldi 80-dim Fbank + 192-d cosine similarity) with guided local enrollment in Settings (stay quiet during the 1.3-second noise calibration, then read for 4 seconds). Enrollment and live verification share playback echo cancellation, denoising, voice detection and gain control. Re-enroll after upgrading or changing audio settings. With the lock enabled, local verification starts after 400 ms of voiced blocks and retries on the accumulated segment at 800 and 1200 ms. Early release requires the configured similarity threshold and a minimum of 0.60 at 400 ms or 0.56 at 800 ms. Each verified prefix can reach streaming ASR and listen-ahead before final approval. The client checks the remaining speech and the whole utterance before committing intent. A rejection requests cleanup but cannot retract uploaded audio. Short windows can misidentify voices, especially when speakers overlap. Initialization failure stops startup and verification errors discard the utterance. Screen streaming is independent.
  - All ONNX models are compiled into `skydrift.exe` via `//go:embed` and executed through Windows' built-in `onnxruntime.dll` (`CreateSessionFromArray`) with no runtime downloads or CGO.
- **Safety & Desktop Grounding**: Client-only input execution, UI Automation tree snapshots, foreground window/process checks on resume, keyboard-only safe mode, Windows 11 Store app path resolution (`System32`, `%LOCALAPPDATA%\Microsoft\WindowsApps`, `PATH`), and instant user barge-in (`Esc` or mouse movement).

## Latency & Scheduling Optimizations

- **KCP + Pion WebRTC Transport**: Fast private-network signaling over tuned KCP (`5ms` nodelay interval, `128` send/receive windows) paired with ordered WebRTC data channels (`64 KiB` chunk framing, `4 MiB` SCTP receive buffer, `sync.Pool` zero-copy frame buffers), server-side H.264 frame buffering, and LRU peer eviction in the gateway.
- **Native `896x640` H.264 Stream + Tile SSIM Reuse**: Direct Windows capture scaling to the VLM's `896x640` budget (reusable NV12 buffer, hardware-accelerated Media Foundation H.264 encoding, eliminating redundant server-side resizing) combined with grid SSIM comparison (`>= 0.99` per tile) to reuse unchanged visual prefills across turns.
- **Speech-Time Speculative Prefill & 2D ViT-Only Pre-Warming**: `/preencode` warms the visual prefix during speech with animated-scene backoff (`15s`), and after each desktop action asynchronously pre-warms `basalt-vision` via `POST /v1/vision/warm` (backed by `/dev/shm` tmpfs) so fresh screenshots hit the vision cache in `~3ms` (`media_ms`) without blocking `basalt-moe`.
- **System-Prompt KV Pinning & Dedicated Vision Sidecar**: Hoists the static desktop schema into `SYSTEM` so Basalt (`--prompt-cache-root 128`) pins and reuses the entire system prefix (~740 tokens) across brand-new screenshots and `/intent` requests, while `--vision 0` runs a persistent GPU `basalt-vision` sidecar.
- **Post-Action Burst Frame Reuse & Perceptual Ahead Pipelining**: Reuses freshly arrived post-action H.264 frames directly, matches speculative `Ahead` frames via fast `64x40` block perceptual similarity (tolerating caret blinks and H.264 drift while rejecting real UI changes), bounds stateless UIA tree walks to `25ms` (`depth <= 8`), and adaptively backs off on animated streams.
- **Compact Action Grammar & Resilient Parsing**: Short JSON-array action primitives (`click`, `double`, `right`, `drag`, `draw`, `type`, `key`, `scroll`, `launch`, `remember`, `wait`, `annotate`, `clear`, `refused`, `failed`, `done`) minimize decoding tokens compared to verbose tool-call schemas, with Catmull-Rom multi-stroke curve smoothing for drawing apps, worker-side format normalization, and rejected-raw logging.
- **Context-Aware Two-Brain Intent Gating (`/intent`) & Zero-Latency Shortcuts**: Fast-paths unmistakable imperative desktop commands, `PAUSE`/`CANCEL`/`RESUME`/`BACKCHANNEL`, and Step-1 zero-coordinate actions (e.g. app launches, scroll, back, undo, save, clear annotations) in `<1ms` without waking the VLM, while routing ambiguous follow-ups (e.g. `"第一个用户"`) and chatter through the prefix-cached Qwen4 classifier conditioned on 30 seconds of task context.
- **Adaptive Thinking & Long-Text Budget**: Fast non-thinking path for routine clicks and guarded `listen-ahead`, selective reasoning for complex steps, expanded token budgets (`800` tokens + truncation retry) for long-form writing, and `Ctrl+H` Find & Replace guidance.
- **Direct Text Goal Path**: Typed commands bypass SAPI-to-ASR audio roundtrips and go straight to planning.
- **Optional Basalt CUDA Operator Fusion & MoE Routing Patches (`worker/patch_basalt_vision.py`, `worker/patch_basalt_moe.py`)**:
  - **Vision Encoder Fusion**: Smem-union `cp.async` + `ldmatrix` FlashAttention (`BK=64`, 22.5 KB smem for 4 blocks/SM), cuBLASLt fused `W_up + bias + GELU -> BF16`, FP32-residual `W_o`/`W_down` accumulation + fused 128-bit `float4` bias+LayerNorm, vectorized `float4`/`uint2` FP32 QKV+RoPE epilogue, and `POST /v1/vision/warm` sidecar pre-warming (`63.96 -> 46.58ms` GPU/frame, `cos=0.999966`).
  - **MoE Routing & QSA Post-Attention Fusion**: Lowers MoE GPU routing thresholds (`FP4_MIN_TOKENS` and `g_stream_all_min` from 1024/2048 to 256) and fuses `fwht256` + QSA gate + `Q8_1` quantization into a single register-only warp kernel (`fwht256_gate_q8_1_kernel`, bit-identical greedy parity, `-2,340` launches per 32-token decode).

## Architecture

| Path | Runs on | Role |
|---|---|---|
| `cmd/skydrift`, `internal/desktop` | Windows | Native WebView2 GUI + click-through floating HUD, full-screen transparent annotation overlay, embedded GTCRN neural denoiser + CAM++ voiceprint lock + WASAPI loopback AEC, Media Foundation H.264 stream + SSIM reuse, UI Automation tree, safety guards, and input execution. |
| `cmd/gateway`, `internal/rtc` | Linux GPU | KCP signaling + ordered Pion WebRTC data channels, H.264 frame buffering, and LRU peer eviction. |
| `worker/` | Linux GPU | FastAPI worker (`basalt_worker.py`) orchestrating streaming ASR (`run-asr.sh`), Basalt VLM, H.264 decoding, context-aware `/intent`, adaptive thinking, and speculative `/preencode` with animated-stream backoff. |
| `tests/e2e/` | Windows | Optional Playwright long-task benchmark runner (including self-contained 500-char `essay` and multi-color `paint` flower tests). |

Update the worker, gateway and client together for speech discard support. Only `done` reports model completion. Unsafe requests return `refused` and unfinished tasks can return `failed`. Neither counts as success.

The Windows client checks foreground and UI Automation target processes, sensitive control labels, and shortcuts before input. Recognized terminal, security, payment, send and destructive actions are refused for manual handling. These checks depend on visible labels and process identity and cannot guarantee detection in arbitrary applications. The client checks up to eight consecutive clicks for alternating targets or a third visit to one target (within three normalized units), allowing three initial clicks on a stepper. It requests a fresh frame and replans once before pausing a persistent loop.

## Quick Start

Requires Go 1.26.2+, Python 3.11+, a Linux GPU host, and a Windows 11 x64 desktop reachable over a trusted private network (for example Tailscale UDP).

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

# 2) Vision LLM (:18932) via Basalt (stock binary works; --vision 0 uses the persistent GPU basalt-vision sidecar and --prompt-cache-root 128 pins the system prompt KV prefix)
basalt serve --model /path/to/Qwen4-35B-A3B-NVFP4.basalt \
  --alias qwen4-35b-a3b --host 127.0.0.1 --port 18932 \
  --kv nvfp4 --ple-io ram --max-context 16384 --max-running 3 \
  --vision 0 --prompt-cache-root 128

# 3) Python inference worker (:18934)
python -m uvicorn --app-dir worker basalt_worker:app --host 127.0.0.1 --port 18934

# 4) WebRTC gateway (:18935)
./bin/gateway --ip "$GATEWAY_IP" --peer "$DESKTOP_IP"
```

#### Optional: Basalt CUDA operator fusion & MoE routing patches

Stock Basalt works out of the box, but its default MoE thresholds (`FP4_MIN_TOKENS=1024`, `g_stream_all_min=2048`) fall back to CPU routing on typical SkyDrift prefill lengths, and `basalt-vision` leaves substantial GPU time in unfused epilogues. From a built Basalt CUDA 13 Release checkout at revision `03718b9a0848be2d71a2899b89dfb80c096b8758`, run:

```bash
# 1) Build isolated MoE binary with GPU routing thresholds=256 + fused QSA fwht256/gate/q8_1 kernel
python3 /path/to/SkyDrift/worker/patch_basalt_moe.py

# 2) Patch & build fused basalt-vision (+ optional /v1/vision/warm HTTP route via --serve-warm-only)
python3 /path/to/SkyDrift/worker/patch_basalt_vision.py --basalt-root /path/to/basalt-src
cmake --build /path/to/basalt-src/build --target basalt-vision -j $(nproc)
python3 /path/to/SkyDrift/worker/patch_basalt_vision.py --basalt-root /path/to/basalt-src --serve-warm-only
```

Launch the resulting binary with the same `serve` arguments (set `TMPDIR=/dev/shm/basalt-vis` for RAM-backed vision IPC).

### 2. Windows desktop client

Build the standalone GUI executable (`CGO_ENABLED=0`; embeds GTCRN + CAM++ ONNX models and uses native Windows WebView2, ONNX Runtime, WASAPI, UI Automation, WinMM, SAPI, and Media Foundation):

```powershell
$env:CGO_ENABLED = '0'
go build -trimpath -ldflags="-s -w -H=windowsgui" -o bin/skydrift.exe ./cmd/skydrift
```

Double-click `bin\skydrift.exe` (or run `.\bin\skydrift.exe --ui`) to open the console:
- Configure `DESKTOP_IP`, `GATEWAY_IP`, audio shield toggles, and optional 4-second local voiceprint enrollment under **Settings**.
- Minimize to the system tray to keep the topmost capture-excluded floating HUD active.
- Click any row in the **Timeline Waterfall** to inspect its ASR transcript, full output Action JSON, and per-stage timings.
- Press `Esc` or move the pointer to interrupt execution immediately.

## CLI & Sessions

Preview a single proposed action without sending input, or run live tasks directly from PowerShell:

```powershell
$net = @('--ip', $env:DESKTOP_IP, '--peer', $env:GATEWAY_IP)
.\bin\skydrift.exe @net --goal "Open Notepad"
.\bin\skydrift.exe @net --live --delay 4 --goal "Type Hello"
.\bin\skydrift.exe @net --session work --live --video --microphone
```

- **Session checkpoints & local profiles**: Session state is stored in `%LOCALAPPDATA%\SkyDrift\sessions\desktop-<name>.json`; UI config and the 192-d local voiceprint vector live in `%LOCALAPPDATA%\SkyDrift\ui-config.json` and `%LOCALAPPDATA%\SkyDrift\voiceprint.json`. Manage sessions with `--status`, `--pause`, `--resume --live`, `--cancel`, `--forget`, `--remember "key=val"`, and `--forget-key key`.
- **Realtime JSONL mode**: Pass `--realtime` (implied by `--microphone` or `--audio-input`) to exchange JSONL events over stdin/stdout (`response.create`, `response.get`, `response.pause`, `response.resume`, `response.cancel`, `response.replace`, `input_audio_buffer.append`). Closing stdin stops the session.
- **Audio flags**: `--speak` enables Windows SAPI replies with client-side 3A DSP (AEC/NS/AGC). Neural denoising, WASAPI loopback AEC, and voiceprint verification are configurable in the GUI Settings page; headphones still give the cleanest barge-in in loud rooms.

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

Requires `DESKTOP_IP` and `GATEWAY_IP`. The self-contained `essay` task (open Notepad, write a ~500-character story, rename the protagonist via `Ctrl+H`, save), `paint` task (open Paint, draw a flower with red petals and green leaves), and 3-turn `scene` task (flower, yellow bird, and person holding the flower) run without external pages; `mail`, `wiki`, and `mine` also require `SGLIVE_PAGES` and 16 kHz mono PCM16LE fixtures in `SKY_PCM`:

```powershell
go build -o bin/ahead_bridge.exe ./tests/e2e
uv run --with playwright --with numpy --with pillow --with av --with httpx python tests/e2e/run.py bin/results.json essay paint scene
```

## License

SkyDrift is licensed under [Apache-2.0](LICENSE). External inference engines and model weights are distributed under their own licenses.
