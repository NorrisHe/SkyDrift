package desktop

import (
	"bufio"
	"encoding/json"
	"image"
	"io"
	"os"
	"strings"
	"syscall"
	"testing"
	"time"
	"unsafe"
)

func TestUIStateAndHitTest(t *testing.T) {
	cfg := UIConfig{LocalIP: "127.0.0.1", GatewayIP: "127.0.0.1", Port: 18935, Session: "demo", Live: true, Video: true, ShowHUD: true}
	s := newUIState(cfg)
	s.recordMic(900, true)
	s.applyEvent(map[string]any{"type": "input_audio_buffer.speech_started"})
	if s.phase != "SPEAKING" {
		t.Fatalf("expected SPEAKING, got %s", s.phase)
	}
	s.applyEvent(map[string]any{"type": "input_audio_buffer.speech_stopped", "duration_ms": 1200.0, "vad_ms": 260.0})
	s.applyEvent(map[string]any{"type": "input_audio_buffer.committed", "intent": "TASK", "intent_ms": 110.0, "vad_ms": 260.0})
	if s.intent != "TASK" || len(s.waterfall) != 1 {
		t.Fatalf("unexpected intent state: intent=%s wf=%d", s.intent, len(s.waterfall))
	}
	s.applyEvent(map[string]any{
		"type": "response.progress", "step": 1, "action": `["launch","browser"]`,
		"tool": "launch", "capture_ms": 4.0, "rpc_ms": 410.0, "exec_ms": 60.0,
		"total_ms": 474.0, "t1_ms": 790.0, "ssim_hit": true,
	})
	if s.t1Ms != 790.0 || s.ssimHits != 1 || s.ssimTotal != 1 || len(s.waterfall) != 2 {
		t.Fatalf("unexpected progress state: t1=%.1f ssim=%d/%d wf=%d", s.t1Ms, s.ssimHits, s.ssimTotal, len(s.waterfall))
	}
	boxes := []hitBox{{id: "svc_toggle", rect: winRect{10, 10, 100, 40}}}
	if got := hitTestBoxes(boxes, 50, 25); got != "svc_toggle" {
		t.Fatalf("expected svc_toggle hit, got %q", got)
	}
	if got := hitTestBoxes(boxes, 120, 25); got != "" {
		t.Fatalf("expected miss, got %q", got)
	}
}

func TestDesktopContextHidesOwnWindow(t *testing.T) {
	g := guard{win: window{Handle: 1, PID: uint32(os.Getpid()), Title: "SkyDrift"}}
	got := desktopContext(nil, g, checkpoint{})
	if strings.Contains(got, `"SkyDrift"`) {
		t.Fatalf("expected own SkyDrift console window title to be hidden, got %q", got)
	}
	if !strings.Contains(got, "Desktop (SkyDrift console hidden)") {
		t.Fatalf("expected hidden desktop label, got %q", got)
	}
}

func TestStopActiveTaskCancelsOrStopsService(t *testing.T) {
	pr, pw := io.Pipe()
	defer pr.Close()
	app := &desktopApp{
		state:   newUIState(UIConfig{Session: "demo"}),
		svcPipe: pw,
	}
	app.state.running = true
	app.state.activeID = "resp_123"

	gotCh := make(chan map[string]any, 1)
	go func() {
		line, _ := bufio.NewReader(pr).ReadBytes('\n')
		var m map[string]any
		_ = json.Unmarshal(line, &m)
		gotCh <- m
	}()

	app.stopActiveTask("hud")
	got := <-gotCh
	if got["type"] != "response.cancel" || got["response_id"] != "resp_123" {
		t.Fatalf("expected response.cancel for resp_123, got %v", got)
	}

	// When no task is active, clicking stop should stop the running service.
	app.state.activeID = ""
	app.stopActiveTask("hud")
	if app.state.running || app.state.phase != "STOPPED" {
		t.Fatalf("expected service stopped when idle, running=%v phase=%s", app.state.running, app.state.phase)
	}
}

func TestStepVideoAfterAndAdaptivePipe(t *testing.T) {
	now := int64(2 * time.Second)
	after := int64(1800 * time.Millisecond)
	if got := stepVideoAfter(0, 0, now, false); got != now-int64(350*time.Millisecond) {
		t.Fatalf("step 0 after=%d, want %d", got, now-int64(350*time.Millisecond))
	}
	if got := stepVideoAfter(1, after, now, false); got != after {
		t.Fatalf("non-pipelined step should reuse post-action after=%d, got %d", after, got)
	}
	if got := stepVideoAfter(1, 0, now, false); got != now {
		t.Fatalf("step without prior after should use now=%d, got %d", now, got)
	}
	if got := stepVideoAfter(1, after, now, true); got != now-int64(145*time.Millisecond) {
		t.Fatalf("pipelined step got %d", got)
	}

	var p adaptivePipe
	t0 := time.Unix(1000, 0)
	if !p.shouldSpeculate(t0) {
		t.Fatal("fresh adaptivePipe should allow speculation")
	}
	p.lastSkipped.Store(true)
	if !p.shouldSpeculate(t0.Add(time.Second)) {
		t.Fatal("first SKIP should not back off yet")
	}
	p.lastSkipped.Store(true)
	if p.shouldSpeculate(t0.Add(2 * time.Second)) {
		t.Fatal("second consecutive SKIP should trigger backoff")
	}
	if !p.shouldSpeculate(t0.Add(18 * time.Second)) {
		t.Fatal("backoff should expire after 15s")
	}
	p.recordMiss(t0.Add(20 * time.Second))
	p.recordHit()
	if p.misses != 0 {
		t.Fatalf("recordHit should clear misses, got %d", p.misses)
	}
}

func TestWithHUDClickThroughTogglesExStyle(t *testing.T) {
	ran := false
	if err := withHUDClickThrough(func() error { ran = true; return nil }); err != nil || !ran {
		t.Fatalf("withHUDClickThrough without HUD failed: ran=%v err=%v", ran, err)
	}
	cls, _ := syscall.UTF16PtrFromString("STATIC")
	hwnd, _, _ := pCreateWindowExW.Call(
		wsExTopmost|wsExToolWindow|wsExLayered|wsExNoActivate,
		uintptr(unsafe.Pointer(cls)), 0, wsPopup,
		0, 0, 10, 10, 0, 0, 0, 0,
	)
	if hwnd == 0 {
		t.Skip("unable to create Win32 test window in this environment")
	}
	defer pDestroyWindow.Call(hwnd)

	globalAppMu.Lock()
	prev := globalApp
	globalApp = &desktopApp{hudHwnd: hwnd}
	globalAppMu.Unlock()
	defer func() {
		globalAppMu.Lock()
		globalApp = prev
		globalAppMu.Unlock()
	}()

	var insideStyle uintptr
	if err := withHUDClickThrough(func() error {
		insideStyle, _, _ = pGetWindowLongPtrW.Call(hwnd, gwlExStyle)
		return nil
	}); err != nil {
		t.Fatalf("withHUDClickThrough returned error: %v", err)
	}
	if insideStyle&wsExTransparent == 0 {
		t.Fatalf("expected WS_EX_TRANSPARENT set inside callback, got 0x%x", insideStyle)
	}
	afterStyle, _, _ := pGetWindowLongPtrW.Call(hwnd, gwlExStyle)
	if afterStyle&wsExTransparent != 0 {
		t.Fatalf("expected WS_EX_TRANSPARENT cleared after callback, got 0x%x", afterStyle)
	}
	if hudClickThrough.Load() != 0 {
		t.Fatalf("expected click-through counter reset to 0, got %d", hudClickThrough.Load())
	}
}

func TestAnnotationOverlayStateAndStyle(t *testing.T) {
	defer closeAnnotations()
	screen := image.Rect(0, 0, 1280, 720)
	size := image.Pt(1280, 720)
	if err := applyAnnotation(Annotation{Shape: "circle", Label: "Layer Mask", Color: "#38BDF8", Bg: "#0F172A"}, []image.Point{{500, 400}}, size, screen); err != nil {
		t.Fatalf("applyAnnotation circle failed: %v", err)
	}
	if err := applyAnnotation(Annotation{Shape: "arrow", Label: "Step 1"}, []image.Point{{300, 300}, {480, 380}}, size, screen); err != nil {
		t.Fatalf("applyAnnotation arrow failed: %v", err)
	}
	if annotationCount() != 2 {
		t.Fatalf("expected 2 annotations, got %d", annotationCount())
	}
	// Restyling should update colors on existing annotations without erasing them.
	if err := applyAnnotation(Annotation{Shape: "style", Color: "#FACC15", Bg: "#1E293B"}, nil, size, screen); err != nil {
		t.Fatalf("applyAnnotation style failed: %v", err)
	}
	screenOverlay.mu.Lock()
	gotCol := screenOverlay.items[0].Color
	gotBg := screenOverlay.items[0].Bg
	screenOverlay.mu.Unlock()
	if gotCol != colRGB(250, 204, 21) || gotBg != colRGB(30, 41, 59) {
		t.Fatalf("unexpected restyled colors: fg=%+v bg=%+v", gotCol, gotBg)
	}
	if err := clearAnnotations(); err != nil {
		t.Fatalf("clearAnnotations failed: %v", err)
	}
	if annotationCount() != 0 {
		t.Fatalf("expected 0 annotations after clear, got %d", annotationCount())
	}
}

func TestResolveSystemAppFindsPaintAndNotepad(t *testing.T) {
	if p := resolveSystemApp("notepad.exe"); p == "" {
		t.Fatal("expected resolveSystemApp to locate notepad.exe")
	}
	if p := resolveSystemApp("mspaint.exe"); p == "" {
		t.Fatal("expected resolveSystemApp to locate mspaint.exe across System32 and WindowsApps")
	}
}

func TestIntentPayloadAndWaterfallDetails(t *testing.T) {
	intent, code, tr := parseIntentPayload("TASK|40|打开浏览器。", true)
	if intent != "TASK" || code != "40" || tr != "打开浏览器。" {
		t.Fatalf("unexpected adaptive parse: %q %q %q", intent, code, tr)
	}
	intent, code, tr = parseIntentPayload("IGNORE||哈哈", false)
	if intent != "IGNORE" || code != "" || tr != "哈哈" {
		t.Fatalf("unexpected non-adaptive parse: %q %q %q", intent, code, tr)
	}
	intent, code, tr = parseIntentPayload("TASK", false)
	if intent != "TASK" || code != "" || tr != "" {
		t.Fatalf("unexpected legacy parse: %q %q %q", intent, code, tr)
	}

	s := newUIState(UIConfig{Session: "local"})
	s.applyEvent(map[string]any{
		"type": "input_audio_buffer.committed", "intent": "TASK", "transcript": "返回，返回。",
		"intent_ms": 95.0, "vad_ms": 400.0,
	})
	s.applyEvent(map[string]any{
		"type": "response.progress", "step": 1, "action": `["key","alt+left"]`, "tool": "key",
		"transcript": "返回，返回。", "window": "Google Chrome (pid=100)",
		"capture_ms": 12.0, "rpc_ms": 620.0, "exec_ms": 4.0, "total_ms": 636.0, "t1_ms": 810.0, "ssim_hit": true,
	})
	if len(s.waterfall) != 2 {
		t.Fatalf("expected 2 waterfall items, got %d", len(s.waterfall))
	}
	actRow := s.waterfall[0]
	if actRow.Kind != "action" || actRow.Transcript != "返回，返回。" || actRow.Action != `["key","alt+left"]` || actRow.Window != "Google Chrome (pid=100)" || len(actRow.Tags) != 1 || actRow.Tags[0] != "SSIM" || actRow.ID == 0 {
		t.Fatalf("unexpected action waterfall row: %+v", actRow)
	}
	intRow := s.waterfall[1]
	if intRow.Kind != "intent" || intRow.Transcript != "返回，返回。" || intRow.Intent != "TASK" {
		t.Fatalf("unexpected intent waterfall row: %+v", intRow)
	}
}

func TestConsoleHTMLSettingsOnlyVoiceprintAndNoQuickTests(t *testing.T) {
	if strings.Contains(consoleHTML, "快捷测试") || strings.Contains(consoleHTML, "quick-chips") {
		t.Fatal("consoleHTML should not include quick-test buttons")
	}
	if strings.Contains(consoleHTML, "btnHeroVP") {
		t.Fatal("consoleHTML should not include voiceprint button on home telemetry view")
	}
	for _, want := range []string{"id=\"vpSampleText\"", "id=\"vpFeedback\"", "声纹已录制成功", "flex-shrink: 0;"} {
		if !strings.Contains(consoleHTML, want) {
			t.Fatalf("consoleHTML missing expected UI marker %q", want)
		}
	}
}
