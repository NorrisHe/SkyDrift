package desktop

import "testing"

func TestHUDStateTracksTelemetryAndHitTest(t *testing.T) {
	s := newHUDState()
	s.recordMic(900, true)
	s.applyEvent(map[string]any{"type": "input_audio_buffer.speech_started"})
	if s.phase != "SPEAKING" {
		t.Fatalf("expected SPEAKING, got %s", s.phase)
	}
	s.applyEvent(map[string]any{"type": "input_audio_buffer.speech_stopped", "duration_ms": 1200.0, "vad_ms": 260.0})
	s.applyEvent(map[string]any{"type": "input_audio_buffer.committed", "intent": "TASK", "intent_ms": 110.0, "vad_ms": 260.0})
	if s.intent != "TASK" || len(s.waterfall) != 1 {
		t.Fatalf("unexpected intent state: intent=%s waterfall=%d", s.intent, len(s.waterfall))
	}
	s.applyEvent(map[string]any{
		"type": "response.progress", "step": 1, "action": `["launch","browser"]`,
		"tool": "launch", "capture_ms": 4.0, "rpc_ms": 410.0, "exec_ms": 60.0,
		"total_ms": 474.0, "t1_ms": 790.0, "ssim_hit": true,
	})
	if s.t1Ms != 790.0 || s.ssimHits != 1 || s.ssimTotal != 1 || len(s.waterfall) != 2 {
		t.Fatalf("unexpected progress state: t1=%.1f ssim=%d/%d wf=%d", s.t1Ms, s.ssimHits, s.ssimTotal, len(s.waterfall))
	}
	boxes := []hudHitBox{{id: "mic", rect: winRect{10, 10, 50, 40}}}
	if got := hitTest(boxes, 25, 25); got != "mic" {
		t.Fatalf("expected mic hit, got %q", got)
	}
	if got := hitTest(boxes, 60, 25); got != "" {
		t.Fatalf("expected miss, got %q", got)
	}
}
