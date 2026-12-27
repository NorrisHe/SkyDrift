package desktop

import (
	"context"
	"testing"
)

func TestUIHubHistoryAndLoopbackGuard(t *testing.T) {
	hub := newUIHub()
	hub.publish(map[string]any{"type": "session.created", "session": "demo"}, true)
	ch, hist := hub.subscribe()
	defer hub.unsubscribe(ch)
	if len(hist) != 1 {
		t.Fatalf("expected 1 persisted event, got %d", len(hist))
	}
	hub.publish(map[string]any{"type": "telemetry.mic", "rms": 42}, false)
	select {
	case <-ch:
	default:
		t.Fatal("expected live event delivery")
	}
	if len(hub.history) != 1 {
		t.Fatalf("non-persisted event should not enter history, got %d", len(hub.history))
	}
	var o Options
	if err := o.ServeUI(context.Background(), "0.0.0.0:18936", false, false); err == nil {
		t.Fatal("expected non-loopback UI bind to be rejected")
	}
}
