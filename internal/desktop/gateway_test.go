package desktop

import (
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/xtaci/kcp-go/v5"

	"skydrift/internal/rtc"
)

func TestWebRTC(t *testing.T) {
	pcm := bytes.Repeat([]byte{1, 2}, 16000)
	img := bytes.Repeat([]byte{3, 4}, 250000)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var v Turn
		if err := json.NewDecoder(r.Body).Decode(&v); err != nil || !bytes.Equal(v.PCM, pcm) {
			t.Error("corrupt turn")
		}
		if r.URL.Path == "/intent" {
			json.NewEncoder(w).Encode("PAUSE")
			return
		}
		if r.URL.Path != "/visual" || !bytes.Equal(v.Frame, img) {
			t.Error("corrupt frame")
		}
		json.NewEncoder(w).Encode(`["done"]`)
	}))
	defer worker.Close()
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	ch := testChannel(t, ctx, worker.URL)
	defer ch.Close()
	for _, q := range []struct {
		turn Turn
		want string
	}{{Turn{PCM: pcm, Frame: img, Instruction: "inspect"}, `["done"]`}, {Turn{PCM: pcm}, "PAUSE"}} {
		got, err := Ask(ctx, ch, q.turn)
		if err != nil || got != q.want {
			t.Fatalf("%s %v", got, err)
		}
	}
	cancel()
	if _, err := Ask(ctx, ch, Turn{}); err == nil {
		t.Fatal("accepted cancelled request")
	}
}

func testChannel(t *testing.T, ctx context.Context, url string) *rtc.Channel {
	t.Helper()
	listener, err := kcp.ListenWithOptions("127.0.0.1:0", nil, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { listener.Close() })
	go func() {
		conn, err := listener.Accept()
		if err == nil {
			serve(ctx, net.IPv4(127, 0, 0, 1), rtc.Wrap(conn), url)
		}
	}()
	n := Network{"127.0.0.1", "127.0.0.1", listener.Addr().(*net.UDPAddr).Port}
	ch, err := n.Connect(ctx)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { ch.Close() })
	return ch
}

func TestVideoPreencodeAndWakeup(t *testing.T) {
	streamID := strings.Repeat("a", 32)
	pcm := bytes.Repeat([]byte{1, 2}, 1600)
	preencoded := make(chan preencodeJob, 4)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/preencode":
			var job preencodeJob
			if err := json.NewDecoder(r.Body).Decode(&job); err != nil {
				t.Errorf("bad preencode payload: %v", err)
				w.WriteHeader(400)
				return
			}
			select {
			case preencoded <- job:
			default:
			}
			json.NewEncoder(w).Encode(map[string]string{"status": "encoded"})
		case "/video":
			var turn Turn
			if err := json.NewDecoder(r.Body).Decode(&turn); err != nil {
				t.Errorf("bad video payload: %v", err)
				w.WriteHeader(400)
				return
			}
			if turn.Stamp != 300 || len(turn.Units) != 3 {
				t.Errorf("unexpected video turn: stamp=%d units=%d", turn.Stamp, len(turn.Units))
			}
			json.NewEncoder(w).Encode(`["done"]`)
		default:
			w.WriteHeader(404)
		}
	}))
	defer worker.Close()

	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()

	// Start a video stream channel over KCP/WebRTC to the gateway.
	videoCh := testChannel(t, ctx, worker.URL)
	defer videoCh.Close()
	for i, pkt := range []Turn{
		{Stream: streamID, Stamp: 100, Key: true, Frame: []byte("key")},
		{Stream: streamID, Stamp: 200, Key: false, Frame: []byte("p1")},
	} {
		if err := videoCh.Send(pkt); err != nil {
			t.Fatalf("send %d: %v", i, err)
		}
		var ack int64
		if err := videoCh.Receive(&ack); err != nil || ack != pkt.Stamp {
			t.Fatalf("ack %d: %d %v", i, ack, err)
		}
	}

	// Verify async /preencode fired for the first valid 2-frame pair.
	select {
	case job := <-preencoded:
		if job.Stream != streamID || job.Stamp != 200 || len(job.Units) != 2 {
			t.Fatalf("unexpected preencode job: %+v", job)
		}
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for async /preencode")
	}

	// Event-driven attachVideo should wake immediately when frame 3 arrives (after=150).
	go func() {
		time.Sleep(40 * time.Millisecond)
		_ = videoCh.Send(Turn{Stream: streamID, Stamp: 300, Key: false, Frame: []byte("p2")})
		var ack int64
		_ = videoCh.Receive(&ack)
	}()

	start := time.Now()
	action, err := infer(ctx, worker.URL, Turn{
		Stream:      streamID,
		After:       150,
		PCM:         pcm,
		Instruction: "check",
	})
	elapsed := time.Since(start)
	if err != nil || action != `["done"]` {
		t.Fatalf("infer failed: action=%q err=%v", action, err)
	}
	if elapsed > 400*time.Millisecond {
		t.Fatalf("expected fast event-driven wakeup, took %v", elapsed)
	}
}

func TestControlPoolReuseAndStaleRedial(t *testing.T) {
	var dials atomic.Int32
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		switch r.URL.Path {
		case "/intent":
			json.NewEncoder(w).Encode("TASK")
		default:
			json.NewEncoder(w).Encode(`["done"]`)
		}
	}))
	defer worker.Close()

	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	listener, err := kcp.ListenWithOptions("127.0.0.1:0", nil, 0, 0)
	if err != nil {
		t.Fatal(err)
	}
	defer listener.Close()
	go func() {
		for {
			conn, err := listener.Accept()
			if err != nil {
				return
			}
			dials.Add(1)
			go serve(ctx, net.IPv4(127, 0, 0, 1), rtc.Wrap(conn), worker.URL)
		}
	}()

	pool := newControlPool(Network{"127.0.0.1", "127.0.0.1", listener.Addr().(*net.UDPAddr).Port})
	defer pool.close()
	pool.warm(ctx)

	pcm := bytes.Repeat([]byte{1, 2}, 1600)
	for i := range 3 {
		got, err := pool.ask(ctx, Turn{PCM: pcm})
		if err != nil || got != "TASK" {
			t.Fatalf("call %d: got=%q err=%v", i, got, err)
		}
	}
	if got := dials.Load(); got != 1 {
		t.Fatalf("expected 1 reused channel, got %d dials", got)
	}

	// Simulate a stale pooled channel and verify transparent one-shot redial.
	pool.mu.Lock()
	if len(pool.idle) > 0 {
		pool.idle[0].Close()
	}
	pool.mu.Unlock()

	got, err := pool.ask(ctx, Turn{PCM: pcm})
	if err != nil || got != "TASK" {
		t.Fatalf("stale redial failed: got=%q err=%v", got, err)
	}
	if got := dials.Load(); got != 2 {
		t.Fatalf("expected 2 total dials after stale redial, got %d", got)
	}
}

func TestStreamingAudioRoute(t *testing.T) {
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var chunk Turn
		if r.URL.Path != "/audio" || json.NewDecoder(r.Body).Decode(&chunk) != nil || chunk.Speech != "sample" || chunk.Offset != 8000 || !chunk.Partial {
			t.Error("bad chunk")
		}
		json.NewEncoder(w).Encode("OK")
	}))
	defer worker.Close()
	chunk := Turn{Partial: true, Speech: "sample", Offset: 8000, PCM: []byte{1, 2}}
	if got, err := infer(context.Background(), worker.URL, chunk); err != nil || got != "OK" {
		t.Fatal(got, err)
	}
	chunk.Offset++
	if _, err := infer(context.Background(), worker.URL, chunk); err == nil {
		t.Fatal("odd offset accepted")
	}
}

func TestPinnedGOPSurvivesKeyframe(t *testing.T) {
	v := newVideoWindow()
	const id = "pin-test"
	streams.Store(id, v)
	defer streams.Delete(id)
	for i := int64(1); i <= 4; i++ {
		var pin int64
		if i >= 3 {
			pin = 2
		}
		if _, _, err := v.push(Turn{Stamp: i, Pin: pin, Key: i%2 == 1, Frame: []byte{byte(i)}}); err != nil {
			t.Fatal(err)
		}
	}
	for pin, want := range map[int64]int64{2: 2, 0: 4, 1: 4} {
		turn := Turn{Stream: id, After: 2, Pin: pin}
		if err := attachVideo(context.Background(), &turn); err != nil || turn.Stamp != want || int64(turn.Units[1][0]) != want {
			t.Fatal(pin, turn, err)
		}
	}
}

func TestPipelineAudioScope(t *testing.T) {
	ctx := context.Background()
	w := newVideoWindow()
	streams.Store("pipeline", w)
	defer streams.Delete("pipeline")
	for i := int64(1); i <= 2; i++ {
		if _, _, err := w.push(Turn{Stamp: i, Frame: []byte{1}, Key: i == 1}); err != nil {
			t.Fatal(err)
		}
	}
	first := Turn{Stream: "pipeline", PCM: []byte{1, 2}}
	if err := attachVideo(ctx, &first); err != nil {
		t.Fatal(err)
	}
	next := Turn{Stream: first.Stream, AudioRef: w.audioRef, StepID: "step", Instruction: "ui"}
	if len(next.AudioRef) != 64 {
		t.Fatal("missing audio reference")
	}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var got Turn
		if json.NewDecoder(r.Body).Decode(&got) != nil || !bytes.Equal(got.PCM, first.PCM) || got.AudioRef != "" {
			t.Error("resolved audio did not match original")
		}
		json.NewEncoder(w).Encode("ok")
	}))
	defer server.Close()
	next.After = 1
	if _, _, err := w.push(Turn{Stamp: 3, Frame: []byte{1}}); err != nil {
		t.Fatal(err)
	}
	if result, err := infer(ctx, server.URL, next); err != nil || result != "ok" {
		t.Fatalf("reference not resolved: %v", err)
	}
	first.PCM = []byte{2, 3}
	if err := attachVideo(ctx, &first); err != nil {
		t.Fatal(err)
	}
	if _, err := infer(ctx, "", next); err != errAudioMiss {
		t.Fatal("stale reference accepted")
	}
	next.AudioRef = w.audioRef
	next.Stream = "other"
	if _, err := infer(ctx, "", next); err != errAudioMiss {
		t.Fatal("cross-stream reference accepted")
	}
}

func TestConnTrackerLRUEviction(t *testing.T) {
	tr := newConnTracker(2)
	var c1, c2, c3 atomic.Bool
	_, touch1, rel1 := tr.admit(func() { c1.Store(true) })
	defer rel1()
	time.Sleep(2 * time.Millisecond)
	_, _, rel2 := tr.admit(func() { c2.Store(true) })
	defer rel2()
	time.Sleep(2 * time.Millisecond)
	// Refresh connection 1 so connection 2 becomes the LRU victim.
	touch1()
	time.Sleep(2 * time.Millisecond)
	_, _, rel3 := tr.admit(func() { c3.Store(true) })
	defer rel3()
	if c1.Load() {
		t.Fatal("active connection 1 should not be evicted")
	}
	if !c2.Load() {
		t.Fatal("least-recently-used connection 2 should be evicted")
	}
	if c3.Load() {
		t.Fatal("new connection 3 should not be evicted")
	}
}

func TestDiscardSpeech(t *testing.T) {
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var payload map[string]any
		if r.URL.Path != "/audio/discard" || json.NewDecoder(r.Body).Decode(&payload) != nil || len(payload) != 1 || payload["speech_id"] != "test" {
			t.Error("unexpected discard payload")
		}
		json.NewEncoder(w).Encode("OK")
	}))
	defer worker.Close()
	req := Turn{Speech: "test", DiscardSpeech: true}
	if got, err := infer(t.Context(), worker.URL, req); err != nil || got != "OK" {
		t.Fatal(got, err)
	}
	req.PCM = []byte{0, 1}
	if _, err := infer(t.Context(), worker.URL, req); err == nil {
		t.Fatal("accepted audio with discard")
	}
}
