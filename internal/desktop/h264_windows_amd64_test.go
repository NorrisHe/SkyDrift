package desktop

import (
	"bytes"
	"context"
	"encoding/json"
	"image"
	"net/http"
	"net/http/httptest"
	"runtime"
	"testing"
	"time"

	w "github.com/zzl/go-win32api/v2/win32"
)

func TestDelayedVideoAck(t *testing.T) {
	v := videoSource{start: time.Now().Add(-2 * time.Second)}
	if err := v.acknowledge(1, 2); err == nil {
		t.Fatal("accepted mismatched acknowledgment")
	}
	if err := v.acknowledge(1, 1); err != nil || v.last.Load() >= 0 {
		t.Fatal("late acknowledgment must invalidate input without ending the stream")
	}
	now := v.now()
	if err := v.acknowledge(now, now); err != nil || v.last.Load() != now {
		t.Fatal("fresh frame did not restore video")
	}
}

func TestNativeH264(t *testing.T) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if w.CoInitializeEx(nil, 0) < 0 {
		t.Fatal("COM")
	}
	defer w.CoUninitialize()
	frame := image.NewRGBA(image.Rect(0, 0, 640, 384))
	enc, err := newEncoder(frame.Rect.Size())
	if err != nil {
		t.Fatal(err)
	}
	defer enc.close()
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var turn Turn
		if err := json.NewDecoder(r.Body).Decode(&turn); err != nil || (r.URL.Path != "/video" && r.URL.Path != "/preencode") || len(turn.Units) < 2 {
			t.Error("invalid inference video")
		}
		if r.URL.Path == "/preencode" {
			json.NewEncoder(w).Encode(map[string]string{"status": "encoded"})
			return
		}
		json.NewEncoder(w).Encode(`["done"]`)
	}))
	defer worker.Close()
	stream := testChannel(t, ctx, worker.URL)
	control := testChannel(t, ctx, worker.URL)
	const id = "0123456789abcdef0123456789abcdef"
	count := 0
	for i := 0; i < 12; i++ {
		for j := range frame.Pix {
			frame.Pix[j] = byte(j + i)
		}
		data, index, err := enc.encode(frame)
		if err != nil {
			t.Fatal(err)
		}
		if data == nil {
			continue
		}
		if index != count || !bytes.HasPrefix(data, []byte{0, 0, 0, 1}) {
			t.Fatalf("invalid Annex B at %d: %x", index, data[:min(12, len(data))])
		}
		count++
		unit := Turn{Stream: id, Stamp: int64(count), Key: index == 0, Frame: data}
		if err = stream.Send(unit); err != nil {
			t.Fatal(err)
		}
		var ack int64
		if err = stream.Receive(&ack); err != nil || ack != unit.Stamp {
			t.Fatal("ack", ack, err)
		}
	}
	if count < 8 {
		t.Fatalf("only %d samples", count)
	}
	t.Log(count, "encoded samples")
	action, err := Ask(ctx, control, Turn{Stream: id, After: 1, PCM: []byte{1, 2}, Instruction: "inspect"})
	if err != nil || action != `["done"]` {
		t.Fatal(action, err)
	}
	entry, ok := streams.Load(id)
	if !ok {
		t.Fatal("stream missing")
	}
	if _, _, _, err = entry.(*videoWindow).recentWait(int64(count - 1)); err == nil {
		t.Fatal("accepted stale pair")
	}
}
