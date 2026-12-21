package desktop

import (
	"bytes"
	"context"
	"encoding/json"
	"net"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"skydrift/transport"
	"skydrift/transport/media"
)

func TestWebRTC(t *testing.T) {
	pcm := bytes.Repeat([]byte{1, 2}, 16000)
	img := bytes.Repeat([]byte{3, 4}, 250000)
	worker := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var v Turn
		if err := json.NewDecoder(r.Body).Decode(&v); err != nil || !bytes.Equal(v.PCM, pcm) || !v.Single {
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

func testChannel(t *testing.T, ctx context.Context, url string) *media.Channel {
	t.Helper()
	listener, err := transport.Listen("kcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { listener.Close() })
	go func() {
		conn, err := listener.Accept()
		if err == nil {
			serve(ctx, net.IPv4(127, 0, 0, 1), transport.Wrap(conn), url)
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
