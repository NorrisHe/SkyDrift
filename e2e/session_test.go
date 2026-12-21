package e2e

import (
	"context"
	"net"
	"testing"
	"time"

	"skydrift/app"
	"skydrift/inference"
	"skydrift/internal/clock"
	p "skydrift/protocol"
	"skydrift/server"
	"skydrift/transport"
)

func open(t testing.TB, engine inference.Engine) *transport.Link {
	t.Helper()
	a, z := net.Pipe()
	c := transport.Wrap(a)
	done := make(chan error, 1)
	go func() { done <- server.Serve(context.Background(), transport.Wrap(z), engine) }()
	t.Cleanup(func() {
		c.Close()
		select {
		case err := <-done:
			if err != nil {
				t.Error(err)
			}
		case <-time.After(time.Second):
			t.Error("actor leaked")
		}
	})
	expect(t, c, p.Hello)
	return c
}

func expect(t testing.TB, c p.Link, k p.Kind) p.Event {
	t.Helper()
	e, err := c.Receive()
	if err != nil || e.Kind != k {
		t.Fatal(e, err)
	}
	return e
}

type delayed struct{ released chan struct{} }

func (d delayed) Stream(ctx context.Context, s string, emit func(string) error) error {
	if s == "old" {
		emit("partial")
		<-ctx.Done()
		emit("late")
		close(d.released)
		return ctx.Err()
	}
	return emit(s)
}

func TestFlushDuringStream(t *testing.T) {
	d := delayed{make(chan struct{})}
	c := open(t, d)
	h := app.New()
	if err := c.Send(h.Observe("old", 0)); err != nil {
		t.Fatal(err)
	}
	expect(t, c, p.Delta)
	if err := c.Send(h.Flush()); err != nil {
		t.Fatal(err)
	}
	if !h.Resume(expect(t, c, p.Ack).Epoch) {
		t.Fatal("resume")
	}
	select {
	case <-d.released:
	case <-time.After(time.Second):
		t.Fatal("not cancelled")
	}
	if _, err := app.Run(c, h, "new", clock.Now()); err != nil {
		t.Fatal(err)
	}
	if doc, _ := h.Snapshot(); doc != "new" {
		t.Fatal(doc)
	}
}

func TestNetworkRoundTrip(t *testing.T) {
	for _, mode := range []string{"tcp", "kcp"} {
		t.Run(mode, func(t *testing.T) {
			listener, err := transport.Listen(mode, "127.0.0.1:0")
			if err != nil {
				t.Fatal(err)
			}
			defer listener.Close()
			done := make(chan error, 1)
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			go func() {
				conn, err := listener.Accept()
				if err != nil {
					done <- err
					return
				}
				link := transport.Wrap(conn)
				defer link.Close()
				hello, err := link.Receive()
				if err != nil || hello.Kind != p.Hello || hello.Epoch != 1 {
					done <- server.ErrProtocol
					return
				}
				done <- server.Serve(ctx, link, inference.Replay{})
			}()
			client, err := transport.Dial(mode, listener.Addr().String())
			if err != nil {
				t.Fatal(err)
			}
			defer client.Close()
			expect(t, client, p.Hello)
			h := app.New()
			const msg = "你好 SkyDrift"
			if _, err := app.Run(client, h, msg, clock.Now()); err != nil {
				t.Fatal(err)
			}
			if doc, _ := h.Snapshot(); doc != msg {
				t.Fatal(doc)
			}
			cancel()
			select {
			case err := <-done:
				if err != context.Canceled {
					t.Fatal(err)
				}
			case <-time.After(time.Second):
				t.Fatal("session shutdown timeout")
			}
		})
	}
}
